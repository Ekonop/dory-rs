//! `Dory2Runner`: owns the model weights, the hybrid state arena and the
//! activation workspace, and drives the full Prelude → RecurrentCore → Coda
//! forward pass exactly as `Dory2Model.forward` does.
//!
//! ```text
//! x = embed_tokens(ids)
//! for i in prelude:            x = layer_i(x, cond=None)
//! initial = x; state = x
//! conds = loop_conditioner(k)                       # [k, c]
//! for step in 0..k:
//!     loop_input = state + initial
//!     x = loop_input                                # step 0
//!     x = loop_seam.entry(loop_input, initial, c)   # step > 0
//!     for j in recurrent_core: x = layer_j(x, conds[step])
//!     state = state_update+exit_gate(state, x, loop_input, conds[step])
//! for i in coda:               state = layer_i(state, conds[k-1])
//! hidden = norm_f(state); logits = lm_head(hidden)
//! ```

use std::sync::Arc;

use dory_arena::{CowGdpStatePool, HybridStateArena, LastLoopKvCache};

use crate::forward::{
    layer_forward, loop_conditioner_forward, seam_entry, state_update_step, Stream,
};
use crate::model::Dory2Model;
use crate::workspace::Workspace;
use crate::CoreError;

/// A ready-to-run Dory2.0 inference engine.
pub struct Dory2Runner {
    /// shared model weights (Arc so draft/verify runners share the same tensors)
    pub model: Arc<Dory2Model>,
    pub arena: HybridStateArena,
    pub ws: Workspace,
    /// all loop conditioning embeddings `[k, c]`
    conds: Vec<f32>,
    /// current loop step conditioning `[c]`
    cond_cur: Vec<f32>,
}

impl Dory2Runner {
    /// Create a runner. `max_seq` bounds the KV cache / attention score
    /// scratch (the model supports up to 262144 positions).
    pub fn new(model: Dory2Model, max_seq: usize) -> Result<Self, CoreError> {
        Self::new_shared(Arc::new(model), max_seq)
    }

    /// Create a runner sharing existing weights (used by the speculative
    /// engine's draft/verify runners).
    pub fn new_shared(model: Arc<Dory2Model>, max_seq: usize) -> Result<Self, CoreError> {
        let cfg = &model.config;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let kv = LastLoopKvCache::new(model.num_gqa_layers(), max_seq, kv_width);

        let dims = cfg.gdp_dims();
        let state_elems = dims.groups() * dims.dk * dims.dv;
        let conv_elems = cfg.gdp_conv_channels() * (cfg.linear_conv_kernel_dim - 1);
        let n_gdp = model.num_gdp_layers();
        let gdp = CowGdpStatePool::new(&vec![state_elems; n_gdp], &vec![conv_elems; n_gdp])?;

        let arena = HybridStateArena::new(kv, gdp);
        let ws = Workspace::new(&model, max_seq)?;
        let c = cfg.loop_conditioning_hidden_size;
        let conds = vec![0.0; cfg.n_recurrent_loops * c];
        let cond_cur = vec![0.0; c];
        Ok(Self {
            model,
            arena,
            ws,
            conds,
            cond_cur,
        })
    }

    /// Reset all cache/state (start a new sequence).
    pub fn reset(&mut self) {
        self.arena.reset();
    }

    /// committed sequence length in tokens
    pub fn sequence_len(&self) -> usize {
        self.arena.kv().len()
    }

    /// Full-sequence prefill. Requires an empty cache; resets the runner's
    /// state first if needed via [`Dory2Runner::reset`]. Exact vs the reference
    /// for all loop counts `k`.
    pub fn prefill(&mut self, input_ids: &[u32], k: usize) -> Result<(), CoreError> {
        if !self.arena.kv().is_empty() {
            return Err(CoreError::PrefillRequiresEmptyCache);
        }
        self.forward(input_ids, k, true)
    }

    /// Incremental decode of one new token. Requires a non-empty cache (run
    /// `prefill` first). Exact for `k = 1`; last-loop cached approximation for
    /// `k > 1` (see module docs in `forward`).
    pub fn decode_next(&mut self, token: u32, k: usize) -> Result<(), CoreError> {
        if self.arena.kv().is_empty() {
            return Err(CoreError::DecodeRequiresCache);
        }
        self.forward(&[token], k, false)
    }

    /// Shared forward pass. `reset_states` is true for prefill (each mixer
    /// invocation starts from a fresh GDP state, as in the reference).
    fn forward(&mut self, input_ids: &[u32], k: usize, reset_states: bool) -> Result<(), CoreError> {
        let n = input_ids.len();
        if n == 0 {
            return Err(CoreError::EmptyInput);
        }
        self.model.config.validate_num_loops(k)?;
        let d = self.model.config.hidden_size;
        let c = self.model.config.loop_conditioning_hidden_size;
        let eps = self.model.config.rms_norm_eps;

        // grow workspaces if this is a larger prefill (decode never grows)
        self.ws.reserve_rows(n, k)?;
        if self.conds.len() < k * c {
            self.conds.resize(k * c, 0.0);
        }

        let start = self.arena.kv().len();
        self.arena.kv_mut().begin(n)?;

        // embed_tokens: x [n, d]
        self.embed_rows(input_ids)?;

        // prelude: cond = None
        for i in self.model.prelude_range() {
            let cond: Option<&[f32]> = None;
            layer_forward(
                &self.model,
                &mut self.arena,
                &mut self.ws,
                cond,
                i,
                start,
                n,
                reset_states,
                Stream::X,
            )?;
        }

        // initial = x; state = x
        self.ws.initial[..n * d].copy_from_slice(&self.ws.x[..n * d]);
        self.ws.state[..n * d].copy_from_slice(&self.ws.x[..n * d]);

        // conds = loop_conditioner(k)
        loop_conditioner_forward(&self.model, &mut self.ws, &mut self.conds, k)?;

        // recurrent core, k loop steps
        for step in 0..k {
            self.cond_cur
                .copy_from_slice(&self.conds[step * c..(step + 1) * c]);
            // loop_input = state + initial
            for idx in 0..n * d {
                self.ws.loop_input[idx] = self.ws.state[idx] + self.ws.initial[idx];
            }
            if step == 0 {
                self.ws.x[..n * d].copy_from_slice(&self.ws.loop_input[..n * d]);
            } else {
                seam_entry(&self.model, &mut self.ws, &self.cond_cur, n)?;
            }
            for j in self.model.recurrent_range() {
                layer_forward(
                    &self.model,
                    &mut self.arena,
                    &mut self.ws,
                    Some(&self.cond_cur),
                    j,
                    start,
                    n,
                    reset_states,
                    Stream::X,
                )?;
            }
            state_update_step(&self.model, &mut self.ws, &self.cond_cur, step, n)?;
        }

        // coda, conditioned on the last loop's embedding; operates on `state`
        self.cond_cur
            .copy_from_slice(&self.conds[(k - 1) * c..k * c]);
        for i in self.model.coda_range() {
            layer_forward(
                &self.model,
                &mut self.arena,
                &mut self.ws,
                Some(&self.cond_cur),
                i,
                start,
                n,
                reset_states,
                Stream::State,
            )?;
        }

        // hidden = norm_f(state)
        dory_kernels::rms_norm(
            &self.ws.state[..n * d],
            n,
            d,
            &self.model.norm_f,
            eps,
            &mut self.ws.hidden[..n * d],
        )?;

        // commit the last-loop K/V tail (O(1))
        self.arena.kv_mut().commit()?;
        Ok(())
    }

    /// Gather embedding rows for `input_ids` into `ws.x` `[n, d]`.
    fn embed_rows(&mut self, input_ids: &[u32]) -> Result<(), CoreError> {
        let d = self.ws.d;
        let vocab = self.model.config.vocab_size;
        match &self.model.embed_tokens {
            crate::weight::Weight::F32 { data, .. } => {
                for (t, &id) in input_ids.iter().enumerate() {
                    let id = id as usize;
                    if id >= vocab {
                        return Err(CoreError::TokenOutOfVocab(id as u32));
                    }
                    self.ws.x[t * d..(t + 1) * d]
                        .copy_from_slice(&data[id * d..(id + 1) * d]);
                }
            }
            crate::weight::Weight::Bf16 { data, .. } => {
                for (t, &id) in input_ids.iter().enumerate() {
                    let id = id as usize;
                    if id >= vocab {
                        return Err(CoreError::TokenOutOfVocab(id as u32));
                    }
                    for j in 0..d {
                        self.ws.x[t * d + j] =
                            dory_kernels::bf16_to_f32(data[id * d + j]);
                    }
                }
            }
            crate::weight::Weight::Int4 { .. } => {
                return Err(CoreError::Shape(
                    "embed_tokens cannot be quantized to INT4".into(),
                ));
            }
        }
        Ok(())
    }

    /// Hidden states of the last forward pass, `[n, d]`.
    pub fn hidden(&self) -> &[f32] {
        &self.ws.hidden[..self.ws.rows * self.ws.d]
    }

    /// Logits for the last position, `[vocab]`. Computed by `lm_head`.
    pub fn logits_last(&mut self) -> Result<&[f32], CoreError> {
        let n = self.ws.rows;
        let d = self.ws.d;
        let last = &self.ws.hidden[(n - 1) * d..n * d];
        self.model.lm_head.linear(
            last,
            1,
            None,
            &mut self.ws.logits,
            &mut self.ws.scratch_t,
        )?;
        Ok(&self.ws.logits)
    }

    /// Logits for all positions, `[n, vocab]`. Allocates on demand; intended
    /// for tests and small models, not the decode hot path.
    pub fn logits_all(&mut self) -> Result<&[f32], CoreError> {
        let n = self.ws.rows;
        let d = self.ws.d;
        let vocab = self.model.config.vocab_size;
        let need = n * vocab;
        if self.ws.logits_all.len() < need {
            self.ws.logits_all.resize(need, 0.0);
        }
        let need_t = vocab * n;
        if self.ws.scratch_t.len() < need_t {
            self.ws.scratch_t.resize(need_t, 0.0);
        }
        self.model.lm_head.linear(
            &self.ws.hidden[..n * d],
            n,
            None,
            &mut self.ws.logits_all[..need],
            &mut self.ws.scratch_t,
        )?;
        Ok(&self.ws.logits_all[..need])
    }

    /// Greedy (`temperature <= 0`) or sampled next token from the last
    /// `logits_last` output. `rng` is a xorshift64 state (any non-zero seed).
    pub fn sample_next(&self, temperature: f32, rng: &mut u64) -> Result<u32, CoreError> {
        sample_from_logits(&self.ws.logits, temperature, rng)
    }
}

/// Greedy (`temperature <= 0`) or sampled next token from `logits`.
/// `rng` is a xorshift64 state (any non-zero seed). Shared by the CPU runner
/// and the GPU program (whose `lm_head` also runs on the CPU).
pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    rng: &mut u64,
) -> Result<u32, CoreError> {
    let vocab = logits.len();
    if vocab == 0 {
        return Err(CoreError::Cache("empty logits; call logits_last first".into()));
    }
    if temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..vocab {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return Ok(best as u32);
    }
    // softmax(logits / temperature) sampling, two passes, no allocation
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &l in logits.iter() {
        sum += (((l - max) / temperature) as f64).exp();
    }
    // xorshift64
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let unit = (*rng as f64) / (u64::MAX as f64);
    let target = unit * sum;
    let mut acc = 0.0;
    for (i, &l) in logits.iter().enumerate() {
        acc += (((l - max) / temperature) as f64).exp();
        if acc >= target {
            return Ok(i as u32);
        }
    }
    Ok((vocab - 1) as u32)
}
