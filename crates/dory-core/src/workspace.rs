//! Pre-allocated activation workspace.
//!
//! All buffers are allocated in [`Workspace::new`] / [`Workspace::reserve_rows`]
//! and only grow. The token-decode hot loop (`decode_next` with `n = 1`) never
//! reallocates: every kernel writes into a prefix of these buffers.

use dory_kernels::GdpScratch;

use crate::model::Dory2Model;
use crate::CoreError;

/// Activation workspace for one runner. Shapes are documented per field; all
/// row-major buffers use `[rows, width]` layout and are consumed as prefixes
/// `[..rows * width]`.
pub struct Workspace {
    /// current row count (tokens in the last forward pass)
    pub rows: usize,
    /// hidden size `d`
    pub d: usize,
    /// maximum sequence length (attention score scratch capacity)
    pub max_seq: usize,

    // residual streams and loop state, each [rows, d]
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub mix: Vec<f32>,
    pub initial: Vec<f32>,
    pub state: Vec<f32>,
    pub loop_input: Vec<f32>,
    pub updated: Vec<f32>,
    pub hidden: Vec<f32>,
    pub su_beta: Vec<f32>,

    // loop conditioning temps
    pub cond_in: Vec<f32>, // [2c]
    pub h0: Vec<f32>,      // [c]
    pub freqs: Vec<f32>,   // [c/2]
    pub gamma: Vec<f32>,   // [d]
    pub beta_c: Vec<f32>,  // [d]
    pub gate_c: Vec<f32>,  // [d]
    pub seam_mix: Vec<f32>,// [d]
    pub ag: Vec<f32>,      // [rank]
    pub down: Vec<f32>,    // [rows, rank]
    pub up: Vec<f32>,      // [rows, d]

    // MLP
    pub up_mlp: Vec<f32>, // [rows, intermediate]

    // GQA
    pub q: Vec<f32>,     // [rows, q_width]
    pub k: Vec<f32>,     // [rows, kv_width]
    pub v: Vec<f32>,     // [rows, kv_width]
    pub attn: Vec<f32>,  // [rows, q_width]
    pub scores: Vec<f32>,// [max_seq]

    // GDP
    pub v_in: Vec<f32>,  // [rows, r*v_dim]
    pub v_out: Vec<f32>, // [rows, r*v_dim]
    pub k_in: Vec<f32>,  // [rows, r*k_dim]
    pub k_out: Vec<f32>, // [rows, r*k_dim]
    pub q_in: Vec<f32>,  // [rows, k_dim]
    pub q_out: Vec<f32>, // [rows, k_dim]
    pub beta: Vec<f32>,  // [rows, r*hv]
    pub a: Vec<f32>,     // [rows, hv]
    pub z: Vec<f32>,     // [rows, v_dim]
    pub q_exp: Vec<f32>, // [rows*r, k_dim]
    pub decay: Vec<f32>, // [rows*r, hv]
    pub out_token: Vec<f32>, // [rows, v_dim]
    pub out_chunk: Vec<f32>, // [groups, chunk, dv]
    pub gdp_scratch: GdpScratch,

    /// feature-major matmul workspace `[max_out_features, rows]`
    pub scratch_t: Vec<f32>,
    /// last-position logits `[vocab]`
    pub logits: Vec<f32>,
    /// full-sequence logits `[rows, vocab]` (allocated on demand, tests only)
    pub logits_all: Vec<f32>,

    // derived sizes
    pub intermediate: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub v_dim: usize,
    pub k_dim: usize,
    pub hv: usize,
    pub r: usize,
    pub groups: usize,
    pub dv: usize,
    pub dk: usize,
    pub c: usize,
    pub rank: usize,
    pub vocab: usize,
    pub chunk: usize,
    pub max_out_features: usize,
}

impl Workspace {
    /// Allocate all fixed-size buffers. Row-dependent buffers start empty and
    /// are sized by `reserve_rows`.
    pub fn new(model: &Dory2Model, max_seq: usize) -> Result<Self, CoreError> {
        let cfg = &model.config;
        let dims = cfg.gdp_dims();
        let d = cfg.hidden_size;
        let c = cfg.loop_conditioning_hidden_size;
        let chunk = cfg.gdp_chunk_size;
        let groups = dims.groups();
        let max_out_features = model.max_linear_out_features();
        let mut ws = Self {
            rows: 0,
            d,
            max_seq,
            x: Vec::new(),
            y: Vec::new(),
            mix: Vec::new(),
            initial: Vec::new(),
            state: Vec::new(),
            loop_input: Vec::new(),
            updated: Vec::new(),
            hidden: Vec::new(),
            su_beta: Vec::new(),
            cond_in: vec![0.0; 2 * c],
            h0: vec![0.0; c],
            freqs: vec![0.0; c / 2],
            gamma: vec![0.0; d],
            beta_c: vec![0.0; d],
            gate_c: vec![0.0; d],
            seam_mix: vec![0.0; d],
            ag: vec![0.0; cfg.loop_adapter_rank],
            down: Vec::new(),
            up: Vec::new(),
            up_mlp: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn: Vec::new(),
            scores: vec![0.0; max_seq],
            v_in: Vec::new(),
            v_out: Vec::new(),
            k_in: Vec::new(),
            k_out: Vec::new(),
            q_in: Vec::new(),
            q_out: Vec::new(),
            beta: Vec::new(),
            a: Vec::new(),
            z: Vec::new(),
            q_exp: Vec::new(),
            decay: Vec::new(),
            out_token: Vec::new(),
            out_chunk: vec![0.0; groups * chunk * dims.dv],
            gdp_scratch: GdpScratch::new(dims, chunk),
            scratch_t: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
            logits_all: Vec::new(),
            intermediate: cfg.intermediate_size,
            q_width: cfg.num_attention_heads * cfg.head_dim,
            kv_width: cfg.num_key_value_heads * cfg.head_dim,
            v_dim: cfg.gdp_value_width(),
            k_dim: cfg.gdp_key_width(),
            hv: dims.hv(),
            r: cfg.linear_num_householder,
            groups,
            dv: dims.dv,
            dk: dims.dk,
            c,
            rank: cfg.loop_adapter_rank,
            vocab: cfg.vocab_size,
            chunk,
            max_out_features,
        };
        ws.reserve_rows(1, cfg.n_recurrent_loops)?;
        Ok(ws)
    }

    /// Grow row-dependent buffers to hold `n` rows and `k` loop conditions.
    /// Never shrinks; decode (`n = 1`) after any larger pass performs no
    /// allocation.
    pub fn reserve_rows(&mut self, n: usize, _k: usize) -> Result<(), CoreError> {
        if n == 0 {
            return Err(CoreError::EmptyInput);
        }
        if n > self.max_seq {
            return Err(CoreError::Cache(format!(
                "sequence length {n} exceeds max_seq {}",
                self.max_seq
            )));
        }
        self.rows = n;
        let d = self.d;
        macro_rules! grow {
            ($field:ident, $size:expr) => {
                let need = n * $size;
                if self.$field.len() < need {
                    self.$field.resize(need, 0.0);
                }
            };
        }
        grow!(x, d);
        grow!(y, d);
        grow!(mix, d);
        grow!(initial, d);
        grow!(state, d);
        grow!(loop_input, d);
        grow!(updated, d);
        grow!(hidden, d);
        grow!(su_beta, d);
        grow!(up, d);
        grow!(down, self.rank);
        grow!(up_mlp, self.intermediate);
        grow!(q, self.q_width);
        grow!(k, self.kv_width);
        grow!(v, self.kv_width);
        grow!(attn, self.q_width);
        grow!(v_in, self.r * self.v_dim);
        grow!(v_out, self.r * self.v_dim);
        grow!(k_in, self.r * self.k_dim);
        grow!(k_out, self.r * self.k_dim);
        grow!(q_in, self.k_dim);
        grow!(q_out, self.k_dim);
        grow!(beta, self.r * self.hv);
        grow!(a, self.hv);
        grow!(z, self.v_dim);
        grow!(q_exp, self.r * self.k_dim);
        grow!(decay, self.r * self.hv);
        grow!(out_token, self.v_dim);
        let need_t = self.max_out_features * n;
        if self.scratch_t.len() < need_t {
            self.scratch_t.resize(need_t, 0.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::tiny_test_model;
    use crate::model::Dory2Model;

    #[test]
    fn reserve_grows_without_shrinking() {
        let (cfg, mut map) = tiny_test_model();
        let model = Dory2Model::from_weight_map(cfg, &mut map).unwrap();
        let mut ws = Workspace::new(&model, 128).unwrap();
        ws.reserve_rows(8, 4).unwrap();
        let cap = ws.x.len();
        ws.reserve_rows(1, 4).unwrap();
        assert_eq!(ws.x.len(), cap, "decode must not shrink/reallocate");
        assert!(ws.reserve_rows(0, 4).is_err());
        assert!(ws.reserve_rows(1000, 4).is_err());
    }
}
