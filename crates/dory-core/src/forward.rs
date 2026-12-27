//! Forward pass, ported statement-by-statement from the reference
//! `Dory2Model.forward` / `Dory2DecoderLayer.forward` in `modeling_dory2.py`.
//!
//! Two execution modes share this code:
//! - **prefill** (full sequence, empty cache): every mixer invocation resets
//!   its GDP state/conv history, exactly like the reference (which re-runs the
//!   full sequence per loop iteration). Exact for all `k`.
//! - **decode** (one new token, carried cache): GDP states and conv histories
//!   are carried across tokens and loop iterations. Exact for `k = 1`; for
//!   `k > 1` this is the documented last-loop cached approximation (the
//!   reference has no incremental cache and recomputes the full sequence).

use dory_arena::HybridStateArena;
use dory_kernels::{
    causal_conv1d_depthwise, gdp_chunk, gqa_attention_cached, l2_norm_rows_inplace,
    relu2_inplace, rms_norm, rms_norm_grouped_inplace, sigmoid_inplace, silu_inplace,
};

use crate::model::{Dory2Model, GdpWeights, Mixer};
use crate::workspace::Workspace;
use crate::CoreError;

/// Which residual stream a layer reads/writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// `x` — prelude and recurrent core
    X,
    /// `state` — coda
    State,
}

pub(crate) fn softplus(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        (1.0 + v.exp()).ln()
    }
}

/// One decoder layer: `x + gate * mixer(loop_condition(norm(x)))`.
#[allow(clippy::too_many_arguments)]
pub fn layer_forward(
    model: &Dory2Model,
    arena: &mut HybridStateArena,
    ws: &mut Workspace,
    cond: Option<&[f32]>,
    layer_idx: usize,
    start: usize,
    n: usize,
    reset_states: bool,
    stream: Stream,
) -> Result<(), CoreError> {
    let d = ws.d;
    let eps = model.config.rms_norm_eps;
    let layer = &model.layers[layer_idx];

    // y = norm(x)
    {
        let stream_buf: &[f32] = match stream {
            Stream::X => &ws.x,
            Stream::State => &ws.state,
        };
        rms_norm(&stream_buf[..n * d], n, d, &layer.norm_weight, eps, &mut ws.y[..n * d])?;
    }

    // optional per-layer loop conditioning
    let mut conditioned = false;
    if let (Some(lc), Some(cond)) = (&layer.loop_conditioning, cond) {
        conditioned = true;
        let rank = ws.rank;
        lc.gamma_head
            .forward(cond, 1, &mut ws.gamma, &mut ws.scratch_t)?;
        lc.beta_head
            .forward(cond, 1, &mut ws.beta_c, &mut ws.scratch_t)?;
        lc.gate_head
            .forward(cond, 1, &mut ws.gate_c, &mut ws.scratch_t)?;
        // y = (1 + gamma) * y + beta
        for t in 0..n {
            for j in 0..d {
                ws.y[t * d + j] = (1.0 + ws.gamma[j]) * ws.y[t * d + j] + ws.beta_c[j];
            }
        }
        if let (Some(ag_lin), Some(down), Some(up)) =
            (&lc.adapter_gate, &lc.down_proj, &lc.up_proj)
        {
            ag_lin.forward(cond, 1, &mut ws.ag, &mut ws.scratch_t)?;
            down.linear(&ws.y[..n * d], n, None, &mut ws.down[..n * rank], &mut ws.scratch_t)?;
            for t in 0..n {
                for rr in 0..rank {
                    ws.down[t * rank + rr] *= ws.ag[rr];
                }
            }
            up.linear(&ws.down[..n * rank], n, None, &mut ws.up[..n * d], &mut ws.scratch_t)?;
            for idx in 0..n * d {
                ws.y[idx] += ws.up[idx];
            }
        }
        // gate = 1 + gate_head(cond)
        for g in ws.gate_c.iter_mut() {
            *g += 1.0;
        }
    }

    // mixer forward: ws.y -> ws.mix
    match &layer.mixer {
        Mixer::Mlp(m) => {
            let intermediate = ws.intermediate;
            m.up_proj.linear(
                &ws.y[..n * d],
                n,
                None,
                &mut ws.up_mlp[..n * intermediate],
                &mut ws.scratch_t,
            )?;
            relu2_inplace(&mut ws.up_mlp[..n * intermediate]);
            m.down_proj.linear(
                &ws.up_mlp[..n * intermediate],
                n,
                None,
                &mut ws.mix[..n * d],
                &mut ws.scratch_t,
            )?;
        }
        Mixer::Gqa(m) => {
            let kv_idx = layer
                .kv_index
                .ok_or_else(|| CoreError::Shape("GQA layer missing kv_index".into()))?;
            let q_width = ws.q_width;
            let kv_width = ws.kv_width;
            m.q_proj.linear(&ws.y[..n * d], n, None, &mut ws.q[..n * q_width], &mut ws.scratch_t)?;
            m.k_proj.linear(&ws.y[..n * d], n, None, &mut ws.k[..n * kv_width], &mut ws.scratch_t)?;
            m.v_proj.linear(&ws.y[..n * d], n, None, &mut ws.v[..n * kv_width], &mut ws.scratch_t)?;
            {
                let (tail_k, tail_v) = arena.kv_mut().incoming_mut(kv_idx)?;
                tail_k.copy_from_slice(&ws.k[..n * kv_width]);
                tail_v.copy_from_slice(&ws.v[..n * kv_width]);
            }
            let (pk, pv) = arena.kv().prefix(kv_idx)?;
            let (tk, tv) = arena.kv().incoming(kv_idx)?;
            gqa_attention_cached(
                &ws.q[..n * q_width],
                pk,
                pv,
                tk,
                tv,
                start,
                model.config.num_attention_heads,
                model.config.num_key_value_heads,
                model.config.head_dim,
                &mut ws.attn[..n * q_width],
                &mut ws.scores,
            )?;
            m.o_proj.linear(
                &ws.attn[..n * q_width],
                n,
                None,
                &mut ws.mix[..n * d],
                &mut ws.scratch_t,
            )?;
        }
        Mixer::Gdp(m) => {
            let gdp_idx = layer
                .gdp_index
                .ok_or_else(|| CoreError::Shape("GDP layer missing gdp_index".into()))?;
            gdp_forward(model, arena, ws, m, gdp_idx, n, reset_states)?;
        }
    }

    // optional exit gate: y = y * gate
    if conditioned {
        for idx in 0..n * d {
            ws.mix[idx] *= ws.gate_c[idx % d];
        }
    }

    // residual: stream += mix
    match stream {
        Stream::X => {
            for idx in 0..n * d {
                ws.x[idx] += ws.mix[idx];
            }
        }
        Stream::State => {
            for idx in 0..n * d {
                ws.state[idx] += ws.mix[idx];
            }
        }
    }
    Ok(())
}

/// Gated DeltaProduct mixer forward, matching `GatedDeltaProduct.forward`.
/// Writes the layer output to `ws.mix` `[n, d]`.
fn gdp_forward(
    model: &Dory2Model,
    arena: &mut HybridStateArena,
    ws: &mut Workspace,
    w: &GdpWeights,
    gdp_idx: usize,
    n: usize,
    reset_state: bool,
) -> Result<(), CoreError> {
    let cfg = &model.config;
    let dims = cfg.gdp_dims();
    let d = ws.d;
    let eps = cfg.rms_norm_eps;
    let r = ws.r;
    let width = cfg.linear_conv_kernel_dim;
    let (v_dim, k_dim, hv, groups) = (ws.v_dim, ws.k_dim, ws.hv, ws.groups);
    let (dk, dv) = (ws.dk, ws.dv);
    let channels = cfg.gdp_conv_channels();
    let c_virtual = n * r;

    if reset_state {
        // prefill: the reference re-runs the full sequence with a fresh state
        // on every mixer invocation
        arena.gdp_mut().state_mut(gdp_idx)?.fill(0.0);
        arena.gdp_mut().conv_mut(gdp_idx)?.fill(0.0);
    }

    // projections: vkq = cat([v_proj(x), k_proj(x), q_proj(x)])
    w.v_proj
        .linear(&ws.y[..n * d], n, None, &mut ws.v_in[..n * r * v_dim], &mut ws.scratch_t)?;
    w.k_proj
        .linear(&ws.y[..n * d], n, None, &mut ws.k_in[..n * r * k_dim], &mut ws.scratch_t)?;
    w.q_proj
        .linear(&ws.y[..n * d], n, None, &mut ws.q_in[..n * k_dim], &mut ws.scratch_t)?;

    // causal depthwise conv1d over the virtual channels, then SiLU.
    // The conv state is split into the v/k/q channel ranges.
    let hist = width - 1;
    let conv_state = arena.gdp_mut().conv_mut(gdp_idx)?;
    let (s_v, rest) = conv_state.split_at_mut(r * v_dim * hist);
    let (s_k, s_q) = rest.split_at_mut(r * k_dim * hist);
    causal_conv1d_depthwise(
        &ws.v_in[..n * r * v_dim],
        &w.conv1d_weight[..r * v_dim * width],
        n,
        r * v_dim,
        width,
        Some(s_v),
        &mut ws.v_out[..n * r * v_dim],
    )?;
    causal_conv1d_depthwise(
        &ws.k_in[..n * r * k_dim],
        &w.conv1d_weight[r * v_dim * width..(r * v_dim + r * k_dim) * width],
        n,
        r * k_dim,
        width,
        Some(s_k),
        &mut ws.k_out[..n * r * k_dim],
    )?;
    causal_conv1d_depthwise(
        &ws.q_in[..n * k_dim],
        &w.conv1d_weight[(r * v_dim + r * k_dim) * width..channels * width],
        n,
        k_dim,
        width,
        Some(s_q),
        &mut ws.q_out[..n * k_dim],
    )?;
    silu_inplace(&mut ws.v_out[..n * r * v_dim]);
    silu_inplace(&mut ws.k_out[..n * r * k_dim]);
    silu_inplace(&mut ws.q_out[..n * k_dim]);

    // l2 norm q,k (eps 1e-6); q scaled by dk^-0.5
    l2_norm_rows_inplace(&mut ws.k_out[..c_virtual * k_dim], dk, 1e-6);
    l2_norm_rows_inplace(&mut ws.q_out[..n * k_dim], dk, 1e-6);
    let q_scale = 1.0 / (dk as f32).sqrt();
    for v in &mut ws.q_out[..n * k_dim] {
        *v *= q_scale;
    }

    // beta = sigmoid(b_proj(x)) [n, r*hv] -> virtual [n*r, hv]
    w.b_proj
        .linear(&ws.y[..n * d], n, None, &mut ws.beta[..c_virtual * hv], &mut ws.scratch_t)?;
    sigmoid_inplace(&mut ws.beta[..c_virtual * hv]);

    // log decay on the first virtual step of each token:
    // g = -exp(A_log) * softplus(a_proj(x) + dt_bias)
    w.a_proj
        .linear(&ws.y[..n * d], n, None, &mut ws.a[..n * hv], &mut ws.scratch_t)?;
    ws.decay[..c_virtual * hv].fill(0.0);
    for t in 0..n {
        for h in 0..hv {
            let sp = softplus(ws.a[t * hv + h] + w.dt_bias[h]);
            ws.decay[t * r * hv + h] = -w.a_log[h].exp() * sp;
        }
    }

    // query only on the last virtual step of each token
    ws.q_exp[..c_virtual * k_dim].fill(0.0);
    for t in 0..n {
        let dst = (t * r + (r - 1)) * k_dim;
        ws.q_exp[dst..dst + k_dim].copy_from_slice(&ws.q_out[t * k_dim..(t + 1) * k_dim]);
    }

    // chunked gated delta rule over the virtual sequence, carrying state
    let chunk = ws.chunk;
    let state = arena.gdp_mut().state_mut(gdp_idx)?;
    let mut s = 0usize;
    while s < c_virtual {
        let c = chunk.min(c_virtual - s);
        gdp_chunk(
            &dims,
            &ws.q_exp[s * k_dim..(s + c) * k_dim],
            &ws.k_out[s * k_dim..(s + c) * k_dim],
            &ws.v_out[s * v_dim..(s + c) * v_dim],
            &ws.beta[s * hv..(s + c) * hv],
            &ws.decay[s * hv..(s + c) * hv],
            state,
            &mut ws.out_chunk[..groups * c * dv],
            c,
            &mut ws.gdp_scratch,
        )?;
        // keep only the last virtual step of each token: out[t] = out_virtual[t*r + r-1]
        for ci in 0..c {
            let vi = s + ci;
            if vi % r == r - 1 {
                let t = vi / r;
                for gm in 0..groups {
                    let src = gm * c * dv + ci * dv;
                    ws.out_token[t * v_dim + gm * dv..t * v_dim + (gm + 1) * dv]
                        .copy_from_slice(&ws.out_chunk[src..src + dv]);
                }
            }
        }
        s += c;
    }

    // y = out * silu(z_proj(x))
    w.z_proj
        .linear(&ws.y[..n * d], n, None, &mut ws.z[..n * v_dim], &mut ws.scratch_t)?;
    silu_inplace(&mut ws.z[..n * v_dim]);
    for idx in 0..n * v_dim {
        ws.out_token[idx] *= ws.z[idx];
    }

    // grouped RMSNorm over groups of (hv/hk) value heads, then out_proj
    rms_norm_grouped_inplace(
        &mut ws.out_token[..n * v_dim],
        n,
        dims.hk,
        groups / dims.hk * dv,
        &w.norm_weight,
        eps,
    )?;
    w.out_proj.linear(
        &ws.out_token[..n * v_dim],
        n,
        None,
        &mut ws.mix[..n * d],
        &mut ws.scratch_t,
    )?;
    Ok(())
}

/// `model.loop_conditioner`: build the `k` loop-step conditioning embeddings.
/// Writes `conds` `[k, c]` (runner-owned, disjoint from the workspace).
pub fn loop_conditioner_forward(
    model: &Dory2Model,
    ws: &mut Workspace,
    conds: &mut [f32],
    k: usize,
) -> Result<(), CoreError> {
    let c = ws.c;
    let half = c / 2;
    let lc = &model.loop_conditioner;
    let ln100 = 100.0f32.ln();
    for j in 0..half {
        ws.freqs[j] = (-ln100 * j as f32 / half as f32).exp();
    }
    for step in 0..k {
        let progress = (step + 1) as f32 / k as f32;
        let budget = k as f32 / model.config.loop_conditioning_max_loops as f32;
        // phases = stack([progress, budget])[..., None] * freqs * 100
        // flattened as [cos(progress), sin(progress), cos(budget), sin(budget)]
        for j in 0..half {
            let ph_p = progress * ws.freqs[j] * 100.0;
            let ph_b = budget * ws.freqs[j] * 100.0;
            ws.cond_in[j] = ph_p.cos();
            ws.cond_in[half + j] = ph_p.sin();
            ws.cond_in[2 * half + j] = ph_b.cos();
            ws.cond_in[3 * half + j] = ph_b.sin();
        }
        lc.mlp0
            .forward(&ws.cond_in[..2 * c], 1, &mut ws.h0, &mut ws.scratch_t)?;
        silu_inplace(&mut ws.h0[..c]);
        lc.mlp2.forward(
            &ws.h0[..c],
            1,
            &mut conds[step * c..(step + 1) * c],
            &mut ws.scratch_t,
        )?;
    }
    Ok(())
}

/// `LoopSeam.entry` for loop steps > 0. Writes the seam output to `ws.x`.
pub fn seam_entry(
    model: &Dory2Model,
    ws: &mut Workspace,
    cond: &[f32],
    n: usize,
) -> Result<(), CoreError> {
    let d = ws.d;
    let eps = model.config.rms_norm_eps;
    let seam = &model.loop_seam;
    // out = (1 + entry_gamma(c)) * entry_norm(loop_input) + entry_beta(c)
    rms_norm(
        &ws.loop_input[..n * d],
        n,
        d,
        &seam.entry_norm,
        eps,
        &mut ws.y[..n * d],
    )?;
    seam.entry_gamma
        .forward(cond, 1, &mut ws.gamma, &mut ws.scratch_t)?;
    seam.entry_beta
        .forward(cond, 1, &mut ws.beta_c, &mut ws.scratch_t)?;
    for t in 0..n {
        for j in 0..d {
            ws.x[t * d + j] = (1.0 + ws.gamma[j]) * ws.y[t * d + j] + ws.beta_c[j];
        }
    }
    if let Some(im) = &seam.input_mix {
        // out += input_mix(c) * initial
        im.forward(cond, 1, &mut ws.seam_mix, &mut ws.scratch_t)?;
        for t in 0..n {
            for j in 0..d {
                ws.x[t * d + j] += ws.seam_mix[j] * ws.initial[t * d + j];
            }
        }
    }
    Ok(())
}

/// `StateUpdate` + exit-gate state mixing for one loop step.
/// Updates `ws.state` in place.
pub fn state_update_step(
    model: &Dory2Model,
    ws: &mut Workspace,
    cond: &[f32],
    step: usize,
    n: usize,
) -> Result<(), CoreError> {
    let d = ws.d;
    let su = &model.state_update;
    // beta = sigmoid(proj(loop_input)) * softplus(base_alpha_raw)
    su.proj.forward(
        &ws.loop_input[..n * d],
        n,
        &mut ws.su_beta[..n * d],
        &mut ws.scratch_t,
    )?;
    sigmoid_inplace(&mut ws.su_beta[..n * d]);
    for j in 0..d {
        let b = softplus(su.base_alpha_raw[j]);
        for t in 0..n {
            ws.su_beta[t * d + j] *= b;
        }
    }
    // updated = state + beta * (x - state)
    for idx in 0..n * d {
        ws.updated[idx] = ws.state[idx] + ws.su_beta[idx] * (ws.x[idx] - ws.state[idx]);
    }
    // exit_gate = loop_seam.exit_gate(cond) + (1 if step == 0 else 0)
    model
        .loop_seam
        .exit_gate
        .forward(cond, 1, &mut ws.gate_c, &mut ws.scratch_t)?;
    if step == 0 {
        for g in ws.gate_c.iter_mut() {
            *g += 1.0;
        }
    }
    // state = state + exit_gate * (updated - state)
    for t in 0..n {
        for j in 0..d {
            ws.state[t * d + j] +=
                ws.gate_c[j] * (ws.updated[t * d + j] - ws.state[t * d + j]);
        }
    }
    Ok(())
}
