//! Gated DeltaProduct (GDP) kernels, ported from the reference
//! `chunk_gated_delta_rule` in `modeling_dory2.py`.
//!
//! The reference runs a *chunked* gated delta rule over a **virtual sequence**
//! of `n * r` steps (each token expanded into `r` householder steps; decay on
//! the first virtual step, query on the last). This module implements that
//! exact chunked algorithm:
//!
//! ```text
//! per chunk of C virtual steps, per (key-head, value-group) pair:
//!   cum   = cumsum(decay)
//!   pair[i,j]   = exp(cum_i - cum_j)     (i >= j, else 0)
//!   ut[i,j]     = beta_i (k_i . k_j) pair[i,j]        (strictly lower used)
//!   intra[i,j]  = (q_i . k_j) pair[i,j]               (j <= i)
//!   forward substitution (unit lower triangular solve, diagonal = 1):
//!     N_i = beta_i v_i - sum_{j<i} ut[i,j] N_j
//!     K_i = beta_i k_i e^{cum_i} - sum_{j<i} ut[i,j] K_j
//!   with carried state S [dk, dv]:
//!     nv_i    = N_i - K_i @ S
//!     out_i   = q_i e^{cum_i} @ S + sum_{j<=i} intra[i,j] nv_j
//!     S      <- S e^{cum_last} + sum_i (k_i e^{cum_last-cum_i}) outer nv_i
//! ```
//!
//! Chunking is mathematically transparent: decoding one token = one chunk of
//! `r` virtual steps with the carried state, which is exactly equivalent to
//! the reference's fixed-size chunking up to `f32` summation order.

use crate::matmul::dot_f32;
use crate::KernelError;
use rayon::prelude::*;

/// GDP geometry derived from the model config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpDims {
    /// number of key heads (`linear_num_key_heads`)
    pub hk: usize,
    /// value groups per key head (`linear_num_value_heads / linear_num_key_heads`)
    pub ng: usize,
    /// key head dim (`linear_key_head_dim`)
    pub dk: usize,
    /// value head dim (`linear_value_head_dim`)
    pub dv: usize,
}

impl GdpDims {
    /// total value heads `hv = hk * ng`
    pub fn hv(&self) -> usize {
        self.hk * self.ng
    }
    /// total groups `hk * ng`
    pub fn groups(&self) -> usize {
        self.hk * self.ng
    }
}

/// Pre-allocated workspaces for [`gdp_chunk`]. Allocated once per runner;
/// the chunk kernel itself performs no heap allocations.
#[derive(Debug, Clone)]
pub struct GdpScratch {
    max_chunk: usize,
    cum: Vec<f32>,
    ut: Vec<f32>,
    intra: Vec<f32>,
    nv: Vec<f32>,
    kcd: Vec<f32>,
}

impl GdpScratch {
    /// Allocate scratch for chunks up to `max_chunk` virtual steps.
    pub fn new(dims: GdpDims, max_chunk: usize) -> Self {
        let groups = dims.groups();
        let (dk, dv) = (dims.dk, dims.dv);
        Self {
            max_chunk,
            cum: vec![0.0; groups * max_chunk],
            ut: vec![0.0; groups * max_chunk * max_chunk],
            intra: vec![0.0; groups * max_chunk * max_chunk],
            nv: vec![0.0; groups * max_chunk * dv],
            kcd: vec![0.0; groups * max_chunk * dk],
        }
    }

    /// chunk capacity in virtual steps
    pub fn max_chunk(&self) -> usize {
        self.max_chunk
    }
}

/// Run one chunk of the gated delta rule.
///
/// - `q`: `[c, hk, dk]` (zero except query steps)
/// - `k`: `[c, hk, dk]` (l2-normalized)
/// - `v`: `[c, hk, ng, dv]`
/// - `beta`: `[c, hk, ng]`
/// - `decay`: `[c, hk, ng]` log-decay (<= 0; zero means no decay)
/// - `state`: `[groups, dk, dv]` carried across chunks, updated in place
/// - `out`: `[groups, c, dv]` (group-major), written per group
/// - `c`: chunk length in virtual steps (`<= scratch.max_chunk()`)
#[allow(clippy::too_many_arguments)]
pub fn gdp_chunk(
    dims: &GdpDims,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    decay: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    c: usize,
    scratch: &mut GdpScratch,
) -> Result<(), KernelError> {
    let (hk, ng, dk, dv) = (dims.hk, dims.ng, dims.dk, dims.dv);
    let groups = dims.groups();
    if c == 0 || c > scratch.max_chunk {
        return Err(KernelError::InvalidArgument(format!(
            "gdp_chunk: chunk length {c} exceeds scratch capacity {}",
            scratch.max_chunk
        )));
    }
    let expected = |name: &str, got: usize, want: usize| {
        if got != want {
            Err(KernelError::ShapeMismatch(format!(
                "gdp_chunk {name}: got {got}, expected {want}"
            )))
        } else {
            Ok(())
        }
    };
    expected("q", q.len(), c * hk * dk)?;
    expected("k", k.len(), c * hk * dk)?;
    expected("v", v.len(), c * groups * dv)?;
    expected("beta", beta.len(), c * groups)?;
    expected("decay", decay.len(), c * groups)?;
    expected("state", state.len(), groups * dk * dv)?;
    expected("out", out.len(), c * groups * dv)?;

    let cc = c * c;
    let GdpScratch {
        cum,
        ut,
        intra,
        nv,
        kcd,
        ..
    } = &mut *scratch;
    cum.par_chunks_mut(c)
        .zip(ut.par_chunks_mut(cc))
        .zip(intra.par_chunks_mut(cc))
        .zip(nv.par_chunks_mut(c * dv))
        .zip(kcd.par_chunks_mut(c * dk))
        .zip(state.par_chunks_mut(dk * dv))
        .zip(out.par_chunks_mut(c * dv))
        .enumerate()
        .for_each(|(gm, ((((((cum, ut), intra), nv), kcd), st), out_g))| {
            let h = gm / ng;
            let k_row = |ci: usize| &k[(ci * hk + h) * dk..(ci * hk + h + 1) * dk];
            let q_row = |ci: usize| &q[(ci * hk + h) * dk..(ci * hk + h + 1) * dk];
            let beta_i = |ci: usize| beta[ci * groups + gm];

            // 1. cumulative log-decay within the chunk
            let mut run = 0.0f32;
            for ci in 0..c {
                run += decay[ci * groups + gm];
                cum[ci] = run;
            }

            // 2. pairwise decay-weighted Gram matrices
            for ci in 0..c {
                let k_i = k_row(ci);
                let q_i = q_row(ci);
                let b_i = beta_i(ci);
                for cj in 0..=ci {
                    let pair = (cum[ci] - cum[cj]).exp();
                    let k_j = k_row(cj);
                    ut[ci * c + cj] = if ci > cj {
                        b_i * dot_f32(k_i, k_j) * pair
                    } else {
                        0.0 // diagonal unused (unit triangular solve)
                    };
                    intra[ci * c + cj] = dot_f32(q_i, k_j) * pair;
                }
            }

            // 3. unit lower-triangular forward substitution for N and K
            for ci in 0..c {
                let b_i = beta_i(ci);
                let v_i = &v[(ci * groups + gm) * dv..(ci * groups + gm + 1) * dv];
                for d in 0..dv {
                    nv[ci * dv + d] = b_i * v_i[d];
                }
                for cj in 0..ci {
                    let u = ut[ci * c + cj];
                    for d in 0..dv {
                        nv[ci * dv + d] -= u * nv[cj * dv + d];
                    }
                }
                let k_i = k_row(ci);
                let ec = cum[ci].exp();
                for d in 0..dk {
                    kcd[ci * dk + d] = b_i * k_i[d] * ec;
                }
                for cj in 0..ci {
                    let u = ut[ci * c + cj];
                    for d in 0..dk {
                        kcd[ci * dk + d] -= u * kcd[cj * dk + d];
                    }
                }
            }

            // 4. nv = N - K @ S (in place)
            for ci in 0..c {
                let kci = &kcd[ci * dk..(ci + 1) * dk];
                for dvo in 0..dv {
                    let mut acc = nv[ci * dv + dvo];
                    for dk in 0..dk {
                        acc -= kci[dk] * st[dk * dv + dvo];
                    }
                    nv[ci * dv + dvo] = acc;
                }
            }

            // 5. out = q e^{cum} @ S + intra @ nv   (group-major [c, dv])
            for ci in 0..c {
                let q_i = q_row(ci);
                let ec = cum[ci].exp();
                for dvo in 0..dv {
                    let mut inter = 0.0f32;
                    for dk in 0..dk {
                        inter += q_i[dk] * ec * st[dk * dv + dvo];
                    }
                    let mut acc = inter;
                    for cj in 0..=ci {
                        acc += intra[ci * c + cj] * nv[cj * dv + dvo];
                    }
                    out_g[ci * dv + dvo] = acc;
                }
            }

            // 6. state update: S <- S e^{cum_last} + sum_i k_post_i outer nv_i
            let cum_last = cum[c - 1];
            let chunk_dec = cum_last.exp();
            for s in st.iter_mut() {
                *s *= chunk_dec;
            }
            for ci in 0..c {
                let k_i = k_row(ci);
                let ep = (cum_last - cum[ci]).exp();
                for dk in 0..dk {
                    let kp = k_i[dk] * ep;
                    for dvo in 0..dv {
                        st[dk * dv + dvo] += kp * nv[ci * dv + dvo];
                    }
                }
            }
        });
    Ok(())
}

/// Causal depthwise conv1d over the time axis, matching the reference:
/// left-pad `width - 1`, then `out[t,c] = sum_w W[c,w] * padded[t+w,c]`.
///
/// - `input`: `[rows, channels]`
/// - `weight`: `[channels, width]`
/// - `state`: optional `[channels, width-1]` history (oldest first), updated
///   in place to the newest `width - 1` inputs. Required for streaming decode;
///   when `None`, the left pad is zeros (reference prefill behaviour).
/// - `out`: `[rows, channels]`
pub fn causal_conv1d_depthwise(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    channels: usize,
    width: usize,
    state: Option<&mut [f32]>,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if width == 0 || channels == 0 || input.len() != rows * channels || out.len() != rows * channels
    {
        return Err(KernelError::ShapeMismatch(
            "causal_conv1d_depthwise: bad input/out shape".into(),
        ));
    }
    if weight.len() != channels * width {
        return Err(KernelError::ShapeMismatch(
            "causal_conv1d_depthwise: bad weight shape".into(),
        ));
    }
    let hist = width - 1;
    if let Some(ref s) = state {
        if s.len() != channels * hist {
            return Err(KernelError::ShapeMismatch(
                "causal_conv1d_depthwise: bad state shape".into(),
            ));
        }
    }
    let get = |t: isize, c: usize, state: Option<&[f32]>| -> f32 {
        if t >= 0 {
            input[(t as usize) * channels + c]
        } else if let Some(s) = state {
            // negative index: read from history (oldest first)
            let idx = t + hist as isize;
            debug_assert!(idx >= 0);
            s[c * hist + idx as usize]
        } else {
            // no history: zero left-padding, as in the reference prefill
            0.0
        }
    };
    for t in 0..rows {
        for c in 0..channels {
            let w_row = &weight[c * width..(c + 1) * width];
            let mut acc = 0.0;
            for (w, &wv) in w_row.iter().enumerate() {
                acc += wv * get(t as isize + w as isize - hist as isize, c, state.as_deref());
            }
            out[t * channels + c] = acc;
        }
    }
    // update history with the newest `hist` inputs
    if let Some(s) = state {
        if hist > 0 {
            if rows >= hist {
                let src = &input[(rows - hist) * channels..rows * channels];
                for c in 0..channels {
                    for j in 0..hist {
                        s[c * hist + j] = src[j * channels + c];
                    }
                }
            } else {
                // shift old history left by `rows`, append new inputs
                for c in 0..channels {
                    for j in 0..hist - rows {
                        s[c * hist + j] = s[c * hist + j + rows];
                    }
                    for j in 0..rows {
                        s[c * hist + (hist - rows) + j] = input[j * channels + c];
                    }
                }
            }
        }
    }
    Ok(())
}

/// L2-normalize each row: `x * rsqrt(sum(x^2) + eps)` (reference eps = 1e-6).
pub fn l2_norm_rows_inplace(x: &mut [f32], dim: usize, eps: f32) {
    for row in x.chunks_mut(dim) {
        let ss: f32 = row.iter().map(|&v| v * v).sum();
        let rsqrt = 1.0 / (ss + eps).sqrt();
        for v in row.iter_mut() {
            *v *= rsqrt;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent sequential oracle for the gated delta rule:
    /// ```text
    /// S_i = S_{i-1} e^{g_i} + beta_i k_i (v_i - k_i^T (S_{i-1} e^{g_i}))^T
    /// out_i = q_i @ S_i
    /// ```
    /// Derived independently from the one-step (C=1) case of the chunked
    /// equations; used here to cross-validate `gdp_chunk`.
    /// Returns `out` in `[c, groups, dv]` layout.
    #[allow(clippy::too_many_arguments)]
    fn sequential_oracle(
        dims: &GdpDims,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: &[f32],
        decay: &[f32],
        state_init: &[f32],
        c: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (hk, ng, dk, dv) = (dims.hk, dims.ng, dims.dk, dims.dv);
        let groups = dims.groups();
        let mut st = state_init.to_vec();
        let mut out = vec![0.0f32; c * groups * dv];
        for ci in 0..c {
            for gm in 0..groups {
                let h = gm / ng;
                let g = decay[ci * groups + gm].exp();
                let b = beta[ci * groups + gm];
                let k_i = &k[(ci * hk + h) * dk..(ci * hk + h + 1) * dk];
                let q_i = &q[(ci * hk + h) * dk..(ci * hk + h + 1) * dk];
                let v_i = &v[(ci * groups + gm) * dv..(ci * groups + gm + 1) * dv];
                let st_g = &mut st[gm * dk * dv..(gm + 1) * dk * dv];
                for s in st_g.iter_mut() {
                    *s *= g;
                }
                let mut delta = vec![0.0f32; dv];
                for dvo in 0..dv {
                    let mut acc = v_i[dvo];
                    for dk in 0..dk {
                        acc -= k_i[dk] * st_g[dk * dv + dvo];
                    }
                    delta[dvo] = acc;
                }
                for dk in 0..dk {
                    for dvo in 0..dv {
                        st_g[dk * dv + dvo] += b * k_i[dk] * delta[dvo];
                    }
                }
                for dvo in 0..dv {
                    let mut acc = 0.0;
                    for dk in 0..dk {
                        acc += q_i[dk] * st_g[dk * dv + dvo];
                    }
                    out[(ci * groups + gm) * dv + dvo] = acc;
                }
            }
        }
        (out, st)
    }

    type TestInputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

    fn make_inputs(dims: &GdpDims, c: usize, seed0: u32) -> TestInputs {
        let groups = dims.groups();
        let mut seed = seed0;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let q = (0..c * dims.hk * dims.dk).map(|_| rand()).collect();
        let k = (0..c * dims.hk * dims.dk).map(|_| rand()).collect();
        let v = (0..c * groups * dims.dv).map(|_| rand()).collect();
        let beta = (0..c * groups).map(|_| rand() * 0.5 + 0.5).collect();
        let decay = (0..c * groups).map(|_| -rand().abs()).collect();
        let state_init = (0..groups * dims.dk * dims.dv).map(|_| rand()).collect();
        (q, k, v, beta, decay, state_init)
    }

    #[test]
    fn chunk_matches_sequential_oracle() {
        let dims = GdpDims {
            hk: 2,
            ng: 2,
            dk: 3,
            dv: 2,
        };
        let groups = dims.groups();
        let c = 5usize;
        let (q, k, v, beta, decay, state_init) = make_inputs(&dims, c, 0x12345678);

        let (out_expected, state_expected) =
            sequential_oracle(&dims, &q, &k, &v, &beta, &decay, &state_init, c);

        let mut state = state_init.clone();
        // group-major out [groups, c, dv]
        let mut out = vec![0.0f32; c * groups * dims.dv];
        let mut scratch = GdpScratch::new(dims, c);
        gdp_chunk(
            &dims, &q, &k, &v, &beta, &decay, &mut state, &mut out, c, &mut scratch,
        )
        .unwrap();

        for gm in 0..groups {
            for ci in 0..c {
                for dvo in 0..dims.dv {
                    let got = out[gm * c * dims.dv + ci * dims.dv + dvo];
                    let want = out_expected[(ci * groups + gm) * dims.dv + dvo];
                    assert!((got - want).abs() < 2e-4, "out gm={gm} ci={ci}: {got} vs {want}");
                }
            }
        }
        for (a, b) in state.iter().zip(state_expected.iter()) {
            assert!((a - b).abs() < 2e-4, "state {a} vs {b}");
        }
    }

    #[test]
    fn chunked_two_calls_equals_single_call() {
        // Chunking transparency: splitting the virtual sequence into two
        // chunks with carried state must equal one chunk over all steps.
        let dims = GdpDims {
            hk: 1,
            ng: 2,
            dk: 2,
            dv: 2,
        };
        let groups = dims.groups();
        let c = 4usize;
        let (q, k, v, beta, decay, state_init) = make_inputs(&dims, c, 0xABCDEF01);

        let mut state_full = state_init.clone();
        let mut out_full = vec![0.0f32; c * groups * dims.dv]; // [groups, c, dv]
        let mut scratch = GdpScratch::new(dims, c);
        gdp_chunk(
            &dims,
            &q,
            &k,
            &v,
            &beta,
            &decay,
            &mut state_full,
            &mut out_full,
            c,
            &mut scratch,
        )
        .unwrap();

        let split = 2usize;
        let mut state_split = state_init.clone();
        let mut out_first = vec![0.0f32; split * groups * dims.dv]; // [groups, split, dv]
        gdp_chunk(
            &dims,
            &q[..split * dims.hk * dims.dk],
            &k[..split * dims.hk * dims.dk],
            &v[..split * groups * dims.dv],
            &beta[..split * groups],
            &decay[..split * groups],
            &mut state_split,
            &mut out_first,
            split,
            &mut scratch,
        )
        .unwrap();
        let mut out_tail = vec![0.0f32; (c - split) * groups * dims.dv]; // [groups, c-split, dv]
        gdp_chunk(
            &dims,
            &q[split * dims.hk * dims.dk..],
            &k[split * dims.hk * dims.dk..],
            &v[split * groups * dims.dv..],
            &beta[split * groups..],
            &decay[split * groups..],
            &mut state_split,
            &mut out_tail,
            c - split,
            &mut scratch,
        )
        .unwrap();

        // assemble group-major [groups, c, dv]
        let mut out_split = vec![0.0f32; c * groups * dims.dv];
        for gm in 0..groups {
            out_split[gm * c * dims.dv..gm * c * dims.dv + split * dims.dv]
                .copy_from_slice(&out_first[gm * split * dims.dv..(gm + 1) * split * dims.dv]);
            out_split[gm * c * dims.dv + split * dims.dv..(gm + 1) * c * dims.dv]
                .copy_from_slice(
                    &out_tail[gm * (c - split) * dims.dv..(gm + 1) * (c - split) * dims.dv],
                );
        }

        for (a, b) in out_full.iter().zip(out_split.iter()) {
            assert!((a - b).abs() < 2e-4, "out {a} vs {b}");
        }
        for (a, b) in state_full.iter().zip(state_split.iter()) {
            assert!((a - b).abs() < 2e-4, "state {a} vs {b}");
        }
    }

    #[test]
    fn conv1d_causal_matches_naive() {
        // rows=3, channels=2, width=3, with history state
        let input = [1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0];
        let weight = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [channels=2, width=3]
        let mut state = [-1.0f32, -2.0, -10.0, -20.0]; // [channels=2, hist=2]
        let mut out = [0.0f32; 6];
        causal_conv1d_depthwise(&input, &weight, 3, 2, 3, Some(&mut state), &mut out).unwrap();
        // channel 0: padded = [-1, -2, 1, 2, 3], W=[1,2,3]
        assert!((out[0] - -2.0).abs() < 1e-6); // 1*(-1)+2*(-2)+3*1
        assert!((out[2] - 6.0).abs() < 1e-6); // 1*(-2)+2*1+3*2
        assert!((out[4] - 14.0).abs() < 1e-6); // 1*1+2*2+3*3
        // channel 1: padded = [-10, -20, 10, 20, 30], W=[4,5,6]
        assert!((out[1] - -80.0).abs() < 1e-6); // 4*(-10)+5*(-20)+6*10
        assert!((out[3] - 90.0).abs() < 1e-6); // 4*(-20)+5*10+6*20
        assert!((out[5] - 320.0).abs() < 1e-6); // 4*10+5*20+6*30
        // new history = last 2 inputs per channel
        assert_eq!(state, [2.0, 3.0, 20.0, 30.0]);
    }

    #[test]
    fn conv1d_zero_pad_without_state() {
        let input = [1.0f32, 2.0, 3.0];
        let weight = [1.0f32, 1.0, 1.0]; // channels=1, width=3
        let mut out = [0.0f32; 3];
        causal_conv1d_depthwise(&input, &weight, 3, 1, 3, None, &mut out).unwrap();
        assert_eq!(out, [1.0, 3.0, 6.0]); // [1], [1+2], [1+2+3] with zero left pad
    }
}
