//! Linear algebra kernels: `y = x @ W^T (+ b)` for `f32` activations and
//! `f32`/`BF16` weights, matching `torch.nn.Linear(bias=...)` semantics.
//!
//! Shapes:
//! - `x`: `[rows, in_features]` row-major `f32`
//! - `w`: `[out_features, in_features]` row-major (`f32` or BF16 `u16`)
//! - `out`: `[rows, out_features]` row-major `f32`
//! - `scratch_t`: `[out_features, rows]` feature-major workspace, used only
//!   for large batched matmuls (rows > 1) so that parallelism can be scoped
//!   over disjoint output slices without allocation or `unsafe`.
//!
//! None of these kernels allocate.

use crate::{bf16_to_f32, KernelError};
use rayon::prelude::*;

/// Dot product of an `f32` slice and a BF16 slice (exact BF16 -> f32 conversion).
#[inline]
pub fn dot_f32_bf16(a: &[f32], b: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= a.len() {
        acc0 += a[i] * bf16_to_f32(b[i]);
        acc1 += a[i + 1] * bf16_to_f32(b[i + 1]);
        acc2 += a[i + 2] * bf16_to_f32(b[i + 2]);
        acc3 += a[i + 3] * bf16_to_f32(b[i + 3]);
        i += 4;
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while i < a.len() {
        acc += a[i] * bf16_to_f32(b[i]);
        i += 1;
    }
    acc
}

/// Dot product of two `f32` slices.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= a.len() {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    while i < a.len() {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// Minimum number of output elements before parallelism kicks in.
const PARALLEL_THRESHOLD: usize = 1 << 15;

/// Transpose `[rows, cols]` -> `[cols, rows]` (out must be `[cols, rows]`).
pub fn transpose_f32(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) -> Result<(), KernelError> {
    if src.len() != rows * cols || dst.len() != rows * cols {
        return Err(KernelError::ShapeMismatch("transpose_f32: bad shapes".into()));
    }
    // dst is [cols, rows]; parallelize over disjoint destination row blocks
    let block = (cols / (rayon::current_num_threads().max(1) * 4)).max(1);
    dst.par_chunks_mut(block * rows).enumerate().for_each(|(b, dst_blk)| {
        let c0 = b * block;
        for (ci, dst_row) in dst_blk.chunks_mut(rows).enumerate() {
            let c = c0 + ci;
            if c >= cols {
                break;
            }
            for t in 0..rows {
                dst_row[t] = src[t * cols + c];
            }
        }
    });
    Ok(())
}

struct LinearArgs {
    rows: usize,
    in_features: usize,
    out_features: usize,
}

fn check_linear(
    x_len: usize,
    out_len: usize,
    w_len: usize,
    bias_len: Option<usize>,
    args: &LinearArgs,
) -> Result<(), KernelError> {
    if args.out_features == 0 || !w_len.is_multiple_of(args.out_features) {
        return Err(KernelError::ShapeMismatch(format!(
            "weight len {w_len} is not divisible by out_features {}",
            args.out_features
        )));
    }
    if w_len / args.out_features != args.in_features {
        return Err(KernelError::ShapeMismatch(format!(
            "weight shape mismatch: {w_len} elements, expected {} x {}",
            args.out_features, args.in_features
        )));
    }
    if x_len != args.rows * args.in_features {
        return Err(KernelError::ShapeMismatch(format!(
            "x has {x_len} elements, expected {} * {}",
            args.rows, args.in_features
        )));
    }
    if out_len != args.rows * args.out_features {
        return Err(KernelError::ShapeMismatch(format!(
            "out has {out_len} elements, expected {} * {}",
            args.rows, args.out_features
        )));
    }
    if let Some(bl) = bias_len {
        if bl != args.out_features {
            return Err(KernelError::ShapeMismatch("bias shape mismatch".into()));
        }
    }
    Ok(())
}

/// Number of feature blocks to use for parallelism.
fn feature_block(out_features: usize) -> usize {
    let n_threads = rayon::current_num_threads().max(1);
    (out_features / (n_threads * 4)).max(1)
}

/// `out = x @ w^T + bias` with a BF16 weight matrix.
///
/// `w` is `[out_features, in_features]` in BF16 bits; `bias` is optional
/// `[out_features]` `f32`. `scratch_t` must have `out_features * rows` elements
/// when `rows > 1` and the workload is large; it may be empty otherwise.
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16(
    x: &[f32],
    rows: usize,
    w: &[u16],
    out_features: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    scratch_t: &mut [f32],
) -> Result<(), KernelError> {
    let in_features = w.len().checked_div(out_features).unwrap_or(0);
    let args = LinearArgs {
        rows,
        in_features,
        out_features,
    };
    check_linear(x.len(), out.len(), w.len(), bias.map(|b| b.len()), &args)?;

    if rows * out_features < PARALLEL_THRESHOLD {
        // sequential direct path, no scratch needed
        for of in 0..out_features {
            let w_row = &w[of * in_features..(of + 1) * in_features];
            let b = bias.map(|bb| bb[of]);
            for t in 0..rows {
                let mut acc =
                    dot_f32_bf16(&x[t * in_features..(t + 1) * in_features], w_row);
                if let Some(bb) = b {
                    acc += bb;
                }
                out[t * out_features + of] = acc;
            }
        }
        return Ok(());
    }

    let block = feature_block(out_features);
    if rows == 1 {
        // output is contiguous per feature block
        out.par_chunks_mut(block).enumerate().for_each(|(b0, out_blk)| {
            for (i, o) in out_blk.iter_mut().enumerate() {
                let of = b0 * block + i;
                let w_row = &w[of * in_features..(of + 1) * in_features];
                let mut acc = dot_f32_bf16(x, w_row);
                if let Some(bb) = bias {
                    acc += bb[of];
                }
                *o = acc;
            }
        });
        return Ok(());
    }

    if scratch_t.len() < out_features * rows {
        return Err(KernelError::ScratchTooSmall {
            need: out_features * rows,
            have: scratch_t.len(),
        });
    }
    let scratch = &mut scratch_t[..out_features * rows];
    // feature-major compute into scratch_t, then transpose to row-major out
    scratch.par_chunks_mut(block * rows).enumerate().for_each(|(b0, buf)| {
        for (i, out_row) in buf.chunks_mut(rows).enumerate() {
            let of = b0 * block + i;
            if of >= out_features {
                break;
            }
            let w_row = &w[of * in_features..(of + 1) * in_features];
            let b = bias.map(|bb| bb[of]);
            for t in 0..rows {
                let mut acc =
                    dot_f32_bf16(&x[t * in_features..(t + 1) * in_features], w_row);
                if let Some(bb) = b {
                    acc += bb;
                }
                out_row[t] = acc;
            }
        }
    });
    transpose_f32(scratch, out, out_features, rows)?;
    Ok(())
}

/// `out = x @ w^T + bias` with an `f32` weight matrix. See [`linear_bf16`].
#[allow(clippy::too_many_arguments)]
pub fn linear_f32(
    x: &[f32],
    rows: usize,
    w: &[f32],
    out_features: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    scratch_t: &mut [f32],
) -> Result<(), KernelError> {
    let in_features = w.len().checked_div(out_features).unwrap_or(0);
    let args = LinearArgs {
        rows,
        in_features,
        out_features,
    };
    check_linear(x.len(), out.len(), w.len(), bias.map(|b| b.len()), &args)?;

    if rows * out_features < PARALLEL_THRESHOLD {
        for of in 0..out_features {
            let w_row = &w[of * in_features..(of + 1) * in_features];
            let b = bias.map(|bb| bb[of]);
            for t in 0..rows {
                let mut acc = dot_f32(&x[t * in_features..(t + 1) * in_features], w_row);
                if let Some(bb) = b {
                    acc += bb;
                }
                out[t * out_features + of] = acc;
            }
        }
        return Ok(());
    }

    let block = feature_block(out_features);
    if rows == 1 {
        out.par_chunks_mut(block).enumerate().for_each(|(b0, out_blk)| {
            for (i, o) in out_blk.iter_mut().enumerate() {
                let of = b0 * block + i;
                let w_row = &w[of * in_features..(of + 1) * in_features];
                let mut acc = dot_f32(x, w_row);
                if let Some(bb) = bias {
                    acc += bb[of];
                }
                *o = acc;
            }
        });
        return Ok(());
    }

    if scratch_t.len() < out_features * rows {
        return Err(KernelError::ScratchTooSmall {
            need: out_features * rows,
            have: scratch_t.len(),
        });
    }
    let scratch = &mut scratch_t[..out_features * rows];
    scratch.par_chunks_mut(block * rows).enumerate().for_each(|(b0, buf)| {
        for (i, out_row) in buf.chunks_mut(rows).enumerate() {
            let of = b0 * block + i;
            if of >= out_features {
                break;
            }
            let w_row = &w[of * in_features..(of + 1) * in_features];
            let b = bias.map(|bb| bb[of]);
            for t in 0..rows {
                let mut acc = dot_f32(&x[t * in_features..(t + 1) * in_features], w_row);
                if let Some(bb) = b {
                    acc += bb;
                }
                out_row[t] = acc;
            }
        }
    });
    transpose_f32(scratch, out, out_features, rows)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32_to_bf16;

    #[test]
    fn linear_matches_naive() {
        let x = [1.0f32, 2.0, 3.0, -1.0, 0.5, 0.25];
        let w_f32 = [
            0.5f32, -1.0, 2.0, 1.0, 1.0, 1.0, 0.0, -2.0, 0.5, 3.0, 0.0, -1.0,
        ];
        let w: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let bias = [0.1f32, -0.2, 0.3, -0.4];
        let mut out = [0.0f32; 8];
        linear_bf16(&x, 2, &w, 4, Some(&bias), &mut out, &mut []).unwrap();
        for t in 0..2 {
            for o in 0..4 {
                let mut expect = bias[o];
                for i in 0..3 {
                    expect += x[t * 3 + i] * w_f32[o * 3 + i];
                }
                assert!((out[t * 4 + o] - expect).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn linear_large_batched_matches_naive() {
        // force the parallel scratch_t + transpose path (> PARALLEL_THRESHOLD)
        let rows = 300usize;
        let in_features = 64usize;
        let out_features = 200usize; // 300*200 = 60000 >= 32768
        let mut seed = 7u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let x: Vec<f32> = (0..rows * in_features).map(|_| rand()).collect();
        let w_f32: Vec<f32> = (0..out_features * in_features).map(|_| rand()).collect();
        let w: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let bias: Vec<f32> = (0..out_features).map(|_| rand()).collect();
        let mut out = vec![0.0f32; rows * out_features];
        let mut scratch_t = vec![0.0f32; out_features * rows];
        linear_bf16(
            &x,
            rows,
            &w,
            out_features,
            Some(&bias),
            &mut out,
            &mut scratch_t,
        )
        .unwrap();
        // spot check several entries against the naive computation
        for &(t, of) in &[(0usize, 0usize), (17, 63), (299, 199), (100, 5)] {
            let mut expect = bias[of];
            for i in 0..in_features {
                expect += x[t * in_features + i] * crate::bf16_to_f32(w[of * in_features + i]);
            }
            let got = out[t * out_features + of];
            assert!((got - expect).abs() < 2e-3, "({t},{of}): {got} vs {expect}");
        }
    }

    #[test]
    fn linear_rows_one_parallel() {
        let rows = 1usize;
        let in_features = 128usize;
        let out_features = 40000usize; // >= threshold with rows=1
        let x: Vec<f32> = (0..in_features).map(|i| (i % 11) as f32 * 0.1).collect();
        let w_f32: Vec<f32> = (0..out_features * in_features)
            .map(|i| (i % 13) as f32 * 0.01)
            .collect();
        let w: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let mut out = vec![0.0f32; out_features];
        linear_bf16(&x, rows, &w, out_features, None, &mut out, &mut []).unwrap();
        for of in [0usize, 1, 12345, out_features - 1] {
            let mut expect = 0.0;
            for i in 0..in_features {
                expect += x[i] * crate::bf16_to_f32(w[of * in_features + i]);
            }
            assert!((out[of] - expect).abs() < 1e-3);
        }
    }

    #[test]
    fn linear_f32_matches_naive() {
        let x = [1.0f32, 2.0, 3.0];
        let w = [0.5f32, -1.0, 2.0, 1.0, 1.0, 1.0];
        let mut out = [0.0f32; 2];
        linear_f32(&x, 1, &w, 2, None, &mut out, &mut []).unwrap();
        assert!((out[0] - 4.5).abs() < 1e-6); // 0.5*1 - 1*2 + 2*3
        assert!((out[1] - 6.0).abs() < 1e-6); // 1 + 2 + 3
    }
}
