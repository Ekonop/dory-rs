//! Symmetric per-group INT4 weight quantization and linear kernel.
//!
//! ## Format (Q4_0-style offset-binary)
//!
//! Each 2D weight matrix `[out_features, in_features]` (row-major) is split
//! along `in_features` into contiguous groups of `group_size` elements
//! (default [`DEFAULT_INT4_GROUP_SIZE`] = 128; the last group is shorter if
//! `in_features` is not divisible by `group_size`).
//!
//! For each group:
//! - Compute `max_pos = max(0, max(w))` and `max_neg = max(0, -min(w))`.
//! - `scale = max(max_pos / 7.0, max_neg / 8.0)`.
//!   This uses the full signed `[-8, 7]` integer range symmetrically around 0
//!   with no zero-point tensor: `+max_pos` maps to `+7` and `-max_neg` maps to
//!   `-8` (strictly tighter than `max_abs / 7.0` whenever a group's negative
//!   extreme exceeds `7/8` of its positive extreme).
//! - For an all-zero group, `scale = 0.0` and all quantized values are `0`.
//! - Each element is quantized to `q = round(w / scale).clamp(-8, 7)` and
//!   stored as an unsigned 4-bit nibble `u = (q + 8) as u8` in `0..=15`.
//!
//! ## Packing
//!
//! - Eight consecutive nibbles along `in_features` are packed into one
//!   little-endian `u32` word (nibble `j` at bits `4 * j .. 4 * j + 4`).
//!   Each row occupies `words_per_row = in_features.div_ceil(8)` `u32` words;
//!   unused trailing nibbles in the final word of a row are zero.
//! - Scales are stored as `f32` in row-major `[out_features, groups_per_row]`
//!   order, where `groups_per_row = in_features.div_ceil(group_size)`.
//! - Total storage is `4.0 + 32.0 / group_size` bits per weight (4.25 bpw at
//!   `group_size = 128`, vs 16 bpw for BF16 — a 3.76x reduction).
//! - `group_size` must be a non-zero multiple of 8 so every packed `u32` word
//!   belongs strictly to a single group.
//!
//! ## Why symmetric over asymmetric
//!
//! LLM linear weights are tightly zero-centered; per-group symmetric INT4
//! matches asymmetric accuracy at `group_size = 128` while eliminating the
//! per-group zero-point tensor (smaller memory bandwidth footprint and fewer
//! ALU ops in the WGSL decode inner loop).
//!
//! None of the decode kernels allocate.

use rayon::prelude::*;

use crate::{bf16_to_f32, KernelError};

/// Default quantization group size along `in_features`.
pub const DEFAULT_INT4_GROUP_SIZE: usize = 128;

/// Minimum number of output elements before rayon parallelism kicks in.
const PARALLEL_THRESHOLD: usize = 1 << 15;

/// Validate `group_size` (must be >= 8 and a multiple of 8).
#[inline]
pub fn validate_group_size(group_size: usize) -> Result<(), KernelError> {
    if group_size == 0 || !group_size.is_multiple_of(8) {
        return Err(KernelError::InvalidArgument(format!(
            "INT4 group_size must be a non-zero multiple of 8, got {group_size}"
        )));
    }
    Ok(())
}

/// Number of packed `u32` words per row (8 nibbles per word).
#[inline]
pub fn int4_words_per_row(cols: usize) -> usize {
    cols.div_ceil(8)
}

/// Number of scale groups per row.
#[inline]
pub fn int4_groups_per_row(cols: usize, group_size: usize) -> usize {
    cols.div_ceil(group_size)
}

/// Quantize a single row-major `f32` matrix `[rows, cols]` into packed INT4
/// `u32` words and per-group `f32` scales.
pub fn quantize_int4_f32(
    data: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(Vec<u32>, Vec<f32>), KernelError> {
    validate_group_size(group_size)?;
    if data.len() != rows * cols {
        return Err(KernelError::ShapeMismatch(format!(
            "quantize_int4_f32: data len {} != {rows} * {cols}",
            data.len()
        )));
    }
    let wpr = int4_words_per_row(cols);
    let gpr = int4_groups_per_row(cols, group_size);
    let mut packed = vec![0u32; rows * wpr];
    let mut scales = vec![0.0f32; rows * gpr];

    packed
        .par_chunks_mut(wpr.max(1))
        .zip(scales.par_chunks_mut(gpr.max(1)))
        .enumerate()
        .for_each(|(r, (p_row, s_row))| {
            let src_row = &data[r * cols..(r + 1) * cols];
            quantize_row_f32(src_row, cols, group_size, p_row, s_row);
        });

    Ok((packed, scales))
}

/// Quantize a single row-major BF16 matrix `[rows, cols]` into packed INT4
/// `u32` words and per-group `f32` scales (exact BF16 -> f32 conversion).
pub fn quantize_int4_bf16(
    data: &[u16],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(Vec<u32>, Vec<f32>), KernelError> {
    validate_group_size(group_size)?;
    if data.len() != rows * cols {
        return Err(KernelError::ShapeMismatch(format!(
            "quantize_int4_bf16: data len {} != {rows} * {cols}",
            data.len()
        )));
    }
    let wpr = int4_words_per_row(cols);
    let gpr = int4_groups_per_row(cols, group_size);
    let mut packed = vec![0u32; rows * wpr];
    let mut scales = vec![0.0f32; rows * gpr];

    let parallelize = rows * cols >= PARALLEL_THRESHOLD;
    if parallelize {
        packed
            .par_chunks_mut(wpr.max(1))
            .zip(scales.par_chunks_mut(gpr.max(1)))
            .enumerate()
            .for_each(|(r, (p_row, s_row))| {
                let src_row = &data[r * cols..(r + 1) * cols];
                quantize_row_bf16(src_row, cols, group_size, p_row, s_row);
            });
    } else {
        for r in 0..rows {
            let src_row = &data[r * cols..(r + 1) * cols];
            let p_row = &mut packed[r * wpr..(r + 1) * wpr];
            let s_row = &mut scales[r * gpr..(r + 1) * gpr];
            quantize_row_bf16(src_row, cols, group_size, p_row, s_row);
        }
    }

    Ok((packed, scales))
}

#[inline]
fn quantize_value(v: f32, inv_scale: f32) -> u32 {
    let q = (v * inv_scale).round().clamp(-8.0, 7.0) as i32;
    (q + 8) as u32
}

#[inline]
fn compute_group_scale(max_pos: f32, max_neg: f32) -> (f32, f32) {
    let s = (max_pos / 7.0).max(max_neg / 8.0);
    if s == 0.0 || !s.is_finite() {
        (0.0, 0.0)
    } else {
        (s, 1.0 / s)
    }
}

fn quantize_row_f32(
    src: &[f32],
    cols: usize,
    group_size: usize,
    packed: &mut [u32],
    scales: &mut [f32],
) {
    for (g, scale_out) in scales.iter_mut().enumerate() {
        let start = g * group_size;
        let end = (start + group_size).min(cols);
        let slice = &src[start..end];
        let mut max_pos = 0.0f32;
        let mut max_neg = 0.0f32;
        for &v in slice {
            if v > max_pos {
                max_pos = v;
            } else if -v > max_neg {
                max_neg = -v;
            }
        }
        let (scale, inv_scale) = compute_group_scale(max_pos, max_neg);
        *scale_out = scale;

        let word_start = start / 8;
        let mut offset = 0usize;
        let mut wi = word_start;
        while offset < slice.len() {
            let chunk_end = (offset + 8).min(slice.len());
            let mut word = 0u32;
            if scale > 0.0 {
                for (k, &v) in slice[offset..chunk_end].iter().enumerate() {
                    let nib = quantize_value(v, inv_scale);
                    word |= nib << (4 * k);
                }
            } else {
                // represent zero as offset-binary 8 so decode yields 0.0 * 0.0 = 0.0
                for k in 0..(chunk_end - offset) {
                    word |= 8u32 << (4 * k);
                }
            }
            packed[wi] = word;
            wi += 1;
            offset += 8;
        }
    }
}

fn quantize_row_bf16(
    src: &[u16],
    cols: usize,
    group_size: usize,
    packed: &mut [u32],
    scales: &mut [f32],
) {
    for (g, scale_out) in scales.iter_mut().enumerate() {
        let start = g * group_size;
        let end = (start + group_size).min(cols);
        let slice = &src[start..end];
        let mut max_pos = 0.0f32;
        let mut max_neg = 0.0f32;
        for &b in slice {
            let v = bf16_to_f32(b);
            if v > max_pos {
                max_pos = v;
            } else if -v > max_neg {
                max_neg = -v;
            }
        }
        let (scale, inv_scale) = compute_group_scale(max_pos, max_neg);
        *scale_out = scale;

        let word_start = start / 8;
        let mut offset = 0usize;
        let mut wi = word_start;
        while offset < slice.len() {
            let chunk_end = (offset + 8).min(slice.len());
            let mut word = 0u32;
            if scale > 0.0 {
                for (k, &b) in slice[offset..chunk_end].iter().enumerate() {
                    let nib = quantize_value(bf16_to_f32(b), inv_scale);
                    word |= nib << (4 * k);
                }
            } else {
                for k in 0..(chunk_end - offset) {
                    word |= 8u32 << (4 * k);
                }
            }
            packed[wi] = word;
            wi += 1;
            offset += 8;
        }
    }
}

/// Dequantize a packed INT4 matrix back to row-major `f32` `[rows, cols]`.
pub fn dequantize_int4(
    packed: &[u32],
    scales: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<Vec<f32>, KernelError> {
    validate_group_size(group_size)?;
    let wpr = int4_words_per_row(cols);
    let gpr = int4_groups_per_row(cols, group_size);
    if packed.len() != rows * wpr || scales.len() != rows * gpr {
        return Err(KernelError::ShapeMismatch(format!(
            "dequantize_int4: expected packed={} scales={}, got {} and {}",
            rows * wpr,
            rows * gpr,
            packed.len(),
            scales.len()
        )));
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let p_row = &packed[r * wpr..(r + 1) * wpr];
        let s_row = &scales[r * gpr..(r + 1) * gpr];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (c, val) in dst.iter_mut().enumerate() {
            let word = p_row[c / 8];
            let nib = (word >> ((c % 8) * 4)) & 0xFu32;
            let scale = s_row[c / group_size];
            *val = (nib as f32 - 8.0) * scale;
        }
    }
    Ok(out)
}

/// Dot product of an `f32` activation row and a packed INT4 weight row.
///
/// Exploits linearity of the group scale:
/// `sum(x_j * (u_j - 8) * s_g) = s_g * (sum(x_j * u_j) - 8 * sum(x_j))`.
#[inline]
pub fn dot_f32_int4(a: &[f32], packed: &[u32], scales: &[f32], group_size: usize) -> f32 {
    let cols = a.len();
    let mut total = 0.0f32;
    let words_per_group = group_size / 8;

    for (g, &scale) in scales.iter().enumerate() {
        let elem_start = g * group_size;
        let elem_end = (elem_start + group_size).min(cols);
        let word_start = g * words_per_group;

        let mut g_dot = 0.0f32;
        let mut g_sum = 0.0f32;
        let mut elem = elem_start;
        let mut wi = word_start;

        while elem + 8 <= elem_end {
            let w = packed[wi];
            let x = &a[elem..elem + 8];
            let s0 = x[0] + x[1];
            let s1 = x[2] + x[3];
            let s2 = x[4] + x[5];
            let s3 = x[6] + x[7];
            g_sum += (s0 + s1) + (s2 + s3);

            let d0 = (w & 0xFu32) as f32 * x[0] + ((w >> 4) & 0xFu32) as f32 * x[1];
            let d1 = ((w >> 8) & 0xFu32) as f32 * x[2] + ((w >> 12) & 0xFu32) as f32 * x[3];
            let d2 = ((w >> 16) & 0xFu32) as f32 * x[4] + ((w >> 20) & 0xFu32) as f32 * x[5];
            let d3 = ((w >> 24) & 0xFu32) as f32 * x[6] + ((w >> 28) & 0xFu32) as f32 * x[7];
            g_dot += (d0 + d1) + (d2 + d3);

            elem += 8;
            wi += 1;
        }

        if elem < elem_end {
            let w = packed[wi];
            for j in 0..(elem_end - elem) {
                let xj = a[elem + j];
                g_sum += xj;
                g_dot += ((w >> (j * 4)) & 0xFu32) as f32 * xj;
            }
        }

        total += (g_dot - 8.0 * g_sum) * scale;
    }

    total
}

/// `out = x @ w^T + bias` with a packed symmetric INT4 weight matrix.
///
/// Zero heap allocations. Mirrors [`crate::linear_bf16`] and
/// [`crate::linear_f32`].
#[allow(clippy::too_many_arguments)]
pub fn linear_int4(
    x: &[f32],
    rows: usize,
    packed: &[u32],
    scales: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    scratch_t: &mut [f32],
) -> Result<(), KernelError> {
    validate_group_size(group_size)?;
    let wpr = int4_words_per_row(in_features);
    let gpr = int4_groups_per_row(in_features, group_size);
    if packed.len() != out_features * wpr {
        return Err(KernelError::ShapeMismatch(format!(
            "linear_int4: packed len {} != {} * {}",
            packed.len(),
            out_features,
            wpr
        )));
    }
    if scales.len() != out_features * gpr {
        return Err(KernelError::ShapeMismatch(format!(
            "linear_int4: scales len {} != {} * {}",
            scales.len(),
            out_features,
            gpr
        )));
    }
    if x.len() != rows * in_features {
        return Err(KernelError::ShapeMismatch(format!(
            "linear_int4: x len {} != {} * {}",
            x.len(),
            rows,
            in_features
        )));
    }
    if out.len() != rows * out_features {
        return Err(KernelError::ShapeMismatch(format!(
            "linear_int4: out len {} != {} * {}",
            out.len(),
            rows,
            out_features
        )));
    }
    if let Some(b) = bias {
        if b.len() != out_features {
            return Err(KernelError::ShapeMismatch(
                "linear_int4: bias shape mismatch".into(),
            ));
        }
    }

    if rows * out_features < PARALLEL_THRESHOLD {
        for of in 0..out_features {
            let p_row = &packed[of * wpr..(of + 1) * wpr];
            let s_row = &scales[of * gpr..(of + 1) * gpr];
            let b = bias.map(|bb| bb[of]);
            for t in 0..rows {
                let mut acc = dot_f32_int4(
                    &x[t * in_features..(t + 1) * in_features],
                    p_row,
                    s_row,
                    group_size,
                );
                if let Some(bb) = b {
                    acc += bb;
                }
                out[t * out_features + of] = acc;
            }
        }
        return Ok(());
    }

    let n_threads = rayon::current_num_threads().max(1);
    let block = (out_features / (n_threads * 4)).max(1);
    if rows == 1 {
        out.par_chunks_mut(block)
            .enumerate()
            .for_each(|(b0, out_blk)| {
                for (i, o) in out_blk.iter_mut().enumerate() {
                    let of = b0 * block + i;
                    let p_row = &packed[of * wpr..(of + 1) * wpr];
                    let s_row = &scales[of * gpr..(of + 1) * gpr];
                    let mut acc = dot_f32_int4(x, p_row, s_row, group_size);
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
    scratch
        .par_chunks_mut(block * rows)
        .enumerate()
        .for_each(|(b0, buf)| {
            for (i, out_row) in buf.chunks_mut(rows).enumerate() {
                let of = b0 * block + i;
                if of >= out_features {
                    break;
                }
                let p_row = &packed[of * wpr..(of + 1) * wpr];
                let s_row = &scales[of * gpr..(of + 1) * gpr];
                let b = bias.map(|bb| bb[of]);
                for t in 0..rows {
                    let mut acc = dot_f32_int4(
                        &x[t * in_features..(t + 1) * in_features],
                        p_row,
                        s_row,
                        group_size,
                    );
                    if let Some(bb) = b {
                        acc += bb;
                    }
                    out_row[t] = acc;
                }
            }
        });
    crate::transpose_f32(scratch, out, out_features, rows)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{f32_to_bf16, linear_f32};

    fn make_rand(seed0: u32, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed0;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn quantize_dequantize_roundtrip_and_zero_group() {
        let rows = 4;
        let cols = 133; // non-multiple of 8 and 128
        let mut w = make_rand(0xC0FFEE, rows * cols, 0.5);
        // force row 2 to be all zeros
        for v in &mut w[2 * cols..3 * cols] {
            *v = 0.0;
        }
        let (packed, scales) = quantize_int4_f32(&w, rows, cols, 128).unwrap();
        let dq = dequantize_int4(&packed, &scales, rows, cols, 128).unwrap();
        assert_eq!(dq.len(), w.len());
        // all-zero row stays exact zero
        for &v in &dq[2 * cols..3 * cols] {
            assert_eq!(v, 0.0);
        }
        // quantization step <= scale / 2 = max_abs / 14
        for r in 0..rows {
            if r == 2 {
                continue;
            }
            for c in 0..cols {
                let s = scales[r * int4_groups_per_row(cols, 128) + c / 128];
                let err = (dq[r * cols + c] - w[r * cols + c]).abs();
                assert!(err <= s * 0.5001, "r={r} c={c} err={err} scale={s}");
            }
        }
    }

    #[test]
    fn linear_int4_matches_dequantized_f32() {
        for &(rows, in_f, out_f, gs) in &[
            (1usize, 128usize, 32usize, 128usize),
            (3, 133, 17, 128),
            (2, 64, 48, 32),
            (1, 3072, 128, 128),
        ] {
            let x = make_rand(0x1111, rows * in_f, 1.0);
            let w_bf16: Vec<u16> = make_rand(0x2222, out_f * in_f, 0.1)
                .into_iter()
                .map(f32_to_bf16)
                .collect();
            let bias = make_rand(0x3333, out_f, 0.05);
            let (packed, scales) = quantize_int4_bf16(&w_bf16, out_f, in_f, gs).unwrap();
            let w_dq = dequantize_int4(&packed, &scales, out_f, in_f, gs).unwrap();

            let mut out_q = vec![0.0f32; rows * out_f];
            let mut out_ref = vec![0.0f32; rows * out_f];
            let mut scratch = vec![0.0f32; rows * out_f];
            linear_int4(
                &x,
                rows,
                &packed,
                &scales,
                out_f,
                in_f,
                gs,
                Some(&bias),
                &mut out_q,
                &mut scratch,
            )
            .unwrap();
            linear_f32(
                &x,
                rows,
                &w_dq,
                out_f,
                Some(&bias),
                &mut out_ref,
                &mut scratch,
            )
            .unwrap();
            let max_diff = out_q
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "rows={rows} in={in_f} out={out_f} gs={gs}: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn linear_int4_large_parallel_paths() {
        // rows=1 parallel
        let (in_f, out_f) = (128usize, 40_000usize);
        let x = make_rand(0xAAAA, in_f, 1.0);
        let w = make_rand(0xBBBB, out_f * in_f, 0.05);
        let (packed, scales) = quantize_int4_f32(&w, out_f, in_f, 128).unwrap();
        let mut out_q = vec![0.0f32; out_f];
        linear_int4(&x, 1, &packed, &scales, out_f, in_f, 128, None, &mut out_q, &mut []).unwrap();
        for of in [0usize, 1, 12345, out_f - 1] {
            let wpr = int4_words_per_row(in_f);
            let gpr = int4_groups_per_row(in_f, 128);
            let dq = dequantize_int4(
                &packed[of * wpr..(of + 1) * wpr],
                &scales[of * gpr..(of + 1) * gpr],
                1,
                in_f,
                128,
            )
            .unwrap();
            let expect: f32 = x.iter().zip(dq.iter()).map(|(a, b)| a * b).sum();
            assert!((out_q[of] - expect).abs() < 1e-4);
        }

        // rows > 1 parallel with scratch_t + transpose
        let (rows, in_f, out_f) = (256usize, 128usize, 160usize); // 40960 >= 32768
        let x = make_rand(0xCCCC, rows * in_f, 1.0);
        let w = make_rand(0xDDDD, out_f * in_f, 0.05);
        let (packed, scales) = quantize_int4_f32(&w, out_f, in_f, 128).unwrap();
        let w_dq = dequantize_int4(&packed, &scales, out_f, in_f, 128).unwrap();
        let mut out_q = vec![0.0f32; rows * out_f];
        let mut out_ref = vec![0.0f32; rows * out_f];
        // intentionally oversized scratch_t (mirrors Workspace::scratch_t)
        let mut scratch = vec![0.0f32; rows * out_f + 1024];
        linear_int4(&x, rows, &packed, &scales, out_f, in_f, 128, None, &mut out_q, &mut scratch)
            .unwrap();
        linear_f32(
            &x,
            rows,
            &w_dq,
            out_f,
            None,
            &mut out_ref,
            &mut scratch[..rows * out_f],
        )
        .unwrap();
        let max_diff = out_q
            .iter()
            .zip(out_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "batched parallel max_diff={max_diff}");
    }

    #[test]
    fn invalid_group_size_rejected() {
        let w = vec![1.0f32; 16];
        assert!(quantize_int4_f32(&w, 1, 16, 0).is_err());
        assert!(quantize_int4_f32(&w, 1, 16, 12).is_err());
    }
}
