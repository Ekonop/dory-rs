//! Grouped-query attention exactly as in the reference `Dory2Attention`:
//! **no positional embedding / no RoPE**, GQA via head repetition, causal
//! scaled dot-product attention with `scale = 1/sqrt(head_dim)`.
//!
//! The key/value inputs are split into:
//! - a committed prefix cache (`prefix_k`/`prefix_v`, positions `0..prefix_len`)
//! - the current positions (`cur_k`/`cur_v`, positions `prefix_len..prefix_len+n_q`)
//!
//! Shapes (all row-major `f32`):
//! - `q`: `[n_q, num_heads, head_dim]`
//! - `prefix_k/prefix_v`: `[prefix_len, num_kv_heads, head_dim]`
//! - `cur_k/cur_v`: `[n_q, num_kv_heads, head_dim]`
//! - `out`: `[n_q, num_heads, head_dim]`

use crate::KernelError;
use rayon::prelude::*;

/// Causal GQA attention over a committed prefix plus current positions.
///
/// `scratch` is used as row storage for the attention scores; its required
/// size is `block * (prefix_len + n_q)` where `block` is the query block size
/// the kernel derives from `scratch.len()` (at least one query row).
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_cached(
    q: &[f32],
    prefix_k: &[f32],
    prefix_v: &[f32],
    cur_k: &[f32],
    cur_v: &[f32],
    prefix_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), KernelError> {
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(KernelError::InvalidArgument(format!(
            "bad GQA geometry: heads={num_heads} kv_heads={num_kv_heads} head_dim={head_dim}"
        )));
    }
    let q_per_kv = num_heads / num_kv_heads;
    let n_q = q.len() / (num_heads * head_dim);
    if q.len() != n_q * num_heads * head_dim
        || out.len() != n_q * num_heads * head_dim
        || cur_k.len() != n_q * num_kv_heads * head_dim
        || cur_v.len() != cur_k.len()
        || prefix_k.len() != prefix_len * num_kv_heads * head_dim
        || prefix_v.len() != prefix_k.len()
    {
        return Err(KernelError::ShapeMismatch(
            "gqa_attention_cached: inconsistent tensor shapes".into(),
        ));
    }
    let total_keys = prefix_len + n_q;
    if total_keys == 0 {
        return Ok(());
    }
    let block = (scratch.len() / total_keys).max(1).min(n_q.max(1));
    let blk_scratch = block * total_keys;
    if scratch.len() < total_keys {
        return Err(KernelError::ScratchTooSmall {
            need: total_keys,
            have: scratch.len(),
        });
    }

    let scale = 1.0 / (head_dim as f32).sqrt();
    let kv_stride = num_kv_heads * head_dim;
    let h_stride = num_heads * head_dim;

    // Parallelize over query blocks; each block owns a disjoint scratch region
    // and a disjoint output region. When the scratch cannot hold every block at
    // once, process the blocks in sequential waves.
    let n_blocks = n_q.div_ceil(block);
    let max_blocks_per_wave = (scratch.len() / blk_scratch).max(1);
    for wave in (0..n_blocks).step_by(max_blocks_per_wave) {
        let b1 = (wave + max_blocks_per_wave).min(n_blocks);
        let wave_i0 = wave * block;
        let wave_i1 = (b1 * block).min(n_q);
        let out_wave = &mut out[wave_i0 * h_stride..wave_i1 * h_stride];
        scratch
            .par_chunks_mut(blk_scratch)
            .zip(out_wave.par_chunks_mut(block * h_stride))
            .enumerate()
            .take(b1 - wave)
            .for_each(|(w, (scores_all, out_blk))| {
        let blk = wave + w;
        let i0 = blk * block;
        let i1 = ((blk + 1) * block).min(n_q);
        let rows = scores_all.chunks_mut(total_keys);
        for (i, scores) in (i0..i1).zip(rows) {
            for h in 0..num_heads {
                let kvh = h / q_per_kv;
                let q_vec = &q[i * h_stride + h * head_dim..i * h_stride + (h + 1) * head_dim];
                // prefix keys: all allowed by the causal mask
                for j in 0..prefix_len {
                    let k_vec = &prefix_k[j * kv_stride + kvh * head_dim
                        ..j * kv_stride + (kvh + 1) * head_dim];
                    scores[j] = crate::matmul::dot_f32(q_vec, k_vec) * scale;
                }
                // current keys: causal within the current segment.
                // Query i has absolute position prefix_len + i, so current key j
                // (absolute position prefix_len + j) is visible iff j <= i.
                for j in 0..=i {
                    let k_vec = &cur_k[j * kv_stride + kvh * head_dim
                        ..j * kv_stride + (kvh + 1) * head_dim];
                    scores[prefix_len + j] = crate::matmul::dot_f32(q_vec, k_vec) * scale;
                }
                let n_allowed = prefix_len + i + 1;
                let row = &mut scores[..n_allowed];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for v in row.iter_mut() {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                let inv = 1.0 / sum;
                let li = i - i0;
                let o_vec = &mut out_blk
                    [li * h_stride + h * head_dim..li * h_stride + (h + 1) * head_dim];
                o_vec.fill(0.0);
                for j in 0..prefix_len {
                    let p = row[j] * inv;
                    let v_vec = &prefix_v[j * kv_stride + kvh * head_dim
                        ..j * kv_stride + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        o_vec[d] += p * v_vec[d];
                    }
                }
                for j in 0..=i {
                    let p = row[prefix_len + j] * inv;
                    let v_vec = &cur_v[j * kv_stride + kvh * head_dim
                        ..j * kv_stride + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        o_vec[d] += p * v_vec[d];
                    }
                }
            }
        }
            });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_q: usize,
        num_heads: usize,
        num_kv_heads: usize,
        hd: usize,
    ) -> Vec<f32> {
        // naive full-sequence causal GQA, keys = [n_q, kv, hd]
        let rep = num_heads / num_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; n_q * num_heads * hd];
        for i in 0..n_q {
            for h in 0..num_heads {
                let kvh = h / rep;
                let qv = &q[(i * num_heads + h) * hd..(i * num_heads + h + 1) * hd];
                let mut scores = Vec::with_capacity(i + 1);
                for j in 0..=i {
                    let kv = &k[(j * num_kv_heads + kvh) * hd..(j * num_kv_heads + kvh + 1) * hd];
                    scores.push(
                        qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale,
                    );
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for j in 0..=i {
                    let p = scores[j] / sum;
                    let vv = &v[(j * num_kv_heads + kvh) * hd..(j * num_kv_heads + kvh + 1) * hd];
                    for d in 0..hd {
                        out[(i * num_heads + h) * hd + d] += p * vv[d];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn matches_naive_full_sequence() {
        // 3 queries, 4 heads, 2 kv heads, hd=2; prefix_len=0 (pure prefill)
        let (n_q, heads, kv, hd) = (3usize, 4usize, 2usize, 2usize);
        let q: Vec<f32> = (0..n_q * heads * hd).map(|i| (i % 7) as f32 * 0.3 - 0.5).collect();
        let k: Vec<f32> = (0..n_q * kv * hd).map(|i| (i % 5) as f32 * 0.2).collect();
        let v: Vec<f32> = (0..n_q * kv * hd).map(|i| (i % 3) as f32 * 0.7 - 0.2).collect();
        let expect = reference_attention(&q, &k, &v, n_q, heads, kv, hd);

        let mut out = vec![0.0f32; n_q * heads * hd];
        let mut scratch = vec![0.0f32; n_q * n_q];
        gqa_attention_cached(
            &q, &[], &[], &k, &v, 0, heads, kv, hd, &mut out, &mut scratch,
        )
        .unwrap();
        for (a, b) in out.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn matches_naive_with_prefix_cache() {
        // Simulate decode: prefix of 2 committed positions, then 2 new queries.
        // Full sequence = prefix ++ current; compare against naive over all 4.
        let (heads, kv, hd) = (4usize, 2usize, 2usize);
        let prefix_len = 2usize;
        let n_q = 2usize;
        let total = prefix_len + n_q;
        let q: Vec<f32> = (0..n_q * heads * hd).map(|i| (i % 7) as f32 * 0.31 - 0.4).collect();
        let k_all: Vec<f32> = (0..total * kv * hd).map(|i| (i % 5) as f32 * 0.17).collect();
        let v_all: Vec<f32> = (0..total * kv * hd).map(|i| (i % 3) as f32 * 0.53 - 0.1).collect();
        let prefix_k = &k_all[..prefix_len * kv * hd];
        let prefix_v = &v_all[..prefix_len * kv * hd];
        let cur_k = &k_all[prefix_len * kv * hd..];
        let cur_v = &v_all[prefix_len * kv * hd..];

        // naive over the current queries only, with full keys visible causally
        let rep = heads / kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut expect = vec![0.0f32; n_q * heads * hd];
        for i in 0..n_q {
            let abs_i = prefix_len + i;
            for h in 0..heads {
                let kvh = h / rep;
                let qv = &q[(i * heads + h) * hd..(i * heads + h + 1) * hd];
                let mut scores = Vec::with_capacity(abs_i + 1);
                for j in 0..=abs_i {
                    let kv = &k_all[(j * kv + kvh) * hd..(j * kv + kvh + 1) * hd];
                    scores.push(
                        qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale,
                    );
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for j in 0..=abs_i {
                    let p = scores[j] / sum;
                    let vv = &v_all[(j * kv + kvh) * hd..(j * kv + kvh + 1) * hd];
                    for d in 0..hd {
                        expect[(i * heads + h) * hd + d] += p * vv[d];
                    }
                }
            }
        }

        let mut out = vec![0.0f32; n_q * heads * hd];
        // One score row only: forces the kernel into per-query blocks, which
        // exercises the causal mask across block boundaries.
        let mut scratch = vec![0.0f32; total];
        gqa_attention_cached(
            &q,
            prefix_k,
            prefix_v,
            cur_k,
            cur_v,
            prefix_len,
            heads,
            kv,
            hd,
            &mut out,
            &mut scratch,
        )
        .unwrap();
        for (a, b) in out.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
