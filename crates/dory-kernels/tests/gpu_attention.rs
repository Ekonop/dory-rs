//! CPU vs GPU causal GQA attention parity on the real adapter (head_dim=128).
//! Run with: env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu --test gpu_attention -- --nocapture

#![cfg(feature = "gpu")]

use dory_kernels::gpu::GpuContext;
use dory_kernels::gqa_attention_cached;

fn make_vec(len: usize, seed0: u32) -> Vec<f32> {
    let mut seed = seed0;
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn check(
    ctx: &GpuContext,
    n_q: usize,
    n_kv: usize,
    q_offset: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    seed: u32,
) {
    let q = make_vec(n_q * heads * hd, seed);
    let k = make_vec(n_kv * kv_heads * hd, seed + 1);
    let v = make_vec(n_kv * kv_heads * hd, seed + 2);

    // CPU reference: split full K/V into committed prefix + current segment
    let prefix_len = q_offset;
    let kv_width = kv_heads * hd;
    let (pk, pv) = (&k[..prefix_len * kv_width], &v[..prefix_len * kv_width]);
    let (ck, cv) = (&k[prefix_len * kv_width..], &v[prefix_len * kv_width..]);
    let total_keys = prefix_len + n_q;
    let mut cpu_out = vec![0.0f32; n_q * heads * hd];
    let mut scratch = vec![0.0f32; n_q * total_keys];
    gqa_attention_cached(
        &q, pk, pv, ck, cv, prefix_len, heads, kv_heads, hd, &mut cpu_out, &mut scratch,
    )
    .unwrap();

    let mut gpu_out = vec![0.0f32; n_q * heads * hd];
    ctx.gqa_attention(
        &q, &k, &v, n_q, n_kv, heads, kv_heads, hd, q_offset, &mut gpu_out,
    )
    .unwrap();

    let max_diff = cpu_out
        .iter()
        .zip(gpu_out.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  n_q={n_q} n_kv={n_kv} q_offset={q_offset}: max_abs_diff={max_diff:.8}"
    );
    assert!(max_diff < 1e-3, "GPU attention diverged: {max_diff}");
}

#[test]
fn gpu_attention_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);
    // prefill: all keys are current, q_offset = 0
    check(&ctx, 4, 4, 0, 4, 2, 128, 0x12340000);
    // decode-like: 3 committed prefix positions, 2 new queries
    check(&ctx, 2, 5, 3, 4, 2, 128, 0x56780000);
    // longer prefix
    check(&ctx, 1, 130, 129, 24, 8, 128, 0x9ABC0000);
}
