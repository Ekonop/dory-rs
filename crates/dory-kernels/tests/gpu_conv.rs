//! CPU vs GPU parity for the single-row depthwise causal conv1d decode kernel
//! with carried history, on the real adapter. Streams several tokens through
//! both implementations and compares every output and the final history.
//! Run with: env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu --test gpu_conv -- --nocapture

#![cfg(feature = "gpu")]

use dory_kernels::gpu::GpuContext;
use dory_kernels::causal_conv1d_depthwise;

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

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Stream `tokens` single-row conv calls through CPU and GPU with carried
/// history; `channel_offset` selects a channel range of the global arrays
/// (as the GDP v/k/q conv ranges do).
fn check_stream(
    ctx: &GpuContext,
    total_channels: usize,
    channels: usize,
    channel_offset: usize,
    width: usize,
    tokens: usize,
    seed0: u32,
) {
    let hist = width - 1;
    let weight = make_vec(total_channels * width, seed0);
    let state_init = make_vec(total_channels * hist, seed0 + 1);
    let inputs: Vec<Vec<f32>> = (0..tokens)
        .map(|t| make_vec(channels, seed0 + 2 + t as u32))
        .collect();

    // CPU reference: one rows=1 call per token with carried state
    let mut state_cpu = state_init.clone();
    let mut outs_cpu = Vec::new();
    for input in &inputs {
        let w_slice = &weight[channel_offset * width..(channel_offset + channels) * width];
        let s_slice = &mut state_cpu[channel_offset * hist..(channel_offset + channels) * hist];
        let mut out = vec![0.0f32; channels];
        causal_conv1d_depthwise(input, w_slice, 1, channels, width, Some(s_slice), &mut out)
            .unwrap();
        outs_cpu.push(out);
    }

    // GPU: same stream through the decode kernel
    let mut state_gpu = state_init;
    let mut max_out_diff = 0.0f32;
    for (t, input) in inputs.iter().enumerate() {
        let mut out = vec![0.0f32; channels];
        ctx.run_conv1d_decode(
            input,
            &weight,
            total_channels,
            channel_offset,
            width,
            &mut state_gpu,
            &mut out,
        )
        .unwrap();
        max_out_diff = max_out_diff.max(max_diff(&out, &outs_cpu[t]));
    }
    let state_diff = max_diff(&state_cpu, &state_gpu);
    println!(
        "  conv total_ch={total_channels} ch={channels} off={channel_offset} width={width} tokens={tokens}: out_diff={max_out_diff:.8} state_diff={state_diff:.8}"
    );
    assert!(max_out_diff < 1e-5, "GPU conv out diverged: {max_out_diff}");
    assert!(state_diff < 1e-5, "GPU conv state diverged: {state_diff}");
}

#[test]
fn gpu_conv1d_decode_matches_cpu_streaming() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);
    // real GDP geometry: channels = r*(v_dim+k_dim)+k_dim = 11264, width = 4
    // v range: offset 0, channels r*v_dim = 9216
    check_stream(&ctx, 11264, 9216, 0, 4, 5, 0xC0000000);
    // k range: offset r*v_dim = 9216, channels r*k_dim = 1536
    check_stream(&ctx, 11264, 1536, 9216, 4, 5, 0xC0000100);
    // q range: offset r*(v_dim+k_dim) = 10752, channels k_dim = 512
    check_stream(&ctx, 11264, 512, 10752, 4, 5, 0xC0000200);
    // tiny geometry, width 3
    check_stream(&ctx, 56, 24, 0, 3, 4, 0xC0000300);
    // width 2 (hist = 1)
    check_stream(&ctx, 16, 16, 0, 2, 3, 0xC0000400);
}
