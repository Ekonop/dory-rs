//! CPU vs GPU matmul parity on the real adapter (AMD Radeon 780M / RADV).
//! Run with: cargo test -p dory-kernels --features gpu --test gpu_matmul -- --nocapture

#![cfg(feature = "gpu")]

use dory_kernels::gpu::GpuContext;
use dory_kernels::linear_f32;

fn make_data(rows: usize, in_features: usize, out_features: usize, seed0: u32) -> (Vec<f32>, Vec<f32>) {
    let mut seed = seed0;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..rows * in_features).map(|_| rand()).collect();
    let w: Vec<f32> = (0..out_features * in_features).map(|_| rand()).collect();
    (x, w)
}

fn check(ctx: &GpuContext, rows: usize, in_features: usize, out_features: usize, seed: u32) {
    let (x, w) = make_data(rows, in_features, out_features, seed);
    let mut cpu_out = vec![0.0f32; rows * out_features];
    let mut scratch_t = vec![0.0f32; out_features * rows];
    linear_f32(
        &x,
        rows,
        &w,
        out_features,
        None,
        &mut cpu_out,
        &mut scratch_t,
    )
    .unwrap();
    let mut gpu_out = vec![0.0f32; rows * out_features];
    ctx.linear_f32(&x, rows, &w, out_features, &mut gpu_out)
        .unwrap();
    let max_diff = cpu_out
        .iter()
        .zip(gpu_out.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_val = cpu_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    println!(
        "  rows={rows} in={in_features} out={out_features}: max_abs_diff={max_diff:.8} (max|out|={max_val:.3})"
    );
    assert!(
        max_diff < 1e-3,
        "GPU matmul diverged from CPU: max_diff={max_diff}"
    );
}

#[test]
fn gpu_matmul_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);
    // small (single workgroup) and multi-workgroup shapes
    check(&ctx, 3, 16, 8, 0x12345678);
    check(&ctx, 37, 64, 91, 0xABCDEF01);
    check(&ctx, 128, 256, 512, 0x0BADF00D);
}

#[test]
fn gpu_decode_matmul_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);
    for &(k, n, seed) in &[(300usize, 1000usize, 0x1111u32), (3072, 9216, 0x2222)] {
        let mut s = seed;
        let mut rand = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..k).map(|_| rand()).collect();
        let w: Vec<f32> = (0..k * n).map(|_| rand()).collect();
        let mut cpu_out = vec![0.0f32; n];
        linear_f32(&x, 1, &w, n, None, &mut cpu_out, &mut []).unwrap();
        let gw = ctx.upload_weight_f32(&w, n, k).unwrap();
        let mut gpu_out = vec![0.0f32; n];
        ctx.linear_decode(&gw, &x, &mut gpu_out).unwrap();
        let max_diff = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  decode k={k} n={n}: max_abs_diff={max_diff:.8}");
        assert!(max_diff < 1e-3, "GPU decode matmul diverged: {max_diff}");
    }
}


#[test]
fn gpu_decode_matmul_bf16_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    let (k, n) = (512usize, 1000usize);
    let mut seed = 0xB16u32;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..k).map(|_| rand()).collect();
    let w_bf16: Vec<u16> = (0..k * n)
        .map(|_| dory_kernels::f32_to_bf16(rand()))
        .collect();
    let w_f32: Vec<f32> = w_bf16.iter().map(|&b| dory_kernels::bf16_to_f32(b)).collect();
    let mut cpu_out = vec![0.0f32; n];
    linear_f32(&x, 1, &w_f32, n, None, &mut cpu_out, &mut []).unwrap();
    let gw = ctx.upload_weight_bf16(&w_bf16, n, k).unwrap();
    let mut gpu_out = vec![0.0f32; n];
    ctx.linear_decode(&gw, &x, &mut gpu_out).unwrap();
    let max_diff = cpu_out
        .iter()
        .zip(gpu_out.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  decode bf16 k={k} n={n}: max_abs_diff={max_diff:.8}");
    assert!(max_diff < 1e-3, "GPU bf16 decode matmul diverged: {max_diff}");
}

#[test]
fn gpu_decode_matmul_int4_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    let cases = [
        (32usize, 17usize, 32usize, 0xA1u32),
        (133, 91, 128, 0xA2),
        (512, 1000, 128, 0xA3),
        (512, 1000, 64, 0xA4),
        (3072, 9216, 128, 0xA5),
        (12288, 3072, 128, 0xA6),
    ];
    for &(k, n, gs, seed0) in &cases {
        let mut s = seed0;
        let mut rand = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..k).map(|_| rand()).collect();
        let mut w_bf16: Vec<u16> = (0..k * n)
            .map(|_| dory_kernels::f32_to_bf16(rand() * 0.1))
            .collect();
        // inject an all-zero row to exercise scale=0 handling
        for v in &mut w_bf16[0..k] {
            *v = 0;
        }
        let (packed, scales) = dory_kernels::quantize_int4_bf16(&w_bf16, n, k, gs).unwrap();
        let mut cpu_out = vec![0.0f32; n];
        dory_kernels::linear_int4(&x, 1, &packed, &scales, n, k, gs, None, &mut cpu_out, &mut [])
            .unwrap();

        let gw = ctx
            .upload_weight_int4(&packed, &scales, n, k, gs)
            .unwrap();
        let mut gpu_out = vec![0.0f32; n];
        ctx.linear_decode(&gw, &x, &mut gpu_out).unwrap();

        let max_diff = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  decode int4 k={k} n={n} gs={gs}: max_abs_diff={max_diff:.8}");
        assert_eq!(gpu_out[0], 0.0, "all-zero row should yield exact 0.0");
        assert!(
            max_diff < 1e-3,
            "GPU int4 decode matmul diverged (k={k} n={n} gs={gs}): {max_diff}"
        );
    }
}
