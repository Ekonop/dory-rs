//! CPU vs GPU RMSNorm parity on the real adapter.
//! Run with: env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu --test gpu_norm -- --nocapture

#![cfg(feature = "gpu")]

use dory_kernels::gpu::GpuContext;
use dory_kernels::rms_norm_inplace;

fn check(ctx: &GpuContext, rows: usize, cols: usize, seed0: u32) {
    let mut seed = seed0;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let data: Vec<f32> = (0..rows * cols).map(|_| rand()).collect();
    let weight: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let eps = 1e-5f32;

    let mut cpu = data.clone();
    rms_norm_inplace(&mut cpu, rows, cols, &weight, eps).unwrap();
    let mut gpu = data;
    ctx.rms_norm_inplace(&mut gpu, rows, cols, &weight, eps)
        .unwrap();

    let max_diff = cpu
        .iter()
        .zip(gpu.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  rows={rows} cols={cols}: max_abs_diff={max_diff:.8}");
    assert!(max_diff < 1e-4, "GPU rms_norm diverged: {max_diff}");
}

#[test]
fn gpu_rms_norm_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);
    check(&ctx, 3, 37, 0x11111111); // cols not a multiple of workgroup size
    check(&ctx, 5, 1024, 0x22222222);
    check(&ctx, 64, 3072, 0x33333333); // many workgroups, model hidden size
}

#[test]
fn gpu_grouped_rms_norm_matches_cpu() {
    use dory_kernels::rms_norm_grouped_inplace;
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    for (rows, groups, group_size, seed) in [
        (1usize, 8usize, 384usize, 0x44440000u32), // real GDP geometry: group_size > 256
        (2, 8, 384, 0x44440001),
        (3, 2, 4, 0x44440002),   // tiny model geometry
        (5, 3, 37, 0x44440003),  // odd sizes
        (1, 96, 32, 0x44440004), // groups > group_size
    ] {
        let cols = groups * group_size;
        let mut seed = seed;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let data: Vec<f32> = (0..rows * cols).map(|_| rand()).collect();
        let weight: Vec<f32> = (0..cols).map(|_| 0.5 + rand().abs()).collect();
        let eps = 1e-5f32;

        let mut cpu = data.clone();
        rms_norm_grouped_inplace(&mut cpu, rows, groups, group_size, &weight, eps).unwrap();
        let mut gpu = data;
        ctx.run_grouped_rms_norm(&mut gpu, rows, groups, group_size, &weight, eps)
            .unwrap();

        let max_diff = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  grouped rows={rows} groups={groups} gs={group_size}: max_abs_diff={max_diff:.8}");
        assert!(max_diff < 1e-4, "GPU grouped rms_norm diverged: {max_diff}");
    }
}
