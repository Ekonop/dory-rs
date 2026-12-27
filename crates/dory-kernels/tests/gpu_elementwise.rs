//! CPU vs GPU parity for the generic elementwise shader and the L2-norm rows
//! kernel on the real adapter.
//! Run with: env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu --test gpu_elementwise -- --nocapture

#![cfg(feature = "gpu")]

use dory_kernels::gpu::GpuContext;
use dory_kernels::{
    l2_norm_rows_inplace, relu2_inplace, sigmoid_inplace, silu_inplace, softplus_inplace,
};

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

fn check(_ctx: &GpuContext, name: &str, got: &[f32], want: &[f32]) {
    let d = max_diff(got, want);
    println!("  {name}: max_abs_diff={d:.8}");
    assert!(d < 1e-5, "GPU {name} diverged from CPU: {d}");
}

#[test]
fn gpu_elementwise_ops_match_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);
    let n = 1000usize;
    let a = make_vec(n, 0xA0000000);
    let b = make_vec(n, 0xA0000001);
    let c = make_vec(n, 0xA0000002);

    // op 0: silu
    let mut want = a.clone();
    silu_inplace(&mut want);
    let got = ctx.run_elementwise(&a, None, None, 0, 0, 0.0, n).unwrap();
    check(&ctx, "silu", &got, &want);

    // op 1: relu2
    let mut want = a.clone();
    relu2_inplace(&mut want);
    let got = ctx.run_elementwise(&a, None, None, 1, 0, 0.0, n).unwrap();
    check(&ctx, "relu2", &got, &want);

    // op 2: sigmoid
    let mut want = a.clone();
    sigmoid_inplace(&mut want);
    let got = ctx.run_elementwise(&a, None, None, 2, 0, 0.0, n).unwrap();
    check(&ctx, "sigmoid", &got, &want);

    // op 3: softplus (incl. the v > 20 cutoff)
    let mut big = a.clone();
    for (i, v) in big.iter_mut().enumerate() {
        if i % 7 == 0 {
            *v = 25.0 + (i % 13) as f32;
        }
    }
    let mut want = big.clone();
    softplus_inplace(&mut want);
    let got = ctx.run_elementwise(&big, None, None, 3, 0, 0.0, n).unwrap();
    check(&ctx, "softplus", &got, &want);

    // op 4: scale
    let scale = 0.35355f32; // dk^-0.5-like constant
    let want: Vec<f32> = a.iter().map(|v| v * scale).collect();
    let got = ctx.run_elementwise(&a, None, None, 4, 0, scale, n).unwrap();
    check(&ctx, "scale", &got, &want);

    // op 5: add
    let want: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();
    let got = ctx.run_elementwise(&a, Some(&b), None, 5, 0, 0.0, n).unwrap();
    check(&ctx, "add", &got, &want);

    // op 6: mul
    let want: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x * y).collect();
    let got = ctx.run_elementwise(&a, Some(&b), None, 6, 0, 0.0, n).unwrap();
    check(&ctx, "mul", &got, &want);

    // op 7: gamma_beta: (1 + b) * a + c
    let want: Vec<f32> = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, g), bt)| (1.0 + g) * x + bt)
        .collect();
    let got = ctx
        .run_elementwise(&a, Some(&b), Some(&c), 7, 0, 0.0, n)
        .unwrap();
    check(&ctx, "gamma_beta", &got, &want);

    // op 8: add_mul: a + b * c
    let want: Vec<f32> = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, y), z)| x + y * z)
        .collect();
    let got = ctx
        .run_elementwise(&a, Some(&b), Some(&c), 8, 0, 0.0, n)
        .unwrap();
    check(&ctx, "add_mul", &got, &want);

    // op 9: state_mix: a + b * (c - a)
    let want: Vec<f32> = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, g), t)| x + g * (t - x))
        .collect();
    let got = ctx
        .run_elementwise(&a, Some(&b), Some(&c), 9, 0, 0.0, n)
        .unwrap();
    check(&ctx, "state_mix", &got, &want);

    // op 10: affine_act with act = identity / sigmoid / softplus
    for (act, name) in [(0u32, "affine_act_identity"), (1, "affine_act_sigmoid"), (2, "affine_act_softplus")] {
        let mut t: Vec<f32> = a.iter().zip(c.iter()).map(|(x, z)| x + z).collect();
        match act {
            1 => sigmoid_inplace(&mut t),
            2 => softplus_inplace(&mut t),
            _ => {}
        }
        let want: Vec<f32> = t.iter().zip(b.iter()).map(|(x, g)| g * x).collect();
        let got = ctx
            .run_elementwise(&a, Some(&b), Some(&c), 10, act, 0.0, n)
            .unwrap();
        check(&ctx, name, &got, &want);
    }
}

#[test]
fn gpu_l2_norm_rows_matches_cpu() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    // real GDP geometry: rows = r*hk = 24, dim = dk = 64 (k_out)
    for (rows, dim, seed) in [(24usize, 64usize, 0xB0000000u32), (8, 64, 0xB0000001), (3, 37, 0xB0000002), (2, 300, 0xB0000003)] {
        let mut cpu = make_vec(rows * dim, seed);
        l2_norm_rows_inplace(&mut cpu, dim, 1e-6);
        let mut gpu = make_vec(rows * dim, seed);
        ctx.run_l2_norm_rows(&mut gpu, rows, dim, 1e-6).unwrap();
        let d = max_diff(&cpu, &gpu);
        println!("  l2_norm rows={rows} dim={dim}: max_abs_diff={d:.8}");
        assert!(d < 1e-5, "GPU l2_norm diverged: {d}");
    }
}
