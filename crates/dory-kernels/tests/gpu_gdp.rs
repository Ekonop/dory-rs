//! CPU vs GPU sequential GDP decode parity on the real adapter.
//! The GPU kernel is validated **directly against the CPU `gdp_chunk`**
//! (not an independent oracle) on the real Dory2 GDP geometry
//! (hk=8, ng=12, dk=64, dv=32, r=3), with the `q_last_only` / `decay_first_only`
//! compact layouts used by the decode forward pass.
//! Run with: env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu --test gpu_gdp -- --nocapture

#![cfg(feature = "gpu")]

use dory_kernels::gpu::GpuContext;
use dory_kernels::{gdp_chunk, GdpDims, GdpScratch};

type Inputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn make_inputs(dims: &GdpDims, c: usize, seed0: u32) -> Inputs {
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

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Full-layout comparison: GPU kernel without compact flags vs `gdp_chunk`.
fn check_full(ctx: &GpuContext, dims: &GdpDims, c: usize, seed0: u32) {
    let groups = dims.groups();
    let (q, k, v, beta, decay, state_init) = make_inputs(dims, c, seed0);

    let mut state_cpu = state_init.clone();
    let mut out_cpu = vec![0.0f32; groups * c * dims.dv]; // [groups, c, dv]
    let mut scratch = GdpScratch::new(*dims, c);
    gdp_chunk(dims, &q, &k, &v, &beta, &decay, &mut state_cpu, &mut out_cpu, c, &mut scratch)
        .unwrap();

    let mut state_gpu = state_init;
    let mut out_gpu = vec![0.0f32; groups * c * dims.dv];
    ctx.gdp_decode_sequential(
        *dims, c, &q, &k, &v, &beta, &decay, &mut state_gpu, &mut out_gpu, false, false,
    )
    .unwrap();

    let out_diff = max_diff(&out_cpu, &out_gpu);
    let state_diff = max_diff(&state_cpu, &state_gpu);
    println!(
        "  full hk={} ng={} dk={} dv={} c={}: out_diff={out_diff:.8} state_diff={state_diff:.8}",
        dims.hk, dims.ng, dims.dk, dims.dv, c
    );
    assert!(out_diff < 1e-3, "GPU GDP out diverged from gdp_chunk: {out_diff}");
    assert!(state_diff < 1e-3, "GPU GDP state diverged from gdp_chunk: {state_diff}");
}

/// Compact-layout comparison: q nonzero only on the last virtual step, decay
/// only on the first — the exact decode situation. The GPU kernel receives the
/// compact `[hk, dk]` q and `[groups]` decay buffers with the flags set.
fn check_compact(ctx: &GpuContext, dims: &GdpDims, r: usize, seed0: u32) {
    let groups = dims.groups();
    let (q_full, k, v, beta, decay_full, state_init) = make_inputs(dims, r, seed0);

    // zero q except the last virtual step; zero decay except the first
    let mut q = q_full.clone();
    for ci in 0..r - 1 {
        for i in 0..dims.hk * dims.dk {
            q[ci * dims.hk * dims.dk + i] = 0.0;
        }
    }
    let mut decay = decay_full.clone();
    for ci in 1..r {
        for i in 0..groups {
            decay[ci * groups + i] = 0.0;
        }
    }

    let mut state_cpu = state_init.clone();
    let mut out_cpu = vec![0.0f32; groups * r * dims.dv];
    let mut scratch = GdpScratch::new(*dims, r);
    gdp_chunk(dims, &q, &k, &v, &beta, &decay, &mut state_cpu, &mut out_cpu, r, &mut scratch)
        .unwrap();

    // compact GPU inputs: q = last virtual step [hk, dk]; decay = first step [groups]
    let q_compact: Vec<f32> = q[(r - 1) * dims.hk * dims.dk..r * dims.hk * dims.dk].to_vec();
    let decay_compact: Vec<f32> = decay[..groups].to_vec();

    let mut state_gpu = state_init;
    let mut out_gpu = vec![0.0f32; groups * r * dims.dv];
    ctx.gdp_decode_sequential(
        *dims,
        r,
        &q_compact,
        &k,
        &v,
        &beta,
        &decay_compact,
        &mut state_gpu,
        &mut out_gpu,
        true,
        true,
    )
    .unwrap();

    let out_diff = max_diff(&out_cpu, &out_gpu);
    let state_diff = max_diff(&state_cpu, &state_gpu);
    println!(
        "  compact hk={} ng={} dk={} dv={} r={}: out_diff={out_diff:.8} state_diff={state_diff:.8}",
        dims.hk, dims.ng, dims.dk, dims.dv, r
    );
    assert!(out_diff < 1e-3, "GPU GDP out diverged from gdp_chunk: {out_diff}");
    assert!(state_diff < 1e-3, "GPU GDP state diverged from gdp_chunk: {state_diff}");
}

#[test]
fn gpu_gdp_decode_matches_gdp_chunk() {
    let ctx = match GpuContext::init() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test, no adapter: {e}");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name);

    // small geometry, ng > 1 exercises the shared-key-head indexing
    let small = GdpDims {
        hk: 2,
        ng: 2,
        dk: 3,
        dv: 2,
    };
    check_full(&ctx, &small, 5, 0x12340000);
    check_compact(&ctx, &small, 3, 0x12340001);

    // ng = 1 edge case
    let flat = GdpDims {
        hk: 2,
        ng: 1,
        dk: 4,
        dv: 2,
    };
    check_full(&ctx, &flat, 4, 0x12340002);
    check_compact(&ctx, &flat, 3, 0x12340003);

    // real Dory2 GDP geometry: hk=8, ng=12, dk=64, dv=32, r=3
    let real = GdpDims {
        hk: 8,
        ng: 12,
        dk: 64,
        dv: 32,
    };
    check_full(&ctx, &real, 3, 0x56780000);
    check_compact(&ctx, &real, 3, 0x56780001);
}
