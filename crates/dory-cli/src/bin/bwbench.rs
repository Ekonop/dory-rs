//! bwbench: memory-bandwidth headroom measurements for the Dory2 4B decode path.
//!
//! Build: cargo build --release -p dory-cli --features gpu --bin bwbench
//! Run:   env -u LD_LIBRARY_PATH ./target/release/bwbench
//!
//! Measures, with warmup iterations excluded (best of N timed iterations):
//! 1. CPU memcpy/triad bandwidth over 1 GiB buffers, single- and multi-threaded.
//! 2. GPU bandwidth on the active adapter: compute-shader buffer fill and
//!    `copy_buffer_to_buffer` at 64 MB / 256 MB / 1 GiB.
//! 3. Effective weight-read bandwidth of the decode matmul kernel
//!    (`GpuContext::linear_decode`) with a 512 MB BF16 cached weight.
//!
//! Byte conventions (also stated per line in the output):
//! - memcpy: bytes read + bytes written (2x buffer size per iteration)
//! - triad:  bytes read + bytes written (3x buffer size per iteration)
//! - fill:   bytes written only (1x buffer size per iteration)
//! - copy:   bytes read + bytes written (2x buffer size per iteration)
//! - matmul: weight bytes read only (activations are negligible by comparison)

use std::time::Instant;

use dory_kernels::gpu::{wgpu, GpuContext};
use rayon::prelude::*;

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

/// Grid-stride fill kernel: writes `value` to `buf[0..n]`.
const FILL_WGSL: &str = r#"
struct Params {
    n: u32,
    value: f32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) ng: vec3<u32>,
) {
    let stride = ng.x * 256u;
    var i = gid.x;
    while (i < params.n) {
        buf[i] = params.value;
        i = i + stride;
    }
}
"#;

fn gb_s(bytes: u64, secs: f64) -> f64 {
    bytes as f64 / secs / 1e9
}

fn report(label: &str, bytes: u64, best_secs: f64, per_iter: &str) {
    println!(
        "{label:<28} {:7.2} GB/s   ({:.1} ms/iter, {per_iter})",
        gb_s(bytes, best_secs),
        best_secs * 1000.0,
    );
}

// ---------- 1. CPU bandwidth ----------

fn cpu_memcpy(n: usize) {
    let src = vec![1.5f32; n];
    let mut dst = vec![0.0f32; n];
    let bytes = 2 * (n * 4) as u64; // read src + write dst

    dst.copy_from_slice(&src); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        dst.copy_from_slice(&src);
        best = best.min(t.elapsed().as_secs_f64());
    }
    report("cpu memcpy  1-thread", bytes, best, "2x buffer moved");

    let chunk = 1 << 18; // 256K f32 = 1 MiB chunks
    dst.par_chunks_mut(chunk)
        .zip(src.par_chunks(chunk))
        .for_each(|(d, s)| d.copy_from_slice(s)); // warmup
    best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        dst.par_chunks_mut(chunk)
            .zip(src.par_chunks(chunk))
            .for_each(|(d, s)| d.copy_from_slice(s));
        best = best.min(t.elapsed().as_secs_f64());
    }
    report("cpu memcpy  rayon   ", bytes, best, "2x buffer moved");
}

fn cpu_triad(n: usize) {
    let a = vec![1.0f32; n];
    let b = vec![2.0f32; n];
    let mut c = vec![0.0f32; n];
    let bytes = 3 * (n * 4) as u64; // read a + read b + write c

    // single-threaded
    for ci in 0..n {
        c[ci] = a[ci] + 2.0 * b[ci];
    } // warmup
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        for ci in 0..n {
            c[ci] = a[ci] + 2.0 * b[ci];
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    report("cpu triad   1-thread", bytes, best, "3x buffer moved");

    // multi-threaded (rayon)
    let chunk = 1 << 18;
    let run = |c: &mut [f32]| {
        c.par_chunks_mut(chunk)
            .zip(a.par_chunks(chunk))
            .zip(b.par_chunks(chunk))
            .for_each(|((cc, aa), bb)| {
                for i in 0..cc.len() {
                    cc[i] = aa[i] + 2.0 * bb[i];
                }
            });
    };
    run(&mut c); // warmup
    best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        run(&mut c);
        best = best.min(t.elapsed().as_secs_f64());
    }
    report("cpu triad   rayon   ", bytes, best, "3x buffer moved");
}

// ---------- 2. GPU bandwidth ----------

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct FillRig {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: u32,
}

fn make_fill_rig(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    n: usize,
) -> FillRig {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bw-fill-bgl"),
        entries: &[storage_entry(0, false), uniform_entry(1)],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bw-fill-layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bw-fill-wgsl"),
        source: wgpu::ShaderSource::Wgsl(FILL_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("bw-fill"),
        layout: Some(&layout),
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bw-fill-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut params = [0u8; 16];
    params[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
    params[4..8].copy_from_slice(&1.0f32.to_ne_bytes());
    queue.write_buffer(&params_buf, 0, &params);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bw-fill-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });
    // the bind group keeps the params buffer alive
    let workgroups = ((n as u32).div_ceil(256)).clamp(1, 8192);
    FillRig {
        pipeline,
        bind_group,
        workgroups,
    }
}

fn gpu_bandwidth(ctx: &GpuContext) {
    let device = ctx.device();
    let queue = ctx.queue();
    println!("\n=== GPU bandwidth ({}) ===", ctx.adapter_name);
    println!("(fill = compute-shader write-only; copy = copy_buffer_to_buffer read+write)");

    for size in [64 * MIB, 256 * MIB, GIB] {
        let n = size / 4; // f32 elements
        let label = format!("{:.0} MB", size as f64 / 1e6);

        // --- fill (compute shader, write-only) ---
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bw-fill-buf"),
            size: size as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rig = make_fill_rig(device, queue, &buf, n);
        let mut best = f64::INFINITY;
        for iter in 0..4 {
            let t = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bw-fill-enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bw-fill-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&rig.pipeline);
                pass.set_bind_group(0, &rig.bind_group, &[]);
                pass.dispatch_workgroups(rig.workgroups, 1, 1);
            }
            queue.submit(std::iter::once(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            if iter > 0 {
                best = best.min(t.elapsed().as_secs_f64());
            }
        }
        report(
            &format!("gpu fill  {label}"),
            size as u64, // write-only
            best,
            "1x buffer written",
        );

        // --- copy_buffer_to_buffer (read + write) ---
        let src = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bw-copy-src"),
            size: size as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bw-copy-dst"),
            size: size as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut best = f64::INFINITY;
        for iter in 0..4 {
            let t = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bw-copy-enc"),
            });
            enc.copy_buffer_to_buffer(&src, 0, &dst, 0, size as u64);
            queue.submit(std::iter::once(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            if iter > 0 {
                best = best.min(t.elapsed().as_secs_f64());
            }
        }
        report(
            &format!("gpu copy  {label}"),
            2 * size as u64, // read + write
            best,
            "2x buffer moved (r+w)",
        );
    }
}

// ---------- 4. dispatch overhead ----------

/// Time `n_dispatches` tiny fill dispatches recorded into ONE compute pass,
/// cycling through `rigs` (set_pipeline + set_bind_group + dispatch each).
/// Returns the best of 3 timed runs (warmup excluded), in seconds.
fn time_dispatch_loop(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rigs: &[&FillRig],
    n_dispatches: u32,
) -> f64 {
    let run = |device: &wgpu::Device, queue: &wgpu::Queue| {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bw-dispatch-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bw-dispatch-pass"),
                timestamp_writes: None,
            });
            for i in 0..n_dispatches {
                let rig = rigs[i as usize % rigs.len()];
                pass.set_pipeline(&rig.pipeline);
                pass.set_bind_group(0, &rig.bind_group, &[]);
                pass.dispatch_workgroups(rig.workgroups, 1, 1);
            }
        }
        queue.submit(std::iter::once(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    };
    run(device, queue); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        run(device, queue);
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn dispatch_overhead(ctx: &GpuContext) {
    println!("\n=== dispatch overhead (tiny fill dispatches, one pass) ===");
    let device = ctx.device();
    let queue = ctx.queue();
    let n = 256usize; // f32 elements -> 1 workgroup per dispatch
    let mk_buf = |label: &str| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let buf_a = mk_buf("bw-disp-a");
    let buf_b = mk_buf("bw-disp-b");
    let rig_a = make_fill_rig(device, queue, &buf_a, n);
    let rig_b = make_fill_rig(device, queue, &buf_b, n);
    // second pipeline object bound to the SAME buffer as rig_a
    let rig_a2 = make_fill_rig(device, queue, &buf_a, n);

    let n_disp = 2000u32;
    let us = |secs: f64| secs / n_disp as f64 * 1e6;
    let t_indep = time_dispatch_loop(device, queue, &[&rig_a, &rig_b], n_disp);
    println!(
        "independent dispatches (2 bufs) : {:7.2} us/dispatch",
        us(t_indep)
    );
    let t_dep = time_dispatch_loop(device, queue, &[&rig_a], n_disp);
    println!(
        "dependent, same pipeline (1 buf): {:7.2} us/dispatch",
        us(t_dep)
    );
    let t_switch = time_dispatch_loop(device, queue, &[&rig_a, &rig_a2], n_disp);
    println!(
        "dependent + pipeline switch     : {:7.2} us/dispatch",
        us(t_switch)
    );
}

// ---------- 3. decode matmul weight-read bandwidth ----------

fn matmul_bandwidth(ctx: &GpuContext) {
    println!("\n=== decode matmul weight-read (GpuContext::linear_decode) ===");
    let out_f = 16384usize;
    let in_f = 16384usize;
    let elems = out_f * in_f; // 256M elements = 512 MB BF16 on device
    eprintln!("allocating {} MB BF16 weight data ...", elems * 2 / MIB);
    let data = vec![0x3f80u16; elems]; // 1.0 in BF16
    let gw = ctx
        .upload_weight_bf16(&data, out_f, in_f)
        .expect("upload weight");
    drop(data);
    let x = vec![0.5f32; in_f];
    let mut out = vec![0.0f32; out_f];

    ctx.linear_decode(&gw, &x, &mut out).expect("warmup"); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        ctx.linear_decode(&gw, &x, &mut out).expect("decode");
        best = best.min(t.elapsed().as_secs_f64());
    }
    let weight_bytes = (elems * 2) as u64; // weight bytes read per call
    report(
        "matmul weight-read",
        weight_bytes,
        best,
        &format!("{} MB weight read/call", weight_bytes / MIB as u64),
    );
}

fn main() {
    println!("bwbench: memory-bandwidth headroom measurements");
    println!("reference: single-channel DDR5-5600 theoretical peak ~35.2 GB/s");

    println!("\n=== CPU bandwidth (1 GiB buffers) ===");
    let n = GIB / 4; // f32 elements in 1 GiB
    eprintln!("allocating 1 GiB CPU buffers ...");
    cpu_memcpy(n);
    cpu_triad(n);

    let ctx = GpuContext::init().expect("gpu init");
    gpu_bandwidth(&ctx);
    dispatch_overhead(&ctx);
    matmul_bandwidth(&ctx);
}
