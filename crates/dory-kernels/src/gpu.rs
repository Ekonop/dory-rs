//! GPU backend: WGSL compute shaders via `wgpu` (Vulkan on Linux — verified
//! working on AMD Radeon 780M / Mesa RADV; also works on WebGPU/Metal/DX12
//! platforms supported by wgpu).
//!
//! Two usage styles:
//! - **Staging methods** (`linear_f32`, `rms_norm_inplace`, `gqa_attention`,
//!   `gdp_decode_sequential`, `linear_decode`, and the `run_*` wrappers for the
//!   elementwise/conv/norm kernels): upload inputs, submit, read back. Used by
//!   the parity tests in `tests/`.
//! - **Device-resident recording**: [`DeviceBuffer`]s live on the device and
//!   pipelines/bind-group layouts are exposed so a caller (e.g. the dory-core
//!   GPU program) can pre-create bind groups at init and record a whole token
//!   forward into a single `wgpu::CommandEncoder` with no per-token allocation.
//!
//! The CPU kernels remain the reference; the `tests/gpu_*.rs` files check CPU
//! vs GPU parity on the actual adapter.

use thiserror::Error;

// Re-exported so downstream crates (dory-core) can name wgpu types
// (CommandEncoder, BindGroup, ...) without depending on wgpu directly.
pub use wgpu;

/// Errors produced by the GPU backend.
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    #[error("GPU device error: {0}")]
    Device(String),
    #[error("GPU buffer mapping failed: {0}")]
    Mapping(String),
    #[error("GPU shape mismatch: {0}")]
    Shape(String),
    #[error("GPU submission failed: {0}")]
    Submit(String),
}

/// Matmul compute shader: one invocation per output element.
///
/// ```wgsl
/// out[t, of] = sum_i x[t, i] * w[of, i]
/// ```
/// Shapes: `x` `[rows, in_features]`, `w` `[out_features, in_features]`,
/// `out` `[rows, out_features]`, all row-major `f32`.
const MATMUL_WGSL: &str = r#"
struct Params {
    rows: u32,
    in_features: u32,
    out_features: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.rows * params.out_features;
    if (idx >= total) {
        return;
    }
    let t = idx / params.out_features;
    let o = idx % params.out_features;
    var acc = 0.0;
    for (var i = 0u; i < params.in_features; i = i + 1u) {
        acc = acc + x[t * params.in_features + i] * w[o * params.in_features + i];
    }
    out[idx] = acc;
}
"#;

/// RMSNorm compute shader: one workgroup (256 threads) per row, with a
/// workgroup reduction for the sum of squares, then in-place normalize+gain.
const NORMS_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    eps: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let cols = params.cols;
    let base = wid.x * cols;
    var sum = 0.0;
    for (var i = lid.x; i < cols; i = i + 256u) {
        let v = x[base + i];
        sum = sum + v * v;
    }
    red[lid.x] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s / 2u) {
        if (lid.x < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
        }
        workgroupBarrier();
    }
    let mean = red[0] / f32(cols);
    let rsqrt = 1.0 / sqrt(mean + params.eps);
    for (var i = lid.x; i < cols; i = i + 256u) {
        out[base + i] = x[base + i] * rsqrt * w[i];
    }
}
"#;

/// GQA attention, two kernels with a materialized scores buffer (vertical
/// slice; flash attention comes later). Assumes `head_dim == 128`.
///
/// Kernel A (scores): one workgroup of 128 threads per (query, head) row;
/// three passes over the keys (max, sum-exp, write normalized probabilities).
/// Kernel B (weighted values): each thread owns one head_dim channel and
/// accumulates `p_j * v_j` over all visible keys.
const ATTN_SCORES_WGSL: &str = r#"
struct Params {
    n_q: u32,
    n_kv: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    q_offset: u32,
    scale: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let hd = params.hd;
    let heads = params.heads;
    let kv_heads = params.kv_heads;
    let rep = heads / kv_heads;
    let row_stride = params.q_offset + params.n_q;
    let i = wid.x / heads;
    let h = wid.x % heads;
    let kvh = h / rep;
    let abs_pos = params.q_offset + i;
    let q_base = (i * heads + h) * hd;
    let scale = params.scale;

    // pass 1: row max of scores
    var m = -3.402823466e38;
    for (var j = lid.x; j <= abs_pos; j = j + 128u) {
        let kb = (j * kv_heads + kvh) * hd;
        var dot = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            dot = dot + q[q_base + d] * k[kb + d];
        }
        let sc = dot * scale;
        if (sc > m) { m = sc; }
    }
    red[lid.x] = m;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s / 2u) {
        if (lid.x < s) { red[lid.x] = max(red[lid.x], red[lid.x + s]); }
        workgroupBarrier();
    }
    let mx = red[0];
    workgroupBarrier();

    // pass 2: sum of exp(score - max)
    var sum = 0.0;
    for (var j = lid.x; j <= abs_pos; j = j + 128u) {
        let kb = (j * kv_heads + kvh) * hd;
        var dot = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            dot = dot + q[q_base + d] * k[kb + d];
        }
        sum = sum + exp(dot * scale - mx);
    }
    red[lid.x] = sum;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s / 2u) {
        if (lid.x < s) { red[lid.x] = red[lid.x] + red[lid.x + s]; }
        workgroupBarrier();
    }
    let denom = red[0];

    // pass 3: write normalized probabilities
    for (var j = lid.x; j <= abs_pos; j = j + 128u) {
        let kb = (j * kv_heads + kvh) * hd;
        var dot = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) {
            dot = dot + q[q_base + d] * k[kb + d];
        }
        scores[wid.x * row_stride + j] = exp(dot * scale - mx) / denom;
    }
}
"#;

const ATTN_WEIGHTED_WGSL: &str = r#"
struct Params {
    n_q: u32,
    n_kv: u32,
    heads: u32,
    kv_heads: u32,
    hd: u32,
    q_offset: u32,
    scale: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let hd = params.hd;
    let heads = params.heads;
    let kv_heads = params.kv_heads;
    let rep = heads / kv_heads;
    let row_stride = params.q_offset + params.n_q;
    let i = wid.x / heads;
    let h = wid.x % heads;
    let kvh = h / rep;
    let abs_pos = params.q_offset + i;
    let d = lid.x;
    if (d >= hd) { return; }
    var acc = 0.0;
    for (var j = 0u; j <= abs_pos; j = j + 1u) {
        let p = scores[wid.x * row_stride + j];
        acc = acc + p * v[(j * kv_heads + kvh) * hd + d];
    }
    out[(i * heads + h) * hd + d] = acc;
}
"#;

/// Tiled matmul for single-token decode (`rows == 1`), the token-generation
/// hot path. Each workgroup of 64 threads computes 64 output features;
/// weights are read coalesced in 32-wide K-tiles through workgroup shared
/// memory. Weights are uploaded once and cached on the device as
/// [`GpuWeight`], so per-token work is only the small activation upload.
const DECODE_MATMUL_WGSL: &str = r#"
struct Params {
    rows: u32,
    in_features: u32,
    out_features: u32,
    dtype: u32, // 0 = f32 words, 1 = packed BF16 pairs
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE_K: u32 = 32u;
var<workgroup> xs: array<f32, 32>;
// 64 output rows x TILE_K, padded stride (TILE_K+1) to avoid shared-memory
// bank conflicts in the inner loop (ws[row * 33 + j]: consecutive threads hit
// consecutive banks).
var<workgroup> ws: array<f32, 2112>; // 64 * 33

fn load_w(idx: u32) -> f32 {
    if (params.dtype == 1u) {
        let word = w[idx / 2u];
        let shift = (idx % 2u) * 16u;
        let b = (word >> shift) & 0xFFFFu;
        return bitcast<f32>(b << 16u);
    } else {
        return bitcast<f32>(w[idx]);
    }
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k_total = params.in_features;
    let n_total = params.out_features;
    let o = wid.x * 64u + lid.x;
    // four accumulators break the serial FMA dependency chain (the CPU
    // dot_f32 uses the same 4-way pattern)
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    for (var k0 = 0u; k0 < k_total; k0 = k0 + TILE_K) {
        if (lid.x < TILE_K) {
            if (k0 + lid.x < k_total) {
                xs[lid.x] = x[k0 + lid.x];
            } else {
                xs[lid.x] = 0.0;
            }
        }
        // Unrolled 4x: issue four independent weight loads before the shared
        // stores, raising memory-level parallelism per thread without
        // increasing shared-memory footprint (occupancy stays high).
        let c = lid.x % TILE_K;
        let r_base = lid.x / TILE_K;
        let row_base = wid.x * 64u;
        let k_ok = k0 + c < k_total;
        for (var t = 0u; t < 32u; t = t + 4u) {
            let r0 = r_base + 2u * t;
            let r1 = r0 + 2u;
            let r2 = r1 + 2u;
            let r3 = r2 + 2u;
            let g0 = row_base + r0;
            let g1 = row_base + r1;
            let g2 = row_base + r2;
            let g3 = row_base + r3;
            var v0 = 0.0;
            var v1 = 0.0;
            var v2 = 0.0;
            var v3 = 0.0;
            if (k_ok && g0 < n_total) {
                v0 = load_w(g0 * k_total + k0 + c);
            }
            if (k_ok && g1 < n_total) {
                v1 = load_w(g1 * k_total + k0 + c);
            }
            if (k_ok && g2 < n_total) {
                v2 = load_w(g2 * k_total + k0 + c);
            }
            if (k_ok && g3 < n_total) {
                v3 = load_w(g3 * k_total + k0 + c);
            }
            ws[r0 * (TILE_K + 1u) + c] = v0;
            ws[r1 * (TILE_K + 1u) + c] = v1;
            ws[r2 * (TILE_K + 1u) + c] = v2;
            ws[r3 * (TILE_K + 1u) + c] = v3;
        }
        workgroupBarrier();
        for (var j = 0u; j < TILE_K; j = j + 4u) {
            acc0 = acc0 + ws[lid.x * (TILE_K + 1u) + j] * xs[j];
            acc1 = acc1 + ws[lid.x * (TILE_K + 1u) + j + 1u] * xs[j + 1u];
            acc2 = acc2 + ws[lid.x * (TILE_K + 1u) + j + 2u] * xs[j + 2u];
            acc3 = acc3 + ws[lid.x * (TILE_K + 1u) + j + 3u] * xs[j + 3u];
        }
        workgroupBarrier();
    }
    if (o < n_total) {
        out[o] = (acc0 + acc1) + (acc2 + acc3);
    }
}
"#;

/// Tiled matmul for single-token decode (`rows == 1`) with packed symmetric
/// INT4 weights (`dtype & 0xFF == 2`, `group_size = dtype >> 8`).
///
/// Uses the exact same 4-binding layout as [`DECODE_MATMUL_WGSL`]:
/// - binding 0: `x` (`array<f32>`, length `in_features`)
/// - binding 1: `w` (`array<u32>`): planar `[packed_words | scale_words]`
///   where `packed_words` is `out_features * ceil(in_features / 8)` (8 offset-
///   binary nibbles per `u32`, `q = nibble - 8`) and `scale_words` is
///   `out_features * ceil(in_features / group_size)` (`f32` bitcast to `u32`).
/// - binding 2: `out` (`array<f32>`, dynamic offset)
/// - binding 3: `params` (`Params`, 16 bytes)
///
/// Workgroup layout: 64 threads = 16 lanes along K (`tx`) x 4 row groups (`ty`),
/// with each row group processing 2 output rows (8 output rows per workgroup).
/// Across 16 lanes, each row reads 16 consecutive `u32` words = 64 bytes
/// (1 coalesced RDNA3 cache line = 1 full 128-element group).
const DECODE_MATMUL_INT4_WGSL: &str = r#"
struct Params {
    rows: u32,
    in_features: u32,
    out_features: u32,
    dtype: u32, // (dtype & 0xFF) == 2, group_size = dtype >> 8 (0 -> 128)
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE_K: u32 = 128u;
const LANES_K: u32 = 16u;
const ROWS_PER_WG: u32 = 8u;

var<workgroup> red0: array<f32, 64>; // 4 row-groups * 16 lanes
var<workgroup> red1: array<f32, 64>;

fn dot8_u4(word: u32, x0: f32, x1: f32, x2: f32, x3: f32, x4: f32, x5: f32, x6: f32, x7: f32) -> f32 {
    let d0 = f32(word & 0xFu) * x0 + f32((word >> 4u) & 0xFu) * x1;
    let d1 = f32((word >> 8u) & 0xFu) * x2 + f32((word >> 12u) & 0xFu) * x3;
    let d2 = f32((word >> 16u) & 0xFu) * x4 + f32((word >> 20u) & 0xFu) * x5;
    let d3 = f32((word >> 24u) & 0xFu) * x6 + f32((word >> 28u) & 0xFu) * x7;
    return (d0 + d1) + (d2 + d3);
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let k_total = params.in_features;
    let n_total = params.out_features;
    let gs_raw = params.dtype >> 8u;
    let group_size = select(gs_raw, 128u, gs_raw == 0u);
    let wpr = (k_total + 7u) / 8u;
    let gpr = (k_total + group_size - 1u) / group_size;
    let scale_offset = n_total * wpr;

    let tx = lid.x % LANES_K;
    let ty = lid.x / LANES_K;
    let row0 = wid.x * ROWS_PER_WG + ty * 2u;
    let row1 = row0 + 1u;
    let has_r0 = row0 < n_total;
    let has_r1 = row1 < n_total;

    let p_base0 = row0 * wpr;
    let p_base1 = row1 * wpr;
    let s_base0 = scale_offset + row0 * gpr;
    let s_base1 = scale_offset + row1 * gpr;

    var acc0 = 0.0;
    var acc1 = 0.0;

    if (group_size == 128u && (k_total % 128u) == 0u) {
        // Fast path: aligned 128-element groups, no K-loop barriers, no bounds
        // checks or integer division. Each 16-lane row reads one 64-byte cache
        // line (16 consecutive u32 words = 128 nibbles) per group. `x` stays
        // hot in L1/L2 cache and is loaded once for both rows.
        for (var g = 0u; g < gpr; g = g + 1u) {
            let k_base = g * 128u + tx * 8u;
            let x0 = x[k_base];
            let x1 = x[k_base + 1u];
            let x2 = x[k_base + 2u];
            let x3 = x[k_base + 3u];
            let x4 = x[k_base + 4u];
            let x5 = x[k_base + 5u];
            let x6 = x[k_base + 6u];
            let x7 = x[k_base + 7u];
            let x_sum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            let wi = g * 16u + tx;

            if (has_r0) {
                let w0 = w[p_base0 + wi];
                let sc0 = bitcast<f32>(w[s_base0 + g]);
                acc0 = acc0 + (dot8_u4(w0, x0, x1, x2, x3, x4, x5, x6, x7) - 8.0 * x_sum) * sc0;
            }
            if (has_r1) {
                let w1 = w[p_base1 + wi];
                let sc1 = bitcast<f32>(w[s_base1 + g]);
                acc1 = acc1 + (dot8_u4(w1, x0, x1, x2, x3, x4, x5, x6, x7) - 8.0 * x_sum) * sc1;
            }
        }
    } else {
        for (var k0 = 0u; k0 < k_total; k0 = k0 + TILE_K) {
            let word_idx = (k0 / 8u) + tx;
            if (word_idx < wpr) {
                let kb = k0 + tx * 8u;
                let x0 = select(0.0, x[kb], kb < k_total);
                let x1 = select(0.0, x[kb + 1u], kb + 1u < k_total);
                let x2 = select(0.0, x[kb + 2u], kb + 2u < k_total);
                let x3 = select(0.0, x[kb + 3u], kb + 3u < k_total);
                let x4 = select(0.0, x[kb + 4u], kb + 4u < k_total);
                let x5 = select(0.0, x[kb + 5u], kb + 5u < k_total);
                let x6 = select(0.0, x[kb + 6u], kb + 6u < k_total);
                let x7 = select(0.0, x[kb + 7u], kb + 7u < k_total);
                let x_sum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                let g_idx = (word_idx * 8u) / group_size;

                if (has_r0) {
                    let w0 = w[p_base0 + word_idx];
                    let sc0 = bitcast<f32>(w[s_base0 + g_idx]);
                    acc0 = acc0 + (dot8_u4(w0, x0, x1, x2, x3, x4, x5, x6, x7) - 8.0 * x_sum) * sc0;
                }
                if (has_r1) {
                    let w1 = w[p_base1 + word_idx];
                    let sc1 = bitcast<f32>(w[s_base1 + g_idx]);
                    acc1 = acc1 + (dot8_u4(w1, x0, x1, x2, x3, x4, x5, x6, x7) - 8.0 * x_sum) * sc1;
                }
            }
        }
    }

    let r_idx = ty * LANES_K + tx;
    red0[r_idx] = acc0;
    red1[r_idx] = acc1;
    workgroupBarrier();

    if (tx == 0u) {
        if (has_r0) {
            var s = 0.0;
            for (var i = 0u; i < LANES_K; i = i + 1u) {
                s = s + red0[r_idx + i];
            }
            out[row0] = s;
        }
        if (has_r1) {
            var s = 0.0;
            for (var i = 0u; i < LANES_K; i = i + 1u) {
                s = s + red1[r_idx + i];
            }
            out[row1] = s;
        }
    }
}
"#;

/// Storage encoding of a [`GpuWeight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuWeightDtype {
    F32,
    Bf16,
    Int4 { group_size: usize },
}

/// A weight matrix cached on the GPU device (uploaded once at init).
pub struct GpuWeight {
    buffer: wgpu::Buffer,
    pub out_features: usize,
    pub in_features: usize,
    dtype: GpuWeightDtype,
}

impl GpuWeight {
    /// the device buffer holding the packed weight words (and scales for INT4)
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    /// storage dtype of the weight
    pub fn dtype(&self) -> GpuWeightDtype {
        self.dtype
    }
    /// whether the weight is stored as packed BF16 pairs (dtype=1 in shaders)
    pub fn is_bf16(&self) -> bool {
        matches!(self.dtype, GpuWeightDtype::Bf16)
    }
    /// whether the weight is stored as packed symmetric INT4 (dtype=2 in shaders)
    pub fn is_int4(&self) -> bool {
        matches!(self.dtype, GpuWeightDtype::Int4 { .. })
    }
    /// uniform `params.dtype` word expected by the decode matmul shaders
    pub fn dtype_param(&self) -> u32 {
        match self.dtype {
            GpuWeightDtype::F32 => 0,
            GpuWeightDtype::Bf16 => 1,
            GpuWeightDtype::Int4 { group_size } => 2u32 | ((group_size as u32) << 8),
        }
    }
    /// workgroup count along X for the decode matmul pipeline matching this weight
    pub fn decode_workgroups(&self) -> u32 {
        if self.is_int4() {
            (self.out_features as u32).div_ceil(8)
        } else {
            (self.out_features as u32).div_ceil(64)
        }
    }
}

/// A device-resident buffer of `f32` elements. Created once at init and
/// reused across tokens; contents are updated with [`GpuContext::write_f32`]
/// (queue-ordered, before the next submit) or by recorded kernels.
pub struct DeviceBuffer {
    buffer: wgpu::Buffer,
    len: usize,
}

impl DeviceBuffer {
    /// length in `f32` elements
    pub fn len(&self) -> usize {
        self.len
    }
    /// whether the buffer holds zero elements
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// the underlying wgpu buffer
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// Sequential gated-delta-rule decode step for GDP, equivalent to the CPU
/// chunked form (`gdp_chunk`) for one token's `r` virtual steps:
///   S <- S * e^{g_j} + beta_j k_j (v_j - k_j^T S)^T ; out_j = q_j @ S
/// One workgroup (256 threads) per value group `gm`; the key head is
/// `h = gm / ng` (hk key heads are SHARED across the ng value groups, matching
/// `gdp_chunk`). State lives in workgroup shared memory during the call and is
/// written back to the global state buffer at the end.
///
/// Layouts (all row-major f32), matching `gdp_chunk` for `c = r`:
/// - `q`:     `[r, hk, dk]`, or `[hk, dk]` when `q_last_only` (flag bit 0) — q is
///   nonzero only on the LAST virtual step of a token, so the compact form
///   avoids a fill/scatter kernel; out is 0 on the other steps.
/// - `k`:     `[r, hk, dk]`
/// - `v`:     `[r, groups, dv]`
/// - `beta`:  `[r, groups]`
/// - `decay`: `[r, groups]`, or `[groups]` when `decay_first_only` (flag bit 1) —
///   decay is nonzero only on the FIRST virtual step of a token.
/// - `state`: `[groups, dk*dv]` (group-major), updated in place
/// - `out`:   `[groups, r, dv]` (group-major)
const GDP_DECODE_WGSL: &str = r#"
struct Params {
    groups: u32,
    hk: u32,
    ng: u32,
    r: u32,
    dk: u32,
    dv: u32,
    flags: u32, // bit0: q_last_only, bit1: decay_first_only
    pad: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read> decay: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<uniform> params: Params;

var<workgroup> S: array<f32, 2048>;   // dk*dv <= 64*32
var<workgroup> delta: array<f32, 32>; // dv <= 32

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let groups = params.groups;
    let hk = params.hk;
    let ng = params.ng;
    let r = params.r;
    let dk = params.dk;
    let dv = params.dv;
    let q_last_only = (params.flags & 1u) != 0u;
    let decay_first_only = (params.flags & 2u) != 0u;
    let gm = wid.x;
    let h = gm / ng;
    let state_elems = dk * dv;
    let state_base = gm * state_elems;

    // load state into shared memory
    for (var idx = lid.x; idx < state_elems; idx = idx + 256u) {
        S[idx] = state[state_base + idx];
    }
    workgroupBarrier();

    for (var j = 0u; j < r; j = j + 1u) {
        var g = 0.0;
        if (decay_first_only) {
            if (j == 0u) { g = decay[gm]; }
        } else {
            g = decay[j * groups + gm];
        }
        let b = beta[j * groups + gm];
        let k_base = (j * hk + h) * dk;
        let v_base = (j * groups + gm) * dv;

        // decay: S *= exp(g)
        let eg = exp(g);
        for (var idx = lid.x; idx < state_elems; idx = idx + 256u) {
            S[idx] = S[idx] * eg;
        }
        workgroupBarrier();

        // delta = v_j - k_j @ S   (dv threads, each a serial dot over dk)
        if (lid.x < dv) {
            let dvo = lid.x;
            var acc = v[v_base + dvo];
            for (var dk_i = 0u; dk_i < dk; dk_i = dk_i + 1u) {
                acc = acc - k[k_base + dk_i] * S[dk_i * dv + dvo];
            }
            delta[dvo] = acc;
        }
        workgroupBarrier();

        // S += beta * k_j outer delta
        for (var idx = lid.x; idx < state_elems; idx = idx + 256u) {
            let dk_i = idx / dv;
            let dvo = idx % dv;
            S[idx] = S[idx] + b * k[k_base + dk_i] * delta[dvo];
        }
        workgroupBarrier();

        // out_j = q_j @ S (zero on non-query steps when q_last_only)
        var has_q = true;
        var q_base = 0u;
        if (q_last_only) {
            if (j == r - 1u) { q_base = h * dk; } else { has_q = false; }
        } else {
            q_base = (j * hk + h) * dk;
        }
        if (lid.x < dv) {
            let dvo = lid.x;
            if (has_q) {
                var acc = 0.0;
                for (var dk_i = 0u; dk_i < dk; dk_i = dk_i + 1u) {
                    acc = acc + q[q_base + dk_i] * S[dk_i * dv + dvo];
                }
                out[(gm * r + j) * dv + dvo] = acc;
            } else {
                out[(gm * r + j) * dv + dvo] = 0.0;
            }
        }
        workgroupBarrier();
    }

    // write state back
    for (var idx = lid.x; idx < state_elems; idx = idx + 256u) {
        state[state_base + idx] = S[idx];
    }
}
"#;

/// Generic elementwise shader: one invocation per element, operation selected
/// by a params enum so a single pipeline covers every elementwise combo used
/// by the forward pass. `b` and `c` are bindable with dynamic offsets so
/// per-layer / per-loop-step constant vectors can live in one shared buffer.
///
/// Ops (params.op):
///   0 SILU        out = silu(a)                       (x / (1 + exp(-x)))
///   1 RELU2       out = relu2(a)                      (x>0 ? x*x : 0)
///   2 SIGMOID     out = sigmoid(a)
///   3 SOFTPLUS    out = softplus(a)                   (x>20 ? x : log(1+exp(x)))
///   4 SCALE       out = a * params.scale
///   5 ADD         out = a + b
///   6 MUL         out = a * b
///   7 GAMMA_BETA  out = (1 + b) * a + c               (loop conditioning / seam entry)
///   8 ADD_MUL     out = a + b * c                     (seam input mixing)
///   9 STATE_MIX   out = a + b * (c - a)               (state_update_step)
///  10 AFFINE_ACT  out = b * act(a + c)                act: 0=identity 1=sigmoid 2=softplus
///  11 COPY        out = a
///
/// `out` may alias `a` (in-place); each invocation touches only index `i`, so
/// this is race-free.
const ELEMENTWISE_WGSL: &str = r#"
struct Params {
    count: u32,
    op: u32,
    act: u32,
    scale: f32,
};

@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> c: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn silu_f(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn sigmoid_f(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn softplus_f(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    return log(1.0 + exp(x));
}
fn relu2_f(x: f32) -> f32 {
    if (x > 0.0) { return x * x; }
    return 0.0;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    let av = a[i];
    let op = params.op;
    var r = 0.0;
    if (op == 0u) {
        r = silu_f(av);
    } else if (op == 1u) {
        r = relu2_f(av);
    } else if (op == 2u) {
        r = sigmoid_f(av);
    } else if (op == 3u) {
        r = softplus_f(av);
    } else if (op == 4u) {
        r = av * params.scale;
    } else if (op == 5u) {
        r = av + b[i];
    } else if (op == 6u) {
        r = av * b[i];
    } else if (op == 7u) {
        r = (1.0 + b[i]) * av + c[i];
    } else if (op == 8u) {
        r = av + b[i] * c[i];
    } else if (op == 9u) {
        r = av + b[i] * (c[i] - av);
    } else if (op == 10u) {
        let t = av + c[i];
        var act_v = t;
        if (params.act == 1u) { act_v = sigmoid_f(t); }
        if (params.act == 2u) { act_v = softplus_f(t); }
        r = b[i] * act_v;
    } else if (op == 11u) {
        r = av; // COPY
    }
    out[i] = r;
}
"#;

/// Row-wise L2 normalization, in place: `x[row] *= rsqrt(sum(x[row]^2) + eps)`.
/// Matches `dory_kernels::l2_norm_rows_inplace` (reference eps = 1e-6).
/// One workgroup (256 threads) per row with a workgroup reduction.
const L2_NORM_WGSL: &str = r#"
struct Params {
    rows: u32,
    dim: u32,
    eps: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let dim = params.dim;
    let base = wid.x * dim;
    var sum = 0.0;
    for (var i = lid.x; i < dim; i = i + 256u) {
        let v = x[base + i];
        sum = sum + v * v;
    }
    red[lid.x] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s / 2u) {
        if (lid.x < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
        }
        workgroupBarrier();
    }
    let rsqrt = 1.0 / sqrt(red[0] + params.eps);
    for (var i = lid.x; i < dim; i = i + 256u) {
        x[base + i] = x[base + i] * rsqrt;
    }
}
"#;

/// Depthwise causal conv1d, single-row decode form with carried history,
/// matching `dory_kernels::causal_conv1d_depthwise` for `rows == 1`:
///   out[c] = W[g, hist] * input[c] + sum_{w<hist} W[g, w] * state[g, w]
///   state[g] <- shift left by one, append input[c]
/// where `g = channel_offset + c` indexes the global channel (the weight and
/// state arrays are `[total_channels, width]` / `[total_channels, hist]`).
/// One invocation per channel; each invocation owns its channel's state slice,
/// so the in-place history update is race-free.
const CONV1D_DECODE_WGSL: &str = r#"
struct Params {
    channels: u32,
    width: u32,
    channel_offset: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) { return; }
    let width = params.width;
    let hist = width - 1u;
    let g = params.channel_offset + c;
    let wbase = g * width;
    let sbase = g * hist;
    var acc = weight[wbase + hist] * input[c];
    for (var w = 0u; w < hist; w = w + 1u) {
        acc = acc + weight[wbase + w] * state[sbase + w];
    }
    out[c] = acc;
    // history update: shift left by one, append the newest input
    for (var j = 0u; j + 1u < hist; j = j + 1u) {
        state[sbase + j] = state[sbase + j + 1u];
    }
    if (hist > 0u) {
        state[sbase + hist - 1u] = input[c];
    }
}
"#;

/// Grouped RMSNorm, in place, matching `dory_kernels::rms_norm_grouped_inplace`:
/// each row is split into `groups` chunks of `group_size`; each chunk is
/// normalized by `rsqrt(mean(x^2) + eps)` and scaled by the flat weight
/// `[groups * group_size]` (the same weight for every row). One workgroup
/// (256 threads) per (row, group) with a workgroup reduction.
const GROUPED_NORM_WGSL: &str = r#"
struct Params {
    rows: u32,
    groups: u32,
    group_size: u32,
    eps: f32,
};

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let gs = params.group_size;
    let groups = params.groups;
    let row = wid.x / groups;
    let g = wid.x % groups;
    let base = row * groups * gs + g * gs;
    var sum = 0.0;
    for (var i = lid.x; i < gs; i = i + 256u) {
        let v = x[base + i];
        sum = sum + v * v;
    }
    red[lid.x] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s / 2u) {
        if (lid.x < s) {
            red[lid.x] = red[lid.x] + red[lid.x + s];
        }
        workgroupBarrier();
    }
    let rsqrt = 1.0 / sqrt(red[0] / f32(gs) + params.eps);
    for (var i = lid.x; i < gs; i = i + 256u) {
        x[base + i] = x[base + i] * rsqrt * w[g * gs + i];
    }
}
"#;

/// Extract the last virtual step of the GDP decode output:
/// `dst[gm*dv + d] = src[gm*r*dv + (r-1)*dv + d]`, i.e. the `[groups, r, dv]`
/// group-major out of the GDP kernel gathered to `[groups, dv]` (the per-token
/// `out_token` layout used by the gating / grouped-norm / out_proj.
const GDP_EXTRACT_WGSL: &str = r#"
struct Params {
    groups: u32,
    r: u32,
    dv: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = params.groups * params.dv;
    if (i >= total) { return; }
    let gm = i / params.dv;
    let d = i % params.dv;
    dst[i] = src[gm * params.r * params.dv + (params.r - 1u) * params.dv + d];
}
"#;

/// GPU compute context: device, queue and the compute pipelines.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    norm_pipeline: wgpu::ComputePipeline,
    norm_bind_group_layout: wgpu::BindGroupLayout,
    attn_scores_pipeline: wgpu::ComputePipeline,
    attn_scores_bgl: wgpu::BindGroupLayout,
    attn_weighted_pipeline: wgpu::ComputePipeline,
    attn_weighted_bgl: wgpu::BindGroupLayout,
    decode_pipeline: wgpu::ComputePipeline,
    decode_int4_pipeline: wgpu::ComputePipeline,
    gdp_decode_pipeline: wgpu::ComputePipeline,
    gdp_decode_bgl: wgpu::BindGroupLayout,
    elementwise_pipeline: wgpu::ComputePipeline,
    elementwise_bgl: wgpu::BindGroupLayout,
    l2norm_pipeline: wgpu::ComputePipeline,
    l2norm_bgl: wgpu::BindGroupLayout,
    conv_decode_pipeline: wgpu::ComputePipeline,
    conv_decode_bgl: wgpu::BindGroupLayout,
    grouped_norm_pipeline: wgpu::ComputePipeline,
    grouped_norm_bgl: wgpu::BindGroupLayout,
    gdp_extract_pipeline: wgpu::ComputePipeline,
    gdp_extract_bgl: wgpu::BindGroupLayout,
    has_timestamp_query: bool,
    max_storage_buffer_binding_size: u64,
    /// human-readable adapter name (e.g. "AMD Radeon 780M Graphics (RADV ...)")
    pub adapter_name: String,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    storage_entry_dyn(binding, read_only, false)
}

fn storage_entry_dyn(
    binding: u32,
    read_only: bool,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: dynamic,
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

fn make_attn_bgl(device: &wgpu::Device, label: &str) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    label: &str,
    wgsl: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl GpuContext {
    /// Initialize the GPU context (sync wrapper over the async wgpu setup).
    /// Returns [`GpuError::NoAdapter`] on machines without a usable GPU.
    pub fn init() -> Result<Self, GpuError> {
        pollster::block_on(Self::init_async())
    }

    async fn init_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;
        let adapter_name = adapter
            .get_info()
            .name
            .to_string();
        let adapter_limits = adapter.limits();
        let has_timestamp_query = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size as u64;
        let limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            min_storage_buffer_offset_alignment: adapter_limits.min_storage_buffer_offset_alignment,
            min_uniform_buffer_offset_alignment: adapter_limits.min_uniform_buffer_offset_alignment,
            // Double-buffered matmul tiles need >16 KiB of workgroup shared memory.
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .min(65536),
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("dory-kernels"),
                    required_features: if has_timestamp_query {
                        wgpu::Features::TIMESTAMP_QUERY
                    } else {
                        wgpu::Features::empty()
                    },
                    required_limits: limits,
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dory-matmul-bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                // out binding is dynamic so a matmul can write directly into
                // a slice of a larger buffer (e.g. the GQA KV-cache tail)
                storage_entry_dyn(2, false, true),
                uniform_entry(3),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dory-matmul-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dory-matmul-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MATMUL_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dory-matmul"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let norm_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dory-norm-bgl"),
                entries: &[
                    storage_entry(0, true),
                    storage_entry(1, false),
                    // weight binding is dynamic so all norm gains can live in
                    // one shared constant buffer selected by offset
                    storage_entry_dyn(2, true, true),
                    uniform_entry(3),
                ],
            });
        let norm_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dory-norm-layout"),
            bind_group_layouts: &[&norm_bind_group_layout],
            push_constant_ranges: &[],
        });
        let norm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dory-norm-wgsl"),
            source: wgpu::ShaderSource::Wgsl(NORMS_WGSL.into()),
        });
        let norm_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dory-norm"),
            layout: Some(&norm_pipeline_layout),
            module: &norm_shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let attn_scores_bgl = make_attn_bgl(&device, "dory-attn-scores-bgl");
        let attn_weighted_bgl = make_attn_bgl(&device, "dory-attn-weighted-bgl");
        let attn_scores_pipeline =
            make_pipeline(&device, &attn_scores_bgl, "dory-attn-scores", ATTN_SCORES_WGSL);
        let attn_weighted_pipeline = make_pipeline(
            &device,
            &attn_weighted_bgl,
            "dory-attn-weighted",
            ATTN_WEIGHTED_WGSL,
        );

        let decode_pipeline =
            make_pipeline(&device, &bind_group_layout, "dory-decode-matmul", DECODE_MATMUL_WGSL);
        let decode_int4_pipeline = make_pipeline(
            &device,
            &bind_group_layout,
            "dory-decode-matmul-int4",
            DECODE_MATMUL_INT4_WGSL,
        );
        let gdp_entries: Vec<wgpu::BindGroupLayoutEntry> = vec![
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, false), // state read_write
            storage_entry(6, false), // out read_write
            uniform_entry(7),
        ];
        let gdp_decode_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dory-gdp-decode-bgl"),
            entries: &gdp_entries,
        });
        let gdp_decode_pipeline = make_pipeline(
            &device,
            &gdp_decode_bgl,
            "dory-gdp-decode",
            GDP_DECODE_WGSL,
        );

        // elementwise: b and c bindings are dynamic (constant vectors); `a` is
        // read_write because in-place ops bind the same buffer as `a` and `out`
        // (a buffer cannot be both STORAGE_READ and STORAGE_READ_WRITE in one
        // dispatch).
        let elementwise_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dory-elementwise-bgl"),
            entries: &[
                storage_entry(0, false),
                storage_entry_dyn(1, true, true),
                storage_entry_dyn(2, true, true),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        });
        let elementwise_pipeline = make_pipeline(
            &device,
            &elementwise_bgl,
            "dory-elementwise",
            ELEMENTWISE_WGSL,
        );

        let l2norm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dory-l2norm-bgl"),
            entries: &[storage_entry(0, false), uniform_entry(1)],
        });
        let l2norm_pipeline =
            make_pipeline(&device, &l2norm_bgl, "dory-l2norm", L2_NORM_WGSL);

        let conv_decode_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dory-conv-decode-bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        });
        let conv_decode_pipeline = make_pipeline(
            &device,
            &conv_decode_bgl,
            "dory-conv-decode",
            CONV1D_DECODE_WGSL,
        );

        let grouped_norm_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dory-grouped-norm-bgl"),
                entries: &[
                    storage_entry(0, false),
                    storage_entry_dyn(1, true, true),
                    uniform_entry(2),
                ],
            });
        let grouped_norm_pipeline = make_pipeline(
            &device,
            &grouped_norm_bgl,
            "dory-grouped-norm",
            GROUPED_NORM_WGSL,
        );

        let gdp_extract_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dory-gdp-extract-bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                uniform_entry(2),
            ],
        });
        let gdp_extract_pipeline = make_pipeline(
            &device,
            &gdp_extract_bgl,
            "dory-gdp-extract",
            GDP_EXTRACT_WGSL,
        );

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            norm_pipeline,
            norm_bind_group_layout,
            attn_scores_pipeline,
            attn_scores_bgl,
            attn_weighted_pipeline,
            attn_weighted_bgl,
            decode_pipeline,
            decode_int4_pipeline,
            gdp_decode_pipeline,
            gdp_decode_bgl,
            elementwise_pipeline,
            elementwise_bgl,
            l2norm_pipeline,
            l2norm_bgl,
            conv_decode_pipeline,
            conv_decode_bgl,
            grouped_norm_pipeline,
            grouped_norm_bgl,
            gdp_extract_pipeline,
            gdp_extract_bgl,
            has_timestamp_query,
            max_storage_buffer_binding_size,
            adapter_name,
        })
    }

    /// GPU matmul: `out = x @ W^T`.
    ///
    /// - `x`: `[rows, in_features]` `f32`
    /// - `w`: `[out_features, in_features]` `f32`
    /// - `out`: `[rows, out_features]` `f32`, filled by the GPU
    ///
    /// Weights are uploaded as `f32` per call in this vertical slice; for the
    /// full model the converted weight buffers should be cached on the device.
    pub fn linear_f32(
        &self,
        x: &[f32],
        rows: usize,
        w: &[f32],
        out_features: usize,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        if out_features == 0 || !w.len().is_multiple_of(out_features) {
            return Err(GpuError::Shape("bad weight shape".into()));
        }
        let in_features = w.len() / out_features;
        if x.len() != rows * in_features || out.len() != rows * out_features {
            return Err(GpuError::Shape(format!(
                "linear_f32: x={} out={} rows={rows} in={in_features} out_features={out_features}",
                x.len(),
                out.len()
            )));
        }
        let total = rows * out_features;
        if total == 0 {
            return Ok(());
        }

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let mk = |label: &str, bytes: usize| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4) as u64,
                usage: storage,
                mapped_at_creation: false,
            })
        };
        let x_buf = mk("x", x.len() * 4);
        let w_buf = mk("w", w.len() * 4);
        let out_buf = mk("out", out.len() * 4);
        self.queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(x));
        self.queue.write_buffer(&w_buf, 0, bytemuck::cast_slice(w));

        let params_data = [
            rows as u32,
            in_features as u32,
            out_features as u32,
            0u32,
        ];
        let params = bytemuck::bytes_of(&params_data);
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: params.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&params_buf, 0, params);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dory-matmul-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out-staging"),
            size: (out.len() * 4).max(4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dory-matmul-encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dory-matmul-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[0]); // dynamic out offset
            let workgroups = (total as u32).div_ceil(64);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, (out.len() * 4) as u64);
        self.queue
            .submit(std::iter::once(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::Mapping(e.to_string()))?
            .map_err(|e| GpuError::Mapping(e.to_string()))?;
        {
            let view = staging.slice(..).get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        staging.unmap();
        Ok(())
    }

    /// GPU RMSNorm, in place: `x[row] *= rsqrt(mean(x[row]^2) + eps) * weight`.
    ///
    /// - `x`: `[rows, cols]` `f32`, normalized in place
    /// - `weight`: `[cols]` gain vector
    ///
    /// One workgroup of 256 threads per row; the sum-of-squares uses a
    /// workgroup reduction, matching `dory_kernels::rms_norm_inplace`.
    pub fn rms_norm_inplace(
        &self,
        x: &mut [f32],
        rows: usize,
        cols: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<(), GpuError> {
        if cols == 0 || x.len() != rows * cols || weight.len() != cols {
            return Err(GpuError::Shape(format!(
                "rms_norm_inplace: x={} rows={rows} cols={cols} weight={}",
                x.len(),
                weight.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let x_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("norm-x"),
            size: (x.len() * 4) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("norm-out"),
            size: (x.len() * 4) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        let w_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("norm-w"),
            size: (weight.len() * 4) as u64,
            usage: storage,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(x));
        self.queue.write_buffer(&w_buf, 0, bytemuck::cast_slice(weight));

        // uniform layout: rows, cols, eps (f32 bits), padding
        let params_data = [rows as u32, cols as u32, eps.to_bits(), 0u32];
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("norm-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dory-norm-bg"),
            layout: &self.norm_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("norm-staging"),
            size: (x.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dory-norm-encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dory-norm-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.norm_pipeline);
            cpass.set_bind_group(0, &bind_group, &[0]); // dynamic weight offset
            cpass.dispatch_workgroups(rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, (x.len() * 4) as u64);
        self.queue
            .submit(std::iter::once(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::Mapping(e.to_string()))?
            .map_err(|e| GpuError::Mapping(e.to_string()))?;
        {
            let view = staging.slice(..).get_mapped_range();
            x.copy_from_slice(bytemuck::cast_slice(&view));
        }
        staging.unmap();
        Ok(())
    }

    /// GPU causal GQA attention (no RoPE), matching
    /// `dory_kernels::gqa_attention_cached` over a full K/V array.
    ///
    /// - `q`: `[n_q, heads, hd]`
    /// - `k`, `v`: `[n_kv, kv_heads, hd]`; query `i` has absolute position
    ///   `q_offset + i` and attends keys `0..=q_offset+i`
    /// - `out`: `[n_q, heads, hd]`
    ///
    /// Requires `head_dim == 128` (the shader workgroup size). The score
    /// matrix is materialized in a temporary buffer of
    /// `n_q * heads * (q_offset + n_q)` floats (vertical slice).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_q: usize,
        n_kv: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_offset: usize,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        if head_dim != 128 {
            return Err(GpuError::Shape(
                "GPU attention requires head_dim=128".into(),
            ));
        }
        if num_heads == 0 || num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(GpuError::Shape("bad GQA geometry".into()));
        }
        if q.len() != n_q * num_heads * head_dim
            || k.len() != n_kv * num_kv_heads * head_dim
            || v.len() != k.len()
            || out.len() != q.len()
            || q_offset + n_q > n_kv
        {
            return Err(GpuError::Shape("gqa_attention: inconsistent shapes".into()));
        }
        let total_keys = q_offset + n_q;
        let rows = n_q * num_heads;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let mk = |label: &str, len: usize, extra: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((len * 4).max(4)) as u64,
                usage: storage | extra,
                mapped_at_creation: false,
            })
        };
        let q_buf = mk("attn-q", q.len(), wgpu::BufferUsages::empty());
        let k_buf = mk("attn-k", k.len(), wgpu::BufferUsages::empty());
        let v_buf = mk("attn-v", v.len(), wgpu::BufferUsages::empty());
        let scores_buf = mk("attn-scores", rows * total_keys, wgpu::BufferUsages::empty());
        let out_buf = mk("attn-out", out.len(), wgpu::BufferUsages::COPY_SRC);
        self.queue.write_buffer(&q_buf, 0, bytemuck::cast_slice(q));
        self.queue.write_buffer(&k_buf, 0, bytemuck::cast_slice(k));
        self.queue.write_buffer(&v_buf, 0, bytemuck::cast_slice(v));

        let scale = 1.0 / (head_dim as f32).sqrt();
        let params_data = [
            n_q as u32,
            n_kv as u32,
            num_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            q_offset as u32,
            scale.to_bits(),
            0u32,
        ];
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn-params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));

        let scores_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dory-attn-scores-bg"),
            layout: &self.attn_scores_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scores_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        let weighted_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dory-attn-weighted-bg"),
            layout: &self.attn_weighted_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scores_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attn-staging"),
            size: ((out.len() * 4).max(4)) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dory-attn-encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dory-attn-scores-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.attn_scores_pipeline);
            cpass.set_bind_group(0, &scores_bg, &[]);
            cpass.dispatch_workgroups(rows as u32, 1, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dory-attn-weighted-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.attn_weighted_pipeline);
            cpass.set_bind_group(0, &weighted_bg, &[]);
            cpass.dispatch_workgroups(rows as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, (out.len() * 4) as u64);
        self.queue
            .submit(std::iter::once(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::Mapping(e.to_string()))?
            .map_err(|e| GpuError::Mapping(e.to_string()))?;
        {
            let view = staging.slice(..).get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        staging.unmap();
        Ok(())
    }

    /// Upload an `f32` weight matrix `[out_features, in_features]` and cache
    /// it on the device for repeated decode matmuls.
    pub fn upload_weight_f32(
        &self,
        data: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<GpuWeight, GpuError> {
        if data.len() != out_features * in_features {
            return Err(GpuError::Shape("upload_weight_f32: bad shape".into()));
        }
        let words: Vec<u32> = data.iter().map(|v| v.to_bits()).collect();
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dory-gpu-weight"),
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
        Ok(GpuWeight {
            buffer,
            out_features,
            in_features,
            dtype: GpuWeightDtype::F32,
        })
    }

    /// Upload a BF16 weight matrix, packing two BF16 values per `u32` word.
    pub fn upload_weight_bf16(
        &self,
        data: &[u16],
        out_features: usize,
        in_features: usize,
    ) -> Result<GpuWeight, GpuError> {
        if data.len() != out_features * in_features {
            return Err(GpuError::Shape("upload_weight_bf16: bad shape".into()));
        }
        // pack two BF16 values per u32 word (2 bytes per element on device)
        let mut words = Vec::with_capacity(data.len().div_ceil(2));
        for pair in data.as_chunks::<2>().0 {
            words.push((pair[0] as u32) | ((pair[1] as u32) << 16));
        }
        if data.len() % 2 == 1 {
            words.push(data[data.len() - 1] as u32);
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dory-gpu-weight-bf16"),
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
        Ok(GpuWeight {
            buffer,
            out_features,
            in_features,
            dtype: GpuWeightDtype::Bf16,
        })
    }

    /// Upload a packed symmetric INT4 weight matrix plus per-group `f32` scales
    /// into a single planar storage buffer `[packed_words | scale_words]`.
    pub fn upload_weight_int4(
        &self,
        packed: &[u32],
        scales: &[f32],
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> Result<GpuWeight, GpuError> {
        crate::validate_group_size(group_size)
            .map_err(|e| GpuError::Shape(e.to_string()))?;
        let wpr = crate::int4_words_per_row(in_features);
        let gpr = crate::int4_groups_per_row(in_features, group_size);
        if packed.len() != out_features * wpr || scales.len() != out_features * gpr {
            return Err(GpuError::Shape(format!(
                "upload_weight_int4: expected packed={} scales={}, got {} and {}",
                out_features * wpr,
                out_features * gpr,
                packed.len(),
                scales.len()
            )));
        }
        let packed_bytes = (packed.len() * 4) as u64;
        let scale_bytes = (scales.len() * 4) as u64;
        let total_bytes = packed_bytes + scale_bytes;
        if total_bytes > self.max_storage_buffer_binding_size {
            return Err(GpuError::Device(format!(
                "INT4 weight ({total_bytes} bytes) exceeds max_storage_buffer_binding_size ({})",
                self.max_storage_buffer_binding_size
            )));
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dory-gpu-weight-int4"),
            size: total_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(packed));
        self.queue
            .write_buffer(&buffer, packed_bytes, bytemuck::cast_slice(scales));
        Ok(GpuWeight {
            buffer,
            out_features,
            in_features,
            dtype: GpuWeightDtype::Int4 { group_size },
        })
    }

    /// Adapter's maximum storage buffer binding size in bytes.
    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        self.max_storage_buffer_binding_size
    }

    /// Single-token decode matmul with a cached weight: `out = x @ W^T` where
    /// `x` is `[in_features]` and `out` is `[out_features]`.
    pub fn linear_decode(
        &self,
        weight: &GpuWeight,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let k = weight.in_features;
        let n = weight.out_features;
        if x.len() != k || out.len() != n {
            return Err(GpuError::Shape(format!(
                "linear_decode: x={} out={} expected x={k} out={n}",
                x.len(),
                out.len()
            )));
        }
        let x_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode-x"),
            size: (x.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode-out"),
            size: (out.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(x));
        let params_data = [1u32, k as u32, n as u32, weight.dtype_param()];
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buf, 0, bytemuck::cast_slice(&params_data));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dory-decode-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: weight.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode-staging"),
            size: (out.len() * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dory-decode-encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dory-decode-pass"),
                timestamp_writes: None,
            });
            let pipeline = if weight.is_int4() {
                &self.decode_int4_pipeline
            } else {
                &self.decode_pipeline
            };
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, &bind_group, &[0]); // dynamic out offset
            cpass.dispatch_workgroups(weight.decode_workgroups(), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, (out.len() * 4) as u64);
        self.queue
            .submit(std::iter::once(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::Mapping(e.to_string()))?
            .map_err(|e| GpuError::Mapping(e.to_string()))?;
        {
            let view = staging.slice(..).get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        staging.unmap();
        Ok(())
    }

    // ------------------------------------------------------------------
    // Device-resident buffer API and recording support
    // ------------------------------------------------------------------

    /// the wgpu device
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// the wgpu queue
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// minimum dynamic storage-buffer offset alignment (bytes)
    pub fn min_storage_buffer_offset_alignment(&self) -> u32 {
        self.device.limits().min_storage_buffer_offset_alignment
    }

    /// Create a device-resident storage buffer of `len` `f32` elements
    /// (STORAGE | COPY_DST | COPY_SRC).
    pub fn create_buffer_f32(
        &self,
        label: &str,
        len: usize,
    ) -> Result<DeviceBuffer, GpuError> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: ((len * 4).max(4)) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Ok(DeviceBuffer { buffer, len })
    }

    /// Create a device buffer suitable for readback (MAP_READ | COPY_DST).
    pub fn create_readback_buffer(
        &self,
        label: &str,
        len: usize,
    ) -> Result<DeviceBuffer, GpuError> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: ((len * 4).max(4)) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(DeviceBuffer { buffer, len })
    }

    /// Create a uniform params buffer of `len` bytes (UNIFORM | COPY_DST).
    pub fn create_uniform_buffer(
        &self,
        label: &str,
        len: usize,
    ) -> Result<wgpu::Buffer, GpuError> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (len.max(16)) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(buffer)
    }

    /// Upload `data` into a device buffer (queue-ordered before the next
    /// submit; no allocation).
    pub fn write_f32(&self, buf: &DeviceBuffer, data: &[f32]) -> Result<(), GpuError> {
        if data.len() != buf.len {
            return Err(GpuError::Shape(format!(
                "write_f32: got {} elements, buffer holds {}",
                data.len(),
                buf.len
            )));
        }
        self.queue
            .write_buffer(&buf.buffer, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Upload `data` into a device buffer at element offset `offset`
    /// (queue-ordered before the next submit; no allocation).
    pub fn write_f32_at(
        &self,
        buf: &DeviceBuffer,
        offset: usize,
        data: &[f32],
    ) -> Result<(), GpuError> {
        if offset + data.len() > buf.len {
            return Err(GpuError::Shape(format!(
                "write_f32_at: offset {offset} + {} exceeds buffer {}",
                data.len(),
                buf.len
            )));
        }
        self.queue.write_buffer(
            &buf.buffer,
            (offset * 4) as u64,
            bytemuck::cast_slice(data),
        );
        Ok(())
    }

    /// Synchronously read a readback buffer into `out`.
    pub fn read_f32(&self, buf: &DeviceBuffer, out: &mut [f32]) -> Result<(), GpuError> {
        if out.len() != buf.len {
            return Err(GpuError::Shape(format!(
                "read_f32: out {} elements, buffer holds {}",
                out.len(),
                buf.len
            )));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        buf.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::Mapping(e.to_string()))?
            .map_err(|e| GpuError::Mapping(e.to_string()))?;
        {
            let view = buf.buffer.slice(..).get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        buf.buffer.unmap();
        Ok(())
    }

    /// whether the device was created with [`wgpu::Features::TIMESTAMP_QUERY`]
    pub fn supports_timestamp_query(&self) -> bool {
        self.has_timestamp_query
    }

    /// nanoseconds per timestamp tick; multiply raw query deltas by this
    pub fn timestamp_period(&self) -> f32 {
        self.queue.get_timestamp_period()
    }

    /// Create a timestamp query set with `count` slots.
    pub fn create_query_set(&self, count: u32) -> Result<wgpu::QuerySet, GpuError> {
        if !self.has_timestamp_query {
            return Err(GpuError::Device(
                "timestamp queries require TIMESTAMP_QUERY feature".into(),
            ));
        }
        Ok(self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("dory-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count,
        }))
    }

    /// Create a readback buffer of `bytes` bytes (MAP_READ | COPY_DST).
    /// `DeviceBuffer::len` is expressed in f32 units, so it is `bytes / 4`.
    pub fn create_readback_buffer_bytes(
        &self,
        label: &str,
        bytes: usize,
    ) -> Result<DeviceBuffer, GpuError> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (bytes.max(4)) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(DeviceBuffer {
            buffer,
            len: bytes / 4,
        })
    }

    /// Create a query-resolve buffer of `bytes` bytes (QUERY_RESOLVE |
    /// COPY_SRC), to be copied into a MAP_READ readback buffer.
    pub fn create_query_resolve_buffer(
        &self,
        label: &str,
        bytes: usize,
    ) -> Result<wgpu::Buffer, GpuError> {
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (bytes.max(4)) as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }))
    }

    /// Record a resolve of timestamp queries `[first, first+count)` into
    /// `resolve_buf`, followed by a copy into the MAP_READ `dst` buffer
    /// (u64 elements, byte offset 0). wgpu does not allow MAP_READ and
    /// QUERY_RESOLVE on the same buffer, hence the two-step pattern.
    pub fn record_resolve_query_set(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        query_set: &wgpu::QuerySet,
        first: u32,
        count: u32,
        resolve_buf: &wgpu::Buffer,
        dst: &DeviceBuffer,
    ) {
        encoder.resolve_query_set(query_set, first..first + count, resolve_buf, 0);
        encoder.copy_buffer_to_buffer(resolve_buf, 0, &dst.buffer, 0, (count as u64) * 8);
    }

    /// Synchronously read a timestamp readback buffer into `out` (u64).
    pub fn read_u64s(&self, buf: &DeviceBuffer, out: &mut [u64]) -> Result<(), GpuError> {
        if out.len() * 8 != buf.len * 4 {
            return Err(GpuError::Shape(format!(
                "read_u64s: out {} u64, buffer holds {} bytes",
                out.len(),
                buf.len * 4
            )));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        buf.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::Mapping(e.to_string()))?
            .map_err(|e| GpuError::Mapping(e.to_string()))?;
        {
            let view = buf.buffer.slice(..).get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        buf.buffer.unmap();
        Ok(())
    }

    /// Record a device-to-device copy of `len` f32 elements.
    pub fn record_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &DeviceBuffer,
        dst_offset: usize,
        len: usize,
    ) {
        encoder.copy_buffer_to_buffer(
            &src.buffer,
            (src_offset * 4) as u64,
            &dst.buffer,
            (dst_offset * 4) as u64,
            (len * 4) as u64,
        );
    }

    /// Record one compute dispatch into `encoder` (no allocation). Dynamic
    /// offsets are passed in binding order.
    pub fn record_dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dynamic_offsets: &[u32],
        workgroups: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, dynamic_offsets);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Record one compute dispatch into an already-begun compute pass
    /// (no allocation). Dynamic offsets are passed in binding order.
    pub fn record_dispatch_in_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dynamic_offsets: &[u32],
        workgroups: u32,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, dynamic_offsets);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    // -- pipeline / layout getters (bind groups are pre-created by callers) --

    /// decode matmul pipeline (`out = x @ W^T`, single token, F32/BF16)
    pub fn matmul_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.decode_pipeline
    }
    /// decode matmul pipeline for packed symmetric INT4 weights
    pub fn matmul_int4_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.decode_int4_pipeline
    }
    /// decode matmul bind group layout (x, w, out, params)
    pub fn matmul_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }
    /// RMSNorm pipeline (in place)
    pub fn norm_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.norm_pipeline
    }
    /// RMSNorm bind group layout (x read_write, w read dynamic, params)
    pub fn norm_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.norm_bind_group_layout
    }
    /// attention scores pipeline
    pub fn attn_scores_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.attn_scores_pipeline
    }
    /// attention scores bind group layout (q, k, scores, params)
    pub fn attn_scores_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.attn_scores_bgl
    }
    /// attention weighted-values pipeline
    pub fn attn_weighted_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.attn_weighted_pipeline
    }
    /// attention weighted-values bind group layout (scores, v, out, params)
    pub fn attn_weighted_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.attn_weighted_bgl
    }
    /// GDP sequential decode pipeline
    pub fn gdp_decode_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.gdp_decode_pipeline
    }
    /// GDP sequential decode bind group layout
    pub fn gdp_decode_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.gdp_decode_bgl
    }
    /// elementwise pipeline
    pub fn elementwise_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.elementwise_pipeline
    }
    /// elementwise bind group layout (a, b dynamic, c dynamic, out, params)
    pub fn elementwise_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.elementwise_bgl
    }
    /// L2 norm rows pipeline
    pub fn l2norm_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.l2norm_pipeline
    }
    /// L2 norm rows bind group layout (x read_write, params)
    pub fn l2norm_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.l2norm_bgl
    }
    /// depthwise conv1d decode pipeline
    pub fn conv_decode_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.conv_decode_pipeline
    }
    /// depthwise conv1d decode bind group layout (input, weight, state, out, params)
    pub fn conv_decode_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.conv_decode_bgl
    }
    /// grouped RMSNorm pipeline
    pub fn grouped_norm_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.grouped_norm_pipeline
    }
    /// grouped RMSNorm bind group layout (x read_write, w read dynamic, params)
    pub fn grouped_norm_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.grouped_norm_bgl
    }
    /// GDP last-virtual-step extract pipeline
    pub fn gdp_extract_pipeline(&self) -> &wgpu::ComputePipeline {
        &self.gdp_extract_pipeline
    }
    /// GDP last-virtual-step extract bind group layout (src, dst, params)
    pub fn gdp_extract_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.gdp_extract_bgl
    }

    // ------------------------------------------------------------------
    // Staging wrappers for the new kernels (parity tests)
    // ------------------------------------------------------------------

    /// Elementwise op with staging upload/readback. `b`/`c` may be `None`
    /// (a zero-filled buffer of the same length is bound); ops that need
    /// them require `Some`. Returns the `out` contents (length `out_len`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_elementwise(
        &self,
        a: &[f32],
        b: Option<&[f32]>,
        c: Option<&[f32]>,
        op: u32,
        act: u32,
        scale: f32,
        out_len: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let count = a.len();
        if count == 0 || out_len != count {
            return Err(GpuError::Shape("run_elementwise: bad lengths".into()));
        }
        for (name, v) in [("b", b), ("c", c)] {
            if let Some(v) = v {
                if v.len() < count {
                    return Err(GpuError::Shape(format!(
                        "run_elementwise {name}: {} < {count}",
                        v.len()
                    )));
                }
            }
        }
        let zeros = vec![0.0f32; count];
        let b_data = b.unwrap_or(&zeros);
        let c_data = c.unwrap_or(&zeros);
        let a_buf = self.create_buffer_f32("ew-a", count)?;
        let b_buf = self.create_buffer_f32("ew-b", count)?;
        let c_buf = self.create_buffer_f32("ew-c", count)?;
        let out_buf = self.create_buffer_f32("ew-out", count)?;
        let readback = self.create_readback_buffer("ew-readback", count)?;
        self.write_f32(&a_buf, a)?;
        self.write_f32(&b_buf, &b_data[..count])?;
        self.write_f32(&c_buf, &c_data[..count])?;
        let params = self.create_uniform_buffer("ew-params", 16)?;
        let params_data: [u32; 4] = [count as u32, op, act, scale.to_bits()];
        self.queue
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ew-bg"),
            layout: &self.elementwise_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: c_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ew-encoder"),
            });
        self.record_dispatch(
            &mut encoder,
            &self.elementwise_pipeline,
            &bg,
            &[0, 0],
            (count as u32).div_ceil(64),
        );
        encoder.copy_buffer_to_buffer(&out_buf.buffer, 0, &readback.buffer, 0, (count * 4) as u64);
        self.queue.submit(std::iter::once(encoder.finish()));
        let mut out = vec![0.0f32; count];
        self.read_f32(&readback, &mut out)?;
        Ok(out)
    }

    /// Row-wise L2 normalization, in place (staging wrapper matching
    /// `l2_norm_rows_inplace`).
    pub fn run_l2_norm_rows(
        &self,
        x: &mut [f32],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rows == 0 || dim == 0 || x.len() != rows * dim {
            return Err(GpuError::Shape("run_l2_norm_rows: bad shape".into()));
        }
        let x_buf = self.create_buffer_f32("l2-x", x.len())?;
        self.write_f32(&x_buf, x)?;
        let params = self.create_uniform_buffer("l2-params", 16)?;
        let params_data: [u32; 4] = [rows as u32, dim as u32, eps.to_bits(), 0];
        self.queue
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l2-bg"),
            layout: &self.l2norm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let readback = self.create_readback_buffer("l2-readback", x.len())?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("l2-encoder"),
            });
        self.record_dispatch(&mut encoder, &self.l2norm_pipeline, &bg, &[], rows as u32);
        encoder.copy_buffer_to_buffer(&x_buf.buffer, 0, &readback.buffer, 0, (x.len() * 4) as u64);
        self.queue.submit(std::iter::once(encoder.finish()));
        self.read_f32(&readback, x)
    }

    /// Single-row depthwise causal conv1d with carried history (staging
    /// wrapper matching `causal_conv1d_depthwise` for `rows == 1`):
    ///   out[c] = W[g, hist] * input[c] + sum_{w<hist} W[g, w] * state[g, w]
    ///   state[g] <- shift left by one, append input[c]
    /// with `g = channel_offset + c` indexing the global channel.
    ///
    /// - `input`: `[channels]`
    /// - `weight`: `[total_channels, width]`
    /// - `state`: `[total_channels, width-1]` history, updated in place
    /// - `out`: `[channels]`
    #[allow(clippy::too_many_arguments)]
    pub fn run_conv1d_decode(
        &self,
        input: &[f32],
        weight: &[f32],
        total_channels: usize,
        channel_offset: usize,
        width: usize,
        state: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let channels = input.len();
        let hist = width.saturating_sub(1);
        if width < 2 || channels == 0 || out.len() != channels {
            return Err(GpuError::Shape("run_conv1d_decode: bad shape".into()));
        }
        if weight.len() != total_channels * width {
            return Err(GpuError::Shape("run_conv1d_decode: bad weight".into()));
        }
        if state.len() != total_channels * hist {
            return Err(GpuError::Shape("run_conv1d_decode: bad state".into()));
        }
        if channel_offset + channels > total_channels {
            return Err(GpuError::Shape("run_conv1d_decode: channel range".into()));
        }
        let in_buf = self.create_buffer_f32("conv-in", channels)?;
        let w_buf = self.create_buffer_f32("conv-w", weight.len())?;
        let s_buf = self.create_buffer_f32("conv-s", state.len())?;
        let out_buf = self.create_buffer_f32("conv-out", channels)?;
        let readback = self.create_readback_buffer("conv-readback", channels + state.len())?;
        self.write_f32(&in_buf, input)?;
        self.write_f32(&w_buf, weight)?;
        self.write_f32(&s_buf, state)?;
        let params = self.create_uniform_buffer("conv-params", 16)?;
        let params_data: [u32; 4] = [
            channels as u32,
            width as u32,
            channel_offset as u32,
            0,
        ];
        self.queue
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("conv-bg"),
            layout: &self.conv_decode_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: in_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: s_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("conv-encoder"),
            });
        self.record_dispatch(
            &mut encoder,
            &self.conv_decode_pipeline,
            &bg,
            &[],
            (channels as u32).div_ceil(64),
        );
        encoder.copy_buffer_to_buffer(&out_buf.buffer, 0, &readback.buffer, 0, (channels * 4) as u64);
        encoder.copy_buffer_to_buffer(
            &s_buf.buffer,
            0,
            &readback.buffer,
            (channels * 4) as u64,
            (state.len() * 4) as u64,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        let mut combined = vec![0.0f32; channels + state.len()];
        self.read_f32(&readback, &mut combined)?;
        out.copy_from_slice(&combined[..channels]);
        state.copy_from_slice(&combined[channels..]);
        Ok(())
    }

    /// Grouped RMSNorm, in place (staging wrapper matching
    /// `rms_norm_grouped_inplace`).
    pub fn run_grouped_rms_norm(
        &self,
        x: &mut [f32],
        rows: usize,
        groups: usize,
        group_size: usize,
        weight: &[f32],
        eps: f32,
    ) -> Result<(), GpuError> {
        let cols = groups * group_size;
        if rows == 0 || cols == 0 || x.len() != rows * cols || weight.len() != cols {
            return Err(GpuError::Shape("run_grouped_rms_norm: bad shape".into()));
        }
        let x_buf = self.create_buffer_f32("gn-x", x.len())?;
        let w_buf = self.create_buffer_f32("gn-w", weight.len())?;
        self.write_f32(&x_buf, x)?;
        self.write_f32(&w_buf, weight)?;
        let params = self.create_uniform_buffer("gn-params", 16)?;
        let params_data: [u32; 4] = [
            rows as u32,
            groups as u32,
            group_size as u32,
            eps.to_bits(),
        ];
        self.queue
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gn-bg"),
            layout: &self.grouped_norm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let readback = self.create_readback_buffer("gn-readback", x.len())?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gn-encoder"),
            });
        self.record_dispatch(
            &mut encoder,
            &self.grouped_norm_pipeline,
            &bg,
            &[0],
            (rows * groups) as u32,
        );
        encoder.copy_buffer_to_buffer(&x_buf.buffer, 0, &readback.buffer, 0, (x.len() * 4) as u64);
        self.queue.submit(std::iter::once(encoder.finish()));
        self.read_f32(&readback, x)
    }

    /// Sequential GDP decode step on the GPU (see `GDP_DECODE_WGSL`),
    /// validated against the CPU `gdp_chunk`. Layouts match `gdp_chunk` for
    /// `c = r` virtual steps:
    /// - `q`: `[r, hk, dk]` (or `[hk, dk]` when `q_last_only`)
    /// - `k`: `[r, hk, dk]`
    /// - `v`: `[r, groups, dv]`
    /// - `beta`: `[r, groups]`
    /// - `decay`: `[r, groups]` (or `[groups]` when `decay_first_only`)
    /// - `state`: `[groups, dk*dv]`, updated in place
    /// - `out`: `[groups, r, dv]` (group-major)
    #[allow(clippy::too_many_arguments)]
    pub fn gdp_decode_sequential(
        &self,
        dims: crate::gdp::GdpDims,
        r: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: &[f32],
        decay: &[f32],
        state: &mut [f32],
        out: &mut [f32],
        q_last_only: bool,
        decay_first_only: bool,
    ) -> Result<(), GpuError> {
        let (hk, ng, dk, dv) = (dims.hk, dims.ng, dims.dk, dims.dv);
        let groups = dims.groups();
        if dk * dv > 2048 || dv > 32 || groups == 0 || r == 0 || hk == 0 || ng == 0 {
            return Err(GpuError::Shape("gdp_decode_sequential: bad geometry".into()));
        }
        let q_len = if q_last_only { hk * dk } else { r * hk * dk };
        let decay_len = if decay_first_only { groups } else { r * groups };
        let expect = |name: &str, got: usize, want: usize| -> Result<(), GpuError> {
            if got != want {
                Err(GpuError::Shape(format!(
                    "gdp_decode_sequential {name}: got {got}, expected {want}"
                )))
            } else {
                Ok(())
            }
        };
        expect("q", q.len(), q_len)?;
        expect("k", k.len(), r * hk * dk)?;
        expect("v", v.len(), r * groups * dv)?;
        expect("beta", beta.len(), r * groups)?;
        expect("decay", decay.len(), decay_len)?;
        expect("state", state.len(), groups * dk * dv)?;
        expect("out", out.len(), groups * r * dv)?;

        let q_buf = self.create_buffer_f32("gdp-q", q.len())?;
        let k_buf = self.create_buffer_f32("gdp-k", k.len())?;
        let v_buf = self.create_buffer_f32("gdp-v", v.len())?;
        let beta_buf = self.create_buffer_f32("gdp-beta", beta.len())?;
        let decay_buf = self.create_buffer_f32("gdp-decay", decay.len())?;
        let state_buf = self.create_buffer_f32("gdp-state", state.len())?;
        let out_buf = self.create_buffer_f32("gdp-out", out.len())?;
        self.write_f32(&q_buf, q)?;
        self.write_f32(&k_buf, k)?;
        self.write_f32(&v_buf, v)?;
        self.write_f32(&beta_buf, beta)?;
        self.write_f32(&decay_buf, decay)?;
        self.write_f32(&state_buf, state)?;

        let flags = (q_last_only as u32) | ((decay_first_only as u32) << 1);
        let params = self.create_uniform_buffer("gdp-params", 32)?;
        let params_data: [u32; 8] = [
            groups as u32,
            hk as u32,
            ng as u32,
            r as u32,
            dk as u32,
            dv as u32,
            flags,
            0,
        ];
        self.queue
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gdp-decode-bg"),
            layout: &self.gdp_decode_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: k_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: beta_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: decay_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: state_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_buf.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: params.as_entire_binding(),
                },
            ],
        });

        let state_bytes = (state.len() * 4) as u64;
        let total = state.len() + out.len();
        let readback = self.create_readback_buffer("gdp-readback", total)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gdp-decode-encoder"),
            });
        self.record_dispatch(
            &mut encoder,
            &self.gdp_decode_pipeline,
            &bg,
            &[],
            groups as u32,
        );
        encoder.copy_buffer_to_buffer(&state_buf.buffer, 0, &readback.buffer, 0, state_bytes);
        encoder.copy_buffer_to_buffer(
            &out_buf.buffer,
            0,
            &readback.buffer,
            state_bytes,
            (out.len() * 4) as u64,
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        let mut combined = vec![0.0f32; total];
        self.read_f32(&readback, &mut combined)?;
        state.copy_from_slice(&combined[..state.len()]);
        out.copy_from_slice(&combined[state.len()..]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_init_reports_adapter() {
        match GpuContext::init() {
            Ok(ctx) => println!("GPU adapter: {}", ctx.adapter_name),
            Err(e) => println!("no GPU available: {e}"),
        }
    }
}
