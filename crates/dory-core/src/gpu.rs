//! GPU acceleration for the decode hot path (feature `gpu`).
//!
//! Two layers:
//! - **Per-linear decode** (`linear`): large, bias-free, single-token linear
//!   layers are executed on the GPU with weights cached on the device after one
//!   upload. Everything else stays on the CPU kernels.
//! - **GPU program** (`gpu_program`): a full on-device decode forward pass that
//!   records a whole token into one command encoder (see `gpu_program.rs`).
//!
//! Both share one process-wide weight cache so a weight matrix is uploaded at
//! most once. If no GPU adapter is available, all GPU paths fall back to CPU.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use dory_kernels::gpu::{GpuContext, GpuWeight};

use crate::weight::Weight;
use crate::CoreError;

/// Minimum matrix size (elements) eligible for GPU decode matmul.
const GPU_MIN_NUMEL: usize = 1 << 22;
/// Maximum device-resident weight size in bytes for the per-linear path
/// (larger tensors, e.g. the 805 MB BF16 lm_head, stay on the CPU to respect
/// GPU binding limits). Also the cap for moving `lm_head` into the GPU
/// program: weights within it (e.g. the 214 MB INT4 lm_head) are recorded in
/// the program encoder; larger ones keep the CPU fallback.
pub(crate) const GPU_MAX_WEIGHT_BYTES: usize = 512 << 20;
/// Maximum single weight size (bytes) the GPU program uploads. Every per-layer
/// matrix of the 4B model is < 200 MB; `lm_head`/`embed_tokens` are never
/// requested by the program.
const GPU_PROGRAM_MAX_WEIGHT_BYTES: usize = 1 << 30;

struct GpuRuntime {
    ctx: GpuContext,
    cache: Mutex<HashMap<usize, Arc<GpuWeight>>>,
}

static RUNTIME: OnceLock<Option<GpuRuntime>> = OnceLock::new();

fn runtime() -> Option<&'static GpuRuntime> {
    RUNTIME
        .get_or_init(|| match GpuContext::init() {
            Ok(ctx) => {
                eprintln!("dory-core: GPU acceleration on {}", ctx.adapter_name);
                Some(GpuRuntime {
                    ctx,
                    cache: Mutex::new(HashMap::new()),
                })
            }
            Err(_) => None,
        })
        .as_ref()
}

/// The shared GPU context, if an adapter is available.
pub fn context() -> Option<&'static GpuContext> {
    runtime().map(|rt| &rt.ctx)
}

fn weight_key(weight: &Weight) -> usize {
    match weight {
        Weight::Bf16 { data, .. } => data.as_ptr() as usize,
        Weight::F32 { data, .. } => data.as_ptr() as usize,
        Weight::Int4 { data, .. } => data.as_ptr() as usize,
    }
}

fn upload(rt: &GpuRuntime, weight: &Weight) -> Result<Arc<GpuWeight>, CoreError> {
    let uploaded = match weight {
        Weight::Bf16 { data, rows, cols } => rt.ctx.upload_weight_bf16(data, *rows, *cols),
        Weight::F32 { data, rows, cols } => rt.ctx.upload_weight_f32(data, *rows, *cols),
        Weight::Int4 {
            data,
            scales,
            rows,
            cols,
            group_size,
        } => rt
            .ctx
            .upload_weight_int4(data, scales, *rows, *cols, *group_size),
    }
    .map_err(|e| CoreError::Cache(e.to_string()))?;
    Ok(Arc::new(uploaded))
}

/// Get or upload a weight for the GPU program (any element count, up to
/// [`GPU_PROGRAM_MAX_WEIGHT_BYTES`] and the adapter binding limit). Returns
/// `None` when no GPU is available or the weight is too large. The cached
/// buffer is shared with the per-linear path, so each weight is uploaded at
/// most once per process.
pub fn program_weight(weight: &Weight) -> Option<Result<Arc<GpuWeight>, CoreError>> {
    let rt = runtime()?;
    let gpu_bytes = weight.storage_bytes() as u64;
    let limit = (GPU_PROGRAM_MAX_WEIGHT_BYTES as u64).min(rt.ctx.max_storage_buffer_binding_size());
    if gpu_bytes > limit {
        return None;
    }
    let key = weight_key(weight);
    let mut cache = match rt.cache.lock() {
        Ok(g) => g,
        Err(_) => return Some(Err(CoreError::Cache("gpu cache poisoned".into()))),
    };
    if let Some(gw) = cache.get(&key) {
        return Some(Ok(gw.clone()));
    }
    match upload(rt, weight) {
        Ok(gw) => {
            cache.insert(key, gw.clone());
            Some(Ok(gw))
        }
        Err(e) => Some(Err(e)),
    }
}

/// Try to run `out = x @ W^T` on the GPU. Returns `None` when the CPU path
/// should be used (small matrices, batched rows, or no GPU available).
pub fn linear(
    weight: &Weight,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) -> Option<Result<(), CoreError>> {
    if rows != 1 || weight.numel() < GPU_MIN_NUMEL {
        return None;
    }
    let rt = runtime()?;
    let gpu_bytes = weight.storage_bytes() as u64;
    let limit = (GPU_MAX_WEIGHT_BYTES as u64).min(rt.ctx.max_storage_buffer_binding_size());
    if gpu_bytes > limit {
        return None;
    }
    let key = weight_key(weight);
    let mut cache = match rt.cache.lock() {
        Ok(g) => g,
        Err(_) => return Some(Err(CoreError::Cache("gpu cache poisoned".into()))),
    };
    if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(key) {
        match upload(rt, weight) {
            Ok(gw) => {
                entry.insert(gw);
            }
            Err(e) => return Some(Err(e)),
        }
    }
    let Some(gw) = cache.get(&key) else {
        return Some(Err(CoreError::Cache("gpu weight cache miss".into())));
    };
    Some(
        rt.ctx
            .linear_decode(gw, x, out)
            .map_err(|e| CoreError::Cache(e.to_string())),
    )
}
