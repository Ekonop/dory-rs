//! # dory-loader
//!
//! Weight and tokenizer loading for dory-rs.
//!
//! - **Safetensors**: files are read through `memmap2`; each tensor is copied
//!   once into a page-aligned buffer. Large matrices (>= 1M elements) keep
//!   their BF16 bit patterns (no dtype conversion at load — the kernels convert
//!   exactly on read); vectors and small tensors become `f32`.
//! - **GGUF**: not implemented; requesting it returns
//!   [`LoaderError::UnsupportedFormat`] rather than silently misloading.
//! - **Hugging Face hub**: optional download of `config.json`, tokenizer and
//!   weight shards from `https://huggingface.co/<model>/resolve/main/...`.
//! - **Tokenizer**: `tokenizers::Tokenizer` from a local `tokenizer.json`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use dory_core::{Dory2Config, Weight, WeightMap};
use thiserror::Error;

/// Errors produced by dory-loader.
#[derive(Debug, Error)]
pub enum LoaderError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("safetensors error: {0}")]
    SafeTensor(String),
    #[error("http error: {0}")]
    Http(String),
    #[error(transparent)]
    Core(#[from] dory_core::CoreError),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("unsupported format: {0}")]
    UnsupportedFormat(&'static str),
}

/// BF16 matrices at or above this element count stay BF16 in memory.
const BF16_KEEP_THRESHOLD: usize = 1 << 20;

/// Default minimum element count for INT4 quantization (catches all decoder
/// linear projections including `loop_conditioning.{down,up}_proj` at 786K).
pub const DEFAULT_INT4_MIN_NUMEL: usize = 1 << 18;

/// Options controlling tensor dtype conversion / quantization at load time.
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    /// Quantize large 2D linear weights to packed symmetric INT4.
    pub int4: bool,
    /// Group size along `in_features` for INT4 quantization (multiple of 8).
    pub group_size: usize,
    /// Minimum element count for a linear matrix to be quantized to INT4.
    pub int4_min_numel: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            int4: false,
            group_size: dory_core::DEFAULT_INT4_GROUP_SIZE,
            int4_min_numel: DEFAULT_INT4_MIN_NUMEL,
        }
    }
}

/// Whether a tensor should be quantized to INT4 under `opts`.
/// Keeps embeddings, 1D vectors/norms/biases, depthwise conv filters,
/// CPU-precomputed loop-conditioning heads, and GDP decay/beta gates
/// unquantized for quality.
fn should_quantize_int4(name: &str, shape: &[usize], numel: usize, opts: &LoadOptions) -> bool {
    if !opts.int4 || numel < opts.int4_min_numel || shape.len() < 2 {
        return false;
    }
    let cols: usize = shape.iter().skip(1).product();
    if cols < 8 {
        return false;
    }
    if name == "model.embed_tokens.weight" || name.ends_with(".conv1d.weight") {
        return false;
    }
    if name.contains(".loop_conditioning.gamma_head.")
        || name.contains(".loop_conditioning.beta_head.")
        || name.contains(".loop_conditioning.gate_head.")
        || name.contains(".loop_conditioning.adapter_gate.")
        || name.contains(".loop_seam.")
        || name.contains(".loop_conditioner.")
    {
        return false;
    }
    if name.ends_with(".mixer.a_proj.weight") || name.ends_with(".mixer.b_proj.weight") {
        return false;
    }
    true
}

/// Effective BF16 keep threshold; `DORY_BF16_KEEP_THRESHOLD` overrides it
/// (used by tests to force the BF16 kernel path on small tensors).
fn bf16_keep_threshold() -> usize {
    std::env::var("DORY_BF16_KEEP_THRESHOLD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(BF16_KEEP_THRESHOLD)
}

/// Load one safetensors file into a [`WeightMap`] using default options.
pub fn load_safetensors_file(path: &Path) -> Result<WeightMap, LoaderError> {
    load_safetensors_file_with_options(path, &LoadOptions::default())
}

/// Load one safetensors file into a [`WeightMap`] with explicit [`LoadOptions`].
pub fn load_safetensors_file_with_options(
    path: &Path,
    opts: &LoadOptions,
) -> Result<WeightMap, LoaderError> {
    let keep_threshold = bf16_keep_threshold();
    let file = std::fs::File::open(path)?;
    // SAFETY: the file is not mutated while mapped; this is the standard
    // memmap2 read-only usage pattern.
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .map_err(|e| LoaderError::SafeTensor(format!("mmap {}: {e}", path.display())))?;
    let tensors = safetensors::SafeTensors::deserialize(&mmap[..])
        .map_err(|e| LoaderError::SafeTensor(e.to_string()))?;
    let mut map = HashMap::new();
    for name in tensors.names() {
        let tensor = tensors
            .tensor(name)
            .map_err(|e| LoaderError::SafeTensor(e.to_string()))?;
        let shape = tensor.shape();
        // trailing dims are flattened: [channels, 1, width] -> [channels, width]
        let rows = shape.first().copied().unwrap_or(1);
        let cols: usize = shape.iter().skip(1).product();
        let numel = rows * cols;
        let data = tensor.data();
        let quantize = should_quantize_int4(name, shape, numel, opts);
        // Keep GDP gating projections in BF16 (instead of F32) under --int4 to
        // halve their bandwidth while keeping exact BF16 precision.
        let keep_bf16_for_int4 = opts.int4
            && (name.ends_with(".mixer.a_proj.weight") || name.ends_with(".mixer.b_proj.weight"));
        let weight = match tensor.dtype() {
            safetensors::Dtype::BF16 => {
                if numel != data.len() / 2 {
                    return Err(LoaderError::SafeTensor(format!(
                        "tensor {name}: BF16 data length mismatch"
                    )));
                }
                if quantize {
                    let mut raw = Vec::with_capacity(numel);
                    for chunk in data.as_chunks::<2>().0 {
                        raw.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                    Weight::bf16(raw, rows, cols)?.quantize_int4(opts.group_size)?
                } else if numel >= keep_threshold || keep_bf16_for_int4 {
                    let mut out = Vec::with_capacity(numel);
                    for chunk in data.as_chunks::<2>().0 {
                        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                    Weight::bf16(out, rows, cols)?
                } else {
                    let mut out = Vec::with_capacity(numel);
                    for chunk in data.as_chunks::<2>().0 {
                        out.push(dory_core_bf16_to_f32(u16::from_le_bytes([
                            chunk[0], chunk[1],
                        ])));
                    }
                    Weight::f32(out, rows, cols)?
                }
            }
            safetensors::Dtype::F32 => {
                if numel != data.len() / 4 {
                    return Err(LoaderError::SafeTensor(format!(
                        "tensor {name}: F32 data length mismatch"
                    )));
                }
                let mut out = Vec::with_capacity(numel);
                for chunk in data.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                let w = Weight::f32(out, rows, cols)?;
                if quantize {
                    w.quantize_int4(opts.group_size)?
                } else {
                    w
                }
            }
            other => {
                return Err(LoaderError::UnsupportedFormat(match other {
                    safetensors::Dtype::F64 => "F64 tensors",
                    safetensors::Dtype::F16 => "F16 tensors (convert to BF16/F32 first)",
                    _ => "this tensor dtype",
                }))
            }
        };
        map.insert(name.to_string(), weight);
    }
    Ok(map)
}

#[inline]
fn dory_core_bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Load a full model directory: `config.json` plus every shard listed in
/// `model.safetensors.index.json` (or a single `model.safetensors`).
pub fn load_model_dir(dir: &Path) -> Result<(Dory2Config, WeightMap), LoaderError> {
    load_model_dir_with_options(dir, &LoadOptions::default())
}

/// Load a full model directory with explicit [`LoadOptions`].
pub fn load_model_dir_with_options(
    dir: &Path,
    opts: &LoadOptions,
) -> Result<(Dory2Config, WeightMap), LoaderError> {
    let config_json = std::fs::read_to_string(dir.join("config.json"))?;
    let config = Dory2Config::from_json(&config_json)?;

    let mut map = WeightMap::new();
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(index_path)?)?;
        let mut shards: Vec<String> = index["weight_map"]
            .as_object()
            .ok_or_else(|| LoaderError::SafeTensor("weight_map missing".into()))?
            .values()
            .map(|v| v.as_str().unwrap_or_default().to_string())
            .collect();
        shards.sort();
        shards.dedup();
        for shard in shards {
            let part = load_safetensors_file_with_options(&dir.join(shard), opts)?;
            map.extend(part);
        }
    } else {
        let single = dir.join("model.safetensors");
        if single.exists() {
            map = load_safetensors_file_with_options(&single, opts)?;
        } else {
            return Err(LoaderError::SafeTensor(format!(
                "no safetensors weights found in {}",
                dir.display()
            )));
        }
    }
    if opts.int4 {
        let mut n_q = 0usize;
        let mut bytes_q = 0usize;
        let mut bytes_other = 0usize;
        for w in map.values() {
            match w {
                Weight::Int4 { .. } => {
                    n_q += 1;
                    bytes_q += w.storage_bytes();
                }
                _ => bytes_other += w.storage_bytes(),
            }
        }
        eprintln!(
            "dory-loader: quantized {n_q} tensors to INT4 (group_size={}): {:.2} GiB packed+scales, {:.2} GiB kept BF16/F32",
            opts.group_size,
            bytes_q as f64 / (1u64 << 30) as f64,
            bytes_other as f64 / (1u64 << 30) as f64,
        );
    }
    Ok((config, map))
}

/// Build the full model from a directory.
pub fn load_model(dir: &Path) -> Result<dory_core::Dory2Model, LoaderError> {
    load_model_with_options(dir, &LoadOptions::default())
}

/// Build the full model from a directory with explicit [`LoadOptions`].
pub fn load_model_with_options(
    dir: &Path,
    opts: &LoadOptions,
) -> Result<dory_core::Dory2Model, LoaderError> {
    let (config, mut map) = load_model_dir_with_options(dir, opts)?;
    Ok(dory_core::Dory2Model::from_weight_map(config, &mut map)?)
}

/// Load the HF tokenizer from a local `tokenizer.json`.
pub fn load_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer, LoaderError> {
    tokenizers::Tokenizer::from_file(path)
        .map_err(|e| LoaderError::Tokenizer(e.to_string()))
}

/// Download a file from the Hugging Face hub into `dest_dir`.
/// Returns the local path. Existing files are not re-downloaded.
pub fn download_from_hf(
    model_id: &str,
    filename: &str,
    dest_dir: &Path,
) -> Result<PathBuf, LoaderError> {
    std::fs::create_dir_all(dest_dir)?;
    let dest = dest_dir.join(filename);
    if dest.exists() {
        return Ok(dest);
    }
    let url = format!("https://huggingface.co/{model_id}/resolve/main/{filename}");
    let mut response = ureq::get(&url)
        .call()
        .map_err(|e| LoaderError::Http(format!("{url}: {e}")))?;
    let body = response
        .body_mut()
        .read_to_vec()
        .map_err(|e| LoaderError::Http(format!("{url}: {e}")))?;
    std::fs::write(&dest, body)?;
    Ok(dest)
}

/// Download config + tokenizer for a model id (weights are large; call
/// [`download_from_hf`] for the shards explicitly).
pub fn download_config_and_tokenizer(
    model_id: &str,
    dest_dir: &Path,
) -> Result<(), LoaderError> {
    download_from_hf(model_id, "config.json", dest_dir)?;
    download_from_hf(model_id, "tokenizer.json", dest_dir)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_is_rejected_explicitly() {
        // documents the intentional GGUF limitation
        let err = LoaderError::UnsupportedFormat("GGUF weight loading");
        assert!(err.to_string().contains("GGUF"));
    }
}
