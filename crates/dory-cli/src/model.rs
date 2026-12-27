//! Model/tokenizer loading for the CLI: local directory or Hugging Face hub.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dory_core::Dory2Model;
use dory_loader::{download_from_hf, load_model_with_options, load_tokenizer, LoadOptions, LoaderError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CliError {
    #[error(transparent)]
    Loader(#[from] LoaderError),
    #[error(transparent)]
    Core(#[from] dory_core::CoreError),
    #[error("cli error: {0}")]
    Message(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// A loaded model plus its tokenizer.
pub struct LoadedModel {
    pub model: Arc<Dory2Model>,
    pub tokenizer: tokenizers::Tokenizer,
}

/// Default cache root for hub downloads.
fn cache_root() -> PathBuf {
    std::env::var("DORY_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
            PathBuf::from(home).join(".cache/dory-rs")
        })
}

/// Load a model from a local directory.
pub fn load_local(dir: &Path, opts: &LoadOptions) -> Result<LoadedModel, CliError> {
    let model = load_model_with_options(dir, opts)?;
    let tokenizer = load_tokenizer(&dir.join("tokenizer.json"))?;
    Ok(LoadedModel {
        model: Arc::new(model),
        tokenizer,
    })
}

/// Load a model from the Hugging Face hub, downloading weights on first use.
pub fn load_hub(model_id: &str, opts: &LoadOptions) -> Result<LoadedModel, CliError> {
    let safe_id = model_id.replace('/', "__");
    let dir = cache_root().join(safe_id);
    download_from_hf(model_id, "config.json", &dir)?;
    download_from_hf(model_id, "tokenizer.json", &dir)?;
    // weight shards: read the index to learn shard names
    let index_path = download_from_hf(model_id, "model.safetensors.index.json", &dir)?;
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(index_path)?)?;
    let mut shards: Vec<String> = index["weight_map"]
        .as_object()
        .ok_or_else(|| CliError::Message("invalid safetensors index".into()))?
        .values()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    shards.sort();
    shards.dedup();
    eprintln!("downloading {} weight shard(s) for {model_id} ...", shards.len());
    for shard in shards {
        eprintln!("  {shard}");
        download_from_hf(model_id, &shard, &dir)?;
    }
    load_local(&dir, opts)
}
