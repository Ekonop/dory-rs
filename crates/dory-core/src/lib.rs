//! # dory-core
//!
//! Dory2.0 config parser, Prelude/RecurrentCore/Coda model graph and forward
//! pass for NVIDIA Nemotron Dory2.0 (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`).
//!
//! The implementation follows the reference `modeling_dory2.py` statement by
//! statement. Notable architecture facts (verified against the released
//! checkpoint, which differ from common assumptions):
//!
//! - GQA layers use **no RoPE** / no positional embedding.
//! - MLP layers are **ReLU²** (`down_proj(relu(up_proj(x))²)`), not SwiGLU.
//! - The recurrent core runs `k ∈ 1..=4` times; loop-step conditioning
//!   embeddings depend on the *total* loop count `k`.
//!
//! Library crates contain no `.unwrap()` / `.expect()`; errors are typed via
//! `thiserror`.

use thiserror::Error;

pub mod config;
pub mod forward;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod gpu_program;
pub mod model;
pub mod runner;
pub mod weight;
pub mod workspace;

pub use config::{Dory2Config, LayerKind};
pub use dory_kernels::DEFAULT_INT4_GROUP_SIZE;
pub use model::Dory2Model;
pub use runner::Dory2Runner;
pub use weight::{LinearBias, Weight, WeightMap};
pub use workspace::Workspace;

/// Errors produced by dory-core.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("config error: {0}")]
    Config(String),
    #[error("shape error: {0}")]
    Shape(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("invalid num_loops={k}, expected 1..={max}")]
    InvalidLoops { k: usize, max: usize },
    #[error(transparent)]
    Kernel(#[from] dory_kernels::KernelError),
    #[error(transparent)]
    Arena(#[from] dory_arena::ArenaError),
    #[error("cache error: {0}")]
    Cache(String),
    #[error("token id {0} out of vocabulary range")]
    TokenOutOfVocab(u32),
    #[error("empty input")]
    EmptyInput,
    #[error("prefill requires an empty cache; call reset() first")]
    PrefillRequiresEmptyCache,
    #[error("decode requires a non-empty cache; run prefill first")]
    DecodeRequiresCache,
}
