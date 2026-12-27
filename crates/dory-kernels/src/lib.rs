//! # dory-kernels
//!
//! CPU kernels for the NVIDIA Nemotron Dory2.0 architecture, ported from the
//! reference `modeling_dory2.py` (gated delta product, grouped-query attention,
//! ReLU^2 MLP, RMSNorm) with exact mathematical parity.
//!
//! All tensors are row-major `f32` activations. Weights may be `f32` or BF16
//! (stored as raw `u16` bits); BF16 values are converted to `f32` exactly
//! (a bit shift), so no precision is lost on the weight side.
//!
//! Backend feature flags `cuda`, `metal`, `vulkan` and `wgsl` are declared for
//! forward compatibility; only the default `cpu` feature has kernels today, and
//! enabling a backend flag does not change which kernels run. The
//! [`KernelError::BackendUnavailable`] variant is reserved for future backends.

use thiserror::Error;

pub mod activ;
pub mod attention;
pub mod gdp;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod matmul;
pub mod norm;
pub mod quant;

pub use activ::*;
pub use attention::*;
pub use gdp::*;
pub use matmul::*;
pub use norm::*;
pub use quant::*;

/// Errors produced by the kernel layer.
#[derive(Debug, Error)]
pub enum KernelError {
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("scratch buffer too small: need {need} elements, got {have}")]
    ScratchTooSmall { need: usize, have: usize },
    #[error("backend unavailable: the `{0}` backend feature is not compiled in")]
    BackendUnavailable(&'static str),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Convert a BF16 bit pattern to `f32` (exact: zero-extend the exponent/mantissa).
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Convert an `f32` to BF16 bits (round-to-nearest-even).
#[inline(always)]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    // round-to-nearest-even on the lower 16 bits
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip() {
        for &x in &[0.0f32, 1.0, -2.5, 0.125, 1024.0, -0.0078125] {
            assert_eq!(bf16_to_f32(f32_to_bf16(x)), x);
        }
    }
}
