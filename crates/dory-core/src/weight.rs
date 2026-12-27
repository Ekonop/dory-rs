//! Weight tensors: big matrices stay in BF16 (exact bit-shift conversion in
//! the kernels, halving memory bandwidth vs `f32`) or packed symmetric INT4
//! (per-group `f32` scales, ~4.25 bits/weight at `group_size = 128`); vectors
//! and small tensors are converted to `f32` at load time.

use dory_kernels::{
    dequantize_int4, int4_groups_per_row, int4_words_per_row, linear_bf16, linear_f32,
    linear_int4, quantize_int4_bf16, quantize_int4_f32, validate_group_size, KernelError,
};

use crate::CoreError;

/// A 2D weight matrix, row-major `[rows, cols]`.
#[derive(Debug, Clone)]
pub enum Weight {
    /// BF16 bits, `[rows, cols]`
    Bf16 {
        data: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    /// `f32`, `[rows, cols]`
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    /// Packed symmetric INT4 (offset-binary nibbles `u = q + 8`, 8 per `u32`)
    /// plus per-group `f32` scales, `[rows, cols]`.
    Int4 {
        data: Vec<u32>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
        group_size: usize,
    },
}

impl Weight {
    pub fn bf16(data: Vec<u16>, rows: usize, cols: usize) -> Result<Self, CoreError> {
        if data.len() != rows * cols {
            return Err(CoreError::Shape(format!(
                "bf16 weight: data {} != {rows} * {cols}",
                data.len()
            )));
        }
        Ok(Self::Bf16 { data, rows, cols })
    }

    pub fn f32(data: Vec<f32>, rows: usize, cols: usize) -> Result<Self, CoreError> {
        if data.len() != rows * cols {
            return Err(CoreError::Shape(format!(
                "f32 weight: data {} != {rows} * {cols}",
                data.len()
            )));
        }
        Ok(Self::F32 { data, rows, cols })
    }

    pub fn int4(
        data: Vec<u32>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Self, CoreError> {
        validate_group_size(group_size).map_err(CoreError::Kernel)?;
        let wpr = int4_words_per_row(cols);
        let gpr = int4_groups_per_row(cols, group_size);
        if data.len() != rows * wpr {
            return Err(CoreError::Shape(format!(
                "int4 weight: packed {} != {rows} * {wpr}",
                data.len()
            )));
        }
        if scales.len() != rows * gpr {
            return Err(CoreError::Shape(format!(
                "int4 weight: scales {} != {rows} * {gpr}",
                scales.len()
            )));
        }
        Ok(Self::Int4 {
            data,
            scales,
            rows,
            cols,
            group_size,
        })
    }

    /// Quantize this weight matrix to symmetric per-group INT4.
    pub fn quantize_int4(&self, group_size: usize) -> Result<Self, CoreError> {
        match self {
            Self::Bf16 { data, rows, cols } => {
                let (packed, scales) =
                    quantize_int4_bf16(data, *rows, *cols, group_size).map_err(CoreError::Kernel)?;
                Self::int4(packed, scales, *rows, *cols, group_size)
            }
            Self::F32 { data, rows, cols } => {
                let (packed, scales) =
                    quantize_int4_f32(data, *rows, *cols, group_size).map_err(CoreError::Kernel)?;
                Self::int4(packed, scales, *rows, *cols, group_size)
            }
            Self::Int4 { .. } => Ok(self.clone()),
        }
    }

    /// Storage size of the tensor payload in bytes.
    pub fn storage_bytes(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len() * 2,
            Self::F32 { data, .. } => data.len() * 4,
            Self::Int4 { data, scales, .. } => (data.len() + scales.len()) * 4,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. } | Self::F32 { rows, .. } | Self::Int4 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. } | Self::F32 { cols, .. } | Self::Int4 { cols, .. } => *cols,
        }
    }

    pub fn numel(&self) -> usize {
        self.rows() * self.cols()
    }

    /// `out = x @ W^T (+ bias)` where `x` is `[rows, cols]` `f32` and `out` is
    /// `[rows, self.rows()]` `f32`. `scratch_t` is the feature-major workspace
    /// required by the large batched path (see `dory_kernels::linear_bf16`).
    pub fn linear(
        &self,
        x: &[f32],
        rows: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
        scratch_t: &mut [f32],
    ) -> Result<(), CoreError> {
        let out_features = self.rows();
        #[cfg(feature = "gpu")]
        if bias.is_none() {
            if let Some(result) = crate::gpu::linear(self, x, rows, out) {
                return result;
            }
        }
        match self {
            Self::Bf16 { data, .. } => {
                linear_bf16(x, rows, data, out_features, bias, out, scratch_t)
            }
            Self::F32 { data, .. } => {
                linear_f32(x, rows, data, out_features, bias, out, scratch_t)
            }
            Self::Int4 {
                data,
                scales,
                cols,
                group_size,
                ..
            } => linear_int4(
                x,
                rows,
                data,
                scales,
                out_features,
                *cols,
                *group_size,
                bias,
                out,
                scratch_t,
            ),
        }
        .map_err(|e| match e {
            KernelError::ShapeMismatch(m) => CoreError::Shape(m),
            other => CoreError::Kernel(other),
        })
    }

    /// Extract the matrix data as `f32` (used for small tensors such as the
    /// depthwise conv weight). Big BF16 matrices should stay BF16.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::Bf16 { data, .. } => data
                .iter()
                .map(|&b| dory_kernels::bf16_to_f32(b))
                .collect(),
            Self::F32 { data, .. } => data.clone(),
            Self::Int4 {
                data,
                scales,
                rows,
                cols,
                group_size,
            } => dequantize_int4(data, scales, *rows, *cols, *group_size).unwrap_or_default(),
        }
    }
}

/// A linear layer with bias: `y = x @ W^T + b`.
#[derive(Debug, Clone)]
pub struct LinearBias {
    pub weight: Weight,
    pub bias: Vec<f32>,
}

impl LinearBias {
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
        scratch_t: &mut [f32],
    ) -> Result<(), CoreError> {
        self.weight
            .linear(x, rows, Some(&self.bias), out, scratch_t)
    }
}

/// Named tensor map produced by `dory-loader`.
pub type WeightMap = std::collections::HashMap<String, Weight>;

/// Helper for extracting tensors from a [`WeightMap`] with shape checks.
pub struct WeightMapReader<'a> {
    map: &'a mut WeightMap,
}

impl<'a> WeightMapReader<'a> {
    pub fn new(map: &'a mut WeightMap) -> Self {
        Self { map }
    }

    /// Take a matrix tensor, validating `[rows, cols]`.
    pub fn take(&mut self, key: &str, rows: usize, cols: usize) -> Result<Weight, CoreError> {
        let w = self
            .map
            .remove(key)
            .ok_or_else(|| CoreError::MissingTensor(key.to_string()))?;
        if w.rows() != rows || w.cols() != cols {
            return Err(CoreError::Shape(format!(
                "tensor {key}: expected [{rows}, {cols}], got [{}, {}]",
                w.rows(),
                w.cols()
            )));
        }
        Ok(w)
    }

    /// Take a flat vector tensor (any shape with `len` elements), as `f32`.
    pub fn take_vec(&mut self, key: &str, len: usize) -> Result<Vec<f32>, CoreError> {
        let w = self
            .map
            .remove(key)
            .ok_or_else(|| CoreError::MissingTensor(key.to_string()))?;
        if w.numel() != len {
            return Err(CoreError::Shape(format!(
                "tensor {key}: expected {len} elements, got {}",
                w.numel()
            )));
        }
        Ok(w.to_f32_vec())
    }

    /// Take an optional tensor; `None` when absent.
    pub fn take_opt(&mut self, key: &str, rows: usize, cols: usize) -> Result<Option<Weight>, CoreError> {
        if !self.map.contains_key(key) {
            return Ok(None);
        }
        self.take(key, rows, cols).map(Some)
    }

    /// Number of leftover tensors (should be zero after loading a full model).
    pub fn remaining(&self) -> usize {
        self.map.len()
    }

    pub fn remaining_keys(&self) -> Vec<String> {
        self.map.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_linear_bf16_and_f32_agree() {
        let x = [0.5f32, -1.0, 2.0, 0.25];
        let w_f32 = vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, 1.0]; // [2, 4]
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| dory_kernels::f32_to_bf16(v)).collect();
        let a = Weight::f32(w_f32.clone(), 2, 4).unwrap();
        let b = Weight::bf16(w_bf16, 2, 4).unwrap();
        let mut out_a = [0.0f32; 2];
        let mut out_b = [0.0f32; 2];
        a.linear(&x, 1, None, &mut out_a, &mut []).unwrap();
        b.linear(&x, 1, None, &mut out_b, &mut []).unwrap();
        // BF16 rounds the weights; values here are exactly representable
        assert_eq!(out_a, out_b);
        assert!((out_a[0] - 5.5).abs() < 1e-6); // 0.5*1 - 1*2 + 2*3 + 0.25*4
        assert!((out_a[1] - 3.25).abs() < 1e-6); // 0.5*-1 - 1*0.5 + 2*2 + 0.25*1
    }

    #[test]
    fn reader_validates_shapes() {
        let mut map = WeightMap::new();
        map.insert(
            "w".to_string(),
            Weight::f32(vec![1.0; 6], 2, 3).unwrap(),
        );
        let mut r = WeightMapReader::new(&mut map);
        assert!(r.take("w", 2, 3).is_ok());
        assert_eq!(r.remaining(), 0);
        assert!(r.take("missing", 1, 1).is_err());
    }
}
