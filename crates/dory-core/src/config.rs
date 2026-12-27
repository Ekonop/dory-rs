//! Dory2.0 configuration, mirroring `configuration_dory2.py` and the released
//! `config.json` of `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`.

use dory_kernels::GdpDims;
use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Mixer kind of one decoder layer (`config.layer_types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    /// Gated DeltaProduct linear attention
    #[serde(rename = "linear_attention")]
    LinearAttention,
    /// ReLU^2 MLP
    #[serde(rename = "mlp")]
    Mlp,
    /// Grouped-query attention (no RoPE)
    #[serde(rename = "full_attention")]
    FullAttention,
}

/// Dory2.0 model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dory2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<LayerKind>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_householder: usize,
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    pub n_recurrent_loops: usize,
    pub loop_conditioning_hidden_size: usize,
    pub loop_conditioning_max_loops: usize,
    pub loop_adapter_rank: usize,
    pub loop_input_mixing: bool,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default)]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: u32,
    /// GDP chunk size in virtual steps (reference default: 32).
    #[serde(default = "default_gdp_chunk_size")]
    pub gdp_chunk_size: usize,
}

fn default_gdp_chunk_size() -> usize {
    32
}

impl Dory2Config {
    /// Parse from the Hugging Face `config.json` content.
    pub fn from_json(json: &str) -> Result<Self, CoreError> {
        let cfg: Dory2Config =
            serde_json::from_str(json).map_err(|e| CoreError::Config(e.to_string()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural validation against the reference architecture invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        let err = |msg: String| CoreError::Config(msg);
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(err(format!(
                "layer_types has {} entries but num_hidden_layers={}",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
            != self.num_hidden_layers
        {
            return Err(err("n_input + n_recurrent + n_output != num_hidden_layers".into()));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return Err(err("num_attention_heads % num_key_value_heads != 0".into()));
        }
        if !self.linear_num_value_heads.is_multiple_of(self.linear_num_key_heads) {
            return Err(err("linear_num_value_heads % linear_num_key_heads != 0".into()));
        }
        if self.linear_num_householder == 0 || self.linear_conv_kernel_dim == 0 {
            return Err(err("householder steps and conv width must be > 0".into()));
        }
        if !self.loop_conditioning_hidden_size.is_multiple_of(2) {
            return Err(err("loop_conditioning_hidden_size must be even".into()));
        }
        if self.gdp_chunk_size == 0 {
            return Err(err("gdp_chunk_size must be > 0".into()));
        }
        Ok(())
    }

    /// GDP geometry derived from the linear-attention config fields.
    pub fn gdp_dims(&self) -> GdpDims {
        GdpDims {
            hk: self.linear_num_key_heads,
            ng: self.linear_num_value_heads / self.linear_num_key_heads,
            dk: self.linear_key_head_dim,
            dv: self.linear_value_head_dim,
        }
    }

    /// `hv * dv` — the GDP value width.
    pub fn gdp_value_width(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// `hk * dk` — the GDP key width.
    pub fn gdp_key_width(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Total depthwise-conv channels of a GDP mixer:
    /// `r * (v_dim + k_dim) + k_dim`.
    pub fn gdp_conv_channels(&self) -> usize {
        let r = self.linear_num_householder;
        r * (self.gdp_value_width() + self.gdp_key_width()) + self.gdp_key_width()
    }

    /// Validate a runtime loop count. The loop conditioner embedding depends on
    /// the *total* loop count, exactly like `config.n_recurrent_loops` in the
    /// reference implementation.
    pub fn validate_num_loops(&self, k: usize) -> Result<(), CoreError> {
        if k == 0 || k > self.loop_conditioning_max_loops {
            return Err(CoreError::InvalidLoops {
                k,
                max: self.loop_conditioning_max_loops,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_released_config_shape() {
        // Minimal but structurally valid config (not the full 4B one).
        let json = r#"{
            "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "rms_norm_eps": 1e-05, "max_position_embeddings": 1024,
            "layer_types": ["linear_attention", "mlp", "full_attention", "mlp"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 8, "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
            "n_input_layers": 1, "n_recurrent_layers": 2, "n_output_layers": 1,
            "n_recurrent_loops": 4, "loop_conditioning_hidden_size": 16,
            "loop_conditioning_max_loops": 4, "loop_adapter_rank": 8,
            "loop_input_mixing": true
        }"#;
        let cfg = Dory2Config::from_json(json).unwrap();
        assert_eq!(cfg.gdp_dims().hk, 2);
        assert_eq!(cfg.gdp_dims().ng, 2);
        assert_eq!(cfg.gdp_value_width(), 16);
        assert_eq!(cfg.gdp_key_width(), 16);
        assert_eq!(cfg.gdp_conv_channels(), 3 * (16 + 16) + 16);
        assert!(cfg.validate_num_loops(4).is_ok());
        assert!(cfg.validate_num_loops(5).is_err());
        assert!(cfg.validate_num_loops(0).is_err());
    }
}
