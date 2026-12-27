//! The Dory2.0 model graph: Prelude (layers `0..n_input`), RecurrentCore
//! (`n_input..n_input+n_recurrent`, executed `k` times per forward pass) and
//! Coda (`n_input+n_recurrent..52`), plus the loop conditioner, loop seam and
//! state update modules. Tensor names and shapes match the released safetensors
//! checkpoint exactly (774 tensors, all BF16).

use crate::config::{Dory2Config, LayerKind};
use crate::weight::{LinearBias, Weight, WeightMap, WeightMapReader};
use crate::CoreError;

/// Gated DeltaProduct mixer weights (`model.layers.{i}.mixer.*`).
#[derive(Debug, Clone)]
pub struct GdpWeights {
    pub v_proj: Weight,
    pub k_proj: Weight,
    pub q_proj: Weight,
    pub z_proj: Weight,
    pub a_proj: Weight,
    pub b_proj: Weight,
    /// depthwise conv weight `[channels, width]`
    pub conv1d_weight: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    /// grouped RMSNorm gain `[v_dim]`
    pub norm_weight: Vec<f32>,
    pub out_proj: Weight,
}

/// Grouped-query attention weights (no RoPE in Dory2.0).
#[derive(Debug, Clone)]
pub struct GqaWeights {
    pub q_proj: Weight,
    pub k_proj: Weight,
    pub v_proj: Weight,
    pub o_proj: Weight,
}

/// ReLU^2 MLP weights: `down_proj(relu(up_proj(x))^2)`.
#[derive(Debug, Clone)]
pub struct MlpWeights {
    pub up_proj: Weight,
    pub down_proj: Weight,
}

/// Per-layer mixer.
#[derive(Debug, Clone)]
pub enum Mixer {
    Gdp(Box<GdpWeights>),
    Gqa(GqaWeights),
    Mlp(MlpWeights),
}

/// Per-layer loop conditioning adapter (present for layers `>= n_input_layers`).
#[derive(Debug, Clone)]
pub struct LoopConditioningWeights {
    pub gamma_head: LinearBias,
    pub beta_head: LinearBias,
    pub gate_head: LinearBias,
    pub adapter_gate: Option<LinearBias>,
    pub down_proj: Option<Weight>,
    pub up_proj: Option<Weight>,
}

/// One decoder layer.
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    pub kind: LayerKind,
    pub norm_weight: Vec<f32>,
    pub mixer: Mixer,
    pub loop_conditioning: Option<LoopConditioningWeights>,
    /// index into the arena KV cache (GQA layers only)
    pub kv_index: Option<usize>,
    /// index into the arena GDP state pool (GDP layers only)
    pub gdp_index: Option<usize>,
}

/// `model.loop_conditioner`: sinusoidal loop-step embedding + MLP.
#[derive(Debug, Clone)]
pub struct LoopConditionerWeights {
    pub mlp0: LinearBias,
    pub mlp2: LinearBias,
}

/// `model.loop_seam`: entry conditioning and exit gate.
#[derive(Debug, Clone)]
pub struct LoopSeamWeights {
    pub entry_norm: Vec<f32>,
    pub entry_gamma: LinearBias,
    pub entry_beta: LinearBias,
    pub input_mix: Option<LinearBias>,
    pub exit_gate: LinearBias,
}

/// `model.state_update`: residual state mixing per loop step.
#[derive(Debug, Clone)]
pub struct StateUpdateWeights {
    pub proj: LinearBias,
    pub base_alpha_raw: Vec<f32>,
}

/// The full Dory2.0 model weights.
#[derive(Debug, Clone)]
pub struct Dory2Model {
    pub config: Dory2Config,
    pub embed_tokens: Weight,
    pub layers: Vec<DecoderLayer>,
    pub loop_conditioner: LoopConditionerWeights,
    pub loop_seam: LoopSeamWeights,
    pub state_update: StateUpdateWeights,
    pub norm_f: Vec<f32>,
    pub lm_head: Weight,
}

impl Dory2Model {
    /// Build the model from a parsed config and a tensor map (e.g. produced by
    /// `dory-loader` from safetensors). Every expected tensor is shape-checked;
    /// missing or mismatched tensors are errors.
    pub fn from_weight_map(config: Dory2Config, map: &mut WeightMap) -> Result<Self, CoreError> {
        config.validate()?;
        let d = config.hidden_size;
        let c = config.loop_conditioning_hidden_size;
        let rank = config.loop_adapter_rank;
        let r = config.linear_num_householder;
        let width = config.linear_conv_kernel_dim;
        let v_dim = config.gdp_value_width();
        let k_dim = config.gdp_key_width();
        let hv = config.linear_num_value_heads;
        let channels = config.gdp_conv_channels();
        let q_width = config.num_attention_heads * config.head_dim;
        let kv_width = config.num_key_value_heads * config.head_dim;
        let intermediate = config.intermediate_size;

        let mut rd = WeightMapReader::new(map);

        let embed_tokens = rd.take("model.embed_tokens.weight", config.vocab_size, d)?;
        let lm_head = rd.take("lm_head.weight", config.vocab_size, d)?;
        let norm_f = rd.take_vec("model.norm_f.weight", d)?;

        let loop_conditioner = LoopConditionerWeights {
            mlp0: LinearBias {
                weight: rd.take("model.loop_conditioner.mlp.0.weight", c, 2 * c)?,
                bias: rd.take_vec("model.loop_conditioner.mlp.0.bias", c)?,
            },
            mlp2: LinearBias {
                weight: rd.take("model.loop_conditioner.mlp.2.weight", c, c)?,
                bias: rd.take_vec("model.loop_conditioner.mlp.2.bias", c)?,
            },
        };

        let input_mix = if config.loop_input_mixing {
            Some(LinearBias {
                weight: rd.take("model.loop_seam.input_mix.weight", d, c)?,
                bias: rd.take_vec("model.loop_seam.input_mix.bias", d)?,
            })
        } else {
            None
        };
        let loop_seam = LoopSeamWeights {
            entry_norm: rd.take_vec("model.loop_seam.entry_norm.weight", d)?,
            entry_gamma: LinearBias {
                weight: rd.take("model.loop_seam.entry_gamma.weight", d, c)?,
                bias: rd.take_vec("model.loop_seam.entry_gamma.bias", d)?,
            },
            entry_beta: LinearBias {
                weight: rd.take("model.loop_seam.entry_beta.weight", d, c)?,
                bias: rd.take_vec("model.loop_seam.entry_beta.bias", d)?,
            },
            input_mix,
            exit_gate: LinearBias {
                weight: rd.take("model.loop_seam.exit_gate.weight", d, c)?,
                bias: rd.take_vec("model.loop_seam.exit_gate.bias", d)?,
            },
        };

        let state_update = StateUpdateWeights {
            proj: LinearBias {
                weight: rd.take("model.state_update.proj.weight", d, d)?,
                bias: rd.take_vec("model.state_update.proj.bias", d)?,
            },
            base_alpha_raw: rd.take_vec("model.state_update.base_alpha_raw", d)?,
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut kv_counter = 0usize;
        let mut gdp_counter = 0usize;
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let norm_weight = rd.take_vec(&format!("{prefix}.norm.weight"), d)?;
            let kind = config.layer_types[i];
            let mixer = match kind {
                LayerKind::LinearAttention => {
                    let m = prefix.clone() + ".mixer";
                    let w = GdpWeights {
                        v_proj: rd.take(&format!("{m}.v_proj.weight"), r * v_dim, d)?,
                        k_proj: rd.take(&format!("{m}.k_proj.weight"), r * k_dim, d)?,
                        q_proj: rd.take(&format!("{m}.q_proj.weight"), k_dim, d)?,
                        z_proj: rd.take(&format!("{m}.z_proj.weight"), v_dim, d)?,
                        a_proj: rd.take(&format!("{m}.a_proj.weight"), hv, d)?,
                        b_proj: rd.take(&format!("{m}.b_proj.weight"), r * hv, d)?,
                        conv1d_weight: rd.take_vec(&format!("{m}.conv1d.weight"), channels * width)?,
                        dt_bias: rd.take_vec(&format!("{m}.dt_bias"), hv)?,
                        a_log: rd.take_vec(&format!("{m}.A_log"), hv)?,
                        norm_weight: rd.take_vec(&format!("{m}.norm.weight"), v_dim)?,
                        out_proj: rd.take(&format!("{m}.out_proj.weight"), d, v_dim)?,
                    };
                    gdp_counter += 1;
                    Mixer::Gdp(Box::new(w))
                }
                LayerKind::FullAttention => {
                    let m = prefix.clone() + ".mixer";
                    let w = GqaWeights {
                        q_proj: rd.take(&format!("{m}.q_proj.weight"), q_width, d)?,
                        k_proj: rd.take(&format!("{m}.k_proj.weight"), kv_width, d)?,
                        v_proj: rd.take(&format!("{m}.v_proj.weight"), kv_width, d)?,
                        o_proj: rd.take(&format!("{m}.o_proj.weight"), d, q_width)?,
                    };
                    kv_counter += 1;
                    Mixer::Gqa(w)
                }
                LayerKind::Mlp => {
                    let m = prefix.clone() + ".mixer";
                    let w = MlpWeights {
                        up_proj: rd.take(&format!("{m}.up_proj.weight"), intermediate, d)?,
                        down_proj: rd.take(&format!("{m}.down_proj.weight"), d, intermediate)?,
                    };
                    Mixer::Mlp(w)
                }
            };
            let (kv_index, gdp_index) = match kind {
                LayerKind::FullAttention => {
                    let idx = kv_counter - 1;
                    (Some(idx), None)
                }
                LayerKind::LinearAttention => {
                    let idx = gdp_counter - 1;
                    (None, Some(idx))
                }
                LayerKind::Mlp => (None, None),
            };

            let loop_conditioning = if i >= config.n_input_layers {
                let lc = format!("{prefix}.loop_conditioning");
                let (adapter_gate, down_proj, up_proj) = if rank > 0 {
                    (
                        Some(LinearBias {
                            weight: rd.take(&format!("{lc}.adapter_gate.weight"), rank, c)?,
                            bias: rd.take_vec(&format!("{lc}.adapter_gate.bias"), rank)?,
                        }),
                        Some(rd.take(&format!("{lc}.down_proj.weight"), rank, d)?),
                        Some(rd.take(&format!("{lc}.up_proj.weight"), d, rank)?),
                    )
                } else {
                    (None, None, None)
                };
                Some(LoopConditioningWeights {
                    gamma_head: LinearBias {
                        weight: rd.take(&format!("{lc}.gamma_head.weight"), d, c)?,
                        bias: rd.take_vec(&format!("{lc}.gamma_head.bias"), d)?,
                    },
                    beta_head: LinearBias {
                        weight: rd.take(&format!("{lc}.beta_head.weight"), d, c)?,
                        bias: rd.take_vec(&format!("{lc}.beta_head.bias"), d)?,
                    },
                    gate_head: LinearBias {
                        weight: rd.take(&format!("{lc}.gate_head.weight"), d, c)?,
                        bias: rd.take_vec(&format!("{lc}.gate_head.bias"), d)?,
                    },
                    adapter_gate,
                    down_proj,
                    up_proj,
                })
            } else {
                None
            };

            layers.push(DecoderLayer {
                kind,
                norm_weight,
                mixer,
                loop_conditioning,
                kv_index,
                gdp_index,
            });
        }

        if rd.remaining() != 0 {
            let mut keys = rd.remaining_keys();
            keys.sort();
            return Err(CoreError::Shape(format!(
                "{} unexpected tensors left in weight map: {:?}",
                keys.len(),
                keys.iter().take(5).collect::<Vec<_>>()
            )));
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            loop_conditioner,
            loop_seam,
            state_update,
            norm_f,
            lm_head,
        })
    }

    /// number of GQA layers (KV cache slabs)
    pub fn num_gqa_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Gqa(_)))
            .count()
    }

    /// number of GDP layers (state pool entries)
    pub fn num_gdp_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Gdp(_)))
            .count()
    }

    /// range of the prelude: `0..n_input_layers`
    pub fn prelude_range(&self) -> std::ops::Range<usize> {
        0..self.config.n_input_layers
    }

    /// range of the recurrent core
    pub fn recurrent_range(&self) -> std::ops::Range<usize> {
        self.config.n_input_layers..self.config.n_input_layers + self.config.n_recurrent_layers
    }

    /// range of the coda
    pub fn coda_range(&self) -> std::ops::Range<usize> {
        self.config.n_input_layers + self.config.n_recurrent_layers..self.config.num_hidden_layers
    }

    /// Largest `out_features` of any linear in the model; sizes the feature-
    /// major matmul scratch workspace.
    pub fn max_linear_out_features(&self) -> usize {
        let mut max = self.lm_head.rows();
        let mut consider = |w: &Weight| max = max.max(w.rows());
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Gdp(m) => {
                    consider(&m.v_proj);
                    consider(&m.k_proj);
                    consider(&m.q_proj);
                    consider(&m.z_proj);
                    consider(&m.a_proj);
                    consider(&m.b_proj);
                    consider(&m.out_proj);
                }
                Mixer::Gqa(m) => {
                    consider(&m.q_proj);
                    consider(&m.k_proj);
                    consider(&m.v_proj);
                    consider(&m.o_proj);
                }
                Mixer::Mlp(m) => {
                    consider(&m.up_proj);
                    consider(&m.down_proj);
                }
            }
            if let Some(lc) = &layer.loop_conditioning {
                consider(&lc.gamma_head.weight);
                consider(&lc.beta_head.weight);
                consider(&lc.gate_head.weight);
                if let Some(w) = &lc.down_proj {
                    consider(w);
                }
                if let Some(w) = &lc.up_proj {
                    consider(w);
                }
                if let Some(ag) = &lc.adapter_gate {
                    consider(&ag.weight);
                }
            }
        }
        consider(&self.loop_conditioner.mlp0.weight);
        consider(&self.loop_conditioner.mlp2.weight);
        consider(&self.loop_seam.entry_gamma.weight);
        consider(&self.loop_seam.entry_beta.weight);
        consider(&self.loop_seam.exit_gate.weight);
        if let Some(im) = &self.loop_seam.input_mix {
            consider(&im.weight);
        }
        consider(&self.state_update.proj.weight);
        max
    }
}

/// Test utilities: a tiny complete random weight map (also used by the
/// integration tests in `tests/`). `#[test]` functions are stripped from
/// non-test builds automatically.
pub mod tests {
    use super::*;
    use crate::config::LayerKind;

    /// Build a tiny but complete random weight map matching a tiny config, so
    /// the graph builder can be tested without the 4B checkpoint.
    pub fn tiny_test_model() -> (Dory2Config, WeightMap) {
        let cfg: Dory2Config = serde_json::from_str(
            r#"{
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 4, "rms_norm_eps": 1e-05, "max_position_embeddings": 128,
            "layer_types": ["linear_attention", "mlp", "full_attention",
                            "linear_attention", "full_attention", "mlp"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 4, "linear_value_head_dim": 2,
            "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
            "n_input_layers": 2, "n_recurrent_layers": 2, "n_output_layers": 2,
            "n_recurrent_loops": 4, "loop_conditioning_hidden_size": 8,
            "loop_conditioning_max_loops": 4, "loop_adapter_rank": 4,
            "loop_input_mixing": true
        }"#,
        )
        .unwrap();
        let mut map = WeightMap::new();
        let d = cfg.hidden_size;
        let c = cfg.loop_conditioning_hidden_size;
        let rank = cfg.loop_adapter_rank;
        let r = cfg.linear_num_householder;
        let v_dim = cfg.gdp_value_width();
        let k_dim = cfg.gdp_key_width();
        let hv = cfg.linear_num_value_heads;
        let channels = cfg.gdp_conv_channels();
        let width = cfg.linear_conv_kernel_dim;
        let mut seed = 42u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u32 << 31) as f32) * 0.04 - 0.02
        };
        let mut mat = |map: &mut WeightMap, key: String, rows: usize, cols: usize| {
            let data: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
            map.insert(key, Weight::f32(data, rows, cols).unwrap());
        };
        let vec = |map: &mut WeightMap, key: String, len: usize, fill: f32| {
            map.insert(key, Weight::f32(vec![fill; len], len, 1).unwrap());
        };
        mat(&mut map, "model.embed_tokens.weight".into(), cfg.vocab_size, d);
        mat(&mut map, "lm_head.weight".into(), cfg.vocab_size, d);
        vec(&mut map, "model.norm_f.weight".into(), d, 1.0);
        mat(&mut map, "model.loop_conditioner.mlp.0.weight".into(), c, 2 * c);
        vec(&mut map, "model.loop_conditioner.mlp.0.bias".into(), c, 0.0);
        mat(&mut map, "model.loop_conditioner.mlp.2.weight".into(), c, c);
        vec(&mut map, "model.loop_conditioner.mlp.2.bias".into(), c, 0.0);
        vec(&mut map, "model.loop_seam.entry_norm.weight".into(), d, 1.0);
        for name in ["entry_gamma", "entry_beta", "input_mix", "exit_gate"] {
            mat(&mut map, format!("model.loop_seam.{name}.weight"), d, c);
            vec(&mut map, format!("model.loop_seam.{name}.bias"), d, 0.0);
        }
        mat(&mut map, "model.state_update.proj.weight".into(), d, d);
        vec(&mut map, "model.state_update.proj.bias".into(), d, 0.0);
        vec(&mut map, "model.state_update.base_alpha_raw".into(), d, 0.0);

        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            vec(&mut map, format!("{p}.norm.weight"), d, 1.0);
            match cfg.layer_types[i] {
                LayerKind::LinearAttention => {
                    let m = format!("{p}.mixer");
                    mat(&mut map, format!("{m}.v_proj.weight"), r * v_dim, d);
                    mat(&mut map, format!("{m}.k_proj.weight"), r * k_dim, d);
                    mat(&mut map, format!("{m}.q_proj.weight"), k_dim, d);
                    mat(&mut map, format!("{m}.z_proj.weight"), v_dim, d);
                    mat(&mut map, format!("{m}.a_proj.weight"), hv, d);
                    mat(&mut map, format!("{m}.b_proj.weight"), r * hv, d);
                    mat(&mut map, format!("{m}.conv1d.weight"), channels, width);
                    vec(&mut map, format!("{m}.dt_bias"), hv, 1.0);
                    vec(&mut map, format!("{m}.A_log"), hv, 0.0);
                    vec(&mut map, format!("{m}.norm.weight"), v_dim, 1.0);
                    mat(&mut map, format!("{m}.out_proj.weight"), d, v_dim);
                }
                LayerKind::FullAttention => {
                    let m = format!("{p}.mixer");
                    mat(&mut map, format!("{m}.q_proj.weight"), 16, d);
                    mat(&mut map, format!("{m}.k_proj.weight"), 8, d);
                    mat(&mut map, format!("{m}.v_proj.weight"), 8, d);
                    mat(&mut map, format!("{m}.o_proj.weight"), d, 16);
                }
                LayerKind::Mlp => {
                    let m = format!("{p}.mixer");
                    mat(&mut map, format!("{m}.up_proj.weight"), 32, d);
                    mat(&mut map, format!("{m}.down_proj.weight"), d, 32);
                }
            }
            if i >= cfg.n_input_layers {
                let lc = format!("{p}.loop_conditioning");
                for name in ["gamma_head", "beta_head", "gate_head"] {
                    mat(&mut map, format!("{lc}.{name}.weight"), d, c);
                    vec(&mut map, format!("{lc}.{name}.bias"), d, 0.0);
                }
                mat(&mut map, format!("{lc}.adapter_gate.weight"), rank, c);
                vec(&mut map, format!("{lc}.adapter_gate.bias"), rank, 0.0);
                mat(&mut map, format!("{lc}.down_proj.weight"), rank, d);
                mat(&mut map, format!("{lc}.up_proj.weight"), d, rank);
            }
        }
        (cfg, map)
    }

    #[test]
    fn builds_from_tiny_weight_map() {
        let (cfg, mut map) = tiny_test_model();
        let model = Dory2Model::from_weight_map(cfg, &mut map).unwrap();
        assert_eq!(model.layers.len(), 6);
        assert_eq!(model.num_gqa_layers(), 2);
        assert_eq!(model.num_gdp_layers(), 2);
        assert_eq!(model.num_gqa_layers(), 2);
        assert!(model.layers[0].loop_conditioning.is_none());
        assert!(model.layers[2].loop_conditioning.is_some());
        assert_eq!(model.prelude_range(), 0..2);
        assert_eq!(model.recurrent_range(), 2..4);
        assert_eq!(model.coda_range(), 4..6);
    }

    #[test]
    fn missing_tensor_is_an_error() {
        let (cfg, mut map) = tiny_test_model();
        map.remove("model.layers.0.mixer.q_proj.weight");
        let err = Dory2Model::from_weight_map(cfg, &mut map).unwrap_err();
        assert!(matches!(err, CoreError::MissingTensor(_)));
    }
}
