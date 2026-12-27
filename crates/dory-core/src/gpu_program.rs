//! Full on-device GPU decode forward pass (feature `gpu`).
//!
//! A whole token's forward — embedding -> prelude layers -> k x recurrent
//! layers -> coda layers — is recorded into **one** `wgpu::CommandEncoder`
//! with all activations, the GQA KV cache and the GDP states/conv histories
//! living in device buffers. Only the final hidden vector (`d` floats) and,
//! when the `lm_head` weight fits the GPU weight cap (e.g. INT4), the logits
//! are read back to the CPU per token; a larger `lm_head` (e.g. 805 MB BF16)
//! stays on the CPU.
//!
//! Decode semantics mirror `Dory2Runner::forward` exactly for `n = 1`,
//! `reset_states = false`:
//! - GDP states and conv histories are carried across tokens **and** loop
//!   iterations (persistent device buffers, updated in place).
//! - GQA K/V are written to the cache tail at the committed length on every
//!   layer invocation (intermediate loop steps overwrite it) and only the
//!   last invocation's K/V remains — the documented last-loop cached
//!   approximation for `k > 1`.
//!
//! All input-independent constants (loop conditioning embeddings and the
//! resulting per-layer gamma/beta/gate/adapter_gate vectors for every
//! `k = 1..=max_loops`, seam vectors, `softplus(base_alpha_raw)`, per-layer
//! norm gains, GDP `dt_bias`/`-exp(A_log)`) are precomputed on the CPU at init
//! and uploaded once into a single constant buffer addressed by dynamic
//! offsets, so the GPU program performs no cond-MLP forwards.
//!
//! After init the per-token hot path performs no heap allocation: all buffers,
//! bind groups and params are pre-created; the only queue writes per token are
//! the embedding row and the attention params.

use std::sync::Arc;
use std::time::Instant;

use dory_arena::HybridStateArena;
use dory_kernels::gpu::{wgpu, DeviceBuffer, GpuContext, GpuWeight};
use dory_kernels::bf16_to_f32;

use crate::forward::{loop_conditioner_forward, softplus};
use crate::gpu::{context, program_weight, GPU_MAX_WEIGHT_BYTES};
use crate::model::{Dory2Model, Mixer};
use crate::runner::sample_from_logits;
use crate::weight::Weight;
use crate::workspace::Workspace;
use crate::CoreError;

// Elementwise op ids — must match ELEMENTWISE_WGSL in dory-kernels.
const EW_SILU: u32 = 0;
const EW_RELU2: u32 = 1;
const EW_SIGMOID: u32 = 2;
const EW_SCALE: u32 = 4;
const EW_ADD: u32 = 5;
const EW_MUL: u32 = 6;
const EW_GAMMA_BETA: u32 = 7;
const EW_ADD_MUL: u32 = 8;
const EW_STATE_MIX: u32 = 9;
const EW_AFFINE_ACT: u32 = 10;
const EW_COPY: u32 = 11;
const ACT_SIGMOID: u32 = 1;
const ACT_SOFTPLUS: u32 = 2;

/// GDP decode kernel flags: q on the last virtual step, decay on the first.
const GDP_FLAGS_COMPACT: u32 = 0b11;

fn gpu_err(e: dory_kernels::gpu::GpuError) -> CoreError {
    CoreError::Cache(e.to_string())
}

/// Model geometry derived from the config.
struct Geom {
    d: usize,
    rank: usize,
    r: usize,
    width: usize,
    hist: usize,
    v_dim: usize,
    k_dim: usize,
    hv: usize,
    groups: usize,
    hk: usize,
    ng: usize,
    dk: usize,
    dv: usize,
    channels: usize,
    intermediate: usize,
    q_width: usize,
    kv_width: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    eps: f32,
    vocab: usize,
    num_layers: usize,
    n_prelude: usize,
    n_recurrent: usize,
    num_gqa: usize,
    num_gdp: usize,
    max_k: usize,
}

impl Geom {
    fn from_model(model: &Dory2Model) -> Self {
        let cfg = &model.config;
        let dims = cfg.gdp_dims();
        Self {
            d: cfg.hidden_size,
            rank: cfg.loop_adapter_rank,
            r: cfg.linear_num_householder,
            width: cfg.linear_conv_kernel_dim,
            hist: cfg.linear_conv_kernel_dim - 1,
            v_dim: cfg.gdp_value_width(),
            k_dim: cfg.gdp_key_width(),
            hv: dims.hv(),
            groups: dims.groups(),
            hk: dims.hk,
            ng: dims.ng,
            dk: dims.dk,
            dv: dims.dv,
            channels: cfg.gdp_conv_channels(),
            intermediate: cfg.intermediate_size,
            q_width: cfg.num_attention_heads * cfg.head_dim,
            kv_width: cfg.num_key_value_heads * cfg.head_dim,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            hd: cfg.head_dim,
            eps: cfg.rms_norm_eps,
            vocab: cfg.vocab_size,
            num_layers: cfg.num_hidden_layers,
            n_prelude: cfg.n_input_layers,
            n_recurrent: cfg.n_recurrent_layers,
            num_gqa: model.num_gqa_layers(),
            num_gdp: model.num_gdp_layers(),
            max_k: cfg.loop_conditioning_max_loops,
        }
    }
}

/// Shared activation workspace buffers (reused by every layer; layers execute
/// sequentially inside the single command encoder).
struct WsBuffers {
    x: DeviceBuffer,
    y: DeviceBuffer,
    mix: DeviceBuffer,
    initial: DeviceBuffer,
    state: DeviceBuffer,
    loop_input: DeviceBuffer,
    updated: DeviceBuffer,
    hidden: DeviceBuffer,
    t: DeviceBuffer,
    su_beta: DeviceBuffer,
    up: DeviceBuffer,
    down: DeviceBuffer,
    up_mlp: DeviceBuffer,
    q: DeviceBuffer,
    attn: DeviceBuffer,
    scores: DeviceBuffer,
    v_in: DeviceBuffer,
    v_out: DeviceBuffer,
    k_in: DeviceBuffer,
    k_out: DeviceBuffer,
    q_in: DeviceBuffer,
    q_out: DeviceBuffer,
    beta: DeviceBuffer,
    a: DeviceBuffer,
    decay_first: DeviceBuffer,
    z: DeviceBuffer,
    gdp_out: DeviceBuffer,
    out_token: DeviceBuffer,
    dummy: DeviceBuffer,
}

/// A pre-created elementwise dispatch (bind group + params + workgroups).
struct EwSite {
    bg: wgpu::BindGroup,
    workgroups: u32,
}

/// A pre-created decode-matmul dispatch.
struct MatmulSite {
    bg: wgpu::BindGroup,
    workgroups: u32,
    is_int4: bool,
}

/// A pre-created norm-style dispatch whose weight binding is a dynamic
/// offset into the constant buffer.
struct NormSite {
    bg: wgpu::BindGroup,
    workgroups: u32,
}

/// A pre-created L2-norm-rows dispatch.
struct L2Site {
    bg: wgpu::BindGroup,
    workgroups: u32,
}

/// A pre-created depthwise conv1d decode dispatch.
struct ConvSite {
    bg: wgpu::BindGroup,
    workgroups: u32,
}

struct CondMatmuls {
    down: MatmulSite,
    up: MatmulSite,
}

struct GdpProg {
    v_proj: MatmulSite,
    k_proj: MatmulSite,
    q_proj: MatmulSite,
    conv_v: ConvSite,
    conv_k: ConvSite,
    conv_q: ConvSite,
    b_proj: MatmulSite,
    a_proj: MatmulSite,
    z_proj: MatmulSite,
    out_proj: MatmulSite,
    decode_bg: wgpu::BindGroup,
    /// consts slot of the grouped-norm weight
    norm_slot: usize,
    /// consts slots of dt_bias and -exp(A_log)
    dt_bias_slot: usize,
    neg_alog_slot: usize,
}

#[allow(clippy::large_enum_variant)]
enum MixerProg {
    Mlp {
        up: MatmulSite,
        down: MatmulSite,
    },
    Gqa {
        q_proj: MatmulSite,
        k_proj: MatmulSite,
        v_proj: MatmulSite,
        o_proj: MatmulSite,
        scores_bg: wgpu::BindGroup,
        weighted_bg: wgpu::BindGroup,
    },
    Gdp(Box<GdpProg>), // boxed: large variant
}

struct LayerProg {
    /// out-of-place RMSNorm site for this layer's stream role
    /// (prelude/recurrent: x -> y; coda: state -> y)
    norm: NormSite,
    /// consts slot of this layer's RMSNorm gain
    norm_slot: usize,
    mixer: MixerProg,
    /// adapter down/up projections (conditioned layers with rank > 0)
    cond: Option<CondMatmuls>,
}

/// The shared elementwise sites (buffer patterns are shared across layers;
/// per-layer / per-step constants arrive via dynamic offsets).
struct EwSites {
    gamma_beta: EwSite,
    mul_ag: EwSite,
    add_up: EwSite,
    mul_gate: EwSite,
    residual_x: EwSite,
    residual_state: EwSite,
    seam_gamma_beta: EwSite,
    seam_add_mul: EwSite,
    loop_add: EwSite,
    su_beta: EwSite,
    updated_mix: EwSite,
    state_mix: EwSite,
    relu2_up_mlp: EwSite,
    silu_v: EwSite,
    silu_k: EwSite,
    silu_q: EwSite,
    scale_q: EwSite,
    sigmoid_beta: EwSite,
    silu_z: EwSite,
    mul_z: EwSite,
    decay_first: EwSite,
    copy_initial: EwSite,
    copy_state: EwSite,
    copy_x: EwSite,
}

/// Slot layout of the single constant buffer. Every vector occupies one slot
/// of `slot_len` f32 elements; slots are `slot_stride` bytes apart so dynamic
/// offsets satisfy the device's offset alignment.
struct ConstsLayout {
    slot_stride: usize,
    softplus_base: usize,
    su_bias: usize,
    norm_f: usize,
    entry_norm: usize,
    layer_norm: Vec<usize>,
    gdp_dt_bias: Vec<usize>,
    gdp_neg_alog: Vec<usize>,
    gdp_norm: Vec<usize>,
    /// [k-1][step] -> base slot of the 4 seam vectors
    /// (entry_gamma, entry_beta, input_mix, exit_gate)
    seam_base: Vec<Vec<usize>>,
    /// [k-1][step] -> base slot of the per-conditioned-layer block
    /// (gamma, beta, gate, adapter_gate per conditioned layer)
    cond_base: Vec<Vec<usize>>,
    total_slots: usize,
}

// ---------------------------------------------------------------------------
// bind group entry helpers
// ---------------------------------------------------------------------------

fn entry_buf<'a>(binding: u32, buf: &'a DeviceBuffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.buffer().as_entire_binding(),
    }
}

fn entry_weight<'a>(binding: u32, w: &'a GpuWeight) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: w.buffer().as_entire_binding(),
    }
}

fn entry_uniform<'a>(binding: u32, buf: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

/// A constant-vector slot bound with a dynamic offset: the binding covers one
/// slot (`slot_stride` bytes at offset 0); the dynamic offset selects the slot
/// at record time.
fn entry_consts<'a>(
    binding: u32,
    consts: &'a DeviceBuffer,
    slot_stride: u64,
) -> Result<wgpu::BindGroupEntry<'a>, CoreError> {
    let size = std::num::NonZeroU64::new(slot_stride)
        .ok_or_else(|| CoreError::Shape("zero consts slot stride".into()))?;
    Ok(wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: consts.buffer(),
            offset: 0,
            size: Some(size),
        }),
    })
}

/// How an elementwise `b`/`c` input is bound.
enum EwBinding<'a> {
    /// a plain device buffer (dynamic offset 0 at record time)
    Buf(&'a DeviceBuffer),
    /// a slot of the shared constant buffer (dynamic offset = slot byte offset)
    Consts,
}

// ---------------------------------------------------------------------------
// site factory
// ---------------------------------------------------------------------------

struct SiteFactory<'a> {
    ctx: &'a GpuContext,
    geom: &'a Geom,
    consts: &'a DeviceBuffer,
    slot_stride: u64,
    attn_params: &'a wgpu::Buffer,
}

impl<'a> SiteFactory<'a> {
    #[allow(clippy::too_many_arguments)]
    fn ew(
        &self,
        a: &DeviceBuffer,
        b: EwBinding,
        c: EwBinding,
        out: &DeviceBuffer,
        count: usize,
        op: u32,
        act: u32,
        scale: f32,
    ) -> Result<EwSite, CoreError> {
        let params = self.ctx.create_uniform_buffer("ew-params", 16).map_err(gpu_err)?;
        let params_data: [u32; 4] = [count as u32, op, act, scale.to_bits()];
        self.ctx
            .queue()
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let b_entry = match b {
            EwBinding::Buf(buf) => entry_buf(1, buf),
            EwBinding::Consts => entry_consts(1, self.consts, self.slot_stride)?,
        };
        let c_entry = match c {
            EwBinding::Buf(buf) => entry_buf(2, buf),
            EwBinding::Consts => entry_consts(2, self.consts, self.slot_stride)?,
        };
        let bg = self.ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ew-bg"),
            layout: self.ctx.elementwise_bgl(),
            entries: &[
                entry_buf(0, a),
                b_entry,
                c_entry,
                entry_buf(3, out),
                entry_uniform(4, &params),
            ],
        });
        Ok(EwSite {
            bg,
            workgroups: (count as u32).div_ceil(64),
        })
    }

    fn matmul(
        &self,
        x: &DeviceBuffer,
        w: &GpuWeight,
        out: &DeviceBuffer,
    ) -> Result<MatmulSite, CoreError> {
        let params = self.ctx.create_uniform_buffer("mm-params", 16).map_err(gpu_err)?;
        let params_data: [u32; 4] = [
            1,
            w.in_features as u32,
            w.out_features as u32,
            w.dtype_param(),
        ];
        self.ctx
            .queue()
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        // the out binding covers exactly `out_features` floats starting at a
        // dynamic offset (0 for workspace buffers, the KV-cache tail offset
        // for GQA k/v projections)
        let out_size = std::num::NonZeroU64::new((w.out_features * 4) as u64)
            .ok_or_else(|| CoreError::Shape("zero matmul out size".into()))?;
        let bg = self.ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mm-bg"),
            layout: self.ctx.matmul_bgl(),
            entries: &[
                entry_buf(0, x),
                entry_weight(1, w),
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: out.buffer(),
                        offset: 0,
                        size: Some(out_size),
                    }),
                },
                entry_uniform(3, &params),
            ],
        });
        Ok(MatmulSite {
            bg,
            workgroups: w.decode_workgroups(),
            is_int4: w.is_int4(),
        })
    }

    /// Out-of-place RMSNorm: `out = rms_norm(input) * gain`; the gain vector
    /// is a consts slot selected by dynamic offset at record time.
    fn norm_oop(
        &self,
        input: &DeviceBuffer,
        out: &DeviceBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<NormSite, CoreError> {
        let params = self.ctx.create_uniform_buffer("norm-params", 16).map_err(gpu_err)?;
        let params_data: [u32; 4] = [rows as u32, cols as u32, eps.to_bits(), 0];
        self.ctx
            .queue()
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("norm-bg"),
            layout: self.ctx.norm_bgl(),
            entries: &[
                entry_buf(0, input),
                entry_buf(1, out),
                entry_consts(2, self.consts, self.slot_stride)?,
                entry_uniform(3, &params),
            ],
        });
        Ok(NormSite {
            bg,
            workgroups: rows as u32,
        })
    }

    fn grouped_norm(
        &self,
        x: &DeviceBuffer,
        rows: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) -> Result<NormSite, CoreError> {
        let params = self
            .ctx
            .create_uniform_buffer("gn-params", 16)
            .map_err(gpu_err)?;
        let params_data: [u32; 4] = [
            rows as u32,
            groups as u32,
            group_size as u32,
            eps.to_bits(),
        ];
        self.ctx
            .queue()
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gn-bg"),
            layout: self.ctx.grouped_norm_bgl(),
            entries: &[
                entry_buf(0, x),
                entry_consts(1, self.consts, self.slot_stride)?,
                entry_uniform(2, &params),
            ],
        });
        Ok(NormSite {
            bg,
            workgroups: (rows * groups) as u32,
        })
    }

    fn l2(&self, x: &DeviceBuffer, rows: usize, dim: usize, eps: f32) -> Result<L2Site, CoreError> {
        let params = self.ctx.create_uniform_buffer("l2-params", 16).map_err(gpu_err)?;
        let params_data: [u32; 4] = [rows as u32, dim as u32, eps.to_bits(), 0];
        self.ctx
            .queue()
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l2-bg"),
            layout: self.ctx.l2norm_bgl(),
            entries: &[entry_buf(0, x), entry_uniform(1, &params)],
        });
        Ok(L2Site {
            bg,
            workgroups: rows as u32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        input: &DeviceBuffer,
        weight: &DeviceBuffer,
        state: &DeviceBuffer,
        out: &DeviceBuffer,
        channels: usize,
        width: usize,
        channel_offset: usize,
    ) -> Result<ConvSite, CoreError> {
        let params = self
            .ctx
            .create_uniform_buffer("conv-params", 16)
            .map_err(gpu_err)?;
        let params_data: [u32; 4] = [
            channels as u32,
            width as u32,
            channel_offset as u32,
            0,
        ];
        self.ctx
            .queue()
            .write_buffer(&params, 0, bytemuck::cast_slice(&params_data));
        let bg = self.ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("conv-bg"),
            layout: self.ctx.conv_decode_bgl(),
            entries: &[
                entry_buf(0, input),
                entry_buf(1, weight),
                entry_buf(2, state),
                entry_buf(3, out),
                entry_uniform(4, &params),
            ],
        });
        Ok(ConvSite {
            bg,
            workgroups: (channels as u32).div_ceil(64),
        })
    }
}

// ---------------------------------------------------------------------------
// the GPU program
// ---------------------------------------------------------------------------

/// All state needed to record and run a full token decode on the device.
pub struct GpuProgram {
    ctx: &'static GpuContext,
    model: Arc<Dory2Model>,
    geom: Geom,
    ws: WsBuffers,
    /// GQA KV cache slabs, indexed by arena kv_index: `[max_seq, kv_width]`
    kv_k: Vec<DeviceBuffer>,
    kv_v: Vec<DeviceBuffer>,
    /// GDP recurrent states, indexed by arena gdp_index: `[groups, dk, dv]`
    gdp_state: Vec<DeviceBuffer>,
    /// GDP conv histories, indexed by arena gdp_index: `[channels, width-1]`
    gdp_conv: Vec<DeviceBuffer>,
    /// per-GDP-layer depthwise conv weights `[channels, width]` (by gdp_index)
    /// (owned here; the conv bind groups also keep the buffers alive)
    #[allow(dead_code)]
    conv_weight: Vec<DeviceBuffer>,
    #[allow(dead_code)]
    consts: DeviceBuffer,
    layout: ConstsLayout,
    ew: EwSites,
    norm_seam: NormSite,
    norm_hidden: NormSite,
    grouped_norm: NormSite,
    l2_k: L2Site,
    l2_q: L2Site,
    su_matmul: MatmulSite,
    extract_bg: wgpu::BindGroup,
    extract_workgroups: u32,
    attn_params: wgpu::Buffer,
    layers: Vec<LayerProg>,
    hidden_readback: DeviceBuffer,
    /// `lm_head` recorded inside the program encoder when its weight fits
    /// [`GPU_MAX_WEIGHT_BYTES`]; `None` keeps the CPU `logits_last` fallback.
    lm_head_site: Option<MatmulSite>,
    /// device logits buffer written by `lm_head_site` (when present)
    logits_dev: Option<DeviceBuffer>,
    /// readback target for `logits_dev` (when present)
    logits_readback: Option<DeviceBuffer>,
    staging_in: Vec<f32>,
    hidden_cpu: Vec<f32>,
    logits: Vec<f32>,
    /// committed sequence length (positions)
    len: usize,
    max_seq: usize,
    /// per-section timing instrumentation (env var DORY_PROGRAM_TIMING)
    timing: Option<TimingState>,
}

/// Timestamp-query state for per-section GPU timing (diagnostics only).
struct TimingState {
    query_set: wgpu::QuerySet,
    ts_resolve: wgpu::Buffer,
    ts_buf: DeviceBuffer,
    ts_cpu: Vec<u64>,
}

/// Which residual stream a layer reads/writes (mirrors `forward::Stream`).
#[derive(Clone, Copy)]
enum StreamId {
    X,
    State,
}

impl GpuProgram {
    /// Build the program: precompute all input-independent constants on the
    /// CPU (for every `k = 1..=max_loops`), upload weights and constants, and
    /// pre-create every buffer and bind group. No GPU adapter -> error.
    pub fn new(model: Arc<Dory2Model>, max_seq: usize) -> Result<Self, CoreError> {
        let ctx = context()
            .ok_or_else(|| CoreError::Cache("GPU program requires a GPU adapter".into()))?;
        let geom = Geom::from_model(&model);
        Self::check_geometry(&geom)?;
        let g = &geom;

        let mk = |label: &str, len: usize| ctx.create_buffer_f32(label, len).map_err(gpu_err);

        // ---- workspace buffers ----
        let ws = WsBuffers {
            x: mk("x", g.d)?,
            y: mk("y", g.d)?,
            mix: mk("mix", g.d)?,
            initial: mk("initial", g.d)?,
            state: mk("state", g.d)?,
            loop_input: mk("loop_input", g.d)?,
            updated: mk("updated", g.d)?,
            hidden: mk("hidden", g.d)?,
            t: mk("t", g.d)?,
            su_beta: mk("su_beta", g.d)?,
            up: mk("up", g.d)?,
            down: mk("down", g.rank.max(1))?,
            up_mlp: mk("up_mlp", g.intermediate)?,
            q: mk("q", g.q_width)?,
            attn: mk("attn", g.q_width)?,
            scores: mk("scores", g.heads * max_seq)?,
            v_in: mk("v_in", g.r * g.v_dim)?,
            v_out: mk("v_out", g.r * g.v_dim)?,
            k_in: mk("k_in", g.r * g.k_dim)?,
            k_out: mk("k_out", g.r * g.k_dim)?,
            q_in: mk("q_in", g.k_dim)?,
            q_out: mk("q_out", g.k_dim)?,
            beta: mk("beta", g.r * g.hv)?,
            a: mk("a", g.hv)?,
            decay_first: mk("decay_first", g.hv)?,
            z: mk("z", g.v_dim)?,
            gdp_out: mk("gdp_out", g.groups * g.r * g.dv)?,
            out_token: mk("out_token", g.v_dim)?,
            dummy: mk("dummy", 64)?,
        };

        // ---- persistent state buffers (indexed by arena indices) ----
        let state_elems = g.groups * g.dk * g.dv;
        let conv_elems = g.channels * g.hist;
        let mut kv_k = Vec::with_capacity(g.num_gqa);
        let mut kv_v = Vec::with_capacity(g.num_gqa);
        for _ in 0..g.num_gqa {
            kv_k.push(mk("kv_k", max_seq * g.kv_width)?);
            kv_v.push(mk("kv_v", max_seq * g.kv_width)?);
        }
        let mut gdp_state = Vec::with_capacity(g.num_gdp);
        let mut gdp_conv = Vec::with_capacity(g.num_gdp);
        for _ in 0..g.num_gdp {
            gdp_state.push(mk("gdp_state", state_elems)?);
            gdp_conv.push(mk("gdp_conv", conv_elems)?);
        }
        // per-GDP-layer conv weights, indexed by gdp_index
        let mut conv_weight: Vec<Option<DeviceBuffer>> = (0..g.num_gdp).map(|_| None).collect();
        for layer in &model.layers {
            if let (Mixer::Gdp(gdp), Some(gi)) = (&layer.mixer, layer.gdp_index) {
                let buf = mk("conv_w", g.channels * g.width)?;
                ctx.write_f32(&buf, &gdp.conv1d_weight).map_err(gpu_err)?;
                conv_weight[gi] = Some(buf);
            }
        }
        let conv_weight: Vec<DeviceBuffer> = conv_weight
            .into_iter()
            .map(|w| w.ok_or_else(|| CoreError::Shape("missing GDP conv weight".into())))
            .collect::<Result<_, _>>()?;

        // ---- constant buffer layout + CPU precompute ----
        let align = ctx.min_storage_buffer_offset_alignment() as usize;
        let slot_len = g.d.max(g.v_dim).max(g.rank).max(g.hv);
        let slot_stride = (slot_len * 4).div_ceil(align) * align;
        let mut layout = ConstsLayout {
            slot_stride,
            softplus_base: 0,
            su_bias: 0,
            norm_f: 0,
            entry_norm: 0,
            layer_norm: Vec::new(),
            gdp_dt_bias: Vec::new(),
            gdp_neg_alog: Vec::new(),
            gdp_norm: Vec::new(),
            seam_base: vec![Vec::new(); g.max_k],
            cond_base: vec![Vec::new(); g.max_k],
            total_slots: 0,
        };
        let mut slot = 0usize;
        layout.softplus_base = slot;
        slot += 1;
        layout.su_bias = slot;
        slot += 1;
        layout.norm_f = slot;
        slot += 1;
        layout.entry_norm = slot;
        slot += 1;
        for _ in 0..g.num_layers {
            layout.layer_norm.push(slot);
            slot += 1;
        }
        for _ in 0..g.num_gdp {
            layout.gdp_dt_bias.push(slot);
            slot += 1;
            layout.gdp_neg_alog.push(slot);
            slot += 1;
            layout.gdp_norm.push(slot);
            slot += 1;
        }
        for k in 1..=g.max_k {
            for _ in 0..k {
                layout.seam_base[k - 1].push(slot);
                slot += 4;
            }
        }
        let n_cond = g.num_layers - g.n_prelude;
        for k in 1..=g.max_k {
            for _ in 0..k {
                layout.cond_base[k - 1].push(slot);
                slot += n_cond * 4;
            }
        }
        layout.total_slots = slot;

        let slot_stride_f32 = slot_stride / 4;
        let mut consts_data = vec![0.0f32; layout.total_slots * slot_stride_f32];
        Self::precompute_consts(&model, &layout, &mut consts_data)?;
        let consts = mk("consts", consts_data.len())?;
        ctx.write_f32(&consts, &consts_data).map_err(gpu_err)?;

        // ---- shared params buffers ----
        let gdp_params = ctx.create_uniform_buffer("gdp-params", 32).map_err(gpu_err)?;
        let gdp_params_data: [u32; 8] = [
            g.groups as u32,
            g.hk as u32,
            g.ng as u32,
            g.r as u32,
            g.dk as u32,
            g.dv as u32,
            GDP_FLAGS_COMPACT,
            0,
        ];
        ctx.queue()
            .write_buffer(&gdp_params, 0, bytemuck::cast_slice(&gdp_params_data));

        let attn_params = ctx
            .create_uniform_buffer("attn-params", 32)
            .map_err(gpu_err)?;

        let extract_params = ctx
            .create_uniform_buffer("extract-params", 16)
            .map_err(gpu_err)?;
        let extract_data: [u32; 4] = [g.groups as u32, g.r as u32, g.dv as u32, 0];
        ctx.queue()
            .write_buffer(&extract_params, 0, bytemuck::cast_slice(&extract_data));

        let factory = SiteFactory {
            ctx,
            geom: g,
            consts: &consts,
            slot_stride: slot_stride as u64,
            attn_params: &attn_params,
        };

        // ---- shared elementwise sites ----
        use EwBinding::{Buf as B, Consts as K};
        let ew = EwSites {
            gamma_beta: factory.ew(&ws.y, K, K, &ws.y, g.d, EW_GAMMA_BETA, 0, 0.0)?,
            mul_ag: factory.ew(&ws.down, K, B(&ws.dummy), &ws.down, g.rank, EW_MUL, 0, 0.0)?,
            add_up: factory.ew(&ws.y, B(&ws.up), B(&ws.dummy), &ws.y, g.d, EW_ADD, 0, 0.0)?,
            mul_gate: factory.ew(&ws.mix, K, B(&ws.dummy), &ws.mix, g.d, EW_MUL, 0, 0.0)?,
            residual_x: factory.ew(&ws.x, B(&ws.mix), B(&ws.dummy), &ws.x, g.d, EW_ADD, 0, 0.0)?,
            residual_state: factory.ew(&ws.state, B(&ws.mix), B(&ws.dummy), &ws.state, g.d, EW_ADD, 0, 0.0)?,
            seam_gamma_beta: factory.ew(&ws.y, K, K, &ws.x, g.d, EW_GAMMA_BETA, 0, 0.0)?,
            seam_add_mul: factory.ew(&ws.x, B(&ws.initial), K, &ws.x, g.d, EW_ADD_MUL, 0, 0.0)?,
            loop_add: factory.ew(&ws.state, B(&ws.initial), B(&ws.dummy), &ws.loop_input, g.d, EW_ADD, 0, 0.0)?,
            su_beta: factory.ew(&ws.t, K, K, &ws.su_beta, g.d, EW_AFFINE_ACT, ACT_SIGMOID, 0.0)?,
            updated_mix: factory.ew(&ws.state, B(&ws.su_beta), B(&ws.x), &ws.updated, g.d, EW_STATE_MIX, 0, 0.0)?,
            state_mix: factory.ew(&ws.state, K, B(&ws.updated), &ws.state, g.d, EW_STATE_MIX, 0, 0.0)?,
            relu2_up_mlp: factory.ew(&ws.up_mlp, B(&ws.dummy), B(&ws.dummy), &ws.up_mlp, g.intermediate, EW_RELU2, 0, 0.0)?,
            silu_v: factory.ew(&ws.v_out, B(&ws.dummy), B(&ws.dummy), &ws.v_out, g.r * g.v_dim, EW_SILU, 0, 0.0)?,
            silu_k: factory.ew(&ws.k_out, B(&ws.dummy), B(&ws.dummy), &ws.k_out, g.r * g.k_dim, EW_SILU, 0, 0.0)?,
            silu_q: factory.ew(&ws.q_out, B(&ws.dummy), B(&ws.dummy), &ws.q_out, g.k_dim, EW_SILU, 0, 0.0)?,
            scale_q: factory.ew(&ws.q_out, B(&ws.dummy), B(&ws.dummy), &ws.q_out, g.k_dim, EW_SCALE, 0, 1.0 / (g.dk as f32).sqrt())?,
            sigmoid_beta: factory.ew(&ws.beta, B(&ws.dummy), B(&ws.dummy), &ws.beta, g.r * g.hv, EW_SIGMOID, 0, 0.0)?,
            silu_z: factory.ew(&ws.z, B(&ws.dummy), B(&ws.dummy), &ws.z, g.v_dim, EW_SILU, 0, 0.0)?,
            mul_z: factory.ew(&ws.out_token, B(&ws.z), B(&ws.dummy), &ws.out_token, g.v_dim, EW_MUL, 0, 0.0)?,
            decay_first: factory.ew(&ws.a, K, K, &ws.decay_first, g.hv, EW_AFFINE_ACT, ACT_SOFTPLUS, 0.0)?,
            copy_initial: factory.ew(&ws.x, B(&ws.dummy), B(&ws.dummy), &ws.initial, g.d, EW_COPY, 0, 0.0)?,
            copy_state: factory.ew(&ws.x, B(&ws.dummy), B(&ws.dummy), &ws.state, g.d, EW_COPY, 0, 0.0)?,
            copy_x: factory.ew(&ws.loop_input, B(&ws.dummy), B(&ws.dummy), &ws.x, g.d, EW_COPY, 0, 0.0)?,
        };

        // ---- norm / l2 / grouped-norm sites (out-of-place) ----
        let norm_seam = factory.norm_oop(&ws.loop_input, &ws.y, 1, g.d, g.eps)?;
        let norm_hidden = factory.norm_oop(&ws.state, &ws.hidden, 1, g.d, g.eps)?;
        let grouped_norm = factory.grouped_norm(&ws.out_token, 1, g.hk, g.ng * g.dv, g.eps)?;
        let l2_k = factory.l2(&ws.k_out, g.r * g.hk, g.dk, 1e-6)?;
        let l2_q = factory.l2(&ws.q_out, g.hk, g.dk, 1e-6)?;

        let extract_bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("extract-bg"),
            layout: ctx.gdp_extract_bgl(),
            entries: &[
                entry_buf(0, &ws.gdp_out),
                entry_buf(1, &ws.out_token),
                entry_uniform(2, &extract_params),
            ],
        });
        let extract_workgroups = ((g.groups * g.dv) as u32).div_ceil(64);

        // ---- per-layer programs ----
        let mut layers = Vec::with_capacity(g.num_layers);
        for (li, layer) in model.layers.iter().enumerate() {
            layers.push(Self::build_layer(
                &factory, &model, &ws, &kv_k, &kv_v, &gdp_state, &gdp_conv, &conv_weight,
                &gdp_params, &layout, li, layer,
            )?);
        }

        // ---- state_update projection ----
        let su_w = program_weight(&model.state_update.proj.weight)
            .ok_or_else(|| CoreError::Cache("state_update proj weight too large for GPU".into()))?
            ?;
        let su_matmul = factory.matmul(&ws.loop_input, &su_w, &ws.t)?;

        let hidden_readback = ctx
            .create_readback_buffer("hidden-readback", g.d)
            .map_err(gpu_err)?;
        let d = g.d;
        let vocab = model.config.vocab_size;

        // ---- lm_head on the GPU when it fits the weight cap ----
        // INT4 lm_head (~214 MB) is recorded in the program encoder and its
        // logits are read back per token; BF16 lm_head (805 MB) exceeds the
        // cap and keeps the CPU fallback in `logits_last`.
        // TEMP A/B toggle: DORY_CPU_LM_HEAD=1 forces the CPU path.
        let force_cpu_lm_head = std::env::var_os("DORY_CPU_LM_HEAD").is_some();
        let (lm_head_site, logits_dev, logits_readback) =
            if !force_cpu_lm_head && model.lm_head.storage_bytes() <= GPU_MAX_WEIGHT_BYTES {
                match program_weight(&model.lm_head) {
                    Some(Ok(lw)) => {
                        let dev = ctx
                            .create_buffer_f32("logits-dev", vocab)
                            .map_err(gpu_err)?;
                        let rb = ctx
                            .create_readback_buffer("logits-readback", vocab)
                            .map_err(gpu_err)?;
                        let site = factory.matmul(&ws.hidden, &lw, &dev)?;
                        (Some(site), Some(dev), Some(rb))
                    }
                    _ => (None, None, None),
                }
            } else {
                (None, None, None)
            };

        // optional per-section timing instrumentation (diagnostics only,
        // enabled via the DORY_PROGRAM_TIMING env var)
        let timing = if std::env::var_os("DORY_PROGRAM_TIMING").is_some() {
            if ctx.supports_timestamp_query() {
                // sections per decode: prelude + k loop steps + coda + hidden
                // (+ lm_head when on GPU) = k + 3 or k + 4 passes, 2 timestamps
                // each; k <= loop_conditioning_max_loops
                let max_k = model.config.loop_conditioning_max_loops;
                let count = 2 * (max_k as u32 + 4);
                let query_set = ctx
                    .create_query_set(count)
                    .map_err(gpu_err)?;
                let ts_resolve = ctx
                    .create_query_resolve_buffer("timestamp-resolve", (count as usize) * 8)
                    .map_err(gpu_err)?;
                let ts_buf = ctx
                    .create_readback_buffer_bytes("timestamp-readback", (count as usize) * 8)
                    .map_err(gpu_err)?;
                Some(TimingState {
                    query_set,
                    ts_resolve,
                    ts_buf,
                    ts_cpu: vec![0; count as usize],
                })
            } else {
                eprintln!("[gpu-program] DORY_PROGRAM_TIMING set but adapter lacks TIMESTAMP_QUERY");
                None
            }
        } else {
            None
        };

        let mut program = Self {
            ctx,
            model,
            geom,
            ws,
            kv_k,
            kv_v,
            gdp_state,
            gdp_conv,
            conv_weight,
            consts,
            layout,
            ew,
            norm_seam,
            norm_hidden,
            grouped_norm,
            l2_k,
            l2_q,
            su_matmul,
            extract_bg,
            extract_workgroups,
            attn_params,
            layers,
            hidden_readback,
            lm_head_site,
            logits_dev,
            logits_readback,
            staging_in: vec![0.0; d],
            hidden_cpu: vec![0.0; d],
            logits: vec![0.0; vocab],
            len: 0,
            max_seq,
            timing,
        };
        // Warm the CPU lm_head path at init when it is the active path: the
        // first `logits_last` call otherwise pays a large one-time cost
        // (weight page-in / lazy initialization) that would land inside the
        // first timed decode. With a GPU lm_head the first `decode_next`
        // warms that path instead.
        if program.lm_head_site.is_none() {
            program
                .model
                .lm_head
                .linear(&program.hidden_cpu, 1, None, &mut program.logits, &mut [])
                .map_err(|e| CoreError::Cache(e.to_string()))?;
        }
        Ok(program)
    }

    fn check_geometry(g: &Geom) -> Result<(), CoreError> {
        if g.hd > 128 {
            return Err(CoreError::Config(format!(
                "GPU program requires head_dim <= 128, got {}",
                g.hd
            )));
        }
        if g.dk * g.dv > 2048 || g.dv > 32 {
            return Err(CoreError::Config("GDP geometry exceeds shader limits".into()));
        }
        if g.width < 2 {
            return Err(CoreError::Config("conv width must be >= 2".into()));
        }
        Ok(())
    }

    /// CPU precompute of every input-independent constant. Fills `data`
    /// (zero-initialized, `total_slots * slot_len` f32) at the slots described
    /// by `layout`.
    fn precompute_consts(
        model: &Dory2Model,
        layout: &ConstsLayout,
        data: &mut [f32],
    ) -> Result<(), CoreError> {
        let cfg = &model.config;
        let c = cfg.loop_conditioning_hidden_size;
        // vectors are packed at the slot stride (bytes / 4) so that the
        // dynamic byte offsets (slot * slot_stride) select the right slot
        let slot_stride_f32 = layout.slot_stride / 4;
        let mut ws = Workspace::new(model, 1)?;

        fn put(data: &mut [f32], slot_stride_f32: usize, slot: usize, src: &[f32]) {
            let base = slot * slot_stride_f32;
            data[base..base + src.len()].copy_from_slice(src);
        }

        // model-level vectors
        let sp_base: Vec<f32> = model
            .state_update
            .base_alpha_raw
            .iter()
            .map(|&v| softplus(v))
            .collect();
        put(data, slot_stride_f32, layout.softplus_base, &sp_base);
        put(data, slot_stride_f32, layout.su_bias, &model.state_update.proj.bias);
        put(data, slot_stride_f32, layout.norm_f, &model.norm_f);
        put(data, slot_stride_f32, layout.entry_norm, &model.loop_seam.entry_norm);

        // per-layer norm gains
        for (i, layer) in model.layers.iter().enumerate() {
            put(data, slot_stride_f32, layout.layer_norm[i], &layer.norm_weight);
        }

        // per-GDP-layer vectors (indexed by gdp_index)
        for layer in &model.layers {
            if let (Mixer::Gdp(gdp), Some(gi)) = (&layer.mixer, layer.gdp_index) {
                put(data, slot_stride_f32, layout.gdp_dt_bias[gi], &gdp.dt_bias);
                let neg_alog: Vec<f32> = gdp.a_log.iter().map(|&v| -v.exp()).collect();
                put(data, slot_stride_f32, layout.gdp_neg_alog[gi], &neg_alog);
                put(data, slot_stride_f32, layout.gdp_norm[gi], &gdp.norm_weight);
            }
        }

        // per-(k, step) conditioning: conds -> seam vectors + per-layer heads
        let max_k = cfg.loop_conditioning_max_loops;
        let mut conds = vec![0.0f32; max_k * c];
        let conditioned: Vec<usize> = (cfg.n_input_layers..cfg.num_hidden_layers).collect();
        for k in 1..=max_k {
            loop_conditioner_forward(model, &mut ws, &mut conds[..k * c], k)?;
            for step in 0..k {
                let cond = &conds[step * c..(step + 1) * c];
                // seam vectors
                let seam = &model.loop_seam;
                seam.entry_gamma
                    .forward(cond, 1, &mut ws.gamma, &mut ws.scratch_t)?;
                seam.entry_beta
                    .forward(cond, 1, &mut ws.beta_c, &mut ws.scratch_t)?;
                if let Some(im) = &seam.input_mix {
                    im.forward(cond, 1, &mut ws.seam_mix, &mut ws.scratch_t)?;
                }
                seam.exit_gate
                    .forward(cond, 1, &mut ws.gate_c, &mut ws.scratch_t)?;
                if step == 0 {
                    for gv in ws.gate_c.iter_mut() {
                        *gv += 1.0;
                    }
                }
                let sbase = layout.seam_base[k - 1][step];
                put(data, slot_stride_f32, sbase, &ws.gamma);
                put(data, slot_stride_f32, sbase + 1, &ws.beta_c);
                put(data, slot_stride_f32, sbase + 2, &ws.seam_mix);
                put(data, slot_stride_f32, sbase + 3, &ws.gate_c);

                // per-conditioned-layer heads
                let cbase = layout.cond_base[k - 1][step];
                for (cond_idx, &li) in conditioned.iter().enumerate() {
                    let lc = model.layers[li]
                        .loop_conditioning
                        .as_ref()
                        .ok_or_else(|| CoreError::Shape("missing loop conditioning".into()))?;
                    lc.gamma_head
                        .forward(cond, 1, &mut ws.gamma, &mut ws.scratch_t)?;
                    lc.beta_head
                        .forward(cond, 1, &mut ws.beta_c, &mut ws.scratch_t)?;
                    lc.gate_head
                        .forward(cond, 1, &mut ws.gate_c, &mut ws.scratch_t)?;
                    for gv in ws.gate_c.iter_mut() {
                        *gv += 1.0;
                    }
                    if let Some(ag) = &lc.adapter_gate {
                        ag.forward(cond, 1, &mut ws.ag, &mut ws.scratch_t)?;
                    } else {
                        ws.ag.fill(0.0);
                    }
                    let base = cbase + cond_idx * 4;
                    put(data, slot_stride_f32, base, &ws.gamma);
                    put(data, slot_stride_f32, base + 1, &ws.beta_c);
                    put(data, slot_stride_f32, base + 2, &ws.gate_c);
                    put(data, slot_stride_f32, base + 3, &ws.ag);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_layer(
        factory: &SiteFactory,
        model: &Dory2Model,
        ws: &WsBuffers,
        kv_k: &[DeviceBuffer],
        kv_v: &[DeviceBuffer],
        gdp_state: &[DeviceBuffer],
        gdp_conv: &[DeviceBuffer],
        conv_weight: &[DeviceBuffer],
        gdp_params: &wgpu::Buffer,
        layout: &ConstsLayout,
        li: usize,
        layer: &crate::model::DecoderLayer,
    ) -> Result<LayerProg, CoreError> {
        let g = factory.geom;
        let w = |weight: &Weight| -> Result<Arc<GpuWeight>, CoreError> {
            program_weight(weight)
                .ok_or_else(|| CoreError::Cache("weight too large for GPU program".into()))?
        };
        let norm_slot = layout.layer_norm[li];
        let mixer = match &layer.mixer {
            Mixer::Mlp(m) => MixerProg::Mlp {
                up: factory.matmul(&ws.y, &*w(&m.up_proj)?, &ws.up_mlp)?,
                down: factory.matmul(&ws.up_mlp, &*w(&m.down_proj)?, &ws.mix)?,
            },
            Mixer::Gqa(m) => {
                let kv_index = layer
                    .kv_index
                    .ok_or_else(|| CoreError::Shape("GQA layer missing kv_index".into()))?;
                let scores_bg = factory
                    .ctx
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("attn-scores-bg"),
                        layout: factory.ctx.attn_scores_bgl(),
                        entries: &[
                            entry_buf(0, &ws.q),
                            entry_buf(1, &kv_k[kv_index]),
                            entry_buf(2, &ws.scores),
                            entry_uniform(3, factory.attn_params),
                        ],
                    });
                let weighted_bg = factory
                    .ctx
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("attn-weighted-bg"),
                        layout: factory.ctx.attn_weighted_bgl(),
                        entries: &[
                            entry_buf(0, &ws.scores),
                            entry_buf(1, &kv_v[kv_index]),
                            entry_buf(2, &ws.attn),
                            entry_uniform(3, factory.attn_params),
                        ],
                    });
                MixerProg::Gqa {
                    q_proj: factory.matmul(&ws.y, &*w(&m.q_proj)?, &ws.q)?,
                    // k/v projections write directly into the KV-cache tail
                    // (dynamic out offset = committed length at record time)
                    k_proj: factory.matmul(&ws.y, &*w(&m.k_proj)?, &kv_k[kv_index])?,
                    v_proj: factory.matmul(&ws.y, &*w(&m.v_proj)?, &kv_v[kv_index])?,
                    o_proj: factory.matmul(&ws.attn, &*w(&m.o_proj)?, &ws.mix)?,
                    scores_bg,
                    weighted_bg,
                }
            }
            Mixer::Gdp(m) => {
                let gi = layer
                    .gdp_index
                    .ok_or_else(|| CoreError::Shape("GDP layer missing gdp_index".into()))?;
                let decode_bg = factory
                    .ctx
                    .device()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gdp-decode-bg"),
                        layout: factory.ctx.gdp_decode_bgl(),
                        entries: &[
                            entry_buf(0, &ws.q_out),
                            entry_buf(1, &ws.k_out),
                            entry_buf(2, &ws.v_out),
                            entry_buf(3, &ws.beta),
                            entry_buf(4, &ws.decay_first),
                            entry_buf(5, &gdp_state[gi]),
                            entry_buf(6, &ws.gdp_out),
                            entry_uniform(7, gdp_params),
                        ],
                    });
                MixerProg::Gdp(Box::new(GdpProg {
                    v_proj: factory.matmul(&ws.y, &*w(&m.v_proj)?, &ws.v_in)?,
                    k_proj: factory.matmul(&ws.y, &*w(&m.k_proj)?, &ws.k_in)?,
                    q_proj: factory.matmul(&ws.y, &*w(&m.q_proj)?, &ws.q_in)?,
                    conv_v: factory.conv(
                        &ws.v_in,
                        &conv_weight[gi],
                        &gdp_conv[gi],
                        &ws.v_out,
                        g.r * g.v_dim,
                        g.width,
                        0,
                    )?,
                    conv_k: factory.conv(
                        &ws.k_in,
                        &conv_weight[gi],
                        &gdp_conv[gi],
                        &ws.k_out,
                        g.r * g.k_dim,
                        g.width,
                        g.r * g.v_dim,
                    )?,
                    conv_q: factory.conv(
                        &ws.q_in,
                        &conv_weight[gi],
                        &gdp_conv[gi],
                        &ws.q_out,
                        g.k_dim,
                        g.width,
                        g.r * (g.v_dim + g.k_dim),
                    )?,
                    b_proj: factory.matmul(&ws.y, &*w(&m.b_proj)?, &ws.beta)?,
                    a_proj: factory.matmul(&ws.y, &*w(&m.a_proj)?, &ws.a)?,
                    z_proj: factory.matmul(&ws.y, &*w(&m.z_proj)?, &ws.z)?,
                    out_proj: factory.matmul(&ws.out_token, &*w(&m.out_proj)?, &ws.mix)?,
                    decode_bg,
                    norm_slot: layout.gdp_norm[gi],
                    dt_bias_slot: layout.gdp_dt_bias[gi],
                    neg_alog_slot: layout.gdp_neg_alog[gi],
                }))
            }
        };

        // adapter projections for conditioned layers with rank > 0
        let cond = if li >= g.n_prelude && g.rank > 0 {
            let lc = layer
                .loop_conditioning
                .as_ref()
                .ok_or_else(|| CoreError::Shape("missing loop conditioning".into()))?;
            let down_w = lc
                .down_proj
                .as_ref()
                .ok_or_else(|| CoreError::Shape("missing adapter down_proj".into()))?;
            let up_w = lc
                .up_proj
                .as_ref()
                .ok_or_else(|| CoreError::Shape("missing adapter up_proj".into()))?;
            Some(CondMatmuls {
                down: factory.matmul(&ws.y, &*w(down_w)?, &ws.down)?,
                up: factory.matmul(&ws.down, &*w(up_w)?, &ws.up)?,
            })
        } else {
            None
        };

        let _ = model;
        // the layer's stream role is fixed: prelude/recurrent read `x`,
        // coda reads `state`
        let norm = if li >= g.n_prelude + g.n_recurrent {
            factory.norm_oop(&ws.state, &ws.y, 1, g.d, g.eps)?
        } else {
            factory.norm_oop(&ws.x, &ws.y, 1, g.d, g.eps)?
        };
        Ok(LayerProg {
            norm,
            norm_slot,
            mixer,
            cond,
        })
    }

    // -- consts slot offsets -------------------------------------------------

    fn slot_off(&self, slot: usize) -> u32 {
        (slot * self.layout.slot_stride) as u32
    }

    /// byte offset of seam vector `which` (0=entry_gamma 1=entry_beta
    /// 2=input_mix 3=exit_gate) for loop `k`, step `step`
    fn seam_off(&self, k: usize, step: usize, which: usize) -> u32 {
        self.slot_off(self.layout.seam_base[k - 1][step] + which)
    }

    /// byte offset of conditioned-layer vector `which` (0=gamma 1=beta
    /// 2=gate 3=adapter_gate) for loop `k`, step `step`, conditioned-layer
    /// index `cond_idx = layer_idx - n_prelude`
    fn cond_off(&self, k: usize, step: usize, cond_idx: usize, which: usize) -> u32 {
        self.slot_off(self.layout.cond_base[k - 1][step] + cond_idx * 4 + which)
    }

    // -- recording helpers (all dispatches go into ONE compute pass) --------

    fn ew(&self, pass: &mut wgpu::ComputePass<'_>, site: &EwSite, b_off: u32, c_off: u32) {
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.elementwise_pipeline(),
            &site.bg,
            &[b_off, c_off],
            site.workgroups,
        );
    }

    fn mm(&self, pass: &mut wgpu::ComputePass<'_>, site: &MatmulSite, out_off: u32) {
        let pipeline = if site.is_int4 {
            self.ctx.matmul_int4_pipeline()
        } else {
            self.ctx.matmul_pipeline()
        };
        self.ctx.record_dispatch_in_pass(
            pass,
            pipeline,
            &site.bg,
            &[out_off],
            site.workgroups,
        );
    }

    fn norm(&self, pass: &mut wgpu::ComputePass<'_>, site: &NormSite, w_off: u32) {
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.norm_pipeline(),
            &site.bg,
            &[w_off],
            site.workgroups,
        );
    }

    fn grouped_norm(&self, pass: &mut wgpu::ComputePass<'_>, w_off: u32) {
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.grouped_norm_pipeline(),
            &self.grouped_norm.bg,
            &[w_off],
            self.grouped_norm.workgroups,
        );
    }

    fn l2(&self, pass: &mut wgpu::ComputePass<'_>, site: &L2Site) {
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.l2norm_pipeline(),
            &site.bg,
            &[],
            site.workgroups,
        );
    }

    fn conv(&self, pass: &mut wgpu::ComputePass<'_>, site: &ConvSite) {
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.conv_decode_pipeline(),
            &site.bg,
            &[],
            site.workgroups,
        );
    }

    // -- forward recording (mirrors runner.rs decode semantics) --------------
    // The whole token forward is recorded into ONE compute pass; dependent
    // dispatches within a pass are ordered by wgpu.

    fn record_forward(&self, enc: &mut wgpu::CommandEncoder, k: usize) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dory-forward"),
            timestamp_writes: None,
        });
        let start = self.len;
        self.record_prelude(&mut pass, start);
        for step in 0..k {
            self.record_loop_step(&mut pass, k, step, start);
        }
        self.record_coda(&mut pass, k, start);
        self.record_hidden_norm(&mut pass);
        // lm_head on the GPU: hidden -> logits device buffer (read back with
        // the hidden state in the same submit)
        if let Some(site) = &self.lm_head_site {
            self.mm(&mut pass, site, 0);
        }
    }

    /// prelude layers (cond = None, stream X) + initial/state copies
    fn record_prelude(&self, pass: &mut wgpu::ComputePass<'_>, start: usize) {
        let g = &self.geom;
        for i in 0..g.n_prelude {
            self.record_layer(pass, i, None, StreamId::X, start);
        }
        // initial = x; state = x
        self.ew(pass, &self.ew.copy_initial, 0, 0);
        self.ew(pass, &self.ew.copy_state, 0, 0);
    }

    /// one recurrent loop step: loop_input, seam entry (or copy on step 0),
    /// recurrent layers, state update
    fn record_loop_step(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        k: usize,
        step: usize,
        start: usize,
    ) {
        let g = &self.geom;
        // loop_input = state + initial
        self.ew(pass, &self.ew.loop_add, 0, 0);
        if step == 0 {
            self.ew(pass, &self.ew.copy_x, 0, 0);
        } else {
            self.record_seam_entry(pass, k, step);
        }
        for j in g.n_prelude..g.n_prelude + g.n_recurrent {
            self.record_layer(pass, j, Some((k, step)), StreamId::X, start);
        }
        self.record_state_update(pass, k, step);
    }

    /// coda layers, conditioned on the last loop's embedding; stream = state
    fn record_coda(&self, pass: &mut wgpu::ComputePass<'_>, k: usize, start: usize) {
        let g = &self.geom;
        for i in g.n_prelude + g.n_recurrent..g.num_layers {
            self.record_layer(pass, i, Some((k, k - 1)), StreamId::State, start);
        }
    }

    /// hidden = norm_f(state) (out-of-place)
    fn record_hidden_norm(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.norm(pass, &self.norm_hidden, self.slot_off(self.layout.norm_f));
    }

    /// Begin a compute pass bracketed by timestamp writes. Section `s` uses
    /// query indices 2s (begin) and 2s+1 (end).
    fn timed_pass<'e>(
        &self,
        enc: &'e mut wgpu::CommandEncoder,
        timing: &TimingState,
        section: u32,
        label: &str,
    ) -> wgpu::ComputePass<'e> {
        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &timing.query_set,
                beginning_of_pass_write_index: Some(2 * section),
                end_of_pass_write_index: Some(2 * section + 1),
            }),
        })
    }

    /// Timed variant of [`Self::record_forward`]: one pass per section
    /// (prelude, each loop step, coda, hidden norm) so GPU timestamps
    /// attribute time to sections. Section indices: 0 = prelude,
    /// 1..=k = loop steps, k+1 = coda, k+2 = hidden norm, k+3 = lm_head
    /// (only when the lm_head weight is on the GPU).
    fn record_forward_timed(
        &self,
        enc: &mut wgpu::CommandEncoder,
        k: usize,
        timing: &TimingState,
    ) {
        let start = self.len;
        {
            let mut pass = self.timed_pass(enc, timing, 0, "gp-prelude");
            self.record_prelude(&mut pass, start);
        }
        for step in 0..k {
            let mut pass = self.timed_pass(enc, timing, 1 + step as u32, "gp-loop");
            self.record_loop_step(&mut pass, k, step, start);
        }
        {
            let mut pass = self.timed_pass(enc, timing, 1 + k as u32, "gp-coda");
            self.record_coda(&mut pass, k, start);
        }
        {
            let mut pass = self.timed_pass(enc, timing, 2 + k as u32, "gp-hidden");
            self.record_hidden_norm(&mut pass);
        }
        if let Some(site) = &self.lm_head_site {
            let mut pass = self.timed_pass(enc, timing, 3 + k as u32, "gp-lm-head");
            self.mm(&mut pass, site, 0);
        }
    }

    fn record_seam_entry(&self, pass: &mut wgpu::ComputePass<'_>, k: usize, step: usize) {
        // y = rms_norm(loop_input, entry_norm) (out-of-place)
        self.norm(pass, &self.norm_seam, self.slot_off(self.layout.entry_norm));
        // x = (1 + entry_gamma) * y + entry_beta
        self.ew(
            pass,
            &self.ew.seam_gamma_beta,
            self.seam_off(k, step, 0),
            self.seam_off(k, step, 1),
        );
        // x += input_mix * initial
        self.ew(pass, &self.ew.seam_add_mul, 0, self.seam_off(k, step, 2));
    }

    fn record_state_update(&self, pass: &mut wgpu::ComputePass<'_>, k: usize, step: usize) {
        // t = state_update.proj(loop_input)
        self.mm(pass, &self.su_matmul, 0);
        // su_beta = softplus(base_alpha_raw) * sigmoid(t + proj_bias)
        self.ew(
            pass,
            &self.ew.su_beta,
            self.slot_off(self.layout.softplus_base),
            self.slot_off(self.layout.su_bias),
        );
        // updated = state + su_beta * (x - state)
        self.ew(pass, &self.ew.updated_mix, 0, 0);
        // state += exit_gate * (updated - state)   (exit_gate includes +1 on step 0)
        self.ew(pass, &self.ew.state_mix, self.seam_off(k, step, 3), 0);
    }

    fn record_layer(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        li: usize,
        cond: Option<(usize, usize)>,
        stream: StreamId,
        start: usize,
    ) {
        let g = &self.geom;
        let lp = &self.layers[li];

        // y = rms_norm(stream, layer.norm_weight) (out-of-place)
        self.norm(pass, &lp.norm, self.slot_off(lp.norm_slot));

        // optional per-layer loop conditioning (precomputed constants)
        if let (Some((k, step)), Some(cp)) = (cond, &lp.cond) {
            let cond_idx = li - g.n_prelude;
            // y = (1 + gamma) * y + beta
            self.ew(
                pass,
                &self.ew.gamma_beta,
                self.cond_off(k, step, cond_idx, 0),
                self.cond_off(k, step, cond_idx, 1),
            );
            // down = down_proj(y); down *= adapter_gate; up = up_proj(down); y += up
            self.mm(pass, &cp.down, 0);
            self.ew(pass, &self.ew.mul_ag, self.cond_off(k, step, cond_idx, 3), 0);
            self.mm(pass, &cp.up, 0);
            self.ew(pass, &self.ew.add_up, 0, 0);
        }

        // mixer: y -> mix
        match &lp.mixer {
            MixerProg::Mlp { up, down } => {
                self.mm(pass, up, 0);
                self.ew(pass, &self.ew.relu2_up_mlp, 0, 0);
                self.mm(pass, down, 0);
            }
            MixerProg::Gqa {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                scores_bg,
                weighted_bg,
            } => {
                self.mm(pass, q_proj, 0);
                // k/v projections write directly into the KV-cache tail at the
                // committed length (dynamic out offset); every invocation
                // overwrites it, so only the last loop's K/V remains
                let tail_off = (start * g.kv_width * 4) as u32;
                self.mm(pass, k_proj, tail_off);
                self.mm(pass, v_proj, tail_off);
                // attention over [0..=start] (params carry q_offset = start)
                self.ctx.record_dispatch_in_pass(
                    pass,
                    self.ctx.attn_scores_pipeline(),
                    scores_bg,
                    &[],
                    g.heads as u32,
                );
                self.ctx.record_dispatch_in_pass(
                    pass,
                    self.ctx.attn_weighted_pipeline(),
                    weighted_bg,
                    &[],
                    g.heads as u32,
                );
                self.mm(pass, o_proj, 0);
            }
            MixerProg::Gdp(gp) => self.record_gdp(pass, gp),
        }

        // optional exit gate: mix *= gate
        if let (Some((k, step)), true) = (cond, lp.cond.is_some()) {
            let cond_idx = li - g.n_prelude;
            self.ew(pass, &self.ew.mul_gate, self.cond_off(k, step, cond_idx, 2), 0);
        }

        // residual: stream += mix
        match stream {
            StreamId::X => self.ew(pass, &self.ew.residual_x, 0, 0),
            StreamId::State => self.ew(pass, &self.ew.residual_state, 0, 0),
        }
    }

    fn record_gdp(&self, pass: &mut wgpu::ComputePass<'_>, gp: &GdpProg) {
        let g = &self.geom;
        // projections: v, k, q
        self.mm(pass, &gp.v_proj, 0);
        self.mm(pass, &gp.k_proj, 0);
        self.mm(pass, &gp.q_proj, 0);
        // depthwise causal conv1d with carried history (v, k, q channel ranges)
        self.conv(pass, &gp.conv_v);
        self.conv(pass, &gp.conv_k);
        self.conv(pass, &gp.conv_q);
        // SiLU
        self.ew(pass, &self.ew.silu_v, 0, 0);
        self.ew(pass, &self.ew.silu_k, 0, 0);
        self.ew(pass, &self.ew.silu_q, 0, 0);
        // L2 norm rows (eps 1e-6); q scaled by dk^-0.5
        self.l2(pass, &self.l2_k);
        self.l2(pass, &self.l2_q);
        self.ew(pass, &self.ew.scale_q, 0, 0);
        // beta = sigmoid(b_proj(y))
        self.mm(pass, &gp.b_proj, 0);
        self.ew(pass, &self.ew.sigmoid_beta, 0, 0);
        // a = a_proj(y); decay_first = -exp(A_log) * softplus(a + dt_bias)
        self.mm(pass, &gp.a_proj, 0);
        self.ew(
            pass,
            &self.ew.decay_first,
            self.slot_off(gp.neg_alog_slot),
            self.slot_off(gp.dt_bias_slot),
        );
        // sequential gated delta rule over the r virtual steps (compact q/decay)
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.gdp_decode_pipeline(),
            &gp.decode_bg,
            &[],
            g.groups as u32,
        );
        // keep only the last virtual step: out_token[gm*dv+d]
        self.ctx.record_dispatch_in_pass(
            pass,
            self.ctx.gdp_extract_pipeline(),
            &self.extract_bg,
            &[],
            self.extract_workgroups,
        );
        // out_token *= silu(z_proj(y))
        self.mm(pass, &gp.z_proj, 0);
        self.ew(pass, &self.ew.silu_z, 0, 0);
        self.ew(pass, &self.ew.mul_z, 0, 0);
        // grouped RMSNorm over groups of (hv/hk) value heads
        self.grouped_norm(pass, self.slot_off(gp.norm_slot));
        // mix = out_proj(out_token)
        self.mm(pass, &gp.out_proj, 0);
    }

    // -- public API ----------------------------------------------------------

    /// Reset all device state (GDP states/conv histories) and the sequence
    /// length. Call `attach_arena` after a fresh CPU prefill.
    pub fn reset(&mut self) -> Result<(), CoreError> {
        let mut enc = self
            .ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dory-program-reset"),
            });
        for buf in self.gdp_state.iter().chain(self.gdp_conv.iter()) {
            enc.clear_buffer(buf.buffer(), 0, None);
        }
        self.ctx.queue().submit(std::iter::once(enc.finish()));
        self.len = 0;
        Ok(())
    }

    /// Upload the committed KV cache prefix and the current GDP states/conv
    /// histories from a CPU runner's arena (after `prefill`). Must be called
    /// before the first `decode_next` of a sequence.
    pub fn attach_arena(&mut self, arena: &HybridStateArena) -> Result<(), CoreError> {
        let len = arena.kv().len();
        if len > self.max_seq {
            return Err(CoreError::Cache(format!(
                "kv cache len {len} exceeds max_seq {}",
                self.max_seq
            )));
        }
        for layer in &self.model.layers {
            if let Some(kv_index) = layer.kv_index {
                let (pk, pv) = arena.kv().prefix(kv_index)?;
                self.ctx
                    .write_f32_at(&self.kv_k[kv_index], 0, pk)
                    .map_err(gpu_err)?;
                self.ctx
                    .write_f32_at(&self.kv_v[kv_index], 0, pv)
                    .map_err(gpu_err)?;
            }
        }
        for layer in &self.model.layers {
            if let Some(gi) = layer.gdp_index {
                let state = arena.gdp().state(gi)?;
                let conv = arena.gdp().conv(gi)?;
                self.ctx.write_f32(&self.gdp_state[gi], state).map_err(gpu_err)?;
                self.ctx.write_f32(&self.gdp_conv[gi], conv).map_err(gpu_err)?;
            }
        }
        self.len = len;
        Ok(())
    }

    /// committed sequence length in tokens
    pub fn sequence_len(&self) -> usize {
        self.len
    }

    /// Record and run one full token decode for `k` loop steps into a single
    /// command encoder; submit once and read back only the final hidden vector.
    /// Mirrors `Dory2Runner::decode_next` semantics exactly (including the
    /// last-loop cached approximation for `k > 1`).
    pub fn decode_next(&mut self, token: u32, k: usize) -> Result<(), CoreError> {
        self.model.config.validate_num_loops(k)?;
        if self.len == 0 {
            return Err(CoreError::DecodeRequiresCache);
        }
        if self.len >= self.max_seq {
            return Err(CoreError::Cache("kv cache full".into()));
        }
        // copy out the scalars we need (avoids holding borrows of self)
        let ctx = self.ctx;
        let d = self.geom.d;
        let vocab = self.geom.vocab;
        let hd = self.geom.hd;
        let heads = self.geom.heads;
        let kv_heads = self.geom.kv_heads;
        let id = token as usize;
        if id >= vocab {
            return Err(CoreError::TokenOutOfVocab(token));
        }

        let timing_on = self.timing.is_some();
        let t_start = timing_on.then(Instant::now);

        // embedding row -> x buffer (queue write, ordered before the submit)
        match &self.model.embed_tokens {
            Weight::Bf16 { data, .. } => {
                for j in 0..d {
                    self.staging_in[j] = bf16_to_f32(data[id * d + j]);
                }
                ctx.write_f32(&self.ws.x, &self.staging_in).map_err(gpu_err)?;
            }
            Weight::F32 { data, .. } => {
                ctx.write_f32_at(&self.ws.x, 0, &data[id * d..(id + 1) * d])
                    .map_err(gpu_err)?;
            }
            Weight::Int4 { .. } => {
                return Err(CoreError::Shape(
                    "embed_tokens cannot be quantized to INT4".into(),
                ));
            }
        }

        // attention params: q_offset = committed length
        let start = self.len;
        let scale = 1.0 / (hd as f32).sqrt();
        let attn_data: [u32; 8] = [
            1,
            (start + 1) as u32,
            heads as u32,
            kv_heads as u32,
            hd as u32,
            start as u32,
            scale.to_bits(),
            0,
        ];
        ctx.queue()
            .write_buffer(&self.attn_params, 0, bytemuck::cast_slice(&attn_data));

        // record the whole token forward into ONE command encoder
        let t_write1 = timing_on.then(Instant::now);
        let mut enc = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dory-gpu-program"),
        });
        if let Some(timing) = &self.timing {
            self.record_forward_timed(&mut enc, k, timing);
            // read back the final hidden state (and the logits when lm_head
            // runs on the GPU) in the same submit
            ctx.record_copy(&mut enc, &self.ws.hidden, 0, &self.hidden_readback, 0, d);
            self.record_logits_copy(&mut enc);
            let n_sections = k as u32 + 3 + self.lm_head_site.is_some() as u32;
            let n_ts = 2 * n_sections;
            ctx.record_resolve_query_set(
                &mut enc,
                &timing.query_set,
                0,
                n_ts,
                &timing.ts_resolve,
                &timing.ts_buf,
            );
        } else {
            self.record_forward(&mut enc, k);
            // read back the final hidden state (and the logits when lm_head
            // runs on the GPU) in the same submit
            ctx.record_copy(&mut enc, &self.ws.hidden, 0, &self.hidden_readback, 0, d);
            self.record_logits_copy(&mut enc);
        }
        let t_rec1 = timing_on.then(Instant::now);
        ctx.queue().submit(std::iter::once(enc.finish()));
        let t_submit1 = timing_on.then(Instant::now);
        ctx.read_f32(&self.hidden_readback, &mut self.hidden_cpu)
            .map_err(gpu_err)?;
        if let Some(rb) = &self.logits_readback {
            ctx.read_f32(rb, &mut self.logits).map_err(gpu_err)?;
        }
        let t_map1 = timing_on.then(Instant::now);
        if let Some(timing) = &mut self.timing {
            ctx.read_u64s(&timing.ts_buf, &mut timing.ts_cpu)
                .map_err(gpu_err)?;
            let period = ctx.timestamp_period() as f64;
            let ts = &timing.ts_cpu;
            let delta = |i: u32| -> f64 {
                let a = ts[2 * i as usize];
                let b = ts[2 * i as usize + 1];
                (b.wrapping_sub(a)) as f64 * period / 1e6 // ms
            };
            let mut gpu = format!("prelude={:.1}ms", delta(0));
            for step in 0..k {
                gpu.push_str(&format!(" loop{step}={:.1}ms", delta(1 + step as u32)));
            }
            gpu.push_str(&format!(
                " coda={:.1}ms hidden={:.1}ms",
                delta(1 + k as u32),
                delta(2 + k as u32)
            ));
            if self.lm_head_site.is_some() {
                gpu.push_str(&format!(" lm_head={:.1}ms", delta(3 + k as u32)));
            }
            let span = |a: Option<Instant>, b: Option<Instant>| -> f64 {
                match (a, b) {
                    (Some(x), Some(y)) => (y - x).as_secs_f64() * 1000.0,
                    _ => 0.0,
                }
            };
            eprintln!(
                "[gp-timing] pos={} k={}: cpu(write={:.2} record={:.2} submit={:.2} map={:.2}ms) gpu({})",
                self.len,
                k,
                span(t_start, t_write1),
                span(t_write1, t_rec1),
                span(t_rec1, t_submit1),
                span(t_submit1, t_map1),
                gpu
            );
        }
        self.len += 1;
        if timing_on {
            eprintln!(
                "[gp-timing] decode_next total wall={:.2}ms",
                t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
            );
        }
        Ok(())
    }

    /// Record the logits readback copy when `lm_head` runs on the GPU (no-op
    /// otherwise). Recorded into the same encoder as the forward so hidden
    /// and logits are read back in one submit.
    fn record_logits_copy(&self, enc: &mut wgpu::CommandEncoder) {
        if let (Some(dev), Some(rb)) = (&self.logits_dev, &self.logits_readback) {
            self.ctx
                .record_copy(enc, dev, 0, rb, 0, dev.len());
        }
    }

    /// Final hidden vector of the last decode, `[d]`.
    pub fn hidden(&self) -> &[f32] {
        &self.hidden_cpu
    }

    /// Logits for the last position, `[vocab]`. When the `lm_head` weight
    /// fits the GPU weight cap it runs inside the GPU program and the logits
    /// are read back during `decode_next`; otherwise `lm_head` runs on the
    /// CPU here.
    pub fn logits_last(&mut self) -> Result<&[f32], CoreError> {
        if self.lm_head_site.is_some() {
            return Ok(&self.logits);
        }
        let t0 = self.timing.is_some().then(Instant::now);
        self.model
            .lm_head
            .linear(&self.hidden_cpu, 1, None, &mut self.logits, &mut [])
            .map_err(|e| CoreError::Cache(e.to_string()))?;
        if let Some(t0) = t0 {
            eprintln!(
                "[gp-timing] lm_head(cpu)={:.2}ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(&self.logits)
    }

    /// Greedy or sampled next token from the last `logits_last` output.
    pub fn sample_next(&self, temperature: f32, rng: &mut u64) -> Result<u32, CoreError> {
        sample_from_logits(&self.logits, temperature, rng)
    }
}
