"""PyTorch/Transformers port of NVIDIA Nemotron-Labs Dory 2.0 for training.

Architecture reproduced from the released config and the MLX/vLLM reference
implementations. GDP linear attention is run as a gated delta rule over a virtual
sequence with `m = linear_num_householder` steps per token (decay on first step,
query on the last step), which is identical to the reference formulation.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from torch.utils.checkpoint import checkpoint as cp_checkpoint

from .configuration_dory2 import Dory2Config


# ---------------------------------------------------------------------------
# gated delta rule (adapted from transformers' pure-torch chunked implementation)
# ---------------------------------------------------------------------------

def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_gated_delta_rule(
    query: torch.Tensor,   # [B, S, Hk, Dk]
    key: torch.Tensor,     # [B, S, Hk, Dk]
    value: torch.Tensor,   # [B, S, Hv, Dv]
    g: torch.Tensor,       # [B, S, Hv] log decay (<= 0)
    beta: torch.Tensor,    # [B, S, Hv]
    chunk_size: int = 32,
) -> torch.Tensor:
    """Grouped-value gated delta rule. Returns [B, S, Hv, Dv]."""
    q_dtype = query.dtype
    b, s, hk, dk = key.shape
    hv, dv = value.shape[-2:]
    assert hv % hk == 0
    ng = hv // hk

    # [B, Hk, S, D]
    q = query.transpose(1, 2).float()
    k = key.transpose(1, 2).float()
    # [B, Hk, G, S, Dv] / [B, Hk, G, S]
    v = value.transpose(1, 2).float().reshape(b, hk, ng, s, dv)
    beta = beta.transpose(1, 2).float().reshape(b, hk, ng, s)
    decay = g.transpose(1, 2).float().reshape(b, hk, ng, s)

    pad = (chunk_size - s % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
        decay = F.pad(decay, (0, pad))
    total = s + pad
    nc = total // chunk_size

    q = q.reshape(b, hk, nc, chunk_size, dk).unsqueeze(2)          # [B,Hk,1,nc,C,Dk]
    k = k.reshape(b, hk, nc, chunk_size, dk).unsqueeze(2)          # [B,Hk,1,nc,C,Dk]
    v = v.reshape(b, hk, ng, nc, chunk_size, dv)                   # [B,Hk,G,nc,C,Dv]
    beta = beta.reshape(b, hk, ng, nc, chunk_size)                 # [B,Hk,G,nc,C]
    decay = decay.reshape(b, hk, ng, nc, chunk_size)               # [B,Hk,G,nc,C]

    cum = decay.cumsum(dim=-1)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)

    # pairwise decay within chunk: [B,Hk,G,nc,C,C] = exp(cum_i - cum_j), i>=j
    pair = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    # k_beta: [B,Hk,G,nc,C,Dk]
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    # UT system: k_beta_i . k_j for i>=j (scaled by pair)
    ut = torch.matmul(k_beta, k.transpose(-1, -2)) * pair
    intra = torch.matmul(q, k.transpose(-1, -2)) * pair
    k_dec = k_beta * cum.exp().unsqueeze(-1)

    # Solve (I - tril_strict(ut)) X = rhs. ut has zero diagonal (pair diag=1? beta*k.k not 0!)
    # Transformers uses upper=False unitriangular solve on ut (diagonal should be 1? In their
    # code ut_system = (k_beta @ k^T) * pairwise_decay, then solve_triangular(ut, ..., upper=False,
    # unitriangular=True) -> treats diagonal as 1 and uses strictly lower entries.
    eye = torch.eye(chunk_size, dtype=ut.dtype, device=ut.device)
    A = eye + torch.tril(ut, diagonal=-1)  # L = I + tril_strict(ut), matching FLA
    new_values = torch.linalg.solve_triangular(A, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(A, k_dec, upper=False, unitriangular=True)

    q_dec = q * cum.exp().unsqueeze(-1)
    k_post = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_dec = cum[..., -1].exp()  # [B,Hk,G,nc]

    state = torch.zeros(b, hk, ng, dk, dv, dtype=torch.float32, device=q.device)
    out = torch.zeros_like(new_values)  # [B,Hk,G,nc,C,Dv]
    for i in range(nc):
        nv = new_values[:, :, :, i] - torch.matmul(k_cumdecay[:, :, :, i], state)
        inter = torch.matmul(q_dec[:, :, :, i], state)
        out[:, :, :, i] = inter + torch.matmul(intra[:, :, :, i], nv)
        state = state * chunk_dec[:, :, :, i].unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            k_post[:, :, :, i].transpose(-1, -2), nv
        )
    # back to [B, S, Hv, Dv]
    out = out.reshape(b, hk, ng, total, dv)
    out = out[:, :, :, :s]
    out = out.reshape(b, hv, s, dv).transpose(1, 2)
    return out.to(q_dtype)


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(dtype)


class GatedDeltaProduct(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.hk = config.linear_num_key_heads
        self.hv = config.linear_num_value_heads
        self.dk = config.linear_key_head_dim
        self.dv = config.linear_value_head_dim
        self.r = config.linear_num_householder
        self.width = config.linear_conv_kernel_dim
        self.eps = config.rms_norm_eps
        d = config.hidden_size
        k = self.hk * self.dk
        v = self.hv * self.dv
        self.v_proj = nn.Linear(d, self.r * v, bias=False)
        self.k_proj = nn.Linear(d, self.r * k, bias=False)
        self.q_proj = nn.Linear(d, k, bias=False)
        self.z_proj = nn.Linear(d, v, bias=False)
        self.a_proj = nn.Linear(d, self.hv, bias=False)
        self.b_proj = nn.Linear(d, self.r * self.hv, bias=False)
        channels = self.r * (v + k) + k
        self.conv1d = nn.Conv1d(channels, channels, self.width, groups=channels, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.norm = RMSNorm(v, self.eps)
        self.out_proj = nn.Linear(v, d, bias=False)
        self.chunk_size = getattr(config, "gdp_chunk_size", 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        r = self.r
        vkq = torch.cat([self.v_proj(x), self.k_proj(x), self.q_proj(x)], dim=-1)
        # causal depthwise conv, left pad width-1
        y = vkq.transpose(1, 2)
        y = F.conv1d(
            F.pad(y, (self.width - 1, 0)), self.conv1d.weight, bias=None, groups=y.shape[1]
        ).transpose(1, 2)
        y = F.silu(y)
        v_dim = self.hv * self.dv
        k_dim = self.hk * self.dk
        v, k, q = torch.split(y, [r * v_dim, r * k_dim, k_dim], dim=-1)
        v = v.reshape(b, n * r, self.hv, self.dv)
        k = k.reshape(b, n * r, self.hk, self.dk)
        q = q.reshape(b, n, self.hk, self.dk)

        # l2 norm q,k with eps 1e-6
        k = l2norm(k.float(), 1e-6).to(x.dtype)
        q = l2norm(q.float(), 1e-6).to(x.dtype)
        q = q * (self.dk ** -0.5)

        beta = torch.sigmoid(self.b_proj(x).float()).reshape(b, n * r, self.hv)

        # log decay: -exp(A_log) * softplus(a + dt_bias), applied once per token
        a = self.a_proj(x).float()
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())  # [b,n,hv]
        g_exp = g.new_zeros(b, n, r, self.hv)
        g_exp[:, :, 0] = g
        g_exp = g_exp.reshape(b, n * r, self.hv)

        # query only on the last virtual step of each token
        q_exp = q.new_zeros(b, n, r, self.hk, self.dk)
        q_exp[:, :, -1] = q
        q_exp = q_exp.reshape(b, n * r, self.hk, self.dk)

        out = chunk_gated_delta_rule(
            q_exp, k, v, g_exp, beta, chunk_size=self.chunk_size
        )  # [b, n*r, hv, dv]
        out = out[:, r - 1 :: r].reshape(b, n, v_dim).float()
        z = self.z_proj(x).float()
        y = out * F.silu(z)
        # grouped RMS norm over groups of (hv/hk) value heads (size v_dim/hk)
        y = y.reshape(b, n, self.hk, -1)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y.reshape(b, n, v_dim) * self.norm.weight.float()
        return self.out_proj(y.to(x.dtype))


class Dory2Attention(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        d = config.hidden_size
        h = config.head_dim
        self.head_dim = h
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(d, self.num_heads * h, bias=False)
        self.k_proj = nn.Linear(d, self.num_kv_heads * h, bias=False)
        self.v_proj = nn.Linear(d, self.num_kv_heads * h, bias=False)
        self.o_proj = nn.Linear(self.num_heads * h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # GQA, causal, no positional embedding
        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(b, n, self.num_heads * self.head_dim)
        return self.o_proj(y)


class Dory2MLP(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class LoopConditioner(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        c = config.loop_conditioning_hidden_size
        self.mlp = nn.Sequential(nn.Linear(2 * c, c), nn.SiLU(), nn.Linear(c, c))
        self.half = c // 2
        self.max_loops = config.loop_conditioning_max_loops

    def forward(self, count: int, like: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(
            -math.log(100.0) * torch.arange(self.half, device=like.device, dtype=torch.float32) / self.half
        )
        progress = torch.arange(1, count + 1, device=like.device, dtype=torch.float32) / count
        budget = torch.full((count,), count / self.max_loops, device=like.device, dtype=torch.float32)
        stack = torch.stack([progress, budget], dim=1)  # [count,2]
        phases = stack[..., None] * freqs * 100.0  # [count,2,half]
        x = torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1).flatten(1)
        return self.mlp(x.to(like.dtype))


class LoopConditioning(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        c = config.loop_conditioning_hidden_size
        d = config.hidden_size
        r = config.loop_adapter_rank
        self.gamma_head = nn.Linear(c, d)
        self.beta_head = nn.Linear(c, d)
        self.gate_head = nn.Linear(c, d)
        if r:
            self.adapter_gate = nn.Linear(c, r)
            self.down_proj = nn.Linear(d, r, bias=False)
            self.up_proj = nn.Linear(r, d, bias=False)
        else:
            self.adapter_gate = None

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        # c: [1, c_dim] (broadcast over batch/time)
        gamma = self.gamma_head(c)
        beta = self.beta_head(c)
        y = (1 + gamma) * x + beta
        if self.adapter_gate is not None:
            ag = self.adapter_gate(c)
            y = y + self.up_proj(ag * self.down_proj(y))
        gate = 1 + self.gate_head(c)
        return y, gate


class LoopSeam(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        c = config.loop_conditioning_hidden_size
        d = config.hidden_size
        self.entry_norm = RMSNorm(d, config.rms_norm_eps)
        self.entry_gamma = nn.Linear(c, d)
        self.entry_beta = nn.Linear(c, d)
        self.input_mix = nn.Linear(c, d) if config.loop_input_mixing else None
        self.exit_gate = nn.Linear(c, d)

    def entry(self, x: torch.Tensor, initial: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        out = (1 + self.entry_gamma(c)) * self.entry_norm(x) + self.entry_beta(c)
        if self.input_mix is not None:
            out = out + self.input_mix(c) * initial
        return out


class StateUpdate(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, state: torch.Tensor, x: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        beta = torch.sigmoid(self.proj(loop_input).float()) * F.softplus(self.base_alpha_raw.float())
        return state + beta.to(x.dtype) * (x - state)


class Dory2DecoderLayer(nn.Module):
    def __init__(self, config: Dory2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.kind = config.layer_types[layer_idx]
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.kind == "linear_attention":
            self.mixer = GatedDeltaProduct(config)
        elif self.kind == "full_attention":
            self.mixer = Dory2Attention(config)
        elif self.kind == "mlp":
            self.mixer = Dory2MLP(config)
        else:
            raise ValueError(self.kind)
        if layer_idx >= config.n_input_layers:
            self.loop_conditioning = LoopConditioning(config)
        else:
            self.loop_conditioning = None

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.norm(x)
        gate = None
        if cond is not None:
            y, gate = self.loop_conditioning(y, cond)
        if self.kind == "mlp":
            y = self.mixer(y)
        else:
            y = self.mixer(y)
        if gate is not None:
            y = y * gate
        return x + y


class Dory2PreTrainedModel(PreTrainedModel):
    config_class = Dory2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Dory2DecoderLayer"]

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self._grad_checkpointing = True
        for m in self.modules():
            if hasattr(m, "_grad_checkpointing"):
                m._grad_checkpointing = True

    def gradient_checkpointing_disable(self):
        self._grad_checkpointing = False
        for m in self.modules():
            if hasattr(m, "_grad_checkpointing"):
                m._grad_checkpointing = False


class Dory2Model(Dory2PreTrainedModel):
    def __init__(self, config: Dory2Config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.loop_conditioner = LoopConditioner(config)
        self.loop_seam = LoopSeam(config)
        self.state_update = StateUpdate(config)
        self.norm_f = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self._grad_checkpointing = False
        self.post_init()

    def _layer(self, layer, x, cond):
        if self._grad_checkpointing and self.training and torch.is_grad_enabled():
            fn = lambda h, c: layer(h, c)
            return cp_checkpoint(fn, x, cond, use_reentrant=False)
        return layer(x, cond)

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        x = inputs_embeds
        n_in = self.config.n_input_layers
        n_rec = self.config.n_recurrent_layers
        n_out = self.config.n_output_layers
        n_loops = self.config.n_recurrent_loops
        # input block
        for i in range(n_in):
            x = self._layer(self.layers[i], x, None)
        initial = x
        state = x
        conds = self.loop_conditioner(n_loops, x).to(x.dtype)  # [n_loops, c]
        for step in range(n_loops):
            cond = conds[step : step + 1]
            loop_input = state + initial
            x = loop_input
            if step > 0:
                x = self.loop_seam.entry(loop_input, initial, cond)
            for j in range(n_in, n_in + n_rec):
                x = self._layer(self.layers[j], x, cond)
            updated = self.state_update(state, x, loop_input)
            exit_gate = self.loop_seam.exit_gate(cond) + (1.0 if step == 0 else 0.0)
            state = state + exit_gate * (updated - state)
        # output block, conditioned on the last loop's progress/budget
        cond = conds[-1:]
        for i in range(n_in + n_rec, n_in + n_rec + n_out):
            state = self._layer(self.layers[i], state, cond)
        return self.norm_f(state)


class ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Cross entropy for lm_head without materializing full-sequence logits.

    hidden: [N, D] (any float dtype), weight: [V, D], labels: [N] with -100 ignored.
    """

    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size=512, ignore_index=-100):
        n = hidden.shape[0]
        chunk_size = min(chunk_size, n)
        total = hidden.new_zeros((), dtype=torch.float32)
        count = 0
        w_f = weight.float()
        for start in range(0, n, chunk_size):
            h = hidden[start : start + chunk_size].float()
            lab = labels[start : start + chunk_size]
            logits = h @ w_f.t()
            valid = lab != ignore_index
            if valid.any():
                lse = torch.logsumexp(logits, dim=-1)
                tgt = logits.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                total = total + (lse - tgt)[valid].sum()
                count += int(valid.sum())
        ctx.save_for_backward(hidden, weight, labels)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.count = max(count, 1)
        return total / max(count, 1)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, labels = ctx.saved_tensors
        n = hidden.shape[0]
        chunk_size = ctx.chunk_size
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if need_w else None
        w_f = weight.float()
        scale = grad_output.float() / ctx.count
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            h = hidden[start:end].float()
            lab = labels[start:end]
            logits = h @ w_f.t()
            valid = lab != ctx.ignore_index
            probs = torch.softmax(logits, dim=-1)
            if valid.any():
                probs[valid, lab[valid]] -= 1.0
                probs = probs * (valid.float().unsqueeze(-1) * scale)
                if need_h:
                    grad_h[start:end] = (probs @ weight.float()).to(hidden.dtype)
                if need_w:
                    grad_w += probs.t() @ hidden[start:end].float()
            elif need_h:
                grad_h[start:end] = 0
        return grad_h, (grad_w.to(weight.dtype) if need_w else None), None, None, None


class Dory2ForCausalLM(Dory2PreTrainedModel):
    def __init__(self, config: Dory2Config):
        super().__init__(config)
        self.model = Dory2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.use_chunked_ce = True
        self.ce_chunk_size = getattr(config, "ce_chunk_size", 512)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None, **kwargs):
        hidden = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds)
        if labels is not None and self.use_chunked_ce:
            shift_h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
            shift_labels = labels[:, 1:].reshape(-1)
            loss = ChunkedLinearCrossEntropy.apply(
                shift_h, self.lm_head.weight, shift_labels, self.ce_chunk_size, -100
            )
            return CausalLMOutputWithPast(loss=loss, logits=None)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self._grad_checkpointing = True
        self.model._grad_checkpointing = True

    def gradient_checkpointing_disable(self):
        self._grad_checkpointing = False
        self.model._grad_checkpointing = False

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
        return {"input_ids": input_ids}
