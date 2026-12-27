"""Generate a tiny-model parity fixture using the *verbatim* reference
`modeling_dory2.py` / `configuration_dory2.py` (copied into ./dory2_model).

A tiny `transformers` stub is injected so the reference files run unmodified
with only torch installed. The fixture contains:

  config_k{1..4}.json   Rust Dory2Config for each loop count
  weights.safetensors   one shared BF16 weight set (identical across k)
  input_ids.json        deterministic prompt token ids
  logits_k{1..4}.bin    reference logits, raw little-endian f32 [1, n, vocab]
  meta_k{1..4}.json     logits shape

Weights are saved in BF16 and *reloaded* before the reference forward, so the
Python and Rust sides see bit-identical weight values.

Usage: python make_fixture.py [output_dir]
"""

import json
import os
import struct
import sys
import types

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ---------------------------------------------------------------------------
# Minimal transformers stub so the reference files run unmodified
# ---------------------------------------------------------------------------
def install_transformers_stub():
    transformers = types.ModuleType("transformers")

    class PretrainedConfig:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class PreTrainedModel(nn.Module):
        def __init__(self, config=None, *args, **kwargs):
            super().__init__()
            self.config = config

        def post_init(self):
            pass

    class CausalLMOutputWithPast:
        def __init__(self, loss=None, logits=None):
            self.loss = loss
            self.logits = logits

    modeling_outputs = types.ModuleType("transformers.modeling_outputs")
    modeling_outputs.CausalLMOutputWithPast = CausalLMOutputWithPast
    transformers.PretrainedConfig = PretrainedConfig
    transformers.PreTrainedModel = PreTrainedModel
    transformers.modeling_outputs = modeling_outputs
    sys.modules["transformers"] = transformers
    sys.modules["transformers.modeling_outputs"] = modeling_outputs


install_transformers_stub()

from dory2_model.configuration_dory2 import Dory2Config  # noqa: E402
from dory2_model.modeling_dory2 import Dory2ForCausalLM  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402


def tiny_config(n_loops: int) -> Dory2Config:
    # 12 layers: prelude 0..2, recurrent core 3..8, coda 9..11.
    # Every stage contains all three mixer kinds.
    layer_types = [
        "linear_attention", "mlp", "full_attention",  # prelude
        "linear_attention", "full_attention", "mlp",  # recurrent 3
        "linear_attention", "full_attention", "mlp",  # recurrent 4..5... (6 total)
        "linear_attention", "full_attention", "mlp",  # coda
    ]
    # recurrent core = layers 3..8 (6 layers): indices 3,4,5,6,7,8
    assert len(layer_types) == 12
    return Dory2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        hidden_act="relu2",
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        layer_types=layer_types,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_input_layers=3,
        n_recurrent_layers=6,
        n_output_layers=3,
        n_recurrent_loops=n_loops,
        loop_conditioning_hidden_size=16,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=8,
        loop_input_mixing=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )


def init_weights(model: Dory2ForCausalLM):
    # Match Dory2PreTrainedModel._init_weights: Linear normal(0, 0.02),
    # Embedding normal(0, 0.02); RMSNorm/dt_bias/A_log keep their defaults.
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fixtures")
    os.makedirs(out_dir, exist_ok=True)

    input_ids = [1, 5, 17, 23, 42, 7, 11, 3][:6]  # deterministic 6-token prompt
    n = len(input_ids)
    vocab = 64

    # One shared weight set: build with k=4 config, fixed seed.
    torch.manual_seed(1234)
    cfg4 = tiny_config(4)
    model = Dory2ForCausalLM(cfg4)
    init_weights(model)
    model.eval()

    # Save BF16 weights, then reload and cast to f32 so the reference forward
    # uses bit-identical values to the Rust BF16->f32 conversion.
    state_bf16 = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    weights_path = os.path.join(out_dir, "weights.safetensors")
    save_file(state_bf16, weights_path)
    del model

    loaded = load_file(weights_path)
    state_f32 = {k: v.to(torch.float32) for k, v in loaded.items()}

    for k in (1, 2, 3, 4):
        torch.manual_seed(1234)
        cfg = tiny_config(k)
        model = Dory2ForCausalLM(cfg)
        model.load_state_dict(state_f32, strict=True)
        model.eval()
        with torch.no_grad():
            out = model(input_ids=torch.tensor([input_ids], dtype=torch.long))
            logits = out.logits  # [1, n, vocab]
            assert logits.shape == (1, n, vocab), logits.shape
            logits = logits.to(torch.float32).contiguous()
        cfg_dict = dict(cfg.__dict__)
        # keep only JSON-safe values actually needed by the Rust config
        keep = {
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps",
            "max_position_embeddings", "layer_types", "linear_num_key_heads",
            "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
            "linear_conv_kernel_dim", "linear_num_householder", "n_input_layers",
            "n_recurrent_layers", "n_output_layers", "n_recurrent_loops",
            "loop_conditioning_hidden_size", "loop_conditioning_max_loops",
            "loop_adapter_rank", "loop_input_mixing", "bos_token_id", "eos_token_id",
            "pad_token_id",
        }
        cfg_dict = {k2: v for k2, v in cfg_dict.items() if k2 in keep}
        with open(os.path.join(out_dir, f"config_k{k}.json"), "w") as f:
            json.dump(cfg_dict, f, indent=1)
        flat = logits.view(-1).tolist()
        raw = struct.pack("<{}f".format(len(flat)), *flat)
        with open(os.path.join(out_dir, f"logits_k{k}.bin"), "wb") as f:
            f.write(raw)
        with open(os.path.join(out_dir, f"meta_k{k}.json"), "w") as f:
            json.dump({"shape": [1, n, vocab], "dtype": "float32-le"}, f)
        top = logits[0, -1].topk(3)
        print(f"k={k}: logits[{tuple(logits.shape)}] top3(last pos)="
              f"{list(zip(top.indices.tolist(), [round(v, 4) for v in top.values.tolist()]))}")
        del model

    with open(os.path.join(out_dir, "input_ids.json"), "w") as f:
        json.dump(input_ids, f)
    print(f"fixture written to {out_dir}")


if __name__ == "__main__":
    main()
