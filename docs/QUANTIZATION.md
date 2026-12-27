# INT4 weight quantization

Enable with `--int4` on `dory-bench`, the CLI, or server paths that expose the
flag. Optional `--group-size N` (default 128; non-zero multiple of 8).

## Format

- Symmetric per-group INT4, Q4_0-style offset binary; no zero-point tensor.
- Per group: `scale = max(max_pos / 7, max_neg / 8)` (0 for all-zero groups).
- Stored code: `u = clamp(round(w / scale), -8, 7) + 8`, in `0..=15`.
- Eight nibbles are packed per little-endian `u32` word; per-group `f32` scales
  are stored separately on CPU and concatenated planar with packed words for
  GPU upload.
- Footprint at group_size=128: **4.25 bits/weight** (3.76× smaller than BF16).

## Which tensors are quantized

Quantized at load time in `dory-loader` (263 tensors, ~1.78 GiB packed+scales):
decoder linear projections, GQA q/k/v/o, MLP up/down, `state_update.proj`,
loop-conditioning down/up projections, GDP v/k/q/z/out projections, and
`lm_head` (805 MB BF16 → 214 MB INT4).

Kept unquantized (~1.16 GiB): `embed_tokens`, 1D vectors/norms/biases/conv
filters, CPU-precomputed loop-conditioning constants, and GDP `a_proj`/`b_proj`
(kept BF16 to preserve gating precision).

## Correctness

- CPU `linear_int4` vs dequantized f32 reference: max abs diff < 1e-4.
- WGSL INT4 matmul vs CPU INT4: max abs diff ≤ ~6.7e-6 across tested shapes.
- GpuProgram INT4 vs CPU INT4 runner: cosine 1.0, k=1..4.
- INT4 vs BF16 tiny-fixture logits: cosine ≈ 0.993 (expected drift).

## Performance

Verified on the real 4B model:

| loops | BF16 | INT4 |
|---|---|---|
| k=1 | 2.486 tok/s | **10.191 tok/s (98 ms)** |
| k=4 | 1.066 tok/s | **4.456 tok/s (224 ms)** |

Peak RSS drops from ~10.7 GiB to ~7.0 GiB. Quantization at load takes ~13 s;
there is no on-disk quantized checkpoint yet.

## Quality notes and follow-ups

Real-prompt A/B is mostly token-identical, but long explanatory prompts at k=4
can drift. Candidates: AWQ activation-aware scaling, mixed precision for
sensitive projections/FFN down-projections, and group_size=64 for quality
(at a small bandwidth cost). Do not go below ~4 bits with plain RTQ; BitNet-style
1.58-bit quality relies on ternary training and is not applicable as PTQ here.
