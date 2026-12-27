# dory-rs Handover

Rust inference runtime for `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`.
Goal: memory-safe, zero-overhead decode with numerical parity to NVIDIA's reference
PyTorch model, accelerated on an AMD Radeon 780M iGPU.

## Repository layout

```text
dory-rs/
├── Cargo.toml
├── crates/
│   ├── dory-core/       # config, model graph, forward pass, CPU runner,
│   │                    # GpuProgram (single-encoder on-device decode)
│   ├── dory-arena/      # hybrid state arena: LastLoop KV cache + GDP state pool
│   ├── dory-kernels/    # CPU SIMD/rayon kernels + WGSL/wgpu GPU kernels (feature `gpu`)
│   ├── dory-loader/     # safetensors/memmap loader, HF tokenizer, INT4 load options
│   ├── dory-speculative/# self-speculative engine (draft/verify + rollback)
│   └── dory-cli/        # CLI, Axum OpenAI-compatible server, dory-bench, bwbench
├── docs/                # this documentation
└── models/              # NOT in repo root; see "Models" below
```

## Model architecture (verified against reference)

- 52 layers = 14 prelude + 24 recurrent (executed k = 1..=4 times) + 14 coda.
- Mixer mix: 23 GDP (gated delta product) + 6 GQA + 23 MLP.
- hidden=3072, intermediate=12288, vocab=131072.
- GQA: 24 query heads / 8 KV heads, head_dim=128, **no RoPE**.
- GDP: hk=8 key heads × dk=64, hv=96 value heads × dv=32 (ng=12, groups=96),
  r=3 householder virtual steps, depthwise conv width=4.
- MLP activation is ReLU²: `down(relu(up(x))²)` (not SwiGLU).
- GDP chunk size is 32 in the reference; `num_loops` maps to
  `config.n_recurrent_loops` and changes the conditioning embeddings.
- Decode with k>1 is the documented last-loop cached approximation; prefill is
  exact for all k. BF16 CPU decode is parity-exact vs PyTorch (cosine 1.0 on the
  tiny fixture).

## Build, test, clippy

```sh
cd dory-rs
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets

# GPU enabled (always needed on this machine, see Environment):
env -u LD_LIBRARY_PATH cargo test --workspace --features gpu
env -u LD_LIBRARY_PATH cargo clippy --workspace --all-targets --features gpu
```

Coding constraints for all library crates: no `.unwrap()`/`.expect()` outside
tests, typed errors via `thiserror`, zero heap allocations in the token-decode
hot path after init.

## Models

- The user downloads weights manually with the Ghost Downloader GUI into
  `~/Downloads/nvidia_NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/`. Do not script
  downloads.
- Complete model view (symlinks): `../models/dory2-4b-full` relative to `dory-rs`.
- `../models/dory2-4b` contains an older partial download and may be deleted.

## Benchmark commands

```sh
cargo build --release -p dory-cli --features gpu --bin dory-bench
cargo build --release -p dory-cli --features gpu --bin bwbench

# BF16 on-device GPU program
env -u LD_LIBRARY_PATH ./target/release/dory-bench \
  --model-dir ../models/dory2-4b-full --prompt "Hello world" --loops 1 --tokens 4 --gpu-program

# INT4 on-device GPU program
env -u LD_LIBRARY_PATH ./target/release/dory-bench \
  --model-dir ../models/dory2-4b-full --prompt "Hello world" --loops 1 --tokens 4 --gpu-program --int4
# optional: --group-size 64|128|...

# Per-section GPU timestamps (adds diagnostic passes; numbers inflated):
env -u LD_LIBRARY_PATH DORY_PROGRAM_TIMING=1 ./target/release/dory-bench ...

# Memory bandwidth measurements:
env -u LD_LIBRARY_PATH ./target/release/bwbench
```

## Verified performance (this machine, load-dependent)

| Path | k=1 | k=4 |
|---|---|---|
| CPU only | 0.605 tok/s | 0.264 tok/s |
| BF16 hybrid per-linear GPU | 1.287 tok/s | 0.523 tok/s |
| BF16 on-device GpuProgram | 2.486 tok/s | 1.066 tok/s |
| INT4 on-device GpuProgram | **10.191 tok/s (98 ms)** | **4.456 tok/s (224 ms)** |

INT4 peak RSS ≈ 7.0 GiB vs ≈ 10.7 GiB BF16. Generated text matched BF16 on the
standard benchmark prompt. Absolute numbers vary with desktop load; use
same-load A/B comparisons.

## Parity and quality status

- BF16 CPU vs PyTorch reference tiny fixture: cosine 1.0, k=1..4.
- GpuProgram vs CPU runner: exact for BF16 and INT4 (cosine 1.0).
- INT4 vs BF16 tiny-fixture logits: cosine ≈ 0.993 (expected quantization drift).
- Real-prompt INT4 A/B: mostly token-identical; long explanatory prompts at k=4
  can show mild drift/repetition. AWQ or mixed-precision sensitive layers are
  the quality follow-up.

## Active work — avoid edit conflicts

An attached optimization session was working on `gpu_program.rs` and related
GPU code at handover time:

1. Move `lm_head` into the GPU command encoder (INT4 lm_head is 214 MB; BF16
   lm_head must remain CPU because 805 MB exceeds the weight cap).
2. Fuse independent projections sharing an input (GDP v/k/q/b/a/z, GQA q/k/v)
   into single matmuls by concatenating weights at load time.
3. Preallocate per-token param/staging buffers.

Check that session's status before editing `crates/dory-core/src/gpu_program.rs`,
`crates/dory-kernels/src/gpu.rs`, or weight-loading code.

## Known limitations

- Prefill remains on CPU.
- `GpuProgram::logits_last` used CPU lm_head at handover; GPU lm_head is part of
  the active optimization above.
- Attention kernel requires head_dim ≤ 128; GDP kernel requires dk·dv ≤ 2048,
  dv ≤ 32; conv width ≥ 2.
- INT4 quantization runs at load time (~13 s); no on-disk quantized checkpoint.
- GGUF loading is unsupported (typed error).
- NPU (`/dev/accel/accel0`, amdxdna) has no Linux userspace runtime; NPU offload
  is also bandwidth-bound and is not a path to higher tok/s here.
- `dory serve` / speculative mode with `--int4` still needs verification.

## Environment

- AMD Ryzen 7 8840HS + Radeon 780M (Mesa RADV Vulkan), wgpu 22.1.
- RAM: single-channel DDR5-5600, 32 GB, second slot empty. Dual-channel was
  explicitly deferred by the user; do not assume it.
- Memory roof measured by `bwbench`: ~36 GB/s aggregate GPU copy/fill;
  isolated BF16 matmul ~25.6 GB/s after 4× load unrolling.
- **Always run GPU tests/benches with `env -u LD_LIBRARY_PATH`.** The session
  LD_LIBRARY_PATH points to incompatible bundled libraries and breaks Vulkan
  and node.
- WGSL reserved words to avoid: `of`, `shared`.
- AGY CLI exists at `/home/vansh/.local/bin/agy` and was used for INT4
  implementation with user-approved `--dangerously-skip-permissions`.
