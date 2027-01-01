![dory-rs banner](docs/assets/banner.png)

# dory-rs

![Rust](https://img.shields.io/badge/rust-inference%20runtime-c24914?style=flat-square) ![GPU](https://img.shields.io/badge/GPU-AMD%20%2F%20WGSL-1f2937?style=flat-square) ![Quant](https://img.shields.io/badge/quantization-INT4-0f766e?style=flat-square)


<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
    <img src="docs/assets/architecture-dark.svg" width="900" alt="Pure Rust inference runtime executing INT4-quantized NVIDIA Nemotron Dory2.0 4B locally on AMD GPUs via WGSL compute shaders." />
  </picture>
  <br />
  <sub>Generated from <a href="diagrams/architecture.motion"><code>diagrams/architecture.motion</code></a> using <a href="https://github.com/Ekonop/readme-motion">readme-motion</a>.</sub>
</p>

Zero-overhead, memory-safe inference runtime for **NVIDIA Nemotron-Labs Dory2.0
4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`), implemented in Rust with
numerical parity against the reference PyTorch `modeling_dory2.py`.

## Workspace layout

```text
dory-rs/
├── crates/
│   ├── dory-core/          # config parser, Prelude/RecurrentCore/Coda graph, forward pass, runner
│   ├── dory-arena/         # LastLoopKvCache + CowGdpStatePool (O(1) rollback)
│   ├── dory-kernels/       # CPU kernels: BF16/f32 matmul, GDP chunk, GQA, RMSNorm, activations
│   ├── dory-loader/        # memmap2 safetensors loader, HF tokenizer, hub download
│   ├── dory-speculative/   # self-speculative loop draft/verify engine
│   └── dory-cli/           # `dory` binary: CLI runner + Axum HTTP/SSE server
```

## Ground truth and verified deviations from the original brief

The implementation was grounded in the released `config.json`, all 774
safetensors headers, and the reference `modeling_dory2.py` (recovered from the
community port `Daemonrat/Dory2-4B-SmolSwarm-LoRA`, since NVIDIA's repo does not
ship it). Where the brief and the reference disagree, **the reference wins**:

| Brief assumption | Reference (implemented) |
|---|---|
| GQA uses RoPE | **No RoPE / no positional embedding** (`Dory2Attention`) |
| SwiGLU MLP | **ReLU²**: `down_proj(relu(up_proj(x))²)` (`hidden_act = "relu2"`) |
| GDP chunk size 64 | **32** virtual steps (reference default) |
| last_loop KV cache in reference | Reference recomputes the full forward; the cache here is an inference-time optimization |

Verified architecture: 52 layers = 14 prelude + 24 recurrent (run k ∈ 1..=4
times) + 14 coda; 23 GDP + 6 GQA + 23 MLP; loop-step conditioning embeddings
depend on the **total** loop count k (runtime `num_loops` maps to
`config.n_recurrent_loops`).

## Numerical parity (verified)

`crates/dory-core/tests/parity.rs` compares Rust logits against the **verbatim
reference PyTorch model** on a tiny randomly-initialized Dory2 model for
k = 1, 2, 3, 4, in both f32 and forced-BF16 storage modes:

```text
bf16_forced=false k=1..4: cosine=1.00000000 max_abs_diff=0.000000
bf16_forced=true  k=1..4: cosine=1.00000000 max_abs_diff=0.000000
decode vs prefill (k=1):  cosine=1.00000000
```

Regenerate the fixture with torch installed:

```sh
cd crates/dory-core/tests/parity
python make_fixture.py
```

The GDP chunk kernel is additionally cross-validated in `dory-kernels` against
an independently derived sequential recurrence, and chunking transparency
(two chunks == one chunk) is tested.

## Incremental decode semantics (important)

- **Prefill** is exact for all k: every mixer invocation resets its GDP state,
  exactly like the reference.
- **Decode** carries GDP states / conv histories / last-loop K/V across tokens.
  This is **exact for k = 1** (tested). For **k > 1** it is the documented
  last-loop cached approximation: the reference has no incremental cache and
  recomputes the full sequence per loop, which cannot be reproduced exactly
  with bounded memory. The speculative engine therefore keeps its main runner
  in an exact full-prefill state at the target loop count.

## Usage

```sh
# CLI (local model directory)
cargo run --release -p dory-cli -- run \
  --model-dir /models/Dory2.0-4B-BF16 --prompt "Hello" --loops 4

# CLI with self-speculation (k=1 draft, k=4 verify)
cargo run --release -p dory-cli -- run \
  --model-id nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
  --prompt "Hello" --loops 4 --speculative

# OpenAI-compatible server
cargo run --release -p dory-cli -- serve --model-dir /models/Dory2.0-4B-BF16 --port 8000
```

Server parameters: `num_loops` (1..=4), `speculative` (bool), `stream`,
`max_tokens`, `temperature`, `gamma`.

```sh
curl -X POST localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"num_loops":4,"speculative":true,"stream":true}'
```

A tiny end-to-end test model lives in `crates/dory-cli/tests/tiny_model`.

## Performance and backend notes

- Weights stay BF16 in memory (big matrices ≥ 1M elements); activations and
  accumulation are f32. BF16→f32 conversion in kernels is exact (bit shift).
- The decode hot loop performs **no heap allocations**: all activations live in
  a pre-allocated `Workspace`; matmuls use allocation-free rayon scope over
  disjoint output slices.
- Library crates contain **no `.unwrap()`/`.expect()`** outside tests; errors
  are typed with `thiserror`.
- **GPU backend (WGSL/wgpu, feature `gpu`)**: verified on AMD Radeon 780M
  (Mesa RADV Vulkan). Kernels: matmul (f32 + packed-BF16 weights), RMSNorm,
  grouped RMSNorm, causal GQA attention (`head_dim=128`), sequential gated
  delta rule for GDP decode (`dk*dv<=2048`, `dv<=32`), depthwise causal conv1d
  with carried history, and elementwise ops (silu/relu2/sigmoid/softplus/L2
  norm/residual/state-mix). Each has a CPU-vs-GPU parity test:
  `env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu`
  (the `LD_LIBRARY_PATH` override is needed in some environments with
  incompatible bundled libraries). Scores for attention are materialized
  (not flash attention).
- **On-device GPU decode program** (`dory_core::gpu_program::GpuProgram`,
  `--gpu-program` flag on `dory-bench`): the whole token forward (prelude +
  k recurrent loops + coda) is recorded into a single wgpu compute pass with
  activations, KV cache and GDP states in device buffers; only result data is
  read back (prefill stays on CPU; INT4 `lm_head` runs in-program, BF16 uses a
  CPU fallback). Loop-conditioning
  constants are precomputed on CPU at init. End-to-end parity vs the CPU
  runner is exact for k=1..4 (`cargo test -p dory-core --features gpu
  --test gpu_program`). Benchmark with `dory-bench`; results depend on
  hardware and system load. Set `DORY_PROGRAM_TIMING=1` for per-section GPU
  timestamp diagnostics.
  Any external harness must warm up with one full token (including
  `logits_last`) before timing: first-use shader JIT/page-in costs ~0.6-1.4 s.

  The decode matmul kernel uses 4-way load unrolling for memory-level
  parallelism (+16% end-to-end at k=1 vs the scalar-load version; a
  double-buffered variant was measured and rejected as a regression).
  `bwbench` (`cargo build --release -p dory-cli --features gpu --bin bwbench`)
  measures CPU/GPU copy bandwidth and the kernel's effective weight-read
  bandwidth, useful for comparing kernel and program variants on your hardware.
- **INT4 weight quantization** (`--int4`, optional `--group-size N`, default
  128): symmetric per-group INT4 (Q4_0-style, 4.25 bits/weight at gs=128) for
  the large linear projections and `lm_head`; small tensors and 1D params stay
  BF16/f32. Dequantization is fused into a dedicated WGSL kernel
  (`DECODE_MATMUL_INT4_WGSL`) with a barrier-free fast path for aligned
  shapes. Benchmark with `dory-bench --int4`. Peak RSS drops from ~10.7 to
  ~7.0 GiB. INT4 GPU program matches the CPU
  INT4 runner exactly (cosine 1.0); INT4 vs BF16 tiny-fixture logits cosine
  ≈ 0.993 (expected quantization drift). Real-prompt A/B is mostly
  token-identical; long explanatory prompts at k=4 show mild quality drift
  (AWQ or mixed-precision sensitive layers are the follow-up).
- **NPU**: AMD XDNA hardware + `amdxdna` kernel driver are present
  (`/dev/accel/accel0`), but there is no Linux userspace runtime: AMD's pip
  index only offers Windows wheels for `onnxruntime-vitisai`. Linux NPU
  offload would require AMD's full Ryzen AI system installer (root/.deb).
- **GGUF loading is not implemented**; requesting it returns a typed
  `UnsupportedFormat` error. Safetensors is fully supported.
- Prefill materializes the full sequence workspace (roughly `n × 70K` floats
  for the 4B config); very long prefills should be paged in the future.
- Full 4B parity against NVIDIA's PyTorch model can be run by generating a
  fixture from the real checkpoint with `make_fixture.py` adapted to the full
  config (requires ~16 GB RAM for BF16 weights + f32 reference).

## Testing

```sh
cargo check --workspace
cargo test --workspace     # 36 tests, including PyTorch parity
cargo clippy --workspace --all-targets   # zero warnings
```

## Documentation

- [Handover](docs/HANDOVER.md) — architecture, build/bench commands, verified
  performance, active work, limitations, environment notes.
- [GPU backend](docs/GPU.md) — WGSL kernels, GpuProgram, bandwidth measurements.
- [INT4 quantization](docs/QUANTIZATION.md) — format, usage, parity, quality notes.

## License and community

Code is available under the [MIT License](LICENSE). Pretrained model weights are
not included and remain under their upstream license.

- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [Support](SUPPORT.md) · [Security](SECURITY.md)
- [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md)
