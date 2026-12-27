# GPU backend and on-device decode

Feature flag: `gpu` (wgpu 22.1, WGSL). CPU remains the default path.

## Kernels in `dory-kernels/src/gpu.rs`

- BF16/f32 decode matmul (`DECODE_MATMUL_WGSL`), with 4× load unrolling for
  memory-level parallelism. A double-buffered variant was measured and rejected
  as a regression (halved occupancy).
- INT4 decode matmul (`DECODE_MATMUL_INT4_WGSL`), fused dequantize + matmul,
  with a barrier-free fast path for aligned `group_size=128` shapes.
- RMSNorm, grouped RMSNorm, L2 norm rows.
- GQA attention scores + weighted aggregation (head_dim ≤ 128; scores are
  materialized, not flash attention).
- Sequential gated delta rule for GDP decode; q/k are indexed by key head
  `h = gm / ng`, with `q_last_only` / `decay_first_only` flags.
- Depthwise causal conv1d decode with carried history.
- Elementwise op-enum kernels (silu, relu2, sigmoid, softplus, residual/state
  mixes, etc.).

Every kernel has a CPU parity test:

```sh
env -u LD_LIBRARY_PATH cargo test -p dory-kernels --features gpu
```

## GpuProgram

`crates/dory-core/src/gpu_program.rs` records a whole token forward (prelude +
k recurrent loops + coda) into a single wgpu compute pass. Activations, KV
cache, and GDP states live in device buffers; only result data is read back.
Loop-conditioning constants are precomputed on CPU at init and uploaded once.

End-to-end parity test:

```sh
env -u LD_LIBRARY_PATH cargo test -p dory-core --features gpu --test gpu_program
```

Diagnostics: `DORY_PROGRAM_TIMING=1` enables per-section GPU timestamps and
CPU record/submit/map timings. It adds diagnostic passes, so absolute numbers
are inflated; use it for relative section costs.

## Bandwidth measurements

`bwbench` measures CPU memcpy/triad, GPU fill/copy, and the isolated decode
matmul weight-read bandwidth. On this APU:

- GPU copy/fill roof: ~36 GB/s (single-channel DDR5-5600).
- Isolated BF16 matmul after unrolling: ~25.6 GB/s.
- Full BF16 program before INT4: ~16.6 GB/s effective; decoder layers lag
  `lm_head` because of dispatch count and small ops.

## Harness warning

Any external benchmark must warm up with one full token, including
`logits_last`, before timing. First-use shader JIT and CPU page-in can cost
~0.6–1.4 s and otherwise pollute short measurements.
