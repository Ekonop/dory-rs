# Contributing to dory-rs

Thanks for contributing! This project aims for numerical parity with the
reference model, memory safety, and measurable performance.

## Setup

```sh
git clone <your-fork>
cd dory-rs
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```

GPU tests require the `gpu` feature. On machines where the environment's
`LD_LIBRARY_PATH` conflicts with Vulkan, prefix GPU commands with
`env -u LD_LIBRARY_PATH`:

```sh
env -u LD_LIBRARY_PATH cargo test --workspace --features gpu
env -u LD_LIBRARY_PATH cargo clippy --workspace --all-targets --features gpu
```

## Development rules

- No `.unwrap()` or `.expect()` in library crates outside tests; use typed
  errors with `thiserror`.
- No heap allocations in the token-decode hot path after initialization.
- Document tensor shapes in comments.
- Keep `cargo clippy --workspace --all-targets` at zero warnings.
- Preserve numerical parity: run the PyTorch fixture parity test and
  `GpuProgram` vs CPU parity tests when changing forward-pass or GPU code.
- Do not commit model weights, datasets, or build artifacts (see `.gitignore`).

## Performance changes

If your PR changes decode performance, include:

- same-load A/B benchmark numbers using `dory-bench`
- the exact command, prompt, loop count, and token count
- generated-text comparison against the baseline

## Pull requests

- Describe the change and link related Issues.
- List tests run and their results.
- Update [docs/](docs/) when behavior, commands, or architecture change.
