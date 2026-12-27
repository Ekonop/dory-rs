# Support

## Community support

- **Bug reports:** open a GitHub Issue using the bug report template.
- **Questions, ideas, and feature requests:** open a GitHub Discussion
  (enable Discussions in the repository settings) or a Feature request Issue.
- **Security vulnerabilities:** do **not** open a public Issue. See
  [SECURITY.md](SECURITY.md).

No paid or commercial support is offered yet; support is community-driven.

## Before asking for help

1. Read the documentation:
   - [Handover](docs/HANDOVER.md) — architecture, commands, limitations.
   - [GPU backend](docs/GPU.md) — kernels and on-device decode.
   - [INT4 quantization](docs/QUANTIZATION.md) — format and quality notes.
2. Search existing Issues and Discussions for duplicates.
3. Include in your report:
   - dory-rs commit or release version
   - hardware, GPU driver/Mesa version, and OS
   - exact command or request payload
   - expected vs actual behavior and relevant logs

## Model weights and third-party code

Pretrained model weights are **not** included in this repository. They are
downloaded separately from Hugging Face and remain under the upstream model
license. The MIT license in [LICENSE](LICENSE) applies to this repository's
code, not to model weights or third-party reference implementations.
