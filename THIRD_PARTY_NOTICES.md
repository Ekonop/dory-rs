# Third-Party Notices

This repository does not redistribute pretrained model weights. The Dory2 4B
weights and tokenizer are downloaded separately from Hugging Face
(`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`) and remain under their upstream
license.

## Parity test reference code

`crates/dory-core/tests/parity/dory2_model/` contains a copy of reference Dory2
modeling code used to generate the numerical-parity fixture. It originates from
the public `Daemonrat/Dory2-4B-SmolSwarm-LoRA` repository
(`dory2_model/modeling_dory2.py` and related files). That code remains under its
original upstream license and attribution; the MIT license of this repository
does not replace it.

## Small test fixtures

The tiny `.safetensors` fixtures under `crates/dory-core/tests/parity/fixtures/`
and `crates/dory-cli/tests/tiny_model/` are randomly generated test models created
for this project and are included so parity and end-to-end tests can run after
cloning.
