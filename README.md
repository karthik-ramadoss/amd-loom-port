# Loom Port v0.2.0

![Loom Port](docs/assets/loom-port.png)

Loom Port converts supported local GGUF checkpoints into Loom source, bytecode,
and model packages for Loom Serve. The v0.2.0 converter and inspector are native
C++ tools built with Bazel and the pinned HRX compiler.

The previous Python release is available at the [v0.1.0 tag](https://github.com/loom-fun/loom-port/tree/v0.1.0)
and through `pip install loom-port==0.1.0`. See the [migration guide](CHANGELOG.md)
for breaking CLI changes and the upgrade path.

## Install and use

The Linux x86-64 release wheel bundles both native tools and their Loom assets.
Once v0.2.0 is published, install it into your Python environment:

```sh
pip install loom-port
loom-port --version
loom-model-inspect --version
loom-model-inspect --gguf=model.gguf
loom-port model.gguf --platform=auto --output=model.loombc
loom-port model.gguf --output-dir=package
```

The default `--platform=auto` chooses a recipe from the visible AMD GPU and
uses the generic gfx11 recipe on offline hosts. Select
`amdgpu:gfx11-generic`, `amdgpu:gfx1100`, or `amdgpu:gfx1151` explicitly
for reproducible AMD exports. Select `--platform=spirv` for the portable Vulkan
backend; it uses cooperative-matrix prefill when the visible device supports
the required row and otherwise keeps the portable fallback. Serve packages
include a validated tokenizer. Supply
`--tokenizer=tokenizer.json` when the checkpoint needs an external tokenizer.
Use `--check-control` with a local GGUF and tokenizer to validate text control
independently. Checkpoint weights stay external.

The converter supports dense, routed MoE, latent-attention, and recurrent
decoders, with tensor-role checks for mixed GGML formats including low-bit
weights. See the [registered architectures and encodings](lib/docs/coverage.md#gguf-export-coverage)
for scope and qualification boundaries. The Linux wheel stores its indexed
Loom products in a single Zstandard-compressed asset bundle.

See the [GGUF export guide](lib/docs/gguf-export.md), the
[model inspector guide](tools/loom-model-inspect/README.md), and
[component coverage](lib/docs/coverage.md).

## Build and test

Use the Bazel version pinned in `.bazelversion`.

```sh
bazel build -c opt --features=-thin_lto //:native
bazel test -c opt --features=-thin_lto --test_tag_filters=-gpu,-amdgpu,-manual //...
```

The [build guide](build_tools/README.md) covers formatting, the standalone suite,
and the TinyStories hardware smoke test. Use synthetic fixtures or geometry
from a local GGUF header with the
[four-tier hardware onboarding runner](lib/docs/benchmarking.md#hardware-onboarding-ladder).
Its primitive, operation, and layer tiers need no model weights; the model tier
is the separate end-to-end qualification step.
The [release guide](RELEASING.md) documents manylinux wheel verification and
PyPI Trusted Publishing.
