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
loom-port --gguf=model.gguf --platform=auto --output=model.loombc
loom-port --gguf=model.gguf --output-dir=package
```

`--platform=auto` selects a supported AMD GPU recipe. Use
`--platform=amdgpu:gfx11-generic` for an explicit offline export or
`--platform=amdgpu:gfx1151` for Strix Halo. Use `--check-control` with a local
GGUF and tokenizer to validate its chat template. Serve export bundles a
tokenizer from GGUF metadata when supported. Supply `--tokenizer=tokenizer.json`
to override it or to export a checkpoint with unsupported tokenizer metadata.
Checkpoints stay external.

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
and the TinyStories hardware smoke test. [Releasing](RELEASING.md) documents
manylinux wheel verification and PyPI Trusted Publishing.
