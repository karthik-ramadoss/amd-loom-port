<!-- Copyright 2026 AMD ROCm™ Software -->
<!-- SPDX-License-Identifier: MIT -->

# loom-port

The thin CLI for the reusable [native converter library](../../lib/docs/gguf-export.md).
That guide covers configuration inspection, numerical module export, Serve packages,
C++ API, supported capabilities and validation.

```sh
bazel build //tools/loom-port:loom-port
bazel-bin/tools/loom-port/loom-port \
  /path/to/model.gguf --configuration-output=/path/to/new-inspection
```

The primary checkpoint can also be passed as `--gguf=PATH`. Use
`--gguf-part=PATH` for each additional split member in order.

Use `--output=NEW_FILE` for a numerical module and `--output-dir=NEW_DIRECTORY`
for a Serve package. `--format=bc` is the default, and `--format=loom` writes
source. A wheel or Bazel build provides the native converter and its indexed
Loom asset bundle. Generated output and checkpoint weights stay external.
Use the [model inspector](../loom-model-inspect/README.md) for tensor and
metadata reporting.

Choose `--platform=amdgpu:gfx1100` for an explicit offline gfx1100 export,
`amdgpu:gfx1151` for Strix Halo, or `amdgpu:gfx11-generic` for the generic
recipe. The default `auto` falls back to the generic recipe when no AMD GPU
is accessible. `amdgpu:gfx1201` is a compiler target used during hardware
onboarding, not a maintained converter recipe. `--dflash=DRAFT.gguf` attaches a
compatible draft sidecar to a supported target; see the
[DFlash constraints](../../lib/docs/gguf-export.md#paired-dflash-export).

`--platform=spirv` selects the portable Vulkan backend and probes the visible
device for compatible cooperative-matrix prefill. Use
`spirv:vulkan1.3` for an explicit scalar fallback,
`spirv:vulkan1.3+coopmat` for cooperative projection prefill,
`spirv:vulkan1.3+coop-matrix` for cooperative MLA attention,
`spirv:vulkan1.3+coop-experts` for grouped-expert cooperative matrices, or
`spirv:vulkan1.3+coopmat+coop-experts` for cooperative prefill and grouped
experts. The explicit profiles require the corresponding device feature; they
do not silently qualify unsupported hardware. See the
[hardware contracts](../../lib/docs/hardware-support.md#portable-spir-v-and-vulkan)
for the portable provider boundary and SPIR-V invariants.

For GGUF files without an embedded chat template, pass
`--chat-template-file=PATH` with the matching `--tokenizer=JSON` when exporting a
Serve package, inspecting its configuration, or checking its text control.
The path supplies a local Jinja template and is mutually exclusive with
`--chat-template=NAME`. Use `--chat-template-fallback=PATH` to try the
selected template first and use an explicit local alternative only for an
unsupported-template diagnostic. A successful fallback emits a warning and is
identified in the package and check result.

## TinyStories GPU smoke

With a local Stories15M Q8_0 GGUF and its matching tokenizer, run

```sh
build_tools/test-tinystories-gpu.sh --gguf /path/to/stories15M-q8_0.gguf \
  --tokenizer /path/to/tokenizer.json
```

The script also accepts `TINYSTORIES_GGUF` and `TINYSTORIES_TOKENIZER`, and
defaults to an adjacent `tokenizer.json`. Use `--llama-server` to select
the reference binary. It exports a bytecode package,
compares greedy token IDs against llama.cpp on CPU and checks retained KV bytes
after resetting and replaying on the selected device. The hardware target is
manual. Use an exclusive GPU lease on a shared runner. Both model inputs must
already be present.

## Independent compilation checks

`loom-port MODEL.gguf --tokenizer=JSON --check-control` prepares and strictly compiles the
selected original text/control independently of architecture support, without
publishing a package. Numerical compilation remains the existing `--output` path.
Both accept `--check-result=NEW_JSON_FILE` for a version1 typed result: `compiled`,
`compilation_failed`, `input_unavailable`, `tooling_unavailable`, or `internal_error`.
The report includes a bounded diagnostic/truncation flag and selected template
name/hash where available. Exit0 plus `compiled` is required for a pass; missing
or contradictory reports are infrastructure errors, never inferred model failures.
Report and numerical output destinations must be new, task-owned paths.

## Operation benchmarks

From the checkout root, preview one core fixture with the task Python
environment and a private Bazel output base:

```sh
python -m tools.bench.loom_bench --output-base=/path/to/private-bazel \
  --suite=core --filter='^matrix_q4k_decode$' --dry-run
```

The [benchmark workflow](../../lib/docs/benchmarking.md) covers device selection,
fixture checks, cache modes and matched baseline comparisons.
