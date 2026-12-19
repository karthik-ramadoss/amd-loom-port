# Library documentation

Loom Port reads supported GGUF model facts and links maintained Loom architecture
and numerical modules. C++ owns configuration, native linking and export; Loom
owns model sequencing, temporary storage and preparation records.

- [GGUF export](gguf-export.md) covers the public module and package builder,
  tokenizer and template selection, offline targets, and paired draft export.
- [Benchmarking](benchmarking.md) describes the zero-download hardware
  onboarding ladder, exact GGUF-header workloads, paired timings, and profiling.
- [Hardware implementation contracts](hardware-support.md) explain the AMDGPU
  and portable SPIR-V backends and how to qualify another device.
- [Component coverage](coverage.md) lists registered GGUF families, codecs,
  tokenizer profiles, numerical components, and qualification limits.
- [Examples](examples.md) shows Loomcxx imports and the independent F32
  embedding fixture.

`lib/architectures/{llama,qwen35,gemma3}` contains maintained model, preparation and
execution programs. `lib/jinja` owns the reusable parser, AST tools and compiler;
`lib/text/analysis` owns pure source-derived chat descriptions and selectors, and
`lib/text/serve` owns fixed-hook generation, optional native discovery and staged
text-control composition. `lib/jinja/native` provides optional template execution
over the strict native-link primitives in `lib/loom`. Loom Port keeps GGUF/token
preparation and package policy above these libraries;
`lib/text/generated_input` and `lib/text/output` own their neutral runtime helpers.
`lib/text/common` owns shared text helpers and `lib/serving` owns the shared greedy
request policy. Complete Qwen attention/GDN layers retain their internal FFNs.
`lib/programs/ffn` and `lib/kernels` own reusable numerical sequences and kernels;
model configuration selects existing qualified encoding/arithmetic policies.

Tests live with their implementation. Architecture tests cover complete command
roots, parameter identities, preparation records and packet/state behavior.
Kernel tests retain independent arithmetic/precision/guard expectations, active
rows and continuation. `lib/loom_port/testing` covers the public builder,
header-only GGUF facts, relocation and safe package publication. Prompt/decode
acceptance uses existing Loom Serve; it does not establish independent numerical
parity for every model.
