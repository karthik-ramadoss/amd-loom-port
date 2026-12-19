# Hardware implementation contracts and bring-up

Loom Port has two maintained backend families: native AMDGPU recipes and the
portable SPIR-V/Vulkan recipes. Each selects concrete targets and numerical
products through the [platform mapping](../loom_port/platforms.cc) and native
linker. This is a generation choice; Loom Serve separately selects a physical
device. Another device may reuse an implementation only after satisfying its
contracts. Source reuse or successful compilation alone does not qualify that
device.

| Selector | Intended boundary |
| --- | --- |
| `amdgpu:gfx11-generic` | Reusable gfx11 implementation and offline AMD fallback |
| `amdgpu:gfx1100` | Explicit RDNA3 desktop recipe |
| `amdgpu:gfx1151` | Strix Halo recipe with tuned products and early bindings |
| `spirv` | Vulkan discovery, choosing compatible cooperative prefill when available |
| `spirv:vulkan1.3` | Deterministic portable scalar/vector fallback |
| `spirv:vulkan1.3+coopmat` | Portable projection cooperative-matrix profile |
| `spirv:vulkan1.3+coop-matrix` | Portable MLA-attention cooperative-matrix profile |
| `spirv:vulkan1.3+coop-experts` | Portable grouped-expert cooperative-matrix profile |
| `spirv:vulkan1.3+coopmat+coop-experts` | Cooperative prefill and grouped experts |

`amdgpu:gfx1201` is accepted by the benchmark onboarding path as a compiler
target. It is not a registered converter recipe until its providers and model
coverage are qualified.

## Portable SPIR-V and Vulkan

Backend-neutral projection, attention, normalization, routed-expert and
recurrent implementations live under `lib/platforms/portable`; SPIR-V target
resources live under `lib/platforms/spirv`. Portable sources also compile for
`amdgpu:gfx1151`, which catches accidental backend-specific instructions.
Offline tests compile the same provider closure for
`spirv:vulkan1.3+bda+subgroup32+reductions+hal`, run `spirv-val`, and compile
the AMDGPU target. A live Vulkan pass remains a separate device qualification.

Portable cooperative-matrix code obeys the `SPIRV/043` opaque-fragment rule:
operands are staged into 16-byte-aligned workgroup memory, synchronized, and
loaded through fragment operations. Code must not construct fragments from
per-lane registers. Portable kernels also avoid `OpFmaKHR`, AMDGPU-only
instructions and native BF16 requirements, use structured control flow, and
query `target.subgroup.size` instead of assuming wave32 or wave64. These are
lowering contracts, not optional tuning conventions.

The portable projection decoder supports F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
Q8_0, Q4_K, Q5_K and Q6_K. The scalar grouped-expert fallback supports Q4_K
and Q6_K; the cooperative expert profile also supports Q8_0. The shared
products cover ordinary and latent attention, RoPE,
normalization, GDN, KDA, Mamba and short convolution. This inventory describes
implemented provider paths; model admission and end-to-end qualification remain
the narrower contracts in [component coverage](coverage.md).

Model/GGUF configuration, pipeline sequencing, matrix/QKV/FFN composition,
preparation, allocation arithmetic, codecs and ordinary activation math stay
shared. Selected implementations own actual instruction/fragment/lane layouts
and staging schedules. A constant thread or tile count is not, by itself, a
reason to copy its surrounding algorithm into a GPU-specific directory.

## Requirements and their owners

| Contract | Owner and reuse boundary |
| --- | --- |
| Matrix row alignment | The selected [scaled-F16 product](../platforms/amdgpu/gfx11/projection/BUILD.bazel) defines `llm.platform.projection.scaled_f16.row_alignment`, currently 64. Shared [output-row rounding](../programs/projection/matrix.loom) consumes it for allocation and preparation. Actual leaf row/column legality still applies. |
| Attention launch shape | The selected [H256 schedule configuration](../platforms/amdgpu/gfx11/attention_h256_config.loom) defines `llm.platform.attention.h256.query_tile_rows` and `workgroup_size`, currently 16 and 256. Shared dense/span wrappers consume these facts; the current body retains its wave64 fragment/lane contract. |
| Matrix/attention device schedule | [Projection](../platforms/amdgpu/gfx11/projection) and [H256 attention](../platforms/amdgpu/gfx11/attention_h256_schedule.loom) own their actual MMA fragments, lane mapping, LDS staging and numerical traversal. A different instruction/layout strategy can require a different body; compatible targets need not duplicate one. |
| Fixed-width arithmetic | The [compatibility dot reduction](../kernels/projection/qk_mmvq_compat.loom) specifies an ordered 32-lane summation tree. Preserve that numerical algorithm and target requirement; substituting the current wave width changes the arithmetic. |
| Reusable workgroup code | Canonical dot helpers, normalization, GDN, elementwise kernels and Q8 packing include reusable algorithms. Some use target subgroup width; others use workgroup reductions/barriers. Verify their actual launch, lowering and numerical requirements on a new target before copying or retargeting them. |
| Encoded data layout | Q4/Q6 block sizes, byte strides, packing and rounding are format/numerical facts. Keep [codecs](../kernels/projection/f16_staging.loom) shared rather than treating those constants as backend tuning parameters. |

Backend facts are ordinary linked Loom configuration, supplied by the selected
product before specialization/compilation. They are not GGUF values, per-model
defaults, runtime device arguments or arbitrary command-line tuning knobs.
Missing or incompatible definitions must fail native materialization rather
than silently choosing another layout. The existing
[linked-configuration tests](../loom_port/testing/BUILD.bazel) exercise
real shared consumers, allocation/launch consistency, missing/invalid facts,
SOURCE/bytecode reload and final request compilation.

Performance choices are distinct from legality. For example, the current
short-row matrix cutoff of 16 is a shared routing heuristic. Changing a cutoff,
unroll factor or staging policy requires numerical and performance evidence;
the GPU's name does not justify a different value. Expose a linked parameter
only when a real shared consumer needs it, and preserve coherent requirements
between the producer, preparation, allocation and selected kernel.

## Selecting generation and execution independently

The converter's `--platform` selects a generation recipe. Loom Serve's
`--device` selects where a generated package runs. The
[hardware smoke test](../../build_tools/README.md#tinystories-hardware-smoke)
checks a generated TinyStories package against llama.cpp and verifies KV reset.

For development builds, `--config=spirv` enables the Vulkan HAL driver and
SPIR-V compiler/emission alongside AMDGPU and VM. `--config=spirv-opt` adds the
optimized, ThinLTO-disabled settings used by offline validation and the SPIR-V
benchmark path. These Bazel presets select build capabilities; they do not pick
a converter platform or runtime device.

## Hardware onboarding ladder

`loom-bench` provides four deliberately separate tiers:

1. `--tier=primitives` checks bounded kernels and packing rules.
2. `--tier=ops` checks composed production operations for an architecture pack.
3. `--tier=layer` links and runs one reduced-vocabulary decoder layer.
4. `--tier=model` delegates to `model-bench` for checkpoint-level validation.

The first three tiers synthesize operands from `tools/bench/packs.json` and
never download weights. The catalog stores pinned, header-derived architecture
facts, unique layer geometries, tensor codec/extents and multiplicities. Its
separate model entries contain optional pinned checkpoint identities and raw
prompt IDs for tier 4; downloads occur only when tier 4 is explicitly given
`--fetch`.

Start new silicon with an explicit platform/device pair and list or dry-run the
plan before execution:

```sh
loom-bench --tier=primitives --platform=amdgpu:gfx1100 --device=amdgpu://0 --list
loom-bench --tier=ops --arch=qwen35-0.8b --platform=amdgpu:gfx1201 \
  --device=amdgpu://0 --dry-run
loom-bench --tier=layer --arch=llama --platform=spirv --device=vulkan --dry-run
```

Use `--sweep-bindings=GROUP` at the primitive or operation tier to toggle a
named `early_bindings` group from `platforms.cc`. The sweeper applies only
capacity-compatible entries and reports interleaved ABABA medians. This finds
schedule decisions without adding device-name branches to shared programs.
After correctness and offline compilation, progress from fixed synthetic work
to layer timing and only then to matched model throughput. Keep cache-hot and
cache-displaced results distinct.

## Bringing up a real device

1. Establish the actual compiler/runtime target profile, wave/fragment support
   and resource limits. Match them to the selected concrete
   target requirements for [AMDGPU](../platforms/amdgpu/gfx11/targets.loom) or
   [SPIR-V](../platforms/spirv/targets.loom). Register a new
   recipe only with an actual implementation; changing a selector string does
   not provide missing instructions or schedules.
2. Run the zero-download primitive, operation and layer tiers using the exact
   production providers. Inspect the selected implementation and upstream
   compile evidence described in the [benchmarking workflow](benchmarking.md).
   Record static launch rows, physical
   capacity and runtime active rows separately. Compile reports are diagnostic
   evidence, not an execution ABI or proof of physical execution.
3. Reuse existing SOURCE/bytecode component tests with independent numerical
   references, full/tail/inactive cases and memory guards. Then qualify complete
   blocks, dependent decode/cache state, and the actual generated package on the
   device. Keep missing assets and unsupported cases explicit.
4. Use a maintained local fixture for bounded serving lifecycle checks.
   Measure fixed-work kernel/block and model prefill/decode/request throughput
   separately, retaining before/after values and variability. A component gain
   or compilation pass does not establish a model throughput gain.
5. Update the affected [coverage entries](coverage.md), provider/association tests
   and operation-owned workload scenarios alongside source changes. Keep exact
   input, ABI/grid and state expectations strict; a genuinely different
   implementation needs matching authored cases rather than relaxed checks.
   Retain compact evidence, release owned services/GPU leases and remove
   disposable outputs.

This guide is a family-level contract map, not a second kernel registry. Source,
BUILD ownership and executable tests remain authoritative. No additional GPU
family or backend is qualified by this documentation.
