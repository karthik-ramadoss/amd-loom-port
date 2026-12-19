<!-- Copyright 2026 AMD ROCm™ Software
     SPDX-License-Identifier: MIT -->

# Benchmark and optimize authored workloads

For a kernel, numerical sequence, or model performance change, choose an explicit
semantic boundary and oracle, then use upstream Loom tools to check, measure, and
inspect that workload. Ordinary GGUF/module/package generation remains with
[the model builder](gguf-export.md).

See [hardware implementation contracts](hardware-support.md) for the separation of
generation requirements, physical-device qualification and runtime smoke checks.

## Hardware onboarding ladder

Use the tiered runner before downloading or exporting a model:

```sh
loom-bench --tier=primitives --platform=spirv --device=vulkan --filter=silu --dry-run
loom-bench --tier=ops --arch=qwen35-0.8b --platform=amdgpu:gfx1100 \
  --device=amdgpu://0 --dry-run
loom-bench --tier=layer --arch=llama --platform=amdgpu:gfx1151 \
  --device=amdgpu://0 --cache-mode=hot --jsonl=layer.jsonl
loom-bench --tier=model --dry-run -- --model stories15m
```

`primitives` checks isolated arithmetic and packing, `ops` uses composed
production-routed operations, `layer` executes a reduced-vocabulary decoder
layer, and `model` delegates to `model-bench`. The first three tiers use
deterministic synthetic operands and report `download_bytes: 0`. Use `--list`
to inspect available cases and `--dry-run` to emit the machine-readable plan.
Unsupported geometry remains visible with a reason; it is never replaced with
an approximate shape.

[`tools/bench/packs.json`](../../tools/bench/packs.json) is the versioned shape
catalog. Architecture entries contain pinned GGUF-header provenance, shared
parameters, unique layer profiles, tensor codecs/extents, and layer
multiplicities. Model entries separately identify optional tier-4 checkpoints
and raw prompt IDs. Reading architecture packs has no weight-download side
effects; model downloads require the explicit tier-4 `--fetch` flag.

Platform, runtime device, and optional compiler target are independent. Use
`--platform=spirv --device=vulkan` for Vulkan; use the full offline target
`spirv:vulkan1.3+bda+subgroup32+reductions+hal` only when an explicit
`--target` is needed. Use `--platform=amdgpu:gfx1100` or
`amdgpu:gfx1201` during silicon bring-up and `amdgpu:gfx1151` for the tuned
Strix Halo profile. The gfx1201 benchmark target is not a maintained converter
recipe.

Named schedule groups come from `early_bindings` in `platforms.cc`:

```sh
loom-bench --tier=ops --arch=llama --platform=amdgpu:gfx1151 \
  --device=amdgpu://0 --filter=attn_q \
  --sweep-bindings=gfx11_projection_tiles
```

The sweeper toggles only bindings whose capacity predicate matches the case and
reports interleaved ABABA medians. Individual binding names are also accepted.
Use this to qualify a schedule decision before making it part of a platform
profile.

`--config=spirv` is the canonical Bazel backend preset. Use
`--config=spirv-opt` for optimized offline validation with ThinLTO disabled;
the SPIR-V benchmark resolver uses the same preset so local and CI actions share
cache keys. A read-only native tool snapshot may be selected with
`--tools-dir=PATH` or `LOOM_BENCH_TOOLS_DIR`; explicit per-tool paths take
precedence, and fixture targets still resolve through Bazel.

## Operation benchmark runner

Run `python -m tools.bench.loom_bench` from the checkout root with the pinned
tools and a private Bazel output base. Use `--suite=core` for composed
projection/QKV, FFN, attention, MoE, MLA and SSM cases, `--suite=lowbit` for
low-bit projection subjects, `--suite=routed` for routed-expert cases, or
`--suite=long-attention` for long-context attention. `--filter` selects case names by regex in suite mode. The cases use
deterministic synthetic inputs and require no model downloads.

```bash
bench=( python -m tools.bench.loom_bench
        --output-base="$bench_state/bazel" --platform=amdgpu:gfx1151
        --device=amdgpu://0 )
"${bench[@]}" --suite=core --filter='^matrix_q4k_decode$' --dry-run
"${bench[@]}" --suite=core --filter='^matrix_q4k_decode$' --cache-mode=hot \
  --check --run-under="$gpu_lease_wrapper" --jsonl="$bench_state/core.jsonl"
```

`--platform` selects the provider profile, `--device` selects the HAL device,
and `--target` optionally overrides the compiler target. The legacy
`--runtime-device` spelling remains accepted. Supply the site's exclusive GPU
wrapper with `--run-under`; only native access checks and timing commands use it. Use
`--bazel` if the pinned launcher is outside `PATH`. Paths to pinned binaries
can be provided via `--loom-benchmark`, `--loom-test` and
`--loom-model-inspect`. Override `--peak-tflops` and `--peak-gbps` for device
utilization estimates on other hardware.

For repeated full-model development runs, `model-bench` accepts
`--reference-cache-dir=PATH` or `LOOM_BENCH_REF_CACHE`. A hit reuses both
verified llama.cpp bookend windows only when checkpoint bytes, prompt,
workload, capacities, backend, server bytes, and reference flags match. The
JSONL row records `reference_cached` and the cache key. Use
`--refresh-reference-cache` to replace successful entries; omit the cache for
final live-bracketed scorecards.

`--check` requires nonempty, passing SOURCE and bytecode access-sanitizer
trials before timing the candidate. Every timed run enables scenario
correctness. Report p50 and p90 and keep the selected kernel and device
with the results. Cache-hot uses one input ring entry; displaced uses an
input ring with a minimum budget of 67,108,865 bytes. `--cache-mode=both`
keeps those measurements separate. Confirm memory residency independently
when making DRAM-bandwidth claims.

### Derive exact cases from a GGUF header

```bash
"${bench[@]}" --from-gguf-header=/path/to/model.gguf --dry-run
"${bench[@]}" --from-gguf-header=/path/to/model.gguf --check \
  --run-under="$gpu_lease_wrapper" --jsonl="$bench_state/header-cases.jsonl"
```

The inspector reads tensor metadata, including split members when present.
The runner derives operation shapes, codecs and multiplicities, generates
synthetic fixtures, and links eligible cases against production providers.
It retains unsupported rows with a reason. Header mode uses substring
matching on the operation key for `--filter`. Use suite mode for `--compare-ref` and `--baseline`. Exact-case latency and
multiplicity-weighted estimates help triage hotspots. Measure model latency
with a separate end-to-end run.

### Compare implementations with ABABA

Run a matching A/A control with an unchanged checkout and its ref to establish
variance. Then keep the fixture and device settings fixed on the candidate.

```bash
"${bench[@]}" --filter='^matrix_q8_prefill_m512_k288_n768$' --cache-mode=hot \
  --check --compare-ref=origin/main --interleave=ABABA \
  --run-under="$gpu_lease_wrapper" --jsonl="$bench_state/ababa.jsonl"
```

The runner builds modules for A from a temporary Git archive of the reference
with the benchmark fixtures overlaid. B comes from the current checkout.
The outcome uses the median of B's run-level p50 and p90 and reports the
median A p50 divided by the median B p50 as the speedup. The JSONL preserves
each arm's timing and kernel identity. Compare the gain with A/A spread and
use a separate profiling run to attribute it. Keep builds, inputs and evidence
outside the checkout.

## 1. Match tools and choose the boundary

Use the HRX revision pinned in `MODULE.bazel` for fixture generation, execution,
and report inspection. Keep HRX immutable: adapt the workload/Loom Port or select an
existing published revision through normal pin review, and record upstream
capability gaps. Record the Loom Port revision/diff, HRX revision, tool
identities, target/device, input recipe, and measurement policy in the external
workspace. Keep build state, results, and model/NPY inputs outside the checkout;
use the task's isolated venv for Python development tools.

`loom-test`, `loom-benchmark`, and `loom-compile-report` are upstream development
tools supplied by the pinned HRX dependency. Obtain a matching
[Loom development installation](https://rocm.github.io/hrx-system/loom/getting-started/acquiring-loom/)
or build their targets through this checkout's pinned `@hrx_system` dependency.
Check each tool's `--help` before using the flags below. An unavailable capability
is a tooling blocker to record before choosing another route.

Name what the score includes: one kernel, preparation plus projection, a layer,
or an application request. Include necessary packing, copies, resets, and
synchronization equally in competing implementations. For model claims, prove
the implementation and launch shape actually selected by that model. Preserve
indirect dispatch and control flow by executing the authored subject. Compile
reports provide diagnostic evidence, not an execution ABI to reconstruct.

**Ready:** the workload, target, state/reset behavior, and performance boundary
are explicit, and matching tools are available.

## 2. Reuse an operation-owned scenario and oracle

[The gated FFN fixture](../programs/ffn/testing/gated_fixtures.py) provides
`paired_q4_r1_c1_k256_n256_{baseline,fused}` scenarios and benchmark declarations.
They compare two implementations of Q4 gate/up projection plus SwiGLU, including
activation packing. Expected values come from independent logical anchors in
[fixture_helpers.py](../kernels/qwen/testing/common/fixture_helpers.py).
The scenarios check output/guards and unchanged input/weight storage. A separate
GPU parity scenario supplements the independent oracle. This synthetic fixture
needs no GGUF or saved activations and proves only its authored shape/numerics.

From the repository root, set `BENCHMARK_RUN_DIR` to a new absolute external
directory and put matching Loom tools on `PATH`. Build the existing merged module:

```bash
set -euo pipefail
: "${BENCHMARK_RUN_DIR:?Set a new absolute directory outside the checkout}"
mkdir "$BENCHMARK_RUN_DIR"
bazel --output_base="$BENCHMARK_RUN_DIR/bazel" build --config=opt \
  //lib/programs/ffn/testing:gated_text
fixture="$(bazel --output_base="$BENCHMARK_RUN_DIR/bazel" info --config=opt bazel-bin)/lib/programs/ffn/testing/gated_text.loom"

loom-benchmark "$fixture" \
  --benchmark=@bench_paired_q4_r1_c1_k256_n256_fused \
  --dry-run --output="$BENCHMARK_RUN_DIR/plan.json"
```

The [BUILD target](../programs/ffn/testing/BUILD.bazel) merges the fixture with
production providers. A dry run checks selection and planning; it neither
compiles the candidate nor proves correctness. Extend operation-owned checks
with deterministic nonuniform inputs, real packed-format semantics, aliases,
guards, and tolerances. Prefer a small independent scalar or VM reference;
an optimized reference backend can separately own performance.

**Ready:** the plan selects the intended benchmark and the oracle/expectations
cover the changed operation, including its state and memory boundaries.

## 3. Require correctness before timing

Run both concrete scenarios on compatible gfx11 hardware:

```bash
for route in baseline fused; do
  loom-test "$fixture" \
    --case="@paired_q4_r1_c1_k256_n256_$route" \
    --device=amdgpu --target=amdgpu:gfx11-generic \
    --sanitizer=access >"$BENCHMARK_RUN_DIR/$route.correctness.json"
done
```

Inspect reports and exit status: every selected trial must execute and pass,
with no unexpected skip or planning issue. Access sanitization checks the
physical memory envelope; the authored oracle checks the mathematics.
`check.compare` uses independent target/oracle storage from the same recipe;
`check.invoke` is target-only. The normal HAL/VM differential checks a resultless
subject through mutable post-state. Choose a reference that compiles under its
profile; arbitrary GPU code is not automatically a VM/x86 oracle.

**Ready:** all intended checks pass on the exact candidate to be measured.

## 4. Measure matching work and data reuse

Scenario benchmarks default to unchecked target-only execution. Enable their
authored correctness checks explicitly for a checked measurement. This comparison
selects one trial and a deliberate cache-hot reuse policy:

```bash
loom-benchmark "$fixture" \
  --compare=@bench_paired_q4_r1_c1_k256_n256_baseline,@bench_paired_q4_r1_c1_k256_n256_fused \
  --sample=0 --device=amdgpu --target=amdgpu:gfx11-generic \
  --scenario-correctness=true --measure=dispatch_complete \
  --batch-size=64 --input-ring-count=1 \
  --interleave=ABABA --repetitions=2 \
  --output-format=jsonl --output="$BENCHMARK_RUN_DIR/comparison.jsonl"
```

`dispatch_complete` measures host submission through queue completion, normalized
per logical operation. Scenario setup, oracle execution, comparisons, and readback
are outside timing. Use optimized tools without sanitizers for performance and
coordinate exclusive device use. Keep cache-hot, streaming, and model-resident
claims separate: ring count 1 does not model a full model's weight reuse. For
streaming experiments use matched `--input-ring-min-bytes` policies and inspect
effective ring/byte counts. Retain dispatch count, batching, reset costs,
warnings, and variation with scores. Noisy evidence stays inconclusive;
a microbenchmark gain alone does not establish model throughput.

**Ready:** both candidates use equivalent inputs/reuse policies, correctness is
recorded, and timing evidence supports the stated boundary.

## 5. Explain results with separate profile and compile evidence

Collect a separate diagnostic run for one candidate:

```bash
loom-benchmark "$fixture" \
  --benchmark=@bench_paired_q4_r1_c1_k256_n256_fused \
  --sample=0 --device=amdgpu --target=amdgpu:gfx11-generic \
  --scenario-correctness=true --measure=dispatch_complete \
  --batch-size=64 --input-ring-count=1 --profile-final-batch=true \
  --compile-report=details --artifact-bundle-policy=debug \
  --artifact-bundle-dir="$BENCHMARK_RUN_DIR/profile.bundle" \
  --output="$BENCHMARK_RUN_DIR/profile.json"

for report in "$BENCHMARK_RUN_DIR/profile.bundle"/compile_reports/*; do
  loom-compile-report show "$report"
done
```

HAL profiling performs a separate instrumented replay after scoring. Dispatch
timestamps, counters, and traces depend on target support and retained metadata;
check completeness and perturbation warnings. Its device time cannot be
subtracted from the ordinary run's host score. Compile reports explain emitted
code, register/memory use, and compiler decisions. Command-program reports are
available in published HRX `a18539632138e7094efda6732a10763f3dfcd90a`; an older SDK
may provide kernel reports only. Indirect launches retain count-buffer references
and static branch evidence does not identify an executed path. Read reports with
their producing tool version; use `diff` under its explicit identity contract.

Keep compact source/tool/workload identities, exact commands, numerical results,
score policies, warnings, and relevant report observations in the external
workspace. Preserve failed trial configuration/ordinal/entropy for replay.
Then stop task-owned build services and remove disposable builds/venvs/exports
and redundant output. Preserve immutable model inputs and other agents' services.

**Complete:** the numerical/performance claim has reproducible evidence, or its
concrete blocker/inconclusive measurement is recorded without a gain claim.

## NPY and capture limits

Use `check.file.read.npy` for exact external fixtures and explicit expectations
for golden comparisons. `check.case` supports `check.file.write.npy` with
`always`/`on_failure` and an explicit `loom-test --file-output-root`; writes are
evidence, not an oracle. Current `check.scenario` planning rejects those writes;
large-buffer streaming capture is unavailable through that interface. Prefer
compact generated inputs and differential oracles. Automated PGO/capture-to-
scenario generation is future work, not a prerequisite for this workflow.

For larger ports, follow the upstream
[GGML/llama.cpp oracle workflow](https://rocm.github.io/hrx-system/loom/workflows/oracles/ggml-llama-cpp/)
for physical GGUF contracts, selected-backend evidence, semantic boundaries and
matched reuse. Tool details remain upstream:
[correctness](https://rocm.github.io/hrx-system/loom/workflows/test-correctness/),
[benchmarking](https://rocm.github.io/hrx-system/loom/workflows/benchmark/),
[result interpretation](https://rocm.github.io/hrx-system/loom/workflows/benchmark-results/),
and [compile reports](https://rocm.github.io/hrx-system/loom/workflows/compile-reports/).

## Matrix integration coverage

Use `//lib/programs/projection/testing/matrix:integration_iq_full` for the broad
IQ matrix correctness batch. It selects bytecode checks for
`iq4_nl`, `iq3_s`, `q3k`, `canonical`, `shared_preparation` and `policy_qkv`.
The first three full fixtures contain their respective tiny cases, so do not
also select those three tiny test targets in this batch. All tiny-only developer
targets remain available; `classic_tiny` has a distinct direct-kernel provider
and is not covered by this omission rule.

`//lib/programs/projection/testing/matrix:integration_iq_full_modules` builds
the corresponding twelve SOURCE and bytecode modules. The SOURCE checks are
available by explicit label. Before hardware execution, expand the test suite
with the same source and configured Bazel wrapper outside the device lease:

```bash
bazel query 'tests(//lib/programs/projection/testing/matrix:integration_iq_full)'
```

Require exact equality with the six concrete
`<family>_bc_test_execute_amd_gpu_hardware_test` labels, and verify their
hardware resource metadata. Stop on missing, extra or nonhardware members;
never silently filter future suite members. Build the selected products before
taking the shared GPU lease and preserve all scenario, trial and expectation
checks under that lease.

The matrix families share one ordered SOURCE/bytecode provider pair. Legacy
`<family>_provider_<text|bc>` labels still produce their original basenames as
byte-for-byte copies for runfile consumers. Provider sharing changes build
work, not fixture contents, numerical policies or assertions. Measure build
and execution time separately using the same source, pin, configuration and
inputs; reduced action or module counts alone do not prove a speedup.

## Projection preparation subjects

`//lib/programs/projection/testing/matrix:preparation_subjects_{text,bc}_test`
checks current canonical-Q8, compatible-Q8 and scaled-F16 preparation. The
operation-owned generator exposes whole packet bytes (codes, F16 scale and sum),
scaled-F16 factors and half values, input/count preservation and allocation guards.
Canonical subjects include active-prefix definition and required width padding;
compatible inactive packets retain their initial bytes. The dyadic Q8 anchors
avoid native-reciprocal rounding boundaries; MMQ's original-value sum is checked
separately from the scaled integer sum. These are bounded numerical witnesses,
not a CPU emulation of arbitrary native reciprocal results.

Build the corresponding `_test_module` products and select these authored
benchmarks with the native tool and checked timing options above:

| Policy | Preparation only | Preparation plus Q4 product |
| --- | --- | --- |
| Canonical Q8 | `bench_prepare_canonical_c17_a17_k256_o0_dynamic` | append `_q12_complete` |
| Compatible Q8 | `bench_prepare_compatible_c17_a9_k256_o0_dynamic` | append `_q12_complete` |
| Scaled F16 | `bench_prepare_scaled_c17_p64_a17_k256` | append `_q12_complete` |

The complete controls consume the same prepared buffers and independently check
the Q4/Q6 product. Separate count-1/count-3 controls exercise compatible MMVQ;
fixed-count benchmarks include `_o2_fixed` and ignore the poisoned dynamic count.
Use compiler/native diagnostics to substantiate reciprocal-policy selection.
`preparation_{text,bc}_test` retains the earlier scaled-F16 anchors with separately
linked providers. Existing `canonical`, `canonical_tail`, `shared_preparation`
and `policy_qkv` tests provide composition, QKV sharing and F32/F16/BF16 bypass
controls. The policy-QKV generator also publishes matched mixed-bank and raw-only
benchmarks; raw-only callers do not allocate a packed bank.

Benchmark scenario generation, one-time buffer allocation/materialization and
compilation are setup, outside dispatch-complete timing. Required prefix, tail
padding, preparation and product dispatches stay inside their authored cuts;
there is no overhead subtraction. These subjects overwrite every defined output
on each invocation; compatible inactive storage remains unchanged, so no reset
kernel is required. Observe the prepared buffers even in complete controls. A
preparation-only score excludes the product, and these component measurements
make no model-route selection, model-throughput or optimization-gain claim.

## Dense small-row and matrix counterparts

`//lib/programs/projection/testing/matrix:dense_small_row_{text,bc}_test`
executes ordinary Q4_K/Q6_K products at actual configured/launched row counts
1, 4, 8 and 16, with partial logical counts, channel tails and non-power-of-two
K-block counts. Both canonical and compatible Q8 packets are directly checked.
The matching 17-row, 64-physical-row scaled-F16 products use the same logical
input recipe and weight-bank rule; Q8 and F16 have separate numerical expectations.
A Q4 zero-logical-weight channel isolates MMQ's original-value sum correction.
These are bounded component baselines, not full model or reference-bit-parity tests.

The gate/up subjects preserve independent ordered Q4/Q6 tags. The public packed
wrapper fuses canonical Q4/Q4 only at one launched row and K <= 1024; other
admitted cases retain their separate-product/SwiGLU composition. The public
`gated_matrix` caller retains a separate small-row composition even at one row.
Compatible fused gate/up requires the existing 128-row K3072/N8192 tuple; these
subjects do not invent a small-row compatible fused variant. Likewise, the
reference's r1/t4/t8/t16 names do not imply four equivalent Loom Port schedules.
`matrix` and compatible `policy_rows` caller controls keep their actual differing
17-row policy choices; runtime active count alone does not select a decode root.

Each scenario also supplies `bench_<scenario>` through the native benchmark tool.
The bounded prepared/complete replay pairs are:

| Family | Scenario prefix (append `_prepared_explicit` or `_complete_explicit`) |
| --- | --- |
| Compatible Q4, one row | `dense_ordinary_p0_q12_c1_a1_k256_n256` |
| Compatible Q6, small row | `dense_ordinary_p0_q14_c16_a9_k256_n256` |
| Canonical fused Q4/Q4 | `dense_gate_p1_q12_12_c1_a1_k256_n256` |
| Scaled-F16 Q4 matrix | `dense_ordinary_p2_q12_c17_a17_k256_n256` |
| Scaled-F16 fused Q4/Q4 matrix | `dense_gate_p2_q12_12_c17_a17_k256_n256` |

Prepared subjects initialize independently authored packet/half/factor buffers
outside timing and verify their preservation. Complete subjects execute required
prefix/packing/scaling plus the product/nonlinear operation inside their command.
Both observe output and guard storage. Compatible inactive output remains untouched;
canonical Q6/SwiGLU arithmetic marked `nsz` guarantees exact numerical zero rather
than a particular zero sign. Explicit zero stores, guards and sentinel storage
retain bitwise checks. Report actual dispatch counts and separate setup inventory;
these cuts require no reset and use no overhead subtraction. Timing noise remains
inconclusive, and none of these declarations changes production selection.

## Q1 canonical K/V role subjects

`//lib/kernels/projection/testing/q1:role_subjects_{text,bc}_test`
checks the current canonical Q1 provider at two real K/V role geometries:
K2048/N1024 and K2560/N1024, each at C1 and C8 with empty, partial and full
valid prefixes. These are synthetic logical inputs and independently encoded
weights at actual consumer shapes; they are not real-weight/model throughput.
The existing actual-asset configuration test separately checks both selected
consumers' K/V tag41, dimensions and encoded extents at C1/C8/C128. The third
previously inventoried K4096 consumer is outside this subject increment.

Q1 uses 18 bytes per128 signed weight signs and their F16 scale. The current
kernel contracts integer sign codes with the canonical Q8 codes, then applies
combined F32 group scales and its existing outer reduction. It is not the
historical decoded-F32 vector-dot implementation or a scaled-F16 matrix route.
The numerical oracle retains independently authored logical values and the
existing absolute error bound. An isolated final-group witness additionally
checks integer/code/scale policy bitwise and discriminates sign-bit order,
scaled-sum-versus-scale metadata and half-rounded combined-scale mutations.

The four declared C1 benchmarks are
`bench_q1_role_c1_a1_k{2048,2560}_n1024_{prepared,complete}`. Prepared calls
`project_packed(policy1,tag41)` with an independently prepared canonical packet;
it reads/writes all launched rows, without an invented active-count guard.
Complete calls the public `policy_rows(profile1)` operation, including F32
prefix definition, packing and projection. Separate untimed packet witnesses
observe every code and scale/scaled-sum byte through the same maintained
`prepare_canonical_prefix` producer. C8 cases are correctness/selection controls.

Setup and materialization are outside dispatch replay. Inputs, weights and
prepared packets stay immutable; output is fully overwritten, with exact
inactive/guard checks where specified. No per-repeat reset or overhead
subtraction is needed. Follow the existing checked batch64/ring1 policy for
one bounded run plus fresh replay, retaining noise/setup/native-artifact limits.
Native command/kernel listings establish the actual integer-dot provider,
128 channel workgroups and C1/C8 row geometry on wave32. Synthetic native
execution and real-asset descriptor association remain separate evidence;
neither proves actual selected full-model execution, fidelity or speedup.

## Gfx11 F16 reduction motif

`//lib/platforms/amdgpu/gfx11/matrix/testing:motif_{text,bc}_test` retains the
stride/policy correctness anchors and adds checked standalone subjects for the
maintained `mma_f16_16x32x64` motif. Build the corresponding `_test_module` and
select `bench_motif_d1_u4_repeat8` or `bench_motif_d2_u1_repeat8` with the native
checked dispatch-complete options above. Matching `_repeat2` declarations are
bounded-repetition correctness/native controls, not another implementation.

Each wrapper stages already-F16 operands into disjoint padded LDS tiles once,
executes the required workgroup barrier, seeds live accumulators with `0.25`,
then chains two or eight motif calls. Both the first and final `32x32` outputs
are observed and checked against independent exact dyadic dot products. Two
wave32 subgroups each compute a `16x32` result. Inputs remain immutable and
output allocations have separate guards; padded input elements are NaN.

The score covers the whole motif-prepared wrapper: global-to-LDS copies,
barriers, all dependent motif invocations and result stores. It excludes scenario
setup/allocation/materialization, activation preparation, weight decoding and
full-provider/model work. No reset is needed because each wrapper initializes
its accumulators and overwrites both outputs. Do not subtract wrapper overhead
or report this as pure WMMA latency. Record actual selected native instructions,
resources, motif/source/tool identities and any configuration deduplication;
different depth/unroll settings need not produce different machine code.

Use the existing complete Q4/Q6 and preparation/dense subjects for their own
cuts and original qualified source identities. Shared source association does
not imply model selection or translate motif latency into a model speedup.

## Padded H512 decode attention

`//lib/kernels/attention/testing/h512:split_g2_k{512,1024,2048}_{text,bc}_test_module`
provides original and split subjects at the actual launched 128 rows, one active
row, 16 query/2 KV heads and logical/physical capacity 4096. The number in each target
is the visible key count, not a smaller allocation. Select the paged subject
`bench_attention_g2_c128_a1_count1_p2047_paged1` and its `_split` counterpart for
the 2048-key comparison; the other targets use positions 511 and 1023. `_control`
benchmark aliases invoke the same scenario for a bounded A/A plumbing check.

This cut evaluates complete attention over a prepared F32 query and F16 cache.
The split subject includes its private partial allocation, all partial writes,
inactive output zeros and final merge; it requires no scratch clear or reset.
Query preparation, RoPE and cache publication belong to the preceding unchanged
operation and are outside this cut. With one binding ring, label the comparison
cache-hot; it is not full-model residency or GPU-only time. The threshold,
invalid/multirow, unequal-max, empty-merge and changing-control replay fixtures
are correctness controls, and the 16:1 fixture proves component reuse only.

## Tiled padded H512 attention

`//lib/kernels/attention/testing/h512_tiled:benchmark_anchors_text_test`
contains matched `bench_h512_c128_kh1_base{0,1024}_{baseline,tiled}`
subjects. Each evaluates all128 query rows for GQA8:1/H512 against a2048-token
pool. The tiled subject includes the scalar-small no-op and guarded bulk
dispatch, including every required K/V LDS stage and output store. The scalar
subject uses the original single dispatch. Use the native checked comparison
flags above; binding-ring1 deliberately measures cache-hot prepared Q/cache.
No normalization or cache publication is required by either subject; those
unchanged costs are included in the separate generated served-model comparison.
The independent uniform-score oracle and rounding allowance are documented
[next to the fixtures](../kernels/attention/testing/h512_tiled/README.md).
Do not infer a model gain or decode nonregression from these operation numbers.

## Routing and ordered combine subjects

The existing routed fixtures expose `bench_<label>` and identical
`bench_<label>_control` aliases. Use the checked native comparison options above
with `--sample=0`; these controls establish replay plumbing, not an optimization.
C is 1 or 17 unless the selected case explicitly names its active count.

| Target under `//lib/programs/ffn/testing/routed` | Label | Timed work |
| --- | --- | --- |
| `sigmoid_{lfm,flint,laguna}_fixed_cC_{text,bc}_test_module` | `sigmoid_observed_POLICY_cC` | Existing from-logits staging/selection adapter, including probability/score observation and its repeated score work |
| `softmax_fixed_cC_{text,bc}_test_module` | `softmax4_from_logits_cC` | Global-to-LDS staging, barrier and production selected-logit softmax4 |
| `subject_router_cC_{text,bc}_test_module` | `router_softmax8_cC_d2048_x128` | Production F32 router projection plus full-softmax8 selection; no observation/sum-check dispatches |
| `combine_gptoss_{text,bc}_test_module` | `ordered_combine_cC_d2880_t4_zero` | Ordered weighted FMA slots from zero |
| `routed_g2b_top6_combine_cC_{text,bc}_test_module` | `ordered_combine_cC_d2048_t6_zero` | Ordered weighted FMA slots from zero |
| `routed_combine_cC_{text,bc}_test_module` | `ordered_combine_cC_d2048_t8_zero` | Ordered weighted FMA slots from zero |
| `seeded_combine_tT_cC_{text,bc}_test_module` | `ordered_combine_cC_d2048_tT_seeded` | Ordered weighted FMA slots starting with immutable shared contribution, T=4/6/8 |

`//lib/kernels/experts/testing:inkling_routing_{text,bc}_test_module`
additionally exposes `inkling_router_c1_a1` and `inkling_router_c17_a16`.
These include production F32 projection and the distinct biased sigmoid policy
with scale 8 and `sum + 1e-20` normalization. They are separate from the three
observed from-logits policies and their clamped denominator. Existing F32/BF16
projected sigmoid correctness fixtures retain their separate typed caller ABIs.

All setup/scalar references are outside timing. Combine witnesses have sparse
contribution channels with nonuniform signed weights and cancellation; they
preserve sequential FMA/seed order and are not representative dense expert FFNs.
Every cut overwrites its outputs from immutable inputs, so replay requires no
reset. The independent scenarios check invalid/partial active counts, ties,
bias ranking, probabilities, inactive zeros, input preservation and guarded
output subviews. Keep the original tolerances and separate denominator-clamp
correctness fixture. Ring 1 is explicitly synthetic cache-hot reuse, not model
residency, and these operation scores establish no model throughput gain.

## Selected explicit output-head contractions

`//lib/programs/output/testing:head_{qwen2_q6,mellum_q8}_{text,bc}_test_module`
exposes `bench_head_FAMILY_prepared` and `bench_head_FAMILY_complete`, each
with an identical `_control` alias for diagnostic A/A replay. These are two
explicit `output.weight` role geometries, not inferred tied embedding banks:

| Fixture family | Head storage | K | Vocabulary | Current head input policy |
| --- | --- | ---: | ---: | --- |
| `qwen2_q6` | Q6_K | 3584 | 152064 | Compatible Q8, profile 0 |
| `mellum_q8` | Q8_0 | 2304 | 98304 | Canonical Q8, profile 0 |

The prepared cut reads an independently authored normalized F32 row and exact
Q8 packet, then calls shared `project_prepared`. The complete cut calls the
actual family `norm_last` hook, required `pack_input`, and the same projection.
It preserves each family's F32 normalization/epsilon and pack policy. Vocabulary
extents use the head provider bounds; they are not matrix column limits.
Setup, scalar references, checks and readback remain outside native timing.

Banks are synthetic and sparse at the full physical head extent, with nonzero
encoded rows at 0, 4095, 4096 and the final vocabulary row. Original model weight
values are not used. Whole-owner checks cover immutable inputs/weights, exact
encoded packets and nonzero subview guards. Poisoned history rows, a nonzero
begin/control origin and invalid counts exercise last-active normalization.
An untimed `head_FAMILY_full_head` scenario calls existing `last_greedy` and
checks its cross-partition/tail tie at ID 4096; it adds no argmax implementation.
Existing raw-head and standalone RMS/greedy checks remain separate controls.

Use the checked native comparison options above with `--sample=0`. Both timed
cuts overwrite all outputs from immutable input, so no reset is required. Ring 1
is synthetic repeated-bank reuse; these witnesses establish neither real-weight
model fidelity nor model-resident throughput or optimization gains. Other head
roles, missing/tied bindings and raw-format geometry eligibility remain explicit
unqualified cases rather than inferred coverage.

### MiniCPM3 latent composition

`//lib/architectures/minicpm3/testing:composition_{text,bc}_test` checks
synthetic low-rank composition through maintained MiniCPM3 and shared providers.
Its configured C17 uses actual 64-row matrix output storage: Q-a2560→768,
Q-b768→3840, KV-b256→5120 and output2560→2560 use the existing scaled-F16
route; original KV-a2560→288 retains canonical Q8/Q4_K, including separate
half-rounded sum metadata. No 320-column tensor or new numerical ABI is added.
The independently decoded sparse Q4_K banks occupy complete physical extents;
they are synthetic, not checkpoint payloads.

Nine guarded scenarios cover three cuts at active3/position63 and
active1/position66, all13 exposed seams at active3, and complete count0/18.
The singleton's preceding positions63..65 are independently authored state,
not a captured continuation. Nonzero descriptor/map/cache origins and swapped
64-token pages retain logical QK96/V64 versus physical128. Scalar staged-half,
canonical sum correction, RMS, factor-NeoX, F16 cache, causal softmax, compact64
and residual expectations check mathematical stages and the production attention
root. Defined inactive/physical tails have zero-error checks; unselected cache
bytes, padded channels, guards and immutable inputs are exact. Parameter banks
use separately reflected current layouts for each root.

Three native subjects (each with an identical `_control` alias) are
`bench_latent_{lowrank,attention,complete}_c17_a3_p63`. `lowrank` includes count
snapshot, prenorm, projections, normalization, latent split and Q/K/V preparation.
`attention` starts with independent prepared QKV and includes snapshot,
publication, causal attention and value compaction. `complete` includes an
explicit residual reset using the existing F32-prefix provider and calls the
actual production attention wrapper through output projection/scaling/residual.
Fixed-position cache writes are idempotent; no reset is hidden outside timing.
These cuts do different work and are not speed comparisons against one another.

Checked SOURCE/BC numerical and state results and native compiled-entry/launch
association qualify these synthetic subjects only. MiniCPM3 is the current exact
composition consumer; shared ordinary-attention leaves and similarly named
MiniCPM-V/OCR packages do not establish another compatible model or reference.
There is no checkpoint fidelity, reference-parity, model-resident throughput or
optimization-gain claim from these subjects.

### Gemma4 per-layer input composition

`//lib/architectures/gemma4/testing:ple_subject_{e2_c1,e2_c17,e4_c17}_{text,bc}_test`
checks synthetic prepare/inject/composition subjects at selected E2B E1536/L35
and E4B E2560/L42 geometries, P256 and V262144. Their actual role formats are
BF16 model projection, Q5_K per-layer token embedding and F32 injection gate,
output projection, gamma and layer scale. Current raw projections consume
original F32 activations at both capacities; the selected reference's large-row
F16 staging is a separate source policy, not adopted or qualified here. No new
raw matrix primitive or forced Q8 preparation is used.

Each variant has nine scenarios: prepare; actual first/last injection wrappers
with outer layer scale; middle injection with required reset; prepare+middle
injection+scale with reset; observed prepare and middle-injection stages; and
complete count0/overflow. Independent scalar equations start from exact
BF16/F32/Q5 bytes, retaining per-layer RMS/model scale, embedding/gamma/combine,
selected layer slice, tanh-GeGLU, projection, postnorm and residual/outer scale.
Layer0/middle/last slices and scales differ. C17 uses token begin2 at descriptor
origin12; C1 uses begin0. Guards, unchanged inputs and residual poison are exact;
defined inactive zeros and unmodified raw physical output tails are checked
separately. Parameter offsets are reflected independently for every root.
Full physical Q5 tables are synthetic sparse banks, not checkpoint payloads.

At C17, each geometry exposes three native subjects with identical `_control`
aliases: `bench_ple_{e2,e4}_c17_{prepare,inject,complete}_a3`. `prepare` includes
projection, embedding decode and normalized combination. `inject` includes
snapshot/reset, gate/slice/GeGLU/projection/postnorm/residual using independently
prepared PLE; its pure injection boundary excludes outer layer scale. `complete`
includes snapshot/reset and actual prepare+middle inject+outer scale, without
unrelated attention or FFN. Every required residual reset is inside measured
work. The distinct cuts are not optimization comparisons against one another.

Checked SOURCE/BC provider execution, observed stages, actual layer-root callers
and native compiled entries establish these synthetic subjects only. Neither
geometry is newly integrated/measured model adoption. Existing Gemma model
bringup, numerical investigations and memory-reservation failures retain their
own status; these subjects do not retry or qualify those workloads. Reference
parity, model throughput and optimization gains remain separate evidence.

The decoder sibling-preparation fixtures expose `bench_qk_one_{baseline,candidate}`
and `bench_qk_full128_{baseline,candidate}` plus identical `_control` aliases.
They time complete ordinary H128 Q16/K8 learned RMS/NeoX preparation and unchanged
F16 KV publication at C1/A1 and C128/A128. Fixed-packet publication is an
idempotent overwrite: independently checked first-call and twice-invoked dirty
replay scenarios verify outputs, inactive zeros, read-only inputs and untouched
cache/guards. No state reset is required inside these subjects. Setup/oracles
are outside native timing. The maintained baseline alias uses the extracted
shared helpers; a before/after source study must separately retain and measure
the original provider when it needs the original compiler schedule.


## Common projection and mixed-QKV subjects

The [projection test fixtures](../programs/projection/testing/BUILD.bazel)
and [matrix fixtures](../programs/projection/testing/matrix/BUILD.bazel)
exercise mixed-codec QKV and ordinary matrix operations. For a matched timing
study, build a complete operation subject for each variant with identical
shape, input encoding and publication policy.

Baseline subjects call the retained operation fallback, so their original packing
and products stay inside the complete boundary. Candidate subjects call ordinary
public matrix/QKV. Each baseline has an identical `baseline_control` benchmark
alias for A/A. Use native checked dispatch_complete comparisons, deliberate hot
ring1 and streaming input-ring-min-bytes>=67108864, inspecting effective reachable
and retained bytes; these policies have different interpretation. Include native
warmup, sufficiently large batches and interleaved repetitions as described above.
The narrow fallback case is a correctness boundary, not a model-throughput case.

The original Q6 R128/K8192/N3072 down-projection case remains a distinct regression
control against its extracted reference. Common public projection retains that
already adopted128x128 selection and forwards logical capacity separately from
physical rows. Do not infer other model gains from this one retained control.

The same Q6 fixture also exposes `pre_p1_current` and its A/A alias. This arm
imports the retained `matrix_fallback` at the identical shape, preserving the
original scaled-F16 preparation and Q6 m128 schedule with legacy publication.
It reconstructs source-equivalent pre-promotion current work; it is not an
assertion of historical binary identity. Compare it against `current` to assess
the new public bridge. A current-versus-donor gap alone does not attribute a
regression to that bridge; retain the donor result separately.

Paired gate/up and full FFN cases live in
[`paired_cases.json`](../programs/projection/testing/regions/paired_cases.json).
They bind cached Qwen3 Q4_0 and Qwen3.5 Q5_K_XL first-layer geometry and formats to
independent deterministic encodings; a retained Q4/Q4 full-FFN case controls the
previously fused path. Generated subjects call production `gated_matrix` or
`matrix_swiglu`, including one identical input reset copy in each full-FFN arm.
The complete boundary includes normalization, both packet preparations, down
projection and residual publication. These are operation cases, not model rates.

`paired_<case>_<boundary>_candidate_{text,bc}` and their checks use current
production. Manual `baseline` fixture targets use historical expected arithmetic
and must be composed with the frozen pre-change production source. They contain
no alternate numerical implementation. Bind both production and fixture identities
when comparing separate native subjects; building the historical expectation
against current production does not create a baseline implementation.
