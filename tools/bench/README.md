# Model benchmarks

`//tools/bench:model-bench` runs exported seven-buffer epochs using the same
binary toolchain as the native kernel benchmarks.

```bash
bazel run -c opt --features=-thin_lto //tools/bench:model-bench -- --list-architectures
bazel run -c opt --features=-thin_lto //tools/bench:model-bench -- \
  --dry-run --model qwen35-0.8b --platform amdgpu:gfx1151 --device amdgpu://0
bazel run -c opt --features=-thin_lto //tools/bench:model-bench -- \
  --model qwen35-0.8b --platform amdgpu:gfx1151 --device amdgpu://0 \
  --workloads fresh-p512,decode-32-at-512 --output-dir /path/to/results
```

Use `--target` when the compiler selector differs from the exporter platform.
The exporter and installed runtime must support the selected target and device.
Set `--execution-units` to the device's execution-unit count when overriding
the default gfx1151 profile. Run GPU work under your machine's device lease.

Select a large checkpoint with `--pack large` or `--model ID`. The default
starter pack is local-only. `--model-dir` or `LOOM_BENCH_MODELS_DIR` selects
the cache, and `--fetch` permits resumable pinned downloads into that cache.
Standalone source execution with `python tools/bench/model_bench.py` accepts
paths to each native tool, or uses the tools on PATH. An explicit `--gguf`
can take a JSON integer array with `--prompt-ids`. Without that array it uses a
deterministic repeated token ID. Workloads may be customized with
`--context-capacity`, `--prefill-capacity`, and `--workloads`. TinyStories has
a 128-token context, so use rows such as `fresh-p64,decode-32-at-64`.

The runner stages model data in a temporary directory on the disk-backed
`--scratch-dir`. It uses one input binding for unknown memory budgets and
banks larger than 10 GiB. With an explicit available `--device-memory-gib`,
small banks may use three independently initialized bindings if the device and
host budgets allow it. Each window starts after a separate correctness run.
The timed commands contain no state restores. Full mutable-state and feedback
checks run separately after poisoning the live state with `0xa5`.

Use `--llama-server` with `--reference-backend vulkan` or `cpu` for reference
bookends. The pinned scorecard server is llama.cpp
`dace2471abb49c118f95e6be09b4b8de2c1118b2`. It accepts raw token IDs.
Reference continuation timings include prefix recomputation and are shown
without a speedup ratio. Use `--compare path/to/results.jsonl` for matching
model, workload, model bytes, prompt and capacity deltas.

For repeated development runs, pass `--reference-cache-dir PATH` or set
`LOOM_BENCH_REF_CACHE`. A cache hit reuses the two recorded reference windows,
including the raw token traces. The JSONL row identifies reuse with
`reference_cached: true` and a `reference_cache_key`. Checkpoint bytes,
prompt IDs, workload, capacities, reference backend, server bytes, and
reference flags must all match. Use `--refresh-reference-cache` to run new live
bookends and replace successful entries. For live-bracketed scorecards, leave
the option and environment variable unset, or pass the refresh flag.

Both benchmark entry points accept `--tools-dir PATH` or
`LOOM_BENCH_TOOLS_DIR` for a read-only native tool snapshot exported by
`build_tools/export-prebuilt-tools.sh`. The snapshot manifest pins source,
HRX revision, build flags and artifact hashes. Explicit per-tool paths take
precedence; Bazel still builds requested synthetic fixtures.

## Paired DFlash and DFlash2 Serve

Export the target with `loom-port --dflash=/path/to/sidecar.gguf --output-dir=...`.
Run the harness under the exclusive device lease. Pass an absolute path to the
pinned `loom-serve` and keep logs on disk-backed scratch.

```bash
bazel run //tools/bench:dflash-bench -- \
  --loom-serve /path/to/loom-serve --package /path/to/pair/model.json \
  --prompt-file /path/to/prompt.txt --dirty-prompt-file /path/to/other-prompt.txt \
  --requests 8 --output-tokens 16 --log-dir /path/to/scratch > results.json
```

Use a package with explicit `rows: 1`, `max_sessions: 1` and both cache capacities
set to zero. Choose prompt and output lengths that fit the package context. Use `--baseline-package` for a
sequential standalone comparison with identical requests. The runner scores
generated tokens per client request second, including prefill. Completions can
end at EOS before the output limit. The warmup and
dirty-reset replay are outside the score. Replay checks greedy bytes, token
counts and finish reason after a different uncached prompt.

Serve telemetry reports proposal candidates, verified rounds and accepted
inputs sent to catch-up, including each target anchor. The duration fields
separate cohorts with verification from other cohorts. Serve publishes one
duration per cohort, so it cannot provide separate proposal, verifier and
catch-up times from these events. The JSON also includes available GPU clock and
power samples.

## Synthetic consumers

Use `packs.load()["architectures"]` for the versioned header-only geometry.
Entries group zero-based layers by geometry and include the original
architecture-specific GGUF fields under `parameters`. Each `tensors` entry
gives a representative layer's `[GGML tag, GGUF-order extents]` for that
profile. The full-checkpoint tag counts preserve the broader quant mix.
`source` pins the header provenance. These entries contain no weights or
download URL resolution side effects. `packs.schema.json` describes the
document, and the loader verifies cross-entry references and layer coverage.
Model entries are separate: they add pinned checkpoint identities and raw
prompt IDs for tier 4. No checkpoint is fetched without `--fetch`.

## Hardware bring-up ladder

Use `loom-bench --tier=primitives|ops|layer|model --list` to inspect a tier and
`--dry-run` for a machine-readable plan. Tiers 1–3 use synthesized operands
and never fetch checkpoints. For example:

```sh
loom-bench --tier=primitives --platform=spirv --device=vulkan --filter=silu
loom-bench --tier=ops --arch=qwen35-0.8b --platform=amdgpu:gfx1100 --device=amdgpu://0 --dry-run
loom-bench --tier=ops --arch=qwen35-0.8b --platform=amdgpu:gfx1201 --device=amdgpu://0 --dry-run
loom-bench --tier=layer --arch=llama --cache-mode=hot --jsonl=layer.jsonl
loom-bench --tier=model --dry-run -- --model stories15m
loom-bench --tier=ops --arch=llama --filter=attn_q --sweep-bindings=gfx11_projection_tiles
```

Device selection is independent of the compiler target. Vulkan leaves the target
unset when `--platform=spirv`; pass `--target` to force a compiler selector.
`--config=spirv` is the canonical Bazel backend preset and
`--config=spirv-opt` adds the optimized ThinLTO-disabled settings used by CI
and the SPIR-V benchmark resolver. `amdgpu:gfx1201` is available for benchmark
bring-up but is not a maintained converter export recipe.
Vulkan correctness scenarios still run when requested, with validation layers
and runtime access sanitization disabled for the pinned HAL. For AMD, `--check`
requests access sanitizer checks. `--run-under` wraps the native commands for a
shared device. Use `--iterations` and `--cache-mode=hot` for a bounded smoke.

The op inventory reports unavailable geometry and providers explicitly.
`--provider=attention=/path/to/provider.loombc` selects an external provider
for a generated operation when onboarding a new backend. The layer tier uses a
single executed decoder layer and a reduced tokenizer vocabulary. Qwen's
synthetic carrier includes a companion layer for admission; a strict relink
removes that layer from the timed root and reflected bank. Per-dispatch timing
comes from a separate final-batch raw profile and includes operation categories
alongside the unprofiled operation timing. The binding sweep takes a group name from `platforms.cc` or
an individual flag, toggles only the applicable keys, and reports ABABA
medians. The model tier passes remaining arguments to `model-bench`.

## Compare recorded runs

Use the CPU-only `scorecard-diff` command on model-bench `results.jsonl` or
`loom-bench --tier=ops|layer --jsonl` outputs. Give each file a distinct label
so runs of the same platform on different commits remain separate columns.

```sh
bazel run //tools/bench:scorecard-diff -- \
  gfx1151=/path/to/gfx1151/results.jsonl \
  spirv=/path/to/spirv/results.jsonl \
  gfx1100=/path/to/gfx1100/results.jsonl \
  gfx1201=/path/to/gfx1201/results.jsonl \
  --vulkan-reference gfx1151 --baseline gfx1151 \
  --markdown-out /path/to/scorecard.md --json-out /path/to/scorecard.json
```

Omit `--vulkan-reference` unless the selected model-bench file contains
Vulkan reference results. That option adds a `llama.cpp Vulkan` column from
the selected run. Its cold continuation figures remain visible without
ratios because they include prefix recomputation. The first input is the
default baseline. Markdown goes to stdout unless `--markdown-out` is set.
Relative file paths are resolved from the caller's directory when using
`python tools/bench/scorecard_diff.py`; use absolute paths with Bazel.

Model ratios require the same model, workload, checkpoint and prompt digests,
context capacity, and prefill capacity. The report shows prefill ms and
tokens/s, decode ms/token and tokens/s, and greedy and dirty-reset evidence
when present. For ops and layers, use the same benchmark cases and fixture
definitions across runs. Case matching also keeps cache modes and binding
sweeps separate. Planned, unsupported, failed, and missing rows stay
visible without fabricated ratios. Use `--regression-percent=5` to flag
latency increases over 5%; the default flags any increase.
