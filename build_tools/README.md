# Loom Port build and validation tools

Build the native converter and model inspector with the isolated Bazel invocation
documented below and target `//:native`.
`MODULE.bazel` selects the HRX compiler/runtime revision; an explicit absolute
`--override_module=hrx=/path/to/hrx-system` is a development override, not a new
published-pin qualification. Keep model inputs, mutable build state, generated
packages, and validation evidence outside the checkout.

## Prebuilt native tools

From a clean source checkout, build once and export the resulting `bazel-bin`
to a new directory outside the checkout and the private Bazel output base.
Pass the flags used for the build so they are recorded in the manifest.

```bash
flags=(-c opt --features=-thin_lto)
bazel --output_base="$BAZEL_OUTPUT_BASE" build "${flags[@]}" \
  //:native //lib/loom_port:reflect_parameters \
  @hrx_system//loom/src/loom/tools/{loom-link,loom-compile,loom-test,loom-benchmark}
bin=$(bazel --output_base="$BAZEL_OUTPUT_BASE" info "${flags[@]}" bazel-bin)
snapshot="$WS/toolchains/develop-bin/$(git rev-parse HEAD)"
build_tools/export-prebuilt-tools.sh "$bin" "$snapshot" -- "${flags[@]}"
```

The snapshot contains read-only copies independent of Bazel, including the
converter's asset bundle and `loom-model-inspect` when built. Use
`--tools-dir "$snapshot"` or `LOOM_BENCH_TOOLS_DIR` with
`python3 -m tools.bench.loom_bench` or `python3 -m tools.bench.model_bench`.
The CLI option takes precedence over the environment. Explicit tool paths
take precedence over the snapshot. A declared tool and its companion assets
are checked on first use. Bazel still resolves fixture targets requested by
the benchmark. Use a snapshot built with the HRX pin and backend capabilities
needed by the fixtures.

## Formatting

Before handoff or commit, install the pinned developer tools in a new external
directory, add their executables to `PATH`, then run:

```bash
bash build_tools/format.sh --fix
bash build_tools/format.sh --check
```

With no option the command checks only. Both modes require the versions in
`build_tools/format-tools.env` for Black, clang-format, and Buildifier; these
three tools must already be installed. Formatting is also
checked by the lightweight GitHub workflow and the staged commit hook.
Loom formatting uses `loom-format` from the HRX revision pinned in
`MODULE.bazel`. A verified standalone copy can be reused across checkouts and
raw staged snapshots. Every selected file is still checked; the cache stores a
formatter executable, not formatting results. A C/C++ toolchain is required for
population, but no GPU or model assets are needed.

The ordinary uncached path retains `BAZEL` (including operational wrappers) and
`HRX_FORMAT_BAZEL_ROOT` (absolute external Bazel state). Set
`HRX_FORMATTER_CACHE=off` to explicitly retain custom wrapper build semantics.
Default canonical cache hits bypass the wrapper. Cache entries live under
`HRX_FORMATTER_CACHE_ROOT`, an absolute external directory defaulting to the
`${XDG_CACHE_HOME:-$HOME/.cache}/loom-port/loom-format`.

To populate canonical entries, provision the published Linux x86-64 Bazel 9.3.2
binary separately and set `HRX_FORMATTER_BAZEL` to its absolute path. Its SHA256
must be `2e14c55c298752d71e8a0bbd762665ffce5966c9ad00ec5d1a8b82a58e7bfa06`;
Bazelisk and arbitrary wrappers are not population launchers. Acquire it from
`https://releases.bazel.build/9.3.2/release/bazel-9.3.2-linux-x86_64`, verify the
published checksum, and make it executable. Format calls never download it.
Population uses `/usr/bin/clang` and `/usr/bin/clang++`, ignores all Bazel rc files,
sets explicit strict/pinned dependency and task/VM/static-tool options, and uses
a temporary owned Bazel output. It shuts down that output and removes it after
copying and checking the standalone executable. A configured invalid launcher
or failed canonical build is an error. Without canonical setup, unsupported
hosts/pins or local module overrides use the existing uncached path, with no
cache publication.

Entries identify the snapshot's MODULE/lock/version bytes, published HRX pin,
host ABI, compiler/Bazel bytes and maintained recipe. The executable hash is
checked on every use. Partial, corrupt or symlinked entries never execute;
concurrent writers publish atomically. The resolver is the cache owner and
keeps the current entry plus the newest entry for another pin, skipping entries
held by active format calls. Deleting the cache when no formatter is running is
safe. Task cleanup removes population scratch, not these documented reusable
tool entries. No private SDK, shared compiler library or runfiles are retained.
The pre-commit hook selects the staged pin even when the working tree has a
different unstaged pin. Install Bazelisk as `bazel` for the uncached fallback.
Setup on Linux x86-64:

```bash
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
source build_tools/format-tools.env
format_tools="${XDG_CACHE_HOME:-$HOME/.cache}/loom-port/formatting"
python3 -m venv "$format_tools"
"$format_tools/bin/python" -m pip install "black==$BLACK_VERSION" "clang-format==$CLANG_FORMAT_VERSION"
curl --fail --location --silent --show-error \
  "https://github.com/bazel-contrib/buildtools/releases/download/v$BUILDIFIER_VERSION/buildifier-linux-amd64" \
  --output "$format_tools/bin/buildifier"
echo "$BUILDIFIER_LINUX_AMD64_SHA256  $format_tools/bin/buildifier" | sha256sum --check --status
chmod +x "$format_tools/bin/buildifier"
curl --fail --location --silent --show-error \
  "https://github.com/bazelbuild/bazelisk/releases/download/v1.29.0/bazelisk-linux-amd64" \
  --output "$format_tools/bin/bazel"
echo "5a408715e932c0250d28bd84555f12edbf70117de42f9181691c736eacc4a992  $format_tools/bin/bazel" | sha256sum --check --status
chmod +x "$format_tools/bin/bazel"
export PATH="$format_tools/bin:$PATH"
```

Python 3.10 or newer runs the tools; Black preserves the project's Python 3.9
target. Clang-format uses the LLVM-based root configuration with include sorting
disabled. Buildifier formatting does not enable lint fixes. Its `listsort` and
`label` rewrites are disabled with separate repeated flags so custom Loom merge
rules retain source order and literal label spellings. The command formats
tracked Bazel/Starlark, C/C++ (including `.cxx`), Python, `.loom`, and
`.loom-test` files. Loom uses `--in-place` for fixes and `--check` for
verification. It skips symlinks, deleted/untracked files, build/vendor trees,
and unsupported types such as Jinja, JSON, and TypeScript. Tracked candidates
resolving outside the checkout are rejected before modification.

Install the tracked commit hook once per clone (shared by its worktrees):

```bash
git config --local core.hooksPath .githooks
```

The hook requires Bash, Git, `flock`, and `sha256sum` on Linux.
It checks a disposable snapshot of the **staged contents**, including
partially staged files, through the same `format.sh --check` command. It never
rewrites files or stages fixes. On failure, run `format.sh --fix`, review the
changes, and stage the fixes you intend to commit. The runner automatically
uses the documented XDG `loom-port/formatting/bin` installation, including from editor Git hooks.
`HRX_FORMAT_TOOLS` can select another installation directory; otherwise the
pinned tools must be on `PATH`. Hook snapshots are serialized per checkout and removed on exit. Their locks live under the XDG cache's `loom-port/formatting-hooks`; `HRX_FORMAT_HOOK_ROOT` can select another
external directory. Git does not enable tracked hooks automatically on clones;
CI remains the shared enforcement point. If you already use a custom hooks
path, arrange for its pre-commit hook to call `bash build_tools/pre-commit.sh`
instead of replacing it.

Staged changes to `lib/**/*.loom` also run the Loom duplicate check. The
check compares exact IR clone groups of at least 40 operations in HEAD and the
staged snapshot, across regular files outside `testing` directories. It rejects
growth in callable copies when the analyzer reports an applicable extraction
with operation savings. Existing clone counts and moves with identical clone
groups pass. Findings show all source ranges in the growing group. The analyzer
reports maximal matches, so edits can expose a previously hidden subgroup.

The hook uses the standalone `loom-analyze` from
[HRX PR #3566](https://github.com/ROCm/hrx-system/pull/3566), revision
`00870174c2ac4ac3badc9b5b5963cc9e4f407edd`. Install it at
`${XDG_CACHE_HOME:-$HOME/.cache}/loom-port/loom-analysis/bin/loom-analyze`,
or set `HRX_LOOM_ANALYZE` to its absolute path. To build it in a separate HRX
checkout at that revision, run Bazel 9.3.2 with
`bazel build --nocheck_visibility //loom/src/loom/tools/loom-analyze` and copy
the resulting `loom-analyze` from `bazel-bin/loom/src/loom/tools/loom-analyze/`.
The visibility flag is needed for a private dependency in the PR. Analyzer
errors stop affected commits with a separate diagnostic. Commits without staged
production Loom changes skip this check.

Keep the initial bulk formatting separate from functional or tooling commits.
After that formatting commit exists, record its final full hash in
`.git-blame-ignore-revs` in a following bookkeeping commit. To use the tracked
list locally, run `git config blame.ignoreRevsFile .git-blame-ignore-revs`, or use
`git blame --ignore-revs-file .git-blame-ignore-revs PATH`. Clones do not inherit
the local Git setting. Preserve the formatting commit at integration, or update
the tracked hash if history changes.


## CPU validation

Create a standalone test venv and choose a private state directory and Bazel
output base outside this checkout.

```sh
python3 -m venv /tmp/loom-port-test
export LOOM_PORT_TEST_PYTHON=/tmp/loom-port-test/bin/python
export LOOM_SERVE_DIR=/tmp/loom-port-test/serve
bazel --output_base=/tmp/loom-port-test/bazel test -c opt --features=-thin_lto \
  --test_tag_filters=-gpu,-amdgpu,-manual //...
bash build_tools/test-loom-port.sh --test_tag_filters=-gpu,-amdgpu,-manual
```

`test-loom-port.sh` accepts an optional `BAZEL` executable wrapper for selecting
the same private output base. It uses the selected venv for fixture generation
and the standalone target inventory in `loom-port-tests.txt`.

`//tools/loom-port/testing:synthetic_llama_test` generates a small GGUF locally,
exports a model package and bytecode, checks reflected parameter bindings, and
compiles VM control without a GPU.

### SPIR-V and Vulkan builds

Use `--config=spirv` to enable the HRX Vulkan HAL driver, SPIR-V compiler
backend, and SPIR-V emission alongside the native AMDGPU and VM support.
Use `--config=spirv-opt` for the same backend flags with opt builds and ThinLTO
disabled. Linux CPU CI and `loom-bench --platform=spirv` use this optimized
preset.

```sh
bazel --output_base=/tmp/loom-port-test/bazel test --config=spirv-opt \
  --test_tag_filters=-gpu,-amdgpu,-manual //lib/platforms/portable/...
```

These tests compile and validate SPIR-V offline. For the Linux CPU CI inventory,
pass `--config=spirv-opt` to `build_tools/test-loom-port.sh` with
`--target_pattern_file=build_tools/loom-port-linux-cpu-tests.txt` and the same
tag filter.

## TinyStories hardware smoke

Supply the local Stories15M GGUF, matching tokenizer, and a compatible
`llama-server` binary. The reference runs on CPU. The Loom runner checks exact
greedy token parity and retained KV reset/replay on the AMD GPU.

```sh
bash build_tools/test-tinystories-gpu.sh \
  --gguf /models/stories15M-q8_0.gguf --tokenizer /models/tokenizer.json \
  --llama-server /tools/llama-server --platform amdgpu:gfx1151
```

On a shared runner, set `LOOM_GPU_LEASE_SCRIPT` to its configured lease wrapper.
The optional `TINYSTORIES_MEMORY_MAX_BYTES` and `TINYSTORIES_MEMORY_SWAP_MAX_BYTES`
check the memory limits inside that lease.

See [Releasing Loom Port](../RELEASING.md) for wheel and installed CLI validation.
