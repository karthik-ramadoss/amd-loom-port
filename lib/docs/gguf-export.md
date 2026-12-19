# GGUF model export

`loom-port` constructs supported [model architectures](coverage.md) by deriving data-only configuration and parameter bindings from the
GGUF descriptor, selecting a config-free numerical provider closure, and linking
maintained Loom programs. It writes the model document and source providers
consumed by existing Loom Serve. GGUF weights remain external. A Serve package
includes the validated tokenizer JSON. C++ handles admission, linking and
packaging, and the numerical sequence is authored in Loom.

Build the converter with the repository's Bazel version, then export to a new
directory:

```sh
bazel build //tools/loom-port:loom-port
bazel-bin/tools/loom-port/loom-port \
  /path/to/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
  --tokenizer=/path/to/tokenizer.json --output-dir=/path/to/exported-llama \
  --context-capacity=512 --prefill-capacity=128 --format=bc
loom-serve --device=amdgpu --pool_backing=fixed --model=/path/to/exported-llama/model.json \
  --listen=127.0.0.1:18081
```

Supply one primary checkpoint as a positional path or as `--gguf=PATH`.
For supported tensor roles and encodings in Qwen4Exp, Qwen3.5, Inkling2 and
Gemma4, see the [component index](coverage.md#numerical-coverage-extensions)
and the [Gemma4 profiles](coverage.md#routed-gemma4-compute-checkpoint).

`--format=loom` writes textual numerical source instead of bytecode. Both formats
serialize the same configuration-linked module. The package contains `model.json`, `model.loombc` (or
`model.loom`), `prepare.loom`, `control.loom` and `weights.loom`. Package-owned
references are relative, so this directory can move; external asset references
are absolute and still need their original files. The GGUF reference retains the
supplied path's format suffix, including a `.gguf` alias to an extensionless blob;
publication checks that alias still resolves to the source opened for inspection.
The converter never copies checkpoint bytes. It bundles the selected tokenizer
as `tokenizer.json`, including any compatibility repairs. It refuses an existing
output directory and publishes `model.json` after provider serialization succeeds.

Numerical-only `--output` exports also run a CPU audit of materialized prefill
routes. The default prints a summary and leaves admission unchanged;
`--check-result=NEW_JSON` retains the structured `prefill_audit` report alongside
the version1 compilation result. Add `--strict-prefill-audit` to reject classified
packed/scalar fallback launches with static rows at least17, or an incomplete
audit, before creating the numerical output. Strict mode is unsupported for
package, inspection and control-only modes and rejects those combinations.
Use [the `loom-bench` workflow](benchmarking.md) to check and measure
production operation fixtures separately from GGUF export.

The report covers maintained classified kernel ABIs, nested/transitive calls,
and constant branch conditions. It distinguishes root capacity, launch geometry
and runtime active rows; device-loaded activity and dynamic branch execution
remain unknown. A potential route is not an observed runtime dispatch or a
numerical error. Proven output widths below64 or not divisible by64 are reported
as `narrow_unaligned_width` exemptions; unknown dimensions stay incomplete.
Rows below17 are outside this policy, without a performance claim. Correct,
currently unavoidable fallbacks can intentionally fail strict mode. Threshold17
is a policy boundary, not a universal measured crossover. Unknown custom root
capacity remains uninspected; the ordinary embedding/execute ABI can establish
logical capacity without inferring it from padded projection geometry.

For a split checkpoint, supply the complete ordered set explicitly. Keep every
input alias suffixed `.gguf`, even when it resolves to an extensionless cache blob:

```sh
loom-port /models/model-00001-of-00003.gguf \
  --gguf-part=/models/model-00002-of-00003.gguf \
  --gguf-part=/models/model-00003-of-00003.gguf \
  --tokenizer=/models/tokenizer.json --output-dir=/models/exported
```

C++ callers use `GgufModelBuilder::OpenSplit` with the same complete ordered path
list. `Open` accepts a single complete file; it rejects a primary declaring more
members. Admission checks split indices, counts, total tensors, repeated metadata
and duplicate names across all members. Primary metadata owns text/tokenizer
facts. Tensor offsets remain local to their own source file. No directory scan,
concatenation, tensor payload read or repacking is performed during admission.

Split configurations retain each tensor's member path, original geometry and
`source_header_sha256`. This SHA-256 covers only the bounded GGUF header, and is
combined with an opened-file stat snapshot; it does not verify weight payload
content. Checkpoints must remain immutable throughout export and runtime use.
Module and package publication recheck every original alias, file snapshot and
header digest before creating output. Split SOURCE and bytecode modules retain a
`loom_port.source_identity() -> buffer` export containing the source identity JSON;
split packages also contain the same `source-identity.json`. Generated preparation
uses pinned HRX's `prepare.source_append` to index every member through its actual
file handle and local ranges. `model.json` retains its existing primary `weights`
string. These transport checks do not qualify any particular split model's math,
text behavior or serving lifecycle.

Text controls target the HRX revision pinned in `MODULE.bazel`. The original
Jinja renders each complete request. Output scanning uses the source-selected
state. This includes supported complementary reasoning guards and
bounded history-carried flags for first and subsequent tool-call frames.
Tool parsing and formatting use the existing native callback inputs.
Compiler support alone does not imply serving support: export reports a source
diagnostic when a callback would require request or call context the runtime
does not supply. Equivalent output routes share a parser; model names and
template fingerprints do not select behavior.

`complete_text` retains the rendered history prefix and serializes the completed
assistant turn from source-derived transformations and actual formatted calls.
It does not retroactively rerender previous messages. The next request still
renders its complete history through Jinja. Existing native prefix checks decide
reuse: an ordinary mismatch prepares fresh input; an explicitly required
checkpoint mismatch returns the runtime's existing incompatibility error.
Generated controls qualify their bounded plain-output reuse candidate separately
from the legacy authored catalog's completion policy.

Serve packages require `context_capacity` to be a multiple of 64. Package export rejects
an unaligned context before writing the destination; it never rounds the logical
context silently. The model document omits `pool_capacity`: fixed backing derives
that physical capacity from the context. Qwen4Exp also supports
`--pool_backing=elastic` with an explicit `--memory_bytes` budget. Each QSA
page covers one logical context, and the pool can hold multiple physical pages.
`rows=1` and `max_sessions=1` retain the one-resident-request ceiling.
Numerical-only module generation and configuration inspection continue to
support arbitrary admitted context sizes.

The [hardware smoke test](../../build_tools/README.md#tinystories-hardware-smoke)
checks a locally exported Stories15M package on an AMD GPU. For other models,
validate the exported package with the compatible upstream Loom Serve runtime.

The bounded Llama serving profile is ordinary greedy text with one active request,
no draft/checkpoint/session/prefix cache, maximum prefill chunk T in1..512 and
context C between T and131072. It uses Serve's existing packed-epoch path with
one span. Physical KV pool capacity rounds C up to64 tokens. The native prepare
program checks that requested capacities match the generated program. The text
control policy retains the existing Llama chat framing and end-of-generation
mapping. Isolated Serve step execution is explicitly rejected. Its generated numerical roots share one row-parameterized model body. Reserved native
stage slots0/1 retain T/1 tags and returned native stage IDs. Every ordinary
assembly additionally registers the global2/4/8/16/32/64/128/256 buckets strictly
below its configured T. Singleton work uses decode; larger work uses the smallest
fitting bucket, falling back to the configured prefill root. Buckets at or above T
alias the prefill ID in the fresh44-byte control record, so non-power-of-two
capacities never register an oversized stage. Public roots retain the assembly's
family identity, including assemblies that reuse another execution backbone.
Existing cold
allocation, view/origin and cache geometry are retained.

Each `lib/architectures/<family>/epoch.loom` owns the public numerical epoch root,
a16-byte private selected-ID buffer, its private model invocation and final
publication to the request output. Each `model.loom` owns the private embedding,
repeated-layer and head sequence, writing only private selected IDs. The Qwen
head retains all four private projection/argmax rows; only result0 is published.
Llama and Gemma share host encode/issue/progress hooks in
`lib/serving/ordinary_control.loom`; their `control_core.loom` files supply the
family terminal policy. Qwen keeps its own host control.
`lib/programs/llama` contains its complete layer, attention,
FFN adapter and normalized vocabulary-selection programs. `lib/programs/ffn`
contains the shared FFN sequence; each profile selects its numerical packing
and normalization providers. Generated configuration supplies tensor bindings,
layer extents/quantization and capacities, without generating command order.
The epoch passes the existing ordinary packet directly to its model, without a
legacy control/history bridge, input token copy or private progress allocation.
One-token continuation uses the same root. For active input interval[B,B+N),
Llama writes compact activations0..N-1 and uses the descriptor's absolute position;
Qwen retains its packed activation placement. Llama snapshots descriptor.length
once in model-owned count scratch for all layers/FFNs. Public output_count0
preserves all16 output words; output_count1 writes only descriptor0's physical
slot0..15, independently of selected_rows[0]'s logical activation-row selection.
Canonical host encoding remains one resident row/span with compact output slot0;
unsupported batching, media, proposal and verification modes are rejected. The model build
returns its owned numerical module and configuration source. Maintained preparation
reads the same configuration to construct native cold allocation, row-view, origin
and KV geometry records. The exporter links that preparation module and writes its
native text serialization; no C++ geometry object or template rendering is involved. Named immutable parameters
preserve canonical GGUF keys; compiler-reflected packed root offsets are distinct
from file offsets.

The same converter can write a numerical module without a tokenizer, or inspect
configuration without loading maintained Loom products or creating a compiler context:

```sh
bazel-bin/tools/loom-port/loom-port \
  /path/to/model.gguf --output=/path/to/model.loombc
bazel-bin/tools/loom-port/loom-port \
  /path/to/model.gguf --configuration-output=/path/to/new-inspection
```

Inspection writes `numeric.loom`: the exact numerical configuration, including
publication token IDs and pure per-layer lookup functions. Adding `--tokenizer`
prepares package data and writes supplemental `serve-data.loom`, which contains no
second numerical configuration. Control joins the full generated input data/code;
numerical preparation uses only the numerical configuration and bound terminal-token
facts. Inspection is
output-only, and does not certify native materialization
or inference. It can accompany either export. Successful requested inspection remains
available if later native export fails; partial failed inspection is cleaned up.
Inspection and native destinations must be distinct, and existing paths are refused.
`--output` and `--output-dir` conflict; numerical module export rejects tokenizer/chat
flags. `--chat-template` requires a tokenizer. Serialization `--format` affects the
module only; inspection is always text and stays outside the generated serving package.

Bonsai Q1_0 checkpoints use the same Qwen3 exporter; they need no per-checkpoint
numerical source. Bind every matrix from its actual GGUF tag and shape:
Bonsai 4B has hidden width 2560 and query width 4096, and Bonsai 8B has a separate
output table while 1.7B/4B tie it to the embedding. Their factor 4 YaRN facts are
read from the GGUF, including each checkpoint's original context and base.

When reusing a cached Qwen tokenizer, verify its complete ID-to-piece inventory,
BPE merges and special-role IDs against the GGUF before exporting. A matching
chat-template hash alone does not establish tokenizer identity. Keep the original
embedded template and qualify generated token IDs and streaming separately from
numerical roots. Use meaningful bounded Serve queries and record whether
dependent decode actually executed.

The public C++ interface is `lib/loom_port/gguf_model_builder.h`:

```cpp
std::unique_ptr<GgufModelBuilder> builder;
if (!GgufModelBuilder::Open(gguf_path, &builder, &error)) return false;
GgufBuildOptions build;
build.library_root = library_root;  // explicit declared products/runfiles
build.prefill_capacity = 128;
build.context_capacity = 512;
GgufPackageOptions package;
package.output_directory = new_directory;
package.tokenizer = tokenizer_path;
std::unique_ptr<GgufConfiguration> configured;
if (!builder->Configure(build, &package, &configured, &error)) return false;
// These strings are precisely what the native construction consumes.
const auto& numerical_source = configured->configuration_source();
const auto& supplemental_source = configured->package_data_source();
return configured->WritePackage(context, workspace, &error);
```

For numerical-only construction, pass `nullptr` instead of package options to
`Configure`, then call `configured->BuildModule` and `BuiltGgufModule::WriteModule`
for a new text/bytecode file. Numerical configuration needs no tokenizer or supported
chat template. Configure performs no Loom product reads or linking; package
configuration compiles the selected Jinja source and uses the existing native tokenizer parser and bounded GGUF marker
scan. Empty resource/output roots are permitted for inspection. The result owns
copied facts, generated strings, options and resource root, and survives builder or
option destruction. Failed configuration preserves the caller's previous result.

The caller supplies native context/workspace synchronously when constructing the
module or package. The owned module retains its native dependencies. Both native
paths consume the prepared sources directly; they do not regenerate numerical
configuration. The library is `//lib/loom_port:gguf_model_builder`, independent of the
CLI target and flags. Its finite host mappers live in `lib/loom_port/architectures`;
model command order remains authored in Loom, while `tools/model` stays the shared
fact-reader library also used by the inspector.

For native exports the CLI locates the indexed Loom asset bundle beside the
converter, with a Bazel runfiles location for development builds. The wheel
ships one `loom-port.assets` bundle for the converter. Products are deduplicated
in bounded Zstandard frames, and the loader reads the frames containing the
required products. The developer `--library-root=DIR` override supplies an
unpacked product tree. The builder uses the declared BUILD inventory and
performs no product discovery for numerical-only configuration inspection.
Native normalization uses the maintained embedded
`lib/loom_port/materialize.loom` asset through the native pass API.

`//lib/loom_port:package_test` is the explicit real-asset source/bytecode,
relocation, missing-provider and safe-publication gate. It requires
`LOOM_PORT_TEST_GGUF`, `LOOM_PORT_TEST_TOKENIZER`, `LOOM_PORT_TEST_QWEN_GGUF` and
`LOOM_PORT_TEST_QWEN_TOKENIZER`. The maintained preparation tests are
`//lib/architectures/llama:prepare_test` and
`//lib/architectures/qwen35:prepare_test`; they invoke actual preparation through
observing native VM imports and inspect records, registrations and rejected
requests. Existing Serve is the end-to-end consumer for prompt/decode/replay and
real registration failure checks. Generation/loading alone does not establish
numerical parity or resolve independent model-fidelity work.

The converter also accepts the known Qwen3.5 0.8B UD-Q5_K_XL checkpoint.
It selects the architecture from the owned GGUF descriptor, not the filename:

```sh
bazel-bin/tools/loom-port/loom-port \
  /path/to/Qwen3.5-0.8B-UD-Q5_K_XL.gguf \
  --tokenizer=/path/to/qwen/tokenizer.json --output-dir=/path/to/exported-qwen \
  --context-capacity=512 --prefill-capacity=128 --format=bc
loom-serve --device=amdgpu --pool_backing=fixed --model=/path/to/exported-qwen/model.json \
  --listen=127.0.0.1:18081
```

Qwen numerical orchestration is maintained privately in
`lib/architectures/qwen35/model.loom`, behind the public root in `epoch.loom`.
Complete GDN/attention layer bundles retain their internal FFNs and qualified
numerical policies; the exporter selects and links the maintained product.

The generated Qwen3.5 package uses ordinary greedy text,
one active row/span, no MTP/vision or retained/prefix caches, T in1..512 and C from
T through262144. Its `generated.qwen_epoch` entry invokes the private model's
embedding, all configured hybrid layer bundles and selected-row normalized
vocabulary head, then publishes the selected private ID to the requested slot. It directly accepts the existing
epoch buffers. An experimental 0.8B T128/C512 configuration selects
`generated.qwen_decode_epoch` for stage1 and each one-token shape stage; other
configurations retain the original entry. Both roots share the same model body,
while the decode root specializes its static row count to one. Physical buffer
capacity, persistent GDN/KV state and stage order remain unchanged; unconsumed
residual scratch rows need not be rewritten. This experimental route has no
qualified performance claim. The owned prepare
program reports the complete convolution/recurrent GDN slot and paged KV geometry
so native request reset clears fresh state and subsequent chunks retain it. The
Qwen control policy combines generated source-derived controls with their matching
native terminal marker. The source supplies omitted prompt defaults.
For nonthinking greedy
chat, pass `enable_thinking:false` and `temperature:0`.

Source/bytecode export, relocation and failure tests share the package gate above.
Qwen preparation retains its distinct native state layout and registration policy.
End-to-end Serve acceptance and independent numerical fidelity remain distinct checks.


The retained layer state gate lives in
`lib/architectures/llama/testing/run_layer_validation.py`. It executes the actual
maintained layer wrappers and checks finite/nontrivial active output, exact
inactive residuals, reflected weight ranges, permuted cache-page crossings,
other-plane/prefix/suffix guards, continuation and reset. It is a state/ABI test;
independent arithmetic expectations remain in the operation/kernel suites.
Old-versus-new bitwise equality is temporary external migration evidence and is
not maintained as an independent numerical oracle. Real-weight FFN wrappers
still select actual Llama Q6-down layers0/1 and Q4-down layer3, and Qwen layers0/1.
The epoch packet tests now link maintained commands and the real relocated
unpack/scatter helpers, retaining their exact packet/token/cache expectations.

Package configuration compiles the actual selected GGUF chat template into prompt,
request, output/tool, completion and input controls. Native linking assembles these
controls with architecture execution hooks, shared greedy request policy and neutral
text helpers against the public hook contract. Native token binding validates consumed
GGUF globals and the analyzed terminal; numerical publication IDs are checked
separately. Missing providers, unresolved requested definitions, incompatible hook
signatures or mismatched tokenizers fail before publication. Numerical-only `BuildModule`
remains independent of those package checks.

## Chat-template selection

The default uses the checkpoint's stock Jinja template. `--chat-template=NAME`
selects a named source, and `--chat-template-file=FILE` explicitly replaces it
with a local Jinja file. These primary-source choices are mutually exclusive.
Use `--chat-template-fallback=FILE` to try the selected source first and use a
local alternative only when the primary fails with an unsupported-template
diagnostic. A used fallback prints a warning and records
`temporary_chat_template_fallback`; a passing fallback does not establish
stock-template compatibility. The diagnostic accumulator reports unsupported
features and source locations in the primary template.

`GgufPackageOptions::template_name` / `--chat-template=NAME` selects an explicitly named
template from the GGUF when needed. Supported literal and structural changes use the
same analysis/emission path as the original sources; unsupported constructs fail with
source diagnostics before publication. No response-profile option or fingerprint
catalog is required. Source-qualified reasoning metadata and USER continuation are
constructed with the generated controls; omitted request options remain absent.
Generation does not run the development synthetic conversation/assistant coverage
suite. Only templates requiring finite effort metadata execute source discovery,
stopping at the first active context and validating its exact source domain.
Other templates construct controls and USER products without native discovery.
The development qualifier retains the full differential source/selector/assistant
checks separately; missing synthetic coverage is not an export admission rule.
The model manifest stays unchanged. Runtime guard activation, a compatible published
runtime/pin and live Serve acceptance remain separate from this development
export path. The Qwen3.5 control `model_name` matches the package model name.
Llama retains its explicitly selected greedy text baseline. Qwen float tool arguments
remain functional through the existing JSON representation; exact Hugging Face float
spelling is deferred, while other declared rendering/token/output checks remain.

## Gemma3 text profile

The Gemma3 profile derives its 26-layer layout, effective local window and global
RoPE base from GGUF metadata. It uses plain stored-gamma RMS normalization,
GeGLU, tied Q8_0 embedding/output weights, and mixed Q5_0/Q4_K/Q6_K projections.
Local layers use a 512-token causal window; global layers retain full logical
context. KV storage remains fully paged, without ring eviction. Prefill capacity
is at most512 and is distinct from logical context capacity; context1024 permits
bounded prompts crossing the local-window boundary.

The selected turns template owns BOS and turn framing. Output preserves visible
whitespace; future structured conversations rerender canonical history and replay
it without claiming a cached prefix. Tools, reasoning options and media requests
are rejected. The matching tokenizer JSON is validated before optional compatibility
materialization. Its extra
added tokens may load, but encoded IDs outside the GGUF vocabulary are rejected
before numerical execution. Declared EOS and end-of-turn remain separate source
facts: the numerical publisher maps either raw stop to the canonical end-of-turn
ID. Additional compatibility stops and exclusions come from the central catalog.

SOURCE/BC component and direct epoch tests cover numerical anchors, inactive
scratch initialization, offsets, state ownership, dependent decode and local/global
window sensitivity. These bounded checks do not establish independent full-model
numerical fidelity or qualify every admitted context size.

## Generation platform

The CLI defaults to `--platform=auto`. It selects the gfx1151 recipe for a
visible gfx1151 device, uses the generic recipe for other supported gfx11
devices, and falls back to the generic recipe when no AMD GPU is accessible.
If visible devices report different targets, choose an explicit recipe.
The explicit recipes work offline.

| Generation selector | Use |
| --- | --- |
| `amdgpu:gfx11-generic` | Generic gfx11 generation and offline fallback |
| `amdgpu:gfx1100` | Explicit offline export for gfx1100 |
| `amdgpu:gfx1151` | Explicit Strix Halo generation |
| `spirv:vulkan1.3` | Portable Vulkan scalar/vector fallback |
| `spirv:vulkan1.3+coopmat` | Portable projection with cooperative-matrix prefill |
| `spirv:vulkan1.3+coop-matrix` | Portable MLA attention cooperative-matrix profile |
| `spirv:vulkan1.3+coop-experts` | Portable grouped experts with cooperative matrices |
| `spirv:vulkan1.3+coopmat+coop-experts` | Cooperative prefill and grouped experts |

The short selector `--platform=spirv` probes visible Vulkan devices and selects
cooperative projection prefill only when the required cooperative-matrix row is
available. Use a full selector for deterministic offline generation. The
portable products currently cover dense projections and QKV composition,
ordinary and latent attention, normalization and rotary work, routed experts,
and GDN, KDA, Mamba and short-convolution recurrent blocks. Admission still
depends on the architecture and codec combinations listed in
[component coverage](coverage.md); choosing SPIR-V does not broaden GGUF
admission.

The C++ selection is `GgufBuildOptions::platform`; prepared configurations
and built modules expose `platform()`. Inspection records the selection
without loading numerical products. Unknown recipes fail before publication.

The chosen BUILD-produced target resource is a mandatory numerical LINK input.
Exported SOURCE and bytecode retain the concrete wave32/wave64 requirements; a
missing selected resource fails rather than falling back to abstract targets.
Native LINK itself permits abstract `target.decl` inputs, so it does not certify
arbitrary modified provider blobs. Use the version-matched maintained resources.

This option does not choose a physical device. Serve still uses `--device` and
specializes kernels for its actual HAL profile, subject to the exported target
requirements. Exact gfx1100/gfx1151 compatibility tests do not add another
architecture. Other hardware-family recipes require implemented, qualified
providers; changing a target name alone does not supply them. GGUF extraction,
model configuration, text selection and numerical policy remain shared.


## Paired DFlash export

Pass a compatible immutable draft checkpoint alongside the target.

```sh
loom-port target.gguf --dflash=draft.gguf --platform=amdgpu:gfx1151 \
  --prefill-capacity=128 --context-capacity=512 --output-dir=paired-package
```

The converter validates the sidecar against the target. The maintained
profiles cover the Qwen3.5 GDN geometry with state width 128, 16 key heads,
48 value heads and a four-tap convolution, plus supported Qwen4Exp targets.
The draft must satisfy the head, proposal, context and tensor-layout checks
in the builder. A 16-row proposal uses the full verifier tile. Smaller
proposals use up to four verifier rows. Prefill capacity must fit the proposal
width and be at most 256 for the Qwen3.5
profile or 128 for Qwen4Exp. Context is capped by both the draft and 8192
tokens. The optional rank-256/top-16 DFlash2 selector has additional codec
constraints. Export preserves external weight references for both files.
Use a compatible Loom Serve runtime for speculative execution.

## Adaptive sparse table placement

Pooled Qwen4Exp packages can load their packed PLE table into the device
parameter bank or read selected rows from the original GGUF shard. The same
package supplies both execution graphs. Set `definition.options.table_placement`
in the Serve model JSON to `auto`, `resident`, or `file`. The default
`auto` uses the pool's reported byte budget at registration. It reserves KV
capacity before selecting the table placement. Explicit placement overrides
that choice, and resource admission still enforces the actual pool limit.
File mode requires a pooled text model. Keep every original GGUF shard
available for the lifetime of the model.

For another architecture, reuse `lib/programs/tables/placement.loom` for the
budget decision and `file_backed_rows{,_device}.loom` for indirect reads and
row caching. Supply the immutable tensor's key and exact packed row layout,
the row ID producer, and the row decoder. Emit the file branch's preparation
stages without any parameter binding to the full table. Run the producer before
the independent prefix and join the read fence at the first consumer. Publish
cache entries after the consumer completes.

Check both branches of the same package. Reflect the reachable banks to verify
that file mode omits the full table. Check exact greedy token and feedback
parity, exercise invalid reads, and measure cold and repeated requests with
the same prompt and context. Record device pool commitment and host peak
memory separately. Report the context actually exercised alongside the
configured and admitted context limits.

## Token compatibility conventions

`lib/loom_port/token_conventions.cc` owns the known token conventions that model
files may omit: missing role aliases, generation-stop markers and exclusions,
visible protocol markers and unused controls. The converter resolves actual IDs
from the GGUF, preserving raw declarations separately from effective policy.
Both numerical epoch and host publication use the same configured stop set;
canonical runtime termination does not rewrite the original chat template.

For example, a Flint tokenizer with `pre=flint` treats its existing `<|user|>`
and `<|observation|>` markers as generation stops in addition to declared EOS.
It does not prepend `<think>` or add a developer-role stop. Other tokenizers do
not acquire Flint's role-marker rule merely by containing the same spelling.

Every package includes `token-conventions.json` with applied rule IDs, source
roles/classifications, effective stops, exclusions, canonical terminal and repairs.
Serve export first uses an explicit `--tokenizer` file, then an embedded
`tokenizer.huggingface.json` string in the primary GGUF, then reconstruction from
qualified `tokenizer.ggml.*` metadata.

| `tokenizer.ggml.model` | Accepted `tokenizer.ggml.pre` |
| --- | --- |
| `gpt2` | Missing, `gpt-2`, `qwen2`, `deepseek-r1-qwen`, `qwen35`, `qwen4`, `lfm2`, `laguna`, `mellum2`, `llama-bpe`, `smaug-bpe`, `tekken`, `llama4`, `gpt-4o`, `granite-docling`, `minicpm5` |
| `gemma4` | Missing |
| `hybriddna` | `qwen2` |

Each selected tokenizer goes through the same native validation and compatibility repairs. Every package contains the
resulting `tokenizer.json`, referenced by a relative path in `model.json`.
Supply `--tokenizer` if metadata is missing, malformed, or unsupported.
Source files and model weights remain untouched. Export failure removes only
its newly created output directory.
No HRX changes, pin override, custom tokenizer format or runtime rule evaluator
is required. The converter and Serve load the same serialized tokenizer bytes.

Unused-control suppression uses normal Serve's existing skip-special decoding;
arbitrary external raw decoding with skip-special=false does not gain a native
UNUSED attribute through HF JSON. An unused GGUF padding ID outside the native
vocabulary is already non-decodable and needs no fabricated tokenizer entry.
Actual ID/piece mismatches, duplicate identities, incompatible matching flags and
ambiguous uncataloged role fallbacks reject before publication.
