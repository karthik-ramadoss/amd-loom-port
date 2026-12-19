# Loom Port component index

Start here when onboarding a model or extending an existing profile. This is the
maintained map of the owned pieces on this branch: where to call them, which
contracts constrain reuse, and where their tests live. The implementation,
BUILD closure and tests remain authoritative. This is documentation, not a
second operation registry or a generated-code format.

**Available** below means implemented in the linked source. It does not mean
every admitted dimension, arithmetic policy or device has independent numerical
qualification. Tests show concrete coverage, not a universal guarantee. Check
the caller's packing, precision, row/origin and state requirements before reuse.
Other branches and downloaded reference packages are not current coverage.

For onboarding, start with the target pipeline's required pieces and look them
up below. Record only candidate-specific reuse, extension, copied behavior and
missing pieces. Inspect uncertain matches at their owning source; different
dimensions or weight tags alone do not require a new model-specific operation.
Keep the architecture's layer loop and operation order in maintained Loom.

## GGUF export coverage

The [assembly registry](../architectures/assemblies.bzl) lists the export
families. The [descriptor rules](../../tools/model/architecture_spec.cc) and
[numerical binder](../loom_port/architectures/ordinary_decoder.cc) check each
checkpoint's metadata, geometry, tensor roles and encodings. A registered
family can still reject a checkpoint variant, tokenizer, or stock chat template.

| Family group | Registered GGUF architecture keys |
| --- | --- |
| Qwen and related decoder layouts | `qwen2`, `qwen2moe`, `qwen2vl`, `qwen3`, `qwen3moe`, `qwen3vl`, `qwen3vlmoe`, `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp`, `hunyuan-dense`, `hunyuan-moe`, `k2-horizon` |
| Llama, Gemma and other dense or mixed decoders | `llama`, `llama4`, `gemma`, `gemma2`, `gemma3`, `gemma3n`, `gemma4`, `mistral3`, `gpt2`, `falcon`, `phi2`, `phi3`, `starcoder2`, `nemotron`, `granite`, `internlm2`, `smollm3`, `olmo2`, `olmoe`, `command-r`, `cohere2`, `exaone`, `exaone4`, `seed_oss`, `nanbeige` |
| Routed, latent-attention and hybrid layouts | `gpt-oss`, `deepseek`, `deepseek2`, `glm4`, `glm4moe`, `bailingmoe`, `bailingmoe2`, `bailingmoe3`, `minicpm3`, `minicpm5_moe`, `minimax-m2`, `nemotron_h_moe`, `mimo2`, `ernie4_5`, `ernie4_5-moe`, `dots1`, `step35`, `inkling2_loop` |
| Short-convolution and other maintained layouts | `lfm2`, `lfm2moe`, `lfm3`, `lfm3-d1`, `flint`, `laguna`, `mellum`, `muse-glimmer`, `spark2_5` |

Mixtral uses the routed `llama` layout when GGUF declares experts. The same
`llama` family handles compatible small dense layouts such as SmolLM2-135M
and Yi-Coder. Granite-3B uses `granite`; Phi-3.5 uses the `phi3` LongRoPE
path with checked factor geometry. GPT-2 uses learned positions. The Qwen VL
assemblies and other multimodal backbones cover the registered text paths;
vision encoders and projectors require separate support.

DeepSeek2 covers absorbed MLA and routed experts. Nemotron H MoE combines
Mamba2, attention and routed experts; Ling 3.x maps to `bailingmoe3`.
MiniCPM5 MoE links under `minicpm5_moe`. Nanbeige binds repeated decoder
stacks. Inkling binds the declared loop pass count, including varying loops.
LFM2.5 uses `lfm2` or `lfm2moe` with the shared three-tap short-convolution
component. Gemma4 includes shared-KV readers that use the producer layer's
cache. The relevant tensor roles and context limits still apply to each
assembly.

### GGML encodings and tensor roles

| Storage class | Catalogued formats |
| --- | --- |
| Raw | F32, F16, BF16 |
| Classic and small-block | Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL |
| K-block | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| Importance-weighted | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS |
| FP4 | MXFP4, NVFP4 |

Q2_K, IQ3_XXS, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S and Q2_0 have numerical
providers for admitted projection and expert roles. Mixed-codec binding uses
the individual tensor tags, so a weight in the output head, an embedding,
a dense projection or a rank-3 expert bank can have a different format
from its neighbors. Some roles impose tighter block alignment, scale, and
shape requirements. The [GGUF catalog](../../tools/model/gguf_catalog.cc)
describes storage; [FFN binding](../loom_port/architectures/ffn_binding.cc)
and the [projection programs](../programs/projection/matrix.loom) enforce
operation-specific requirements. Consult the operation contract for a specific role or schedule.

### Tokenizer and chat-template coverage

The [tokenizer materializer](../loom_port/tokenizer_materialization.cc)
validates token IDs, merge tables and the metadata profile. See the
[exact reconstruction keys](gguf-export.md#token-compatibility-conventions)
for Qwen4, Granite Docling, MiniCPM5, Tekken, Llama 4, compatible GPT-4o-style
BPE metadata, Gemma4, legacy GPT-2 and HybridDNA. Check the metadata profile for
model variants such as Phi-4-mini, and use a matching tokenizer override
where reconstruction is unavailable.

The [Jinja compiler](../jinja/BUILD.bazel) handles bounded history
scans, count-guarded turns, complementary reasoning branches, singleton
tests, stable namespace captures, conditional tool framing, and recursive
argument nulls within their supported analysis domains. Unsupported features
can be collected with source locations rather than hidden by the first
failure. Package export can take an explicit
[chat-template fallback](gguf-export.md#chat-template-selection); a fallback
pass qualifies the supplied template separately from the stock template.

## Canonical ordinary configuration

[ArchitectureSpec](../../tools/model/architecture_spec.h) supplies the semantic
attention, rotary, source-publication and alias differences for Qwen2, Qwen3,
Mistral3, Llama, Gemma3, Qwen3MoE, Flint and GPT-OSS, alongside the migrated
SmolLM3/Phi3/Muse/Spark entries and Qwen2VL/Qwen3VL text backbones. The shared logical reader owns
metadata and standard tensor binding; the [ordinary numerical emitter](../loom_port/architectures/ordinary_decoder.cc)
uses existing projection, embedding and FFN operation contracts to validate
physical encodings and extents. Sizes and encodings within those contracts need
no family reader or emitter. Unmigrated custom families retain their own policies;
Dense and routed entries share metadata reading, tensor naming/rank/range
binding, numerical admission, geometry, capacity accounting and emitted tables.
The selected numerical operation retains any tighter physical operand bound;
configuration data does not widen fixed router or MXFP4 views.

[model_config.loom](../serving/model_config.loom) owns common declarations.
Architecture models retain public roots and operation order. Llama and Gemma3
keep their readable numerical layer sequences; the ordinary dense/routed
backbones call the shared [decoder layer](../programs/decoder/layer.loom). Each configured module
supplies one `loom_port.decoder.attention` and one `loom_port.decoder.ffn`: dense
Qwen2/Qwen3/Mistral3 share the [dense FFN](../programs/decoder/ffn.loom), while
Qwen3MoE, Flint and GPT-OSS retain their routed bodies. Attention preparation
remains family-owned; Flint/GPT-OSS select the shared sink-aware attention body.
Shared output normalization preserves F32 activation
math for raw F16/BF16 weights, and its named arithmetic mode adapts to the retained
projection ABI. Ordinary publication consumes the source-derived effective-stop
table, including exclusions, empty sets and ID0. Source publication uses the
assembly's typed `PublicationLayout`, ordered `PublicationTokenFacts.raw_stops`
and source terminal slot; the effective table deduplicates IDs, adds convention
stops and applies exclusions. Its count can differ from the raw slot count.
The numerical builder appends that canonical table, and the shared epoch
publisher maps its members to the request packet's terminal without changing
private winners or unselected output slots. Unused family raw-slot config is not
emitted for these canonical consumers. Execution capacity has one canonical fact,
`loom_port.serving.token_capacity`; model and bucket roots consume the same value.
One canonical attention pool key serves fixed and runtime-bound pools. Native merging, standalone formatting and
clone analysis supply declaration context without authored consumer copies.

The proof paths preserve biased H64/H128 plain Qwen2, H128 QK-normalized
plain/YaRN Qwen3, and adjacent-pair H128 YaRN with Q-only temperature for Mistral3.
Mistral geometry and adjacent-YaRN/temperature admission follow consumed operation
bounds. Resolved finite F32 facts, positive signed-index original context and
configured phase/temperature envelopes replace exact checkpoint parameter pins;
H128/full rotary and Q-only temperature remain. Maintained SOURCE/BC preparation
fixtures separately cover nonpower original context, zero scale and a large
original producing unit temperature. These bounded witnesses do not establish
uniform numerical accuracy over every admitted extreme. VL aliases remain text-only,
preserving M-RoPE sections, interleaving and deepstack guards. Configuration and
linked SOURCE/bytecode tests cover non-default shapes, mixed encodings, alias
roots, corrupt extents and transactional failures. Device and real-checkpoint
receipts remain separate qualification evidence.

Llama keeps its compatible arithmetic, adjacent rotary pow-step and optional
original F32 frequency tensor. Gemma3 keeps sqrt(hidden) embedding scale,
stored-gamma F32 normalization, four norms/GeGLU and local-unit/global-linear
rotary factors. Flint keeps independent boolean window/RoPE maps, required
source routing/window fields, sinks, leading dense layers and aggregated shared
width. Qwen3MoE retains normalized selected softmax and independent dense/expert
widths; GPT-OSS retains selected-logit softmax, biases, sinks and MXFP4 ranks.
All use canonical model/attention/pool/effective-stop facts and the shared F32
last-row normalization and epoch publisher. These configuration migrations do
not imply new Serve/template, numerical fidelity or performance qualification.

## Platform ownership

See [hardware implementation contracts](hardware-support.md) for the distinction
between linked schedule requirements, reusable algorithms and format facts,
and the existing-tool qualification path for another physical device.

The gfx1100 generation recipe uses exact gfx1100 targets with the shared gfx11
providers and baseline attention bindings. The generic recipe uses gfx11-generic
targets.
The gfx1151 recipe adds tuned products and early bindings.
The explicit gfx1201 recipe uses the portable dense and recurrent products.
Its RDNA4 WMMA provider selects eight F16 input elements per lane for the
shared LDS-staged projection tiles. Other projection shapes use the
portable vector or row schedules.

The SPIR-V
recipes link the backend-neutral products under `lib/platforms/portable` with
target declarations under `lib/platforms/spirv`; the default Vulkan selector
uses scalar/vector fallbacks and feature-specific selectors add cooperative
projection, MLA-attention or grouped-expert products. The portable projection
decoder covers F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K.
The scalar routed-expert fallback covers Q4_K and Q6_K, while the cooperative
profile adds Q8_0. These are provider capabilities, not automatic model-family
qualification.
[Platform registration](../loom_port/platforms.cc) owns target resources and
the shared provider inventory, including scaled-F16 projections, native
decode attention, narrow and wide attention, paged attention and Inkling
products. Additional capabilities are linked when the selected schedule
requires them. Native selection preserves provider predicates and priorities,
then materialization removes unused providers. Standalone component fixtures
supply their provider closure explicitly.

The scaled-F16 projection product under
`lib/platforms/amdgpu/gfx11/projection` owns Q4_K store, Q6_K store, fused Q4_K
gate/up/SwiGLU, base64 matrix tiles, wave32 fragment layout and launch geometry.
Shared projection operations own dimensions, preparation and encoding admission.
The platform H128 product alone owns the fixed split-context definitions;
Qwen2 retains its family-owned priority-30 attention adapter. Visibility alone
does not qualify every geometry or guarantee an identical numerical method.

The gfx11 `attention_h128_implementation` product is visible to every family.
Its operation-owned adapter selects the baseline H128/global/ungated GQA2 schedule for
exactly two query heads per KV head, with one wave per head and two heads per
64-thread workgroup. Multirow commands use a fixed two-query register tile per
wave, sharing each common-prefix K/V load across independent query states without
LDS or barriers. The original one-query entry and the two-query entry use one
shared traversal; singleton command selection and split/merge topology remain.
The existing F32 query/output, F16 cache, scale order,
causal descriptor and paged-cache contracts remain. Other head groups and raw
consumers without the selected product keep the original H128 default. The
separate singleton adapters below own grouped H64 selection. SOURCE/bytecode operation checks cover direct fallback,
eligible selection, missing reachable bodies and strict production requirements.
For singleton QH16/KH8 with capacity at least128, a valid count1 descriptor with
at least128 visible keys instead selects context partitions per query head and
a stable max-rescaled merge. The selected operation uses
`max(8,min(ceil(visible/32),64))` packed slots per head. Call-local partial storage
reserves the capacity-derived maximum of16 heads times130 F32 values per slot:
66,560B at capacity128,133,120B at512, and532,480B at2048 or larger. Its eight-slot
path preserves the original partition intervals and addressing; fixed-eight
entry points remain available to direct consumers. Short visible histories and
invalid descriptors retain wave32 through complementary device-derived launch
counts; other geometries and multirow schedules retain their existing providers.
Every consumed partial slot is overwritten before merge, with no persistent
state or required external clear. This keeps F32 Q/output, F16 KV,
scale/reduction policies and logical-versus-physical cache bounds unchanged.
The pure partition-count query is shared by launch preparation and merge. A
single packed-record query describes its maximum, denominator and128 accumulators;
fixed and adaptive Qwen/Llama wrappers derive their scratch extents from that
layout. These queries fold inline, leaving the existing launch schedule and
constant-eight specialization intact.

[Independent SOURCE/BC checks](../kernels/attention/testing/split_context/BUILD.bazel)
cover selector boundaries, signed-invalid descriptors, unequal maxima, dense and
unequal pooled capacity, adaptive partition boundaries and packed-stride reuse,
dirty append/reset transitions, inputs and guards.
Complete-operation measurements include count production and skipped-launch
costs; long-context component gains do not imply a model throughput gain.

The [grouped decode component](../platforms/amdgpu/gfx11/attention_decode.loom)
supports singleton H64/H128 with positive divisible QH/KH up to128 heads,
F32 queries/output and F16 dense or64-token-page cache rows. One Wave32 shares
each KV traversal across up to four query heads, including partial head groups.
Its [state contract](../kernels/attention/decode_state.loom) separates fixed
storage slots from active window-aware partitions. Each F32 record contains a
maximum, denominator and H unnormalized numerator values; finalization includes
an optional per-head denominator-only sink once. Query/cache/state/output origins
are independent, cache row padding is explicit, and invalid descriptors zero the
owned transient output without reading query/cache/map/sink data.
The split-context [SOURCE/BC fixtures](../kernels/attention/testing/split_context/BUILD.bazel)
cover this component with access checking, guarded tails and dirty replay.

The unconditional gfx11 `attention_decode_implementation` product publishes the
body and [nongated global singleton adapter](../programs/attention/decode_global.loom).
It consumes the common descriptor below, preserves the actual two-word count/base
prefix, and owns private64-slot state plus grid-only dynamic partition counts.
The [Qwen2 candidate](../kernels/attention/testing/split_context/qwen2_candidate.loom)
remains test-only after its meaningful short-control regression. The distinct
[native H64/H128 partition path](../platforms/amdgpu/gfx11/attention_decode_native.loom)
reuses the existing whole-head F32 scan with fixed64/128-workitem launch wrappers
and the shared raw-state/combiner policy. The
[scalar defaults](../programs/attention/decode_scalar.loom) remain available to raw
consumers without the native product. Its
[structural singleton provider](../programs/attention/decode_native_h64.loom)
admits positive divisible QH/KH up to128, H64/H128, logical capacity1..262144,
dense storage or an aligned64-token-page pool, and the common descriptor's stride
bounds. Multirow calls retain scalar defaults; qualified GQA2 providers retain
their existing priority and schedules. Pool geometry remains ordinary configuration
until serving binds its late key. There is no Qwen-only head or capacity selector.
The unregistered legacy GQA6 source is retained only by regression fixtures.

The native component also exposes explicit-cache singleton window/sink composition.
It reuses the visible-interval partition policy, keeps raw state KV-only, and
defers sink-bearing one-part output to the existing sink-aware combiner. Windows
above logical capacity retain the existing visible-prefix clamp. These component
entries serve structurally admitted GPT-OSS H64 and Flint H128 singleton sink
callers. G8/H64 and G8/H128 multirow calls also select the shared donor-derived
prefill evaluator for static rows17..512 and at least17 valid active rows, with
explicit cache/page/stride/origin/window geometry and typed per-head sinks. The
sink seeds maximum=sink, denominator=1 and numerator=0 once; it contributes no
value and is not repeated per key tile. Count-derived permission controls only
complementary launch grids; the native body retains its static row extent and
owns short/invalid/nonadmitted zero publication. Other ratios keep their prior
scalar path. Model-owned preparation, rotary/normalization/bias and publication
remain intact. Borrowed typed sink views retain their origins through the shared
evaluator and materialize at kernel launch. Focused SOURCE/bytecode checks cover
F64 sink normalization, non-half dense queries, local513/128 boundaries, partial
inactive zeros, shifted views, no-work grids and selected/fallback routes. Existing
per-layer state/reset/ABI evidence is reused rather than replayed. This component
does not establish checkpoint quality; GPT-OSS original-chat support retains its
separate missing-clock frontend limitation.
The common descriptor separates pure cache/shape facts from its unchanged
global/nongated/nonsink admission.

LFM3, Laguna and Muse-Glimmer H128 singleton callers use the same native window
composition with one [post-normalization gate](../kernels/attention/decode_gate.loom).
LFM3 supplies a sigmoid head logit and its attention cache ordinal; Laguna supplies
a softplus head logit with the actual per-layer head count/window; Muse supplies
its already computed elementwise sigmoid factor. The gate runs once after either
one-part normalization or final combination, with each owner's original multiply
flags. Invalid control writes positive zero without reading gate or prior output.
H128/G4 head-sigmoid and G16 prepared-element prefill also share the tiled
evaluator at static rows17..512 with at least17 valid active rows, including
partial chunks and capacity-clipped prefixes. The existing count helper controls
complementary launch grids; numerical bodies retain the original static extent
and zero inactive output without reading its query/gate rows. Global and local
window semantics and each gate's original arithmetic remain unchanged. Short,
invalid and unsupported cases retain the [architecture-owned defaults](../programs/attention/decode_gated_scalar.loom).
Focused F64/route/capacity-boundary checks and one short smoke per changed interface
supplement reused state/ABI evidence. Preparation, gate projection/activation and
cache publication remain model-owned.
Phi3 and MiniCPM3 custom-preparation H128 callers, and the shared LFM2/LFM2MoE
H64 backbone, use the existing global singleton native-or-scalar family directly.
Their partial rotary, MLA preparation/value padding and compaction, checked packets
and attention-cache ordinals remain model-owned. Raw/default and multirow calls
keep the original scalar kernel; these callers do not acquire unrelated GQA2
short-prefix policies. LFM2's existing global evaluation remains global.
Maintained [SOURCE/bytecode fixtures](../kernels/attention/testing/split_context/BUILD.bazel)
cover independent anchors and old scalar parity, real caller geometries/windows,
dirty reset, paged/dense storage, and a separate H64/H128 gate epilogue with shifted
origins and inaccessible invalid gate extents. These bindings do not qualify wider
gated heads, complete model accuracy, GQA KV sharing or physical combine suppression.

Actual Qwen2.5-0.5B H64 and Qwen2.5-1.5B H128 generated SOURCE/BC roots have bounded
state/reset and known-answer/Serve evidence. At Q12/K2/H128/C4096/P4096, the complete
prepared operation improves short32 by12.7%, long4096 hot by1.404x and streaming
by1.835x against the original split caller. These finite points do not qualify
every admitted geometry or establish model throughput. The prior named H64
prepared-operation tradeoff remains accepted and visible: +2.226us/+16.02% short
regression with15.17x hot and17.42x streaming long4096 gains. This waiver does not
extend to other regressions. The
[Llama phase0 adapter](../programs/attention/adjacent_rows.loom) preserves native
short-prefix precision and the existing visible2048 split policy. Singleton phase0
selection uses the common H64/H128 divisible-head/cache descriptor at context>=2048,
rather than a QH24/KH8/H128 allowlist. The retained fallback owns short and invalid
work. Legacy phase1 remains native. H128/G3 phase0 prefill admits static rows17..512
and at least17 valid active rows through the shared descriptor/count policy,
including fresh and mixed prefixes, dense or sufficiently backed paged caches.
The existing normalized-half P/PV policy below absolute position256 and F32
policy afterwards remain unchanged; this boundary is arithmetic, not a timing
cutoff. Other head geometry and short/invalid work retain native/A3 selection.
Focused SOURCE/bytecode production-adapter checks preserve staged and legacy
anchors, inactive zeros and the strict packet; one short actual-model interface
smoke supplements reused state/ABI evidence. No new throughput gain is claimed.
Query preparation, KV publication, projection/residual and persistent model state
remain with each caller. These adapters do not admit windows, sinks or gates through
this first common descriptor; isolated support is not a consumer binding.

The initial H128 launch checkpoint retained count preparation, producer and combine
submissions, including a combine event at zero grid. The generalized component
retains that boundary; one-part local normalization does not eliminate submission.
Llama's complementary native fallback adds its command to the complete
operation. The operation's short and long costs require their own evidence;
component measurements do not establish model throughput or every geometry's gain.
The actual checkpoint state witness reuses
[run_epoch_validation.py](../loom_port/testing/run_epoch_validation.py) with
`--singleton-late-history` at T8/C4096: emitted singleton roots, predicted-ID
feedback across255/256 and2046/2047/2048, mapped pages, dirty reset and SOURCE/BC
state/output guards. Its prior history is defined synthetic K/V, not real-text
prefill or a checkpoint-accuracy oracle. Other family bindings and common gated,
windowed or sink operation qualification remain separate.

Independent numerical fixtures include full/tail rows, the shared-epoch active1
case, nonzero origins, unequal physical pools, guards and append/reset state.

Explicit Q4_K/Q6_K `_m128` and `_m256` providers share the
[large-tile body](../platforms/amdgpu/gfx11/projection/scaled_f16_tiles.loom),
the existing half-FMA codecs and the ordered F16 contraction motif. Their physical
rows must be divisible by128/256, respectively, and output columns by128.
The128x128 schedule retains depth1/unroll4;256x128 uses depth2/unroll1 to bound
fragment unroll while retaining explicit LDS read-ahead. Both reuse retired
activation LDS for inverse scales after the final K-loop barrier. The canonical
64x64 provider and normal model selection remain unchanged.
[Operation-owned tile fixtures](../programs/projection/testing/matrix/tile_fixtures.py)
cover prepared/complete cuts, independent typed anchors, active prefixes, nonzero
buffer origins, guards, exact inactive zeros and explicit64 fallback for logical129/
physical192. SOURCE/bytecode modules and checks live in the adjacent BUILD file.
Measured complete-operation improvement of the256 schedule over its original
unrolled policy does not establish superiority over64/128 or model throughput.
On gfx1151, full unpadded Q4_K rows select M256 regular/residual storage only at
C>=256, K>=2048 and N>=2048 with the kernel's native divisibility. Smaller or
skinny shapes retain the existing schedule. Direct checked gated preparation
uses M256 for K>=1536 and either C>=512 with N>=3072 or C>=256 with N>=6144;
its runtime rejection flag still replays overflowed full rows and every partial
row through the prior fallback.
These are measured hardware contracts, not model-family or exact-shape lists.

The experimental [paired Q4_K/Q8_1 schedule](../platforms/amdgpu/gfx11/projection/q4k_q8_pair.loom)
is available through explicit source linking only; model routing does not select
it. It shares a decoded Q4 fragment across two canonical Q8_1_x4 activation rows,
with separate F32 sums and per-row scale/sum correction. Its contract admits
1..16 rows, width256..32768 multiple256, and1..32768 output columns. Count is an
active prefix; negative or oversized counts mean zero active rows. It writes
zero to consumed inactive rows and skips their packed input reads, including
an absent second row in the final pair. [Independent SOURCE/BC checks](../platforms/amdgpu/gfx11/projection/testing/packed_pair/BUILD.bazel)
cover prepared and complete packing paths at M1/7/8,K2048,N1024, active prefixes,
unchanged operands and exact allocation guards. This bounded component coverage
does not qualify other shapes, performance or model adoption.

Canonical policy1 Q4_K projection selects the
[four-row schedule](../kernels/projection/q4k_q8_quad.loom)
for full logical/launch extents C4..16, zero row/count origins, dynamic count
and N<=32768, retaining the existing K256..32768/multiple256 contract.
It shares one decoded weight fragment across four independent F32 row sums,
with the original canonical Q8_1_x4 metadata and reduction policy. It computes
**every logical row irrespective of count**, masking only rows beyond C in
the final group. Callers still supply a defined full-row canonical packet;
active-prefix zeroing belongs to preparation. C1, partial launches, other
origins/fixed counts and larger extents retain the original provider.
The same [operation-owned SOURCE/BC checks](../platforms/amdgpu/gfx11/projection/testing/packed_pair/BUILD.bazel)
exercise public prepared/complete paths with independent scalar wire goldens,
nonzero inactive rows, invalid counts, odd groups, column tails, readonly
operands and allocation guards. Native materialization checks verify selection
and fallback admission. These finite checks do not qualify every consumer or
establish model throughput; performance evidence remains workload-specific.

The [shared small-row body](../kernels/projection/packed_q8_small_rows.loom)
owns row/channel mapping, canonical reductions and guarded stores for Q4_K and
Q6_K wrappers. The experimental pair retains count validation; canonical quads
pass the full logical row extent. Q6_K uses the same bounded four-row selection,
intersected with its existing K256..27648/multiple256 range. Its original provider
retains all unsupported shapes, origins and fixed-count cases, including wider
output domains. Q6 packet decoding and signed-dot arithmetic are shared by the
original scalar path and the four-row adapter, preserving nested part/block sums.
Independent [dense small-row checks](../programs/projection/testing/matrix/dense_small_row_fixtures.py)
include signed high-bit/scaled Q6 wire anchors, row/column tails, actual Qwen2.5
projection geometries and canonical count independence in both representations.

On gfx1151, Q6_K decode projection at T16, K9728 and N>=2560/multiple32 uses the
[shared row-coarsened schedule](../platforms/amdgpu/gfx11/projection/q6k_decode_t16.loom);
other row, width, column and codec regimes retain the incumbent projection routes.

Q5_K reuses that outer body and Q4_K's unsigned-code traversal through a static
codec binding; only the existing Q5 decoder and 176-byte block layout differ.
Canonical Q5 launches of 4..16 rows may address a logical prefix of larger
retained storage (up to the existing 2048-row packed-operation bound), with
N<=32768 and the existing K256..32768/multiple256 contract. Configured physical
capacity and exact weight-byte checks precede selection. The quad receives only
the launched extent, preserving packet/output storage beyond that prefix.
Other origins, fixed counts, small/large launches and wider outputs use the
unchanged scalar provider; Q4/Q6 retain their full-span selection requirement.
Dense fixtures independently cover fifth bits, six-bit scales/minima, signed
scales, multiple blocks, complete prefix preparation and bitwise retained tails.
The higher-level prepared-rows API retains its separate 512-row capacity bound.

The public builder and CLI select the recipe during generation; Serve selects
its actual device later. Component fixtures explicitly include the maintained
target provider. Model/configuration, codecs, arithmetic policy and other shared
numerical helpers are not duplicated per platform. These source boundaries enable
later providers; they do not qualify an unimplemented GPU family or backend.

## Shared numerical pieces

The initial 1024-wide, 28-layer Qwen3 Q4_K/Q6_K profile opts into finite token capacities through the shared
[assembly generator](../../build_tools/model_assembly.bzl). Its additional
2/4/8/16/32/64/128/256-row roots call the existing parameterized model body;
the maximum-capacity and singleton roots remain available. Preparation registers
only buckets smaller than maxT. Control selects the smallest fitting bucket for
the actual workload, retaining maxT allocations and cache strides. Other families
keep their existing two-command routes. Other Qwen3 geometries or per-role
format layouts also retain two commands and the original private state size;
their exported shape wrappers execute maxT until separately admitted.
Preparation and control tests cover
SOURCE/bytecode selection, nonsequential returned IDs and nonpower maxima; linked
numerical checks verify actual row counts and maintained short-row policy. These
checks establish component behavior, not real-model performance qualification.

Use the owning operation/interface and its declared dependencies; do not import
an entire architecture merely to reach a helper. Some shared helpers retain
historical family names or paths. Their actual signature and body determine
reuse, not the name. `R` means read, `W` write and `RW` read/write; the effects
below summarize roles and do not grant unspecified aliasing or access regions.

Numerical component ownership is explicit:

- [Projection selection](../programs/projection/selection.loom) owns shared
  format/method classification, short-row and bulk eligibility, row extents and
  packing policy. Matrix, QKV and prepared/bulk adapters use these decisions
  without changing their existing numerical methods. In particular, large
  Q4_K/Q6_K matrix products retain scaled-F16 preparation while canonical packed
  callers retain their packed route; explicit format-specific optimization
  entrypoints delegate through this owner. Model depth/span admission stays
  separate from shared prefill eligibility; matched legacy QK numerical/layout
  compatibility is also single-owned here.
- [Policy-driven dense projection](../programs/projection/dense.loom) owns
  existing ordinary, permitted Q5_K/Q8_0 scaled-half and finite block32 method
  selection. Arithmetic permissions preserve numerical defaults; callers bind
  geometry, tags and buffers. `q5k_matrix`/`q8_matrix` remain thin compatibility
  adapters with their original stricter geometry admission. The shared gated
  operation similarly keeps default canonical Q5 separate from permitted finite
  Q5 half-weight gate/up; Qwen and Inkling use these common operation seams.
- [Packed projection](../programs/projection/projection.loom) owns format dispatch
  and packing; [prepared rows](../programs/projection/prepared_rows.loom) owns
  per-operand policy, defined canonical input and shared policy-QKV preparation.
  The QKV helper prepares one packet per used policy and keeps Q/K/V widths and
  formats independent. Llama attention supplies geometry/weights and retains its
  rotary, cache and attention sequence.
- [Matrix projection](../programs/projection/matrix.loom) owns matmul/QKV storage
  and scheduling composition. [Packed gate/up](../programs/ffn/gate_up.loom) and
  [matrix gate/up](../programs/ffn/matrix_gate_up.loom) own FFN fusion/fallback
  composition. [Activation launches](../kernels/elementwise/swiglu_launches.loom)
  and the [fused Q4 body](../kernels/projection/q4k_swiglu.loom) keep the original
  arithmetic and predicates, separate from ordinary projection and residuals.
  Eligible canonical singleton matrix callers share the paired body through a
  count-aware entry; count0 preserves dirty output bytes. The legacy raw paired
  ABI and wider/multirow/Q5 paths remain separate. Connected fixtures compare
  the actual1024x3072 caller bitwise against the original composition.

The owning BUILD targets expose separately merged component products and exact
source memberships. Direct component linking supplies each dependency once;
fragments do not embed transitive providers. Existing architecture products merge
the owned source memberships once, so embedding/decoder helpers shared with
projection remain single physical inputs. Their native loader still receives one
architecture implementation plus selected platform products. Do not combine a
serialized component with its raw members or a complete architecture product.

The gfx11 Q4_K and Q6_K scaled-F16 wrappers share one complete
[projection body](../platforms/amdgpu/gfx11/projection/scaled_f16.loom), including
the full K loop, staging, barriers, inverse restoration and inactive stores.
Its per-invocation static controls select the existing
[F16 contraction motif](../platforms/amdgpu/gfx11/matrix/mma_f16.loom): production
wrappers retain depth1/unroll4; matrix fixtures also exercise depth2/unroll1.
Codec half-rounding and Q6 byte alignment remain encoding-owned. These component
witnesses do not qualify every motif setting or model throughput/adoption.

| Piece / entrypoint | Source and build owner | Current contract and operand effects | Existing proof entrypoint |
|---|---|---|---|
| Quantized projection: `llm.projection.pack_input`, `llm.projection.project_packed` | [Composition/interface](../programs/projection/projection.loom), [BUILD](../programs/projection/BUILD.bazel) | Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, IQ3_S, IQ2_S, Q1_0 and Q3_K selected by actual weight tag. R input/weight/count; W packed activations/output. Canonical and compatible policies have different active-row/packing semantics. See format bounds below. | [Native materialization](../programs/projection/testing/materialization_test.cc), [build-generated independent operation checks](../programs/projection/testing/fixtures.py), [BUILD](../programs/projection/testing/BUILD.bazel). |
| Matrix projection: `llm.projection.matrix`; shared QKV: `llm.projection.matrix_qkv`; gate/up: `llm.projection.gated_matrix` | [Shared operations](../programs/projection/matrix.loom), [gate/up](../programs/ffn/matrix_gate_up.loom), [input preparation](../kernels/projection/scaled_f16.loom), [half-FMA weight staging](../kernels/projection/f16_staging.loom), [selected gfx11 product](../platforms/amdgpu/gfx11/projection/BUILD.bazel) | Q4_K/Q6_K scaled-F16 matrix projection, with canonical Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q5_K/IQ4_XS/IQ4_NL/IQ3_S/IQ2_S/Q3_K/Q1_0 fallback at all capacities; fused gate/up remains Q4_K. Scaled-F16 routes use power-of-two-scaled F16 activations, half-rounded weight scale/bias followed by one half FMA for code*scale+bias, and F32 matrix accumulation/output. This differs from full F32 dequantization followed by one final half conversion. For Q4_K/Q6_K, static capacity T<=16 uses canonical packed projection and T>=17 uses base64 WMMA with Tp=ceil(T/64)*64. Canonical-only formats retain logical T-row writes and leave the padded tail untouched. Q/K/V share preparation within each selected policy while retaining independent tags/widths; short gate/up shares one prefix copy and canonical pack. Ordinary decode uses its separate T1 stage. With a larger prefill capacity, runtime active N controls preparation/consumption. Count-guarded providers skip wholly inactive 64-row tiles; partial-tile output stores mask inactive rows to exact positive zero while preserving active-row arithmetic. For the scaled-F16 route, exact zero for every inactive/padded row is the accepted contract, including cases where the previous unguarded half-weight staging produced inactive NaNs. The fixtures provide bounded numerical evidence; no performance qualification is implied. Input R only on active prefix; preparation W defines all Tp rows/scales for the scaled-F16 route, including exact zero padding; its matrix W produces Tp output rows. No input/output alias. | [Independent scalar golden generator](../programs/projection/testing/matrix/fixtures.py), [component BUILD](../programs/projection/testing/matrix/BUILD.bazel): Q4/Q6 dyadic exact cases, actual Q/V/O/down dimensions and fused gate/up; bitwise preparation/padding witnesses across T17..512 and N1..511. [Shared preparation fixtures](../programs/projection/testing/matrix/shared_preparation_fixtures.py) add exact nonzero mixed-format QKV, short gate/up and packed-byte checks with independent anchors and matched bundle benchmark declarations. [Explicit real-weight qualification helper](../programs/projection/testing/matrix/real_assets.py) requires immutable GGUF/index/tools; availability is separate from a particular model's full fidelity. |
| Residual projection: `llm.projection.matrix_add_residual` | [Shared composition](../programs/projection/matrix.loom), [dot-preserving epilogues](../kernels/projection/residual.loom) | Canonical Q4_K/Q6_K at capacity1 reuse the plain dot/coordinate motifs, then apply the existing count-aware residual add in the output owner. Input/weight/count R; residual RW and disjoint. Count0 preserves residual bits. Removes the projected temporary and separate residual launch. Prefill Q4_K/Q6_K capacities17..512 and N multiple64 use padded scaled-F16 input and a residual view of exactly the logical row capacity. Fully active base64 tiles use fragment adds. Partial tiles reuse input LDS and store only rows below both the count and logical capacity, preserving inactive residual bytes. Plain, singleton, strided/raw and explicit large-tile bodies retain their original contracts; other formats/capacities keep the separate matrix plus residual. Existing callers benefit through this shared join; separate Qwen35 FFN caller routing is unchanged. No postnorm is moved. | [Admission/route checks](../programs/projection/testing/materialization_test.cc), [SOURCE/BC independent anchors, exact old/new parity, guards and inactive rows](../programs/projection/testing/matrix/residual_fixtures.py). Full-model qualification limits remain task evidence. |
| gfx11 F16 contraction: `llm.platform.gfx11.mma_f16_16x32x64` | [Motif](../platforms/amdgpu/gfx11/matrix/mma_f16.loom), [contract](../platforms/amdgpu/gfx11/matrix/README.md), [BUILD](../platforms/amdgpu/gfx11/matrix/BUILD.bazel) | One wave32 computes A16x64 times transposed B32x64 into two F32 accumulator fragments. Independent F16 row strides64..256/multiple8; per-application fragment depth1..4 and unroll1..4. Depth1 uses serial unrolling; larger depths select recurrence-scheduled LDS read-ahead. R ready immutable operand tiles/initial fragments; returns updated fragments. Caller owns all staging/barriers, format/scales/masks and stores. Dense Q8 and grouped NVFP4/Q8 expert kernels share the motif; their different outer tile geometries remain caller policy. | [Independent SOURCE/BC anchors](../platforms/amdgpu/gfx11/matrix/testing/fixtures.py), [tests](../platforms/amdgpu/gfx11/matrix/testing/BUILD.bazel): unequal/padded strides, subgroup origins, independent schedules, nonzero initial fragments, chaining and guards. Negative compiler fixture rejects illegal stride/depth/unroll. Existing dense/expert/FFN component checks remain consumer gates; no whole-model performance claim. |
| Explicit Q8 scaled-F16 projection: `llm.projection.q8_matrix` | [Common operation](../programs/projection/dense.loom), [legacy adapter](../programs/projection/q8_matrix.loom), [Q8 half codec](../kernels/projection/q8_f16_staging.loom), [gfx11 wrapper](../platforms/amdgpu/gfx11/projection/q8.loom) | Opt-in Q8_0 weight provider used by Inkling2; generic matrix Q8 defaults remain canonical. Capacity1..512, K256..32768/multiple256, N64..32768/multiple64. Capacity<=16 retains canonical packed projection; larger capacities share the Q4/Q6 base64 full-K body with Q8 signed-half conversion and half multiplication, preserving the distinct Q8 rounding policy. Eight physical34-byte Q8 blocks form each shared K256 row-stride unit; the wire format remains unchanged. | [Independent prepared/complete Q8 checks](../kernels/experts/testing/compressed_mma_fixtures.py), SOURCE/BC compressed_mma targets: exact half staging, partial second row tile, dead tiles, inactive zeros, input preservation and output guards. R count/active input/weights; W padded output with inactive rows zero. Other admitted dimensions require consumer qualification; component nonregression is separate from full-model throughput qualification. |
| Explicit raw-storage scaled-F16 matrix: `llm.projection.raw_scaled_f16_matrix`, `llm.projection.raw_scaled_f16_prepared` | [Operation](../programs/projection/raw_f16_matrix.loom), [typed codecs](../kernels/projection/raw_f16_staging.loom), [thin gfx11 binding](../platforms/amdgpu/gfx11/projection/raw_f16.loom) | Opt-in F16/BF16/F32-weight storage (tags1/30/0) with scaled-F16 activations. F16 loads unchanged; BF16 widens exactly to F32 then narrows once to F16; F32 narrows once. Complete C17..512, K256..32768/multiple256, N64..32768/multiple64, exact N*K*(2/2/4) bytes; output round-up-to64 physical rows. Prepared physical rows64..512/multiple64, depth/factor1..4. The existing F16-only entries forward with the same admission. One maintained complete Q4/Q6 body owns staging/full K/MMA/restore/stores. R immutable/disjoint count/input/weight/factors; W full padded output. Caller supplies stable count [0,C] or [0,physical rows] for prepared. Prepared inactive half rows and both factors must be positive zero; active factors match `prepare_scaled_f16`. Current raw original-F32-activation routes/C1/16 allocation remain unchanged; forced small matrix rejects. Narrowing changes range/precision: finite active weights may overflow or underflow half; this policy is not interchangeable with original-F32 arithmetic and has no automatic model adoption. | [F16 controls](../programs/projection/testing/matrix/raw_f16_fixtures.py), [all-storage subjects](../programs/projection/testing/matrix/raw_half_fixtures.py): independent wire/cast anchors (signed zeros, ties, normal/subnormal/overflow), typed/math products, guards/immutable inputs, active0/1/tail/full, K256/512 and synthetic reference-role BF16 K1536/N8960, F32 K1536/N256 prepared/complete cuts. Exact positive dyadic/codec/inactive/guard checks and existing rounding-rich WMMA tolerance retained. Separate range diagnostics observe active overflow/underflow gaps and preserved original-F32-activation baselines; these are not passing model compatibility. No selected-model/adoption/performance qualification implied. |
| Grouped scaled SITU experts: `llm.ffn.scaled_situ_experts` | [Composition](../programs/ffn/scaled_situ_experts.loom), [gfx11 projection](../platforms/amdgpu/gfx11/experts/compressed_mma.loom), [codec](../kernels/experts/nvfp4.loom), [BUILD](../kernels/experts/testing/BUILD.bazel) | Explicit T1..512, 128 experts, fanout8, D2304/F1152; all weights NVFP4 or Q8_0. Stable assignment grouping and 16-row padding precede activation preparation, gate/up MMA, scale restoration, SITU, down MMA and slot-ordered mixture. NVFP4 retains per-expert F32 outer scales; Q8 bypasses them. R count/active input/IDs/mixture/weights/scales; W output, owns invocation-local scratch. Invalid selected IDs contribute zero; inactive rows write zero. No router, residual or persistent state. | Independent [codec](../kernels/experts/testing/nvfp4_fixtures.py), [grouping](../kernels/experts/testing/grouping_fixtures.py), [preparation](../kernels/experts/testing/grouped_preparation_fixtures.py), [leaf projection](../kernels/experts/testing/compressed_mma_fixtures.py) and [full-dimension FFN](../kernels/experts/testing/scaled_situ_fixtures.py) SOURCE/BC checks. Composition witnesses T17/active2; full capacity, exact-model numerics, dedicated decode and performance remain consumer work. This adds no GGUF family admission or model registration. |
| Direct T1 SITU experts and gfx11 F32 contraction | [FFN](../programs/ffn/direct_situ_experts.loom), [kernels](../platforms/amdgpu/gfx11/experts/situ_decode.loom), [motif contract](../platforms/amdgpu/gfx11/vector/README.md), [Q8 codec](../kernels/projection/q8_values.loom) | T1, E2304/F1152/X128/top8; F32 activations and decoded NVFP4/Q8 weights, per-expert NVFP4 scales before SITU/mixture. Three-wave gate/up, two-wave down; shared lane dots and wave sums. Invocation scratch110592bytes, three launches; no grouping/F16 preparation. Count/ID guards dominate numerical reads; invalid/inactive rows write positive zero. R immutable input/count/IDs/weights/scales; W output, no alias or retained state. Existing families/prefill policies are unchanged. | [Independent stage and optional actual-row generator](../kernels/experts/testing/compressed_decode_fixtures.py), [full FFN](../kernels/experts/testing/direct_situ_fixtures.py), [binary64 motif anchors](../platforms/amdgpu/gfx11/vector/testing/fixtures.py), [BUILD](../kernels/experts/testing/BUILD.bazel). Component tests do not qualify whole-model decode/root selection or throughput. |
| Shared matrix SwiGLU FFN: `llm.ffn.matrix_swiglu` | [Composition](../programs/ffn/matrix_swiglu.loom), [BUILD](../programs/ffn/BUILD.bazel), [shared dense decoder adapter](../programs/decoder/ffn.loom) | RMS -> independently tagged gate/up projections and SwiGLU -> independently tagged down projection -> active residual update. Existing eligible Q4_K fused routes remain selected. R gamma/weights/count; RW residual; owns local intermediate buffers. Reuses existing matrix arithmetic policies and inactive-row handling; no model-wide FFN variant registry. | Existing Qwen3 layer/matrix checks and [Qwen2 configured-layer fixtures](../architectures/qwen2/BUILD.bazel). |
| Plain H128 Q/K preparation: `llm.decoder.prepare_plain_qk_h128` | [Shared operation](../kernels/decoder/plain_qk.loom), [SOURCE/BC fixtures](../kernels/decoder/testing/plain_qk_fixtures.py) | Rows1..512, heads1..128, logical capacity1..262144. Explicit full128 NeoX or adjacent-pair rotary, or bit-preserving NoPE load/store; Muse selects adjacent pairs and Smol selects NeoX. No gamma or bias. R epoch/projection; W disjoint output, exact positive-zero inactive/invalid rows. Learned Q/K normalization is a separate caller stage. | Independent positions0/1/63/64/4095, counts/poison/guards, shifted descriptor origins, signed zero and paged F16 cache rounding. Curated operation is independent of Smol family/text qualification. Shared [frequency anchors](../kernels/attention/testing/yarn/frequency_fixtures.py) test rounded exp at finite endpoints and positive powers above63; plain finite[-80,80] uses the existing wider reduction, preserving its native fallback outside that range and YaRN's separate power scaling. |
| QKV bias adapters: `llm.decoder.prepare_qk_bias_h64`, `llm.decoder.prepare_qk_bias_h128`, `llm.decoder.add_bias_active` | [Implementation](../kernels/decoder/qkv_bias.loom), [BUILD](../kernels/decoder/BUILD.bazel) | First: add F32 bias then full H64 or H128 NeoX RoPE, without head normalization; R projection/bias/epoch, W disjoint rotated output, inactive rows zero. Second: R bias/count, RW projected active values in place, inactive rows preserved; width1..32768 with guarded partial tiles, including128 and896. Rows1..512; Q/K head count1..128. | [Independent bias/rotary fixtures](../kernels/decoder/testing/qkv_bias_fixtures.py), [GPU checks](../kernels/decoder/testing/BUILD.bazel). |
| Compatible paired Q4_K/SwiGLU: `llm.projection.q4k_compat_swiglu` | [Shared compatible dot/reduction](../kernels/projection/q4k_compat.loom), [bounded packed consumer](../programs/projection/projection.loom), [actual compatible FFN caller](../programs/decoder/adjacent_ffn.loom) | Policy0, independently validated Q4_K gate/up; first eligibility K3072/F8192, launched rows=capacity128, zero origins and dynamic count. Preserves MMVQ count1/3 versus generic/MMQ selectors, both rounded F32 dots, active/inactive behavior and activation flags. Other caller routes retain their original composition. Source implementation is not a performance adoption claim. | [Independent projection fixtures and closure/admission tests](../programs/projection/testing/BUILD.bazel), actual native producer/recipe and configured layer0/layer3 full-FFN roots. Performance qualification pending. |
| Q4_K projection bodies | [q4k.loom](../kernels/projection/q4k.loom), [canonical](../kernels/projection/q4k_canonical.loom), [compatible](../kernels/projection/q4k_compat.loom) | Stored GGUF enum12, 256-value/144-byte blocks. Use through projection composition with matching activation packing and arithmetic policy. | Projection operation checks above; [FFN capability checks](../programs/ffn/testing/BUILD.bazel). |
| Q1_0 codec, gather and canonical projection | [Shared decoder](../kernels/projection/q1_0_codec.loom), [gather](../kernels/embedding/q1_0_rows.loom), [canonical schedules](../kernels/projection/q1_0.loom) | Tag41: signed F16 scale plus128 consecutive low-bit-first signs in18bytes. Gather is exact F32 extension/sign selection. Projection is canonical Q8_1_x4 policy1 only, K128..32768/multiple128, N1..262144; existing ordinary capacities1..512. T1 with N>1024 pairs adjacent output rows so each Q8 packet feeds both dots; N<=1024 and T2+ retain the prior schedules. Mixed projection/QKV/FFN and last-row heads retain each operand encoding. | [Independent half/bit/gather, packet/contraction and inactive-row fixtures](../kernels/projection/testing/q1/BUILD.bazel), including rows2 odd/even output tails; native exact-extent/policy tests and full-vocabulary two-table head witnesses. Actual Bonsai1.7B first-layer FFN/attention/append and full numerical SOURCE/BC state witness; no tokenizer/package/Serve or whole-model fidelity claim. |
| Q5_0 projection body | [q5_0.loom](../kernels/projection/q5_0.loom), [shared block32 codec](../kernels/projection/block32.loom), [shared launch/control](../kernels/projection/block32_launch.loom) | Enum6, 32-value/22-byte blocks; canonical packed-activation route. Distinct from Q5_K. | [Gemma operation check generator](../programs/projection/testing/gemma3_fixtures.py) and native materialization negatives. |
| Q5_K projection bodies | [q5k.loom](../kernels/projection/q5k.loom) | Enum13, 256-value/176-byte blocks; canonical operation route. This is not Q5_0. | Projection operation checks; [Qwen common checks](../kernels/qwen/testing/common/checks.loom). |
| Explicit Q5_K matrix: `llm.projection.q5k_matrix` | [Common operation](../programs/projection/dense.loom), [legacy adapter](../programs/projection/q5k_matrix.loom), [half staging](../kernels/projection/q5k_f16_staging.loom), [gfx11 wrapper](../platforms/amdgpu/gfx11/projection/q5k.loom) | Raw 176-byte Q5_K blocks; K multiple256, N multiple64, capacity1..512. Capacity<=16 keeps canonical packed arithmetic and logical writes; bulk uses the existing power-of-two input preparation, half-rounded weight scale/minimum and half FMA, shared base64 WMMA, F32 restore/output, and padded rows from `matrix_output_rows`. R disjoint immutable count/input/weight; W output. Active weights must fit the scaled-half numerical policy; this is not arbitrary-input canonical-Q8 equivalence. Generic `matrix` Q5 callers retain canonical arithmetic. Qwen ordinary bulk FFN gate/up opts in only for generic raw Q5 pairs at K5120/N17408, depth0/spans1; its outer prefix copy preserves the fixed bank tail. Decode and Q5 GDN retain existing routes. | [Independent fragment/matrix checks](../programs/projection/testing/matrix/q5k_half_fixtures.py), [catalog-based full-K real-weight sampled-column checks](../programs/projection/testing/matrix/q5k_real_assets.py). General numerical/guard checks do not by themselves qualify full-model accuracy or performance. |
| Indexed expert projection: `llm.experts.indexed_matmul` / `llm.experts.indexed_swiglu` | [Shared schedules](../kernels/experts/indexed.loom), [format contractions](../kernels/experts/formats.loom), [operation admission](../programs/ffn/direct_routed.loom) | Encoding tags and actual byte extents select static format helpers and validated strides. One single-projection schedule and one fused gate/up schedule; the fused pair shares one activation load while gate/up formats and weight strides are independent. Six coupled profiles: E2048/F768/X128/T8, E2048/F512/X256/T8, E2304/F896/X64/T8, E2048/F1536/X64/T4, E2048/F512/X256/T6 and E3072/F1024/X256/T8, C1..512. Gate/up uses K=E/N=F with input repetitionT; down uses K=F/N=E with repetition1. Shape and expert count are admitted together, not independently. Gate/up admit Q4_K/Q5_K/Q6_K/Q8_0; down additionally admits Q5_0. The F896 down role admits only Q8_0/Q5_0 because its K is not K-quant aligned. IQ, other shapes and routing profiles remain separate. Q4 full32 scale/minimum arithmetic and Q6 two16-scale/FMA order are preserved. | [Native role/extent checks](../programs/ffn/testing/routed/materialization_test.cc), [independent format/indexed/fused checks](../programs/ffn/testing/routed/fixtures.py), [SOURCE/BC targets](../programs/ffn/testing/routed/BUILD.bazel). The [G1 geometry fixtures](../programs/ffn/testing/routed/geometry_fixtures.py) reuse these oracles for the256-expert profile. Datatype/geometry support does not establish a new model, performance or Serve result. |
| Biased selected-logit softmax4: `llm.routing.softmax_bias_top4` | [Typed operation](../programs/ffn/routed_selection.loom), [shared projection](../kernels/routing/project_f32.loom), [selection](../kernels/routing/softmax_top4.loom) | Finite C1..512/D2880/X32/T4 with F32 router and bias. Rank dot+bias with lower-ID ties, then stable softmax over the four selected logits. Explicit eligibility excludes padding and previously selected experts even at finite minimum; winner-owned stores avoid global readback. Existing active-count guard writes ID0/+0 for invalid/inactive rows without input/router/bias reads. Caller owns IDs/weights; logits are workgroup-local. | [Fixed/projection independent fixtures](../programs/ffn/testing/routed/softmax_fixtures.py), [native exact-shape admission](../programs/ffn/testing/routed/sigmoid_materialization_test.cc), [SOURCE/BC targets](../programs/ffn/testing/routed/BUILD.bazel). Actual fullK GPT-OSS layers0/23 router+bias witnesses use pre-device independent margin checks. This component does not establish family assembly or complete model support. |
| Sigmoid expert selection: `llm.routing.sigmoid_bias_top4`, `sigmoid_top6`, `sigmoid_bias_top8` | [Typed operation](../programs/ffn/routed_selection.loom), [shared F32 projection](../kernels/routing/project_f32.loom), [score/selection helpers](../kernels/routing/sigmoid_topk.loom) | C1..512/D2048 and exactly X64/top4+bias, X256/top6 without bias, or X256/top8+bias/postdivision2.5. F32 row-major router and optional real bias; typed exact views retain subview origins. Rank sigmoid(logit)+bias with lower-ID ties; combine uncorrected probabilities in selected order, clamp denominator at2^-14, divide, then scale. Winner-owned stores avoid cross-workgroup readback. Count outside0..C is empty behavior; every inactive row writes ID0/+0 with no input/router/bias reads. Caller owns distinct C*T ID/weight outputs; logits use4*X invocation-local bytes, no persistence. | [Independent fixed-logit versus propagated projection intervals](../programs/ffn/testing/routed/sigmoid_fixtures.py), [genuine production helper checks](../programs/ffn/testing/routed/sigmoid.loom), [native positive/negative admission and actual F32 role facts](../programs/ffn/testing/routed/sigmoid_materialization_test.cc), [SOURCE/BC targets](../programs/ffn/testing/routed/BUILD.bazel). Selected actual LFM2.5/Flint/Laguna router/bias witnesses qualify routing only; BF16, expert fanout/combine, family sequencing and whole-model/Serve remain separate. Existing softmax2048/128,2048/256 and2304/64 arithmetic is retained with bitwise extraction checks. |
| Selected expert execution: `llm.ffn.selected_experts` | [Shared expert sequence](../programs/ffn/direct_routed.loom), [indexed kernels](../kernels/experts/indexed.loom), [ordered combine](../kernels/routing/weighted_top8.loom) | Consumes caller-owned row-major IDs/weights[C,T] without sorting, normalization or bias handling. Six finite profiles above; independent configured gate/up/down formats. Clamps IDs, preserves slot order, repeated IDs and supplied signed/zero weights. Owns four scratch buffers derived from C/D/F/T; the two caller packet buffers bring total bytes to67616*C for D2048/F1536/X64/T4 and67888*C for D2048/F512/X256/T6. Existing top8 softmax composition invokes this same expert sequence. No norm, residual, shared branch or persistence. | [Native finite admission and negatives](../programs/ffn/testing/routed/materialization_test.cc), [same independent geometry oracles](../programs/ffn/testing/routed/geometry_fixtures.py), and [actual selected-weight fixtures](../programs/ffn/testing/routed/real_weight_fixtures.py). SOURCE/BC witnesses include LFM Q4/Q6 down and Flint Q4/Q8 experts; the Q8 witness does not admit its BF16 router. Full family pipelines and Serve remain separate. |
| Direct routed FFN: `llm.ffn.direct_routed` | [Composition](../programs/ffn/direct_routed.loom), [indexed experts and split pack](../kernels/experts/BUILD.bazel), [router/combine](../kernels/routing/BUILD.bazel) | Compile-time D/F/X/T facts admit exactly E2048/F768/128-expert/top8, E2048/F512/256-expert/top8 E2304/F896/64-expert/top8 and E3072/F1024/256-expert/top8, C1..512; F32 router; independent configured Q4_K/Q5_K/Q6_K/Q8_0 gate/up, and Q4_K/Q5_K/Q6_K/Q8_0/Q5_0 down. The operation derives and validates per-operand storage extents; unsupported role/tag combinations reject. Stable softmax top8 with lowest-ID ties and selected-probability normalization; initial maximum padding uses lowest finite F32. Paired activation packing stores int8 payload followed by F32 half-rounded scale and raw sum per32 values, with fixed C/8C metadata origins; it is not dense Q8_1_x4. Count outside0..C follows the empty path. R count/input/weights; W disjoint output, inactive/invalid rows zero. Owns six transient global buffers totaling100416*C bytes for D2048/F768/X128,89664*C for D2048/F512/X256 114304*C for D2304/F896/X64 or145216*C for D3072/F1024/X256 before alignment, no persistent state, residual or shared expert. | [Independent stage/composition fixtures](../programs/ffn/testing/routed/fixtures.py), [observed stage seams](../programs/ffn/testing/routed/observe.py), [native materialization](../programs/ffn/testing/routed/materialization_test.cc), [SOURCE/BC checks](../programs/ffn/testing/routed/BUILD.bazel). The256-expert geometry has synthetic and selected actual Qwen3.6 expert-weight SOURCE/BC witnesses; the64-expert profile has six actual Mellum gate/up/down tuple witnesses using the same independent oracles and literal96-thread gate entries. The3072 profile reuses the same literal96-thread three-wave gate entries and32-thread down entries; six actual ordinary Ornith122 gate/up/down classes span both GGUF parts. The auxiliary MTP Q4_0 layer is excluded. Family norm/shared branch/sequence/model support remains a consumer obligation. Component acceptance does not establish rank3 model binding, whole-model execution or Serve. |
| Latent clamped-ReLU² experts: `llm.ffn.latent_relu2_selected` | [Selected composition](../programs/ffn/latent_relu2_experts.loom), [Mistral5 FFN](../programs/mistral5/ffn.loom), [grouped products](../programs/ffn/grouped_generic_experts.loom) | C1..512, H3072, latent768, expert width4096, 512 experts and top10. Router selection uses corrected sigmoid scores with lowest-ID ties; mixture weights use the uncorrected selected sigmoid probabilities, normalized then scaled by3.16. The non-gated up projection is followed by `relu(16*tanh(x/16)).to(BF16)^2` before Q4_K/Q6_K or MXFP4 down projection. One shared 3072->4096->3072 branch and the routed latent RMS/projection are added without copies. Dense layers use 3072->12288->3072 with the same activation. | [Independent scalar routing/activation goldens](../programs/ffn/testing/routed/latent_relu2_goldens_test.py), grouped materialization and portable AMDGPU/SPIR-V offline compile checks. Architecture admission and live-model qualification remain separate. |
| Sink-aware padded attention: `llm.attention.attend_sink_h64`, `attend_sink_h128` | [Shared online reduction](../kernels/attention/core.loom), [shared H64/H128 wrappers](../kernels/attention/sinks.loom) | H64 query64/KV8 (also small GQA8/1) or H128 query32/KV4 in finite callers; runtime zero/global or positive local window and per-head F32 sink. The sink contributes only to softmax denominator: initial maximum=sink, denominator=1, numerator=0. Shared traversal, runtime scale, explicit page/origin/stride controls; inactive rows write zero without reading query/sink. Old attention starts at the same finite minimum/zero accumulator. | [Independent scalar sink/window and normalized NoPE/full-RoPE preparation fixtures](../kernels/attention/testing/h512/fixtures.py), [SOURCE/BC targets](../kernels/attention/testing/sinks/BUILD.bazel), H64 initial/nonzero/local128/global/paged cases plus actual cache publication, dependent append and dirty logical reset with full state guards; retained H128 and old H256/H512 exact-output preservation. |
| Seeded selected experts: `llm.ffn.selected_experts_seeded` | [Same selected expert sequence](../programs/ffn/direct_routed.loom), [same ordered combine](../kernels/routing/weighted_top8.loom) | The same six finite geometry/format contracts as `selected_experts`; caller supplies immutable C*D F32 seed. Active rows start from this seed and apply supplied expert slots in order with the existing FMA; inactive rows write zero without seed reads. It does not add seed after reducing experts. Old entry keeps its original +0 start and scratch/packing. | [Reassociation-sensitive exact combine and seeded composition checks](../programs/ffn/testing/routed/fixtures.py), [native admission](../programs/ffn/testing/routed/materialization_test.cc), all six old profiles compared bitwise. |
| Physical sigmoid router: `llm.routing.sigmoid_top6_encoded` | [Typed storage adapter](../programs/ffn/routed_selection_encoded.loom), [existing raw BF16 projection](../kernels/projection/f32_rows.loom), [shared sigmoid selection](../kernels/routing/sigmoid_topk.loom) | Finite D2048/X256/T6, C1..512, exact byte extents. F32 calls the existing fused path; BF16 uses the existing ascending-K F32 multiply/add projection and the same sigmoid/tie/ordered normalization helper. Physical weights remain BF16, with invocation-local C*256 logits. Same invalid/inactive packet behavior and caller-owned ID/weight outputs as F32; no decoder or router-specific model copy. | [Independent encoded-logit, ID, propagated interval/count/guard fixtures](../programs/ffn/testing/routed/sigmoid_fixtures.py), [SOURCE/BC targets](../programs/ffn/testing/routed/BUILD.bazel); actual full-K BF16 Flint router witness uses widened source words and independently frozen scalar references. |
| Q6_K projection bodies | [q6k.loom](../kernels/projection/q6k.loom), [canonical](../kernels/projection/q6k_canonical.loom), [compatible](../kernels/projection/q6k_compat.loom) | Enum14, 256-value/210-byte blocks; input256..27648 multiple256. Existing fixed-wave block reduction and canonical/compatible packed policies remain distinct from scaled-F16 matrix arithmetic. | [Independent wide fixtures](../programs/projection/testing/matrix/wide_q6_fixtures.py) cover old3584/17408 and17664/21504/22016/27648, signed/high-bit/late-only blocks, tails, active rows, padding and ownership; [packed fixtures](../programs/projection/testing/fixtures.py) cover shifted origins/fixed counts. [Real-weight helper](../programs/projection/testing/matrix/wide_q6_real_assets.py) executes exact full Qwen32 down geometry through C1/C17 with bounded independent output samples. Complete model binding remains separate. |
| Q8_0 projection bodies | [q8_0.loom](../kernels/projection/q8_0.loom), [shared launch/control](../kernels/projection/block32_launch.loom) | Enum8, 32-value/34-byte blocks; consumes the operation's packed Q8_1_x4 activations, not arbitrary Q8 buffers. Canonical T2..8, K multiple256 and N>=512 uses the one-wave-per-column short-batch schedule; other shapes retain the block32 body. | Projection operation checks, including T2/T5/T8 boundaries and partial activity; Qwen common/output fixtures. |
| Activation packing and encoded-word helpers | [Quantization sources/BUILD](../kernels/quantization/BUILD.bazel), [common packed-word helper](../kernels/quantization/q8_1_x4.loom), [canonical](../kernels/quantization/q8_1_x4_canonical.loom), [MMVQ policy](../kernels/quantization/q8_1_x4_mmvq_compat.loom) | F32 input to Q8_1_x4 groups; native/MMQ/canonical arithmetic choices are part of the contract. R activation/count; W packed data and scale metadata. Width multiple128 in the public projection wrapper. | Projection checks and [compatible/canonical FFN fixtures](../programs/ffn/testing/BUILD.bazel). |
| RMS row: `llm.rmsnorm.row`, `llm.rmsnorm.unweighted_row` | [rmsnorm_row.loom](../kernels/normalization/rmsnorm_row.loom) | Hidden width1..32768; explicit epsilon, row and output offset; F32 input and optional explicit F32 gamma, F32 or F16 output. Weighted and unweighted entries share one reduction; the unweighted entry never reads gamma. R input/gamma; W separate output row; weighted entry retains its three-buffer no-alias contract. It does not add1 to stored gamma. | [Llama norm checks](../programs/decoder/testing/adjacent/registered_norm_checks.loom), Qwen common/FFN fixtures; [Muse weighted/unweighted and epsilon-sensitive anchors](../architectures/muse-glimmer/testing/adapters_fixtures.py). |
| Residual row: `llm.residual_add_f32.row` | [residual_row.loom](../kernels/elementwise/residual_row.loom) | Width4..32768, multiple4; rows1..512. R lhs/rhs; W selected output row. A caller aliasing output to an input is RW at that caller; verify its actual alias contract. width1152 and input/output alias cases have focused coverage. | Llama norm checks and Qwen common fixtures; [elementwise launch wrappers](../kernels/elementwise/ffn_launches.loom). |
| SwiGLU row: `llm.swiglu_f32.row` | [swiglu_row.loom](../kernels/elementwise/swiglu_row.loom), [launch wrappers](../kernels/elementwise/swiglu_launches.loom) | SiLU(gate)*up; FFN width256..32768, multiple256; rows1..512. R gate/up; W output row. Not GELU gating. | Llama norm checks, FFN capability/component fixtures. |
| GeGLU row: `llm.geglu_tanh_f32.row` | [geglu_row.loom](../kernels/elementwise/geglu_row.loom) | Tanh-GELU(gate)*up, explicit approximate-transcendental permission; width256..32768 multiple256. R gate/up; W output row. | [Row checks](../kernels/elementwise/testing/gemma3_checks.loom), independent Python F64 goldens with explicit F32 stage boundaries; unchanged fixed budgets. |
| Q8_0 scaled embedding gather | [q8_0_rows.loom](../kernels/embedding/q8_0_rows.loom) | Signed block32 decode and F32 scale/output, without an F16 intermediate. Row stride is derived internally as hidden/32*34 rather than accepted as an independent operand. R tokens/table; W rows. The primitive requires caller-admitted IDs and does not guard vocabulary bounds. Gemma text admission rejects encoded out-of-vocabulary IDs before numerical execution. | [SOURCE/BC gather checks](../kernels/embedding/testing/q8_0_checks.loom), including signed endpoints, nonzero origins and guards. |
| F32 embedding gather | [f32.loom](../kernels/embedding/f32.loom) | R token/table; W one output row. Invalid token produces zero in this kernel; do not assume every embedding provider shares that policy. | [F32 checks](../kernels/embedding/testing/f32_checks.loom), [examples](examples.md). |
| Raw F16 embedding gather | [f16_rows.loom](../kernels/embedding/f16_rows.loom), [dense gather](../kernels/embedding/gather_f32.loom), [shared table contract](../kernels/embedding/storage.loom) | Tag1 tables use exactly2*H*V bytes and exact half-to-F32 extension. Dense rows1..512, H32..32768 including nonmultiples256, V1..2147483648; checked extents precede launch. IDs are valid signed i32 caller inputs, table immutable and output disjoint. Ordinary/epoch wrappers retain their own geometry and activity contracts: ordinary clears inactive or invalid-position rows; epoch preserves inactive bytes. This operation does not admit F16 model roots or heads. | Independent [F16 fixtures](../kernels/embedding/testing/f16_fixtures.py) cover half anchors, distinct selected rows, odd-width tails, guards and unchanged inputs in SOURCE/BC; wrapper cases retain ordinary-zero versus epoch-preserve semantics. |
| Q4_K / Q6_K embedding rows | [q4k_rows.loom](../kernels/embedding/q4k_rows.loom), [q6k_rows.loom](../kernels/embedding/q6k_rows.loom), [BUILD](../kernels/embedding/BUILD.bazel) | Dequantize selected stored rows to F32. R weight/token; W output row. Row bytes/block divisibility and valid token admission belong to the caller/format contract. | [Q4_K checks](../kernels/embedding/testing/q4k_checks.loom), [Llama embedding checks](../programs/decoder/testing/adjacent/embedding_checks.loom), Qwen output fixtures. |
| Q6_K embedding and first prefill RMS/Q8 | [Fused gather](../kernels/qwen/output/embedding.loom), [prefill composition](../architectures/qwen35/model.loom) | The gfx11 provider accepts Q6_K width1024, capacity128–512 in increments of128, and a first recurrent layer with a canonical Q8 consumer. It publishes the original F32 residual, weighted RMS data and the canonical packet together. Short decode and other codecs use their existing providers. |
| F32 epoch embedding: `llm.embedding.epoch_f32` | [epoch_f32.loom](../kernels/embedding/epoch_f32.loom), [source closure](../kernels/embedding/BUILD.bazel) | One command-level operation admits format8/Q8_0,12/Q4_K,13/Q5_K or14/Q6_K and encoding-specific full-block geometry, then issues the private neutral kernel with one256-thread group per candidate row and unchanged F32 row decoder. Admission precedes device launch so numerical-only/full-module export retains no unresolved format decisions. R epoch/count/IDs/table, W compact active output rows; IDs begin at descriptor input_begin while output starts row0, inactive rows preserve prior bytes. The operation owns count/address/encoding logic; its shared table contract admits rows1..2048, encoding-specific full blocks (Q8 multiples32 with hidden<=32768; K formats multiples256), positive signed-I32 vocabulary identities and exact encoded footprint with checked signed-offset products. It no longer truncates valid IDs at128000 or rows at512. Consumed Llama Q4/Q6 epoch entrypoints are thin adapters. The tag-selecting [ordinary gather](../kernels/embedding/ordinary_f32.loom) shares the table/decode helpers but zeroes inactive or invalid-position rows and remains a different contract. Independent [build-generated epoch/ordinary cases](../kernels/embedding/testing/epoch_contract_fixtures.py) include high IDs, rows513, shifted positions, poisoned unused IDs and zero/negative/oversized counts. | [Q4 independent SOURCE/BC fixtures](../programs/decoder/testing/adjacent/plain_embedding_checks.loom), [Q6 independent epoch fixtures](../programs/decoder/testing/adjacent/embedding_checks.loom) exercise generic and compatibility entrypoints with untouched input/weight/canary expectations; [model composition](../loom_port/testing/public_builder_llama_test.cc) checks selected geometry/tag and unsupported encoding. |
| Online softmax and causal GQA row: `llm_attention_online_softmax_update`, `llm.attention.row_f32` | [core.loom](../kernels/attention/core.loom), [BUILD](../kernels/attention/BUILD.bazel) | Shared attention arithmetic and logical-to-physical cache traversal. R query/KV/map; W attention output. Caller owns head geometry, causal position, cache population and scale. `row_f32` preserves global attention; `row_window_f32` adds a causal logical window (0 means global), with full paged KV storage rather than ring allocation. | [Llama attention checks](../programs/decoder/testing/adjacent/attention_sequence_checks.loom), [Qwen attention fixtures](../architectures/qwen35/testing/run_attention_partial_validation.py), [window checks](../kernels/attention/testing/gemma3_window_checks.loom) at 511/512 and page63/64 with nonidentity maps. |
| NeoX RoPE and Q/K RMS values: `llm.attention.rope_neox_value`, `llm.attention.head_rms_value` | [rotary.loom](../kernels/attention/rotary.loom), [normalization.loom](../kernels/attention/normalization.loom) | Configurable head/rotary geometry, frequency step, epsilon and position. R head/norm weights; returns scalar value. Helpers are reusable candidates; full Qwen attention carries additional sequence/layout policy. | Qwen attention fixtures and complete attention/layer checks. |
| Raw H256 Q/K preparation: `llm.attention.prepare_qk_raw_h256` | [raw_rows.loom](../kernels/attention/raw_rows.loom), [BUILD](../kernels/attention/BUILD.bazel) | Rows1..512, heads1..128, positive even rotary width<=256, logical capacity<=262144. Applies full/partial NeoX rotary directly to projections with the supplied frequency step; no gamma, bias or factor tensor. R epoch/projection; W disjoint F32 rows, zero inactive rows, preserve the nonrotary tail. | Independent [SOURCE/BC checks](../kernels/attention/testing/raw/BUILD.bazel) include H256 query/key geometry, positions0/63/64/511/512/1023 and inactive rows; admitted geometry is broader than these witnesses. |
| Fused QKV row split: `llm.decoder.split_qkv` | [split_qkv.loom](../kernels/decoder/split_qkv.loom), [decoder BUILD](../kernels/decoder/BUILD.bazel) | Token-major fused width Q+2KV to compact disjoint F32 Q/K/V rows. Q and KV widths256..32768, multiple256; rows1..512. R count/active fused rows; W outputs, zero inactive rows. No synthetic checkpoint aliases or weight slicing. | Guarded independent [SOURCE/BC split cases](../kernels/decoder/testing/split/BUILD.bazel) cover count0/1/partial rows and Q/K/V boundaries. |
| H128/H256 KV publication and gated window attention | [publisher](../kernels/decoder/rows.loom), [gated wrappers](../kernels/attention/factored_rows.loom) | Static H128/H256 entrypoints share bodies while retaining fixed launch geometry. Publication R K/V/epoch/map, W only selected F16 cache positions. Gated attention R Q/F32 per-head gate/epoch/map/cache, W attended F32 rows with inactive zeros. Window0 is full causal history; positive windows restrict reads over full paged storage. | Independent [H256 state/publication cases](../kernels/attention/testing/spark_state/BUILD.bazel) cover local/global causality, head gating, page/window boundaries and packet guards; existing [H128 LFM3 cases](../kernels/attention/testing/lfm3/BUILD.bazel) preserve factor-aware behavior. |
| KV position mapping: `qwen38_kv_position` | [kv_position.loom](../kernels/attention/kv_position.loom) | R map; returns physical pool position for a logical position. Mapping geometry/layout is explicit. This helper is not an allocator, eviction policy or sliding-window implementation. | Llama/Qwen attention and state fixtures. |
| Config-free ordinary decoder rows | [Rows and H128 variants](../kernels/decoder/rows.loom), [BUILD](../kernels/decoder/BUILD.bazel) | Active/last RMS: R count/input/gamma, W separate output; residual: R source/count, RW residual; Q6_K embedding: R immutable table/IDs/count/epoch, W compact F32 rows honoring descriptor B. `prepare_qk_h128` reads learned gamma/projections/epoch and writes Q/K; `publish_kv_h128` reads K/V/epoch/map and writes selected F16 cache rows; `attention_rows_h128` reads causal query/cache/map/epoch and writes attended rows. H128 is an explicit fixed-128-thread operation variant required by current native reduction/geometry lowering, not a checkpoint hidden-size constant. RMS/QK/attention define zero inactive output rows for full-T consumers; residual preserves inactive rows; cache writes only active logical positions. | [SOURCE/BC row, embedding and attention fixtures](../kernels/decoder/testing/BUILD.bazel), [independent scalar expectations](../kernels/decoder/testing/reference.py), [attention reference](../kernels/decoder/testing/attention_reference.py). Concrete GQA16:8/H128 geometry; broader admitted head/row bounds are not universal qualification. |
| Ordinary H128 sibling Q/K preparation: `llm.decoder.prepare_qk_pair` | [Shared composition](../kernels/decoder/qk_shared.loom), [head motif](../kernels/decoder/rows.loom), [exact rotary motifs](../kernels/attention/rotary.loom) | QH>=KH: a whole128-thread query-head workgroup reuses its accurate frequency/phase coefficients for the same-numbered key head after a barrier. Head reductions and learned Q/K gamma stay independent; F32 Q/K intermediates remain observable. QH<KH retains two preparation launches. Qwen3 ordinary RoPE uses this operation; YaRN and other geometries retain their paths. R projections/gamma/epoch; W disjoint Q/K. KV publication is unchanged. | [Independent SOURCE/BC fixtures](../kernels/decoder/testing/qk_shared_fixtures.py): selectors, late positions, masks, unequal gamma, pooled publication, exact untouched storage and dirty replay. Availability alone is not qualification of every model consumer. |
| Active-row predicate: `llm.active_row` | [active_rows.loom](../kernels/epoch/active_rows.loom), [BUILD](../kernels/epoch/BUILD.bazel) | Returns whether row>=begin and row-begin<count for a positive count. Nonnegative fixed_count bypasses the count buffer; negative fixed_count reads one i32 at the supplied byte origin. It does not impose count<=capacity. Used by Llama/Gemma wrappers; the ordinary decoder's different packet predicate stays separate. R dynamic count only; no payload reads or writes. | [SOURCE/BC predicate checks](../kernels/epoch/testing/BUILD.bazel) cover fixed/dynamic counts and row boundaries; existing model/operation fixtures retain device caller checks. |
| Matrix output extent: `llm.projection.matrix_output_rows` | [matrix.loom](../programs/projection/matrix.loom) | Pure inline helper for capacity T1..512: T rows when T<=16, otherwise ceil(T/64)*64. Shared matrix/gated-matrix preparation and Qwen3 attention/FFN scratch allocation use the same extent. This is a storage-capacity rule, not runtime active-row admission. | [SOURCE/BC output-row checks](../programs/projection/testing/matrix/BUILD.bazel) cover 1,16,17,63,64,65,511,512; existing matrix execution/preparation checks remain. |
| Greedy selection | [greedy_argmax.loom](../kernels/selection/greedy_argmax.loom), [BUILD](../kernels/selection/BUILD.bazel) | Row and tiled reductions, lowest-ID tie break; configured vocabulary capacity256..262144. R logits; W selected IDs/partials. Selection is separate from stop mapping/publication. Current hardware targets/profiles are declared in source/BUILD. | [Llama output/head checks](../programs/decoder/testing/adjacent/output_checks.loom), [Qwen output checks](../kernels/qwen/testing/output). |

### Projection bounds are not whole-model bounds

The public [projection composition](../programs/projection/projection.loom)
currently admits launch/row capacity1..2048 and output width1..262144, subject
to generated capacity definitions and the selected kernel's contract:

| Stored weight format | Input width contract | Available policy route |
|---|---|---|
| Q4_0 / Q4_1 | 128..32768, multiple128 | Canonical; block32 weights use18/20 bytes, Q4_1 includes the stored affine minimum |
| Q4_K | 256..32768, multiple256 | Canonical and compatible |
| Q5_0 | 128..32768, multiple128 | Canonical |
| Q5_1 | 128..32768, multiple128 | Canonical; block32/24bytes, unsigned five-bit codes with independent F16 scale and minimum |
| Q5_K | 256..32768, multiple256 | Canonical |
| Q6_K | 256..27648, multiple256 | Canonical and compatible |
| Q8_0 | 128..32768, multiple128 | Canonical |
| IQ4_XS | 256..32768, multiple256 | Canonical; block256/136bytes, nonlinear codebook and signed subgroup scales |
| IQ4_NL | 128..32768, multiple128 | Canonical; block32/18bytes, nonlinear IQ4 codebook |
| IQ3_S | 256..32768, multiple256 | Canonical; block256/110bytes, grid/sign/subgroup-scale decoder |
| IQ2_S | 256..32768, multiple256 | Canonical; block256/82bytes, 1024-entry grid, explicit sign bytes and per16-value scales |
| Q3_K | 256..32768, multiple256 | Canonical; block256/110bytes, distinct masks/scales from IQ3_S |

Q5_1 gather uses the same physical block32 codec as projection and admits
H32..32768 in multiples of32, including the E640/V262144 tied root. Gemma
embedding reuses the shared row dispatcher and applies its scale once. IQ2_S
and IQ3_S share the canonical per-lane traversal while keeping their distinct
tables, scale/sign decoders and unchanged subgroup reduction. Independent
[physical/value fixtures](../programs/projection/testing/matrix/q51_iq2s_codec_fixtures.py),
[Q5_1 gather](../kernels/embedding/testing/q5_1_gather_fixtures.py),
[canonical matrix checks](../programs/projection/testing/matrix/BUILD.bazel) and
[explicit real-weight helper](../programs/projection/testing/matrix/canonical_real_assets.py)
cover these shared formats; full model text/Serve qualification is separate.

These bounds admit candidates for testing, not universal arithmetic/device
qualification. Correct byte counts, input packing, count/origin behavior and
config capacities still apply. Model/FFN wrappers may impose narrower bounds.

The shared matrix operation also accepts Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q5_K, IQ4_XS,
IQ4_NL, IQ3_S, IQ2_S and Q3_K through the
existing canonical packed projection at every capacity1..512. This route does
not use a new WMMA implementation. Q5_0/Q8_0 also accept logical widths divisible
by32: canonical activation rows use independently zero-padded128-value packets,
while weight traversal and encoded row bytes retain the exact logical width.
One shared physical-group helper owns ceil(K/128) allocation and row strides;
the aligned path and quantizer arithmetic are unchanged. Other selected weight
codecs retain their own block and packet constraints. Only logical
rows `[0,T)` are written, with inactive rows zero; callers still allocate
`matrix_output_rows(T)` rows and must not consume the untouched padded tail.
Q4_K/Q6_K retain their existing short-row and scaled-F16 routes. QKV operands
retain their individual formats; mixed gate/up operands use independent
projections unless the existing fused route applies. The retained matched
short-row gate/up path preserves inactive output rows. The new heterogeneous
gate/up path explicitly zeroes inactive logical output rows using the existing
prefix preparation kernel in place; physical padding remains untouched.

[Classic Q4](../kernels/projection/classic_q4.loom) extends the existing block32
contraction with Q4_1's affine minimum; old Q5_0/Q8_0 accumulation is retained.
[IQ4_XS](../kernels/projection/iq4_xs.loom) curates existing pipeline decode/reduction
math with a canonical Q8 input adapter and shape-derived traversal. The original
raw-F32 pipeline input is not claimed bit-identical. Caller profile0 selects
canonical policy1 for these formats through the existing selector. Direct
`policy_qkv` shares packets per policy; ordinary `matrix_qkv` retains its distinct
per-format routes, including Q4/Q6 scaled-F16 at T17. Canonical Q6 `nsz` arithmetic
does not promise a zero sign; this differs from explicitly masked scaled-F16
outputs' positive-zero contract. Independent [classic](../programs/projection/testing/matrix/classic_fixtures.py),
[IQ](../programs/projection/testing/matrix/iq4_xs_fixtures.py) and
[mixed QKV](../programs/projection/testing/matrix/policy_qkv_fixtures.py) fixtures
exercise code layout, rounding policy, counts, origins and output guards.
Independent canonical
matrix cases live with the [matrix fixtures](../programs/projection/testing/matrix/BUILD.bazel).

[IQ4_NL](../kernels/projection/iq4_nl.loom),
[IQ3_S](../kernels/projection/iq3_s.loom) and
[Q3_K](../kernels/projection/q3k.loom) reuse canonical Q8 activation packets and
the existing projection interfaces. Reader sizing applies to every stored tensor,
including excluded auxiliary layers; numerical role admission remains separate.
Matrix execution preserves logical-row writes and untouched padded suffixes,
including nonaligned T65. IQ4_NL's K128 path extends existing prefix preparation
without changing scaled-F16's K256 minimum. These additions do not provide IQ
embedding gathers or select new WMMA arithmetic.

Test-only packed-projection format names and common capacity definitions live in
[fixture_config.py](../programs/projection/testing/fixture_config.py). A new packed
format adds its test default there once; ordinary Python generators import the
same emitter, static checks link generated configuration, and native admission
fixtures read the generated format list. Small fixture limits remain explicit
BUILD/emitter overrides, and native negative cases retain their input-specific
bounds. Link exactly one configuration owner: do not combine the generated
provider with another fixture that already emits its definitions. These fixture
bounds do not broaden any production operation or model admission contract.

## Composed programs and architecture-owned pieces

The independent complete FFN path admits hidden widths128..32768 in multiples128,
intersected with each selected projection's bounds. Retained matched paths keep
their existing hidden>=1024/block256 constraints. Compatible/profile0 and canonical/profile1
packing recipes remain distinct. The [capability fixtures](../programs/ffn/testing/BUILD.bazel)
include E1536/F4608 with compatible Q4/Q6 down and E2560/F9216 with canonical
Q4/Q6 down, including partial and empty counts. Retained matched canonical FFN arithmetic defines
all statically launched rows of private scratch regardless of active count;
compatible FFN preserves inactive rows. Active-count guards on persistent state
and KV writes remain separate from private scratch semantics.

Gate, up and down now carry independent tags and encoded extents through the
shared FFN and architecture adapters. Existing eligible matched/fused routes
remain selected. Other combinations use one shared sequence of per-operand
projection, active SwiGLU, down projection and active residual update. For the
classic profile, only Q4_K/Q6_K operands use compatible packing; Q5_0, Q8_0
and Q5_K use canonical packing. A packed activation is never reused across
different policies. The heterogeneous route defines inactive projection outputs and canonical
packing inputs as zero and preserves inactive residual rows. Decode remains one logical row.
The same fixtures include direct live Qwen35 calls for equal Q5_0, equal Q8_0
and mixed tags, rather than testing only the shared helper.

The real-weight FFN emitter also supports a partial gate/up/activation root
from verified named tensor facts. This allows an existing operation to be
exercised on an otherwise unsupported checkpoint without admitting its full
descriptor, down projection, vocabulary or model sequence. It is a test-only
entrypoint, not an alternative public export path.

The [shared GGUF FFN binder](../loom_port/architectures/ffn_binding.h) constructs
the existing seven-value layer row and registers independent tensor capacities
for Llama, ordinary Qwen and Qwen35. It preserves each caller's admission and
check order; down uses FFN reduction width. Architecture mappers retain norm roles,
geometry and sequence selection. This utility does not add a second format registry.
Shared residual launchers carry the exact
logical width separately from their ceiling1024-channel grid; [tail fixtures](../kernels/elementwise/testing/BUILD.bazel)
exercise widths1024/1536/2560/3072, multiple rows, input aliases and guards.

| Piece | Source/build entrypoint | Reuse boundary and existing tests |
|---|---|---|
| Shared complete FFN | [ffn.loom](../programs/ffn/ffn.loom), [interface](../programs/ffn/interface.loom), [BUILD](../programs/ffn/BUILD.bazel) | Pre-RMS, gate/up, SwiGLU, down and residual composition. Independent path hidden128..32768 multiple128 (retained matched paths hidden>=1024, block256); FFN256..32768 multiple256; rows1..512, decode one row. Independent gate/up/down tags and encoded extents select retained matched routes or the shared per-operand fallback. It is not an arbitrary-activation/post-norm block. [Native/capability/real-FFN fixtures](../programs/ffn/testing/BUILD.bazel). |
| Canonical mixed-format SwiGLU: `llm.ffn.canonical_swiglu` | [canonical_swiglu.loom](../programs/ffn/canonical_swiglu.loom), [BUILD](../programs/ffn/BUILD.bazel) | Gate/up/down select independent actual tags through canonical row projection. Canonical Q4_K/Q4_K gate/up pairs with one launched row and input width<=1024 use a single paired-dot/SwiGLU kernel; other pairs retain independent projections and activation. The Qwen3.5 canonical helpers use the same packed consumer; wider and multirow routes retain the original composition. Owns activation scratch and fallback gate/up scratch. R normalized input/count/weights; W down output. Callers define inactive input rows and own RMS/postnorm/residual placement; LFM3 and Spark retain distinct layer ordering. Rows1..512, FFN256..32768 multiple256, subject to each projection's encoding/input bound above. [Independent mixed-format SOURCE/BC cases](../programs/ffn/testing/spark/BUILD.bazel). [Paired Q4 numerical and bitwise differential checks](../programs/ffn/testing/gated_fixtures.py) cover row capacity, block/channel tails, offset guards and matched stage benchmarks. |
| Qwen3.5 bulk-prefill FFN | [Family commands](../programs/qwen35/ffn.loom), [architecture closure](../architectures/qwen35/BUILD.bazel) | Ordinary verification-depth0/span1 commands with logical capacity C>16 select shared `gated_matrix` for independently bound Q4_K/Q4_K gate/up and shared `matrix` independently for Q4_K/Q6_K down. Gate input width must satisfy the existing block256 contract. Other tags, C<=16, decode and span/verification paths retain canonical routing. The original Qwen RMS and residual-add commands stay in place. Shared power-of-two F16 preparation, codec-defined half weights and F32 accumulation change the canonical Q8 activation policy. Gate/up uses private platform-padded storage and publishes only C defined rows to the fixed512-row bank, preserving its remaining tail; down adds only C projected rows. Matrix inactive projection rows are exact zero; residual arithmetic retains the original residual-add policy. [Independent command SOURCE/BC fixtures](../programs/ffn/testing/independent_fixtures.py) cover E1024/F3584, C16/17/64/128, active-prefix/tail/full counts, Q5 fallback, span/depth fallback, read-only inputs/weights, allocation guards and fixed-bank tails. Whole-model fidelity and throughput require separate exact-checkpoint evidence. |
| Last-active greedy head: `llm.output.last_greedy` | [Composition](../programs/output/last_greedy.loom), [BUILD](../programs/output/BUILD.bazel) | Calls the supplied `llm.output.norm_last` hook, explicit packing policy and weight tag, then partial/reduced argmax. Qwen2 selects its actual Q6_K or Q8_0 output tag and corresponding policy independently of embedding; Qwen3 retains compatible Q6_K; Llama selects its actual Q6_K or Q8_0 tag and matching packing policy; LFM3 uses canonical Q5_K; Spark supplies generated output tags and tied/untied bindings with canonical policy. R count/input/gamma/weight; W normalized scratch/private selected token. Llama and Qwen3 supply their own norm hooks and caller-owned scratch. A positive active count is a caller precondition; selection uses the last active row, not the capacity tail. This is not a head for every encoding or normalization. [Llama head](../programs/output/last_greedy.loom), [Qwen3 head](../programs/output/last_greedy.loom), [Llama head checks](../programs/decoder/testing/adjacent/output_checks.loom). |
| Llama blocks | [adjacent attention](../programs/attention/adjacent_projection.loom), [shared decoder and provider closure](../programs/decoder/BUILD.bazel) | Maintained Llama ordering, native cache/packet bindings and numerical policies. The selected embedding tag admits Q4_K/Q6_K/Q8_0; the last-row head selects the actual Q6_K/Q8_0 tag and binds tied or independent output from descriptor facts. Adjacent H64/H128 RoPE uses exactly H/2 factors from the actual frequency tensor when present and unit divisors for ordinary RoPE otherwise. Layer format lookups preserve independently tagged projections, including canonical Q5_0/Q5_K/Q8_0 operands. No checkpoint-expanded sequence or separate branded numerical architecture. [Layer/model/preparation fixtures](../architectures/llama/BUILD.bazel), [configuration cases](../loom_port/testing/configuration_test.cc). Availability and bounded execution are separate from independent full-model fidelity. |
| Qwen attention, GDN, FFN and output blocks | [program closure](../programs/qwen35/BUILD.bazel), [shared providers](../kernels/qwen/BUILD.bazel), [GDN kernels](../kernels/qwen/gdn/BUILD.bazel), [attention kernels](../kernels/qwen/attention/BUILD.bazel) | Qwen35 hybrid sequence and state semantics. Complete attention/GDN blocks call one assembly-selected continuation after the mixer residual; the dense provider preserves its existing post-RMS/FFN launches. Recurrent/convolution state and updates are not generic KV attention. [Component fixtures](../kernels/qwen/testing), [model fixtures](../architectures/qwen35/testing/BUILD.bazel). |
| Head128 GDN chunked prefill | [gfx11 wave32 scan](../platforms/amdgpu/gfx11/gdn_chunked.loom) | Stages Q/K and recurrent tiles in FP16 for WMMA, publishes FP32. A single long span selects it through the shared GDN recurrence. Short and multi-span work uses the existing FP32 path. |
| Four-tap GDN convolution and SiLU | [gfx11 time tiling](../platforms/amdgpu/gfx11/gdn_schedule.loom), [shared convolution body](../kernels/qwen/gdn/prefill.loom) | Capacity512, one span, four taps and QKV width6144–10240 (multiple128). A full span starting at local row0 uses independent 16-row time tiles. Tile zero reads and publishes convolution history; the other tiles seed from immutable input. Partial spans use the shared serial body and short decode selects the existing provider. |
| Mixed GDN prefill input RMS/Q8 | [Fused provider](../kernels/qwen/common/layer_prefill.loom), [shared row reduction](../kernels/normalization/rmsnorm_row.loom) | Width5120 gfx11 prefill with regular paired matrix consumers and a canonical Q8 gate consumer shares one weighted RMS reduction and one F32/Q8 publication. The existing scaled-F16 preparation and scales remain in use. Raw-only gates and singleton decode retain their original routes. |
| GDN norm/gate canonical Q8 publication | [GDN body and wrapper](../kernels/qwen/gdn/prefill.loom), [canonical packing motif](../kernels/quantization/q8_1_x4.loom), [ordinary caller](../programs/qwen35/gdn.loom) | Existing head128 RMS/SiLU gate and canonical Q8_1_x4 arithmetic are shared with their separate entries. A 128-thread head reduction publishes through 32 packing lanes with uniform workgroup barriers, removing the global gated result and a pack launch. Packs all static launched rows regardless of live count, preserving capacity tails; recurrence/history/rollback and BF16 routes remain owned by their original kernels. [Exact complete-packet SOURCE/BC witnesses](../kernels/qwen/gdn/testing/packet_fixtures.py) cover heads16/48/64, row/capacity tails, nonunit weights and zero/nonuniform data. |
| Final selected-row canonical Q8 preparation | [Qwen selected-span owner](../kernels/qwen/output/head.loom), [shared local-row Q8 codec](../kernels/quantization/q8_1_x4.loom), [ordinary head](../programs/qwen35/output.loom) | Head widths128..8192 in multiples128 retain the original256-thread RMS reduction and selected-row/no-selection behavior, then publish the canonical packet from local F32 storage. Eight independent32-lane packing cohorts reuse the original policy body with explicit scratch slices and a uniform iteration-completion barrier; maximum explicit local storage is34048bytes before compiler reduction scratch. Unsupported widths retain separate normalization/packing. Projection, tied/file-backed storage, logits/argmax and public token publication are unchanged. [Complete-packet SOURCE/BC witnesses](../kernels/qwen/testing/output/packet_fixtures.py) cover128/1024/2560/8192 and poisoned inactive selection. |
| Ministral3 ordinary text | [Assembly](../architectures/mistral3/BUILD.bazel), [programs](../programs/mistral3/BUILD.bazel), [descriptor/configuration cases](../loom_port/testing/mistral3_configuration_test.cc) | Exact Ministral-3-3B-Instruct-2512 Q4_K_M tuple: 26 layers, E3072/Q4096/KV1024/H128/F9216 and tied Q6_K embedding/head; complete per-layer V/down Q4_K/Q6_K tables. Uses ordinary projection, causal attention/KV, SwiGLU and output providers. A layout adapter realizes adjacent RoPE through the unchanged shared YaRN helper (factor16/original16384/base1e6), then applies the position staircase temperature only to Q. No learned Q/K norm or rotary factor tensors. [SOURCE/BC all-bucket/row/guard checks](../programs/mistral3/testing/BUILD.bazel) and [actual-weight projection/rotation/cache witnesses](../architectures/mistral3/testing/run_qkv_validation.py) cover nonunit boundaries. Original-template/full-ID and bounded SOURCE/true-control-BC Serve qualification is text only; image requests are rejected. Other sizes, media, long-context quality and throughput are separate. |
| Ordinary Flash-Next native preparation | [Preparation](../architectures/qwen4exp/prepare.loom), [SOURCE/BC VM tests](../architectures/qwen4exp/testing/prepare_test.cc) | Generated finite geometry supplies checked i64 GDN/PLE/QSA arena extents, separate retained-state origins and current native allocation/view/geometry records. Stages bind all four split sources through the existing weights policy. Tests execute emitted actual-header configuration plus bounded fixtures at small and maximum contexts and reject unsupported profiles. Public registration, full epoch assembly and actual model Serve remain separate. |
| BF16 model endpoints and F32 GDN coefficients | [I/O kernels](../kernels/qwen/bf16_model_io.loom), [coefficients](../kernels/qwen/bf16_coefficients.loom), [head](../programs/qwen4exp/model_io.loom) | Q8 embedding publishes four BF16 streams for logical IDs; invalid active IDs defensively produce zero and final producer admission remains required. Original F32 alpha/beta weights retain vector-FMA arithmetic and F32 output. Requested last-row head reuses final HC without injection, publishes vocabulary dots through BF16 before the shared greedy reduction, and excludes physical padding beyond logical vocabulary. [SOURCE/BC fixtures](../programs/qwen4exp/testing/BUILD.bazel) cover empty/partial/full rows, poisoned inactive inputs, no-output requests, BF16-created ties, dominant padding and guards. These joins do not register a complete model or replace native preparation. |
| Ordinary PLE embedding/residual component | [Program](../programs/qwen4exp/ple.loom), [hash/history](../kernels/qwen/ple_hash.loom), [IQ4 lookup](../kernels/qwen/ple_lookup.loom), [residual](../kernels/qwen/ple_residual.loom) | Uses admitted multiplier/prime/offset configuration, two chronological actual token IDs and a distinct reset token. IQ4_NL and Q8_0 selected rows reuse the existing GGML decoders; Q8 key/value projections use the shared BF16 block contraction. Gating and nine-row, dilation-three convolution preserve each BF16 publication and update only selected writers. Table addresses remain 64-bit byte offsets. [SOURCE/BC fixtures](../programs/qwen4exp/testing/BUILD.bazel) cover original-config hash/reset/address witnesses and bounded nonzero gather-to-residual composition, fresh/retained/chunked state and inactive guards. No host cache/callback, full-table allocation or complete model qualification is implied. |
| Ordinary compressed sparse BF16 attention | [Program](../programs/qwen4exp/sparse_attention.loom), [numerical closure](../kernels/attention/qsa/BUILD.bazel) | E2560; 24 query heads, 2 KV heads, D256; original BF16 index Q/K, Q8 projections and first64 rotary features. Pools four raw index keys, chooses stable512 complete blocks (2048tokens) plus up to3 causal tail members, and preserves split8 softmax plus BF16 rounding before and after gating. Both partial and final stages use the [sequential vector8 FMA partial-state policy](../kernels/attention/partial_state.loom); guarded scalar and two-pass combines retain separate policies. One contiguous request; producer admits the existing compact packet. Per-layer256-aligned state is2112*C+768bytes: interleaved KV2048*C, index64*C, tail768. KV/index use cachebase independently of tail anchor/writer. [SOURCE/BC fixtures](../programs/qwen4exp/testing/BUILD.bazel) cover nonzero projections/scores/attention,512/513block ties and rank, pre-gate rounding, interleaved writes, poisoned future/inactive members, disjoint origins and chunked/reset state. Native tests check all ten typed weight roles. Complete Flash-Next assembly, model qualification, matrix/cohort optimization, paging and throughput are separate. |
| Four-stream BF16 hyperconnection component | [Program](../programs/qwen4exp/hyperconnection.loom), [kernels](../kernels/qwen/hyperconnection.loom), [shared Q8 contraction](../kernels/projection/bf16_q8.loom) | Finite E2560/rank320, four independent folded-gamma RMS streams; Q8 down/SiLU and up/sigmoid mixing retain BF16 publications, F32 injection and FMA residual combine. Owns invocation scratch; no persistent state. Uses original signed Q8 codes and scale after the K32 BF16 dot, sharing the existing physical decoder. [SOURCE/BC fixtures](../programs/qwen4exp/testing/BUILD.bazel) cover active0/1/17, distinct streams/rank features, signed scale-after-block discrimination and guarded inactive outputs. This component does not register a complete architecture. |
| BF16 gated-delta component | [BF16 traversal](../kernels/qwen/gdn/bf16.loom), [shared update motif](../kernels/decoder/gated_delta.loom), [internal packet](../architectures/qwen4exp/recurrent_packet.loom) | Ordinary 48-value/16-key-head, H128 GDN: BF16 convolution/history and raw/gated publications, F32 inverse norms and recurrent state. Preserves donor arithmetic and near-zero decay recipe; old F32 GDN is unchanged. Producer owns admitted compact spans and nonoverlapping reader/writer regions. [SOURCE/BC fixtures](../kernels/qwen/gdn/testing/bf16/BUILD.bazel) cover active0/1/17, fresh dirty history, distinct anchor/writer state, chunk continuation, all head mappings, guarded inactive outputs, stage composition and decay anchors. Component only: Flash-Next hyperconnection/PLE, complete assembly and model qualification remain separate. |
| Qwen35MoE routed/shared continuation | [Assembly](../architectures/qwen35moe/BUILD.bazel), [programs](../programs/qwen35moe/BUILD.bazel), [descriptor/configuration cases](../loom_port/testing/qwen35moe_configuration_test.cc) | Finite L40/E2048/F512 and L48/E3072/F1024 hybrid profiles, both256-expert/top8: independent Q4_K/Q6_K expert gate, Q4_K/Q6_K/Q8_0 up, Q4_K/Q5_K/Q6_K/Q8_0 down; independent Q4_K/Q6_K/Q8_0 shared weights; F32 router/shared gate. Actual layer facts select existing operations, without publication flags. Explicitly declared auxiliary MTP tails remain physical GGUF facts and are excluded from ordinary roles/execution. Reuses Qwen35 GDN/full-attention state and epochs, direct experts and canonical shared SwiGLU. One stored-gamma post RMS feeds both branches; sigmoid gates only the shared branch before one FFN residual. No expert scratch enters persistent state. [SOURCE/BC count/merge checks and selected actual shared-weight oracle](../programs/qwen35moe/testing/BUILD.bazel), original-template/full-ID and bounded exact-model Serve qualify ggml-org Qwen3.6-35B-A3B, selected Unsloth Qwen3.5/3.6-35B-A3B, Sage-A1.5, Ornith-1.0-35B and selected Bartowski MiniCPM-V-4.7/Ornith-1.5-35B inputs. Sage and Bartowski Ornith store 41 layers but execute 40. Selected Sage/Ornith shared Q4_K/Q6_K, expert Q6_K and GDN Q4_K witnesses retain existing arithmetic budgets. Bartowski MiniCPM additionally qualifies asymmetric Q4_K/Q6_K/Q8_0 expert roles; both Bartowski checkpoints qualify original F32 GDN alpha/beta weights. MiniCPM coverage is ordinary text only and image/audio requests reject. The alternate Qwen3.6-35B-A3B Q4_K_M encoding also has exact original-template/full-token-ID SOURCE/true-control-BC package and bounded AMD Serve qualification at context512/prefill17, with Q4 routed/Q8 shared selected-weight checks, Q8 GDN alpha/beta, GDN/attention initial/append/dirty-reset state proof, dependent history, reset replay, accounting, media rejection and SOURCE/BC parity. This ordinary-text result does not extend to other encodings or media. Other publications, MTP execution, media and G2 remain separate. |
| Qwen2MoE and DeepSeek v1 | [Qwen2MoE](../architectures/qwen2moe/BUILD.bazel), [DeepSeek v1](../architectures/deepseek/BUILD.bazel), [shared routed FFN](../programs/decoder/shared_routed_ffn.loom) | Full-softmax top-k weights, mixed Q4_K/Q5_0/Q8_0 expert matrices, and independent shared SwiGLU. Qwen2MoE uses biased NeoX Q/K/V and a sigmoid-gated shared result. DeepSeek v1 uses adjacent RoPE, a leading dense layer and an ungated shared result. Stock DeepSeek tokenizer compilation and Qwen2 57B's wider routed FFN are separate work. |
| Gemma and Gemma 2 | [Gemma](../architectures/gemma/BUILD.bazel), [Gemma 2](../architectures/gemma2/BUILD.bazel), [shared layer](../programs/gemma3/legacy_layer.loom) | Shared tied head, scaled embeddings, pre-RMS, NeoX rotary and GeGLU. Gemma uses global attention. Gemma 2 adds post-branch RMS, source-selected local/global layers, and attention and final-logit softcaps. FFN and projection width limits still apply. Synthetic qualification exercises the formats and topology selected by the inspected headers. |
| Gemma3 blocks | [Programs](../programs/gemma3/BUILD.bazel), [kernels](../kernels/gemma3/BUILD.bazel), [architecture](../architectures/gemma3/BUILD.bazel) | Gemma pre/post plain RMS, Q/K head RMS, full NeoX RoPE, local/global attention, GeGLU and post-norm residual sequence. Canonical all-T packing receives explicitly zeroed inactive RMS/GeGLU rows. [Poisoned padding checks](../kernels/gemma3/testing/padding_checks.loom) and direct whole-epoch window/state checks exercise this composition. |
| Qwen3 ordinary blocks | [Architecture](../architectures/qwen3/BUILD.bazel), [compact layer sequence](../programs/decoder/layer.loom) | Pre-RMS, independent Q/K/V projections, weighted Q/K head RMS, full NeoX rotary, ungated causal GQA, attention output/residual, SwiGLU FFN and tied or independent Q6_K/Q1_0 head. Q1_0 uses canonical Q8_1_x4 at every capacity. Query width may differ from hidden width. Shared scalar and projection operations provide math; selected platform products provide WMMA schedules. The initial Q4_K_M fixture uses Q4_K/Q6_K matrix tags and H128. [Descriptor/configuration tests](../loom_port/testing/qwen3_configuration_test.cc) check extracted facts/tensor bindings; full-model correctness is separate. |
| Flint ordinary/routed blocks | [Assembly](../architectures/flint/BUILD.bazel), [attention](../programs/flint/attention.loom), [FFN](../programs/flint/ffn.loom), [shared descriptor](../../tools/model/architecture_spec.cc) | Reuses the ordinary Qwen3 model/layer/head loop and shared projection operations. Generated GGUF bool patterns select local513/global attention and weighted Q/K RMS with full NeoX/NoPE; every head has a learned denominator sink. Leading dense FFNs precede sigmoid top6 routing; the concatenated shared FFN output seeds the ordered expert accumulation. Exact cached profiles E2048/Q4096/KV512/H128/V150144,49layers,2dense plus47routed, shared1024,experts256/F512/T6, Q4_K or Q8 experts and F32 or BF16 routers. No Gemma postbranch normalization or shared-count width multiplication. | [Synthetic/actual role, all-layer schedule and physical tensor tests](../loom_port/testing/flint_configuration_test.cc); shared sink, seeded expert and typed router proofs above. Both exact cached publications (`catalog/ggml-org-Flint-loom` and `catalog/unsloth-flint-loom`) have numerical SOURCE/BC exports, original-template/full-ID public package checks, and bounded AMD SOURCE/true-control-BC Serve prefill, dependent decode, complete-history, reset, accounting and shutdown witnesses. The original suffix-free assistant frame uses declared EOS without a rendered delimiter. Larger Q8/BF16-publication whole-state observer acceptance remains blocked by native allocation capacity; retained-prefix/checkpoint reuse, broad answer accuracy and throughput are not qualified. |
| Qwen2 ordinary blocks | [Architecture](../architectures/qwen2/BUILD.bazel), [layer sequence](../programs/decoder/layer.loom) | Qwen2.5 pre-RMS, Q/K/V projections plus F32 biases, full NeoX rotary with no Q/K head norm, ordinary causal GQA, output/residual and shared matrix SwiGLU FFN, tied or independent Q6_K or Q8_0 last-row head. H64/H128 preparation shares attention providers; the E896/KV128 profile uses guarded bias tails. Actual 1.5B Q4_K_M geometry E1536/Q1536/KV256/H128/F8960/28 layers. Per-layer V/down Q4_K/Q6_K tags come from GGUF; no unrolled checkpoint copy. | [Header/configuration/range tests](../loom_port/testing/qwen2_configuration_test.cc), SOURCE/BC layer fixtures at mixed-format boundaries1->2 and4->5. Whole-model fidelity and exact-checkpoint Serve qualification are separate. |
| Spark ordinary blocks | [Architecture](../architectures/spark2_5/BUILD.bazel), [compact layer](../programs/spark2_5/layer.loom), [mapper](../loom_port/architectures/ordinary_decoder.cc) | Pre-RMS, fused quantized QKV plus source-selected per-head gate, raw H256 full/partial NeoX, causal local/global GQA, sigmoid head gating, output/residual, pre-RMS canonical mixed-format SwiGLU and final RMS/greedy head. No Q/K norm or postnorm. Derived dimensions/tags/ranges and layer routing drive composition; generated output facts select tied or independent weights and tag. Actual E2560/Q4096/KV1024/F10240/36-layer checkpoint is one witness. [Descriptor/configuration cases](../loom_port/testing/spark2_5_configuration_test.cc) and [SOURCE/BC materialization](../architectures/spark2_5/testing/materialization_test.cc) cover variations, including untied tag12 output. |
| Shared ordinary Qwen decoder | [Attention composition](../programs/decoder/attention.loom), [fact helpers](../loom_port/architectures/ordinary_decoder.cc) | Qwen2 and Qwen3 adapters share `programs/decoder/attention.loom` (`llm.decoder.matrix_attention`), preserving seven scratch allocations, per-layer encoding-selected projections, KV publication, causal attention and residual order. Each selected product supplies one typed `llm.decoder.prepare_qkv`: Qwen2 bias-before-RoPE plus active V bias; Qwen3 learned QK RMS before RoPE. `loom_port/architectures/ordinary_decoder.cc` shares matrix bindings and numerical/cache/preparation facts while family admission and learned tensors stay local. Focused Qwen2/Qwen3 configuration tests cover fixed `qwen38` capacity ownership, all mixed-layer tags/encoded extents, parameter order/ranges, ten neutral preparation facts, and distinct hidden-width bounds. |
| Embedding/output wrappers | [Llama Q6 embedding](../kernels/embedding/q6k_epoch.loom), [Q4 epoch adapter](../kernels/embedding/q4k_epoch.loom), [Llama head](../programs/output/last_greedy.loom), [Qwen embedding](../kernels/qwen/output/embedding.loom), [Qwen head](../programs/qwen35/output.loom) | Own row selection, parameter layout and scratch around shared numerical operations. Llama Q4/Q6 adapters and the Q8 model route reuse the common config-free F32 epoch operation, which owns encoding selection, input_begin, count and compact active-row addressing. The model has one embedding invocation; adapters preserve consumed entrypoint signatures. No F16 rounding stage is introduced. Tied weights are parameter aliases, not a reason to duplicate a table. Check architecture/configuration admission before borrowing a wrapper. |
| Selected-ID publication | [Shared effective-stop publication](../kernels/publication/epoch_two_stops.loom), [Qwen](../kernels/qwen/output/publication.loom) | R epoch/private selected IDs; W public output. Matching direct epoch contract permits one logical result at physical slot0..15, no-output preserves output. Llama's source-EOS policy supplies three slots: extracted header EOGs (absent optional EOM aliases the actual EOT) or plain ChatML endoftext/im_end/endofturn, with canonical im_end distinct from declared endofturn EOS. Native publication applies the shared effective-stop operation and preserves the private raw winner. [Gemma publication](../kernels/publication/epoch_two_stops.loom) and Qwen3 use shared [two-stop mapping](../kernels/publication/two_stops.loom): a pure `i32` token/two-stop-ID/terminal operation. It maps either supplied source stop to the canonical terminal, preserving private raw IDs and nonstops. GGUF EOS and vocabulary-derived policy stop identities remain distinct; no numeric token IDs are embedded in the common helper. [Forced publication checks](../kernels/gemma3/testing/publication_checks.loom) cover both stops, nonstops and no-output; [Llama relocated-ID checks](../programs/decoder/testing/adjacent/token_policy_checks.loom) cover all three numerical/host stop routes. Not a general sampler or multi-output implementation. [Epoch checks](../architectures/llama/testing/epoch_checks.loom), head/output component fixtures. |
| Model / epoch / preparation / execution | [Llama](../architectures/llama/BUILD.bazel), [Qwen35](../architectures/qwen35/BUILD.bazel), [Gemma3](../architectures/gemma3/BUILD.bazel), [Qwen3](../architectures/qwen3/BUILD.bazel) | Each public epoch owns private selected-ID scratch, calls private model computation, then publishes. Model owns layers/head/state effects; preparation owns allocations/stages; Llama/Gemma/Qwen3/Qwen2 preparation adapters retain only root/diagnostic strings; [ordinary preparation](../serving/ordinary_prepare.loom) reads the ten generated `loom_port.serving.*` geometry facts directly, and [ordinary host control](../serving/ordinary_control.loom) remains shared; Qwen35 retains its own host policy. Shared [snapshot count](../kernels/epoch/count.loom) owns the 12-byte model count snapshot. Reuse this split; family layouts remain explicit. [Host contract test](../serving/testing/epoch_control_test.cc). |

Ordinary preparation tests share the neutral
[VM/link/record harness](../serving/testing/ordinary_prepare_harness.h).
Independent geometry, roots, markers and capacity cases belong to each
architecture: [Llama](../architectures/llama/testing/prepare_test.cc),
[Gemma3](../architectures/gemma3/testing/prepare_test.cc),
[Qwen3](../architectures/qwen3/testing/prepare_test.cc) and
[Qwen2](../architectures/qwen2/testing/prepare_test.cc) and
[Spark](../architectures/spark2_5/testing/prepare_test.cc).
Each owns its strict `:prepare_test` target and direct descriptor-fixture
dependency; [Qwen35](../architectures/qwen35/testing/prepare_test.cc) keeps
its distinct hybrid-storage suite and the existing preparation VM support.


Ordinary preparation reads the generated `loom_port.serving.*` facts:
`hidden_size`, `layer_count`, `kv_size`, `history_capacity`, `token_capacity`,
`cache_capacity`, `pool_capacity`, `cache_base`, `map_origin`, `recurrent_origin`
and `recurrent_bytes`. Cache base, map origin and recurrent origin are offsets;
the other eight are index values. Spark uses all attention layers and the
existing four-byte dummy recurrent slot. LFM2 and ordinary LFM3 place their
complete convolution history before the attention K/V planes. The common
configuration writer serializes already-admitted family geometry. The architecture adapter supplies
only `ordinary.epoch_root` and `ordinary.unsupported`; token policy
supplies the terminal marker. These feed the existing single-request pooled
allocation/stage records, not an arbitrary state layout. The concrete epoch and
publication commands remain architecture-owned.

### Routed Gemma4 compute checkpoint

The [Gemma4 assembly](../architectures/gemma4/model.loom) composes local/global
attention, a dense GeGLU branch and top-eight expert routing for the admitted
30-layer E2816/F704/X128 profile. Its
[family adapters](../kernels/experts/gemma4_routed.loom) reuse shared projection,
expert format and routing helpers; fused Q4_K or Q5_K gate/up and Q5_0, Q5_1 or Q8_0 down support
this profile's block32 tails. Expert/router normalization consumes the same
configured RMS epsilon as the other normalization stages. Count guards zero
inactive rows; the [SOURCE/bytecode adapter fixtures](../architectures/gemma4/testing/BUILD.bazel)
cover those guards, strides, output canaries and alternate epsilon values.

The [shared spec/reader](../../tools/model/architecture_spec.cc) owns common logical facts;
[padded/PLE hooks](../../tools/model/semantic_hooks.cc) retain mixed geometry and tensor roles.
The [source-facts adapter](../loom_port/architectures/semantic_hooks.cc) derives
the proportional rotary cutoff from the admitted profile and frequency tensor
descriptor. The [configuration tests](../loom_port/testing/gemma4_configuration_test.cc)
cover malformed roles and actual checkpoint facts.
Full 30-layer numerical SOURCE/bytecode modules materialize at context64/4096.
This is a compute-source checkpoint, not whole-model support: full-model state,
original-template packages and Serve remain separate qualification. Recorded
isolated dense/expert numerical discrepancies remain unresolved; bounded adapter
passes do not establish whole-model accuracy or performance.

### Plain dense Gemma4 profiles

The same assembly also admits the plain 48-layer 12B and 60-layer 31B
profiles without expert metadata, PLE or shared KV. The reader binds their actual
per-layer shapes and encodings; configuration selects a dense GeGLU FFN while
retaining common local/global attention, state, output and publication programs.
Dense roots contain no router or expert parameter requirements. The existing
FFN command shares its dense projection/GeGLU prefix and selects the routed or
plain result using generated configuration independently of layer-input support.

The selected 12B Q4_K/Q6_K, BF16 and Q8_0 checkpoints and 31B Q4_K/Q6_K checkpoint
reuse existing projection and embedding encodings. The generated head remains
tied to stored token embeddings. Local/global head geometry and descriptor-derived
rotary pairs determine the shared padded attention configuration. GeGLU accepts
both routed and dense FFN widths; its runtime indexing must not assume the
routed-only width. Both declared `<eos>` and `<turn|>` EOS variants resolve the
same two raw vocabulary stops without checkpoint-specific token IDs.

[Native configuration](../loom_port/testing/gemma4_configuration_test.cc),
[late materialization](../architectures/gemma4/testing/materialization_test.cc)
and [preparation](../architectures/gemma4/testing/prepare_test.cc) tests cover the
dense geometries and guards. The optional
[family sequence/state checker](../architectures/gemma4/testing/run_layer_validation.py)
uses reflected weights and public command observation. Actual-weight mode proves
bounded state ownership, guards and SOURCE/bytecode parity, not full-model accuracy.
Historical numerical diagnostics remain separate; this support adds no accuracy,
throughput, media or PLE qualification.

## Text, tokenizer and serving policy

The selected GGUF template owns fresh prompt structure, literal text and defaults.
The shared compiler and analysis generate request adaptation, prompt rendering,
output/tool parsing, completion and continuation controls from that source. Native
token binding validates its consumed globals and analyzed terminal.
Numerical architecture does not select prompt formatting.

| Piece | Owner | Available behavior and boundary |
|---|---|---|
| Byte, string and JSON operations | [strings.loom](../text/common/strings.loom), [json.loom](../text/common/json.loom), [jinja.loom](../text/common/jinja.loom) | Shared byte comparison/assembly, selected trimming, JSON lookup/quoting and compiler value operations. Preserve whitespace according to the source template. JSON helpers do not promise Python-compatible floating-point spelling. |
| GGUF input compilation | [Compiler](../jinja/compiler.h), [package composition](../loom_port/chat_policy.cc) | Compile actual selected source, including supported literal/structural changes. Unsupported language features fail with source diagnostics before publication. Reasoning metadata is qualified from the actual source, without fixture fallback. Generated text belongs to control, independently of weight preparation. |
| Generated request and input preparation | [Request emitter](../text/serve/request_emitter.h), [environment](../text/generated_input/environment.loom), [request](../text/generated_input/request.loom), [preparation](../text/generated_input/prepare.loom) | Adapt admitted native requests from the analyzed source, preserve omitted options, and evaluate the whole prompt at chat begin. Fresh USER uses the same evaluator; continued USER uses the source-qualified continuation renderer or its precise unavailable diagnostic. Shared member/set/project operations remain neutral. |
| Generated response and host controls | [Format analysis](../text/analysis/format_analysis.h), [output emitter](../text/serve/output_emitter.h), [output helpers](../text/output/BUILD.bazel), [host](../text/generated_input/host.loom) | Source-derived content/reasoning/tool parsing, startup state, completion replay and finite reasoning metadata. Plain, JSON-call and tagged-call formats reuse shared mechanics. Supported sources include all nine maintained templates; supported mutations compile through the same path. No handwritten per-template protocol products or fingerprint selection. |
| Joined call-notation controls | [Format analysis](../text/analysis/format_analysis.cc), [JSON output mechanics](../text/output/json_calls.loom) | Private namespace list accumulation and literal joins retain source call/argument repetitions. The closed `name(key=value)` route supports source-proved escaped apostrophe strings, JSON containers and Python scalars. Requested tool/property names disambiguate raw captures; unknown or positionally ambiguous names/keys are unsupported in this route. This lexical domain does not enforce schema types or required fields. Existing XML/JSON routes retain their contracts. [Analysis/recipe cases](../text/analysis/testing/format_analysis_test.cc) and [SOURCE/BC parser/stream cases](../text/serve/testing/output_emitter_test.cc). |
| GGUF source selection and control preparation | [Selection](../loom_port/chat_policy.h), [implementation](../loom_port/chat_policy.cc) | Select owned scalar/named GGUF source with explicit duplicate/default diagnostics, then `PrepareGeneratedText` compiles and validates actual source-derived controls. Numerical architecture does not select text behavior. |
| GGUF token facts and native association | [Metadata](../../tools/model/text_metadata.h), [binding](../loom_port/token_policy.cc) | Validate consumed role IDs, actual BOS/terminal pieces, atomic markers and the matching native tokenizer JSON. EOS and canonical terminal remain distinct; numerical publication is checked independently. Gemma rejects encoded IDs outside its source vocabulary. This is not full tokenizer reconstruction or universal ordinary-vocabulary parity. |
| Identity and greedy request policy | [Identity](../text/common/identity.loom), [greedy](../serving/greedy.loom), [request checks](../serving/request_check.loom) | Shared model-name data, no image support, and existing greedy option validation. Model heads use argmax; no new sampling/RNG is implied. |
| Native host contract and declared products | [Interface](../serving/control_interface.loom), [resource inventory](../serving/BUILD.bazel), [assembly tests](../serving/testing/assembly_contract_test.cc) | Existing public hooks and BUILD-owned products for linking. Component and public-package tests remain distinct; internal environment probes do not add serving exports. |

Original Jinja fixtures are independent test inputs, not production renderer assets.
Fixed native completion/tool hooks cannot receive arbitrary original request
kwargs. Generated turn controls record the original free inputs they must omit;
the shared request adapter rejects any supplied value for those names at both
the request root and `model_options`, before rendering. The absent domain retains
original Undefined behavior and errors. Native/history/compiler inputs remain
unavailable rather than being silently omitted. This bounded mode does not imply
support for optional builtin-tool or other request-context modes.
Completion admits the Boolean `tool_calls|length > 0` presence observation through
its existing nonempty formatted-fragment domain; arbitrary counts and call-record
inspection remain separate capabilities. Original history lists are unchanged.
The [shared output scanner](../text/output/stream.loom) treats a neutral prefix
with an optional reasoning opener as content when the opener is absent. Explicit
or already-open reasoning keeps its own state. Split openers remain buffered;
an incomplete opener at finalization becomes literal content. The
[output tests](../text/serve/testing/output_emitter_test.cc) cover direct scanning and
public SOURCE/bytecode content, reasoning and exact checkpoint behavior.
The [public native checker driver](../text/testing/check_reference.py) checks actual
published controls in SOURCE and bytecode against independent prompt/full-token-ID
expectations. Direct compiler tests retain source mutations. Component tests additionally
probe the internal environment. Response/parser/completion, option discovery and
RAW/USER input tests retain their own authored assertions. Source compilation does
not expand native endpoint admission or claim exact float-tool serialization parity.

Actual native text-policy checks use the pinned runtime's public test executable
`//loom/src/loom/serve/testing:text_request_check`, driven by
[check_reference.py](../text/testing/check_reference.py). It owns the real native
modules and reports prompt/full tokens, streaming output, tool calls and
completion. Each invocation prepares one policy/request; it does not expose
RAW/USER or persistent checkpoint/session tests. Focused source preparation tests
and actual model lifecycle checks own those distinct boundaries. No private SDK
visibility exception or copied native module is part of this testing contract.
Actual-source XML and Hermes parser ledgers live in
[generated output tests](../text/serve/testing/output_emitter_test.cc).
The [independent pinned reference runner](../text/testing/reference.py)
requires explicit local adapter, cases, immutable template/tokenizer and output
paths; original-GGUF template input uses the explicit `--source-override` flag.
The [generated component consumer](../text/testing/generated_adapter_consumer.BUILD.bazel)
uses public compiler/runtime modules for source preparation checks. Compiler,
input preparation and native serving acceptance are separate responsibilities;
passing an internal wrapper does not prove the runtime can bind the exported
hooks. Existing output and JSON checks retain their independent expectations.

Compatibility token repairs belong to Loom Port's [single catalog](../loom_port/token_conventions.cc).
[Standard HF JSON materialization](../loom_port/tokenizer_materialization.h) changes
only affected added-token records; the converter validates the exact serialized
bytes served by the unchanged pinned runtime. Atomic matching is independent of
the special flag. Visible protocol markers retain matching with `special=false`;
hidden/unused controls use normal Serve's existing skip-special decoding. This is
not native UNUSED-attribute parity for arbitrary raw skip-special=false APIs.
Absent unused padding IDs are already non-decodable and do not create fake native
vocabulary entries. Shared assets and source templates are never rewritten.

Token-to-byte normalization/decoding belongs to the existing native tokenizer;
generated output parsers classify content/reasoning/tool streams. A new tokenizer
JSON may use an existing implementation yet fail consumed-role or terminal checks.
Test the parser and actual encoding/decoding before declaring an engine missing.
Declared EOS, template end-of-turn, PAD, BOS and publication mapping remain
distinct. Multiple-stop behavior is not established simply by adding marker data.

For text onboarding, select the actual GGUF source with `SelectChatTemplateSource`
and prepare its controls with `PrepareGeneratedText` and the matching native tokenizer.
Reuse shared analysis/emission for supported structures. Add a compiler feature for
an unsupported source construct rather than handwriting a prompt renderer or adding
a profile. Validate actual published controls against independent original Jinja and
full token IDs. Similar marker strings alone do not prove compatibility.


The exact MiniCPM-OCR-1.0 checkpoint also qualifies bounded ordinary text through
its existing Qwen35 numerical sequence. Original-template full-token-ID controls
and generated SOURCE/serialized-control-bytecode packages pass actual streamed
prefill beyond one chunk, dependent complete history, fresh reset, accounting,
canonical continuation and pair parity, followed by clean shutdown. Image inputs
are explicitly rejected. The short output budgets establish operational behavior;
they do not qualify OCR images, answer quality, independent full-model accuracy,
throughput or later source/runtime changes.

## Extraction, configuration and packaging

| Piece | Owner | Current coverage |
|---|---|---|
| Header/tensor catalog | [gguf_catalog.h](../../tools/model/gguf_catalog.h), [implementation](../../tools/model/gguf_catalog.cc) | F32/F16/Q4_0/Q4_1/Q8_0/Q5_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/IQ3_S/Q3_K encoded size/range interpretation. [Tests](../../tools/model/testing/gguf_catalog_test.cc). |
| Logical model descriptor | [model_descriptor.h](../../tools/model/model_descriptor.h), [shared reader](../../tools/model/model_descriptor.cc), [family loaders](../../tools/model/architectures), [tensor-name helper](../../tools/model/tensor_names.h) | Llama, Qwen3, Qwen2, Qwen35, Gemma3, LFM3 and Spark role/shape/layer/state mapping; family loaders own metadata/layout differences, while loading and configuration share role-to-checkpoint-name spelling; logical admission is separate from numerical/provider support. Gemma effective local-window/global RoPE metadata is required and retained; Spark retains fused QKV and per-layer effective rotary widths, with zero inheriting the model width; other family restrictions remain explicit. [Tests](../../tools/model/testing/model_descriptor_test.cc). |
| Generated configuration/bindings | [configuration.h](../loom_port/configuration.h), [common producer](../loom_port/configuration_internal.h), [family mappers](../loom_port/architectures) | Numeric facts, named tensor bindings and pure layer data lookups for supported families. The common producer retains constructed-descriptor name/shape/encoding/range checks. Checked canonical projection and ordinary embedding facts own format-specific bounds and exact bytes; transactional binding retains role/name/rank/extents/ranges and rejects overlap before publication. Ordinary Llama/Gemma3/Qwen3/Qwen2/LFM3/Spark preparation uses one shared typed fact writer; numerical configuration symbols remain family-owned. Token/prefill capacities remain<=512; logical context capacity is separate. Gemma window/state witnesses derive context from the local window plus64 (576 for1B and1088 for12B); package context remains an explicit generation setting; family restrictions remain explicit. [Tests](../loom_port/testing/configuration_test.cc). |
| Architecture selection | [architectures.h](../loom_port/architectures.h), [finite assembly entries](../architectures/assemblies.bzl), [resource BUILD inventory](../serving/BUILD.bazel) | Each entry selects explicit implementation/preparation/execution products, its data-only configuration mapper, fixed numerical publication-slot layout and existing context limit (Llama131072; others262144). Qwen3 and Qwen2 require the selected scaled-F16 projection product; Qwen35 requires H256 prefill. Geometry/encoding admission stays in the mapper and native providers. `architecture_selection` owns these policies; configuration/token-policy facades depend on it, while generic native linking depends only on `architecture_types`. |
| Source publication facts | [Publication](../loom_port/publication.h), [central conventions](../loom_port/token_conventions.h), [catalog](../loom_port/token_conventions.cc) | Raw declared roles, effective generation stops and canonical runtime terminal are distinct. One finite catalog owns marker aliases, compatibility stop additions/exclusions and token visibility/classification repairs. IDs come from bounded GGUF vocabulary/type scans. Shared host/GPU mapping consumes an explicit configured table (capacity64, overflow rejects); raw selected IDs remain private and unchanged. Existing layout slots are retained as adapters. Numerical-only host-managed products use identity publication until a package supplies source facts. Native binding independently verifies the effective identities and can decline source-ending reuse without changing original prompt bytes. |
| Builder / native link / materialization | [Public API](../loom_port/gguf_model_builder.h), [linking](../loom_port/linking.cc), [maintained passes](../loom_port/materialize.loom) | Open -> Configure -> BuildModule/WriteModule or WritePackage. Configuration can be inspected before product loading; numerical-only generation is independent of chat/tokenizer admission. [Builder tests](../loom_port/testing/public_builder_core_test.cc). |
| Package writer / converter | [package.cc](../loom_port/package.cc), [CLI](../../tools/loom-port/main.cc), [guide](gguf-export.md) | SOURCE/BC Serve package, external GGUF references, optional derived standard tokenizer JSON, token-convention provenance, and safe new-directory publication. Use the existing path for a new family. [Package tests](../loom_port/testing/package_test.cc). |

A new family adds its authored logical reader and scoped tensor-name exceptions
in `tools/model/architectures/<family>.cc`, its data mapper in
`lib/loom_port/architectures/<family>.cc`, its maintained Loom sequence and focused
cases, then one [finite assembly entry](../architectures/assemblies.bzl).

Qwen35 descriptor extraction retains `stored_layer_count` separately from executed
ordinary layers. A declared trailing `nextn_predict_layers` count selects only
the ordinary prefix after validating stored dimension/recurrent arrays. Tensor
names, byte ranges and unused auxiliary entries stay in the full catalog; no MTP
commands or parameter uses are generated. Other families retain their rejection
of unsupported auxiliary execution. The mapper emits checkpoint and base counts
separately. This permits raw checkpoint use without stripping or rewriting GGUFs.
[Build-owned generation](../../build_tools/model_assembly.bzl) emits separate
logical/native declarations and selectors, resource product triples and eligible
ordinary prepare/control/epoch forwarding shells. Logical extraction retains no
native-serving dependency; generated shells do not generate operation order.
The ordinary six-family ABI preserves Llama's existing
`llama32_publish_epoch_id`; Qwen35 remains an explicit custom assembly.
Existing operation-owned source closures and actual product outputs remain
explicit. Extend publication/text association only for actual semantic changes;
there is no runtime registration or provider discovery. [SOURCE/BC test helpers](../../build_tools/loom_testing.bzl)
retain provider/check boundaries and independent cases, while projection fixture
expansions live only in build outputs.

Model-level package generation exists for the supported Llama, Qwen35, Gemma3,
LFM3, Spark, Qwen3 and the first Qwen3MoE profile. The
[export guide](gguf-export.md) describes the shared export flow; component and
model proof entrypoints are linked above.
Independent full-model fidelity remains a separate qualification; successful
linking or a plausible response must not upgrade a component's numerical claim.

Qwen3 uses an ordinary Q/K-head-RMS, full NeoX rotary, ungated GQA and
SwiGLU sequence with independent query and residual widths (the initial fixture
has E1024, Q2048, KV1024, H128 and F3072). Its compact architecture calls shared
projection/scalar operations rather than copying the downloaded unrolled model.
Its tied or independent Q6_K last-row head uses the shared
[greedy composition](../programs/output/last_greedy.loom) and explicit norm hook;
that head retains its existing compatible packing policy, distinct from the new
canonical short-row matrix route. The descriptor's `tie_word_embeddings` fact
selects the embedding parameter or the independent `output.weight` parameter;
the output role keeps its validated Q6_K shape, byte extent and source range.
Common ordinary preparation is maintained in
[ordinary_prepare.loom](../serving/ordinary_prepare.loom), with family adapters
supplying facts. Hardware-specific matrix scheduling is not GGUF configuration.

Qwen3MoE shares the Qwen3 attention, layer and output backbone and the ordinary
generated epoch, selecting its routed FFN adapter
instead of the dense FFN provider. The shared
[RMS/routed/residual motif](../programs/ffn/rms_routed.loom)
owns normalization, local scratch and one residual update; it reads count,
gamma, router and expert weights and updates active residual rows. The
residual update is published by the shared ordered expert reducer: the expert
sum starts at zero and completes before the original residual-left F32 add.
The routed result needs no separate global temporary or residual launch, and
inactive/invalid-count residual rows stay untouched. Plain and residual-seeded
expert entrypoints keep their existing arithmetic and inactive-zero behavior.
The [parallel softmax router](../kernels/routing/softmax_top8.loom) selects eight
experts for singleton decode with 128 experts on the tuned gfx11 provider.
Other capacities and geometries retain the shared softmax route.
The first
profile is E2048/F768,128 experts/top8, with true rank3 expert tensor bindings;
the ordinary dense FFN metadata does not determine expert width. The
[native facts tests](../loom_port/testing/qwen3moe_configuration_test.cc),
[assembly tests](../architectures/qwen3moe/testing/materialization_test.cc),
[RMS fixtures](../programs/ffn/testing/routed/rms_routed_fixtures.py) and
[actual-weight helper](../programs/ffn/testing/routed/real_weight_fixtures.py)
cover the bounded model composition. Actual-weight checks sample selected
expert intermediates and Q6_K/Q8_0 head rows; they do not establish full-model
accuracy. The 2507 checkpoint has SOURCE/bytecode package and bounded Serve
coverage. The original 20-shard Qwen3-30B-A3B Q4_K_M checkpoint also has
public SOURCE and true-control-bytecode package and bounded AMD Serve coverage.
Its 579 tensors across all 20 members retain local source ranges; all 48 layers
preserve the original context40960 and RoPE base1e6. Exact original-template
full-ID controls, selected actual Q4_K/Q6_K expert/router/RMS/residual/head
witnesses and repeated-row C3 zero/partial/full-count guards pass in both forms.
The Serve witness uses T17/C512, four generated tokens, chunked prompts longer
than17, dependent decode, complete-history follow-up, reset/replay, accounting
and public shutdown. This qualifies that exact split checkpoint, without a
full-model accuracy, diverse-batch, throughput or shipping-wheel claim.
Both exact Qwen3-Coder-30B-A3B-Instruct publications (ggml-org and Unsloth)
have numerical facts/binding and bounded original-template package/Serve coverage
in SOURCE and true-control bytecode. The T17/C512 witness covers prompts longer
than17, dependent decode, complete-history follow-up, reset/replay, accounting,
SOURCE/bytecode response parity and public shutdown. Original-template controls
also have byte/full-token-ID and zero/one/two-call completion/follow-up checks.
This does not establish full-model accuracy, diverse-batch throughput or arbitrary
context support. The shared head consumes the generated physical output
tag and existing policy selector: Q6_K retains compatible policy0 and Q8_0 uses
canonical policy1.

For singleton routed width-2048 blocks, [the ordered residual epilogue](../kernels/routing/weighted_top8.loom) publishes the next attention RMS row. The decoder carries that row between layers and retains the plain residual epilogue at the final layer.

Mellum2.1 uses the shared [architecture specification](../../tools/model/architecture_spec.cc),
[reader](../../tools/model/architecture_spec.cc), [mapper](../loom_port/architectures/ordinary_decoder.cc) and maintained
[layer sequence](../programs/decoder/layer.loom) and ordinary model loop,
with family attention/FFN hooks and retained public roots. Its bounded profile is
E2304/Q4096/KV512/H128, routed F896/64 experts/top8, Q8_0 dense projections
and independent output. The effective output policy preserves original-F32 raw
heads, compatible Q4_K/Q6_K heads and canonical Q8_0 heads; Q4_K/Q6_K facts
encode that existing compatible behavior. Original rank3 expert ranges retain independent
Q4_K/Q5_K/Q6_K/Q8_0 gate/up and Q5_0/Q8_0 down encodings. Dense FFN metadata
is not the routed width. Per-head Q/K RMS precedes plain local rotary or the
resolved global YaRN profile. Per-layer window facts select local1024 or full
causal traversal over the full paged F16 KV pool; the thin
[ungated window adapter](../programs/mellum/attention.loom) retains scalar fallback.
The [caller](../programs/mellum/matrix_attention.loom) uses the common singleton
window evaluator after unchanged preparation/publication; multirow and raw routes
retain the original scalar policy. The nongated wrapper omits the gate epilogue. The [native tests](../loom_port/testing/mellum_configuration_test.cc)
cover original records and transactional malformed-fact rejection; actual-weight
[component roots](../architectures/mellum/testing/layer_roots.loom) and the shared
[layer](../architectures/qwen3/testing/emit_layer_validation.cc) and
[state](../loom_port/testing/run_epoch_validation.py) helpers expose bounded
arithmetic, page ownership and local/global retention checks. The explicit
`--mellum-singleton-window` state mode compares output slots through the same
singleton root, with exact post-state and window checks, while retaining the
multirow input-offset comparison. It does not assert bitwise equivalence between
the singleton partitioned evaluator and the multirow scalar evaluator.
Original-template
controls and ordinary SOURCE/bytecode Serve are qualified separately from
numerical components; unsupported custom tool-result content parts remain a
native host admission boundary. These checks do not establish broad model
accuracy, performance, media support or a different device backend.

Laguna XS uses the shared [architecture spec and reader](../../tools/model/architecture_spec.cc),
[numerical configuration](../loom_port/architectures/ordinary_decoder.cc) and authored
[public family roots](../architectures/laguna/BUILD.bazel) forwarding to the ordinary
model loop and decoder layer, with family attention/FFN hooks. Per-layer facts preserve
E2048/H128/KV8 with global QH48/partialR64/YaRN32 and local
QH64/fullR128/plain rotary/window512. Weighted Q/K head RMS covers all128
channels; the partial global tail is normalized without rotary amplification.
Its thin [rotary](../programs/laguna/rotary.loom) and
[softplus head-gate window](../programs/laguna/attention.loom) adapters call shared
RMS/rotary/window math. Q8 gate logits come from the same normalized rows as
QKV; their per-head softplus multiplies attention before Q6_K output projection.
The leading dense F8192/Q4_K layer precedes routed F512/256-expert/top8 layers.
Those call existing corrected-sigmoid selection and selected experts, alongside
always-on shared F512/Q8_0 SwiGLU; there is no learned shared scalar gate.
Correction bias ranks sigmoid probabilities while combination uses unbiased
selected probabilities normalized then multiplied by2.5. Both branches sum
before one actual residual update. Native
[facts tests](../loom_port/testing/laguna_configuration_test.cc) check original
ranks/ranges and malformed profiles; test-only
[layer/adapter](../architectures/laguna/testing/layer_roots.loom) and
[frozen-input route](../architectures/laguna/testing/routing_roots.loom) roots
expose the corresponding bounded numerical seams. Routing readback for frozen
inputs is separate from internal whole-layer routing. The shared state helper
selects the actual first local layer for its inclusion witness, preserving
full pooled history for global layers. Public packages retain original template
and tokenizer identities; component availability does not imply broad accuracy,
performance, media, drafting or alternate-backend qualification. Numerical
composition and original-template controls are qualified at the recorded
checkpoint. With published HRX 0.3.0, the original short and long prompts also
pass exact full-ID/rendered-byte and capacity checks. Generated SOURCE and
serialized-control-bytecode packages pass bounded Serve continuation, fresh
reset, accounting, pair parity and shutdown checks. This resolves the recorded
retained-byte tokenizer blocker without shortening the original long prompt or
replacing its tokenizer. All serving responses were limited to four output
tokens and ended at the length limit; they establish operational behavior,
not answer quality or independent full-model accuracy. These results retain
their recorded source/runtime identities and do not qualify later source changes.

Muse-Glimmer uses its [reader](../../tools/model/architecture_spec.cc),
[mapper](../loom_port/architectures/ordinary_decoder.cc) and authored
[family sequence](../architectures/muse-glimmer/model.loom). The two bounded
profiles preserve E6656/F19968/L52/QH32/KH2/H128 and V202048, independent heads,
and either Q8_0 roots/attention with Q4_K FFN or Q6_K roots/KV, Q4_K query/gate
and Q5_K output/FFN. Scalar interval4 and the explicit boolean schedule resolve
to three local window2048/full-RoPE layers followed by one global NoPE layer.
Raw gather receives one unweighted embedding RMS; each branch has learned
prenorm, with full learned Q/K head RMS before the shared plain rotary/bypass
operation. An elementwise4096 sigmoid gate multiplies attention before O;
weighted post-attention and post-FFN RMS use epsilon1e-8 before their respective
residual additions, separately from ordinary1e-5 norms. Existing canonical and
scaled projection/actual-tag SwiGLU arithmetic is retained. The ordinary greedy
head orders raw logits, as the donor does; the family score helper represents
scale0.1961161345243454 followed by cap20, with independent numerical anchors
rather than a monotonicity-only score claim.

[Native profile tests](../loom_port/testing/muse_glimmer_configuration_test.cc)
cover both complete731-record profiles, per-role tags and transactional
metadata/descriptor rejection. [Adapter fixtures](../architectures/muse-glimmer/testing/adapters_fixtures.py)
exercise weighted/unweighted normalization, gate suppression/contribution,
score order/saturation and ownership. [Actual stage/layer roots](../architectures/muse-glimmer/testing/layer_roots.loom)
expose high-ID gather/normalization, final normalized head/raw/transformed
selected scores and local/global/local layers2/3/4; the shared ordinary state
helper retains page maps, append/chunk/reset and local2048/global history
witnesses. Selected head channels are separate from full-vocabulary numerical
fidelity. Both unchanged embedded templates now have bounded full-ID,
tool/reasoning-parser and ordinary SOURCE/serialized-control-bytecode lifecycle
qualification; the earlier payload-filter and reasoning-frame blockers are
resolved. The shared H128/G16 prefill evaluator preserves owned normalization,
rotary/NoPE, publication and the prepared per-element sigmoid factor, with native
fallback for short or partial chunks. Independent F64 operation checks cover
fresh/global/window2048 evaluation, inactive zeros and eligibility boundaries;
actual52-layer command bindings preserve39local/13global masks and all query/gate
producers. Both publications have P32/C512 SOURCE/bytecode state/reset checks and
original low-reasoning final-answer checks. This short-context model evidence
does not establish expired-window model-state sensitivity or full-model numerical
fidelity: the original both-publication donor-adjacent local2/4 actual-weight
full-output numerical refresh remains open. No media, DFlash, performance or
alternate-backend claim follows from this bounded qualification.

MiniCPM3 uses its [declarative spec/shared reader](../../tools/model/architecture_spec.cc),
[shared numerical emitter](../loom_port/architectures/ordinary_decoder.cc) and authored
[family sequence](../architectures/minicpm3/model.loom). The shared
[decoder layer](../programs/decoder/layer.loom) owns normalization scratch and
attention-to-FFN ordering; its MiniCPM hooks retain latent transforms and scaling.
Its bounded profile is
E2560/F6400/L62,40 query/KV heads, Q rank768 and KV rank256, vocabulary73448
and tied Q6_K embedding/head. Selected shared FFN operations also admit widths
256..32768 in multiples of256 with Q4_K gate/up and Q4_K/Q6_K down; these
size/encoding variations need no family reader/emitter edits. Q_a RMS768 precedes Q_b; KV_a288 splits into
latent256 and shared positional32 before latent RMS256/KV_b. Each logical key
has64 unrotated channels and a final32-channel factored NEOX suffix, while values
have64 channels. Original short/long factor records remain intact; admitted
contexts through32768 select short factors with base10000 and amplitude1.
The two vectors in the selected checkpoint are identical and nonunit.

[Family adapters](../programs/minicpm3/adapters.loom) expand Q/K96 and V64 into
physical H128 rows with explicit zero tails, reuse ordinary F16 KV publication
and attention at scale1/sqrt96, then compact each attended64-channel value
before the original2560-input output projection. This is an expanded cache,
with5120 F16 elements per K or V token plane, not latent/compressed storage.
Only KV_a288 explicitly uses existing canonical Q4_K projection at every static
row capacity because its true columns do not meet the scaled-F16 tile's
multiple64 contract; other matrices retain shared short-row/scaled-F16 selection.
Raw embeddings multiply12; both attention/FFN branches multiply1.4/sqrt62
before residual addition. Final learned RMS multiplies0.1 before tied-head
activation packing/projection. These scales are not moved through quantization.

[Native tests](../loom_port/testing/minicpm3_configuration_test.cc) cover original
rank-specific roles, all748 unique physical records, tied aliases, separate
logical/physical extents and transactional rejection. [Independent adapter
fixtures](../architectures/minicpm3/testing/leaf_fixtures.py) cover rank boundaries,
nonunit suffix rotary, shared positional keys, exact zero tails, inverse value
gather, scalar ordering, invalid counts and guards in SOURCE/bytecode.
[Layer roots](../architectures/minicpm3/testing/layer_roots.loom) retain selected
layers0/7/61, covering actual Q4_K/Q6_K FFN-down storage; [stage roots](../architectures/minicpm3/testing/stage_roots.loom)
expose high-ID gather/scaling and final normalized/scaled tied-head witnesses.
[Actual rank seam roots](../architectures/minicpm3/testing/seam_roots.loom)
observe Q_a/normalization/Q_b, KV_a/latent normalization/KV_b, padded Q/K/V,
attention, exact value compaction and scaled O from the same production helper
sequence; independent host equations supply the device comparisons.
Qualification is bounded numerical composition/state. The selected GGUF has
sole declared EOS `<|im_end|>` and no `<|endoftext|>`; existing one-stop
publication resolves its actual vocabulary identity without an invented second
stop. Separate checkpoint qualification subsequently established the exact
tokenizer, original-template/full-ID controls and bounded SOURCE/bytecode Serve;
those results retain their recorded source/runtime/asset limits. This common
configuration migration adds no broader full-model fidelity, compressed-cache,
performance or alternate-backend qualification.

## Qualification boundaries

### SmolLM3 numerical architecture

The [shared decoder spec and reader](../../tools/model/architecture_spec.cc),
[configuration](../loom_port/architectures/ordinary_decoder.cc) and
[family sequence](../architectures/smollm3/BUILD.bazel) support the selected
E2048/F11008/L36/Q16/K4/H128 checkpoint with tied Q6_K embedding/head.
Physical Q4_K/Q5_K/Q6_K/IQ4_XS operands retain their own formats and ranges.
The family uses ordinary shared operations without learned Q/K head norms;
zero-based layers3,7,...35 bypass rotary preparation from the same checked
layer facts used by logical reading and numerical emission. In-bounds size and
encoding variants use shared operation admission, without a family shape list.
Current ordinary attention/FFN format defaults remain unchanged for other families.

Actual-weight layer2/3 SOURCE/bytecode comparisons cover FFN, attention, residuals,
written cache, poison guards and dependent decode with independent numerical
references. Whole-model T8/C64 state checks cover ownership, chunk/append parity
and reset in both forms; these are not full-model fidelity or128K-context proof.
Original-template public packages export, but default requests still fail at
`strftime_now`: a trusted runtime date provider is required. The original
`/system_override` branch avoids that call; this does not establish default-chat
support. Full ordinary-text qualification remains separate from this numerical
architecture checkpoint. No throughput or shipping-wheel claim follows.


### MXFP4 biased selected-expert components

[MXFP4 decode](../kernels/experts/mxfp4.loom) supports GGML tag39's17-byte,
32-value blocks with exact exponent/nibble ordering, including the GGML
subnormal and exponent255 conventions. Catalog sizing preserves true rank3
expert tensors and checked encoded extents. This does not admit MXFP4 into
ordinary projection or embedding routes.

The finite [biased expert operation](../programs/ffn/mxfp4_biased_experts.loom)
admits D=F2880,32experts/top4 and capacities1..512. It reuses extracted
96-thread three-wave raw-F32 contractions with fused gate/up biases and OAI
activation (alpha1.702, upper-only gate clamp7, two-sided up clamp7 and up+1),
then down projection plus per-expert bias. It consumes caller-selected IDs and
returns per-expert outputs; routing, weighted combine and residual are callers.
Its single transient activation costs46080*C bytes. Inputs, weights, biases,
IDs and active-count packet are read-only; caller output is disjoint. Invalid
counts/inactive rows read only the count packet, not inputs/weights/biases/IDs, and write logical+0.
The existing split-Q8 expert routes and their arithmetic remain unchanged.

[Native admission](../programs/ffn/testing/routed/mxfp4_materialization_test.cc)
and [independent fixtures](../kernels/experts/testing/mxfp4_fixtures.py) cover
SOURCE/bytecode, all256 exponent headers/16nibbles bitwise, count/ID/guard
contracts and a direct mutation-sensitive OAI activation witness. Selected
actual GPT-OSS first/last-layer fullK rows and matching biases exercise experts
0/1/15/17/31 with predeclared binary-conditioned inputs and unchanged routed
contraction budgets. This is component coverage; complete GPT-OSS assembly,
attention/output numerical execution, text and Serve qualification remain separate.

### GPT-OSS numerical assembly

The [GPT-OSS reader](../../tools/model/architecture_spec.cc) binds the
complete GGUF layer roles, including all four attention biases, learned sinks,
router bias and rank3 MXFP4 experts with rank2 biases. The
[configuration producer](../loom_port/architectures/ordinary_decoder.cc) checks every
selected tensor identity, rank, codec, encoded extent and span. Actual geometry
and YaRN facts drive the shared Qwen3 model loop; two family providers compose
[attention](../programs/gpt-oss/attention.loom) and
[FFN](../programs/gpt-oss/ffn.loom) operations without duplicating that loop.

The sequence uses Q5_0 embedding, biased QKV with full-H64 YaRN, alternating
local128/global sink attention, biased output projection, RMS/biased-logit top4,
OAI biased experts, ordered weighted combine and final normalization/Q8 head.
The Q5_0 gather shares the projection word decoder and Q5_1 row traversal while
preserving multiply-only signed zero. Canonical Q5_0/Q8_0 native admission and
head scratch sizing retain logical block32 widths and physical packet rounding.
Source-derived publication maps endoftext/call/return to the existing terminal
without stopping at the nonterminal Harmony channel end.

[Native fixtures](../loom_port/testing/gptoss_configuration_test.cc) and
[strict assembly tests](../architectures/gpt-oss/testing/materialization_test.cc)
cover synthetic and supplied actual 459-tensor/24-layer headers, complete
SOURCE/bytecode numerical roots at capacities1/8/17, and wrong/missing role,
rank, codec, extent, span and schedule rejection. Independent device fixtures
cover bias+YaRN, packet-tail Q8 head, Q5_0 gather/guards/signed zero, D2880
weighted combine and numerical stop publication with existing-profile contrasts.
The actual full24-layer model also passes SOURCE/bytecode epoch equivalence
and ownership at T8/C192: canonical/offset placement, dependent decode,
reset/no-output, local128-window exclusion and lower-edge/global sensitivity,
and complete persistent-state/residual/selected-ID parity. The maintained
[epoch emitter](../loom_port/testing/emit_epoch_validation.cc) and
[state runner](../loom_port/testing/run_epoch_validation.py) admit this family
through the existing ordinary physical ABI and its own terminal identity.
This is numerical execution/state coverage, **not complete model support or a
full-model accuracy claim**. The original embedded template currently rejects an
assistant-history repeated semantic sequence during package export. Original-template/
full-ID text and bounded Serve qualification remain outstanding; no replacement
chat template or text-policy workaround is used.

### Text-only QwenVL decoder profiles

[Qwen2VL](../architectures/qwen2vl/BUILD.bazel), [Qwen3VL](../architectures/qwen3vl/BUILD.bazel),
and [Qwen3VL-MoE](../architectures/qwen3vlmoe/BUILD.bazel) retain their actual
GGUF families, M-RoPE sections, interleaving and deepstack metadata. The
assemblies use the Qwen2 biased-QKV, Qwen3 weighted-head-RMS, or Qwen3MoE
routed execution backbone. The generated
epochs call the shared model and decode commands and publish the variant's
effective stop IDs. Common binders and numerical mappers retain independent
query, hidden and output weight geometry.

Ordinary text supplies no media delta or deepstack features. Qwen3VL-MoE 30B-A3B
uses the first three interleaved coordinates for text positions and a zero
fourth coordinate. The generated frequency table leaves rotary pairs assigned
to that fourth coordinate stationary. Independent
[four-axis preparation fixtures](../kernels/decoder/testing/text_mrope_fixtures.py)
exercise contiguous and interleaved sections, including the fourth-axis fallback,
and distinguish unequal coordinates. Media content parts remain rejected;
literal media-marker strings are ordinary text, not media requests.

The exact cached Qwen2.5-VL-7B-Instruct and Qwen3-VL-4B/8B-Instruct checkpoints
have SOURCE/bytecode original-template/full-ID and output-framing checks,
actual selected-layer independent numerical comparisons, full-model state
append/reset/ownership checks, and bounded Serve generation/dependent decode.
The 4B checkpoint ties its Q6_K output to the embedding; the 7B and 8B checkpoints
retain independent Q6_K output weights. State checks use context64; the
preparation and Serve witnesses use context256. These are text-only, finite
qualification results, not full-media, maximum-context accuracy or throughput
claims. An inherited Qwen2 H128 rotary discrepancy at position4082 remains
outside that finite result; its original stricter-budget failure is retained
for separate attention qualification. Numerical tolerances were not widened.

### Numerical coverage extensions

The Llama composition keeps hidden, query and KV widths independent. Its
[mapper](../loom_port/architectures/ordinary_decoder.cc) binds E-to-Q projections and Q-to-E
output projections; the attention program allocates and addresses query rows
using Q. MiniCPM5's ordinary Llama GGUF is a witness at E1536/Q2048/KV256,
F4608 and vocabulary130560, without brand-specific scaling. The
[model fixtures](../loom_port/testing/public_builder_llama_test.cc) and
[geometry fixtures](../programs/decoder/testing/adjacent/BUILD.bazel) cover these dimensions,
compatible FFN tails and high-ID gather/greedy selection.
For ordinary Llama GGUFs declaring `</s>` as their single EOS, numerical
publication resolves that source identity and aliases the existing three stop
slots to it. No token ID is fixed, and this does not admit a chat template or
tokenizer policy. [Publication and builder tests](../loom_port/testing/BUILD.bazel)
cover relocated IDs, invalid source metadata and numerical-only configuration.

Qwen35 retains its H256/GDN sequence while admitting hidden widths in
multiples256, subject to each projection's bounds. Its E2560/F9216/32-layer
[model witness](../architectures/qwen35/testing/model_test.cc) checks mixed
V/down tags and compact state ordinals; the
[block emitter](../architectures/qwen35/testing/emit_block_validation.cc) exposes
isolated GDN and attention roots with their actual per-layer weights.
Each GDN layer can bind split QKV and gate weights or fused
`attn_qkv_gate.weight`, and split beta/alpha or fused
`ssm_beta_alpha.weight`. [Configuration and projection checks](../architectures/qwen35/testing/BUILD.bazel)
cover the encoded slices and their consumers.
GDN first-advance reads the caller-prepared clean anchor and writes the selected
destination; subsequent advances read that destination. Position0 alone does
not clear an aliased anchor. Reset tests keep the destination dirty while
providing a separate clean anchor and require fresh-equivalent logical state.

The mixed-IQ Qwen3.8-27B UD-Q4_K_M and UD-Q4_K_XL checkpoints reuse this same
sequence with their independently extracted per-layer formats. Each contains
64 ordinary layers and an excluded auxiliary layer; storage sizing covers all
65 while numerical binding selects the ordinary model. Their selected IQ4_NL,
IQ3_S and Q3_K projections use canonical Q8 packets. SOURCE/bytecode export and
bounded Serve checks cover prompt, dependent decode, history, reset/replay and
accounting. These are two checkpoint variants, not a new architecture or a claim
of full-model numerical fidelity, media support or optimized IQ performance.

Bonsai 1.7B, 4B and 8B Q1_0 checkpoints reuse the ordinary Qwen3 sequence and
shared canonical Q8 projection policy. All three use factor 4 YaRN; their original
contexts are 8192, 8192 and 16384 respectively. The 1.7B and 4B heads are tied;
8B uses its independent `output.weight`. The 4B query width 4096 remains distinct
from hidden width 2560. [Actual-asset configuration checks](../loom_port/testing/qwen3_configuration_test.cc)
validate every layer and named tensor range at token capacities 8 and 128.
Bounded qualification covers strict SOURCE/bytecode roots, actual first/middle/last
weight rows, independent first-layer arithmetic, full-model state ownership and
cross-form equivalence, original-template full token IDs/streaming, and Serve
prompt, dependent decode, full history, reset/replay, accounting and shutdown.
These are three checkpoint outcomes, without a new pipeline, whole-model fidelity
or throughput claim. Serving retains the one-resident-request fixed-pool limit.

The [three-tap convolution](../kernels/convolution/shortconv3.loom) curates the
existing LFM2 pipeline's B/C/X compute and history commit. It reads B/C/X,
weights and selected history, writes the output, then updates only two history
rows at the supplied byte origin. Fresh position0 ignores old history; inactive
or invalid packets never commit history. [SOURCE/BC fixtures](../kernels/convolution/testing/BUILD.bazel)
exercise split chunks, reset, malformed packets and guards. New
[H64 row wrappers](../kernels/decoder/rows.loom) reuse head RMS, NeoX rotary,
F16 native64-page publication and plain causal attention. Their
[fixtures](../kernels/decoder/testing/BUILD.bazel) use Q32/KV8, boundary positions,
page63/64 and invalid-packet no-mutation checks.

The shared [descriptor reader](../../tools/model/architecture_spec.cc),
[numerical configuration](../loom_port/architectures/ordinary_decoder.cc) and
[model](../architectures/lfm2/model.loom) assemble these pieces with ordinary
embedding, canonical projection/FFN and a tied Q6 head. The final stored gamma
comes from `token_embd_norm.weight`, after all layers. Attention and convolution
use separate compact state ordinals. A family packet guard rejects invalid whole
chunks before either history or KV writes. [Configuration tests](../loom_port/testing/lfm2_configuration_test.cc)
cover actual role/shape facts, and the [layer runner](../architectures/lfm2/testing/run_layer_validation.py)
uses reflected parameter bindings and runtime-generated sparse weights for
independent mixer/FFN/state and gamma-sensitive head checks. LFM2 and LFM2.5
share a numerical recipe; their actual GGUF weights remain independent inputs.

Ordinary LFM2/LFM2MoE and LFM3 preparation describes the complete convolution
history as one retained recurrent slot before the disjoint K/V planes. This lets
the existing native row owner commit and retain history under elastic backing,
including live trimming and reset/regrowth. Attention-only families retain their
existing dummy-slot geometry. The profile remains one row without checkpoints.
The [manual actual-package regression](../architectures/lfm2/testing/retained_state_test.cc)
compares nonrepetitive LFM2 history bytes against fixed backing across append,
trim and reset. SOURCE/bytecode LFM2-1.2B validation also covers the original
129-ID prefill/decode case and bounded public elastic Serve. The larger reserved
context used to match the public pool budget does not qualify long requests.
LFM3 and LFM2MoE share the corrected preparation contract and retain their
configuration/materialization checks; this repair adds no full-model claim for
those families.

These are numerical construction and staged execution interfaces. They do not
enable new chat-template policies or establish independent whole-model fidelity.

### LFM2.5MoE assembly and bounded serving

The shared [architecture spec and reader](../../tools/model/architecture_spec.cc) and
[numerical configuration](../loom_port/architectures/ordinary_decoder.cc) retain the actual
40-layer schedule, two leading dense FFNs, 38 rank3 expert sets, F32 router and
correction bias. The [FFN provider](../programs/lfm2moe/ffn.loom) reuses the
LFM2 model, layer, attention, convolution and dense FFN bodies. It selects shared
sigmoid-biased top4 routing and the finite D2048/F1536/64-expert operation;
uncorrected selected probabilities supply normalized combine weights.
[Native facts](../loom_port/testing/lfm2moe_configuration_test.cc) and
[materialization](../architectures/lfm2moe/testing/materialization_test.cc)
cover the complete actual table, malformed roles and SOURCE/BC composition.
Selected actual Q4/Q6 routed FFNs have independent arithmetic/guard checks;
actual dense/convolution/attention boundary runs cover append and dirty reset.
The original embedded template now uses source-derived list captures and the
shared quoted-call decoder. This checkpoint has exact original prompt/full-token-ID
and typed-tool/canonical-completion checks in SOURCE and explicit control bytecode.
Bounded actual-model Serve covers initial and dependent decode, fresh replay,
accounting, form parity and shutdown with fixed backing. These checks complement
the numerical witnesses above; they do not establish broad accuracy, throughput,
long-context or elastic-backing coverage for this checkpoint.

### Spark configuration and bounded execution

The [Spark reader](../../tools/model/architecture_spec.cc) and
[mapper](../loom_port/architectures/ordinary_decoder.cc) derive dimensions, fused QKV,
per-role tags/ranges, local/global routing and effective rotary geometry from
GGUF. The pure typed layer lookup returns window, rotary width and F32 log-step
for each layer, allowing independent supported effective profiles in constructed
descriptors; GGUF extraction still follows its maintained metadata schema. Admission intersects consumed operations: hidden128..32768 multiple32,
H256, layers1..64, divisible Q/KV head counts1..128, FFN256..32768 multiple256,
vocabulary1..262208 and each actual projection's format-specific input/output bound.
In particular a Q6_K head/QKV/down operand imposes its own input<=27648;
checkpoint equality is not an admission rule. Constructed descriptor tests cover
shape/tag/routing variation and transactional failures; they do not prove every
admitted shape on hardware.

The training context1048576 remains a source fact. Generated context is bounded
separately at262144 and prefill capacity1..512. Actual generated SOURCE/bytecode
Serve checks use context1024/prefill128 and cover prompt, dependent decode,
chunked prefill, reset/replay, a second turn, thinking and clean shutdown. Local
window512 restricts reads over full F16 paged KV planes for all36 layers; it does
not introduce ring eviction. Larger execution contexts, universal admitted
geometry and independent full-model numerical fidelity are not established by
these checks. Final source review and scoped validation remain separate from
the availability of these components.

### LFM3 reusable pieces and composition

Spark and LFM3 attention bind per-layer gate encoding and exact byte extent via
`loom_port.config.layer_attention_gate`, indexed by original model layer. F32/tag0
retains the raw-input F32 projection; Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 use the
existing canonical packed-input projection with their actual weight encoding. Both produce one F32 logit per query head before the
existing attention sigmoid. The [prepacked dispatcher](../programs/projection/rows.loom)
borrows raw and packed normalized input, reads immutable encoded weights and
writes disjoint logits. Spark shares its existing QKV pack with the gate; LFM3
shares its existing Q/K/V pack. Canonical quantized projection computes static rows, so callers
define inactive normalized input as zero; persistent state writes retain their
separate active-count guards. The [gate fixtures](../programs/projection/testing/BUILD.bazel)
exercise the actual shared dispatcher and tiny per-head output geometry.
Quantized gate admission and capacity sizing use the shared canonical projection
checker, including each format's block/extent rules and Q6_K's input limit27648.
Sharing activation packing does not make weight encodings interchangeable or
qualify a complete model using that encoding.

The shared [architecture spec and reader](../../tools/model/architecture_spec.cc) and
[numerical configuration](../loom_port/architectures/ordinary_decoder.cc) derive layer kinds, compact attention/convolution ordinals, actual tensor tags
and ranges, rotary/window facts and history extent. The [model](../architectures/lfm3/model.loom)
and [layer](../programs/lfm3/layer.loom) retain the maintained operation order.
Numerical admission retains hidden widths1024..8192 in multiples1024, H128,
FFN widths256..32768 in multiples256, seven-tap short convolution, and rows1..512;
individual operations retain their own format/geometry contracts, including Q6_K down-input<=27648.
It uses canonical quantized projection separately for mixed gate/up/down tags,
without requiring another matrix or fused mixed-format provider.
See [descriptor/configuration tests](../loom_port/testing/lfm3_configuration_test.cc).

Mellum, Laguna and these ShortConv families share canonical model, attention,
state and effective-stop publication facts. Their distinct authored numerical
sequences remain separate. Any present LFM3 `decision.type` still dispatches to
the separate [noncausal D1 policy](../../tools/model/semantic_hooks.cc);
its finite task admission and packet geometry remain separate from ordinary
causal preparation and publication, while numerical backbone binding is shared.

All 25 selected families and aliases use the shared spec, reader, numerical
configuration and finite assembly membership; no family reader/emitter callback
registry remains. Numerical token/context capacities use plain canonical model
facts, independently of ordinary serving-state declarations. Inkling retains
24 physical weight layers and 48 chronological state slots, logical/padded
vocabularies, relative/SITU/loop semantics, and its softcap/rank/finish-selected
head. Both GGUF names, `inkling2_loop` and `inkling2`, support contexts through
the 262144-token export limit and prefill through 512 tokens. Paged KV grows
with context, while the 1024-token sliding window, 1024-distance relative
bias table, and per-visit convolution history retain their existing bounds.
Its effective normalization epsilon remains fixed F32 `1e-6` even when positive
finite source epsilon metadata differs. The embedding admits Q8_0 and
Q4_K, the head Q8_0 and Q6_K, and the main attention projections Q8_0, Q4_K and
Q6_K. SiTU experts admit matched Q8_0 or NV40 pairs and aligned Q4_K fused
gate/up with Q5_0 or Q8_0 down. See the
[configuration tests](../loom_port/testing/inkling2_configuration_test.cc).

The [Qwen4Exp descriptor](../../tools/model/architectures/qwen4exp.cc) binds
encodings per layer and tensor role. Its attention, GDN projection,
hyperconnection, PLE projection and MTP roles admit Q8_0, Q4_K, Q5_K, Q6_K or
BF16 where specified. Indexer projections use BF16. PLE convolution accepts
F32, F16 or BF16, and shared expert projections accept Q8_0, Q4_K, Q5_K or Q6_K.
Routed expert gate, up and down each have their own allowed encodings. The
[Qwen4Exp assembly](../architectures/qwen4exp/BUILD.bazel) provides numerical and
Serve products. Descriptor and linked configuration tests cover mixed encodings
within the supported geometry.

| Reusable piece | Owner and contract | Proof entrypoint |
|---|---|---|
| Q5_K row and ordinary embedding | [Q5 row](../kernels/embedding/q5k_rows.loom) shares the [Q5 codec](../kernels/projection/q5k_codec.loom) with projection. [Ordinary gather](../kernels/embedding/ordinary_f32.loom) selects actual tags8/12/13/14 and owns dispatch/footprint checks. It reads active IDs/table, writes F32 rows and zeroes inactive or invalid-position rows. Generic epoch gather retains inactive-preservation semantics. | [SOURCE/BC gather checks](../kernels/embedding/testing/q5k_checks.loom.in), direct row/epoch/ordinary packet cases. |
| Canonical row projection and F32 gate projection | [Rows](../programs/projection/rows.loom) reuse pack/project with actual tags and own packed scratch; callers define inactive inputs. [F32 kernel](../kernels/projection/f32_rows.loom) reads active rows and row-major weights, writes disjoint outputs with inactive zeros; input/output widths1..32768 and rows1..512. | [F32 checks](../programs/projection/testing/f32_rows_checks.loom) include2048→16 and inactive/input guards. |
| GDN F32 or prepacked gate routing | The shared [row projection operation](../programs/projection/rows.loom) selects the existing F32 reduction from actual tag0 or its F16-weight load specialization from tag1, using original normalized F32 activations; quantized tags retain the existing packed operation. [GDN assembly](../programs/qwen35/gdn.loom) selects alpha and beta independently, without an architecture/model flag. F32 weights are row-major W[N,K], exact4*K*Nbytes, T<=C<=512 and K,N1..32768; no repacking or new dot arithmetic. | [Configuration/lookup tests](../loom_port/testing/configuration_test.cc) cover0/0,0/13,13/0 and malformed F32 extents. [Model tests](../architectures/qwen35/testing/model_test.cc) inspect actual kernel inputs and recurrence outputs after SOURCE/BC materialization; external real-header tests cover both Ornith9B variants. The configured builder also reuses this path for the Ornith ordinary-chat package coverage below. |
| Explicit-encoding last-active greedy head | [Shared head](../programs/output/last_greedy.loom) takes encoding and packing policy. It owns normalized, packed, logit and reduction scratch derived from hidden/vocabulary dimensions; callers supply residual/gamma/weight/output and their authored norm hook. Llama selects its actual output tag and per-operand policy; Qwen2 selects its tied or independent physical output table and actual Q6_K/Q8_0 output encoding, independently of the embedding tag, using the existing per-operand policy; Qwen3 and Qwen3MoE select the actual output tag through the existing profile0 policy selector (compatible Q6_K, canonical Q8_0); LFM3/Spark select canonical policy1 and actual output tag. Gemma uses the same sequence through its stored-gamma norm hook. Numerical argmax remains separate from source stop publication. | [Q5 head checks](../programs/output/testing/q5_head_checks.loom), existing head/output checks; [Qwen2 configuration and SOURCE/BC head-consumption cases](../loom_port/testing/qwen2_configuration_test.cc) follow the final head operand to its physical table and packing policy. Exact-checkpoint Serve qualification remains separate. |
| Seven-tap short convolution | [Operation](../kernels/convolution/shortconv.loom) reads B/C/X projections and channel-major F32 weights, writes output and updates only six selected history rows. Fresh absolute position0 never reads old history; append carries samples across chunks. It is not GDN convolution or SiLU preparation. Width256..32768 multiple256, rows1..512. | [Arithmetic/history/guard checks](../kernels/convolution/testing/checks.loom) and [programs](../kernels/convolution/testing/programs.loom). |
| Factor-aware H128 Q/K preparation and gated window attention | [Row wrappers](../kernels/attention/factored_rows.loom) reuse head RMS, NeoX rotary and causal row/window attention. Global frequency divisors are a bound F32 tensor; local rows use factor1 and their own rotary base. R query/norms/factors/gate/map/cache; W rotated rows/attention and selected KV positions through publication. | [Focused SOURCE/BC checks](../kernels/attention/testing/lfm3/checks.loom). |
| H256/H512 proportional rotary and padded F16 attention | [Typed composition](../programs/decoder/padded_attention.loom) combines stored-gamma Q/K RMS, unweighted V RMS, NeoX rotary with a descriptor-derived cutoff, one F16 cache publication, and scale1 causal/window GQA. Seven finite geometry tuples cover the local/global head layouts of dense12B/31B, routed26B and the QH8/KH2 PLE profile; explicit byte strides preserve padded mixed-width planes. [Native facts](../loom_port/padded_attention.h) check cache extents and frequency tensor metadata. | [Independent SOURCE/BC fixtures](../kernels/attention/testing/h512/fixtures.py) cover H512 high lanes, partial rotary tails, C1/17/512, paged ownership, padding, guards, invalid rows and window boundaries. [Native checks](../loom_port/testing/padded_attention_test.cc) verify all three actual metadata/frequency layouts and ordinary13word records. External actual quantized12B local/global QKV witnesses cover initial, chunked append, page crossing and dirty reset in SOURCE/BC. The query-only `llm.attention.padded_read` composition reuses Q preparation and attention while omitting K/V projection and cache publication. The [bounded H512 split evaluation](../programs/decoder/padded_split.loom) selects four context partitions for the 16:2 global geometry with logical capacity at least 1024, one active row and at least 512 visible keys; short, invalid and multirow calls retain serial evaluation. [Shared interval/merge kernels](../kernels/attention/padded_split.loom) keep F32 query, online state, unnormalized partial numerators and final output with existing F16 KV. Decode-shaped C128/C4096 fixtures, unequal partition maxima, empty merges, reused scratch/output transitions and explicit 16:1 component reuse retain the independent oracle budget and guards. Full model/chat and throughput qualification remain separate from these operation checks. |
| gfx11 tiled padded H256/H512 attention | [Provider](../platforms/amdgpu/gfx11/attention_h512.loom), [public selection](../programs/decoder/padded_attention.loom), [arithmetic contract](../kernels/attention/testing/h512_tiled/README.md). Sixteen queries share K/V tiles; F16 Q/probabilities with F32 QK/PV/online state. Bulk-capacity operations use mutually exclusive runtime-count wrappers: counts at most16 retain the original scalar body, larger counts use tiled attention. Static small capacities remain scalar. H256 also tiles bulk prefill. Its windowed route shares tiles across four query heads when the queries per KV head divide into groups of four. Other bulk H256 geometries use one-head tiles. R query/cache/map/control, W disjoint output with exact inactive zeros; no persistent scratch or cache publication. Global H512 GQA8 with packed paged K/V and a full 16-aligned span of 128–512 queries uses four heads per workgroup to share K/V staging. Partial spans retain the one-head tiles. Gemma assembly selects the separately linked platform product. | [Independent staged-policy and paired-wrapper SOURCE/BC fixtures](../kernels/attention/testing/h512_tiled/BUILD.bazel) cover both GQA geometries, query/key tails, nonidentity pages, signed invalid descriptors, all QK fragments/cancellation, probability tails and input/guard preservation. Complete attention benchmarks include both selected dispatches; operation timing alone does not qualify model throughput. |
| Gemma4 dense per-layer inputs and shared-cache consumers | [PLE composition](../programs/gemma4/ple.loom), [slice/normalization/GELU kernels](../programs/gemma4/elementwise.loom), [family layer](../programs/gemma4/layer.loom) | Reuses BF16 model projection, Q8 token gathering, canonical gate/output projection and RMS/residual operations. Prepares all layer slices once per chunk; applies tanh-GELU-gated PLE after dense FFN and before the single whole-residual scale. Native facts admit the 42-layer P256/shared18 Bolt/E4B geometry and 35-layer E2B geometry. E4B/Bolt consumers24–41 alias local22/global23; E2B consumers15–34 alias local13/global14. Consumers never publish cache. The PLE embedding also admits IQ4_NL and IQ4_XS alongside Q8_0 and Q5_K; F32 PLE gate/output weights use the shared raw-F32 matrix route. | [Independent C1/C17 scalar fixtures and cache preservation](../architectures/gemma4/testing/ple_fixtures.py), [actual-weight composition and producer sensitivity](../architectures/gemma4/testing/run_bolt_components.py), [native facts](../loom_port/testing/gemma4_configuration_test.cc), and the existing raw epoch runner. Independent raw-F32 projection checks preserve full F32 activations, exact extents, guarded counts and SOURCE/BC behavior. The real-weight component helper covers selected producer publication followed by consumer reads, page/window transitions and dirty-state reset. Ordinary-text full-model qualification is recorded per checkpoint; these checks do not establish throughput, media support or broad model accuracy. |
| One/two-stop epoch publication | [Shared templates](../kernels/publication/epoch_two_stops.loom) use one packet-guard/slot-write body with selected one-stop or two-stop mapping. Qwen2/Qwen3/LFM3 retain two stops; Spark supplies a single source EOS mapped to the packet terminal, preserving nonstops and private winners. | Existing publication/epoch fixtures and generated model package tests. |

Raw BF16/tag30 weights reuse the same [raw projection reduction](../kernels/projection/f32_rows.loom)
and [prepared dispatcher](../programs/projection/prepared_rows.loom): exact16-bit
word extension, original F32 activations and ascending separate multiply/add,
with rows1..512,K1..32768,N1..262208 at the raw provider. The
[BF16 gather](../kernels/embedding/bf16_rows.loom) shares existing checked table,
ordinary and epoch interfaces. [Gemma composition](../programs/gemma3/attention.loom)
selects raw versus canonical inputs per operand; its epoch gather applies the
existing embedding scale once. Independent [decoder fixtures](../kernels/embedding/testing/bf16_fixtures.py),
[raw arithmetic witnesses](../programs/projection/testing/bf16_rows_fixtures.py),
mixed QKV and full-vocabulary head fixtures cover the operation contract;
exact-model package, state and numerical qualification remain separate outcomes.

Raw F16 alpha/beta weights use the existing
[F32 row reduction](../kernels/projection/f32_rows.loom) with a half-load
specialization: exact F16-to-F32 extension, original F32 activations and the same
ascending-K F32 multiply/add order. [Row routing](../programs/projection/rows.loom)
selects actual tag1 independently per operand, without Q8 activation rounding or
F16 staging of quantized weights. Inactive or invalid-count rows are zeroed;
input and weights remain read-only. Exact weight bytes are2*K*N, rows1..512 and
K,N1..32768. [Independent half-bit/count/guard fixtures](../programs/projection/testing/f16_rows_fixtures.py)
cover the load contract; actual state/model proof remains a separate qualification.
This is projection support, not full raw-F16 embedding/head coverage. The shared
[contract definition](../programs/projection/contract.loom) can link without pulling
the entire quantized projection closure into F16-only consumers.

[Ordinary preparation](../serving/ordinary_prepare.loom) takes eleven generated
facts, including explicit recurrent origin and byte length. LFM3 passes compact
attention count for K/V planes and declares derived convolution history in the
private prefix. Total model layers remain a separate numerical fact. Existing
generated packages disable session/prefix caches and checkpoint pins; the
corrected recurrent description does not add checkpoint restoration support.
Fresh/reset and short-chunk commits must fully define logical history.
[Preparation tests](../architectures/lfm3/testing/prepare_test.cc) reuse the
existing cold-record harness and preserve zero-extra-state records.

The [Compact ChatML test fixture](../text/testing/fixtures/chat_templates/compact_chatml/f45005c5.jinja)
drives generated compact reasoning, XML tools, request adaptation and continuation,
independently of architecture. Input traversal, source BOS insertion and individual
tool-result framing come from the compiled GGUF template.
[Revision cases](../text/compact_chatml/testing/render_cases.json)
and the public native checker compare original-template bytes and
full token IDs. Rich dynamic tool extensions outside the admitted request domain
are rejected rather than silently ignored. Original GGUF facts supply IDs and
source literals; no numerical family branch selects formatting.

### Ordinary H128 Flash2 prefill

The [shared H128 Flash2 body](../platforms/amdgpu/gfx11/attention_flash_h64_h128.loom)
runs global GQA4/7/8 prefill for full 16-row tiles in qualified bulk spans. The
[ordinary prefill adapter](../programs/decoder/attention_prefill.loom)
keeps precise span evaluation for partial packets and the existing P512 route.

### Shared scaled H256 attention

The [H256 Flash2 schedule](../platforms/amdgpu/gfx11/attention_h256_flash2.loom) shares each F16 K/V tile across four query heads and pairs wave32s for F32 score and output accumulation. The gated GQA4 and GQA8 routes use it for one complete prefill span of 128–512 rows in multiples of 16, with the existing span WMMA provider for partial spans.

The [ordinary evaluator](../programs/decoder/scaled_attention.loom) owns static
small/bulk selection and complementary signed runtime-count guards. The gfx11
[H256/H512 tiled body](../platforms/amdgpu/gfx11/attention_h512.loom) reuses the
maintained sixteen-query/sixteen-key online WMMA algorithm with explicit F32
score scale and an optional per-head sigmoid after normalization. Gemma3 and
Spark callers supply their existing cache planes, KV row stride, page/control
origins, window and scale. They retain projection, rotary/norm, publication,
output projection and residual behavior. Gemma3 preserves its positive count>C
packet policy, while the physical query/tile span stays bounded by C and the
remaining context. Spark and padded Gemma4 retain strict count<=C. Inactive
attended scratch is zero-defined without loading inactive Q/gates/maps.

Existing Gemma4 H256/H512 wrappers keep literal scale1 and no gate. The
[wide split-KV provider](../platforms/amdgpu/gfx11/attention_decode_wide_shared.loom)
uses Wave32 query-head tiles for global H512 singletons and small row batches
with at least 128 visible keys. It shares F32 partials and the vector merge
with the singleton wide provider. The
shared selector admits divisible positive GQA groups through 128 heads, C1..512,
global or positive windows, and dense or 64-token-page layouts; it contains no
checkpoint-name routing. Numerical fixtures cover nonunit scale, cancellation,
half-probability underflow, ragged/window/page edges, invalid packets and guards.
[Attention fixtures](../kernels/attention/testing/flash_h64_h128/BUILD.bazel)
exercise prepared evaluators and actual-command SOURCE/BC coverage. Operation gains do not establish whole-model rates.

### Gemma3 geometry and physical vocabulary

The [shared numerical mapper](../loom_port/architectures/ordinary_decoder.cc) derives hidden width,
query/KV head counts, per-layer weight formats and encoded extents from the
descriptor. The same maintained model loop handles the retained1B profile and
the12B geometry (E3840, QH16, KH8, H256, F15360). Preparation sizes its cache planes
from KV width2048 for12B, rather than the head width256. The existing local/global
layer schedule, normalization, GeGLU and residual sequence remain shared.

Local-window RoPE keeps factor1; global RoPE uses the GGUF linear scaling divisor
(8 in the12B checkpoints). Q6_K and Q8_0 embedding rows reuse their owned decoders
and apply sqrt(E) once in F32. The tied head selects the actual encoding. The
[geometry and gather fixtures](../kernels/gemma3/testing/BUILD.bazel) exercise
16:8 grouping, nonzero positions, window boundaries, full physical vocabulary IDs,
inactive rows and guards in SOURCE and bytecode forms.

Canonical Q6_K/Q8_0 projection and greedy selection admit the262208-row physical
vocabulary, including the65th partial-reduction tile. Compatible Q6 operations
retain their262144 bound. The shared capacity declaration covers both products;
each operation still owns its actual admission. Other encodings are not widened.
[Materialization tests](../programs/projection/testing/materialization_test.cc)
check actual SOURCE/bytecode acceptance and rejection, while
[head/selection checks](../programs/decoder/testing/adjacent/output_checks.loom) force winners
and ties across the tile boundary and at the last row.

Physical table rows and lexical tokenizer coverage are separate facts. The12B
files include an image row and unused PAD rows beyond the base vocabulary. Keep
the full embedding/head extents; do not truncate logits to an external tokenizer's
size or invent a PAD mask. Publication uses the actual GGUF EOS106, rather than
copying the1B EOS1. Generated input still comes from the original embedded template;
there is no12B-specific renderer.

The Gemma components, source-driven configuration, package construction and native
text/host contracts have concrete tests. Direct whole-epoch tests compare active
outputs and full state across SOURCE/BC, offsets, dependent decode and reset;
excluded local-prefix invariance and included local/global-prefix sensitivity
exercise window ownership. Their synthetic history is not an independent
full-model accuracy oracle. Standalone numerical checks retain independent
expected values and fixed budgets. Live model semantic qualification remains a
separate gate from linking, bitwise ownership and prompt plausibility.

For another checkpoint, try the existing public numerical/package export before
adding an operation. Inspect all selected tensor roles and exclude auxiliary
layers by the descriptor's existing policy. New linked providers may also add
configuration declarations: check the complete declaration closure, including
finite defaults for unused fixture products, without confusing a declaration's
shared capacity with an individual operation's supported bound. Keep staged
validation witnesses derived from actual geometry and window facts so they remain
applicable when a checkpoint changes dimensions.

### Jinja input compiler proof

The standalone [chat-template compiler](../jinja/compiler.h) parses
supported source into a transient AST and emits ordinary Loom control flow.
Its generated `jinja.evaluate(environment)` accepts an explicit JSON object;
missing names remain distinct from null. [Shared value helpers](../text/common/jinja.loom)
operate on strings, JSON values and sequences rather than interpreting templates.
The compiler has no template-revision lookup or model-family dependency. Its
value-owned AST, diagnostics and nonmoving original-source owner live in
`lib/jinja`; [small syntax tools](../jinja/ast_tools.h) share complete read-only
traversal, builders and location-insensitive expression comparison. Lexical,
capture and effect analyses retain their distinct policies. Format/adaptation
selection shape and startup-mode policy belong to
[chat analysis](../text/analysis/selector.h), above the compiler's existing
two-integer result lowering. Optional [native execution](../jinja/native/template_runner.h)
does not enter the compiler or pure-analysis dependency closure.
`ReadTemplateStringDefault` reuses the same parser for a bounded, unshadowed
external option's consistent literal default/d declaration. It preserves rendering
semantics and reports unsupported or ambiguous facts without inventing a value.
The shared `default`/`d` implementation binds `default_value` and `boolean`
positionally or by keyword, with ordinary value truthiness for the selector.
Arguments remain eager; only the Undefined/falsy selection short-circuits.
Literal-default discovery describes the missing-value fallback independently
of defined-falsy input admission, which source qualification still checks.
Effort-aware package composition can use this source fact for native discovery;
it does not inject missing prompt options or interpret a template at runtime.
Supported operations include checked signed integer addition/remainder, dynamic
item lookup, namespace fields carried through branches and loops, defaults,
Unicode string operations, ordered key/items iteration and reverse slices.
Items views are supported as immediate loop iterables, rather than general Python
view values. Owning list concatenation, list conversion and join support text
accumulation without mutating inputs. Scoped generation blocks produce text,
preserving namespace effects while keeping ordinary assignments local.
Proved request-only module captures retain their buffered native computations in
selectors and recipes. Closed conditional namespace collectors can reuse a root
name while retaining distinct slots and ordinary copied-out values.
No-argument min reduces array-backed signed64 integer/boolean sequences, including
tuple-backed inputs, preserving the first original scalar on ties and returning
Undefined for empty or Undefined input; other ordering domains remain unsupported.
Block-set captures buffer ordinary text with local assignments and visible
namespace effects. Conditional expressions may omit `else`, producing Undefined
on the untaken path. Filtered loops evaluate predicates and bodies lazily and
preserve loop-else behavior; reads of the current filtered loop's metadata remain
unsupported. Nested ordinary loops retain their own metadata.
Replace filters and string methods share checked nonoverlapping replacement,
including count limits and empty-needle insertion at Unicode codepoint boundaries.
Filters use the existing scalar string conversion; methods require string values.
The reject filter supports positional `equalto` through immediate join or explicit
list consumers, preserving order and existing scalar equality. Standalone, stored,
truth-tested and directly serialized reject iterators remain unsupported.
Lower and upper filters share full Unicode16 string casing, including expansions
and original-context Final_Sigma, using native15.1 mappings plus shared version
delta and property data. Their scalar conversion follows the existing string
helper; container Python repr is outside that helper's domain. The developer
generator consumes explicitly supplied hash-pinned UCD inputs; ordinary exports
neither download nor regenerate Unicode data. The independent oracle records its
Unicode data version alongside Python and package versions.
Selected ordered consumers reuse this casing: stable
`sort(attribute='type')` with default ordering, no-argument `dictsort` as an
immediate loop iterable, and literal `map('upper')|list`. Dictsort preserves
whole-row tuple provenance while unpacked key/value bindings retain their own
value semantics. Sorting supports string keys and the existing bounded numeric
domain: signed64 integral comparisons, finite floats, and mixed comparisons
within the exact integer range. Compound ordering and larger mixed numeric
values remain explicit capability limits. Missing keys tie with missing keys,
and null keys tie with null keys, following Jinja's attribute-key list equality;
mixed unordered keys still fail. Empty and singleton keys do not trigger
comparisons; original values and stable ties are preserved. Other sort
options and stored dictsort/map iterators remain unsupported.
Statically named nonrecursive macros become Loom functions with explicit lexical
captures and namespace field results. Namespace identities are resolved by the
compiler; they are not runtime JSON objects. Closed macro-local constructors may
shadow a module namespace while preserving default-expression lookup and called
macros' module effects. Ambiguous conditional identities and escaping aliases
remain unsupported. Container equality, unsafe mixed
integer/float comparisons and compound mapping keys have explicit capability
boundaries. Tuple data cannot cross macro or namespace-storage boundaries or
participate in addition; supported constant tuple arguments remain available.
JSON formatting supports default and compact separators, indent2/4, and literal
`ensure_ascii=False` with either formatting choice. The latter uses the existing
Unicode-preserving serializer. Dynamic options, `ensure_ascii=True` and combined
indent/separators remain unsupported. One source-option parser is shared by
rendering and JSON codec recognition. Exact floating-point JSON spelling remains
separate from the lexical-preserving serializer.

Format analysis can preserve a source-proven leading system/developer prefix
count when appending the analysis mode's target role cannot change that count.
The proof preserves guarded indexing and original runtime assignments; unproved
mutable count aliases still diagnose. This is shared source analysis, not an
Ornith/Qwen template lookup or complete-model qualification.

After request-choice splitting, a path with no assistant-body bytes remains
non-admitted by the guarded selector rather than becoming an empty response
format. Empty generation prefixes remain valid; emitting partial frames retain
strict native terminal checks. Source split/index transforms are preserved in
both resolved values and macro-expansion provenance, including typed list
intermediates, so completion replay follows the original template. The focused
[format-analysis](../text/analysis/testing/format_analysis_test.cc),
[token-policy](../loom_port/testing/token_policy_test.cc) and
[completion](../text/serve/testing/output_emitter_test.cc) tests exercise these seams.

Qwen35MoE numerical admission uses the reached operation capabilities rather
than exact checkpoint layer/hidden/FFN tuples. The shared reader/configuration
check retains256experts/top8, uniform layer geometry, actual ordinal bounds,
encoded extents and format-specific down-projection restrictions. Hidden widths
2048..3072 must be multiples of256; the complete shared/routed FFN permits
512/768/1024/1536, with further down-format/output-width limits. Q8 down weights
permit some intermediate hidden widths excluded by Q4/Q5/Q6 down kernels.
Synthetic full-root SOURCE/BC materialization and bounded independent routed,
shared and combine checks establish capability coverage, not additional qualified
real models or broader text/Serve support.

The separate [retained-weight BF16 expert composition](../programs/ffn/bf16_routed.loom)
supports K2560/F640, 512 experts and stable top-ten routing, with independently
selected Q8_0/Q4_K/Q5_K gate/up and Q5_1/Q8 down storage. It reuses the existing GGML
physical decoders; BF16 activations do not pass through the split-Q8 path. The
operation owns exact compressed extents, guarded counts, scratch, routed/shared
Q8 dispatches and the final sigmoid-weighted mixture. Gate/up and down publish
BF16; routing and ordered mixture reductions retain F32. These are reusable
compute components, not a claim that the full Flash-Next architecture is enabled.

[Component fixtures](../kernels/experts/testing/bf16_fixtures.py),
[complete-profile fixtures](../kernels/experts/testing/bf16_ffn_fixtures.py) and
[typed admission checks](../programs/ffn/testing/routed/bf16_materialization_test.cc)
cover SOURCE/BC, actual expert IDs0/511, mixed gate/up strides, the tenth selected
slot, the F640 tail, shared sigmoid dependence and inactive/invalid-count guards.
The component generator also accepts an external real_rows.json input containing
selected retained weight rows; immutable-input provenance and bounded hardware
results remain in the external qualification record. Existing arithmetic policies
apply to F32 observations; finite Q5_1 and complete BF16 anchors retain bitwise
checks. No full-model accuracy or throughput claim follows from these checks.

Ornith1.5-122B Q4_K_M ordinary text uses the same Qwen35MoE assembly from
its two explicit GGUF members:48 ordinary layers (36GDN/12attention), hidden3072,
FFN1024,32 query heads and64 GDN value heads. Generated configuration sizes the
existing FFN/combine views and scratch; no model-specific pipeline or text
renderer is introduced. Existing3072 expert codecs and split-file ownership are
reused, with20 prediction-layer tensors excluded from879 ordinary bindings.
Focused scalar-oracle head/state checks cover the final attention/value heads,
second convolution slab, continuation and inactive-row guards. Exact shared
weights from both members use the maintained independent numerical oracle.
Original-template prompt/full-ID checks and actual SOURCE/control-BC Serve
qualification are bounded to ordinary text, prefill17/context128, dependent turn
and fresh replay. This does not qualify media, MTP/drafter execution, long context,
throughput or general model accuracy.

Ornith 1.0 and 1.5 9B Q4_K_M ordinary CHAT packages reuse the existing qwen35
configuration/model sequence and generated text controls from their original
GGUF templates. Qualified serving bounds are SOURCE/bytecode, prefill8/17 and
context128, with dependent decode, a second full-history turn, reset and shutdown.
Original-template prompt/full-token-ID, channel, tool and completion-replay checks
are separate from the model execution proof. Optional USER availability is reported per generated package. Exact float spelling, media, positive retained
checkpoints and full-model numerical fidelity remain outside this envelope.

The [native proof consumer](../jinja/testing/consumer.BUILD.bazel)
executes generated SOURCE and bytecode against the independent
[Jinja reference](../text/testing/reference.py) and
[cases](../jinja/testing/cases.json). Complete-template coverage includes
Llama, plain ChatML, Qwen2.5, Qwen3, Qwen3.5, Gemma, Spark and LFM3, together with focused
[arithmetic/item](../jinja/testing/c1_cases.json) and
[namespace/string](../jinja/testing/c2_cases.json) witnesses, plus
[macro/traversal](../jinja/testing/c3_cases.json) and
[full-template mutation](../jinja/testing/c3_profile_mutations.json)
cases. Deferred float comparisons preserve numeric value, signed zero and exact
surrounding bytes; the independent reference also checks native token IDs against
HF tokenization of the actual output. Original Jinja bytes and IDs remain distinct.
Compiler tests include branches beyond existing Serve admission. A date call accepts
one source STRING-literal format and an exactly matching protected caller-supplied
`{format,result}` pair; the result must be a STRING and is returned unchanged.
Checks run only at a reached call. This does not interpret date directives or add a
clock or trusted date provider to exported packages.

Historical content projection and continued USER rendering preserve forward
`replace` and zero-argument `lower` expressions through the existing renderer.
Lowercase uses the existing Unicode helper and preserves original content
representation before stringification. Truth and type tests use the transformed
value rather than inheriting facts from the original content. Generated assistant
content still requires its own output contract; these forward transforms do not
qualify an inverse. Direct/macro historical predicates and continued USER output
are covered in [format analysis tests](../text/analysis/testing/format_analysis_test.cc).
Source-owned separate reasoning messages can use a shared literal header and
explicit reasoning, answer and tool recipient entries. Atomic streaming waits
preserve partial headers; ordinary content keeps marker-looking payload bytes.
The source proof admits one optional reasoning message, preserving the paired-tag
path independently. Complementary guards can select a reasoning closer whose literal prefix
already appears in the generation prompt. Tagged calls can check repeated
captures of the same function name and source-owned intermediate/final endings. Ordinal formatting owns the
separator before each later call, while completion adds the last ending once.
A bounded history-carried namespace flag can select the first and subsequent
tool-call frames. The [completion tests](../text/serve/testing/completion_test.cc)
compare that behavior with Jinja2. Only a suffix equal to the package's
resolved terminal may be omitted at EOF.
Requested names whose emitted recipient entry collides with reasoning or answer
are rejected for this prospective inverse; original history rendering is unchanged.
The [native output tests](../text/serve/testing/output_emitter_test.cc) cover
source/bytecode channels, chunk boundaries, name echoes, endings and checkpoints.
When token policy already disables reusable completion, composition skips the
unused prior-history reflow snapshot. This preserves original prompt history plus
the source-built current turn; it does not reconstruct rewritten prior history.
Reuse-enabled exports keep the existing strict history-rewrite checks.

Focused [list/string/consumer cases](../jinja/testing/c4_cases.json) cover
ownership, macro-local state, generation scope, replacement and reject consumers.
LFM3's richer tool inputs are
compiler-language witnesses; they do not enable richer serving request behavior.

The compiler entry point is independent of serving request admission. Package
integration preserves selected output/token policies and RAW/USER convenience
framing; supported compiler expressions do not expand tool or media serving admission.

The shared [request adaptation](../text/generated_input/request.loom),
[environment projection](../text/generated_input/environment.loom) and
[host hooks](../text/generated_input/host.loom) compose with emitted controls.
Fresh USER invokes the same evaluator; continued USER consumes source-qualified
construction. [Component tests](../text/testing/generated_adapter_test.cc)
exercise source preparation, while the public native checker and model lifecycle
checks exercise serving and continuation with the pinned callback contract.
The package builder compiles the actual selected GGUF source through this one path
for Llama headers, plain ChatML, Qwen2.5 Hermes, Qwen3 Hermes with thinking, both
Qwen3.5 revisions, Gemma turns, LFM compact ChatML and Spark GLM. The old protocol
implementations, fingerprint table and adapter merge are removed. Generated text
does not enter numerical weight preparation. Export targets the existing pinned
runtime; it does not require new callbacks or a companion HRX change. Callback
representability is narrower than compiler-language support: unavailable native
context produces a source diagnostic rather than an inferred model profile.
Completion retains the executed history prefix and serializes the new turn;
the next full Jinja prompt and existing native prefix checks decide reuse.
Actual generated-package and live Serve qualification remain acceptance gates.

[Serve preparation](../text/serve/template_analysis.h) consumes pure format
analysis and constructs owned compiled selectors,
source-derived reasoning metadata and the real continued-USER product. Templates
without an external effort option need no native discovery execution. Effort
metadata uses the existing ordered input construction only until its first active
source-valid context, then checks the finite source domain; an invalid first active
context fails rather than searching for a replacement. USER unavailability remains
a precise optional diagnostic and does not disable structured chat.
The [test-only qualifier](../text/serve/testing/template_qualification.h) retains
independent full-assistant recipes, projection/selector counterexamples, startup
and tool-capture checks, and route/shape coverage. Ordinary export does not invoke
that suite or require synthetic coverage. Context construction, normalization and
pattern lowering are shared implementations rather than copied test algorithms.
The [staged facade](../text/serve/text_control.h) preserves the package sequence:
compile consumed bindings, prepare token globals in Loom Port, analyze/discover,
finalize token suffix policy in Loom Port, then emit/combine Serve controls with
the same live original-source owner. [Native LINK](../loom/native_linking.h)
and concrete-root checking are shared separately; numerical normalization stays
between those operations in Loom Port.

Arbitrary Jinja compilation, tokenizer reconstruction from GGUF alone, media,
sampling and general reasoning/tool support are not implied. A reusable operation
still needs its own actual geometry, precision and device qualification. Keep
candidate-model inventories and speculative implementation plans outside this
index; promote entries only with owned source, a real caller and relevant proof.

## Keeping the index current

1. **Before scoping:** map the candidate's requirements to these entries. Read
   only the relevant source/contracts/tests and changed pieces; do not repeat a
   whole-repository inventory merely because a new checkpoint is selected.
2. **With a coverage change:** update the affected entry in the same change as
   a new/removed provider, encoding, public template, dimension/active-row/alias
   contract, numerical policy, text revision, token/stop behavior or resource
   registration. Adjust proof links and known gaps. New values inside an already
   documented supported contract need no artificial catalog churn.
3. **During review:** compare the implementation delta with this index. Check
   format/geometry, read/write/state semantics, target/packing policy and actual
   tests. A newly admitted bound without numerical evidence must say so; never
   replace a limit with an unqualified “generic” claim.
4. **At integration:** land the index update with the corresponding source and
   validation. Keep machine-specific logs/hashes, Beads status and investigation
   notes with the validation evidence. The committed document describes its own
   source tree, so it does not need an ever-changing checked-commit field.

Do not maintain duplicate capability tables in onboarding plans or Beads. Link
the stable component sections here, recording only candidate-specific gaps,
decisions and additional required evidence there. Source/BUILD/test renames must
update these links along with their ordinary callers.

Physical GGUF catalog inspection remains strict by default: each independently
read file must declare its architecture. An explicit validated primary catalog
may supply context for a secondary split member that omits that metadata. Split
ordinals, counts, combined tensor counts and names are checked; secondary
metadata, file offsets and extents remain its own. The test-only tensor-facts CLI
can emit these per-file facts with primary provenance, without concatenating
weights or claiming whole-model split loading.

Canonical Q6 short prefixes reuse the existing four-row schedule for 4–16 launched
rows within retained storage up to 2048 rows. Exact physical-capacity and encoded
weight checks precede selection; origins, fixed counts, larger launches and output
widths above 32768 retain scalar routing. The quad receives the logical launch
extent, leaving unlaunched packed/output tails untouched. Q4 full-span and Q5
prefix selection are unchanged. SOURCE/bytecode materialization and dense-small-row
fixtures cover prefix admission, signed/high-bit weights and retained tails.

## Q8-preserving bulk projection routing

The shared [bulk boundary](../programs/projection/bulk.loom) selects the gfx11
M4xN8 packed-dot tile for ordinary Q4_K/Q6_K prefix projections with17..512 rows.
It retains the existing Q8 packing, canonical versus compatible arithmetic,
MMQ Q4 half-folded metadata and1/3-row MMVQ reduction. It uses the existing
unsigned-QK/Q6 decode-and-accumulate motifs, reusing decoded weights across rows.
This route uses packed dot instructions, not scaled-F16/WMMA arithmetic.

`bulk_packed` requires a whole-capacity launch, row origin0, dynamic count at
byte offset0, K multiple256 (Q4<=32768, Q6<=27648) and N1..32768. Other formats,
small rows and nonordinary count/layout contracts use the retained row provider.
Output allocation stays compact; compatible inactive bytes remain untouched,
while canonical callers retain their all-launched-row contract. Existing
`project_packed` and `project_prepared` remain available as exact retained routes.

`policy_rows`, shared QKV preparation, Gemma3 prepared gate/up and canonical
SwiGLU consumers select this common boundary. Llama bulk FFN enters the existing
independent-projection composition; its decode/small-row sequence is retained.
Qwen's existing scaled-F16 matrix selection remains a separate numerical policy.
[Bitwise retained-provider differentials](../programs/projection/testing/matrix/q8_bulk_fixtures.py)
cover count boundaries, negative/overflow counts, poisoned compatible inactive
inputs, compact guards, column/row tails and nonordinary-ABI fallback. Existing
independent policy-QKV and FFN anchors remain unchanged. Actual model performance
and wider-family qualification are recorded separately; source reach alone is
not a throughput claim.

### Finite block32 dense-down component

`llm.projection.block32_matrix` in
[`programs/projection/block32.loom`](../programs/projection/block32.loom) is a finite
Q5_0/Q8_0 component for K2112/N2816 and C64..512/multiple64. Its checked encoded
extents are4,088,832/6,319,104bytes. One requested extent selects both preparation
and matrix grids when it equals C; all other requests suppress both grids and
preserve output. The owning `llm.projection.block32` operation selects this component
for capacity C64..512/multiple64 only when the signed actual count is64..C. Its
complementary raw grid preserves the original F32 dense-down reduction for decode,
short tails, malformed counts and unsupported capacities. The selector reads the
first word of the existing three-word count packet; a device grid producer and its
scratch/barriers are part of complete-operation cost. Gemma4 routed dense companion
down reaches this operation through shared `dense` arithmetic policy2 and actual
K/N/tag facts; the old FFN names delegate for existing consumers. Other shapes
retain ordinary fallback. Its unchanged raw providers live in
[`kernels/projection/block32_raw.loom`](../kernels/projection/block32_raw.loom),
with block32 decoding shared with expert callers; ordinary projection does not
import routed expert execution. Grouped expert K704 remains separate. Production
adoption and model performance still require workload-specific qualification.

It shares the complete K64 traversal, LDS staging and stores with legacy scaled-F16
providers through an internal physical-row-stride interface. Legacy Q4_K, Q6_K,
Q8_0, F16, BF16 and F32 consumers retain their public K256 admissions and carried-C
motif. The new block32 component uses scaled half activations, half-rounded weights,
and the nonnegative-parts motif policy with four zero-C products per K16 and
ordered F32 sign recombination. Q5_0 reuses signed codes from
`ggml.block32.word`; Q5_K is a different format. The numerical policy and encoded
strides are explicit, so applicability does not imply qualification of another
format, shape or consumer.

[Block32 fixtures](../programs/projection/testing/matrix/block32_down_fixtures.py)
provide independent prepared/complete anchors, original cancellation witnesses,
count and zero-launch boundaries, full K2112/N2816 addressing and owner guards.
Moderate inputs separately check actual-count dispatch against independent logical
gold, while a GPU comparison supplement verifies fallback bit patterns against the
original kernel ABI. Matched raw/routed benchmarks include all dispatch control,
preparation and transient storage; same-code aliases support A/A calibration.
Their execution and adoption verdicts remain workload-specific; available source
and declared tests alone do not establish numerical or performance qualification.

Generated ordinary H128 rotary frequency data uses the actual F32 configuration
step and the original widened exponential recipe. Static tables feed shared
Q/K coefficient helpers; different steps and unsupported policies retain direct
computation. SOURCE/bytecode tests compare every generated frequency bit, late
phase outputs and mismatched-step fallback against the original device motif.
Position-dependent coefficient staging is not part of this checkpoint.

## Regular tiled matmul motif

The gfx11 regular scaled-half providers invoke
`llm.platform.projection.scaled_f16.product_store` with one argument convention.
It delegates cooperative staging and the K64 loop to the neutral
`llm.platform.matrix.f16.panel_contract` in `matrix/panel_f16.loom`, returning a
repeated F32 fragment bank before publication. The projection
`scaled_f16.panel_contract` binds direct input rows; `scaled_f16.contract`
remains the single-product compatibility view.
The old `body`, `strided_body` and `tiled_body` symbols are compatibility adapters,
not independent numerical schedules. Regular and paired products share the
complete panel schedule and publication owner. Group64 expert products use that
same contraction with caller-resolved input row/validity and expert weight offsets.
The five existing MXFP4, Q4_K, Q5_0 and Q8_0 profiles retain their routing,
preparation, inverse restoration, biases and OAI/GeGLU epilogues. Their default
64x64 schedule is unchanged. The distinct two-wave M16 compressed-expert schedule
continues to use its own panel traversal and shared fragment primitive.

Output tiles 64x64, 128x128 and 256x128 bind the same contraction. Tile dimensions
and fragment read-ahead/unroll are specialization operands; they do not identify
models or weight encodings. The initial wave grid remains 4x2 wave32, with a K64
panel and 72-half LDS pitch. Other tile combinations are not admitted by the
current tile contract. Staging uses respectively 18,432, 36,864 and 55,296 bytes;
accumulator banks hold respectively 16, 64 and 128 F32 values per lane before
other temporaries. Larger tiles are not presumed faster.

The tag/tile-parameterized `llm.platform.regular_matmul` binding covers these
stored encodings at legal physical block alignment and tile extents:

| Stored encodings | Tiled operand representation |
| --- | --- |
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | Existing block32 values, staged as F16 |
| Q3_K, Q4_K, Q5_K, Q6_K | Existing K-block values, staged as F16 |
| IQ2_S, IQ3_S, IQ4_NL, IQ4_XS, Q1_0 | Existing codebook/sign/scale values, staged as F16 |
| F16, BF16, F32 | Identity or explicit conversion to F16 |

Storage decoding and tile choice are independent: one codec binding supplies all
three tile schedules, with explicit physical row stride. This is an F16-operand,
F32-accumulator method, not native BF16/F32 arithmetic. Existing rounding and
block32 accumulation contracts remain distinct. Existing model arithmetic and
route eligibility are unchanged; component availability does not automatically
select this method or larger tiles for a model. In particular, packed-row
projections remain available and are not silently replaced by staged-half math.

The matrix `codec_tiles` suite covers every encoding/tile combination in SOURCE
and bytecode, with independent wire/logical references, exact decoder staging,
output/input guards and inactive rows. Product comparisons use the maintained
WMMA numerical policy. Existing long-reduction, exceptional-value and finite
block32 suites remain separate controls.


## Configurable paired matmul and SwiGLU

`llm.platform.paired_matmul` supplies independent gate/up encoding tags and
physical row strides to the same full-K panel owner used by regular products.
The internal product count specializes to one or two; it is not a runtime
collection of matmuls. The paired fragment step uses the existing shared-LHS
`mma_f16_pair_16x32x64` primitive, rather than invoking two complete ordinary
matmuls. The legacy Q4 and three ordered Q4/Q6 pair bindings remain thin admission
and ABI adapters over that owner.

The common publication restores each accumulator's inverse scale, then applies
`siluf<afn>(gate) * up`, and masks inactive values after math. It reuses the retired
activation stage for inverse scales after the panel retirement barrier. Regular
count validation and paired preparation/count semantics remain distinct; shared
implementation does not change either contract. Canonical packed dots,
nonnegative-parts accumulation, other activation formulas and routed experts are
not silently converted into this ordinary staged-half paired method.

Paired output tiles are compile-time dimensions, independent of the same17weight
encodings listed above. The component admits64x64,64x128,128x64 and128x128,
using27,648,46,080,36,864 and55,296bytes of LDS, respectively. The paired footprint
is144*(M+2*N), not the ordinary144*(M+N). A256x128 pair would require73,728bytes
and is not admitted on this64KiB schedule. Larger legal tiles can use more
registers and run slower on small problems; component availability is not a
tuning recommendation. Existing production selection remains64x64 and the old
format/arithmetic eligibility remains operation-owned.

The `paired_codec_tiles` SOURCE/bytecode suite exercises each encoding in both
RHS roles against a fixed anchor, distinct gate/up channel data, all four tiles,
two row workgroups, inactive/edge/full counts, complete results, exact inactive
zeros/guards and immutable operands. It reuses the regular fixture's independent
wire/logical encoders. Existing exceptional-value, real-shape, paired arithmetic,
regular17codec and nonnegative block32 checks remain regression controls.

## Selected GPT-OSS experts

The GPT-OSS FFN calls `grouped_half.mxfp4_experts_selected` with IDs before F32
input, preserving normalization, biased top4 selection, clipped biased OAI,
weighted combination and residual addition. The unchanged64 cutoff retains raw
F32 expert math below64 and grouped scaled-F16 math at64..capacity. Static smaller
capacities remove grouped execution and scratch; complementary small grids do
no work while grouped is active. Gemma4's existing policy is unchanged.

[Routed FFN fixtures](../programs/ffn/testing/routed/BUILD.bazel) exercise
expert preparation, grouped execution and residual publication. The generated
GPT-OSS model uses the same routed program interfaces. Numerical policy and selected-route
availability are distinct from per-workload performance and checkpoint fidelity.

## Common regular projection prefill

Ordinary `matrix` and arithmetic1 `dense` select the common gfx11 scaled-F16
regular provider at logical capacity C17..512 within its width limits.
Regular tiles handle a final partial K panel and mask the N tail. K still has
to satisfy the storage codec's block alignment. The Q4_K M256 route also
admits the supported 64-column output tail. Larger-tile routes keep their
own row, alignment and count requirements. `matrix_qkv` makes this decision per
operand: it shares one scaled-F16 packet among eligible products and one canonical
Q8 packet among quantized fallbacks. Raw fallbacks need no Q8 packet. Existing
small-row, arithmetic0/2, block32 and gated-base arithmetic remain distinct.
F16 small-row storage is admitted through the existing raw product.

`storage_geometry.loom` owns pure codec wire metadata; `storage_f16.loom::row_bytes`
checks physical byte strides,
including raw/classic K64/128/192 and Q1 K128; K256 codecs remain K256-aligned.
Regular/paired component kernels and publication carry logical C separately from
physical P. Typed regular/paired kernel entries reject negative counts or counts greater
than C before publication, leaving output untouched. Valid inactive physical
rows retain plain-product zero semantics; physical fallback entries keep their
existing invalid-count publication policy. Entrypoints select an internal static
`reject_invalid` publication contract after provider specialization; this is not
a model tuning option. Control and weights remain immutable.

Configured-product materialization performs strict template selection before
runtime kernel arguments are specialized. `projection/regular.loom` therefore
provides finite codec-literal bindings over the same `product_store`, with one
common `regular_projection` selector. These bindings contain launch glue, not
codec decoders or matrix schedules. Public projection binds64x64 and retains the previously adopted Q6
R128/K8192/N3072 128x128 schedule, both with depth1/factor4 ordinary accumulation; the tile-generic direct `regular_matmul`
and `paired_matmul` interfaces remain available for component qualification.
P2 must deliberately adapt its paired publication with C/P and preserve gated
arithmetic permissions; it must not generate a Cartesian leaf-wrapper catalog.
P4 must qualify any public tile-selection bridge through actual configured-product
materialization rather than extrapolate direct generic tile tests.

[Projection fixtures](../programs/projection/testing/BUILD.bazel) exercise
ordinary matrix and mixed-codec QKV with independently encoded synthetic inputs.

### Compact-head attention

On the gfx11 compact provider, adjacent phase-zero attention with H up to 64
and divisible GQA uses compact query and cache strides. Singleton decode uses
the masked native route and multirow prefill uses masked Flash2 tiles.
RoPE and cache publication retain the physical head width. Legacy phase-one
packets, wider heads and calls outside provider admission keep their existing
native or specialized paths. The
[compact fixtures](../kernels/attention/testing/flash_h64_h128/BUILD.bazel)
cover partial heads and paged cache access.

### Common nongated H64/H128 attention descriptor

`kernels/attention/descriptor.loom` exports a small phase0 contract independently
of prefill/decode algorithm selection. `descriptor_position` reads exactly two
signed i32 words (count, absolute base) at the supplied byte origin. It accepts
rows 1 through prefill, rejects nonpositive/oversized counts and negative bases,
and admits only rows whose absolute position is inside the logical context.
Callers must guard every query/cache/map read with validity and publish zero for
inactive output rows. Trailing packet words and legacy Llama phase1 remain owned
by their existing adapters. Pass the original phase0 packet: a separate count-only
`{n,0,0}` snapshot contains no absolute position and cannot substitute for it.

`descriptor_geometry` covers dense F32 query/output rows, H64/H128, positive
QH/KH up to 128 with divisible GQA, rows 1..512, logical context 1..262144 and
physical pool 0 or a 64-row multiple up to 4194304. Cache rows contain F16 K/V with
an even byte stride at least KH*H*2 and at most 2^31. Independent qo/oo/ko/vo/mo
origins (4-byte control/map/Q/O and 2-byte K/V alignment), admitted buffer
extents/nonaliasing, map64 contents and unchanged F32
score scale remain caller facts. `descriptor_cache_plane_bytes` returns
physical_rows*stride without forcing adjacent planes or a layer layout.

This first common domain explicitly requires window=0, has_gate=false and has_sink=false;
unsupported feature policies are rejected. `descriptor_no_gate` is an exact F32
identity with no gate handle/read/arithmetic. These structural facts grant no
WMMA route, short-prefix precision equivalence, split-state layout or launch
suppression. A3 owns its private partial state and grid-only dynamic partition
count. The nongated adapters above consume this contract; their model-state
and numerical evidence remain separate from descriptor-only qualification.

The maintained SOURCE/BC `//lib/kernels/attention/testing:descriptor_text_test`
and `descriptor_bc_test` targets check exact two-word extents, invalid/clipped
packets, geometry/stride rejection, plane sizes and bitwise no-gate identity.
Their actual nongated scalar-core consumers use H64/Q14/K2 and H128/Q24/K8,
dense/paged caches, independent origins, padded strides, invalid output zeroing
and an independent two-key oracle. These checks establish the common contract;
they do not establish any new production model route or performance gain.

### Grouped scaled-F16 expert tiles

The gfx11 grouped SwiGLU provider bounds its grid to occupied expert tiles and skips MMA in fully padded waves for the 256-expert, top-8, 2048→512→2048 Q4_K gate/up and Q4_K or Q6_K down workload. This provider selects grouped evaluation from 128 active tokens. Other grouped providers retain the 256-active-token threshold.

### Indexed row-group-8 expert schedule

The [gfx11 provider](../platforms/amdgpu/gfx11/experts/indexed_r8.loom) shares the indexed split-Q8 activation preparation and Q4_K/Q6_K kernels. Its eight-row tiles serve exactly 64 active tokens at capacities 64–255 for 256 experts, top-8, 2048→512→2048, and Q4_K gate/up with Q6_K down. The existing indexed and grouped schedules cover the other active counts. The indexed provider skips padded expert assignments because the combine reads products only for live rows.

### Wide grouped singleton evaluation

Gemma4 padded H256/H512 evaluation and the shared Gemma3/Spark scaled H256
operation select the grouped F32 partial-state producer for a valid signed
singleton count/base. The adapter retains explicit cache stride/origins,
64-position paging, local windows and caller-specific native fallback. It
zeroes inactive output rows at the complete operation boundary and applies
Spark's head-logit sigmoid once. Query/KV preparation and publication stay in
their existing callers.

`//lib/kernels/attention/testing/wide_decode:shared_*_{text,bc}_test` supplies
independent numerical, full-output, guard and readonly checks at all nine
Gemma4 head geometries. Actual Gemma3/Spark attention-command fixtures check
local/global projection and dependent cache steps; Gemma4 generated-profile
checks reparse both SOURCE and bytecode, including shared-cache readers.
The direct fixed-split operation keeps its existing call contract. This
correctness qualification does not supply a new wrapper or model speed claim.

### Dense residual and RMSNorm

The gfx1151 dense layer paths reuse the vector post-add normalization producer
for aligned singleton decode and eligible scaled-F16 prefill packets. The
prefill route admits capacities of at least 256 and width at most 4096. The
compatible singleton projection route consumes a fused split-Q8 packet for
widths at most 4096, using the incumbent lane-strided RMSNorm reduction.
