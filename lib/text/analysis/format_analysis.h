// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_TEXT_ANALYSIS_FORMAT_ANALYSIS_H_
#define LOOM_PORT_LIB_TEXT_ANALYSIS_FORMAT_ANALYSIS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "lib/jinja/ast.h"
#include "lib/jinja/compiler.h"
#include "lib/jinja/diagnostic.h"

namespace hrx::jinja {
class SourceTemplate;
}

namespace hrx::text::analysis {

struct SourceRange {
  size_t begin = 0;
  size_t end = 0;
};

// Semantic entry values. The output emitter alone translates these to its
// private scanner state; these are not bit patterns from an existing profile.
enum class TextStartupMode {
  Content = 0,
  ReasoningOpen = 1,
  ReasoningMayOpen = 2
};
enum class TextToolKind {
  None,
  JsonEnvelope,
  TaggedNamed,
  TaggedKeyValue,
  JsonLikeMapping,
  CallNotation,
  FencedJson,
  NamedArguments
};
enum class TextJsonArgumentWire { RawJson, Json };
enum class TextCapture {
  Literal,
  Content,
  Reasoning,
  FunctionName,
  Arguments,
  ArgumentKey,
  ArgumentValue,
  RepeatCalls,
  RepeatArguments,
  Choice,
  RepeatFirst,
  RepeatIndex,
  CallsValue,
  CallRecord,
  FunctionRecord,
  Expression,
  RepeatLast,
  ArgumentLast,
};
enum class TextValueWire {
  JsonLike,
  RawScalar,
  Json,
  StringElseJson,
  JsonContainersElseScalar,
  JsonContainersAndLiteralsElseScalar,
  QuotedStringJsonContainersElseScalar,
  ConditionalCdataStringElseScalar,
};
struct TextValueCodec {
  TextValueWire wire = TextValueWire::RawScalar;
  // Observed default-whitespace trimming of the raw scalar branch.
  bool trim = false;
  // Only JsonLike uses these literal source string boundaries.
  std::string string_open, string_close;
  // The source may render a null subject with Jinja's ordinary stringification.
  bool python_none = false;
};

// A bounded source pattern consumed by output emission. Repeats own the one
// repeated body, never an expanded probe count. This is private compiler data.
struct TextFormatPart {
  TextCapture capture = TextCapture::Literal;
  std::string literal;
  std::vector<TextFormatPart> body;
  // Choice retains a bounded future-value predicate over semantic capture
  // names, plus both actual source bodies. It is not an unknown codec bit.
  jinja::Expr predicate;
  // A source-error arm is not a successful empty output. Native recipe
  // validation emits this existing raise_exception expression for that arm.
  jinja::Expr body_error;
  jinja::Expr otherwise_error;
  // A proved NULL-iteration failure retains its source For header. Its body
  // cannot execute; the existing compiler owns the actual iteration error.
  jinja::Template body_error_statements;
  jinja::Template otherwise_error_statements;
  bool HasBodyError() const {
    return body_error.kind != jinja::Expr::Kind::None ||
           !body_error_statements.body.empty();
  }
  bool HasOtherwiseError() const {
    return otherwise_error.kind != jinja::Expr::Kind::None ||
           !otherwise_error_statements.body.empty();
  }
  // Exact supported capture transform, including filter arguments/keywords,
  // over predicate_bindings. Native probe validation lowers this with the
  // existing compiler rather than reimplementing JSON/string semantics.
  // For RepeatArguments, this instead retains the resolved source iterator.
  jinja::Expr value_expression;
  // Owned proof of a retained recursive ArgumentValue invocation.
  std::optional<TextValueCodec> value_codec;
  // An explicit source STRING guard folded after argument type narrowing.
  // Its provenance distinguishes a STRING branch from an untyped else arm.
  bool explicit_argument_string = false;
  // This repeat traverses the original completed call list in full.
  bool direct_call_repetition = false;
  std::vector<TextFormatPart> otherwise;
  SourceRange source;
};

// Fully analyzed tagged wire structure. The source patterns remain separate
// for render recipes; output emission consumes these owned boundaries/codecs.
struct TextTaggedFormat {
  std::string before_name, after_name, after_arguments;
  std::string before_key, after_key, after_value;
  // Exact literal separators before echoes of the same direct function name.
  std::vector<std::string> name_echoes;
  // Source-owned message framing, present only on the closed message grammar.
  std::string restore_header, intermediate_suffix, final_suffix;
  // Package token binding proves the entire final suffix is the runtime EOS.
  bool final_is_terminal = false;
  TextValueCodec value_codec;
};

struct TextToolFormat {
  TextToolKind kind = TextToolKind::None;
  std::string open;
  std::string close;
  std::string name_field;
  std::string arguments_field;
  // Optional raw name between open and this boundary, repeated as JSON name.
  std::string name_boundary;
  std::string repeat_separator;
  // CallNotation proves name(key=value) syntax and the quoted-string codec;
  // these source join separators remain distinct even when their bytes agree.
  std::string argument_separator;
  // FencedJson has one repeated record, with an optional first prefix and
  // a literal trailer after completed records.
  std::string record_open;
  std::string record_trailer;
  std::vector<TextFormatPart> call_body;
  // Populated for tagged and JSON-like mappings after routes and predicate
  // bindings are final. JSON envelopes do not use this description.
  TextTaggedFormat tagged;
  // Present exactly for JsonEnvelope after successful format analysis. This is
  // the parser backend's argument wire, derived from the whole source capture.
  std::optional<TextJsonArgumentWire> json_argument_wire;
};

struct TextMessageFormat {
  std::string header, content, reasoning, close, terminal;
};

struct TextFormatAlternative {
  // Present only for source-proved separate content/reasoning/tool messages.
  std::optional<TextMessageFormat> messages;
  // Exact terminal mode emitted for this alternative by the format selector.
  TextStartupMode startup_mode = TextStartupMode::Content;
  std::string assistant_header;
  std::string generation_prefix;
  // Unconditional last-loop bytes rendered after the live generation prefix.
  // Completion moves them back to the preceding message.
  std::string generation_frame_tail;
  std::string frame_suffix;
  // Literal suffixes of successful canonical exits, including future choices.
  // Unlike frame_suffix, this is not only the common byte suffix.
  std::vector<std::string> frame_endings;
  std::string reasoning_open;
  std::string reasoning_close;
  // Conversation-history framing around the reasoning payload. These are
  // separate from tag-only stream markers; consumers may qualify bounded
  // optional framing, never replace a marker by an entire history suffix.
  std::string reasoning_after_open;
  std::string reasoning_before_close;
  std::string reasoning_after_close;
  // A source-owned optional reasoning message followed by an answer/tool
  // message. The common header is assistant_header; entry markers are its
  // residuals, independent of the selected generation prefix.
  bool reasoning_message = false;
  std::string content_entry;
  TextToolFormat tools;
  // Source history contains a bare JSON function record, which alone cannot
  // distinguish model-emitted calls from ordinary JSON content. The request
  // layer must reject that unqualified tool mode rather than enable/ignore it.
  bool ambiguous_bare_json_tools = false;
  // Source history directly formats one call rather than iterating calls.
  // This preserves its formatter without admitting ambiguous output parsing.
  bool historical_single_call = false;
  // Shared history framing removed by the singleton call formatter. It may
  // differ from the terminal of the supported ordinary content branch.
  std::string historical_frame_suffix;
  // Successful source validations discharged during completed-assistant
  // analysis. These simplify its retained error arms, not LIVE selector routes.
  std::vector<jinja::Expr> completion_guards;
  // Complete conceptual final-assistant emission, including its header and
  // conversation suffix, for compiled-render witness validation.
  std::vector<TextFormatPart> assistant_pattern;
  std::vector<SourceRange> evidence;
};

// History retention and generated stream syntax are separate: a source-proven
// retention sibling may qualify markers without adding a history capture.
bool HasHistoryReasoning(const TextFormatAlternative &format);

struct TextAdaptation {
  // Only a source operation requiring mapping arguments authorizes decoding
  // native wire STRINGs. Explicit source string branches remain observable.
  bool arguments_need_mapping = false;
  bool arguments_observe_string = false;
  // Retain native text projection only when no source branch observes the
  // content representation; otherwise source receives its original value.
  bool content_observes_representation = false;
  std::vector<SourceRange> evidence;
};

inline constexpr int64_t kTextAdaptationMappingArguments = 1;
inline constexpr int64_t kTextAdaptationArgumentStrings = 2;
inline constexpr int64_t kTextAdaptationOriginalContent = 4;

// The selector returns internal policy bits, not an accepted semantic route.
// STRING handling takes precedence over mapping. Failure preserves output.
bool DecodeTextAdaptation(int64_t mask, TextAdaptation *out);

// A source-proved first-emission region already owned by the live prompt.
// Keep typed identities for both guarded and flattened analysis paths.
struct TextPromptPrefix {
  SourceRange choice_source;
  SourceRange expression_source;
  std::string capture_binding;
  bool macro_call = false;
};

struct TextDecisionProgram {
  jinja::Template prelude;
  std::array<jinja::Expr, 3> predicates;
  std::array<int64_t, 8> selections;
};

struct TextFormatAnalysis {
  // Request admission must exclude these options: their default preserves the
  // complete value, while opting into clipping would make the wire lossy.
  std::set<std::string> lossless_output_omissions;

  std::vector<TextFormatAlternative> alternatives;
  // The source renders a prompt and its generation suffix, with no
  // assistant response or terminal bytes added to completed history.
  bool prompt_only = false;
  // Completion-only source provenance from this analyzer's existing resolved
  // assistant walk. Short-circuited/dead message-role paths contribute no
  // facts.
  std::set<size_t> completion_message_loops;
  std::vector<TextPromptPrefix> completion_prompt_prefixes;
  std::map<size_t, jinja::Expr> completion_last_conditions;
  // Actual Output nodes whose newly emitted pattern contains Reasoning.
  // Capture source ranges may instead point to an alias definition.
  std::set<size_t> completion_reasoning_outputs;
  std::map<size_t, std::string> completion_rewrite_diagnostics;
  std::set<std::string> completion_output_dependencies;
  // Request/history computation only, with terminal Output List [id,mode].
  // CompileTemplateSelector lowers this using the existing compiler. Future
  // assistant values must never appear in this slice.
  jinja::Template selector_template;
  // Prefix shared by native witness recipes and request selectors. It retains
  // original request/history definitions but emits no conversation text.
  size_t selector_prelude_size = 0;
  // If present, the shared prelude starts with exactly one Set(name,1).
  // Completed-history recipes replace that initializer by 0 before execution.
  std::string target_missing_binding;
  // Computes fixed adaptation bits using the immutable PRE-adaptation
  // environment. Its second terminal integer is zero. Keeping this separate
  // prevents source type tests from observing the projection they select.
  jinja::Template adaptation_selector_template;
  std::optional<TextDecisionProgram> compact_adaptation;

  // Generated predicate identifiers are collision-free with all source
  // bindings. Consumers resolve their actual semantic identity through this
  // map, never by recognizing an identifier prefix.
  std::map<std::string, TextCapture> predicate_bindings;
  // Guard snapshots retain their original source expressions for the probe
  // driver's external-binding discovery. Snapshot names are compiler locals,
  // never request options or semantic protocol IDs.
  std::map<std::string, jinja::Expr> selector_binding_expressions;
  // Exact retained guards are available to the native probe driver for
  // deterministic witness generation and coverage accounting. Unvisited
  // accepted routes are not validated merely because another probe succeeded.
  std::vector<std::vector<jinja::Expr>> format_route_guards;
  // The adaptation worker's explicit environment bindings. Its caller adds
  // these from immutable original history for EACH message/call. They cannot
  // come from request kwargs. Selecting once for an entire request is wrong.
  std::string adaptation_message_binding = "__text_raw_message";
  std::string adaptation_message_index_binding = "__text_message_index";
  std::string adaptation_call_binding = "__text_raw_call";
  std::string adaptation_call_index_binding = "__text_call_index";
};

struct TextFormatBindings {
  // Declared string globals actually consumed by the source.
  // String markers are sufficient here; ordinary request values stay in the
  // generated selector's explicit environment.
  std::map<std::string, std::string> strings;
};

// A history-free continued USER fragment plus the actual default generation
// tail. The existing recipe builder lowers these source parts and definitions;
// text_binding is its sole runtime input, apart from declared string globals.
struct TextUserContinuation {
  jinja::Template prelude;
  std::vector<TextFormatPart> pattern;
  std::map<std::string, TextCapture> predicate_bindings;
  std::string text_binding;
  std::string assistant_closure;
  std::vector<SourceRange> evidence;
};

// Qualifies only the USER shortcut. A diagnostic here does not invalidate the
// original structured-chat renderer. Existing format facts supply the closure;
// tokenizer terminal/whitespace qualification remains a separate step.
bool AnalyzeUserContinuation(std::string_view source,
                             std::string_view source_name,
                             const TextFormatBindings &bindings,
                             const TextFormatAnalysis &formats,
                             TextUserContinuation *out,
                             jinja::Diagnostic *diagnostic);

// Classifies the exact source transform, not a separately stored annotation.
// Only the bounded capture encodings consumed by output generation qualify.
// Failure preserves output and describes the unsupported source operation.
bool ClassifyTextValueCodec(const TextFormatPart &part,
                            const TextFormatAnalysis &analysis,
                            TextValueCodec *out, std::string *error);

// Extracts finite source structure and finalizes output wire/marker admission
// after route merging and semantic bindings. It does not execute probe renders
// or certify learned model conventions. Differential compiled-render/selector
// witnesses qualify these facts in development tests, outside normal export.
// Failure leaves *out unchanged.
bool AnalyzeTextFormat(std::string_view source, std::string_view source_name,
                       const TextFormatBindings &bindings,
                       TextFormatAnalysis *out, jinja::Diagnostic *diagnostic);

namespace internal {
// Test seam for the ordered path factorer. Production owns simplification and
// stability admission before calling the same implementation.
jinja::Expr FactorBooleanPathsForTesting(jinja::Expr expression);
// Each analysis has fresh mode-specific state and borrows only original syntax
// and immutable lexical indexes from the source owner.
bool AnalyzeTextFormat(const jinja::SourceTemplate &source,
                       const TextFormatBindings &bindings,
                       TextFormatAnalysis *out, jinja::Diagnostic *diagnostic);
bool AnalyzeUserContinuation(const jinja::SourceTemplate &source,
                             const TextFormatBindings &bindings,
                             const TextFormatAnalysis &formats,
                             TextUserContinuation *out,
                             jinja::Diagnostic *diagnostic);
} // namespace internal

} // namespace hrx::text::analysis
#endif
