// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_TEXT_ANALYSIS_FORMAT_ANALYSIS_INTERNAL_H_
#define LOOM_PORT_LIB_TEXT_ANALYSIS_FORMAT_ANALYSIS_INTERNAL_H_

#include "lib/text/analysis/format_analysis.h"
#include "lib/jinja/ast_tools.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hrx::text::analysis::internal {

using jinja::Diagnostic;
using jinja::Expr;
using jinja::Node;
using jinja::SameExpressionIgnoringLocations;
using jinja::SourceTemplate;
using jinja::Template;

using Parts = std::vector<TextFormatPart>;

enum class Origin {
  Unknown,
  Request,
  Messages,
  Message,
  Content,
  Reasoning,
  Calls,
  Call,
  Function,
  FunctionName,
  Arguments,
  ArgumentKeys,
  ArgumentItems,
  ArgumentKey,
  ArgumentValue,
  Loop,
  RepeatFirst,
  RepeatIndex,
  RepeatLast,
  ArgumentLast,
};
struct Value {
  Origin origin = Origin::Unknown;
  Expr expression;
  std::optional<std::string> string;
  std::optional<bool> boolean;
  Parts expansion;
  // A private source list whose only consumers are literal-separator joins.
  // Its expansion retains elements, not an already rendered string.
  bool joined_list = false;
  std::optional<size_t> list_owner;
  std::optional<bool> defined;
  std::optional<bool> truth;
  bool string_result = false;
  bool explicit_argument_string = false;
  // Source-proven historical retention predicate: write identity and the
  // predicate polarity that retains reasoning. Not an ordinary style option.
  std::optional<std::pair<size_t, bool>> retention;
  size_t sequence = 0;
  size_t count_root = 0;
  size_t prefix_drop = 0;
  bool append_preserving = true;
  bool target_ordinal = false;
  // Equality of this scalar before/after appending this Analysis mode's target.
  // Derived from source, never from Origin::Request or folded truth alone.
  bool append_invariant = false;
  // Original first-role guard: 1 for a non-target head, 0 otherwise.
  std::optional<size_t> guarded_head_skip;
  bool root_index_identity = false;
  // Producer of a native Loop value, not an alias inferred from its spelling.
  std::optional<size_t> loop_owner;
  // Exact completed-record provenance; lost on conditional/transformed views.
  bool generated_record = false;
  std::vector<Expr> target_survival;
  // Original source expression with only last-sensitive local aliases expanded.
  // This is provenance for compiler lowering, not a second evaluator.
  std::optional<Expr> last_expression;
  // Namespace allocation identity survives aliases, but not local shadowing.
  std::optional<size_t> namespace_identity;
  // Candidate only: identity stays native unless all writes are proved absent.
  const Node *literal_namespace = nullptr;
  // Immutable primitive dictionary fact, independent of the prelude's runtime
  // name. Retained at joins only when both branches prove the same literal.
  std::optional<Expr> literal_mapping;
};
using Bindings = std::map<std::string, Value>;
struct Path {
  struct Retention {
    size_t search = 0;
    bool selected = false;
    bool keeps = false;
    Expr predicate;
  };
  struct NamespaceEffect {
    Value value;
    Value previous;
    // Direct generated-target literal versions require a reset on every path.
    size_t target_write = 0;
    bool valid = true;
  };
  std::map<std::pair<size_t, std::string>, NamespaceEffect> namespace_effects;
  Bindings bindings;
  Bindings module_bindings;
  std::map<std::pair<size_t, std::string>, Value> namespace_literals;
  Parts parts;
  std::string generation_frame_tail;
  std::vector<Expr> guards;
  // Completed-target admission can prove a framing arm unreachable without
  // restricting valid prompt rendering. Keep those facts for inference only.
  std::vector<Expr> proof_guards;
  std::vector<std::pair<size_t, Expr>> retained_validations;
  TextAdaptation adaptation;
  bool rejected = false;
  // Only the original root's explicit empty-history rejection establishes this.
  bool source_nonempty = false;
  std::optional<Expr> rejection;
  std::optional<Template> rejection_statements;
  std::map<Origin, unsigned> domains;
  std::map<Origin, bool> future_truth;
  // Resolved completed-record predicates are analysis facts, never request
  // guards. Branch joins retain the parent vector rather than either arm.
  std::vector<std::pair<Expr, bool>> future_conditions;
  size_t emission = 0;
  std::map<size_t, Retention> retention;
  std::vector<SourceRange> unreachable;
};
struct Context {
  bool target = false;
  // A silent history scan is evaluated once more for the appended target.
  bool namespace_effects = false;
  // Incoming request-only namespace state stays with existing source snapshots.
  enum class FieldScope { Direct, Request, Future };
  FieldScope field_scope = FieldScope::Direct;
  bool continued_user = false;
  Expr messages;
  std::vector<std::pair<Origin, Expr>> loops;
  size_t target_sequence = 0;
  size_t target_loop = 0;
  // Only ScanTop grants same-scope availability of this retained producer.
  std::optional<size_t> request_capture;
  // Granted only by a future Choice arm beginning with an actual For;
  // never inherited through another lexical owner or repetition.
  std::optional<size_t> failing_loop;
  bool allow_statement_errors = true;
  // Original target-loop Output, preserved through macro-body expansion.
  std::optional<size_t> source_output_owner;
  // Only a direct two-target For may admit sorted future argument items.
  const Expr *argument_iteration = nullptr;
};

void RemoveBindingRoot(const std::string &root, std::set<std::string> *names);
Expr FactorBooleanPathsImpl(const Expr &expression);
std::optional<bool> Truth(const Value &value);
Expr Name(std::string name, SourceRange range = {});
Expr Length(Expr value);
SourceRange Range(const Expr &expression);
TextFormatPart Literal(std::string bytes, SourceRange range);
void Append(Parts *parts, TextFormatPart part);
std::optional<TextCapture> Capture(Origin origin);
bool IsFuture(Origin origin);
std::string SemanticName(Origin origin);
Value Constant(std::string string, const Expr &source);
Value Constant(bool boolean, const Expr &source);
Value Constant(const char *string, const Expr &source);
std::optional<std::string> MemberName(const Expr &expression);
const Expr *RoleReceiver(const Expr &expression);
bool HasCapture(const Parts &parts, TextCapture capture);
const TextFormatPart *FindCapture(const Parts &parts, TextCapture capture);
bool IsBinary(const Expr &expression, std::string_view op);
bool IsNegationOf(const Expr &expression, const Expr &operand);
bool ContainsGuard(const std::vector<Expr> &guards, const Expr &guard);
bool IsAppendPreservingSequence(const Value &value);
bool SameGuards(const std::vector<Expr> &a, const std::vector<Expr> &b);
bool HasStatementError(const Parts &parts);
bool SameCodec(const TextValueCodec &a, const TextValueCodec &b);
bool SameErrorPattern(const Parts &a, const Parts &b);
Expr Conjunction(const std::vector<Expr> &guards);
Node Selection(size_t id, TextStartupMode mode);
Node UnmatchedSelection();
bool HasOutput(const std::vector<Node> &nodes);
bool Raises(const std::vector<Node> &nodes);
bool IsFrameWhitespace(std::string_view value);
std::string_view TrimFrameWhitespaceLeft(std::string_view value);
std::string_view TrimFrameWhitespace(std::string_view value);
bool TaggedSpace(char c);
std::string_view TrimTaggedLeft(std::string_view value);
std::string_view TrimTagged(std::string_view value);

bool ProveRecursiveArgumentCodec(const Node &macro,
                                 std::map<std::string, bool> controls,
                                 TextValueCodec *out);
bool DescribeTagged(const TextToolFormat &tools,
                    const TextFormatAnalysis &analysis, TextTaggedFormat *out,
                    std::string *error, std::string_view header = {});
const Expr *EmptyArgumentFallback(const Expr &expression);
Parts MappingArgumentBody(const Parts &parts,
                          const TextFormatAnalysis &analysis);
bool DescribeJsonLike(TextToolFormat *tools,
                      const TextFormatAnalysis &analysis);
bool DescribeNamedJson(TextToolFormat *tools,
                       const TextFormatAnalysis &analysis);
bool DescribeNamedArguments(TextToolFormat *tools,
                            const TextFormatAnalysis &analysis);
bool DescribeFencedJson(TextToolFormat *tools,
                        const TextFormatAnalysis &analysis,
                        std::string_view assistant_header);

// Guards whose source-proved length cap is zero when a request key is absent.
using DefaultOutputLimits = std::map<size_t, std::string>;
inline constexpr char kExtraValueFraming[] =
    "value codec contains additional literal or capture framing";

DefaultOutputLimits FindDefaultOutputLimits(const std::vector<Node> &nodes,
                                            const TextFormatBindings &globals);

class Analysis {
public:
  Analysis(const SourceTemplate &source, const TextFormatBindings &globals,
           Diagnostic *diagnostic);

  bool Run(TextFormatAnalysis *out, DefaultOutputLimits default_limits = {});

  bool RunContinuation(const TextFormatAnalysis &formats,
                       TextUserContinuation *out);

private:
  std::optional<Node> PromptOnlyGeneration() const;
  bool FinalizeOutputDescriptions(TextFormatAnalysis *result);

  Expr DefaultGuard(const Expr &expression) const;
  unsigned Domain(Origin origin, const Path &path) const;
  unsigned TestMask(std::string_view test) const;
  void Narrow(const Expr &condition, bool truth, Path *path);
  std::optional<Origin> RecordField(const Expr &expression) const;
  std::optional<bool> RecordTruth(const Expr &expression,
                                  const Path &path) const;
  std::optional<bool> RecordCondition(const Expr &expression, const Path &path);
  std::optional<Expr> UnreachablePositiveLength(const Expr &test,
                                                const Path &path);
  Value Semantic(Origin origin, const Expr &source);
  bool DirectSemantic(const Value &value) const;
  bool Future(const Expr &expression) const;
  bool Future(const Template &statements) const;
  std::optional<Expr> PatternExpression(const Parts &parts);
  Value TransformedPayload(Value value, Expr expression, const Expr &source);
  Value Phi(const Expr &condition, const Value &yes, const Value &no);
  std::optional<Expr> CountFieldReference(const std::string &name,
                                          const Bindings &yes,
                                          const Bindings &no) const;
  bool CountFieldValue(const Expr &expr, const Expr &field) const;
  void JoinBindings(const Expr &condition, const Bindings &yes,
                    const Bindings &no, Bindings *out, bool module = false,
                    size_t join_offset = 0, bool invariant_condition = false,
                    bool first_non_target_guard = false);
  void RetainNamespaceEffects(const Path &from, Path *to);
  void JoinNamespaceEffects(const Expr &condition, const Path &yes,
                            const Path &no, Path *out);
  std::optional<std::string> Access(const Expr &expression) const;
  void References(const Expr &expression, std::set<std::string> *out) const;
  void NodeReferences(const std::vector<Node> &nodes,
                      std::set<std::string> *out) const;
  void GatherToolResultReorders(const std::vector<Node> &nodes);
  bool MessageSequence(const Expr &expression) const;
  std::optional<std::string> TargetRole(const Expr &expression,
                                        const Expr &message) const;
  std::optional<bool> RoleGuard(const Expr &expression,
                                const Expr &message) const;
  std::optional<bool> RoleGuard(const Expr &expression,
                                std::string_view message) const;
  bool ValidationScan(const Node &loop) const;
  bool PrivateValidationFields(const Node &loop) const;
  void PartReferences(const Parts &parts, std::set<std::string> *out,
                      std::vector<SourceRange> *evidence = nullptr) const;
  void OutputRoots(const std::vector<Node> &nodes, std::set<std::string> *out,
                   std::string_view message = {},
                   std::set<std::string> *literals = nullptr) const;
  void GatherDependencies(const std::vector<Node> &nodes,
                          std::set<std::string> controls);
  std::set<std::string> NeededClosure(std::set<std::string> pending,
                                      bool literals_only = false) const;
  void SelectorEffectRoots(const std::vector<Node> &nodes,
                           const std::set<std::string> &needed,
                           std::set<std::string> *roots,
                           std::set<std::string> controls = {},
                           bool adaptation = false);
  std::set<std::string> SelectorDependencies(std::set<std::string> roots,
                                             bool adaptation = false);
  void CloseNamespaceAliasDependencies(const std::vector<Node> &nodes);
  bool Relevant(const std::string &name,
                const std::set<std::string> &needed) const;
  bool RawArguments(const Expr &expression) const;
  bool ArgumentTypeGuard(const Expr &expression) const;
  bool DecodedArgumentMember(const Expr &expression) const;
  bool NegativeMappingGuard(const Expr &expression,
                            bool negative = false) const;
  bool ContainsConjunct(const Expr &expression, const Expr &required) const;
  bool ImpliesConjunction(const Expr &expression, const Expr &required) const;
  Expr SimplifyBoolean(Expr expression) const;
  Expr RepresentationWorld(const Expr &expression, bool mapping) const;
  void RecordMappingDemand(Expr predicate, Expr raw_mapping);
  void ObserveProjection(size_t feature, Path &path);
  Expr ProjectionPredicate(size_t feature) const;
  bool CompactExpression(const Expr &e) const;
  bool CompactDecisionExpression(const Expr &expression,
                                 std::set<std::string> *active,
                                 std::set<std::string> *complete) const;
  bool CompactDecisionExpression(const Expr &expression,
                                 std::set<std::string> *complete) const;
  bool CompactDecisionsEligible(const std::vector<Expr> &predicates,
                                const std::vector<Node> &retained_nodes) const;
  Expr GuardedBoolean(const Expr &expression,
                      const std::vector<Expr> &guards) const;
  Node ProjectionTree(size_t feature, const std::vector<Expr> &predicates,
                      TextAdaptation facts, std::vector<Expr> path);
  std::optional<int64_t> GuardInteger(const Expr &expression) const;
  void EmptySequenceFacts(const Expr &guard, std::vector<Expr> *facts) const;
  Expr WithEmptySequences(const Expr &expression,
                          const std::vector<Expr> &facts) const;
  bool AddGuard(std::vector<Expr> *guards, const Expr &guard) const;
  void RecordRetentionChoice(size_t offset, const Value &condition);
  std::vector<Expr> RuntimeGuards(const Path &path) const;
  void RecursiveEffects(const TextFormatPart &part,
                        std::vector<const Expr *> *effects) const;
  bool PriorRecursiveEffect(const std::vector<const Expr *> &effects,
                            const Expr &predicate);
  bool SplitRequestChoice(const Parts &input, Parts *yes, Parts *no,
                          Expr *condition, bool *yes_error, bool *no_error,
                          size_t *choice_offset, bool preserve_validation,
                          const std::vector<std::pair<size_t, Expr>> &retained,
                          bool *validation_only, bool unconditional,
                          std::vector<const Expr *> prior_effects = {});
  void JoinReasoningChoices(Parts *parts) const;
  std::vector<Path> FormatChoices(const std::vector<Path> &paths,
                                  bool preserve_validation = false);
  Path InitialPath(Value generation) const;
  bool DescribeBodyRoutes(std::vector<std::vector<Expr>> *routes,
                          std::vector<TextFormatAlternative> *alternatives);
  bool BuildFormatSelector(const std::vector<std::vector<Expr>> &routes,
                           const std::vector<Node> &prelude,
                           TextFormatAnalysis *result);
  void BuildAdaptationSelector(std::set<std::string> adaptation_roots,
                               TextFormatAnalysis *result);
  bool CheckLoopExits();
  bool Fail(size_t offset, std::string message);
  struct HistorySearch {
    std::string root;
    std::string index;
    std::string flag;
    Expr sequence;
    bool initial_flag = true;
    const Node *index_write = nullptr;
    const Node *flag_write = nullptr;
    bool requires_match = false;
    size_t loop_end = 0;
  };
  bool IntegerIs(const Expr &expression, int value) const;
  bool BooleanIs(const Expr &expression, bool value) const;
  bool UnwrapReverseSlice(Expr *sequence) const;
  bool LastIndex(const Expr &expression, Expr *sequence) const;
  Expr SearchFlag(const HistorySearch &search) const;
  bool HistoricalOrdinal(const Expr &expression, const Expr &sequence,
                         const std::map<std::string, Expr> &aliases,
                         std::set<std::string> seen = {}) const;
  Expr OrdinalExpression(const Expr &expression,
                         const std::map<std::string, Expr> &aliases,
                         std::set<std::string> seen = {}) const;
  bool NamespaceEscapes(const Expr &expression, std::string_view root) const;
  bool NamespaceEscapes(const std::vector<Node> &nodes,
                        std::string_view root) const;
  bool MacroExpressionMayWrite(const Expr &expression, std::string_view field,
                               Path &state, std::set<std::string> active);
  void ForgetMacroAssignments(const std::vector<Node> &nodes, Path *state);
  bool MacroBlockMayWrite(const std::vector<Node> &nodes,
                          std::string_view field, Path *state,
                          const std::set<std::string> &active);
  static size_t NextMacroParameter(const Node &definition, const Expr &call,
                                   size_t argument, size_t &positional);
  bool MacroMayWriteField(const Expr &call, std::string_view field,
                          Path &caller, std::set<std::string> active);
  bool UnsupportedMacroHistoryEffect(std::string_view field,
                                     const HistorySearch &search);
  using SearchDependencies = std::map<std::string, std::vector<Expr>>;
  void SearchGuardDependencies(const std::vector<Node> &nodes,
                               SearchDependencies *out,
                               std::vector<Expr> conditions = {}) const;
  bool StableSearchGuard(const Expr &expression, const HistorySearch &search,
                         const Expr &ordinal,
                         const std::map<std::string, Expr> &aliases,
                         const std::map<std::string, Expr> &messages,
                         const SearchDependencies &locals,
                         std::set<std::string> seen = {});
  std::optional<Expr> IndexedMessageSequence(const Node &loop) const;
  void FindSearchWrite(const std::vector<Node> &nodes, const Node &loop,
                       bool reversed, HistorySearch *search,
                       std::map<std::string, Expr> aliases = {},
                       std::map<std::string, Expr> message_ordinals = {},
                       std::vector<Expr> protected_ordinals = {},
                       bool guarded = false, bool initialize = true,
                       std::vector<Expr> conditions = {},
                       SearchDependencies guard_dependencies = {});
  bool NonemptyNonTargetFirstRole(const Expr &guard, const Expr &sequence);
  struct HistoryWrites {
    std::map<std::string, std::vector<const Node *>> bindings;
    std::map<const Node *, std::vector<Expr>> guards;
  };
  void GatherEarlierSearches(const std::vector<Node> &nodes,
                             const Node &declaration, size_t index,
                             HistoryWrites &write_index);
  void GatherRequiredSearch(const std::vector<Node> &nodes,
                            const Node &declaration, size_t index,
                            HistoryWrites &write_index);
  void GatherPairedSearches(const std::vector<Node> &nodes,
                            const Node &declaration, size_t index,
                            HistoryWrites &write_index);
  void GatherHistorySearches(const std::vector<Node> &nodes);
  struct CountDefinition {
    std::string ordinary;
    std::string target;
    Expr expression;
    Expr target_expression;
    size_t anchor = 0;
    bool after = false;
    bool start = false;
  };
  std::string FreshCountName(std::string name);
  Expr TargetCounts(const Expr &expression) const;
  bool CountDependent(const Expr &expression) const;
  bool CountDependent(const Parts &parts) const;
  bool CountDependent(const Template &statements) const;
  void TargetCounts(std::vector<Node> *nodes) const;
  void TargetCounts(Parts *parts) const;
  size_t RegisterCount(Expr expression, size_t anchor, bool after, bool start);
  void FinishTargetCount(size_t id, Expr expression);
  size_t RegisterSequenceCount(size_t sequence, size_t root, size_t drop,
                               Expr value, size_t anchor, bool after = false,
                               bool start = false);
  void EmitCountDefinitions(size_t anchor, bool after, bool start,
                            std::vector<Node> *out) const;
  bool PureCountScalar(const Expr &expression) const;
  struct CountAffine {
    std::map<std::string, int64_t> terms;
    int64_t constant = 0;
  };
  std::optional<CountAffine>
  AffineCount(const Expr &expression,
              std::set<std::string> visiting = {}) const;
  std::optional<bool> CountComparison(const std::string &op, const Expr &left,
                                      const Expr &right) const;
  bool SpendExpansion(size_t bytes);
  bool SpendExpansion(const Expr &expr, size_t depth = 0);
  bool SpendExpansion(const Parts &parts, size_t depth = 0);
  bool CheckExpansion(bool fits, size_t offset);
  Value Resolve(const Expr &expr, Path &path, const Context &context);
  Expr ExpandLastAliases(Expr expr, const Path &path) const;
  Value ResolveDefault(const Expr &expr, Value subject, Path &path,
                       const Context &context);
  bool MissingCompletedMember(const Value &parent, std::string_view member,
                              const Context &context);
  bool MissingGeneratedToolMember(const Value &parent, std::string_view member,
                                  const Context &context) const;
  bool DirectTarget(const Context &context) const;
  bool EmptyTargetTail(const Expr &iterator, Path &path,
                       const Context &context);
  void ProveMacroPromptPrefixes();
  bool SoleRaise(const std::vector<Node> &nodes) const;
  void MarkUnreachable(const std::vector<Node> &nodes, Path *path,
                       const Context &context) const;
  bool LiteralNamespace(const Node &node, const Path &path) const;
  bool SnapshotNamespace(const Node &node, Path *path, const Context &context);
  bool NamespaceUnwritten(const Node &constructor, std::string_view member,
                          const Path &path) const;
  const Node *NamespaceConstructor(size_t identity) const;
  bool OwnedTargetField(const Node &constructor, std::string_view member,
                        const Node *only_write = nullptr) const;
  bool BooleanHistoryField(size_t identity, std::string_view member) const;
  struct CallLatch {
    std::pair<size_t, std::string> field;
    Expr history;
    bool settled;
  };
  std::optional<CallLatch> FindCallLatch(const Node &loop, const Path &path,
                                         const Context &context) const;
  void TargetFieldWrite(const Node &node, Path *path, const Context &context,
                        bool invalidate = false);
  void InvalidateNestedFields(const std::vector<Node> &nodes, Path *path,
                              const Context &context);
  bool PrivateStringMacro(const Node &definition, const Bindings &caller,
                          const Bindings &module) const;
  std::optional<Value> AppendedMessageList(const Node &node, Path &path,
                                           const Context &context);
  Value ResolveOrdinary(const Expr &expr, Path &path, const Context &context);
  void RecordLastCondition(size_t offset, const Expr &condition);
  std::vector<Path> Emit(const Expr &expression, Path path,
                         const Context &context);

  void CaptureInputs(const std::vector<Node> &nodes,
                     std::set<std::string> *locals,
                     std::set<std::string> *inputs) const;
  void GatherRecursiveDependencies();
  void GatherCalls(const Expr &expression,
                   std::vector<const Expr *> *calls) const;
  void GatherCalls(const std::vector<Node> &nodes,
                   std::vector<const Expr *> *calls) const;
  bool MacroRequestInputs(const Expr &expression,
                          std::set<std::string> *inputs) const;
  bool RequestRecursiveCall(const Expr &call, Path &path,
                            const Context &context,
                            bool *unresolved_namespace = nullptr);
  bool RequestCapture(const Node &node, const Path &path,
                      const Context &context);
  bool PrefixExpressionStable(const Expr &expression,
                              const std::set<std::string> &forbidden,
                              std::set<std::string> *active) const;
  bool PrefixNodesStable(const std::vector<Node> &nodes,
                         const std::set<std::string> &forbidden,
                         std::set<std::string> *active) const;
  void ProvePromptPrefix();
  void ForgetCaptureWrites(const Node &capture, Path *path);
  bool RecordTargetRegion(const Context &context, size_t offset,
                          bool opaque_call);
  bool PrivateJoinedList(const Node &initial, std::string *field);

  std::vector<Node> ArgumentSeparator(const std::vector<Node> &siblings,
                                      size_t index, const Path &path) const;
  bool SilentLocalLoop(const Node &loop, const Path &path) const;
  bool RetainPreviousRole(const Node &loop, Path *path, const Context &context);
  std::vector<Path> Walk(const std::vector<Node> &nodes,
                         std::vector<Path> paths, const Context &context);

  bool MentionsGeneration(const Expr &expression) const;
  bool RootMessageSequence(const Expr &expression, const Path &path) const;
  std::optional<int64_t> PrefixRoleIndex(const Expr &expression,
                                         const Path &path) const;
  bool GuardProvesPrefixRole(const Expr &guard, const Expr &role,
                             const Path &path) const;
  bool PrefixBindingUnchanged(std::string_view name, size_t before) const;
  bool PrefixInputStable(const Expr &expression, const Path &path,
                         std::set<std::string> visiting = {},
                         size_t before = std::string_view::npos) const;
  bool FixedNonassistantPrefix(const Expr &prefix, Path &path);
  bool GuardedPrefixRole(const Expr &guard, const Path &path) const;

  bool BoundedHistoryPrefix(const Expr &bound, const Expr &base,
                            const Path &path, size_t slice_offset) const;
  bool AppendInvariant(const Expr &expression, const Path &path) const;
  bool RejectsEmptyRoot(const Node &node, const Path &path) const;
  std::optional<bool> PrimitiveTruth(const Expr &expression) const;
  Expr CounterfactualValue(Expr expression) const;
  std::string BranchSnapshot(const Node &node, const Expr &condition,
                             bool invariant);
  std::optional<size_t>
  LiteralLoopGenerationTail(const std::vector<Node> &body) const;

  std::vector<Path> ScanTop(const std::vector<Node> &nodes,
                            std::vector<Path> paths);
  void SlicePrelude(const std::vector<Node> &nodes, std::vector<Node> *out,
                    bool adaptation = false);
  bool LiteralText(const Parts &parts, std::string *out) const;
  std::string Before(const Parts &parts, TextCapture capture,
                     TextCapture *previous = nullptr,
                     bool *crossed_capture = nullptr) const;
  std::string After(const Parts &parts, TextCapture capture) const;
  std::string FirstClose(std::string_view after) const;
  std::string ReasoningOpen(std::string_view before,
                            std::string_view close) const;
  bool AdjacentPipeReasoning(std::string_view before, std::string_view after,
                             std::string *open, std::string *close) const;
  std::string JsonField(std::string_view before) const;
  std::string Leading(const Parts &parts) const;
  enum class SuffixBoundary { Open, Body, Reasoning };
  using SuffixState = std::pair<std::string, SuffixBoundary>;
  std::set<SuffixState> FrameEndings(const Parts &parts);
  bool GuaranteedCapture(const Parts &parts, TextCapture capture,
                         bool calls_present = false) const;
  std::string Trailing(const Parts &parts, bool ordinary_content = false);
  bool SuccessfulLiteral(const TextFormatPart &part, std::string *out) const;
  bool DescribeReasoningMessage(const Parts &parts, TextFormatAlternative *out);
  bool DescribeCallNotation(const Parts &parts, const Parts &call_body,
                            TextFormatAlternative *out);
  bool Describe(Parts parts, TextFormatAlternative *out);
  bool QualifyRetentionStreams(std::vector<TextFormatAlternative> *formats,
                               const std::vector<const Path *> &sources);
  bool Merge(const TextFormatAlternative &from, TextFormatAlternative *to);

  std::string_view source_;
  std::string_view source_name_;
  const Template &ast_;
  const TextFormatBindings &globals_;
  Diagnostic *diagnostic_ = nullptr;
  bool report_format_features_ = false;
  bool failed_ = false;
  const std::map<std::string, const Node *> &macros_;
  std::set<std::string> macro_stack_;
  std::map<std::string, std::set<std::string>> recursive_dependencies_;
  std::map<std::string, std::set<std::string>> recursive_body_inputs_;
  std::map<std::string, std::vector<const Expr *>> recursive_body_calls_;
  std::set<std::string> recursive_macros_;
  std::map<size_t, size_t> recursive_target_outputs_;
  std::map<size_t, std::string> recursive_history_guards_;
  std::set<size_t> recursive_target_call_loops_;
  std::set<size_t> recursive_target_namespace_writes_;
  std::vector<Path> bodies_;
  std::vector<Path> generations_;
  std::vector<Path> projection_paths_;
  std::vector<Expr> projection_rules_[3];
  std::vector<Expr> projection_raw_mapping_rules_;
  std::vector<Expr> projection_rejection_rules_;
  bool projection_mode_ = false;
  const std::set<std::string> &source_names_;
  std::set<std::string> generated_names_;
  std::map<Origin, std::string> semantic_names_;
  std::map<std::string, TextCapture> predicate_bindings_;
  std::map<size_t, std::string> branch_snapshots_;
  std::set<std::string> snapshot_names_;
  std::set<std::string> invariant_snapshots_;
  std::map<std::string, Expr> selector_binding_expressions_;
  std::string worker_message_;
  std::string worker_message_index_;
  std::string worker_call_;
  std::string worker_call_index_;
  std::map<std::string, std::set<std::string>> definitions_;
  std::map<std::string, std::set<std::string>> source_definitions_;
  std::map<std::string, std::set<std::string>> literal_definitions_;
  std::map<std::string, std::set<std::string>> namespace_field_aliases_;
  std::set<std::string> analysis_roots_;
  std::set<std::string> analysis_needed_;
  std::set<std::string> literal_roots_;
  std::set<std::string> literal_needed_;
  std::set<std::string> selector_needed_;
  std::set<size_t> selector_effect_outputs_;
  bool validation_raise_builtin_ = false;
  std::set<size_t> tool_result_reorder_initializers_;
  std::set<size_t> tool_result_reorder_scans_;
  std::map<std::pair<size_t, std::string>, size_t> appended_message_lists_;
  std::map<size_t, size_t> appended_message_aliases_;
  std::set<size_t> tool_result_reorder_aliases_;
  std::set<size_t> validation_scans_;
  bool resolving_last_ = false;
  // Bound copied symbolic structure before route discovery can materialize
  // exponentially nested model-supplied predicates or format fragments.
  size_t expansion_budget_ = 64 * 1024 * 1024;
  bool expansion_exhausted_ = false;
  size_t resolve_depth_ = 0;
  std::set<size_t> completion_message_loops_;
  std::set<size_t> opaque_request_captures_;
  std::vector<TextPromptPrefix> completion_prompt_prefixes_;
  std::map<size_t, Expr> completion_last_conditions_;
  std::set<size_t> completion_reasoning_outputs_;
  std::map<size_t, std::string> completion_rewrite_diagnostics_;
  std::set<std::string> message_sequences_{"messages"};
  std::set<std::string> namespace_roots_;
  std::vector<HistorySearch> history_searches_;
  const std::vector<const Expr *> &macro_calls_;
  const Node *unsupported_macro_;
  std::map<size_t, std::pair<size_t, bool>> retention_choices_;
  std::set<size_t> ambiguous_retention_;
  std::string target_missing_;
  bool resolving_target_ = false;
  bool continuation_mode_ = false;
  std::string user_ordinal_;
  std::map<std::string, std::optional<bool>> default_conditions_;
  DefaultOutputLimits default_output_limits_;
  size_t current_statement_ = 0;
  size_t next_sequence_ = 0;
  std::vector<CountDefinition> count_definitions_;
  std::map<size_t, size_t> sequence_counts_;
  std::map<std::string, std::string> count_targets_;
  std::set<std::string> count_target_names_;
  std::map<std::string, Expr> count_affine_definitions_;
  std::map<std::pair<size_t, size_t>, size_t> sequence_versions_;
  std::map<std::pair<size_t, std::string>, size_t> message_joins_;
  std::map<std::pair<size_t, std::string>, size_t> survival_counts_;
  std::map<size_t, size_t> scalar_counts_;
  std::map<size_t, std::pair<std::string, Expr>> branch_target_snapshots_;
};

} // namespace hrx::text::analysis::internal

#endif // LOOM_PORT_LIB_TEXT_ANALYSIS_FORMAT_ANALYSIS_INTERNAL_H_
