// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_JINJA_LOWERING_CONTEXT_H_
#define LOOM_PORT_LIB_JINJA_LOWERING_CONTEXT_H_

#include "lib/jinja/analysis.h"
#include "lib/jinja/compiler.h"
#include "lib/jinja/loom_builder.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace hrx::jinja::internal {

inline constexpr std::string_view kMacroPrefix = "jinja.fragment.";

void PublishModule(LoomModuleBuilder module, GeneratedTemplate &generated);

// The serialized runtime value tags span native JSON values plus Jinja's
// Undefined, Callable and typed materialized lists. KnownKind records a
// separate lowering-time fact.
enum class ValueTag : int64_t {
  String = 0,
  Number = 1,
  Mapping = 2,
  List = 3,
  True = 4,
  False = 5,
  None = 6,
  Undefined = 7,
  Callable = 8,
  PackedList = 9,
  PackedMapping = 10,
  PackedTuple = 11,
};
enum class KnownKind {
  Unknown,
  String,
  Integer,
  Floating,
  Boolean,
  None,
  Undefined,
  List,
  PackedList,
  PackedMapping,
  Tuple,
  Mapping,
  Callable,
};
struct Value {
  ValueId data;
  ValueId kind;
  // A property established by construction or a typed operation, never inferred
  // from a source variable name. JSON number kind1 alone may contain a float.
  KnownKind known = KnownKind::Unknown;
  // Tuple literals share JSON storage for existing finite operations, but list
  // addition must not silently acquire tuple semantics through a value merge.
  bool tuple_data = false;
  // Present only when construction proved a native value. Fresh structured
  // results and macro/loop parameters intentionally drop this SSA provenance.
  ValueId native_integer;
  ValueId native_predicate;
  // A validated environment table travels with its exact immutable source.
  ValueId parsed_members;
  ValueId parsed_count;
  // Optional direct call index: native scalar is usable only when present.
  ValueId native_integer_present;
};
inline KnownKind MergeKind(const Value &a, const Value &b) {
  return a.known == b.known ? a.known : KnownKind::Unknown;
}
enum class OutputRole { Text, Native };

struct BufferBuilder {
  ValueId buffer, used;
};

struct SeenKeys {
  ValueId table;
  BufferBuilder keys;
  ValueId count;

  bool operator==(const SeenKeys &other) const {
    return table == other.table && keys.buffer == other.keys.buffer &&
           keys.used == other.keys.used && count == other.count;
  }
};

struct LoopProgress {
  ValueId cursor;
  BufferBuilder pending;
  ValueId head;
  // Only stream lookahead stores transformed rows. The pending queue retains
  // its fixed-width entries and indexes this payload by byte offset.
  BufferBuilder rows;
  std::vector<SeenKeys> seen_keys;

  bool operator==(const LoopProgress &other) const {
    return cursor == other.cursor && pending.buffer == other.pending.buffer &&
           pending.used == other.pending.used && head == other.head &&
           rows.buffer == other.rows.buffer && rows.used == other.rows.used &&
           seen_keys == other.seen_keys;
  }
};

using LoopProgressMap = std::map<size_t, LoopProgress>;

struct State {
  OutputRole output_role = OutputRole::Text;
  std::map<std::string, Value> locals;
  std::map<std::string, Value> module_locals;
  std::set<std::string> defined_macros;
  bool module_frame = true;
  bool selector_output = true;
  // Static identities never become JSON values. Only their presence and fields
  // flow through structured control flow; ordinary loop locals remain scoped.
  struct Namespace {
    ValueId present;
    int known_present = 0;
    // Binding-discovery fact only. Runtime loop-carried presence intentionally
    // becomes unknown even when a source constructor guarantees presence; its
    // dead JSON fallback is not an external source binding.
    bool may_read_external_fallback = true;
    std::map<std::string, Value> fields;
  };
  std::map<std::string, size_t> bindings;
  std::map<size_t, Namespace> namespaces;
  LoopProgressMap loop_progress;
  BufferBuilder output;
  // Immutable pieces and the already checked logical extent including them.
  std::vector<ValueId> output_pieces;
  ValueId queued_extent;
  // Selector results travel as scalars; captured and macro output stays text.
  ValueId pair_first, pair_second, pair_count;
};

struct StreamStage {
  enum class Action { Map, Select, Reject, Unique };
  Action action;
  std::string operation;
  std::optional<std::string> attribute;
  std::optional<Value> argument;
  size_t offset = 0;
  size_t unique_stage = 0;
};
enum class MappingView { Keys, Values };

struct Stream {
  Value input;
  std::optional<MappingView> mapping_view;
  std::vector<StreamStage> stages;
  std::optional<size_t> progress_id;
  size_t unique_stages = 0;
  bool reverse_rows = false;
  ValueId reverse_iterator;
  bool TupleData() const {
    bool result = input.tuple_data;
    for (const auto &stage : stages)
      if (stage.action == StreamStage::Action::Map)
        result = stage.attribute &&
                 (result || (stage.argument && stage.argument->tuple_data));
    return result;
  }
};

struct FilterScope {
  const Node &node;
  const State &lexical;
  const std::vector<std::string> &targets;
  size_t progress_id;
  bool items_rows;
  bool source_tuple;
  const Stream *stream = nullptr;
};

struct Loop {
  Value sequence;
  ValueId position;
  ValueId count;
  bool filtered = false;
  // Present only for an immediate range iterable, never a JSON range value.
  ValueId range_start;
  ValueId range_step;
  // Parsed once for a list, scoped to this loop invocation. A dynamic table
  // is valid only on the is_list arm.
  ValueId members;
  ValueId is_list;
  ValueId previous_raw;
  const FilterScope *filter_scope = nullptr;
  Value previous_value;
  bool may_have_packed_values = true;
  bool reverse_rows = false;
  std::optional<MappingView> mapping_view;
  ValueId packed_mapping;
  bool items_rows = false;
};

struct MemberTable {
  ValueId records;
  ValueId count;
  // If present, this condition guards use of a cached mapping's records.
  ValueId is_mapping;
};

// Restores lowering state when leaving a function or captured region.
template <typename T> class ScopedValue {
public:
  explicit ScopedValue(T &slot, T replacement = {})
      : slot_(slot), saved_(std::exchange(slot, std::move(replacement))) {}
  ScopedValue(const ScopedValue &) = delete;
  ScopedValue &operator=(const ScopedValue &) = delete;
  ~ScopedValue() { slot_ = std::move(saved_); }

private:
  T &slot_;
  T saved_;
};

class LoopScope {
public:
  LoopScope(std::vector<Loop> &stack, Loop iteration) : stack_(stack) {
    stack_.push_back(std::move(iteration));
  }
  LoopScope(const LoopScope &) = delete;
  LoopScope &operator=(const LoopScope &) = delete;
  ~LoopScope() { stack_.pop_back(); }

private:
  std::vector<Loop> &stack_;
};

// A lowering pass owns these summaries for the lifetime of one immutable AST.
class MacroRootObservations {
public:
  void Add(const std::string &name, std::set<std::string> roots);
  bool Observes(const std::string &name, const std::string &root,
                const std::map<std::string, std::set<std::string>> &calls);

private:
  std::map<std::string, std::set<std::string>> direct_;
  std::map<std::pair<std::string, std::string>, bool> reachable_;
};

enum class LoweringProduct { Renderer, IntegerPair, Recipe, CompactDecision };

class Lowering {
public:
  Lowering(std::string_view source, Diagnostic *diagnostic,
           LoweringProduct product = LoweringProduct::Renderer,
           std::string_view symbol_suffix = {},
           std::string_view entrypoint = {},
           std::string_view symbol_prefix = {},
           const NamedInputs *inputs = nullptr,
           const DecisionProgram *decisions = nullptr)
      : source_(source), diagnostic_(diagnostic),
        selector_(product == LoweringProduct::IntegerPair ||
                  product == LoweringProduct::CompactDecision),
        product_(product), symbol_suffix_(symbol_suffix),
        pair_entrypoint_(entrypoint), pair_symbol_prefix_(symbol_prefix),
        inputs_(inputs), decisions_(decisions) {}

  bool Run(const Template &ast, GeneratedTemplate *out,
           const MacroAnalysis *source_macros = nullptr);

private:
  void EmitCompactDecision(State &state);
  void RecordExternal(const std::string &name);
  void RecordProtected(const std::string &name);
  void UseExternal(const Value &value);
  Value External(const std::string &name, bool used, size_t offset);
  bool ValidateInputs();
  const NamedInput *FindInput(const std::string &name) const;
  void BindInput(const NamedInput &input, ValueId value, ValueId present = {});
  void BindInputs(FunctionBuilder &function);
  ValueId BufferPresent(ValueId buffer);
  Value ProjectedValue(const std::string &field);
  bool ProjectedRoot(const Expr &expr) const;

  std::string EntryPoint() const;
  std::string SymbolPrefix() const;
  ValueId Fresh();
  void Line(LoomText line);
  // Lower each arm once before choosing its namespace result signature.
  template <typename Emit>
  LoomBlock CaptureBranch(Emit emit, bool live = true) {
    LoomBlock branch;
    ScopedValue body(body_, &branch);
    ScopedValue lookups(nested_lookups_, nested_lookups_);
    ScopedValue member_tables(member_tables_, member_tables_);
    ScopedValue boxes(integer_boxes_, integer_boxes_);
    if (live || dormant_branch_) {
      emit();
    } else {
      LoomModuleBuilder literals;
      ScopedValue validation(validation_literals_, &literals);
      ScopedValue dormant(dormant_branch_, true);
      ScopedValue operands(function_operands_, function_operands_);
      emit();
    }
    return branch;
  }
  template <typename Yes, typename No>
  void SelectOperands(ValueId condition, std::vector<ValueBinding> results,
                      Yes yes_fn, No no_fn) {
    auto yes = CaptureBranch(yes_fn);
    auto no = CaptureBranch(no_fn);
    body_->Emit(
        IfRegion{condition, std::move(results), std::move(yes), std::move(no)});
  }
  void Fail(size_t offset, const std::string &message);
  void BeginFunctionOperands();
  void OperandLine(LoomText line);
  ValueId I64(int64_t value);
  ValueId Tag(ValueTag tag) { return I64(static_cast<int64_t>(tag)); }
  ValueId Bool(bool value);
  std::optional<bool> ConstantBool(ValueId value) const;
  std::optional<int64_t> ConstantInteger(ValueId value) const;
  std::optional<int64_t> ConstantIntegral(const Value &value) const;
  std::optional<double> ConstantFloatingOperand(const Value &value) const;
  std::optional<std::string_view> ConstantText(ValueId value) const;
  std::optional<bool> ConstantTruth(const Value &value) const;
  ValueId Literal(std::string_view bytes);
  Value Undefined();
  Value String(std::string_view text);
  Value Boolean(ValueId condition);
  Value Integer(ValueId scalar);
  Value IntegerLiteral(std::string_view text);
  std::string FloatingSpelling(std::string_view text, size_t offset);
  Value FloatingLiteral(std::string_view text, size_t offset);
  ValueId Call(const std::string &name, const std::vector<ValueId> &arguments,
               const std::vector<std::string> &types,
               const std::string &result_type,
               const std::vector<std::string> &argument_names = {});
  ValueId TextEqual(ValueId left, ValueId right);
  Value Pair(const std::string &name, const std::vector<ValueId> &arguments,
             const std::vector<std::string> &types);
  void SetKnownResultKind(Value &value, KnownKind known);
  static std::string Join(const std::vector<std::string> &values);
  static LoomText Join(const std::vector<ValueId> &values);
  static std::vector<ValueBinding>
  Bindings(const std::vector<ValueId> &values,
           const std::vector<std::string> &types);
  void Declare(const std::string &name, const std::vector<std::string> &types,
               const std::vector<std::string> &results);
  ValueId Data(const Value &value);
  ValueId Truth(Value value);
  ValueId ToString(Value value);
  ValueId ToInteger(Value value);
  ValueId Concat(ValueId left, ValueId right);
  static bool NativeOutput(const std::vector<Node> &nodes, bool pairs);
  static bool TextOutput(const State &state);
  void OutputValues(const State &state, std::vector<ValueId> *values,
                    std::vector<std::string> *types);
  void EmitYield(const std::vector<ValueId> &values,
                 const std::vector<std::string> &types);
  void SetOutput(State &state, BufferBuilder output);
  BufferBuilder EmptyBuffer();
  void StartOutput(State &state);
  ValueId OffsetAsI64(ValueId offset);
  ValueId BufferLength(ValueId buffer);
  BufferBuilder BufferCall(const std::string &name,
                           const std::vector<ValueId> &arguments,
                           const std::vector<std::string> &types);
  BufferBuilder AppendBuffer(const BufferBuilder &output, ValueId piece);
  ValueId FinishBuffer(const BufferBuilder &output);
  void FlushOutput(State &state);
  void AppendOutput(State &state, ValueId piece);
  ValueId Compare(const std::string &predicate, ValueId a, ValueId b);
  ValueId Not(ValueId condition);
  ValueId Or(ValueId left, ValueId right);
  Value Get(Value subject, ValueId key, bool used = true);
  ValueId Contains(Value container, Value item);
  MemberTable ReadMembers(ValueId data);
  MemberTable MappingMembers(const Value &subject, ValueId data);
  static Value TupleResult(Value result, const Value &source);
  void Require(ValueId condition, ValueId diagnostic);
  static bool Reserved(const std::string &name);
  void GatherModule(const std::vector<Node> &nodes);
  void Calls(const Expr &expr, std::set<std::string> *calls);
  void ReferencedNames(const Expr &expr, std::set<std::string> *names);
  static bool ClosedRootExpression(const Expr &expr, const std::string &root,
                                   bool constructed);
  static bool LoopBindsRoot(const Node &node, const std::string &root);
  static bool ClosedRootNodes(const std::vector<Node> &nodes,
                              const std::string &root, const Node *constructor,
                              bool *constructed);
  static void LocalConstructors(
      const std::vector<Node> &nodes,
      std::map<std::string, std::vector<const Node *>> *constructors);
  static std::set<std::string> ClosedLocalRoots(const Node &macro);
  bool AnalyzeBindings(const Template &, const MacroAnalysis *);
  void SummarizeMacroObservations();
  bool RegionCallsSafe(const Expr &expr, const std::string &root);
  bool RegionCallsSafe(const std::vector<Node> &nodes, const std::string &root);
  struct ClosedRegion {
    const Node *owner;
    const Node *constructor;
    bool yes;
    bool demoted = false;
  };
  static void RegionCandidates(
      const std::vector<Node> &nodes,
      std::map<std::string, std::vector<ClosedRegion>> *candidates);
  bool ClosedRegionFrame(const std::vector<Node> &nodes,
                         const std::string &root,
                         const std::vector<ClosedRegion> &regions,
                         bool *crossed, size_t *remaining, bool module_frame);
  void DiscoverClosedRegions(const std::vector<Node> &nodes,
                             const std::vector<std::string> &parameters = {});
  void ReferencedNames(const std::vector<Node> &nodes,
                       std::set<std::string> *names,
                       std::set<std::string> *writes,
                       std::set<size_t> *local_namespaces,
                       const std::set<std::string> &excluded = {},
                       bool region_exclusions = true);
  void AnalyzeCaptures(const std::string &name);
  void CloseCaptures();
  static State NamespaceSubset(const State &state, const std::set<size_t> &ids);
  static bool Constructor(const Node &node);
  size_t NamespaceId(const Node &node) const;
  void GatherNamespaceIds(const std::vector<Node> &nodes);
  void GatherNamespaceFields(const std::vector<Node> &nodes);
  void Prebind(const std::vector<Node> &nodes, State &state);
  void ResetLoopNamespaces(const std::vector<Node> &nodes, State &state);
  void NamespaceValues(const State &state, std::vector<ValueId> *values,
                       std::vector<std::string> *types);
  State NamespaceResults(const State &state, std::vector<ValueId> *values,
                         std::vector<std::string> *types);
  static std::set<size_t> ChangedNamespaces(const State &incoming,
                                            const State &yes, const State &no);
  void MergeNamespaces(State &state, State result, const State &yes,
                       const State &no);
  static std::set<size_t>
  ChangedLoopProgress(const State &incoming, const State &yes, const State &no);
  static void LoopProgressValues(const LoopProgressMap &progress,
                                 const std::set<size_t> &ids,
                                 std::vector<ValueId> *values,
                                 std::vector<std::string> *types);
  LoopProgressMap LoopProgressResults(const LoopProgressMap &layout,
                                      const std::set<size_t> &ids,
                                      std::vector<ValueId> *values,
                                      std::vector<std::string> *types);
  static void MergeLoopProgress(State &state, const LoopProgressMap &results);
  static void LoopProgressHeader(const LoopProgressMap &incoming,
                                 const LoopProgressMap &initial,
                                 const std::set<size_t> &carried,
                                 std::vector<LoopArgument> *header);
  template <typename Yes, typename No>
  void SelectBranches(ValueId condition, State &state,
                      std::vector<ValueId> outputs,
                      const std::vector<std::string> &value_types, Yes yes_fn,
                      No no_fn) {
    State yes = state, no = state;
    std::vector<ValueId> a, b;
    auto yes_body = CaptureBranch([&] { a = yes_fn(yes); });
    auto no_body = CaptureBranch([&] { b = no_fn(no); });
    const auto changed = ChangedNamespaces(state, yes, no);
    const auto advanced = ChangedLoopProgress(state, yes, no);
    auto types = value_types;
    auto merged =
        NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
    const auto progress =
        LoopProgressResults(state.loop_progress, advanced, &outputs, &types);
    const auto yield = [&](LoomBlock &block, const State &branch,
                           std::vector<ValueId> values) {
      ScopedValue current(body_, &block);
      ScopedValue boxes(integer_boxes_, integer_boxes_);
      auto arm_types = value_types;
      NamespaceValues(NamespaceSubset(branch, changed), &values, &arm_types);
      LoopProgressValues(branch.loop_progress, advanced, &values, &arm_types);
      EmitYield(values, arm_types);
    };
    yield(yes_body, yes, std::move(a));
    yield(no_body, no, std::move(b));
    body_->Emit(IfRegion{condition, Bindings(outputs, types),
                         std::move(yes_body), std::move(no_body)});
    MergeNamespaces(state, std::move(merged), yes, no);
    MergeLoopProgress(state, progress);
  }
  // Both arms are always lowered for diagnostics. Keep only the executable
  // arm's operations and state when the predicate is known.
  template <typename T, typename Yes, typename No>
  std::pair<T, T> FoldBranches(bool take_yes, State &state, Yes yes_fn,
                               No no_fn) {
    State yes = state, no = state;
    T a, b;
    auto yes_body = CaptureBranch([&] { a = yes_fn(yes); }, take_yes);
    auto no_body = CaptureBranch([&] { b = no_fn(no); }, !take_yes);
    body_->Append(take_yes ? std::move(yes_body) : std::move(no_body));
    state = take_yes ? std::move(yes) : std::move(no);
    return {std::move(a), std::move(b)};
  }
  template <typename Yes, typename No>
  ValueId SelectPredicate(ValueId condition, State &state, Yes yes_fn,
                          No no_fn) {
    if (const auto choice = ConstantBool(condition)) {
      const auto [a, b] = FoldBranches<ValueId>(*choice, state, yes_fn, no_fn);
      return *choice ? a : b;
    }
    const auto result = Fresh();
    SelectBranches(
        condition, state, {result}, {"i1"},
        [&](State &yes) { return std::vector<ValueId>{yes_fn(yes)}; },
        [&](State &no) { return std::vector<ValueId>{no_fn(no)}; });
    return result;
  }
  template <typename Yes, typename No>
  Value SelectValue(ValueId condition, State &state, Yes yes_fn, No no_fn) {
    if (const auto choice = ConstantBool(condition)) {
      const auto [a, b] = FoldBranches<Value>(*choice, state, yes_fn, no_fn);
      auto result = *choice ? a : b;
      result.tuple_data = a.tuple_data || b.tuple_data;
      return result;
    }
    Value result{Fresh(), Fresh()};
    Value a, b;
    SelectBranches(
        condition, state, {result.data, result.kind}, {"buffer", "i64"},
        [&](State &yes) {
          a = yes_fn(yes);
          return std::vector<ValueId>{Data(a), a.kind};
        },
        [&](State &no) {
          b = no_fn(no);
          return std::vector<ValueId>{Data(b), b.kind};
        });
    result.known = MergeKind(a, b);
    result.tuple_data = a.tuple_data || b.tuple_data;
    return result;
  }
  Value NamespaceField(const std::string &name, const std::string &field,
                       State &state);
  Value Name(const std::string &name, State &state, size_t offset,
             bool used = true);

  Value Choice(ValueId condition, const Expr &yes, const Expr &no,
               State &state);

  ValueId Condition(const Expr &expr, State &state);

  Value Expression(const Expr &expr, State &state);
  Value CompareOperands(std::string_view operation, Value left, Value right);
  ValueId CompareChainTail(const Expr &expr, size_t index, Value left,
                           State &state);

  Loop PrepareIterable(Value input);
  Value LoopRow(const Loop &loop, ValueId ordinal);
  ValueId LoopHasPending(const LoopProgress &progress);
  ValueId PendingOrdinal(const LoopProgress &progress);
  Value PendingLoopRow(const Loop &loop, const LoopProgress &progress,
                       ValueId ordinal);
  void EnsureFilteredRows(const Loop &loop, State &state, bool all);
  Value ItemsTuple(Value row);
  void BindLoopRow(const std::vector<std::string> &targets, bool items_rows,
                   Value row, State &state);

  Value LoopAttribute(const Expr &expr, State &);

  Value Test(const Expr &expr, State &state);

  Value ApplyTest(std::string_view name, Value subject, const Value *argument,
                  size_t offset, State &state);

  static std::optional<MappingView> GetMappingView(const Expr &expr);
  Value MappingViewSubject(const Expr &expr, State &state);
  ValueId MappingViewContains(const Expr &expr, MappingView mode, Value item,
                              State &state);
  static bool IsStreamProducer(const Expr &expr);
  bool PrepareStream(const Expr &expr, State &state, Stream *out,
                     bool allow_pair_items = false);
  Loop BeginStream(const Stream &stream, State &state);
  std::set<size_t> InitializeSeenKeys(const Stream &stream,
                                      LoopProgressMap &progress);
  std::pair<Value, ValueId> ApplyStream(const Stream &stream, size_t index,
                                        Value row, State &state);
  Value First(const Expr &expr, State &state);
  std::vector<ValueId>
  DrainStream(const Stream &stream, State &state, std::vector<ValueId> initial,
              const std::vector<std::string> &types,
              const std::function<std::vector<ValueId>(
                  Value, const std::vector<ValueId> &, State &)> &accept);
  Value JoinStream(const Expr &expr, State &state);
  Value ListStream(const Expr &expr, State &state);
  Value Extreme(const Expr &expr, State &state, const Stream &stream);
  Value MaterializeStream(const Stream &stream, State &state);

  Value Filter(const Expr &expr, State &state);

  Value Replace(const Value &subject, const std::vector<Value> &arguments,
                bool method);

  std::string MacroIdentity(const std::set<std::string> &reachable) const;

  SymbolRef MacroSymbol(const std::string &name);
  bool InlineMacro(const std::string &name) const;
  Value MacroCall(const Expr &expr, State &state);
  void EmitMacro(const Node &macro);
  void EmitMacroFragment();
  Value FormatLiteral(const Expr &expr, const std::vector<Value> &args);
  Value Function(const Expr &expr, State &state);
  Value DictSequence(const Expr &expr, State &state);

  static bool AppendIntegerJson(std::string_view text, bool negate,
                                std::string &json);
  bool AppendLiteralJson(const Expr &expr, std::string &json, bool &tuple_data);

  Value Collection(const Expr &expr, State &state);

  static void Assigned(const std::vector<Node> &nodes,
                       std::set<std::string> *names);

  void EmitIf(const Node &node, State &state);

  void EmitIf(const Node &node, const std::vector<Node> &otherwise,
              ValueId condition, State &state);

  void Yield(State &state, const std::map<std::string, Value> &locals,
             const std::vector<std::string> &types,
             const std::set<size_t> &changed, const std::set<size_t> &advanced);

  std::set<size_t> LoopMutations(const Node &node, const State &state) const;

  void EmitLoop(const Node &node, State &state);

  bool PairOutput(const State &state) const;

  void EmitNodes(const std::vector<Node> &nodes, State &state);

  std::string_view source_;
  Diagnostic *diagnostic_ = nullptr;
  bool selector_ = false;
  LoweringProduct product_ = LoweringProduct::Renderer;
  std::string symbol_suffix_;
  std::string pair_entrypoint_;
  std::string pair_symbol_prefix_;
  const NamedInputs *inputs_ = nullptr;
  std::map<std::string, Value> projected_fields_;
  const DecisionProgram *decisions_ = nullptr;
  std::vector<std::pair<const Expr *, ValueId>> decision_facts_;
  bool failed_ = false;
  bool uses_casing_ = false;
  bool entrypoint_dynamic_collections_ = false;
  bool uses_arithmetic_ = false;
  bool uses_collections_ = false;
  size_t next_filter_scope_ = 0;
  struct FunctionFrame {
    Value environment;
    std::map<std::string, Value> workers;
    std::vector<Loop> loops;
    std::optional<std::string> macro;
  } frame_;
  LoomModuleBuilder module_;
  LoomModuleBuilder macro_module_;
  FunctionBuilder *function_ = nullptr;
  LoomBlock *body_ = nullptr;
  std::map<const Node *, size_t> namespace_ids_;
  std::vector<const Node *> namespace_nodes_;
  std::map<size_t, std::set<std::string>> namespace_fields_;
  std::map<const Node *, std::set<size_t>> namespace_field_writes_;
  std::map<std::string, const Node *> macros_;
  std::map<std::string, std::set<std::string>> macro_calls_;
  std::map<std::string, size_t> macro_call_sites_;
  MacroRootObservations macro_observations_;
  struct MacroCaptures {
    std::set<std::string> values, closed_local_roots, workers;
    std::set<size_t> namespaces, effects, local_namespaces;
    bool may_write = false;
  };
  std::map<std::string, MacroCaptures> macro_captures_;
  std::set<std::string> module_names_;
  std::map<std::string, size_t> module_bindings_;
  std::map<std::string, size_t> ambiguous_module_namespaces_;
  std::set<const Node *> closed_region_constructors_;
  std::set<const Node *> closed_region_demotions_;
  std::map<const Node *,
           std::pair<std::set<std::string>, std::set<std::string>>>
      closed_region_roots_;
  bool canonical_macros_ = false;
  bool dormant_branch_ = false;
  LoomModuleBuilder *validation_literals_ = nullptr;
  std::map<std::optional<std::string>, std::set<std::string>>
      emitted_macro_calls_;
  std::set<std::string> called_macros_, external_bindings_, protected_bindings_;
  std::map<std::string, std::set<std::string>> macro_external_bindings_,
      macro_protected_bindings_;
  std::map<ValueId, std::string> external_values_;
  // Direct inputs carry native JSON tags. Binding-discovery provenance may
  // survive a conditional that merged an input with a typed collection.
  std::set<ValueId> json_input_values_;
  const Expr *items_expression_ = nullptr;
  std::map<std::tuple<ValueId, ValueId, ValueId>, Value> nested_lookups_;
  std::map<std::pair<ValueId, ValueId>, MemberTable> member_tables_;
  std::map<std::pair<ValueId, ValueId>, ValueId> integer_boxes_;
  struct FunctionOperands {
    ValueId require_true, require_false;
    std::map<int64_t, ValueId> integers;
    std::map<ValueId, int64_t> integer_constants;
    std::map<bool, ValueId> booleans;
    std::map<std::string, ValueId> literals;
    std::map<ValueId, std::string_view> literal_text;
  } function_operands_;
};

} // namespace hrx::jinja::internal

#endif // LOOM_PORT_LIB_JINJA_LOWERING_CONTEXT_H_
