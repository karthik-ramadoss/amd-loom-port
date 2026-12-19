// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"
#include "lib/jinja/ast_tools.h"

#include <algorithm>
#include <iterator>

namespace hrx::jinja::internal {

Loop Lowering::PrepareIterable(Value input) {
  Loop result;
  result.may_have_packed_values = !json_input_values_.count(input.data);
  if (input.known == KnownKind::List) {
    result.sequence = input;
    const auto table = ReadMembers(Data(result.sequence));
    result.members = table.records;
    result.count = table.count;
  } else if (input.known == KnownKind::String) {
    result.sequence = input;
    result.count =
        Call("jinja.string_length", {Data(input)}, {"buffer"}, "i64");
  } else {
    result.sequence = TupleResult(
        Pair("jinja.iteration", {Data(input), input.kind}, {"buffer", "i64"}),
        input);
    result.is_list = Compare("eq", result.sequence.kind, Tag(ValueTag::List));
    result.members = Fresh();
    result.count = Fresh();
    SelectOperands(
        result.is_list, {{result.members, "buffer"}, {result.count, "i64"}},
        [&] {
          const auto table = ReadMembers(Data(result.sequence));
          EmitYield({table.records, table.count}, {"buffer", "i64"});
        },
        [&] {
          const auto length =
              Call("jinja.iteration_string_length",
                   {Data(result.sequence), result.sequence.kind},
                   {"buffer", "i64"}, "i64");
          EmitYield({Literal(""), length}, {"buffer", "i64"});
        });
  }
  return result;
}

Value Lowering::LoopRow(const Loop &loop, ValueId ordinal) {
  if (loop.reverse_rows) {
    const auto remaining = Fresh(), reversed = Fresh();
    Line(remaining + " = scalar.subi " + loop.count + ", " + ordinal +
         " : i64");
    Line(reversed + " = scalar.subi " + remaining + ", " + I64(1) + " : i64");
    ordinal = reversed;
  }
  if (loop.mapping_view)
    return Pair("jinja.mapping_view_row",
                {Data(loop.sequence), loop.members, loop.count, ordinal,
                 loop.packed_mapping,
                 Bool(*loop.mapping_view == MappingView::Values)},
                {"buffer", "buffer", "i64", "i64", "i1", "i1"});
  if (!loop.range_start.empty())
    return Integer(Call("jinja.range_at",
                        {loop.range_start, loop.range_step, ordinal},
                        {"i64", "i64", "i64"}, "i64"));
  if (!loop.members.empty() && loop.is_list.empty())
    return TupleResult(
        Pair("jinja.member",
             {Data(loop.sequence), loop.members, loop.count, ordinal},
             {"buffer", "buffer", "i64", "i64"}),
        loop.sequence);
  const auto data = Data(loop.sequence);
  const auto string_row = [&] {
    return Call("jinja.string_at", {data, ordinal}, {"buffer", "i64"},
                "buffer");
  };
  if (loop.members.empty())
    return TupleResult({string_row(), Tag(ValueTag::String), KnownKind::String},
                       loop.sequence);
  const Value result{Fresh(), Fresh()};
  SelectOperands(
      loop.is_list, {{result.data, "buffer"}, {result.kind, "i64"}},
      [&] {
        const auto row =
            Pair("jinja.member", {data, loop.members, loop.count, ordinal},
                 {"buffer", "buffer", "i64", "i64"});
        EmitYield({row.data, row.kind}, {"buffer", "i64"});
      },
      [&] {
        if (!loop.may_have_packed_values) {
          EmitYield({string_row(), Tag(ValueTag::String)}, {"buffer", "i64"});
          return;
        }
        const auto row = Pair("jinja.iteration_index",
                              {data, loop.sequence.kind, loop.count, ordinal},
                              {"buffer", "i64", "i64", "i64"});
        EmitYield({row.data, row.kind}, {"buffer", "i64"});
      });
  return TupleResult(result, loop.sequence);
}

Value Lowering::LoopAttribute(const Expr &expr, State &state) {
  const auto loop = frame_.loops.back();
  const auto row_value = [&](Value row) {
    return loop.items_rows ? ItemsTuple(row) : row;
  };
  const bool total = expr.text == "length" || expr.text == "revindex" ||
                     expr.text == "revindex0";
  const bool peek = expr.text == "last" || expr.text == "nextitem";
  if (loop.filtered && (total || peek)) {
    if (!loop.filter_scope) {
      Fail(expr.offset, "missing filtered-loop lookahead frame");
      return Undefined();
    }
    EnsureFilteredRows(loop, state, total);
    const auto progress =
        state.loop_progress.at(loop.filter_scope->progress_id);
    if (peek) {
      const auto available = LoopHasPending(progress);
      if (expr.text == "last")
        return Boolean(Not(available));
      return row_value(TupleResult(
          SelectValue(
              available, state,
              [&](State &) {
                return PendingLoopRow(loop, progress, PendingOrdinal(progress));
              },
              [&](State &) { return Undefined(); }),
          loop.sequence));
    }
    const auto bytes = Fresh(), bytes64 = Fresh(), remaining = Fresh();
    Line(bytes + " = index.sub " + progress.pending.used + ", " +
         progress.head + " : offset");
    Line(bytes64 + " = index.cast " + bytes + " : offset to i64");
    Line(remaining + " = scalar.divui " + bytes64 + ", " + I64(8) + " : i64");
    if (expr.text == "revindex0")
      return Integer(remaining);
    const auto including_current = Fresh();
    Line(including_current + " = scalar.addi " + remaining + ", " + I64(1) +
         " : i64");
    if (expr.text == "revindex")
      return Integer(including_current);
    const auto length = Fresh();
    Line(length + " = scalar.addi " + including_current + ", " + loop.position +
         " : i64");
    return Integer(length);
  }
  if (expr.text == "index0")
    return Integer(loop.position);
  if (expr.text == "index") {
    const auto one = I64(1), next = Fresh();
    Line(next + " = scalar.addi " + loop.position + ", " + one + " : i64");
    return Integer(next);
  }
  if (expr.text == "first")
    return Boolean(Compare("eq", loop.position, I64(0)));
  if (expr.text == "length")
    return Integer(loop.count);
  if (expr.text == "revindex" || expr.text == "revindex0") {
    const auto reverse = Fresh();
    Line(reverse + " = scalar.subi " + loop.count + ", " + loop.position +
         " : i64");
    if (expr.text == "revindex")
      return Integer(reverse);
    const auto previous = Fresh(), one = I64(1);
    Line(previous + " = scalar.subi " + reverse + ", " + one + " : i64");
    return Integer(previous);
  }
  const auto one = I64(1), next = Fresh();
  Line(next + " = scalar.addi " + loop.position + ", " + one + " : i64");
  if (expr.text == "last")
    return Boolean(Compare("eq", next, loop.count));
  if (expr.text == "previtem" && !loop.previous_value.data.empty())
    return row_value(loop.previous_value);
  if (expr.text == "previtem" || expr.text == "nextitem") {
    auto position = loop.previous_raw;
    if (!loop.filtered) {
      position = Fresh();
      Line(position + " = scalar." +
           (expr.text == "previtem" ? "subi " : "addi ") + loop.position +
           ", " + one + " : i64");
    }
    const auto exists = expr.text == "previtem"
                            ? Compare("sgt", loop.position, I64(0))
                            : Compare("slt", position, loop.count);
    Value result{Fresh(), Fresh()};
    auto yes = CaptureBranch([&] {
      const auto value = LoopRow(loop, position);
      EmitYield({Data(value), value.kind}, {"buffer", "i64"});
    });
    auto no = CaptureBranch([&] {
      const auto absent = Undefined();
      EmitYield({Data(absent), absent.kind}, {"buffer", "i64"});
    });
    body_->Emit(IfRegion{exists,
                         {{result.data, "buffer"}, {result.kind, "i64"}},
                         std::move(yes),
                         std::move(no)});
    result.tuple_data = loop.sequence.tuple_data;
    return row_value(result);
  }
  Fail(expr.offset, "unsupported loop attribute: " + expr.text);
  return Undefined();
}

std::optional<MappingView> Lowering::GetMappingView(const Expr &expr) {
  if (expr.kind != Expr::Kind::Call || expr.args.empty())
    return std::nullopt;
  const auto &callee = expr.args[0];
  if (callee.kind != Expr::Kind::GetAttr || callee.args.empty())
    return std::nullopt;
  if (callee.text == "keys")
    return MappingView::Keys;
  if (callee.text == "values")
    return MappingView::Values;
  return std::nullopt;
}

Value Lowering::MappingViewSubject(const Expr &expr, State &state) {
  if (expr.args.size() != 1) {
    Fail(expr.offset, "mapping views accept no arguments");
    return Undefined();
  }
  const auto mapping = Expression(expr.args[0].args[0], state);
  const auto raw = Compare("eq", mapping.kind, Tag(ValueTag::Mapping));
  const auto packed = Compare("eq", mapping.kind, Tag(ValueTag::PackedMapping));
  Require(Or(raw, packed), Literal("mapping view requires a mapping"));
  return mapping;
}

ValueId Lowering::MappingViewContains(const Expr &expr, MappingView mode,
                                      Value item, State &state) {
  const auto mapping = MappingViewSubject(expr, state);
  uses_arithmetic_ |= !dormant_branch_;
  if (mode == MappingView::Keys) {
    Declare("jinja.validate_key_hashability", {"buffer", "i64"}, {});
    Line("func.call " + SymbolRef{"jinja.validate_key_hashability"} + "(" +
         Data(item) + ", " + item.kind + ") : (buffer, i64)");
    return Contains(mapping, item);
  }
  return Call("jinja.mapping_values_contain",
              {Data(mapping), mapping.kind, Data(item), item.kind},
              {"buffer", "i64", "buffer", "i64"}, "i1");
}

bool Lowering::IsStreamProducer(const Expr &expr) {
  return GetMappingView(expr).has_value() ||
         (expr.kind == Expr::Kind::Filter &&
          (expr.text == "map" || expr.text == "select" ||
           expr.text == "reject" || expr.text == "selectattr" ||
           expr.text == "rejectattr" || expr.text == "reverse" ||
           expr.text == "unique"));
}

static std::optional<int64_t> UnaryMapMode(std::string_view filter) {
  constexpr std::string_view names[]{"upper", "lower", "trim", "string",
                                     "float", "abs",   "int"};
  const auto found = std::find(std::begin(names), std::end(names), filter);
  if (found == std::end(names))
    return std::nullopt;
  return found - std::begin(names) + 1;
}

bool Lowering::PrepareStream(const Expr &expr, State &state, Stream *out,
                             bool allow_pair_items) {
  if (const auto mode = GetMappingView(expr)) {
    out->mapping_view = mode;
    out->input = MappingViewSubject(expr, state);
    return !failed_;
  }
  if (!IsStreamProducer(expr)) {
    ScopedValue items(items_expression_,
                      allow_pair_items ? &expr : items_expression_);
    out->input = Expression(expr, state);
    return true;
  }
  if (expr.args.empty()) {
    Fail(expr.offset, "collection filter needs a subject");
    return false;
  }
  if (expr.text == "reverse") {
    if (expr.args.size() != 1) {
      Fail(expr.offset, "reverse accepts no arguments");
      return false;
    }
    Stream upstream;
    if (!PrepareStream(expr.args[0], state, &upstream, allow_pair_items))
      return false;
    // A native sequence can be traversed backward directly. A generator
    // must finish at this lexical filter position, before arguments to the
    // next outer filter can run.
    if (upstream.stages.empty()) {
      const auto kind = upstream.input.kind;
      const auto ordinary = Or(Compare("eq", kind, Tag(ValueTag::String)),
                               Compare("eq", kind, Tag(ValueTag::Undefined)));
      const auto json = Or(Compare("eq", kind, Tag(ValueTag::List)),
                           Compare("eq", kind, Tag(ValueTag::Mapping)));
      const auto packed = Compare("uge", kind, Tag(ValueTag::PackedList));
      Require(Or(Or(ordinary, json), packed),
              Literal("reverse argument must be iterable"));
      const auto already_iterator = upstream.reverse_iterator.empty()
                                        ? Bool(false)
                                        : upstream.reverse_iterator;
      // Reversing an iterator over a native counted source gives an ordinary
      // list. Its rows are immutable so the alternating ordinal view still
      // represents the exact contents without copying that source again.
      const auto not_string = Compare("ne", kind, Tag(ValueTag::String));
      const auto iterator = SelectPredicate(
          already_iterator, state, [&](State &) { return Bool(false); },
          [&](State &) { return not_string; });
      *out = std::move(upstream);
      out->reverse_rows = !out->reverse_rows;
      out->reverse_iterator = iterator;
    } else {
      out->input = MaterializeStream(upstream, state);
      out->reverse_rows = true;
      out->reverse_iterator = Bool(false);
    }
    return true;
  }
  if (!PrepareStream(expr.args[0], state, out, allow_pair_items))
    return false;

  if (expr.text == "unique") {
    const auto slots =
        FilterArgumentSlots(expr, {"case_sensitive", "attribute"});
    if (!slots) {
      Fail(expr.offset, "invalid or repeated unique option");
      return false;
    }
    StreamStage stage{StreamStage::Action::Unique,
                      {},
                      std::string("[]"),
                      Boolean(Bool(false)),
                      expr.offset};
    for (size_t i = 1; i < expr.args.size(); ++i) {
      if ((*slots)[i - 1] == 0) {
        stage.argument = Expression(expr.args[i], state);
      } else {
        stage.attribute = EncodeAttribute(expr.args[i], false);
        if (!stage.attribute) {
          Fail(expr.offset, "unique requires a literal attribute path");
          return false;
        }
      }
    }
    if (!out->progress_id)
      out->progress_id = next_filter_scope_++;
    stage.unique_stage = out->unique_stages++;
    out->stages.push_back(std::move(stage));
    return true;
  }
  const bool map = expr.text == "map";
  const bool reject = expr.text == "reject" || expr.text == "rejectattr";
  StreamStage stage{map      ? StreamStage::Action::Map
                    : reject ? StreamStage::Action::Reject
                             : StreamStage::Action::Select,
                    {},
                    {},
                    {},
                    expr.offset};
  if (map) {
    if (expr.args.size() == 2 && KeywordAt(expr, 1).empty() &&
        expr.args[1].kind == Expr::Kind::String) {
      stage.operation = expr.args[1].text;
      if (!UnaryMapMode(stage.operation)) {
        Fail(expr.offset, "unsupported unary map filter: " + stage.operation);
        return false;
      }
    } else {
      for (size_t i = 1; i < expr.args.size(); ++i) {
        const auto name = KeywordAt(expr, i);
        if (name == "attribute" && !stage.attribute) {
          stage.attribute = EncodeAttribute(expr.args[i], false);
          if (!stage.attribute) {
            Fail(expr.offset, "map requires a literal attribute path");
            return false;
          }
        } else if (name == "default" && !stage.argument) {
          stage.argument = Expression(expr.args[i], state);
        } else {
          Fail(expr.offset,
               "map requires a supported literal filter or attribute path");
          return false;
        }
      }
      if (!stage.attribute) {
        Fail(expr.offset, "map requires a literal attribute path");
        return false;
      }
    }
  } else {
    size_t position = 1;
    if (expr.text == "selectattr" || expr.text == "rejectattr") {
      if (position == expr.args.size() || !KeywordAt(expr, position).empty() ||
          !(stage.attribute = EncodeAttribute(expr.args[position], false))) {
        Fail(expr.offset, expr.text + " requires a literal attribute path");
        return false;
      }
      ++position;
    }
    if (position < expr.args.size()) {
      if (expr.args[position].kind != Expr::Kind::String ||
          !KeywordAt(expr, position).empty()) {
        Fail(expr.offset, expr.text + " requires a literal test name");
        return false;
      }
      stage.operation = expr.args[position++].text;
      const bool equality =
          stage.operation == "equalto" || stage.operation == "eq";
      const bool membership = stage.operation == "in";
      const bool divisible = stage.operation == "divisibleby";
      if (equality || membership || divisible) {
        const auto keyword = KeywordAt(expr, position);
        if (position + 1 != expr.args.size() ||
            (!keyword.empty() && !((membership && keyword == "seq") ||
                                   (divisible && keyword == "num")))) {
          Fail(expr.offset, "invalid arguments for test: " + stage.operation);
          return false;
        }
        stage.argument = Expression(expr.args[position++], state);
      }
      if (position != expr.args.size()) {
        Fail(expr.offset,
             "this test does not accept arguments: " + stage.operation);
        return false;
      }
    }
  }
  out->stages.push_back(std::move(stage));
  return true;
}

std::set<size_t> Lowering::InitializeSeenKeys(const Stream &stream,
                                              LoopProgressMap &progress) {
  if (!stream.progress_id)
    return {};
  const auto empty = EmptyBuffer();
  auto &entry = progress[*stream.progress_id];
  entry.seen_keys.assign(stream.unique_stages, {empty.buffer, empty, I64(0)});
  return {*stream.progress_id};
}

Loop Lowering::BeginStream(const Stream &stream, State &state) {
  const auto prepare = [&](Value value) {
    if (stream.mapping_view) {
      Loop loop;
      loop.sequence = value;
      loop.mapping_view = stream.mapping_view;
      loop.reverse_rows = stream.reverse_rows;
      loop.packed_mapping =
          Compare("eq", value.kind, Tag(ValueTag::PackedMapping));
      loop.members = Fresh();
      loop.count = Fresh();
      Declare("jinja.map_members", {"buffer", "i1"}, {"buffer", "i64"});
      Line(loop.members + ", " + loop.count + " = func.call " +
           SymbolRef{"jinja.map_members"} + "(" + Data(value) + ", " +
           loop.packed_mapping + ") : (buffer, i1) -> (buffer, i64)");
      return loop;
    }
    auto loop = PrepareIterable(value);
    loop.reverse_rows = stream.reverse_rows;
    return loop;
  };
  if (stream.stages.empty())
    return prepare(stream.input);
  // Each outer generator sees the inner generator object as truthy. It
  // prepares its attribute lookup before asking that inner object for a row.
  for (size_t i = stream.stages.size(); i > 1; --i) {
    const auto &attribute = stream.stages[i - 1].attribute;
    if (attribute && *attribute == "null")
      Require(Bool(false), Literal("invalid collection attribute path"));
  }
  const Value empty{Literal("[]"), Tag(ValueTag::List), KnownKind::List};
  const auto &first_stage = stream.stages.front();
  const auto &first = first_stage.attribute;
  if (first_stage.action == StreamStage::Action::Unique) {
    if (first && *first == "null")
      Require(Bool(false), Literal("invalid collection attribute path"));
    return prepare(stream.input);
  }
  if (first && *first == "null") {
    const auto subject_truth =
        stream.reverse_iterator.empty()
            ? Truth(stream.input)
            : SelectPredicate(
                  stream.reverse_iterator, state,
                  [&](State &) { return Bool(true); },
                  [&](State &) { return Truth(stream.input); });
    Require(Not(subject_truth), Literal("invalid collection attribute path"));
    return PrepareIterable(empty);
  }
  if (stream.mapping_view)
    return prepare(stream.input);
  // Sized iterables can go directly into the existing iteration setup. The
  // empty form needs no pulls. Jinja treats a falsy noniterable as empty here.
  const auto kind = stream.input.kind;
  const auto raw_collections = Or(Compare("eq", kind, Tag(ValueTag::List)),
                                  Compare("eq", kind, Tag(ValueTag::Mapping)));
  const auto packed_collections =
      Compare("uge", kind, Tag(ValueTag::PackedList));
  const auto iterable = Or(Or(raw_collections, packed_collections),
                           Compare("eq", kind, Tag(ValueTag::String)));
  const auto active = SelectPredicate(
      iterable, state, [&](State &) { return Bool(true); },
      [&](State &) { return Truth(stream.input); });
  const auto input = SelectValue(
      active, state, [&](State &) { return stream.input; },
      [&](State &) { return empty; });
  return prepare(input);
}

std::pair<Value, ValueId> Lowering::ApplyStream(const Stream &stream,
                                                size_t index, Value row,
                                                State &state) {
  if (index == stream.stages.size())
    return {row, Bool(true)};

  const auto &stage = stream.stages[index];
  const Value none{Literal(""), Tag(ValueTag::None), KnownKind::None};
  auto subject = row;
  if (stage.attribute && stage.action != StreamStage::Action::Unique) {
    uses_collections_ |= !dormant_branch_;
    const auto fallback = stage.action == StreamStage::Action::Map
                              ? stage.argument.value_or(none)
                              : none;
    subject = Pair("jinja.attribute_path",
                   {Data(row), row.kind, Literal(*stage.attribute),
                    Data(fallback), fallback.kind},
                   {"buffer", "i64", "buffer", "buffer", "i64"});
  }
  if (stage.action == StreamStage::Action::Map && stage.attribute)
    subject.tuple_data =
        row.tuple_data || (stage.argument && stage.argument->tuple_data);
  if (stage.action == StreamStage::Action::Map) {
    if (stage.operation == "int") {
      uses_arithmetic_ |= !dormant_branch_;
      const auto number = Tag(ValueTag::Number);
      subject = Pair(
          "jinja.int_filter",
          {Data(row), row.kind, Literal("0"), number, Literal("10"), number},
          {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
    } else if (stage.operation == "abs") {
      uses_arithmetic_ |= !dormant_branch_;
      subject = Pair("jinja.absolute_number", {Data(row), row.kind},
                     {"buffer", "i64"});
    } else if (!stage.attribute) {
      uses_collections_ |= !dormant_branch_;
      subject = Pair("jinja.map_item",
                     {Data(row), row.kind, I64(*UnaryMapMode(stage.operation)),
                      Literal(""), Data(none), none.kind},
                     {"buffer", "i64", "i64", "buffer", "buffer", "i64"});
    }
    return ApplyStream(stream, index + 1, subject, state);
  }

  ValueId condition;
  if (stage.action == StreamStage::Action::Unique) {
    uses_collections_ |= !dormant_branch_;
    uses_arithmetic_ |= !dormant_branch_;
    const auto extracted = Pair("jinja.collection_key",
                                {Data(row), row.kind, Literal(*stage.attribute),
                                 Truth(*stage.argument)},
                                {"buffer", "i64", "buffer", "i1"});
    const auto key = Pair("jinja.unique_canonical_key",
                          {Data(extracted), extracted.kind}, {"buffer", "i64"});
    auto &seen = state.loop_progress.at(*stream.progress_id)
                     .seen_keys[stage.unique_stage];
    const SeenKeys next{Fresh(), {Fresh(), Fresh()}, Fresh()};
    condition = Fresh();
    const std::vector<ValueId> arguments{seen.table,     seen.keys.buffer,
                                         seen.keys.used, seen.count,
                                         Data(key),      key.kind};
    const std::vector<std::string> types{"buffer", "buffer", "offset",
                                         "i64",    "buffer", "i64"};
    const std::vector<ValueId> results{next.table, next.keys.buffer,
                                       next.keys.used, next.count, condition};
    const std::vector<std::string> result_types{"buffer", "buffer", "offset",
                                                "i64", "i1"};
    Declare("jinja.unique_insert", types, result_types);
    Line(Join(results) + " = func.call " + SymbolRef{"jinja.unique_insert"} +
         "(" + Join(arguments) + ") : (" + Join(types) + ") -> (" +
         Join(result_types) + ")");
    seen = next;
  } else {
    condition =
        stage.operation.empty()
            ? Truth(subject)
            : Truth(ApplyTest(stage.operation, subject,
                              stage.argument ? &*stage.argument : nullptr,
                              stage.offset, state));
    if (stage.action == StreamStage::Action::Reject)
      condition = Not(condition);
  }
  Value result{Fresh(), Fresh()};
  const auto keep = Fresh();
  SelectBranches(
      condition, state, {result.data, result.kind, keep},
      {"buffer", "i64", "i1"},
      [&](State &branch) {
        auto [value, accepted] = ApplyStream(stream, index + 1, row, branch);
        result.tuple_data = value.tuple_data;
        return std::vector<ValueId>{Data(value), value.kind, accepted};
      },
      [&](State &) {
        const auto absent = Undefined();
        return std::vector<ValueId>{Data(absent), absent.kind, Bool(false)};
      });
  return {result, keep};
}

Value Lowering::First(const Expr &expr, State &state) {
  Stream stream;
  if (!PrepareStream(expr, state, &stream))
    return Undefined();
  const auto loop = BeginStream(stream, state);
  const auto initial = Undefined();
  std::vector<ValueId> inputs{Fresh(), Fresh(), Fresh(), Fresh()};
  std::vector<ValueId> outputs{Fresh(), Fresh(), Fresh(), Fresh()};
  std::vector<std::string> types{"i64", "buffer", "i64", "i1"};
  std::vector<LoopArgument> header{{inputs[0], I64(0), "i64"},
                                   {inputs[1], Data(initial), "buffer"},
                                   {inputs[2], initial.kind, "i64"},
                                   {inputs[3], Bool(false), "i1"}};
  State scan = state;
  const auto ids = InitializeSeenKeys(stream, scan.loop_progress);
  std::vector<std::string> output_types = types;
  const auto progress =
      LoopProgressResults(scan.loop_progress, ids, &inputs, &types);
  LoopProgressResults(scan.loop_progress, ids, &outputs, &output_types);
  LoopProgressHeader(progress, scan.loop_progress, ids, &header);
  MergeLoopProgress(scan, progress);
  const auto before = CaptureBranch([&] {
    const auto available = Compare("slt", inputs[0], loop.count);
    const auto more = Fresh();
    Line(more + " = scalar.andi " + available + ", " + Not(inputs[3]) +
         " : i1");
    Line("scf.condition " + more + ", " + Join(inputs) + " : i1, " +
         Join(types));
  });
  bool tuple_data = false;
  auto after = CaptureBranch([&] {
    auto [row, accepted] =
        ApplyStream(stream, 0, LoopRow(loop, inputs[0]), scan);
    tuple_data = row.tuple_data;
    const auto next = Fresh();
    Line(next + " = scalar.addi " + inputs[0] + ", " + I64(1) + " : i64");
    std::vector<ValueId> values{next, Data(row), row.kind, accepted};
    std::vector<std::string> value_types{"i64", "buffer", "i64", "i1"};
    LoopProgressValues(scan.loop_progress, ids, &values, &value_types);
    EmitYield(values, value_types);
  });
  body_->Emit(WhileRegion{std::move(header), Bindings(outputs, output_types),
                          before, std::move(after)});
  return {outputs[1], outputs[2], KnownKind::Unknown, tuple_data};
}

std::vector<ValueId> Lowering::DrainStream(
    const Stream &stream, State &state, std::vector<ValueId> initial,
    const std::vector<std::string> &types,
    const std::function<std::vector<ValueId>(
        Value, const std::vector<ValueId> &, State &)> &accept) {
  const auto loop = BeginStream(stream, state);
  const auto ordinal = Fresh();
  const auto end = Fresh();
  std::vector<ValueId> carried;
  std::vector<ValueId> updated;
  std::vector<ValueId> results;
  std::vector<LoopArgument> arguments{{ordinal, I64(0), "i64"}};
  for (size_t i = 0; i < types.size(); ++i) {
    carried.push_back(Fresh());
    updated.push_back(Fresh());
    results.push_back(Fresh());
    arguments.push_back({carried.back(), initial[i], types[i]});
  }
  auto loop_types = types;
  loop_types.insert(loop_types.begin(), "i64");
  auto input = carried;
  input.insert(input.begin(), ordinal);
  auto outputs = results;
  outputs.insert(outputs.begin(), end);
  State scan = state;
  const auto ids = InitializeSeenKeys(stream, scan.loop_progress);
  const auto basic_loop_types = loop_types;
  const auto progress =
      LoopProgressResults(scan.loop_progress, ids, &input, &loop_types);
  auto output_types = basic_loop_types;
  LoopProgressResults(scan.loop_progress, ids, &outputs, &output_types);
  LoopProgressHeader(progress, scan.loop_progress, ids, &arguments);
  MergeLoopProgress(scan, progress);
  auto before = CaptureBranch([&] {
    const auto more = Compare("slt", ordinal, loop.count);
    Line("scf.condition " + more + ", " + Join(input) + " : i1, " +
         Join(loop_types));
  });
  auto after = CaptureBranch([&] {
    const auto candidate = ApplyStream(stream, 0, LoopRow(loop, ordinal), scan);
    SelectBranches(
        candidate.second, scan, updated, types,
        [&](State &branch) { return accept(candidate.first, carried, branch); },
        [&](State &) { return carried; });
    const auto next = Fresh();
    Line(next + " = scalar.addi " + ordinal + ", " + I64(1) + " : i64");
    auto values = updated;
    values.insert(values.begin(), next);
    auto value_types = basic_loop_types;
    LoopProgressValues(scan.loop_progress, ids, &values, &value_types);
    EmitYield(values, value_types);
  });
  body_->Emit(WhileRegion{std::move(arguments), Bindings(outputs, output_types),
                          std::move(before), std::move(after)});
  return results;
}

Value Lowering::JoinStream(const Expr &expr, State &state) {
  if (expr.args.size() > 2 ||
      (expr.args.size() == 2 && !KeywordAt(expr, 1).empty() &&
       KeywordAt(expr, 1) != "d")) {
    Fail(expr.offset, "join supports only the delimiter argument");
    return Undefined();
  }
  Stream stream;
  if (!PrepareStream(expr.args[0], state, &stream))
    return Undefined();
  const auto delimiter = expr.args.size() == 2
                             ? ToString(Expression(expr.args[1], state))
                             : Literal("");
  const auto empty = EmptyBuffer();
  const auto result = DrainStream(
      stream, state, {empty.buffer, empty.used, Bool(true)},
      {"buffer", "offset", "i1"},
      [&](Value row, const std::vector<ValueId> &parts, State &) {
        const auto next =
            BufferCall("jinja.buf_append_delimited",
                       {parts[0], parts[1], delimiter, parts[2], ToString(row)},
                       {"buffer", "offset", "buffer", "i1", "buffer"});
        return std::vector<ValueId>{next.buffer, next.used, Bool(false)};
      });
  return {FinishBuffer({result[0], result[1]}), Tag(ValueTag::String),
          KnownKind::String};
}

Value Lowering::ListStream(const Expr &expr, State &state) {
  if (expr.args.size() != 1) {
    Fail(expr.offset, "list accepts no arguments");
    return Undefined();
  }
  Stream stream;
  if (!PrepareStream(expr.args[0], state, &stream))
    return Undefined();
  return MaterializeStream(stream, state);
}

Value Lowering::MaterializeStream(const Stream &stream, State &state) {
  const auto empty = EmptyBuffer();
  bool tuple_data = false;
  const auto result = DrainStream(
      stream, state, {empty.buffer, empty.used, empty.buffer, empty.used},
      {"buffer", "offset", "buffer", "offset"},
      [&](Value row, const std::vector<ValueId> &parts, State &) {
        tuple_data = row.tuple_data;
        const auto entries =
            BufferCall("jinja.loop_queue_push",
                       {parts[0], parts[1], OffsetAsI64(parts[3])},
                       {"buffer", "offset", "i64"});
        const auto rows = BufferCall("jinja.stream_row_append",
                                     {parts[2], parts[3], Data(row), row.kind},
                                     {"buffer", "offset", "buffer", "i64"});
        return std::vector<ValueId>{entries.buffer, entries.used, rows.buffer,
                                    rows.used};
      });
  return {Call("jinja.packed_finish", result,
               {"buffer", "offset", "buffer", "offset"}, "buffer"),
          Tag(ValueTag::PackedList), KnownKind::PackedList, tuple_data};
}

} // namespace hrx::jinja::internal
