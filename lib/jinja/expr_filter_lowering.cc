// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/source_template.h"

#include <algorithm>
#include <array>

namespace hrx::jinja::internal {

Value Lowering::Test(const Expr &expr, State &state) {
  if (expr.text == "sameas") {
    if (expr.args.size() != 2 ||
        (!KeywordAt(expr, 1).empty() && KeywordAt(expr, 1) != "other") ||
        (expr.args[1].kind != Expr::Kind::Boolean &&
         expr.args[1].kind != Expr::Kind::None)) {
      Fail(expr.offset, "unsupported value test: sameas");
      return Undefined();
    }
    // Only Python singletons have identity represented by the runtime tag.
    const auto &literal = expr.args[1];
    const auto test = literal.kind == Expr::Kind::None ? "none"
                      : literal.text == "true"         ? "true"
                                                       : "false";
    return ApplyTest(test, Expression(expr.args[0], state), nullptr,
                     expr.offset, state);
  }
  const bool equality = expr.text == "eq" || expr.text == "equalto";
  const bool membership = expr.text == "in";
  const bool divisible = expr.text == "divisibleby";
  if (equality || membership || divisible) {
    const auto keyword = KeywordAt(expr, 1);
    if (expr.args.size() != 2 ||
        (!keyword.empty() && !((membership && keyword == "seq") ||
                               (divisible && keyword == "num")))) {
      Fail(expr.offset, "invalid arguments for test: " + expr.text);
      return Undefined();
    }
    const auto subject = Expression(expr.args[0], state);
    const auto argument = Expression(expr.args[1], state);
    return ApplyTest(expr.text, subject, &argument, expr.offset, state);
  }
  if (expr.args.size() != 1) {
    Fail(expr.offset, "this test does not accept arguments: " + expr.text);
    return Undefined();
  }
  if (expr.args[0].kind == Expr::Kind::Name &&
      state.bindings.count(expr.args[0].text) &&
      (expr.text == "defined" || expr.text == "undefined")) {
    const auto &name = expr.args[0].text;
    const auto &object = state.namespaces.at(state.bindings.at(name));
    const auto fallback = Compare("ne", state.locals.at(name).kind,
                                  Tag(ValueTag::Undefined)),
               defined = Fresh();
    Line(defined + " = scalar.ori " + object.present + ", " + fallback +
         " : i1");
    return Boolean(expr.text == "defined" ? defined : Not(defined));
  }
  return ApplyTest(expr.text, Expression(expr.args[0], state), nullptr,
                   expr.offset, state);
}

Value Lowering::ApplyTest(std::string_view name, Value value,
                          const Value *argument, size_t offset, State &state) {
  if (argument) {
    if (name != "divisibleby")
      return CompareOperands(name == "in" ? "in" : "==", value, *argument);
    uses_arithmetic_ |= !dormant_branch_;
    return Boolean(
        Call("jinja.divisible",
             {Data(value), value.kind, Data(*argument), argument->kind},
             {"buffer", "i64", "buffer", "i64"}, "i1"));
  }
  if (name == "integer" || name == "float") {
    const bool integer_test = name == "integer";
    if (!value.native_integer.empty())
      return Boolean(integer_test ? (value.native_integer_present.empty()
                                         ? Bool(true)
                                         : value.native_integer_present)
                                  : Bool(false));
    if (value.known != KnownKind::Unknown)
      return Boolean(Bool(value.known == (integer_test ? KnownKind::Integer
                                                       : KnownKind::Floating)));
    const auto number = Compare("eq", value.kind, Tag(ValueTag::Number));
    return Boolean(SelectPredicate(
        number, state,
        [&](State &) {
          const auto integer =
              Call("jinja.is_integer", {Data(value)}, {"buffer"}, "i1");
          return integer_test ? integer : Not(integer);
        },
        [&](State &) { return Bool(false); }));
  }
  if (name == "even" || name == "odd") {
    uses_arithmetic_ |= !dormant_branch_;
    return Boolean(Call("jinja.number_parity",
                        {Data(value), value.kind, Bool(name == "odd")},
                        {"buffer", "i64", "i1"}, "i1"));
  }
  std::vector<ValueTag> kinds;
  if (name == "defined")
    return Boolean(value.known == KnownKind::Unknown
                       ? Compare("ne", value.kind, Tag(ValueTag::Undefined))
                       : Bool(value.known != KnownKind::Undefined));
  if (name == "undefined")
    kinds = {ValueTag::Undefined};
  else if (name == "none")
    kinds = {ValueTag::None};
  else if (name == "string")
    kinds = {ValueTag::String};
  else if (name == "mapping")
    kinds = {ValueTag::Mapping, ValueTag::PackedMapping};
  // Default Jinja Undefined supplies an empty iterator. The original Llama
  // tool-content branch consequently reaches tojson, which rejects Undefined.
  else if (name == "iterable" || name == "sequence")
    kinds = {ValueTag::String,   ValueTag::Mapping,    ValueTag::PackedMapping,
             ValueTag::List,     ValueTag::PackedList, ValueTag::PackedTuple,
             ValueTag::Undefined};
  else if (name == "number")
    kinds = {ValueTag::Number, ValueTag::True, ValueTag::False};
  else if (name == "boolean")
    kinds = {ValueTag::True, ValueTag::False};
  else if (name == "true")
    kinds = {ValueTag::True};
  else if (name == "false")
    kinds = {ValueTag::False};
  else {
    Fail(offset, "unsupported value test: " + std::string(name));
    return Undefined();
  }
  std::optional<ValueTag> known = ExactTag(value.known);
  if (value.known == KnownKind::Boolean) {
    if (const auto truth = ConstantBool(value.native_predicate))
      known = *truth ? ValueTag::True : ValueTag::False;
    else {
      const bool accepts_true =
          std::find(kinds.begin(), kinds.end(), ValueTag::True) != kinds.end();
      const bool accepts_false =
          std::find(kinds.begin(), kinds.end(), ValueTag::False) != kinds.end();
      if (accepts_true == accepts_false)
        return Boolean(Bool(accepts_true));
      return Boolean(
          Compare("eq", value.kind,
                  Tag(accepts_true ? ValueTag::True : ValueTag::False)));
    }
  }
  if (known)
    return Boolean(
        Bool(std::find(kinds.begin(), kinds.end(), *known) != kinds.end()));
  auto condition = Bool(false);
  for (ValueTag kind : kinds)
    condition = Or(condition, Compare("eq", value.kind, Tag(kind)));
  return Boolean(condition);
}

Value Lowering::Extreme(const Expr &expr, State &state, const Stream &stream) {
  const auto slots = FilterArgumentSlots(expr, {"case_sensitive", "attribute"});
  if (!slots) {
    Fail(expr.offset, "invalid or repeated " + expr.text + " option");
    return Undefined();
  }
  Value sensitive = Boolean(Bool(false));
  std::string attribute = "[]";
  for (size_t i = 1; i < expr.args.size(); ++i) {
    if ((*slots)[i - 1] == 0) {
      sensitive = Expression(expr.args[i], state);
    } else {
      const auto path = EncodeAttribute(expr.args[i], false);
      if (!path) {
        Fail(expr.offset, expr.text + " requires a literal attribute path");
        return Undefined();
      }
      attribute = *path;
    }
  }
  uses_collections_ |= !dormant_branch_;
  const auto case_sensitive = Truth(sensitive);
  const auto missing = Undefined();
  const auto path = Literal(attribute);
  bool tuple_data = false;
  const auto result = DrainStream(
      stream, state,
      {Data(missing), missing.kind, Data(missing), missing.kind, Bool(false)},
      {"buffer", "i64", "buffer", "i64", "i1"},
      [&](Value row, const std::vector<ValueId> &previous, State &branch) {
        tuple_data = row.tuple_data;
        auto key = Pair("jinja.collection_key",
                        {Data(row), row.kind, path, case_sensitive},
                        {"buffer", "i64", "buffer", "i1"});
        const auto key_in_domain = SelectPredicate(
            Compare("eq", key.kind, Tag(ValueTag::Number)), branch,
            [&](State &) {
              const auto integer =
                  Call("jinja.is_integer", {Data(key)}, {"buffer"}, "i1");
              return SelectPredicate(
                  integer, branch,
                  [&](State &) {
                    return Call("jinja.index_integer_fits", {Data(key)},
                                {"buffer"}, "i1");
                  },
                  [&](State &) { return Bool(true); });
            },
            [&](State &) { return Bool(true); });
        Require(key_in_domain,
                Literal("integer extrema keys must fit signed64"));
        const Value earlier{previous[2], previous[3]};
        const auto use_row = SelectPredicate(
            previous[4], branch,
            [&](State &) {
              const auto &left = expr.text == "min" ? key : earlier;
              const auto &right = expr.text == "min" ? earlier : key;
              return Call("jinja.collection_value_less",
                          {Data(left), left.kind, Data(right), right.kind,
                           Bool(!row.tuple_data)},
                          {"buffer", "i64", "buffer", "i64", "i1"}, "i1");
            },
            [&](State &) { return Bool(true); });
        const auto next = SelectValue(
            use_row, branch, [&](State &) { return row; },
            [&](State &) { return Value{previous[0], previous[1]}; });
        const auto next_key = SelectValue(
            use_row, branch, [&](State &) { return key; },
            [&](State &) { return earlier; });
        return std::vector<ValueId>{Data(next), next.kind, Data(next_key),
                                    next_key.kind, Bool(true)};
      });
  return {result[0], result[1], KnownKind::Unknown, tuple_data};
}

Value Lowering::Filter(const Expr &expr, State &state) {
  if (expr.args.empty()) {
    Fail(expr.offset, "filter needs a subject");
    return Undefined();
  }
  const auto &subject = expr.args[0];
  if ((expr.text == "length" || expr.text == "count") &&
      expr.args.size() == 1 && GetMappingView(subject)) {
    Stream view;
    if (!PrepareStream(subject, state, &view))
      return Undefined();
    return Integer(BeginStream(view, state).count);
  }
  if (expr.text == "join" && IsStreamProducer(subject))
    return JoinStream(expr, state);
  if (expr.text == "list" && IsStreamProducer(subject))
    return ListStream(expr, state);
  if (expr.text == "first" && expr.args.size() == 1 &&
      IsStreamProducer(subject))
    return First(subject, state);
  if (expr.text != "reverse" && IsStreamProducer(expr)) {
    Fail(expr.offset,
         expr.text +
             " iterator requires an immediate join or explicit list consumer");
    return Undefined();
  }
  // Length cannot observe whether an otherwise literal child is a tuple.
  // Keep the established constant JSON form for this use.
  if ((expr.text == "length" || expr.text == "count") &&
      expr.args.size() == 1 && decision_facts_.empty() &&
      (subject.kind == Expr::Kind::List || subject.kind == Expr::Kind::Tuple ||
       subject.kind == Expr::Kind::Dict)) {
    bool tuple_data = false;
    std::string literal;
    if (AppendLiteralJson(subject, literal, tuple_data) && tuple_data) {
      const auto tag =
          subject.kind == Expr::Kind::Dict ? ValueTag::Mapping : ValueTag::List;
      return Integer(Call("jinja.length", {Literal(literal), Tag(tag)},
                          {"buffer", "i64"}, "i64"));
    }
  }
  std::optional<Stream> stream_subject;
  Value value;
  if ((expr.text == "min" || expr.text == "max" || expr.text == "sort") &&
      IsStreamProducer(subject)) {
    stream_subject.emplace();
    if (!PrepareStream(subject, state, &*stream_subject))
      return Undefined();
  } else {
    value = Expression(subject, state);
  }
  if (expr.text == "int") {
    const auto slots = FilterArgumentSlots(expr, {"default", "base"});
    if (!slots) {
      Fail(expr.offset, "invalid or repeated int option");
      return Undefined();
    }
    std::array<Value, 2> arguments{Integer(I64(0)), Integer(I64(10))};
    for (size_t i = 1; i < expr.args.size(); ++i)
      arguments[(*slots)[i - 1]] = Expression(expr.args[i], state);
    uses_arithmetic_ |= !dormant_branch_;
    auto result =
        Pair("jinja.int_filter",
             {Data(value), value.kind, Data(arguments[0]), arguments[0].kind,
              Data(arguments[1]), arguments[1].kind},
             {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
    if (arguments[0].known == KnownKind::Integer)
      SetKnownResultKind(result, KnownKind::Integer);
    result.tuple_data = arguments[0].tuple_data;
    return result;
  }
  if (expr.text == "abs") {
    if (expr.args.size() != 1) {
      Fail(expr.offset, "abs accepts no arguments");
      return Undefined();
    }
    uses_arithmetic_ |= !dormant_branch_;
    auto result = Pair("jinja.absolute_number", {Data(value), value.kind},
                       {"buffer", "i64"});
    result.kind = Tag(ValueTag::Number);
    if (value.known == KnownKind::Floating)
      result.known = KnownKind::Floating;
    else if (value.known == KnownKind::Integer ||
             value.known == KnownKind::Boolean)
      result.known = KnownKind::Integer;
    return result;
  }
  if (expr.text == "round") {
    const auto slots = FilterArgumentSlots(expr, {"precision", "method"});
    if (!slots) {
      Fail(expr.offset, "invalid or repeated round option");
      return Undefined();
    }
    std::array<Value, 2> arguments{Integer(I64(0)), String("common")};
    for (size_t i = 1; i < expr.args.size(); ++i)
      arguments[(*slots)[i - 1]] = Expression(expr.args[i], state);
    const auto &precision = arguments[0];
    const auto &method = arguments[1];
    const auto name = Data(method);
    Require(Compare("eq", method.kind, Tag(ValueTag::String)),
            Literal("round method must be common, ceil or floor"));
    const auto common = TextEqual(name, Literal("common"));
    const auto ceil = TextEqual(name, Literal("ceil"));
    const auto floor = TextEqual(name, Literal("floor"));
    Require(Or(Or(common, ceil), floor),
            Literal("round method must be common, ceil or floor"));
    const auto mode = Fresh(), directed = Fresh();
    Line(directed + " = scf.select " + ceil + ", " + I64(1) + ", " + I64(2) +
         " : i64");
    Line(mode + " = scf.select " + common + ", " + I64(0) + ", " + directed +
         " : i64");
    uses_arithmetic_ |= !dormant_branch_;
    auto result =
        Pair("jinja.round_number",
             {Data(value), value.kind, Data(precision), precision.kind, mode},
             {"buffer", "i64", "buffer", "i64", "i64"});
    result.kind = Tag(ValueTag::Number);
    return result;
  }
  if (expr.text == "float") {
    if (expr.args.size() != 1) {
      Fail(expr.offset,
           "float supports no arguments and finite numeric/boolean inputs");
      return Undefined();
    }
    auto result = Pair("jinja.floating_value", {Data(value), value.kind},
                       {"buffer", "i64"});
    result.known = KnownKind::Floating;
    return result;
  }
  if (expr.text == "lower" || expr.text == "upper" || expr.text == "title") {
    if (expr.args.size() != 1 ||
        std::any_of(expr.keywords.begin(), expr.keywords.end(),
                    [](const auto &keyword) { return !keyword.empty(); })) {
      Fail(expr.offset, expr.text + " supports no filter arguments");
      return Undefined();
    }
    uses_casing_ |= !dormant_branch_;
    return {Call("jinja." + expr.text, {Data(value), value.kind},
                 {"buffer", "i64"}, "buffer"),
            Tag(ValueTag::String), KnownKind::String};
  }
  if (expr.text == "reverse" && expr.args.size() == 1) {
    if (value.known != KnownKind::Unknown && value.known != KnownKind::String) {
      Fail(expr.offset, "reverse iterator requires an immediate consumer");
      return Undefined();
    }
    Require(Compare("eq", value.kind, Tag(ValueTag::String)),
            Literal("string reverse requires a string"));
    uses_casing_ |= !dormant_branch_;
    return {Call("jinja.string_reverse", {Data(value)}, {"buffer"}, "buffer"),
            Tag(ValueTag::String), KnownKind::String};
  }
  if (expr.text == "sort") {
    static constexpr std::array<std::string_view, 3> names{
        "reverse", "case_sensitive", "attribute"};
    std::array<const Expr *, names.size()> bound{};
    std::array<Value, names.size()> supplied;
    size_t positional = 0;
    bool named = false;
    std::string paths = "[]";
    for (size_t i = 1; i < expr.args.size(); ++i) {
      const auto keyword = KeywordAt(expr, i);
      size_t slot;
      if (keyword.empty()) {
        slot = named ? names.size() : positional++;
      } else {
        named = true;
        slot = std::find(names.begin(), names.end(), keyword) - names.begin();
      }
      if (slot >= names.size() || bound[slot]) {
        Fail(expr.offset, "invalid or repeated sort option");
        return Undefined();
      }
      bound[slot] = &expr.args[i];
      if (slot == 2) {
        const auto encoded = EncodeAttribute(expr.args[i], true);
        if (!encoded) {
          Fail(expr.offset, "sort requires a literal attribute path");
          return Undefined();
        }
        paths = *encoded;
      } else {
        supplied[slot] = Expression(expr.args[i], state);
      }
    }
    const auto reverse = bound[0] ? Truth(supplied[0]) : Bool(false);
    const auto sensitive = bound[1] ? Truth(supplied[1]) : Bool(false);
    uses_collections_ |= !dormant_branch_;
    if (paths == "null")
      Require(Bool(false), Literal("invalid collection attribute path"));
    if (stream_subject)
      value = MaterializeStream(*stream_subject, state);
    auto result = TupleResult(
        Pair("jinja.sort",
             {Data(value), value.kind, I64(paths == "[]" ? 0 : 1),
              Literal(paths), sensitive, reverse, Bool(!value.tuple_data)},
             {"buffer", "i64", "i64", "buffer", "i1", "i1", "i1"}),
        value);
    if (value.known != KnownKind::Unknown)
      SetKnownResultKind(result, value.known == KnownKind::PackedList ||
                                         value.known == KnownKind::Tuple
                                     ? KnownKind::PackedList
                                     : KnownKind::List);
    return result;
  }
  if (expr.text == "dictsort") {
    bool sensitive = false;
    if (!internal::DictSortCase(expr, &sensitive) ||
        items_expression_ != &expr) {
      Fail(
          expr.offset,
          "dictsort supports literal case_sensitive and immediate loop consumption only");
      return Undefined();
    }
    uses_collections_ |= !dormant_branch_;
    auto result = TupleResult(
        Pair(sensitive ? "jinja.dictsort_sensitive" : "jinja.dictsort",
             {Data(value), value.kind}, {"buffer", "i64"}),
        value);
    if (value.known == KnownKind::PackedMapping)
      SetKnownResultKind(result, KnownKind::PackedList);
    else if (value.known == KnownKind::Mapping ||
             json_input_values_.count(value.data))
      SetKnownResultKind(result, KnownKind::List);
    return result;
  }
  if (expr.text == "min" || expr.text == "max")
    return Extreme(expr, state, stream_subject.value_or(Stream{value}));
  if (expr.text == "replace") {
    std::vector<Value> arguments(3);
    bool supplied[3] = {};
    size_t positional = 0;
    const std::vector<std::string> names{"old", "new", "count"};
    for (size_t i = 1; i < expr.args.size(); ++i) {
      const auto keyword = KeywordAt(expr, i);
      const size_t slot =
          keyword.empty()
              ? positional++
              : std::find(names.begin(), names.end(), keyword) - names.begin();
      if (slot >= 3 || supplied[slot]) {
        Fail(expr.offset, "invalid or duplicate replace argument");
        return Undefined();
      }
      arguments[slot] = Expression(expr.args[i], state);
      supplied[slot] = true;
    }
    if (!supplied[0] || !supplied[1]) {
      Fail(expr.offset, "replace requires old and new arguments");
      return Undefined();
    }
    if (!supplied[2])
      arguments[2] = {Literal("-1"), Tag(ValueTag::Number), KnownKind::Integer};
    return Replace(value, arguments, false);
  }
  if (expr.text == "list" && expr.args.size() == 1) {
    auto result = TupleResult(
        Pair("jinja.list", {Data(value), value.kind}, {"buffer", "i64"}),
        value);
    if (value.known != KnownKind::Unknown ||
        json_input_values_.count(value.data))
      SetKnownResultKind(result, value.known == KnownKind::PackedList ||
                                         value.known == KnownKind::Tuple
                                     ? KnownKind::PackedList
                                     : KnownKind::List);
    return result;
  }
  if (expr.text == "join" && expr.args.size() <= 2) {
    if (expr.keywords.size() > 1 && !KeywordAt(expr, 1).empty() &&
        KeywordAt(expr, 1) != "d") {
      Fail(expr.offset, "join supports only the delimiter argument");
      return Undefined();
    }
    const auto separator =
        expr.args.size() == 2 ? Expression(expr.args[1], state) : String("");
    auto result =
        Pair("jinja.join_values",
             {Data(value), value.kind, Data(separator), separator.kind},
             {"buffer", "i64", "buffer", "i64"});
    SetKnownResultKind(result, KnownKind::String);
    return result;
  }
  if (expr.text == "items" && expr.args.size() == 1) {
    if (items_expression_ != &expr) {
      Fail(expr.offset,
           "items views are supported only as immediate loop iterables");
      return Undefined();
    }
    auto result =
        TupleResult(Pair("jinja.items", {Data(value), value.kind, Bool(true)},
                         {"buffer", "i64", "i1"}),
                    value);
    if (value.known == KnownKind::PackedMapping)
      SetKnownResultKind(result, KnownKind::PackedList);
    else if (value.known == KnownKind::Mapping ||
             json_input_values_.count(value.data))
      SetKnownResultKind(result, KnownKind::List);
    return result;
  }
  if (expr.text == "default" || expr.text == "d") {
    internal::DefaultFilterArguments arguments;
    Diagnostic diagnostic;
    if (!internal::BindDefaultFilter(expr, &arguments, &diagnostic)) {
      Fail(diagnostic.offset, diagnostic.message);
      return Undefined();
    }
    Value fallback, boolean;
    for (size_t i = 1; i < expr.args.size(); ++i) {
      auto argument = Expression(expr.args[i], state);
      if (&expr.args[i] == arguments.fallback)
        fallback = std::move(argument);
      else
        boolean = std::move(argument);
    }
    if (!arguments.fallback)
      fallback = String("");
    if (!arguments.boolean)
      boolean = Boolean(Bool(false));
    // Arguments have already been evaluated in source order. The helper does
    // not coerce its option when the subject is Undefined.
    const auto enabled = ConstantTruth(boolean);
    Value result;
    if (value.known == KnownKind::Undefined)
      result = fallback;
    else if (value.known != KnownKind::Unknown && enabled) {
      result = *enabled
                   ? SelectValue(
                         Truth(value), state, [&](State &) { return value; },
                         [&](State &) { return fallback; })
                   : value;
    } else {
      result = Pair("jinja.default",
                    {Data(value), value.kind, Data(fallback), fallback.kind,
                     Data(boolean), boolean.kind},
                    {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
      SetKnownResultKind(result, MergeKind(value, fallback));
    }
    result.tuple_data = value.tuple_data || fallback.tuple_data;
    return result;
  }
  if ((expr.text == "first" || expr.text == "last") && expr.args.size() == 1)
    return TupleResult(Pair("jinja." + expr.text, {Data(value), value.kind},
                            {"buffer", "i64"}),
                       value);
  if (expr.text == "trim" && expr.args.size() == 1) {
    auto result =
        Pair("jinja.trim", {Data(value), value.kind}, {"buffer", "i64"});
    SetKnownResultKind(result, KnownKind::String);
    return result;
  }
  if ((expr.text == "length" || expr.text == "count") &&
      expr.args.size() == 1) {
    const auto length = Call("jinja.length", {Data(value), value.kind},
                             {"buffer", "i64"}, "i64");
    return Integer(length);
  }
  if (expr.text == "safe" && expr.args.size() == 1)
    return {ToString(value), Tag(ValueTag::String), KnownKind::String};
  if (expr.text == "string" && expr.args.size() == 1)
    return {ToString(value), Tag(ValueTag::String), KnownKind::String};
  if (expr.text == "tojson") {
    int64_t indent = -1;
    bool sort_keys = false;
    if (!internal::ToJsonIndent(expr, &indent, &sort_keys)) {
      Fail(expr.offset,
           "tojson supports literal indent=2/4 or supported separators, "
           "optionally with ensure_ascii=False");
      return Undefined();
    }
    return {Call(sort_keys ? "jinja.tojson_sorted" : "jinja.tojson",
                 {Data(value), value.kind, I64(indent)},
                 {"buffer", "i64", "i64"}, "buffer"),
            Tag(ValueTag::String), KnownKind::String};
  }
  Fail(expr.offset, "unsupported filter or arguments: " + expr.text);
  return Undefined();
}

} // namespace hrx::jinja::internal
