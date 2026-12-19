// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/parser.h"

#include <algorithm>
#include <limits>
#include <map>

namespace hrx::jinja::internal {

const std::map<std::string_view, std::pair<std::string_view, int64_t>>
    kOrderingPredicates{{"<", {"slt", 0}},
                        {"<=", {"sle", 1}},
                        {">", {"sgt", 2}},
                        {">=", {"sge", 3}}};

bool IsComparison(std::string_view op) {
  return op == "==" || op == "!=" || op == "in" || op == "not in" ||
         kOrderingPredicates.count(op) != 0;
}

bool ProvenScalar(KnownKind kind) {
  return kind != KnownKind::Unknown && kind != KnownKind::List &&
         kind != KnownKind::PackedList && kind != KnownKind::Tuple &&
         kind != KnownKind::PackedMapping && kind != KnownKind::Mapping;
}

bool DisjointEqualityKinds(KnownKind a, KnownKind b) {
  const auto comparable_tag = [](KnownKind kind) {
    if (kind == KnownKind::PackedList)
      kind = KnownKind::List;
    if (kind == KnownKind::PackedMapping)
      kind = KnownKind::Mapping;
    return ExactTag(kind);
  };
  const auto a_tag = comparable_tag(a), b_tag = comparable_tag(b);
  if (a_tag && b_tag)
    return *a_tag != *b_tag;
  if (b == KnownKind::Boolean)
    return a_tag && *a_tag != ValueTag::Number;
  return a == KnownKind::Boolean && b_tag && *b_tag != ValueTag::Number;
}

std::optional<int64_t> FoldIntegerBinary(std::string_view op, int64_t a,
                                         int64_t b) {
  int64_t result;
  if (op == "+" && !__builtin_add_overflow(a, b, &result))
    return result;
  if (op == "-" && !__builtin_sub_overflow(a, b, &result))
    return result;
  if (op == "%" && b != 0) {
    if (b == -1)
      return 0;
    result = a % b;
    if (result != 0 && (result < 0) != (b < 0))
      result += b;
    return result;
  }
  return std::nullopt;
}

Value Lowering::Choice(ValueId condition, const Expr &yes, const Expr &no,
                       State &state) {
  return SelectValue(
      condition, state, [&](State &branch) { return Expression(yes, branch); },
      [&](State &branch) { return Expression(no, branch); });
}

// Truth consumers need only a native predicate. Keep operand-returning
// and/or in Expression, and merge lazy namespace effects through the same
// capture/descriptor machinery as value branches.

ValueId Lowering::Condition(const Expr &expr, State &state) {
  for (const auto &[root, truth] : decision_facts_)
    if (SameExpressionIgnoringLocations(expr, *root))
      return truth;
  if (expr.kind == Expr::Kind::Boolean)
    return Bool(expr.text == "true" || expr.text == "True");
  if (expr.kind == Expr::Kind::Unary && expr.text == "not")
    return Not(Condition(expr.args[0], state));
  if (expr.kind == Expr::Kind::Binary &&
      (expr.text == "and" || expr.text == "or")) {
    const auto left = Condition(expr.args[0], state);
    return SelectPredicate(
        left, state,
        [&](State &branch) {
          return expr.text == "and" ? Condition(expr.args[1], branch)
                                    : Bool(true);
        },
        [&](State &branch) {
          return expr.text == "or" ? Condition(expr.args[1], branch)
                                   : Bool(false);
        });
  }
  if (expr.kind == Expr::Kind::Conditional)
    return SelectPredicate(
        Condition(expr.args[0], state), state,
        [&](State &branch) { return Condition(expr.args[1], branch); },
        [&](State &branch) { return Condition(expr.args[2], branch); });
  return Truth(Expression(expr, state));
}

Value Lowering::CompareOperands(std::string_view operation, Value left,
                                Value right) {
  const auto a_integer = ConstantIntegral(left);
  const auto b_integer = ConstantIntegral(right);
  if (operation == "==" || operation == "!=") {
    if (a_integer && b_integer)
      return Boolean(Bool((*a_integer == *b_integer) == (operation == "==")));
    if (left.known == KnownKind::Floating ||
        right.known == KnownKind::Floating) {
      const auto a = ConstantFloatingOperand(left);
      const auto b = ConstantFloatingOperand(right);
      if (a && b)
        return Boolean(Bool((*a == *b) == (operation == "==")));
    }
    // Direct ordinals retain native integers, including an explicit
    // Undefined presence bit for an absent current call. No text is needed
    // to compare two proven signed integers (or two absent values).
    if (!left.native_integer.empty() && !right.native_integer.empty()) {
      auto equal = Compare("eq", left.native_integer, right.native_integer);
      if (!left.native_integer_present.empty() ||
          !right.native_integer_present.empty()) {
        const auto a = left.native_integer_present.empty()
                           ? Bool(true)
                           : left.native_integer_present;
        const auto b = right.native_integer_present.empty()
                           ? Bool(true)
                           : right.native_integer_present;
        const auto both = Fresh(), numeric = Fresh(), absent = Fresh(),
                   result = Fresh();
        Line(both + " = scalar.andi " + a + ", " + b + " : i1");
        Line(numeric + " = scalar.andi " + both + ", " + equal + " : i1");
        const auto na = Not(a), nb = Not(b);
        Line(absent + " = scalar.andi " + na + ", " + nb + " : i1");
        Line(result + " = scalar.ori " + numeric + ", " + absent + " : i1");
        equal = result;
      }
      return Boolean(operation == "!=" ? Not(equal) : equal);
    }
    ValueId equal;
    if (left.known == KnownKind::String && right.known == KnownKind::String) {
      equal = TextEqual(left.data, right.data);
    } else if (left.known == KnownKind::Boolean &&
               right.known == KnownKind::Boolean)
      equal = Compare("eq", left.kind, right.kind);
    else if (DisjointEqualityKinds(left.known, right.known))
      equal = Bool(false);
    else if (left.known == right.known && (left.known == KnownKind::None ||
                                           left.known == KnownKind::Undefined ||
                                           left.known == KnownKind::Callable))
      equal = Bool(true);
    else if (ProvenScalar(left.known) || ProvenScalar(right.known))
      equal = Call("jinja.equal_scalar",
                   {Data(left), left.kind, Data(right), right.kind},
                   {"buffer", "i64", "buffer", "i64"}, "i1");
    else if (left.tuple_data || right.tuple_data)
      equal =
          Call("jinja.equal_with_policy",
               {Data(left), left.kind, Data(right), right.kind, Bool(false)},
               {"buffer", "i64", "buffer", "i64", "i1"}, "i1");
    else
      equal =
          Call("jinja.equal", {Data(left), left.kind, Data(right), right.kind},
               {"buffer", "i64", "buffer", "i64"}, "i1");
    return Boolean(operation == "!=" ? Not(equal) : equal);
  }
  if (operation == "in" || operation == "not in") {
    ValueId contains;
    if (left.known == KnownKind::String && right.known == KnownKind::String) {
      const auto needle = ConstantText(left.data);
      const auto text = ConstantText(right.data);
      if (needle && text)
        contains = Bool(text->find(*needle) != std::string_view::npos);
      else
        contains = Call("jinja.string_contains", {right.data, left.data},
                        {"buffer", "buffer"}, "i1");
    } else {
      contains = Contains(right, left);
    }
    return Boolean(operation == "not in" ? Not(contains) : contains);
  }
  if (const auto predicate = kOrderingPredicates.find(operation);
      predicate != kOrderingPredicates.end()) {
    const auto a = ConstantFloatingOperand(left);
    const auto b = ConstantFloatingOperand(right);
    if (a && b) {
      if (operation == "<")
        return Boolean(Bool(*a < *b));
      if (operation == "<=")
        return Boolean(Bool(*a <= *b));
      if (operation == ">")
        return Boolean(Bool(*a > *b));
      return Boolean(Bool(*a >= *b));
    }
    const auto integral = [](KnownKind kind) {
      return kind == KnownKind::Integer || kind == KnownKind::Boolean;
    };
    if (integral(left.known) && integral(right.known))
      return Boolean(Compare(std::string(predicate->second.first),
                             ToInteger(left), ToInteger(right)));
    return Boolean(Call("jinja.compare",
                        {Data(left), left.kind, Data(right), right.kind,
                         I64(predicate->second.second)},
                        {"buffer", "i64", "buffer", "i64", "i64"}, "i1"));
  }
  return Undefined();
}

ValueId Lowering::CompareChainTail(const Expr &expr, size_t index, Value left,
                                   State &state) {
  if (const auto mode = GetMappingView(expr.args[index + 1])) {
    const auto &operation = expr.comparison_operators[index];
    if (index + 1 != expr.comparison_operators.size() ||
        (operation != "in" && operation != "not in")) {
      Fail(expr.args[index + 1].offset,
           "mapping view requires a terminal membership comparison");
      return Bool(false);
    }
    const auto present =
        MappingViewContains(expr.args[index + 1], *mode, left, state);
    return operation == "in" ? present : Not(present);
  }
  const auto right = Expression(expr.args[index + 1], state);
  const auto test =
      Truth(CompareOperands(expr.comparison_operators[index], left, right));
  if (index + 1 == expr.comparison_operators.size())
    return test;
  return SelectPredicate(
      test, state,
      [&](State &branch) {
        return CompareChainTail(expr, index + 1, right, branch);
      },
      [&](State &) { return Bool(false); });
}

Value Lowering::Expression(const Expr &expr, State &state) {
  using Kind = Expr::Kind;
  if (failed_)
    return Undefined();
  for (const auto &[root, truth] : decision_facts_)
    if (SameExpressionIgnoringLocations(expr, *root))
      return Boolean(truth);
  switch (expr.kind) {
  case Kind::Name:
    return Name(expr.text, state, expr.offset);
  case Kind::String:
    return String(expr.text);
  case Kind::Integer:
    return IntegerLiteral(expr.text);
  case Kind::Floating:
    return FloatingLiteral(expr.text, expr.offset);
  case Kind::Boolean:
    return Boolean(Bool(expr.text == "true" || expr.text == "True"));
  case Kind::None:
    return {Literal(""), Tag(ValueTag::None), KnownKind::None};
  case Kind::Undefined:
    return Undefined();
  case Kind::Unary: {
    if (expr.args[0].kind == Kind::Floating &&
        (expr.text == "+" || expr.text == "-"))
      return FloatingLiteral(expr.text == "-" ? "-" + expr.args[0].text
                                              : expr.args[0].text,
                             expr.args[0].offset);
    if (expr.args[0].kind == Kind::Integer &&
        (expr.text == "+" || expr.text == "-")) {
      const auto &integer = expr.args[0].text;
      return IntegerLiteral(expr.text == "-" && integer != "0" ? "-" + integer
                                                               : integer);
    }
    if (expr.text == "not")
      return Boolean(Not(Condition(expr.args[0], state)));
    const auto value = Expression(expr.args[0], state);
    if (expr.text == "+" || expr.text == "-") {
      const bool negate = expr.text == "-";
      if (value.known == KnownKind::Integer ||
          value.known == KnownKind::Boolean || !value.native_integer.empty()) {
        if (!negate)
          return Integer(ToInteger(value));
        if (const auto integer = ConstantIntegral(value);
            integer && *integer != std::numeric_limits<int64_t>::min())
          return Integer(I64(-*integer));
        const auto scalar = ToInteger(value), zero = I64(0), negated = Fresh();
        Require(Compare("ne", scalar, I64(std::numeric_limits<int64_t>::min())),
                Literal("template integer negation exceeds signed range"));
        Line(negated + " = scalar.subi " + zero + ", " + scalar + " : i64");
        return Integer(negated);
      }
      uses_arithmetic_ |= !dormant_branch_;
      return {Call("jinja.unary_number",
                   {Data(value), value.kind, Bool(negate)},
                   {"buffer", "i64", "i1"}, "buffer"),
              Tag(ValueTag::Number),
              value.known == KnownKind::Floating ? KnownKind::Floating
                                                 : KnownKind::Unknown};
    }
    break;
  }
  case Kind::Binary: {
    const auto left = Expression(expr.args[0], state);
    if (expr.text == "and" || expr.text == "or") {
      const auto truth = Truth(left);
      return SelectValue(
          truth, state,
          [&](State &branch) {
            return expr.text == "and" ? Expression(expr.args[1], branch) : left;
          },
          [&](State &branch) {
            return expr.text == "or" ? Expression(expr.args[1], branch) : left;
          });
    }
    const bool membership = expr.text == "in" || expr.text == "not in";
    const auto &right_expr = expr.args[1];
    if (membership && decision_facts_.empty() &&
        (right_expr.kind == Kind::List || right_expr.kind == Kind::Tuple) &&
        right_expr.args.size() <= 8 &&
        std::all_of(right_expr.args.begin(), right_expr.args.end(),
                    [](const Expr &item) {
                      return item.kind == Kind::String &&
                             Utf8PrefixLength(item.text) == item.text.size();
                    })) {
      auto contains = Bool(false);
      if (left.known == KnownKind::String)
        if (const auto value = ConstantText(left.data)) {
          const bool found = std::any_of(
              right_expr.args.begin(), right_expr.args.end(),
              [&](const auto &item) { return *value == item.text; });
          return Boolean(Bool(found != (expr.text == "not in")));
        }
      if ((left.known == KnownKind::Unknown ||
           left.known == KnownKind::String) &&
          !right_expr.args.empty()) {
        for (const auto &item : right_expr.args)
          contains = Or(contains, TextEqual(Data(left), Literal(item.text)));
        if (left.known == KnownKind::Unknown) {
          const auto is_string =
              Compare("eq", left.kind, Tag(ValueTag::String));
          const auto matches = Fresh();
          Line(matches + " = scalar.andi " + is_string + ", " + contains +
               " : i1");
          contains = matches;
        }
      }
      return Boolean(expr.text == "not in" ? Not(contains) : contains);
    }
    if (expr.text == "in" || expr.text == "not in") {
      if (const auto mode = GetMappingView(right_expr)) {
        const auto present =
            MappingViewContains(right_expr, *mode, left, state);
        return Boolean(expr.text == "in" ? present : Not(present));
      }
    }
    const auto right = Expression(right_expr, state);
    if (expr.text == "+" && (left.tuple_data || right.tuple_data)) {
      Fail(expr.offset,
           "tuple-derived addition is outside the supported list domain");
      return Undefined();
    }
    const auto a_integer = ConstantIntegral(left);
    const auto b_integer = ConstantIntegral(right);
    if (a_integer && b_integer)
      if (const auto result =
              FoldIntegerBinary(expr.text, *a_integer, *b_integer))
        return Integer(I64(*result));
    const auto integral = [](KnownKind kind) {
      return kind == KnownKind::Integer || kind == KnownKind::Boolean;
    };
    const bool integers = integral(left.known) && integral(right.known);
    if (expr.text == "+") {
      if ((integral(left.known) || !left.native_integer.empty()) &&
          (integral(right.known) || !right.native_integer.empty()))
        return Integer(Call("jinja.add_integer",
                            {ToInteger(left), ToInteger(right)}, {"i64", "i64"},
                            "i64"));
      if (left.known == KnownKind::String && right.known == KnownKind::String)
        return {Concat(Data(left), Data(right)), Tag(ValueTag::String),
                KnownKind::String};
      uses_arithmetic_ |= !dormant_branch_;
      auto result = Pair("jinja.add_value",
                         {Data(left), left.kind, Data(right), right.kind},
                         {"buffer", "i64", "buffer", "i64"});
      // These checked paths can succeed only with the same two sequence
      // kinds. Keep the successful tag visible to subsequent consumers.
      if (left.known == KnownKind::PackedList ||
          right.known == KnownKind::PackedList)
        SetKnownResultKind(result, KnownKind::PackedList);
      else if (left.known == KnownKind::List && right.known == KnownKind::List)
        SetKnownResultKind(result, KnownKind::List);
      else if (left.known == KnownKind::String ||
               right.known == KnownKind::String)
        SetKnownResultKind(result, KnownKind::String);
      else if (left.known == KnownKind::Floating ||
               right.known == KnownKind::Floating)
        SetKnownResultKind(result, KnownKind::Floating);
      return result;
    }
    if (expr.text == "~")
      return {Concat(ToString(left), ToString(right)), Tag(ValueTag::String),
              KnownKind::String};
    if (expr.text == "%" && integers)
      return Integer(Call("jinja.remainder",
                          {ToInteger(left), ToInteger(right)}, {"i64", "i64"},
                          "i64"));
    static const std::map<std::string_view, int64_t> numeric_operations{
        {"*", 0}, {"/", 1}, {"//", 2}, {"**", 3}, {"-", 5}, {"%", 6}};
    if (const auto op = numeric_operations.find(expr.text);
        op != numeric_operations.end() && !(integers && expr.text == "-")) {
      uses_arithmetic_ |= !dormant_branch_;
      auto known = KnownKind::Unknown;
      if (expr.text == "/" || left.known == KnownKind::Floating ||
          right.known == KnownKind::Floating) {
        known = KnownKind::Floating;
      } else if (integers &&
                 (expr.text != "**" || (b_integer && *b_integer >= 0))) {
        known = KnownKind::Integer;
      }
      return {Call("jinja.binary_number",
                   {Data(left), left.kind, Data(right), right.kind,
                    I64(op->second)},
                   {"buffer", "i64", "buffer", "i64", "i64"}, "buffer"),
              Tag(ValueTag::Number), known};
    }
    if (IsComparison(expr.text))
      return CompareOperands(expr.text, left, right);
    if (expr.text == "-") {
      const auto a = ToInteger(left), b = ToInteger(right), result = Fresh();
      Line(result + " = scalar.subi " + a + ", " + b + " : i64");
      const auto a_negative = Compare("slt", a, I64(0));
      const auto b_negative = Compare("slt", b, I64(0));
      const auto r_negative = Compare("slt", result, I64(0));
      const auto different = Fresh(), changed = Fresh(), overflow = Fresh();
      Line(different + " = scalar.cmpi ne, " + a_negative + ", " + b_negative +
           " : i1");
      Line(changed + " = scalar.cmpi ne, " + a_negative + ", " + r_negative +
           " : i1");
      Line(overflow + " = scalar.andi " + different + ", " + changed + " : i1");
      Require(Not(overflow),
              Literal("template integer subtraction exceeds signed range"));
      return Integer(result);
    }
    break;
  }
  case Kind::CompareChain: {
    if (expr.args.size() < 3 || expr.args.size() > 128 ||
        expr.comparison_operators.size() != expr.args.size() - 1 ||
        !std::all_of(expr.comparison_operators.begin(),
                     expr.comparison_operators.end(), IsComparison)) {
      Fail(expr.offset, "malformed chained comparison");
      return Undefined();
    }
    const auto left = Expression(expr.args[0], state);
    return Boolean(CompareChainTail(expr, 0, left, state));
  }
  case Kind::Conditional:
    return Choice(Condition(expr.args[0], state), expr.args[1], expr.args[2],
                  state);
  case Kind::GetAttr:
    if (ProjectedRoot(expr.args[0]))
      return ProjectedValue(expr.text);
    if (expr.args[0].kind == Kind::Name &&
        state.bindings.count(expr.args[0].text))
      return NamespaceField(expr.args[0].text, expr.text, state);
    if (expr.args[0].kind == Kind::Name && expr.args[0].text == "loop" &&
        !frame_.loops.empty())
      return LoopAttribute(expr, state);
    return Get(Expression(expr.args[0], state), Literal(expr.text));
  case Kind::GetItem: {
    if (ProjectedRoot(expr.args[0]) && expr.args[1].kind == Kind::String)
      return ProjectedValue(expr.args[1].text);
    const auto value = Expression(expr.args[0], state);
    const auto key = Expression(expr.args[1], state);
    if (key.known == KnownKind::String)
      return Get(value, Data(key));
    if (key.known == KnownKind::Integer)
      return TupleResult(Pair("jinja.index",
                              {Data(value), value.kind, ToInteger(key)},
                              {"buffer", "i64", "i64"}),
                         value);
    if (key.known == KnownKind::Boolean) {
      const auto yes = I64(1), no = I64(0), ordinal = Fresh();
      Line(ordinal + " = scf.select " +
           Compare("eq", key.kind, Tag(ValueTag::True)) + ", " + yes + ", " +
           no + " : i64");
      return TupleResult(Pair("jinja.index", {Data(value), value.kind, ordinal},
                              {"buffer", "i64", "i64"}),
                         value);
    }
    if (key.known == KnownKind::None || key.known == KnownKind::Undefined ||
        key.known == KnownKind::List || key.known == KnownKind::Tuple ||
        key.known == KnownKind::Mapping) {
      // JSON objects have string keys, and sequences have integral indices.
      // A bad key is missing, but a missing subject must still raise.
      Require(Compare("ne", value.kind, Tag(ValueTag::Undefined)),
              Literal("cannot access a member of Undefined"));
      return Undefined();
    }
    // Unknown keys retain checked generic item semantics. In particular an
    // invalid ordinary key produces Undefined, rather than eagerly parsing
    // every nonstring key as an integer or assuming a branch's impossible
    // tag.
    return TupleResult(Pair("jinja.item",
                            {Data(value), value.kind, Data(key), key.kind},
                            {"buffer", "i64", "buffer", "i64"}),
                       value);
  }
  case Kind::Slice: {
    const auto value = Expression(expr.args[0], state);
    const auto begin = Expression(expr.args[1], state);
    const auto end = Expression(expr.args[2], state);
    const auto step = Expression(expr.args[3], state);
    const auto begin_integer = ConstantIntegral(begin);
    const auto end_integer = ConstantIntegral(end);
    const bool contiguous =
        (step.known == KnownKind::None || ConstantIntegral(step) == 1) &&
        (begin.known == KnownKind::None || begin_integer) &&
        (end.known == KnownKind::None || end_integer);
    auto result =
        contiguous
            ? Pair("jinja.slice",
                   {Data(value), value.kind, I64(begin_integer.value_or(0)),
                    I64(end_integer.value_or(
                        std::numeric_limits<int64_t>::max()))},
                   {"buffer", "i64", "i64", "i64"})
            : Pair("jinja.slice_checked",
                   {Data(value), value.kind, Data(begin), begin.kind, Data(end),
                    end.kind, Data(step), step.kind},
                   {"buffer", "i64", "buffer", "i64", "buffer", "i64", "buffer",
                    "i64"});
    // A slice can only return the same supported sequence family or error.
    if (value.known == KnownKind::String || value.known == KnownKind::List ||
        value.known == KnownKind::PackedList || value.known == KnownKind::Tuple)
      SetKnownResultKind(result, value.known);
    result.tuple_data = value.tuple_data;
    return result;
  }
  case Kind::Test:
    return Test(expr, state);
  case Kind::Filter:
    return Filter(expr, state);
  case Kind::Call:
    return Function(expr, state);
  case Kind::List:
  case Kind::Tuple:
  case Kind::Dict:
    return Collection(expr, state);
  }
  Fail(expr.offset, "unsupported expression operation: " + expr.text);
  return Undefined();
}

} // namespace hrx::jinja::internal
