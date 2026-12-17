// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/encoding.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/source_template.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iterator>
#include <limits>

namespace hrx::jinja::internal {

namespace {

std::optional<ValueTag> ExactTag(KnownKind kind) {
  switch (kind) {
  case KnownKind::String:
    return ValueTag::String;
  case KnownKind::Integer:
  case KnownKind::Floating:
    return ValueTag::Number;
  case KnownKind::Mapping:
    return ValueTag::Mapping;
  case KnownKind::List:
    return ValueTag::List;
  case KnownKind::Tuple:
    return ValueTag::PackedTuple;
  case KnownKind::PackedList:
    return ValueTag::PackedList;
  case KnownKind::PackedMapping:
    return ValueTag::PackedMapping;
  case KnownKind::None:
    return ValueTag::None;
  case KnownKind::Undefined:
    return ValueTag::Undefined;
  case KnownKind::Callable:
    return ValueTag::Callable;
  case KnownKind::Unknown:
  case KnownKind::Boolean:
    return std::nullopt;
  }
  return std::nullopt;
}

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

// Jinja classifies digit-only components before converting them to int.
// Digit characters outside the decimal set are invalid in that conversion.
bool NonDecimalDigit(uint32_t value) {
  static constexpr std::pair<uint32_t, uint32_t> ranges[] = {
      {0xb2, 0xb3},       {0xb9, 0xb9},       {0x1369, 0x1371},
      {0x19da, 0x19da},   {0x2070, 0x2070},   {0x2074, 0x2079},
      {0x2080, 0x2089},   {0x2460, 0x2468},   {0x2474, 0x247c},
      {0x2488, 0x2490},   {0x24ea, 0x24ea},   {0x24f5, 0x24fd},
      {0x24ff, 0x24ff},   {0x2776, 0x277e},   {0x2780, 0x2788},
      {0x278a, 0x2792},   {0x10a40, 0x10a43}, {0x10e60, 0x10e68},
      {0x11052, 0x1105a}, {0x1f100, 0x1f10a}};
  return std::any_of(std::begin(ranges), std::end(ranges), [value](auto range) {
    return range.first <= value && value <= range.second;
  });
}

// Unicode 16 decimal zeroes from UnicodeData. Each starts a run of ten
// digits with consecutive decimal values.
std::optional<std::string> DecimalAttributePart(std::string_view part) {
  static constexpr uint32_t zeroes[] = {
      0x30,    0x660,   0x6f0,   0x7c0,   0x966,   0x9e6,   0xa66,   0xae6,
      0xb66,   0xbe6,   0xc66,   0xce6,   0xd66,   0xde6,   0xe50,   0xed0,
      0xf20,   0x1040,  0x1090,  0x17e0,  0x1810,  0x1946,  0x19d0,  0x1a80,
      0x1a90,  0x1b50,  0x1bb0,  0x1c40,  0x1c50,  0xa620,  0xa8d0,  0xa900,
      0xa9d0,  0xa9f0,  0xaa50,  0xabf0,  0xff10,  0x104a0, 0x10d30, 0x10d40,
      0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
      0x116c0, 0x116d0, 0x116da, 0x11730, 0x118e0, 0x11950, 0x11bf0, 0x11c50,
      0x11d50, 0x11da0, 0x11f50, 0x16130, 0x16a60, 0x16ac0, 0x16b50, 0x16d70,
      0x1ccf0, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0,
      0x1e4f0, 0x1e5f1, 0x1e950, 0x1fbf0,
  };
  if (part.empty())
    return std::nullopt;
  std::string digits;
  bool invalid_digit = false;
  for (size_t first = 0; first < part.size();) {
    uint32_t codepoint = 0;
    const auto width = Utf8CodePoint(part, first, &codepoint);
    if (!width)
      return std::nullopt;
    auto zero =
        std::upper_bound(std::begin(zeroes), std::end(zeroes), codepoint);
    first += width;
    if (zero != std::begin(zeroes)) {
      const auto digit = codepoint - *std::prev(zero);
      if (digit <= 9) {
        digits += static_cast<char>('0' + digit);
        continue;
      }
    }
    if (!NonDecimalDigit(codepoint))
      return std::nullopt;
    invalid_digit = true;
  }
  if (invalid_digit)
    return "null";
  const auto nonzero = digits.find_first_not_of('0');
  return nonzero == std::string::npos ? "0" : digits.substr(nonzero);
}

// A parsed attribute path contains JSON string or integer components. Sort
// additionally accepts multiple paths separated by commas.
std::string EncodeAttributePath(std::string_view path) {
  std::string json = "[";
  for (size_t first = 0;;) {
    const auto dot = path.find('.', first);
    const auto part =
        path.substr(first, dot == std::string_view::npos ? dot : dot - first);
    if (const auto decimal = DecimalAttributePart(part)) {
      if (*decimal == "null")
        return "null";
      json += *decimal;
    } else {
      json += QuoteJsonString(part, /*short_controls=*/true);
    }
    if (dot == std::string_view::npos)
      break;
    json += ',';
    first = dot + 1;
  }
  return json + ']';
}

std::optional<std::string> EncodeAttribute(const Expr &attribute,
                                           bool multiple) {
  using Kind = Expr::Kind;
  if (attribute.kind == Kind::None)
    return "[]";
  std::string json;
  if (attribute.kind == Kind::Integer) {
    json = '[' + attribute.text + ']';
  } else if (attribute.kind == Kind::Unary && attribute.args.size() == 1 &&
             attribute.args[0].kind == Kind::Integer &&
             (attribute.text == "-" || attribute.text == "+")) {
    json = std::string(attribute.text == "-" ? "[-" : "[") +
           attribute.args[0].text + ']';
  } else if (attribute.kind == Kind::String) {
    if (!multiple)
      return EncodeAttributePath(attribute.text);
    json = "[";
    for (size_t first = 0;;) {
      const auto comma = attribute.text.find(',', first);
      const auto path = EncodeAttributePath(
          std::string_view(attribute.text)
              .substr(first,
                      comma == std::string::npos ? comma : comma - first));
      if (path == "null")
        return "null";
      json += path;
      if (comma == std::string::npos)
        break;
      json += ',';
      first = comma + 1;
    }
    return json + ']';
  } else {
    return std::nullopt;
  }
  return multiple ? '[' + json + ']' : json;
}

} // namespace

Value Lowering::Get(Value subject, ValueId key, bool used) {
  if (used)
    UseExternal(subject);
  const auto data = Data(subject);
  const auto identity = std::make_tuple(data, subject.kind, key);
  const auto found = nested_lookups_.find(identity);
  if (found != nested_lookups_.end())
    return TupleResult(found->second, subject);
  if (frame_.macro && data == frame_.environment.data &&
      subject.kind == frame_.environment.kind && !dormant_branch_) {
    // The entrypoint already validated this environment. Materialize one
    // table only in macros that read it, and keep the existing macro ABI.
    auto &environment = frame_.environment;
    if (environment.parsed_members.empty()) {
      ScopedValue prologue(body_, &function_->Body());
      const auto table = ReadMembers(data);
      environment.parsed_members = table.records;
      environment.parsed_count = table.count;
    }
    subject.parsed_members = environment.parsed_members;
    subject.parsed_count = environment.parsed_count;
  }
  Value result;
  if (!subject.parsed_members.empty()) {
    result = Pair("jinja.get_members",
                  {data, subject.parsed_members, subject.parsed_count, key},
                  {"buffer", "buffer", "i64", "buffer"});
  } else {
    const auto table = MappingMembers(subject, data);
    result = Pair(
        "jinja.get_cached",
        {data, subject.kind, table.is_mapping, table.records, table.count, key},
        {"buffer", "i64", "i1", "buffer", "i64", "buffer"});
  }
  nested_lookups_.emplace(identity, result);
  return TupleResult(result, subject);
}

MemberTable Lowering::ReadMembers(ValueId data) {
  const MemberTable table{Fresh(), Fresh(), {}};
  const auto type = Fresh();
  module_.Declare({"members"},
                  {{"buffer"}, {"buffer", "i32", "i64"}, {"value"}, "json"});
  Line(table.records + ", " + type + ", " + table.count + " = func.call " +
       SymbolRef{"members"} + "(" + data +
       ") : (buffer) -> (buffer, i32, i64)");
  return table;
}

MemberTable Lowering::MappingMembers(const Value &subject, ValueId data) {
  if (!subject.parsed_members.empty())
    return {subject.parsed_members, subject.parsed_count, Bool(true)};
  const auto key = std::make_pair(data, subject.kind);
  if (const auto found = member_tables_.find(key);
      found != member_tables_.end())
    return found->second;
  const auto is_mapping = Compare("eq", subject.kind, Tag(ValueTag::Mapping));
  MemberTable table;
  if (const auto known = ConstantBool(is_mapping)) {
    table = *known ? ReadMembers(data) : MemberTable{Literal(""), I64(0), {}};
    table.is_mapping = is_mapping;
  } else {
    table = {Fresh(), Fresh(), is_mapping};
    SelectOperands(
        is_mapping, {{table.records, "buffer"}, {table.count, "i64"}},
        [&] {
          const auto parsed = ReadMembers(data);
          EmitYield({parsed.records, parsed.count}, {"buffer", "i64"});
        },
        [&] { EmitYield({Literal(""), I64(0)}, {"buffer", "i64"}); });
  }
  member_tables_.emplace(key, table);
  return table;
}

ValueId Lowering::Contains(Value container, Value item) {
  const auto data = Data(container);
  const auto key = Data(item);
  const auto restricted = container.tuple_data || item.tuple_data;
  const auto mapping_path = [&](const MemberTable &table) {
    return Call("jinja.contains_members",
                {data, table.records, table.count, key, item.kind},
                {"buffer", "buffer", "i64", "buffer", "i64"}, "i1");
  };
  if (container.known == KnownKind::Mapping)
    return mapping_path(MappingMembers(container, data));
  const auto fallback = [&] {
    if (restricted)
      return Call("jinja.contains_with_policy",
                  {data, container.kind, key, item.kind, Bool(false)},
                  {"buffer", "i64", "buffer", "i64", "i1"}, "i1");
    return Call("jinja.contains", {data, container.kind, key, item.kind},
                {"buffer", "i64", "buffer", "i64"}, "i1");
  };
  if (container.known != KnownKind::Unknown ||
      (item.known != KnownKind::String &&
       !member_tables_.count({data, container.kind})))
    return fallback();
  const auto table = MappingMembers(container, data);
  const auto present = Fresh();
  SelectOperands(
      table.is_mapping, {{present, "i1"}},
      [&] { EmitYield({mapping_path(table)}, {"i1"}); },
      [&] { EmitYield({fallback()}, {"i1"}); });
  return present;
}

Value Lowering::TupleResult(Value result, const Value &source) {
  result.tuple_data = source.tuple_data;
  return result;
}

Value Lowering::NamespaceField(const std::string &name,
                               const std::string &field, State &state) {
  const auto id = state.bindings.at(name);
  auto &object = state.namespaces.at(id);
  const auto found = object.fields.find(field);
  const auto value = found == object.fields.end() ? Undefined() : found->second;
  if (object.known_present == 1)
    return value;
  const auto fallback = state.locals.at(name);
  if (object.known_present == 0)
    return Get(fallback, Literal(field), object.may_read_external_fallback);
  return SelectValue(
      object.present, state, [&](State &) { return value; },
      [&](State &) {
        return Get(fallback, Literal(field), object.may_read_external_fallback);
      });
}

Value Lowering::Name(const std::string &name, State &state, size_t offset,
                     bool used) {
  if (name == "range") {
    Fail(offset, "range values are supported only as immediate loop iterables");
    return Undefined();
  }
  if (name == "loop" && !frame_.loops.empty() && frame_.loops.back().filtered) {
    Fail(offset, "filtered-loop metadata is not supported");
    return Undefined();
  }
  if (macros_.count(name)) {
    Fail(offset, "macro objects cannot escape as values");
    return Undefined();
  }
  if (state.bindings.count(name)) {
    Fail(
        offset,
        "namespace objects support field access and defined tests, not JSON values");
    return Undefined();
  }
  const auto found = state.locals.find(name);
  if (found != state.locals.end()) {
    if (used)
      UseExternal(found->second);
    return found->second;
  }
  if (name == "raise_exception")
    return {Literal(""), Tag(ValueTag::Callable), KnownKind::Callable};
  if (name == "strftime_now") {
    RecordProtected("__loom_port_strftime_now");
    const auto capability =
        Get(frame_.environment, Literal("__loom_port_strftime_now"));
    const auto present = Compare("eq", capability.kind, Tag(ValueTag::Mapping));
    const auto callable = Tag(ValueTag::Callable),
               absent = Tag(ValueTag::Undefined), kind = Fresh();
    Line(kind + " = scf.select " + present + ", " + callable + ", " + absent +
         " : i64");
    return {Data(capability), kind};
  }
  return External(name, used, offset);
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

static std::optional<std::vector<size_t>>
FilterArgumentSlots(const Expr &expr,
                    std::initializer_list<std::string_view> names) {
  std::vector<size_t> slots;
  std::vector<bool> bound(names.size());
  bool named = false;
  size_t position = 0;
  for (size_t i = 1; i < expr.args.size(); ++i) {
    const auto keyword = KeywordAt(expr, i);
    size_t slot;
    if (keyword.empty()) {
      slot = named ? names.size() : position++;
    } else {
      named = true;
      slot = std::find(names.begin(), names.end(), keyword) - names.begin();
    }
    if (slot >= names.size() || bound[slot])
      return std::nullopt;
    bound[slot] = true;
    slots.push_back(slot);
  }
  return slots;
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

Value Lowering::Replace(const Value &subject,
                        const std::vector<Value> &arguments, bool method) {
  auto result = Pair("jinja.replace",
                     {Data(subject), subject.kind, Data(arguments[0]),
                      arguments[0].kind, Data(arguments[1]), arguments[1].kind,
                      Data(arguments[2]), arguments[2].kind, Bool(method)},
                     {"buffer", "i64", "buffer", "i64", "buffer", "i64",
                      "buffer", "i64", "i1"});
  SetKnownResultKind(result, KnownKind::String);
  return result;
}

Value Lowering::DictSequence(const Expr &expr, State &state) {
  if (expr.kind == Expr::Kind::Filter && expr.text == "list" &&
      expr.args.size() == 1) {
    Stream pairs;
    if (!PrepareStream(expr.args[0], state, &pairs, true))
      return Undefined();
    return MaterializeStream(pairs, state);
  }

  if (expr.kind != Expr::Kind::Binary || expr.text != "+")
    return Expression(expr, state);
  // Pair lists retain the row type through concatenation inside dict().
  const auto left = DictSequence(expr.args[0], state);
  const auto right = DictSequence(expr.args[1], state);
  for (const auto &part : {left, right})
    Call("jinja.check_dict_pairs", {Data(part), part.kind}, {"buffer", "i64"},
         "i64");
  return {Call("jinja.concat_packed_lists",
               {Data(left), left.kind, Data(right), right.kind},
               {"buffer", "i64", "buffer", "i64"}, "buffer"),
          Tag(ValueTag::PackedList), KnownKind::PackedList};
}

Value Lowering::FormatLiteral(const Expr &method,
                              const std::vector<Value> &args) {
  const Expr &pattern = method.args[0];
  if (pattern.kind != Expr::Kind::String || pattern.text.size() > 65536) {
    Fail(method.offset, "format requires a string literal of at most 64 KiB");
    return Undefined();
  }
  std::string literal;
  auto output = EmptyBuffer();
  size_t automatic = 0, fields = 0;
  bool numbered = false;
  for (size_t i = 0; i < pattern.text.size();) {
    const char ch = pattern.text[i++];
    if (ch != '{' && ch != '}') {
      literal.push_back(ch);
      continue;
    }
    if (i < pattern.text.size() && pattern.text[i] == ch) {
      ++i;
      literal.push_back(ch);
      continue;
    }
    const size_t end = pattern.text.find('}', i);
    if (ch == '}' || end == std::string::npos || ++fields > 256) {
      Fail(method.offset, "format has unmatched braces or too many fields");
      return Undefined();
    }
    size_t slot = 0;
    if (end == i && !numbered) {
      slot = automatic++;
    } else if (end != i && automatic == 0) {
      const auto *first = pattern.text.data() + i;
      const auto *last = pattern.text.data() + end;
      const auto parsed = std::from_chars(first, last, slot);
      if (parsed.ec != std::errc{} || parsed.ptr != last) {
        Fail(method.offset, "format supports plain positional fields only");
        return Undefined();
      }
      numbered = true;
    } else {
      Fail(method.offset, "format cannot mix automatic and numbered fields");
      return Undefined();
    }
    if (slot >= args.size()) {
      Fail(method.offset, "format positional field has no matching argument");
      return Undefined();
    }
    if (!literal.empty()) {
      output = AppendBuffer(output, Literal(literal));
      literal.clear();
    }
    output = AppendBuffer(output, ToString(args[slot]));
    i = end + 1;
  }
  if (!literal.empty())
    output = AppendBuffer(output, Literal(literal));
  return {FinishBuffer(output), Tag(ValueTag::String), KnownKind::String};
}

Value Lowering::Function(const Expr &expr, State &state) {
  if (!expr.args.empty() && expr.args[0].kind == Expr::Kind::Name &&
      macros_.count(expr.args[0].text))
    return MacroCall(expr, state);
  if (!expr.args.empty() && expr.args[0].kind == Expr::Kind::GetAttr) {
    const auto &method = expr.args[0];
    for (size_t i = 1; i < expr.keywords.size(); ++i)
      if (!KeywordAt(expr, i).empty()) {
        Fail(expr.offset,
             "method keyword arguments are not supported: " + method.text);
        return Undefined();
      }
    const auto subject = Expression(method.args[0], state);
    // Undefined fails attribute lookup before call arguments are evaluated;
    // other nonstrings reach the ordinary method/type failure after them.
    if (method.text == "replace")
      Require(Compare("ne", subject.kind, Tag(ValueTag::Undefined)),
              Literal("cannot access a member of Undefined"));
    std::vector<Value> args;
    for (size_t i = 1; i < expr.args.size(); ++i)
      args.push_back(Expression(expr.args[i], state));
    if (method.text == "format")
      return FormatLiteral(method, args);
    if (args.empty() && (method.text == "lower" || method.text == "upper")) {
      Require(Compare("eq", subject.kind, Tag(ValueTag::String)),
              Literal("string method requires a string"));
      uses_casing_ |= !dormant_branch_;
      return {Call("jinja." + method.text, {Data(subject), subject.kind},
                   {"buffer", "i64"}, "buffer"),
              Tag(ValueTag::String), KnownKind::String};
    }
    if (args.empty() && (method.text == "title" || method.text == "split" ||
                         method.text == "splitlines")) {
      Require(Compare("eq", subject.kind, Tag(ValueTag::String)),
              Literal("string method requires a string"));
      uses_casing_ |= !dormant_branch_;
      const auto helper = method.text == "split"
                              ? "jinja.string_split_whitespace"
                              : "jinja.string_" + method.text;
      const auto result = Call(helper, {Data(subject)}, {"buffer"}, "buffer");
      if (method.text == "title")
        return {result, Tag(ValueTag::String), KnownKind::String};
      return {result, Tag(ValueTag::List), KnownKind::List};
    }
    if (method.text == "replace" && (args.size() == 2 || args.size() == 3)) {
      if (args.size() == 2)
        args.push_back(
            {Literal("-1"), Tag(ValueTag::Number), KnownKind::Integer});
      return Replace(subject, args, true);
    }
    if (method.text == "items" && args.empty()) {
      if (items_expression_ != &expr) {
        Fail(expr.offset,
             "items views are supported only as immediate loop iterables");
        return Undefined();
      }
      auto result = TupleResult(Pair("jinja.items",
                                     {Data(subject), subject.kind, Bool(false)},
                                     {"buffer", "i64", "i1"}),
                                subject);
      if (subject.known == KnownKind::PackedMapping)
        SetKnownResultKind(result, KnownKind::PackedList);
      else if (subject.known == KnownKind::Mapping ||
               json_input_values_.count(subject.data))
        SetKnownResultKind(result, KnownKind::List);
      return result;
    }
    if ((method.text == "startswith" || method.text == "endswith") &&
        args.size() == 1)
      return Boolean(
          Call("jinja." + method.text,
               {Data(subject), subject.kind, Data(args[0]), args[0].kind},
               {"buffer", "i64", "buffer", "i64"}, "i1"));
    if (method.text == "split" && args.size() == 1) {
      auto result =
          Pair("jinja.split",
               {Data(subject), subject.kind, Data(args[0]), args[0].kind},
               {"buffer", "i64", "buffer", "i64"});
      SetKnownResultKind(result, KnownKind::List);
      return result;
    }
    if ((method.text == "strip" || method.text == "lstrip" ||
         method.text == "rstrip") &&
        args.size() <= 1) {
      const auto chars = args.empty() ? Value{Literal(""), Tag(ValueTag::None),
                                              KnownKind::None}
                                      : args[0];
      auto result =
          // Only the parser-owned renderer has a validated source and JSON
          // input boundary. Recipes may bind arbitrary byte buffers.
          Pair(product_ == LoweringProduct::Renderer ? "jinja.strip_utf8"
                                                     : "jinja.strip",
               {Data(subject), subject.kind, Data(chars), chars.kind,
                Bool(method.text != "rstrip"), Bool(method.text != "lstrip")},
               {"buffer", "i64", "buffer", "i64", "i1", "i1"});
      SetKnownResultKind(result, KnownKind::String);
      return result;
    }
    if (method.text == "get" && (args.size() == 1 || args.size() == 2)) {
      const auto fallback =
          args.size() == 2
              ? args[1]
              : Value{Literal(""), Tag(ValueTag::None), KnownKind::None};
      auto result =
          args[0].known == KnownKind::String
              ? Pair("jinja.mapping_get_string",
                     {Data(subject), subject.kind, Data(args[0]),
                      Data(fallback), fallback.kind},
                     {"buffer", "i64", "buffer", "buffer", "i64"})
              : Pair("jinja.mapping_get",
                     {Data(subject), subject.kind, Data(args[0]), args[0].kind,
                      Data(fallback), fallback.kind},
                     {"buffer", "i64", "buffer", "i64", "buffer", "i64"});
      result.tuple_data = subject.tuple_data || fallback.tuple_data;
      return result;
    }
    Fail(expr.offset, "unsupported method or arguments: " + method.text);
    return Undefined();
  }
  if (expr.args.empty() || expr.args[0].kind != Expr::Kind::Name) {
    Fail(expr.offset, "only declared template builtins can be called");
    return Undefined();
  }
  const auto &name = expr.args[0].text;
  if (name == "range") {
    Fail(expr.offset,
         "range values are supported only as immediate loop iterables");
    return Undefined();
  }
  for (size_t i = 1; i < expr.keywords.size(); ++i) {
    const auto keyword = KeywordAt(expr, i);
    if (!keyword.empty() &&
        !((name == "raise_exception" && keyword == "message") ||
          (name == "strftime_now" && keyword == "format"))) {
      Fail(expr.offset, "unsupported keyword argument to " + name + ": " +
                            std::string(keyword));
      return Undefined();
    }
  }
  if (name == "dict") {
    if (expr.args.size() == 1)
      return {Literal("{}"), Tag(ValueTag::Mapping), KnownKind::Mapping};
    if (expr.args.size() == 2) {
      const auto pairs = DictSequence(expr.args[1], state);
      return {Call("jinja.dict_from_pairs", {Data(pairs), pairs.kind},
                   {"buffer", "i64"}, "buffer"),
              Tag(ValueTag::PackedMapping), KnownKind::PackedMapping};
    }
  }
  if (name == "raise_exception" && expr.args.size() == 2) {
    const auto diagnostic = ToString(Expression(expr.args[1], state));
    Require(Bool(false), diagnostic);
    return Undefined();
  }
  if (name == "strftime_now" && expr.args.size() == 2 &&
      expr.args[1].kind == Expr::Kind::String) {
    const auto capability = Name(name, state, expr.offset);
    Require(Compare("eq", capability.kind, Tag(ValueTag::Callable)),
            Literal("strftime_now is undefined"));
    const Value object{Data(capability), Tag(ValueTag::Mapping),
                       KnownKind::Mapping};
    const auto format = Get(object, Literal("format"));
    const auto expected = String(expr.args[1].text);
    const auto valid =
        Call("jinja.equal",
             {Data(format), format.kind, Data(expected), expected.kind},
             {"buffer", "i64", "buffer", "i64"}, "i1");
    Require(valid, Literal("unsupported supplied date format"));
    auto result = Get(object, Literal("result"));
    Require(Compare("eq", result.kind, Tag(ValueTag::String)),
            Literal("supplied date result must be a string"));
    SetKnownResultKind(result, KnownKind::String);
    return result;
  }
  Fail(expr.offset, "unsupported call or arguments: " + name);
  return Undefined();
}

bool Lowering::AppendIntegerJson(std::string_view text, bool negate,
                                 std::string &json) {
  const bool negative = !text.empty() && text.front() == '-';
  if (negative)
    text.remove_prefix(1);
  // Owned ASTs can be supplied without the source parser. Keep the runtime
  // serializer for tokens it would need to reject or normalize.
  if (text.empty() || (text.size() > 1 && text.front() == '0') ||
      (negative && negate) ||
      !std::all_of(text.begin(), text.end(),
                   [](char c) { return c >= '0' && c <= '9'; }))
    return false;
  if ((negative || negate) && text != "0")
    json += '-';
  json += text;
  return true;
}

bool Lowering::AppendLiteralJson(const Expr &expr, std::string &json,
                                 bool &tuple_data) {
  using Kind = Expr::Kind;
  switch (expr.kind) {
  case Kind::String:
    if (internal::Utf8PrefixLength(expr.text) != expr.text.size())
      return false;
    json += internal::QuoteJsonString(expr.text, /*short_controls=*/true);
    return true;
  case Kind::Integer:
    return AppendIntegerJson(expr.text, false, json);
  case Kind::Floating: {
    const auto spelling = FloatingSpelling(expr.text, expr.offset);
    json += spelling;
    return !spelling.empty();
  }
  case Kind::Boolean:
    json += expr.text == "true" || expr.text == "True" ? "true" : "false";
    return true;
  case Kind::None:
    json += "null";
    return true;
  case Kind::Unary: {
    if (expr.args.size() != 1 || (expr.text != "-" && expr.text != "+"))
      return false;
    const auto &arg = expr.args.front();
    if (arg.kind == Kind::Integer)
      return AppendIntegerJson(arg.text, expr.text == "-", json);
    if (arg.kind != Kind::Floating)
      return false;
    const auto spelling = FloatingSpelling(
        expr.text == "-" ? "-" + arg.text : arg.text, arg.offset);
    json += spelling;
    return !spelling.empty();
  }
  case Kind::List:
  case Kind::Tuple:
  case Kind::Dict: {
    const bool mapping = expr.kind == Kind::Dict;
    tuple_data |= expr.kind == Kind::Tuple;
    json += mapping ? '{' : '[';
    for (size_t i = 0; i < expr.args.size(); ++i) {
      if (mapping && i % 2 == 0 && expr.args[i].kind != Kind::String)
        return false;
      if (i > 0)
        json += mapping && i % 2 ? ": " : ", ";
      if (!AppendLiteralJson(expr.args[i], json, tuple_data))
        return false;
    }
    json += mapping ? '}' : ']';
    return true;
  }
  default:
    return false;
  }
}

Value Lowering::Collection(const Expr &expr, State &state) {
  const bool mapping = expr.kind == Expr::Kind::Dict;
  const auto kind = mapping                          ? KnownKind::Mapping
                    : expr.kind == Expr::Kind::Tuple ? KnownKind::Tuple
                                                     : KnownKind::List;
  bool tuple_data = expr.kind == Expr::Kind::Tuple;
  // Decision captures can specialize an otherwise literal child.
  if (decision_facts_.empty()) {
    std::string literal;
    if (AppendLiteralJson(expr, literal, tuple_data) && !tuple_data)
      return {Literal(literal),
              Tag(mapping ? ValueTag::Mapping : ValueTag::List), kind,
              tuple_data};
    if (failed_)
      return Undefined();
    tuple_data = expr.kind == Expr::Kind::Tuple;
  }
  std::vector<Value> values;
  std::map<std::string, size_t> mapping_keys;
  auto needs_packed = Bool(expr.kind == Expr::Kind::Tuple);
  for (size_t i = 0; i < expr.args.size(); ++i) {
    if (mapping && i % 2 == 0 && expr.args[i].kind != Expr::Kind::String) {
      Fail(expr.args[i].offset, "mapping literals require string keys");
      return Undefined();
    }
    auto value = Expression(expr.args[i], state);
    tuple_data |= value.tuple_data;
    if (value.known == KnownKind::Unknown) {
      const auto missing = Compare("eq", value.kind, Tag(ValueTag::Undefined));
      const auto packed = Compare("sge", value.kind, Tag(ValueTag::PackedList));
      needs_packed = Or(needs_packed, Or(missing, packed));
    } else if (value.known == KnownKind::Undefined ||
               value.known == KnownKind::PackedList ||
               value.known == KnownKind::PackedMapping ||
               value.known == KnownKind::Tuple) {
      needs_packed = Bool(true);
    }
    if (mapping && i % 2 != 0) {
      const auto &key = expr.args[i - 1].text;
      const auto [existing, inserted] =
          mapping_keys.try_emplace(key, values.size() - 1);
      if (!inserted) {
        values[existing->second + 1] = std::move(value);
        values.pop_back();
        continue;
      }
    }
    values.push_back(std::move(value));
  }
  if (!dormant_branch_ && !frame_.macro && !ConstantBool(needs_packed))
    entrypoint_dynamic_collections_ = true;
  auto result = SelectValue(
      needs_packed, state,
      [&](State &) {
        auto entries = EmptyBuffer();
        auto rows = EmptyBuffer();
        for (const auto &value : values) {
          entries =
              BufferCall("jinja.loop_queue_push",
                         {entries.buffer, entries.used, OffsetAsI64(rows.used)},
                         {"buffer", "offset", "i64"});
          rows = BufferCall("jinja.stream_row_append",
                            {rows.buffer, rows.used, Data(value), value.kind},
                            {"buffer", "offset", "buffer", "i64"});
        }
        return Value{
            Call("jinja.packed_finish",
                 {entries.buffer, entries.used, rows.buffer, rows.used},
                 {"buffer", "offset", "buffer", "offset"}, "buffer"),
            Tag(mapping                          ? ValueTag::PackedMapping
                : expr.kind == Expr::Kind::Tuple ? ValueTag::PackedTuple
                                                 : ValueTag::PackedList),
            mapping                          ? KnownKind::PackedMapping
            : expr.kind == Expr::Kind::Tuple ? KnownKind::Tuple
                                             : KnownKind::PackedList};
      },
      [&](State &) {
        auto json = AppendBuffer(EmptyBuffer(), Literal(mapping ? "{" : "["));
        for (size_t i = 0; i < values.size(); ++i) {
          if (i != 0)
            json = AppendBuffer(json, Literal(mapping && i % 2 ? ": " : ", "));
          const auto &value = values[i];
          const auto serialized =
              Call("jinja.tojson", {Data(value), value.kind, I64(-1)},
                   {"buffer", "i64", "i64"}, "buffer");
          json = AppendBuffer(json, serialized);
        }
        json = AppendBuffer(json, Literal(mapping ? "}" : "]"));
        return Value{FinishBuffer(json),
                     Tag(mapping ? ValueTag::Mapping : ValueTag::List), kind};
      });
  result.tuple_data = tuple_data;
  return result;
}

} // namespace hrx::jinja::internal
