// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"
#include "lib/jinja/encoding.h"
#include "lib/jinja/parser.h"

#include <algorithm>
#include <map>

namespace hrx::jinja::internal {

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
