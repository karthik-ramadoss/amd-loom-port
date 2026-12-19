// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"
#include "lib/jinja/ast_tools.h"

#include <charconv>

namespace hrx::jinja::internal {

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

} // namespace hrx::jinja::internal
