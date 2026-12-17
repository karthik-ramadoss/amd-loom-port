// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::MakeBinary;
using jinja::MakeBoolean;
using jinja::MakeInteger;
using jinja::MakeString;

// Remove only this binding and its dotted fields, never a same-prefix name.
void RemoveBindingRoot(const std::string &root, std::set<std::string> *names) {
  names->erase(root);
  const auto prefix = root + ".";
  for (auto it = names->lower_bound(prefix);
       it != names->end() && it->compare(0, prefix.size(), prefix) == 0;)
    it = names->erase(it);
}

static Expr FactorBooleanTerms(std::vector<std::vector<Expr>> terms) {
  if (terms.empty())
    return MakeBoolean(false);
  if (std::any_of(terms.begin(), terms.end(),
                  [](const auto &term) { return term.empty(); }))
    return MakeBoolean(true);
  std::vector<Expr> groups;
  for (size_t begin = 0; begin < terms.size();) {
    // Only consecutive paths are combined. Their common leading guard stays
    // in its original position, so no later guard is reordered across a
    // source path or evaluated before its short-circuit predecessors.
    size_t end = begin + 1;
    while (end < terms.size() &&
           SameExpressionIgnoringLocations(terms[begin][0], terms[end][0]))
      ++end;
    std::vector<std::vector<Expr>> tails;
    tails.reserve(end - begin);
    for (size_t i = begin; i < end; ++i)
      tails.emplace_back(terms[i].begin() + 1, terms[i].end());
    Expr head = std::move(terms[begin][0]);
    Expr tail = FactorBooleanTerms(std::move(tails));
    if (!(tail.kind == Expr::Kind::Boolean &&
          (tail.text == "true" || tail.text == "True")))
      head = MakeBinary("and", std::move(head), std::move(tail));
    groups.push_back(std::move(head));
    begin = end;
  }
  Expr result = std::move(groups.front());
  for (size_t i = 1; i < groups.size(); ++i)
    result = MakeBinary("or", std::move(result), std::move(groups[i]));
  return result;
}

Expr FactorBooleanPathsImpl(const Expr &expression) {
  std::vector<std::vector<Expr>> terms;
  const auto flatten_or = [&](auto &&self, const Expr &item) -> void {
    if (IsBinary(item, "or")) {
      self(self, item.args[0]);
      self(self, item.args[1]);
      return;
    }
    terms.emplace_back();
    const auto flatten_and = [&](auto &&and_self, const Expr &part) -> void {
      if (IsBinary(part, "and")) {
        and_self(and_self, part.args[0]);
        and_self(and_self, part.args[1]);
      } else {
        terms.back().push_back(part);
      }
    };
    flatten_and(flatten_and, item);
  };
  flatten_or(flatten_or, expression);
  return FactorBooleanTerms(std::move(terms));
}

std::optional<bool> Truth(const Value &value) {
  if (value.boolean)
    return value.boolean;
  if (value.string)
    return !value.string->empty();
  return value.truth;
}

Expr Name(std::string name, SourceRange range) {
  return jinja::MakeName(std::move(name), range.begin, range.end);
}
Expr Length(Expr value) {
  Expr result;
  result.kind = Expr::Kind::Filter;
  result.text = "length";
  result.args.push_back(std::move(value));
  return result;
}
SourceRange Range(const Expr &expression) {
  return {expression.offset, expression.end};
}
TextFormatPart Literal(std::string bytes, SourceRange range) {
  TextFormatPart result;
  result.literal = std::move(bytes);
  result.source = range;
  return result;
}
void Append(Parts *parts, TextFormatPart part) {
  if (part.capture == TextCapture::Literal && part.literal.empty())
    return;
  if (!parts->empty() && parts->back().capture == TextCapture::Literal &&
      part.capture == TextCapture::Literal) {
    parts->back().literal += part.literal;
    parts->back().source.end = part.source.end;
  } else {
    parts->push_back(std::move(part));
  }
}
std::optional<TextCapture> Capture(Origin origin) {
  switch (origin) {
  case Origin::Content:
    return TextCapture::Content;
  case Origin::Reasoning:
    return TextCapture::Reasoning;
  case Origin::FunctionName:
    return TextCapture::FunctionName;
  case Origin::Function:
  case Origin::Call:
    return std::nullopt;
  case Origin::Arguments:
    return TextCapture::Arguments;
  case Origin::ArgumentKey:
    return TextCapture::ArgumentKey;
  case Origin::ArgumentValue:
    return TextCapture::ArgumentValue;
  default:
    return std::nullopt;
  }
}
bool IsFuture(Origin origin) {
  return origin == Origin::Content || origin == Origin::Reasoning ||
         origin == Origin::Calls || origin == Origin::Call ||
         origin == Origin::Function || origin == Origin::FunctionName ||
         origin == Origin::Arguments || origin == Origin::ArgumentKeys ||
         origin == Origin::ArgumentItems || origin == Origin::ArgumentKey ||
         origin == Origin::ArgumentValue;
}
std::string SemanticName(Origin origin) {
  switch (origin) {
  case Origin::Content:
    return "__text_future_content";
  case Origin::Reasoning:
    return "__text_future_reasoning";
  case Origin::Calls:
    return "__text_future_calls";
  case Origin::Call:
    return "__text_future_call";
  case Origin::Function:
    return "__text_future_function";
  case Origin::FunctionName:
    return "__text_future_function_name";
  case Origin::Arguments:
    return "__text_future_arguments";
  case Origin::ArgumentKey:
    return "__text_future_argument_key";
  case Origin::ArgumentValue:
    return "__text_future_argument_value";
  case Origin::RepeatFirst:
    return "__text_future_repeat_first";
  case Origin::RepeatIndex:
    return "__text_future_repeat_index";
  case Origin::RepeatLast:
    return "__text_future_repeat_last";
  case Origin::ArgumentLast:
    return "__text_future_argument_last";
  default:
    return "__text_future_unknown";
  }
}
Value Constant(std::string string, const Expr &source) {
  Value value;
  value.origin = Origin::Request;
  value.expression = MakeString(string);
  value.expression.offset = source.offset;
  value.expression.end = source.end;
  value.string = std::move(string);
  value.defined = true;
  value.string_result = true;
  return value;
}
Value Constant(bool boolean, const Expr &source) {
  Value value;
  value.origin = Origin::Request;
  value.expression = MakeBoolean(boolean);
  value.expression.offset = source.offset;
  value.expression.end = source.end;
  value.boolean = boolean;
  value.defined = true;
  return value;
}
Value Constant(const char *string, const Expr &source) {
  return Constant(std::string(string), source);
}
std::optional<std::string> MemberName(const Expr &expression) {
  if (expression.kind == Expr::Kind::GetAttr)
    return expression.text;
  if (expression.kind == Expr::Kind::GetItem && expression.args.size() == 2 &&
      expression.args[1].kind == Expr::Kind::String)
    return expression.args[1].text;
  return std::nullopt;
}
const Expr *RoleReceiver(const Expr &expression) {
  if (MemberName(expression) == "role" && !expression.args.empty())
    return &expression.args[0];
  if (expression.kind != Expr::Kind::Call || expression.args.size() != 2)
    return nullptr;
  const auto &callee = expression.args[0];
  const auto &member = expression.args[1];
  if (callee.kind == Expr::Kind::GetAttr && callee.text == "get" &&
      callee.args.size() == 1 &&
      std::all_of(expression.keywords.begin(), expression.keywords.end(),
                  [](const auto &keyword) { return keyword.empty(); }) &&
      member.kind == Expr::Kind::String && member.text == "role")
    return &callee.args[0];
  return nullptr;
}
bool HasCapture(const Parts &parts, TextCapture capture) {
  for (const auto &part : parts) {
    if (part.capture == capture || HasCapture(part.body, capture) ||
        HasCapture(part.otherwise, capture))
      return true;
  }
  return false;
}
const TextFormatPart *FindCapture(const Parts &parts, TextCapture capture) {
  for (const auto &part : parts) {
    if (part.capture == capture)
      return &part;
    if (auto *found = FindCapture(part.body, capture))
      return found;
    if (auto *found = FindCapture(part.otherwise, capture))
      return found;
  }
  return nullptr;
}
bool IsBinary(const Expr &expression, std::string_view op) {
  return expression.kind == Expr::Kind::Binary && expression.text == op &&
         expression.args.size() == 2;
}

bool IsNegationOf(const Expr &expression, const Expr &operand) {
  return expression.kind == Expr::Kind::Unary && expression.text == "not" &&
         expression.args.size() == 1 &&
         SameExpressionIgnoringLocations(expression.args[0], operand);
}

bool ContainsGuard(const std::vector<Expr> &guards, const Expr &guard) {
  return std::any_of(guards.begin(), guards.end(), [&](const Expr &prior) {
    return SameExpressionIgnoringLocations(prior, guard);
  });
}

bool IsAppendPreservingSequence(const Value &value) {
  return value.origin == Origin::Messages && value.append_preserving;
}

bool SameGuards(const std::vector<Expr> &a, const std::vector<Expr> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!SameExpressionIgnoringLocations(a[i], b[i]))
      return false;
  return true;
}
bool HasStatementError(const Parts &parts) {
  for (const auto &part : parts)
    if (!part.body_error_statements.body.empty() ||
        !part.otherwise_error_statements.body.empty() ||
        HasStatementError(part.body) || HasStatementError(part.otherwise))
      return true;
  return false;
}
static bool SameErrorStatements(const Template &a, const Template &b) {
  if (a.body.size() != b.body.size())
    return false;
  // Construction retains exactly one childless, unfiltered For header.
  for (size_t i = 0; i < a.body.size(); ++i)
    if (a.body[i].kind != b.body[i].kind || a.body[i].text != b.body[i].text ||
        !SameExpressionIgnoringLocations(a.body[i].expression,
                                         b.body[i].expression))
      return false;
  return true;
}
bool SameCodec(const TextValueCodec &a, const TextValueCodec &b) {
  return a.wire == b.wire && a.trim == b.trim &&
         a.string_open == b.string_open && a.string_close == b.string_close &&
         a.python_none == b.python_none;
}
bool SameErrorPattern(const Parts &a, const Parts &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].capture != b[i].capture || a[i].literal != b[i].literal ||
        a[i].explicit_argument_string != b[i].explicit_argument_string ||
        a[i].direct_call_repetition != b[i].direct_call_repetition ||
        a[i].value_codec.has_value() != b[i].value_codec.has_value() ||
        (a[i].value_codec &&
         !SameCodec(*a[i].value_codec, *b[i].value_codec)) ||
        !SameExpressionIgnoringLocations(a[i].predicate, b[i].predicate) ||
        !SameExpressionIgnoringLocations(a[i].value_expression,
                                         b[i].value_expression) ||
        !SameExpressionIgnoringLocations(a[i].body_error, b[i].body_error) ||
        !SameExpressionIgnoringLocations(a[i].otherwise_error,
                                         b[i].otherwise_error) ||
        !SameErrorStatements(a[i].body_error_statements,
                             b[i].body_error_statements) ||
        !SameErrorStatements(a[i].otherwise_error_statements,
                             b[i].otherwise_error_statements) ||
        !SameErrorPattern(a[i].body, b[i].body) ||
        !SameErrorPattern(a[i].otherwise, b[i].otherwise))
      return false;
  return true;
}
Expr Conjunction(const std::vector<Expr> &guards) {
  Expr result = MakeBoolean(true);
  for (const auto &guard : guards)
    result = MakeBinary("and", std::move(result), guard);
  return result;
}
Node Selection(size_t id, TextStartupMode mode) {
  Node node;
  node.kind = Node::Kind::Output;
  node.expression.kind = Expr::Kind::List;
  node.expression.args = {MakeInteger(id),
                          MakeInteger(static_cast<size_t>(mode))};
  return node;
}
Node UnmatchedSelection() {
  Node node;
  node.kind = Node::Kind::Output;
  node.expression.kind = Expr::Kind::Call;
  node.expression.args = {
      Name("raise_exception"),
      MakeString("active request has no source-qualified text format")};
  node.expression.keywords.resize(2);
  return node;
}
bool HasOutput(const std::vector<Node> &nodes) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Output || node.kind == Node::Kind::Text)
      return true;
    if (node.kind != Node::Kind::Macro &&
        (HasOutput(node.body) || HasOutput(node.otherwise)))
      return true;
  }
  return false;
}
bool Raises(const std::vector<Node> &nodes) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Output &&
        node.expression.kind == Expr::Kind::Call &&
        !node.expression.args.empty() &&
        node.expression.args[0].kind == Expr::Kind::Name &&
        node.expression.args[0].text == "raise_exception")
      return true;
    if (Raises(node.body) || Raises(node.otherwise))
      return true;
  }
  return false;
}

namespace {
constexpr std::string_view kFrameWhitespace = " \t\r\n";
} // namespace

bool IsFrameWhitespace(std::string_view value) {
  return value.find_first_not_of(kFrameWhitespace) == std::string_view::npos;
}

std::string_view TrimFrameWhitespaceLeft(std::string_view value) {
  const auto first = value.find_first_not_of(kFrameWhitespace);
  return first == std::string_view::npos ? value.substr(value.size())
                                         : value.substr(first);
}

std::string_view TrimFrameWhitespace(std::string_view value) {
  value = TrimFrameWhitespaceLeft(value);
  const auto last = value.find_last_not_of(kFrameWhitespace);
  return value.substr(0, last == std::string_view::npos ? 0 : last + 1);
}

bool TaggedSpace(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
std::string_view TrimTaggedLeft(std::string_view value) {
  while (!value.empty() && TaggedSpace(value.front()))
    value.remove_prefix(1);
  return value;
}
std::string_view TrimTagged(std::string_view value) {
  value = TrimTaggedLeft(value);
  while (!value.empty() && TaggedSpace(value.back()))
    value.remove_suffix(1);
  return value;
}

jinja::Expr FactorBooleanPathsForTesting(jinja::Expr expression) {
  return FactorBooleanPathsImpl(expression);
}

} // namespace hrx::text::analysis::internal
