// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/template_analysis.h"
#include "lib/text/serve/control_module.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/serve/format_dispatch.h"
#include "lib/text/serve/native_bindings.h"
#include "lib/text/serve/pattern_lowering.h"
#include "lib/jinja/source_template.h"
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace hrx::text::serve {
using hrx::jinja::internal::LoomText;
using hrx::jinja::internal::SymbolRef;
namespace {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace internal;
using hrx::jinja::MakeMember;
using hrx::jinja::MakeName;
using TurnParts = std::vector<TextFormatPart>;
Expr TurnInt(int value) {
  Expr e;
  e.kind = Expr::Kind::Integer;
  e.text = std::to_string(value);
  return e;
}
// Recipe equality deliberately retains source locations: namespace constructors
// and closed regions use their original identity even when emitted text
// matches.
bool SameRecipeExpression(const Expr &a, const Expr &b) {
  return a.kind == b.kind && a.text == b.text && a.offset == b.offset &&
         a.end == b.end && a.keywords == b.keywords &&
         a.comparison_operators == b.comparison_operators &&
         a.args.size() == b.args.size() &&
         std::equal(a.args.begin(), a.args.end(), b.args.begin(),
                    SameRecipeExpression);
}
bool SameRecipeNode(const Node &a, const Node &b) {
  return a.kind == b.kind && a.text == b.text && a.offset == b.offset &&
         a.end == b.end && SameRecipeExpression(a.expression, b.expression) &&
         a.predicate.has_value() == b.predicate.has_value() &&
         (!a.predicate || SameRecipeExpression(*a.predicate, *b.predicate)) &&
         a.parameters == b.parameters &&
         a.defaults.size() == b.defaults.size() &&
         std::equal(a.defaults.begin(), a.defaults.end(), b.defaults.begin(),
                    SameRecipeExpression) &&
         a.body.size() == b.body.size() &&
         std::equal(a.body.begin(), a.body.end(), b.body.begin(),
                    SameRecipeNode) &&
         a.otherwise.size() == b.otherwise.size() &&
         std::equal(a.otherwise.begin(), a.otherwise.end(), b.otherwise.begin(),
                    SameRecipeNode);
}
bool SameRecipe(const Template &a, const Template &b) {
  return a.body.size() == b.body.size() &&
         std::equal(a.body.begin(), a.body.end(), b.body.begin(),
                    SameRecipeNode);
}
std::optional<bool> TurnTruth(const Expr &e) {
  if (e.kind == Expr::Kind::Boolean)
    return e.text == "true";
  return std::nullopt;
}
Expr TurnSimplify(Expr e, const TextFormatAnalysis &analysis,
                  const std::vector<Expr> &guards, std::optional<bool> first,
                  std::optional<int> calls = {}) {
  const auto is_calls = [&](const Expr &value) {
    const auto it = analysis.predicate_bindings.find(value.text);
    return value.kind == Expr::Kind::Name &&
           it != analysis.predicate_bindings.end() &&
           it->second == TextCapture::CallsValue;
  };
  // Native completion introduces either no call member or an actual list.
  // Preserve the wider legacy folding domain only when a call count is known.
  if (e.kind == Expr::Kind::Test && !e.args.empty() && is_calls(e.args[0])) {
    if (e.args.size() == 1 || calls) {
      if (e.text == "iterable" || e.text == "sequence")
        return MakeBoolean(true);
      if (e.text == "mapping" || e.text == "none" || e.text == "string" ||
          e.text == "number" || e.text == "boolean" || e.text == "true" ||
          e.text == "false")
        return MakeBoolean(false);
    }
    if (calls) {
      if (e.text == "defined")
        return MakeBoolean(*calls != 0);
      if (e.text == "undefined")
        return MakeBoolean(*calls == 0);
    }
  }
  if (calls) {
    if (e.kind == Expr::Kind::Filter && e.text == "length" &&
        e.args.size() == 1 && is_calls(e.args[0]))
      return TurnInt(*calls);
    if (is_calls(e))
      return MakeBoolean(*calls != 0);
  }
  for (const auto &guard : guards) {
    if (SameExpressionIgnoringLocations(e, guard))
      return MakeBoolean(true);
    if (guard.kind == Expr::Kind::Unary && guard.text == "not" &&
        guard.args.size() == 1 &&
        SameExpressionIgnoringLocations(e, guard.args[0]))
      return MakeBoolean(false);
  }
  if (first && e.kind == Expr::Kind::Name) {
    const auto it = analysis.predicate_bindings.find(e.text);
    if (it != analysis.predicate_bindings.end()) {
      if (it->second == TextCapture::RepeatFirst)
        return MakeBoolean(*first);
      if (*first && it->second == TextCapture::RepeatIndex)
        return TurnInt(0);
    }
  }
  for (auto &arg : e.args)
    arg = TurnSimplify(std::move(arg), analysis, guards, first, calls);
  if (e.kind == Expr::Kind::Unary && e.text == "not" && e.args.size() == 1)
    if (auto value = TurnTruth(e.args[0]))
      return MakeBoolean(!*value);
  if (e.kind == Expr::Kind::Binary && e.args.size() == 2) {
    if (e.args[0].kind == Expr::Kind::Integer &&
        e.args[1].kind == Expr::Kind::Integer) {
      if (e.text == "==")
        return MakeBoolean(e.args[0].text == e.args[1].text);
      if (e.text == "!=")
        return MakeBoolean(e.args[0].text != e.args[1].text);
    }
    const auto a = TurnTruth(e.args[0]), b = TurnTruth(e.args[1]);
    if (e.text == "and") {
      if (a)
        return *a ? e.args[1] : MakeBoolean(false);
      if (b && *b)
        return e.args[0];
    }
    if (e.text == "or") {
      if (a)
        return *a ? MakeBoolean(true) : e.args[1];
      if (b && !*b)
        return e.args[0];
    }
  }
  if (e.kind == Expr::Kind::Conditional && e.args.size() == 3)
    if (auto condition = TurnTruth(e.args[0]))
      return e.args[*condition ? 1 : 2];
  return e;
}
bool TurnPromptOwned(const TextFormatPart &part,
                     const TextFormatAnalysis &analysis) {
  const auto same_range = [](SourceRange a, SourceRange b) {
    return a.begin == b.begin && a.end == b.end;
  };
  const auto expression = [&](const TextFormatPart &value,
                              const TextPromptPrefix &prefix) {
    return value.capture == TextCapture::Expression &&
           same_range(value.source, prefix.expression_source) &&
           ((!prefix.macro_call &&
             value.value_expression.kind == Expr::Kind::Name &&
             value.value_expression.text == prefix.capture_binding) ||
            (prefix.macro_call &&
             value.value_expression.kind == Expr::Kind::Call &&
             value.value_expression.args.size() == 1 &&
             value.value_expression.args[0].kind == Expr::Kind::Name &&
             value.value_expression.args[0].text == prefix.capture_binding)) &&
           value.body.empty() && value.otherwise.empty() &&
           !value.HasBodyError() && !value.HasOtherwiseError();
  };
  for (const auto &prefix : analysis.completion_prompt_prefixes) {
    if (expression(part, prefix))
      return true;
    if (part.capture == TextCapture::Choice &&
        same_range(part.source, prefix.choice_source) && !part.HasBodyError() &&
        !part.HasOtherwiseError() && part.body.size() == 1 &&
        part.otherwise.empty() && expression(part.body.front(), prefix))
      return true;
  }
  return false;
}

bool TurnNodesSame(const std::vector<Node> &a, const std::vector<Node> &b);
void TurnSimplifyError(Template *statements, const TextFormatAnalysis &analysis,
                       const std::vector<Expr> &guards,
                       std::optional<bool> first, std::optional<int> calls) {
  // Statement errors own only the childless For header checked by Parts.
  for (auto &node : statements->body)
    node.expression = TurnSimplify(std::move(node.expression), analysis, guards,
                                   first, calls);
}
TurnParts TurnSimplifyParts(TurnParts parts, const TextFormatAnalysis &analysis,
                            const std::vector<Expr> &guards,
                            std::optional<bool> first = {},
                            std::optional<int> calls = {}) {
  TurnParts result;
  for (auto &part : parts) {
    // Check original source identities before simplifying or flattening Parts.
    // Only the late completion copy drops this region; full recipes retain it.
    if (TurnPromptOwned(part, analysis))
      continue;
    part.predicate =
        TurnSimplify(std::move(part.predicate), analysis, guards, first, calls);
    part.value_expression = TurnSimplify(std::move(part.value_expression),
                                         analysis, guards, first, calls);
    part.body_error = TurnSimplify(std::move(part.body_error), analysis, guards,
                                   first, calls);
    part.otherwise_error = TurnSimplify(std::move(part.otherwise_error),
                                        analysis, guards, first, calls);
    TurnSimplifyError(&part.body_error_statements, analysis, guards, first,
                      calls);
    TurnSimplifyError(&part.otherwise_error_statements, analysis, guards, first,
                      calls);
    part.body =
        TurnSimplifyParts(std::move(part.body), analysis, guards, first, calls);
    part.otherwise = TurnSimplifyParts(std::move(part.otherwise), analysis,
                                       guards, first, calls);
    if (part.capture == TextCapture::Choice) {
      if (auto selected = TurnTruth(part.predicate)) {
        if (!(*selected ? part.HasBodyError() : part.HasOtherwiseError())) {
          auto &body = *selected ? part.body : part.otherwise;
          result.insert(result.end(), body.begin(), body.end());
          continue;
        }
      }
    }
    result.push_back(std::move(part));
  }
  return result;
}
bool TurnPartsSame(const TurnParts &a, const TurnParts &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].capture != b[i].capture || a[i].literal != b[i].literal ||
        a[i].explicit_argument_string != b[i].explicit_argument_string ||
        !SameExpressionIgnoringLocations(a[i].predicate, b[i].predicate) ||
        !SameExpressionIgnoringLocations(a[i].value_expression,
                                         b[i].value_expression) ||
        !SameExpressionIgnoringLocations(a[i].body_error, b[i].body_error) ||
        !SameExpressionIgnoringLocations(a[i].otherwise_error,
                                         b[i].otherwise_error) ||
        !TurnNodesSame(a[i].body_error_statements.body,
                       b[i].body_error_statements.body) ||
        !TurnNodesSame(a[i].otherwise_error_statements.body,
                       b[i].otherwise_error_statements.body) ||
        !TurnPartsSame(a[i].body, b[i].body) ||
        !TurnPartsSame(a[i].otherwise, b[i].otherwise))
      return false;
  }
  return true;
}
bool TurnCallCapture(TextCapture c) {
  return c == TextCapture::FunctionName || c == TextCapture::Arguments ||
         c == TextCapture::CallRecord || c == TextCapture::FunctionRecord ||
         c == TextCapture::ArgumentKey || c == TextCapture::ArgumentValue;
}
bool TurnExprCapture(const Expr &e, const TextFormatAnalysis &analysis,
                     bool call) {
  if (e.kind == Expr::Kind::Name) {
    auto it = analysis.predicate_bindings.find(e.text);
    if (it != analysis.predicate_bindings.end()) {
      if (call && TurnCallCapture(it->second))
        return true;
      if (!call && (it->second == TextCapture::Content ||
                    it->second == TextCapture::Reasoning ||
                    it->second == TextCapture::CallsValue ||
                    it->second == TextCapture::RepeatLast))
        return true;
    }
  }
  for (const auto &arg : e.args)
    if (TurnExprCapture(arg, analysis, call))
      return true;
  return false;
}
bool TurnCallsName(const Expr &e, const TextFormatAnalysis &analysis) {
  const auto it = analysis.predicate_bindings.find(e.text);
  return e.kind == Expr::Kind::Name &&
         it != analysis.predicate_bindings.end() &&
         it->second == TextCapture::CallsValue;
}
bool TurnCallsPresence(const Expr &e, const TextFormatAnalysis &analysis,
                       bool truth_context) {
  if (TurnCallsName(e, analysis))
    return truth_context;
  // Only the complete Boolean comparison observes presence. Successful
  // render_tool fragments are nonempty, so their concatenation and the actual
  // call list agree on zero/nonzero length, never on arbitrary cardinality.
  if (e.kind == Expr::Kind::Binary && e.text == ">" && e.args.size() == 2 &&
      e.args[1].kind == Expr::Kind::Integer && e.args[1].text == "0" &&
      e.args[0].kind == Expr::Kind::Filter && e.args[0].text == "length" &&
      e.args[0].args.size() == 1 && TurnCallsName(e.args[0].args[0], analysis))
    return true;
  if (e.kind == Expr::Kind::Unary && e.text == "not" && e.args.size() == 1)
    return TurnCallsPresence(e.args[0], analysis, true);
  if (e.kind == Expr::Kind::Binary && (e.text == "and" || e.text == "or") &&
      e.args.size() == 2)
    return TurnCallsPresence(e.args[0], analysis, truth_context) &&
           TurnCallsPresence(e.args[1], analysis, truth_context);
  if (e.kind == Expr::Kind::Conditional && e.args.size() == 3)
    return TurnCallsPresence(e.args[0], analysis, true) &&
           TurnCallsPresence(e.args[1], analysis, truth_context) &&
           TurnCallsPresence(e.args[2], analysis, truth_context);
  if (e.kind == Expr::Kind::Test && !e.args.empty() &&
      TurnCallsName(e.args[0], analysis))
    return e.args.size() == 1 &&
           (e.text == "defined" || e.text == "undefined" || e.text == "none" ||
            e.text == "iterable" || e.text == "sequence" ||
            e.text == "mapping");
  // The optional truthy boolean selector can also replace an empty collection.
  // Both the source collection and its native fragment are then false; visit
  // fallback and selector too, since their eager evaluation is observable.
  if (truth_context && e.kind == Expr::Kind::Filter &&
      (e.text == "default" || e.text == "d") && !e.args.empty()) {
    for (const auto &arg : e.args)
      if (!TurnCallsPresence(arg, analysis, true))
        return false;
    return true;
  }
  for (const auto &arg : e.args)
    if (!TurnCallsPresence(arg, analysis, false))
      return false;
  return true;
}
bool TurnCallsRepresentable(const TurnParts &parts,
                            const TextFormatAnalysis &analysis,
                            size_t *offset) {
  for (const auto &part : parts) {
    if (!TurnCallsPresence(part.predicate, analysis, true) ||
        !TurnCallsPresence(part.value_expression, analysis, false) ||
        !TurnCallsPresence(part.body_error, analysis, false) ||
        !TurnCallsPresence(part.otherwise_error, analysis, false)) {
      *offset = part.source.begin;
      return false;
    }
    for (const auto *statements :
         {&part.body_error_statements, &part.otherwise_error_statements})
      for (const auto &node : statements->body)
        if (!TurnCallsPresence(node.expression, analysis, false)) {
          *offset = node.offset;
          return false;
        }
    // The source loop itself is replaced by actual native formatted records.
    // Its per-call body is checked separately against render_tool's inputs.
    if (part.capture != TextCapture::RepeatCalls &&
        (!TurnCallsRepresentable(part.body, analysis, offset) ||
         !TurnCallsRepresentable(part.otherwise, analysis, offset)))
      return false;
  }
  return true;
}
const Expr *TurnValidationError(const TurnParts &parts, const Expr &success,
                                bool *statement_error) {
  for (const auto &part : parts) {
    if (part.capture == TextCapture::Choice) {
      if (SameExpressionIgnoringLocations(success, part.predicate) &&
          part.HasOtherwiseError()) {
        if (!part.otherwise_error_statements.body.empty()) {
          *statement_error = true;
          return nullptr;
        }
        return &part.otherwise_error;
      }
      if (success.kind == Expr::Kind::Unary && success.text == "not" &&
          success.args.size() == 1 &&
          SameExpressionIgnoringLocations(success.args[0], part.predicate) &&
          part.HasBodyError()) {
        if (!part.body_error_statements.body.empty()) {
          *statement_error = true;
          return nullptr;
        }
        return &part.body_error;
      }
    }
    if (const auto *error =
            TurnValidationError(part.body, success, statement_error))
      return error;
    if (*statement_error)
      return nullptr;
    if (const auto *error =
            TurnValidationError(part.otherwise, success, statement_error))
      return error;
    if (*statement_error)
      return nullptr;
  }
  return nullptr;
}
bool TurnStatementCapture(const Template &statements,
                          const TextFormatAnalysis &analysis, bool call) {
  for (const auto &node : statements.body)
    if (TurnExprCapture(node.expression, analysis, call))
      return true;
  return false;
}
bool TurnCallDependent(const TextFormatPart &part,
                       const TextFormatAnalysis &analysis) {
  if (TurnCallCapture(part.capture) ||
      part.capture == TextCapture::RepeatArguments ||
      TurnExprCapture(part.predicate, analysis, true) ||
      TurnExprCapture(part.value_expression, analysis, true) ||
      TurnExprCapture(part.body_error, analysis, true) ||
      TurnExprCapture(part.otherwise_error, analysis, true) ||
      TurnStatementCapture(part.body_error_statements, analysis, true) ||
      TurnStatementCapture(part.otherwise_error_statements, analysis, true))
    return true;
  for (const auto &p : part.body)
    if (TurnCallDependent(p, analysis))
      return true;
  for (const auto &p : part.otherwise)
    if (TurnCallDependent(p, analysis))
      return true;
  return false;
}
// A call-dependent choice can share content-dependent bytes before either
// call record. Remove those bytes from both arms without reordering output.
TurnParts TakeCommonCallPrefix(TurnParts *yes, TurnParts *no) {
  TurnParts shared;
  while (!yes->empty() && !no->empty()) {
    auto &a = yes->front();
    auto &b = no->front();
    if (TurnPartsSame({a}, {b})) {
      shared.push_back(std::move(a));
      yes->erase(yes->begin());
      no->erase(no->begin());
      continue;
    }
    if (a.capture == TextCapture::Literal &&
        b.capture == TextCapture::Literal) {
      const auto end = std::mismatch(a.literal.begin(), a.literal.end(),
                                     b.literal.begin(), b.literal.end())
                           .first;
      const size_t size = end - a.literal.begin();
      if (size) {
        auto literal = a;
        literal.literal.resize(size);
        shared.push_back(std::move(literal));
        a.literal.erase(0, size);
        b.literal.erase(0, size);
      }
      if (a.literal.empty())
        yes->erase(yes->begin());
      if (b.literal.empty())
        no->erase(no->begin());
    } else if (a.capture == TextCapture::Choice &&
               b.capture == TextCapture::Choice && !a.HasBodyError() &&
               !a.HasOtherwiseError() && !b.HasBodyError() &&
               !b.HasOtherwiseError() &&
               SameExpressionIgnoringLocations(a.predicate, b.predicate)) {
      auto choice = a;
      choice.body = TakeCommonCallPrefix(&a.body, &b.body);
      choice.otherwise = TakeCommonCallPrefix(&a.otherwise, &b.otherwise);
      const bool retained = !choice.body.empty() || !choice.otherwise.empty();
      if (retained)
        shared.push_back(std::move(choice));
      // The common prefix still evaluates this predicate. If its two residual
      // arms emit the same thing, the formatter can emit it unconditionally.
      const auto collapse = [&](TurnParts *parts) {
        auto &leading = parts->front();
        if (retained && TurnPartsSame(leading.body, leading.otherwise)) {
          auto residual = std::move(leading.body);
          parts->erase(parts->begin());
          parts->insert(parts->begin(), residual.begin(), residual.end());
        }
      };
      collapse(yes);
      collapse(no);
    }
    break;
  }
  return shared;
}

// Factor only a source prefix independent of the current call record. Choice
// arms can contribute different prefixes when their remaining call is
// identical.
bool TurnArgumentShapeTest(const Expr &expr,
                           const TextFormatAnalysis &analysis) {
  if (expr.kind == Expr::Kind::Unary && expr.text == "not" &&
      expr.args.size() == 1)
    return TurnArgumentShapeTest(expr.args[0], analysis);
  if (expr.kind == Expr::Kind::Binary && expr.args.size() == 2 &&
      (expr.text == "and" || expr.text == "or"))
    return TurnArgumentShapeTest(expr.args[0], analysis) &&
           TurnArgumentShapeTest(expr.args[1], analysis);
  if (expr.kind != Expr::Kind::Test || expr.args.size() != 1 ||
      expr.args[0].kind != Expr::Kind::Name ||
      (expr.text != "mapping" && expr.text != "string" &&
       expr.text != "iterable" && expr.text != "sequence"))
    return false;
  const auto binding = analysis.predicate_bindings.find(expr.args[0].text);
  return binding != analysis.predicate_bindings.end() &&
         binding->second == TextCapture::Arguments;
}
bool TurnSplitCall(const TurnParts &parts, const TextFormatAnalysis &analysis,
                   TurnParts *prefix, TurnParts *body) {
  for (size_t i = 0; i < parts.size(); ++i) {
    const auto &part = parts[i];
    if (!TurnCallDependent(part, analysis)) {
      prefix->push_back(part);
      continue;
    }
    const bool call_predicate = TurnExprCapture(part.predicate, analysis, true);
    if (part.capture == TextCapture::Choice && !part.HasBodyError() &&
        !part.HasOtherwiseError() &&
        (!call_predicate || TurnArgumentShapeTest(part.predicate, analysis))) {
      TurnParts yes_prefix, no_prefix, yes_body, no_body;
      if (!TurnSplitCall(part.body, analysis, &yes_prefix, &yes_body) ||
          !TurnSplitCall(part.otherwise, analysis, &no_prefix, &no_body))
        return false;
      auto choice = part;
      if (call_predicate) {
        auto common = TakeCommonCallPrefix(&yes_prefix, &no_prefix);
        prefix->insert(prefix->end(), common.begin(), common.end());
        yes_prefix.insert(yes_prefix.end(), yes_body.begin(), yes_body.end());
        no_prefix.insert(no_prefix.end(), no_body.begin(), no_body.end());
        choice.body = std::move(yes_prefix);
        choice.otherwise = std::move(no_prefix);
        body->push_back(std::move(choice));
      } else {
        if (!TurnPartsSame(yes_body, no_body))
          return false;
        choice.body = std::move(yes_prefix);
        choice.otherwise = std::move(no_prefix);
        prefix->push_back(std::move(choice));
        *body = std::move(yes_body);
      }
    } else {
      body->push_back(part);
    }
    body->insert(body->end(), parts.begin() + i + 1, parts.end());
    return true;
  }
  return true;
}
std::string TurnCommonSuffix(std::string a, std::string_view b) {
  size_t count = 0;
  while (count < a.size() && count < b.size() &&
         a[a.size() - count - 1] == b[b.size() - count - 1])
    ++count;
  return a.substr(a.size() - count);
}
std::string TurnLiteralSuffix(const TurnParts &parts) {
  std::string result;
  for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
    if (it->capture == TextCapture::Literal) {
      result = it->literal + result;
    } else if (it->capture == TextCapture::Choice) {
      return TurnCommonSuffix(TurnLiteralSuffix(it->body),
                              TurnLiteralSuffix(it->otherwise)) +
             result;
    } else {
      break;
    }
  }
  return result;
}
bool TurnRemoveSuffix(TurnParts *parts, std::string_view suffix) {
  size_t remaining = suffix.size();
  for (size_t i = parts->size(); i-- > 0 && remaining;) {
    auto &part = (*parts)[i];
    if (part.capture == TextCapture::Literal) {
      const auto count = std::min(remaining, part.literal.size());
      if (std::string_view(part.literal).substr(part.literal.size() - count) !=
          suffix.substr(remaining - count, count))
        return false;
      part.literal.resize(part.literal.size() - count);
      remaining -= count;
    } else if (part.capture == TextCapture::Choice) {
      if (!TurnRemoveSuffix(&part.body, suffix.substr(0, remaining)) ||
          !TurnRemoveSuffix(&part.otherwise, suffix.substr(0, remaining)))
        return false;
      remaining = 0;
    } else {
      return false;
    }
  }
  return remaining == 0;
}
bool TurnAmbiguousArgumentLast(const TurnParts &parts,
                               const TextFormatAnalysis &analysis) {
  size_t regions = 0;
  bool argument_last = false;
  const auto capture = [&](auto &&self, const Expr &e) -> void {
    const auto it = analysis.predicate_bindings.find(e.text);
    argument_last |= e.kind == Expr::Kind::Name &&
                     it != analysis.predicate_bindings.end() &&
                     it->second == TextCapture::ArgumentLast;
    for (const auto &arg : e.args)
      self(self, arg);
  };
  const auto visit = [&](auto &&self, const TurnParts &items) -> void {
    for (const auto &part : items) {
      regions += part.capture == TextCapture::RepeatArguments;
      for (const auto *e : {&part.predicate, &part.value_expression,
                            &part.body_error, &part.otherwise_error})
        capture(capture, *e);
      for (const auto *statements :
           {&part.body_error_statements, &part.otherwise_error_statements})
        for (const auto &node : statements->body)
          capture(capture, node.expression);
      self(self, part.body);
      self(self, part.otherwise);
    }
  };
  visit(visit, parts);
  // Local value aliases are safe in one owning argument region. Multiple
  // regions need producer-qualified bindings before they can share last.
  return regions > 1 && argument_last;
}
bool TurnForbiddenFormatter(const TurnParts &parts,
                            const TextFormatAnalysis &analysis) {
  for (const auto &part : parts) {
    if (TurnExprCapture(part.predicate, analysis, false) ||
        TurnExprCapture(part.value_expression, analysis, false) ||
        TurnExprCapture(part.body_error, analysis, false) ||
        TurnExprCapture(part.otherwise_error, analysis, false) ||
        TurnStatementCapture(part.body_error_statements, analysis, false) ||
        TurnStatementCapture(part.otherwise_error_statements, analysis,
                             false) ||
        TurnForbiddenFormatter(part.body, analysis) ||
        TurnForbiddenFormatter(part.otherwise, analysis))
      return true;
  }
  return false;
}
bool TurnGuarantees(const TurnParts &parts, TextCapture capture) {
  for (const auto &part : parts) {
    if (part.capture == capture)
      return true;
    if (part.capture == TextCapture::Choice &&
        !(part.HasBodyError() && part.HasOtherwiseError()) &&
        (part.HasBodyError() || TurnGuarantees(part.body, capture)) &&
        (part.HasOtherwiseError() || TurnGuarantees(part.otherwise, capture)))
      return true;
  }
  return false;
}
std::optional<size_t> TurnCaptureCount(const TurnParts &parts,
                                       TextCapture capture) {
  size_t count = 0;
  for (const auto &part : parts) {
    if (part.capture == capture) {
      ++count;
    } else if (part.capture == TextCapture::Choice) {
      const auto yes = part.HasBodyError()
                           ? std::optional<size_t>()
                           : TurnCaptureCount(part.body, capture);
      const auto no = part.HasOtherwiseError()
                          ? std::optional<size_t>()
                          : TurnCaptureCount(part.otherwise, capture);
      if ((!part.HasBodyError() && !yes) ||
          (!part.HasOtherwiseError() && !no) || (yes && no && yes != no))
        return std::nullopt;
      count += yes.value_or(no.value_or(0));
    } else if (!part.body.empty() || !part.otherwise.empty()) {
      return std::nullopt;
    }
  }
  return count;
}
bool TurnHasError(const TurnParts &parts) {
  for (const auto &part : parts)
    if (part.HasBodyError() || part.HasOtherwiseError() ||
        TurnHasError(part.body) || TurnHasError(part.otherwise))
      return true;
  return false;
}
// Keep the content-owned source prefix exactly where it was. Only an entire
// call-only suffix becomes a native fragment insertion; it is never replayed.
bool TurnFactorSingleton(TurnParts *parts, const TextFormatAnalysis &analysis,
                         TurnParts *call, bool *found, bool guarded = false) {
  for (size_t i = 0; i < parts->size(); ++i) {
    auto &part = (*parts)[i];
    if (!TurnCallDependent(part, analysis))
      continue;
    if (part.capture == TextCapture::Choice &&
        !TurnExprCapture(part.predicate, analysis, true)) {
      // Restrict the new path to a source call-presence gate. Unknown request
      // guards alone cannot establish that a native fragment belongs here.
      const auto absent =
          TurnTruth(TurnSimplify(part.predicate, analysis, {}, {}, 0));
      const auto present =
          TurnTruth(TurnSimplify(part.predicate, analysis, {}, {}, 1));
      const bool yes_call = absent == false && present == true;
      const bool no_call = absent == true && present == false;
      if (guarded && !yes_call && !no_call &&
          (!TurnGuarantees({part}, TextCapture::FunctionName) ||
           !TurnGuarantees({part}, TextCapture::Arguments)))
        return false;
      if (!TurnFactorSingleton(&part.body, analysis, call, found,
                               guarded || yes_call) ||
          !TurnFactorSingleton(&part.otherwise, analysis, call, found,
                               guarded || no_call))
        return false;
      continue;
    }
    TurnParts body(parts->begin() + i, parts->end());
    if (!guarded || TurnCaptureCount(body, TextCapture::FunctionName) != 1 ||
        TurnCaptureCount(body, TextCapture::Arguments) != 1 ||
        TurnForbiddenFormatter(body, analysis) || TurnHasError(body) ||
        (*found && !TurnPartsSame(*call, body)))
      return false;
    *call = body;
    *found = true;
    TextFormatPart fragment;
    fragment.capture = TextCapture::RepeatCalls;
    fragment.source = part.source;
    fragment.body = std::move(body);
    parts->erase(parts->begin() + i, parts->end());
    parts->push_back(std::move(fragment));
    return true;
  }
  return true;
}
bool TurnContainsCapture(const TurnParts &parts, TextCapture capture) {
  for (const auto &part : parts)
    if (part.capture == capture || TurnContainsCapture(part.body, capture) ||
        TurnContainsCapture(part.otherwise, capture))
      return true;
  return false;
}
bool TurnObservesArgumentString(const TurnParts &parts,
                                const TextFormatAnalysis &analysis) {
  for (const auto &part : parts) {
    const Expr *test = &part.predicate;
    bool negated = false;
    if (test->kind == Expr::Kind::Unary && test->text == "not" &&
        test->args.size() == 1) {
      negated = true;
      test = &test->args[0];
    }
    if (part.capture == TextCapture::Arguments && part.explicit_argument_string)
      return true;
    if (test->kind == Expr::Kind::Test && test->text == "string" &&
        test->args.size() == 1) {
      const auto &subject = test->args[0];
      auto it = analysis.predicate_bindings.find(subject.text);
      if (subject.kind == Expr::Kind::Name &&
          it != analysis.predicate_bindings.end() &&
          it->second == TextCapture::Arguments &&
          !(negated ? part.HasOtherwiseError() : part.HasBodyError()) &&
          TurnContainsCapture(negated ? part.otherwise : part.body,
                              TextCapture::Arguments))
        return true;
    }
    if (TurnObservesArgumentString(part.body, analysis) ||
        TurnObservesArgumentString(part.otherwise, analysis))
      return true;
  }
  return false;
}
// Compute only source control facts. Value-producing macros retain their full
// bodies; removing their output would change assignments and branch truth.
bool TurnNodesSame(const std::vector<Node> &a, const std::vector<Node> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].kind != b[i].kind || a[i].text != b[i].text ||
        a[i].parameters != b[i].parameters ||
        a[i].defaults.size() != b[i].defaults.size() ||
        a[i].predicate.has_value() != b[i].predicate.has_value() ||
        (a[i].predicate &&
         !SameExpressionIgnoringLocations(*a[i].predicate, *b[i].predicate)) ||
        !SameExpressionIgnoringLocations(a[i].expression, b[i].expression) ||
        !TurnNodesSame(a[i].body, b[i].body) ||
        !TurnNodesSame(a[i].otherwise, b[i].otherwise))
      return false;
    for (size_t d = 0; d < a[i].defaults.size(); ++d)
      if (!SameExpressionIgnoringLocations(a[i].defaults[d], b[i].defaults[d]))
        return false;
  }
  return true;
}
bool TurnLiveWrite(const std::vector<Node> &nodes,
                   const TextFormatAnalysis &analysis) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set)
      for (const auto &name : analysis.completion_output_dependencies)
        if (name == node.text || name.rfind(node.text + ".", 0) == 0 ||
            node.text.rfind(name + ".", 0) == 0)
          return true;
    if (TurnLiveWrite(node.body, analysis) ||
        TurnLiveWrite(node.otherwise, analysis))
      return true;
  }
  return false;
}
bool TurnHasOutput(const std::vector<Node> &nodes) {
  for (const auto &node : nodes)
    if ((node.kind == Node::Kind::Text && !node.text.empty()) ||
        node.kind == Node::Kind::Output || TurnHasOutput(node.body) ||
        TurnHasOutput(node.otherwise))
      return true;
  return false;
}
bool TurnHasReasoningOutput(const std::vector<Node> &nodes,
                            const TextFormatAnalysis &analysis) {
  for (const auto &node : nodes)
    if (node.kind == Node::Kind::Output &&
        analysis.completion_reasoning_outputs.count(node.offset))
      return true;
  return false;
}
bool TurnUnconditionalLiteral(const Expr &e, std::string_view text) {
  if (e.kind == Expr::Kind::String)
    return e.text.find(text) != std::string::npos;
  // Concatenation always emits each operand. A marker merely present inside a
  // conditional/filter/call does not prove this arm emits that framing.
  if (e.kind == Expr::Kind::Binary && (e.text == "+" || e.text == "~"))
    for (const auto &arg : e.args)
      if (TurnUnconditionalLiteral(arg, text))
        return true;
  return false;
}
bool TurnUnconditionalLiteral(const std::vector<Node> &nodes,
                              std::string_view text) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Text &&
        node.text.find(text) != std::string::npos)
      return true;
    if (node.kind == Node::Kind::Output &&
        TurnUnconditionalLiteral(node.expression, text))
      return true;
  }
  return false;
}
bool TurnLiteralContains(const Expr &e, std::string_view text) {
  if (e.kind == Expr::Kind::String && e.text.find(text) != std::string::npos)
    return true;
  for (const auto &arg : e.args)
    if (TurnLiteralContains(arg, text))
      return true;
  return false;
}
bool TurnLiteralContains(const std::vector<Node> &nodes,
                         std::string_view text) {
  for (const auto &node : nodes)
    if ((node.kind == Node::Kind::Text &&
         node.text.find(text) != std::string::npos) ||
        TurnLiteralContains(node.expression, text) ||
        TurnLiteralContains(node.body, text) ||
        TurnLiteralContains(node.otherwise, text))
      return true;
  return false;
}
bool TurnTrailingWhitespaceRewrite(const Node &node) {
  if (node.body.size() != 1 || node.otherwise.size() != 1 ||
      node.body.front().kind != Node::Kind::Output ||
      node.otherwise.front().kind != Node::Kind::Output)
    return false;
  const auto appends_whitespace = [](const Expr &longer, const Expr &shorter) {
    return longer.kind == Expr::Kind::Binary &&
           (longer.text == "+" || longer.text == "~") &&
           longer.args.size() == 2 &&
           SameExpressionIgnoringLocations(longer.args[0], shorter) &&
           longer.args[1].kind == Expr::Kind::String &&
           !longer.args[1].text.empty() &&
           longer.args[1].text.find_first_not_of(" \t\r\n") ==
               std::string::npos;
  };
  const auto &yes = node.body.front().expression;
  const auto &no = node.otherwise.front().expression;
  return appends_whitespace(yes, no) || appends_whitespace(no, yes);
}
bool TurnOptionalLiteralRewrite(const Node &node) {
  if (node.body.size() != 1 || node.otherwise.size() != 1)
    return false;
  const auto &yes = node.body.front(), &no = node.otherwise.front();
  return yes.kind == Node::Kind::Output && no.kind == Node::Kind::Output &&
         yes.expression.kind == Expr::Kind::String &&
         no.expression.kind == Expr::Kind::String &&
         (yes.expression.text.empty() || no.expression.text.empty());
}

const Expr *TurnLiteralSuffixChoice(const Expr &expression) {
  const Expr *tail = &expression;
  while (tail->kind == Expr::Kind::Binary && tail->args.size() == 2 &&
         (tail->text == "+" || tail->text == "~"))
    tail = &tail->args[1];
  if (tail->kind != Expr::Kind::Conditional || tail->args.size() != 3 ||
      tail->args[1].kind != Expr::Kind::String ||
      tail->args[2].kind != Expr::Kind::String ||
      (!tail->args[1].text.empty() && !tail->args[2].text.empty()))
    return nullptr;
  return tail;
}
bool TurnReasoningRewrite(const Node &node,
                          const TextFormatAnalysis &analysis) {
  if (TurnLiveWrite(node.body, analysis) ||
      TurnLiveWrite(node.otherwise, analysis))
    return false;
  for (const auto &format : analysis.alternatives) {
    if (format.reasoning_open.empty() || format.reasoning_close.empty())
      continue;
    for (bool yes : {true, false}) {
      const auto &framed = yes ? node.body : node.otherwise;
      const auto &plain = yes ? node.otherwise : node.body;
      if (TurnHasReasoningOutput(framed, analysis) &&
          !TurnHasReasoningOutput(plain, analysis) &&
          TurnUnconditionalLiteral(framed, format.reasoning_open) &&
          TurnUnconditionalLiteral(framed, format.reasoning_close) &&
          !TurnLiteralContains(plain, format.reasoning_open) &&
          !TurnLiteralContains(plain, format.reasoning_close))
        return true;
    }
  }
  return false;
}
Expr TurnReplaceLast(Expr e, bool last) {
  if (e.kind == Expr::Kind::GetAttr && e.text == "last" && e.args.size() == 1 &&
      e.args[0].kind == Expr::Kind::Name && e.args[0].text == "loop")
    return MakeBoolean(last);
  for (auto &a : e.args)
    a = TurnReplaceLast(std::move(a), last);
  return e;
}
Expr TurnAsBoolean(Expr value) {
  Expr not_value;
  not_value.kind = Expr::Kind::Unary;
  not_value.text = "not";
  not_value.args.push_back(std::move(value));
  Expr result;
  result.kind = Expr::Kind::Unary;
  result.text = "not";
  result.args.push_back(std::move(not_value));
  return result;
}
// A deliberately closed total-expression set. Each original concatenation
// prefix must fit the same signed extent checked by jinja.concat_extent. Names,
// conversions, lookups and calls remain observable, even for discarded bytes.
std::optional<uint64_t> TurnDiscardedStringExtent(const Expr &expression) {
  if (expression.kind == Expr::Kind::String)
    return expression.text.size();
  if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2 ||
      (expression.text != "+" && expression.text != "~"))
    return std::nullopt;
  const auto left = TurnDiscardedStringExtent(expression.args[0]);
  const auto right = TurnDiscardedStringExtent(expression.args[1]);
  const auto maximum =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (!left || !right || *left > maximum || *right > maximum - *left)
    return std::nullopt;
  return *left + *right;
}
void TurnReflowReads(const Expr &expression, std::set<std::string> *live) {
  VisitSyntax(expression, [&](const Expr &value) {
    if (value.kind == Expr::Kind::Name)
      live->insert(value.text);
  });
}
void TurnReflowDependencies(const std::vector<Node> &nodes,
                            std::set<std::string> *live) {
  VisitSyntax(
      nodes,
      [&](const Node &node) {
        if (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture ||
            node.kind == Node::Kind::For || node.kind == Node::Kind::Macro) {
          const auto dot = node.text.find('.');
          const auto comma = node.text.find(',');
          live->insert(node.text.substr(0, std::min(dot, comma)));
          if (comma != std::string::npos)
            live->insert(node.text.substr(comma + 1));
        }
      },
      [&](const Expr &value) {
        if (value.kind == Expr::Kind::Name)
          live->insert(value.text);
      });
}
// Unknown effects and namespace writes stay roots. Loops retain every remaining
// statement and contribute all reads/writes to outer liveness; no one-pass
// approximation of loop-carried definitions is attempted. Macro/default reads
// remain live at every point because invocation may be transitive or deferred.
std::vector<Node> TurnPruneReflow(const std::vector<Node> &nodes,
                                  const std::set<std::string> &macro_reads,
                                  std::set<std::string> *live) {
  std::vector<Node> result;
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
    auto node = *it;
    live->insert(macro_reads.begin(), macro_reads.end());
    if (node.kind == Node::Kind::Set &&
        node.text.find('.') == std::string::npos) {
      if (!live->count(node.text) && TurnDiscardedStringExtent(node.expression))
        continue;
      live->erase(node.text);
    }
    if (node.kind == Node::Kind::If) {
      auto yes = *live, no = *live;
      node.body = TurnPruneReflow(node.body, macro_reads, &yes);
      node.otherwise = TurnPruneReflow(node.otherwise, macro_reads, &no);
      live->insert(yes.begin(), yes.end());
      live->insert(no.begin(), no.end());
      TurnReflowReads(node.expression, live);
    } else if (node.kind == Node::Kind::Set &&
               node.text.find('.') == std::string::npos) {
      TurnReflowReads(node.expression, live);
    } else {
      TurnReflowDependencies({node}, live);
    }
    result.push_back(std::move(node));
  }
  std::reverse(result.begin(), result.end());
  return result;
}

std::vector<Node> TurnReflowSlice(const std::vector<Node> &nodes,
                                  const std::string &flag,
                                  const std::string &discard,
                                  const TextFormatAnalysis &analysis,
                                  std::set<size_t> *handled,
                                  std::map<size_t, std::string> *errors,
                                  const std::string &message = {}) {
  std::vector<Node> result;
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro) {
      result.push_back(node);
      continue;
    }
    if (node.kind == Node::Kind::Text)
      continue;
    if (node.kind == Node::Kind::Output) {
      if (const auto *suffix = TurnLiteralSuffixChoice(node.expression);
          suffix && analysis.completion_last_conditions.count(suffix->offset)) {
        Node branch;
        branch.kind = Node::Kind::If;
        branch.offset = suffix->offset;
        branch.expression = suffix->args[0];
        Node emit;
        emit.kind = Node::Kind::Output;
        emit.expression = suffix->args[1];
        branch.body = {emit};
        emit.expression = suffix->args[2];
        branch.otherwise = {std::move(emit)};
        auto reflow = TurnReflowSlice({std::move(branch)}, flag, discard,
                                      analysis, handled, errors, message);
        result.insert(result.end(), std::make_move_iterator(reflow.begin()),
                      std::make_move_iterator(reflow.end()));
      }
      if (TurnDiscardedStringExtent(node.expression))
        continue;
      // Output expressions can invoke namespace-writing macros. Evaluate each
      // once in its original scope, discarding bytes without discarding
      // effects.
      auto evaluate = node;
      evaluate.kind = Node::Kind::Set;
      evaluate.text = discard;
      result.push_back(std::move(evaluate));
      continue;
    }
    const auto condition =
        analysis.completion_last_conditions.find(node.offset);
    if (node.kind == Node::Kind::If &&
        condition != analysis.completion_last_conditions.end()) {
      handled->insert(node.offset);
      const bool dead = !TurnHasOutput(node.body) &&
                        !TurnHasOutput(node.otherwise) &&
                        !TurnLiveWrite(node.body, analysis) &&
                        !TurnLiveWrite(node.otherwise, analysis);
      if (!dead && !TurnNodesSame(node.body, node.otherwise) &&
          (message.empty() || !(TurnReasoningRewrite(node, analysis) ||
                                TurnTrailingWhitespaceRewrite(node) ||
                                TurnOptionalLiteralRewrite(node))))
        (*errors)[node.offset] =
            "a401 completion cannot qualify this source history rewrite";
      if (!dead && !TurnNodesSame(node.body, node.otherwise) &&
          !errors->count(node.offset)) {
        Node changed;
        changed.kind = Node::Kind::If;
        changed.offset = node.offset;
        Expr role;
        role.kind = Expr::Kind::String;
        role.text = "assistant";
        auto assistant =
            MakeBinary("==", MakeMember(MakeName(message), "role"), role);
        auto last = MakeMember(MakeName("loop"), "last");
        auto differs = MakeBinary(
            "!=", TurnAsBoolean(TurnReplaceLast(condition->second, true)),
            TurnAsBoolean(TurnReplaceLast(condition->second, false)));
        changed.expression = MakeBinary(
            "and", std::move(last),
            MakeBinary("and", std::move(assistant), std::move(differs)));
        Node remember;
        remember.kind = Node::Kind::Set;
        remember.text = flag + ".changed";
        remember.expression = MakeBoolean(true);
        changed.body.push_back(std::move(remember));
        result.push_back(std::move(changed));
      }
    }
    auto copy = node;
    std::string nested_message = message;
    if (node.kind == Node::Kind::For) {
      nested_message.clear();
      if (analysis.completion_message_loops.count(node.offset))
        nested_message = node.text;
    }
    copy.body = TurnReflowSlice(node.body, flag, discard, analysis, handled,
                                errors, nested_message);
    copy.otherwise = TurnReflowSlice(node.otherwise, flag, discard, analysis,
                                     handled, errors, nested_message);
    result.push_back(std::move(copy));
  }
  return result;
}
bool TurnReflow(const SourceTemplate &source,
                const TextFormatAnalysis &analysis, Template *out,
                Diagnostic *diagnostic) {
  std::string flag = "__loom_port_prior_reflow";
  while (source.source_names().count(flag))
    flag += '_';
  std::string discard = "__loom_port_discarded_render";
  while (source.source_names().count(discard) || discard == flag)
    discard += '_';
  Template result;
  Node start;
  start.kind = Node::Kind::Set;
  start.text = flag;
  start.expression.kind = Expr::Kind::Call;
  start.expression.args = {MakeName("namespace"), MakeBoolean(false)};
  start.expression.keywords = {"", "changed"};
  result.body.push_back(std::move(start));
  std::set<size_t> handled;
  auto errors = analysis.completion_rewrite_diagnostics;
  auto slice = TurnReflowSlice(source.ast().body, flag, discard, analysis,
                               &handled, &errors);
  for (const auto &[offset, condition] : analysis.completion_last_conditions)
    if (!handled.count(offset))
      errors[offset] =
          "a401 completion cannot snapshot this source macro history rewrite";
  if (!errors.empty())
    return Fail(source.source(), source.source_name(), errors.begin()->first,
                errors.begin()->second, diagnostic);
  std::set<std::string> macro_reads, live;
  VisitSyntax(
      slice,
      [&](const Node &node) {
        if (node.kind == Node::Kind::Macro)
          TurnReflowDependencies({node}, &macro_reads);
      },
      [](const Expr &) {});
  slice = TurnPruneReflow(slice, macro_reads, &live);
  result.body.insert(result.body.end(), slice.begin(), slice.end());
  Node test;
  test.kind = Node::Kind::If;
  test.expression = MakeMember(MakeName(flag), "changed");
  Node yes, no;
  yes.kind = no.kind = Node::Kind::Text;
  yes.text = "1";
  no.text = "0";
  test.body.push_back(std::move(yes));
  test.otherwise.push_back(std::move(no));
  result.body.push_back(std::move(test));
  *out = std::move(result);
  return true;
}

bool TurnAvailable(const GeneratedTemplate &product,
                   const TextFormatBindings &bindings,
                   const std::set<std::string> &runtime,
                   const std::set<std::string> &request_inputs,
                   std::set<std::string> *omitted, std::string_view source,
                   std::string_view name, size_t offset,
                   Diagnostic *diagnostic) {
  for (const auto &binding : product.external_bindings)
    if (!runtime.count(binding) && !bindings.strings.count(binding)) {
      if (request_inputs.count(binding)) {
        omitted->insert(binding);
        continue;
      }
      const auto message =
          "a401 turn hook requires unavailable original-request binding: " +
          binding;
      Fail(source, name, offset, message, diagnostic);
      if (diagnostic) {
        diagnostic->unsupported = true;
        AddMissingFeature(source, offset, "lowering.turn-request-binding",
                          message, *diagnostic);
      }
      return false;
    }
  return true;
}

// Only unchanged original free inputs inherit the request omission fact.
// Any source binding with the same name makes the route unknown; this is a
// conservative syntax query, not a lexical/dominance or expression evaluator.
bool TurnAbsentRoute(const std::vector<Expr> &guards,
                     const std::set<std::string> &omitted,
                     const std::set<std::string> &bound) {
  for (const auto &guard : guards) {
    const Expr *test = &guard;
    bool negated = false;
    while (test->kind == Expr::Kind::Unary && test->text == "not" &&
           test->args.size() == 1) {
      negated = !negated;
      test = &test->args[0];
    }
    if (test->kind != Expr::Kind::Test || test->args.size() != 1 ||
        test->args[0].kind != Expr::Kind::Name)
      continue;
    const auto &name = test->args[0].text;
    if (!omitted.count(name) || bound.count(name))
      continue;
    if ((!negated && test->text == "defined") ||
        (negated && test->text == "undefined"))
      return true;
  }
  return false;
}
} // namespace

bool internal::EmitTextTurnControls(
    const SourceTemplate &unit, const GeneratedTemplate &input,
    const TextFormatAnalysis &analysis, const TextFormatBindings &bindings,
    TextTurnControls *out, Diagnostic *diagnostic, bool allow_terminal_reuse) {
  const auto source = unit.source(), name = unit.source_name();
  if (!out || analysis.alternatives.empty())
    return Fail(source, name, 0,
                "turn controls require analyzed source and output", diagnostic);
  if (analysis.selector_prelude_size > analysis.selector_template.body.size())
    return Fail(source, name, 0, "invalid append-validation dependency prefix",
                diagnostic);
  std::vector<GeneratedTemplate> products;
  std::set<std::string> request_inputs(input.external_bindings.begin(),
                                       input.external_bindings.end());
  for (const auto &binding : input.protected_bindings)
    request_inputs.erase(binding);
  // These inputs are supplied by native request composition, not optional
  // kwargs. Their unavailable hook context cannot be repaired by omission.
  for (const auto *binding :
       {"messages", "tools", "model_options", "add_generation_prompt"})
    request_inputs.erase(binding);
  std::set<std::string> omitted;
  struct FormatterCandidate {
    GeneratedTemplate product;
    Template ast;
    bool mapping;
    size_t alternative;
    bool factored_singleton = false;
  };
  std::vector<FormatterCandidate> candidates;
  // All records belong to this one immutable SourceTemplate. Exact AST and
  // generated input identities also fix captures, helpers and validation paths.
  struct TurnRecipe {
    Template ast;
    std::string assistant, formatted_tools;
    GeneratedTemplate product;
  };
  std::vector<TurnRecipe> turn_recipes;
  std::vector<std::string> turns;
  std::vector<bool> direct_turns;
  std::vector<std::string> append_checks, append_errors;
  GeneratedTemplate formatter;
  bool have_formatter = false;
  bool deferred_formatter = false;
  const bool dialect_pair =
      std::any_of(analysis.alternatives.begin(), analysis.alternatives.end(),
                  [](const auto &f) {
                    return f.tools.kind == TextToolKind::JsonEnvelope;
                  }) &&
      std::any_of(analysis.alternatives.begin(), analysis.alternatives.end(),
                  [](const auto &f) {
                    return f.tools.kind == TextToolKind::TaggedNamed;
                  }) &&
      std::all_of(analysis.alternatives.begin(), analysis.alternatives.end(),
                  [](const auto &f) {
                    return f.tools.kind == TextToolKind::JsonEnvelope ||
                           f.tools.kind == TextToolKind::TaggedNamed;
                  });
  const bool fenced_calls =
      std::all_of(analysis.alternatives.begin(), analysis.alternatives.end(),
                  [](const auto &format) {
                    return format.tools.kind == TextToolKind::None ||
                           format.tools.kind == TextToolKind::FencedJson;
                  });
  std::string assistant_binding;
  std::string formatted_tools_binding, ordinal_binding;
  bool mapped_arguments = false;
  bool singleton_formatter = false;
  bool factored_formatter = false;
  std::string formatter_header, formatter_suffix;
  GeneratedTemplate wrapper;
  wrapper.entrypoint = "complete_text";
  wrapper.helper_requirements = {"lib/text/common/strings.loom",
                                 "lib/text/common/json.loom",
                                 "lib/text/common/jinja.loom"};
  ControlModule module;
  auto &code = module.body;
  for (size_t id = 0; id < analysis.alternatives.size(); ++id) {
    const auto &format = analysis.alternatives[id];
    // Evaluate original-request-dependent append validation before its context
    // disappears, retaining only validity. Rejection remains a completion hook
    // effect, so a valid original prompt is never rejected by this preflight.
    Template append_check;
    if (!format.completion_guards.empty())
      append_check.body.assign(analysis.selector_template.body.begin(),
                               analysis.selector_template.body.begin() +
                                   analysis.selector_prelude_size);
    Node admitted;
    admitted.kind = Node::Kind::If;
    admitted.expression = MakeBoolean(true);
    const Expr *append_error = nullptr;
    for (const auto &guard : format.completion_guards) {
      bool statement_error = false;
      const auto *error = TurnValidationError(format.assistant_pattern, guard,
                                              &statement_error);
      if (statement_error)
        return Fail(
            source, name, Offset(format),
            "completion cannot transport a source-statement append-validation error",
            diagnostic);
      // proof_guards also includes facts inferred from successful validation
      // (for example nonfirst ordinal). Those are not separate runtime errors.
      // Only a retained source error arm discharged by this exact guard needs
      // the deferred validation fact; its implications simplify the turn below.
      if (!error)
        continue;
      if (append_error &&
          !SameExpressionIgnoringLocations(*append_error, *error))
        return Fail(
            source, name, Offset(format),
            "completion backend cannot yet retain distinct source append-validation errors",
            diagnostic);
      admitted.expression =
          MakeBinary("and", std::move(admitted.expression), guard);
      append_error = error;
    }
    Node accepted, rejected;
    accepted.kind = rejected.kind = Node::Kind::Text;
    accepted.text = "1";
    rejected.text = "0";
    admitted.body.push_back(std::move(accepted));
    admitted.otherwise.push_back(std::move(rejected));
    append_check.body.push_back(std::move(admitted));
    GeneratedTemplate check;
    if (append_error) {
      if (!CompileTemplateRenderer(source, name, append_check, &check,
                                   diagnostic,
                                   "_append_check_" + std::to_string(id)))
        return false;
      products.push_back(check);
    }
    append_checks.push_back(check.entrypoint);
    std::string error_entry;
    if (append_error) {
      RecipeBuilder error_builder(analysis, source);
      TextFormatPart error_part;
      error_part.capture = TextCapture::Expression;
      error_part.value_expression = *append_error;
      Template error_ast;
      std::string error;
      if (!error_builder.BuildTurn({error_part}, {}, &error_ast, &error))
        return Fail(source, name, Offset(format), error, diagnostic);
      GeneratedTemplate generated_error;
      if (!CompileTemplateRenderer(source, name, error_ast, &generated_error,
                                   diagnostic,
                                   "_append_error_" + std::to_string(id)) ||
          !TurnAvailable(generated_error, bindings,
                         {error_builder.assistant_binding(),
                          error_builder.formatted_tools_binding()},
                         request_inputs, &omitted, source, name, Offset(format),
                         diagnostic))
        return false;
      error_entry = generated_error.entrypoint;
      products.push_back(std::move(generated_error));
    }
    append_errors.push_back(std::move(error_entry));
    auto guards = id < analysis.format_route_guards.size()
                      ? analysis.format_route_guards[id]
                      : std::vector<Expr>{};
    guards.insert(guards.end(), format.completion_guards.begin(),
                  format.completion_guards.end());
    auto pattern = TurnSimplifyParts(
        format.assistant_pattern, analysis, guards, {},
        format.tools.kind == TextToolKind::None ? std::optional<int>(0)
                                                : std::nullopt);
    bool factored_singleton = false;
    TurnParts singleton_body;
    if (format.historical_single_call &&
        TurnForbiddenFormatter(TurnSimplifyParts(format.assistant_pattern,
                                                 analysis, guards, {}, 1),
                               analysis)) {
      pattern = TurnSimplifyParts(format.assistant_pattern, analysis, guards);
      if (!TurnFactorSingleton(&pattern, analysis, &singleton_body,
                               &factored_singleton) ||
          !factored_singleton)
        return Fail(source, name, Offset(format),
                    "a401 singleton call cannot factor content-owned prefix",
                    diagnostic);
    }
    size_t unavailable_offset = 0;
    if (!TurnCallsRepresentable(pattern, analysis, &unavailable_offset))
      return Fail(
          source, name, unavailable_offset,
          "a401 complete_text receives formatted calls, not call-list count, records or representation",
          diagnostic);
    TurnParts prefix, body;
    auto call_body = format.tools.call_body;
    RecipeBuilder call_builder(analysis, source);
    ordinal_binding = call_builder.ordinal_binding();
    const auto &message_calls = format.tools.tagged;
    if (!message_calls.restore_header.empty()) {
      // Analysis proved the terminal call-owned last choice. Move its final
      // literal to completion and its intermediate literal before ordinal>0.
      // The remaining formatter still rejects every other unavailable input.
      if (call_body.empty() || call_body.back().capture != TextCapture::Choice)
        return Fail(source, name, Offset(format),
                    "message call ending lost its analyzed source choice",
                    diagnostic);
      call_body.pop_back();
    }
    if (format.tools.kind == TextToolKind::FencedJson) {
      const auto without_content_prefix = [&](const auto &self,
                                              TurnParts parts) -> TurnParts {
        TurnParts result;
        for (auto &part : parts) {
          part.body = self(self, std::move(part.body));
          part.otherwise = self(self, std::move(part.otherwise));
          const bool content_body =
              TurnContainsCapture(part.body, TextCapture::Content);
          const bool content_other =
              TurnContainsCapture(part.otherwise, TextCapture::Content);
          const auto tool_shape = [](const TurnParts &arm) {
            return TurnContainsCapture(arm, TextCapture::FunctionName) &&
                   TurnContainsCapture(arm, TextCapture::Arguments);
          };
          if (part.capture == TextCapture::Choice &&
              content_body != content_other && tool_shape(part.body) &&
              tool_shape(part.otherwise)) {
            auto selected =
                content_body ? std::move(part.otherwise) : std::move(part.body);
            result.insert(result.end(),
                          std::make_move_iterator(selected.begin()),
                          std::make_move_iterator(selected.end()));
          } else {
            result.push_back(std::move(part));
          }
        }
        return result;
      };
      TextFormatPart ordinal;
      ordinal.capture = TextCapture::Choice;
      ordinal.predicate =
          MakeBinary("==", MakeName(ordinal_binding), TurnInt(0));
      ordinal.body = without_content_prefix(
          without_content_prefix,
          TurnSimplifyParts(call_body, analysis, guards, true));
      ordinal.otherwise = without_content_prefix(
          without_content_prefix,
          TurnSimplifyParts(call_body, analysis, guards, false));
      body = {std::move(ordinal)};
    } else if (!call_body.empty() &&
               !TurnSplitCall(TurnSimplifyParts(call_body, analysis, guards),
                              analysis, &prefix, &body))
      return Fail(
          source, name, Offset(format),
          "a401 render_tool cannot factor source call arms with different records",
          diagnostic);
    // Keep the invariant opening bytes in each genuine call fragment. Only
    // content/ordinal-dependent spacing belongs to completion's first prefix.
    const auto opening = TurnLiteralSuffix(prefix);
    if (!opening.empty()) {
      if (!TurnRemoveSuffix(&prefix, opening))
        return Fail(source, name, Offset(format),
                    "cannot factor source call opening", diagnostic);
      TextFormatPart literal;
      literal.capture = TextCapture::Literal;
      literal.literal = opening;
      body.insert(body.begin(), std::move(literal));
    }
    auto first_prefix = TurnSimplifyParts(prefix, analysis, guards, true);
    RecipeBuilder turn_builder(analysis, source);
    Template turn_ast;
    std::string error;
    if (!turn_builder.BuildTurn(pattern, first_prefix, &turn_ast, &error,
                                message_calls.final_suffix))
      return Fail(source, name, Offset(format), error, diagnostic);
    assistant_binding = turn_builder.assistant_binding();
    formatted_tools_binding = turn_builder.formatted_tools_binding();
    auto recipe = std::find_if(
        turn_recipes.begin(), turn_recipes.end(), [&](const auto &previous) {
          return previous.assistant == assistant_binding &&
                 previous.formatted_tools == formatted_tools_binding &&
                 SameRecipe(previous.ast, turn_ast);
        });
    if (recipe == turn_recipes.end()) {
      GeneratedTemplate turn;
      const auto workers =
          CompletionInputs(assistant_binding, formatted_tools_binding);
      if (!CompileTemplateRenderer(source, name, turn_ast, &turn, diagnostic,
                                   "_turn_" + std::to_string(id), &workers))
        return false;
      turn_recipes.push_back({std::move(turn_ast), assistant_binding,
                              formatted_tools_binding, std::move(turn)});
      recipe = std::prev(turn_recipes.end());
    }
    // Construction and availability are per-format, including on a reuse hit.
    if (!TurnAvailable(recipe->product, bindings,
                       {assistant_binding, formatted_tools_binding},
                       request_inputs, &omitted, source, name, Offset(format),
                       diagnostic))
      return false;
    const auto &completion = recipe->product.native_input_bindings;
    const bool direct = !completion.empty();
    if (direct &&
        (completion.size() != 2 || completion[0] != assistant_binding ||
         completion[1] != formatted_tools_binding))
      return Fail(source, name, Offset(format),
                  "inconsistent completion recipe ABI", diagnostic);
    direct_turns.push_back(direct);
    turns.push_back(recipe->product.entrypoint);
    module.Literal("turn.generation." + std::to_string(id),
                   format.generation_prefix);
    module.Literal("turn.frame_tail." + std::to_string(id),
                   format.generation_frame_tail);
    if (format.tools.kind != TextToolKind::None ||
        format.historical_single_call || !format.tools.call_body.empty()) {
      if (factored_singleton) {
        body = std::move(singleton_body);
      } else if (format.historical_single_call) {
        body = TurnSimplifyParts(format.assistant_pattern, analysis, guards, {},
                                 1);
      }
      auto following = TurnSimplifyParts(prefix, analysis, guards, false);
      if (!message_calls.restore_header.empty()) {
        TextFormatPart separator;
        separator.capture = TextCapture::Literal;
        separator.literal = message_calls.intermediate_suffix;
        following.insert(following.begin(), std::move(separator));
      }
      if (TurnForbiddenFormatter(following, analysis) ||
          TurnForbiddenFormatter(body, analysis) ||
          TurnAmbiguousArgumentLast(following, analysis) ||
          TurnAmbiguousArgumentLast(body, analysis))
        return Fail(
            source, name, Offset(format),
            "a401 render_tool requires unavailable content/reasoning/call-count context",
            diagnostic);
      TextFormatPart separator;
      separator.capture = TextCapture::Choice;
      separator.predicate =
          MakeBinary("!=", MakeName(ordinal_binding), TurnInt(0));
      separator.body = std::move(following);
      TurnParts call_parts{std::move(separator)};
      call_parts.insert(call_parts.end(), body.begin(), body.end());
      Template call_ast;
      GeneratedTemplate call;
      if (!call_builder.BuildCall(call_parts, &call_ast, &error))
        return Fail(source, name, Offset(format), error, diagnostic);
      const auto same = std::find_if(
          candidates.begin(), candidates.end(), [&](const auto &candidate) {
            return SameRecipe(candidate.ast, call_ast);
          });
      if (same != candidates.end()) {
        call = same->product;
      } else if (!CompileTemplateRenderer(source, name, call_ast, &call,
                                          diagnostic, "_native_call")) {
        return false;
      }
      if (!TurnAvailable(call, bindings,
                         {call_builder.assistant_binding(), ordinal_binding},
                         request_inputs, &omitted, source, name, Offset(format),
                         diagnostic))
        return false;
      const bool mapping =
          TurnContainsCapture(body, TextCapture::RepeatArguments) &&
          !TurnObservesArgumentString(body, analysis);
      candidates.push_back({std::move(call), std::move(call_ast), mapping, id,
                            factored_singleton});
    }
  }
  const auto source_bindings = BoundNames(unit.ast().body);
  for (auto &candidate : candidates) {
    const auto id = candidate.alternative;
    const auto &format = analysis.alternatives[id];
    // All recipes and selector alternatives remain intact. Only an exact
    // absence fact from the already enforced request domain can discharge a
    // candidate from fixed-formatter agreement. Unknown routes remain strict.
    if (id < analysis.format_route_guards.size() &&
        TurnAbsentRoute(analysis.format_route_guards[id], omitted,
                        source_bindings))
      continue;
    if (have_formatter &&
        (candidate.product.source != formatter.source ||
         candidate.mapping != mapped_arguments ||
         candidate.factored_singleton != factored_formatter)) {
      if ((dialect_pair || fenced_calls) && !format.historical_single_call &&
          !singleton_formatter) {
        deferred_formatter = true;
      } else {
        return Fail(
            source, name, Offset(format),
            "a401 render_tool has source routes requiring unavailable request context",
            diagnostic);
      }
    }
    formatter = candidate.product;
    mapped_arguments = candidate.mapping;
    if (have_formatter && singleton_formatter != format.historical_single_call)
      return Fail(
          source, name, Offset(format),
          "a401 render_tool source routes disagree about singleton call framing",
          diagnostic);
    singleton_formatter = format.historical_single_call;
    factored_formatter = candidate.factored_singleton;
    if (singleton_formatter) {
      formatter_header = format.assistant_header;
      formatter_suffix = format.historical_frame_suffix;
    }
    have_formatter = true;
  }
  if (!candidates.empty() && !have_formatter)
    return Fail(
        source, name, 0,
        "a401 render_tool has no source route in the admitted request domain",
        diagnostic);
  std::vector<GeneratedTemplate> formatters;
  std::vector<bool> formatter_mapping;
  if (deferred_formatter) {
    formatters.resize(analysis.alternatives.size());
    formatter_mapping.resize(analysis.alternatives.size());
    for (const auto &candidate : candidates) {
      auto product = candidate.product;
      if (!jinja::internal::SuffixGeneratedTemplate(
              product, "_" + std::to_string(candidate.alternative), diagnostic))
        return false;
      formatters[candidate.alternative] = product;
      formatter_mapping[candidate.alternative] = candidate.mapping;
      products.push_back(std::move(product));
    }
  } else if (have_formatter) {
    products.push_back(formatter);
  }
  GeneratedTemplate reflow;
  Template reflow_ast;
  if (allow_terminal_reuse) {
    if (!TurnReflow(unit, analysis, &reflow_ast, diagnostic))
      return false;
  } else {
    // This slice computes only the prior-reflow bit used by reusable
    // completion admission. With reuse already disabled, neither evaluating
    // history again nor requiring its snapshot machinery can affect a result.
    Node unchanged;
    unchanged.kind = Node::Kind::Text;
    unchanged.text = "0";
    reflow_ast.body.push_back(std::move(unchanged));
  }
  if (!CompileTemplateRenderer(source, name, reflow_ast, &reflow, diagnostic,
                               "_prior_reflow"))
    return false;
  const auto reflow_entry = reflow.entrypoint;
  products.push_back(std::move(reflow));
  module.Literal("turn.assistant_key", assistant_binding);
  module.Literal("turn.formatted_tools_key", formatted_tools_binding);
  module.Literal("turn.ordinal_key", ordinal_binding);
  module.Literal("turn.call_header", formatter_header);
  module.Literal("turn.call_suffix", formatter_suffix);
  {
    module.Declare({"text.json_quote"}, {{"buffer"}, {"buffer"}, {"value"}});
    module.Declare({"text.input_set_member"}, {{"buffer", "buffer", "buffer"},
                                               {"buffer"},
                                               {"object", "key", "value"}});
    module.Declare({"text.equal"}, {{"buffer", "buffer"}, {"i1"}, {"a", "b"}});
    module.Declare({"text.join8"}, {{"buffer", "buffer", "buffer", "buffer",
                                     "buffer", "buffer", "buffer", "buffer"},
                                    {"buffer"},
                                    {"a", "b", "c", "d", "e", "f", "g", "h"}});
    module.Declare(
        {"text.slice"},
        {{"buffer", "offset", "offset"}, {"buffer"}, {"text", "begin", "end"}});
    module.Declare({"jinja.integer"}, {{"i64"}, {"buffer"}, {"a0"}});
    module.Declare(
        {"require"},
        {{"i32", "buffer"}, {}, {"condition", "diagnostic"}, "input", false});
    code += module.Functions(
        {"text.turn_check", "text.turn_set", "text.turn_environment",
         "text.turn_prefix", "text.append_valid"},
        LoomText{"\n\nfunc.def inline "} + SymbolRef{"text.turn_check"} +
            R"LOOM((%valid: i1) {
  %flag = scalar.extui %valid : i1 to i32
  %error = buffer.constant utf8("invalid source-derived turn completion") : buffer
  func.call )LOOM" +
            SymbolRef{"require"} +
            "(%flag, %error) : (i32, buffer)\n  func.return\n}\n\nfunc.def inline " +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%object: buffer, %key: buffer, %value: buffer) -> (buffer) {
  %quoted = func.call )LOOM" +
            SymbolRef{"text.json_quote"} +
            "(%value) : (buffer) -> (buffer)\n  %result = func.call " +
            SymbolRef{"text.input_set_member"} +
            R"LOOM((%object, %key, %quoted) : (buffer, buffer, buffer) -> (buffer)
  func.return %result : buffer
}
func.def inline )LOOM" +
            SymbolRef{"text.turn_environment"} +
            R"LOOM((%content: buffer, %reasoning: buffer, %tools: buffer) -> (buffer) {
  %empty_object = buffer.constant utf8("{}") : buffer
  %content_key = buffer.constant utf8("content") : buffer
  %reason_key = buffer.constant utf8("reasoning_content") : buffer
  %calls_key = buffer.constant utf8("tool_calls") : buffer
  %zero = index.constant 0 : offset
  %content_bytes = buffer.length %content
  %empty_content = index.cmp eq, %content_bytes, %zero : offset
  %tool_bytes = buffer.length %tools
  %has_tools = index.cmp ne, %tool_bytes, %zero : offset
  // Successful generated render_tool fragments are nonempty. Native completion
  // concatenates exactly those fragments, so this preserves its NULL content
  // rule for tool-only assistants without changing original history values.
  %null_content = scalar.andi %empty_content, %has_tools : i1
  %content_object = scf.if %null_content -> (buffer) {
    %null = buffer.constant utf8("null") : buffer
    %updated = func.call )LOOM" +
            SymbolRef{"text.input_set_member"} +
            R"LOOM((%empty_object, %content_key, %null) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  } else {
    %updated = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%empty_object, %content_key, %content) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  }
  %reason_bytes = buffer.length %reasoning
  %has_reason = index.cmp ne, %reason_bytes, %zero : offset
  %with_reason = scf.if %has_reason -> (buffer) {
    %updated = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%content_object, %reason_key, %reasoning) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  } else { scf.yield %content_object : buffer }
  %assistant = scf.if %has_tools -> (buffer) {
    %updated = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%with_reason, %calls_key, %tools) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  } else { scf.yield %with_reason : buffer }
  %globals = func.call )LOOM" +
            SymbolRef{"text.template_globals"} +
            "() : () -> (buffer)\n  %assistant_key = global.load " +
            SymbolRef{"turn.assistant_key"} +
            " : buffer\n  %with_assistant = func.call " +
            SymbolRef{"text.input_set_member"} +
            R"LOOM((%globals, %assistant_key, %assistant) : (buffer, buffer, buffer) -> (buffer)
  %tools_key = global.load )LOOM" +
            SymbolRef{"turn.formatted_tools_key"} +
            " : buffer\n  %environment = func.call " +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%with_assistant, %tools_key, %tools) : (buffer, buffer, buffer) -> (buffer)
  func.return %environment : buffer
}
func.def inline )LOOM" +
            SymbolRef{"text.turn_prefix"} +
            R"LOOM((%prompt: buffer, %tail: buffer) -> (buffer) {
  %length = buffer.length %prompt
  %tail_length = buffer.length %tail
  %fits = index.cmp ule, %tail_length, %length : offset
  func.call )LOOM" +
            SymbolRef{"text.turn_check"} + R"LOOM((%fits) : (i1)
  %end = index.sub %length, %tail_length : offset
  %actual = func.call )LOOM" +
            SymbolRef{"text.slice"} +
            R"LOOM((%prompt, %end, %length) : (buffer, offset, offset) -> (buffer)
  %exact = func.call )LOOM" +
            SymbolRef{"text.equal"} +
            "(%actual, %tail) : (buffer, buffer) -> (i1)\n  func.call " +
            SymbolRef{"text.turn_check"} +
            "(%exact) : (i1)\n  %zero = index.constant 0 : offset\n  %prefix = func.call " +
            SymbolRef{"text.slice"} +
            R"LOOM((%prompt, %zero, %end) : (buffer, offset, offset) -> (buffer)
  func.return %prefix : buffer
}
func.def )LOOM" +
            SymbolRef{"text.append_valid"} +
            R"LOOM((%environment: buffer, %state: i64) -> (i1) {
  %shift = scalar.constant 32 : i64
  %format = scalar.shrui %state, %shift : i64
)LOOM");
  }
  AppendFormatDispatch(
      code, append_checks.size(), "  ", {"valid"}, "i1",
      [&](size_t id, const std::string &indent) {
        if (append_checks[id].empty()) {
          code += indent + "  %ok = scalar.constant true : i1\n";
        } else {
          code += indent + "  %checked = func.call " +
                  SymbolRef{append_checks[id]} +
                  "(%environment) : (buffer) -> (buffer)\n";
          code += indent + "  %one = buffer.constant utf8(\"1\") : buffer\n";
          code += indent +
                  (LoomText{"  %ok = func.call "} + SymbolRef{"text.equal"} +
                   "(%checked, %one) : (buffer, buffer) -> (i1)\n");
        }
        code += indent + "  scf.yield %ok : i1\n";
      },
      [&](const std::string &indent) {
        code += indent + "%invalid = scalar.constant false : i1\n";
        code += indent + (LoomText{"func.call "} +
                          SymbolRef{"text.turn_check"} + "(%invalid) : (i1)\n");
        code += indent + "scf.yield %invalid : i1\n";
      });
  code += module.Functions(
      {"text.completion_initial"},
      LoomText{"\n  func.return %valid0 : i1\n}\nfunc.def public "} +
          SymbolRef{"text.completion_initial"} +
          "(%environment: buffer, %state: i64) -> (i64) {\n");
  code += "  %reflow = func.call " + SymbolRef{reflow_entry} +
          "(%environment) : (buffer) -> (buffer)\n";
  code += module.Functions(
      {"complete_text"},
      LoomText{
          "\n  %one = buffer.constant utf8(\"1\") : buffer\n  %changed = func.call "} +
          SymbolRef{"text.equal"} +
          R"LOOM((%reflow, %one) : (buffer, buffer) -> (i1)
  %flag = scalar.constant 8 : i64
  %zero = scalar.constant 0 : i64
  %bits = scf.select %changed, %flag, %zero : i64
  %append_valid = func.call )LOOM" +
          SymbolRef{"text.append_valid"} +
          R"LOOM((%environment, %state) : (buffer, i64) -> (i1)
  %invalid_bit = scalar.constant 16 : i64
  %append_bits = scf.select %append_valid, %zero, %invalid_bit : i64
  %metadata = scalar.ori %bits, %append_bits : i64
  %result = scalar.ori %state, %metadata : i64
  func.return %result : i64
}
func.def public )LOOM" +
          SymbolRef{"complete_text"} +
          R"LOOM((%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial_state: i64, %final_state: i64) -> (buffer, i32) {
  %shift = scalar.constant 32 : i64
  %format = scalar.shrui %initial_state, %shift : i64
)LOOM");
  const std::string completion_tools =
      deferred_formatter ? "%formatted_tools" : "%tools";
  if (deferred_formatter)
    code += (LoomText{"  %formatted_tools = func.call "} +
             SymbolRef{"text.turn_format_tools"} +
             "(%tools, %format) : (buffer, i64) -> (buffer)\n");
  const bool all_direct = std::all_of(direct_turns.begin(), direct_turns.end(),
                                      [](bool value) { return value; });
  if (all_direct)
    code += (LoomText{"  %environment = func.call "} +
             SymbolRef{"text.template_globals"} + "() : () -> (buffer)\n");
  else
    code += (LoomText{"  %environment = func.call "} +
             SymbolRef{"text.turn_environment"} + "(%content, %reasoning, ") +
            completion_tools + ") : (buffer, buffer, buffer) -> (buffer)\n";
  code += R"(

  %append_mask = scalar.constant 16 : i64
  %append_bits = scalar.andi %initial_state, %append_mask : i64
  %zero64 = scalar.constant 0 : i64
  %append_invalid = scalar.cmpi ne, %append_bits, %zero64 : i64
)";
  AppendFormatDispatch(
      code, turns.size(), "  ", {"canonical"}, "buffer",
      [&](size_t id, const std::string &indent) {
        const auto n = std::to_string(id);
        code += indent + "  %tail = global.load " +
                SymbolRef{"turn.generation." + n} + " : buffer\n";
        code += indent + (LoomText{"  %prefix = func.call "} +
                          SymbolRef{"text.turn_prefix"} +
                          "(%prompt, %tail) : (buffer, buffer) -> (buffer)\n");
        code += indent + "  %turn = scf.if %append_invalid -> (buffer) {\n";
        if (!append_errors[id].empty()) {
          if (all_direct)
            code += indent +
                    (LoomText{"    %error_environment = func.call "} +
                     SymbolRef{"text.turn_environment"} +
                     "(%content, %reasoning, ") +
                    completion_tools +
                    ") : (buffer, buffer, buffer) -> (buffer)\n";
          code += indent + "    %error = func.call " +
                  SymbolRef{append_errors[id]} +
                  (all_direct ? "(%error_environment)" : "(%environment)") +
                  " : (buffer) -> (buffer)\n";
          code += indent + "    scf.yield %error : buffer\n";
        } else {
          code += indent + "    %valid = scalar.constant false : i1\n";
          code += indent + (LoomText{"    func.call "} +
                            SymbolRef{"text.turn_check"} + "(%valid) : (i1)\n");
          code += indent + "    %empty = buffer.constant utf8(\"\") : buffer\n";
          code += indent + "    scf.yield %empty : buffer\n";
        }
        code += indent + "  } else {\n";
        code += indent + "    %rendered = func.call " + SymbolRef{turns[id]} +
                (direct_turns[id] ? "(%environment, %content, %reasoning, " +
                                        completion_tools +
                                        ") : (buffer, buffer, buffer, buffer)"
                                  : "(%environment) : (buffer)") +
                " -> (buffer)\n";
        code += indent + "    scf.yield %rendered : buffer\n";
        code += indent + "  }\n";
        code += indent + "  %empty = buffer.constant utf8(\"\") : buffer\n";
        code += indent + "  %frame_tail = global.load " +
                SymbolRef{"turn.frame_tail." + n} + " : buffer\n";
        code +=
            indent +
            (LoomText{"  %result = func.call "} + SymbolRef{"text.join8"} +
             R"LOOM((%prefix, %frame_tail, %turn, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
)LOOM");
        code += indent + "  scf.yield %result : buffer\n";
      },
      [&](const std::string &indent) {
        code += indent + "%invalid = scalar.constant false : i1\n";
        code += indent + (LoomText{"func.call "} +
                          SymbolRef{"text.turn_check"} + "(%invalid) : (i1)\n");
        code += indent + "%empty = buffer.constant utf8(\"\") : buffer\n";
        code += indent + "scf.yield %empty : buffer\n";
      });
  code +=
      (LoomText{"\n  %terminal = func.call "} +
       SymbolRef{"loom_port.tokens.terminal_marker"} +
       R"LOOM(() : () -> (buffer)
  %empty = buffer.constant utf8("") : buffer
  %expected = func.call )LOOM" +
       SymbolRef{"text.join8"} +
       R"LOOM((%prompt, %response, %terminal, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  %exact = func.call )LOOM" +
       SymbolRef{"text.equal"} +
       "(%canonical0, %expected) : (buffer, buffer) -> (i1)\n  %visible = func.call " +
       SymbolRef{"text.equal"} +
       "(%response, %content) : (buffer, buffer) -> (i1)\n  %no_reason = func.call " +
       SymbolRef{"text.equal"} +
       "(%reasoning, %empty) : (buffer, buffer) -> (i1)\n  %no_tools = func.call " +
       SymbolRef{"text.equal"} +
       "(%tools, %empty) : (buffer, buffer) -> (i1)\n  %empty_terminal = func.call " +
       SymbolRef{"text.equal"} +
       R"LOOM((%terminal, %empty) : (buffer, buffer) -> (i1)
  %true = scalar.constant true : i1
  %has_terminal = scalar.xori %empty_terminal, %true : i1
)LOOM");
  code += std::string("  %reuse_allowed = scalar.constant ") +
          (allow_terminal_reuse ? "true" : "false") + " : i1\n";
  code += R"(
  %usable_terminal = scalar.andi %has_terminal, %reuse_allowed : i1
  %mask = scalar.constant 8 : i64
  %reflow = scalar.andi %initial_state, %mask : i64
  %zero = scalar.constant 0 : i64
  %stable = scalar.cmpi eq, %reflow, %zero : i64
  %same = scalar.andi %exact, %visible : i1
  %plain = scalar.andi %no_reason, %no_tools : i1
  %terminal_ok = scalar.andi %usable_terminal, %stable : i1
  %eligible = scalar.andi %same, %plain : i1
  %candidate = scalar.andi %eligible, %terminal_ok : i1
  %candidate32 = scalar.extui %candidate : i1 to i32
  func.return %canonical0, %candidate32 : buffer, i32
}
)";
  if (!have_formatter) {
    code += module.Functions(
        {"render_tool"},
        LoomText{"\nfunc.def public "} + SymbolRef{"render_tool"} +
            R"LOOM((%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  %zero = scalar.constant 0 : i64
  func.return %empty, %zero : buffer, i64
}
)LOOM");
  } else {
    const auto count = deferred_formatter ? formatters.size() : 1;
    for (size_t id = 0; id < count; ++id) {
      if (deferred_formatter) {
        formatter = formatters[id];
        mapped_arguments = formatter_mapping[id];
        const auto hook_name = "text.turn_call_" + std::to_string(id);
        module.Own(hook_name);
        code +=
            "func.def " + SymbolRef{hook_name} +
            "(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {\n";
      } else {
        code += module.Functions(
            {"render_tool"},
            LoomText{"func.def public "} + SymbolRef{"render_tool"} +
                "(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {\n");
      }
      code +=
          (LoomText{R"LOOM(
  %object = buffer.constant utf8("{}") : buffer
  %name_key = buffer.constant utf8("name") : buffer
  %arguments_key = buffer.constant utf8("arguments") : buffer
  %function_key = buffer.constant utf8("function") : buffer
  %with_name = func.call )LOOM"} +
           SymbolRef{"text.turn_set"} +
           "(%object, %name_key, %name) : (buffer, buffer, buffer) -> (buffer)\n");
      code +=
          "  %function = func.call " +
          SymbolRef{mapped_arguments ? "text.input_set_member"
                                     : "text.turn_set"} +
          "(%with_name, %arguments_key, %arguments) : (buffer, buffer, buffer) -> (buffer)\n";
      code +=
          (LoomText{"\n  %call = func.call "} +
           SymbolRef{"text.input_set_member"} +
           R"LOOM((%object, %function_key, %function) : (buffer, buffer, buffer) -> (buffer)
  %globals = func.call )LOOM" +
           SymbolRef{"text.template_globals"} +
           "() : () -> (buffer)\n  %assistant_key = global.load " +
           SymbolRef{"turn.assistant_key"} +
           " : buffer\n  %with_call = func.call " +
           SymbolRef{"text.input_set_member"} +
           R"LOOM((%globals, %assistant_key, %call) : (buffer, buffer, buffer) -> (buffer)
  %ordinal_key = global.load )LOOM" +
           SymbolRef{"turn.ordinal_key"} +
           " : buffer\n  %ordinal_text = func.call " +
           SymbolRef{"jinja.integer"} +
           "(%ordinal) : (i64) -> (buffer)\n  %environment = func.call " +
           SymbolRef{"text.input_set_member"} +
           R"LOOM((%with_call, %ordinal_key, %ordinal_text) : (buffer, buffer, buffer) -> (buffer)
)LOOM");
      code += "  %rendered_call = func.call " +
              SymbolRef{formatter.entrypoint} +
              "(%environment) : (buffer) -> (buffer)\n";
      if (singleton_formatter) {
        code += (LoomText{R"LOOM(
  %zero64 = scalar.constant 0 : i64
  %first = scalar.cmpi eq, %ordinal, %zero64 : i64
  func.call )LOOM"} +
                 SymbolRef{"text.turn_check"} + "(%first) : (i1)\n ");
        if (!factored_formatter) {
          code +=
              (LoomText{"\n  %header = global.load "} +
               SymbolRef{"turn.call_header"} +
               " : buffer\n  %suffix = global.load " +
               SymbolRef{"turn.call_suffix"} +
               " : buffer\n  %without_suffix = func.call " +
               SymbolRef{"text.turn_prefix"} +
               R"LOOM((%rendered_call, %suffix) : (buffer, buffer) -> (buffer)
  %zero = index.constant 0 : offset
  %header_length = buffer.length %header
  %full_length = buffer.length %without_suffix
  %fits = index.cmp ule, %header_length, %full_length : offset
  func.call )LOOM" +
               SymbolRef{"text.turn_check"} +
               "(%fits) : (i1)\n  %actual_header = func.call " +
               SymbolRef{"text.slice"} +
               R"LOOM((%without_suffix, %zero, %header_length) : (buffer, offset, offset) -> (buffer)
  %same_header = func.call )LOOM" +
               SymbolRef{"text.equal"} +
               "(%actual_header, %header) : (buffer, buffer) -> (i1)\n  func.call " +
               SymbolRef{"text.turn_check"} +
               "(%same_header) : (i1)\n  %result = func.call " +
               SymbolRef{"text.slice"} +
               R"LOOM((%without_suffix, %header_length, %full_length) : (buffer, offset, offset) -> (buffer)
)LOOM");
        }
      }
      const std::string result_name = singleton_formatter && !factored_formatter
                                          ? "%result"
                                          : "%rendered_call";
      code += "  %length = buffer.length " + result_name + "\n";
      code += "  %zero_length = index.constant 0 : offset\n";
      code += "  %nonempty = index.cmp ne, %length, %zero_length : offset\n";
      code += (LoomText{"  func.call "} + SymbolRef{"text.turn_check"} +
               "(%nonempty) : (i1)\n");
      code += "  %length64 = index.cast %length : offset to i64\n";
      code += "  func.return " + result_name + ", %length64 : buffer, i64\n}\n";
    }
  }
  if (deferred_formatter) {
    {
      module.Declare({"members"},
                     {{"buffer"}, {"buffer", "i32", "i64"}, {"value"}, "json"});
      module.Declare({"text.input_member"},
                     {{"buffer", "buffer", "i64", "i64"},
                      {"buffer", "buffer", "i64"},
                      {"source", "members", "count", "ordinal"}});
      module.Declare({"text.string"},
                     {{"buffer", "buffer"}, {"buffer", "i1"}, {"json", "key"}});
      code += module.Functions(
          {"render_tool", "text.turn_format_tools"},
          LoomText{R"LOOM(
// Native concatenates source-owned fragments. They are not public tool JSON.
func.def public )LOOM"} +
              SymbolRef{"render_tool"} +
              R"LOOM((%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %object = buffer.constant utf8("{}") : buffer
  %name_key = buffer.constant utf8("name") : buffer
  %args_key = buffer.constant utf8("arguments") : buffer
  %named = func.call )LOOM" +
              SymbolRef{"text.turn_set"} +
              R"LOOM((%object, %name_key, %name) : (buffer, buffer, buffer) -> (buffer)
  %record = func.call )LOOM" +
              SymbolRef{"text.turn_set"} +
              R"LOOM((%named, %args_key, %arguments) : (buffer, buffer, buffer) -> (buffer)
  %zero = scalar.constant 0 : i64
  %valid = scalar.cmpi sge, %ordinal, %zero : i64
  func.call )LOOM" +
              SymbolRef{"text.turn_check"} + R"LOOM((%valid) : (i1)
  %first = scalar.cmpi eq, %ordinal, %zero : i64
  %empty = buffer.constant utf8("") : buffer
  %comma = buffer.constant utf8(",") : buffer
  %separator = scf.select %first, %empty, %comma : buffer
  %result = func.call )LOOM" +
              SymbolRef{"text.join8"} +
              R"LOOM((%separator, %record, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  %length = buffer.length %result
  %wide = index.cast %length : offset to i64
  func.return %result, %wide : buffer, i64
}
func.def )LOOM" +
              SymbolRef{"text.turn_format_tools"} +
              R"LOOM((%fragments: buffer, %format: i64) -> (buffer) {
  %open = buffer.constant utf8("[") : buffer
  %close = buffer.constant utf8("]") : buffer
  %empty = buffer.constant utf8("") : buffer
  %array = func.call )LOOM" +
              SymbolRef{"text.join8"} +
              R"LOOM((%open, %fragments, %close, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  %records, %kind, %count0 = func.call )LOOM" +
              SymbolRef{"members"} +
              R"LOOM((%array) : (buffer) -> (buffer, i32, i64)
  %array_kind = scalar.constant 3 : i32
  %is_array = scalar.cmpi eq, %kind, %array_kind : i32
  func.call )LOOM" +
              SymbolRef{"text.turn_check"} + R"LOOM((%is_array) : (i1)
  %count64 = scalar.assume %count0 [range(%count0, 0, 2147483647)] : i64
  %count = index.cast %count64 : i64 to index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %name_key = buffer.constant utf8("name") : buffer
  %args_key = buffer.constant utf8("arguments") : buffer
  %result = scf.for %i = [%zero to %count step %one](%prior = %empty : buffer) -> (buffer) {
    %ordinal = index.cast %i : index to i64
    %ignored, %record, %record_kind = func.call )LOOM" +
              SymbolRef{"text.input_member"} +
              R"LOOM((%array, %records, %count64, %ordinal) : (buffer, buffer, i64, i64) -> (buffer, buffer, i64)
    %name, %has_name = func.call )LOOM" +
              SymbolRef{"text.string"} +
              R"LOOM((%record, %name_key) : (buffer, buffer) -> (buffer, i1)
    %args, %has_args = func.call )LOOM" +
              SymbolRef{"text.string"} +
              R"LOOM((%record, %args_key) : (buffer, buffer) -> (buffer, i1)
    %valid = scalar.andi %has_name, %has_args : i1
    func.call )LOOM" +
              SymbolRef{"text.turn_check"} + "(%valid) : (i1)\n");
    }
    AppendFormatDispatch(
        code, formatters.size(), "    ", {"call"}, "buffer",
        [&](size_t id, const std::string &indent) {
          code +=
              indent + "  %call, %length = func.call " +
              SymbolRef{"text.turn_call_" + std::to_string(id)} +
              "(%name, %args, %ordinal) : (buffer, buffer, i64) -> (buffer, i64)\n";
          code += indent + "  scf.yield %call : buffer\n";
        },
        [&](const std::string &indent) {
          code += indent + "%invalid = scalar.constant false : i1\n";
          code +=
              indent + (LoomText{"func.call "} + SymbolRef{"text.turn_check"} +
                        "(%invalid) : (i1)\n");
          code += indent + "scf.yield %empty : buffer\n";
        });
    code +=
        (LoomText{"\n    %joined = func.call "} + SymbolRef{"text.join8"} +
         R"LOOM((%prior, %call0, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
    scf.yield %joined : buffer
  }
  func.return %result : buffer
}
)LOOM");
  }
  for (auto &recipe : turn_recipes)
    products.push_back(std::move(recipe.product));
  if (!module.Publish(wrapper, diagnostic))
    return false;
  products.push_back(std::move(wrapper));
  GeneratedTemplate result;
  if (!CombineGeneratedTemplates(products, "complete_text", &result,
                                 diagnostic))
    return false;
  TextTurnControls controls;
  controls.renderer = std::move(result);
  controls.omitted_request_bindings.assign(omitted.begin(), omitted.end());
  *out = std::move(controls);
  if (diagnostic)
    *diagnostic = {};
  return true;
}

bool EmitTextTurnControls(std::string_view source, std::string_view source_name,
                          const TextFormatAnalysis &analysis,
                          const TextFormatBindings &bindings,
                          TextTurnControls *out, Diagnostic *diagnostic,
                          bool allow_terminal_reuse) {
  std::unique_ptr<SourceTemplate> unit;
  GeneratedTemplate input;
  return SourceTemplate::Parse(source, source_name, &unit, diagnostic) &&
         hrx::jinja::internal::CompileTemplate(*unit, &input, diagnostic) &&
         internal::EmitTextTurnControls(*unit, input, analysis, bindings, out,
                                        diagnostic, allow_terminal_reuse);
}
} // namespace hrx::text::serve
