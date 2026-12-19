// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/template_analysis.h"
#include "lib/text/serve/control_module.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/serve/turn_controls_internal.h"
#include "lib/text/serve/native_bindings.h"
#include "lib/text/serve/pattern_lowering.h"
#include "lib/jinja/source_template.h"
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace hrx::text::serve {
namespace {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace internal;
using hrx::jinja::MakeMember;
using hrx::jinja::MakeName;
using TurnParts = std::vector<TextFormatPart>;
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
      return MakeInteger(*calls);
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
        return MakeInteger(0);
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
        !SameTurnNodes(a[i].body_error_statements.body,
                       b[i].body_error_statements.body) ||
        !SameTurnNodes(a[i].otherwise_error_statements.body,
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
  if (e.kind == Expr::Kind::Binary &&
      (e.text == ">" || e.text == "==" || e.text == "!=" || e.text == "<=") &&
      e.args.size() == 2 && e.args[1].kind == Expr::Kind::Integer &&
      e.args[1].text == "0" && e.args[0].kind == Expr::Kind::Filter &&
      e.args[0].text == "length" && e.args[0].args.size() == 1 &&
      TurnCallsName(e.args[0].args[0], analysis))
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

TurnParts WithoutFencedContentPrefix(TurnParts parts) {
  TurnParts result;
  for (auto &part : parts) {
    part.body = WithoutFencedContentPrefix(std::move(part.body));
    part.otherwise = WithoutFencedContentPrefix(std::move(part.otherwise));
    const bool content_body =
        TurnContainsCapture(part.body, TextCapture::Content);
    const bool content_other =
        TurnContainsCapture(part.otherwise, TextCapture::Content);
    const auto tool_shape = [](const TurnParts &arm) {
      return TurnContainsCapture(arm, TextCapture::FunctionName) &&
             TurnContainsCapture(arm, TextCapture::Arguments);
    };
    if (part.capture == TextCapture::Choice && content_body != content_other &&
        tool_shape(part.body) && tool_shape(part.otherwise)) {
      auto selected =
          content_body ? std::move(part.otherwise) : std::move(part.body);
      result.insert(result.end(), std::make_move_iterator(selected.begin()),
                    std::make_move_iterator(selected.end()));
    } else {
      result.push_back(std::move(part));
    }
  }
  return result;
}

bool PartitionCallParts(const SourceTemplate &unit,
                        const TextFormatAlternative &format,
                        const TextFormatAnalysis &analysis,
                        const std::vector<Expr> &guards,
                        const std::string &ordinal_binding, TurnParts *prefix,
                        TurnParts *body, Diagnostic *diagnostic) {
  const auto source = unit.source(), name = unit.source_name();
  auto call_body = format.tools.call_body;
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
    TextFormatPart ordinal;
    ordinal.capture = TextCapture::Choice;
    ordinal.predicate =
        MakeBinary("==", MakeName(ordinal_binding), MakeInteger(0));
    ordinal.body = WithoutFencedContentPrefix(
        TurnSimplifyParts(call_body, analysis, guards, true));
    ordinal.otherwise = WithoutFencedContentPrefix(
        TurnSimplifyParts(call_body, analysis, guards, false));
    *body = {std::move(ordinal)};
  } else if (!call_body.empty() &&
             !TurnSplitCall(TurnSimplifyParts(call_body, analysis, guards),
                            analysis, prefix, body))
    return Fail(
        source, name, Offset(format),
        "a401 render_tool cannot factor source call arms with different records",
        diagnostic);
  // Keep the invariant opening bytes in each genuine call fragment. Only
  // content/ordinal-dependent spacing belongs to completion's first prefix.
  const auto opening = TurnLiteralSuffix(*prefix);
  if (!opening.empty()) {
    if (!TurnRemoveSuffix(prefix, opening))
      return Fail(source, name, Offset(format),
                  "cannot factor source call opening", diagnostic);
    TextFormatPart literal;
    literal.capture = TextCapture::Literal;
    literal.literal = opening;
    body->insert(body->begin(), std::move(literal));
  }
  return true;
}

bool CompileAppendValidation(const SourceTemplate &unit,
                             const TextFormatAnalysis &analysis,
                             const TextFormatBindings &bindings,
                             const std::set<std::string> &request_inputs,
                             size_t id,
                             std::vector<GeneratedTemplate> *products,
                             std::set<std::string> *omitted,
                             std::string *check_entry, std::string *error_entry,
                             Diagnostic *diagnostic) {
  const auto source = unit.source(), name = unit.source_name();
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
    const auto *error =
        TurnValidationError(format.assistant_pattern, guard, &statement_error);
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
    if (append_error && !SameExpressionIgnoringLocations(*append_error, *error))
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
    if (!CompileTemplateRenderer(source, name, append_check, &check, diagnostic,
                                 "_append_check_" + std::to_string(id)))
      return false;
    products->push_back(check);
  }
  *check_entry = check.entrypoint;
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
                       request_inputs, omitted, source, name, Offset(format),
                       diagnostic))
      return false;
    *error_entry = generated_error.entrypoint;
    products->push_back(std::move(generated_error));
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
  TurnToolRenderers renderers;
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
  std::string formatter_header, formatter_suffix;
  GeneratedTemplate wrapper;
  wrapper.entrypoint = "complete_text";
  wrapper.helper_requirements = {"lib/text/common/strings.loom",
                                 "lib/text/common/json.loom",
                                 "lib/text/common/jinja.loom"};
  ControlModule module;
  for (size_t id = 0; id < analysis.alternatives.size(); ++id) {
    const auto &format = analysis.alternatives[id];
    std::string check_entry, error_entry;
    if (!CompileAppendValidation(unit, analysis, bindings, request_inputs, id,
                                 &products, &omitted, &check_entry,
                                 &error_entry, diagnostic))
      return false;
    append_checks.push_back(std::move(check_entry));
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
    RecipeBuilder call_builder(analysis, source);
    ordinal_binding = call_builder.ordinal_binding();
    if (!PartitionCallParts(unit, format, analysis, guards, ordinal_binding,
                            &prefix, &body, diagnostic))
      return false;
    const auto &message_calls = format.tools.tagged;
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
                 SameTurnNodes(previous.ast.body, turn_ast.body,
                               TurnSyntaxLocations::Preserve);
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
          MakeBinary("!=", MakeName(ordinal_binding), MakeInteger(0));
      separator.body = std::move(following);
      TurnParts call_parts{std::move(separator)};
      call_parts.insert(call_parts.end(), body.begin(), body.end());
      Template call_ast;
      GeneratedTemplate call;
      if (!call_builder.BuildCall(call_parts, &call_ast, &error))
        return Fail(source, name, Offset(format), error, diagnostic);
      const auto same = std::find_if(
          candidates.begin(), candidates.end(), [&](const auto &candidate) {
            return SameTurnNodes(candidate.ast.body, call_ast.body,
                                 TurnSyntaxLocations::Preserve);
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
    if (renderers.available &&
        (candidate.product.source != renderers.common.source ||
         candidate.mapping != renderers.maps_arguments ||
         candidate.factored_singleton != renderers.factored)) {
      if ((dialect_pair || fenced_calls) && !format.historical_single_call &&
          !renderers.singleton) {
        renderers.deferred = true;
      } else {
        return Fail(
            source, name, Offset(format),
            "a401 render_tool has source routes requiring unavailable request context",
            diagnostic);
      }
    }
    renderers.common = candidate.product;
    renderers.maps_arguments = candidate.mapping;
    if (renderers.available &&
        renderers.singleton != format.historical_single_call)
      return Fail(
          source, name, Offset(format),
          "a401 render_tool source routes disagree about singleton call framing",
          diagnostic);
    renderers.singleton = format.historical_single_call;
    renderers.factored = candidate.factored_singleton;
    if (renderers.singleton) {
      formatter_header = format.assistant_header;
      formatter_suffix = format.historical_frame_suffix;
    }
    renderers.available = true;
  }
  if (!candidates.empty() && !renderers.available)
    return Fail(
        source, name, 0,
        "a401 render_tool has no source route in the admitted request domain",
        diagnostic);
  if (renderers.deferred) {
    renderers.by_format.resize(analysis.alternatives.size());
    renderers.maps_by_format.resize(analysis.alternatives.size());
    for (const auto &candidate : candidates) {
      auto product = candidate.product;
      if (!jinja::internal::SuffixGeneratedTemplate(
              product, "_" + std::to_string(candidate.alternative), diagnostic))
        return false;
      renderers.by_format[candidate.alternative] = product;
      renderers.maps_by_format[candidate.alternative] = candidate.mapping;
      products.push_back(std::move(product));
    }
  } else if (renderers.available) {
    products.push_back(renderers.common);
  }
  GeneratedTemplate reflow;
  Template reflow_ast;
  if (allow_terminal_reuse) {
    if (!BuildPriorReflow(unit, analysis, &reflow_ast, diagnostic))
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
  EmitAppendValidation(module, append_checks);
  EmitCompletionHooks(module, turns, direct_turns, append_errors, reflow_entry,
                      renderers.deferred, allow_terminal_reuse);
  EmitToolHooks(module, renderers);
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
