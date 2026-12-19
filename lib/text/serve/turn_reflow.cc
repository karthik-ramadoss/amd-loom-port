// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/turn_controls_internal.h"

#include "lib/jinja/ast_tools.h"
#include "lib/jinja/source_template.h"
#include "lib/text/analysis/syntax_queries.h"
#include "lib/text/serve/discovery_support.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace hrx::text::serve::internal {
using namespace hrx::jinja;
using namespace hrx::text::analysis;

namespace {
bool SameSourceExpression(const Expr &a, const Expr &b) {
  return a.kind == b.kind && a.text == b.text && a.offset == b.offset &&
         a.end == b.end && a.keywords == b.keywords &&
         a.comparison_operators == b.comparison_operators &&
         a.args.size() == b.args.size() &&
         std::equal(a.args.begin(), a.args.end(), b.args.begin(),
                    SameSourceExpression);
}
} // namespace

bool SameTurnNodes(const std::vector<Node> &a, const std::vector<Node> &b,
                   TurnSyntaxLocations locations) {
  if (a.size() != b.size())
    return false;
  const bool preserve = locations == TurnSyntaxLocations::Preserve;
  const auto same_expr =
      preserve ? SameSourceExpression : SameExpressionIgnoringLocations;
  return std::equal(
      a.begin(), a.end(), b.begin(), [&](const Node &left, const Node &right) {
        return left.kind == right.kind && left.text == right.text &&
               (!preserve ||
                (left.offset == right.offset && left.end == right.end)) &&
               same_expr(left.expression, right.expression) &&
               left.predicate.has_value() == right.predicate.has_value() &&
               (!left.predicate ||
                same_expr(*left.predicate, *right.predicate)) &&
               left.parameters == right.parameters &&
               left.defaults.size() == right.defaults.size() &&
               std::equal(left.defaults.begin(), left.defaults.end(),
                          right.defaults.begin(), same_expr) &&
               SameTurnNodes(left.body, right.body, locations) &&
               SameTurnNodes(left.otherwise, right.otherwise, locations);
      });
}

namespace {
bool TurnLiveWrite(const std::vector<Node> &nodes,
                   const TextFormatAnalysis &analysis) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set)
      for (const auto &name : analysis.completion_output_dependencies)
        if (name == node.text || syntax::IsBindingField(name, node.text) ||
            syntax::IsBindingField(node.text, name))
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
  return MakeUnary("not", MakeUnary("not", std::move(value)));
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

// Compute only source control facts. Value-producing macros retain their full
// bodies; removing their output would change assignments and branch truth.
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
      if (!dead && !SameTurnNodes(node.body, node.otherwise) &&
          (message.empty() || !(TurnReasoningRewrite(node, analysis) ||
                                TurnTrailingWhitespaceRewrite(node) ||
                                TurnOptionalLiteralRewrite(node))))
        (*errors)[node.offset] =
            "a401 completion cannot qualify this source history rewrite";
      if (!dead && !SameTurnNodes(node.body, node.otherwise) &&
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
} // namespace

bool BuildPriorReflow(const SourceTemplate &source,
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

} // namespace hrx::text::serve::internal
