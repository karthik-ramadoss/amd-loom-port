// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/template_analysis.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/analysis/selector.h"
#include "lib/jinja/source_template.h"
#include "lib/jinja/analysis.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include "lib/jinja/ast_tools.h"
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace hrx::text::serve::internal {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
Node EffortSelection(int value) {
  Node result;
  result.kind = Node::Kind::Output;
  result.expression.kind = Expr::Kind::List;
  Expr number;
  number.kind = Expr::Kind::Integer;
  number.text = std::to_string(value);
  result.expression.args.push_back(number);
  number.text = "0";
  result.expression.args.push_back(std::move(number));
  return result;
}

// Retain actual native setup semantics, not an interpreter of their values.
// Ordinary prompt output is irrelevant to the domain selector. Macro output
// remains intact because a setup expression may call the macro.

std::vector<Node> EffortSetup(const std::vector<Node> &nodes) {
  std::vector<Node> result;
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Text || node.kind == Node::Kind::Output)
      continue;
    auto copy = node;
    if (node.kind != Node::Kind::Macro) {
      copy.body = EffortSetup(node.body);
      copy.otherwise = EffortSetup(node.otherwise);
    }
    result.push_back(std::move(copy));
  }
  return result;
}

const std::vector<std::string> &EffortVocabulary() {
  static const std::vector<std::string> values{
      "none", "minimal", "low", "medium", "high", "xhigh", "max"};
  return values;
}

struct EffortNormalization {
  // Empty for an unmodified alias. Facts belong to a binding, so copies made
  // before a rewrite retain their own, potentially different input domain.
  std::string from, to;
};
using EffortAliases = std::map<std::string, EffortNormalization>;

const EffortNormalization *EffortAlias(const Expr &expression,
                                       const EffortAliases &aliases) {
  if (expression.kind == Expr::Kind::Name) {
    const auto found = aliases.find(expression.text);
    return found == aliases.end() ? nullptr : &found->second;
  }
  if (expression.kind == Expr::Kind::Filter &&
      (expression.text == "default" || expression.text == "d") &&
      !expression.args.empty())
    return EffortAlias(expression.args[0], aliases);
  return nullptr;
}

bool EffortRewrite(const Node &node, EffortAliases *aliases) {
  const auto &condition = node.expression;
  if (condition.kind != Expr::Kind::Binary || condition.text != "==" ||
      condition.args.size() != 2 ||
      condition.args[0].kind != Expr::Kind::Name ||
      condition.args[1].kind != Expr::Kind::String)
    return false;
  const auto binding = aliases->find(condition.args[0].text);
  if (binding == aliases->end() || !binding->second.from.empty())
    return false;
  const auto whitespace = [](const Node &part) {
    return part.kind == Node::Kind::Text &&
           part.text.find_first_not_of(" \t\r\n") == std::string::npos;
  };
  for (const auto &part : node.otherwise)
    if (!whitespace(part))
      return false;
  const Node *assignment = nullptr;
  for (const auto &part : node.body) {
    if (whitespace(part))
      continue;
    if (assignment || part.kind != Node::Kind::Set ||
        part.text != binding->first ||
        part.expression.kind != Expr::Kind::String)
      return false;
    assignment = &part;
  }
  if (!assignment)
    return false;
  const auto &vocabulary = EffortVocabulary();
  for (const auto &literal :
       {condition.args[1].text, assignment->expression.text})
    if (std::find(vocabulary.begin(), vocabulary.end(), literal) ==
        vocabulary.end())
      return false;
  binding->second = {condition.args[1].text, assignment->expression.text};
  return true;
}

bool Raises(const std::vector<Node> &body) {
  bool raises = false;
  for (const auto &node : body) {
    if (node.kind == Node::Kind::Text &&
        node.text.find_first_not_of(" \t\r\n") == std::string::npos)
      continue;
    if (node.kind != Node::Kind::Output ||
        node.expression.kind != Expr::Kind::Call ||
        node.expression.args.empty() ||
        node.expression.args[0].kind != Expr::Kind::Name ||
        node.expression.args[0].text != "raise_exception")
      return false;
    raises = true;
  }
  return raises;
}

struct EffortGuard {
  std::set<std::string> domain;
  std::vector<Node> selector;
  size_t offset = 0;
  bool numeric_profile = false;
  bool nullable = false;
  bool mode_switch = false;
  std::string numeric_default;
  std::optional<std::string> history_default;
};

// A numeric-map effort macro still advertises only native STRING options.
// Recognize its value flow, then execute both the selector and original source.
// Raw numeric/null/bool admission is a distinct source-only contract.
std::optional<EffortGuard> NumericEffortGuard(const SourceTemplate &unit) {
  const auto name = [](const Expr &e, std::string_view text) {
    return e.kind == Expr::Kind::Name && e.text == text;
  };
  const auto number = [](const Expr &e) -> std::optional<double> {
    if (e.kind != Expr::Kind::Floating && e.kind != Expr::Kind::Integer)
      return std::nullopt;
    double value;
    const auto parsed =
        std::from_chars(e.text.data(), e.text.data() + e.text.size(), value);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != e.text.data() + e.text.size() || !std::isfinite(value))
      return std::nullopt;
    return value;
  };
  const auto test = [&](const Expr &e, std::string_view kind,
                        std::string_view subject) {
    return e.kind == Expr::Kind::Test && e.text == kind && e.args.size() == 1 &&
           name(e.args[0], subject);
  };
  const auto meaningful = [](const std::vector<Node> &nodes) {
    std::vector<Node> result;
    for (const auto &n : nodes)
      if (n.kind != Node::Kind::Text ||
          n.text.find_first_not_of(" \t\r\n") != std::string::npos)
        result.push_back(n);
    return result;
  };
  std::optional<EffortGuard> selected;
  for (const auto &[macro_name, macro] : unit.analysis_macros()) {
    if (!macro->parameters.empty())
      continue;
    const auto body = meaningful(macro->body);
    if (body.size() < 3 || body[0].kind != Node::Kind::Set ||
        body[1].kind != Node::Kind::If || body[2].kind != Node::Kind::If)
      continue;
    const auto &initial = body[0].expression;
    const auto &eff = body[0].text;
    if (initial.kind != Expr::Kind::Conditional || initial.args.size() != 3 ||
        !name(initial.args[1], "reasoning_effort") || !number(initial.args[2]))
      continue;
    const auto &present = initial.args[0];
    if (present.kind != Expr::Kind::Binary || present.text != "and" ||
        present.args.size() != 2 ||
        !test(present.args[0], "defined", "reasoning_effort") ||
        present.args[1].kind != Expr::Kind::Unary ||
        present.args[1].text != "not" || present.args[1].args.size() != 1 ||
        !test(present.args[1].args[0], "none", "reasoning_effort") ||
        !test(body[1].expression, "string", eff))
      continue;
    const auto strings = meaningful(body[1].body),
               numbers = meaningful(body[1].otherwise);
    if (strings.size() != 3 || numbers.size() != 1 ||
        strings[0].kind != Node::Kind::Set ||
        strings[1].kind != Node::Kind::If ||
        strings[2].kind != Node::Kind::Set ||
        numbers[0].kind != Node::Kind::Set)
      continue;
    const auto &key = strings[0].text, &num = strings[2].text;
    const auto &trim = strings[0].expression,
               &membership = strings[1].expression;
    const auto &lookup = strings[2].expression,
               &convert = numbers[0].expression;
    if (trim.kind != Expr::Kind::Filter || trim.text != "trim" ||
        trim.args.size() != 1 || !name(trim.args[0], eff) ||
        membership.kind != Expr::Kind::Binary || membership.text != "not in" ||
        membership.args.size() != 2 || !name(membership.args[0], key) ||
        membership.args[1].kind != Expr::Kind::Name ||
        !Raises(strings[1].body) || !strings[1].otherwise.empty() ||
        lookup.kind != Expr::Kind::GetItem || lookup.args.size() != 2 ||
        !name(lookup.args[0], membership.args[1].text) ||
        !name(lookup.args[1], key) || numbers[0].text != num ||
        convert.kind != Expr::Kind::Filter || convert.text != "float" ||
        convert.args.size() != 1 || !name(convert.args[0], eff))
      continue;
    const auto &range = body[2].expression;
    if (range.kind != Expr::Kind::Binary || range.text != "or" ||
        range.args.size() != 2 || !Raises(body[2].body) ||
        !body[2].otherwise.empty())
      continue;
    const auto &lo = range.args[0], &hi = range.args[1];
    if (lo.kind != Expr::Kind::Binary || lo.text != "<" ||
        lo.args.size() != 2 || !name(lo.args[0], num) ||
        hi.kind != Expr::Kind::Binary || hi.text != ">" ||
        hi.args.size() != 2 || !name(hi.args[0], num) || !number(lo.args[1]) ||
        !number(hi.args[1]))
      continue;
    const Node *map = nullptr;
    const auto &map_name = membership.args[1].text;
    for (const auto &n : unit.ast().body)
      if (n.kind == Node::Kind::Set && n.text == map_name &&
          n.offset < macro->offset)
        map = &n;
    if (!map || map->expression.kind != Expr::Kind::Dict ||
        map->expression.args.empty() || map->expression.args.size() % 2)
      continue;
    bool safe = true;
    size_t writes = 0;
    jinja::VisitSyntax(
        unit.ast().body,
        [&](const Node &n) {
          if (n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture)
            VisitBindingTargets(n, [&](std::string_view target) {
              writes += target == map_name;
            });
          if (n.kind == Node::Kind::For)
            writes += n.text == map_name;
          if (n.kind == Node::Kind::Macro &&
              std::find(n.parameters.begin(), n.parameters.end(), map_name) !=
                  n.parameters.end())
            safe = false;
        },
        [](const Expr &) {});
    safe &= writes == 1;
    const std::set<std::string> locals{
        eff, key, num, map_name, "reasoning_effort", "raise_exception"};
    jinja::VisitSyntax(
        macro->body,
        [&](const Node &n) {
          if (n.kind == Node::Kind::For || n.kind == Node::Kind::Capture ||
              n.kind == Node::Kind::Macro ||
              (n.kind == Node::Kind::Set &&
               (n.text.find('.') != std::string::npos ||
                !locals.count(n.text))))
            safe = false;
        },
        [&](const Expr &e) {
          if ((e.kind == Expr::Kind::Name && !locals.count(e.text)) ||
              (e.kind == Expr::Kind::Call &&
               (e.args.empty() || !name(e.args[0], "raise_exception"))))
            safe = false;
        });
    for (size_t i = 3; i < body.size(); ++i)
      jinja::VisitSyntax(
          std::vector<Node>{body[i]},
          [&](const Node &n) {
            if (n.kind != Node::Kind::Text && n.kind != Node::Kind::Output &&
                n.kind != Node::Kind::If)
              safe = false;
          },
          [&](const Expr &e) {
            if ((e.kind == Expr::Kind::Name && e.text != num) ||
                e.kind == Expr::Kind::Call)
              safe = false;
          });
    if (!safe)
      continue;
    EffortGuard guard;
    guard.offset = macro->offset;
    guard.numeric_profile = true;
    size_t defaults = 0;
    for (size_t i = 0; i < map->expression.args.size(); i += 2) {
      const auto &k = map->expression.args[i], &v = map->expression.args[i + 1];
      const auto value = number(v);
      if (k.kind != Expr::Kind::String || !value ||
          *value < *number(lo.args[1]) || *value > *number(hi.args[1]) ||
          !guard.domain.insert(k.text).second) {
        safe = false;
        break;
      }
      if (*value == *number(initial.args[2])) {
        guard.numeric_default = k.text;
        ++defaults;
      }
    }
    if (!safe || defaults != 1 || selected)
      return std::nullopt;
    guard.selector = {*map, body[0]};
    Node choice = body[1];
    choice.body = {strings[0]};
    Node member = strings[1];
    member.body = {EffortSelection(1)};
    member.otherwise = {EffortSelection(0)};
    choice.body.push_back(std::move(member));
    choice.otherwise = {numbers[0]};
    Node bound = body[2];
    bound.body = {EffortSelection(1)};
    bound.otherwise = {EffortSelection(0)};
    choice.otherwise.push_back(std::move(bound));
    guard.selector.push_back(std::move(choice));
    selected = std::move(guard);
  }
  return selected;
}

// Literal if branches share their parent's assignment scope. Track only the
// reachable statements so a dead rewrite cannot invalidate an effort alias.
std::vector<const Node *> LiteralReachable(const std::vector<Node> &nodes) {
  std::vector<const Node *> reachable;
  const auto visit = [&](auto &&self, const std::vector<Node> &body) -> void {
    for (const auto &node : body) {
      if (node.kind == Node::Kind::If &&
          node.expression.kind == Expr::Kind::Boolean) {
        self(self, node.expression.text == "true" ? node.body : node.otherwise);
      } else {
        reachable.push_back(&node);
      }
    }
  };
  visit(visit, nodes);
  return reachable;
}

void ForgetAssigned(const std::vector<Node> &nodes, EffortAliases *aliases) {
  for (const auto *statement : LiteralReachable(nodes)) {
    const auto &node = *statement;
    if (node.kind == Node::Kind::Set)
      aliases->erase(node.text);
    if (node.kind != Node::Kind::Macro) {
      ForgetAssigned(node.body, aliases);
      ForgetAssigned(node.otherwise, aliases);
    }
  }
}

// Recognize only the finite literal error-guard shape. Actual source
// conditions, defaults, scopes and membership execute through the existing
// compiler below.
std::vector<EffortGuard> FindEffortGuards(const std::vector<Node> &nodes,
                                          EffortAliases aliases = {
                                              {"reasoning_effort", {}}}) {
  std::vector<EffortGuard> result;
  std::vector<Node> setup;
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set) {
      const auto *alias = EffortAlias(node.expression, aliases);
      const bool tracked = alias != nullptr;
      const auto normalization = alias ? *alias : EffortNormalization{};
      aliases.erase(node.text);
      if (tracked)
        aliases[node.text] = normalization;
    } else if (node.kind == Node::Kind::If) {
      const auto &condition = node.expression;
      auto membership = &condition;
      const auto nonnull = [](const Expr &e, const Expr &subject) {
        return e.kind == Expr::Kind::Unary && e.text == "not" &&
               e.args.size() == 1 && e.args[0].kind == Expr::Kind::Test &&
               e.args[0].text == "none" && e.args[0].args.size() == 1 &&
               SameExpressionIgnoringLocations(e.args[0].args[0], subject);
      };
      if (condition.kind == Expr::Kind::Binary && condition.text == "and" &&
          condition.args.size() == 2) {
        const auto &right = condition.args[1];
        if (right.kind == Expr::Kind::Binary && right.text == "not in" &&
            right.args.size() == 2 && nonnull(condition.args[0], right.args[0]))
          membership = &right;
      }
      if (membership->kind == Expr::Kind::Binary &&
          membership->text == "not in" && membership->args.size() == 2 &&
          EffortAlias(membership->args[0], aliases) &&
          (membership->args[1].kind == Expr::Kind::Tuple ||
           membership->args[1].kind == Expr::Kind::List) &&
          Raises(node.body)) {
        EffortGuard guard;
        guard.offset = node.offset;
        guard.nullable = membership != &condition;
        for (const auto &literal : membership->args[1].args) {
          if (literal.kind != Expr::Kind::String) {
            guard.domain.clear();
            break;
          }
          guard.domain.insert(literal.text);
        }
        const auto &normalization = *EffortAlias(membership->args[0], aliases);
        if (!normalization.from.empty()) {
          // The condition still executes its original literal domain. Publish
          // its preimage under the one proved rewrite, including removed
          // inputs.
          const bool admitted = guard.domain.count(normalization.to);
          guard.domain.erase(normalization.from);
          if (admitted)
            guard.domain.insert(normalization.from);
        }
        if (!guard.domain.empty()) {
          guard.selector = setup;
          Node branch;
          branch.kind = Node::Kind::If;
          branch.expression = condition;
          branch.body.push_back(EffortSelection(1));      // rejected
          branch.otherwise.push_back(EffortSelection(0)); // admitted
          guard.selector.push_back(std::move(branch));
          result.push_back(std::move(guard));
        }
      } else {
        for (bool yes : {true, false}) {
          auto children =
              FindEffortGuards(yes ? node.body : node.otherwise, aliases);
          for (auto &guard : children) {
            Node branch;
            branch.kind = Node::Kind::If;
            branch.expression = condition;
            branch.body = yes ? std::move(guard.selector)
                              : std::vector<Node>{EffortSelection(2)};
            branch.otherwise = yes ? std::vector<Node>{EffortSelection(2)}
                                   : std::move(guard.selector);
            guard.selector = setup;
            guard.selector.push_back(std::move(branch));
            result.push_back(std::move(guard));
          }
        }
      }
      if (!EffortRewrite(node, &aliases)) {
        const bool literal = condition.kind == Expr::Kind::Boolean;
        if (!literal || condition.text == "true")
          ForgetAssigned(node.body, &aliases);
        if (!literal || condition.text != "true")
          ForgetAssigned(node.otherwise, &aliases);
      }
    } else if (node.kind == Node::Kind::For) {
      // A finite discovery guard inside a history loop needs a scope-specific
      // proof; do not turn one iteration's domain into a global capability.
      ForgetAssigned(node.body, &aliases);
      ForgetAssigned(node.otherwise, &aliases);
    }
    auto retained = EffortSetup({node});
    setup.insert(setup.end(), retained.begin(), retained.end());
  }
  return result;
}

// A source can use effort only as a switch between literal initial modes,
// without rejecting inputs. Qualify the native enum in that case, while
// leaving arbitrary effort values and history-dependent normalization to the
// normal unsupported-feature path.
std::optional<EffortGuard> FindEffortModeSwitch(const Template &source) {
  constexpr std::string_view effort = "reasoning_effort";
  const auto reads_effort = [&](const Expr &value) {
    return value.kind == Expr::Kind::Name && value.text == effort;
  };
  const auto mentions = [&](const Expr &expr) {
    bool found = false;
    VisitSyntax(expr, [&](const Expr &value) { found |= reads_effort(value); });
    return found;
  };
  const auto literal = [](const Expr &expr) {
    return expr.kind == Expr::Kind::Boolean || expr.kind == Expr::Kind::String;
  };
  size_t budget = 64;
  const auto condition = [&](auto &&self, const Expr &expr) -> bool {
    if (budget == 0)
      return false;
    --budget;
    if (!mentions(expr)) {
      bool calls = false;
      VisitSyntax(expr, [&](const Expr &value) {
        calls |= value.kind == Expr::Kind::Call;
      });
      return !calls;
    }
    if (expr.kind == Expr::Kind::Unary && expr.text == "not" &&
        expr.args.size() == 1)
      return self(self, expr.args[0]);
    if (expr.kind == Expr::Kind::Test && expr.args.size() == 1)
      return reads_effort(expr.args[0]) &&
             (expr.text == "defined" || expr.text == "none");
    if (expr.kind != Expr::Kind::Binary || expr.args.size() != 2)
      return false;
    const auto &left = expr.args[0], &right = expr.args[1];
    if (expr.text == "and" || expr.text == "or")
      return self(self, left) && self(self, right);
    if (!reads_effort(left))
      return false;
    const auto string = [](const Expr &value) {
      return value.kind == Expr::Kind::String;
    };
    if (expr.text == "==" || expr.text == "!=")
      return string(right);
    return (expr.text == "in" || expr.text == "not in") &&
           (right.kind == Expr::Kind::List ||
            right.kind == Expr::Kind::Tuple) &&
           right.args.size() <= EffortVocabulary().size() &&
           std::all_of(right.args.begin(), right.args.end(), string);
  };
  const auto setup = [&](auto &&self, const Node &node) -> bool {
    if (budget == 0)
      return false;
    --budget;
    if (node.kind == Node::Kind::Text)
      return node.text.find_first_not_of(" \t\r\n") == std::string::npos;
    if (node.kind == Node::Kind::Set)
      return node.text != effort && node.text.find('.') == std::string::npos &&
             (literal(node.expression) ||
              (mentions(node.expression) &&
               condition(condition, node.expression)));
    const auto supported = [&](const Node &child) { return self(self, child); };
    return node.kind == Node::Kind::If &&
           condition(condition, node.expression) &&
           std::all_of(node.body.begin(), node.body.end(), supported) &&
           std::all_of(node.otherwise.begin(), node.otherwise.end(), supported);
  };

  const Node *owner = nullptr;
  bool history = false;
  for (const auto &node : source.body) {
    bool uses = false, binds = false;
    const auto binding = [&](const Node &entry) {
      VisitBindingTargets(
          entry, [&](std::string_view name) { binds |= name == effort; });
    };
    const auto expression = [&](const Expr &expr) {
      uses |= reads_effort(expr);
    };
    binding(node);
    VisitSyntax(node.expression, expression);
    if (node.predicate)
      VisitSyntax(*node.predicate, expression);
    for (const auto &value : node.defaults)
      VisitSyntax(value, expression);
    VisitSyntax(node.body, binding, expression);
    VisitSyntax(node.otherwise, binding, expression);
    if (binds)
      return std::nullopt;
    if (uses) {
      if (history || owner || node.kind != Node::Kind::If ||
          !setup(setup, node))
        return std::nullopt;
      owner = &node;
    }
    history |= node.kind == Node::Kind::For;
  }
  if (!owner)
    return std::nullopt;
  EffortGuard result;
  result.offset = owner->offset;
  result.mode_switch = true;
  result.domain.insert(EffortVocabulary().begin(), EffortVocabulary().end());
  result.selector.push_back(EffortSelection(0));
  return result;
}

// A guarded effort alias can be emitted in a prompt setting without
// controlling the response format. Admit the fixed native effort vocabulary
// after the same compiled-render checks as a literal mode switch.
std::optional<EffortGuard> FindEffortPromptSetting(const Template &source) {
  const auto name = [](const Expr &expr, std::string_view value) {
    return expr.kind == Expr::Kind::Name && expr.text == value;
  };
  for (size_t i = 0; i + 1 < source.body.size(); ++i) {
    const auto &set = source.body[i];
    const auto &value = set.expression;
    if (set.kind != Node::Kind::Set || set.text == "reasoning_effort" ||
        set.text.find('.') != std::string::npos ||
        value.kind != Expr::Kind::Conditional || value.args.size() != 3 ||
        !name(value.args[1], "reasoning_effort") ||
        value.args[2].kind != Expr::Kind::String)
      continue;
    const auto &guard = value.args[0];
    const auto all = [&](auto &&self, const Expr &e) -> unsigned {
      if (e.kind == Expr::Kind::Binary && e.text == "and" && e.args.size() == 2)
        return self(self, e.args[0]) | self(self, e.args[1]);
      if (e.kind == Expr::Kind::Test && e.text == "defined" &&
          e.args.size() == 1 && name(e.args[0], "reasoning_effort"))
        return 1;
      if (e.kind == Expr::Kind::Unary && e.text == "not" &&
          e.args.size() == 1 && e.args[0].kind == Expr::Kind::Test &&
          e.args[0].text == "none" && e.args[0].args.size() == 1 &&
          name(e.args[0].args[0], "reasoning_effort"))
        return 2;
      if (e.kind == Expr::Kind::Binary && e.text == "!=" &&
          e.args.size() == 2 && name(e.args[0], "reasoning_effort") &&
          e.args[1].kind == Expr::Kind::String && e.args[1].text.empty())
        return 4;
      return 8;
    };
    if (all(all, guard) != 7)
      continue;
    const auto &output = source.body[i + 1];
    size_t uses = 0;
    const auto setting = [&](auto &&self, const Expr &expr) -> bool {
      if (expr.kind == Expr::Kind::String)
        return true;
      if (name(expr, set.text)) {
        ++uses;
        return true;
      }
      return expr.kind == Expr::Kind::Binary && expr.text == "+" &&
             expr.args.size() == 2 && self(self, expr.args[0]) &&
             self(self, expr.args[1]);
    };
    if (output.kind != Node::Kind::Output ||
        !setting(setting, output.expression) || uses != 1)
      continue;
    bool isolated = true;
    for (size_t j = 0; j < source.body.size(); ++j) {
      if (i == j || i + 1 == j)
        continue;
      VisitSyntax(
          std::vector<Node>{source.body[j]},
          [&](const Node &node) {
            VisitBindingTargets(node, [&](std::string_view target) {
              isolated &= target != "reasoning_effort" && target != set.text;
            });
          },
          [&](const Expr &expr) {
            isolated &=
                !name(expr, "reasoning_effort") && !name(expr, set.text);
          });
    }
    if (!isolated)
      continue;

    EffortGuard result;
    result.offset = set.offset;
    result.mode_switch = true;
    result.domain.insert(EffortVocabulary().begin(), EffortVocabulary().end());
    result.selector.push_back(EffortSelection(0));
    return result;
  }
  return std::nullopt;
}

std::optional<std::string> NullableEffortDefault(const Template &source) {
  std::set<std::pair<std::string, std::string>> defaults;
  const auto gather = [&](auto &&self, const std::vector<Node> &nodes) -> void {
    for (const auto &node : nodes) {
      if (node.kind == Node::Kind::If) {
        self(self, node.body);
        self(self, node.otherwise);
        continue;
      }
      const auto &e = node.expression;
      if (node.kind != Node::Kind::Set || e.kind != Expr::Kind::Conditional ||
          e.args.size() != 3 || e.args[1].kind != Expr::Kind::Name ||
          e.args[1].text != "reasoning_effort" ||
          e.args[2].kind != Expr::Kind::String)
        continue;
      const auto &condition = e.args[0];
      if (condition.kind != Expr::Kind::Unary || condition.text != "not" ||
          condition.args.size() != 1)
        continue;
      const auto &test = condition.args[0];
      if (test.kind == Expr::Kind::Test && test.text == "none" &&
          test.args.size() == 1 &&
          SameExpressionIgnoringLocations(test.args[0], e.args[1]))
        defaults.emplace(node.text, e.args[2].text);
    }
  };
  gather(gather, source.body);
  if (defaults.size() != 1)
    return std::nullopt;
  return defaults.begin()->second;
}

// A request effort rewritten from a field mutated in a prior loop cannot
// use a single cold domain probe to represent every history.
std::optional<size_t> HistoryEffortRewrite(const std::vector<Node> &nodes) {
  std::set<std::string> loop_fields;
  for (const auto *statement : LiteralReachable(nodes)) {
    const auto &node = *statement;
    if (node.kind == Node::Kind::For) {
      jinja::VisitSyntax(
          node.body,
          [&](const Node &child) {
            if (child.kind == Node::Kind::Set &&
                child.text.find('.') != std::string::npos)
              loop_fields.insert(child.text);
          },
          [](const Expr &) {});
      continue;
    }
    std::optional<size_t> offset;
    const auto inspect = [&](const Node &child) {
      const auto &value = child.expression;
      if (child.kind == Node::Kind::Set && child.text == "reasoning_effort" &&
          value.kind == Expr::Kind::GetAttr && value.args.size() == 1 &&
          value.args[0].kind == Expr::Kind::Name &&
          loop_fields.count(value.args[0].text + "." + value.text))
        offset = child.offset;
    };
    if (node.kind == Node::Kind::If) {
      jinja::VisitSyntax(node.body, inspect, [](const Expr &) {});
      jinja::VisitSyntax(node.otherwise, inspect, [](const Expr &) {});
    } else {
      inspect(node);
    }
    if (offset)
      return offset;
  }
  return std::nullopt;
}

// A history override can hide an invalid request value. Derive the native
// request domain from the literal validation on the no-override path, and
// leave the original history scan and effective effort in the renderer.
std::optional<EffortGuard> FindHistoryEffortGuard(const Template &source,
                                                  size_t rewrite) {
  constexpr std::string_view effort = "reasoning_effort";
  const auto name = [](const Expr &e, std::string_view text) {
    return e.kind == Expr::Kind::Name && e.text == text;
  };
  const auto test = [&](const Expr &e, std::string_view kind) {
    return e.kind == Expr::Kind::Test && e.text == kind && e.args.size() == 1 &&
           name(e.args[0], "enable_thinking");
  };
  // Resolve only immutable top-level constants. In particular, the
  // allowlist cannot be narrowed by the history scan or a macro.
  const auto constant = [&](const Expr &e, size_t before) -> const Expr * {
    if (e.kind != Expr::Kind::Name)
      return &e;
    const Node *assignment = nullptr;
    for (const auto &node : source.body)
      if (node.kind == Node::Kind::Set && node.text == e.text &&
          node.offset < before)
        assignment = &node;
    size_t writes = 0;
    VisitSyntax(
        source.body,
        [&](const Node &node) {
          VisitBindingTargets(node, [&](std::string_view target) {
            writes += target == e.text;
          });
        },
        [](const Expr &) {});
    return assignment && writes == 1 ? &assignment->expression : nullptr;
  };

  std::set<size_t> allowed_reads;
  const auto arm = [&](const Node &mode) -> std::optional<EffortGuard> {
    const auto meaningful = [](const Node &node) {
      return node.kind != Node::Kind::Text ||
             node.text.find_first_not_of(" \t\r\n") != std::string::npos;
    };
    const auto bind =
        std::find_if(mode.body.begin(), mode.body.end(), meaningful);
    if (bind == mode.body.end() || bind->kind != Node::Kind::Set)
      return std::nullopt;
    const auto guard =
        std::find_if(std::next(bind), mode.body.end(), meaningful);
    if (guard == mode.body.end() || guard->kind != Node::Kind::If)
      return std::nullopt;
    const auto &value = bind->expression;
    const auto &check = *guard;
    const auto &membership = check.expression;
    if (value.kind != Expr::Kind::Filter ||
        (value.text != "default" && value.text != "d") ||
        value.args.size() != 2 || !name(value.args[0], effort) ||
        !KeywordAt(value, 1).empty() || membership.kind != Expr::Kind::Binary ||
        membership.text != "not in" || membership.args.size() != 2 ||
        !name(membership.args[0], bind->text) || !Raises(check.body) ||
        !check.otherwise.empty())
      return std::nullopt;
    const auto *fallback = constant(value.args[1], mode.offset);
    const auto *domain = constant(membership.args[1], mode.offset);
    if (!fallback || fallback->kind != Expr::Kind::String || !domain ||
        (domain->kind != Expr::Kind::List &&
         domain->kind != Expr::Kind::Tuple) ||
        domain->args.size() > 128)
      return std::nullopt;

    EffortGuard result;
    result.offset = check.offset;
    result.history_default = fallback->text;
    for (const auto &entry : domain->args) {
      if (entry.kind != Expr::Kind::String)
        return std::nullopt;
      result.domain.insert(entry.text);
    }
    allowed_reads.insert(value.args[0].offset);
    VisitSyntax(
        check.body, [](const Node &) {},
        [&](const Expr &e) {
          if (name(e, effort))
            allowed_reads.insert(e.offset);
        });
    Node branch;
    branch.kind = Node::Kind::If;
    branch.expression = membership;
    Expr cold = value;
    cold.args[1] = *fallback;
    branch.expression.args[0] = std::move(cold);
    branch.expression.args[1] = *domain;
    branch.body = {EffortSelection(1)};
    branch.otherwise = {EffortSelection(0)};
    result.selector = {std::move(branch)};
    return result;
  };
  std::optional<EffortGuard> active, inactive;
  size_t last_guard = 0;
  for (const auto &node : source.body) {
    if (node.kind != Node::Kind::If || node.offset <= rewrite ||
        !node.otherwise.empty())
      continue;
    const auto &e = node.expression;
    const bool thinking = e.kind == Expr::Kind::Binary && e.text == "or" &&
                          e.args.size() == 2 && test(e.args[0], "undefined") &&
                          test(e.args[1], "true");
    if (!thinking && !test(e, "false"))
      continue;
    if (auto guard = arm(node)) {
      auto &selected = thinking ? active : inactive;
      if (selected || (thinking && inactive) || (!thinking && !active))
        return std::nullopt;
      selected = std::move(guard);
      last_guard = node.offset;
    }
  }
  if (!active || !inactive || active->domain != inactive->domain)
    return std::nullopt;

  // No computation before the guards may depend on the incoming effort.
  // History may replace the whole value, but must not transform the
  // request value into a different admission domain.
  bool independent = true;
  for (const auto &node : source.body) {
    if (node.offset > last_guard)
      break;
    const auto check_read = [&](const Expr &e) {
      if (name(e, effort) && !allowed_reads.count(e.offset))
        independent = false;
    };
    VisitSyntax(node.expression, check_read);
    if (node.predicate)
      VisitSyntax(*node.predicate, check_read);
    for (const auto &value : node.defaults)
      VisitSyntax(value, check_read);
    VisitSyntax(node.body, [](const Node &) {}, check_read);
    VisitSyntax(node.otherwise, [](const Node &) {}, check_read);
  }
  return independent ? std::move(active) : std::nullopt;
}

bool QualifyColdReasoning(const SourceTemplate &unit,
                          const GeneratedTemplate &input,
                          const TextFormatAnalysis &format,
                          const GeneratedTemplate &format_selector,
                          const GeneratedTemplate &adaptation,
                          const TextFormatBindings &bindings,
                          const TemplateAnalysisOptions &options,
                          TextReasoningFacts *out, Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  TextReasoningFacts result;
  for (const auto &alternative : format.alternatives)
    result.enabled |= !alternative.reasoning_open.empty();
  if (!result.enabled ||
      std::find(input.external_bindings.begin(), input.external_bindings.end(),
                "reasoning_effort") == input.external_bindings.end()) {
    *out = result;
    return true;
  }
  const auto &original = unit.ast();
  auto guards = FindEffortGuards(original.body);
  const auto rewrite =
      guards.empty() ? HistoryEffortRewrite(original.body) : std::nullopt;
  if (rewrite)
    if (auto history = FindHistoryEffortGuard(original, *rewrite))
      guards.push_back(std::move(*history));
  if (guards.empty() && !rewrite)
    if (const auto numeric = NumericEffortGuard(unit))
      guards.push_back(*numeric);
  if (guards.empty())
    if (const auto mode = FindEffortModeSwitch(original))
      guards.push_back(*mode);
  if (guards.empty())
    if (const auto setting = FindEffortPromptSetting(original))
      guards.push_back(*setting);
  if (guards.size() != 1) {
    const auto offset = rewrite.value_or(0);
    const auto message =
        rewrite
            ? "cold reasoning effort is rewritten from history loop state; a "
              "single request admission domain cannot be proved"
            : "cold reasoning requires one source-qualified finite literal "
              "effort error guard before history iteration";
    Fail(source, source_name, offset, message, diagnostic);
    if (diagnostic) {
      diagnostic->unsupported = true;
      AddMissingFeature(source, offset, "analysis.reasoning-effort-domain",
                        message, *diagnostic);
    }
    return false;
  }
  const auto &guard = guards.front();
  std::string fallback;
  if (guard.history_default)
    fallback = *guard.history_default;
  else if (guard.numeric_profile)
    fallback = guard.numeric_default;
  else if (guard.nullable) {
    const auto default_effort = NullableEffortDefault(original);
    if (!default_effort)
      return Fail(source, source_name, guard.offset,
                  "nullable reasoning requires a finite effort default",
                  diagnostic);
    fallback = *default_effort;
  } else if (!guard.mode_switch &&
             !hrx::jinja::internal::ReadTemplateStringDefault(
                 unit, "reasoning_effort", &fallback, diagnostic))
    return false;
  const auto &vocabulary = EffortVocabulary();
  for (const auto &value : guard.domain) {
    const auto found = std::find(vocabulary.begin(), vocabulary.end(), value);
    // Template-specific modes remain in the renderer's literal allowlist.
    // Discovery advertises only effort levels the native protocol can name.
    if ((guard.nullable && value == "off") ||
        (guard.history_default && found == vocabulary.end()))
      continue;
    if (found == vocabulary.end())
      return Fail(source, source_name, guard.offset,
                  "source reasoning effort is outside native discovery "
                  "vocabulary: " +
                      value,
                  diagnostic);
    result.effort_mask |= int64_t{1} << (found - vocabulary.begin());
  }
  const auto default_value =
      std::find(vocabulary.begin(), vocabulary.end(), fallback);
  if ((!guard.mode_switch &&
       (!guard.domain.count(fallback) || default_value == vocabulary.end())) ||
      (result.effort_mask & ~int64_t{1}) == 0)
    return Fail(source, source_name, guard.offset,
                "source reasoning effort default/domain cannot be advertised "
                "by native discovery",
                diagnostic);
  if (!guard.mode_switch)
    result.default_effort = default_value - vocabulary.begin();
  Template selector_ast;
  selector_ast.body = guard.selector;
  GeneratedTemplate effort;
  if (!CompileTemplateSelector(source, source_name, selector_ast, &effort,
                               diagnostic, TemplateSelectorKind::Effort))
    return false;
  GeneratedTemplate combined;
  if (!CombineGeneratedTemplates({input, format_selector, adaptation, effort},
                                 input.entrypoint, &combined, diagnostic))
    return false;
  std::vector<std::unique_ptr<PreparedTemplate>> prepared;
  std::string error;
  if (!PreparedTemplate::PrepareBatch(
          combined,
          {input.entrypoint, format_selector.entrypoint, adaptation.entrypoint,
           effort.entrypoint},
          options.helper_root, options.bytecode, &prepared, &error, nullptr,
          options.resources_unavailable, options.internal_error,
          options.assets))
    return Fail(source, source_name, guard.offset,
                "cannot prepare compiled template analysis and effort guard: " +
                    error,
                diagnostic);
  auto &renderer = prepared[0];
  auto &selector = prepared[1];
  auto &adaptation_selector = prepared[2];
  auto &effort_selector = prepared[3];
  bool found = false;
  const auto ColdFailure = [&](std::string_view text, std::string_view name,
                               size_t offset, const std::string &message,
                               Diagnostic *out_diagnostic) {
    Fail(text, name, offset, message, out_diagnostic);
    return InputVisit::Fail;
  };
  if (!VisitTemplateInputs(
          original, input, format, bindings,
          [&](const TemplateInput &candidate) {
            std::vector<ProbeMessage> normalized;
            if (!Normalize(candidate.environment, candidate.history, format,
                           *adaptation_selector, &normalized, &error))
              return InputVisit::Continue;
            Object context = candidate.environment;
            context["messages"] = Messages(normalized);
            std::string prompt;
            if (!renderer->Render(Json(context), &prompt, &error))
              return InputVisit::Continue;
            int64_t format_id = -1, startup = -1;
            if (!selector->SelectFormat(Json(context), &format_id, &startup,
                                        &error))
              return InputVisit::Continue;
            if (format_id < 0 ||
                static_cast<size_t>(format_id) >= format.alternatives.size() ||
                startup < 0 || startup > 2)
              return ColdFailure(
                  source, source_name, 0,
                  "compiled selector returned an invalid format/startup",
                  diagnostic);
            if (format.alternatives[format_id].reasoning_open.empty())
              return InputVisit::Continue;
            context.erase("reasoning_effort");
            if (guard.nullable)
              context.erase("enable_thinking");
            int64_t admission = -1, zero = -1;
            if (!effort_selector->SelectFormat(Json(context), &admission, &zero,
                                               &error))
              return ColdFailure(source, source_name, guard.offset,
                                 "cannot execute source effort guard: " + error,
                                 diagnostic);
            if (admission == 2 && zero == 0)
              return InputVisit::Continue; // Inactive guards establish no
                                           // domain.
            if (admission != 0 || zero != 0)
              return ColdFailure(
                  source, source_name, guard.offset,
                  "source effort default is rejected in active context",
                  diagnostic);
            if (guard.mode_switch) {
              std::string implicit;
              if (!renderer->Render(Json(context), &implicit, &error))
                return ColdFailure(source, source_name, guard.offset, error,
                                   diagnostic);
              for (const auto *value : {"high", "medium", "low", "minimal",
                                        "none", "xhigh", "max"}) {
                context["reasoning_effort"] = Quote(value);
                std::string explicit_mode;
                if (renderer->Render(Json(context), &explicit_mode, &error) &&
                    explicit_mode == implicit) {
                  fallback = value;
                  break;
                }
              }
              if (fallback.empty())
                return ColdFailure(
                    source, source_name, guard.offset,
                    "no native effort preserves the source default",
                    diagnostic);
              result.default_effort =
                  std::find(vocabulary.begin(), vocabulary.end(), fallback) -
                  vocabulary.begin();
            } else if (guard.nullable) {
              std::string implicit;
              context.erase("reasoning_effort");
              if (!renderer->Render(Json(context), &implicit, &error))
                return ColdFailure(source, source_name, guard.offset, error,
                                   diagnostic);
              context["reasoning_effort"] = Quote(fallback);
              std::string explicit_default;
              if (!renderer->Render(Json(context), &explicit_default, &error) ||
                  implicit != explicit_default)
                return ColdFailure(
                    source, source_name, guard.offset,
                    "compiled source does not preserve its nullable effort default",
                    diagnostic);
            }
            std::vector<std::pair<std::string, bool>> values{{kMissing, true}};
            for (const auto &value : vocabulary)
              values.emplace_back(Quote(value), guard.domain.count(value));
            if (guard.nullable && guard.domain.count("off"))
              values.emplace_back(Quote("off"), true);
            if (!guard.mode_switch) {
              values.emplace_back("null",
                                  guard.numeric_profile || guard.nullable);
              values.emplace_back("false", guard.numeric_profile);
            }
            if (guard.numeric_profile) {
              values.emplace_back("0.7", true);
              values.emplace_back("true", false);
              values.emplace_back("1.0", false);
            }
            if (!guard.mode_switch)
              values.emplace_back(Quote("PROBE_UNKNOWN_EFFORT"), false);
            for (const auto &[value, expected] : values) {
              context["reasoning_effort"] = value;
              const auto json = Json(context);
              std::string rendered;
              const bool accepted = renderer->Render(json, &rendered, &error);
              if (!effort_selector->SelectFormat(json, &admission, &zero,
                                                 &error) ||
                  zero != 0 || admission != (expected ? 0 : 1) ||
                  accepted != expected)
                return ColdFailure(
                    source, source_name, guard.offset,
                    "compiled source reasoning effort admission disagrees "
                    "with its finite discovery domain for " +
                        value + ": " + error,
                    diagnostic);
            }
            found = true;
            return InputVisit::Stop;
          }))
    return false;
  if (found) {
    *out = result;
    return true;
  }
  return Fail(source, source_name, guard.offset,
              "no source-valid reasoning context activates the effort guard",
              diagnostic);
}

} // namespace hrx::text::serve::internal
