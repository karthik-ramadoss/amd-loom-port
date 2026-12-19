// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {
using jinja::ContainsName;
using jinja::MakeBinary;
using jinja::MakeBoolean;
using jinja::MakeInteger;
using jinja::MakeUnary;

bool Analysis::RawArguments(const Expr &expression) const {
  const auto path = Access(expression);
  return path && *path == worker_call_ + ".function.arguments";
}

bool Analysis::ArgumentTypeGuard(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Test && !expression.args.empty() &&
      RawArguments(expression.args[0]))
    return true;
  for (const auto &child : expression.args)
    if (ArgumentTypeGuard(child))
      return true;
  return false;
}

bool Analysis::DecodedArgumentMember(const Expr &expression) const {
  if ((expression.kind == Expr::Kind::GetAttr ||
       expression.kind == Expr::Kind::GetItem) &&
      !expression.args.empty() && RawArguments(expression.args[0]))
    return true;
  for (const auto &child : expression.args)
    if (DecodedArgumentMember(child))
      return true;
  return false;
}

bool Analysis::NegativeMappingGuard(const Expr &expression,
                                    bool negative) const {
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1)
    return NegativeMappingGuard(expression.args[0], !negative);
  if (expression.kind == Expr::Kind::Test && expression.text == "mapping" &&
      !expression.args.empty() && RawArguments(expression.args[0]))
    return negative;
  // Only a conjunct actually constrains the rejected path. An OR arm alone
  // cannot establish a source mapping invariant.
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      expression.text == (negative ? "or" : "and"))
    return NegativeMappingGuard(expression.args[0], negative) ||
           NegativeMappingGuard(expression.args[1], negative);
  return false;
}

bool Analysis::ContainsConjunct(const Expr &expression,
                                const Expr &required) const {
  if (required.kind == Expr::Kind::Boolean &&
      (required.text == "true" || required.text == "True"))
    return true;
  if (SameExpressionIgnoringLocations(expression, required))
    return true;
  if (IsBinary(expression, "and"))
    return ContainsConjunct(expression.args[0], required) ||
           ContainsConjunct(expression.args[1], required);
  return false;
}

bool Analysis::ImpliesConjunction(const Expr &expression,
                                  const Expr &required) const {
  if (IsBinary(required, "and"))
    return ImpliesConjunction(expression, required.args[0]) &&
           ImpliesConjunction(expression, required.args[1]);
  return ContainsConjunct(expression, required);
}

Expr Analysis::SimplifyBoolean(Expr expression) const {
  for (auto &child : expression.args)
    child = SimplifyBoolean(std::move(child));
  auto boolean = [](const Expr &value) -> std::optional<bool> {
    if (value.kind != Expr::Kind::Boolean)
      return std::nullopt;
    return value.text == "true" || value.text == "True";
  };
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1) {
    if (auto value = boolean(expression.args[0]))
      return MakeBoolean(!*value);
  }
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "and" || expression.text == "or")) {
    const bool conjunction = expression.text == "and";
    if (SameExpressionIgnoringLocations(expression.args[0], expression.args[1]))
      return std::move(expression.args[0]);
    for (size_t i = 0; i < 2; ++i)
      if (expression.args[i].kind == Expr::Kind::Unary &&
          expression.args[i].text == "not" &&
          expression.args[i].args.size() == 1 &&
          SameExpressionIgnoringLocations(expression.args[i].args[0],
                                          expression.args[1 - i]))
        return MakeBoolean(!conjunction);
    for (size_t i = 0; i < 2; ++i)
      if (auto value = boolean(expression.args[i])) {
        if (*value != conjunction)
          return MakeBoolean(*value);
        return std::move(expression.args[1 - i]);
      }
  }
  return expression;
}

Expr Analysis::RepresentationWorld(const Expr &expression, bool mapping) const {
  if (expression.kind == Expr::Kind::Test && !expression.args.empty()) {
    const Expr *subject = &expression.args[0];
    // The exact absent/falsy-to-empty-object idiom preserves a mapping in
    // both branches. Its STRING world remains value-dependent, so retain
    // that original expression rather than assuming a nonempty wire value.
    if (mapping)
      if (const auto *fallback = EmptyArgumentFallback(*subject))
        subject = fallback;
    if (RawArguments(*subject)) {
      const auto mask = TestMask(expression.text);
      if (mask != 127)
        return MakeBoolean((mask & (mapping ? 32 : 4)) != 0);
    }
  }
  if (mapping && expression.kind == Expr::Kind::Binary &&
      expression.args.size() == 2 &&
      (expression.text == "==" || expression.text == "!="))
    for (size_t i = 0; i < 2; ++i)
      if (RawArguments(expression.args[i]) &&
          expression.args[1 - i].kind == Expr::Kind::String)
        return MakeBoolean(expression.text == "!=");
  Expr result = expression;
  for (auto &child : result.args)
    child = RepresentationWorld(child, mapping);
  return SimplifyBoolean(std::move(result));
}

void Analysis::RecordMappingDemand(Expr predicate, Expr raw_mapping) {
  if (DecodedArgumentMember(predicate) || DecodedArgumentMember(raw_mapping)) {
    for (const auto &mandatory : projection_rules_[0])
      if (ImpliesConjunction(predicate, mandatory) &&
          ImpliesConjunction(raw_mapping, mandatory))
        return;
    Fail(predicate.offset,
         "argument projection guard depends on a decoded argument member");
    return;
  }
  projection_raw_mapping_rules_.push_back(std::move(raw_mapping));
  auto &rules = projection_rules_[0];
  if (!ContainsGuard(rules, predicate))
    rules.push_back(std::move(predicate));
}

void Analysis::ObserveProjection(size_t feature, Path &path) {
  if (feature == 0)
    path.adaptation.arguments_need_mapping = true;
  if (feature == 1)
    path.adaptation.arguments_observe_string = true;
  if (feature == 2)
    path.adaptation.content_observes_representation = true;
  if (!projection_mode_)
    return;
  Expr predicate = Conjunction(path.guards);
  if (feature < 2)
    predicate = RepresentationWorld(predicate, feature == 0);
  predicate = SimplifyBoolean(std::move(predicate));
  if (feature == 0) {
    RecordMappingDemand(std::move(predicate),
                        RepresentationWorld(Conjunction(path.guards), false));
    return;
  }
  auto &rules = projection_rules_[feature];
  if (!ContainsGuard(rules, predicate))
    rules.push_back(std::move(predicate));
}

Expr Analysis::ProjectionPredicate(size_t feature) const {
  Expr result = MakeBoolean(false);
  for (const auto &rule : projection_rules_[feature])
    result = MakeBinary("or", std::move(result), rule);
  return SimplifyBoolean(std::move(result));
}

// This is a bounded optimization test, not source admission or general
// effect inference. Unknown calls/macros and mutable namespace dependencies
// keep the existing projection tree, including through aliases/defaults.
bool Analysis::CompactExpression(const Expr &e) const {
  switch (e.kind) {
  case Expr::Kind::Call:
    // JSON get is deterministic and has no source callbacks. The path proof
    // below separately guarantees flattening cannot expose its type error.
    if (e.args.empty() ||
        !((e.args[0].kind == Expr::Kind::GetAttr && e.args[0].text == "get") ||
          (e.args[0].kind == Expr::Kind::Name &&
           e.args[0].text == "namespace" && !macros_.count("namespace"))))
      return false;
    break;
  case Expr::Kind::Filter:
    if (e.text != "default" && e.text != "d" && e.text != "trim" &&
        e.text != "length" && e.text != "list")
      return false;
    break;
  case Expr::Kind::Test:
    if (e.text != "defined" && e.text != "undefined" && e.text != "string" &&
        e.text != "iterable" && e.text != "sequence" && e.text != "mapping" &&
        e.text != "none" && e.text != "number" && e.text != "integer" &&
        e.text != "boolean" && e.text != "true" && e.text != "false")
      return false;
    break;
  default:
    break;
  }
  return std::all_of(e.args.begin(), e.args.end(), [&](const Expr &child) {
    return CompactExpression(child);
  });
}

bool Analysis::CompactDecisionExpression(
    const Expr &expression, std::set<std::string> *active,
    std::set<std::string> *complete) const {
  if (!CompactExpression(expression))
    return false;
  bool valid = true;
  jinja::VisitSyntax(expression, [&](const Expr &item) {
    if (!valid || item.kind != Expr::Kind::Name)
      return;
    const auto snapshot = selector_binding_expressions_.find(item.text);
    if (snapshot == selector_binding_expressions_.end())
      return;
    if (complete->count(item.text))
      return;
    if (!active->insert(item.text).second) {
      valid = false;
      return;
    }
    valid = CompactDecisionExpression(snapshot->second, active, complete);
    active->erase(item.text);
    if (valid)
      complete->insert(item.text);
  });
  return valid;
}

bool Analysis::CompactDecisionExpression(
    const Expr &expression, std::set<std::string> *complete) const {
  std::set<std::string> active;
  return CompactDecisionExpression(expression, &active, complete);
}

bool Analysis::CompactDecisionsEligible(
    const std::vector<Expr> &predicates,
    const std::vector<Node> &retained_nodes) const {
  // The old tree can simplify its second decision to a new path-specific
  // root, which then becomes a fact for the third decision. A flat program
  // must not invent a global fact for that conditional root.
  if (std::all_of(predicates.begin(), predicates.end(), [](const Expr &e) {
        return e.kind != Expr::Kind::Boolean;
      })) {
    bool rewrites_second = false;
    jinja::VisitSyntax(predicates[1], [&](const Expr &e) {
      rewrites_second |= SameExpressionIgnoringLocations(e, predicates[0]);
    });
    if (rewrites_second)
      return false;
  }
  // JSON get is the one admitted predicate operation which can raise on its
  // receiver. When calls are present, prove the old tree evaluates every
  // dynamic root unchanged under all preceding paths; otherwise flattening
  // could expose a guarded error. Existing call-free roots retain their
  // established compact-table proof below.
  bool has_call = false;
  for (const auto &predicate : predicates)
    jinja::VisitSyntax(predicate, [&](const Expr &item) {
      has_call |= item.kind == Expr::Kind::Call;
    });
  if (has_call) {
    std::vector<std::vector<Expr>> paths(1);
    for (const auto &predicate : predicates) {
      std::vector<std::vector<Expr>> next;
      for (const auto &path : paths) {
        if (!SameExpressionIgnoringLocations(GuardedBoolean(predicate, path),
                                             predicate))
          return false;
        if (predicate.kind == Expr::Kind::Boolean) {
          next.push_back(path);
        } else {
          auto yes = path, no = path;
          yes.push_back(predicate);
          no.push_back(MakeUnary("not", predicate));
          next.push_back(std::move(yes));
          next.push_back(std::move(no));
        }
      }
      paths = std::move(next);
    }
  }
  std::set<std::string> needed;
  std::set<std::string> complete_snapshots;
  const auto compact_expression = [&](const Expr &expression) {
    return CompactDecisionExpression(expression, &complete_snapshots);
  };
  for (const auto &predicate : predicates) {
    if (!compact_expression(predicate))
      return false;
    References(predicate, &needed);
  }
  // Full dependency closure includes values already materialized by the
  // shared prelude. Stability below concerns only values evaluated by the
  // ordered decisions, plus alternate spellings of the same namespace field.
  std::set<std::string> decision_needed = needed;
  std::set<std::string> pending_aliases = decision_needed;
  while (!pending_aliases.empty()) {
    const auto name = *pending_aliases.begin();
    pending_aliases.erase(pending_aliases.begin());
    const auto aliases = namespace_field_aliases_.find(name);
    if (aliases == namespace_field_aliases_.end())
      continue;
    for (const auto &alias : aliases->second)
      if (decision_needed.insert(alias).second)
        pending_aliases.insert(alias);
  }
  // definitions_ also contains a synthetic root edge for each namespace
  // field so slicing retains its constructor. Distinguish that ownership
  // edge from a real whole-object observation: the latter can see every
  // field write and is not eligible for field-sensitive stability.
  std::set<std::string> whole_namespaces;
  std::set<std::string> pending = needed, visited;
  for (const auto &name : needed)
    if (namespace_roots_.count(name))
      whole_namespaces.insert(name);
  while (!pending.empty()) {
    const auto name = *pending.begin();
    pending.erase(pending.begin());
    if (!visited.insert(name).second)
      continue;
    const auto follow = [&](const std::set<std::string> &references) {
      for (const auto &reference : references) {
        const auto dot = reference.find('.');
        const auto root = reference.substr(0, dot);
        if (dot == std::string::npos && namespace_roots_.count(root) &&
            reference == root)
          whole_namespaces.insert(root);
        pending.insert(reference);
      }
    };
    if (const auto definition = source_definitions_.find(name);
        definition != source_definitions_.end())
      follow(definition->second);
    if (const auto snapshot = selector_binding_expressions_.find(name);
        snapshot != selector_binding_expressions_.end()) {
      std::set<std::string> references;
      References(snapshot->second, &references);
      follow(references);
    }
  }
  if (!whole_namespaces.empty())
    return false;
  needed = NeededClosure(std::move(needed));
  for (const auto &name : needed) {
    if (const auto snapshot = selector_binding_expressions_.find(name);
        snapshot != selector_binding_expressions_.end() &&
        !compact_expression(snapshot->second))
      return false;
  }
  // An unsupported source guard is harmless for a final namespace boolean
  // when every successful prelude path still leaves that field boolean. Keep
  // this deliberately narrower than general value/effect inference.
  const auto definitely_boolean_field = [&](const std::string &field) {
    const auto dot = field.find('.');
    if (dot == std::string::npos)
      return false;
    const auto root = field.substr(0, dot);
    if (!namespace_roots_.count(root) || NamespaceEscapes(ast_.body, root))
      return false;
    const auto member = field.substr(dot + 1);
    size_t root_assignments = 0;
    bool initialized = false, valid = true;
    const auto scan = [&](auto &&self, const std::vector<Node> &nodes,
                          bool top_level) -> void {
      for (const auto &node : nodes) {
        if (node.kind == Node::Kind::Set && node.text == root) {
          ++root_assignments;
          const bool constructor =
              top_level && node.expression.kind == Expr::Kind::Call &&
              !node.expression.args.empty() &&
              node.expression.args[0].kind == Expr::Kind::Name &&
              node.expression.args[0].text == "namespace" &&
              !macros_.count("namespace");
          if (!constructor) {
            valid = false;
          } else {
            for (size_t i = 1; i < node.expression.args.size(); ++i)
              if (i < node.expression.keywords.size() &&
                  node.expression.keywords[i] == member) {
                initialized =
                    node.expression.args[i].kind == Expr::Kind::Boolean;
                break;
              }
          }
        } else if (node.kind == Node::Kind::Set && node.text == field &&
                   node.expression.kind != Expr::Kind::Boolean) {
          valid = false;
        }
        self(self, node.body, false);
        self(self, node.otherwise, false);
      }
    };
    scan(scan, ast_.body, true);
    bool retained_constructor = false;
    for (const auto &node : retained_nodes)
      retained_constructor |= node.kind == Node::Kind::Set &&
                              node.text == root &&
                              node.expression.kind == Expr::Kind::Call;
    return valid && initialized && retained_constructor &&
           root_assignments == 1;
  };
  const auto stable_definitions = [&](auto &&self,
                                      const std::vector<Node> &nodes,
                                      bool stable_control) -> bool {
    for (const auto &node : nodes) {
      // A captured rendered value can conceal invocation/default effects.
      if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
          Relevant(node.text, decision_needed) &&
          (node.kind == Node::Kind::Capture ||
           !compact_expression(node.expression) ||
           (!stable_control && !(node.expression.kind == Expr::Kind::Boolean &&
                                 definitely_boolean_field(node.text)))))
        return false;
      if (node.kind == Node::Kind::Macro)
        continue;
      const bool nested_stable =
          stable_control && compact_expression(node.expression) &&
          (!node.predicate || compact_expression(*node.predicate));
      if (!self(self, node.body, nested_stable) ||
          !self(self, node.otherwise, nested_stable))
        return false;
    }
    return true;
  };
  return stable_definitions(stable_definitions, retained_nodes, true);
}

Expr Analysis::GuardedBoolean(const Expr &expression,
                              const std::vector<Expr> &guards) const {
  for (const auto &guard : guards) {
    if (SameExpressionIgnoringLocations(expression, guard))
      return MakeBoolean(true);
    if (guard.kind == Expr::Kind::Unary && guard.text == "not" &&
        guard.args.size() == 1 &&
        SameExpressionIgnoringLocations(expression, guard.args[0]))
      return MakeBoolean(false);
  }
  Expr result = expression;
  for (auto &child : result.args)
    child = GuardedBoolean(child, guards);
  return SimplifyBoolean(std::move(result));
}

Node Analysis::ProjectionTree(size_t feature,
                              const std::vector<Expr> &predicates,
                              TextAdaptation facts, std::vector<Expr> path) {
  if (feature == predicates.size()) {
    // Explicit STRING handling wins over the mapping-only representation.
    if (facts.arguments_observe_string)
      facts.arguments_need_mapping = false;
    const int64_t mask =
        (facts.arguments_need_mapping ? kTextAdaptationMappingArguments : 0) |
        (facts.arguments_observe_string ? kTextAdaptationArgumentStrings : 0) |
        (facts.content_observes_representation ? kTextAdaptationOriginalContent
                                               : 0);
    return Selection(static_cast<size_t>(mask), TextStartupMode::Content);
  }
  const Expr predicate = GuardedBoolean(predicates[feature], path);
  auto set = [&](TextAdaptation *value, bool enabled) {
    if (feature == 0)
      value->arguments_need_mapping = enabled;
    if (feature == 1)
      value->arguments_observe_string = enabled;
    if (feature == 2)
      value->content_observes_representation = enabled;
  };
  if (predicate.kind == Expr::Kind::Boolean) {
    set(&facts, predicate.text == "true" || predicate.text == "True");
    return ProjectionTree(feature + 1, predicates, facts, std::move(path));
  }
  Node branch;
  branch.kind = Node::Kind::If;
  branch.expression = predicate;
  TextAdaptation yes = facts, no = facts;
  set(&yes, true);
  set(&no, false);
  auto otherwise = path;
  path.push_back(predicate);
  otherwise.push_back(MakeUnary("not", predicate));
  branch.body.push_back(
      ProjectionTree(feature + 1, predicates, yes, std::move(path)));
  branch.otherwise.push_back(
      ProjectionTree(feature + 1, predicates, no, std::move(otherwise)));
  return branch;
}

void Analysis::BuildAdaptationSelector(std::set<std::string> adaptation_roots,
                                       TextFormatAnalysis *result) {
  // Projection runs on canonical wire arguments, before source rendering.
  // Only its own dependencies/effects may execute here; the format selector
  // above still owns complete buffered source validation after adaptation.
  auto format_needed = std::move(selector_needed_);
  auto format_effects = std::move(selector_effect_outputs_);
  selector_effect_outputs_.clear();
  selector_needed_ = SelectorDependencies(std::move(adaptation_roots), true);
  if (selector_needed_.count(target_missing_)) {
    Node missing;
    missing.kind = Node::Kind::Set;
    missing.text = target_missing_;
    missing.expression = MakeInteger(1);
    result->adaptation_selector_template.body.push_back(std::move(missing));
  }
  EmitCountDefinitions(0, false, true,
                       &result->adaptation_selector_template.body);
  SlicePrelude(ast_.body, &result->adaptation_selector_template.body, true);
  selector_needed_ = std::move(format_needed);
  selector_effect_outputs_ = std::move(format_effects);
  std::vector<Expr> projection_predicates;
  for (size_t feature = 0; feature < 3; ++feature)
    projection_predicates.push_back(ProjectionPredicate(feature));
  Expr raw_mapping = MakeBoolean(false);
  for (const auto &rule : projection_raw_mapping_rules_)
    raw_mapping = MakeBinary("or", std::move(raw_mapping), rule);
  raw_mapping = SimplifyBoolean(std::move(raw_mapping));
  projection_predicates[0] =
      SimplifyBoolean(MakeBinary("or", projection_predicates[0], raw_mapping));
  Expr rejected_string = MakeBoolean(false);
  for (const auto &rule : projection_rejection_rules_)
    rejected_string = MakeBinary("or", std::move(rejected_string), rule);
  rejected_string = SimplifyBoolean(std::move(rejected_string));
  projection_predicates[1] = SimplifyBoolean(MakeBinary(
      "and", projection_predicates[1],
      MakeUnary("not", MakeBinary("or", raw_mapping, rejected_string))));
  auto compact_predicates = projection_predicates;
  for (auto &predicate : compact_predicates)
    predicate = FactorBooleanPathsImpl(SimplifyBoolean(std::move(predicate)));
  // Factoring is a compact-program optimization only. Prove both the
  // original expression and its ordered-prefix form so factoring cannot
  // hide an effect which would have kept the conservative tree.
  if (CompactDecisionsEligible(projection_predicates,
                               result->adaptation_selector_template.body) &&
      CompactDecisionsEligible(compact_predicates,
                               result->adaptation_selector_template.body)) {
    TextDecisionProgram compact;
    compact.prelude = result->adaptation_selector_template;
    std::copy(compact_predicates.begin(), compact_predicates.end(),
              compact.predicates.begin());
    // Explicit STRING observation suppresses mapping-only adaptation.
    compact.selections = {0, 1, 2, 2, 4, 5, 6, 6};
    result->compact_adaptation = std::move(compact);
  }
  result->adaptation_selector_template.body.push_back(
      ProjectionTree(0, projection_predicates, {}, {}));
}

} // namespace hrx::text::analysis::internal
