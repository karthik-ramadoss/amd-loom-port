// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include "lib/jinja/source_template.h"

#include <algorithm>
#include <charconv>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::ContainsName;
using jinja::LocateDiagnostic;
using jinja::MakeBinary;
using jinja::MakeBoolean;
using jinja::MakeInteger;
using jinja::MakeUnary;

Expr Analysis::DefaultGuard(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name) {
    if (const auto known = default_conditions_.find(expression.text);
        known != default_conditions_.end() && known->second)
      return MakeBoolean(*known->second);
  }
  Expr result = expression;
  for (auto &argument : result.args)
    argument = DefaultGuard(argument);
  return result;
}

unsigned Analysis::Domain(Origin origin, const Path &path) const {
  if (const auto found = path.domains.find(origin); found != path.domains.end())
    return found->second;
  switch (origin) {
  // Native completed-assistant construction always includes content as
  // STRING or NULL (tool-only); reasoning is omitted or a nonempty STRING.
  // This is the generated record domain, not original request history.
  case Origin::Content:
    return 2 | 4;
  case Origin::Reasoning:
    return 1 | 4;
  case Origin::FunctionName:
  case Origin::ArgumentKey:
    return 4;
  case Origin::Calls:
    return 1 | 64;
  case Origin::Call:
  case Origin::Function:
    return 32;
  case Origin::Arguments:
    return 4 | 32;
  case Origin::ArgumentValue:
    return 2 | 4 | 8 | 16 | 32 | 64;
  case Origin::RepeatFirst:
  case Origin::RepeatLast:
    return 8;
  case Origin::RepeatIndex:
    return 16;
  default:
    return 127;
  }
}

unsigned Analysis::TestMask(std::string_view test) const {
  if (test == "undefined")
    return 1;
  if (test == "defined")
    return 126;
  if (test == "none")
    return 2;
  if (test == "string")
    return 4;
  if (test == "boolean" || test == "true" || test == "false")
    return 8;
  if (test == "number" || test == "integer" || test == "float")
    return 16;
  if (test == "mapping")
    return 32;
  if (test == "sequence")
    return 4 | 64;
  if (test == "iterable")
    return 4 | 32 | 64;
  return 127;
}

void Analysis::Narrow(const Expr &condition, bool truth, Path *path) {
  if (condition.kind == Expr::Kind::Unary && condition.text == "not" &&
      condition.args.size() == 1) {
    Narrow(condition.args[0], !truth, path);
    return;
  }
  if (condition.kind == Expr::Kind::Name) {
    for (const auto &[origin, name] : semantic_names_)
      if (name == condition.text) {
        path->future_truth[origin] = truth;
        if (origin == Origin::Calls) {
          path->domains[origin] = truth ? 64 : 1;
          if (!truth)
            path->domains[Origin::Content] = 4;
        }
      }
    return;
  }
  if (condition.kind == Expr::Kind::Binary && condition.args.size() == 2 &&
      ((condition.text == "and" && truth) ||
       (condition.text == "or" && !truth))) {
    Narrow(condition.args[0], truth, path);
    Narrow(condition.args[1], truth, path);
    return;
  }
  if (condition.kind != Expr::Kind::Test || condition.args.empty() ||
      condition.args[0].kind != Expr::Kind::Name)
    return;
  for (const auto &[origin, name] : semantic_names_)
    if (name == condition.args[0].text) {
      const unsigned mask = TestMask(condition.text);
      if (!truth && (condition.text == "true" || condition.text == "false"))
        return;
      path->domains[origin] =
          Domain(origin, *path) & (truth ? mask : 127 ^ mask);
    }
}

// Only these three identities belong to the same completed record across
// nested calls/argument loops. In particular, ArgumentValue is rebound for
// each member and must never acquire facts from an earlier iteration.
std::optional<Origin> Analysis::RecordField(const Expr &expression) const {
  if (expression.kind != Expr::Kind::Name)
    return std::nullopt;
  for (const auto origin :
       {Origin::Content, Origin::Reasoning, Origin::Calls}) {
    const auto found = semantic_names_.find(origin);
    if (found != semantic_names_.end() && found->second == expression.text)
      return origin;
  }
  return std::nullopt;
}

std::optional<bool> Analysis::RecordTruth(const Expr &expression,
                                          const Path &path) const {
  if (expression.kind == Expr::Kind::Boolean)
    return expression.text == "true" || expression.text == "True";
  if (const auto origin = RecordField(expression)) {
    if (const auto found = path.future_truth.find(*origin);
        found != path.future_truth.end())
      return found->second;
    if (!(Domain(*origin, path) & ~3u))
      return false; // Only undefined/NULL; strings may also be empty.
  }
  if (expression.kind == Expr::Kind::Test && expression.args.size() == 1) {
    if (const auto origin = RecordField(expression.args[0])) {
      unsigned domain = Domain(*origin, path);
      if (const auto found = path.future_truth.find(*origin);
          found != path.future_truth.end() && found->second)
        domain &= ~3u; // A truthy record field cannot be undefined/NULL.
      const auto selected = domain & TestMask(expression.text);
      if (domain && !selected)
        return false;
      if (domain && selected == domain && TestMask(expression.text) != 127 &&
          expression.text != "true" && expression.text != "false")
        return true;
    }
  }
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "==" || expression.text == "!=")) {
    for (size_t subject : {size_t{0}, size_t{1}}) {
      const auto &empty = expression.args[1 - subject];
      const auto origin = RecordField(expression.args[subject]);
      if (origin && empty.kind == Expr::Kind::String && empty.text.empty() &&
          Domain(*origin, path) == 4)
        if (const auto truth = RecordTruth(expression.args[subject], path))
          return expression.text == "!=" ? *truth : !*truth;
    }
  }
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1) {
    if (const auto truth = RecordTruth(expression.args[0], path))
      return !*truth;
  }
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "and" || expression.text == "or")) {
    const bool conjunction = expression.text == "and";
    const auto a = RecordTruth(expression.args[0], path);
    const auto b = RecordTruth(expression.args[1], path);
    if ((a && *a != conjunction) || (b && *b != conjunction))
      return !conjunction;
    if (a && b)
      return conjunction;
  }
  return std::nullopt;
}

std::optional<bool> Analysis::RecordCondition(const Expr &expression,
                                              const Path &path) {
  if (const auto truth = RecordTruth(expression, path))
    return truth;
  // Retain composite false-AND/true-OR facts which simple domain narrowing
  // cannot encode. Reject an arm only when a predicate becomes provably
  // contradictory; unknown subexpressions never establish a contradiction.
  for (const bool assumed : {true, false}) {
    Path narrowed = path;
    Narrow(expression, assumed, &narrowed);
    for (const auto &[predicate, expected] : path.future_conditions)
      if (const auto truth = RecordTruth(predicate, narrowed);
          truth && *truth != expected)
        return !assumed;
  }
  return std::nullopt;
}

// A successful positive length check of a generated nullable STRING can
// only see a nonempty STRING. Earlier predicates can make that arm
// unreachable. Preserve the original checked operation on NULL, where the
// source errors rather than returning zero.
std::optional<Expr> Analysis::UnreachablePositiveLength(const Expr &test,
                                                        const Path &path) {
  if (test.kind != Expr::Kind::Binary || test.text != ">" ||
      test.args.size() != 2 || !IntegerIs(test.args[1], 0))
    return std::nullopt;
  const auto &length = test.args[0];
  if (length.kind != Expr::Kind::Filter || length.args.size() != 1 ||
      (length.text != "length" && length.text != "count"))
    return std::nullopt;
  const auto origin = RecordField(length.args[0]);
  if (!origin || *origin != Origin::Content || (Domain(*origin, path) & ~6u))
    return std::nullopt;
  Path success;
  success.domains = path.domains;
  success.future_truth = path.future_truth;
  success.domains[*origin] = 4;
  success.future_truth[*origin] = true;
  for (const auto &[predicate, expected] : path.future_conditions)
    if (const auto truth = RecordTruth(predicate, success);
        truth && *truth != expected) {
      Expr null_test;
      null_test.kind = Expr::Kind::Test;
      null_test.text = "none";
      null_test.args = {length.args[0]};
      null_test.offset = test.offset;
      null_test.end = test.end;
      return null_test;
    }
  return std::nullopt;
}

std::optional<std::string> Analysis::Access(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name)
    return expression.text;
  if (expression.kind == Expr::Kind::GetAttr && expression.args.size() == 1) {
    if (auto parent = Access(expression.args[0]))
      return *parent + "." + expression.text;
  }
  if (expression.kind == Expr::Kind::GetItem && expression.args.size() == 2 &&
      expression.args[1].kind == Expr::Kind::String) {
    if (auto parent = Access(expression.args[0]))
      return *parent + "." + expression.args[1].text;
  }
  return std::nullopt;
}

void Analysis::References(const Expr &expression,
                          std::set<std::string> *out) const {
  if (expression.kind == Expr::Kind::Call && !expression.args.empty() &&
      expression.args[0].kind == Expr::Kind::GetAttr) {
    // A method is not another mutable namespace field.
    for (const auto &base : expression.args[0].args)
      References(base, out);
    for (size_t i = 1; i < expression.args.size(); ++i)
      References(expression.args[i], out);
    return;
  }
  if (auto access = Access(expression)) {
    out->insert(*access);
    return;
  }
  for (const auto &child : expression.args)
    References(child, out);
}

void Analysis::NodeReferences(const std::vector<Node> &nodes,
                              std::set<std::string> *out) const {
  for (const auto &node : nodes) {
    References(node.expression, out);
    if (node.predicate)
      References(*node.predicate, out);
    // A retained macro can capture a namespace solely to write it. Its
    // constructor/aliases must survive slicing even without a field read.
    if (node.kind == Node::Kind::Set &&
        node.text.find('.') != std::string::npos)
      out->insert(node.text);
    for (const auto &value : node.defaults)
      References(value, out);
    NodeReferences(node.body, out);
    NodeReferences(node.otherwise, out);
  }
}

void Analysis::OutputRoots(const std::vector<Node> &nodes,
                           std::set<std::string> *out, std::string_view message,
                           std::set<std::string> *literals) const {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue;
    if (node.kind == Node::Kind::Output) {
      References(node.expression, out);
      if (literals)
        References(node.expression, literals);
    }
    if (node.kind == Node::Kind::If && !message.empty())
      if (auto role = RoleGuard(node.expression, message)) {
        OutputRoots(*role ? node.body : node.otherwise, out, message, literals);
        continue;
      }
    if ((node.kind == Node::Kind::If || node.kind == Node::Kind::For) &&
        (HasOutput(node.body) || HasOutput(node.otherwise)))
      References(node.expression, out);
    if (node.predicate)
      References(*node.predicate, out);
    OutputRoots(node.body, out, message, literals);
    OutputRoots(node.otherwise, out, message, literals);
  }
}

void Analysis::GatherDependencies(const std::vector<Node> &nodes,
                                  std::set<std::string> controls) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro) {
      auto &refs = definitions_[node.text];
      NodeReferences(node.body, &refs);
      // Macro assignments own a lexical frame. A private namespace with the
      // same spelling as a module namespace is not a captured dependency.
      // Keep scalar locals: macro slicing uses their dependency names.
      std::set<std::string> locals(node.parameters.begin(),
                                   node.parameters.end());
      std::set<std::string> inputs, namespaces;
      CaptureInputs(node.body, &locals, &inputs);
      auto constructors = [&](auto &&self,
                              const std::vector<Node> &body) -> void {
        for (const auto &statement : body) {
          if (statement.kind == Node::Kind::Macro)
            continue;
          const auto &value = statement.expression;
          if (statement.kind == Node::Kind::Set &&
              statement.text.find('.') == std::string::npos &&
              value.kind == Expr::Kind::Call && !value.args.empty() &&
              value.args[0].kind == Expr::Kind::Name &&
              value.args[0].text == "namespace" && !macros_.count("namespace"))
            namespaces.insert(statement.text);
          self(self, statement.body);
          self(self, statement.otherwise);
        }
      };
      constructors(constructors, node.body);
      for (const auto &input : inputs)
        namespaces.erase(input.substr(0, input.find('.')));
      for (auto it = refs.begin(); it != refs.end();)
        if (namespaces.count(it->substr(0, it->find('.'))))
          it = refs.erase(it);
        else
          ++it;
      for (const auto &value : node.defaults)
        References(value, &refs);
      for (const auto &parameter : node.parameters) {
        RemoveBindingRoot(parameter, &refs);
      }
      auto &literal = literal_definitions_[node.text];
      std::set<std::string> control_dependencies;
      OutputRoots(node.body, &control_dependencies, {}, &literal);
      for (const auto &parameter : node.parameters) {
        RemoveBindingRoot(parameter, &literal);
      }
      continue;
    }
    if (node.kind == Node::Kind::Capture) {
      auto &refs = definitions_[node.text];
      NodeReferences(node.body, &refs);
      refs.insert(controls.begin(), controls.end());
      OutputRoots(node.body, &literal_definitions_[node.text]);
    }
    if (node.kind == Node::Kind::Set) {
      auto &refs = definitions_[node.text];
      References(node.expression, &refs);
      References(node.expression, &literal_definitions_[node.text]);
      refs.insert(controls.begin(), controls.end());
      if (MessageSequence(node.expression) ||
          tool_result_reorder_aliases_.count(node.offset))
        message_sequences_.insert(node.text);
      if (node.expression.kind == Expr::Kind::Call &&
          !node.expression.args.empty() &&
          node.expression.args[0].kind == Expr::Kind::Name &&
          node.expression.args[0].text == "namespace") {
        namespace_roots_.insert(node.text);
        for (size_t i = 1; i < node.expression.args.size(); ++i)
          if (i < node.expression.keywords.size() &&
              !node.expression.keywords[i].empty()) {
            auto &field =
                definitions_[node.text + "." + node.expression.keywords[i]];
            References(node.expression.args[i], &field);
            References(node.expression.args[i],
                       &literal_definitions_[node.text + "." +
                                             node.expression.keywords[i]]);
            field.insert(controls.begin(), controls.end());
          }
      }
    }
    auto nested_controls = controls;
    if (node.kind == Node::Kind::If || node.kind == Node::Kind::For)
      References(node.expression, &nested_controls);
    if (node.predicate)
      References(*node.predicate, &nested_controls);
    const bool message_loop =
        node.kind == Node::Kind::For && MessageSequence(node.expression);
    if (node.kind == Node::Kind::For) {
      const auto comma = node.text.find(',');
      for (const auto &name :
           {node.text.substr(0, comma), comma == std::string::npos
                                            ? std::string()
                                            : node.text.substr(comma + 1)})
        if (!name.empty()) {
          auto &refs = definitions_[name];
          References(node.expression, &refs);
          References(node.expression, &literal_definitions_[name]);
          refs.insert(controls.begin(), controls.end());
        }
      auto &loop = definitions_["loop"];
      References(node.expression, &loop);
    }
    if ((message_loop && !ValidationScan(node)) ||
        (node.kind == Node::Kind::If && MentionsGeneration(node.expression) &&
         (HasOutput(node.body) || HasOutput(node.otherwise)))) {
      OutputRoots(node.body, &analysis_roots_, message_loop ? node.text : "",
                  &literal_roots_);
      OutputRoots(node.otherwise, &analysis_roots_,
                  message_loop ? node.text : "", &literal_roots_);
      References(node.expression, &analysis_roots_);
    }
    GatherDependencies(node.body, nested_controls);
    GatherDependencies(node.otherwise, nested_controls);
  }
}

std::set<std::string> Analysis::NeededClosure(std::set<std::string> pending,
                                              bool literals_only) const {
  std::set<std::string> result;
  while (!pending.empty()) {
    auto name = *pending.begin();
    pending.erase(pending.begin());
    if (!result.insert(name).second)
      continue;
    const auto &definitions =
        literals_only ? literal_definitions_ : definitions_;
    if (const auto found = definitions.find(name); found != definitions.end())
      pending.insert(found->second.begin(), found->second.end());
    if (const auto snapshot = selector_binding_expressions_.find(name);
        snapshot != selector_binding_expressions_.end())
      References(snapshot->second, &pending);
    const auto dot = name.find('.');
    if (dot != std::string::npos &&
        !namespace_roots_.count(name.substr(0, dot)))
      pending.insert(name.substr(0, dot));
  }
  return result;
}

void Analysis::SelectorEffectRoots(const std::vector<Node> &nodes,
                                   const std::set<std::string> &needed,
                                   std::set<std::string> *roots,
                                   std::set<std::string> controls,
                                   bool adaptation) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue;
    if (!adaptation && validation_scans_.count(node.offset)) {
      std::set<std::string> locals, inputs;
      CaptureInputs({node}, &locals, &inputs);
      roots->insert(inputs.begin(), inputs.end());
      roots->insert(controls.begin(), controls.end());
    }
    if ((node.kind == Node::Kind::Capture &&
         (!adaptation || Relevant(node.text, needed))) ||
        (node.predicate && !adaptation)) {
      // Buffered computations execute even when their text is unused. Keep
      // their transitive macro/scalar inputs and source error paths alive.
      NodeReferences(node.body, roots);
      NodeReferences(node.otherwise, roots);
      References(node.expression, roots);
      if (node.predicate)
        References(*node.predicate, roots);
      roots->insert(controls.begin(), controls.end());
    }
    if (node.kind == Node::Kind::Output || node.kind == Node::Kind::If ||
        (adaptation &&
         (node.kind == Node::Kind::For || node.kind == Node::Kind::Set))) {
      const auto &e = node.expression;
      bool retain = false;
      for (const auto &field : needed) {
        const auto dot = field.find('.');
        if (retain || dot == std::string::npos ||
            !namespace_roots_.count(field.substr(0, dot)))
          continue;
        Path caller;
        retain = MacroExpressionMayWrite(e, field, caller, {}) ||
                 (adaptation && node.predicate &&
                  MacroExpressionMayWrite(*node.predicate, field, caller, {}));
      }
      if (retain) {
        selector_effect_outputs_.insert(node.offset);
        References(e, roots);
        if (node.predicate)
          References(*node.predicate, roots);
        roots->insert(controls.begin(), controls.end());
      }
    }
    auto nested = controls;
    if (node.kind == Node::Kind::If || node.kind == Node::Kind::For)
      References(node.expression, &nested);
    if (node.predicate)
      References(*node.predicate, &nested);
    SelectorEffectRoots(node.body, needed, roots, nested, adaptation);
    SelectorEffectRoots(node.otherwise, needed, roots, nested, adaptation);
  }
}

std::set<std::string>
Analysis::SelectorDependencies(std::set<std::string> roots, bool adaptation) {
  // Reuse the existing source write query and ordinary dependency closure.
  // A retained call may read another field whose earlier writer is needed.
  for (;;) {
    if (!adaptation)
      jinja::VisitSyntax(
          ast_.body,
          [&](const Node &node) {
            if (validation_scans_.count(node.offset)) {
              References(node.expression, &roots);
              NodeReferences(node.body, &roots);
              NodeReferences(node.otherwise, &roots);
            }
          },
          [](const Expr &) {});
    auto needed = NeededClosure(roots);
    const auto prior_roots = roots.size();
    SelectorEffectRoots(ast_.body, needed, &roots, {}, adaptation);
    if (roots.size() == prior_roots)
      return needed;
  }
}

void Analysis::CloseNamespaceAliasDependencies(const std::vector<Node> &nodes) {
  // Preserve the source-owned edges before adding field-to-constructor and
  // alias closure edges used by slicing. Compact admission uses this copy to
  // distinguish a real whole-namespace observation from synthetic ownership.
  source_definitions_ = definitions_;
  std::map<std::string, std::set<std::string>> aliases;
  auto gather = [&](auto &&self, const std::vector<Node> &body) -> void {
    for (const auto &node : body) {
      if (node.kind == Node::Kind::Set &&
          node.text.find('.') == std::string::npos &&
          node.expression.kind == Expr::Kind::Name) {
        aliases[node.text].insert(node.expression.text);
        aliases[node.expression.text].insert(node.text);
      }
      self(self, node.body);
      self(self, node.otherwise);
    }
  };
  gather(gather, nodes);
  std::set<std::string> pending = namespace_roots_;
  while (!pending.empty()) {
    const auto root = *pending.begin();
    pending.erase(pending.begin());
    for (const auto &alias : aliases[root])
      if (namespace_roots_.insert(alias).second)
        pending.insert(alias);
  }
  std::vector<std::string> fields;
  for (const auto &[name, unused] : definitions_) {
    const auto dot = name.find('.');
    if (dot != std::string::npos && namespace_roots_.count(name.substr(0, dot)))
      fields.push_back(name);
  }
  for (const auto &field : fields) {
    const auto dot = field.find('.');
    const auto root = field.substr(0, dot);
    std::set<std::string> reached{root}, work{root};
    definitions_[field].insert(root);
    while (!work.empty()) {
      const auto current = *work.begin();
      work.erase(work.begin());
      for (const auto &alias : aliases[current])
        if (reached.insert(alias).second)
          work.insert(alias);
    }
    for (const auto &alias : reached) {
      if (alias == root)
        continue;
      const auto shared_field = alias + field.substr(dot);
      definitions_[shared_field].insert(field);
      definitions_[field].insert(shared_field);
      literal_definitions_[shared_field].insert(field);
      literal_definitions_[field].insert(shared_field);
      namespace_field_aliases_[shared_field].insert(field);
      namespace_field_aliases_[field].insert(shared_field);
    }
  }
}

bool Analysis::Relevant(const std::string &name,
                        const std::set<std::string> &needed) const {
  if (needed.count(name))
    return true;
  if (namespace_roots_.count(name)) {
    const auto field = needed.lower_bound(name + ".");
    return field != needed.end() &&
           field->compare(0, name.size() + 1, name + ".") == 0;
  }
  return false;
}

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

std::optional<int64_t> Analysis::GuardInteger(const Expr &expression) const {
  if (expression.kind != Expr::Kind::Integer)
    return std::nullopt;
  int64_t value = 0;
  const auto result =
      std::from_chars(expression.text.data(),
                      expression.text.data() + expression.text.size(), value);
  if (result.ec != std::errc{} ||
      result.ptr != expression.text.data() + expression.text.size())
    return std::nullopt;
  return value;
}

void Analysis::EmptySequenceFacts(const Expr &guard,
                                  std::vector<Expr> *facts) const {
  if (IsBinary(guard, "and")) {
    EmptySequenceFacts(guard.args[0], facts);
    EmptySequenceFacts(guard.args[1], facts);
  }
  if (!IsBinary(guard, "=="))
    return;
  for (size_t i = 0; i < 2; ++i)
    if (const auto value = GuardInteger(guard.args[i]);
        value && *value == 0 &&
        ((guard.args[1 - i].kind == Expr::Kind::Filter &&
          guard.args[1 - i].text == "length") ||
         CountDependent(guard.args[1 - i])))
      facts->push_back(guard.args[1 - i]);
}

Expr Analysis::WithEmptySequences(const Expr &expression,
                                  const std::vector<Expr> &facts) const {
  for (const auto &fact : facts)
    if (SameExpressionIgnoringLocations(expression, fact))
      return MakeInteger(0);
  Expr result = expression;
  for (auto &child : result.args)
    child = WithEmptySequences(child, facts);
  if (result.kind == Expr::Kind::Binary && result.args.size() == 2) {
    const auto a = GuardInteger(result.args[0]),
               b = GuardInteger(result.args[1]);
    // Only the nonnegative ordinal parity used by source role validation
    // is needed here; no general source expression evaluator is introduced.
    if (a && b && result.text == "%" && *a >= 0 && *b > 0)
      return MakeInteger(*a % *b);
    if (a && b && (result.text == "==" || result.text == "!="))
      return MakeBoolean((*a == *b) == (result.text == "=="));
    if (result.args[0].kind == Expr::Kind::Boolean &&
        result.args[1].kind == Expr::Kind::Boolean &&
        (result.text == "==" || result.text == "!="))
      return MakeBoolean((result.args[0].text == result.args[1].text) ==
                         (result.text == "=="));
  }
  return SimplifyBoolean(std::move(result));
}

bool Analysis::AddGuard(std::vector<Expr> *guards, const Expr &guard) const {
  if (guard.kind == Expr::Kind::Boolean)
    return guard.text == "true" || guard.text == "True";
  for (const auto &prior : *guards) {
    if (SameExpressionIgnoringLocations(prior, guard))
      return true;
    if (IsNegationOf(prior, guard) || IsNegationOf(guard, prior))
      return false;
  }
  std::vector<Expr> empty_sequences;
  EmptySequenceFacts(guard, &empty_sequences);
  for (const auto &prior : *guards)
    EmptySequenceFacts(prior, &empty_sequences);
  if (!empty_sequences.empty()) {
    auto contradicted = [&](const Expr &candidate) {
      const auto value = WithEmptySequences(candidate, empty_sequences);
      return value.kind == Expr::Kind::Boolean && value.text == "false";
    };
    if (contradicted(guard) ||
        std::any_of(guards->begin(), guards->end(), contradicted))
      return false;
  }
  guards->push_back(guard);
  return true;
}

std::vector<Expr> Analysis::RuntimeGuards(const Path &path) const {
  std::vector<Expr> result;
  for (const auto &guard : path.guards)
    if (!ContainsGuard(path.proof_guards, guard))
      result.push_back(guard);
  return result;
}

std::vector<Path> Analysis::FormatChoices(const std::vector<Path> &paths,
                                          bool preserve_validation) {
  constexpr size_t kRouteLimit = 128;
  constexpr size_t kSplitLimit = 512;
  size_t splits = 0;
  std::vector<Path> pending = paths, result;
  while (!pending.empty()) {
    if (pending.size() + result.size() > kRouteLimit || splits == kSplitLimit) {
      Fail(pending.back().parts.empty()
               ? 0
               : pending.back().parts.front().source.begin,
           "request framing choices exceed the bounded analysis budget");
      return {};
    }
    Path current = std::move(pending.back());
    pending.pop_back();
    if (!CheckExpansion(SpendExpansion(current.parts), current_statement_))
      return {};
    Parts yes, no;
    Expr condition;
    bool yes_error = false, no_error = false, validation_only = false;
    size_t choice_offset = 0;
    if (!SplitRequestChoice(current.parts, &yes, &no, &condition, &yes_error,
                            &no_error, &choice_offset, preserve_validation,
                            current.retained_validations, &validation_only,
                            true)) {
      result.push_back(std::move(current));
      continue;
    }
    ++splits;
    Path other = current;
    const Expr negated = MakeUnary("not", condition);
    const auto routing = RuntimeGuards(current);
    const bool yes_possible =
        !yes_error && AddGuard(&current.guards, condition);
    const bool no_possible = !no_error && AddGuard(&other.guards, negated);
    if (validation_only) {
      current.retained_validations.emplace_back(choice_offset, condition);
      other.retained_validations.emplace_back(choice_offset, condition);
      // A redundant inner validation cannot erase a real outer framing
      // decision that already uses the same predicate.
      if (!ContainsGuard(routing, condition))
        current.proof_guards.push_back(condition);
      if (!ContainsGuard(routing, negated))
        other.proof_guards.push_back(negated);
    } else if (preserve_validation && yes_possible != no_possible &&
               !current.proof_guards.empty()) {
      // If the other framing arm is excluded only by completed-target
      // validation, its surviving arm is an inference fact, not input
      // admission. Genuine request/style branches remain runtime guards.
      auto without_validation = routing;
      if (yes_possible && !no_error && AddGuard(&without_validation, negated))
        current.proof_guards.push_back(condition);
      if (no_possible && !yes_error && AddGuard(&without_validation, condition))
        other.proof_guards.push_back(negated);
    }
    if (const auto retention = retention_choices_.find(choice_offset);
        retention != retention_choices_.end()) {
      current.retention[choice_offset] = {retention->second.first, true,
                                          retention->second.second, condition};
      other.retention[choice_offset] = {retention->second.first, false,
                                        !retention->second.second, condition};
    }
    if (yes_possible) {
      current.parts = std::move(yes);
      pending.push_back(std::move(current));
    }
    if (no_possible) {
      other.parts = std::move(no);
      pending.push_back(std::move(other));
    }
  }
  return result;
}

bool Analysis::IntegerIs(const Expr &expression, int value) const {
  if (expression.kind == Expr::Kind::Integer)
    return expression.text == std::to_string(value);
  return value < 0 && expression.kind == Expr::Kind::Unary &&
         expression.text == "-" && expression.args.size() == 1 &&
         IntegerIs(expression.args[0], -value);
}

bool Analysis::BooleanIs(const Expr &expression, bool value) const {
  return expression.kind == Expr::Kind::Boolean &&
         expression.text == (value ? "true" : "false");
}

bool Analysis::MentionsGeneration(const Expr &expression) const {
  return ContainsName(expression, "add_generation_prompt");
}

std::string Analysis::BranchSnapshot(const Node &node, const Expr &condition,
                                     bool invariant) {
  auto found = branch_snapshots_.find(node.offset);
  if (found != branch_snapshots_.end()) {
    if (invariant_snapshots_.count(found->second) != invariant &&
        CountDependent(condition))
      Fail(node.offset, "branch target invariance differs across source paths");
    return found->second;
  }
  std::string name = "__text_branch_" + std::to_string(node.offset);
  while (source_names_.count(name) || snapshot_names_.count(name))
    name += '_';
  snapshot_names_.insert(name);
  selector_binding_expressions_[name] = condition;
  References(condition, &definitions_[name]);
  if (invariant)
    invariant_snapshots_.insert(name);
  if (CountDependent(condition) && !invariant) {
    const auto target =
        FreshCountName("__text_target_branch_" + std::to_string(node.offset));
    count_targets_[name] = target;
    count_target_names_.insert(target);
    auto projected = CounterfactualValue(condition);
    // Do not add an ordinary evaluation while leaving a second opaque call
    // in the target expression. Unknown effects retain their existing path.
    if (!CompactExpression(projected))
      projected = condition;
    const auto expression = TargetCounts(projected);
    selector_binding_expressions_[target] = expression;
    References(expression, &definitions_[target]);
    if (!SameExpressionIgnoringLocations(projected, condition))
      // Keep every original eager input and lazy control dependency at its
      // source position, even when neither branch retains output.
      definitions_[target].insert(name);
    branch_target_snapshots_[node.offset] = {target, expression};
  }
  branch_snapshots_[node.offset] = name;
  return name;
}

void Analysis::SlicePrelude(const std::vector<Node> &nodes,
                            std::vector<Node> *out, bool adaptation) {
  for (const auto &node : nodes) {
    EmitCountDefinitions(node.offset, false, false, out);
    if (tool_result_reorder_initializers_.count(node.offset) ||
        tool_result_reorder_scans_.count(node.offset) ||
        tool_result_reorder_aliases_.count(node.offset)) {
      // Keep the effect atomically. Slicing away a pending-list update
      // would change which history a generated selector sees.
      out->push_back(node);
      continue;
    }
    if (validation_scans_.count(node.offset)) {
      if (!adaptation) {
        Node capture;
        capture.kind = Node::Kind::Capture;
        capture.text = FreshCountName("__text_validation_scan");
        capture.offset = node.offset;
        capture.end = node.end;
        capture.body = {node};
        out->push_back(std::move(capture));
      }
      continue;
    }
    if (node.kind == Node::Kind::Output) {
      if (selector_effect_outputs_.count(node.offset)) {
        auto evaluate = node;
        evaluate.kind = Node::Kind::Set;
        evaluate.text = FreshCountName("__text_discarded_output");
        if (const auto target = recursive_target_outputs_.find(node.offset);
            target != recursive_target_outputs_.end()) {
          Node historical;
          historical.kind = Node::Kind::If;
          historical.expression =
              Name(recursive_history_guards_.at(target->second));
          historical.body.push_back(std::move(evaluate));
          out->push_back(std::move(historical));
        } else {
          out->push_back(std::move(evaluate));
        }
      }
      continue;
    }
    if (node.kind == Node::Kind::Text)
      continue;
    if (node.kind == Node::Kind::For && node.predicate && !adaptation) {
      // Preserve lazy predicate/body effects and errors, while consuming the
      // ordinary source text privately rather than emitting selector pairs.
      Node capture;
      capture.kind = Node::Kind::Capture;
      capture.text = FreshCountName("__text_filtered_output");
      capture.offset = node.offset;
      capture.end = node.end;
      capture.body = {node};
      out->push_back(std::move(capture));
      continue;
    }
    if (node.kind == Node::Kind::Set &&
        !Relevant(node.text, selector_needed_) &&
        !(adaptation && selector_effect_outputs_.count(node.offset)))
      continue;
    if (node.kind == Node::Kind::Macro &&
        !Relevant(node.text, selector_needed_))
      continue;
    Node copy = node;
    bool condition_snapshotted = false;
    if (const auto snapshot = branch_snapshots_.find(node.offset);
        node.kind == Node::Kind::If && snapshot != branch_snapshots_.end() &&
        Relevant(snapshot->second, selector_needed_)) {
      Node retain;
      retain.kind = Node::Kind::Set;
      retain.text = snapshot->second;
      retain.expression = selector_binding_expressions_.at(snapshot->second);
      retain.offset = node.offset;
      retain.end = node.end;
      out->push_back(std::move(retain));
      copy.expression = Name(snapshot->second, {node.offset, node.end});
      condition_snapshotted = true;
    }
    if (const auto target = branch_target_snapshots_.find(node.offset);
        node.kind == Node::Kind::If &&
        target != branch_target_snapshots_.end() &&
        selector_needed_.count(target->second.first)) {
      Node set;
      set.kind = Node::Kind::Set;
      set.text = target->second.first;
      set.expression = target->second.second;
      out->push_back(std::move(set));
      condition_snapshotted = true;
    }
    // Format selection retains complete buffered validation. Before
    // adaptation, an unused capture retains only needed effects, inside its
    // original scope; source formatting executes after wire projection.
    const bool unused_capture = adaptation &&
                                node.kind == Node::Kind::Capture &&
                                !Relevant(node.text, selector_needed_);
    if (node.kind != Node::Kind::Macro &&
        (node.kind != Node::Kind::Capture || unused_capture)) {
      copy.body.clear();
      copy.otherwise.clear();
      if (const auto historical = recursive_history_guards_.find(node.offset);
          node.kind == Node::Kind::For &&
          historical != recursive_history_guards_.end()) {
        Node snapshot;
        snapshot.kind = Node::Kind::Set;
        snapshot.text = historical->second;
        Expr last;
        last.kind = Expr::Kind::GetAttr;
        last.text = "last";
        last.args = {Name("loop")};
        snapshot.expression = MakeBinary("or", Name(target_missing_),
                                         MakeUnary("not", std::move(last)));
        copy.body.push_back(std::move(snapshot));
      }
      SlicePrelude(node.body, &copy.body, adaptation);
      SlicePrelude(node.otherwise, &copy.otherwise, adaptation);
    }
    if ((node.kind == Node::Kind::If || node.kind == Node::Kind::For ||
         node.kind == Node::Kind::Generation) &&
        copy.body.empty() && copy.otherwise.empty()) {
      // An eager default argument may write a needed namespace from an If
      // condition even when all of its output was sliced away. Evaluate the
      // retained condition once, just like a discarded output expression.
      // Existing source/target snapshots already own their evaluations.
      if (node.kind == Node::Kind::If &&
          selector_effect_outputs_.count(node.offset) &&
          !condition_snapshotted) {
        copy.kind = Node::Kind::Set;
        copy.text = FreshCountName("__text_discarded_condition");
        out->push_back(std::move(copy));
      } else if (adaptation && node.kind == Node::Kind::For &&
                 selector_effect_outputs_.count(node.offset)) {
        // An otherwise-unused loop still evaluates its iterable and lazy
        // predicate; either can update a namespace needed by projection.
        out->push_back(std::move(copy));
      }
    } else {
      out->push_back(std::move(copy));
    }
    // Count joins are anchored after the original node even when slicing
    // eliminates that node's now-empty control flow.
    EmitCountDefinitions(node.offset, true, false, out);
  }
}

Analysis::Analysis(const SourceTemplate &source,
                   const TextFormatBindings &globals, Diagnostic *diagnostic)
    : source_(source.source()), source_name_(source.source_name()),
      ast_(source.ast()), globals_(globals), diagnostic_(diagnostic),
      macros_(source.analysis_macros()), source_names_(source.source_names()),
      macro_calls_(source.analysis_macro_calls()),
      unsupported_macro_(source.unsupported_macro()) {
  GatherRecursiveDependencies();
}

bool Analysis::Run(TextFormatAnalysis *out) {
  report_format_features_ = true;
  if (!CheckLoopExits())
    return false;
  if (unsupported_macro_)
    return Fail(unsupported_macro_->offset,
                "macros require unique module-level names");
  const auto &ast = ast_;
  validation_raise_builtin_ = !macros_.count("raise_exception") &&
                              !globals_.strings.count("raise_exception");
  jinja::VisitSyntax(
      ast.body,
      [&](const Node &node) {
        const auto comma = node.text.find(',');
        const bool loop_binding =
            node.text.substr(0, comma) == "raise_exception" ||
            (comma != std::string::npos &&
             node.text.substr(comma + 1) == "raise_exception");
        if (((node.kind == Node::Kind::Set ||
              node.kind == Node::Kind::Capture) &&
             node.text == "raise_exception") ||
            (node.kind == Node::Kind::For && loop_binding) ||
            (node.kind == Node::Kind::Macro &&
             std::find(node.parameters.begin(), node.parameters.end(),
                       "raise_exception") != node.parameters.end()))
          validation_raise_builtin_ = false;
      },
      [](const Expr &) {});
  GatherToolResultReorders(ast.body);
  GatherDependencies(ast.body, {});
  CloseNamespaceAliasDependencies(ast.body);
  GatherHistorySearches(ast.body);
  ProveMacroPromptPrefixes();
  if (failed_)
    return false;
  analysis_needed_ = NeededClosure(analysis_roots_);
  literal_needed_ = NeededClosure(literal_roots_, true);
  auto worker_name = [&](std::string name) {
    while (source_names_.count(name))
      name += '_';
    return name;
  };
  worker_message_ = worker_name("__text_raw_message");
  worker_message_index_ = worker_name("__text_message_index");
  worker_call_ = worker_name("__text_raw_call");
  worker_call_index_ = worker_name("__text_call_index");
  target_missing_ = FreshCountName("__text_target_missing");
  selector_binding_expressions_[target_missing_] = MakeInteger(1);
  RegisterSequenceCount(0, 0, 0, Name("messages"), 0, false, true);
  Path initial;
  initial.bindings["messages"] = {Origin::Messages, Name("messages")};
  initial.bindings["messages"].truth = true;
  initial.bindings["messages"].root_index_identity = true;
  initial.bindings["messages"].defined = true;
  // The shared LIVE/COMPLETED environment always supplies the generation
  // control. Unlike ordinary kwargs, it is not an omitted source option.
  initial.bindings["add_generation_prompt"] = {Origin::Request,
                                               Name("add_generation_prompt")};
  initial.bindings["add_generation_prompt"].defined = true;
  for (const auto &[name, bytes] : globals_.strings)
    initial.bindings[name] = Constant(bytes, Name(name));
  initial.module_bindings = initial.bindings;
  // Discover emitted assistant bodies; historical bookkeeping remains in the
  // selector slice, never contributes marker literals from system prose.
  ScanTop(ast.body, {initial});
  if (failed_)
    return false;
  ProvePromptPrefix();
  bodies_ = FormatChoices(bodies_, true);
  // Splitting a request guard can expose an arm which emits no assistant
  // bytes. It is not a format: preserve its non-admission through the guarded
  // selector's unmatched terminal, rather than assigning it a frame/stop.
  // Nonempty partial frames still undergo normal description/token checks.
  bodies_.erase(
      std::remove_if(bodies_.begin(), bodies_.end(),
                     [](const Path &path) { return path.parts.empty(); }),
      bodies_.end());
  generations_ = FormatChoices(generations_);
  if (failed_)
    return false;
  if (bodies_.empty())
    return Fail(0, "no supported assistant content emission was found");
  projection_mode_ = true;
  ScanTop(ast.body, {initial});
  projection_mode_ = false;
  if (failed_)
    return false;
  std::set<std::string> selector_roots;
  auto part_roots = [&](auto &&self, const Parts &parts) -> void {
    for (const auto &part : parts) {
      References(part.predicate, &selector_roots);
      References(part.value_expression, &selector_roots);
      References(part.body_error, &selector_roots);
      References(part.otherwise_error, &selector_roots);
      NodeReferences(part.body_error_statements.body, &selector_roots);
      NodeReferences(part.otherwise_error_statements.body, &selector_roots);
      self(self, part.body);
      self(self, part.otherwise);
    }
  };
  for (const auto &path : bodies_) {
    part_roots(part_roots, path.parts);
    for (const auto &guard : path.guards)
      References(guard, &selector_roots);
  }
  for (const auto &path : generations_)
    for (const auto &guard : path.guards)
      References(guard, &selector_roots);
  std::set<std::string> adaptation_roots;
  for (const auto &rules : projection_rules_)
    for (const auto &guard : rules)
      References(guard, &adaptation_roots);
  for (const auto &guard : projection_raw_mapping_rules_)
    References(guard, &adaptation_roots);
  for (const auto &guard : projection_rejection_rules_)
    References(guard, &adaptation_roots);
  selector_roots.insert(adaptation_roots.begin(), adaptation_roots.end());
  if (!recursive_target_outputs_.empty())
    selector_roots.insert(target_missing_);
  selector_needed_ = SelectorDependencies(std::move(selector_roots));
  std::vector<Node> prelude;
  if (selector_needed_.count(target_missing_)) {
    Node missing;
    missing.kind = Node::Kind::Set;
    missing.text = target_missing_;
    missing.expression = MakeInteger(1);
    prelude.push_back(std::move(missing));
  }
  EmitCountDefinitions(0, false, true, &prelude);
  SlicePrelude(ast.body, &prelude);
  TextFormatAnalysis result;
  std::vector<std::vector<Expr>> routes;
  std::vector<const Path *> route_sources;
  bool rejected_format = false;
  size_t remaining_witnesses = 24;
  for (const auto &body : bodies_) {
    TextFormatAlternative alternative;
    if (rejected_format) {
      // Each body has its own source route and output. Probe other already
      // discovered routes with the same input facts, without merging any
      // rejected route or rerunning symbolic path discovery.
      if (!diagnostic_ || !remaining_witnesses-- ||
          diagnostic_->missing_features_limited) {
        if (diagnostic_)
          diagnostic_->missing_features_limited = true;
        break;
      }
      failed_ = false;
    }
    if (!Describe(body.parts, &alternative))
      rejected_format = true;
    if (rejected_format)
      continue;
    alternative.completion_guards = body.proof_guards;
    const auto routing = RuntimeGuards(body);
    auto it = std::find_if(routes.begin(), routes.end(), [&](const auto &g) {
      return SameGuards(g, routing);
    });
    if (it == routes.end()) {
      routes.push_back(routing);
      result.alternatives.push_back(std::move(alternative));
      route_sources.push_back(&body);
    } else {
      const size_t id = static_cast<size_t>(it - routes.begin());
      if (!Merge(alternative, &result.alternatives[id]))
        return false;
      route_sources[id] = nullptr;
    }
  }
  if (rejected_format)
    return false;
  if (!QualifyRetentionStreams(&result.alternatives, route_sources))
    return false;
  // The generation suffix is a separate source path. Its guards combine with
  // request-qualified body routes, while payload conditions never enter here.
  if (generations_.empty())
    generations_.push_back(Path{});
  const bool counted_body =
      std::any_of(routes.begin(), routes.end(), [&](const auto &guards) {
        return std::any_of(
            guards.begin(), guards.end(),
            [&](const Expr &guard) { return CountDependent(guard); });
      });
  if (counted_body)
    for (const auto &generation : generations_)
      for (const auto &guard : generation.guards)
        if (CountDependent(guard))
          return Fail(
              guard.offset,
              "count-dependent body and generation routes need an unsupported cross-domain proof");
  std::vector<Node> choices;
  auto body_formats = std::move(result.alternatives);
  std::vector<std::vector<Expr>> selected_guards;
  for (size_t id = 0; id < routes.size(); ++id) {
    for (const auto &generation : generations_) {
      std::string prefix;
      if (!LiteralText(generation.parts, &prefix))
        return Fail(0, "generation prefix has a non-finite source value");
      auto guards = routes[id];
      bool compatible = true;
      for (const auto &guard : generation.guards)
        compatible &= AddGuard(&guards, guard);
      if (!compatible)
        continue;
      auto format = body_formats[id];
      TextStartupMode mode = TextStartupMode::Content;
      if (format.reasoning_message) {
        if (!prefix.empty() && prefix != format.assistant_header)
          return Fail(
              0, "message generation prefix does not match its source header");
        mode = TextStartupMode::ReasoningMayOpen;
      } else if (!prefix.empty() && !format.reasoning_open.empty()) {
        if (prefix.find(format.reasoning_close) != std::string::npos &&
            !format.reasoning_close.empty())
          mode = TextStartupMode::Content;
        else if (prefix.find(format.reasoning_open) != std::string::npos)
          mode = TextStartupMode::ReasoningOpen;
        else
          mode = TextStartupMode::ReasoningMayOpen;
      }
      // Entry literals belong to this source route. A different request's
      // prefix must never overwrite/freeze the first observed prefix.
      format.generation_prefix = prefix;
      if (!prefix.empty())
        format.generation_frame_tail = generation.generation_frame_tail;
      format.startup_mode = mode;
      const size_t selected_id = result.alternatives.size();
      result.alternatives.push_back(std::move(format));
      selected_guards.push_back(guards);
      Node branch;
      branch.kind = Node::Kind::If;
      branch.expression = Conjunction(guards);
      branch.body.push_back(Selection(selected_id, mode));
      choices.push_back(std::move(branch));
    }
  }
  // Nest, rather than emit independent Ifs: exactly one terminal is executed.
  std::vector<Node> tail{UnmatchedSelection()};
  for (auto it = choices.rbegin(); it != choices.rend(); ++it) {
    it->otherwise = std::move(tail);
    std::vector<Node> moved;
    moved.push_back(std::move(*it));
    tail = std::move(moved);
  }
  result.selector_template.body = prelude;
  result.selector_prelude_size = prelude.size();
  if (selector_needed_.count(target_missing_))
    result.target_missing_binding = target_missing_;
  result.selector_template.body.insert(result.selector_template.body.end(),
                                       tail.begin(), tail.end());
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
    result.adaptation_selector_template.body.push_back(std::move(missing));
  }
  EmitCountDefinitions(0, false, true,
                       &result.adaptation_selector_template.body);
  SlicePrelude(ast.body, &result.adaptation_selector_template.body, true);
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
                               result.adaptation_selector_template.body) &&
      CompactDecisionsEligible(compact_predicates,
                               result.adaptation_selector_template.body)) {
    TextDecisionProgram compact;
    compact.prelude = result.adaptation_selector_template;
    std::copy(compact_predicates.begin(), compact_predicates.end(),
              compact.predicates.begin());
    // Explicit STRING observation suppresses mapping-only adaptation.
    compact.selections = {0, 1, 2, 2, 4, 5, 6, 6};
    result.compact_adaptation = std::move(compact);
  }
  result.adaptation_selector_template.body.push_back(
      ProjectionTree(0, projection_predicates, {}, {}));
  result.format_route_guards = std::move(selected_guards);
  result.predicate_bindings = predicate_bindings_;
  result.completion_message_loops = completion_message_loops_;
  result.completion_prompt_prefixes = completion_prompt_prefixes_;
  result.completion_last_conditions = completion_last_conditions_;
  result.completion_reasoning_outputs = completion_reasoning_outputs_;
  result.completion_rewrite_diagnostics = completion_rewrite_diagnostics_;
  result.completion_output_dependencies = analysis_needed_;
  result.selector_binding_expressions = selector_binding_expressions_;
  result.adaptation_message_binding = worker_message_;
  result.adaptation_message_index_binding = worker_message_index_;
  result.adaptation_call_binding = worker_call_;
  result.adaptation_call_index_binding = worker_call_index_;
  if (failed_)
    return false;
  if (!FinalizeOutputDescriptions(&result))
    return false;
  *out = std::move(result);
  if (diagnostic_)
    *diagnostic_ = {};
  return true;
}

bool Analysis::RunContinuation(const TextFormatAnalysis &formats,
                               TextUserContinuation *out) {
  if (!CheckLoopExits())
    return false;
  if (unsupported_macro_)
    return Fail(unsupported_macro_->offset,
                "macros require unique module-level names");
  continuation_mode_ = true;
  const auto &ast = ast_;
  GatherDependencies(ast.body, {});
  CloseNamespaceAliasDependencies(ast.body);
  analysis_needed_ = NeededClosure(analysis_roots_);
  literal_needed_ = NeededClosure(literal_roots_, true);
  target_missing_ = FreshCountName("__text_target_missing");
  user_ordinal_ = FreshCountName("__text_continued_user_ordinal");
  RegisterSequenceCount(0, 0, 0, Name("messages"), 0, false, true);
  Path initial;
  initial.bindings["messages"] = {Origin::Messages, Name("messages")};
  initial.bindings["messages"].defined = true;
  initial.bindings["messages"].truth = true;
  initial.bindings["messages"].root_index_identity = true;
  initial.bindings["add_generation_prompt"] =
      Constant(true, Name("add_generation_prompt"));
  for (const auto &[name, bytes] : globals_.strings)
    initial.bindings[name] = Constant(bytes, Name(name));
  initial.module_bindings = initial.bindings;
  auto default_paths = ScanTop(ast.body, {std::move(initial)});
  if (failed_)
    return false;
  if (bodies_.size() != 1 || !bodies_.front().guards.empty())
    return Fail(
        0,
        "continued USER output depends on unavailable history or source admission");
  TextUserContinuation result;
  result.pattern = std::move(bodies_.front().parts);
  for (auto &generation : generations_) {
    if (!generation.guards.empty())
      return Fail(
          0,
          "continued USER generation depends on unavailable history or options");
    for (auto &part : generation.parts)
      Append(&result.pattern, std::move(part));
  }
  std::set<std::string> roots;
  auto references = [&](auto &&self, const Parts &parts) -> void {
    for (const auto &part : parts) {
      References(part.predicate, &roots);
      References(part.value_expression, &roots);
      References(part.body_error, &roots);
      References(part.otherwise_error, &roots);
      NodeReferences(part.body_error_statements.body, &roots);
      NodeReferences(part.otherwise_error_statements.body, &roots);
      self(self, part.body);
      self(self, part.otherwise);
      result.evidence.push_back(part.source);
    }
  };
  references(references, result.pattern);
  selector_needed_ = SelectorDependencies(std::move(roots));
  for (const auto &name : selector_needed_)
    if (name == "messages" || name.compare(0, 9, "messages.") == 0 ||
        name == user_ordinal_ || count_target_names_.count(name) ||
        count_targets_.count(name))
      return Fail(0,
                  "continued USER output reads unavailable history: " + name);
  for (const auto &[name, capture] : predicate_bindings_) {
    if (!selector_needed_.count(name))
      continue;
    if (capture != TextCapture::Content)
      return Fail(
          0,
          "continued USER output requires an unavailable assistant or call value");
    result.predicate_bindings[name] = capture;
  }
  SlicePrelude(ast.body, &result.prelude.body);
  result.text_binding = FreshCountName("__text_continued_user_text");
  if (formats.format_route_guards.size() != formats.alternatives.size() ||
      default_paths.size() != 1)
    return Fail(0, "continued USER needs qualified default route facts");
  Path defaults = std::move(default_paths.front());
  for (const auto &[name, expression] : formats.selector_binding_expressions)
    defaults.bindings.emplace(name, Value{Origin::Request, Name(name)});
  for (const auto &[name, capture] : formats.predicate_bindings)
    defaults.bindings.emplace(name, Value{Origin::Request, Name(name)});
  for (size_t id = 0; id < formats.alternatives.size(); ++id) {
    bool inactive = false;
    for (const auto &guard : formats.format_route_guards[id]) {
      const auto expression = DefaultGuard(guard);
      const auto value = Resolve(expression, defaults, {});
      if (const auto known = Truth(value); known && !*known) {
        inactive = true;
        break;
      }
    }
    if (inactive)
      continue;
    const auto &format = formats.alternatives[id];
    if (format.frame_suffix.empty())
      return Fail(0,
                  "continued USER has no source-qualified assistant closure");
    if (result.assistant_closure.empty())
      result.assistant_closure = format.frame_suffix;
    else if (result.assistant_closure != format.frame_suffix)
      return Fail(
          0, "continued USER assistant closure depends on unavailable context");
  }
  if (result.assistant_closure.empty())
    return Fail(0, "continued USER needs qualified assistant frame facts");
  if (failed_)
    return false;
  *out = std::move(result);
  if (diagnostic_)
    *diagnostic_ = {};
  return true;
}

bool Analysis::FinalizeOutputDescriptions(TextFormatAnalysis *result) {
  // Merging may replace a tool body, and value classification needs the
  // final semantic bindings. Publish only completely analyzed descriptions.
  for (auto &format : result->alternatives) {
    if (format.tools.kind != TextToolKind::TaggedNamed &&
        format.tools.kind != TextToolKind::TaggedKeyValue)
      continue;
    std::string error;
    if (!DescribeTagged(format.tools, *result, &format.tools.tagged, &error,
                        format.reasoning_message
                            ? std::string_view(format.assistant_header)
                            : std::string_view()))
      return Fail(format.evidence.empty() ? 0 : format.evidence[0].begin,
                  std::move(error));
  }
  auto prefix_conflict = [](std::string_view a, std::string_view b) {
    return !a.empty() && !b.empty() &&
           (a.substr(0, b.size()) == b || b.substr(0, a.size()) == a);
  };
  for (auto &format : result->alternatives) {
    const size_t offset =
        format.evidence.empty() ? 0 : format.evidence[0].begin;
    auto value_captures = [&](auto &&self, const TextFormatPart &part) -> int {
      int captures = part.capture == TextCapture::FunctionName ? 1
                     : part.capture == TextCapture::Arguments  ? 2
                                                               : 0;
      for (const auto &child : part.body)
        captures |= self(self, child);
      for (const auto &child : part.otherwise)
        captures |= self(self, child);
      return captures;
    };
    auto qualify = [&](auto &&self,
                       const std::vector<TextFormatPart> &parts) -> bool {
      for (const auto &part : parts) {
        const int captures = value_captures(value_captures, part);
        const bool value_choice = part.capture == TextCapture::Choice &&
                                  (captures == 1 || captures == 2);
        if (part.capture == TextCapture::FunctionName ||
            part.capture == TextCapture::Arguments || value_choice) {
          TextValueCodec codec;
          std::string error;
          if (!ClassifyTextValueCodec(part, *result, &codec, &error))
            return Fail(part.source.begin, std::move(error));
          if (captures == 2) {
            const auto wire = codec.wire == TextValueWire::Json
                                  ? TextJsonArgumentWire::Json
                                  : TextJsonArgumentWire::RawJson;
            auto &prior = format.tools.json_argument_wire;
            if (prior && *prior != wire)
              return Fail(
                  part.source.begin,
                  "JSON arguments require one source-qualified wire encoding");
            prior = wire;
          }
          // A choice is one exact value expression; classifying its leaves
          // separately would lose the predicate's wire interpretation.
          continue;
        }
        if (!self(self, part.body) || !self(self, part.otherwise))
          return false;
      }
      return true;
    };
    if (format.tools.kind == TextToolKind::JsonEnvelope &&
        !qualify(qualify, format.tools.call_body))
      return false;
    if (format.tools.kind == TextToolKind::JsonEnvelope &&
        !format.tools.json_argument_wire)
      return Fail(offset, "JSON arguments lack a qualified source capture");
    const auto &tagged = format.tools.tagged;
    if (!tagged.restore_header.empty() &&
        (tagged.name_echoes.empty() ||
         tagged.name_echoes.front().size() + format.tools.open.size() <
             std::max(format.reasoning_open.size(),
                      format.content_entry.size()) ||
         prefix_conflict(tagged.intermediate_suffix, tagged.final_suffix)))
      return Fail(offset,
                  "message call recipients/endings lack bounded distinction");
    if (format.reasoning_open.empty() != format.reasoning_close.empty())
      return Fail(offset,
                  "reasoning output requires both source-qualified markers");
    if (format.tools.kind == TextToolKind::JsonEnvelope &&
        (format.tools.open.empty() || format.tools.close.empty() ||
         format.tools.name_field.empty() ||
         format.tools.arguments_field.empty()))
      return Fail(offset,
                  "JSON calls require nonempty envelope and member names");
    if ((format.reasoning_message &&
         (format.assistant_header.empty() || format.content_entry.empty() ||
          prefix_conflict(format.content_entry, format.reasoning_open))) ||
        prefix_conflict(format.tools.open, format.reasoning_close) ||
        (!format.reasoning_message &&
         prefix_conflict(format.tools.open, format.reasoning_open)) ||
        prefix_conflict(format.reasoning_open, format.reasoning_close))
      return Fail(offset,
                  "output marker prefixes require an unambiguous priority");
    if (format.reasoning_after_open.size() >= (1u << 24) ||
        format.reasoning_after_close.size() >= (1u << 24))
      return Fail(offset, "reasoning framing exceeds bounded stream progress");
  }
  return true;
}

bool Analysis::CheckLoopExits() {
  // The completion analyzer models each semantic repetition through its
  // footer. Early exit is currently available in the source renderer only.
  std::optional<size_t> early_exit;
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (!node.loop_exit.empty() && !early_exit)
          early_exit = node.offset;
      },
      [](const Expr &) {});
  return !early_exit ||
         Fail(*early_exit,
              "unsupported repeated semantic sequence with early loop exit");
}

bool Analysis::Fail(size_t offset, std::string message) {
  if (report_format_features_ && diagnostic_) {
    // Only paths in native format analysis reach this reporting mode.
    diagnostic_->unsupported = true;
    constexpr std::pair<std::string_view, std::string_view> tags[]{
        {"dominating literal reset", "analysis.namespace-reset"},
        {"literal namespace update", "analysis.namespace-guard"},
        {"recursive argument codec", "analysis.argument-codec"},
        {"semantic sequence", "analysis.repetition"},
        {"unsupported payload filter", "analysis.payload-filter"},
        {"append-preserving source sequence", "analysis.history-sequence"},
        {"bounded analysis budget", "analysis.route-budget"},
        {"structural capture", "analysis.capture"},
        {"non-finite", "analysis.framing"},
        {"bounded literal frame", "analysis.reasoning-frame"},
        {"literal closing boundary", "analysis.tool-close"},
        {"namespace", "analysis.namespace"},
        {"macro", "analysis.macro"},
        {"tool", "analysis.tool-envelope"},
        {"reasoning", "analysis.reasoning"},
    };
    std::string_view tag = "analysis.chat-format";
    for (const auto &[part, category] : tags) {
      if (message.find(part) != std::string::npos) {
        tag = category;
        break;
      }
    }
    jinja::AddMissingFeature(source_, offset, tag, message, *diagnostic_);
  }
  if (!failed_ && diagnostic_ && diagnostic_->message.empty()) {
    diagnostic_->offset = offset;
    diagnostic_->message = std::move(message);
    LocateDiagnostic(source_, source_name_, diagnostic_);
  }
  failed_ = true;
  return false;
}

} // namespace hrx::text::analysis::internal
