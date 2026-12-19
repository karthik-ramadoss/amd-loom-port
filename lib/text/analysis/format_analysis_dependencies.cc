// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"
#include "lib/text/analysis/syntax_queries.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {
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

void Analysis::PartReferences(const Parts &parts, std::set<std::string> *out,
                              std::vector<SourceRange> *evidence) const {
  for (const auto &part : parts) {
    References(part.predicate, out);
    References(part.value_expression, out);
    References(part.body_error, out);
    References(part.otherwise_error, out);
    NodeReferences(part.body_error_statements.body, out);
    NodeReferences(part.otherwise_error_statements.body, out);
    PartReferences(part.body, out, evidence);
    PartReferences(part.otherwise, out, evidence);
    if (evidence)
      evidence->push_back(part.source);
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
              syntax::IsNamespaceCall(value) && !macros_.count("namespace"))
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
      if (syntax::IsNamespaceCall(node.expression)) {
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
    return field != needed.end() && syntax::IsBindingField(*field, name);
  }
  return false;
}

} // namespace hrx::text::analysis::internal
