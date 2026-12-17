// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

bool Analysis::NamespaceEscapes(const Expr &expression,
                                std::string_view root) const {
  if (expression.kind == Expr::Kind::Name)
    return expression.text == root;
  for (size_t i = 0; i < expression.args.size(); ++i) {
    const bool field_base = i == 0 && (expression.kind == Expr::Kind::GetAttr ||
                                       expression.kind == Expr::Kind::GetItem);
    if (field_base && expression.args[i].kind == Expr::Kind::Name &&
        expression.args[i].text == root)
      continue;
    if (NamespaceEscapes(expression.args[i], root))
      return true;
  }
  return false;
}

bool Analysis::NamespaceEscapes(const std::vector<Node> &nodes,
                                std::string_view root) const {
  for (const auto &node : nodes) {
    if ((node.kind == Node::Kind::For && node.text == root) ||
        std::find(node.parameters.begin(), node.parameters.end(), root) !=
            node.parameters.end() ||
        NamespaceEscapes(node.expression, root) ||
        (node.predicate && NamespaceEscapes(*node.predicate, root)))
      return true;
    for (const auto &value : node.defaults)
      if (NamespaceEscapes(value, root))
        return true;
    if (NamespaceEscapes(node.body, root) ||
        NamespaceEscapes(node.otherwise, root))
      return true;
  }
  return false;
}

bool Analysis::MacroExpressionMayWrite(const Expr &expression,
                                       std::string_view field, Path &state,
                                       std::set<std::string> active) {
  if (expression.kind == Expr::Kind::Call && !expression.args.empty() &&
      expression.args[0].kind == Expr::Kind::Name &&
      macros_.count(expression.args[0].text) &&
      MacroMayWriteField(expression, field, state, active))
    return true;
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "and" || expression.text == "or")) {
    if (MacroExpressionMayWrite(expression.args[0], field, state, active))
      return true;
    if (const auto truth = Truth(Resolve(expression.args[0], state, {}));
        truth && (*truth == (expression.text == "or")))
      return false;
    return MacroExpressionMayWrite(expression.args[1], field, state, active);
  }
  if (expression.kind == Expr::Kind::Conditional &&
      expression.args.size() == 3) {
    if (MacroExpressionMayWrite(expression.args[0], field, state, active))
      return true;
    if (const auto truth = Truth(Resolve(expression.args[0], state, {})))
      return MacroExpressionMayWrite(expression.args[*truth ? 1 : 2], field,
                                     state, active);
  }
  for (const auto &argument : expression.args)
    if (MacroExpressionMayWrite(argument, field, state, active))
      return true;
  return false;
}

void Analysis::ForgetMacroAssignments(const std::vector<Node> &nodes,
                                      Path *state) {
  for (const auto &node : nodes) {
    if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
        node.text.find('.') == std::string::npos)
      state->bindings[node.text] = {Origin::Request, Name(node.text)};
    ForgetMacroAssignments(node.body, state);
    ForgetMacroAssignments(node.otherwise, state);
  }
}

bool Analysis::MacroBlockMayWrite(const std::vector<Node> &nodes,
                                  std::string_view field, Path *state,
                                  const std::set<std::string> &active) {
  for (const auto &node : nodes) {
    if (MacroExpressionMayWrite(node.expression, field, *state, active))
      return true;
    if (node.predicate &&
        MacroExpressionMayWrite(*node.predicate, field, *state, active))
      return true;
    if (node.kind == Node::Kind::Capture) {
      Path captured = *state;
      if (MacroBlockMayWrite(node.body, field, &captured, active))
        return true;
      state->bindings[node.text] = {Origin::Request, Name(node.text)};
      continue;
    }
    if (node.kind == Node::Kind::Set) {
      const auto dot = node.text.find('.');
      if (dot == std::string::npos) {
        state->bindings[node.text] = Resolve(node.expression, *state, {});
      } else if (node.text.substr(dot) == field.substr(field.find('.'))) {
        const auto root = node.text.substr(0, dot);
        const auto binding = state->bindings.find(root);
        if (binding != state->bindings.end()) {
          const auto &value = binding->second.expression;
          const bool private_namespace =
              value.kind == Expr::Kind::Call && !value.args.empty() &&
              value.args[0].kind == Expr::Kind::Name &&
              value.args[0].text == "namespace" && !macros_.count("namespace");
          if (!private_namespace)
            return true;
        } else if (namespace_roots_.count(root)) {
          // Free namespace roots may alias. Unknown effects diagnose rather
          // than selecting a history branch from stale LIVE state.
          return true;
        }
      }
    } else if (node.kind == Node::Kind::If) {
      if (const auto truth = Truth(Resolve(node.expression, *state, {}))) {
        if (MacroBlockMayWrite(*truth ? node.body : node.otherwise, field,
                               state, active))
          return true;
      } else {
        Path yes = *state, no = *state;
        if (MacroBlockMayWrite(node.body, field, &yes, active) ||
            MacroBlockMayWrite(node.otherwise, field, &no, active))
          return true;
        ForgetMacroAssignments(node.body, state);
        ForgetMacroAssignments(node.otherwise, state);
      }
    } else if (node.kind == Node::Kind::For) {
      Path repeated = *state;
      const auto comma = node.text.find(',');
      for (const auto &name :
           {node.text.substr(0, comma), comma == std::string::npos
                                            ? std::string()
                                            : node.text.substr(comma + 1)})
        if (!name.empty())
          repeated.bindings[name] = {Origin::Request, Name(name)};
      repeated.bindings["loop"] = {Origin::Request, Name("loop")};
      if (MacroBlockMayWrite(node.body, field, &repeated, active))
        return true;
      ForgetMacroAssignments(node.body, state);
    } else if (node.kind == Node::Kind::Generation) {
      if (MacroBlockMayWrite(node.body, field, state, active))
        return true;
    }
  }
  return false;
}

// Match one actual at its original evaluation point. Duplicate occupancy,
// diagnostics and defaults remain owned by each caller. The parameter count
// is the invalid-index sentinel, checked before any occupancy access.
size_t Analysis::NextMacroParameter(const Node &definition, const Expr &call,
                                    size_t argument, size_t &positional) {
  size_t parameter = positional++;
  if (argument < call.keywords.size() && !call.keywords[argument].empty())
    parameter =
        std::find(definition.parameters.begin(), definition.parameters.end(),
                  call.keywords[argument]) -
        definition.parameters.begin();
  if (parameter >= definition.parameters.size())
    return definition.parameters.size();
  return parameter;
}

bool Analysis::MacroMayWriteField(const Expr &call, std::string_view field,
                                  Path &caller, std::set<std::string> active) {
  const auto macro = macros_.find(call.args[0].text);
  if (macro == macros_.end())
    return false;
  if (!active.insert(macro->first).second)
    return true;
  const auto &definition = *macro->second;
  Path parameters;
  std::vector<bool> supplied(definition.parameters.size(), false);
  size_t positional = 0;
  for (size_t argument = 1; argument < call.args.size(); ++argument) {
    const auto parameter =
        NextMacroParameter(definition, call, argument, positional);
    if (parameter >= supplied.size() || supplied[parameter])
      return true;

    supplied[parameter] = true;
    if (MacroExpressionMayWrite(call.args[argument], field, caller, active))
      return true;
    parameters.bindings[definition.parameters[parameter]] =
        Resolve(call.args[argument], caller, {});
  }
  for (size_t parameter = 0; parameter < supplied.size(); ++parameter) {
    if (supplied[parameter])
      continue;
    const size_t first = supplied.size() - definition.defaults.size();
    if (parameter < first)
      return true;
    const auto &value = definition.defaults[parameter - first];
    if (MacroExpressionMayWrite(value, field, parameters, active))
      return true;
    parameters.bindings[definition.parameters[parameter]] =
        Resolve(value, parameters, {});
  }
  return MacroBlockMayWrite(definition.body, field, &parameters, active);
}

bool Analysis::UnsupportedMacroHistoryEffect(std::string_view field,
                                             const HistorySearch &search) {
  // Recursion alone is not a write. Namespace mutation has static dotted
  // targets; absence of this key in every macro rules out aliased writes too.
  bool has_writer = false;
  for (const auto &[name, definition] : macros_)
    jinja::VisitSyntax(
        definition->body,
        [&](const Node &node) {
          if (node.kind != Node::Kind::Set && node.kind != Node::Kind::Capture)
            return;
          const auto dot = node.text.find('.');
          if (dot != std::string::npos &&
              node.text.substr(dot) == field.substr(field.find('.')))
            has_writer = true;
        },
        [](const Expr &) {});
  if (!has_writer)
    return false;
  for (const auto *call : macro_calls_) {
    if (call->offset >= search.loop_end)
      continue;
    Path caller;
    if (MacroMayWriteField(*call, field, caller, {})) {
      Fail(
          call->offset,
          "unsupported append-sensitive macro namespace effect in history control: " +
              std::string(field));
      return true;
    }
  }
  return false;
}

// A successful native prompt render precedes generated completion. This
// narrow source theorem proves it already executed an identical pure macro:
// flag starts false; its sole true write follows that call; the final
// top-level !flag arm calls it otherwise. The exact loop/fallback placement
// additionally proves its prefix bytes already belong to the live prompt.
// Ordinary/full recipes retain the macro; only completion drops that region.
void Analysis::ProveMacroPromptPrefixes() {
  const auto meaningful = [](const std::vector<Node> &nodes) {
    std::vector<const Node *> out;
    for (const auto &n : nodes)
      if (n.kind != Node::Kind::Text || !IsFrameWhitespace(n.text))
        out.push_back(&n);
    return out;
  };
  const auto literal = [&](auto &&self, const Expr &e) -> bool {
    if (e.kind == Expr::Kind::None || e.kind == Expr::Kind::String ||
        e.kind == Expr::Kind::Boolean || e.kind == Expr::Kind::Integer ||
        e.kind == Expr::Kind::Floating)
      return true;
    return (e.kind == Expr::Kind::Dict || e.kind == Expr::Kind::List ||
            e.kind == Expr::Kind::Tuple) &&
           std::all_of(e.args.begin(), e.args.end(),
                       [&](const Expr &a) { return self(self, a); });
  };
  const auto writes = [&](std::string_view binding) {
    size_t count = 0;
    jinja::VisitSyntax(
        ast_.body,
        [&](const Node &n) {
          if ((n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture ||
               n.kind == Node::Kind::For) &&
              (n.text == binding ||
               n.text.rfind(std::string(binding) + ".", 0) == 0 ||
               (n.kind == Node::Kind::For &&
                (n.text.rfind(std::string(binding) + ",", 0) == 0 ||
                 (n.text.size() > binding.size() &&
                  n.text.compare(n.text.size() - binding.size(), binding.size(),
                                 binding) == 0 &&
                  n.text[n.text.size() - binding.size() - 1] == ',')))))
            ++count;
          if (n.kind == Node::Kind::Macro &&
              std::find(n.parameters.begin(), n.parameters.end(), binding) !=
                  n.parameters.end())
            ++count;
        },
        [](const Expr &) {});
    return count;
  };
  for (const auto &entry : macros_) {
    const auto &macro_name = entry.first;
    const auto &macro = entry.second;
    if (!macro->parameters.empty() || writes(macro_name) ||
        writes("raise_exception") || macros_.count("raise_exception") ||
        writes("namespace") || macros_.count("namespace"))
      continue;
    bool pure = true;
    std::set<std::string> locals, reads;
    jinja::VisitSyntax(
        macro->body,
        [&](const Node &n) {
          if (n.kind == Node::Kind::Set) {
            locals.insert(n.text);
            if (n.text.find('.') != std::string::npos ||
                n.text == "reasoning_effort")
              pure = false;
          } else if (n.kind != Node::Kind::Text &&
                     n.kind != Node::Kind::Output && n.kind != Node::Kind::If)
            pure = false;
        },
        [&](const Expr &e) {
          if (e.kind == Expr::Kind::Name)
            reads.insert(e.text);
          if (e.kind == Expr::Kind::GetAttr ||
              (e.kind == Expr::Kind::Call &&
               (e.args.empty() || e.args[0].kind != Expr::Kind::Name ||
                e.args[0].text != "raise_exception")))
            pure = false;
          if (e.kind == Expr::Kind::Filter && e.text != "trim" &&
              e.text != "float")
            pure = false;
        });
    for (const auto &read : reads) {
      if (locals.count(read) || read == "raise_exception")
        continue;
      if (read == "reasoning_effort") {
        pure &= writes(read) == 0;
        continue;
      }
      const Node *definition = nullptr;
      for (const auto &n : ast_.body)
        if (n.kind == Node::Kind::Set && n.text == read &&
            n.offset < macro->offset)
          definition = &n;
      pure &= definition && writes(read) == 1 &&
              literal(literal, definition->expression);
    }
    if (!pure)
      continue;
    const auto call = [&](const Node &n) {
      return n.kind == Node::Kind::Output &&
             n.expression.kind == Expr::Kind::Call &&
             n.expression.args.size() == 1 &&
             n.expression.args[0].kind == Expr::Kind::Name &&
             n.expression.args[0].text == macro_name;
    };
    for (const auto &initial : ast_.body) {
      const auto &e = initial.expression;
      if (initial.kind != Node::Kind::Set ||
          initial.text.find('.') != std::string::npos ||
          e.kind != Expr::Kind::Call || e.args.size() != 2 ||
          e.args[0].kind != Expr::Kind::Name || e.args[0].text != "namespace" ||
          e.keywords.size() != 2 || e.keywords[1].empty() ||
          e.args[1].kind != Expr::Kind::Boolean || e.args[1].text != "false" ||
          NamespaceEscapes(ast_.body, initial.text))
        continue;
      const auto flag = initial.text + "." + e.keywords[1];
      size_t roots = 0, fields = 0;
      const Node *write = nullptr;
      bool flag_safe = true;
      const auto inspect = [&](auto &&self,
                               const std::vector<Node> &nodes) -> void {
        const auto body = meaningful(nodes);
        for (size_t i = 0; i < body.size(); ++i) {
          const auto &n = *body[i];
          if (n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture ||
              n.kind == Node::Kind::For) {
            if (n.text == initial.text ||
                (n.kind == Node::Kind::For &&
                 (n.text.rfind(initial.text + ",", 0) == 0 ||
                  (n.text.size() > initial.text.size() &&
                   n.text.compare(n.text.size() - initial.text.size(),
                                  initial.text.size(), initial.text) == 0 &&
                   n.text[n.text.size() - initial.text.size() - 1] == ','))))
              ++roots;
            if (n.text == flag) {
              ++fields;
              write = &n;
              flag_safe &= n.kind == Node::Kind::Set &&
                           n.expression.kind == Expr::Kind::Boolean &&
                           n.expression.text == "true" && i > 0 &&
                           call(*body[i - 1]);
            } else if (n.text.rfind(initial.text + ".", 0) == 0)
              flag_safe = false;
          }
          self(self, n.body);
          self(self, n.otherwise);
        }
      };
      inspect(inspect, ast_.body);
      if (!flag_safe || roots != 1 || fields != 1 || !write ||
          write->offset <= initial.offset)
        continue;
      for (const auto &last : ast_.body) {
        const auto &condition = last.expression;
        const auto body = meaningful(last.body);
        if (!(last.offset > write->offset && last.kind == Node::Kind::If &&
              condition.kind == Expr::Kind::Unary && condition.text == "not" &&
              condition.args.size() == 1 && Access(condition.args[0]) == flag &&
              body.size() == 1 && call(*body[0]) && last.otherwise.empty()))
          continue;
        const auto roots = meaningful(ast_.body);
        const auto final = std::find(roots.begin(), roots.end(), &last);
        if (final == roots.begin() || final == roots.end() ||
            final + 1 != roots.end())
          continue;
        const auto &loop = **(final - 1);
        if (loop.kind != Node::Kind::For ||
            loop.expression.kind != Expr::Kind::Name ||
            loop.expression.text != "messages" || loop.predicate ||
            !loop.otherwise.empty())
          continue;
        const auto rows = meaningful(loop.body);
        for (size_t at = 0; at < rows.size(); ++at) {
          const auto &first = *rows[at];
          if (first.kind != Node::Kind::If)
            break;
          if (SoleRaise(first.body) && first.otherwise.empty())
            continue;
          const auto &guard = first.expression;
          const auto entries = meaningful(first.body);
          if (!first.otherwise.empty() || entries.size() != 2 ||
              !call(*entries[0]) || entries[1] != write ||
              !IsBinary(guard, "and") ||
              guard.args[0].kind != Expr::Kind::Unary ||
              guard.args[0].text != "not" || guard.args[0].args.size() != 1 ||
              Access(guard.args[0].args[0]) != flag)
            break;
          const auto &role = guard.args[1];
          if (role.kind != Expr::Kind::Binary || role.text != "!=" ||
              role.args.size() != 2 ||
              Access(role.args[0]) != loop.text + ".role" ||
              role.args[1].kind != Expr::Kind::String ||
              role.args[1].text == "assistant")
            break;
          size_t names = 0, calls = 0;
          jinja::VisitSyntax(
              ast_.body, [](const Node &) {},
              [&](const Expr &e) {
                if (e.kind == Expr::Kind::Name && e.text == macro_name)
                  ++names;
                if (e.kind == Expr::Kind::Call && e.args.size() == 1 &&
                    e.args[0].kind == Expr::Kind::Name &&
                    e.args[0].text == macro_name)
                  ++calls;
              });
          if (names == 2 && calls == 2)
            completion_prompt_prefixes_.push_back(
                {{first.offset, first.end},
                 Range(entries[0]->expression),
                 macro_name,
                 true});
          break;
        }
      }
    }
  }
}

bool Analysis::PrivateStringMacro(const Node &definition,
                                  const Bindings &caller,
                                  const Bindings &module) const {
  if (definition.parameters.size() != 1 || !definition.defaults.empty() ||
      definition.parameters[0] == "namespace" ||
      recursive_macros_.count(definition.text) ||
      caller.count(definition.text) || caller.count("namespace") ||
      module.count("namespace") || macros_.count("namespace"))
    return false;
  std::set<std::string> locals(definition.parameters.begin(),
                               definition.parameters.end()),
      inputs;
  CaptureInputs(definition.body, &locals, &inputs);
  for (const auto &input : inputs)
    if (input != "namespace")
      return false;
  const auto private_nodes = [&](auto &&self,
                                 const std::vector<Node> &body) -> bool {
    for (const auto &node : body) {
      if (node.kind == Node::Kind::Macro ||
          node.kind == Node::Kind::Generation ||
          ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture ||
            node.kind == Node::Kind::For) &&
           (node.text.substr(0, node.text.find_first_of(".,")) == "namespace" ||
            node.text.find(",namespace") != std::string::npos)) ||
          !self(self, node.body) || !self(self, node.otherwise))
        return false;
    }
    return true;
  };
  if (!private_nodes(private_nodes, definition.body))
    return false;
  std::vector<const Expr *> calls;
  GatherCalls(definition.body, &calls);
  return calls.empty(); // This query includes all nested user-macro calls.
}

void Analysis::CaptureInputs(const std::vector<Node> &nodes,
                             std::set<std::string> *locals,
                             std::set<std::string> *inputs) const {
  const auto read = [&](const Expr &expression,
                        const std::set<std::string> &bound) {
    std::set<std::string> names;
    References(expression, &names);
    for (const auto &name : names)
      if (!bound.count(name.substr(0, name.find('.'))))
        inputs->insert(name);
  };
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue; // Called macros retain their ordinary dependency closure.
    // Reads happen before an assignment binds its local, including x = x.
    read(node.expression, *locals);
    if (node.kind == Node::Kind::Set) {
      if (node.text.find('.') == std::string::npos)
        locals->insert(node.text);
      else {
        Expr target = Name(node.text);
        read(target, *locals);
      }
    } else if (node.kind == Node::Kind::If) {
      auto yes = *locals, no = *locals;
      CaptureInputs(node.body, &yes, inputs);
      CaptureInputs(node.otherwise, &no, inputs);
      for (auto it = yes.begin(); it != yes.end();)
        if (!no.count(*it))
          it = yes.erase(it);
        else
          ++it;
      *locals = std::move(yes);
    } else if (node.kind == Node::Kind::For) {
      auto inner = *locals;
      const auto comma = node.text.find(',');
      inner.insert(node.text.substr(0, comma));
      if (comma != std::string::npos)
        inner.insert(node.text.substr(comma + 1));
      if (node.predicate)
        read(*node.predicate, inner);
      inner.insert("loop");
      CaptureInputs(node.body, &inner, inputs);
      auto otherwise = *locals;
      CaptureInputs(node.otherwise, &otherwise, inputs);
    } else if (node.kind == Node::Kind::Capture ||
               node.kind == Node::Kind::Generation) {
      auto inner = *locals;
      CaptureInputs(node.body, &inner, inputs);
      if (node.kind == Node::Kind::Capture)
        locals->insert(node.text);
    }
  }
}

void Analysis::GatherRecursiveDependencies() {
  // Lexical direct summaries keep private locals out of module dependency
  // closure. The finite graph is also used to recognize private recursion;
  // no call is evaluated or symbolically unrolled here.
  for (const auto &[name, definition] : macros_) {
    std::set<std::string> locals(definition->parameters.begin(),
                                 definition->parameters.end());
    auto &inputs = recursive_dependencies_[name];
    CaptureInputs(definition->body, &locals, &inputs);
    recursive_body_inputs_[name] = inputs;
    GatherCalls(definition->body, &recursive_body_calls_[name]);
    for (const auto &value : definition->defaults)
      References(value, &inputs);
    for (const auto &parameter : definition->parameters)
      RemoveBindingRoot(parameter, &inputs);
  }
  for (const auto &[name, unused] : macros_) {
    std::set<std::string> pending = recursive_dependencies_[name], seen;
    while (!pending.empty()) {
      const auto input = *pending.begin();
      pending.erase(pending.begin());
      if (!seen.insert(input).second)
        continue;
      if (input == name)
        recursive_macros_.insert(name);
      if (const auto callee = recursive_dependencies_.find(input);
          callee != recursive_dependencies_.end())
        pending.insert(callee->second.begin(), callee->second.end());
    }
    recursive_dependencies_[name] = std::move(seen);
  }
  // A private acyclic wrapper can own loops and effects around its recursive
  // callee. Preserve that original expression as one qualified computation.
  bool changed;
  do {
    changed = false;
    for (const auto &[name, inputs] : recursive_dependencies_)
      if (!recursive_macros_.count(name))
        for (const auto &input : inputs)
          if (recursive_macros_.count(input)) {
            changed |= recursive_macros_.insert(name).second;
            break;
          }
  } while (changed);
}

void Analysis::GatherCalls(const Expr &expression,
                           std::vector<const Expr *> *calls) const {
  jinja::VisitSyntax(expression, [&](const Expr &value) {
    if (value.kind == Expr::Kind::Call && !value.args.empty() &&
        value.args[0].kind == Expr::Kind::Name &&
        macros_.count(value.args[0].text))
      calls->push_back(&value);
  });
}

void Analysis::GatherCalls(const std::vector<Node> &nodes,
                           std::vector<const Expr *> *calls) const {
  for (const auto &node : nodes) {
    GatherCalls(node.expression, calls);
    if (node.predicate)
      GatherCalls(*node.predicate, calls);
    GatherCalls(node.body, calls);
    GatherCalls(node.otherwise, calls);
  }
}

bool Analysis::MacroRequestInputs(const Expr &expression,
                                  std::set<std::string> *inputs) const {
  std::vector<const Expr *> pending;
  GatherCalls(expression, &pending);
  std::set<std::pair<std::string, std::vector<bool>>> seen;
  while (!pending.empty()) {
    const auto &call = *pending.back();
    pending.pop_back();
    const auto &name = call.args[0].text;
    const auto &definition = *macros_.at(name);
    std::vector<bool> supplied(definition.parameters.size(), false);
    size_t positional = 0;
    for (size_t i = 1; i < call.args.size(); ++i) {
      const auto parameter =
          NextMacroParameter(definition, call, i, positional);
      if (parameter >= supplied.size() || supplied[parameter])
        return false;

      supplied[parameter] = true;
    }
    // There are finitely many source callsites/provided masks. Reaching the
    // same pair cannot introduce another lazy default or lexical dependency.
    if (!seen.emplace(name, supplied).second)
      continue;
    auto direct = recursive_body_inputs_.at(name);
    const auto &calls = recursive_body_calls_.at(name);
    pending.insert(pending.end(), calls.begin(), calls.end());
    const auto first = supplied.size() - definition.defaults.size();
    for (size_t i = first; i < supplied.size(); ++i)
      if (!supplied[i]) {
        const auto &value = definition.defaults[i - first];
        References(value, &direct);
        GatherCalls(value, &pending);
      }
    for (const auto &input : direct) {
      const auto root = input.substr(0, input.find('.'));
      if (!macros_.count(input) &&
          std::find(definition.parameters.begin(), definition.parameters.end(),
                    root) == definition.parameters.end())
        inputs->insert(input);
    }
  }
  return true;
}

bool Analysis::RequestRecursiveCall(const Expr &call, Path &path,
                                    const Context &context,
                                    bool *unresolved_namespace) {
  if (call.kind != Expr::Kind::Call || call.args.empty() ||
      call.args[0].kind != Expr::Kind::Name ||
      !recursive_macros_.count(call.args[0].text))
    return false;
  const auto request_value = [&](const Value &value) {
    const auto parts = [&](auto &&self, const Parts &items) -> bool {
      for (const auto &part : items)
        if ((part.capture != TextCapture::Literal &&
             part.capture != TextCapture::Expression &&
             part.capture != TextCapture::Choice) ||
            Future(part.predicate) || Future(part.value_expression) ||
            Future(part.body_error) || Future(part.otherwise_error) ||
            !self(self, part.body) || !self(self, part.otherwise))
          return false;
      return true;
    };
    return value.origin == Origin::Request && !Future(value.expression) &&
           parts(parts, value.expansion);
  };
  std::set<std::string> actual_inputs;
  std::set<std::string> lexical_inputs;
  if (!MacroRequestInputs(call, &lexical_inputs))
    return false;
  bool actual_request = true;
  for (size_t i = 1; i < call.args.size(); ++i) {
    actual_request &= request_value(Resolve(call.args[i], path, context));
    References(call.args[i], &actual_inputs);
  }
  for (const auto &guard : path.guards) {
    if (Future(guard))
      actual_request = false;
    References(guard, &actual_inputs);
  }
  const auto request_inputs = [&](std::set<std::string> pending,
                                  const Bindings &bindings) {
    std::set<std::string> seen;
    while (!pending.empty()) {
      const auto input = *pending.begin();
      pending.erase(pending.begin());
      if (!seen.insert(input).second)
        continue;
      if (macros_.count(input))
        continue;
      const auto root = input.substr(0, input.find('.'));
      if (root == "messages" || message_sequences_.count(root) ||
          predicate_bindings_.count(root) || count_target_names_.count(root))
        return false;
      for (const auto &key : {input, root})
        if (const auto binding = bindings.find(key);
            binding != bindings.end()) {
          if (!request_value(binding->second))
            return false;
          References(binding->second.expression, &pending);
          if (!MacroRequestInputs(binding->second.expression, &pending))
            return false;
        }
    }
    return true;
  };
  // Walk intentionally does not replace namespace fields with speculative
  // values. Source/alias dependency closure still records writes, including
  // a future payload assigned after the module constructor.
  std::set<std::string> fields;
  for (const auto &input : lexical_inputs) {
    const auto dot = input.find('.');
    if (dot != std::string::npos &&
        namespace_roots_.count(input.substr(0, dot)))
      fields.insert(input);
  }
  const bool namespace_request =
      request_inputs(NeededClosure(std::move(fields)), path.bindings);
  if (unresolved_namespace)
    *unresolved_namespace = !namespace_request;
  return actual_request && namespace_request &&
         request_inputs(std::move(actual_inputs), path.bindings) &&
         request_inputs(lexical_inputs, path.module_bindings);
}

bool Analysis::RequestCapture(const Node &node, const Path &path,
                              const Context &context) {
  if (!context.request_capture || *context.request_capture != node.offset)
    return false;
  const auto has_loop = [&](auto &&self,
                            const std::vector<Node> &nodes) -> bool {
    for (const auto &child : nodes)
      if (child.kind == Node::Kind::For || self(self, child.body) ||
          self(self, child.otherwise))
        return true;
    return false;
  };
  bool buffered_loop = has_loop(has_loop, node.body);
  // Capture locals must not pick up same-spelled producers in later message
  // loops. Only their source-ordered external inputs enter global closure.
  std::set<std::string> locals, inputs;
  CaptureInputs(node.body, &locals, &inputs);
  std::vector<const Expr *> calls;
  GatherCalls(node.body, &calls);
  for (const auto *call : calls) {
    const auto &name = call->args[0].text;
    buffered_loop |= recursive_macros_.count(name) ||
                     has_loop(has_loop, macros_.at(name)->body);
    if (!MacroRequestInputs(*call, &inputs))
      return false;
  }
  for (const auto &[name, unused] : macros_)
    inputs.erase(name);
  for (const auto &guard : path.guards)
    References(guard, &inputs);
  const auto dependencies = NeededClosure(std::move(inputs));
  const auto request_parts = [&](auto &&self, const Parts &parts) -> bool {
    for (const auto &part : parts)
      if ((part.capture != TextCapture::Literal &&
           part.capture != TextCapture::Expression &&
           part.capture != TextCapture::Choice) ||
          Future(part.predicate) || Future(part.value_expression) ||
          Future(part.body_error) || Future(part.otherwise_error) ||
          Future(part.body_error_statements) ||
          Future(part.otherwise_error_statements) || !self(self, part.body) ||
          !self(self, part.otherwise))
        return false;
    return true;
  };
  for (const auto &name : dependencies) {
    const auto root = name.substr(0, name.find('.'));
    if (root == "messages" || message_sequences_.count(root) ||
        predicate_bindings_.count(root) || count_target_names_.count(root))
      return false;
    if (const auto macro = macros_.find(name); macro != macros_.end())
      buffered_loop |= has_loop(has_loop, macro->second->body) ||
                       recursive_macros_.count(name);
    for (const auto &key : {name, root}) {
      const auto binding = path.bindings.find(key);
      if (binding == path.bindings.end())
        continue;
      const auto &value = binding->second;
      if (value.origin != Origin::Request || Future(value.expression) ||
          !request_parts(request_parts, value.expansion))
        return false;
    }
  }
  // Keep the existing literal and semantic expansion paths where no private
  // repetition needs opacity. A Request label alone never grants this path.
  return buffered_loop;
}

// This first-emission proof is deliberately lexical. It recognizes a fresh
// pending flag, one original message loop and its immediate fallback, rather
// than treating arbitrary request-origin text as an immutable prompt prefix.
bool Analysis::PrefixExpressionStable(const Expr &expression,
                                      const std::set<std::string> &forbidden,
                                      std::set<std::string> *active) const {
  if (expression.kind == Expr::Kind::Name && forbidden.count(expression.text))
    return false;
  if (expression.kind == Expr::Kind::Call && !expression.args.empty() &&
      expression.args.front().kind == Expr::Kind::Name) {
    const auto &name = expression.args.front().text;
    if (name == "namespace")
      return false;
    if (const auto found = macros_.find(name); found != macros_.end()) {
      if (!active->insert(name).second)
        return false;
      const auto &macro = *found->second;
      bool stable = PrefixNodesStable(macro.body, forbidden, active);
      for (const auto &value : macro.defaults)
        stable &= PrefixExpressionStable(value, forbidden, active);
      active->erase(name);
      if (!stable)
        return false;
    }
  }
  for (const auto &arg : expression.args)
    if (!PrefixExpressionStable(arg, forbidden, active))
      return false;
  return true;
}

bool Analysis::PrefixNodesStable(const std::vector<Node> &nodes,
                                 const std::set<std::string> &forbidden,
                                 std::set<std::string> *active) const {
  for (const auto &node : nodes) {
    // No namespace writes/escapes or shadowing of a proof identity. Ordinary
    // local call/argument bindings remain normal original source operations.
    if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture ||
         node.kind == Node::Kind::For) &&
        (node.text.find('.') != std::string::npos ||
         forbidden.count(node.text)))
      return false;
    if (node.kind == Node::Kind::Macro || node.kind == Node::Kind::Generation ||
        !PrefixExpressionStable(node.expression, forbidden, active) ||
        (node.predicate &&
         !PrefixExpressionStable(*node.predicate, forbidden, active)) ||
        !PrefixNodesStable(node.body, forbidden, active) ||
        !PrefixNodesStable(node.otherwise, forbidden, active))
      return false;
  }
  return true;
}

void Analysis::ProvePromptPrefix() {
  const auto &nodes = ast_.body;
  size_t start = 0;
  while (start < nodes.size() && nodes[start].kind == Node::Kind::Macro)
    ++start;
  // Direct root siblings establish dominance without moving computations
  // out of an original conditional, capture or generation scope.
  if (nodes.size() != start + 5)
    return;
  const auto &capture = nodes[start], &initial = nodes[start + 1],
             &loop = nodes[start + 2], &fallback = nodes[start + 3],
             &generation = nodes[start + 4];
  const std::set<std::string> controls{"messages", "add_generation_prompt",
                                       "loop"};
  if (capture.kind != Node::Kind::Capture || controls.count(capture.text) ||
      controls.count(initial.text) ||
      !opaque_request_captures_.count(capture.offset) ||
      initial.kind != Node::Kind::Set ||
      initial.expression.kind != Expr::Kind::Call ||
      initial.expression.args.size() != 2 ||
      initial.expression.keywords.size() != 2 ||
      initial.expression.args[0].kind != Expr::Kind::Name ||
      initial.expression.args[0].text != "namespace" ||
      initial.expression.args[1].kind != Expr::Kind::Boolean ||
      initial.expression.args[1].text != "true" ||
      initial.expression.keywords[1].empty() ||
      initial.text.find('.') != std::string::npos ||
      initial.text == capture.text || loop.kind != Node::Kind::For ||
      loop.expression.kind != Expr::Kind::Name ||
      loop.expression.text != "messages" || loop.predicate ||
      !loop.otherwise.empty() || loop.body.empty() ||
      fallback.kind != Node::Kind::If || !fallback.otherwise.empty() ||
      fallback.body.size() != 1 || generation.kind != Node::Kind::If ||
      generation.expression.kind != Expr::Kind::Name ||
      generation.expression.text != "add_generation_prompt" ||
      !generation.otherwise.empty())
    return;
  const auto pending = initial.text + "." + initial.expression.keywords[1];
  const auto &first = loop.body.front();
  if (first.kind != Node::Kind::If || !first.otherwise.empty() ||
      first.body.size() != 2 || first.expression.kind != Expr::Kind::Binary ||
      first.expression.text != "and" || first.expression.args.size() != 2 ||
      Access(first.expression.args[0]) != pending ||
      Access(fallback.expression) != pending)
    return;
  const auto &role = first.expression.args[1];
  if (role.kind != Expr::Kind::Binary || role.text != "!=" ||
      role.args.size() != 2 || Access(role.args[0]) != loop.text + ".role" ||
      role.args[1].kind != Expr::Kind::String ||
      role.args[1].text == "assistant")
    return;
  const auto is_emission = [&](const Node &node) {
    return node.kind == Node::Kind::Output &&
           node.expression.kind == Expr::Kind::Name &&
           node.expression.text == capture.text;
  };
  const auto &clear = first.body[1];
  if (!is_emission(first.body[0]) || !is_emission(fallback.body[0]) ||
      clear.kind != Node::Kind::Set || clear.text != pending ||
      clear.expression.kind != Expr::Kind::Boolean ||
      clear.expression.text != "false")
    return;
  std::set<std::string> forbidden{initial.text, capture.text, "messages",
                                  "add_generation_prompt", "loop"};
  std::set<std::string> active;
  if (forbidden.count(loop.text) || loop.text.find(',') != std::string::npos ||
      !PrefixNodesStable(capture.body, forbidden, &active))
    return;
  const std::vector<Node> body(loop.body.begin() + 1, loop.body.end());
  if (!PrefixNodesStable(body, forbidden, &active))
    return;
  for (const auto &node : generation.body)
    if (node.kind != Node::Kind::Text &&
        !(node.kind == Node::Kind::Output &&
          node.expression.kind == Expr::Kind::String))
      return;
  completion_prompt_prefixes_.push_back({{first.offset, first.end},
                                         Range(first.body[0].expression),
                                         capture.text});
}

} // namespace hrx::text::analysis::internal
