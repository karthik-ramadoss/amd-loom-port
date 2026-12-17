// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/ast_tools.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>

namespace hrx::jinja::internal {

// Prove the actual AST has no observable main text. Captures and macros
// own independent string frames; direct lowerer callers receive the same
// conservative check as analyzed products. Even whitespace keeps text mode.

bool Lowering::NativeOutput(const std::vector<Node> &nodes, bool pairs) {
  for (const auto &node : nodes) {
    switch (node.kind) {
    case Node::Kind::Text:
      if (!node.text.empty())
        return false;
      break;
    case Node::Kind::Output: {
      const auto &expr = node.expression;
      const bool raises = expr.kind == Expr::Kind::Call && !expr.args.empty() &&
                          expr.args[0].kind == Expr::Kind::Name &&
                          expr.args[0].text == "raise_exception";
      if (raises)
        break;
      if (!pairs || expr.kind != Expr::Kind::List || expr.args.size() != 2)
        return false;
      for (const auto &value : expr.args) {
        int64_t scalar = 0;
        const auto parsed = std::from_chars(
            value.text.data(), value.text.data() + value.text.size(), scalar);
        if (value.kind != Expr::Kind::Integer || parsed.ec != std::errc{} ||
            parsed.ptr != value.text.data() + value.text.size())
          return false;
      }
      break;
    }
    case Node::Kind::If:
    case Node::Kind::Generation:
      if (!NativeOutput(node.body, pairs) ||
          !NativeOutput(node.otherwise, pairs))
        return false;
      break;
    case Node::Kind::For:
      if (!NativeOutput(node.body, false) ||
          !NativeOutput(node.otherwise, false))
        return false;
      break;
    case Node::Kind::Set:
    case Node::Kind::Capture:
    case Node::Kind::Macro:
      break;
    }
  }
  return true;
}

bool Lowering::TextOutput(const State &state) {
  return state.output_role == OutputRole::Text;
}

void Lowering::OutputValues(const State &state, std::vector<ValueId> *values,
                            std::vector<std::string> *types) {
  if (TextOutput(state)) {
    values->push_back(state.output.buffer);
    values->push_back(state.output.used);
    types->push_back("buffer");
    types->push_back("offset");
  }
}

void Lowering::EmitYield(const std::vector<ValueId> &values,
                         const std::vector<std::string> &types) {
  if (values.empty())
    Line("scf.yield");
  else
    Line("scf.yield " + Join(values) + " : " + Join(types));
}

void Lowering::SetOutput(State &state, BufferBuilder output) {
  state.output = std::move(output);
  state.output_pieces.clear();
  state.queued_extent = {};
}

BufferBuilder Lowering::EmptyBuffer() {
  const auto zero = Fresh();
  Line(zero + " = index.constant 0 : offset");
  return {Literal(""), zero};
}

void Lowering::StartOutput(State &state) {
  state.output_role = OutputRole::Text;
  SetOutput(state, EmptyBuffer());
}

ValueId Lowering::OffsetAsI64(ValueId offset) {
  const auto result = Fresh();
  Line(result + " = index.cast " + offset + " : offset to i64");
  return result;
}

ValueId Lowering::BufferLength(ValueId buffer) {
  const auto length = Fresh();
  Line(length + " = buffer.length " + buffer);
  return OffsetAsI64(length);
}

BufferBuilder Lowering::BufferCall(const std::string &name,
                                   const std::vector<ValueId> &arguments,
                                   const std::vector<std::string> &types) {
  Declare(name, types, {"buffer", "offset"});
  BufferBuilder result{Fresh(), Fresh()};
  Line(result.buffer + ", " + result.used + " = func.call " + SymbolRef{name} +
       "(" + Join(arguments) + ") : (" + Join(types) + ") -> (buffer, offset)");
  return result;
}

BufferBuilder Lowering::AppendBuffer(const BufferBuilder &output,
                                     ValueId piece) {
  return BufferCall("jinja.buf_append", {output.buffer, output.used, piece},
                    {"buffer", "offset", "buffer"});
}

ValueId Lowering::FinishBuffer(const BufferBuilder &output) {
  return Call("jinja.buf_finish", {output.buffer, output.used},
              {"buffer", "offset"}, "buffer");
}

void Lowering::FlushOutput(State &state) {
  if (state.output_pieces.empty())
    return;
  if (state.output_pieces.size() == 1) {
    SetOutput(state, AppendBuffer(state.output, state.output_pieces.front()));
    return;
  }
  std::vector<ValueId> arguments{state.output.buffer, state.output.used,
                                 state.queued_extent};
  arguments.insert(arguments.end(), state.output_pieces.begin(),
                   state.output_pieces.end());
  while (arguments.size() < 10)
    arguments.push_back(Literal(""));
  SetOutput(state,
            BufferCall("jinja.buf_append8", arguments,
                       {"buffer", "offset", "i64", "buffer", "buffer", "buffer",
                        "buffer", "buffer", "buffer", "buffer"}));
}

void Lowering::AppendOutput(State &state, ValueId piece) {
  if (state.output_pieces.empty())
    state.queued_extent = OffsetAsI64(state.output.used);
  // The extent of each addition must be checked before evaluating the next
  // source expression, including text that a selector eventually discards.
  state.queued_extent =
      Call("jinja.concat_extent", {state.queued_extent, BufferLength(piece)},
           {"i64", "i64"}, "i64");
  state.output_pieces.push_back(piece);
  if (state.output_pieces.size() == 7)
    FlushOutput(state);
}

State Lowering::NamespaceSubset(const State &state,
                                const std::set<size_t> &ids) {
  State selected;
  for (const auto id : ids)
    selected.namespaces[id] = state.namespaces.at(id);
  return selected;
}

bool Lowering::Constructor(const Node &node) {
  return node.kind == Node::Kind::Set &&
         node.expression.kind == Expr::Kind::Call &&
         !node.expression.args.empty() &&
         node.expression.args[0].kind == Expr::Kind::Name &&
         node.expression.args[0].text == "namespace";
}

size_t Lowering::NamespaceId(const Node &node) const {
  return namespace_ids_.at(&node);
}

void Lowering::GatherNamespaceIds(const std::vector<Node> &nodes) {
  for (const auto &node : nodes) {
    if (Constructor(node)) {
      const auto id = namespace_nodes_.size();
      namespace_ids_.emplace(&node, id);
      namespace_nodes_.push_back(&node);
      auto &fields = namespace_fields_[id];
      for (size_t i = 1; i < node.expression.args.size(); ++i)
        if (const auto field = KeywordAt(node.expression, i); !field.empty())
          fields.emplace(field);
    }
    GatherNamespaceIds(node.body);
    GatherNamespaceIds(node.otherwise);
  }
}

void Lowering::GatherNamespaceFields(const std::vector<Node> &nodes) {
  using BindingIds = std::map<std::string, std::set<size_t>>;
  const auto prebind = [&](const auto &self, const std::vector<Node> &body,
                           BindingIds &bindings) -> void {
    for (const auto &node : body) {
      if (Constructor(node) && !closed_region_constructors_.count(&node))
        bindings[node.text].insert(NamespaceId(node));
      if (node.kind == Node::Kind::If) {
        self(self, node.body, bindings);
        self(self, node.otherwise, bindings);
      }
    }
  };
  const auto visit = [&](const auto &self, const std::vector<Node> &body,
                         BindingIds &bindings) -> void {
    for (const auto &node : body) {
      switch (node.kind) {
      case Node::Kind::Set: {
        const auto dot = node.text.find('.');
        if (Constructor(node)) {
          bindings[node.text] = {NamespaceId(node)};
        } else if (dot != std::string::npos) {
          const auto target = bindings.find(node.text.substr(0, dot));
          if (target != bindings.end()) {
            namespace_field_writes_[&node] = target->second;
            for (const auto id : target->second)
              namespace_fields_.at(id).insert(node.text.substr(dot + 1));
          }
        } else if (node.expression.kind == Expr::Kind::Name) {
          if (const auto alias = bindings.find(node.expression.text);
              alias != bindings.end())
            bindings[node.text] = alias->second;
        }
        break;
      }
      case Node::Kind::If: {
        prebind(prebind, node.body, bindings);
        prebind(prebind, node.otherwise, bindings);
        auto yes = bindings, no = bindings;
        self(self, node.body, yes);
        self(self, node.otherwise, no);
        if (const auto closed = closed_region_roots_.find(&node);
            closed != closed_region_roots_.end()) {
          for (const auto &root : closed->second.first)
            yes[root] = bindings[root];
          for (const auto &root : closed->second.second)
            no[root] = bindings[root];
        }
        // Distinct identities at a join are diagnosed during lowering.
        // Collect all candidates so the analysis does not depend on arm order.
        bindings = std::move(yes);
        for (const auto &[name, ids] : no)
          bindings[name].insert(ids.begin(), ids.end());
        break;
      }
      case Node::Kind::For: {
        auto iteration = bindings;
        const auto comma = node.text.find(',');
        iteration.erase(node.text.substr(0, comma));
        if (comma != std::string::npos)
          iteration.erase(node.text.substr(comma + 1));
        // A filtered loop lowers its accepted body as a branch.
        if (node.predicate)
          prebind(prebind, node.body, iteration);
        self(self, node.body, iteration);
        auto otherwise = bindings;
        self(self, node.otherwise, otherwise);
        break;
      }
      case Node::Kind::Capture:
      case Node::Kind::Generation: {
        auto inner = bindings;
        self(self, node.body, inner);
        break;
      }
      case Node::Kind::Macro:
      case Node::Kind::Text:
      case Node::Kind::Output:
        break;
      }
    }
  };
  BindingIds module;
  visit(visit, nodes, module);
  for (const auto &[name, macro] : macros_) {
    BindingIds local;
    for (const auto &[binding, id] : module_bindings_)
      local[binding].insert(id);
    for (const auto &parameter : macro->parameters)
      local.erase(parameter);
    for (const auto &root : macro_captures_.at(name).closed_local_roots)
      local.erase(root);
    visit(visit, macro->body, local);
  }
}

void Lowering::Prebind(const std::vector<Node> &nodes, State &state) {
  for (const auto &node : nodes) {
    if (Constructor(node) && !closed_region_constructors_.count(&node)) {
      const auto existing = state.bindings.find(node.text);
      if (existing != state.bindings.end() &&
          existing->second != NamespaceId(node)) {
        Fail(node.offset,
             "conditional namespace rebinding has ambiguous identity");
        continue;
      }
      if (!state.locals.count(node.text))
        state.locals[node.text] = Name(node.text, state, node.offset, false);
      state.bindings[node.text] = NamespaceId(node);
    }
    if (node.kind == Node::Kind::If) {
      Prebind(node.body, state);
      Prebind(node.otherwise, state);
    }
  }
}

void Lowering::ResetLoopNamespaces(const std::vector<Node> &nodes,
                                   State &state) {
  for (const auto &node : nodes) {
    if (Constructor(node)) {
      auto &object = state.namespaces.at(NamespaceId(node));
      object.present = Bool(false);
      object.known_present = 0;
      object.may_read_external_fallback = true;
      for (auto &[field, value] : object.fields)
        value = Undefined();
    }
    ResetLoopNamespaces(node.body, state);
    ResetLoopNamespaces(node.otherwise, state);
  }
}

// The same finite flatten/merge seam is used by statement and lazy expression
// branches, and is available for later macro calls that mutate namespaces.

void Lowering::NamespaceValues(const State &state, std::vector<ValueId> *values,
                               std::vector<std::string> *types) {
  for (const auto &[id, object] : state.namespaces) {
    values->push_back(object.present);
    types->push_back("i1");
    for (const auto &[field, value] : object.fields) {
      values->push_back(Data(value));
      values->push_back(value.kind);
      types->push_back("buffer");
      types->push_back("i64");
    }
  }
}

State Lowering::NamespaceResults(const State &state,
                                 std::vector<ValueId> *values,
                                 std::vector<std::string> *types) {
  State result = state;
  for (auto &[id, object] : result.namespaces) {
    object.present = Fresh();
    object.known_present = -1;
    for (auto &[field, value] : object.fields)
      value = {Fresh(), Fresh(), KnownKind::Unknown, value.tuple_data};
  }
  NamespaceValues(result, values, types);
  return result;
}

std::set<size_t> Lowering::ChangedNamespaces(const State &incoming,
                                             const State &yes,
                                             const State &no) {
  const auto same_value = [](const Value &a, const Value &b) {
    return a.data == b.data && a.kind == b.kind && a.known == b.known &&
           a.tuple_data == b.tuple_data &&
           a.native_integer == b.native_integer &&
           a.native_predicate == b.native_predicate &&
           a.parsed_members == b.parsed_members &&
           a.parsed_count == b.parsed_count &&
           a.native_integer_present == b.native_integer_present;
  };
  const auto same = [&](const State::Namespace &a, const State::Namespace &b) {
    if (a.present != b.present || a.known_present != b.known_present ||
        a.may_read_external_fallback != b.may_read_external_fallback ||
        a.fields.size() != b.fields.size())
      return false;
    for (const auto &[field, value] : a.fields) {
      const auto found = b.fields.find(field);
      if (found == b.fields.end() || !same_value(value, found->second))
        return false;
    }
    return true;
  };
  std::set<size_t> changed;
  // Constructors and macro activation slots have already been allocated.
  // Compare complete descriptors, not inferred value equality: any changed
  // SSA/provenance/presence fact conservatively carries the entire identity.
  for (const auto &[id, object] : incoming.namespaces)
    if (!same(object, yes.namespaces.at(id)) ||
        !same(object, no.namespaces.at(id)))
      changed.insert(id);
  return changed;
}

void Lowering::MergeNamespaces(State &state, State result, const State &yes,
                               const State &no) {
  for (auto &[id, object] : result.namespaces) {
    const auto &a = yes.namespaces.at(id), &b = no.namespaces.at(id);
    object.known_present =
        a.known_present == b.known_present ? a.known_present : -1;
    object.may_read_external_fallback =
        a.may_read_external_fallback || b.may_read_external_fallback;
    for (auto &[field, value] : object.fields) {
      value.known = MergeKind(a.fields.at(field), b.fields.at(field));
      value.tuple_data =
          a.fields.at(field).tuple_data || b.fields.at(field).tuple_data;
    }
    state.namespaces[id] = std::move(object);
  }
}

void Lowering::Assigned(const std::vector<Node> &nodes,
                        std::set<std::string> *names) {
  for (const auto &node : nodes) {
    if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
        node.text.find('.') == std::string::npos && !Constructor(node))
      names->insert(node.text);
    if (node.kind == Node::Kind::If) {
      Assigned(node.body, names);
      Assigned(node.otherwise, names);
    }
  }
}

void Lowering::EmitIf(const Node &node, State &state) {
  const auto condition = Condition(node.expression, state);
  EmitIf(node, node.otherwise, condition, state);
}

void Lowering::EmitIf(const Node &node, const std::vector<Node> &otherwise,
                      ValueId condition, State &state) {
  FlushOutput(state);
  Prebind(node.body, state);
  Prebind(otherwise, state);
  std::set<std::string> names;
  Assigned(node.body, &names);
  Assigned(otherwise, &names);
  for (auto it = names.begin(); it != names.end();)
    if (state.bindings.count(*it))
      it = names.erase(it);
    else
      ++it;
  for (const auto &name : names)
    if (!state.locals.count(name))
      state.locals[name] = Name(name, state, node.offset, false);
  State yes = state, no = state;
  const auto choice = ConstantBool(condition);
  auto yes_body =
      CaptureBranch([&] { EmitNodes(node.body, yes); }, !choice || *choice);
  auto no_body =
      CaptureBranch([&] { EmitNodes(otherwise, no); }, !choice || !*choice);
  if (failed_)
    return;
  if (const auto regions = closed_region_roots_.find(&node);
      regions != closed_region_roots_.end()) {
    const auto restore = [&](State &branch,
                             const std::set<std::string> &roots) {
      for (const auto &root : roots) {
        const auto incoming = state.bindings.find(root);
        if (incoming == state.bindings.end())
          branch.bindings.erase(root);
        else
          branch.bindings[root] = incoming->second;
      }
    };
    restore(yes, regions->second.first);
    restore(no, regions->second.second);
  }
  if (yes.bindings != no.bindings) {
    Fail(node.offset, "conditional namespace aliases have ambiguous identity");
    return;
  }
  if (choice) {
    // Keep the selected source values, while retaining tuple provenance from
    // both arms for the same compile-time domain checks as dynamic branches.
    auto &chosen = *choice ? yes : no;
    for (const auto &name : names) {
      auto value = chosen.locals.at(name);
      value.tuple_data =
          yes.locals.at(name).tuple_data || no.locals.at(name).tuple_data;
      state.locals[name] = value;
      if (state.module_frame)
        state.module_locals[name] = value;
    }
    state.output = chosen.output;
    state.output_pieces = std::move(chosen.output_pieces);
    state.queued_extent = chosen.queued_extent;
    state.pair_first = chosen.pair_first;
    state.pair_second = chosen.pair_second;
    state.pair_count = chosen.pair_count;
    state.bindings = std::move(chosen.bindings);
    state.namespaces = std::move(chosen.namespaces);
    body_->Append(*choice ? std::move(yes_body) : std::move(no_body));
    return;
  }
  std::vector<ValueId> outputs;
  std::vector<std::string> types;
  if (TextOutput(state)) {
    outputs.push_back(Fresh());
    outputs.push_back(Fresh());
    types.push_back("buffer");
    types.push_back("offset");
  }
  std::map<std::string, Value> results;
  for (const auto &name : names) {
    const auto &a = yes.locals.at(name), &b = no.locals.at(name);
    Value result;
    if (a.known == KnownKind::Integer && b.known == KnownKind::Integer &&
        !a.native_integer.empty() && !b.native_integer.empty() &&
        a.native_integer_present.empty() && b.native_integer_present.empty()) {
      result.native_integer = Fresh();
      outputs.push_back(result.native_integer);
      types.push_back("i64");
    } else if (a.known == KnownKind::Boolean && b.known == KnownKind::Boolean &&
               !a.native_predicate.empty() && !b.native_predicate.empty()) {
      result.native_predicate = Fresh();
      outputs.push_back(result.native_predicate);
      types.push_back("i1");
    } else {
      result.data = Fresh();
      result.kind = Fresh();
      outputs.push_back(result.data);
      outputs.push_back(result.kind);
      types.push_back("buffer");
      types.push_back("i64");
    }
    results.emplace(name, result);
  }
  const bool pair_output = PairOutput(state);
  const auto pair_begin = outputs.size();
  if (pair_output)
    for (int i = 0; i != 3; ++i) {
      outputs.push_back(Fresh());
      types.push_back("i64");
    }
  const auto changed = ChangedNamespaces(state, yes, no);
  const auto advanced = ChangedLoopProgress(state, yes, no);
  auto merged =
      NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
  const auto progress =
      LoopProgressResults(state.loop_progress, advanced, &outputs, &types);
  {
    ScopedValue current(body_, &yes_body);
    ScopedValue boxes(integer_boxes_, integer_boxes_);
    Yield(yes, results, types, changed, advanced);
  }
  {
    ScopedValue current(body_, &no_body);
    ScopedValue boxes(integer_boxes_, integer_boxes_);
    Yield(no, results, types, changed, advanced);
  }
  body_->Emit(IfRegion{condition, Bindings(outputs, types), std::move(yes_body),
                       std::move(no_body)});
  if (TextOutput(state))
    SetOutput(state, {outputs[0], outputs[1]});
  if (pair_output) {
    state.pair_first = outputs[pair_begin];
    state.pair_second = outputs[pair_begin + 1];
    state.pair_count = outputs[pair_begin + 2];
  }
  state.bindings = yes.bindings;
  MergeNamespaces(state, std::move(merged), yes, no);
  MergeLoopProgress(state, progress);
  for (auto &[name, result] : results) {
    if (!result.native_integer.empty())
      result = Integer(result.native_integer);
    else if (!result.native_predicate.empty())
      result = Boolean(result.native_predicate);
    result.known = MergeKind(yes.locals.at(name), no.locals.at(name));
    result.tuple_data =
        yes.locals.at(name).tuple_data || no.locals.at(name).tuple_data;
    for (const auto *branch : {&yes, &no}) {
      const auto &incoming = branch->locals.at(name);
      const auto external = external_values_.find(
          incoming.data.empty() ? incoming.native_integer : incoming.data);
      if (external != external_values_.end())
        external_values_[result.data.empty() ? result.native_integer
                                             : result.data] = external->second;
    }
    state.locals[name] = result;
    if (state.module_frame)
      state.module_locals[name] = result;
  }
}

void Lowering::Yield(State &state, const std::map<std::string, Value> &locals,
                     const std::vector<std::string> &types,
                     const std::set<size_t> &changed,
                     const std::set<size_t> &advanced) {
  FlushOutput(state);
  std::vector<ValueId> values;
  std::vector<std::string> output_types;
  OutputValues(state, &values, &output_types);
  for (const auto &[name, result] : locals) {
    const auto &value = state.locals.at(name);
    if (!result.native_integer.empty())
      values.push_back(value.native_integer);
    else if (!result.native_predicate.empty())
      values.push_back(value.native_predicate);
    else {
      values.push_back(Data(value));
      values.push_back(value.kind);
    }
  }
  if (PairOutput(state)) {
    values.push_back(state.pair_first);
    values.push_back(state.pair_second);
    values.push_back(state.pair_count);
  }
  std::vector<std::string> namespace_types;
  NamespaceValues(NamespaceSubset(state, changed), &values, &namespace_types);
  LoopProgressValues(state.loop_progress, advanced, &values, &namespace_types);
  EmitYield(values, types);
}

std::set<size_t> Lowering::LoopMutations(const Node &node,
                                         const State &state) const {
  std::set<size_t> mutations;
  const auto inspect_expression = [&](const Expr &expr) {
    if (expr.kind != Expr::Kind::Call || expr.args.empty() ||
        expr.args.front().kind != Expr::Kind::Name)
      return;
    if (const auto macro = macro_captures_.find(expr.args.front().text);
        macro != macro_captures_.end())
      mutations.insert(macro->second.effects.begin(),
                       macro->second.effects.end());
  };
  VisitSyntax(
      node.body,
      [&](const Node &statement) {
        // ResetLoopNamespaces visits the same constructors, even on an
        // untaken path. Their presence belongs to the iteration.
        if (Constructor(statement))
          mutations.insert(NamespaceId(statement));
        if (statement.kind != Node::Kind::Set ||
            statement.text.find('.') == std::string::npos)
          return;
        if (const auto writes = namespace_field_writes_.find(&statement);
            writes != namespace_field_writes_.end()) {
          mutations.insert(writes->second.begin(), writes->second.end());
        } else {
          // Unresolved aliases keep the conservative header shape.
          for (const auto &[id, object] : state.namespaces)
            mutations.insert(id);
        }
      },
      inspect_expression);
  if (node.predicate)
    VisitSyntax(*node.predicate, inspect_expression);
  // Looking ahead on an enclosing filtered loop can run its predicate
  // inside this loop, including effects in a nested predicate or else arm.
  for (const auto &loop : frame_.loops)
    if (loop.filter_scope && loop.filter_scope->node.predicate)
      VisitSyntax(*loop.filter_scope->node.predicate, inspect_expression);
  return mutations;
}

std::set<size_t> Lowering::ChangedLoopProgress(const State &incoming,
                                               const State &yes,
                                               const State &no) {
  std::set<size_t> changed;
  for (const auto &[id, value] : incoming.loop_progress)
    if (!(value == yes.loop_progress.at(id)) ||
        !(value == no.loop_progress.at(id)))
      changed.insert(id);
  return changed;
}

void Lowering::LoopProgressValues(const LoopProgressMap &progress,
                                  const std::set<size_t> &ids,
                                  std::vector<ValueId> *values,
                                  std::vector<std::string> *types) {
  for (const auto id : ids) {
    const auto &entry = progress.at(id);
    if (!entry.cursor.empty()) {
      values->insert(values->end(), {entry.cursor, entry.pending.buffer,
                                     entry.pending.used, entry.head});
      types->insert(types->end(), {"i64", "buffer", "offset", "offset"});
    }
    if (!entry.rows.buffer.empty()) {
      values->insert(values->end(), {entry.rows.buffer, entry.rows.used});
      types->insert(types->end(), {"buffer", "offset"});
    }
    for (const auto &seen : entry.seen_keys) {
      values->insert(values->end(), {seen.table, seen.keys.buffer,
                                     seen.keys.used, seen.count});
      types->insert(types->end(), {"buffer", "buffer", "offset", "i64"});
    }
  }
}

LoopProgressMap Lowering::LoopProgressResults(const LoopProgressMap &layout,
                                              const std::set<size_t> &ids,
                                              std::vector<ValueId> *values,
                                              std::vector<std::string> *types) {
  LoopProgressMap result;
  for (const auto id : ids) {
    auto &entry = result[id];
    const auto &shape = layout.at(id);
    if (!shape.cursor.empty())
      entry = {Fresh(), {Fresh(), Fresh()}, Fresh()};
    if (!shape.rows.buffer.empty())
      entry.rows = {Fresh(), Fresh()};
    for (size_t i = 0; i < shape.seen_keys.size(); ++i)
      entry.seen_keys.push_back({Fresh(), {Fresh(), Fresh()}, Fresh()});
  }
  LoopProgressValues(result, ids, values, types);
  return result;
}

void Lowering::MergeLoopProgress(State &state, const LoopProgressMap &results) {
  for (const auto &[id, value] : results)
    state.loop_progress.at(id) = value;
}

void Lowering::LoopProgressHeader(const LoopProgressMap &incoming,
                                  const LoopProgressMap &initial,
                                  const std::set<size_t> &carried,
                                  std::vector<LoopArgument> *header) {
  for (const auto &[id, value] : incoming) {
    const auto &start = initial.at(id);
    const bool keep = carried.count(id) != 0;
    if (!value.cursor.empty())
      header->insert(
          header->end(),
          {{value.cursor, start.cursor, "i64", keep},
           {value.pending.buffer, start.pending.buffer, "buffer", keep},
           {value.pending.used, start.pending.used, "offset", keep},
           {value.head, start.head, "offset", keep}});
    if (!value.rows.buffer.empty())
      header->insert(header->end(),
                     {{value.rows.buffer, start.rows.buffer, "buffer", keep},
                      {value.rows.used, start.rows.used, "offset", keep}});
    for (size_t i = 0; i < value.seen_keys.size(); ++i) {
      const auto &old = start.seen_keys[i];
      const auto &current = value.seen_keys[i];
      header->insert(header->end(),
                     {{current.table, old.table, "buffer", keep},
                      {current.keys.buffer, old.keys.buffer, "buffer", keep},
                      {current.keys.used, old.keys.used, "offset", keep},
                      {current.count, old.count, "i64", keep}});
    }
  }
}

ValueId Lowering::LoopHasPending(const LoopProgress &progress) {
  const auto available = Fresh();
  Line(available + " = index.cmp ult, " + progress.head + ", " +
       progress.pending.used + " : offset");
  return available;
}

ValueId Lowering::PendingOrdinal(const LoopProgress &progress) {
  return Call("jinja.loop_queue_read", {progress.pending.buffer, progress.head},
              {"buffer", "offset"}, "i64");
}

Value Lowering::PendingLoopRow(const Loop &loop, const LoopProgress &progress,
                               ValueId ordinal) {
  const auto *stream = loop.filter_scope->stream;
  if (!stream)
    return LoopRow(loop, ordinal);
  auto result = Pair("jinja.stream_row_at", {progress.rows.buffer, ordinal},
                     {"buffer", "i64"});
  result.tuple_data = stream->TupleData();
  return result;
}

void Lowering::EnsureFilteredRows(const Loop &loop, State &state, bool all) {
  const auto &scope = *loop.filter_scope;
  State scan = state;
  scan.locals = scope.lexical.locals;
  scan.bindings = scope.lexical.bindings;
  scan.module_frame = false;
  scan.selector_output = false;
  const auto mutations = LoopMutations(scope.node, state);
  std::vector<ValueId> inputs, outputs;
  std::vector<std::string> types, output_types;
  std::vector<LoopArgument> header;
  State substitutions =
      NamespaceResults(NamespaceSubset(state, mutations), &inputs, &types);
  auto merged = NamespaceResults(NamespaceSubset(state, mutations), &outputs,
                                 &output_types);
  std::vector<ValueId> initial;
  std::vector<std::string> initial_types;
  NamespaceValues(NamespaceSubset(state, mutations), &initial, &initial_types);
  for (size_t i = 0; i < inputs.size(); ++i)
    header.push_back({inputs[i], initial[i], types[i]});
  for (const auto &[id, object] : substitutions.namespaces)
    scan.namespaces.at(id) = object;
  std::set<size_t> progress_ids;
  for (const auto &[id, progress] : state.loop_progress)
    progress_ids.insert(id);
  auto progress_inputs =
      LoopProgressResults(state.loop_progress, progress_ids, &inputs, &types);
  auto progress_outputs = LoopProgressResults(state.loop_progress, progress_ids,
                                              &outputs, &output_types);
  LoopProgressHeader(progress_inputs, state.loop_progress, progress_ids,
                     &header);
  MergeLoopProgress(scan, progress_inputs);
  auto before = CaptureBranch([&] {
    const auto &progress = scan.loop_progress.at(scope.progress_id);
    auto condition = Compare("slt", progress.cursor, loop.count);
    if (!all) {
      const auto pending = LoopHasPending(progress);
      const auto active = Fresh();
      Line(active + " = scalar.andi " + condition + ", " + Not(pending) +
           " : i1");
      condition = active;
    }
    Line("scf.condition " + condition + ", " + Join(inputs) + " : i1, " +
         Join(types));
  });
  auto after = CaptureBranch([&] {
    const auto ordinal = scan.loop_progress.at(scope.progress_id).cursor;
    auto source = loop;
    source.sequence.tuple_data = scope.source_tuple;
    auto source_row = LoopRow(source, ordinal);
    // A filter predicate sees the surrounding loop, if one exists.
    auto enclosing = frame_.loops;
    if (!enclosing.empty() && enclosing.back().filter_scope == &scope)
      enclosing.pop_back();
    ScopedValue active(frame_.loops, std::move(enclosing));
    const auto enqueue = [&](Value row, State &branch) {
      auto &progress = branch.loop_progress.at(scope.progress_id);
      auto marker = ordinal;
      if (scope.stream) {
        marker = OffsetAsI64(progress.rows.used);
        progress.rows = BufferCall(
            "jinja.stream_row_append",
            {progress.rows.buffer, progress.rows.used, Data(row), row.kind},
            {"buffer", "offset", "buffer", "i64"});
      }
      progress.pending =
          BufferCall("jinja.loop_queue_push",
                     {progress.pending.buffer, progress.pending.used, marker},
                     {"buffer", "offset", "i64"});
    };
    const auto test_and_enqueue = [&](Value row, State &branch) {
      if (!scope.node.predicate) {
        enqueue(row, branch);
        return;
      }
      BindLoopRow(scope.targets, scope.items_rows, row, branch);
      const auto accepted = Condition(*scope.node.predicate, branch);
      SelectBranches(
          accepted, branch, {}, {},
          [&](State &accepted_branch) {
            enqueue(row, accepted_branch);
            return std::vector<ValueId>{};
          },
          [](State &) { return std::vector<ValueId>{}; });
    };
    if (scope.stream) {
      const auto candidate = ApplyStream(*scope.stream, 0, source_row, scan);
      SelectBranches(
          candidate.second, scan, {}, {},
          [&](State &branch) {
            test_and_enqueue(candidate.first, branch);
            return std::vector<ValueId>{};
          },
          [](State &) { return std::vector<ValueId>{}; });
    } else {
      test_and_enqueue(source_row, scan);
    }
    const auto next = Fresh();
    Line(next + " = scalar.addi " + ordinal + ", " + I64(1) + " : i64");
    scan.loop_progress.at(scope.progress_id).cursor = next;
    std::vector<ValueId> yielded;
    std::vector<std::string> yield_types;
    NamespaceValues(NamespaceSubset(scan, mutations), &yielded, &yield_types);
    LoopProgressValues(scan.loop_progress, progress_ids, &yielded,
                       &yield_types);
    EmitYield(yielded, yield_types);
  });
  body_->Emit(WhileRegion{std::move(header), Bindings(outputs, output_types),
                          std::move(before), std::move(after)});
  MergeNamespaces(state, std::move(merged), state, scan);
  MergeLoopProgress(state, progress_outputs);
}

Value Lowering::ItemsTuple(Value row) {
  auto tuple =
      Pair("jinja.items_row_tuple", {Data(row), row.kind}, {"buffer", "i64"});
  tuple.tuple_data = true;
  return tuple;
}

void Lowering::BindLoopRow(const std::vector<std::string> &targets,
                           bool items_rows, Value row, State &state) {
  if (targets.size() == 1) {
    if (items_rows)
      row = ItemsTuple(row);
    state.bindings.erase(targets[0]);
    state.locals[targets[0]] = row;
  } else if (items_rows) {
    Declare("jinja.next_member", {"buffer"},
            {"buffer", "i64", "buffer", "i64"});
    const Value first{Fresh(), Fresh()}, second{Fresh(), Fresh()};
    const std::vector<std::string> types{"buffer", "i64", "buffer", "i64"};
    const auto data = Data(row);
    SelectOperands(
        Compare("eq", row.kind, Tag(ValueTag::PackedTuple)),
        {{first.data, "buffer"},
         {first.kind, "i64"},
         {second.data, "buffer"},
         {second.kind, "i64"}},
        [&] {
          const auto left = Pair("jinja.packed_at", {data, I64(2), I64(0)},
                                 {"buffer", "i64", "i64"});
          const auto right = Pair("jinja.packed_at", {data, I64(2), I64(1)},
                                  {"buffer", "i64", "i64"});
          EmitYield({left.data, left.kind, right.data, right.kind}, types);
        },
        [&] {
          const Value left{Fresh(), Fresh()}, right{Fresh(), Fresh()};
          Line(left.data + ", " + left.kind + ", " + right.data + ", " +
               right.kind + " = func.call " + SymbolRef{"jinja.next_member"} +
               "(" + data + ") : (buffer) -> (buffer, i64, buffer, i64)");
          EmitYield({left.data, left.kind, right.data, right.kind}, types);
        });
    state.bindings.erase(targets[0]);
    state.bindings.erase(targets[1]);
    state.locals[targets[0]] = TupleResult(first, row);
    state.locals[targets[1]] = TupleResult(second, row);
  } else {
    const auto view =
        Pair("jinja.iteration", {Data(row), row.kind}, {"buffer", "i64"});
    const auto length =
        Call("jinja.length", {Data(view), view.kind}, {"buffer", "i64"}, "i64");
    Require(Compare("eq", length, I64(2)),
            Literal("loop pair unpack requires exactly two values"));
    for (size_t i = 0; i < 2; ++i) {
      state.bindings.erase(targets[i]);
      state.locals[targets[i]] =
          TupleResult(Pair("jinja.index", {Data(view), view.kind, I64(i)},
                           {"buffer", "i64", "i64"}),
                      row);
    }
  }
}

void Lowering::EmitLoop(const Node &node, State &state) {
  const auto comma = node.text.find(',');
  const std::vector<std::string> targets =
      comma == std::string::npos
          ? std::vector<std::string>{node.text}
          : std::vector<std::string>{node.text.substr(0, comma),
                                     node.text.substr(comma + 1)};
  for (const auto &target : targets)
    if (Reserved(target) || macros_.count(target)) {
      Fail(node.offset,
           "loop assignment to reserved template builtin: " + node.text);
      return;
    }
  const bool items_rows =
      (node.expression.kind == Expr::Kind::Filter &&
       (node.expression.text == "items" ||
        node.expression.text == "dictsort")) ||
      (node.expression.kind == Expr::Kind::Call &&
       !node.expression.args.empty() &&
       node.expression.args[0].kind == Expr::Kind::GetAttr &&
       node.expression.args[0].text == "items");
  const auto &iterable = node.expression;
  const bool streamed = IsStreamProducer(iterable);
  Stream stream;
  const bool filtered = streamed || node.predicate.has_value();
  const bool exits = !node.loop_exit.empty();
  if (exits && filtered) {
    Fail(node.offset, "break in a filtered loop is unsupported");
    return;
  }
  const bool range = iterable.kind == Expr::Kind::Call &&
                     !iterable.args.empty() &&
                     iterable.args[0].kind == Expr::Kind::Name &&
                     iterable.args[0].text == "range";
  Value sequence;
  ValueId count, range_start, range_step, members, is_list;
  bool may_have_packed_values = true;
  bool reverse_rows = false;
  std::optional<MappingView> mapping_view;
  ValueId packed_mapping;
  if (range) {
    if (iterable.args.size() < 2 || iterable.args.size() > 4 ||
        std::any_of(iterable.keywords.begin(), iterable.keywords.end(),
                    [](const auto &keyword) { return !keyword.empty(); })) {
      Fail(iterable.offset, "range requires one to three positional arguments");
      return;
    }
    // Call arguments all execute before range's own type/bounds checks.
    std::vector<Value> arguments;
    for (size_t i = 1; i < iterable.args.size(); ++i)
      arguments.push_back(Expression(iterable.args[i], state));
    std::vector<ValueId> integers;
    for (const auto &argument : arguments)
      integers.push_back(argument.native_integer.empty()
                             ? Call("jinja.range_integer",
                                    {Data(argument), argument.kind},
                                    {"buffer", "i64"}, "i64")
                             : ToInteger(argument));
    range_start = integers.size() == 1 ? I64(0) : integers[0];
    const auto stop = integers.size() == 1 ? integers[0] : integers[1];
    range_step = integers.size() == 3 ? integers[2] : I64(1);
    count = Call("jinja.range_count", {range_start, stop, range_step},
                 {"i64", "i64", "i64"}, "i64");
  } else {
    Loop prepared;
    if (streamed) {
      if (!PrepareStream(iterable, state, &stream))
        return;
      prepared = BeginStream(stream, state);
    } else {
      ScopedValue items(items_expression_, &node.expression);
      prepared = PrepareIterable(Expression(node.expression, state));
    }
    sequence = prepared.sequence;
    members = prepared.members;
    count = prepared.count;
    is_list = prepared.is_list;
    may_have_packed_values = prepared.may_have_packed_values;
    reverse_rows = prepared.reverse_rows;
    mapping_view = prepared.mapping_view;
    packed_mapping = prepared.packed_mapping;
  }

  const auto nonnegative = Compare("sge", count, I64(0));
  const auto fits = Compare("sle", count, I64(2147483647)), valid = Fresh();
  Line(valid + " = scalar.andi " + nonnegative + ", " + fits + " : i1");
  Require(valid, Literal("template sequence exceeds native index extent"));
  const auto bounded = Fresh(), extent = Fresh();
  Line(bounded + " = scalar.assume " + count + " [range(" + count +
       ", 0, 2147483647)] : i64");
  Line(extent + " = index.cast " + bounded + " : i64 to index");
  const auto zero = Fresh(), one = Fresh();
  Line(zero + " = index.constant 0 : index");
  Line(one + " = index.constant 1 : index");
  FlushOutput(state);
  const auto position = Fresh();
  const auto active = exits ? Fresh() : ValueId{};
  BufferBuilder prior, output;
  std::vector<ValueId> outputs;
  std::vector<std::string> types;
  std::vector<LoopArgument> header;
  if (TextOutput(state)) {
    prior = {Fresh(), Fresh()};
    output = {Fresh(), Fresh()};
    outputs = {output.buffer, output.used};
    types = {"buffer", "offset"};
    header = {{prior.buffer, state.output.buffer, "buffer"},
              {prior.used, state.output.used, "offset"}};
  }
  std::map<size_t, std::vector<LoopArgument>> namespace_headers;
  const bool track_accepted = (filtered || exits) && !node.otherwise.empty();
  bool metadata = false, lookahead = false;
  if (filtered) {
    VisitSyntax(
        node.body, [](const Node &) {},
        [&](const Expr &expr) {
          if (expr.kind != Expr::Kind::GetAttr || expr.args.empty() ||
              expr.args[0].kind != Expr::Kind::Name ||
              expr.args[0].text != "loop")
            return;
          metadata |= expr.text == "index" || expr.text == "index0" ||
                      expr.text == "first" || expr.text == "previtem";
          lookahead |= expr.text == "length" || expr.text == "revindex" ||
                       expr.text == "revindex0" || expr.text == "last" ||
                       expr.text == "nextitem";
        });
  }
  metadata |= lookahead;
  const FilterScope filter_scope{node,
                                 state,
                                 targets,
                                 next_filter_scope_++,
                                 items_rows,
                                 sequence.tuple_data,
                                 streamed ? &stream : nullptr};
  ValueId accepted, prior_accepted;
  if (track_accepted) {
    accepted = Fresh();
    prior_accepted = Fresh();
  }
  ValueId prior_index, prior_previous;
  Value previous_value;
  if (metadata) {
    prior_index = Fresh();
    if (streamed)
      previous_value = {Fresh(), Fresh(), KnownKind::Unknown,
                        stream.TupleData()};
    else
      prior_previous = Fresh();
  }
  State inner = state;
  inner.module_frame = false;
  inner.selector_output = false;
  auto initial_progress = state.loop_progress;
  InitializeSeenKeys(stream, initial_progress);
  if (lookahead) {
    const auto empty = EmptyBuffer();
    initial_progress[filter_scope.progress_id] = {
        I64(0), empty, empty.used, streamed ? empty : BufferBuilder{}};
  }
  std::set<size_t> progress_ids;
  for (const auto &[id, progress] : initial_progress)
    progress_ids.insert(id);
  std::vector<ValueId> initial_unused;
  std::vector<std::string> type_unused;
  inner.loop_progress = LoopProgressResults(initial_progress, progress_ids,
                                            &initial_unused, &type_unused);
  const auto mutations = LoopMutations(node, state);
  for (auto &[id, object] : inner.namespaces) {
    if (!mutations.count(id))
      continue;
    const auto &initial = state.namespaces.at(id);
    object.present = Fresh();
    // Constructors may run in any iteration; fields are conservatively typed
    // at the loop header rather than assuming the initial value's category.
    object.known_present = -1;
    auto &entries = namespace_headers[id];
    entries.push_back({object.present, initial.present, "i1"});
    for (auto &[field, value] : object.fields) {
      const auto &start = initial.fields.at(field);
      value = {Fresh(), Fresh(), KnownKind::Unknown, start.tuple_data};
      // Materialize once, in the original outer header order, before capture.
      const auto data = Data(start);
      entries.push_back({value.data, data, "buffer"});
      entries.push_back({value.kind, start.kind, "i64"});
    }
  }
  const auto accepted_initial = track_accepted ? Bool(false) : ValueId{};
  // Compare against the complete provisional header, before iteration-local
  // constructor resets. Capturing once preserves lowering and side effects.
  const State incoming = inner;
  std::set<size_t> changed, advanced;
  // Dominating immutable lookups are reusable. New entries belong to this
  // iteration and do not escape its body.
  auto loop_body = CaptureBranch([&] {
    const auto ordinal = Fresh();
    Line(ordinal + " = index.cast " + position + " : index to i64");
    // A loop has a fresh local frame each iteration. A conditionally untaken
    // constructor must not retain the previous iteration's namespace
    // presence.
    ResetLoopNamespaces(node.body, inner);
    if (exits)
      inner.locals[node.loop_exit] = Boolean(Bool(false));
    if (TextOutput(inner))
      SetOutput(inner, prior);
    Loop iteration{sequence,       metadata ? prior_index : ordinal,
                   count,          filtered,
                   range_start,    range_step,
                   members,        is_list,
                   prior_previous, lookahead ? &filter_scope : nullptr};
    iteration.may_have_packed_values = may_have_packed_values;
    iteration.reverse_rows = reverse_rows;
    iteration.mapping_view = mapping_view;
    iteration.packed_mapping = packed_mapping;
    auto visible_loop = iteration;
    visible_loop.items_rows = items_rows;
    visible_loop.sequence.tuple_data =
        streamed ? stream.TupleData() : (sequence.tuple_data || items_rows);
    visible_loop.previous_value = previous_value;
    ValueId condition, selected_raw = ordinal;
    Value selected_value;
    if (lookahead) {
      EnsureFilteredRows(iteration, inner, false);
      condition =
          LoopHasPending(inner.loop_progress.at(filter_scope.progress_id));
      selected_raw = Fresh();
      std::vector<ValueId> results{selected_raw};
      std::vector<std::string> result_types{"i64"};
      if (streamed && metadata) {
        selected_value = {Fresh(), Fresh(), KnownKind::Unknown,
                          stream.TupleData()};
        results.insert(results.end(),
                       {selected_value.data, selected_value.kind});
        result_types.insert(result_types.end(), {"buffer", "i64"});
      }
      BufferBuilder next;
      if (TextOutput(inner)) {
        next = {Fresh(), Fresh()};
        results.insert(results.end(), {next.buffer, next.used});
        result_types.insert(result_types.end(), {"buffer", "offset"});
      }
      SelectBranches(
          condition, inner, std::move(results), result_types,
          [&](State &branch) {
            auto &progress = branch.loop_progress.at(filter_scope.progress_id);
            const auto raw = PendingOrdinal(progress);
            const auto row = PendingLoopRow(iteration, progress, raw);
            const auto word = Fresh(), head = Fresh(), remaining = Fresh();
            Line(word + " = index.constant 8 : offset");
            Line(head + " = index.add " + progress.head + ", " + word +
                 " : offset");
            Line(remaining + " = index.cmp ult, " + head + ", " +
                 progress.pending.used + " : offset");
            const auto zero = EmptyBuffer().used;
            progress.head = Fresh();
            const auto filled = progress.pending.used;
            progress.pending.used = Fresh();
            Line(progress.head + " = scf.select " + remaining + ", " + head +
                 ", " + zero + " : offset");
            Line(progress.pending.used + " = scf.select " + remaining + ", " +
                 filled + ", " + zero + " : offset");
            if (streamed) {
              const auto used = progress.rows.used;
              progress.rows.used = Fresh();
              Line(progress.rows.used + " = scf.select " + remaining + ", " +
                   used + ", " + zero + " : offset");
            }
            BindLoopRow(targets, items_rows, row, branch);
            LoopScope active(frame_.loops, visible_loop);
            EmitNodes(node.body, branch);
            FlushOutput(branch);
            std::vector<ValueId> values{raw};
            std::vector<std::string> types{"i64"};
            if (streamed && metadata) {
              values.insert(values.end(), {Data(row), row.kind});
              types.insert(types.end(), {"buffer", "i64"});
            }
            OutputValues(branch, &values, &types);
            return values;
          },
          [&](State &branch) {
            std::vector<ValueId> values{I64(-1)};
            std::vector<std::string> types{"i64"};
            if (streamed && metadata) {
              const auto absent = Undefined();
              values.insert(values.end(), {Data(absent), absent.kind});
              types.insert(types.end(), {"buffer", "i64"});
            }
            OutputValues(branch, &values, &types);
            return values;
          });
      if (TextOutput(inner))
        SetOutput(inner, next);
    } else if (streamed) {
      const auto candidate =
          ApplyStream(stream, 0, LoopRow(iteration, ordinal), inner);
      const auto &row = candidate.first;
      const auto keep = candidate.second;
      selected_value = row;
      condition = Fresh();
      std::vector<ValueId> results{condition};
      std::vector<std::string> result_types{"i1"};
      BufferBuilder next;
      if (TextOutput(inner)) {
        next = {Fresh(), Fresh()};
        results.insert(results.end(), {next.buffer, next.used});
        result_types.insert(result_types.end(), {"buffer", "offset"});
      }
      SelectBranches(
          keep, inner, std::move(results), result_types,
          [&](State &branch) {
            BindLoopRow(targets, items_rows, row, branch);
            const auto accepted = node.predicate
                                      ? Condition(*node.predicate, branch)
                                      : Bool(true);
            LoopScope active(frame_.loops, visible_loop);
            if (node.predicate)
              EmitIf(node, {}, accepted, branch);
            else
              EmitNodes(node.body, branch);
            FlushOutput(branch);
            std::vector<ValueId> values{accepted};
            std::vector<std::string> types{"i1"};
            OutputValues(branch, &values, &types);
            return values;
          },
          [&](State &branch) {
            std::vector<ValueId> values{Bool(false)};
            std::vector<std::string> types{"i1"};
            OutputValues(branch, &values, &types);
            return values;
          });
      if (TextOutput(inner))
        SetOutput(inner, next);
    } else {
      BindLoopRow(targets, items_rows, LoopRow(iteration, ordinal), inner);
      if (node.predicate) {
        condition = Condition(*node.predicate, inner);
        LoopScope active(frame_.loops, visible_loop);
        EmitIf(node, {}, condition, inner);
      } else {
        LoopScope active(frame_.loops, visible_loop);
        EmitNodes(node.body, inner);
      }
    }
    FlushOutput(inner);
    std::vector<ValueId> yields;
    std::vector<std::string> yield_types;
    OutputValues(inner, &yields, &yield_types);
    changed = ChangedNamespaces(incoming, inner, inner);
    for (const auto id : changed)
      if (!namespace_headers.count(id)) {
        Fail(node.offset,
             "loop updated a namespace missing from its mutation analysis");
        return;
      }
    NamespaceValues(NamespaceSubset(inner, changed), &yields, &yield_types);
    advanced = ChangedLoopProgress(incoming, inner, inner);
    LoopProgressValues(inner.loop_progress, advanced, &yields, &yield_types);
    if (exits)
      condition = Not(Truth(inner.locals.at(node.loop_exit)));
    if (track_accepted) {
      const auto any_accepted = Fresh();
      Line(any_accepted + " = scalar.ori " + prior_accepted + ", " + condition +
           " : i1");
      yields.push_back(any_accepted);
      yield_types.push_back("i1");
    }
    if (metadata) {
      const auto increment = Fresh(), next_index = Fresh();
      Line(increment + " = scalar.addi " + prior_index + ", " + I64(1) +
           " : i64");
      Line(next_index + " = scf.select " + condition + ", " + increment + ", " +
           prior_index + " : i64");
      yields.push_back(next_index);
      yield_types.push_back("i64");
      if (streamed) {
        const auto data = Fresh(), kind = Fresh();
        Line(data + " = scf.select " + condition + ", " + Data(selected_value) +
             ", " + previous_value.data + " : buffer");
        Line(kind + " = scf.select " + condition + ", " + selected_value.kind +
             ", " + previous_value.kind + " : i64");
        yields.insert(yields.end(), {data, kind});
        yield_types.insert(yield_types.end(), {"buffer", "i64"});
      } else {
        const auto previous_raw = Fresh();
        Line(previous_raw + " = scf.select " + condition + ", " + selected_raw +
             ", " + prior_previous + " : i64");
        yields.push_back(previous_raw);
        yield_types.push_back("i64");
      }
    }
    if (exits) {
      const auto next = Fresh();
      Line(next + " = index.add " + position + ", " + one + " : index");
      yields.push_back(next);
      yields.push_back(condition);
      yield_types.insert(yield_types.end(), {"index", "i1"});
    }
    EmitYield(yields, yield_types);
  });
  auto merged =
      NamespaceResults(NamespaceSubset(state, changed), &outputs, &types);
  for (auto &[id, entries] : namespace_headers)
    for (auto &argument : entries) {
      argument.carried = changed.count(id);
      header.push_back(std::move(argument));
    }
  auto progress =
      LoopProgressResults(initial_progress, advanced, &outputs, &types);
  LoopProgressHeader(incoming.loop_progress, initial_progress, advanced,
                     &header);
  if (track_accepted) {
    outputs.push_back(accepted);
    types.push_back("i1");
    header.push_back({prior_accepted, accepted_initial, "i1"});
  }
  if (metadata) {
    outputs.push_back(Fresh());
    types.push_back("i64");
    header.push_back({prior_index, I64(0), "i64"});
    if (streamed) {
      const auto absent = Undefined();
      outputs.insert(outputs.end(), {Fresh(), Fresh()});
      types.insert(types.end(), {"buffer", "i64"});
      header.insert(header.end(),
                    {{previous_value.data, Data(absent), "buffer"},
                     {previous_value.kind, absent.kind, "i64"}});
    } else {
      outputs.push_back(Fresh());
      types.push_back("i64");
      header.push_back({prior_previous, I64(-1), "i64"});
    }
  }
  if (exits) {
    outputs.insert(outputs.end(), {Fresh(), Fresh()});
    types.insert(types.end(), {"index", "i1"});
    header.insert(header.end(),
                  {{position, zero, "index"}, {active, Bool(true), "i1"}});
    auto before = CaptureBranch([&] {
      const auto within = Fresh(), run = Fresh();
      Line(within + " = index.cmp ult, " + position + ", " + extent +
           " : index");
      Line(run + " = scalar.andi " + within + ", " + active + " : i1");
      std::vector<ValueId> values;
      for (const auto &argument : header)
        if (argument.carried)
          values.push_back(argument.value);
      Line("scf.condition " + run + ", " + Join(values) + " : i1, " +
           Join(types));
    });
    body_->Emit(WhileRegion{std::move(header), Bindings(outputs, types),
                            std::move(before), std::move(loop_body)});
  } else {
    body_->Emit(ForRegion{position, zero, extent, one, std::move(header),
                          Bindings(outputs, types), std::move(loop_body)});
  }
  if (TextOutput(state))
    SetOutput(state, output);
  MergeNamespaces(state, std::move(merged), state, inner);
  if (lookahead)
    progress.erase(filter_scope.progress_id);
  if (stream.progress_id)
    progress.erase(*stream.progress_id);
  MergeLoopProgress(state, progress);
  if (!node.otherwise.empty()) {
    const auto empty =
        track_accepted ? Not(accepted) : Compare("eq", count, I64(0));
    if (!TextOutput(state)) {
      // As with text output, the else owns a local scope and publishes
      // namespace and enclosing-lookahead effects.
      SelectBranches(
          empty, state, {}, {},
          [&](State &branch) {
            branch.module_frame = false;
            branch.selector_output = false;
            EmitNodes(node.otherwise, branch);
            return std::vector<ValueId>{};
          },
          [](State &) { return std::vector<ValueId>{}; });
      return;
    }
    BufferBuilder otherwise_output{Fresh(), Fresh()};
    SelectBranches(
        empty, state, {otherwise_output.buffer, otherwise_output.used},
        {"buffer", "offset"},
        [&](State &branch) {
          branch.module_frame = false;
          branch.selector_output = false;
          EmitNodes(node.otherwise, branch);
          FlushOutput(branch);
          return std::vector<ValueId>{branch.output.buffer, branch.output.used};
        },
        [](State &branch) {
          return std::vector<ValueId>{branch.output.buffer, branch.output.used};
        });
    SetOutput(state, std::move(otherwise_output));
  }
}

bool Lowering::PairOutput(const State &state) const {
  return selector_ && !frame_.macro && state.selector_output;
}

void Lowering::EmitNodes(const std::vector<Node> &nodes, State &state) {
  const auto literal_output = [&](const Node &node) -> const std::string * {
    if (node.kind == Node::Kind::Text)
      return &node.text;
    if (node.kind == Node::Kind::Output && TextOutput(state) &&
        node.expression.kind == Expr::Kind::String)
      return &node.expression.text;
    return nullptr;
  };
  for (auto it = nodes.begin(); it != nodes.end();) {
    if (failed_)
      return;
    if (const auto *literal = literal_output(*it)) {
      std::string run = *literal;
      for (++it; it != nodes.end(); ++it) {
        const auto *next = literal_output(*it);
        if (!next)
          break;
        run += *next;
      }
      if (!run.empty())
        AppendOutput(state, Literal(run));
      continue;
    }
    const auto &node = *it++;
    switch (node.kind) {
    case Node::Kind::Text:
      break;
    case Node::Kind::Output:
      if (PairOutput(state) && node.expression.kind == Expr::Kind::List) {
        if (node.expression.args.size() != 2) {
          Fail(node.offset, "selector output must be an integer pair");
          break;
        }
        ValueId *results[] = {&state.pair_first, &state.pair_second};
        for (size_t i = 0; i != 2; ++i) {
          const auto &value = node.expression.args[i];
          int64_t scalar = 0;
          const auto parsed = std::from_chars(
              value.text.data(), value.text.data() + value.text.size(), scalar);
          if (value.kind != Expr::Kind::Integer || parsed.ec != std::errc{} ||
              parsed.ptr != value.text.data() + value.text.size()) {
            Fail(value.offset, "selector results require i64 integer literals");
            break;
          }
          *results[i] = I64(scalar);
        }
        const auto count = Fresh();
        Line(count + " = scalar.addi " + state.pair_count + ", " + I64(1) +
             " : i64");
        state.pair_count = count;
      } else {
        const auto text = ToString(Expression(node.expression, state));
        if (TextOutput(state))
          AppendOutput(state, text);
      }
      break;
    case Node::Kind::Set:
      if (node.text.find('.') != std::string::npos) {
        const auto dot = node.text.find('.');
        const auto name = node.text.substr(0, dot),
                   field = node.text.substr(dot + 1);
        if (!state.bindings.count(name)) {
          Fail(node.offset, "field assignment requires a namespace binding");
          break;
        }
        const auto value = Expression(node.expression, state);
        if (value.tuple_data) {
          Fail(
              node.offset,
              "tuple-derived namespace fields are outside the supported list domain");
          break;
        }
        auto &object = state.namespaces.at(state.bindings.at(name));
        Require(object.present,
                Literal("field assignment requires a defined namespace"));
        object.fields[field] = value;
        break;
      }
      if (macros_.count(node.text) || Reserved(node.text)) {
        Fail(node.offset,
             "assignment to reserved template builtin: " + node.text);
        break;
      }
      if (Constructor(node)) {
        std::map<std::string, Value> fields;
        for (size_t i = 1; i < node.expression.args.size(); ++i) {
          const auto keyword = KeywordAt(node.expression, i);
          if (keyword.empty()) {
            Fail(node.offset, "namespace constructors require named fields");
            break;
          }
          auto &field = fields[std::string(keyword)];
          field = Expression(node.expression.args[i], state);
          if (field.tuple_data)
            Fail(
                node.offset,
                "tuple-derived namespace fields are outside the supported list domain");
        }
        if (!state.locals.count(node.text)) {
          if (closed_region_constructors_.count(&node)) {
            // This proved constructor has now executed. Loop presence phis
            // may need a fallback slot, but cannot observe its value.
            state.locals[node.text] = Undefined();
          } else {
            const auto previous = state.bindings.find(node.text);
            if (previous == state.bindings.end())
              state.locals[node.text] =
                  Name(node.text, state, node.offset, false);
          }
        }
        state.bindings[node.text] = NamespaceId(node);
        auto &object = state.namespaces.at(NamespaceId(node));
        object.present = Bool(true);
        object.known_present = 1;
        object.may_read_external_fallback = false;
        for (auto &[field, value] : object.fields)
          value = Undefined();
        for (const auto &[field, value] : fields)
          object.fields[field] = value;
      } else if (node.expression.kind == Expr::Kind::Name &&
                 state.bindings.count(node.expression.text)) {
        state.bindings[node.text] = state.bindings.at(node.expression.text);
        state.locals[node.text] = state.locals.at(node.expression.text);
      } else {
        const auto value = Expression(node.expression, state);
        if (state.bindings.count(node.text)) {
          if (closed_region_demotions_.count(&node))
            state.bindings.erase(node.text);
          else {
            Fail(node.offset,
                 "namespace and JSON rebinding has ambiguous identity");
            break;
          }
        }
        state.locals[node.text] = value;
      }
      if (state.module_frame && state.locals.count(node.text))
        state.module_locals[node.text] = state.locals.at(node.text);
      break;
    case Node::Kind::Capture: {
      if (Reserved(node.text) || macros_.count(node.text)) {
        Fail(node.offset,
             "assignment to reserved template builtin: " + node.text);
        break;
      }
      if (state.bindings.count(node.text)) {
        Fail(node.offset,
             "namespace and JSON rebinding has ambiguous identity");
        break;
      }
      FlushOutput(state);
      State inner = state;
      StartOutput(inner);
      inner.module_frame = false;
      inner.selector_output = false;
      EmitNodes(node.body, inner);
      state.namespaces = std::move(inner.namespaces);
      state.loop_progress = std::move(inner.loop_progress);
      FlushOutput(inner);
      state.locals[node.text] = {FinishBuffer(inner.output),
                                 Tag(ValueTag::String), KnownKind::String};
      if (state.module_frame)
        state.module_locals[node.text] = state.locals.at(node.text);
      break;
    }
    case Node::Kind::Macro:
      state.defined_macros.insert(node.text);
      break;
    case Node::Kind::Generation: {
      State inner = state;
      inner.module_frame = false;
      EmitNodes(node.body, inner);
      FlushOutput(inner);
      SetOutput(state, std::move(inner.output));
      state.pair_first = inner.pair_first;
      state.pair_second = inner.pair_second;
      state.pair_count = inner.pair_count;
      state.namespaces = std::move(inner.namespaces);
      state.loop_progress = std::move(inner.loop_progress);
      break;
    }
    case Node::Kind::If:
      EmitIf(node, state);
      break;
    case Node::Kind::For:
      EmitLoop(node, state);
      break;
    }
  }
}

} // namespace hrx::jinja::internal
