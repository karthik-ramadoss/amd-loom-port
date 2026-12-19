// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"
#include "lib/text/analysis/syntax_queries.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {
using jinja::MakeBinary;
using jinja::MakeInteger;
using jinja::MakeUnary;
bool Analysis::LastIndex(const Expr &expression, Expr *sequence) const {
  if (!IsBinary(expression, "-") || !IntegerIs(expression.args[1], 1))
    return false;
  const auto &count = expression.args[0];
  if (count.kind != Expr::Kind::Filter || count.text != "length" ||
      count.args.size() != 1)
    return false;
  *sequence = count.args[0];
  return true;
}

Expr Analysis::SearchFlag(const HistorySearch &search) const {
  Expr flag;
  flag.kind = Expr::Kind::GetAttr;
  flag.text = search.flag;
  flag.args.push_back(Name(search.root));
  return search.initial_flag ? flag : MakeUnary("not", std::move(flag));
}

bool Analysis::HistoricalOrdinal(const Expr &expression, const Expr &sequence,
                                 const std::map<std::string, Expr> &aliases,
                                 std::set<std::string> seen) const {
  if (expression.kind == Expr::Kind::Name) {
    const auto alias = aliases.find(expression.text);
    return alias != aliases.end() && seen.insert(expression.text).second &&
           HistoricalOrdinal(alias->second, sequence, aliases, std::move(seen));
  }
  const auto access = Access(expression);
  if (access && *access == "loop.index0")
    return true;
  if (IsBinary(expression, "-")) {
    Expr anchor;
    const auto ordinal = Access(expression.args[1]);
    return LastIndex(expression.args[0], &anchor) &&
           SameExpressionIgnoringLocations(anchor, sequence) && ordinal &&
           *ordinal == "loop.index0";
  }
  return false;
}

Expr Analysis::OrdinalExpression(const Expr &expression,
                                 const std::map<std::string, Expr> &aliases,
                                 std::set<std::string> seen) const {
  if (expression.kind == Expr::Kind::Name) {
    const auto alias = aliases.find(expression.text);
    if (alias != aliases.end() && seen.insert(expression.text).second)
      return OrdinalExpression(alias->second, aliases, std::move(seen));
  }
  Expr result = expression;
  for (auto &argument : result.args)
    argument = OrdinalExpression(argument, aliases, seen);
  return result;
}

void Analysis::SearchGuardDependencies(const std::vector<Node> &nodes,
                                       SearchDependencies *out,
                                       std::vector<Expr> conditions) const {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set &&
        node.text.find('.') == std::string::npos) {
      auto &dependencies = (*out)[node.text];
      dependencies.push_back(node.expression);
      dependencies.insert(dependencies.end(), conditions.begin(),
                          conditions.end());
    }
    auto nested = conditions;
    if (node.kind == Node::Kind::If || node.kind == Node::Kind::For)
      nested.push_back(node.expression);
    SearchGuardDependencies(node.body, out, nested);
    SearchGuardDependencies(node.otherwise, out, std::move(nested));
  }
}

bool Analysis::StableSearchGuard(const Expr &expression,
                                 const HistorySearch &search,
                                 const Expr &ordinal,
                                 const std::map<std::string, Expr> &aliases,
                                 const std::map<std::string, Expr> &messages,
                                 const SearchDependencies &locals,
                                 std::set<std::string> seen) {
  if (HistoricalOrdinal(expression, search.sequence, aliases) &&
      SameExpressionIgnoringLocations(OrdinalExpression(expression, aliases),
                                      ordinal))
    return true;
  if (SameExpressionIgnoringLocations(expression, SearchFlag(search)))
    return !UnsupportedMacroHistoryEffect(search.root + "." + search.flag,
                                          search);
  if (auto access = Access(expression)) {
    const auto dot = access->find('.');
    const auto root = access->substr(0, dot);
    if (const auto message = messages.find(root); message != messages.end()) {
      if (SameExpressionIgnoringLocations(message->second, ordinal))
        return true;
      return Fail(
          expression.offset,
          "unsupported append-sensitive history guard record dependency");
    }
    if (root == "loop" || root == search.sequence.text || root == search.root)
      return Fail(expression.offset,
                  "unsupported append-sensitive history guard dependency");
    if (dot != std::string::npos) {
      if (UnsupportedMacroHistoryEffect(*access, search))
        return false;
      if (!seen.insert(*access).second)
        return true;
      if (const auto field = definitions_.find(*access);
          field != definitions_.end()) {
        for (const auto &dependency : field->second)
          if (!StableSearchGuard(Name(dependency), search, ordinal, aliases,
                                 messages, locals, seen))
            return false;
        return true;
      }
    }
    if (expression.kind == Expr::Kind::Name) {
      if (!seen.insert(expression.text).second)
        return true;
      if (const auto local = locals.find(expression.text);
          local != locals.end()) {
        for (const auto &dependency : local->second)
          if (!StableSearchGuard(dependency, search, ordinal, aliases, messages,
                                 locals, seen))
            return false;
        return true;
      }
      if (const auto global = definitions_.find(expression.text);
          global != definitions_.end()) {
        for (const auto &dependency : global->second)
          if (!StableSearchGuard(Name(dependency), search, ordinal, aliases,
                                 messages, locals, seen))
            return false;
        return true;
      }
    }
  }
  for (const auto &argument : expression.args)
    if (!StableSearchGuard(argument, search, ordinal, aliases, messages, locals,
                           seen))
      return false;
  return true;
}

std::optional<Expr> Analysis::IndexedMessageSequence(const Node &loop) const {
  const auto &call = loop.expression;
  if (loop.predicate || call.kind != Expr::Kind::Call ||
      call.args.size() != 2 || call.args[0].kind != Expr::Kind::Name ||
      call.args[0].text != "range" ||
      std::any_of(call.keywords.begin(), call.keywords.end(),
                  [](const auto &key) { return !key.empty(); }))
    return std::nullopt;
  const auto &count = call.args[1];
  if (count.kind != Expr::Kind::Filter || count.text != "length" ||
      count.args.size() != 1 || count.args[0].kind != Expr::Kind::Name ||
      !MessageSequence(count.args[0]))
    return std::nullopt;
  return count.args[0];
}

void Analysis::FindSearchWrite(const std::vector<Node> &nodes, const Node &loop,
                               bool reversed, HistorySearch *search,
                               std::map<std::string, Expr> aliases,
                               std::map<std::string, Expr> message_ordinals,
                               std::vector<Expr> protected_ordinals,
                               bool guarded, bool initialize,
                               std::vector<Expr> conditions,
                               SearchDependencies guard_dependencies) {
  if (initialize) {
    SearchGuardDependencies(nodes, &guard_dependencies);
    Expr ordinal;
    ordinal.kind = Expr::Kind::GetAttr;
    ordinal.text = "index0";
    ordinal.args.push_back(Name("loop"));
    if (IndexedMessageSequence(loop))
      aliases[loop.text] = ordinal;
    else
      message_ordinals[loop.text] =
          reversed ? MakeBinary("-",
                                MakeBinary("-", Length(search->sequence),
                                           MakeInteger(1)),
                                ordinal)
                   : ordinal;
  }
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Set &&
        node.text.find('.') == std::string::npos) {
      const auto old_messages = message_ordinals;
      message_ordinals.erase(node.text);
      if (node.expression.kind == Expr::Kind::GetItem &&
          node.expression.args.size() == 2 &&
          SameExpressionIgnoringLocations(node.expression.args[0],
                                          search->sequence) &&
          HistoricalOrdinal(node.expression.args[1], search->sequence, aliases))
        message_ordinals[node.text] =
            OrdinalExpression(node.expression.args[1], aliases);
      else if (node.expression.kind == Expr::Kind::Name) {
        const auto prior = old_messages.find(node.expression.text);
        if (prior != old_messages.end())
          message_ordinals[node.text] = prior->second;
      }
      aliases[node.text] = node.expression;
    }
    if (node.kind != Node::Kind::If)
      continue;
    auto protected_body = protected_ordinals;
    if (IndexedMessageSequence(loop) && search->flag.empty()) {
      Expr selected;
      selected.kind = Expr::Kind::GetItem;
      selected.args = {search->sequence, Name(loop.text)};
      // Source-order aliases are checked at the role test, not just by the
      // index variable's spelling: a rebound index is not the loop ordinal.
      if (HistoricalOrdinal(Name(loop.text), search->sequence, aliases))
        if (const auto role = RoleGuard(node.expression, selected);
            role && !*role)
          protected_body.push_back(OrdinalExpression(Name(loop.text), aliases));
    }
    for (const auto &[message, ordinal] : message_ordinals)
      if (const auto role = RoleGuard(node.expression, message); role && !*role)
        protected_body.push_back(ordinal);
    const bool flag_guard =
        search->flag.empty() || guarded ||
        ContainsConjunct(node.expression, SearchFlag(*search));
    auto body_conditions = conditions;
    body_conditions.push_back(node.expression);
    if (!protected_body.empty() && flag_guard) {
      const Node *index = nullptr, *flag = nullptr;
      auto write_aliases = aliases;
      for (const auto &write : node.body) {
        if (write.kind != Node::Kind::Set)
          continue;
        if (write.text.find('.') == std::string::npos) {
          write_aliases[write.text] = write.expression;
          continue;
        }
        if (write.text == search->root + "." + search->index &&
            HistoricalOrdinal(write.expression, search->sequence,
                              write_aliases)) {
          const auto ordinal =
              OrdinalExpression(write.expression, write_aliases);
          if (std::any_of(protected_body.begin(), protected_body.end(),
                          [&](const Expr &protected_ordinal) {
                            return SameExpressionIgnoringLocations(
                                ordinal, protected_ordinal);
                          }) &&
              (search->flag.empty() ||
               std::all_of(body_conditions.begin(), body_conditions.end(),
                           [&](const Expr &condition) {
                             return StableSearchGuard(
                                 condition, *search, ordinal, aliases,
                                 message_ordinals, guard_dependencies);
                           })))
            index = &write;
        }
        if (write.text == search->root + "." + search->flag &&
            BooleanIs(write.expression, !search->initial_flag))
          flag = &write;
      }
      if (index && (flag || search->flag.empty())) {
        search->index_write = index;
        search->flag_write = flag;
      }
    }
    FindSearchWrite(node.body, loop, reversed, search, aliases,
                    message_ordinals, std::move(protected_body), flag_guard,
                    false, std::move(body_conditions), guard_dependencies);
    // A negated branch may have different role/flag implications; do not
    // import a positive-body proof into that source branch.
    auto else_conditions = conditions;
    else_conditions.push_back(MakeUnary("not", node.expression));
    FindSearchWrite(node.otherwise, loop, reversed, search, aliases,
                    message_ordinals, protected_ordinals, guarded, false,
                    std::move(else_conditions), guard_dependencies);
    auto invalidate = [&](auto &&self, const std::vector<Node> &body) -> void {
      for (const auto &write : body) {
        if (write.kind == Node::Kind::Set) {
          aliases.erase(write.text);
          message_ordinals.erase(write.text);
        }
        self(self, write.body);
        self(self, write.otherwise);
      }
    };
    invalidate(invalidate, node.body);
    invalidate(invalidate, node.otherwise);
  }
}

// A first-record role test proves a leading record exists. It cannot
// match the newly appended target when the retained history is empty.
bool Analysis::NonemptyNonTargetFirstRole(const Expr &guard,
                                          const Expr &sequence) {
  if (guard.kind != Expr::Kind::Binary || guard.args.size() != 2)
    return false;
  if (guard.text == "and")
    return NonemptyNonTargetFirstRole(guard.args[0], sequence) ||
           NonemptyNonTargetFirstRole(guard.args[1], sequence);
  const auto matches_first = [&](const Expr &role) {
    const auto *item = RoleReceiver(role);
    return item && item->kind == Expr::Kind::GetItem &&
           item->args.size() == 2 && IntegerIs(item->args[1], 0) &&
           SameExpressionIgnoringLocations(item->args[0], sequence);
  };
  const auto excludes_target = [&](const Expr &role) {
    return role.kind == Expr::Kind::String &&
           role.text != (continuation_mode_ ? "user" : "assistant");
  };
  if (guard.text == "==")
    return (matches_first(guard.args[0]) && excludes_target(guard.args[1])) ||
           (matches_first(guard.args[1]) && excludes_target(guard.args[0]));
  if (guard.text != "in" || !matches_first(guard.args[0]))
    return false;
  const auto &roles = guard.args[1];
  return (roles.kind == Expr::Kind::List || roles.kind == Expr::Kind::Tuple) &&
         !roles.args.empty() &&
         std::all_of(roles.args.begin(), roles.args.end(), excludes_target);
}

void Analysis::GatherHistorySearches(const std::vector<Node> &nodes) {
  HistoryWrites write_index;
  auto &writes = write_index.bindings;
  auto &write_guards = write_index.guards;
  auto gather = [&](auto &&self, const std::vector<Node> &body,
                    const std::vector<Expr> &guards) -> void {
    for (const auto &node : body) {
      // A declaration does not execute its body in the module frame. Actual
      // calls, including captured writes, are checked by the effect analysis.
      if (node.kind == Node::Kind::Macro)
        continue;
      if (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) {
        writes[node.text].push_back(&node);
        write_guards[&node] = guards;
      }
      auto yes = guards, no = guards;
      if (node.kind == Node::Kind::If) {
        yes.push_back(node.expression);
        no.push_back(MakeUnary("not", node.expression));
      }
      self(self, node.body, yes);
      self(self, node.otherwise, no);
    }
  };
  gather(gather, nodes, {});
  for (const auto &declaration : nodes) {
    if (declaration.kind != Node::Kind::Set ||
        !syntax::IsNamespaceCall(declaration.expression) ||
        writes[declaration.text].size() != 1 ||
        NamespaceEscapes(nodes, declaration.text))
      continue;
    const auto &constructor = declaration.expression;
    for (size_t index = 1; index < constructor.args.size(); ++index) {
      if (index >= constructor.keywords.size())
        continue;
      if (IntegerIs(constructor.args[index], -1))
        GatherEarlierSearches(nodes, declaration, index, write_index);
      else if (IntegerIs(constructor.args[index], 0))
        GatherRequiredSearch(nodes, declaration, index, write_index);
      else
        GatherPairedSearches(nodes, declaration, index, write_index);
    }
  }
}

bool Analysis::UnwrapReverseSlice(Expr *sequence) const {
  if (sequence->kind != Expr::Kind::Slice || sequence->args.size() != 4 ||
      sequence->args[1].kind != Expr::Kind::None ||
      sequence->args[2].kind != Expr::Kind::None ||
      !IntegerIs(sequence->args[3], -1))
    return false;
  auto base = std::move(sequence->args[0]);
  *sequence = std::move(base);
  return true;
}

void Analysis::GatherEarlierSearches(const std::vector<Node> &nodes,
                                     const Node &declaration, size_t index,
                                     HistoryWrites &write_index) {
  const auto &constructor = declaration.expression;
  auto &writes = write_index.bindings;
  auto &write_guards = write_index.guards;
  // A strict-earlier sentinel remains earlier even if no search write
  // occurs; every possible write must select a historical record.
  for (const auto &loop : nodes) {
    if (loop.kind != Node::Kind::For || loop.predicate ||
        loop.offset <= declaration.offset)
      continue;
    const auto indexed = IndexedMessageSequence(loop);
    if (indexed && (!writes["range"].empty() || macros_.count("range")))
      continue;
    Expr anchor = indexed ? *indexed : loop.expression;
    const bool reversed = UnwrapReverseSlice(&anchor);
    if (anchor.kind != Expr::Kind::Name || !MessageSequence(anchor) ||
        loop.text == anchor.text)
      continue;
    bool same_sequence = true;
    const auto updates = writes.find(anchor.text);
    const Node *alias = nullptr;
    if (updates != writes.end() && !updates->second.empty()) {
      const auto *first = updates->second.front();
      const bool direct_alias =
          anchor.text != "messages" &&
          std::any_of(nodes.begin(), nodes.end(),
                      [&](const Node &node) { return &node == first; });
      if ((indexed || direct_alias) && first->kind == Node::Kind::Set &&
          first->expression.kind == Expr::Kind::Name &&
          first->expression.text == "messages")
        alias = first;
      for (const auto *write : updates->second) {
        const auto &update = write->expression;
        const bool identity =
            update.kind == Expr::Kind::Name && update.text == anchor.text;
        const Expr base = alias ? Name("messages") : anchor;
        const bool nonempty = std::any_of(
            write_guards[write].begin(), write_guards[write].end(),
            [&](const Expr &guard) {
              return ContainsConjunct(guard, anchor) ||
                     NonemptyNonTargetFirstRole(guard, anchor) ||
                     (alias && (ContainsConjunct(guard, base) ||
                                NonemptyNonTargetFirstRole(guard, base)));
            });
        const bool prefix_drop =
            update.kind == Expr::Kind::Slice && update.args.size() == 4 &&
            (SameExpressionIgnoringLocations(update.args[0], anchor) ||
             (alias &&
              SameExpressionIgnoringLocations(update.args[0], base))) &&
            IntegerIs(update.args[1], 1) &&
            update.args[2].kind == Expr::Kind::None &&
            update.args[3].kind == Expr::Kind::None && nonempty;
        if (write->offset >= loop.offset ||
            (!identity && write != alias && !prefix_drop &&
             !tool_result_reorder_aliases_.count(write->offset)))
          same_sequence = false;
      }
    }
    // Both the scan and the target loop must see the same snapshot.
    // A later root-based slice would otherwise use a different root.
    if (alias ||
        (indexed && updates != writes.end() && !updates->second.empty()))
      for (const auto *write : writes["messages"])
        if (write->offset >= updates->second.front()->offset)
          same_sequence = false;
    if (!same_sequence)
      continue;
    HistorySearch strict{declaration.text, constructor.keywords[index], "",
                         anchor};
    strict.loop_end = loop.end;
    FindSearchWrite(loop.body, loop, reversed, &strict);
    const auto &field_writes = writes[strict.root + "." + strict.index];
    auto effect_scope = strict;
    if (indexed || alias)
      effect_scope.loop_end =
          source_.size(); // Reject later captured writes too.
    if (strict.index_write && field_writes.size() == 1 &&
        field_writes[0] == strict.index_write &&
        !UnsupportedMacroHistoryEffect(strict.root + "." + strict.index,
                                       effect_scope))
      history_searches_.push_back(std::move(strict));
  }
}

void Analysis::GatherRequiredSearch(const std::vector<Node> &nodes,
                                    const Node &declaration, size_t index,
                                    HistoryWrites &write_index) {
  const auto &constructor = declaration.expression;
  auto &writes = write_index.bindings;
  auto &write_guards = write_index.guards;
  const auto field = declaration.text + "." + constructor.keywords[index];
  const auto &field_writes = writes[field];
  if (field_writes.size() == 1) {
    const auto *write = field_writes.front();
    const auto nonempty_history = [&](const Expr &guard, const Expr &sequence) {
      if (!IsBinary(guard, "=="))
        return false;
      const auto matches = [&](const Expr &role, const Expr &value) {
        const auto *receiver = RoleReceiver(role);
        return receiver && receiver->kind == Expr::Kind::Filter &&
               receiver->text == "last" && receiver->args.size() == 1 &&
               SameExpressionIgnoringLocations(receiver->args[0], sequence) &&
               value.kind == Expr::Kind::String &&
               value.text != (continuation_mode_ ? "user" : "assistant");
      };
      return matches(guard.args[0], guard.args[1]) ||
             matches(guard.args[1], guard.args[0]);
    };
    const auto find_loop = [&](const auto &self,
                               const std::vector<Node> &body) -> const Node * {
      for (const auto &node : body) {
        if (node.kind == Node::Kind::For && !node.predicate &&
            node.expression.kind == Expr::Kind::Name &&
            MessageSequence(node.expression) && write->offset > node.offset &&
            write->offset < node.end &&
            Access(write->expression) == "loop.index0" &&
            std::any_of(write_guards[write].begin(), write_guards[write].end(),
                        [&](const Expr &guard) {
                          return nonempty_history(guard, node.expression);
                        }))
          return &node;
        if (const auto *nested = self(self, node.body))
          return nested;
        if (const auto *nested = self(self, node.otherwise))
          return nested;
      }
      return nullptr;
    };
    if (const auto *loop = find_loop(find_loop, nodes)) {
      HistorySearch strict{declaration.text, constructor.keywords[index], "",
                           loop->expression};
      strict.index_write = write;
      strict.requires_match = true;
      strict.loop_end = loop->end;
      if (!UnsupportedMacroHistoryEffect(field, strict))
        history_searches_.push_back(std::move(strict));
    }
  }
}

void Analysis::GatherPairedSearches(const std::vector<Node> &nodes,
                                    const Node &declaration, size_t index,
                                    HistoryWrites &write_index) {
  const auto &constructor = declaration.expression;
  auto &writes = write_index.bindings;
  Expr sequence;
  if (!LastIndex(constructor.args[index], &sequence) ||
      sequence.kind != Expr::Kind::Name || writes.count(sequence.text))
    return;
  for (size_t flag = 1; flag < constructor.args.size(); ++flag) {
    if (flag >= constructor.keywords.size() ||
        constructor.args[flag].kind != Expr::Kind::Boolean)
      continue;
    HistorySearch search{declaration.text, constructor.keywords[index],
                         constructor.keywords[flag], sequence,
                         BooleanIs(constructor.args[flag], true)};
    for (const auto &node : nodes) {
      if (node.offset <= declaration.offset || node.kind != Node::Kind::For ||
          node.predicate)
        continue;
      Expr iterated = node.expression;
      const bool reversed = UnwrapReverseSlice(&iterated);
      if (!SameExpressionIgnoringLocations(iterated, sequence) ||
          node.text == sequence.text)
        continue;
      HistorySearch candidate = search;
      candidate.index_write = nullptr;
      candidate.flag_write = nullptr;
      candidate.loop_end = node.end;
      FindSearchWrite(node.body, node, reversed, &candidate);
      if (candidate.index_write && candidate.flag_write)
        search = std::move(candidate);
    }
    const auto &index_writes = writes[search.root + "." + search.index];
    const auto &flag_writes = writes[search.root + "." + search.flag];
    if (!search.index_write || !search.flag_write || index_writes.size() != 1 ||
        flag_writes.size() != 1 || index_writes[0] != search.index_write ||
        flag_writes[0] != search.flag_write)
      continue;
    if (UnsupportedMacroHistoryEffect(search.root + "." + search.index, search))
      continue;
    for (const auto &node : nodes) {
      if (node.offset <= search.index_write->offset ||
          node.kind != Node::Kind::If ||
          !SameExpressionIgnoringLocations(node.expression, SearchFlag(search)))
        continue;
      bool before_body = true;
      for (const auto &earlier : nodes)
        if (earlier.offset > search.index_write->offset &&
            earlier.offset < node.offset && earlier.kind == Node::Kind::For &&
            HasOutput(earlier.body))
          before_body = false;
      if (before_body && node.body.size() == 1 && Raises(node.body) &&
          node.otherwise.empty())
        search.requires_match = true;
    }
    history_searches_.push_back(std::move(search));
  }
}

} // namespace hrx::text::analysis::internal
