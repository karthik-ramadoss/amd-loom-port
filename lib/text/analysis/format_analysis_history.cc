// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include "lib/jinja/analysis.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::MakeBinary;
using jinja::MakeInteger;
using jinja::MakeString;
using jinja::MakeUnary;

// A silent preprocessing loop may buffer and permute a contiguous run
// of tool results. It preserves cardinality and the ordinal of every other
// message, including an appended user or assistant. Recognize the partition
// and drain before reasoning about those ordinals. Actual rendering keeps
// the original loop, including the sort key and unresolved-result checks.
void Analysis::GatherToolResultReorders(const std::vector<Node> &nodes) {
  const auto is = [](const Expr &e, Expr::Kind kind, std::string_view text,
                     size_t size) {
    return e.kind == kind && e.text == text && e.args.size() == size;
  };
  const auto named = [&](const Expr &e, std::string_view text) {
    return is(e, Expr::Kind::Name, text, 0);
  };
  const auto none = [](const Expr &e) { return e.kind == Expr::Kind::None; };
  const auto list = [](const Expr &e, size_t count) {
    return e.kind == Expr::Kind::List && e.args.size() == count;
  };
  const auto meaningful = [](const std::vector<Node> &body) {
    std::vector<const Node *> result;
    for (const auto &n : body)
      if (n.kind != Node::Kind::Text || !IsFrameWhitespace(n.text))
        result.push_back(&n);
    return result;
  };
  const auto empty = [&](const std::vector<Node> &body) {
    return meaningful(body).empty();
  };
  if (macros_.count("namespace") || globals_.strings.count("namespace"))
    return;
  const auto top = meaningful(nodes);
  for (size_t i = 2; i < top.size(); ++i) {
    const auto &init = *top[i - 2], &scan = *top[i - 1], &alias = *top[i];
    if (init.kind != Node::Kind::Set || init.text == "messages" ||
        scan.kind != Node::Kind::For || scan.predicate ||
        !empty(scan.otherwise) || alias.kind != Node::Kind::Set ||
        !is(scan.expression, Expr::Kind::Binary, "+", 2) ||
        !named(scan.expression.args[0], "messages") ||
        !list(scan.expression.args[1], 1) ||
        !none(scan.expression.args[1].args[0]))
      continue;
    const auto output = Access(alias.expression);
    if (!output || output->rfind(init.text + ".", 0) != 0)
      continue;
    const auto append = [&](const Node &node,
                            std::string_view field) -> const Expr * {
      if (node.kind != Node::Kind::Set || node.text != field ||
          !is(node.expression, Expr::Kind::Binary, "+", 2) ||
          Access(node.expression.args[0]) != field ||
          !list(node.expression.args[1], 1))
        return nullptr;
      return &node.expression.args[1].args[0];
    };
    const auto partition = meaningful(scan.body);
    if (partition.size() != 1 || partition[0]->kind != Node::Kind::If)
      continue;
    const auto &branch = *partition[0];
    const auto &condition = branch.expression;
    const auto null_test = [&](const Expr &e) {
      return is(e, Expr::Kind::Test, "none", 1) && named(e.args[0], scan.text);
    };
    if (!is(condition, Expr::Kind::Binary, "or", 2) ||
        !null_test(condition.args[0]) ||
        !is(condition.args[1], Expr::Kind::Binary, "!=", 2))
      continue;
    const auto &role = condition.args[1];
    const auto *role_receiver = RoleReceiver(role.args[0]);
    if (!role_receiver || !named(*role_receiver, scan.text) ||
        !is(role.args[1], Expr::Kind::String, "tool", 0))
      continue;
    const auto flush = meaningful(branch.body);
    const auto enqueue = meaningful(branch.otherwise);
    if (flush.size() < 3 || enqueue.empty())
      continue;
    const auto &drain = *flush[1], &retain = *flush.back();
    const auto pending = Access(drain.expression);
    if (drain.kind != Node::Kind::For || drain.predicate ||
        drain.text == scan.text || !empty(drain.otherwise) || !pending ||
        pending->rfind(init.text + ".", 0) != 0 || *pending == *output ||
        retain.kind != Node::Kind::If || !empty(retain.otherwise) ||
        !is(retain.expression, Expr::Kind::Unary, "not", 1) ||
        !null_test(retain.expression.args[0]))
      continue;
    const auto drain_body = meaningful(drain.body);
    const auto retain_body = meaningful(retain.body);
    if (drain_body.size() != 1 || retain_body.empty())
      continue;
    const auto *drained = append(*drain_body[0], *output);
    const auto *retained = append(*retain_body.back(), *output);
    const auto *queued = append(*enqueue.back(), *pending);
    if (!drained || drained->kind != Expr::Kind::GetAttr ||
        drained->args.size() != 1 || !named(drained->args[0], drain.text) ||
        !retained || !named(*retained, scan.text) || !queued ||
        queued->kind != Expr::Kind::Dict)
      continue;
    unsigned payloads = 0;
    for (size_t j = 0; j + 1 < queued->args.size(); j += 2)
      if (is(queued->args[j], Expr::Kind::String, drained->text, 0))
        payloads += named(queued->args[j + 1], scan.text) ? 1 : 2;
    if (payloads != 1)
      continue;
    const auto &reset = *flush[2], &reorder = *flush[0];
    if (reset.kind != Node::Kind::Set || reset.text != *pending ||
        !list(reset.expression, 0) || reorder.kind != Node::Kind::If ||
        !empty(reorder.otherwise))
      continue;
    const auto sorting = meaningful(reorder.body);
    if (sorting.size() != 1 || sorting[0]->kind != Node::Kind::Set ||
        sorting[0]->text != *pending ||
        sorting[0]->expression.kind != Expr::Kind::Filter ||
        sorting[0]->expression.text != "sort" ||
        sorting[0]->expression.args.empty() ||
        Access(sorting[0]->expression.args[0]) != pending)
      continue;
    const auto &constructor = init.expression;
    if (constructor.kind != Expr::Kind::Call || constructor.args.empty() ||
        !named(constructor.args[0], "namespace"))
      continue;
    std::set<std::string> empty_fields;
    bool safe = constructor.keywords.size() == constructor.args.size() &&
                !NamespaceEscapes({scan}, init.text);
    for (size_t j = 1; safe && j < constructor.args.size(); ++j) {
      const auto field = init.text + "." + constructor.keywords[j];
      if (field == *pending || field == *output)
        safe =
            list(constructor.args[j], 0) && empty_fields.insert(field).second;
    }
    if (!safe || empty_fields.size() != 2)
      continue;

    for (size_t j = 0; safe && j + 2 < i; ++j)
      jinja::VisitSyntax(
          {*top[j]},
          [&](const Node &n) {
            if (n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture)
              jinja::VisitBindingTargets(n, [&](std::string_view name) {
                safe &= name != "namespace";
              });
          },
          [](const Expr &) {});
    jinja::VisitSyntax(
        {scan},
        [&](const Node &n) {
          if (n.kind == Node::Kind::Output || n.kind == Node::Kind::Capture ||
              n.kind == Node::Kind::Macro ||
              (n.kind == Node::Kind::Text && !n.text.empty()) ||
              (n.kind == Node::Kind::Set &&
               ((n.text == *pending && n.offset != reset.offset &&
                 n.offset != sorting[0]->offset &&
                 n.offset != enqueue.back()->offset) ||
                (n.text == *output && n.offset != drain_body[0]->offset &&
                 n.offset != retain_body.back()->offset) ||
                n.text == init.text)))
            safe = false;
          jinja::VisitBindingTargets(n, [&](std::string_view name) {
            if (name == "messages" || name == "namespace" ||
                (name == scan.text && n.offset != scan.offset) ||
                (name == init.text && n.kind != Node::Kind::Set))
              safe = false;
          });
        },
        [&](const Expr &e) {
          if (e.kind == Expr::Kind::Call &&
              (e.args.empty() || !(named(e.args[0], "namespace") ||
                                   (e.args[0].kind == Expr::Kind::GetAttr &&
                                    e.args[0].text == "get"))))
            safe = false;
        });
    if (safe) {
      tool_result_reorder_initializers_.insert(init.offset);
      tool_result_reorder_scans_.insert(scan.offset);
      tool_result_reorder_aliases_.insert(alias.offset);
    }
  }
}

bool Analysis::MessageSequence(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name)
    return message_sequences_.count(expression.text);
  if ((expression.kind == Expr::Kind::Slice ||
       expression.kind == Expr::Kind::Filter) &&
      !expression.args.empty())
    return MessageSequence(expression.args[0]);
  return false;
}

std::optional<std::string> Analysis::TargetRole(const Expr &expression,
                                                const Expr &message) const {
  if (expression.kind == Expr::Kind::String)
    return expression.text;
  if (const auto *receiver = RoleReceiver(expression);
      receiver && SameExpressionIgnoringLocations(*receiver, message))
    return continuation_mode_ ? "user" : "assistant";
  return std::nullopt;
}

std::optional<bool> Analysis::RoleGuard(const Expr &expression,
                                        const Expr &message) const {
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1) {
    if (auto known = RoleGuard(expression.args[0], message))
      return !*known;
  }
  if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2)
    return std::nullopt;
  if (expression.text == "==" || expression.text == "!=") {
    auto a = TargetRole(expression.args[0], message);
    auto b = TargetRole(expression.args[1], message);
    if (a && b)
      return (*a == *b) == (expression.text == "==");
  }
  auto a = RoleGuard(expression.args[0], message);
  auto b = RoleGuard(expression.args[1], message);
  if (expression.text == "and") {
    if ((a && !*a) || (b && !*b))
      return false;
    if (a && b)
      return *a && *b;
  }
  if (expression.text == "or") {
    if ((a && *a) || (b && *b))
      return true;
    if (a && b)
      return *a || *b;
  }
  return std::nullopt;
}

std::optional<bool> Analysis::RoleGuard(const Expr &expression,
                                        std::string_view message) const {
  return RoleGuard(expression, Name(std::string(message)));
}

bool Analysis::ValidationScan(const Node &loop) const {
  // A continued USER has no full request history. Leave its existing source
  // qualification path unchanged rather than retaining a history scan there.
  if (continuation_mode_ || !validation_raise_builtin_ ||
      loop.kind != Node::Kind::For || loop.predicate ||
      (!Raises(loop.body) && !Raises(loop.otherwise)))
    return false;
  const auto allowed_calls = [&](const Expr &expression) {
    bool allowed = true;
    jinja::VisitSyntax(expression, [&](const Expr &expr) {
      if (expr.kind != Expr::Kind::Call)
        return;
      const bool raises = !expr.args.empty() &&
                          expr.args[0].kind == Expr::Kind::Name &&
                          expr.args[0].text == "raise_exception";
      const bool reads_item =
          expr.args.size() == 2 && expr.args[1].kind == Expr::Kind::String &&
          expr.args[0].kind == Expr::Kind::GetAttr &&
          expr.args[0].text == "get" && expr.args[0].args.size() == 1 &&
          expr.args[0].args[0].kind == Expr::Kind::Name &&
          expr.args[0].args[0].text == loop.text;
      allowed &= raises || reads_item;
    });
    return allowed;
  };
  if (!allowed_calls(loop.expression))
    return false;
  const auto silent = [&](auto &&self, const std::vector<Node> &nodes) -> bool {
    for (const auto &node : nodes) {
      if (!allowed_calls(node.expression))
        return false;
      if (node.kind == Node::Kind::Text) {
        if (!node.text.empty())
          return false;
      } else if (node.kind == Node::Kind::Output) {
        const auto &expr = node.expression;
        if (expr.kind != Expr::Kind::Call || expr.args.size() != 2 ||
            expr.args[0].kind != Expr::Kind::Name ||
            expr.args[0].text != "raise_exception")
          return false;
      } else if (node.kind != Node::Kind::Set && node.kind != Node::Kind::If &&
                 node.kind != Node::Kind::For)
        return false;
      if (node.predicate || !self(self, node.body) ||
          !self(self, node.otherwise))
        return false;
    }
    return true;
  };
  return silent(silent, loop.body) && silent(silent, loop.otherwise);
}

bool Analysis::PrivateValidationFields(const Node &loop) const {
  std::set<std::string> fields;
  jinja::VisitSyntax(
      loop.body,
      [&](const Node &node) {
        if (node.kind == Node::Kind::Set &&
            node.text.find('.') != std::string::npos)
          fields.insert(node.text);
      },
      [](const Expr &) {});
  if (fields.empty())
    return true;
  for (const auto &field : fields)
    if (NamespaceEscapes(ast_.body, field.substr(0, field.find('.'))))
      return false;
  const auto visible = [&](auto &&self,
                           const std::vector<Node> &nodes) -> bool {
    for (const auto &node : nodes) {
      if (&node == &loop)
        continue;
      std::set<std::string> reads;
      References(node.expression, &reads);
      if (node.predicate)
        References(*node.predicate, &reads);
      for (const auto &value : node.defaults)
        References(value, &reads);
      for (const auto &field : fields)
        if (node.text == field || reads.count(field) ||
            reads.count(field.substr(0, field.find('.'))))
          return true;
      if (self(self, node.body) || self(self, node.otherwise))
        return true;
    }
    return false;
  };
  return !visible(visible, ast_.body);
}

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
  std::map<std::string, std::vector<const Node *>> writes;
  std::map<const Node *, std::vector<Expr>> write_guards;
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
        declaration.expression.kind != Expr::Kind::Call ||
        declaration.expression.args.empty() ||
        declaration.expression.args[0].kind != Expr::Kind::Name ||
        declaration.expression.args[0].text != "namespace" ||
        writes[declaration.text].size() != 1 ||
        NamespaceEscapes(nodes, declaration.text))
      continue;
    const auto &constructor = declaration.expression;
    for (size_t index = 1; index < constructor.args.size(); ++index) {
      Expr sequence;
      if (index < constructor.keywords.size() &&
          IntegerIs(constructor.args[index], -1)) {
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
          bool reversed = false;
          if (anchor.kind == Expr::Kind::Slice && anchor.args.size() == 4 &&
              anchor.args[1].kind == Expr::Kind::None &&
              anchor.args[2].kind == Expr::Kind::None &&
              IntegerIs(anchor.args[3], -1)) {
            anchor = anchor.args[0];
            reversed = true;
          }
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
          HistorySearch strict{declaration.text, constructor.keywords[index],
                               "", anchor};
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
        continue;
      }
      if (index < constructor.keywords.size() &&
          IntegerIs(constructor.args[index], 0)) {
        const auto field = declaration.text + "." + constructor.keywords[index];
        const auto &field_writes = writes[field];
        if (field_writes.size() == 1) {
          const auto *write = field_writes.front();
          const auto nonempty_history = [&](const Expr &guard,
                                            const Expr &sequence) {
            if (!IsBinary(guard, "=="))
              return false;
            const auto matches = [&](const Expr &role, const Expr &value) {
              const auto *receiver = RoleReceiver(role);
              return receiver && receiver->kind == Expr::Kind::Filter &&
                     receiver->text == "last" && receiver->args.size() == 1 &&
                     SameExpressionIgnoringLocations(receiver->args[0],
                                                     sequence) &&
                     value.kind == Expr::Kind::String &&
                     value.text != (continuation_mode_ ? "user" : "assistant");
            };
            return matches(guard.args[0], guard.args[1]) ||
                   matches(guard.args[1], guard.args[0]);
          };
          const auto find_loop =
              [&](const auto &self,
                  const std::vector<Node> &body) -> const Node * {
            for (const auto &node : body) {
              if (node.kind == Node::Kind::For && !node.predicate &&
                  node.expression.kind == Expr::Kind::Name &&
                  MessageSequence(node.expression) &&
                  write->offset > node.offset && write->offset < node.end &&
                  Access(write->expression) == "loop.index0" &&
                  std::any_of(write_guards[write].begin(),
                              write_guards[write].end(),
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
            HistorySearch strict{declaration.text, constructor.keywords[index],
                                 "", loop->expression};
            strict.index_write = write;
            strict.requires_match = true;
            strict.loop_end = loop->end;
            if (!UnsupportedMacroHistoryEffect(field, strict))
              history_searches_.push_back(std::move(strict));
          }
        }
        continue;
      }
      if (index >= constructor.keywords.size() ||
          !LastIndex(constructor.args[index], &sequence) ||
          sequence.kind != Expr::Kind::Name || writes.count(sequence.text))
        continue;
      for (size_t flag = 1; flag < constructor.args.size(); ++flag) {
        if (flag >= constructor.keywords.size() ||
            constructor.args[flag].kind != Expr::Kind::Boolean)
          continue;
        HistorySearch search{declaration.text, constructor.keywords[index],
                             constructor.keywords[flag], sequence,
                             BooleanIs(constructor.args[flag], true)};
        for (const auto &node : nodes) {
          if (node.offset <= declaration.offset ||
              node.kind != Node::Kind::For || node.predicate)
            continue;
          Expr iterated = node.expression;
          bool reversed = false;
          if (iterated.kind == Expr::Kind::Slice && iterated.args.size() == 4 &&
              iterated.args[1].kind == Expr::Kind::None &&
              iterated.args[2].kind == Expr::Kind::None &&
              IntegerIs(iterated.args[3], -1)) {
            iterated = iterated.args[0];
            reversed = true;
          }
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
        if (!search.index_write || !search.flag_write ||
            index_writes.size() != 1 || flag_writes.size() != 1 ||
            index_writes[0] != search.index_write ||
            flag_writes[0] != search.flag_write)
          continue;
        if (UnsupportedMacroHistoryEffect(search.root + "." + search.index,
                                          search))
          continue;
        for (const auto &node : nodes) {
          if (node.offset <= search.index_write->offset ||
              node.kind != Node::Kind::If ||
              !SameExpressionIgnoringLocations(node.expression,
                                               SearchFlag(search)))
            continue;
          bool before_body = true;
          for (const auto &earlier : nodes)
            if (earlier.offset > search.index_write->offset &&
                earlier.offset < node.offset &&
                earlier.kind == Node::Kind::For && HasOutput(earlier.body))
              before_body = false;
          if (before_body && node.body.size() == 1 && Raises(node.body) &&
              node.otherwise.empty())
            search.requires_match = true;
        }
        history_searches_.push_back(std::move(search));
      }
    }
  }
}

std::string Analysis::FreshCountName(std::string name) {
  while (source_names_.count(name) || generated_names_.count(name))
    name += '_';
  generated_names_.insert(name);
  return name;
}

Expr Analysis::TargetCounts(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name) {
    const auto found = count_targets_.find(expression.text);
    if (found != count_targets_.end())
      return Name(found->second);
  }
  Expr result = expression;
  for (auto &argument : result.args)
    argument = TargetCounts(argument);
  return result;
}

bool Analysis::CountDependent(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name &&
      (count_targets_.count(expression.text) ||
       count_target_names_.count(expression.text)))
    return true;
  for (const auto &argument : expression.args)
    if (CountDependent(argument))
      return true;
  return false;
}

bool Analysis::CountDependent(const Parts &parts) const {
  for (const auto &part : parts)
    if (CountDependent(part.predicate) ||
        CountDependent(part.value_expression) || CountDependent(part.body) ||
        CountDependent(part.otherwise) || CountDependent(part.body_error) ||
        CountDependent(part.otherwise_error) ||
        CountDependent(part.body_error_statements) ||
        CountDependent(part.otherwise_error_statements))
      return true;
  return false;
}

bool Analysis::CountDependent(const Template &statements) const {
  std::set<std::string> names;
  NodeReferences(statements.body, &names);
  for (const auto &name : names)
    if (count_targets_.count(name) || count_target_names_.count(name))
      return true;
  return false;
}

void Analysis::TargetCounts(std::vector<Node> *nodes) const {
  for (auto &node : *nodes) {
    node.expression = TargetCounts(node.expression);
    if (node.predicate)
      node.predicate = TargetCounts(*node.predicate);
    for (auto &value : node.defaults)
      value = TargetCounts(value);
    TargetCounts(&node.body);
    TargetCounts(&node.otherwise);
  }
}

void Analysis::TargetCounts(Parts *parts) const {
  for (auto &part : *parts) {
    part.predicate = TargetCounts(part.predicate);
    part.value_expression = TargetCounts(part.value_expression);
    part.body_error = TargetCounts(part.body_error);
    part.otherwise_error = TargetCounts(part.otherwise_error);
    TargetCounts(&part.body_error_statements.body);
    TargetCounts(&part.otherwise_error_statements.body);
    TargetCounts(&part.body);
    TargetCounts(&part.otherwise);
  }
}

size_t Analysis::RegisterCount(Expr expression, size_t anchor, bool after,
                               bool start) {
  const auto id = count_definitions_.size();
  CountDefinition definition;
  definition.ordinary = FreshCountName("__text_count_" + std::to_string(id));
  definition.target =
      FreshCountName("__text_target_count_" + std::to_string(id));
  definition.expression = std::move(expression);
  definition.anchor = anchor;
  definition.after = after;
  definition.start = start;
  count_targets_[definition.ordinary] = definition.target;
  count_target_names_.insert(definition.target);
  References(definition.expression, &definitions_[definition.ordinary]);
  selector_binding_expressions_[definition.ordinary] = definition.expression;
  count_definitions_.push_back(std::move(definition));
  return id;
}

void Analysis::FinishTargetCount(size_t id, Expr expression) {
  auto &definition = count_definitions_[id];
  definition.target_expression = std::move(expression);
  References(definition.target_expression, &definitions_[definition.target]);
  selector_binding_expressions_[definition.target] =
      definition.target_expression;
}

size_t Analysis::RegisterSequenceCount(size_t sequence, size_t root,
                                       size_t drop, Expr value, size_t anchor,
                                       bool after, bool start) {
  const auto old = sequence_counts_.find(sequence);
  if (old != sequence_counts_.end())
    return old->second;
  const auto id = RegisterCount(Length(std::move(value)), anchor, after, start);
  sequence_counts_[sequence] = id;
  FinishTargetCount(id, MakeBinary("+", Name(count_definitions_[id].ordinary),
                                   Name(target_missing_)));
  if (drop && sequence_counts_.count(root))
    count_affine_definitions_[count_definitions_[id].target] = MakeBinary(
        "-", Name(count_definitions_[sequence_counts_.at(root)].target),
        MakeInteger(drop));
  return id;
}

void Analysis::EmitCountDefinitions(size_t anchor, bool after, bool start,
                                    std::vector<Node> *out) const {
  for (const auto &definition : count_definitions_) {
    if (definition.anchor != anchor || definition.after != after ||
        definition.start != start)
      continue;
    for (bool target : {false, true}) {
      const auto &name = target ? definition.target : definition.ordinary;
      if (!selector_needed_.count(name))
        continue;
      Node set;
      set.kind = Node::Kind::Set;
      set.text = name;
      set.expression =
          target ? definition.target_expression : definition.expression;
      out->push_back(std::move(set));
    }
  }
}

bool Analysis::PureCountScalar(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name ||
      expression.kind == Expr::Kind::Integer ||
      expression.kind == Expr::Kind::Boolean)
    return true;
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1)
    return PureCountScalar(expression.args[0]);
  if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2)
    return false;
  if (expression.text != "+" && expression.text != "-" &&
      expression.text != ">" && expression.text != ">=" &&
      expression.text != "<" && expression.text != "<=" &&
      expression.text != "==" && expression.text != "!=" &&
      expression.text != "and" && expression.text != "or")
    return false;
  return PureCountScalar(expression.args[0]) &&
         PureCountScalar(expression.args[1]);
}

std::optional<Analysis::CountAffine>
Analysis::AffineCount(const Expr &expression,
                      std::set<std::string> visiting) const {
  if (const auto number = GuardInteger(expression))
    return CountAffine{{}, *number};
  if (expression.kind == Expr::Kind::Name) {
    const auto definition = count_affine_definitions_.find(expression.text);
    if (definition != count_affine_definitions_.end()) {
      if (!visiting.insert(expression.text).second)
        return std::nullopt;
      return AffineCount(definition->second, std::move(visiting));
    }
    if (count_target_names_.count(expression.text) ||
        count_targets_.count(expression.text))
      return CountAffine{{{expression.text, 1}}, 0};
    return std::nullopt;
  }
  if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2 ||
      (expression.text != "+" && expression.text != "-"))
    return std::nullopt;
  auto a = AffineCount(expression.args[0], visiting);
  const auto b = AffineCount(expression.args[1], std::move(visiting));
  if (!a || !b)
    return std::nullopt;
  const bool add = expression.text == "+";
  if (add ? __builtin_add_overflow(a->constant, b->constant, &a->constant)
          : __builtin_sub_overflow(a->constant, b->constant, &a->constant))
    return std::nullopt;
  for (const auto &[name, coefficient] : b->terms) {
    auto &term = a->terms[name];
    if (add ? __builtin_add_overflow(term, coefficient, &term)
            : __builtin_sub_overflow(term, coefficient, &term))
      return std::nullopt;
    if (!term)
      a->terms.erase(name);
  }
  return a;
}

std::optional<bool> Analysis::CountComparison(const std::string &op,
                                              const Expr &left,
                                              const Expr &right) const {
  const auto a = AffineCount(left), b = AffineCount(right);
  if (!a || !b || a->terms != b->terms)
    return std::nullopt;
  if (op == "==")
    return a->constant == b->constant;
  if (op == "!=")
    return a->constant != b->constant;
  if (op == ">")
    return a->constant > b->constant;
  if (op == ">=")
    return a->constant >= b->constant;
  if (op == "<")
    return a->constant < b->constant;
  if (op == "<=")
    return a->constant <= b->constant;
  return std::nullopt;
}

bool Analysis::DirectTarget(const Context &context) const {
  return context.target && !context.namespace_effects && !projection_mode_ &&
         !context.continued_user && macro_stack_.empty() &&
         !context.loops.empty() &&
         context.loops.back().first == Origin::Messages;
}

bool Analysis::EmptyTargetTail(const Expr &iterator, Path &path,
                               const Context &context) {
  if (!DirectTarget(context) || iterator.kind != Expr::Kind::Slice ||
      iterator.args.size() != 4 || iterator.args[0].kind != Expr::Kind::Name ||
      iterator.args[2].kind != Expr::Kind::None ||
      (iterator.args[3].kind != Expr::Kind::None &&
       !IntegerIs(iterator.args[3], 1)))
    return false;
  const auto loop = path.bindings.find("loop");
  if (loop == path.bindings.end() || loop->second.origin != Origin::Loop ||
      loop->second.loop_owner != context.target_loop)
    return false;
  const auto ordinal = [](const Expr &value, const char *name) {
    return MemberName(value) == name && !value.args.empty() &&
           value.args[0].kind == Expr::Kind::Name &&
           value.args[0].text == "loop";
  };
  const auto &start = iterator.args[1];
  // Restrict eager evaluation to the owned loop ordinal and literal addition;
  // resolving an arbitrary macro/call first could erase its source effects.
  if (!ordinal(start, "index") &&
      !(IsBinary(start, "+") && ordinal(start.args[0], "index0") &&
        IntegerIs(start.args[1], 1)))
    return false;
  // Resolve the base before Slice assigns its own derived sequence identity.
  const Value base = Resolve(iterator.args[0], path, context);
  if (!IsAppendPreservingSequence(base) ||
      base.sequence != context.target_sequence)
    return false;
  const auto count = sequence_counts_.find(base.sequence);
  if (count == sequence_counts_.end())
    return false;
  const auto bound = Resolve(start, path, context);
  const auto length =
      TargetCounts(Name(count_definitions_[count->second].ordinary));
  return CountComparison("==", bound.expression, length) == true;
}

bool Analysis::LiteralNamespace(const Node &node, const Path &path) const {
  const auto &call = node.expression;
  if (call.kind != Expr::Kind::Call || call.args.empty() ||
      call.args[0].kind != Expr::Kind::Name ||
      call.args[0].text != "namespace" ||
      call.keywords.size() != call.args.size() || macros_.count("namespace") ||
      path.bindings.count("namespace"))
    return false;
  std::set<std::string> fields;
  for (size_t i = 1; i < call.args.size(); ++i) {
    const auto kind = call.args[i].kind;
    if (call.keywords[i].empty() || !fields.insert(call.keywords[i]).second ||
        (kind != Expr::Kind::None && kind != Expr::Kind::Boolean &&
         kind != Expr::Kind::Integer && kind != Expr::Kind::String))
      return false;
  }
  return true;
}

bool Analysis::SnapshotNamespace(const Node &node, Path *path,
                                 const Context &context) {
  if (!DirectTarget(context))
    return false;
  const auto primitive = [](const Expr &e) {
    return e.kind == Expr::Kind::None || e.kind == Expr::Kind::Boolean ||
           e.kind == Expr::Kind::Integer || e.kind == Expr::Kind::String;
  };
  const auto &call = node.expression;
  if (call.kind != Expr::Kind::Call || call.args.empty() ||
      call.args[0].kind != Expr::Kind::Name ||
      call.args[0].text != "namespace" ||
      call.keywords.size() != call.args.size() || macros_.count("namespace") ||
      path->bindings.count("namespace"))
    return false;
  std::set<std::string> fields;
  // Check the whole constructor before resolving any value. The only new
  // expression is a literal dictionary indexed by the direct target role.
  for (size_t i = 1; i < call.args.size(); ++i) {
    const auto &e = call.args[i];
    if (call.keywords[i].empty() || !fields.insert(call.keywords[i]).second)
      return false;
    if (primitive(e))
      continue;
    if (e.kind != Expr::Kind::GetItem || e.args.size() != 2 ||
        e.args[0].kind != Expr::Kind::Name ||
        e.args[1].kind != Expr::Kind::GetAttr || e.args[1].text != "role" ||
        e.args[1].args.size() != 1 ||
        e.args[1].args[0].kind != Expr::Kind::Name)
      return false;
    const auto map = path->bindings.find(e.args[0].text);
    const auto message = path->bindings.find(e.args[1].args[0].text);
    if (map == path->bindings.end() || !map->second.literal_mapping ||
        message == path->bindings.end() ||
        message->second.origin != Origin::Message ||
        !message->second.generated_record ||
        std::any_of(map->second.literal_mapping->args.begin(),
                    map->second.literal_mapping->args.end(),
                    [&](const Expr &entry) { return !primitive(entry); }))
      return false;
  }
  std::vector<Value> values;
  for (size_t i = 1; i < call.args.size(); ++i) {
    const auto &initializer = call.args[i];
    Value value;
    if (primitive(initializer)) {
      value = Resolve(initializer, *path, context);
    } else {
      const auto key = Resolve(initializer.args[1], *path, context);
      if (!key.string)
        return false;
      const auto &entries =
          path->bindings.at(initializer.args[0].text).literal_mapping->args;
      if (entries.size() % 2)
        return false;
      bool found = false;
      // Literal dictionary construction uses the last duplicate key.
      for (size_t j = entries.size(); j; j -= 2) {
        if (entries[j - 2].kind != Expr::Kind::String)
          return false;
        if (!found && entries[j - 2].text == *key.string) {
          value = Resolve(entries[j - 1], *path, context);
          found = true;
        }
      }
      if (!found)
        return false;
    }
    if (!primitive(value.expression))
      return false;
    values.push_back(std::move(value));
  }
  for (size_t i = 1; i < call.args.size(); ++i)
    path->namespace_literals[{node.offset, call.keywords[i]}] =
        std::move(values[i - 1]);
  return true;
}

bool Analysis::NamespaceUnwritten(const Node &constructor,
                                  std::string_view member,
                                  const Path &path) const {
  if (NamespaceEscapes(ast_.body, constructor.text))
    return false;
  bool owned = true;
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (node.kind != Node::Kind::Set && node.kind != Node::Kind::Capture)
          return;
        if (node.text == constructor.text && &node != &constructor)
          owned = false;
        const bool field_write =
            node.text.compare(0, constructor.text.size() + 1,
                              constructor.text + ".") == 0;
        if (field_write)
          for (const auto &[name, macro] : macros_)
            if (macro->offset <= node.offset && node.end <= macro->end)
              owned = false;
        if (field_write &&
            std::none_of(path.unreachable.begin(), path.unreachable.end(),
                         [&](const auto &range) {
                           return range.begin <= node.offset &&
                                  node.end <= range.end;
                         })) {
          const auto written = node.text.substr(constructor.text.size() + 1);
          const auto effect =
              path.namespace_effects.find({constructor.offset, written});
          // A disjoint write is harmless only when its primitive evaluation
          // and source guards have already qualified as a literal version.
          if (written == member || written.find('.') != std::string::npos ||
              effect == path.namespace_effects.end() ||
              !effect->second.target_write || !effect->second.valid)
            owned = false;
        }
      },
      [](const Expr &) {});
  return owned;
}

const Node *Analysis::NamespaceConstructor(size_t identity) const {
  const Node *result = nullptr;
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (node.offset == identity && node.kind == Node::Kind::Set)
          result = &node;
      },
      [](const Expr &) {});
  return result;
}

bool Analysis::OwnedTargetField(const Node &constructor,
                                std::string_view member,
                                const Node *only_write) const {
  if (NamespaceEscapes(ast_.body, constructor.text))
    return false;
  bool owned = true;
  const auto inspect = [&](auto &&self, const std::vector<Node> &nodes,
                           bool macro) -> void {
    for (const auto &node : nodes) {
      const bool in_macro = macro || node.kind == Node::Kind::Macro;
      if (!in_macro && &node != &constructor &&
          (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture ||
           node.kind == Node::Kind::For) &&
          node.text == constructor.text)
        owned = false;
      if (!in_macro &&
          node.text == constructor.text + "." + std::string(member) &&
          (only_write ? &node != only_write
                      : (node.kind != Node::Kind::Set ||
                         (node.expression.kind != Expr::Kind::None &&
                          node.expression.kind != Expr::Kind::Boolean &&
                          node.expression.kind != Expr::Kind::Integer &&
                          node.expression.kind != Expr::Kind::String))))
        owned = false;
      if (in_macro &&
          (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture)) {
        const auto dot = node.text.find('.');
        if (dot != std::string::npos && node.text.substr(dot + 1) == member)
          owned = false;
      }
      self(self, node.body, in_macro);
      self(self, node.otherwise, in_macro);
    }
  };
  inspect(inspect, ast_.body, false);
  return owned;
}

bool Analysis::BooleanHistoryField(size_t identity,
                                   std::string_view member) const {
  const auto *constructor = NamespaceConstructor(identity);
  if (!constructor || !OwnedTargetField(*constructor, member))
    return false;
  const auto &init = constructor->expression;
  if (init.keywords.size() != init.args.size())
    return false;
  bool boolean = false;
  for (size_t i = 1; i < init.args.size(); ++i)
    if (init.keywords[i] == member)
      boolean = init.args[i].kind == Expr::Kind::Boolean;
  if (!boolean)
    return false;
  const auto target = constructor->text + "." + std::string(member);
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (node.kind == Node::Kind::Set && node.text == target &&
            node.expression.kind != Expr::Kind::Boolean)
          boolean = false;
      },
      [](const Expr &) {});
  return boolean;
}

// One write, at the end of the only branch which can change the field.
// After its first iteration the value is independent of every call record.
std::optional<Analysis::CallLatch>
Analysis::FindCallLatch(const Node &loop, const Path &path,
                        const Context &context) const {
  const bool target_scope =
      DirectTarget(context) ||
      (context.target && !context.namespace_effects && !projection_mode_ &&
       !context.continued_user && macro_stack_.empty() &&
       context.field_scope == Context::FieldScope::Future);
  if (!target_scope || !loop.otherwise.empty())
    return std::nullopt;
  for (const auto &branch : loop.body) {
    if (branch.kind != Node::Kind::If)
      continue;
    const bool inverted = branch.expression.kind == Expr::Kind::Unary &&
                          branch.expression.text == "not" &&
                          branch.expression.args.size() == 1;
    const auto &condition =
        inverted ? branch.expression.args[0] : branch.expression;
    const auto access = Access(condition);
    const auto member = MemberName(condition);
    const auto root = access && member
                          ? path.bindings.find(access->substr(
                                0, access->size() - member->size() - 1))
                          : path.bindings.end();
    if (root == path.bindings.end() || !root->second.namespace_identity)
      continue;
    const auto id = *root->second.namespace_identity;
    if (!BooleanHistoryField(id, *member))
      continue;
    for (bool yes : {true, false}) {
      const auto &arm = yes ? branch.body : branch.otherwise;
      if (arm.empty())
        continue;
      const auto &write = arm.back();
      const bool settled = yes == inverted;
      if (write.kind != Node::Kind::Set || write.text != *access ||
          write.expression.kind != Expr::Kind::Boolean ||
          (write.expression.text == "true") != settled)
        continue;
      size_t writes = 0;
      jinja::VisitSyntax(
          loop.body,
          [&](const Node &node) {
            if (node.kind == Node::Kind::Set && node.text == *access)
              ++writes;
          },
          [](const Expr &) {});
      if (writes != 1)
        return std::nullopt;
      const auto prior = path.namespace_effects.find({id, *member});
      if (prior != path.namespace_effects.end() &&
          (!prior->second.valid || !prior->second.value.boolean))
        return std::nullopt;
      Expr history =
          jinja::MakeMember(root->second.expression, member->c_str());
      if (prior != path.namespace_effects.end())
        history = prior->second.value.expression;
      return CallLatch{{id, *member}, std::move(history), settled};
    }
  }
  return std::nullopt;
}

void Analysis::TargetFieldWrite(const Node &node, Path *path,
                                const Context &context, bool invalidate) {
  if (!context.target || context.namespace_effects || projection_mode_ ||
      context.continued_user)
    return;
  const auto dot = node.text.find('.');
  if (dot == std::string::npos ||
      node.text.find('.', dot + 1) != std::string::npos)
    return;
  const auto root = path->bindings.find(node.text.substr(0, dot));
  if (root == path->bindings.end() || !root->second.namespace_identity)
    return;
  const Node *constructor =
      NamespaceConstructor(*root->second.namespace_identity);
  if (!constructor)
    return;
  const auto member = node.text.substr(dot + 1);
  const auto key = std::make_pair(*root->second.namespace_identity, member);
  const auto prior = path->namespace_effects.find(key);
  if (context.field_scope == Context::FieldScope::Request &&
      !root->second.literal_namespace &&
      (prior == path->namespace_effects.end() || !prior->second.target_write))
    return;
  if (!DirectTarget(context) &&
      (prior == path->namespace_effects.end() || !prior->second.target_write))
    return;
  auto &version = path->namespace_effects[key];
  version.previous = {
      Origin::Request,
      jinja::MakeMember(root->second.expression, member.c_str())};
  version.value = version.previous;
  version.target_write = node.offset + 1;
  version.valid = false;
  const auto kind = node.expression.kind;
  if (invalidate || !DirectTarget(context) || node.kind != Node::Kind::Set ||
      !LiteralNamespace(*constructor, *path) ||
      !OwnedTargetField(*constructor, member) ||
      (kind != Expr::Kind::None && kind != Expr::Kind::Boolean &&
       kind != Expr::Kind::Integer && kind != Expr::Kind::String))
    return;
  version.value = Resolve(node.expression, *path, context);
  version.valid = true;
}

void Analysis::InvalidateNestedFields(const std::vector<Node> &nodes,
                                      Path *path, const Context &context) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue;
    if (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture)
      TargetFieldWrite(node, path, context, true);
    InvalidateNestedFields(node.body, path, context);
    InvalidateNestedFields(node.otherwise, path, context);
  }
}

std::optional<Value> Analysis::AppendedMessageList(const Node &node, Path &path,
                                                   const Context &context) {
  if (!context.namespace_effects)
    return std::nullopt;
  const auto &expr = node.expression;
  const auto dot = node.text.find('.');
  if (dot == std::string::npos || expr.kind != Expr::Kind::Binary ||
      expr.text != "+" || expr.args.size() != 2 ||
      Access(expr.args[0]) != node.text ||
      expr.args[1].kind != Expr::Kind::List || expr.args[1].args.size() != 1 ||
      expr.args[1].args[0].kind != Expr::Kind::Name)
    return std::nullopt;
  const auto message = path.bindings.find(expr.args[1].args[0].text);
  const auto root = path.bindings.find(node.text.substr(0, dot));
  if (message == path.bindings.end() ||
      message->second.origin != Origin::Message ||
      root == path.bindings.end() || !root->second.namespace_identity)
    return std::nullopt;
  const auto *initial = NamespaceConstructor(*root->second.namespace_identity);
  const auto field = node.text.substr(dot + 1);
  if (!initial || NamespaceEscapes(ast_.body, initial->text) ||
      path.namespace_effects.count({initial->offset, field}))
    return std::nullopt;
  const auto &constructor = initial->expression;
  for (size_t i = 1; i < constructor.args.size(); ++i) {
    if (constructor.keywords[i] != field ||
        constructor.args[i].kind != Expr::Kind::List ||
        !constructor.args[i].args.empty())
      continue;
    const auto key = std::make_pair(initial->offset, field);
    auto id = appended_message_lists_.find(key);
    if (id == appended_message_lists_.end())
      id = appended_message_lists_.emplace(key, ++next_sequence_).first;
    Value result{Origin::Messages, expr.args[0]};
    result.sequence = result.count_root = id->second;
    return result;
  }
  return std::nullopt;
}

void Analysis::RecordLastCondition(size_t offset, const Expr &condition) {
  const auto [entry, inserted] =
      completion_last_conditions_.emplace(offset, condition);
  if (!inserted && !SameExpressionIgnoringLocations(entry->second, condition))
    completion_rewrite_diagnostics_[offset] =
        "a401 completion cannot snapshot divergent last-sensitive source predicates";
}

bool Analysis::RetainPreviousRole(const Node &loop, Path *path,
                                  const Context &context) {
  // Recognize a reverse search that records the role of the first non-
  // excluded historical row. The target's role and payload never enter it.
  const auto &range = loop.expression;
  if (!DirectTarget(context) || loop.predicate || !loop.otherwise.empty() ||
      range.kind != Expr::Kind::Call || range.args.size() != 4 ||
      Access(range.args[0]) != "range" || path->bindings.count("range") ||
      macros_.count("range") || !IntegerIs(range.args[2], -1) ||
      !IntegerIs(range.args[3], -1) || loop.body.size() != 1)
    return false;
  const auto &start = range.args[1];
  const auto &pending = loop.body.front();
  if (!IsBinary(start, "-") || Access(start.args[0]) != "loop.index0" ||
      !IntegerIs(start.args[1], 1) || pending.kind != Node::Kind::If ||
      !pending.otherwise.empty() || pending.body.size() != 1 ||
      pending.expression.kind != Expr::Kind::Unary ||
      pending.expression.text != "not" || pending.expression.args.size() != 1)
    return false;
  const auto &qualified = pending.body.front();
  const auto &condition = qualified.expression;
  if (qualified.kind != Node::Kind::If || !qualified.otherwise.empty() ||
      qualified.body.size() != 2 || condition.kind != Expr::Kind::Binary ||
      condition.text != "!=" || condition.args.size() != 2 ||
      condition.args[1].kind != Expr::Kind::String)
    return false;
  const auto &role = qualified.body[0], &found = qualified.body[1];
  const Expr *record = RoleReceiver(condition.args[0]);
  if (!record || record->kind != Expr::Kind::GetItem ||
      record->args.size() != 2 || Access(record->args[1]) != loop.text ||
      !SameExpressionIgnoringLocations(record->args[0], context.messages) ||
      role.kind != Node::Kind::Set || found.kind != Node::Kind::Set ||
      !SameExpressionIgnoringLocations(role.expression, condition.args[0]) ||
      Access(pending.expression.args[0]) != found.text ||
      !BooleanIs(found.expression, true))
    return false;
  const auto dot = role.text.find('.');
  if (dot == std::string::npos ||
      found.text.rfind(role.text.substr(0, dot + 1), 0) != 0)
    return false;
  const auto root = path->bindings.find(role.text.substr(0, dot));
  if (root == path->bindings.end() || !root->second.literal_namespace)
    return false;
  const auto *initial = root->second.literal_namespace;
  const auto field = role.text.substr(dot + 1);
  const auto id = initial->offset;
  const auto prior_role = path->namespace_literals.find({id, field});
  const auto prior_found =
      path->namespace_literals.find({id, found.text.substr(dot + 1)});
  if (prior_role == path->namespace_literals.end() ||
      prior_role->second.expression.kind != Expr::Kind::None ||
      prior_found == path->namespace_literals.end() ||
      Truth(prior_found->second) != false ||
      !OwnedTargetField(*initial, field, &role) ||
      !OwnedTargetField(*initial, found.text.substr(dot + 1), &found))
    return false;
  auto index = Resolve(start.args[0], *path, context).expression;
  Expr prefix;
  prefix.kind = Expr::Kind::Slice;
  prefix.args = {context.messages, Expr{}, std::move(index), Expr{}};
  const auto filter = [](std::string name, std::vector<Expr> args) {
    Expr value;
    value.kind = Expr::Kind::Filter;
    value.text = std::move(name);
    value.args = std::move(args);
    return value;
  };
  Expr roles = filter("map", {std::move(prefix), MakeString("role")});
  roles.keywords = {"", "attribute"};
  Expr eligible = filter(
      "reject", {std::move(roles), MakeString("equalto"), condition.args[1]});
  const Expr has_role =
      MakeBinary(">", Length(filter("list", {eligible})), MakeInteger(0));
  Expr previous =
      filter("default",
             {filter("last", {filter("list", {std::move(eligible)})}), Expr{}});
  path->namespace_effects[{id, field}] = {
      {Origin::Request, std::move(previous)},
      prior_role->second,
      loop.offset + 1,
      true};
  path->namespace_effects[{id, found.text.substr(dot + 1)}] = {
      {Origin::Request, has_role}, prior_found->second, loop.offset + 1, true};
  return true;
}

bool Analysis::RootMessageSequence(const Expr &expression,
                                   const Path &path) const {
  if (expression.kind != Expr::Kind::Name)
    return false;
  const auto binding = path.bindings.find(expression.text);
  return binding != path.bindings.end() &&
         binding->second.origin == Origin::Messages &&
         binding->second.root_index_identity;
}

// Finite positive role sets, all excluding the actual appended target role.
// Return their one unchanged root-message index; no arbitrary list analysis.
std::optional<int64_t> Analysis::PrefixRoleIndex(const Expr &expression,
                                                 const Path &path) const {
  if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2)
    return std::nullopt;
  if (expression.text == "or") {
    const auto a = PrefixRoleIndex(expression.args[0], path);
    const auto b = PrefixRoleIndex(expression.args[1], path);
    return a && b && *a == *b ? a : std::nullopt;
  }
  const auto &role = expression.args[0];
  const auto member = MemberName(role);
  if (!member || *member != "role" || role.args.empty())
    return std::nullopt;
  const auto &item = role.args[0];
  if (item.kind != Expr::Kind::GetItem || item.args.size() != 2 ||
      !RootMessageSequence(item.args[0], path))
    return std::nullopt;
  const auto index = GuardInteger(item.args[1]);
  if (!index || *index < 0)
    return std::nullopt;
  const auto target = continuation_mode_ ? "user" : "assistant";
  const auto excluded = [&](const Expr &value) {
    return value.kind == Expr::Kind::String && value.text != target;
  };
  const auto &roles = expression.args[1];
  if (expression.text == "==")
    return excluded(roles) ? index : std::nullopt;
  if (expression.text == "in" &&
      (roles.kind == Expr::Kind::List || roles.kind == Expr::Kind::Tuple) &&
      !roles.args.empty() &&
      std::all_of(roles.args.begin(), roles.args.end(), excluded))
    return index;
  return std::nullopt;
}

bool Analysis::GuardProvesPrefixRole(const Expr &guard, const Expr &role,
                                     const Path &path) const {
  if (guard.kind == Expr::Kind::Name) {
    const auto snapshot = selector_binding_expressions_.find(guard.text);
    return snapshot != selector_binding_expressions_.end() &&
           GuardProvesPrefixRole(snapshot->second, role, path);
  }
  if (IsBinary(guard, "and"))
    return GuardProvesPrefixRole(guard.args[0], role, path) ||
           GuardProvesPrefixRole(guard.args[1], role, path);
  return PrefixRoleIndex(guard, path) == std::optional<int64_t>(0) &&
         SameExpressionIgnoringLocations(guard.args[0], role);
}

bool Analysis::PrefixBindingUnchanged(std::string_view name,
                                      size_t before) const {
  bool rebound = false;
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (node.offset > before && node.offset < current_statement_ &&
            node.text == name &&
            (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture ||
             node.kind == Node::Kind::For))
          rebound = true;
      },
      [](const Expr &) {});
  return !rebound;
}

bool Analysis::PrefixInputStable(const Expr &expression, const Path &path,
                                 std::set<std::string> visiting,
                                 size_t before) const {
  if (before == std::string_view::npos)
    before = current_statement_;
  // Check temporal identity before any shortcut consults current bindings,
  // including namespace members and the guarded root-head proof.
  if (expression.kind == Expr::Kind::Name &&
      !PrefixBindingUnchanged(expression.text, before))
    return false;
  if ((expression.kind == Expr::Kind::GetAttr ||
       expression.kind == Expr::Kind::GetItem) &&
      !expression.args.empty() && expression.args[0].kind == Expr::Kind::Name &&
      !PrefixBindingUnchanged(expression.args[0].text, before))
    return false;
  // An explicit role guard proves this original head survives appending the
  // target even for an initially empty history. No other indexed history
  // access inherits that fact.
  if (expression.kind == Expr::Kind::GetItem && expression.args.size() == 2 &&
      RootMessageSequence(expression.args[0], path) &&
      IntegerIs(expression.args[1], 0)) {
    const auto proves_head = [&](auto &&self, const Expr &guard) -> bool {
      if (guard.kind == Expr::Kind::Name) {
        const auto found = selector_binding_expressions_.find(guard.text);
        return found != selector_binding_expressions_.end() &&
               self(self, found->second);
      }
      if (IsBinary(guard, "and"))
        return self(self, guard.args[0]) || self(self, guard.args[1]);
      return PrefixRoleIndex(guard, path) == std::optional<int64_t>(0);
    };
    return std::any_of(
        path.guards.begin(), path.guards.end(),
        [&](const Expr &guard) { return proves_head(proves_head, guard); });
  }
  if (const auto member = MemberName(expression);
      member && !expression.args.empty() &&
      expression.args[0].kind == Expr::Kind::Name) {
    const auto root = path.bindings.find(expression.args[0].text);
    if (root != path.bindings.end() && root->second.namespace_identity) {
      const auto *constructor =
          NamespaceConstructor(*root->second.namespace_identity);
      if (!constructor || path.bindings.count("namespace") ||
          macros_.count("namespace") ||
          NamespaceEscapes(ast_.body, constructor->text))
        return false;
      const auto key = constructor->text + "." + *member;
      // A private field is stable by induction from its constructor through
      // stable guards/iterables and assignments. This is not its value.
      if (!visiting.insert(key).second)
        return true;
      bool initialized = false;
      for (size_t i = 1; i < constructor->expression.args.size(); ++i)
        if (constructor->expression.keywords[i] == *member)
          initialized = PrefixInputStable(constructor->expression.args[i], path,
                                          visiting, constructor->offset);
      bool stable = initialized;
      const auto writes_field = [&](auto &&self,
                                    const std::vector<Node> &nodes) -> bool {
        for (const auto &node : nodes)
          if (node.text == key || self(self, node.body) ||
              self(self, node.otherwise))
            return true;
        return false;
      };
      const auto check = [&](auto &&self, const std::vector<Node> &nodes,
                             bool in_macro) -> void {
        for (const auto &node : nodes) {
          const bool macro = in_macro || node.kind == Node::Kind::Macro;
          if (macro && node.text == key)
            stable = false;
          if (!macro && node.offset > constructor->offset &&
              node.offset < current_statement_) {
            if (node.text == constructor->text &&
                (node.kind == Node::Kind::Set ||
                 node.kind == Node::Kind::Capture ||
                 node.kind == Node::Kind::For))
              stable = false;
            if (node.text == key)
              stable &= node.kind == Node::Kind::Set &&
                        PrefixInputStable(node.expression, path, visiting,
                                          node.offset);
            if ((node.kind == Node::Kind::If || node.kind == Node::Kind::For) &&
                (writes_field(writes_field, node.body) ||
                 writes_field(writes_field, node.otherwise))) {
              stable &= PrefixInputStable(node.expression, path, visiting,
                                          node.offset);
              if (node.predicate)
                stable &= PrefixInputStable(*node.predicate, path, visiting,
                                            node.offset);
              // Do not reinterpret an inherited proof name as a loop local.
              if (node.kind == Node::Kind::For &&
                  (path.bindings.count(node.text) ||
                   node.text.find(',') != std::string::npos))
                stable = false;
            }
          }
          self(self, node.body, macro);
          self(self, node.otherwise, macro);
        }
      };
      check(check, ast_.body, false);
      return stable;
    }
  }
  if (expression.kind == Expr::Kind::Name) {
    const auto binding = path.bindings.find(expression.text);
    if (binding == path.bindings.end())
      return expression.text != "add_generation_prompt" &&
             expression.text != "loop";
    if (binding->second.origin != Origin::Request ||
        !visiting.insert(expression.text).second)
      return false;
    if (binding->second.append_invariant)
      return true;
    return PrefixInputStable(binding->second.expression, path,
                             std::move(visiting), before);
  }
  // No arbitrary calls/namespace effects gain admission from Request origin.
  // Pure operators, literal containers, filters and field reads retain their
  // ordinary source evaluation; their inputs must each have this proof.
  if (expression.kind == Expr::Kind::Call)
    return false;
  return std::all_of(expression.args.begin(), expression.args.end(),
                     [&](const Expr &arg) {
                       return PrefixInputStable(arg, path, visiting, before);
                     });
}

bool Analysis::FixedNonassistantPrefix(const Expr &prefix, Path &path) {
  for (const auto &item : prefix.args) {
    if (item.kind != Expr::Kind::Dict || item.args.size() % 2)
      return false;
    bool found_role = false;
    for (size_t i = 0; i < item.args.size(); i += 2) {
      if (item.args[i].kind != Expr::Kind::String)
        return false;
      if (item.args[i].text != "role") {
        if (!PrefixInputStable(item.args[i + 1], path))
          return false;
        continue;
      }
      if (found_role)
        return false;
      found_role = true;
      if (!PrefixInputStable(item.args[i + 1], path))
        return false;
      const auto role = Resolve(item.args[i + 1], path, {});
      if (role.string &&
          (*role.string == "system" || *role.string == "developer"))
        continue;
      if (!std::any_of(
              path.guards.begin(), path.guards.end(), [&](const Expr &guard) {
                return GuardProvesPrefixRole(guard, role.expression, path);
              }))
        return false;
    }
    if (!found_role)
      return false;
  }
  return true;
}

bool Analysis::GuardedPrefixRole(const Expr &guard, const Path &path) const {
  if (!IsBinary(guard, "and") || guard.args[0].kind != Expr::Kind::Name)
    return false;
  const auto &record = guard.args[0];
  const auto binding = path.bindings.find(record.text);
  if (binding == path.bindings.end())
    return false;
  const auto &value = binding->second.expression;
  if (value.kind != Expr::Kind::Conditional || value.args.size() != 3 ||
      value.args[2].kind != Expr::Kind::None)
    return false;
  const auto &exists = value.args[0], &item = value.args[1];
  if (item.kind != Expr::Kind::GetItem || item.args.size() != 2 ||
      !RootMessageSequence(item.args[0], path) ||
      !PrefixBindingUnchanged(item.args[0].text, value.offset) ||
      exists.kind != Expr::Kind::Binary || exists.text != ">" ||
      exists.args.size() != 2)
    return false;
  const auto index = GuardInteger(item.args[1]);
  if (!index || *index < 0 || GuardInteger(exists.args[1]) != index)
    return false;
  const auto &test_size = exists.args[0];
  const auto cached = selector_binding_expressions_.find(test_size.text);
  const auto &length = test_size.kind == Expr::Kind::Name &&
                               cached != selector_binding_expressions_.end()
                           ? cached->second
                           : test_size;
  if (!SameExpressionIgnoringLocations(length, Length(item.args[0])))
    return false;
  // Appending a record can only change this option from None to the target.
  // Positive role tests excluding the target are false in both cases.
  const auto only_other_roles = [&](auto &&self, const Expr &test) -> bool {
    if (test.kind != Expr::Kind::Binary || test.args.size() != 2)
      return false;
    if (test.text == "or")
      return self(self, test.args[0]) && self(self, test.args[1]);
    const auto *receiver = RoleReceiver(test.args[0]);
    return test.text == "==" && receiver &&
           SameExpressionIgnoringLocations(*receiver, record) &&
           test.args[1].kind == Expr::Kind::String &&
           test.args[1].text != (continuation_mode_ ? "user" : "assistant");
  };
  return only_other_roles(only_other_roles, guard.args[1]);
}

bool Analysis::BoundedHistoryPrefix(const Expr &bound, const Expr &base,
                                    const Path &path,
                                    size_t slice_offset) const {
  if (bound.kind == Expr::Kind::Name && RootMessageSequence(base, path)) {
    const auto found = path.bindings.find(bound.text);
    if (found != path.bindings.end() && found->second.guarded_head_skip)
      return true;
  }
  const auto member = MemberName(bound);
  if (!member || bound.args.empty() || bound.args[0].kind != Expr::Kind::Name ||
      base.kind != Expr::Kind::Name || base.text != "messages" ||
      !RootMessageSequence(base, path))
    return false;
  const auto root = path.bindings.find(bound.args[0].text);
  if (root == path.bindings.end() || !root->second.namespace_identity)
    return false;
  const auto *constructor =
      NamespaceConstructor(*root->second.namespace_identity);
  if (!constructor || constructor->text != bound.args[0].text)
    return false;
  const Expr &init = constructor->expression;
  if (init.kind != Expr::Kind::Call || init.args.empty() ||
      init.args[0].kind != Expr::Kind::Name ||
      init.args[0].text != "namespace" ||
      init.keywords.size() != init.args.size())
    return false;
  bool starts_at_zero = false;
  for (size_t i = 1; i < init.args.size(); ++i)
    if (init.keywords[i] == *member)
      starts_at_zero = IntegerIs(init.args[i], 0);
  if (!starts_at_zero)
    return false;
  const auto field = constructor->text + "." + *member;
  // A single increment under a guard excluding the appended role ensures
  // 0 <= count <= historical length, even if the preceding history is empty.
  for (const auto &loop : ast_.body) {
    if (loop.kind != Node::Kind::For || loop.offset <= constructor->offset ||
        loop.end > slice_offset || loop.predicate || !loop.otherwise.empty() ||
        !loop.loop_exit.empty() ||
        !jinja::SameExpressionIgnoringLocations(loop.expression, base))
      continue;
    const auto &body = loop.body;
    if (body.empty() || body.size() > 2)
      continue;
    const auto &branch = body.back();
    if (branch.kind != Node::Kind::If || branch.body.size() != 1)
      continue;
    const auto &write = branch.body.front();
    if (write.kind != Node::Kind::Set || write.text != field ||
        write.expression.kind != Expr::Kind::Binary ||
        write.expression.text != "+" || write.expression.args.size() != 2 ||
        Access(write.expression.args[0]) != field ||
        !IntegerIs(write.expression.args[1], 1))
      continue;
    const Node *local = body.size() == 2 ? &body.front() : nullptr;
    if (local && (local->kind != Node::Kind::Set ||
                  local->text.find('.') != std::string::npos ||
                  local->text == loop.text))
      continue;
    const auto excludes_target = [&](auto &&self, const Expr &guard,
                                     bool resolve_local) -> bool {
      if (resolve_local && local && guard.kind == Expr::Kind::Name &&
          guard.text == local->text)
        return self(self, local->expression, false);
      if (guard.kind != Expr::Kind::Binary || guard.args.size() != 2)
        return false;
      const auto &a = guard.args[0], &b = guard.args[1];
      if (guard.text == "and")
        return self(self, a, resolve_local) || self(self, b, resolve_local);
      if (guard.text == "or")
        return self(self, a, resolve_local) && self(self, b, resolve_local);
      const auto *message = RoleReceiver(a);
      if (!message || message->kind != Expr::Kind::Name ||
          message->text != loop.text)
        return false;
      const auto non_target = [](const Expr &role) {
        return role.kind == Expr::Kind::String && role.text != "assistant" &&
               role.text != "user";
      };
      return (guard.text == "==" && non_target(b)) ||
             (guard.text == "in" && b.kind == Expr::Kind::List &&
              std::all_of(b.args.begin(), b.args.end(), non_target));
    };
    if (!excludes_target(excludes_target, branch.expression, true) ||
        !OwnedTargetField(*constructor, *member, &write))
      continue;
    bool root_stable = true;
    jinja::VisitSyntax(
        ast_.body,
        [&](const Node &node) {
          if (node.offset < slice_offset && node.text == base.text &&
              (node.kind == Node::Kind::Set ||
               node.kind == Node::Kind::Capture ||
               node.kind == Node::Kind::For))
            root_stable = false;
        },
        [](const Expr &) {});
    if (root_stable)
      return true;
  }
  return false;
}

bool Analysis::AppendInvariant(const Expr &expression, const Path &path) const {
  if (expression.kind == Expr::Kind::Integer ||
      expression.kind == Expr::Kind::Boolean ||
      expression.kind == Expr::Kind::String ||
      expression.kind == Expr::Kind::None)
    return true;
  if (expression.kind == Expr::Kind::Name) {
    const auto binding = path.bindings.find(expression.text);
    return binding != path.bindings.end() && binding->second.append_invariant;
  }
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1)
    return AppendInvariant(expression.args[0], path);
  if (const auto index = PrefixRoleIndex(expression, path))
    return *index == 0 && path.source_nonempty;
  if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2 ||
      (expression.text != "and" && expression.text != "or"))
    return false;
  if (expression.text == "and") {
    if (GuardedPrefixRole(expression, path))
      return true;
    const auto &bound = expression.args[0];
    const auto index = PrefixRoleIndex(expression.args[1], path);
    if (index && *index == 0 && RootMessageSequence(bound, path))
      return true;
    if (index && bound.kind == Expr::Kind::Binary && bound.text == ">" &&
        bound.args.size() == 2) {
      const auto &length = bound.args[0];
      if (length.kind == Expr::Kind::Filter &&
          (length.text == "length" || length.text == "count") &&
          length.args.size() == 1 &&
          RootMessageSequence(length.args[0], path) &&
          GuardInteger(bound.args[1]) == index)
        return true;
    }
  }
  return AppendInvariant(expression.args[0], path) &&
         AppendInvariant(expression.args[1], path);
}

bool Analysis::RejectsEmptyRoot(const Node &node, const Path &path) const {
  const auto &condition = node.expression;
  return condition.kind == Expr::Kind::Unary && condition.text == "not" &&
         condition.args.size() == 1 &&
         RootMessageSequence(condition.args[0], path) &&
         node.body.size() == 1 && node.otherwise.empty() &&
         node.body.front().kind == Node::Kind::Output && Raises(node.body);
}

std::optional<bool> Analysis::PrimitiveTruth(const Expr &expression) const {
  if (expression.kind == Expr::Kind::None)
    return false;
  if (expression.kind == Expr::Kind::Boolean)
    return expression.text == "true" || expression.text == "True";
  if (expression.kind == Expr::Kind::String)
    return !expression.text.empty();
  if (const auto value = GuardInteger(expression))
    return *value != 0;
  return std::nullopt;
}

// A hypothetical count needs the value of a predicate, not another execution
// of eager arguments whose values a builtin default provably discards.
Expr Analysis::CounterfactualValue(Expr expression) const {
  for (auto &argument : expression.args)
    argument = CounterfactualValue(std::move(argument));
  if (expression.kind != Expr::Kind::Filter ||
      (expression.text != "default" && expression.text != "d"))
    return expression;
  jinja::internal::DefaultFilterArguments arguments;
  Diagnostic diagnostic;
  if (!jinja::internal::BindDefaultFilter(expression, &arguments, &diagnostic))
    return expression;
  const auto truth = PrimitiveTruth(expression.args[0]);
  if (!truth)
    return expression;
  if (*truth)
    return expression.args[0];
  const auto enabled = arguments.boolean ? PrimitiveTruth(*arguments.boolean)
                                         : std::optional<bool>(false);
  if (!enabled)
    return expression;
  if (!*enabled)
    return expression.args[0];
  if (!arguments.fallback)
    return MakeString("");
  if (PrimitiveTruth(*arguments.fallback))
    return *arguments.fallback;
  return expression;
}

} // namespace hrx::text::analysis::internal
