// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"
#include "lib/text/analysis/syntax_queries.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {
bool Analysis::LiteralNamespace(const Node &node, const Path &path) const {
  const auto &call = node.expression;
  if (!syntax::IsNamespaceCall(call) ||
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
            syntax::IsBindingField(node.text, constructor.text);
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

} // namespace hrx::text::analysis::internal
