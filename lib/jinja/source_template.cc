// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/source_template.h"
#include "lib/jinja/ast_tools.h"

#include <charconv>
#include <map>
#include <set>
#include <utility>

namespace hrx::jinja {
namespace internal {

bool DictSortCase(const Expr &expression, bool *case_sensitive) {
  if (expression.kind != Expr::Kind::Filter || expression.text != "dictsort")
    return false;
  const bool option = expression.args.size() == 2 &&
                      expression.keywords.size() == 2 &&
                      expression.keywords[1] == "case_sensitive" &&
                      expression.args[1].kind == Expr::Kind::Boolean;
  if (expression.args.size() != 1 && !option)
    return false;
  if (case_sensitive)
    *case_sensitive = option && expression.args[1].text == "true";
  return true;
}

bool ToJsonIndent(const Expr &expression, int64_t *indent, bool *sort_keys) {
  if (!indent || expression.kind != Expr::Kind::Filter ||
      expression.text != "tojson" || expression.args.empty())
    return false;
  int64_t mode = -1;
  bool formatting = false, ensure_ascii = false;
  bool saw_sort = false, sorted = false;
  bool saw_indent = false, saw_separators = false;
  for (size_t i = 1; i < expression.args.size(); ++i) {
    const auto &arg = expression.args[i];
    std::string_view keyword = KeywordAt(expression, i);
    // HF's override is tojson(value, ensure_ascii=False, indent=None, ...),
    // unlike stock Jinja's tojson(value, indent=None). Bind only the two
    // supported positional options rather than interpreting the first as
    // indent.
    if (keyword.empty()) {
      if (i == 1)
        keyword = "ensure_ascii";
      else if (i == 2)
        keyword = "indent";
      else
        return false;
    }
    if (keyword == "ensure_ascii") {
      if (ensure_ascii || arg.kind != Expr::Kind::Boolean ||
          arg.text != "false")
        return false;
      ensure_ascii = true;
      continue;
    }
    if (keyword == "sort_keys") {
      if (saw_sort || arg.kind != Expr::Kind::Boolean)
        return false;
      saw_sort = true;
      sorted = arg.text == "true";
      continue;
    }
    if (keyword == "indent" || keyword == "separators") {
      bool &seen = keyword == "indent" ? saw_indent : saw_separators;
      if (seen)
        return false;
      seen = true;
      // Explicit Python defaults do not select a formatting mode. They can
      // accompany the other option, but still count for duplicate arguments.
      if (arg.kind == Expr::Kind::None)
        continue;
    }
    // The public helper has one formatting mode: nondefault indent and
    // separators cannot be combined.
    if (formatting)
      return false;
    if (keyword == "indent" && arg.kind == Expr::Kind::Integer &&
        (arg.text == "2" || arg.text == "4")) {
      mode = arg.text == "2" ? 2 : 4;
    } else if (keyword == "separators" && arg.kind == Expr::Kind::Tuple &&
               arg.args.size() == 2 && arg.args[0].kind == Expr::Kind::String &&
               arg.args[1].kind == Expr::Kind::String &&
               ((arg.args[0].text == "," && arg.args[1].text == ":") ||
                (arg.args[0].text == ", " && arg.args[1].text == ": "))) {
      mode = arg.args[0].text == "," ? -2 : -1;
    } else {
      return false;
    }
    formatting = true;
  }
  *indent = mode;
  if (sort_keys)
    *sort_keys = sorted;
  return true;
}

} // namespace internal

namespace {

std::optional<int64_t> IntegerLiteral(const Expr &expression) {
  if (expression.kind != Expr::Kind::Integer)
    return std::nullopt;
  int64_t value;
  const auto *end = expression.text.data() + expression.text.size();
  const auto parsed = std::from_chars(expression.text.data(), end, value);
  return parsed.ec == std::errc{} && parsed.ptr == end
             ? std::optional<int64_t>(value)
             : std::nullopt;
}

struct IntegerTable {
  Node *declaration = nullptr;
  std::map<int64_t, Expr> entries;
  std::vector<std::pair<Expr *, Expr>> replacements;
  bool closed = true;
};

Expr SortedRows(const IntegerTable &table) {
  Expr rows;
  rows.kind = Expr::Kind::List;
  for (const auto &[key, value] : table.entries) {
    Expr row;
    row.kind = Expr::Kind::List;
    Expr number;
    number.kind = Expr::Kind::Integer;
    number.text = std::to_string(key);
    row.args = {std::move(number), value};
    rows.args.push_back(std::move(row));
  }
  return rows;
}

bool DestructuresUnobservedRows(const Node &loop) {
  if (loop.kind != Node::Kind::For || loop.text.find(',') == std::string::npos)
    return false;
  // Packed tuple provenance cannot flow to a namespace field. Ordinary pair
  // rows are equivalent if only their two unpacked values can be observed.
  bool observes_loop = false;
  VisitSyntax(
      loop.body, [](const Node &) {},
      [&](const Expr &value) {
        observes_loop |= value.kind == Expr::Kind::Name && value.text == "loop";
      });
  return !observes_loop;
}

// Native JSON mappings use text keys. A constant integer table can avoid
// that representation when all uses are dominated numeric lookup or sort.
void SpecializeIntegerTables(Template *ast) {
  std::map<std::string, IntegerTable> tables;
  for (auto &node : ast->body) {
    const auto &dict = node.expression;
    if (node.kind != Node::Kind::Set || dict.kind != Expr::Kind::Dict ||
        dict.args.empty())
      continue;
    IntegerTable table;
    table.declaration = &node;
    for (size_t i = 0; i < dict.args.size(); i += 2) {
      const auto key = IntegerLiteral(dict.args[i]);
      const auto &value = dict.args[i + 1];
      if (!key || (value.kind != Expr::Kind::Integer &&
                   value.kind != Expr::Kind::String &&
                   value.kind != Expr::Kind::Boolean &&
                   value.kind != Expr::Kind::None)) {
        table.closed = false;
        break;
      }
      table.entries[*key] = value;
    }
    if (table.closed)
      tables.try_emplace(node.text, std::move(table));
  }
  if (tables.empty())
    return;

  const auto bind = [&](std::string_view name, const Node &node) {
    auto found = tables.find(std::string(name));
    if (found != tables.end() && found->second.declaration != &node)
      found->second.closed = false;
  };
  auto use = [&](auto &&self, Expr &expression, size_t statement,
                 bool dominated, bool loop_input) -> void {
    if (expression.kind == Expr::Kind::Name) {
      if (auto found = tables.find(expression.text); found != tables.end())
        found->second.closed = false;
      return;
    }
    if (dominated && !expression.args.empty() &&
        expression.args.front().kind == Expr::Kind::Name) {
      const auto found = tables.find(expression.args.front().text);
      if (found != tables.end() &&
          found->second.declaration->offset < statement) {
        auto &table = found->second;
        std::optional<Expr> replacement;
        if (expression.kind == Expr::Kind::GetItem &&
            expression.args.size() == 2) {
          const auto key = IntegerLiteral(expression.args[1]);
          if (key)
            if (const auto entry = table.entries.find(*key);
                entry != table.entries.end())
              replacement = entry->second;
        } else if (loop_input && internal::DictSortCase(expression)) {
          replacement = SortedRows(table);
        }
        if (replacement) {
          replacement->offset = expression.offset;
          replacement->end = expression.end;
          table.replacements.emplace_back(&expression, std::move(*replacement));
          return;
        }
      }
    }
    for (auto &arg : expression.args)
      self(self, arg, statement, dominated, false);
  };
  auto visit = [&](auto &&self, Node &node, size_t statement,
                   bool dominated) -> void {
    if (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture)
      bind(std::string_view(node.text).substr(0, node.text.find('.')), node);
    if (node.kind == Node::Kind::For) {
      const auto comma = node.text.find(',');
      bind(std::string_view(node.text).substr(0, comma), node);
      if (comma != std::string::npos)
        bind(std::string_view(node.text).substr(comma + 1), node);
    }
    if (node.kind == Node::Kind::Macro) {
      bind(node.text, node);
      for (const auto &parameter : node.parameters)
        bind(parameter, node);
      dominated = false;
    }
    use(use, node.expression, statement, dominated,
        DestructuresUnobservedRows(node));
    if (node.predicate)
      use(use, *node.predicate, statement, dominated, false);
    for (auto &value : node.defaults)
      use(use, value, statement, dominated, false);
    for (auto &child : node.body)
      self(self, child, statement, dominated);
    for (auto &child : node.otherwise)
      self(self, child, statement, dominated);
  };
  for (auto &node : ast->body)
    visit(visit, node, node.offset, true);
  for (auto &[name, table] : tables) {
    if (!table.closed || table.replacements.empty())
      continue;
    auto &dict = table.declaration->expression;
    dict.kind = Expr::Kind::List;
    dict.args.clear();
    for (auto &[original, replacement] : table.replacements)
      *original = std::move(replacement);
  }
}

bool Positional(const Expr &expression) {
  for (const auto &keyword : expression.keywords)
    if (!keyword.empty())
      return false;
  return true;
}

bool Filter(const Expr &expression, std::string_view name, size_t arity) {
  return expression.kind == Expr::Kind::Filter && expression.text == name &&
         expression.args.size() == arity && Positional(expression);
}

// A guarded split/join removal has an identity arm for a trimmed string.
// Elide the branch so consecutive removals do not replicate the entire prior
// expression into the guard, transformed arm, and identity arm.
bool CollapseGuardedRemoval(Node *node, const std::set<std::string> &trimmed) {
  if (node->kind != Node::Kind::If || node->body.size() != 1 ||
      !node->otherwise.empty())
    return false;
  const auto &guard = node->expression;
  if (guard.kind != Expr::Kind::Binary || guard.text != "in" ||
      guard.args.size() != 2 || guard.args[0].kind != Expr::Kind::String ||
      guard.args[0].text.empty() || guard.args[1].kind != Expr::Kind::Name ||
      !trimmed.count(guard.args[1].text))
    return false;
  const auto &assignment = node->body.front();
  const auto &trim = assignment.expression;
  if (assignment.kind != Node::Kind::Set ||
      assignment.text != guard.args[1].text || !Filter(trim, "trim", 1))
    return false;
  const auto &join = trim.args[0];
  if (!Filter(join, "join", 2) || join.args[1].kind != Expr::Kind::String ||
      !join.args[1].text.empty())
    return false;
  const auto &split = join.args[0];
  if (split.kind != Expr::Kind::Call || split.args.size() != 2 ||
      !Positional(split) ||
      !SameExpressionIgnoringLocations(split.args[1], guard.args[0]))
    return false;
  const auto &method = split.args[0];
  if (method.kind != Expr::Kind::GetAttr || method.text != "split" ||
      method.args.size() != 1 ||
      !SameExpressionIgnoringLocations(method.args[0], guard.args[1]))
    return false;

  Node replacement = assignment;
  Expr &remove = replacement.expression.args[0];
  remove.text = "replace";
  remove.args = {guard.args[1], guard.args[0], MakeString("")};
  remove.keywords.clear();
  *node = std::move(replacement);
  return true;
}

void CollapseGuardedRemovals(std::vector<Node> &nodes,
                             std::set<std::string> trimmed = {}) {
  for (auto &node : nodes) {
    CollapseGuardedRemoval(&node, trimmed);
    if (node.kind == Node::Kind::Set) {
      trimmed.erase(node.text);
      if (node.text.find('.') == std::string::npos &&
          Filter(node.expression, "trim", 1))
        trimmed.insert(node.text);
    } else {
      const auto incoming =
          node.kind == Node::Kind::If ? trimmed : std::set<std::string>{};
      CollapseGuardedRemovals(node.body, incoming);
      CollapseGuardedRemovals(node.otherwise, incoming);
      if (node.kind != Node::Kind::Text && node.kind != Node::Kind::Output)
        trimmed.clear();
    }
  }
}

} // namespace

bool SourceTemplate::Parse(std::string_view source,
                           std::string_view source_name,
                           std::unique_ptr<SourceTemplate> *out,
                           Diagnostic *diagnostic) {
  Diagnostic error;
  if (!out) {
    error.message = "source preparation needs an output slot";
  } else {
    std::unique_ptr<SourceTemplate> parsed(new SourceTemplate);
    parsed->source_ = std::string(source);
    parsed->source_name_ = std::string(source_name);
    if (ParseTemplate(parsed->source_, &parsed->ast_, &error)) {
      SpecializeIntegerTables(&parsed->ast_);
      CollapseGuardedRemovals(parsed->ast_.body);
      parsed->macro_analysis_ = AnalyzeMacros(parsed->ast_.body);
      parsed->source_names_ = SourceNames(parsed->ast_.body);
      *out = std::move(parsed);
      if (diagnostic)
        *diagnostic = {};
      return true;
    }
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

} // namespace hrx::jinja
