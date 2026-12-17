// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_JINJA_AST_H_
#define LOOM_PORT_LIB_JINJA_AST_H_
#include <cstddef>
#include <optional>
#include <string>
#include <vector>
namespace hrx::jinja {
// A transient source AST. Strings are decoded values; other text fields contain
// names/operators or integer lexemes. Every expression owns its children.
struct Expr {
  enum class Kind {
    Name,
    String,
    Integer,
    Floating,
    Boolean,
    None,
    Undefined,
    Unary,
    Binary,
    Conditional,
    GetItem,
    GetAttr,
    Slice,
    Call,
    Filter,
    Test,
    List,
    Tuple,
    Dict,
    CompareChain,
  };
  Kind kind = Kind::None;
  std::string text;
  size_t offset = 0;
  size_t end = 0;
  std::vector<Expr> args;
  // Empty for positional children, otherwise the corresponding keyword name.
  // Call: args[0] is callee. Filter/Test: text is name, args[0] subject.
  // Slice: args = [subject, start, end, step], None denotes an omitted bound.
  // Conditional: args = [condition, yes, no]. Dict alternates key/value
  // children.
  std::vector<std::string> keywords;
  // A CompareChain owns each operand once, in args. Operators are in source
  // order, with operator i comparing args[i] and args[i + 1].
  std::vector<std::string> comparison_operators;
};

struct Node {
  enum class Kind { Text, Output, Set, Capture, If, For, Macro, Generation };
  Kind kind = Kind::Text;
  // Literal text, assignment target or loop variable, depending on kind.
  std::string text;
  size_t offset = 0;
  size_t end = 0;
  Expr expression;
  // For only: evaluated in item scope, before binding this loop's metadata.
  std::optional<Expr> predicate;
  // For only: compiler-owned, per-iteration flag set by a break statement.
  std::string loop_exit;
  std::vector<std::string> parameters;
  // Trailing parameter defaults, evaluated afresh at each invocation.
  std::vector<Expr> defaults;
  std::vector<Node> body;
  // elif is represented by a nested If in otherwise.
  std::vector<Node> otherwise;
};

struct Template {
  std::vector<Node> body;
};

} // namespace hrx::jinja
#endif
