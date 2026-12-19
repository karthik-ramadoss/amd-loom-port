// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#ifndef LOOM_PORT_LIB_TEXT_ANALYSIS_SYNTAX_QUERIES_H_
#define LOOM_PORT_LIB_TEXT_ANALYSIS_SYNTAX_QUERIES_H_

#include "lib/jinja/ast.h"

#include <string_view>

namespace hrx::text::analysis::syntax {

inline bool IsNamespaceCall(const jinja::Expr &expr) {
  return expr.kind == jinja::Expr::Kind::Call && !expr.args.empty() &&
         expr.args.front().kind == jinja::Expr::Kind::Name &&
         expr.args.front().text == "namespace";
}

// A path is a strict descendant only at a dot boundary.
inline bool IsBindingField(std::string_view path, std::string_view root) {
  return path.size() > root.size() && path[root.size()] == '.' &&
         path.substr(0, root.size()) == root;
}

} // namespace hrx::text::analysis::syntax

#endif // LOOM_PORT_LIB_TEXT_ANALYSIS_SYNTAX_QUERIES_H_
