// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LIB_JINJA_EXPR_LOWERING_INTERNAL_H_
#define LIB_JINJA_EXPR_LOWERING_INTERNAL_H_

#include "lib/jinja/lowering_context.h"

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::jinja::internal {

std::optional<ValueTag> ExactTag(KnownKind kind);
std::optional<std::string> EncodeAttribute(const Expr &attribute,
                                           bool multiple);
std::optional<std::vector<size_t>>
FilterArgumentSlots(const Expr &expr,
                    std::initializer_list<std::string_view> names);

} // namespace hrx::jinja::internal

#endif // LIB_JINJA_EXPR_LOWERING_INTERNAL_H_
