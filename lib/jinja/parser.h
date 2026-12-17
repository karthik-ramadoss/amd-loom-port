// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_JINJA_PARSER_H_
#define LOOM_PORT_LIB_JINJA_PARSER_H_

#include <cstddef>
#include <optional>
#include <string>
#include <cstdint>
#include <string_view>
#include <vector>

#include "lib/jinja/ast.h"
#include "lib/jinja/diagnostic.h"

namespace hrx::jinja {

namespace internal {
// The first invalid UTF-8 byte sequence, or text.size() for valid text.
size_t Utf8PrefixLength(std::string_view text);
size_t Utf8CodePoint(std::string_view text, size_t position, uint32_t *value);
} // namespace internal

// Inventories independently recognizable syntax in the original source.
void CollectMissingSyntax(std::string_view source, Diagnostic &diagnostic);

// Parses a complete template with HF chat whitespace settings. Failure leaves
// output unchanged and records a source byte offset/message in diagnostic.
bool ParseTemplate(std::string_view source, Template *out,
                   Diagnostic *diagnostic);

} // namespace hrx::jinja
#endif // LOOM_PORT_LIB_JINJA_PARSER_H_
