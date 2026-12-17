// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_JINJA_DIAGNOSTIC_H_
#define LOOM_PORT_LIB_JINJA_DIAGNOSTIC_H_
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>
namespace hrx::jinja {
struct MissingFeature {
  std::string tag;
  size_t line;
  size_t column;
  std::string snippet;
  std::string message;
};

struct Diagnostic {
  std::string message;
  std::string source_name;
  size_t offset = 0;
  size_t line = 1;
  size_t column = 1;
  // Whether the primary error is an unsupported feature (rather than malformed
  // syntax or an operational error). Only that case permits a fallback.
  bool unsupported = false;
  std::vector<MissingFeature> missing_features;
  bool missing_features_limited = false;
};

// Attaches original-source name and one-based byte line/column, clamping offset
// to the source size. LF, CRLF and standalone CR each start a line.
// Preserves the message, accepts null, and can be applied repeatedly.
void LocateDiagnostic(std::string_view source, std::string_view source_name,
                      Diagnostic *diagnostic);

// One first-occurrence witness per tag. Bounds apply to the report, not to
// compiler admission. Source snippets are single-line escaped byte excerpts.
void AddMissingFeature(std::string_view source, size_t offset,
                       std::string_view tag, std::string_view message,
                       Diagnostic &diagnostic);
std::string FormatDiagnostic(const Diagnostic &diagnostic);

} // namespace hrx::jinja
#endif
