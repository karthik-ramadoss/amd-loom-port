// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/diagnostic.h"
#include <algorithm>
namespace hrx::jinja {
void LocateDiagnostic(std::string_view source, std::string_view name,
                      Diagnostic *diagnostic) {
  if (!diagnostic)
    return;
  diagnostic->source_name = std::string(name);
  diagnostic->offset = std::min(diagnostic->offset, source.size());
  diagnostic->line = 1;
  diagnostic->column = 1;
  for (size_t i = 0; i < diagnostic->offset; ++i) {
    if (source[i] == '\n' && i && source[i - 1] == '\r')
      continue;
    if (source[i] == '\n' || source[i] == '\r') {
      ++diagnostic->line;
      diagnostic->column = 1;
    } else {
      ++diagnostic->column;
    }
  }
}

void AddMissingFeature(std::string_view source, size_t offset,
                       std::string_view tag, std::string_view message,
                       Diagnostic &diagnostic) {
  tag = tag.substr(0, 96);
  if (std::any_of(diagnostic.missing_features.begin(),
                  diagnostic.missing_features.end(),
                  [&](const auto &feature) { return feature.tag == tag; }))
    return;
  if (diagnostic.missing_features.size() == 24) {
    diagnostic.missing_features_limited = true;
    return;
  }
  Diagnostic location;
  location.offset = offset;
  LocateDiagnostic(source, {}, &location);
  offset = location.offset;
  constexpr size_t kExcerpt = 80;
  size_t begin = offset, end = offset;
  while (begin && offset - begin < kExcerpt / 2 && source[begin - 1] != '\n' &&
         source[begin - 1] != '\r')
    --begin;
  while (end < source.size() && end - begin < kExcerpt && source[end] != '\n' &&
         source[end] != '\r')
    ++end;
  std::string snippet;
  for (const unsigned char c : source.substr(begin, end - begin)) {
    if (c == '\t')
      snippet += "\\t";
    else if (c < 32 || c >= 127) {
      constexpr char hex[] = "0123456789abcdef";
      snippet += "\\x";
      snippet += hex[c >> 4];
      snippet += hex[c & 15];
    } else {
      snippet += static_cast<char>(c);
    }
  }
  diagnostic.missing_features.push_back(
      {std::string(tag.substr(0, 96)), location.line, location.column,
       std::move(snippet), std::string(message.substr(0, 192))});
}

std::string FormatDiagnostic(const Diagnostic &diagnostic) {
  std::string result =
      diagnostic.source_name + ":" + std::to_string(diagnostic.line) + ":" +
      std::to_string(diagnostic.column) + ": " + diagnostic.message;
  if (diagnostic.missing_features.empty())
    return result;
  result += "\nMissing Jinja features (" +
            std::to_string(diagnostic.missing_features.size()) + "):";
  for (const auto &feature : diagnostic.missing_features)
    result += "\n  [" + feature.tag + "] " + std::to_string(feature.line) +
              ":" + std::to_string(feature.column) + ": " + feature.message +
              "\n    " + feature.snippet;
  if (diagnostic.missing_features_limited)
    result +=
        "\n  Additional features may be present (diagnostic limit reached).";
  return result;
}

} // namespace hrx::jinja
