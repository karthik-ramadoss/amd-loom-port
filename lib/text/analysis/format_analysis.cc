// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis.h"

#include <memory>
#include <utility>

#include "lib/jinja/source_template.h"
#include "lib/text/analysis/format_analysis_internal.h"

namespace hrx::text::analysis {

using jinja::Diagnostic;
using jinja::LocateDiagnostic;
using jinja::SourceTemplate;

bool HasHistoryReasoning(const TextFormatAlternative &format) {
  return internal::HasCapture(format.assistant_pattern, TextCapture::Reasoning);
}

bool DecodeTextAdaptation(int64_t mask, TextAdaptation *out) {
  constexpr int64_t known = kTextAdaptationMappingArguments |
                            kTextAdaptationArgumentStrings |
                            kTextAdaptationOriginalContent;
  if (!out || mask < 0 || (mask & ~known) != 0)
    return false;
  TextAdaptation value;
  value.arguments_observe_string = (mask & kTextAdaptationArgumentStrings) != 0;
  value.arguments_need_mapping =
      (mask & kTextAdaptationMappingArguments) != 0 &&
      !value.arguments_observe_string;
  value.content_observes_representation =
      (mask & kTextAdaptationOriginalContent) != 0;
  *out = std::move(value);
  return true;
}

bool internal::AnalyzeTextFormat(const SourceTemplate &unit,
                                 const TextFormatBindings &bindings,
                                 TextFormatAnalysis *out,
                                 Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  Diagnostic error;
  if (!out) {
    error.message = "format analysis needs an output slot";
  } else {
    if (Analysis(unit, bindings, &error).Run(out)) {
      if (diagnostic)
        *diagnostic = {};
      return true;
    }
    // Retry only the codec framing rejection. The restricted analysis still
    // has to prove every framing boundary and publish a matching request guard.
    if (error.message == kExtraValueFraming) {
      auto limits = FindDefaultOutputLimits(unit.ast().body, bindings);
      if (!limits.empty()) {
        Diagnostic restricted_error;
        if (Analysis(unit, bindings, &restricted_error)
                .Run(out, std::move(limits))) {
          if (diagnostic)
            *diagnostic = {};
          return true;
        }
        error = std::move(restricted_error);
      }
    }
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool internal::AnalyzeUserContinuation(const SourceTemplate &unit,
                                       const TextFormatBindings &bindings,
                                       const TextFormatAnalysis &formats,
                                       TextUserContinuation *out,
                                       Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  Diagnostic error;
  if (!out) {
    error.message = "continued USER analysis needs an output slot";
  } else if (Analysis(unit, bindings, &error).RunContinuation(formats, out)) {
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}
bool AnalyzeTextFormat(std::string_view source, std::string_view source_name,
                       const TextFormatBindings &bindings,
                       TextFormatAnalysis *out, Diagnostic *diagnostic) {
  Diagnostic error;
  std::unique_ptr<SourceTemplate> unit;
  if (!out) {
    error.message = "format analysis needs an output slot";
  } else if (SourceTemplate::Parse(source, source_name, &unit, &error) &&
             internal::AnalyzeTextFormat(*unit, bindings, out, &error)) {
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool AnalyzeUserContinuation(std::string_view source,
                             std::string_view source_name,
                             const TextFormatBindings &bindings,
                             const TextFormatAnalysis &formats,
                             TextUserContinuation *out,
                             Diagnostic *diagnostic) {
  Diagnostic error;
  std::unique_ptr<SourceTemplate> unit;
  if (!out) {
    error.message = "continued USER analysis needs an output slot";
  } else if (SourceTemplate::Parse(source, source_name, &unit, &error) &&
             internal::AnalyzeUserContinuation(*unit, bindings, formats, out,
                                               &error)) {
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

} // namespace hrx::text::analysis
