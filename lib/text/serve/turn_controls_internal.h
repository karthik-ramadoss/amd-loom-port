// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#ifndef LOOM_PORT_LIB_TEXT_SERVE_TURN_CONTROLS_INTERNAL_H_
#define LOOM_PORT_LIB_TEXT_SERVE_TURN_CONTROLS_INTERNAL_H_

#include "lib/text/serve/template_analysis.h"

#include <string>
#include <vector>

namespace hrx::jinja {
class SourceTemplate;
}

namespace hrx::text::serve::internal {
class ControlModule;

enum class TurnSyntaxLocations { Ignore, Preserve };
bool SameTurnNodes(const std::vector<jinja::Node> &a,
                   const std::vector<jinja::Node> &b,
                   TurnSyntaxLocations locations = TurnSyntaxLocations::Ignore);

bool BuildPriorReflow(const jinja::SourceTemplate &source,
                      const analysis::TextFormatAnalysis &analysis,
                      jinja::Template *out, jinja::Diagnostic *diagnostic);

struct TurnToolRenderers {
  jinja::GeneratedTemplate common;
  std::vector<jinja::GeneratedTemplate> by_format;
  std::vector<bool> maps_by_format;
  bool available = false;
  bool deferred = false;
  bool maps_arguments = false;
  bool singleton = false;
  bool factored = false;
};

void EmitAppendValidation(ControlModule &module,
                          const std::vector<std::string> &append_checks);
void EmitCompletionHooks(ControlModule &module,
                         const std::vector<std::string> &turns,
                         const std::vector<bool> &direct_turns,
                         const std::vector<std::string> &append_errors,
                         const std::string &reflow_entry,
                         bool deferred_formatter, bool allow_terminal_reuse);
void EmitToolHooks(ControlModule &module, const TurnToolRenderers &renderers);

} // namespace hrx::text::serve::internal

#endif // LOOM_PORT_LIB_TEXT_SERVE_TURN_CONTROLS_INTERNAL_H_
