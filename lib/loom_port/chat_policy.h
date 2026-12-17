// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_CHAT_POLICY_H_
#define LOOM_PORT_LIB_LOOM_PORT_CHAT_POLICY_H_
#include "tools/model/text_metadata.h"
#include "lib/loom_port/token_policy.h"
#include <optional>
#include <string>
#include <string_view>
#include <vector>
namespace hrx::text::serve {
struct TemplateAnalysisOptions;
}
namespace hrx::loom_port {
inline constexpr std::string_view kBuiltinChatMlSourceKey = "builtin.chatml";

struct ChatTemplateSelection {
  std::string source_key;
  std::optional<std::string> template_name;
  std::string source_text;
};

// Owned generated text products. No tokenizer, prepared VM, AST or borrowed
// source survives preparation. source includes token_source; preparation-only
// LINK consumes the latter without pulling in the text implementation.
// roots lists the hooks supplied by the generated host/output/input/discovery
// products; package construction adds its numerical and identity hooks
// separately.
struct PreparedTextControl {
  std::string source;
  std::string token_source;
  std::vector<std::string> helper_requirements;
  std::vector<std::string> roots;
  std::string derived_tokenizer_json;
  std::string token_conventions_json;
  std::string publication_source;
  // Nonempty on successful recovery. Callers surface this verbatim.
  std::string fallback_warning;
  // Populated only when an explicit fallback replaces the selected source.
  std::string fallback_source;
};

// Compiles the selected source once, binds its actual GGUF globals, validates
// its native source-derived formats, then emits request/output/input control.
// The caller supplies BUILD-owned helper/scratch roots through
// analysis_options. GGUF and JSON inputs are borrowed synchronously; failure
// preserves *out. This prepares text products without selecting or publishing a
// package.
bool PrepareGeneratedText(
    const ChatTemplateSelection &, FILE *gguf, const model::TextMetadata &,
    const std::optional<PublicationTokenFacts> &,
    std::string_view tokenizer_json,
    const hrx::text::serve::TemplateAnalysisOptions &analysis_options,
    PreparedTextControl *out, std::string *error,
    std::string_view gguf_tokenizer_source = {},
    const std::optional<std::string> &fallback_file = std::nullopt);

// Source selection is independent of control compilation and numerical
// execution. On failure, preserve the caller's output.
bool SelectChatTemplateSource(
    const model::TextMetadata &,
    const std::optional<std::string> &template_name, ChatTemplateSelection *out,
    std::string *error,
    const std::optional<std::string> &template_file = std::nullopt);
} // namespace hrx::loom_port
#endif
