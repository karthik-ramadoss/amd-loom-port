// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TOKEN_POLICY_H_
#define LOOM_PORT_LIB_LOOM_PORT_TOKEN_POLICY_H_
#include "lib/loom_port/publication.h"
#include "lib/loom_port/tokenizer_materialization.h"
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
namespace hrx::model {
struct TextMetadata;
}
namespace hrx::loom_port {
struct BoundTokenPolicy {
  std::map<std::string, TokenIdentity> roles;
  // Runtime EOS identity: always nonempty and validated for native bootstrap.
  TokenIdentity terminal;
  bool common_frame_terminal = true;
  uint32_t encode_flags = 0; // Provider-rendered bytes already own insertion.
  std::string text_source;
};
// Extracted source facts, independent of the selected response format.
struct NativeTokenFacts {
  std::optional<std::string> tokenizer_model, pre_tokenizer;
};
// Internal package preparation. This owns one native tokenizer through analysis
// and finalization; no partially bound package is published.
class PreparedTokenBindings {
public:
  PreparedTokenBindings();
  ~PreparedTokenBindings();
  PreparedTokenBindings(PreparedTokenBindings &&) noexcept;
  PreparedTokenBindings &operator=(PreparedTokenBindings &&) noexcept;
  const std::map<std::string, std::string> &globals() const;
  const std::string &globals_json() const;
  // Includes consumed optional globals whose GGUF roles are absent.
  const std::vector<std::string> &global_names() const;
  const NativeTokenFacts &facts() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  friend bool PrepareTokenBindings(const std::vector<std::string> &,
                                   const model::TextMetadata &,
                                   std::string_view, PreparedTokenBindings *,
                                   std::string *,
                                   const std::vector<TokenIdentity> &,
                                   NativeTokenizer);
  friend bool FinalizeTokenPolicy(FILE *, const PreparedTokenBindings &,
                                  const model::TextMetadata &,
                                  const std::optional<PublicationTokenFacts> &,
                                  const std::vector<std::string> &,
                                  const std::vector<std::string> &,
                                  BoundTokenPolicy *, std::string *, bool,
                                  bool);
};
// external_names comes from the existing compiler's lexical binding analysis.
// Referenced missing roles stay absent, retaining source guards and defaults.
// Native ID/piece/special mismatches for available consumed roles fail before
// analysis. Model/pre are retained as facts, without profile admission.
// A supplied tokenizer must have been validated for these exact JSON bytes.
bool PrepareTokenBindings(
    const std::vector<std::string> &external_names, const model::TextMetadata &,
    std::string_view tokenizer_json, PreparedTokenBindings *out,
    std::string *error, const std::vector<TokenIdentity> &visible_controls = {},
    NativeTokenizer tokenizer = {});
// Resolves a GGUF/native special at the end of each analyzed literal exit,
// permitting source framing before it and only whitespace after it. Prefer the
// earliest qualifying occurrence, then the longest piece there. If identities
// differ, runtime EOS comes from numerical publication or the declared GGUF
// EOS; the optional common-frame reuse flag is false. Exactly empty suffixes
// use the validated declared GGUF EOS without adding it to rendered prompts.
// An exact, explicitly non-special HF added token with all matching flags false
// may close a frame without becoming a stop. Its GGUF/native identity must
// match; runtime EOS still comes from publication or declared EOS and reuse is
// disabled. Ordinary text delimiters add no atomic obligations; only actual
// native consumers contribute required_atomic_markers. Built-in ChatML may
// keep its literal frame ending when the vocabulary has no matching special.
// Proved prompt-only templates use the runtime stop without frame reuse.
bool FinalizeTokenPolicy(
    FILE *gguf, const PreparedTokenBindings &, const model::TextMetadata &,
    const std::optional<PublicationTokenFacts> &,
    const std::vector<std::string> &frame_suffixes,
    const std::vector<std::string> &required_atomic_markers,
    BoundTokenPolicy *out, std::string *error,
    bool allow_literal_frame_suffix = false, bool prompt_only = false);
// Data-only bytes emitter shared by package binding and focused native
// fixtures.
std::string EmitTerminalMarkerSource(std::string_view piece);
} // namespace hrx::loom_port
#endif
