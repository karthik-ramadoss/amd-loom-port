// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"

namespace hrx::model::internal {
namespace {
constexpr ArchitectureSpec PaddedDecoder() {
  ArchitectureSpec s{"gemma4",
                     "gemma4",
                     {AttentionGeometry::kMixedWidth, false, true},
                     DecoderRotary::kYarn,
                     TextVision::kNone,
                     std::nullopt};
  s.ffn = FeedForward::kRouted;
  s.layout.norm.sandwich = true;
  s.layout.norm.post_role = "ffn_norm";
  s.mixer.require_all_tensors = true;
  s.sqrt_embedding = true;
  s.raw_publication = true;
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  return s;
}

constexpr ArchitectureSpec GemmaDecoder(const char *family, bool sandwich) {
  ArchitectureSpec s{
      family, "gemma", {}, DecoderRotary::kPlain, TextVision::kNone, 10000};
  s.publication = SourcePublication::kEosAndTurn;
  s.tied_output_required = true;
  s.layout.norm.sandwich = sandwich;
  s.window = sandwich ? WindowSchedule{WindowPattern::kLayerMap, 2, true}
                      : WindowSchedule{};
  s.rope_schedule.layers = LayerRope::kLocalBase;
  s.geometry = {128, 256, 256, 128, 262208, 32};
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  s.sqrt_embedding = true;
  return s;
}

constexpr ArchitectureSpec Gemma3nDecoder() {
  auto s = PaddedDecoder();
  s.family = "gemma3n";
  s.backbone = "gemma3n";
  s.ffn = FeedForward::kDense;
  return s;
}

constexpr ArchitectureSpec kSpecs[] = {
    PaddedDecoder(),
    GemmaDecoder("gemma", false),
    GemmaDecoder("gemma2", true),
    Gemma3nDecoder(),
    {"gemma3",
     "gemma3",
     kHeadNormalizedAttention,
     DecoderRotary::kPlain,
     TextVision::kNone,
     std::nullopt,
     SourcePublication::kEosAndTurn,
     std::nullopt,
     FeedForward::kDense,
     {LayerRope::kLocalBase},
     true,
     {nullptr, false, AttentionGate::kNone, {true}},
     {WindowPattern::kPeriodic, 6},
     {128, 128, 256, 0, 262208, 32},
     {0, 1, 0, ArithmeticMode::kCanonicalQ8},
     {},
     false,
     false,
     true},
};
} // namespace

const ArchitectureSpec *FindGemmaArchitectureSpec(std::string_view family) {
  return FindInArchitectureSpecs(kSpecs, family);
}
} // namespace hrx::model::internal
