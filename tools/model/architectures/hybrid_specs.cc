// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"

namespace hrx::model::internal {
namespace {
constexpr ArchitectureSpec RepeatedStackDecoder() {
  ArchitectureSpec s{
      "nanbeige",        "nanbeige",  {}, DecoderRotary::kAdjacent,
      TextVision::kNone, std::nullopt};
  s.publication = SourcePublication::kEos;
  s.mixer.repeated_stack = true;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec LoopDecoder() {
  ArchitectureSpec s{"inkling2_loop",       "inkling2_loop",   {},
                     DecoderRotary::kPlain, TextVision::kNone, std::nullopt};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  s.mixer.repeated_loop = true;
  s.layout.norm.epsilon = 1e-6;
  s.mixer.require_all_tensors = true;
  s.raw_publication = true;
  return s;
}

constexpr ArchitectureSpec
ShortConvDecoder(const char *family, const char *backbone, uint32_t taps,
                 FeedForward ffn = FeedForward::kDense) {
  ArchitectureSpec s{family,
                     backbone,
                     kHeadNormalizedAttention,
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     std::nullopt};
  s.ffn = ffn;
  s.layout.norm.post_role = "ffn_norm";
  s.geometry = taps == 3
                   ? DecoderGeometry{256, 256, 64, 0, 262144, 128, 8192}
                   : DecoderGeometry{1024, 1024, 128, 0, 262144, 128, 8192};
  s.output.arithmetic = ArithmeticMode::kCanonicalQ8;
  s.mixer.shortconv_taps = taps;
  s.mixer.required_frequencies = taps == 7;
  s.mixer.layer_adjacent_rope = taps == 3;
  s.mixer.require_all_tensors = taps == 7 ||
                                std::string_view(family) == "lfm2" ||
                                std::string_view(family) == "lfm2moe";
  s.mixer.decision_policy = taps == 7;
  if (taps == 3)
    s.layout.norm.output_suffix = "token_embd_norm.weight";
  else {
    s.layout.norm.sandwich = true;
    s.layout.gate = AttentionGate::kPerHead;
    s.window.pattern = WindowPattern::kLayerMap;
    s.rope_schedule.layers = LayerRope::kLocalBase;
    s.required_window = true;
  }
  if (ffn == FeedForward::kRouted) {
    s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop4};
    s.expert_correction_role = "expert_correction_bias";
  }
  return s;
}

constexpr ArchitectureSpec DecisionDecoder() {
  auto s = ShortConvDecoder("lfm3-d1", "lfm3-d1", 7);
  // The decision provider packs its entire context into a single epoch
  // with at most 512 physical rows.
  s.context_limit = std::optional<uint64_t>{512};
  s.publication = SourcePublication::kHostManaged;
  return s;
}

constexpr ArchitectureSpec GatedDeltaDecoder(const char *family, bool routed) {
  ArchitectureSpec s{family,
                     family,
                     kHeadNormalizedAttention,
                     DecoderRotary::kYarn,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kHostManaged;
  s.mixer.gated_delta = true;
  s.layout.norm.post_suffix = "post_attention_norm.weight";
  if (routed) {
    s.ffn = FeedForward::kRouted;
    s.routing = {RoutingScore::kSoftmax, RoutingDispatch::kGatedShared};
    s.shared_experts = true;
    s.feed_forward_key = "expert_shared_feed_forward_length";
  }
  return s;
}

constexpr ArchitectureSpec Qwen3NextDecoder() {
  auto s = GatedDeltaDecoder("qwen3next", true);
  s.rotary = DecoderRotary::kPlain;
  s.mixer.grouped_gdn_inputs = true;
  return s;
}

constexpr ArchitectureSpec NemotronHDecoder() {
  ArchitectureSpec s{"nemotron_h_moe",      "nemotron_h_moe",  {},
                     DecoderRotary::kPlain, TextVision::kNone, 10000};
  s.publication = SourcePublication::kTextAndTurn;
  s.ffn = FeedForward::kRouted;
  s.layout.ffn_activation = FfnActivation::kReluSquared;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 2.5};
  s.routing.allow_trivial_groups = true;
  s.routing.classic_expert_weights = true;
  s.shared_experts = true;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.mamba2 = true;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec Mistral5Decoder() {
  ArchitectureSpec s{"mistral5",        "mistral5", {}, DecoderRotary::kPlain,
                     TextVision::kNone, 10000};
  s.context_limit = std::optional<uint64_t>{1048576};
  s.ffn = FeedForward::kRouted;
  s.shared_experts = true;
  s.untied_output_required = true;
  return s;
}

constexpr ArchitectureSpec kSpecs[] = {
    Mistral5Decoder(),
    LoopDecoder(),
    RepeatedStackDecoder(),
    ShortConvDecoder("lfm2", "lfm2", 3),
    ShortConvDecoder("lfm2moe", "lfm2moe", 3, FeedForward::kRouted),
    ShortConvDecoder("lfm3", "lfm3", 7),
    GatedDeltaDecoder("qwen35", false),
    GatedDeltaDecoder("qwen35moe", true),
    Qwen3NextDecoder(),
    GatedDeltaDecoder("qwen4exp", true),
    NemotronHDecoder(),
    DecisionDecoder(),
};
} // namespace

const ArchitectureSpec *FindHybridArchitectureSpec(std::string_view family) {
  return FindInArchitectureSpecs(kSpecs, family);
}
} // namespace hrx::model::internal
