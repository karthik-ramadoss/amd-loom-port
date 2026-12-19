// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"

namespace hrx::model::internal {
namespace {
constexpr ArchitectureSpec MiniCpm5MoeDecoder() {
  ArchitectureSpec s{"minicpm5_moe",        "minicpm5_moe",    {},
                     DecoderRotary::kPlain, TextVision::kNone, 5000000};
  s.ffn = FeedForward::kRouted;
  s.layout.gate = AttentionGate::kPerChannel;
  s.mixer.layer_adjacent_rope = true;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8,
               3.6600000858306885};
  s.routing.shared_width_from_count = true;
  // The MiniCPM5 MoE loader treats a missing or unset gating kind as sigmoid.
  s.routing.implicit_gating = true;
  s.shared_experts = true;
  s.required_routing_metadata = true;
  s.expert_correction_role = "expert_correction_bias";
  return s;
}

constexpr ArchitectureSpec Step35Decoder() {
  ArchitectureSpec s{"step35",
                     "step35",
                     kHeadNormalizedAttention,
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     5000000};
  s.ffn = FeedForward::kRouted;
  s.rope_schedule.layers = LayerRope::kFactoredPartial;
  s.window.pattern = WindowPattern::kLayerMap;
  s.layout.gate = AttentionGate::kPerHead;
  s.geometry = {2048, 256, 128, 0, 262144, 128, 4096};
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 3.0};
  s.routing.swiglu_limits = true;
  s.shared_experts = true;
  s.required_window = true;
  s.untied_output_required = true;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.required_frequencies = true;
  s.auxiliary_tail = true;
  return s;
}

constexpr ArchitectureSpec ClassicSharedMoe(const char *family, bool gated) {
  ArchitectureSpec s{family,
                     family,
                     gated ? kBiasedAttention : AttentionSpec{},
                     gated ? DecoderRotary::kPlain : DecoderRotary::kAdjacent,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.routing = {RoutingScore::kSoftmax, gated ? RoutingDispatch::kGatedShared
                                             : RoutingDispatch::kRmsRouted};
  s.routing.use_full_softmax_probabilities = true;
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = !gated;
  s.shared_experts = true;
  s.untied_output_required = gated;
  return s;
}

constexpr ArchitectureSpec HunyuanMoeDecoder() {
  auto s = ClassicSharedMoe("hunyuan-moe", false);
  s.rotary = DecoderRotary::kPlain;
  s.attention = kHeadNormalizedAttention;
  s.attention.post_rotary_norm = true;
  s.routing.use_full_softmax_probabilities = false;
  s.routing.implicit_selected_normalization = true;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec AsymmetricWindowMoeDecoder() {
  ArchitectureSpec s{"mimo2",
                     "mimo2",
                     {AttentionGeometry::kAsymmetric},
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     5000000};
  s.ffn = FeedForward::kRouted;
  s.rope_schedule.layers = LayerRope::kFixedPartial;
  s.window.pattern = WindowPattern::kIntegerLayerMap;
  s.layout.attention_sink = true;
  s.geometry.head_width = 192;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 1};
  s.routing.allow_trivial_groups = true;
  s.routing.shared_decoder = true;
  s.routing.default_dense_layers = 1;
  s.required_window = true;
  s.untied_output_required = true;
  s.expert_correction_role = "expert_correction_bias";
  s.auxiliary_tail = true;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec BailingDecoder() {
  auto s = ClassicSharedMoe("bailingmoe", false);
  s.routing.use_full_softmax_probabilities = false;
  s.mixer.layer_adjacent_rope = true;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec BailingMoe2Decoder() {
  auto s = ClassicSharedMoe("bailingmoe2", false);
  s.rotary = DecoderRotary::kPlain;
  s.rope_schedule.layers = LayerRope::kFixedPartial;
  s.attention = kHeadNormalizedAttention;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8};
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = true;
  s.routing.expert_groups = 8;
  s.routing.selected_groups = 4;
  s.layout.qkv_role = "query_key_value";
  s.expert_correction_role = "expert_correction_bias";
  s.required_routing_metadata = true;
  s.untied_output_required = true;
  s.mixer.require_all_tensors = true;
  s.auxiliary_tail = true;
  return s;
}

constexpr ArchitectureSpec ErnieMoeDecoder() {
  auto s = ClassicSharedMoe("ernie4_5-moe", false);
  s.routing.score = RoutingScore::kSoftmax;
  s.routing.dispatch = RoutingDispatch::kCorrectedTop8;
  s.routing.corrected_scale = 1;
  s.routing.use_full_softmax_probabilities = false;
  s.routing.shared_width_from_count = false;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.layer_adjacent_rope = true;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec DotsDecoder() {
  ArchitectureSpec s{"dots1",
                     "dots1",
                     kHeadNormalizedAttention,
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8};
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = true;
  s.shared_experts = true;
  s.expert_correction_role = "expert_correction_bias";
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec kSpecs[] = {
    MiniCpm5MoeDecoder(),
    Step35Decoder(),
    [] {
      ArchitectureSpec s{"minimax-m2",          "minimax-m2",      {},
                         DecoderRotary::kPlain, TextVision::kNone, 5000000};
      s.attention.projection_norm = true;
      s.rope_schedule.layers = LayerRope::kFixedPartial;
      s.ffn = FeedForward::kRouted;
      s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8,
                   1.0};
      s.routing.width_from_feed_forward = true;
      s.expert_correction_role = "expert_correction_bias";
      s.untied_output_required = true;
      return s;
    }(),
    [] {
      ArchitectureSpec s{"olmoe",           "olmoe", {}, DecoderRotary::kPlain,
                         TextVision::kNone, 10000};
      s.attention.projection_norm = true;
      s.ffn = FeedForward::kRouted;
      s.routing = {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted};
      s.routing.use_full_softmax_probabilities = true;
      s.routing.width_from_feed_forward = true;
      s.untied_output_required = true;
      return s;
    }(),
    {"gpt-oss",
     "gpt-oss",
     kBiasedAttention,
     DecoderRotary::kYarn,
     TextVision::kNone,
     std::nullopt,
     SourcePublication::kThreeStops,
     std::nullopt,
     FeedForward::kRouted,
     {},
     false,
     {nullptr,
      false,
      AttentionGate::kNone,
      {false, "post_attention_norm.weight"},
      false,
      true,
      true},
     {WindowPattern::kAlternating, 2},
     {128, 32, 64, 0, 262144},
     {},
     {RoutingScore::kSelectedLogits, RoutingDispatch::kMxfp4},
     false,
     true,
     false,
     false,
     true},
    {"flint",
     "flint",
     kHeadNormalizedAttention,
     DecoderRotary::kPlain,
     TextVision::kNone,
     std::nullopt,
     SourcePublication::kEos,
     std::nullopt,
     FeedForward::kRouted,
     {LayerRope::kIndependent},
     false,
     {nullptr, false, AttentionGate::kNone, {}, false, true},
     {WindowPattern::kLayerMap},
     {128, 32, 128, 0, 262144},
     {},
     {RoutingScore::kSigmoid, RoutingDispatch::kEncoded},
     true,
     false,
     false,
     true,
     true},
    {"mellum",
     "mellum",
     kHeadNormalizedAttention,
     DecoderRotary::kYarn,
     TextVision::kNone,
     std::nullopt,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kRouted,
     {LayerRope::kLocalBase},
     false,
     {},
     {WindowPattern::kLayerMap},
     {128, 32, 128, 0, 262144},
     {0, 1, 0, ArithmeticMode::kCompatibleQ8},
     {RoutingScore::kSoftmax, RoutingDispatch::kDirect},
     false,
     false,
     false,
     false,
     true,
     true},
    {"laguna",
     "laguna",
     kHeadNormalizedAttention,
     DecoderRotary::kYarn,
     TextVision::kNone,
     std::nullopt,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kRouted,
     {LayerRope::kPartial},
     false,
     {nullptr, false, AttentionGate::kPerHead},
     {WindowPattern::kPeriodic, 4},
     {2048, 256, 128, 0, 262144, 128, 3072},
     {},
     {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8},
     true,
     false,
     false,
     true,
     true,
     true,
     "expert_bias"},
    ClassicSharedMoe("qwen2moe", true),
    ClassicSharedMoe("deepseek", false),
    HunyuanMoeDecoder(),
    BailingDecoder(),
    BailingMoe2Decoder(),
    AsymmetricWindowMoeDecoder(),
    ErnieMoeDecoder(),
    DotsDecoder(),
};
} // namespace

const ArchitectureSpec *FindMoeArchitectureSpec(std::string_view family) {
  return FindInArchitectureSpecs(kSpecs, family);
}
} // namespace hrx::model::internal
