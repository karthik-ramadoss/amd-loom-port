// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"

namespace hrx::model::internal {
namespace {
constexpr ArchitectureSpec Glm4Decoder() {
  ArchitectureSpec s{"glm4",
                     "glm4",
                     kBiasedAttention,
                     DecoderRotary::kAdjacent,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.rope_schedule.layers = LayerRope::kFixedPartial;
  s.layout.fused_ffn = true;
  s.layout.norm.sandwich = true;
  s.auxiliary_tail = true;
  s.mixer.sequential_text_mrope = true;
  return s;
}

constexpr ArchitectureSpec Glm4MoeDecoder() {
  auto s = Glm4Decoder();
  s.mixer.sequential_text_mrope = false;
  s.family = "glm4moe";
  s.backbone = "glm4moe";
  s.rotary = DecoderRotary::kPlain;
  s.ffn = FeedForward::kRouted;
  s.layout.fused_ffn = false;
  s.layout.norm.sandwich = false;
  s.layout.norm.post_suffix = "post_attention_norm.weight";
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kCorrectedTop8, 1.0,
               true, true};
  s.shared_experts = true;
  s.required_routing_metadata = true;
  s.expert_correction_role = "expert_correction_bias";
  return s;
}

constexpr ArchitectureSpec Llama4ScoutDecoder() {
  ArchitectureSpec s{"llama4",          "llama4", {}, DecoderRotary::kAdjacent,
                     TextVision::kNone, 500000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.window = {WindowPattern::kRopeEnabled, 4};
  s.rope_schedule.disabled_every = 4;
  s.routing = {RoutingScore::kSigmoid, RoutingDispatch::kPreweightedTop1, 1.0,
               false, true};
  s.shared_experts = true;
  s.mixer.required_frequencies = true;
  return s;
}

constexpr ArchitectureSpec ClassicLayerNormDecoder(const char *family,
                                                   FfnActivation activation,
                                                   bool bias) {
  ArchitectureSpec s{family,
                     family,
                     bias ? kBiasedAttention : AttentionSpec{},
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.layout.norm.affine_layer_norm = true;
  s.layout.ffn_activation = activation;
  s.layout.ffn_bias = bias;
  s.layout.output_bias = bias;
  s.mixer.require_all_tensors = true;
  return s;
}

constexpr ArchitectureSpec ExaoneDecoder(const char *family, bool postnorm) {
  ArchitectureSpec s{family,
                     family,
                     postnorm ? kHeadNormalizedAttention : AttentionSpec{},
                     DecoderRotary::kPlain,
                     TextVision::kNone,
                     1000000};
  s.publication = SourcePublication::kEos;
  s.mixer.optional_neox_frequencies = true;
  s.layout.norm.post_only = postnorm;
  s.auxiliary_tail = postnorm;
  if (postnorm) {
    s.geometry.head_width = 64;
    s.geometry.layer_limit = 63;
  } else {
    s.geometry.alternate_head_width = 80;
  }
  return s;
}

constexpr ArchitectureSpec SeedOssDecoder() {
  ArchitectureSpec s{"seed_oss",        "seed_oss",
                     kBiasedAttention,  DecoderRotary::kPlain,
                     TextVision::kNone, 10000000};
  s.publication = SourcePublication::kEos;
  s.layout.norm.post_suffix = "post_attention_norm.weight";
  return s;
}

constexpr ArchitectureSpec ErnieDecoder() {
  ArchitectureSpec s{
      "ernie4_5",        "ernie4_5", {}, DecoderRotary::kAdjacent,
      TextVision::kNone, 10000};
  s.mixer.layer_adjacent_rope = true;
  s.mixer.require_all_tensors = true;
  s.publication = SourcePublication::kEos;
  return s;
}

constexpr ArchitectureSpec Qwen2Decoder() {
  // The Qwen2 roots iterate the configured layer count. Each layer owns two
  // independently addressed KV planes whose 64-bit extent is checked at export.
  ArchitectureSpec s{"qwen2",           "qwen2",
                     kBiasedAttention,  DecoderRotary::kPlain,
                     TextVision::kNone, 10000};
  s.geometry.layer_limit = 128;
  return s;
}

constexpr ArchitectureSpec kSpecs[] = {
    Qwen2Decoder(),
    {"qwen2vl", "qwen2", kBiasedAttention, DecoderRotary::kPlain,
     TextVision::kSections, 10000},
    Glm4Decoder(),
    Glm4MoeDecoder(),
    Llama4ScoutDecoder(),
    {"smollm3",
     "smollm3",
     {},
     DecoderRotary::kPlain,
     TextVision::kNone,
     10000,
     SourcePublication::kEos,
     std::nullopt,
     FeedForward::kDense,
     {LayerRope::kGlobal, 4},
     true},
    [] {
      ArchitectureSpec s{
          "granite",         "granite", {}, DecoderRotary::kAdjacent,
          TextVision::kNone, 10000};
      s.geometry.alternate_head_width = 64;
      s.checkpoint_scales = true;
      return s;
    }(),
    [] {
      ArchitectureSpec s{"olmo2",           "olmo2", {}, DecoderRotary::kPlain,
                         TextVision::kNone, 10000};
      s.attention.projection_norm = true;
      s.layout.norm.post_only = true;
      s.untied_output_required = true;
      return s;
    }(),
    [] {
      ArchitectureSpec s{
          "command-r",       "command-r", {}, DecoderRotary::kAdjacent,
          TextVision::kNone, 10000};
      s.layout.norm.centered_shared_input = true;
      s.tied_output_required = true;
      return s;
    }(),
    [] {
      ArchitectureSpec s{
          "cohere2",         "cohere2", {}, DecoderRotary::kAdjacent,
          TextVision::kNone, 50000};
      s.layout.norm.centered_shared_input = true;
      s.tied_output_required = true;
      s.window = {WindowPattern::kRopeEnabled, 4, true};
      s.rope_schedule = {LayerRope::kGlobal, 4};
      s.required_window = true;
      return s;
    }(),
    {"muse-glimmer",
     "muse-glimmer",
     kHeadNormalizedAttention,
     DecoderRotary::kPlain,
     TextVision::kNone,
     0,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kDense,
     {LayerRope::kGlobal, 4},
     false,
     {nullptr, false, AttentionGate::kPerChannel, {true}},
     {WindowPattern::kRopeEnabled},
     {},
     {1e-8, double(float(0.1961161345243454)), 20}},
    {"phi3",
     "phi3",
     {},
     DecoderRotary::kLongRope,
     TextVision::kNone,
     0,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kDense,
     {},
     false,
     {"qkv", true},
     {WindowPattern::kUniform}},
    {"spark2_5",
     "spark2_5",
     {},
     DecoderRotary::kPlain,
     TextVision::kNone,
     0,
     SourcePublication::kEos,
     std::nullopt,
     FeedForward::kDense,
     {LayerRope::kLocalWidth},
     false,
     {"query_key_value", false, AttentionGate::kPerHead, {}, true},
     {WindowPattern::kLayerMap},
     {128, 32, 256},
     {0, 1, 0, ArithmeticMode::kCanonicalQ8}},
    {"qwen3moe",
     "qwen3moe",
     kHeadNormalizedAttention,
     DecoderRotary::kPlain,
     TextVision::kNone,
     10000,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kRouted,
     {},
     false,
     {},
     {},
     {128, 32, 128, 0, 262144},
     {},
     {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted},
     false,
     false},
    {"llama",
     "llama",
     {},
     DecoderRotary::kAdjacent,
     TextVision::kNone,
     10000,
     SourcePublication::kThreeStops,
     std::nullopt,
     FeedForward::kDense,
     {},
     false,
     {},
     {},
     {512, 64, 128, 32, 262144, 128, 32768, 128, 32}},
    [] {
      auto s = ClassicLayerNormDecoder("falcon", FfnActivation::kGelu, false);
      s.geometry.head_width = 64;
      s.layout.norm.centered_shared_input = true;
      s.layout.qkv_role = "query_key_value";
      s.mixer.optional_neox_frequencies = true;
      return s;
    }(),
    [] {
      auto s = ClassicLayerNormDecoder("phi2", FfnActivation::kGelu, true);
      s.attention.qkv_bias = false;
      s.attention.query_prescale = true;
      s.geometry.head_width = 80;
      s.layout.norm.centered_shared_input = true;
      s.layout.qkv_role = "query_key_value";
      s.layout.fused_qkv_bias = s.layout.vocabulary_bias = true;
      s.rope_schedule = {LayerRope::kFixedPartial, 0, 32};
      return s;
    }(),
    [] {
      auto s = ClassicLayerNormDecoder("gpt2", FfnActivation::kGelu, true);
      s.attention.qkv_bias = false;
      s.geometry.head_width = 64;
      s.layout.qkv_role = "query_key_value";
      s.layout.fused_qkv_bias = true;
      s.layout.learned_positions = true;
      return s;
    }(),
    ClassicLayerNormDecoder("starcoder2", FfnActivation::kGelu, true),
    [] {
      auto s = ClassicLayerNormDecoder("nemotron", FfnActivation::kReluSquared,
                                       false);
      s.rope_schedule.layers = LayerRope::kFixedPartial;
      return s;
    }(),
    SeedOssDecoder(),
    ExaoneDecoder("exaone", false),
    ExaoneDecoder("exaone4", true),
    [] {
      ArchitectureSpec s{
          "internlm2",       "llama", {}, DecoderRotary::kAdjacent,
          TextVision::kNone, 10000};
      s.publication = SourcePublication::kEos;
      s.untied_output_required = true;
      return s;
    }(),
    [] {
      ArchitectureSpec s{"hunyuan-dense",          "qwen3",
                         kHeadNormalizedAttention, DecoderRotary::kPlain,
                         TextVision::kNone,        10000};
      s.attention.post_rotary_norm = true;
      // The chat terminal can be the declared EOT when EOS is an ordinary
      // vocabulary token. Both remain in the source-derived stop table.
      s.publication = SourcePublication::kHostManaged;
      s.mixer.xdrope = true;
      s.mixer.require_all_tensors = true;
      return s;
    }(),
    [] {
      ArchitectureSpec s{"k2-horizon",          "k2-horizon",      {},
                         DecoderRotary::kPlain, TextVision::kNone, 10000};
      s.publication = SourcePublication::kEos;
      s.layout.norm.grouped_rms = true;
      s.mixer.optional_neox_frequencies = true;
      s.mixer.require_all_tensors = true;
      return s;
    }(),
    ErnieDecoder(),
    {"qwen3",
     "qwen3",
     kHeadNormalizedAttention,
     DecoderRotary::kYarn,
     TextVision::kNone,
     10000,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kDense,
     {},
     false,
     {},
     {},
     {128, 32, 128, 64}},
    {"mistral3",
     "mistral3",
     {},
     DecoderRotary::kTemperature,
     TextVision::kNone,
     1000000,
     SourcePublication::kEos},
    {"qwen3vl", "qwen3", kHeadNormalizedAttention, DecoderRotary::kPlain,
     TextVision::kInterleavedSections, 10000},
    {"qwen3vlmoe",
     "qwen3moe",
     kHeadNormalizedAttention,
     DecoderRotary::kPlain,
     TextVision::kInterleavedSections,
     5000000,
     SourcePublication::kTextAndTurn,
     std::nullopt,
     FeedForward::kRouted,
     {},
     false,
     {},
     {},
     {128, 32, 128, 0, 262144},
     {},
     {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted}},
};
} // namespace

const ArchitectureSpec *FindDenseArchitectureSpec(std::string_view family) {
  return FindInArchitectureSpecs(kSpecs, family);
}
} // namespace hrx::model::internal

namespace hrx::model {
ArchitectureSpec DecoderSpecForExperts(const ArchitectureSpec &architecture,
                                       bool routed) {
  auto spec = architecture;
  if (std::string_view(spec.family) == "llama" && routed) {
    spec.ffn = FeedForward::kRouted;
    spec.routing = {RoutingScore::kSoftmax, RoutingDispatch::kRmsRouted};
    spec.routing.width_from_feed_forward = true;
  }
  return spec;
}

ArchitectureSpec DecoderSpecForLayers(const ArchitectureSpec &architecture,
                                      uint64_t layers) {
  auto spec = architecture;
  if (std::string_view(spec.family) == "exaone4" && layers == 64) {
    spec.geometry.head_width = 128;
    spec.geometry.layer_limit = 64;
    spec.window = {WindowPattern::kRopeMap, 4, true, 4096};
  }
  return spec;
}
} // namespace hrx::model
