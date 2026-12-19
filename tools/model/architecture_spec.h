// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#define LOOM_PORT_TOOLS_MODEL_ARCHITECTURE_SPEC_H_
#include <initializer_list>
#include <string_view>
#include <optional>
#include <cstdint>
namespace hrx::model {
enum class AttentionGeometry {
  kOrdinary,
  kLowRank,
  kAbsorbedLowRank,
  kMixedWidth,
  kAsymmetric
};
struct AttentionSpec {
  AttentionGeometry geometry = AttentionGeometry::kOrdinary;
  bool qkv_bias = false;
  bool head_norm = false;
  bool projection_norm = false;
  bool query_prescale = false;
  bool post_rotary_norm = false;
};
enum class DecoderRotary { kPlain, kYarn, kTemperature, kLongRope, kAdjacent };
enum class WindowPattern {
  kNone,
  kUniform,
  kLayerMap,
  kPeriodic,
  kAlternating,
  kRopeEnabled,
  kRopeMap,
  kIntegerLayerMap
};
struct WindowSchedule {
  WindowPattern pattern = WindowPattern::kNone;
  uint32_t period = 0;
  bool use_default = false;
  uint32_t default_width = 0;
};
enum class LayerRope {
  kGlobal,
  kLocalBase,
  kLocalWidth,
  kIndependent,
  kPartial,
  kFixedPartial,
  kFactoredPartial
};
struct RopeSchedule {
  LayerRope layers = LayerRope::kGlobal;
  uint32_t disabled_every = 0;
  uint32_t fixed_width = 64;

  constexpr bool VariableQueryHeads() const {
    return layers == LayerRope::kPartial ||
           layers == LayerRope::kFactoredPartial;
  }

  constexpr bool Enabled(uint64_t layer) const {
    return disabled_every == 0 || (layer + 1) % disabled_every != 0;
  }
};
enum class AttentionGate { kNone, kPerHead, kPerChannel };
struct NormSpec {
  bool sandwich = false;
  const char *post_suffix = "ffn_norm.weight";
  const char *post_role = "post_norm";
  const char *output_suffix = nullptr;
  // Absent uses source metadata; present is the authored numerical policy.
  std::optional<double> epsilon;
  bool post_only = false;
  bool centered_shared_input = false;
  bool affine_layer_norm = false;
  bool grouped_rms = false;

  bool HasPostBranchNorms() const { return sandwich || post_only; }
};
enum class FfnActivation { kSwiGlu, kGelu, kReluSquared };
struct DecoderLayout {
  const char *qkv_role = nullptr;
  bool fused_ffn = false;
  AttentionGate gate = AttentionGate::kNone;
  NormSpec norm;
  bool canonical_qkv = false;
  bool attention_sink = false, output_bias = false;
  FfnActivation ffn_activation = FfnActivation::kSwiGlu;
  bool ffn_bias = false;
  bool fused_qkv_bias = false, vocabulary_bias = false;
  bool learned_positions = false;
};
enum class ArithmeticMode {
  kCompatibleQ8,
  kCanonicalQ8,
  kScaledF16,
  kOriginalF32
};
struct DecoderOutput {
  double post_epsilon = 0, scale = 1, cap = 0;
  ArithmeticMode arithmetic = ArithmeticMode::kCompatibleQ8;
};
enum class FeedForward { kDense, kRouted };
// GGUF score semantics and the selected physical router are independent.
enum class RoutingScore { kNone, kSoftmax, kSigmoid, kSelectedLogits };
enum class RoutingDispatch {
  kNone,
  kRmsRouted,
  kDirect,
  kCorrectedTop8,
  kCorrectedTop4,
  kPreweightedTop1,
  kEncoded,
  kMxfp4,
  kGatedShared
};
struct AllowedFormats {
  std::initializer_list<uint32_t> expert_gate_up;
  std::initializer_list<uint32_t> expert_down;
};
struct RoutingSpec {
  RoutingScore score = RoutingScore::kNone;
  RoutingDispatch dispatch = RoutingDispatch::kNone;
  double corrected_scale = 2.5;
  bool allow_trivial_groups = false;
  bool shared_width_from_count = false;
  bool use_full_softmax_probabilities = false;
  bool shared_decoder = false;
  bool width_from_feed_forward = false;
  bool swiglu_limits = false;
  bool implicit_selected_normalization = false;
  bool classic_expert_weights = false;
  uint32_t expert_groups = 0;
  uint32_t selected_groups = 0;
  uint32_t default_dense_layers = 0;
  bool implicit_gating = false;
  const AllowedFormats &ExpertFormats() const;
};

enum class SourcePublication {
  kEos,
  kTextAndTurn,
  kThreeStops,
  kEosAndTurn,
  kHostManaged
};
struct DecoderGeometry {
  uint32_t hidden_min = 128, hidden_multiple = 32;
  uint32_t head_width = 128, alternate_head_width = 0;
  uint32_t vocabulary_limit = 262208;
  uint32_t query_heads_limit = 128;
  uint32_t hidden_max = 32768;
  uint32_t layer_limit = 64;
  uint32_t head_width_multiple = 0;
};
struct DecoderMixer {
  uint32_t shortconv_taps = 0;
  bool required_frequencies = false;
  bool layer_adjacent_rope = false;
  bool require_all_tensors = false;
  bool decision_policy = false;
  bool gated_delta = false;
  bool grouped_gdn_inputs = false;
  bool repeated_loop = false;
  bool optional_neox_frequencies = false;
  bool repeated_stack = false;
  bool xdrope = false;
  bool sequential_text_mrope = false;
  bool mamba2 = false;
  bool vector_decay = false;
};
enum class TextVision { kNone, kSections, kInterleavedSections };
// Semantic differences of the ordinary causal RMS/SwiGLU sequence. Product
// membership and platform implementation remain outside the logical model.
struct ArchitectureSpec {
  const char *family;
  const char *backbone;
  AttentionSpec attention;
  DecoderRotary rotary;
  TextVision vision;
  std::optional<double> default_rope_base;
  SourcePublication publication = SourcePublication::kTextAndTurn;
  std::optional<uint64_t> context_limit = std::nullopt;
  FeedForward ffn = FeedForward::kDense;
  RopeSchedule rope_schedule;
  bool tied_output_required = false;
  DecoderLayout layout;
  WindowSchedule window;
  DecoderGeometry geometry;
  DecoderOutput output;
  RoutingSpec routing;
  bool shared_experts = false;
  bool expert_bias = false;
  bool sqrt_embedding = false;
  bool required_routing_metadata = false, required_window = false;
  bool untied_output_required = false;
  const char *expert_correction_role = nullptr;
  DecoderMixer mixer;
  const char *feed_forward_key = "feed_forward_length";
  bool raw_publication = false;
  bool auxiliary_tail = false;
  bool checkpoint_scales = false;
};
struct ModelDescriptor;
bool SupportsPlainDecoderYarn(const ArchitectureSpec &spec,
                              const ModelDescriptor &model);
const ArchitectureSpec *FindArchitectureSpec(std::string_view family);
ArchitectureSpec DecoderSpecForExperts(const ArchitectureSpec &, bool routed);
ArchitectureSpec DecoderSpecForLayers(const ArchitectureSpec &,
                                      uint64_t layers);
} // namespace hrx::model
#endif
