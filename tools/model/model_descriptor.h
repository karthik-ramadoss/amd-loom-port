// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#ifndef LOOM_PORT_TOOLS_MODEL_MODEL_DESCRIPTOR_H_
#define LOOM_PORT_TOOLS_MODEL_MODEL_DESCRIPTOR_H_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tools/model/gguf_catalog.h"

namespace hrx::model {

enum class LayerKind {
  kAttention,
  kGatedDeltaNet,
  kVectorDecay,
  kShortConvolution,
  kMamba2,
  kFeedForward,
  kGatedDeltaProduct
};

struct TensorBinding {
  std::string role;
  TensorRecord tensor;
};

struct LayerDescriptor {
  uint32_t index = 0;
  LayerKind kind = LayerKind::kAttention;
  std::optional<uint32_t> attention_ordinal;
  std::optional<uint32_t> recurrent_ordinal;
  std::optional<uint32_t> convolution_ordinal;

  uint64_t feed_forward_width = 0;
  uint64_t query_heads = 0;
  uint64_t kv_heads = 0;
  // Explicit per-layer widths for mixed-head families; other readers leave0.
  uint64_t key_head_width = 0;
  uint64_t value_head_width = 0;
  // Effective causal window (zero means full history) and per-layer RoPE base.
  uint64_t attention_window = 0;
  double rope_base = 10000;
  // Zero inherits the model rotary width; otherwise the effective layer width.
  uint64_t rope_width = 0;
  // NoPE layers still retain Q/K normalization and ordinary cache semantics.
  bool rope_enabled = true;
  float routed_swiglu_limit = 0, shared_swiglu_limit = 0;
  std::vector<TensorBinding> tensors;
};

struct RopeDescriptor {
  uint64_t width = 0;
  // Payload-derived active NeoX pairs, distinct from width/partner separation.
  // Zero is unknown/not consumed; Gemma4 numerical setup requires source facts.
  uint64_t proportional_pairs = 0;
  uint64_t original_context = 0;
  double base = 10000;
  double scaling_factor = 1;
  // Resolved YaRN facts. amplitude is complete Q/K rotary magnitude, not an
  // additional log multiplier; only rotated channels consume it.
  float yarn_beta_fast = 32;
  float yarn_beta_slow = 1;
  float yarn_low = 0;
  float yarn_high = 0;
  float yarn_amplitude = 1;
  // Stored LongRoPE magnitude; only the rotated head prefix consumes it.
  float longrope_amplitude = 1;
  std::string scaling_kind = "linear";
  std::array<uint64_t, 4> sections{};
};

struct SsmDescriptor {
  uint64_t convolution_kernel = 0;
  uint64_t inner_width = 0;
  uint64_t state_width = 0;
  uint64_t key_heads = 0;
  uint64_t value_heads = 0;
  uint64_t convolution_history_elements = 0;
  uint64_t recurrent_state_elements = 0;
};

struct VectorDecayDescriptor {
  uint64_t width = 0;
  uint64_t taps = 0;
  float lower_bound = 0;
};

struct ShortConvolutionDescriptor {
  uint64_t width = 0;
  uint64_t kernel = 0;
  uint64_t history_rows = 0;
};

struct RoutedExpertsDescriptor {
  uint64_t expert_count = 0;
  uint64_t experts_per_token = 0;
  // Expert width is independent of the checkpoint's dense FFN metadata.
  uint64_t feed_forward_width = 0;
  uint64_t shared_feed_forward_width = 0;
  uint64_t shared_expert_count = 0;
  uint64_t leading_dense_layers = 0;
  uint64_t expert_groups = 1;
  uint64_t selected_groups = 1;
  uint64_t scoring_function = 0;
  float weight_scale = 1;
  bool normalize_weights = false;
};

struct VisionLanguageDescriptor {
  std::array<uint64_t, 4> rope_sections{};
  bool interleaved_rope = false;
  uint64_t deepstack_layers = 0;
};

// Original low-rank projection geometry, independent of cache representation.
struct LowRankAttentionDescriptor {
  uint64_t query_rank = 0;
  uint64_t kv_rank = 0;
  uint64_t query_head_width = 0;
  uint64_t projected_value_width = 0;
  float score_scale = 0;
};

struct DecisionDescriptor {
  std::string type;
  double noul_temperature = 0;
  double choice_temperature = 0;
  double score_temperature = 0;
};

struct Gemma3nDescriptor {
  uint32_t streams = 0;
  uint32_t active_stream = 0;
  uint64_t laurel_rank = 0;
  std::vector<uint32_t> kv_producer;
};

// Additional source facts for the four-stream qwen4exp decoder. Sizes and hash
// constants describe the checkpoint, not an allocation or serving state ABI.
struct Qwen4ExpDescriptor {
  uint64_t residual_streams = 0;
  uint64_t hyperconnection_rank = 0;
  uint64_t indexer_heads = 0;
  uint64_t indexer_key_width = 0;
  uint64_t indexer_top_k = 0;
  std::vector<uint64_t> compression_ratios;
  std::vector<uint64_t> ple_layers;
  uint64_t ple_ngram = 0;
  uint64_t ple_heads_per_ngram = 0;
  uint64_t ple_convolution = 0;
  uint64_t ple_width = 0;
  uint64_t ple_reset_id = 0;
  uint64_t ple_image_id = 0;
  uint64_t ple_table_rows = 0;
  uint64_t ple_logical_rows = 0;
  std::vector<uint64_t> ple_multipliers;
  std::vector<uint64_t> ple_offsets;
  std::vector<uint64_t> ple_vocabularies;
  // The optional trailing predictor owns one complete physical layer plus its
  // six next-token input/head tensors. It is not part of the ordinary loop.
  std::optional<LayerDescriptor> next_token_predictor;
  // Zero until resolved from the primary header's admitted token-type span.
  // ModelDescriptor::vocabulary_size continues to describe physical rows.
  uint64_t logical_vocabulary_size = 0;
};

// Physical layer facts. Repeated loop passes share these weights, not state.
struct Inkling2Descriptor {
  bool legacy_loop_layout = false;
  bool loop_varying = false;
  uint64_t padded_vocabulary_size = 0;
  uint64_t relative_width = 0;
  uint64_t relative_extent = 0;
  uint64_t convolution_taps = 0;
  uint64_t residual_block_layers = 0;
  uint64_t loop_start = 0;
  uint64_t loop_end = 0;
  uint64_t loop_passes = 0;
  uint64_t loop_gate_rank = 0;
  uint64_t log_scale_floor = 0;
  double qk_clip = 0;
  double relative_clip = 0;
  double log_scale_alpha = 0;
  double expert_weights_scale = 0;
  double situ_beta = 0;
  double situ_linear_beta = 0;
  double final_logit_softcap = 0;
};

enum class Mistral5StorageLayout {
  kFusedMatrixRetention,
  kFusedVectorRetention,
  kExpandedDense,
};

struct Mistral5Descriptor {
  Mistral5StorageLayout storage_layout =
      Mistral5StorageLayout::kFusedMatrixRetention;
  enum class FfnKind { kNone, kDense, kLatentExperts };
  // Indexes in the source tensor directory's blk.<index> namespace.
  struct PhysicalBlock {
    uint32_t mixer = 0;
    std::optional<uint32_t> ffn;
    FfnKind ffn_kind = FfnKind::kNone;
  };
  std::vector<PhysicalBlock> physical_blocks;
  std::string sublayer_pattern;
  uint64_t residual_streams = 0;
  double max_forget = 0;
  double relu_clamp = 0;
  uint64_t indexer_heads = 0;
  uint64_t indexer_head_width = 0;
  uint64_t indexer_top_k = 0;
  double indexer_epsilon = 0;
  uint64_t gdp_key_width = 0;
  uint64_t gdp_value_width = 0;
  uint64_t gdp_updates = 0;
  double gdp_decay_lower_bound = 0;
  uint64_t expert_latent_width = 0;
  struct Predictor {
    uint64_t depth = 0;
    std::optional<uint32_t> physical_block;
    std::vector<TensorBinding> tensors;
    std::vector<MetadataRecord> metadata;
  };
  std::optional<Predictor> predictor;
  // Opaque attachment records for later vision qualification.
  std::vector<TensorRecord> vision_tensors;
  std::vector<MetadataRecord> vision_metadata;
};

struct ModelDescriptor {
  std::string family;
  // Source facts retained even when the selected assembly admits text only.
  std::optional<VisionLanguageDescriptor> vision_language;
  std::string name;

  uint64_t embedding_width = 0;
  uint64_t vocabulary_size = 0;
  uint64_t training_context = 0;
  // Physical block_count before removing a trailing next-token predictor.
  // Zero denotes an unspecified count in programmatically built descriptors.
  uint64_t stored_layer_count = 0;
  uint64_t key_head_width = 0;
  uint64_t value_head_width = 0;
  double rms_epsilon = 0;
  uint64_t rms_norm_groups = 1;
  struct DecoderScales {
    double embedding, residual, attention, logits_divisor;
  };
  std::optional<DecoderScales> decoder_scales;
  // Optional query-only, absolute-position attention temperature coefficient.
  double attention_temperature_scale = 0;
  double attention_output_scale = 1;
  double attention_logit_softcap = 0;
  double final_logit_softcap = 0;
  // Optional per-layer input and producer-cache reuse facts (zero when absent).
  uint64_t layer_input_width = 0;
  uint64_t shared_kv_layers = 0;

  RopeDescriptor rope;
  std::optional<LowRankAttentionDescriptor> low_rank_attention;
  std::optional<SsmDescriptor> ssm;
  std::optional<VectorDecayDescriptor> vector_decay;
  std::optional<ShortConvolutionDescriptor> short_convolution;
  std::optional<RoutedExpertsDescriptor> routed_experts;
  std::optional<DecisionDescriptor> decision;
  std::optional<Gemma3nDescriptor> gemma3n;
  std::optional<Qwen4ExpDescriptor> qwen4exp;
  std::optional<Inkling2Descriptor> inkling2;
  std::optional<Mistral5Descriptor> mistral5;
  struct RepeatedStack {
    uint64_t passes;
    bool normalize_between;
    double attention_scale;
  };
  std::optional<RepeatedStack> repeated_stack;
  bool output_tied_to_embedding = false;
  std::vector<TensorBinding> globals;
  std::vector<LayerDescriptor> layers;
};

// Logical structural admission only: no dtype/backend/pipeline qualification.
// Owns bindings; catalog and output may be destroyed independently. Failure
// leaves output unchanged. Unsupported architecture features are diagnosed.
bool LoadModelDescriptor(const GgufCatalog &catalog, ModelDescriptor *model,
                         std::string *error);

} // namespace hrx::model

#endif // LOOM_PORT_TOOLS_MODEL_MODEL_DESCRIPTOR_H_
