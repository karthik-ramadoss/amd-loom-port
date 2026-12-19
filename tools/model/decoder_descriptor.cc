// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/architectures/qwen35moe_capabilities.h"

#include <limits>

namespace hrx::model {

bool SupportsPlainDecoderYarn(const ArchitectureSpec &spec,
                              const ModelDescriptor &m) {
  if (spec.attention.geometry == AttentionGeometry::kAbsorbedLowRank)
    return spec.mixer.vector_decay;
  // This provider adds projection biases before full-width NeoX rotation.
  return spec.attention.geometry == AttentionGeometry::kOrdinary &&
         spec.attention.qkv_bias && !spec.attention.head_norm &&
         !spec.attention.projection_norm && spec.vision == TextVision::kNone &&
         spec.ffn == FeedForward::kDense &&
         spec.rope_schedule.layers == LayerRope::kGlobal &&
         m.rope.width == 128 && m.key_head_width == m.rope.width;
}

} // namespace hrx::model

namespace hrx::model::internal {
namespace {

std::vector<float> SwiGluLimits(const Loader &l, const char *key,
                                size_t layers) {
  const auto *field = l.Field(key);
  if (!field)
    return std::vector<float>(layers, 0);
  const auto limit = [&](const MetadataScalar &value) {
    const auto *number = std::get_if<double>(&value);
    if (!number || !std::isfinite(*number) || *number < 0 ||
        *number > std::numeric_limits<float>::max())
      l.Fail(std::string("invalid SwiGLU clamp: ") + key);
    return float(*number == 0 ? 0 : *number);
  };
  if (field->source_type != 9)
    return std::vector<float>(layers, limit(field->scalar));
  if (field->elements_omitted || field->element_count != layers ||
      field->elements.size() != layers)
    l.Fail(std::string("invalid SwiGLU clamp schedule: ") + key);
  std::vector<float> limits;
  limits.reserve(layers);
  for (const auto &value : field->elements)
    limits.push_back(limit(value));
  return limits;
}

} // namespace

void ReadArchitecture(const Loader &l, ModelDescriptor &m,
                      const ArchitectureSpec &base,
                      DecoderCausality causality) {
  const auto architecture = DecoderSpecForExperts(
      base, m.family == "llama" && l.Int("expert_count", 0, false) != 0);
  if (architecture.mixer.mamba2) {
    ReadNemotronH(l, m, architecture);
    return;
  }
  if (architecture.mixer.repeated_loop) {
    ReadDecoderShape(l, m);
    ReadLoopFacts(l, m);
    return;
  }
  if (architecture.mixer.decision_policy &&
      causality == DecoderCausality::kCausal &&
      (architecture.publication == SourcePublication::kHostManaged ||
       l.Field("decision.type"))) {
    ReadDecisionFacts(l, m);
    ReadArchitecture(l, m, *FindArchitectureSpec("lfm3-d1"),
                     DecoderCausality::kNoncausal);
    return;
  }
  const auto taps = architecture.mixer.shortconv_taps;
  const bool gated = architecture.mixer.gated_delta;
  const bool absorbed =
      architecture.attention.geometry == AttentionGeometry::kAbsorbedLowRank;
  const bool asymmetric =
      architecture.attention.geometry == AttentionGeometry::kAsymmetric;
  if (architecture.ffn == FeedForward::kRouted ||
      architecture.checkpoint_scales)
    ReadDecoderGeometry(l, m, taps != 0 || architecture.mixer.vector_decay,
                        gated || architecture.auxiliary_tail,
                        architecture.feed_forward_key, asymmetric || absorbed,
                        causality, architecture.checkpoint_scales);
  else
    ReadDecoderDimensions(
        l, m, taps != 0, gated || architecture.auxiliary_tail, causality,
        architecture.attention.geometry == AttentionGeometry::kLowRank,
        architecture.mixer.repeated_stack);
  if (architecture.mixer.repeated_stack) {
    const auto passes = l.Int("num_loops", 1);
    if (passes > 512 / m.layers.size())
      l.Fail("repeated decoder stack exceeds the logical layer limit");
    bool skip_norm = false;
    if (const auto *field = l.Field("skip_loop_final_norm")) {
      const auto *value = std::get_if<bool>(&field->scalar);
      if (field->source_type == 9 || !value)
        l.Fail("expected boolean metadata: " + l.prefix +
               "skip_loop_final_norm");
      skip_norm = *value;
    }
    const auto scale = l.Real("attention.scale", 0, false);
    if (scale != 0 &&
        (!std::isfinite(static_cast<float>(scale)) || float(scale) <= 0))
      l.Fail("invalid repeated decoder attention scale");
    m.repeated_stack =
        ModelDescriptor::RepeatedStack{passes, !skip_norm, scale};
  }
  auto spec = DecoderSpecForLayers(architecture, m.layers.size());
  const bool sectioned =
      spec.mixer.sequential_text_mrope && l.Field("rope.dimension_sections");
  if (sectioned) {
    const auto parts = l.Dimensions("rope.dimension_sections", 4, {}, true);
    // Text positions replicate the first three coordinates; the fourth is
    // stationary. Only a full-head rotation over the replicated axes is used.
    const auto pairs = m.rope.width / 2;
    if (!parts[0] || !parts[1] || parts[3] ||
        m.rope.width != m.key_head_width || m.rope.width % 2 ||
        parts[0] > pairs || parts[1] > pairs - parts[0] ||
        parts[2] != pairs - parts[0] - parts[1])
      l.Fail("unsupported text rope.dimension_sections");
    std::copy(parts.begin(), parts.end(), m.rope.sections.begin());
    spec.rotary = DecoderRotary::kPlain;
    spec.rope_schedule.fixed_width = spec.geometry.head_width;
    spec.attention.qkv_bias =
        FindTensor(l.catalog, "blk.0.attn_q.bias") != nullptr;
    if (!spec.attention.qkv_bias)
      for (const auto &layer : m.layers)
        for (const char *suffix : {"attn_q.bias", "attn_k.bias", "attn_v.bias"})
          if (FindTensor(l.catalog,
                         "blk." + std::to_string(layer.index) + "." + suffix))
            l.Fail("inconsistent sectioned QKV bias");
  }
  const bool factored_partial =
      spec.rope_schedule.layers == LayerRope::kFactoredPartial;
  const bool mixed = spec.attention.geometry == AttentionGeometry::kMixedWidth;
  if (spec.window.pattern == WindowPattern::kNone && !mixed)
    l.Unsupported("attention.sliding_window");
  if (!sectioned && (spec.rope_schedule.layers == LayerRope::kFixedPartial ||
                     spec.mixer.layer_adjacent_rope))
    l.Unsupported("rope.dimension_sections");
  const bool low_rank = spec.attention.geometry == AttentionGeometry::kLowRank;
  if (low_rank)
    m.low_rank_attention = LowRankAttentionDescriptor{
        l.Int("attention.q_lora_rank"), l.Int("attention.kv_lora_rank")};
  if (taps && spec.window.pattern == WindowPattern::kNone)
    l.Unsupported("attention.sliding_window_pattern");
  if (spec.ffn == FeedForward::kRouted && !mixed)
    ReadDecoderExpertsForArchitecture(l, m, spec);
  if (absorbed)
    m.low_rank_attention = LowRankAttentionDescriptor{
        l.Int("attention.q_lora_rank", 0, false),
        l.Int("attention.kv_lora_rank"), l.Int("attention.key_length_mla"),
        l.Int("attention.value_length_mla")};
  if (spec.mixer.vector_decay) {
    const auto width = l.Int("kda.head_dim");
    const auto kernel = l.Int("ssm.conv_kernel");
    const float bound =
        float(l.Real("kda.gate_lower_bound", std::nullopt, false));
    const auto *safe = l.Field("kda.safe_gate");
    if ((safe && (safe->source_type != 7 || !std::get_if<bool>(&safe->scalar) ||
                  !std::get<bool>(safe->scalar))) ||
        !width || width > 128 || kernel < 2 || kernel > 16 ||
        !std::isfinite(bound) || bound >= 0)
      l.Fail("unsupported vector-decay recurrence geometry");
    m.vector_decay = VectorDecayDescriptor{width, kernel, bound};
    // GGUF writers use either latent-cache or projected V width in this field.
    if (m.value_head_width != m.low_rank_attention->kv_rank &&
        m.value_head_width != m.low_rank_attention->projected_value_width)
      l.Fail("invalid gated MLA value width");
    m.value_head_width = m.low_rank_attention->kv_rank;
    if (l.Field("rope.dimension_sections")) {
      const auto sections =
          l.Dimensions("rope.dimension_sections", 4, {}, true);
      // Text positions share the first three coordinates. A nonempty fourth
      // section would rotate against a different coordinate.
      if (sections[3] ||
          sections[0] + sections[1] + sections[2] != m.rope.width / 2)
        l.Fail("unsupported gated MLA text rotary sections");
      std::copy(sections.begin(), sections.end(), m.rope.sections.begin());
    }
  }
  if ((spec.window.pattern == WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == LayerRope::kLocalBase) &&
      l.Real("final_logit_softcapping", 0, false) != 0)
    l.Fail("unsupported decoder final logit softcap");
  if (asymmetric) {
    const double scale = l.Real("attention.value_scale", 1, false);
    if (!std::isfinite(scale))
      l.Fail("invalid attention output scale");
    m.attention_output_scale = scale == 0 ? 1 : scale;
  }
  if (spec.layout.learned_positions)
    m.rope.width = 0;
  const auto stored_rotary_width = m.rope.width;
  if (factored_partial) {
    if (m.key_head_width != 128 || stored_rotary_width != 128 ||
        l.Int("moe_every_n_layers", 1, false) != 1)
      l.Fail("unsupported factored partial rotary or MoE schedule");
    m.rope.width = stored_rotary_width / 2;
  }
  if (spec.rotary == DecoderRotary::kLongRope) {
    m.rope.base = l.Real("rope.freq_base");
    m.rope.original_context = l.Int("rope.scaling.original_context_length");
    m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor", 1));
    const bool full_plain =
        m.rope.width == m.key_head_width &&
        !FindTensor(l.catalog, "rope_factors_short.weight") &&
        !FindTensor(l.catalog, "rope_factors_long.weight");
    m.rope.scaling_kind = full_plain ? "none" : "longrope";
    const auto scaling = l.String("rope.scaling.type", m.rope.scaling_kind);
    if (scaling != m.rope.scaling_kind || m.key_head_width < 64 ||
        m.key_head_width > 128 || m.key_head_width % 16 || !m.rope.width ||
        m.rope.width % 2 || m.rope.width > m.key_head_width ||
        !m.rope.original_context ||
        (full_plain && m.rope.longrope_amplitude != 1))
      l.Fail("unsupported LongRoPE factor geometry");
  } else if (!spec.layout.learned_positions) {
    if (m.rope.width != m.key_head_width &&
        spec.rope_schedule.layers != LayerRope::kLocalWidth &&
        spec.rope_schedule.layers != LayerRope::kFixedPartial &&
        !spec.rope_schedule.VariableQueryHeads() && !low_rank && !absorbed &&
        !gated)
      l.Fail("invalid RoPE width");
    ReadRope(l, m, l.Real("rope.freq_base", spec.default_rope_base),
             spec.mixer.xdrope);
    if (spec.rotary == DecoderRotary::kPlain && m.rope.scaling_kind == "yarn" &&
        !SupportsPlainDecoderYarn(spec, m))
      l.Fail("unsupported plain decoder RoPE scaling");
  }
  if (absorbed) {
    auto &mla = *m.low_rank_attention;
    const auto rope = m.rope.width;
    if (!rope || rope > 256 || rope % 2 || mla.query_head_width <= rope ||
        !mla.projected_value_width || !mla.kv_rank ||
        m.key_head_width != mla.kv_rank + rope ||
        m.value_head_width != mla.kv_rank || m.key_head_width > 1024 ||
        m.key_head_width % 32 || mla.query_rank > 32768 ||
        (mla.query_rank && (mla.query_rank < 128 || mla.query_rank % 32)) ||
        l.Real("attention.temperature_scale", 0, false) != 0)
      l.Fail("unsupported absorbed latent attention geometry");
    if (m.rope.scaling_kind == "none")
      m.rope.scaling_factor = 1;
    const float factor = float(m.rope.scaling_factor);
    const float amplitude = float(l.Real("rope.scaling.attn_factor", 1, false));
    const float logmul =
        float(l.Real("rope.scaling.yarn_log_multiplier", 0, false)) / 0.1f;
    const float logarithm = std::log(factor);
    const float magnitude = 1 + 0.1f * logarithm;
    const bool yarn = m.rope.scaling_kind == "yarn";
    // DeepSeek2 uses the same multiplier for both terms in the ratio when
    // the checkpoint declares mscale_all_dims. The other case uses mscale=1.
    const float rotary_amplitude =
        yarn && logmul == 0 && factor > 1 ? amplitude * magnitude : amplitude;
    const float original_amplitude =
        yarn ? rotary_amplitude : amplitude * magnitude;
    const float mscale = original_amplitude * (1 + 0.1f * logmul * logarithm);
    mla.score_scale = (spec.mixer.vector_decay ? 1.0f : mscale * mscale) /
                      std::sqrt(float(mla.query_head_width));
    if (!std::isfinite(mla.score_scale) || mla.score_scale <= 0 ||
        amplitude <= 0 || !std::isfinite(amplitude))
      l.Fail("invalid latent attention scale");
    // The vector-decay hybrid uses ordinary YaRN amplitude and unscaled
    // attention temperature. The other absorbed route has DeepSeek scaling.
    if (yarn) {
      if (!spec.mixer.vector_decay)
        m.rope.yarn_amplitude = rotary_amplitude;
    } else {
      m.rope.longrope_amplitude = amplitude;
    }
  }
  if (mixed)
    ReadPaddedDecoderFacts(l, m);
  if (gated)
    ReadGatedDeltaFacts(l, m, spec.rotary != DecoderRotary::kPlain);
  if (low_rank) {
    m.rope.longrope_amplitude = float(l.Real("rope.scaling.attn_factor", 1));
    const auto &ranks = *m.low_rank_attention;
    if (m.key_head_width > 128 || !m.value_head_width ||
        m.value_head_width > 128 || !m.rope.width ||
        m.rope.width >= m.key_head_width || m.rope.width % 2 ||
        !ranks.query_rank || ranks.query_rank > 32768 ||
        ranks.query_rank % 32 || !ranks.kv_rank || ranks.kv_rank > 32768 ||
        ranks.kv_rank % 32)
      l.Fail("unsupported low-rank positional/nonpositional head geometry");
  }
  if (spec.vision != TextVision::kNone)
    ReadVisionLanguageTextFacts(
        l, m, spec.vision == TextVision::kInterleavedSections);
  if (!spec.attention.head_norm && !spec.attention.projection_norm && !mixed)
    RejectHeadNorms(l, spec.family);
  if (spec.mixer.layer_adjacent_rope &&
      FindTensor(l.catalog, "rope_freqs.weight"))
    l.Fail("layer rotary decoder requires implicit frequencies");
  if (spec.rotary == DecoderRotary::kTemperature) {
    m.attention_temperature_scale =
        l.Real("attention.temperature_scale", 0, false);
    if (m.attention_temperature_scale < 0)
      l.Fail("negative attention temperature scale");
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("rope_freqs") != std::string::npos ||
          t.name.find("rope_factors") != std::string::npos)
        l.Fail("unsupported decoder rotary factor tensor: " + t.name);
  }
  if (spec.layout.norm.centered_shared_input) {
    const auto logit_multiplier = l.Real(
        "logit_scale",
        m.family == "cohere2" ? std::nullopt : std::optional<double>(0), false);
    if (logit_multiplier < 0 ||
        (m.family == "command-r" && m.layers.size() >= 64) ||
        l.Real("rope.freq_base_swa", m.rope.base, false) != m.rope.base ||
        FindTensor(l.catalog, "rope_freqs.weight"))
      l.Fail("unsupported centered parallel decoder profile");
  }
  if (spec.checkpoint_scales) {
    if (l.Int("expert_count", 0, false) || l.Int("expert_used_count", 0, false))
      l.Fail("unsupported expert metadata in dense Granite");
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("rope_freqs.weight") != std::string::npos ||
          t.name.find("rope_factors") != std::string::npos)
        l.Fail("unsupported Granite rotary factors: " + t.name);
    const auto nonzero_scale = [&](const char *key) {
      const auto scale = l.Real(key, 0, false);
      return scale == 0 ? 1.0 : scale;
    };
    m.decoder_scales = ModelDescriptor::DecoderScales{
        nonzero_scale("embedding_scale"), nonzero_scale("residual_scale"),
        nonzero_scale("attention.scale"), l.Real("logit_scale")};
    if (!l.Field("attention.scale") || l.Real("attention.scale", 0, false) == 0)
      m.decoder_scales->attention = 1 / std::sqrt(double(m.key_head_width));
    if (const auto *f = l.Field("rope.scaling.finetuned");
        f && std::get_if<bool>(&f->scalar) && !std::get<bool>(f->scalar))
      l.Fail("disabled Granite rotary schedule is unsupported");
    if (l.Field("deepstack_mapping"))
      l.Unsupported("deepstack_mapping");
  }
  if (spec.output.cap &&
      (l.Real("logit_scale") != spec.output.scale ||
       l.Real("final_logit_softcapping") != spec.output.cap ||
       m.rope.scaling_factor != 1))
    l.Fail("unsupported decoder output scalar policy");
  const bool gemma2 = std::string_view(spec.family) == "gemma2";
  if (gemma2) {
    m.attention_logit_softcap = l.Real("attn_logit_softcapping", 50, false);
    m.final_logit_softcap = l.Real("final_logit_softcapping", 30, false);
    if (!std::isfinite(m.attention_logit_softcap) ||
        m.attention_logit_softcap < 0 ||
        !std::isfinite(m.final_logit_softcap) || m.final_logit_softcap < 0)
      l.Fail("invalid Gemma2 logit softcap");
  }
  const bool scout = spec.routing.dispatch == RoutingDispatch::kPreweightedTop1;
  const auto window =
      spec.window.pattern == WindowPattern::kNone
          ? 0
          : l.Int("attention.sliding_window",
                  spec.required_window
                      ? std::nullopt
                      : std::optional<uint64_t>(
                            scout    ? 8192
                            : gemma2 ? 4096
                                     : spec.window.default_width),
                  spec.required_window);
  if (scout && window != 8192)
    l.Fail("unsupported Llama 4 Scout chunk width");
  if (scout && l.Real("rope.freq_base_swa", m.rope.base, false) != m.rope.base)
    l.Fail("unsupported Llama 4 Scout local frequency base");
  const auto *integer_map =
      spec.window.pattern == WindowPattern::kIntegerLayerMap
          ? l.Field("attention.sliding_window_pattern")
          : nullptr;
  if (spec.window.pattern == WindowPattern::kIntegerLayerMap &&
      (!integer_map || integer_map->source_type != 9 ||
       (integer_map->element_type != 4 && integer_map->element_type != 5) ||
       integer_map->elements_omitted ||
       (integer_map->element_count != m.layers.size() &&
        integer_map->element_count != m.stored_layer_count) ||
       integer_map->elements.size() != integer_map->element_count))
    l.Fail("invalid integer attention window schedule");
  const bool boolean_map = spec.rope_schedule.layers == LayerRope::kLocalWidth;
  const bool boolean_window =
      (spec.window.pattern == WindowPattern::kLayerMap &&
       spec.rope_schedule.layers == LayerRope::kLocalBase);
  const bool window_map = boolean_map || boolean_window || factored_partial;
  const bool periodic = spec.window.pattern == WindowPattern::kRopeEnabled;
  const bool coupled = spec.window.pattern == WindowPattern::kRopeMap;
  const bool independent = spec.rope_schedule.layers == LayerRope::kIndependent;
  const bool periodic_rope =
      (spec.window.pattern == WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == LayerRope::kLocalBase);
  const bool partial = spec.rope_schedule.layers == LayerRope::kPartial;
  const bool alternating = spec.window.pattern == WindowPattern::kAlternating;
  const auto *gemma_pattern =
      gemma2 ? l.Field("attention.sliding_window_pattern") : nullptr;
  const bool gemma_array = gemma_pattern && gemma_pattern->source_type == 9;
  const auto period =
      gemma2 && !gemma_array
          ? l.Int("attention.sliding_window_pattern", spec.window.period, false)
      : (periodic_rope || partial)
          ? l.Int("attention.sliding_window_pattern", spec.window.period, false)
      : alternating
          ? l.Int("attention.sliding_window_pattern", spec.window.period)
          : 0;
  if ((alternating || partial) && period != spec.window.period)
    l.Fail("unsupported decoder alternating attention pattern");
  const auto *pattern = (window_map || periodic || independent || coupled)
                            ? l.Field("attention.sliding_window_pattern")
                            : nullptr;
  const bool array = pattern && pattern->source_type == 9;
  const auto coupled_period =
      coupled && !array
          ? l.Int("attention.sliding_window_pattern", spec.window.period, false)
          : 0;
  if ((window_map || periodic || independent || coupled) &&
      ((!pattern && !scout && !spec.window.use_default) ||
       ((window_map || independent) && !array && !gemma2) ||
       (array &&
        (pattern->element_type != 7 || pattern->elements_omitted ||
         (pattern->element_count !=
              (factored_partial ? m.stored_layer_count : m.layers.size()) &&
          (!coupled || pattern->element_count != m.stored_layer_count)) ||
         pattern->elements.size() != pattern->element_count)) ||
       (pattern && !array && !gemma2 && !coupled &&
        l.Int("attention.sliding_window_pattern") !=
            spec.rope_schedule.disabled_every)))
    l.Fail("invalid decoder per-layer window schedule");
  const auto *rope_pattern =
      independent ? l.Field("attention.rope_pattern") : nullptr;
  if (independent &&
      (!rope_pattern || rope_pattern->source_type != 9 ||
       rope_pattern->element_type != 7 || rope_pattern->elements_omitted ||
       rope_pattern->element_count != m.layers.size() ||
       rope_pattern->elements.size() != m.layers.size()))
    l.Fail("invalid decoder independent rotary schedule");
  const auto localbase =
      gemma2 || integer_map ? l.Real("rope.freq_base_swa", m.rope.base, false)
      : (periodic_rope || factored_partial)
          ? l.Real("rope.freq_base_swa", 10000)
      : (window_map || partial) ? l.Real("rope.freq_base_swa")
                                : m.rope.base;
  const auto localwidth =
      factored_partial ? l.Int("rope.dimension_count_swa", stored_rotary_width)
      : (boolean_map || partial) ? l.Int("rope.dimension_count_swa")
                                 : m.rope.width;
  if (localwidth > m.key_head_width || localwidth % 2)
    l.Fail("invalid local RoPE width");
  BindGlobals(l, m);
  if (spec.layout.learned_positions)
    l.Bind(m, m.globals, "position_embedding",
           {m.embedding_width, m.training_context});
  if (spec.layout.vocabulary_bias)
    l.Bind(m, m.globals, "vocabulary_bias", {m.vocabulary_size});
  if (spec.layout.norm.affine_layer_norm)
    l.Bind(m, m.globals, "output_norm_bias", {m.embedding_width});
  if (mixed)
    BindPaddedDecoderGlobals(l, m);
  if (taps) {
    ShortConvolutionDescriptor conv;
    conv.width = m.embedding_width;
    conv.kernel = l.Int("shortconv.l_cache");
    if (conv.kernel < 2)
      l.Fail("short convolution requires at least two taps");
    conv.history_rows = conv.kernel - 1;
    m.short_convolution = conv;
  }
  if (spec.mixer.required_frequencies)
    l.Bind(m, m.globals, "rope_frequencies", {m.key_head_width / 2});
  if (m.rope.scaling_kind == "longrope" || low_rank)
    for (const char *role : {"rope_factors_short", "rope_factors_long"})
      l.Bind(m, m.globals, role, {m.rope.width / 2});
  if ((spec.rotary == DecoderRotary::kAdjacent ||
       spec.mixer.optional_neox_frequencies) &&
      !spec.mixer.required_frequencies)
    l.Bind(m, m.globals, "rope_frequencies", {m.rope.width / 2}, std::nullopt,
           true);
  if (asymmetric)
    for (auto &layer : m.layers) {
      layer.key_head_width = m.key_head_width;
      layer.value_head_width = m.value_head_width;
    }
  BindDecoderAttentionLayers(l, m, spec.attention, &spec);
  std::vector<float> routed_limits, shared_limits;
  if (spec.routing.swiglu_limits) {
    routed_limits = SwiGluLimits(l, "swiglu_clamp_exp", m.stored_layer_count);
    shared_limits = SwiGluLimits(l, "swiglu_clamp_shexp", m.stored_layer_count);
  }
  for (auto &d : m.layers) {
    if (mixed) {
      BindFeedForward(l, m, d);
      BindPaddedDecoderLayer(l, m, d);
      continue;
    }
    bool scheduled =
        !spec.layout.learned_positions && spec.rope_schedule.Enabled(d.index);
    if (independent) {
      const auto *flag = std::get_if<bool>(&rope_pattern->elements[d.index]);
      if (!flag)
        l.Fail("nonboolean decoder rotary flag");
      scheduled = *flag;
    }
    bool local = gemma2 ? (!period || d.index % period < period - 1)
                        : periodic && scheduled;
    if (partial)
      local = d.index % period != 0;
    if (periodic_rope)
      local = window && (!period || d.index % period < period - 1);
    if (coupled)
      local = !coupled_period || d.index % coupled_period < coupled_period - 1;
    if (alternating)
      local = d.index % period == 0;
    if (integer_map) {
      const auto &item = integer_map->elements[d.index];
      const auto *unsigned_flag = std::get_if<uint64_t>(&item);
      const auto *signed_flag = std::get_if<int64_t>(&item);
      if ((!unsigned_flag || *unsigned_flag > 1) &&
          (!signed_flag || (*signed_flag != 0 && *signed_flag != 1)))
        l.Fail("invalid integer attention window flag");
      local = unsigned_flag ? *unsigned_flag == 1
                            : signed_flag && *signed_flag == 1;
    }
    if (array) {
      const auto *flag = std::get_if<bool>(&pattern->elements[d.index]);
      if (!flag || (periodic && *flag != scheduled))
        l.Fail("invalid decoder window flag");
      local = *flag;
    }
    if (coupled)
      scheduled = local;
    if (d.kind == LayerKind::kShortConvolution && local)
      l.Fail("short convolution cannot have an attention window");
    if (local && !window)
      l.Fail("local layer requires positive sliding window");
    d.attention_window =
        (local || spec.window.pattern == WindowPattern::kUniform) ? window : 0;
    d.rope_base = local ? localbase : m.rope.base;
    d.rope_enabled = scheduled;
    if (spec.rope_schedule.disabled_every || partial || alternating ||
        boolean_map || factored_partial || independent || coupled || low_rank ||
        absorbed)
      d.rope_width = scheduled ? (local ? localwidth : m.rope.width) : 0;
    if (asymmetric)
      d.rope_width = m.rope.width;
    if (spec.ffn == FeedForward::kRouted) {
      BindDecoderExperts(l, m, spec, d);
      if (spec.routing.swiglu_limits &&
          d.index >= m.routed_experts->leading_dense_layers) {
        d.routed_swiglu_limit = routed_limits[d.index];
        d.shared_swiglu_limit = shared_limits[d.index];
      }
    } else if (spec.layout.fused_ffn) {
      l.Bind(m, d.tensors, "gate_up",
             {m.embedding_width, Product(2, d.feed_forward_width)}, d.index);
      l.Bind(m, d.tensors, "ffn_down",
             {d.feed_forward_width, m.embedding_width}, d.index);
    } else if (spec.layout.ffn_activation != FfnActivation::kSwiGlu) {
      l.Bind(m, d.tensors, "ffn_up", {m.embedding_width, d.feed_forward_width},
             d.index);
      l.Bind(m, d.tensors, "ffn_down",
             {d.feed_forward_width, m.embedding_width}, d.index);
      if (spec.layout.ffn_bias) {
        l.Bind(m, d.tensors, "ffn_up_bias", {d.feed_forward_width}, d.index);
        l.Bind(m, d.tensors, "ffn_down_bias", {m.embedding_width}, d.index);
      }
    } else {
      BindFeedForward(l, m, d);
    }
  }
  if (gated && spec.ffn == FeedForward::kRouted) {
    std::string error;
    if (!CheckRoutedGdnCapabilities(m, spec.mixer.grouped_gdn_inputs, &error))
      l.Fail(error);
  }
  for (const auto &t : l.catalog.tensors) {
    if (IsAuxiliaryLayerTensor(m, t.name))
      continue;
    if (spec.mixer.require_all_tensors) {
      bool bound = false;
      for (const auto &b : m.globals)
        bound |= b.tensor.name == t.name;
      for (const auto &layer : m.layers)
        for (const auto &b : layer.tensors)
          bound |= b.tensor.name == t.name;
      if (!bound)
        l.Fail("unsupported decoder tensor: " + t.name);
    }
    if ((spec.layout.norm.sandwich || spec.attention.projection_norm ||
         (spec.layout.norm.centered_shared_input &&
          !spec.layout.norm.affine_layer_norm)) &&
        !spec.attention.qkv_bias && t.name.find(".bias") != std::string::npos) {
      const bool correction =
          spec.expert_correction_role &&
          std::any_of(m.layers.begin(), m.layers.end(), [&](const auto &layer) {
            return std::any_of(layer.tensors.begin(), layer.tensors.end(),
                               [&](const auto &binding) {
                                 return binding.role ==
                                            spec.expert_correction_role &&
                                        binding.tensor.name == t.name;
                               });
          });
      if (!correction)
        l.Fail("unsupported decoder bias tensor: " + t.name);
    }
    if (spec.layout.qkv_role && spec.layout.gate == AttentionGate::kPerHead &&
        (t.name.find(".attn_q.weight") != std::string::npos ||
         t.name.find(".attn_k.weight") != std::string::npos ||
         t.name.find(".attn_v.weight") != std::string::npos ||
         t.name.find(".post_attention_norm.weight") != std::string::npos ||
         t.name.find(".post_ffw_norm.weight") != std::string::npos))
      l.Fail("unsupported fused decoder tensor role: " + t.name);
  }
}
} // namespace hrx::model::internal
