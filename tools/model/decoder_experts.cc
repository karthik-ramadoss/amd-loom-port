// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"

namespace hrx::model {

const AllowedFormats &RoutingSpec::ExpertFormats() const {
  // The selected-expert operations publish separate gate/up and down format
  // domains. Biased experts use one block32 codec for the whole bank.
  static constexpr AllowedFormats selected{
      {12, 13, 14, 8, 10, 16, 17, 18, 19, 21, 22, 23, 29, 42},
      {12, 13, 14, 8, 6, 10, 16, 17, 18, 19, 21, 22, 23, 29, 42}};
  static constexpr AllowedFormats selected_classic_down{
      {12, 13, 14, 8, 10, 16, 17, 18, 19, 29, 42},
      {12, 13, 14, 8, 6, 2, 10, 16, 17, 18, 19, 29, 42}};
  static constexpr AllowedFormats biased_block32{{39, 8}, {39, 8}};
  static constexpr AllowedFormats selected_classic{{12, 13, 14, 8, 6, 7, 2},
                                                   {12, 13, 14, 8, 6, 7, 2}};
  if (classic_expert_weights)
    return selected_classic;
  if (dispatch == RoutingDispatch::kCorrectedTop8 && allow_trivial_groups)
    return selected_classic_down;
  return dispatch == RoutingDispatch::kMxfp4 ? biased_block32 : selected;
}

} // namespace hrx::model

namespace hrx::model::internal {

// These policies describe actual routing math. Common metadata checks, tensor
// rank/extent binding and shared-width ownership do not belong to each family.
void ReadDecoderExpertsForArchitecture(const Loader &l, ModelDescriptor &m,
                                       const ArchitectureSpec &spec) {
  const bool gated = spec.routing.dispatch == RoutingDispatch::kGatedShared;
  RoutedExpertsDescriptor e;
  e.expert_count = l.Int("expert_count");
  e.experts_per_token = l.Int("expert_used_count");
  const bool implied_widths = gated && !spec.mixer.gated_delta;
  std::optional<uint64_t> implied_expert_width;
  if (implied_widths) {
    const auto total = l.Int("feed_forward_length");
    if (!e.experts_per_token)
      l.Fail("missing shared expert fanout");
    if (total % e.experts_per_token && !l.Field("expert_feed_forward_length"))
      l.Fail("invalid implied routed feed-forward width");
    implied_expert_width = total / e.experts_per_token;
  }
  e.feed_forward_width =
      l.Int(spec.routing.width_from_feed_forward ? "feed_forward_length"
                                                 : "expert_feed_forward_length",
            implied_expert_width);
  if (spec.routing.width_from_feed_forward &&
      l.Int("expert_feed_forward_length", e.feed_forward_width, false) !=
          e.feed_forward_width)
    l.Fail("conflicting routed feed-forward widths");
  e.shared_feed_forward_width =
      l.Int("expert_shared_feed_forward_length",
            implied_widths ? l.Int("feed_forward_length") : 0, false);
  const bool corrected =
      spec.routing.dispatch == RoutingDispatch::kCorrectedTop8;
  const bool corrected4 =
      spec.routing.dispatch == RoutingDispatch::kCorrectedTop4;
  const bool preweighted =
      spec.routing.dispatch == RoutingDispatch::kPreweightedTop1;
  e.shared_expert_count =
      l.Int("expert_shared_count",
            (corrected && spec.shared_experts) || preweighted ? 1 : 0, false);
  if (spec.routing.shared_width_from_count) {
    const auto shared_width =
        Product(e.feed_forward_width, e.shared_expert_count);
    if (e.shared_feed_forward_width &&
        e.shared_feed_forward_width != shared_width)
      l.Fail("shared expert width does not match the source expert count");
    e.shared_feed_forward_width = shared_width;
  }
  e.leading_dense_layers =
      l.Int("leading_dense_block_count",
            ((corrected && spec.shared_experts &&
              !spec.routing.classic_expert_weights) ||
             corrected4)
                ? std::nullopt
                : std::optional<uint64_t>(spec.routing.default_dense_layers),
            false);
  if (corrected && spec.shared_experts && !spec.routing.shared_decoder &&
      e.shared_expert_count != 1)
    l.Fail("unsupported corrected sigmoid shared/dense structure");
  if (e.experts_per_token > e.expert_count ||
      e.leading_dense_layers >= m.layers.size() ||
      (spec.shared_experts
           ? ((!gated && !e.shared_expert_count) ||
              !e.shared_feed_forward_width ||
              (gated ? (e.shared_expert_count || e.leading_dense_layers)
                     : e.shared_feed_forward_width % e.shared_expert_count))
           : (e.shared_expert_count || e.shared_feed_forward_width ||
              (!corrected4 && !spec.routing.default_dense_layers &&
               e.leading_dense_layers))))
    l.Fail("unsupported decoder shared/dense expert structure");
  if (spec.attention.geometry == AttentionGeometry::kAbsorbedLowRank) {
    e.scoring_function = l.Int("expert_gating_func", 0, false);
    if (!e.scoring_function) {
      // Older GLM exports omit the gating kind. Match the donor's metadata
      // compatibility rule for these GGUFs.
      e.scoring_function =
          (m.stored_layer_count == 47 || m.stored_layer_count == 48) &&
                  m.vocabulary_size == 154880
              ? 2
              : 1;
    }
    const float scale = float(l.Real("expert_weights_scale", 1, false));
    e.weight_scale = scale == 0 ? 1 : scale;
    e.expert_groups =
        std::max(l.Int("expert_group_count", 0, false), uint64_t{1});
    e.selected_groups =
        std::max(l.Int("expert_group_used_count", 0, false), uint64_t{1});
    const auto *field = l.Field("expert_weights_norm");
    if (field) {
      const auto *normalized = std::get_if<bool>(&field->scalar);
      if (field->source_type != 7 || !normalized)
        l.Fail("invalid expert weight normalization");
      e.normalize_weights = *normalized;
    }
    if ((spec.mixer.vector_decay &&
         (e.scoring_function != 2 || e.expert_groups <= 1 ||
          !e.normalize_weights)) ||
        (e.scoring_function != 1 && e.scoring_function != 2) ||
        !std::isfinite(scale) || scale < 0 ||
        e.expert_count % e.expert_groups ||
        e.selected_groups > e.expert_groups ||
        (e.expert_groups > 1 && e.expert_count / e.expert_groups < 2) ||
        e.experts_per_token >
            e.selected_groups * (e.expert_count / e.expert_groups))
      l.Fail("unsupported latent decoder expert routing metadata");
    m.routed_experts = e;
    return;
  }
  const bool sigmoid = spec.routing.score == RoutingScore::kSigmoid;
  const bool selected = spec.routing.score == RoutingScore::kSelectedLogits;
  const uint64_t function = sigmoid ? 2 : selected ? 3 : 1;
  const auto scale = l.Real(
      "expert_weights_scale",
      spec.required_routing_metadata ? std::nullopt : std::optional<double>(1));
  const bool require_gating = (spec.required_routing_metadata || corrected4) &&
                              !spec.routing.implicit_gating;
  const auto gating =
      l.Int("expert_gating_func",
            require_gating ? std::nullopt : std::optional<uint64_t>(function),
            !spec.routing.implicit_gating);
  if ((gating != function && !(spec.routing.implicit_gating && gating == 0)) ||
      (scale != (corrected ? spec.routing.corrected_scale : 1) &&
       !(m.family == "llama" && scale == 0)))
    l.Fail("unsupported decoder routing policy");
  const auto *field = l.Field("expert_weights_norm");
  const auto *normalized = field ? std::get_if<bool>(&field->scalar) : nullptr;
  const bool explicit_normalization =
      (sigmoid && !corrected4 && !preweighted && spec.shared_experts) ||
      (spec.routing.shared_decoder && !gated && !corrected &&
       !spec.routing.use_full_softmax_probabilities);
  if ((explicit_normalization &&
       !spec.routing.implicit_selected_normalization && !field) ||
      (field && (field->source_type != 7 || !normalized ||
                 *normalized == (selected || preweighted ||
                                 spec.routing.use_full_softmax_probabilities))))
    l.Fail("unsupported selected expert normalization policy");
  if (spec.routing.shared_decoder && corrected && !sigmoid &&
      l.Int("interleave_moe_layer_step", 1, false) != 1)
    l.Fail("unsupported interleaved dense and routed expert schedule");
  if (preweighted && (e.experts_per_token != 1 || e.shared_expert_count != 1 ||
                      e.leading_dense_layers ||
                      l.Int("interleave_moe_layer_step", 1, false) != 1))
    l.Fail("unsupported Llama 4 Scout expert schedule");
  if (spec.routing.expert_groups) {
    const auto groups = l.Int("expert_group_count");
    const auto selected_groups = l.Int("expert_group_used_count");
    if (groups != spec.routing.expert_groups ||
        selected_groups != spec.routing.selected_groups ||
        e.expert_count % groups || e.expert_count / groups < 2 ||
        selected_groups * (e.expert_count / groups) < e.experts_per_token)
      l.Fail("unsupported grouped expert selection geometry");
  } else {
    for (const char *key : {"expert_group_count", "expert_group_used_count"})
      if (l.Int(key, 0, false) > (spec.routing.allow_trivial_groups ? 1 : 0))
        l.Fail(std::string("unsupported expert grouping: ") + key);
  }
  if (!gated && !spec.expert_bias && !spec.expert_correction_role)
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("exp_probs_b") != std::string::npos)
        l.Fail("unsupported expert correction tensor: " + t.name);
  if (!spec.shared_experts)
    for (const auto &t : l.catalog.tensors)
      if (t.name.find("_shexp") != std::string::npos)
        l.Fail("unsupported shared expert tensor: " + t.name);
  m.routed_experts = e;
}

void BindDecoderExperts(const Loader &l, const ModelDescriptor &m,
                        const ArchitectureSpec &spec, LayerDescriptor &d) {
  const auto &e = *m.routed_experts;
  if (d.index < e.leading_dense_layers) {
    BindFeedForward(l, m, d);
    return;
  }
  if (spec.shared_experts && !spec.expert_correction_role)
    d.feed_forward_width = e.feed_forward_width;
  BindRoutedExpertWeights(l, m, e, d);
  if (spec.expert_correction_role)
    l.Bind(m, d.tensors, spec.expert_correction_role, {e.expert_count}, d.index,
           spec.attention.geometry == AttentionGeometry::kAbsorbedLowRank);
  const auto E = m.embedding_width, F = e.feed_forward_width,
             X = e.expert_count;
  if (spec.shared_experts) {
    const auto S = e.shared_feed_forward_width;
    l.Bind(m, d.tensors, "shared_gate", {E, S}, d.index);
    l.Bind(m, d.tensors, "shared_up", {E, S}, d.index);
    l.Bind(m, d.tensors, "shared_down", {S, E}, d.index);
    if (spec.routing.dispatch == RoutingDispatch::kGatedShared)
      l.Bind(m, d.tensors, "shared_router", {E}, d.index);
  }
  if (spec.expert_bias) {
    l.Bind(m, d.tensors, "expert_router_bias", {X}, d.index);
    l.Bind(m, d.tensors, "expert_gate_bias", {F, X}, d.index);
    l.Bind(m, d.tensors, "expert_up_bias", {F, X}, d.index);
    l.Bind(m, d.tensors, "expert_down_bias", {E, X}, d.index);
  }
}

} // namespace hrx::model::internal
