// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"
#include "tools/model/model_descriptor_internal.h"

namespace hrx::model::internal {

const char *DecoderTensorSuffix(std::string_view role, bool layer,
                                AttentionSpec attention,
                                const ArchitectureSpec *spec) {
  if (spec && spec->mixer.repeated_loop)
    return LoopTensorSuffix(role, layer);
  if (spec && spec->attention.geometry == AttentionGeometry::kMixedWidth)
    if (const auto *suffix = PaddedTensorSuffix(role, layer))
      return suffix;
  if (spec && spec->mixer.gated_delta)
    if (const auto *suffix = GatedDeltaTensorSuffix(role, layer))
      return suffix;
  if (layer && spec && spec->mixer.vector_decay) {
    if (role == "kda_conv_q")
      return "ssm_conv1d_q.weight";
    if (role == "kda_conv_k")
      return "ssm_conv1d_k.weight";
    if (role == "kda_conv_v")
      return "ssm_conv1d_v.weight";
    if (role == "kda_decay")
      return "ssm_f_a.weight";
    if (role == "kda_decay_legacy")
      return "ssm_f.weight";
    if (role == "kda_gate")
      return "ssm_g_a.weight";
    if (role == "kda_gate_legacy")
      return "ssm_g.weight";
    if (role == "kda_beta")
      return "ssm_beta.weight";
    if (role == "kda_scale")
      return "ssm_a";
    if (role == "kda_bias")
      return "ssm_dt.bias";
    if (role == "kda_norm")
      return "ssm_norm.weight";
  }
  if (spec && spec->mixer.mamba2)
    if (const auto *suffix = Mamba2TensorSuffix(role, layer))
      return suffix;
  if (!layer) {
    if (spec && spec->layout.learned_positions && role == "position_embedding")
      return "position_embd.weight";
    if (spec && spec->layout.vocabulary_bias && role == "vocabulary_bias")
      return "output.bias";
    if (spec && spec->layout.norm.affine_layer_norm &&
        role == "output_norm_bias")
      return "output_norm.bias";
    if (spec && role == "output_norm" && spec->layout.norm.output_suffix)
      return spec->layout.norm.output_suffix;
    if (spec &&
        (spec->rotary == DecoderRotary::kAdjacent ||
         spec->mixer.required_frequencies ||
         spec->mixer.optional_neox_frequencies) &&
        role == "rope_frequencies")
      return "rope_freqs.weight";
    if (spec &&
        (spec->rotary == DecoderRotary::kLongRope ||
         attention.geometry == AttentionGeometry::kLowRank) &&
        role == "rope_factors_short")
      return "rope_factors_short.weight";
    if (spec &&
        (spec->rotary == DecoderRotary::kLongRope ||
         attention.geometry == AttentionGeometry::kLowRank) &&
        role == "rope_factors_long")
      return "rope_factors_long.weight";
    return nullptr;
  }
  if (spec && spec->mixer.shortconv_taps) {
    if (role == "convolution")
      return "shortconv.conv.weight";
    if (role == "convolution_input")
      return "shortconv.in_proj.weight";
    if (role == "convolution_output")
      return "shortconv.out_proj.weight";
  }
  if (attention.geometry == AttentionGeometry::kAbsorbedLowRank) {
    if (role == "key_b")
      return "attn_k_b.weight";
    if (role == "value_b")
      return "attn_v_b.weight";
  }
  if (attention.geometry == AttentionGeometry::kLowRank ||
      attention.geometry == AttentionGeometry::kAbsorbedLowRank) {
    if (role == "query_a")
      return "attn_q_a.weight";
    if (role == "query_a_norm")
      return "attn_q_a_norm.weight";
    if (role == "query_b")
      return "attn_q_b.weight";
    if (role == "kv_a")
      return "attn_kv_a_mqa.weight";
    if (role == "kv_a_norm")
      return "attn_kv_a_norm.weight";
    if (role == "kv_b")
      return "attn_kv_b.weight";
  }
  if (role == (spec ? spec->layout.norm.post_role : "post_norm"))
    return spec ? spec->layout.norm.post_suffix : "ffn_norm.weight";
  if (spec && spec->layout.norm.affine_layer_norm) {
    if (role == "input_norm_bias")
      return "attn_norm.bias";
    if (role == "post_norm_bias")
      return "ffn_norm.bias";
  }
  if (spec && spec->layout.ffn_bias) {
    if (role == "ffn_up_bias")
      return "ffn_up.bias";
    if (role == "ffn_down_bias")
      return "ffn_down.bias";
  }
  if (spec && spec->layout.attention_sink && role == "attention_sink")
    return "attn_sinks.weight";
  if (spec && spec->layout.fused_qkv_bias && role == "fused_qkv_bias")
    return "attn_qkv.bias";
  if (spec && spec->layout.output_bias && role == "attention_output_bias")
    return "attn_output.bias";
  if (spec && spec->ffn == FeedForward::kRouted) {
    if (spec->routing.dispatch == RoutingDispatch::kGatedShared &&
        role == "shared_router")
      return "ffn_gate_inp_shexp.weight";
    if (spec->expert_correction_role && role == spec->expert_correction_role)
      return "exp_probs_b.bias";
    if (const auto *suffix = RoutedExpertWeightSuffix(role))
      return suffix;
    if (role == "shared_gate")
      return "ffn_gate_shexp.weight";
    if (role == "shared_up")
      return "ffn_up_shexp.weight";
    if (role == "shared_down")
      return "ffn_down_shexp.weight";
    if (role == "expert_router_bias")
      return "ffn_gate_inp.bias";
    if (role == "expert_gate_bias")
      return "ffn_gate_exps.bias";
    if (role == "expert_up_bias")
      return "ffn_up_exps.bias";
    if (role == "expert_down_bias")
      return "ffn_down_exps.bias";
  }
  if (spec && spec->layout.norm.HasPostBranchNorms() &&
      role == "attention_post_norm")
    return "post_attention_norm.weight";
  if (spec && spec->layout.norm.HasPostBranchNorms() && role == "ffn_post_norm")
    return "post_ffw_norm.weight";
  if (spec && spec->layout.qkv_role && role == spec->layout.qkv_role)
    return "attn_qkv.weight";
  if (spec && spec->layout.fused_ffn && role == "gate_up")
    return "ffn_up.weight";
  if (spec && spec->layout.gate != AttentionGate::kNone &&
      role == "attention_gate")
    return "attn_gate.weight";
  if (attention.qkv_bias && role == "query_bias")
    return "attn_q.bias";
  if (attention.qkv_bias && role == "key_bias")
    return "attn_k.bias";
  if (attention.qkv_bias && role == "value_bias")
    return "attn_v.bias";
  return attention.head_norm || attention.projection_norm
             ? HeadNormTensorSuffix(role)
             : nullptr;
}
const char *OrdinaryTensorSuffix(std::string_view role, bool layer) {
  return DecoderTensorSuffix(role, layer, kHeadNormalizedAttention);
}
void BindDecoderAttentionLayers(const Loader &l, ModelDescriptor &m,
                                AttentionSpec attention,
                                const ArchitectureSpec *spec) {
  const auto layout = spec ? spec->layout : DecoderLayout{};
  const auto taps = spec ? spec->mixer.shortconv_taps : 0;
  uint32_t attention_count = 0, convolution_count = 0, recurrent_count = 0;
  for (auto &d : m.layers) {
    if (!layout.norm.post_only) {
      l.Bind(m, d.tensors, "input_norm", {m.embedding_width}, d.index);
      if (layout.norm.affine_layer_norm) {
        l.Bind(m, d.tensors, "input_norm_bias", {m.embedding_width}, d.index);
        if (!layout.norm.centered_shared_input)
          l.Bind(m, d.tensors, "post_norm_bias", {m.embedding_width}, d.index);
      }
      if (attention.geometry != AttentionGeometry::kLowRank &&
          !layout.norm.centered_shared_input)
        l.Bind(m, d.tensors, layout.norm.post_role, {m.embedding_width},
               d.index);
    }
    if (layout.norm.HasPostBranchNorms()) {
      l.Bind(m, d.tensors, "attention_post_norm", {m.embedding_width}, d.index);
      l.Bind(m, d.tensors, "ffn_post_norm", {m.embedding_width}, d.index);
    }
    if (taps && !d.kv_heads) {
      d.kind = LayerKind::kShortConvolution;
      d.convolution_ordinal = convolution_count++;
      l.Bind(m, d.tensors, "convolution",
             {m.short_convolution->kernel, m.embedding_width}, d.index);
      l.Bind(m, d.tensors, "convolution_input",
             {m.embedding_width, Product(m.embedding_width, 3)}, d.index);
      l.Bind(m, d.tensors, "convolution_output",
             {m.embedding_width, m.embedding_width}, d.index);
      continue;
    }
    if (spec && spec->mixer.gated_delta &&
        d.kind == LayerKind::kGatedDeltaNet) {
      d.recurrent_ordinal = recurrent_count++;
      BindGatedDeltaLayer(l, m, d, spec->mixer.grouped_gdn_inputs);
      continue;
    }
    if (spec && spec->mixer.vector_decay && !d.kv_heads) {
      d.kind = LayerKind::kVectorDecay;
      d.recurrent_ordinal = recurrent_count++;
      const auto &kda = *m.vector_decay;
      const auto E = m.embedding_width;
      const auto width = Product(kda.width, d.query_heads);
      for (auto role : {"query", "key", "value"})
        l.Bind(m, d.tensors, role, {E, width}, d.index);
      for (const auto *role : {"kda_decay", "kda_gate"}) {
        const auto legacy = std::string(role) + "_legacy";
        std::string canonical_name, legacy_name;
        ExpectedTensorName(m, role, d.index, &canonical_name);
        ExpectedTensorName(m, legacy, d.index, &legacy_name);
        const bool canonical = FindTensor(l.catalog, canonical_name);
        const bool old = FindTensor(l.catalog, legacy_name);
        if (canonical == old)
          l.Fail("expected exactly one vector-decay projection: " +
                 canonical_name + " or " + legacy_name);
        l.Bind(m, d.tensors, canonical ? role : legacy, {E, width}, d.index);
      }
      l.Bind(m, d.tensors, "kda_beta", {E, d.query_heads}, d.index);
      l.Bind(m, d.tensors, "kda_scale", {1, d.query_heads}, d.index);
      l.Bind(m, d.tensors, "kda_bias", {width}, d.index);
      l.Bind(m, d.tensors, "kda_norm", {kda.width}, d.index);
      for (auto role : {"kda_conv_q", "kda_conv_k", "kda_conv_v"})
        l.Bind(m, d.tensors, role, {kda.taps, 1, width}, d.index);
      l.Bind(m, d.tensors, "attention_output", {width, E}, d.index);
      continue;
    }
    d.attention_ordinal = attention_count++;
    const bool padded = attention.geometry == AttentionGeometry::kMixedWidth;
    const bool shares_kv =
        padded && d.index >= m.layers.size() - m.shared_kv_layers;
    const auto head = d.key_head_width ? d.key_head_width : m.key_head_width;
    const auto q = Product(head, d.query_heads);
    if (layout.norm.centered_shared_input && q != m.embedding_width)
      l.Fail("centered parallel decoder requires model-width queries");
    if (attention.geometry == AttentionGeometry::kAbsorbedLowRank) {
      const auto &mla = *m.low_rank_attention;
      const auto q_width = Product(mla.query_head_width, d.query_heads);
      if (mla.query_rank) {
        l.Bind(m, d.tensors, "query_a", {m.embedding_width, mla.query_rank},
               d.index);
        l.Bind(m, d.tensors, "query_a_norm", {mla.query_rank}, d.index);
        l.Bind(m, d.tensors, "query_b", {mla.query_rank, q_width}, d.index);
      } else {
        l.Bind(m, d.tensors, "query", {m.embedding_width, q_width}, d.index);
      }
      l.Bind(m, d.tensors, "kv_a", {m.embedding_width, m.key_head_width},
             d.index);
      l.Bind(m, d.tensors, "kv_a_norm", {mla.kv_rank}, d.index);
      l.Bind(m, d.tensors, "key_b",
             {mla.query_head_width - m.rope.width, mla.kv_rank, d.query_heads},
             d.index);
      l.Bind(m, d.tensors, "value_b",
             {mla.kv_rank, mla.projected_value_width, d.query_heads}, d.index);
      l.Bind(m, d.tensors, "attention_output",
             {Product(d.query_heads, mla.projected_value_width),
              m.embedding_width},
             d.index);
    } else if (attention.geometry == AttentionGeometry::kLowRank) {
      const auto qa = m.low_rank_attention->query_rank,
                 kv = m.low_rank_attention->kv_rank;
      l.Bind(m, d.tensors, "query_a", {m.embedding_width, qa}, d.index);
      l.Bind(m, d.tensors, "query_a_norm", {qa}, d.index);
      l.Bind(m, d.tensors, "query_b", {qa, q}, d.index);
      l.Bind(m, d.tensors, "kv_a", {m.embedding_width, kv + m.rope.width},
             d.index);
      l.Bind(m, d.tensors, "kv_a_norm", {kv}, d.index);
      l.Bind(m, d.tensors, "kv_b",
             {kv, Product(d.kv_heads, m.key_head_width - m.rope.width +
                                          m.value_head_width)},
             d.index);
      l.Bind(m, d.tensors, "attention_output",
             {Product(d.query_heads, m.value_head_width), m.embedding_width},
             d.index);
      l.Bind(m, d.tensors, layout.norm.post_role, {m.embedding_width}, d.index);
    } else if (layout.qkv_role) {
      if (spec && spec->routing.expert_groups && q != m.embedding_width)
        l.Fail("grouped fused QKV requires model-width query projection");
      const auto kv2 = Product(2, Product(m.key_head_width, d.kv_heads));
      if (q > uint64_t(INT64_MAX) - kv2)
        l.Fail("fused QKV extent overflow");
      l.Bind(m, d.tensors, layout.qkv_role, {m.embedding_width, q + kv2},
             d.index);
      if (layout.fused_qkv_bias)
        l.Bind(m, d.tensors, "fused_qkv_bias", {q + kv2}, d.index);
      l.Bind(m, d.tensors, "attention_output", {q, m.embedding_width}, d.index);
    } else {
      BindAttention(l, m, d,
                    Product(q, spec && spec->mixer.gated_delta ? 2 : 1),
                    /*alias_value=*/false, shares_kv, padded);
    }
    if (layout.gate != AttentionGate::kNone)
      l.Bind(m, d.tensors, "attention_gate",
             {m.embedding_width,
              layout.gate == AttentionGate::kPerHead ? d.query_heads : q},
             d.index);
    if (layout.attention_sink)
      l.Bind(m, d.tensors, "attention_sink", {d.query_heads}, d.index,
             attention.geometry == AttentionGeometry::kAsymmetric);
    if (layout.output_bias)
      l.Bind(m, d.tensors, "attention_output_bias", {m.embedding_width},
             d.index);
    if (attention.head_norm)
      BindHeadNorms(l, m, d, shares_kv);
    if (attention.projection_norm) {
      const auto kv = Product(head, d.kv_heads);
      if (((!spec || spec->rope_schedule.layers != LayerRope::kFixedPartial) &&
           q != m.embedding_width) ||
          (m.family == "olmoe" && kv != m.embedding_width))
        l.Fail("unsupported projected query/key norm geometry");
      l.Bind(m, d.tensors, "query_norm", {q}, d.index);
      l.Bind(m, d.tensors, "key_norm", {kv}, d.index);
    }
    if (attention.qkv_bias) {
      const auto kv = Product(m.key_head_width, d.kv_heads);
      l.Bind(m, d.tensors, "query_bias", {q}, d.index);
      l.Bind(m, d.tensors, "key_bias", {kv}, d.index);
      l.Bind(m, d.tensors, "value_bias", {kv}, d.index);
    }
  }
  if (taps && (!attention_count || !convolution_count))
    l.Fail("hybrid decoder requires attention and short-convolution layers");
}

} // namespace hrx::model::internal
