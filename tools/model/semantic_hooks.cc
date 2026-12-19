// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include <algorithm>
#include <unordered_set>
namespace hrx::model::internal {
namespace {
std::vector<bool> Recurrent(const Loader &l, size_t count) {
  const std::string key = "attention.recurrent_layers";
  const auto *f = l.Field(key);
  if (!f) {
    const auto interval = l.Int("full_attention_interval", 4);
    std::vector<bool> out;
    for (size_t i = 0; i < count; ++i)
      out.push_back((i + 1) % interval != 0);
    return out;
  }
  auto value = [&](const MetadataScalar &v) {
    if (auto b = std::get_if<bool>(&v))
      return *b;
    auto n = l.Integer(v, key, false);
    if (n > 1)
      l.Fail("expected boolean recurrent map: " + l.prefix + key);
    return n != 0;
  };
  if (f->source_type != 9)
    return std::vector<bool>(count, value(f->scalar));
  if (f->elements_omitted || f->elements.size() != count ||
      f->element_count != count)
    l.Fail("wrong recurrent array length: " + l.prefix + key);
  std::vector<bool> out;
  for (const auto &v : f->elements)
    out.push_back(value(v));
  return out;
}
} // namespace
const char *PaddedTensorSuffix(std::string_view role, bool layer) {
  if (!layer) {
    if (role == "rope_frequencies")
      return "rope_freqs.weight";
    if (role == "layer_input_projection")
      return "per_layer_model_proj.weight";
    if (role == "layer_input_embedding")
      return "per_layer_token_embd.weight";
    if (role == "layer_input_norm")
      return "per_layer_proj_norm.weight";
    return nullptr;
  }
  if (role == "layer_input_gate")
    return "inp_gate.weight";
  if (role == "layer_input_output")
    return "proj.weight";
  if (role == "layer_input_post_norm")
    return "post_norm.weight";
  if (role == "layer_output_scale")
    return "layer_output_scale.weight";
  if (role == "expert_router_scale")
    return "ffn_gate_inp.scale";
  if (role == "expert_gate_up")
    return "ffn_gate_up_exps.weight";
  if (role == "expert_down")
    return "ffn_down_exps.weight";
  if (role == "expert_down_scale")
    return "ffn_down_exps.scale";
  if (role == "expert_input_norm")
    return "pre_ffw_norm_2.weight";
  if (role == "dense_branch_norm")
    return "post_ffw_norm_1.weight";
  if (role == "expert_branch_norm")
    return "post_ffw_norm_2.weight";
  return nullptr;
}
const char *GatedDeltaTensorSuffix(std::string_view role, bool is_layer) {
  if (!is_layer)
    return nullptr;

  if (role == "grouped_qkvz")
    return "ssm_in.weight";
  if (role == "grouped_beta_alpha")
    return "ssm_ba.weight";
  if (role == "recurrent_qkv_gate")
    return "attn_qkv_gate.weight";
  if (role == "recurrent_beta_alpha")
    return "ssm_beta_alpha.weight";
  if (role == "recurrent_qkv")
    return "attn_qkv.weight";
  if (role == "recurrent_gate")
    return "attn_gate.weight";
  if (role == "convolution")
    return "ssm_conv1d.weight";
  if (role == "dt_bias")
    return "ssm_dt.bias";
  if (role == "decay")
    return "ssm_a";
  if (role == "beta")
    return "ssm_beta.weight";
  if (role == "alpha")
    return "ssm_alpha.weight";
  if (role == "recurrent_norm")
    return "ssm_norm.weight";
  if (role == "recurrent_output")
    return "ssm_out.weight";
  return nullptr;
}
const char *Mamba2TensorSuffix(std::string_view role, bool is_layer) {
  if (!is_layer)
    return nullptr;
  if (role == "mamba_input")
    return "ssm_in.weight";
  if (role == "mamba_convolution")
    return "ssm_conv1d.weight";
  if (role == "mamba_convolution_bias")
    return "ssm_conv1d.bias";
  if (role == "mamba_dt_bias")
    return "ssm_dt.bias";
  if (role == "mamba_decay")
    return "ssm_a";
  if (role == "mamba_skip")
    return "ssm_d";
  if (role == "mamba_norm")
    return "ssm_norm.weight";
  if (role == "mamba_output")
    return "ssm_out.weight";
  return nullptr;
}

void ReadNemotronH(const Loader &l, ModelDescriptor &m,
                   const ArchitectureSpec &spec) {
  // The ordinary serving graph consumes the trunk. Upstream llama.cpp also
  // loads the trunk independently when an optional NextN tail is present.
  ReadDecoderGeometry(l, m, true, true, "feed_forward_length", false,
                      DecoderCausality::kCausal, false, true);
  m.rope.base = l.Real("rope.freq_base", 10000);
  m.rope.scaling_kind = l.String("rope.scaling.type", "linear");
  const auto rope_factor = l.Real("rope.scaling.factor", 1, false);
  if ((m.rope.scaling_kind != "linear" && m.rope.scaling_kind != "none") ||
      rope_factor <= 0)
    l.Fail("unsupported Nemotron RoPE scaling");
  m.rope.scaling_factor = rope_factor;
  m.rope.original_context =
      l.Int("rope.scaling.original_context_length", m.training_context);
  if (const auto *finetuned = l.Field("rope.scaling.finetuned"); finetuned) {
    const auto *value = std::get_if<bool>(&finetuned->scalar);
    if (finetuned->source_type != 7 || !value)
      l.Fail("invalid Nemotron RoPE finetuned flag");
  }
  for (auto &layer : m.layers)
    layer.rope_base = m.rope.base;
  ReadDecoderExpertsForArchitecture(l, m, spec);

  SsmDescriptor s;
  s.convolution_kernel = l.Int("ssm.conv_kernel");
  s.inner_width = l.Int("ssm.inner_size");
  s.state_width = l.Int("ssm.state_size");
  s.key_heads = l.Int("ssm.group_count");
  s.value_heads = l.Int("ssm.time_step_rank");
  if (s.convolution_kernel < 2 || s.inner_width % s.value_heads ||
      s.value_heads % s.key_heads || s.state_width % 32)
    l.Fail("unsupported/inconsistent Mamba2 geometry");
  const auto conv_width =
      s.inner_width + 2 * Product(s.key_heads, s.state_width);
  s.convolution_history_elements =
      Product(s.convolution_kernel - 1, conv_width);
  s.recurrent_state_elements = Product(s.state_width, s.inner_width);
  m.ssm = s;

  const auto E = m.embedding_width, H = m.key_head_width;
  const auto &experts = *m.routed_experts;
  BindGlobals(l, m);
  uint32_t attention_ordinal = 0, recurrent_ordinal = 0;
  for (auto &d : m.layers) {
    const auto prefix = "blk." + std::to_string(d.index) + ".";
    const auto bind = [&](const char *role, const char *suffix,
                          std::initializer_list<uint64_t> shape,
                          std::initializer_list<uint32_t> tags) {
      l.BindNamed(d.tensors, role, prefix + suffix, shape, tags);
    };
    bind("input_norm", "attn_norm.weight", {E}, {0});
    if (d.kv_heads) {
      if (d.feed_forward_width)
        l.Fail("Nemotron attention layer cannot also own an FFN");
      d.kind = LayerKind::kAttention;
      d.attention_ordinal = attention_ordinal++;
      const auto Q = Product(d.query_heads, H);
      const auto KV = Product(d.kv_heads, H);
      bind("query", "attn_q.weight", {E, Q}, {2, 6, 7, 8, 12, 13, 14});
      bind("key", "attn_k.weight", {E, KV}, {2, 6, 7, 8, 12, 13, 14});
      bind("value", "attn_v.weight", {E, KV}, {2, 6, 7, 8, 12, 13, 14});
      bind("attention_output", "attn_output.weight", {Q, E},
           {2, 6, 7, 8, 12, 13, 14});
      continue;
    }
    if (d.feed_forward_width) {
      if (d.feed_forward_width != experts.feed_forward_width)
        l.Fail("inconsistent Nemotron per-layer expert width");
      d.kind = LayerKind::kFeedForward;
      bind("expert_router", "ffn_gate_inp.weight", {E, experts.expert_count},
           {0});
      bind("expert_correction_bias", "exp_probs_b.bias", {experts.expert_count},
           {0});
      const auto &formats = spec.routing.ExpertFormats();
      l.BindNamed(d.tensors, "expert_up", prefix + "ffn_up_exps.weight",
                  {E, experts.feed_forward_width, experts.expert_count},
                  formats.expert_gate_up);
      l.BindNamed(d.tensors, "expert_down", prefix + "ffn_down_exps.weight",
                  {experts.feed_forward_width, E, experts.expert_count},
                  formats.expert_down);
      bind("shared_up", "ffn_up_shexp.weight",
           {E, experts.shared_feed_forward_width}, {6, 7, 8});
      bind("shared_down", "ffn_down_shexp.weight",
           {experts.shared_feed_forward_width, E}, {6, 7, 8});
      continue;
    }
    d.kind = LayerKind::kMamba2;
    d.recurrent_ordinal = recurrent_ordinal++;
    const auto input_width = s.inner_width + conv_width + s.value_heads;
    bind("mamba_input", "ssm_in.weight", {E, input_width}, {6, 8});
    bind("mamba_convolution", "ssm_conv1d.weight",
         {s.convolution_kernel, conv_width}, {0});
    bind("mamba_convolution_bias", "ssm_conv1d.bias", {conv_width}, {0});
    bind("mamba_dt_bias", "ssm_dt.bias", {s.value_heads}, {0});
    bind("mamba_decay", "ssm_a", {1, s.value_heads}, {0});
    bind("mamba_skip", "ssm_d", {1, s.value_heads}, {0});
    bind("mamba_norm", "ssm_norm.weight",
         {s.inner_width / s.key_heads, s.key_heads}, {0});
    bind("mamba_output", "ssm_out.weight", {s.inner_width, E}, {8, 12, 14});
  }
  if (!attention_ordinal || !recurrent_ordinal)
    l.Fail("Nemotron requires attention and Mamba2 layers");
}
void ReadPaddedDecoderFacts(const Loader &l, ModelDescriptor &m) {
  m.shared_kv_layers = l.Int("attention.shared_kv_layers", 0, false);
  m.layer_input_width = l.Int("embedding_length_per_layer_input", 0, false);
  if (m.shared_kv_layers >= m.layers.size() ||
      (m.shared_kv_layers && !m.layer_input_width))
    l.Fail("invalid Gemma4 shared-KV/layer-input facts");
  const auto *pattern = l.Field("attention.sliding_window_pattern");
  if (!pattern || pattern->source_type != 9 || pattern->element_type != 7 ||
      pattern->elements_omitted || pattern->element_count != m.layers.size() ||
      pattern->elements.size() != m.layers.size())
    l.Fail("Gemma4 requires one boolean attention-kind fact per layer");
  const uint64_t local_key = l.Int("attention.key_length_swa"),
                 local_value = l.Int("attention.value_length_swa"),
                 local_rope = l.Int("rope.dimension_count_swa"),
                 window = l.Int("attention.sliding_window");
  const double local_base = l.Real("rope.freq_base_swa");
  if (local_key != local_value || local_rope != local_key ||
      m.rope.width != m.key_head_width ||
      m.key_head_width != m.value_head_width)
    l.Fail("Gemma4 requires full-width equal K/V head geometry per kind");
  m.final_logit_softcap = l.Real("final_logit_softcapping");
  const auto count = l.Int("expert_count", 0, false);
  if (count) {
    RoutedExpertsDescriptor e;
    e.expert_count = count;
    e.experts_per_token = l.Int("expert_used_count");
    e.feed_forward_width = l.Int("expert_feed_forward_length");
    if (!e.experts_per_token || !e.feed_forward_width ||
        e.experts_per_token > e.expert_count)
      l.Fail("invalid Gemma4 selected expert count");
    m.routed_experts = e;
  } else if (!m.layer_input_width && (l.Field("expert_used_count") ||
                                      l.Field("expert_feed_forward_length") ||
                                      l.Field("expert_count"))) {
    // Existing layer-input catalogs may explicitly declare zero experts.
    // Plain profiles must not silently reinterpret malformed routed metadata.
    l.Fail("incomplete Gemma4 routed metadata");
  }
  for (auto &d : m.layers) {
    const auto *local = std::get_if<bool>(&pattern->elements[d.index]);
    if (!local)
      l.Fail("padded layer kind must be boolean");
    d.key_head_width = *local ? local_key : m.key_head_width;
    d.value_head_width = *local ? local_value : m.value_head_width;
    d.attention_window = *local ? window : 0;
    d.rope_width = *local ? local_rope : m.rope.width;
    d.rope_base = *local ? local_base : m.rope.base;
  }
}
void BindPaddedDecoderGlobals(const Loader &l, ModelDescriptor &m) {
  l.Bind(m, m.globals, "rope_frequencies", {m.rope.width / 2});
  if (m.layer_input_width) {
    const auto width = Product(m.layer_input_width, m.layers.size());
    l.Bind(m, m.globals, "layer_input_projection", {m.embedding_width, width});
    l.Bind(m, m.globals, "layer_input_embedding", {width, m.vocabulary_size});
    l.Bind(m, m.globals, "layer_input_norm", {m.layer_input_width});
  }
}
void BindPaddedDecoderLayer(const Loader &l, const ModelDescriptor &m,
                            LayerDescriptor &d) {
  const auto E = m.embedding_width;
  l.Bind(m, d.tensors, "layer_output_scale", {1}, d.index);
  if (m.layer_input_width) {
    l.Bind(m, d.tensors, "layer_input_gate", {E, m.layer_input_width}, d.index);
    l.Bind(m, d.tensors, "layer_input_output", {m.layer_input_width, E},
           d.index);
    l.Bind(m, d.tensors, "layer_input_post_norm", {E}, d.index);
  }
  if (m.routed_experts) {
    const auto &e = *m.routed_experts;
    for (const char *role : {"expert_input_norm", "dense_branch_norm",
                             "expert_branch_norm", "expert_router_scale"})
      l.Bind(m, d.tensors, role, {E}, d.index);
    l.Bind(m, d.tensors, "expert_router", {E, e.expert_count}, d.index);
    l.Bind(m, d.tensors, "expert_down_scale", {e.expert_count}, d.index);
    l.BindExpert(m, d.tensors, "expert_gate_up", E,
                 Product(2, e.feed_forward_width), e.expert_count, d.index);
    l.BindExpert(m, d.tensors, "expert_down", e.feed_forward_width, E,
                 e.expert_count, d.index);
  }
}
void ReadGatedDeltaFacts(const Loader &l, ModelDescriptor &m, bool multi_axis) {
  if (multi_axis) {
    auto sections = l.Field("rope.dimension_sections");
    if (!sections)
      l.Fail("missing required metadata: " + l.prefix +
             "rope.dimension_sections");
    std::vector<MetadataScalar> values;
    if (sections->source_type == 9) {
      if (sections->elements_omitted || sections->element_count != 4 ||
          sections->elements.size() != 4)
        l.Fail("RoPE sections must have length4");
      values = sections->elements;
    } else
      values.assign(4, sections->scalar);
    uint64_t sum = 0;
    for (size_t i = 0; i < 4; ++i) {
      m.rope.sections[i] =
          l.Integer(values[i], "rope.dimension_sections", false);
      sum += m.rope.sections[i];
    }
    if (!sum || Product(sum, 2) != m.rope.width)
      l.Fail("RoPE sections must sum to half RoPE width");
  }
  SsmDescriptor s;
  s.convolution_kernel = l.Int("ssm.conv_kernel");
  s.inner_width = l.Int("ssm.inner_size");
  s.state_width = l.Int("ssm.state_size");
  s.key_heads = l.Int("ssm.group_count");
  s.value_heads = l.Int("ssm.time_step_rank");
  if (s.inner_width % s.value_heads ||
      s.inner_width / s.value_heads != s.state_width ||
      s.value_heads % s.key_heads)
    l.Fail("unsupported/inconsistent SSM head geometry");
  auto conv_width = Product(s.state_width, 2 * s.key_heads + s.value_heads);
  s.convolution_history_elements =
      Product(s.convolution_kernel - 1, conv_width);
  s.recurrent_state_elements = Product(s.state_width, s.inner_width);
  m.ssm = s;
  const auto recurrent = Recurrent(l, m.stored_layer_count);
  for (auto &d : m.layers)
    if (recurrent[d.index])
      d.kind = LayerKind::kGatedDeltaNet;
}
void BindGatedDeltaLayer(const Loader &l, const ModelDescriptor &m,
                         LayerDescriptor &d, bool grouped) {
  const auto &s = *m.ssm;
  const auto e = m.embedding_width;
  const auto v = Product(s.state_width, s.value_heads);
  const auto k = Product(s.state_width, s.key_heads);
  const auto prefix = "blk." + std::to_string(d.index) + ".";
  const bool packed =
      grouped && FindTensor(l.catalog, prefix + "ssm_in.weight");
  if (packed) {
    if (FindTensor(l.catalog, prefix + "attn_qkv.weight") ||
        FindTensor(l.catalog, prefix + "attn_gate.weight"))
      l.Fail("ambiguous grouped and split GDN projections: " + prefix);
    l.Bind(m, d.tensors, "grouped_qkvz", {e, 2 * k + 2 * v}, d.index);
  } else if (!grouped &&
             FindTensor(l.catalog, prefix + "attn_qkv_gate.weight")) {
    if (FindTensor(l.catalog, prefix + "attn_qkv.weight") ||
        FindTensor(l.catalog, prefix + "attn_gate.weight"))
      l.Fail("ambiguous fused and split GDN QKV/gate projections: " + prefix);
    l.Bind(m, d.tensors, "recurrent_qkv_gate", {e, 2 * k + 2 * v}, d.index);
  } else {
    l.Bind(m, d.tensors, "recurrent_qkv", {e, 2 * k + v}, d.index);
    l.Bind(m, d.tensors, "recurrent_gate", {e, v}, d.index);
  }
  l.Bind(m, d.tensors, "convolution", {s.convolution_kernel, 2 * k + v},
         d.index);
  l.Bind(m, d.tensors, "dt_bias", {s.value_heads}, d.index);
  l.Bind(m, d.tensors, "decay", {s.value_heads}, d.index);
  if (grouped) {
    l.Bind(m, d.tensors, "grouped_beta_alpha", {e, 2 * s.value_heads}, d.index);
  } else if (FindTensor(l.catalog, prefix + "ssm_beta_alpha.weight")) {
    if (FindTensor(l.catalog, prefix + "ssm_beta.weight") ||
        FindTensor(l.catalog, prefix + "ssm_alpha.weight"))
      l.Fail("ambiguous fused and split GDN beta/alpha projections: " + prefix);
    l.Bind(m, d.tensors, "recurrent_beta_alpha", {e, 2 * s.value_heads},
           d.index);
  } else {
    l.Bind(m, d.tensors, "beta", {e, s.value_heads}, d.index);
    l.Bind(m, d.tensors, "alpha", {e, s.value_heads}, d.index);
  }
  l.Bind(m, d.tensors, "recurrent_norm", {s.state_width}, d.index);
  l.Bind(m, d.tensors, "recurrent_output", {v, e}, d.index);
}
} // namespace hrx::model::internal

namespace hrx::model::internal {
namespace {
struct RoleName {
  const char *role;
  const char *suffix;
};
constexpr RoleName kGlobals[] = {
    {"embedding_norm", "token_embd_norm.weight"},
    {"output_residual_query", "output_res_query.weight"},
};
constexpr RoleName kLegacyLoopGlobals[] = {
    {"loop_residual_queries", "loop_res_query.weight"},
    {"loop_kv_residual_queries", "loop_kv_res_query.weight"},
};
constexpr RoleName kLegacyControllers[] = {
    {"loop_q_down", "loop_attn_down.weight"},
    {"loop_q_gain", "loop_attn_gain.weight"},
    {"loop_q_forget", "loop_attn_forget.weight"},
    {"loop_k_down", "loop_k_down.weight"},
    {"loop_k_gain", "loop_k_gain.weight"},
    {"loop_k_forget", "loop_k_forget.weight"},
    {"loop_v_down", "loop_v_down.weight"},
    {"loop_v_gain", "loop_v_gain.weight"},
    {"loop_v_forget", "loop_v_forget.weight"},
    {"loop_ffn_down", "loop_mlp_down.weight"},
    {"loop_ffn_gain", "loop_mlp_gain.weight"},
    {"loop_ffn_forget", "loop_mlp_forget.weight"},
};
constexpr RoleName kLayers[] = {
    {"attention_gate", "attn_gate.weight"},
    {"query_clip", "attn_q_clip.weight"},
    {"relative_projection", "attn_rel.weight"},
    {"relative_table", "attn_rel_bias.weight"},
    {"relative_clip", "attn_rel_clip.weight"},
    {"sink_projection", "attn_sink_proj.weight"},
    {"key_convolution", "attn_k_conv.weight"},
    {"value_convolution", "attn_v_conv.weight"},
    {"attention_post_convolution", "attn_post_conv.weight"},
    {"ffn_post_convolution", "ffn_post_conv.weight"},
    {"key_dynamic_convolution", "attn_k_conv_proj.weight"},
    {"value_dynamic_convolution", "attn_v_conv_proj.weight"},
    {"query_input_norm", "attn_q_inp_norm.weight"},
    {"key_input_norm", "attn_k_inp_norm.weight"},
    {"value_input_norm", "attn_v_inp_norm.weight"},
    {"attention_residual_query", "attn_res_query.weight"},
    {"ffn_residual_query", "ffn_res_query.weight"},
    {"ffn_norm", "ffn_norm.weight"},
    {"expert_correction_bias", "exp_probs_b.bias"},
    {"expert_router", "ffn_gate_inp.weight"},
    {"expert_gate_up", "ffn_gate_up_exps.weight"},
    {"expert_gate_up_scale", "ffn_gate_up_exps.scale"},
    {"expert_down", "ffn_down_exps.weight"},
    {"expert_down_scale", "ffn_down_exps.scale"},
    {"loop_message_query", "loop_msg_query.weight"},
    {"loop_q_down", "loop_q_ctrl_down.weight"},
    {"loop_q_gain", "loop_q_ctrl_gain.weight"},
    {"loop_q_forget", "loop_q_ctrl_forget.weight"},
    {"loop_k_down", "loop_k_ctrl_down.weight"},
    {"loop_k_gain", "loop_k_ctrl_gain.weight"},
    {"loop_k_forget", "loop_k_ctrl_forget.weight"},
    {"loop_v_down", "loop_v_ctrl_down.weight"},
    {"loop_v_gain", "loop_v_ctrl_gain.weight"},
    {"loop_v_forget", "loop_v_ctrl_forget.weight"},
    {"loop_ffn_down", "loop_ffn_ctrl_down.weight"},
    {"loop_ffn_gain", "loop_ffn_ctrl_gain.weight"},
    {"loop_ffn_forget", "loop_ffn_ctrl_forget.weight"},
};
} // namespace
const char *LoopTensorSuffix(std::string_view role, bool layer, bool legacy) {
  if (legacy && layer) {
    for (const auto &entry : kLegacyControllers)
      if (role == entry.role)
        return entry.suffix;
  }
  if (legacy && !layer) {
    for (const auto &entry : kLegacyLoopGlobals)
      if (role == entry.role)
        return entry.suffix;
  }
  if (layer) {
    for (const auto &entry : kLayers)
      if (role == entry.role)
        return entry.suffix;
  } else {
    for (const auto &entry : kGlobals)
      if (role == entry.role)
        return entry.suffix;
  }
  return nullptr;
}

void ReadLegacyInklingLoop(const Loader &l, ModelDescriptor &m) {
  const auto logical = l.Int("block_count");
  const auto start = l.Int("loop.core_start");
  const auto end = l.Int("loop.core_end");
  const auto passes = l.Int("num_loops");
  if (logical > 512 || start >= end || end > logical || passes < 2 ||
      passes > 1 + (logical - end) / (end - start))
    l.Fail("invalid legacy Inkling visit count or loop bounds");
  const auto span = end - start;
  const auto extra = (passes - 1) * span;
  const auto physical = logical - extra;
  auto normalized = l.catalog;
  for (auto &field : normalized.metadata) {
    if (field.key.rfind(l.prefix, 0) != 0)
      continue;
    const auto key = field.key.substr(l.prefix.size());
    if (key == "block_count") {
      field.scalar = physical;
    } else if (key == "loop.core_start") {
      field.key = l.prefix + "loop.start";
    } else if (key == "loop.core_end") {
      field.key = l.prefix + "loop.end";
    } else if (key == "num_loops") {
      field.key = l.prefix + "loop.count";
    } else if (field.source_type == 9 &&
               (key == "attention.head_count" ||
                key == "attention.head_count_kv" ||
                key == "attention.sliding_window_pattern" ||
                key == "feed_forward_length" ||
                key == "expert_feed_forward_length")) {
      if (field.elements_omitted || field.elements.size() != logical ||
          field.element_count != logical)
        l.Fail("invalid legacy Inkling per-visit metadata: " + field.key);
      for (uint64_t visit = end; visit < end + extra; ++visit)
        if (field.elements[visit] !=
            field.elements[start + (visit - end) % span])
          l.Fail("varying legacy Inkling loop geometry: " + field.key);
      field.elements.erase(field.elements.begin() + end,
                           field.elements.begin() + end + extra);
      field.element_count = physical;
    }
  }
  const Loader source{normalized, l.prefix};
  ReadDecoderShape(source, m);
  ReadLoopFacts(source, m);
}

void ReadLoopFacts(const Loader &l, ModelDescriptor &m) {
  const auto layers = m.layers.size();
  m.vocabulary_size = l.Int("vocab_size_unpadded");
  if (!l.Field("attention.head_count_kv"))
    l.Fail("Inkling requires explicit KV head count");
  // Required source facts, unlike the ordinary decoder's defaulted heads.
  l.Int("attention.key_length");
  l.Int("attention.value_length");
  m.rope.width = l.Int("rope.dimension_count", {}, false);
  if (m.rope.width || m.key_head_width != m.value_head_width ||
      l.Int("attention.key_length_swa") != m.key_head_width ||
      l.Int("attention.value_length_swa") != m.value_head_width ||
      l.Int("nextn_predict_layers", 0, false))
    l.Fail("Inkling requires NoPE, equal local/full head widths and no MTP");
  m.rope.scaling_kind = "none";
  Inkling2Descriptor f;
  f.legacy_loop_layout = l.catalog.architecture == "inkling2";
  f.padded_vocabulary_size = l.Int("vocab_size");
  f.relative_width = l.Int("attention.relative_length");
  f.relative_extent = l.Int("attention.relative_extent");
  f.convolution_taps = l.Int("shortconv.l_cache");
  f.residual_block_layers = l.Int("attn_res.block_size");
  f.loop_start = l.Int("loop.start");
  f.loop_end = l.Int("loop.end");
  f.loop_passes = l.Int("loop.count");
  f.loop_gate_rank = l.Int("loop.gate_rank");
  f.log_scale_floor = l.Int("attention.log_scale_floor");
  f.qk_clip = l.Real("attention.qk_clip");
  f.relative_clip = l.Real("attention.relative_clip");
  f.log_scale_alpha = l.Real("attention.log_scale_alpha", {}, false);
  f.expert_weights_scale = l.Real("expert_weights_scale");
  f.situ_beta = l.Real("activation.situ_beta");
  f.situ_linear_beta = l.Real("activation.situ_linear_beta");
  f.final_logit_softcap = l.Real("final_logit_softcapping");
  if (const auto *field = l.Field("loop.varying")) {
    const auto *varying = std::get_if<bool>(&field->scalar);
    if (field->source_type != 7 || !varying ||
        (*varying && f.legacy_loop_layout))
      l.Fail("invalid Inkling loop.varying flag");
    f.loop_varying = *varying;
  }
  if (f.padded_vocabulary_size < m.vocabulary_size || f.convolution_taps < 2 ||
      f.convolution_taps > 64 || f.loop_start >= f.loop_end ||
      f.loop_end > layers || f.loop_start % f.residual_block_layers ||
      f.loop_end % f.residual_block_layers ||
      f.loop_passes < (f.loop_varying ? 1u : 2u) ||
      (f.loop_varying && f.loop_passes > 6) || f.log_scale_alpha < 0 ||
      (f.loop_passes - 1) > (512 - layers) / (f.loop_end - f.loop_start))
    l.Fail("invalid Inkling vocabulary, convolution, loop or scaling geometry");
  const auto *window_pattern = l.Field("attention.sliding_window_pattern");
  if (!window_pattern || window_pattern->source_type != 9 ||
      window_pattern->element_type != 7 || window_pattern->elements_omitted ||
      window_pattern->elements.size() != layers ||
      window_pattern->element_count != layers)
    l.Fail("Inkling requires one boolean attention-window entry per layer");
  const auto window = l.Int("attention.sliding_window");
  auto ff = l.Dimensions("expert_feed_forward_length", layers);
  RoutedExpertsDescriptor experts;
  experts.expert_count = l.Int("expert_count");
  experts.experts_per_token = l.Int("expert_used_count");
  experts.feed_forward_width = ff.front();
  if (experts.experts_per_token > experts.expert_count ||
      l.Int("expert_shared_count", 0, false) ||
      l.Int("expert_group_count", 0, false) ||
      l.Int("leading_dense_block_count", 0, false))
    l.Fail("unsupported Inkling routed expert geometry");
  m.inkling2 = f;
  m.routed_experts = experts;
  const auto E = m.embedding_width;
  BindGlobals(l, m, f.padded_vocabulary_size);
  l.Bind(m, m.globals, "embedding_norm", {E});
  l.Bind(m, m.globals, "output_residual_query", {E});
  if (f.legacy_loop_layout)
    for (const auto *role :
         {"loop_residual_queries", "loop_kv_residual_queries"})
      l.Bind(m, m.globals, role, {E, 2 * (f.loop_end - f.loop_start)});
  for (uint32_t i = 0; i < layers; ++i) {
    const auto *local = std::get_if<bool>(&window_pattern->elements[i]);
    auto &d = m.layers[i];
    if (!local || ff[i] != experts.feed_forward_width ||
        d.feed_forward_width != ff[i])
      l.Fail("invalid Inkling attention/expert layer geometry");
    d.attention_ordinal = i;
    d.attention_window = *local ? window : 0;
    d.rope_enabled = false;
    const auto Q = Product(d.query_heads, m.key_head_width);
    const auto KV = Product(d.kv_heads, m.key_head_width);
    const auto X = experts.expert_count, F = ff[i];
    auto bind = [&](const char *role, std::initializer_list<uint64_t> shape) {
      l.Bind(m, d.tensors, role, shape, i);
      if (d.tensors.back().tensor.rank != shape.size())
        l.Fail("Inkling tensor original rank mismatch: " +
               d.tensors.back().tensor.name);
    };
    BindAttention(l, m, d, Q);
    for (const auto &binding : d.tensors)
      if (binding.tensor.rank != 2)
        l.Fail("Inkling attention tensor requires original rank2");
    bind("attention_gate", {E, Q});
    bind("query_clip", {m.key_head_width, d.query_heads});
    bind("relative_projection", {E, Product(f.relative_width, d.query_heads)});
    bind("relative_table",
         {f.relative_width, *local ? window : f.relative_extent});
    bind("relative_clip", {f.relative_width, d.query_heads});
    bind("sink_projection", {E, d.query_heads});
    bind("key_convolution", {f.convolution_taps, KV});
    bind("value_convolution", {f.convolution_taps, KV});
    bind("attention_post_convolution", {f.convolution_taps, E});
    bind("ffn_post_convolution", {f.convolution_taps, E});
    if (*local) {
      bind("input_norm", {E});
    } else {
      for (const auto *role :
           {"query_input_norm", "key_input_norm", "value_input_norm"})
        bind(role, {E});
      bind("key_dynamic_convolution",
           {E, Product(f.convolution_taps, d.kv_heads)});
      bind("value_dynamic_convolution",
           {E, Product(f.convolution_taps, d.kv_heads)});
    }
    if (i) {
      if (*local)
        bind("attention_residual_query", {E});
      else
        bind("attention_residual_query", {E, 3});
    }
    bind("ffn_residual_query", {E});
    bind("ffn_norm", {E});
    bind("expert_router", {E, X});
    bind("expert_correction_bias", {X});
    bind("expert_gate_up", {E, Product(2, F), X});
    bind("expert_down", {F, E, X});
    for (const auto *role : {"expert_gate_up", "expert_down"}) {
      const auto &weight =
          *std::find_if(d.tensors.begin(), d.tensors.end(),
                        [&](const auto &b) { return b.role == role; });
      if (weight.tensor.storage_type == 40) {
        const auto scale_role = std::string(role) + "_scale";
        l.Bind(m, d.tensors, scale_role, {X}, i);
        const auto &scale = d.tensors.back().tensor;
        if (scale.rank != 1 || scale.storage_type != 0)
          l.Fail("Inkling expert scale requires rank1 F32: " + scale.name);
      }
    }
    if (i >= f.loop_start && i < f.loop_end) {
      if (!f.legacy_loop_layout)
        bind("loop_message_query", {E, 4});
      for (const char *controller : {"q", "k", "v", "ffn"}) {
        const auto prefix = std::string("loop_") + controller;
        bind((prefix + "_down").c_str(), {Product(2, E), f.loop_gate_rank});
        bind((prefix + "_gain").c_str(), {f.loop_gate_rank, E});
        bind((prefix + "_forget").c_str(), {f.loop_gate_rank, E});
      }
    }
  }
  std::unordered_set<std::string> bound;
  for (const auto &b : m.globals)
    bound.insert(b.tensor.name);
  for (const auto &layer : m.layers)
    for (const auto &b : layer.tensors)
      bound.insert(b.tensor.name);
  for (const auto &t : l.catalog.tensors)
    if (!bound.count(t.name))
      l.Fail("unbound Inkling tensor: " + t.name);
}
} // namespace hrx::model::internal

namespace hrx::model::internal {
void ReadDecisionFacts(const Loader &l, ModelDescriptor &m) {
  const auto *type = l.Field("decision.type");
  const auto *value = type ? std::get_if<std::string>(&type->scalar) : nullptr;
  if (l.catalog.architecture != "lfm3" || !type || type->source_type != 8 ||
      !value || *value != "lfm3-d1")
    l.Fail("unsupported LFM3 decision type");
  DecisionDescriptor decision;
  decision.type = *value;
  auto temperature = [&](const char *key) {
    const auto *field = l.Field(key);
    if (!field)
      l.Fail(std::string("missing D1 temperature: ") + key);
    const auto result = l.Real(key);
    if (!std::isfinite(result) || result <= 0)
      l.Fail(std::string("invalid D1 temperature: ") + key);
    return result;
  };
  decision.noul_temperature = temperature("decision.temperature.noul");
  decision.choice_temperature = temperature("decision.temperature.choice");
  decision.score_temperature = temperature("decision.temperature.score");
  m.family = "lfm3-d1";
  m.decision = std::move(decision);
}
} // namespace hrx::model::internal
