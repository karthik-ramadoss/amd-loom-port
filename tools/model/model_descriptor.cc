// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"
#include "tools/model/architectures/qwen4exp.h"
#include <algorithm>
#include <unordered_set>
namespace hrx::model::internal {
uint64_t Product(uint64_t a, uint64_t b) {
  if (b && a > uint64_t(INT64_MAX) / b)
    throw std::runtime_error("architecture dimension product overflow");
  return a * b;
}
void RejectHeadNorms(const Loader &l, std::string_view architecture) {
  for (const auto &tensor : l.catalog.tensors) {
    const auto &name = tensor.name;
    if (name.rfind("blk.", 0) != 0)
      continue;
    size_t end = 4;
    while (end < name.size() && name[end] >= '0' && name[end] <= '9')
      ++end;
    if (end > 4 && (name.substr(end) == ".attn_q_norm.weight" ||
                    name.substr(end) == ".attn_k_norm.weight"))
      l.Fail("unsupported " + std::string(architecture) +
             " Q/K normalization tensor: " + name);
  }
}
void ReadDecoderGeometry(const Loader &l, ModelDescriptor &m,
                         bool allow_zero_kv, bool allow_auxiliary_tail,
                         const char *ffn_key, bool allow_unequal_head_widths,
                         DecoderCausality causality, bool allow_attention_scale,
                         bool allow_zero_ffn) {
  const auto auxiliary = l.Int("nextn_predict_layers", 0, false);
  if (auxiliary && !allow_auxiliary_tail)
    l.Fail("unsupported MoE/MTP feature: " + l.prefix + "nextn_predict_layers");
  for (const char *key : {"attention.logit_softcap", "embedding_length_out"})
    l.Unsupported(key);
  const auto pooling = l.Int("pooling_type", 0, false);
  if (pooling)
    l.Fail("unsupported architecture feature: " + l.prefix + "pooling_type=" +
           std::to_string(pooling) + " requires a pooled output");
  if (!allow_attention_scale)
    l.Unsupported("attention.scale");
  if (const auto *f = l.Field("attention.causal")) {
    const auto *v = std::get_if<bool>(&f->scalar);
    if (f->source_type != 7 || !v ||
        *v != (causality == DecoderCausality::kCausal))
      l.Fail(causality == DecoderCausality::kCausal
                 ? "unsupported noncausal attention"
                 : "D1 requires declared noncausal attention");
  } else if (causality == DecoderCausality::kNoncausal)
    l.Fail("D1 requires declared noncausal attention");
  ReadDecoderShape(l, m, allow_zero_kv, auxiliary, ffn_key,
                   allow_unequal_head_widths, allow_zero_ffn);
  m.rope.width = l.Int("rope.dimension_count", m.key_head_width);
  if (m.rope.width > m.key_head_width || m.rope.width % 2)
    l.Fail("invalid RoPE width");
}
void ReadModelDimensions(const Loader &l, ModelDescriptor &m) {
  m.stored_layer_count = l.Int("block_count");
  if (m.stored_layer_count > 512)
    l.Fail("block_count exceeds structural layer limit512");
  m.embedding_width = l.Int("embedding_length");
  m.training_context = l.Int("context_length");
  const auto *spec = FindArchitectureSpec(m.family);
  m.rms_epsilon = l.Real(spec && (spec->layout.norm.centered_shared_input ||
                                  spec->layout.norm.affine_layer_norm)
                             ? "attention.layer_norm_epsilon"
                             : "attention.layer_norm_rms_epsilon");
  if (spec && spec->layout.norm.grouped_rms) {
    const auto groups = l.Int("attention.group_norm_groups", 0, false);
    m.rms_norm_groups = groups == 0 ? 1 : groups;
    if (m.embedding_width % m.rms_norm_groups != 0)
      l.Fail("attention.group_norm_groups must divide embedding_length");
  }
}
bool IsAuxiliaryLayerTensor(const ModelDescriptor &m, std::string_view name) {
  for (auto i = m.layers.size(); i < m.stored_layer_count; ++i)
    if (name.rfind("blk." + std::to_string(i) + ".", 0) == 0)
      return true;
  return false;
}
void ReadDecoderShape(const Loader &l, ModelDescriptor &m, bool allow_zero_kv,
                      uint64_t auxiliary, const char *ffn_key,
                      bool allow_unequal_head_widths, bool allow_zero_ffn) {
  ReadModelDimensions(l, m);
  const auto layers = m.stored_layer_count;
  if (auxiliary >= layers)
    l.Fail("nextn_predict_layers must leave at least one ordinary layer");
  auto ff = l.Dimensions(ffn_key, layers, {}, allow_zero_ffn);
  auto heads = l.Dimensions("attention.head_count", layers);
  auto kv =
      l.Dimensions("attention.head_count_kv", layers, heads, allow_zero_kv);
  if ((!l.Field("attention.key_length") ||
       !l.Field("attention.value_length")) &&
      m.embedding_width % heads.front())
    l.Fail("embedding width not divisible by default head count");
  m.key_head_width =
      l.Int("attention.key_length", m.embedding_width / heads.front());
  m.value_head_width =
      l.Int("attention.value_length", m.embedding_width / heads.front());
  if (!allow_unequal_head_widths && m.key_head_width != m.value_head_width)
    l.Fail("unsupported unequal key/value head widths");
  if (l.Field("vocab_size"))
    m.vocabulary_size = l.Int("vocab_size");
  else {
    const auto *tokens = FindMetadata(l.catalog, "tokenizer.ggml.tokens");
    if (!tokens || tokens->source_type != 9 || tokens->element_type != 8 ||
        !tokens->element_count || tokens->element_count > kDimensionLimit)
      l.Fail("missing/invalid tokenizer vocabulary array");
    m.vocabulary_size = tokens->element_count;
  }
  for (uint32_t i = 0; i < layers - auxiliary; ++i) {
    if (kv[i] && heads[i] % kv[i])
      l.Fail("query heads must be divisible by KV heads at layer" +
             std::to_string(i));
    LayerDescriptor d;
    d.index = i;
    d.feed_forward_width = ff[i];
    d.query_heads = heads[i];
    d.kv_heads = kv[i];
    m.layers.push_back(std::move(d));
  }
}
void ReadDecoderDimensions(const Loader &l, ModelDescriptor &m,
                           bool allow_zero_kv, bool allow_auxiliary_tail,
                           DecoderCausality causality,
                           bool allow_unequal_head_widths,
                           bool allow_attention_scale) {
  for (const char *key : {"expert_count", "expert_used_count"})
    if (l.Int(key, 0, false) != 0)
      l.Fail(std::string("unsupported MoE/MTP feature: ") + l.prefix + key);
  ReadDecoderGeometry(l, m, allow_zero_kv, allow_auxiliary_tail,
                      "feed_forward_length", allow_unequal_head_widths,
                      causality, allow_attention_scale);
}
void ReadGemma3nDescriptor(const Loader &l, ModelDescriptor &m) {
  ReadDecoderDimensions(l, m);
  ReadRope(l, m, l.Real("rope.freq_base"));
  const auto E = m.embedding_width, V = m.vocabulary_size;
  const auto L = m.layers.size();
  const auto H = m.key_head_width;
  const auto window = l.Int("attention.sliding_window");
  m.layer_input_width = l.Int("embedding_length_per_layer_input");
  const auto P = m.layer_input_width;
  m.shared_kv_layers = l.Int("attention.shared_kv_layers", 0, false);
  m.final_logit_softcap = l.Real("final_logit_softcapping", 30);
  const auto *pattern = l.Field("attention.sliding_window_pattern");
  if (H != 256 || m.rope.width != H || m.rope.scaling_factor != 1 ||
      m.rope.scaling_kind == "yarn" || window != 512 || P != 256 || L > 35 ||
      m.shared_kv_layers != (L > 20 ? L - 20 : 0) ||
      l.Int("altup.active_idx", 0, false) != 0 ||
      l.Int("altup.num_inputs") != 4 ||
      (pattern && (pattern->source_type != 9 || pattern->element_type != 7 ||
                   pattern->elements_omitted || pattern->elements.size() != L)))
    l.Fail("unsupported Gemma 3n text geometry");
  const auto local_base = l.Real("rope.freq_base_swa", 10000);
  const auto *left = FindTensor(l.catalog, "blk.0.laurel_l.weight");
  if (!left || left->normalized_extents[1] != 64)
    l.Fail("unsupported Gemma 3n Laurel rank");
  constexpr uint64_t rank = 64;
  Gemma3nDescriptor facts{4, 0, rank, {}};
  const auto producers = L - m.shared_kv_layers;
  facts.kv_producer.reserve(L);

  l.BindNamed(m.globals, "token_embedding", "token_embd.weight", {E, V}, {12});
  m.output_tied_to_embedding = !FindTensor(l.catalog, "output.weight");
  l.BindNamed(m.globals, "output",
              m.output_tied_to_embedding ? "token_embd.weight"
                                         : "output.weight",
              {E, V}, {12, 14});
  l.BindNamed(m.globals, "output_norm", "output_norm.weight", {E}, {0});
  l.BindNamed(m.globals, "altup_input", "altup_proj.weight", {E, E, 3}, {1});
  l.BindNamed(m.globals, "altup_output", "altup_unembd_proj.weight", {E, E, 3},
              {1});
  l.BindNamed(m.globals, "layer_input_embedding", "per_layer_token_embd.weight",
              {Product(P, L), V}, {7});
  l.BindNamed(m.globals, "layer_input_projection",
              "per_layer_model_proj.weight", {E, Product(P, L)}, {1});
  l.BindNamed(m.globals, "layer_input_norm", "per_layer_proj_norm.weight", {P},
              {0});

  for (auto &layer : m.layers) {
    const auto i = layer.index;
    const auto local = i % 5 != 4;
    if (pattern) {
      const auto *flag = std::get_if<bool>(&pattern->elements[i]);
      if (!flag || *flag != local)
        l.Fail("unsupported Gemma 3n attention schedule");
    }
    layer.attention_ordinal = i;
    layer.key_head_width = layer.value_head_width = layer.rope_width = H;
    layer.attention_window = local ? window : 0;
    layer.rope_base = local ? local_base : m.rope.base;
    const auto owner = i < producers ? i : (local ? 18 : 19);
    if (layer.kv_heads != m.layers[owner].kv_heads)
      l.Fail("incompatible Gemma 3n shared KV head count");
    facts.kv_producer.push_back(owner);
    const auto Q = Product(layer.query_heads, H);
    const auto K = Product(layer.kv_heads, H);
    const auto F = layer.feed_forward_width;
    const auto prefix = "blk." + std::to_string(i) + ".";
    const auto bind = [&](const char *role, const char *suffix,
                          std::initializer_list<uint64_t> shape,
                          std::initializer_list<uint32_t> tags) {
      l.BindNamed(layer.tensors, role, prefix + suffix, shape, tags);
    };
    bind("input_norm", "attn_norm.weight", {E}, {0});
    bind("query", "attn_q.weight", {E, Q}, {12});
    bind("query_norm", "attn_q_norm.weight", {H}, {0});
    if (owner == i || FindTensor(l.catalog, prefix + "attn_k.weight") ||
        FindTensor(l.catalog, prefix + "attn_v.weight") ||
        FindTensor(l.catalog, prefix + "attn_k_norm.weight")) {
      bind("key", "attn_k.weight", {E, K}, {12});
      bind("value", "attn_v.weight", {E, K}, {12, 14});
      bind("key_norm", "attn_k_norm.weight", {H}, {0});
    }
    bind("attention_output", "attn_output.weight", {Q, E}, {12});
    bind("attention_post_norm", "post_attention_norm.weight", {E}, {0});
    bind("ffn_norm", "ffn_norm.weight", {E}, {0});
    bind("ffn_gate", "ffn_gate.weight", {E, F}, {12});
    bind("ffn_up", "ffn_up.weight", {E, F}, {12});
    bind("ffn_down", "ffn_down.weight", {F, E}, {12, 14});
    bind("ffn_post_norm", "post_ffw_norm.weight", {E}, {0});
    bind("altup_router", "altup_router.weight", {E, 4}, {1});
    bind("altup_router_norm", "altup_router_norm.weight", {E}, {0});
    bind("altup_predict", "altup_predict_coef.weight", {4, 16}, {0});
    bind("altup_correct", "altup_correct_coef.weight", {4, 4}, {0});
    bind("altup_correct_scale", "altup_correct_scale.weight", {E}, {0});
    bind("laurel_left", "laurel_l.weight", {E, rank}, {1});
    bind("laurel_right", "laurel_r.weight", {rank, E}, {1});
    bind("laurel_norm", "laurel_post_norm.weight", {E}, {0});
    bind("layer_input_gate", "inp_gate.weight", {E, P}, {12});
    bind("layer_input_output", "proj.weight", {P, E}, {12});
    bind("layer_input_post_norm", "post_norm.weight", {E}, {0});
  }
  m.gemma3n = std::move(facts);
}
void ReadVisionLanguageTextFacts(const Loader &l, ModelDescriptor &m,
                                 bool interleaved) {
  const auto *field = l.Field("rope.dimension_sections");
  if (!field || field->source_type != 9)
    l.Fail("text-only M-RoPE requires four section entries");
  const auto sections = l.Dimensions("rope.dimension_sections", 4, {}, true);
  if (m.key_head_width != 128 || m.value_head_width != 128 ||
      m.rope.width != 128)
    l.Fail("unsupported text-only M-RoPE head geometry");
  VisionLanguageDescriptor facts;
  uint64_t total = 0;
  for (size_t i = 0; i < 4; ++i) {
    if (sections[i] > 64)
      l.Fail("invalid text-only M-RoPE section extent");
    facts.rope_sections[i] = sections[i];
    total += sections[i];
  }
  if (total != 64)
    l.Fail("invalid text-only M-RoPE section total");
  facts.interleaved_rope = interleaved;
  facts.deepstack_layers = l.Int("n_deepstack_layers", 0, false);
  if (facts.deepstack_layers > m.layers.size() ||
      (!interleaved && facts.deepstack_layers))
    l.Fail("unsupported text-only deepstack metadata");
  m.vision_language = facts;
}
void ReadRope(const Loader &l, ModelDescriptor &m, double base, bool xdrope) {
  if (xdrope) {
    const auto alpha = l.Real("rope.scaling.alpha", 0, false);
    if (alpha > 0) {
      if (m.key_head_width <= 2)
        l.Fail("XDRoPE requires a head width greater than two");
      const auto width = static_cast<float>(m.key_head_width);
      base = static_cast<float>(base) *
             std::pow(static_cast<float>(alpha), width / (width - 2));
    }
  } else {
    l.Unsupported("rope.scaling.alpha");
  }
  m.rope.base = base;
  m.rope.scaling_kind = l.String("rope.scaling.type", "linear");
  const bool yarn = m.rope.scaling_kind == "yarn";
  if (m.rope.scaling_kind != "linear" && m.rope.scaling_kind != "none" && !yarn)
    l.Fail("unsupported RoPE scaling: " + m.rope.scaling_kind);
  double factor = l.Field("rope.scaling.factor")
                      ? l.Real("rope.scaling.factor", {}, false)
                      : l.Real("rope.scale_linear", 0, false);
  if (factor < 0)
    l.Fail("negative RoPE scaling factor");
  m.rope.scaling_factor = factor == 0 ? 1 : factor;
  m.rope.original_context =
      l.Int("rope.scaling.original_context_length", m.training_context);
  if (yarn) {
    auto real = [&](const char *key, double fallback) {
      const float value = float(l.Real(key, fallback, false));
      if (!std::isfinite(value))
        l.Fail(std::string("nonfinite F32 YaRN field: ") + key);
      return value;
    };
    const float f = float(m.rope.scaling_factor), b = float(base);
    if ((factor == 0 &&
         (l.Field("rope.scaling.factor") || l.Field("rope.scale_linear"))) ||
        !std::isfinite(f) || f <= 0 || !std::isfinite(b) || b <= 1 ||
        !m.rope.width || m.rope.width % 2 || m.rope.width > m.key_head_width)
      l.Fail("invalid YaRN factor/base/rotary width");
    auto &r = m.rope;
    r.yarn_beta_fast = real("rope.scaling.yarn_beta_fast", 32);
    r.yarn_beta_slow = real("rope.scaling.yarn_beta_slow", 1);
    // ext_factor is a finite policy admission, not an approximate numeric fact.
    // Reject even a double value that would round to 1 when narrowed to F32.
    const double ext = l.Real("rope.scaling.yarn_ext_factor", 1, false);
    const float multiplier = real("rope.scaling.attn_factor", 1);
    const double raw_logmul =
        l.Real("rope.scaling.yarn_log_multiplier", 0, false);
    const float logmul = real("rope.scaling.yarn_log_multiplier", 0);
    if (r.yarn_beta_slow <= 0 || r.yarn_beta_fast < r.yarn_beta_slow ||
        ext != 1 || multiplier <= 0 || raw_logmul < 0)
      l.Fail("unsupported YaRN beta/ext/amplitude policy");
    const float logarithm = f > 1 ? std::log(f) : 0;
    // The consumed facts use separate F32 operations, including on hosts that
    // permit contraction within an expression.
    const volatile float scaled_logarithm = 0.1f * logarithm;
    const float magnitude = 1.0f + scaled_logarithm;
    const volatile float log_coefficient = 0.1f * logmul;
    const volatile float denominator_term = log_coefficient * logarithm;
    const float denominator = 1.0f + denominator_term;
    float amplitude = logmul == 0 ? magnitude : magnitude / denominator;
    if (l.Field("rope.scaling.yarn_attn_factor")) {
      if (raw_logmul != 0)
        l.Fail("unsupported YaRN complete amplitude with log multiplier");
      amplitude = real("rope.scaling.yarn_attn_factor", 1);
    }
    r.yarn_amplitude = multiplier * amplitude;
    if (!std::isfinite(denominator) || denominator <= 0 ||
        !std::isfinite(r.yarn_amplitude) || r.yarn_amplitude <= 0)
      l.Fail("invalid YaRN amplitude");
    const float pi = float(std::acos(-1.0));
    auto correction = [&](float beta) {
      return float(r.width) *
             std::log(float(r.original_context) / (beta * 2.0f * pi)) /
             (2.0f * std::log(b));
    };
    const float fast = correction(r.yarn_beta_fast),
                slow = correction(r.yarn_beta_slow);
    if (!std::isfinite(fast) || !std::isfinite(slow))
      l.Fail("nonfinite YaRN correction");
    r.yarn_low = std::max(0.0f, std::floor(fast));
    r.yarn_high = std::min(float(r.width - 1), std::ceil(slow));
    if (r.yarn_low > r.yarn_high)
      l.Fail("inverted YaRN correction");
    const std::unordered_set<std::string> fields{
        "type",           "factor",           "original_context_length",
        "yarn_beta_fast", "yarn_beta_slow",   "yarn_ext_factor",
        "attn_factor",    "yarn_attn_factor", "yarn_log_multiplier"};
    const auto prefix = l.prefix + "rope.scaling.";
    for (const auto &field : l.catalog.metadata)
      if (field.key.rfind(prefix, 0) == 0 &&
          !fields.count(field.key.substr(prefix.size())))
        l.Fail("unsupported YaRN policy field: " + field.key);
    for (auto &d : m.layers)
      d.rope_base = base;
    return;
  }
  for (const char *key : {"rope.scaling.attn_factor", "rope.scaling.finetuned"})
    l.Unsupported(key);
  for (auto &d : m.layers)
    d.rope_base = base;
}
void BindGlobals(const Loader &l, ModelDescriptor &m, uint64_t physical_vocab) {
  const auto V = physical_vocab ? physical_vocab : m.vocabulary_size;
  m.output_tied_to_embedding = !FindTensor(l.catalog, "output.weight");
  l.Bind(m, m.globals, "token_embedding", {m.embedding_width, V});
  l.Bind(m, m.globals, "output_norm", {m.embedding_width});
  l.Bind(m, m.globals, "output", {m.embedding_width, V});
}
void BindFeedForward(const Loader &l, const ModelDescriptor &m,
                     LayerDescriptor &d) {
  const auto e = m.embedding_width, f = d.feed_forward_width;
  l.Bind(m, d.tensors, "ffn_gate", {e, f}, d.index);
  l.Bind(m, d.tensors, "ffn_up", {e, f}, d.index);
  l.Bind(m, d.tensors, "ffn_down", {f, e}, d.index);
}
const char *RoutedExpertWeightSuffix(std::string_view role) {
  if (role == "expert_router")
    return "ffn_gate_inp.weight";
  if (role == "expert_gate")
    return "ffn_gate_exps.weight";
  if (role == "expert_up")
    return "ffn_up_exps.weight";
  if (role == "expert_down")
    return "ffn_down_exps.weight";
  return nullptr;
}
void BindRoutedExpertWeights(const Loader &l, const ModelDescriptor &m,
                             const RoutedExpertsDescriptor &experts,
                             LayerDescriptor &d) {
  const auto e = m.embedding_width, f = experts.feed_forward_width,
             x = experts.expert_count;
  l.Bind(m, d.tensors, "expert_router", {e, x}, d.index);
  l.BindExpert(m, d.tensors, "expert_gate", e, f, x, d.index);
  l.BindExpert(m, d.tensors, "expert_up", e, f, x, d.index);
  l.BindExpert(m, d.tensors, "expert_down", f, e, x, d.index);
}
void BindAttention(const Loader &l, const ModelDescriptor &m,
                   LayerDescriptor &d, uint64_t query_width, bool alias_value,
                   bool optional_kv, bool optional_value) {
  const auto prefix = "blk." + std::to_string(d.index) + ".";
  if (FindTensor(l.catalog, prefix + "attn_qkv.weight"))
    l.Fail("unsupported fused attention QKV layout: " + prefix);
  const auto e = m.embedding_width;
  l.Bind(m, d.tensors, "query", {e, query_width}, d.index);
  const auto key = d.key_head_width ? d.key_head_width : m.key_head_width;
  const auto value =
      d.value_head_width ? d.value_head_width : m.value_head_width;
  l.Bind(m, d.tensors, "key", {e, Product(key, d.kv_heads)}, d.index,
         optional_kv);
  if (!alias_value)
    l.Bind(m, d.tensors, "value", {e, Product(value, d.kv_heads)}, d.index,
           optional_value || optional_kv);
  l.Bind(m, d.tensors, "attention_output",
         {Product(d.value_head_width ? d.value_head_width : m.key_head_width,
                  d.query_heads),
          e},
         d.index);
}
void BindHeadNorms(const Loader &l, const ModelDescriptor &m,
                   LayerDescriptor &d, bool optional_key) {
  const auto head = d.key_head_width ? d.key_head_width : m.key_head_width;
  l.Bind(m, d.tensors, "query_norm", {head}, d.index);
  l.Bind(m, d.tensors, "key_norm", {head}, d.index, optional_key);
}
const char *HeadNormTensorSuffix(std::string_view role) {
  if (role == "query_norm")
    return "attn_q_norm.weight";
  if (role == "key_norm")
    return "attn_k_norm.weight";
  return nullptr;
}
} // namespace hrx::model::internal
namespace hrx::model {
bool ExpectedTensorName(const ModelDescriptor &m, std::string_view role,
                        std::optional<uint32_t> layer, std::string *name) {
  const auto *base = FindArchitectureSpec(m.family);
  if (!name || !base)
    return false;
  if (m.family == "mistral5") {
    if (!m.mistral5 || (layer && *layer >= m.layers.size()))
      return false;
    const auto &bindings = layer ? m.layers[*layer].tensors : m.globals;
    for (const auto &binding : bindings)
      if (binding.role == role) {
        *name = binding.tensor.name;
        return true;
      }
    return false;
  }
  const auto resolved =
      DecoderSpecForExperts(*base, m.routed_experts.has_value());
  const auto *spec = &resolved;
  const char *suffix = nullptr;
  if (!layer) {
    if (role == "token_embedding")
      suffix = "token_embd.weight";
    else if (role == "output_norm") {
      suffix =
          internal::DecoderTensorSuffix(role, false, spec->attention, spec);
      if (!suffix)
        suffix = "output_norm.weight";
    } else if (role == "output")
      suffix =
          m.output_tied_to_embedding ? "token_embd.weight" : "output.weight";
  } else {
    if (role == "input_norm")
      suffix = "attn_norm.weight";
    else if (role == "ffn_gate")
      suffix = "ffn_gate.weight";
    else if (role == "ffn_up")
      suffix = "ffn_up.weight";
    else if (role == "ffn_down")
      suffix = "ffn_down.weight";
    else if (role == "query")
      suffix = "attn_q.weight";
    else if (role == "key")
      suffix = "attn_k.weight";
    else if (role == "value")
      suffix = "attn_v.weight";
    else if (role == "attention_output")
      suffix = "attn_output.weight";
  }
  if (!suffix && m.family == "gemma3n") {
    static constexpr std::pair<std::string_view, const char *> globals[] = {
        {"altup_input", "altup_proj.weight"},
        {"altup_output", "altup_unembd_proj.weight"},
    };
    static constexpr std::pair<std::string_view, const char *> local[] = {
        {"altup_router", "altup_router.weight"},
        {"altup_router_norm", "altup_router_norm.weight"},
        {"altup_predict", "altup_predict_coef.weight"},
        {"altup_correct", "altup_correct_coef.weight"},
        {"altup_correct_scale", "altup_correct_scale.weight"},
        {"laurel_left", "laurel_l.weight"},
        {"laurel_right", "laurel_r.weight"},
        {"laurel_norm", "laurel_post_norm.weight"},
    };
    if (layer) {
      for (const auto &[key, value] : local)
        if (key == role)
          suffix = value;
    } else {
      for (const auto &[key, value] : globals)
        if (key == role)
          suffix = value;
    }
  }
  if (!suffix && m.inkling2 && m.inkling2->legacy_loop_layout)
    suffix = internal::LoopTensorSuffix(role, layer.has_value(), true);
  if (!suffix)
    suffix = internal::DecoderTensorSuffix(role, layer.has_value(),
                                           spec->attention, spec);
  if (!suffix)
    return false;
  *name = layer ? "blk." + std::to_string(*layer) + "." + suffix : suffix;
  return true;
}
bool LoadModelDescriptor(const GgufCatalog &catalog, ModelDescriptor *output,
                         std::string *error) {
  if (!output || !error)
    return false;
  if (catalog.architecture == "qwen4exp")
    return ReadQwen4ExpDescriptor(catalog, output, error);
  try {
    internal::Loader l{catalog, catalog.architecture + "."};
    std::unordered_set<std::string> names;
    for (const auto &tensor : catalog.tensors)
      if (tensor.name.empty() || !names.insert(tensor.name).second)
        l.Fail("empty or duplicate tensor name: " + tensor.name);
    ModelDescriptor m;
    m.family = catalog.architecture;
    m.name = catalog.name;
    const auto *spec = FindArchitectureSpec(m.family);
    if (spec && std::string_view(spec->family) == "mistral5") {
      m.family = spec->family;
      internal::ReadMistral5(l, m, *spec);
      *output = std::move(m);
      return true;
    }
    if (m.family == "inkling2") {
      m.family = "inkling2_loop";
      internal::ReadLegacyInklingLoop(l, m);
    } else if (m.family == "gemma3n")
      internal::ReadGemma3nDescriptor(l, m);
    else if (spec)
      internal::ReadArchitecture(l, m, *spec);
    else
      l.Fail("unsupported architecture: " + m.family);
    // Optional tensors with graph effects must not silently become unbound
    // extras.
    for (const auto &t : catalog.tensors) {
      const auto bound = [&](const auto &bindings) {
        return std::any_of(
            bindings.begin(), bindings.end(),
            [&](const auto &b) { return b.tensor.name == t.name; });
      };
      const auto is_bound = [&] {
        return bound(m.globals) || std::any_of(m.layers.begin(), m.layers.end(),
                                               [&](const auto &layer) {
                                                 return bound(layer.tensors);
                                               });
      };
      // Explicitly excluded auxiliary blocks remain catalog facts. Their
      // optional graph tensors cannot alter the selected ordinary prefix.
      if (internal::IsAuxiliaryLayerTensor(m, t.name))
        continue;
      if ((t.name.find(".scale") != std::string::npos ||
           t.name.find(".input_scale") != std::string::npos) &&
          !is_bound())
        l.Fail("unsupported optional scale tensor: " + t.name);
      if (t.name.find(".bias") != std::string::npos &&
          t.name.find(".ssm_dt.bias") == std::string::npos) {
        // Biases are admitted only when the selected architecture explicitly
        // binds them. Unknown extras must not silently change the model graph.
        if (!is_bound())
          l.Fail("unsupported optional bias tensor: " + t.name);
      }
      if (t.name.find("rope_") != std::string::npos) {
        const auto bound = std::find_if(
            m.globals.begin(), m.globals.end(), [&](const auto &b) {
              return (b.role == "rope_frequencies" ||
                      b.role == "rope_factors_short" ||
                      b.role == "rope_factors_long") &&
                     b.tensor.name == t.name;
            });
        if (bound == m.globals.end())
          l.Fail("unsupported optional RoPE tensor: " + t.name);
      }
      if ((t.name.find("_exps.") != std::string::npos && !is_bound()) ||
          t.name.rfind("mtp.", 0) == 0)
        l.Fail("unsupported MoE/MTP tensor: " + t.name);
    }
    *output = std::move(m);
    return true;
  } catch (const std::exception &ex) {
    *error = ex.what();
    return false;
  }
}
} // namespace hrx::model
