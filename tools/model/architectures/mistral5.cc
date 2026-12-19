// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor_internal.h"

#include <unordered_set>

namespace hrx::model::internal {
namespace {
using Layout = Mistral5StorageLayout;
using Bindings = std::vector<TensorBinding>;
using Shape = std::initializer_list<uint64_t>;

constexpr std::string_view kNanoPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
constexpr uint32_t kLogicalBlocks = 40;
constexpr uint32_t kExpandedBlocks = 44;

bool StartsWith(std::string_view text, std::string_view prefix) {
  return text.substr(0, prefix.size()) == prefix;
}

bool IsVision(std::string_view name) {
  for (auto prefix : {"vision.", "mmproj.", "clip.", "v.", "mm."})
    if (StartsWith(name, prefix))
      return true;
  return false;
}

// Fused writers use different role names and one writer expands the four
// dense FFNs. The final readout identifies the storage schema; all layer names
// and declared dimensions must then agree with it.
Layout ReadLayout(const Loader &l) {
  const bool matrix = FindTensor(l.catalog, "hc_head_read.weight");
  const bool vector = FindTensor(l.catalog, "wide_res_readout.weight");
  const bool expanded = FindTensor(l.catalog, "output_wide_read.weight");
  if (int(matrix) + int(vector) + int(expanded) != 1)
    l.Fail("mistral5 requires exactly one residual readout layout");
  return matrix   ? Layout::kFusedMatrixRetention
         : vector ? Layout::kFusedVectorRetention
                  : Layout::kExpandedDense;
}

const char *Name(Layout layout, const char *matrix, const char *vector,
                 const char *expanded) {
  switch (layout) {
  case Layout::kFusedMatrixRetention:
    return matrix;
  case Layout::kFusedVectorRetention:
    return vector;
  case Layout::kExpandedDense:
    return expanded;
  }
  return nullptr;
}

struct Binder {
  const Loader &loader;
  std::unordered_set<std::string> bound;

  bool Has(const std::string &name) const {
    return FindTensor(loader.catalog, name);
  }

  void Bind(Bindings &out, const char *role, const std::string &name,
            Shape shape, std::initializer_list<uint32_t> tags) {
    const auto &tensor = *loader.TensorShape(name, shape);
    // Some writers pad the GGUF rank itself to four. TensorShape already
    // proved that all dimensions beyond the logical rank are singletons.
    if (tensor.rank < shape.size() || tensor.rank > 4 ||
        std::find(tags.begin(), tags.end(), tensor.storage_type) == tags.end())
      loader.Fail("unsupported mistral5 tensor rank or encoding: " + name);
    uint64_t rows = 1;
    for (auto dim = shape.begin() + 1; dim != shape.end(); ++dim)
      rows = Product(rows, *dim);
    uint64_t bytes;
    if (!EncodedTensorByteSize(tensor.storage_type, *shape.begin(), rows,
                               &bytes) ||
        tensor.byte_size != bytes)
      loader.Fail("mistral5 tensor encoded extent mismatch: " + name);
    if (!bound.insert(name).second)
      loader.Fail("duplicate mistral5 tensor binding: " + name);
    out.push_back({role, tensor});
  }
};

struct Scope {
  Binder &binder;
  Bindings &bindings;
  std::string prefix;

  bool Has(const char *name) const { return binder.Has(prefix + name); }

  void F32(const char *role, const char *name, Shape shape) const {
    binder.Bind(bindings, role, prefix + name, shape, {0});
  }
  void Matrix(const char *role, const char *name, Shape shape) const {
    binder.Bind(bindings, role, prefix + name, shape,
                {0, 1, 8, 12, 13, 14, 30});
  }
  void Experts(const char *role, const char *name, Shape shape) const {
    binder.Bind(bindings, role, prefix + name, shape, {8, 12, 13, 14, 39});
  }
};

void BindResidual(const Scope &b, Layout layout, bool ffn, uint64_t streams) {
  if (ffn) {
    b.F32("ffn_read",
          Name(layout, "hc_ffn_read.weight", "ffn_wide_res_read.weight",
               "ffn_read.weight"),
          {streams});
    b.F32("ffn_write",
          Name(layout, "hc_ffn_write.weight", "ffn_wide_res_write.weight",
               "ffn_write.weight"),
          {streams});
    if (layout == Layout::kFusedMatrixRetention)
      b.binder.Bind(b.bindings, "ffn_retention_matrix",
                    b.prefix + "hc_ffn_mix.weight", {streams, streams}, {0, 1});
    else
      b.F32("ffn_retention",
            Name(layout, nullptr, "ffn_wide_res_retention.weight",
                 "ffn_retain.weight"),
            {streams});
  } else {
    b.F32("mixer_read",
          Name(layout, "hc_attn_read.weight", "attn_wide_res_read.weight",
               "attn_read.weight"),
          {streams});
    b.F32("mixer_write",
          Name(layout, "hc_attn_write.weight", "attn_wide_res_write.weight",
               "attn_write.weight"),
          {streams});
    if (layout == Layout::kFusedMatrixRetention)
      b.binder.Bind(b.bindings, "mixer_retention_matrix",
                    b.prefix + "hc_attn_mix.weight", {streams, streams},
                    {0, 1});
    else
      b.F32("mixer_retention",
            Name(layout, nullptr, "attn_wide_res_retention.weight",
                 "attn_retain.weight"),
            {streams});
  }
}

void BindSparseAttention(const Scope &b, const ModelDescriptor &m,
                         uint64_t query_heads, bool expanded) {
  const auto &f = *m.mistral5;
  const auto e = m.embedding_width;
  const auto q = Product(query_heads, m.key_head_width);
  b.F32("input_norm", "attn_norm.weight", {e});
  b.Matrix("query", "attn_q.weight", {e, q});
  b.Matrix("key", "attn_k.weight", {e, m.key_head_width});
  b.Matrix("value", "attn_v.weight", {e, m.value_head_width});
  b.Matrix("attention_output", "attn_output.weight",
           {Product(query_heads, m.value_head_width), e});
  b.Matrix("index_key", expanded ? "idx_wk.weight" : "indexer.attn_k.weight",
           {e, f.indexer_head_width});
  b.Matrix("index_query",
           expanded ? "idx_wq_b.weight" : "indexer.attn_q_b.weight",
           {e, Product(f.indexer_heads, f.indexer_head_width)});
  b.Matrix("index_weights",
           expanded ? "idx_weights.weight" : "indexer.proj.weight",
           {e, f.indexer_heads});
  b.F32("index_query_norm",
        expanded ? "idx_q_norm.weight" : "indexer.q_norm.weight", {e});
  b.F32("index_query_norm_bias",
        expanded ? "idx_q_norm.bias" : "indexer.q_norm.bias", {e});
  b.F32("index_key_norm",
        expanded ? "idx_k_norm.weight" : "indexer.k_norm.weight",
        {f.indexer_head_width});
  b.F32("index_key_norm_bias",
        expanded ? "idx_k_norm.bias" : "indexer.k_norm.bias",
        {f.indexer_head_width});
}

void BindGdp(const Scope &b, const ModelDescriptor &m) {
  const auto &f = *m.mistral5;
  const auto &ssm = *m.ssm;
  const auto e = m.embedding_width;
  const auto q = Product(ssm.key_heads, f.gdp_key_width);
  const auto k = Product(q, f.gdp_updates);
  const auto v = Product(ssm.inner_width, f.gdp_updates);
  const auto taps = ssm.convolution_kernel;
  const auto layout = f.storage_layout;
  const bool expanded = layout == Layout::kExpandedDense;
  b.F32("input_norm", "attn_norm.weight", {e});
  b.Matrix("query", expanded ? "gdp_q.weight" : "attn_q.weight", {e, q});
  b.Matrix("key", expanded ? "gdp_k.weight" : "attn_k.weight", {e, k});
  b.Matrix("value", expanded ? "gdp_v.weight" : "attn_v.weight", {e, v});
  b.Matrix("gdp_gate", expanded ? "gdp_gate.weight" : "attn_gate.weight",
           {e, ssm.inner_width});
  b.Matrix(
      "attention_output",
      Name(layout, "attn_output.weight", "ssm_out.weight", "gdp_out.weight"),
      {ssm.inner_width, e});
  if (expanded) {
    b.F32("gdp_query_convolution", "gdp_q_conv.weight", {taps, q});
    b.F32("gdp_key_convolution", "gdp_k_conv.weight", {taps, k});
    b.F32("gdp_value_convolution", "gdp_v_conv.weight", {taps, v});
  } else {
    b.F32("gdp_convolution", "ssm_conv1d.weight", {taps, q + k + v});
  }
  b.F32("gdp_decay_base",
        Name(layout, "ssm_a.weight", "ssm_a", "gdp_a_log.weight"),
        {ssm.value_heads});
  b.Matrix("gdp_decay", expanded ? "gdp_decay.weight" : "ssm_alpha.weight",
           {e, ssm.value_heads});
  b.Matrix("gdp_beta", expanded ? "gdp_beta.weight" : "ssm_beta.weight",
           {e, Product(ssm.value_heads, f.gdp_updates)});
  b.F32("gdp_decay_bias", expanded ? "gdp_dt_bias.weight" : "ssm_dt.bias",
        {ssm.value_heads});
  b.F32("gdp_output_norm", expanded ? "gdp_o_norm.weight" : "ssm_norm.weight",
        {ssm.inner_width});
}

void BindMoe(const Scope &b, const ModelDescriptor &m, Layout layout) {
  const auto e = m.embedding_width;
  const auto &r = *m.routed_experts;
  const auto latent = m.mistral5->expert_latent_width;
  b.F32("ffn_norm", "ffn_norm.weight", {e});
  b.F32("expert_shortcut_norm",
        Name(layout, "ffn_pre_exp_norm.weight", "ffn_shortcut_norm.weight",
             "moe_sc_norm.weight"),
        {e});
  b.F32("expert_router", "ffn_gate_inp.weight", {e, r.expert_count});
  b.F32("expert_correction_bias",
        layout == Layout::kExpandedDense ? "ffn_exp_probs_b"
                                         : "exp_probs_b.bias",
        {r.expert_count});
  b.Matrix("expert_latent_down",
           Name(layout, "ffn_latent_down.weight", "ffn_routed_down.weight",
                "moe_down_proj.weight"),
           {e, latent});
  b.F32("expert_latent_norm",
        layout == Layout::kExpandedDense ? "moe_up_norm.weight"
                                         : "ffn_routed_norm.weight",
        {latent});
  b.Matrix("expert_latent_up",
           Name(layout, "ffn_latent_up.weight", "ffn_routed_up.weight",
                "moe_up_proj.weight"),
           {latent, e});
  b.Experts("expert_up", "ffn_up_exps.weight",
            {latent, r.feed_forward_width, r.expert_count});
  b.Experts("expert_down", "ffn_down_exps.weight",
            {r.feed_forward_width, latent, r.expert_count});
  b.Matrix("shared_up", "ffn_up_shexp.weight",
           {e, r.shared_feed_forward_width});
  b.Matrix("shared_down", "ffn_down_shexp.weight",
           {r.shared_feed_forward_width, e});
}

std::string BlockPrefix(uint32_t physical) {
  return "blk." + std::to_string(physical) + ".";
}

bool ReadBool(const Loader &l, const char *key, bool fallback) {
  if (const auto *field = l.Field(key)) {
    const auto *value = std::get_if<bool>(&field->scalar);
    if (field->source_type != 7 || !value)
      l.Fail("expected boolean metadata: " + l.prefix + key);
    return *value;
  }
  return fallback;
}

// Array-bearing schemas store a schedule; the expanded schema stores a width
// shared by all active sublayers of that kind.
struct WidthSchedule {
  uint64_t active;
  std::vector<uint64_t> widths;
};

WidthSchedule ReadWidths(const Loader &l, const char *key, size_t blocks,
                         size_t trunk_blocks, uint64_t expected_count,
                         bool expanded) {
  const auto *field = l.Field(key);
  if (!field || (field->source_type == 9) == expanded)
    l.Fail("mistral5 wrong schedule representation: " + l.prefix + key);
  auto widths = l.Dimensions(key, blocks, {}, true);
  if (expanded) {
    if (!widths.front())
      l.Fail("mistral5 requires a positive active sublayer width: " + l.prefix +
             key);
    return {widths.front(), std::move(widths)};
  }
  uint64_t width = 0, count = 0;
  for (size_t i = 0; i < trunk_blocks; ++i) {
    if (!widths[i])
      continue;
    if (width && width != widths[i])
      l.Fail("mistral5 inconsistent sublayer width: " + l.prefix + key);
    width = widths[i];
    ++count;
  }
  if (!width || count != expected_count)
    l.Fail("mistral5 invalid active sublayer count: " + l.prefix + key);
  return {width, std::move(widths)};
}

void CheckIndexerTypes(const Loader &l, const std::vector<uint64_t> &kv_heads) {
  if (const auto *types = l.Field("attention.indexer.types")) {
    if (types->source_type != 9 || types->element_type != 7 ||
        types->elements_omitted || types->element_count != kv_heads.size() ||
        types->elements.size() != kv_heads.size())
      l.Fail("mistral5 invalid indexer schedule");
    for (size_t i = 0; i < kv_heads.size(); ++i) {
      const auto *indexed = std::get_if<bool>(&types->elements[i]);
      if (!indexed || *indexed != (kv_heads[i] != 0))
        l.Fail("mistral5 indexer schedule disagrees with KV heads");
    }
  }
}

void ReadGeometry(const Loader &l, ModelDescriptor &m,
                  const ArchitectureSpec &spec, uint64_t expert_width) {
  auto &f = *m.mistral5;
  const auto layout = f.storage_layout;
  const bool matrix = layout == Layout::kFusedMatrixRetention;
  const bool expanded = layout == Layout::kExpandedDense;

  f.residual_streams =
      l.Int(Name(layout, "hyper_connection.count", "wide_residual.stream_count",
                 "wide_residual.count"));
  f.max_forget = l.Real("wide_residual.max_forget", double(0.1f), false);
  f.relu_clamp = l.Real(expanded ? "squared_relu_tanh_clamp_scale"
                                 : "activation.relu_sqr_clamp",
                        matrix ? std::optional<double>(16.0) : std::nullopt);
  f.indexer_heads =
      l.Int(expanded ? "dsa.head_count" : "attention.indexer.head_count");
  f.indexer_head_width =
      l.Int(expanded ? "dsa.head_dim" : "attention.indexer.key_length");
  f.indexer_top_k = l.Int(expanded ? "dsa.top_k" : "attention.indexer.top_k");
  f.indexer_epsilon = l.Real("attention.layer_norm_epsilon", double(1e-6f));
  f.expert_latent_width = l.Int(Name(
      layout, "moe_latent_size", "expert_latent_length", "expert_latent_dim"));
  f.gdp_key_width = l.Int(expanded ? "gdp.qk_head_dim" : "ssm.state_size");
  f.gdp_updates =
      l.Int(expanded ? "gdp.num_householder" : "gdp.householder_count",
            matrix ? std::optional<uint64_t>(3) : std::nullopt);
  f.gdp_decay_lower_bound = l.Real("gdp.decay_lower_bound", 0, false);
  if (f.gdp_updates != 3 || f.gdp_decay_lower_bound != 0)
    l.Fail("unsupported mistral5 GDP update policy");
  auto &ssm = m.ssm.emplace();
  ssm.convolution_kernel =
      l.Int(expanded ? "gdp.conv_kernel" : "ssm.conv_kernel");
  ssm.key_heads = l.Int(expanded ? "gdp.qk_head_count" : "ssm.group_count");
  ssm.value_heads = l.Int(expanded ? "gdp.v_head_count" : "ssm.time_step_rank");
  if (expanded) {
    f.gdp_value_width = l.Int("gdp.v_head_dim");
    ssm.inner_width = Product(ssm.value_heads, f.gdp_value_width);
  } else {
    ssm.inner_width = l.Int("ssm.inner_size");
    if (ssm.inner_width % ssm.value_heads)
      l.Fail("mistral5 GDP inner width must divide into value heads");
    f.gdp_value_width = ssm.inner_width / ssm.value_heads;
  }
  ssm.state_width = f.gdp_key_width;
  const auto q = Product(ssm.key_heads, f.gdp_key_width);
  ssm.convolution_history_elements = Product(
      ssm.convolution_kernel - 1,
      q + Product(q, f.gdp_updates) + Product(ssm.inner_width, f.gdp_updates));
  ssm.recurrent_state_elements = Product(f.gdp_key_width, ssm.inner_width);

  auto &r = m.routed_experts.emplace();
  r.expert_count = l.Int("expert_count");
  r.experts_per_token = l.Int("expert_used_count");
  r.feed_forward_width = expert_width;
  r.shared_expert_count = l.Int("expert_shared_count");
  r.shared_feed_forward_width =
      l.Int("expert_shared_feed_forward_length", expert_width);
  r.weight_scale =
      float(l.Real(expanded ? "expert_weight_scale" : "expert_weights_scale"));
  r.scoring_function = l.Int("expert_gating_func", 2);
  r.normalize_weights = ReadBool(l, "expert_weights_norm", true);
  if (l.String("router_bias_space", "score") != "score" ||
      ReadBool(l, "expert_bias_in_logits", false) || !r.normalize_weights ||
      !std::isfinite(r.weight_scale) || r.weight_scale <= 0 ||
      r.scoring_function != 2 || r.experts_per_token > r.expert_count ||
      r.shared_expert_count != 1)
    l.Fail("unsupported mistral5 expert routing policy");

  m.key_head_width = l.Int("attention.key_length");
  m.value_head_width = l.Int("attention.value_length");
  m.rope.width = l.Int("rope.dimension_count", m.key_head_width);
  if (!ReadBool(l, "attention.causal", true) || f.residual_streams != 3 ||
      f.max_forget < 0 || f.max_forget >= 1 ||
      !std::isfinite(float(f.relu_clamp)) || m.rope.width > m.key_head_width ||
      m.rope.width % 2 || m.training_context > spec.context_limit ||
      f.indexer_top_k > m.training_context ||
      ssm.key_heads != ssm.value_heads || ssm.convolution_kernel < 2)
    l.Fail("unsupported mistral5 attention, residual or GDP geometry");
}

void ReadPredictor(const Loader &l, ModelDescriptor &m, Binder &binder,
                   uint64_t query_heads, bool inline_block) {
  const auto layers = l.Int("nextn_predict_layers", 0, false);
  if (!layers)
    return;
  if (layers != 1)
    l.Fail("mistral5 supports one MTP predictor layer");
  auto &p = m.mistral5->predictor.emplace();
  p.depth = l.Int("mtp.depth", 3);
  if (p.depth != 3)
    l.Fail("unsupported mistral5 predictor depth");
  if (inline_block)
    p.physical_block = kLogicalBlocks;
  const Scope b{binder, p.tensors,
                inline_block ? BlockPrefix(kLogicalBlocks) : "mtp."};
  const Scope input{binder, p.tensors,
                    b.prefix + (inline_block ? "nextn." : "")};
  const auto e = m.embedding_width;
  input.F32("embedding_norm", "enorm.weight", {e});
  input.F32("hidden_norm", "hnorm.weight", {e});
  input.Matrix("embedding_hidden_projection", "eh_proj.weight",
               {Product(e, 2), e});
  input.F32("shared_head_norm", "shared_head_norm.weight", {e});
  BindSparseAttention(b, m, query_heads, !inline_block);
  BindMoe(b, m,
          inline_block ? m.mistral5->storage_layout : Layout::kExpandedDense);
}

} // namespace

void ReadMistral5(const Loader &l, ModelDescriptor &m,
                  const ArchitectureSpec &spec) {
  auto &f = m.mistral5.emplace();
  f.storage_layout = ReadLayout(l);
  const auto layout = f.storage_layout;
  const bool expanded = layout == Layout::kExpandedDense;
  ReadModelDimensions(l, m);
  const auto blocks = m.stored_layer_count;
  const bool inline_predictor = !expanded && blocks == kLogicalBlocks + 1;
  const auto trunk_blocks = blocks - uint64_t(inline_predictor);
  if (trunk_blocks != (expanded ? kExpandedBlocks : kLogicalBlocks) ||
      (inline_predictor && l.Int("nextn_predict_layers", 0, false) != 1))
    l.Fail("mistral5 block_count disagrees with tensor layout or predictor");
  const auto query_heads = l.Int("attention.head_count");
  const auto *kv_field = l.Field("attention.head_count_kv");
  if (!kv_field || (kv_field->source_type == 9) == expanded)
    l.Fail("mistral5 wrong KV head schedule representation");
  const auto kv_heads =
      l.Dimensions("attention.head_count_kv", blocks, {}, true);
  if (expanded && kv_heads.front() != 1)
    l.Fail("mistral5 sparse attention requires one KV head");
  if (!expanded)
    CheckIndexerTypes(l, kv_heads);
  const auto dense =
      ReadWidths(l, "feed_forward_length", blocks, trunk_blocks, 4, expanded);
  const auto experts = ReadWidths(l, "expert_feed_forward_length", blocks,
                                  trunk_blocks, 28, expanded);
  if (inline_predictor && (kv_heads.back() != 1 || dense.widths.back() != 0 ||
                           experts.widths.back() != experts.active))
    l.Fail(
        "mistral5 inline predictor metadata disagrees with sparse MoE predictor");
  ReadGeometry(l, m, spec, experts.active);
  const auto *embedding = FindTensor(l.catalog, "token_embd.weight");
  if (!embedding || embedding->normalized_extents[1] <= 0 ||
      uint64_t(embedding->normalized_extents[1]) > kDimensionLimit)
    l.Fail("mistral5 requires a vocabulary-bearing token embedding");
  m.vocabulary_size = l.Int("vocab_size", embedding->normalized_extents[1]);

  Binder binder{l, {}};
  const Scope globals{binder, m.globals, ""};
  const auto e = m.embedding_width;
  const auto streams = f.residual_streams;
  globals.Matrix("token_embedding", "token_embd.weight",
                 {e, m.vocabulary_size});
  globals.Matrix("output", "output.weight", {e, m.vocabulary_size});
  globals.F32("output_norm", "output_norm.weight", {e});
  globals.F32("residual_readout",
              Name(layout, "hc_head_read.weight", "wide_res_readout.weight",
                   "output_wide_read.weight"),
              {streams});

  uint32_t attention = 0, recurrent = 0;
  std::vector<uint64_t> observed_kv(blocks);
  for (uint32_t physical = 0; physical < trunk_blocks; ++physical) {
    auto &d = m.layers.emplace_back();
    d.index = m.layers.size() - 1;
    auto &source = f.physical_blocks.emplace_back();
    source.mixer = physical;
    const Scope mixer{binder, d.tensors, BlockPrefix(physical)};
    const bool gdp =
        mixer.Has(expanded ? "gdp_q_conv.weight" : "ssm_conv1d.weight");
    const bool sparse =
        mixer.Has(expanded ? "idx_wk.weight" : "indexer.attn_k.weight");
    if (gdp == sparse || (!expanded && kv_heads[physical] != uint64_t(sparse)))
      l.Fail("mistral5 mixer tensors disagree with schedule: " + mixer.prefix);
    d.query_heads = gdp ? m.ssm->key_heads : query_heads;
    d.kv_heads = sparse ? 1 : 0;
    observed_kv[physical] = d.kv_heads;
    d.key_head_width = gdp ? f.gdp_key_width : m.key_head_width;
    d.value_head_width = gdp ? f.gdp_value_width : m.value_head_width;
    d.kind = gdp ? LayerKind::kGatedDeltaProduct : LayerKind::kAttention;
    d.rope_enabled = sparse;
    if (gdp) {
      d.recurrent_ordinal = recurrent++;
      BindGdp(mixer, m);
    } else {
      d.attention_ordinal = attention++;
      BindSparseAttention(mixer, m, query_heads, expanded);
    }
    BindResidual(mixer, layout, false, streams);
    f.sublayer_pattern += gdp ? 'M' : '*';

    bool dense_ffn = mixer.Has("ffn_up.weight");
    const bool routed_ffn = mixer.Has("ffn_up_exps.weight");
    if (expanded && !dense_ffn && !routed_ffn && physical + 1 < trunk_blocks) {
      const auto next = BlockPrefix(physical + 1);
      if (!binder.Has(next + "attn_norm.weight") &&
          binder.Has(next + "ffn_up.weight")) {
        dense_ffn = true;
        ++physical;
      }
    }
    if ((dense_ffn && routed_ffn) ||
        (expanded && dense_ffn && source.mixer == physical) ||
        (!expanded && (bool(dense.widths[physical]) != dense_ffn ||
                       bool(experts.widths[physical]) != routed_ffn)))
      l.Fail("mistral5 FFN tensors disagree with schedule: " + mixer.prefix);
    if (!dense_ffn && !routed_ffn)
      continue;
    source.ffn = physical;
    source.ffn_kind = dense_ffn ? Mistral5Descriptor::FfnKind::kDense
                                : Mistral5Descriptor::FfnKind::kLatentExperts;
    const Scope ffn{binder, d.tensors, BlockPrefix(physical)};
    BindResidual(ffn, layout, true, streams);
    if (dense_ffn) {
      d.feed_forward_width = dense.active;
      ffn.F32("ffn_norm", "ffn_norm.weight", {e});
      ffn.Matrix("ffn_up", "ffn_up.weight", {e, dense.active});
      ffn.Matrix("ffn_down", "ffn_down.weight", {dense.active, e});
      f.sublayer_pattern += '-';
    } else {
      d.feed_forward_width = experts.active;
      BindMoe(ffn, m, layout);
      ffn.F32("expert_shortcut_read",
              Name(layout, "hc_moe_read.weight",
                   "ffn_shortcut_wide_res_read.weight", "moe_sc_read.weight"),
              {streams});
      f.sublayer_pattern += 'E';
    }
  }
  if (expanded)
    CheckIndexerTypes(l, observed_kv);
  const auto declared_pattern = l.String("hybrid_layer_pattern", "");
  if (m.layers.size() != kLogicalBlocks || f.sublayer_pattern != kNanoPattern ||
      ((expanded || l.Field("hybrid_layer_pattern")) &&
       declared_pattern != f.sublayer_pattern))
    l.Fail("mistral5 tensor layout disagrees with hybrid_layer_pattern");

  ReadRope(l, m, l.Real("rope.freq_base", spec.default_rope_base));
  ReadPredictor(l, m, binder, query_heads, inline_predictor);
  for (const auto &t : l.catalog.tensors) {
    if (binder.bound.count(t.name))
      continue;
    if (IsVision(t.name))
      f.vision_tensors.push_back(t);
    else
      l.Fail("unbound mistral5 tensor: " + t.name);
  }
  for (const auto &field : l.catalog.metadata) {
    std::string_view local = field.key;
    if (StartsWith(local, l.prefix))
      local.remove_prefix(l.prefix.size());
    if (IsVision(local))
      f.vision_metadata.push_back(field);
    if (local == "nextn_predict_layers" || StartsWith(local, "mtp.")) {
      if (f.predictor)
        f.predictor->metadata.push_back(field);
      else if (StartsWith(local, "mtp."))
        l.Fail("mistral5 predictor metadata requires a complete predictor");
    }
  }
}
} // namespace hrx::model::internal
