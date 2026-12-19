// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/qwen4exp.h"
#include "tools/model/model_descriptor_internal.h"
#include <algorithm>
#include <climits>
#include <string_view>
#include <unordered_set>

namespace hrx::model {
namespace {
using internal::Loader;
using internal::Product;
uint64_t Unsigned(const Loader &l, const MetadataScalar &v,
                  const std::string &key, uint64_t limit, bool zero = false) {
  uint64_t n = 0;
  if (const auto *u = std::get_if<uint64_t>(&v))
    n = *u;
  else if (const auto *s = std::get_if<int64_t>(&v); s && *s >= 0)
    n = *s;
  else
    l.Fail("expected integer metadata: " + key);
  if ((!zero && !n) || n > limit)
    l.Fail("out-of-range metadata: " + key);
  return n;
}
std::vector<uint64_t> Array(const Loader &l, const std::string &key,
                            uint64_t count, uint64_t limit, bool zero = false) {
  const auto *f = l.Field(key);
  if (!f || f->source_type != 9 || f->elements_omitted ||
      f->element_count != count || f->elements.size() != count)
    l.Fail("expected exact array: " + l.prefix + key);
  std::vector<uint64_t> out;
  for (const auto &v : f->elements)
    out.push_back(Unsigned(l, v, l.prefix + key, limit, zero));
  return out;
}
uint64_t TokenId(const Loader &l, const char *key, uint64_t physical) {
  const auto *f = FindMetadata(l.catalog, key);
  if (!f || f->source_type == 9)
    l.Fail(std::string("missing token ID: ") + key);
  return Unsigned(l, f->scalar, key, physical - 1, true);
}
struct Binder {
  const Loader &l;
  std::unordered_set<std::string> seen;
  void Bind(std::vector<TensorBinding> &out, const char *role,
            const char *suffix, std::initializer_list<uint64_t> shape,
            std::initializer_list<uint32_t> tags,
            std::optional<uint32_t> layer = {}) {
    const std::string name =
        layer ? "blk." + std::to_string(*layer) + "." + suffix : suffix;
    if (!seen.insert(name).second)
      l.Fail("missing or repeated tensor: " + name);
    l.BindNamed(out, role, name, shape, tags);
  }
};
ModelDescriptor Read(const GgufCatalog &catalog) {
  Loader l{catalog, "qwen4exp."};
  if (l.Int("hadamard.moe_mask", 0, false) ||
      l.Int("hadamard.q2_sym", 0, false))
    l.Fail("unsupported Qwen4Exp Hadamard expert rotation or symmetric Q2_0");
  if (catalog.architecture != "qwen4exp")
    l.Fail("expected qwen4exp architecture");
  if (std::any_of(catalog.tensors.begin(), catalog.tensors.end(),
                  [](const auto &t) {
                    return t.storage_type >= 147 && t.storage_type <= 149;
                  }))
    l.Fail("unsupported Agention pair-trellis and Hadamard experts");
  ModelDescriptor m;
  m.family = catalog.architecture;
  m.name = catalog.name;
  internal::ReadModelDimensions(l, m);
  m.key_head_width = l.Int("attention.key_length");
  m.value_head_width = l.Int("attention.value_length");
  if (m.key_head_width != m.value_head_width)
    l.Fail("unequal attention head widths");
  const auto auxiliary = l.Int("nextn_predict_layers", 0, false);
  if (auxiliary > 1 || auxiliary >= m.stored_layer_count)
    l.Fail("invalid Qwen4Exp next-token predictor tail");
  const auto active_layers = m.stored_layer_count - auxiliary;
  const auto predictor_prefix = "blk." + std::to_string(active_layers) + ".";
  const bool predictor_present =
      auxiliary &&
      FindTensor(catalog, predictor_prefix + "nextn.eh_proj.weight");
  for (const auto *key :
       {"attention.sliding_window", "attention.logit_softcap",
        "attention.scale", "rope.scaling.type", "expert_group_count",
        "expert_group_used_count", "leading_dense_block_count"})
    l.Unsupported(key);
  if (const auto *causal = l.Field("attention.causal")) {
    const auto *value = std::get_if<bool>(&causal->scalar);
    if (causal->source_type != 7 || !value || !*value)
      l.Fail("Qwen4Exp requires causal attention");
  }
  m.rope.width = l.Int("rope.dimension_count");
  m.rope.base = l.Real("rope.freq_base");
  const auto sections =
      Array(l, "rope.dimension_sections", 4, m.rope.width, true);
  uint64_t section_sum = 0;
  for (size_t i = 0; i < 4; ++i) {
    m.rope.sections[i] = sections[i];
    section_sum += sections[i];
  }
  if (!section_sum || Product(section_sum, 2) != m.rope.width ||
      m.rope.width > m.key_head_width)
    l.Fail("invalid RoPE sections/width");
  const auto *vocab = FindMetadata(catalog, "tokenizer.ggml.tokens");
  if (!vocab || vocab->source_type != 9 || vocab->element_type != 8 ||
      !vocab->element_count || vocab->element_count > internal::kDimensionLimit)
    l.Fail("missing vocabulary array");
  m.vocabulary_size = vocab->element_count;
  SsmDescriptor s;
  s.convolution_kernel = l.Int("ssm.conv_kernel");
  s.inner_width = l.Int("ssm.inner_size");
  s.state_width = l.Int("ssm.state_size");
  s.key_heads = l.Int("ssm.group_count");
  s.value_heads = l.Int("ssm.time_step_rank");
  if (s.convolution_kernel < 2 ||
      s.inner_width != Product(s.value_heads, s.state_width))
    l.Fail("inconsistent recurrent geometry");
  const auto conv_width =
      Product(2, Product(s.key_heads, s.state_width)) + s.inner_width;
  s.convolution_history_elements =
      Product(s.convolution_kernel - 1, conv_width);
  s.recurrent_state_elements =
      Product(s.value_heads, Product(s.state_width, s.state_width));
  m.ssm = s;
  RoutedExpertsDescriptor experts;
  experts.expert_count = l.Int("expert_count");
  experts.experts_per_token = l.Int("expert_used_count");
  experts.feed_forward_width = l.Int("expert_feed_forward_length");
  experts.shared_feed_forward_width =
      l.Int("expert_shared_feed_forward_length");
  if (experts.experts_per_token > experts.expert_count)
    l.Fail("expert fanout exceeds count");
  m.routed_experts = experts;
  Qwen4ExpDescriptor f;
  f.residual_streams = l.Int("hyper_connection.count");
  f.hyperconnection_rank = l.Int("hyper_connection.low_rank");
  f.indexer_heads = l.Int("attention.indexer.head_count");
  f.indexer_key_width = l.Int("attention.indexer.key_length");
  f.indexer_top_k = l.Int("attention.indexer.top_k");
  f.compression_ratios =
      Array(l, "attention.compress_ratios", m.stored_layer_count, 4, true);
  const auto interval = l.Int("full_attention_interval");
  if (interval != 4)
    l.Fail("unsupported full-attention interval");
  for (uint64_t i = 0; i < active_layers; ++i)
    if (f.compression_ratios[i] != ((i + 1) % interval == 0 ? 4u : 0u))
      l.Fail("compression ratios disagree with layer schedule");
  f.compression_ratios.resize(active_layers);
  const auto *ple_layers = l.Field("ple.layers");
  if (!ple_layers || ple_layers->element_count == 0 ||
      ple_layers->element_count > active_layers)
    l.Fail("missing or invalid PLE layers");
  f.ple_layers = Array(l, "ple.layers", ple_layers->element_count,
                       active_layers - 1, true);
  if (!std::is_sorted(f.ple_layers.begin(), f.ple_layers.end()) ||
      std::adjacent_find(f.ple_layers.begin(), f.ple_layers.end()) !=
          f.ple_layers.end())
    l.Fail("PLE layers must be ordered and unique");
  f.ple_ngram = l.Int("ple.ngram_size");
  f.ple_heads_per_ngram = l.Int("ple.heads_per_ngram");
  f.ple_convolution = l.Int("ple.conv_kernel");
  f.ple_width = l.Int("embedding_length_per_layer_input");
  if (f.ple_ngram < 2 || f.ple_convolution < 2)
    l.Fail("invalid PLE history geometry");
  f.ple_reset_id = l.Int("ple.eos_token_id", {}, false);
  f.ple_image_id = l.Int("ple.image_token_id", {}, false);
  const auto lookup_heads = Product(f.ple_ngram - 1, f.ple_heads_per_ngram);
  if (lookup_heads > 4096 ||
      Product(lookup_heads, f.ple_width) != m.embedding_width)
    l.Fail("PLE lookup width differs from embedding width");
  f.ple_multipliers = Array(l, "ple.layer_multipliers", f.ple_ngram,
                            uint64_t(INT64_MAX) / m.vocabulary_size);
  f.ple_offsets = Array(l, "ple.head_offsets", lookup_heads,
                        internal::kDimensionLimit, true);
  f.ple_vocabularies =
      Array(l, "ple.head_vocab_sizes", lookup_heads, internal::kDimensionLimit);
  uint64_t table_rows = 0;
  for (size_t i = 0; i < lookup_heads; ++i) {
    if (f.ple_offsets[i] != table_rows)
      l.Fail("PLE table offsets are not contiguous");
    table_rows += f.ple_vocabularies[i];
    if (table_rows > internal::kDimensionLimit)
      l.Fail("PLE table extent overflow");
  }
  const auto *ple_table = FindTensor(catalog, "per_layer_token_embd.weight");
  const auto required_rows = std::to_string(table_rows);
  if (!ple_table)
    l.Fail("missing per_layer_token_embd.weight for PLE (" + required_rows +
           " logical hash rows required in the checkpoint)");
  if (ple_table->rank != 2)
    l.Fail("per_layer_token_embd.weight must have rank 2 for PLE");
  if (ple_table->normalized_extents[1] < int64_t(table_rows))
    l.Fail("PLE per_layer_token_embd.weight has " +
           std::to_string(ple_table->normalized_extents[1]) +
           " physical rows, but the hash ranges require " + required_rows);
  if (uint64_t(ple_table->normalized_extents[1]) > internal::kDimensionLimit)
    l.Fail("PLE physical row count exceeds the catalog dimension limit");
  f.ple_logical_rows = table_rows;
  f.ple_table_rows = uint64_t(ple_table->normalized_extents[1]);
  if (f.ple_reset_id >= m.vocabulary_size ||
      f.ple_image_id >= m.vocabulary_size)
    l.Fail("PLE special ID outside physical vocabulary");
  std::unordered_set<std::string> names;
  for (const auto &t : catalog.tensors)
    if (t.name.empty() || !names.insert(t.name).second)
      l.Fail("empty or duplicate tensor name");
  Binder b{l, {}};
  const auto E = m.embedding_width, R = Product(E, f.residual_streams),
             rank = f.hyperconnection_rank;
  b.Bind(m.globals, "token_embedding", "token_embd.weight",
         {E, m.vocabulary_size}, {1, 8, 12, 13, 14, 20, 21, 22, 30, 39});
  b.Bind(m.globals, "output", "output.weight", {E, m.vocabulary_size},
         {8, 12, 14});
  b.Bind(m.globals, "output_hc_norm", "output_hc_norm.weight", {R}, {0, 30});
  b.Bind(m.globals, "output_hc_down", "output_hc_down.weight", {R, rank},
         {8, 12, 13, 30});
  b.Bind(m.globals, "output_hc_up", "output_hc_up.weight", {rank, R},
         {8, 12, 13, 30});
  b.Bind(m.globals, "ple_embedding", "per_layer_token_embd.weight",
         {f.ple_width, f.ple_table_rows}, {2, 6, 7, 8, 20, 42});
  const auto qh = l.Int("attention.head_count"),
             kh = l.Int("attention.head_count_kv");
  if (qh % kh)
    l.Fail("query heads not divisible by key heads");
  uint32_t recurrent = 0, attention = 0;
  const auto bound_layers = active_layers + (predictor_present ? auxiliary : 0);
  for (uint32_t i = 0; i < bound_layers; ++i) {
    LayerDescriptor d;
    d.index = i;
    d.query_heads = qh;
    d.kv_heads = kh;
    d.feed_forward_width = experts.feed_forward_width;
    d.rope_base = m.rope.base;
    const bool predictor = i >= active_layers;
    const bool sparse = predictor || f.compression_ratios[i] != 0;
    d.kind = sparse ? LayerKind::kAttention : LayerKind::kGatedDeltaNet;
    if (sparse)
      d.attention_ordinal = predictor ? 0 : attention++;
    else
      d.recurrent_ordinal = recurrent++;
    auto bind = [&](const char *role, const char *suffix,
                    std::initializer_list<uint64_t> shape,
                    std::initializer_list<uint32_t> tags) {
      b.Bind(d.tensors, role, suffix, shape, tags, i);
      const auto &weight = d.tensors.back().tensor;
      if (weight.storage_type == 40) {
        // The BF16 route uses block-local scales. W4A4 sidecars also
        // require an outer weight scale and calibrated FP4 activations.
        const auto stem = weight.name.substr(
            0, weight.name.size() - std::string_view(".weight").size());
        if (FindTensor(catalog, stem + ".scale") ||
            FindTensor(catalog, stem + ".input_scale"))
          l.Fail("unsupported NVFP4 expert scale sidecars: " + stem);
      }
    };
    bind("expert_router", "ffn_gate_inp.weight", {E, experts.expert_count},
         {0});
    bind("expert_gate", "ffn_gate_exps.weight",
         {E, experts.feed_forward_width, experts.expert_count},
         {2, 8, 10, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29, 39, 40, 42});
    bind("expert_up", "ffn_up_exps.weight",
         {E, experts.feed_forward_width, experts.expert_count},
         {2, 8, 10, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29, 39, 40, 42});
    bind("expert_down", "ffn_down_exps.weight",
         {experts.feed_forward_width, E, experts.expert_count},
         {2, 7, 8, 10, 12, 13, 14, 16, 17, 18, 19, 21, 22, 29, 39, 40, 42});
    bind("shared_gate", "ffn_gate_shexp.weight",
         {E, experts.shared_feed_forward_width}, {2, 8, 12, 13, 14});
    bind("shared_up", "ffn_up_shexp.weight",
         {E, experts.shared_feed_forward_width}, {2, 8, 12, 13, 14});
    bind("shared_down", "ffn_down_shexp.weight",
         {experts.shared_feed_forward_width, E}, {2, 8, 12, 13, 14});
    // The shared router emits one logit. A one-row F32 matrix has the
    // same layout as the vector consumed by the router.
    const auto *shared_router = FindTensor(
        catalog, "blk." + std::to_string(i) + ".ffn_gate_inp_shexp.weight");
    if (shared_router && shared_router->rank == 2)
      bind("shared_router", "ffn_gate_inp_shexp.weight", {E, 1}, {0});
    else
      bind("shared_router", "ffn_gate_inp_shexp.weight", {E}, {0});
    for (const auto *branch : {"attn", "ffn"}) {
      const auto stem = std::string("hc_") + branch;
      bind((stem + "_norm").c_str(), (stem + "_norm.weight").c_str(), {R}, {0});
      const auto down_inject = stem + "_down_inject";
      const auto merged_name =
          "blk." + std::to_string(i) + "." + down_inject + ".weight";
      if (FindTensor(catalog, merged_name))
        bind(down_inject.c_str(), (down_inject + ".weight").c_str(),
             {R, rank + f.residual_streams}, {2, 8, 12, 13, 14, 30});
      else {
        bind((stem + "_down").c_str(), (stem + "_down.weight").c_str(),
             {R, rank}, {2, 8, 12, 13, 14, 30});
        bind((stem + "_inject").c_str(), (stem + "_inject.weight").c_str(),
             {R, f.residual_streams}, {0});
      }
      bind((stem + "_up").c_str(), (stem + "_up.weight").c_str(), {rank, R},
           {2, 8, 12, 13, 14, 30});
    }
    const auto has = [&](const char *suffix) {
      return FindTensor(catalog, "blk." + std::to_string(i) + "." + suffix);
    };
    if (sparse) {
      const auto Q = Product(qh, m.key_head_width),
                 K = Product(kh, m.key_head_width);
      bind("query", "attn_q.weight", {E, Product(2, Q)},
           {2, 8, 12, 13, 14, 23, 30});
      bind("key", "attn_k.weight", {E, K}, {2, 8, 12, 13, 14, 23, 30});
      bind("value", "attn_v.weight", {E, K}, {2, 8, 12, 13, 14, 23, 30});
      bind("attention_output", "attn_output.weight", {Q, E},
           {2, 8, 12, 13, 14, 23, 30});
      bind("query_norm", "attn_q_norm.weight", {m.key_head_width}, {0});
      bind("key_norm", "attn_k_norm.weight", {m.key_head_width}, {0});
      bind("indexer_query", "indexer.q_proj.weight",
           {E, Product(f.indexer_heads, f.indexer_key_width)}, {8, 30});
      bind("indexer_key", "indexer.k_proj.weight", {E, f.indexer_key_width},
           {8, 30});
      bind("indexer_query_norm", "indexer.q_norm.weight", {f.indexer_key_width},
           {0});
      bind("indexer_key_norm", "indexer.k_norm.weight", {f.indexer_key_width},
           {0});
    } else {
      if (has("attn_qkv_gate.weight"))
        bind("recurrent_qkv_gate", "attn_qkv_gate.weight",
             {E, conv_width + s.inner_width}, {8, 12, 13, 14, 23, 30});
      else {
        bind("recurrent_qkv", "attn_qkv.weight", {E, conv_width},
             {8, 12, 13, 14, 30});
        bind("recurrent_gate", "attn_gate.weight", {E, s.inner_width},
             {8, 12, 13, 14, 30});
      }
      bind("convolution", "ssm_conv1d.weight",
           {s.convolution_kernel, conv_width}, {0});
      bind("decay", "ssm_a", {s.value_heads}, {0});
      if (has("ssm_beta_alpha.weight"))
        bind("beta_alpha", "ssm_beta_alpha.weight",
             {E, Product(2, s.value_heads)}, {0, 8, 12, 13, 30});
      else {
        bind("alpha", "ssm_alpha.weight", {E, s.value_heads}, {0});
        bind("beta", "ssm_beta.weight", {E, s.value_heads}, {0});
      }
      bind("dt_bias", "ssm_dt.bias", {s.value_heads}, {0});
      bind("recurrent_norm", "ssm_norm.weight", {s.state_width}, {0});
      bind("recurrent_output", "ssm_out.weight", {s.inner_width, E},
           {8, 12, 13, 14, 23, 30});
    }
    if (std::binary_search(f.ple_layers.begin(), f.ple_layers.end(), i)) {
      bind("ple_key", "ple_key.weight", {E, R}, {8, 12, 13, 14, 30});
      bind("ple_value", "ple_value.weight", {E, E}, {8, 12, 13, 14, 30});
      bind("ple_norm_conv", "ple_norm_conv.weight", {R}, {0});
      bind("ple_norm_key", "ple_norm_key.weight", {R}, {0});
      bind("ple_norm_query", "ple_norm_query.weight", {R}, {0});
      bind("ple_convolution", "ple_conv1d.weight", {f.ple_convolution, R},
           {0, 1, 30});
    }
    if (predictor) {
      bind("nextn_projection", "nextn.eh_proj.weight", {Product(2, E), E},
           {2, 8, 12, 13, 14, 30});
      bind("nextn_embedding_norm", "nextn.enorm.weight", {E}, {0});
      bind("nextn_head_down", "nextn.hc_head_down.weight", {R, rank},
           {2, 8, 12, 13, 14, 30});
      bind("nextn_head_norm", "nextn.hc_head_norm.weight", {R}, {0});
      bind("nextn_head_up", "nextn.hc_head_up.weight", {rank, R},
           {2, 8, 12, 13, 14, 30});
      bind("nextn_hidden_norm", "nextn.hnorm.weight", {R}, {0});
      f.next_token_predictor = std::move(d);
    } else {
      m.layers.push_back(std::move(d));
    }
  }
  if (b.seen.size() != catalog.tensors.size())
    l.Fail("unbound qwen4exp tensor");
  m.qwen4exp = std::move(f);
  return m;
}
} // namespace
bool ReadQwen4ExpDescriptor(const GgufCatalog &catalog, ModelDescriptor *out,
                            std::string *error) {
  if (!out || !error)
    return false;
  try {
    auto result = Read(catalog);
    *out = std::move(result);
    error->clear();
    return true;
  } catch (const std::exception &e) {
    *error = e.what();
    return false;
  }
}
bool ResolveQwen4ExpVocabulary(FILE *file, const GgufCatalog &catalog,
                               ModelDescriptor *out, std::string *error) {
  if (!file || !out || !error)
    return false;
  try {
    Loader l{catalog, "qwen4exp."};
    const auto *types = FindMetadata(catalog, "tokenizer.ggml.token_type");
    if (out->family != "qwen4exp" || !out->qwen4exp || !out->vocabulary_size ||
        !types || types->source_type != 9 || types->element_type != 5 ||
        !types->int32_array || types->element_count != out->vocabulary_size)
      l.Fail("missing/mismatched qwen4exp token types");
    uint64_t logical = 0;
    bool padding = false;
    if (!VisitGgufInt32Array(
            file, *types->int32_array,
            [&](uint64_t id, int32_t type, std::string *why) {
              if (type < 0 || type > 6 || (padding && type != 5)) {
                *why = "invalid or noncontiguous token types";
                return false;
              }
              if (type == 5)
                padding = true;
              else
                logical = id + 1;
              return true;
            },
            error))
      return false;
    if (!logical)
      l.Fail("empty logical vocabulary");
    for (const auto *key :
         {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.padding_token_id",
          "tokenizer.ggml.eos_token_id"}) {
      if (FindMetadata(catalog, key)) {
        if (TokenId(l, key, out->vocabulary_size) >= logical)
          l.Fail("declared special ID is padding");
      } else {
        const bool bos = std::string_view(key) == "tokenizer.ggml.bos_token_id";
        if (!bos && std::string_view(key) == "tokenizer.ggml.padding_token_id")
          continue;
        const auto *flag =
            FindMetadata(catalog, bos ? "tokenizer.ggml.add_bos_token"
                                      : "tokenizer.ggml.add_eos_token");
        const auto *enabled = flag ? std::get_if<bool>(&flag->scalar) : nullptr;
        if ((enabled && *enabled) || (bos && !enabled))
          l.Fail(std::string("missing token ID: ") + key);
      }
    }
    if (out->qwen4exp->ple_reset_id >= logical ||
        out->qwen4exp->ple_image_id >= logical)
      l.Fail("PLE special ID is padding");
    auto result = *out;
    result.qwen4exp->logical_vocabulary_size = logical;
    *out = std::move(result);
    error->clear();
    return true;
  } catch (const std::exception &e) {
    *error = e.what();
    return false;
  }
}
} // namespace hrx::model
