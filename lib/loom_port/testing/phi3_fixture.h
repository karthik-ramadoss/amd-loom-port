// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_PHI3_FIXTURE_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_PHI3_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <algorithm>
#include <map>
namespace hrx::loom_port::testing {
inline model::ModelDescriptor
Phi3ModelFacts(size_t layers = 2, uint64_t hidden = 3072, uint64_t ffn = 8192,
               uint64_t qh = 24, uint64_t kh = 8, uint64_t vocabulary = 200064,
               uint64_t head = 128) {
  model::ModelDescriptor m;
  m.family = "phi3";
  m.name = "Phi3 short-factor fixture";
  m.embedding_width = hidden;
  m.vocabulary_size = vocabulary;
  m.training_context = 131072;
  m.key_head_width = m.value_head_width = head;
  m.rms_epsilon = 1e-5;
  m.rope.width = 96;
  m.rope.base = 10000;
  m.rope.original_context = 4096;
  m.rope.scaling_kind = "longrope";
  m.rope.longrope_amplitude = 1.190238118171692f;
  m.output_tied_to_embedding = true;
  uint64_t next = 4096;
  auto tensor = [&](std::string role, std::string name, uint32_t tag,
                    uint64_t in, uint64_t out = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = out == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(in), int64_t(out), 1, 1};
    t.storage_type = tag;
    // Independent physical block constants; no producer extent helper.
    t.byte_size = tag == 0 ? in * out * 4
                           : in * out / 256 *
                                 (tag == 12   ? 144
                                  : tag == 13 ? 176
                                              : 210);
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    return model::TensorBinding{std::move(role), std::move(t)};
  };
  m.globals.push_back(
      tensor("token_embedding", "token_embd.weight", 14, hidden, vocabulary));
  m.globals.push_back(tensor("output_norm", "output_norm.weight", 0, hidden));
  auto output = m.globals.front();
  output.role = "output";
  m.globals.push_back(output);
  m.globals.push_back(
      tensor("rope_factors_short", "rope_factors_short.weight", 0, 48));
  m.globals.push_back(
      tensor("rope_factors_long", "rope_factors_long.weight", 0, 48));
  for (uint32_t i = 0; i < layers; ++i) {
    model::LayerDescriptor l;
    l.index = i;
    l.attention_ordinal = i;
    l.feed_forward_width = ffn;
    l.query_heads = qh;
    l.kv_heads = kh;
    l.rope_base = 10000;
    l.attention_window = 262144;
    const auto prefix = "blk." + std::to_string(i) + ".";
    l.tensors = {
        tensor("input_norm", prefix + "attn_norm.weight", 0, hidden),
        tensor("post_norm", prefix + "ffn_norm.weight", 0, hidden),
        tensor("qkv", prefix + "attn_qkv.weight", 13, hidden,
               (qh + 2 * kh) * head),
        tensor("attention_output", prefix + "attn_output.weight", 12, qh * head,
               hidden),
        tensor("gate_up", prefix + "ffn_up.weight", 12, hidden, 2 * ffn),
        tensor("ffn_down", prefix + "ffn_down.weight", i % 2 ? 12 : 14, ffn,
               hidden)};
    m.layers.push_back(std::move(l));
  }
  return m;
}
inline model::GgufCatalog Phi3Catalog(uint64_t original_context = 4096) {
  const auto m = Phi3ModelFacts();
  model::GgufCatalog c;
  c.architecture = m.family;
  c.name = m.name;
  auto integer = [&](std::string key, uint64_t value) {
    c.metadata.push_back({"phi3." + key, 4, value});
  };
  integer("block_count", m.layers.size());
  integer("embedding_length", 3072);
  integer("vocab_size", 200064);
  integer("context_length", 131072);
  integer("feed_forward_length", 8192);
  integer("attention.head_count", 24);
  integer("attention.head_count_kv", 8);
  integer("rope.dimension_count", 96);
  integer("rope.scaling.original_context_length", original_context);
  integer("attention.sliding_window", 262144);
  c.metadata.push_back({"phi3.rope.freq_base", 12, 10000.0});
  c.metadata.push_back({"phi3.attention.layer_norm_rms_epsilon", 12, 1e-5});
  c.metadata.push_back(
      {"phi3.rope.scaling.attn_factor", 12, double(m.rope.longrope_amplitude)});
  std::map<std::string, model::TensorRecord> unique;
  for (const auto &binding : m.globals)
    unique.emplace(binding.tensor.name, binding.tensor);
  for (const auto &layer : m.layers)
    for (const auto &binding : layer.tensors)
      unique.emplace(binding.tensor.name, binding.tensor);
  for (const auto &[name, tensor] : unique)
    c.tensors.push_back(tensor);
  return c;
}
inline model::GgufCatalog Phi3CatalogWithoutAmplitude(bool full_width = false) {
  auto c = Phi3Catalog();
  c.metadata.erase(std::remove_if(c.metadata.begin(), c.metadata.end(),
                                  [](const auto &kv) {
                                    return kv.key ==
                                           "phi3.rope.scaling.attn_factor";
                                  }),
                   c.metadata.end());
  if (full_width) {
    for (auto &field : c.metadata)
      if (field.key == "phi3.rope.dimension_count")
        field.scalar = uint64_t(128);
    c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                   [](const auto &t) {
                                     return t.name.find("rope_factors_") == 0;
                                   }),
                    c.tensors.end());
  }
  return c;
}
} // namespace hrx::loom_port::testing
#endif
