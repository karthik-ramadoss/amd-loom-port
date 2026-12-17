// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_QWEN3_FIXTURE_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_QWEN3_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <algorithm>
#include <cstdlib>
namespace hrx::loom_port::testing {
inline model::ModelDescriptor
Qwen3ModelFacts(uint64_t hidden = 1024, uint32_t layers = 2, bool tied = true,
                uint64_t query_heads = 16, uint64_t kv_heads = 8,
                uint64_t feed_forward = 3072, uint64_t head_width = 128) {
  model::ModelDescriptor m;
  m.family = "qwen3";
  m.name = "Qwen3 configuration fixture";
  m.embedding_width = hidden;
  m.vocabulary_size = 151936;
  m.training_context = 40960;
  m.key_head_width = m.value_head_width = m.rope.width = head_width;
  m.rms_epsilon = 1e-6;
  m.rope.base = 1000000;
  m.output_tied_to_embedding = tied;
  uint64_t next = 4096;
  auto tensor = [&](std::string role, std::string name, uint32_t tag,
                    uint64_t a, uint64_t b = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = b == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(a), int64_t(b), 1, 1};
    t.storage_type = tag;
    if (!model::EncodedTensorByteSize(tag, a, b, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    return model::TensorBinding{std::move(role), std::move(t)};
  };
  m.globals = {tensor("token_embedding", "token_embd.weight", 14, hidden,
                      m.vocabulary_size),
               tensor("output_norm", "output_norm.weight", 0, hidden)};
  auto output = m.globals.front();
  if (!tied)
    output = tensor("output", "output.weight", 14, hidden, m.vocabulary_size);
  output.role = "output";
  m.globals.push_back(std::move(output));
  for (uint32_t i = 0; i < layers; ++i) {
    model::LayerDescriptor l;
    l.index = i;
    l.attention_ordinal = i;
    l.feed_forward_width = feed_forward + (i % 2) * 256;
    l.query_heads = query_heads;
    l.kv_heads = kv_heads;
    l.rope_base = m.rope.base;
    const auto p = "blk." + std::to_string(i) + ".";
    l.tensors = {
        tensor("input_norm", p + "attn_norm.weight", 0, hidden),
        tensor("post_norm", p + "ffn_norm.weight", 0, hidden),
        tensor("query_norm", p + "attn_q_norm.weight", 0, head_width),
        tensor("key_norm", p + "attn_k_norm.weight", 0, head_width),
        tensor("query", p + "attn_q.weight", 12, hidden,
               query_heads * head_width),
        tensor("key", p + "attn_k.weight", 12, hidden, kv_heads * head_width),
        tensor("value", p + "attn_v.weight", 14, hidden, kv_heads * head_width),
        tensor("attention_output", p + "attn_output.weight", 12,
               query_heads * head_width, hidden),
        tensor("ffn_gate", p + "ffn_gate.weight", 12, hidden,
               l.feed_forward_width),
        tensor("ffn_up", p + "ffn_up.weight", 12, hidden, l.feed_forward_width),
        tensor("ffn_down", p + "ffn_down.weight", 14, l.feed_forward_width,
               hidden)};
    m.layers.push_back(std::move(l));
  }
  return m;
}

// Initial shape consumer's actual geometry and per-role format inventory.
inline model::ModelDescriptor Qwen3ShapeModelFacts() {
  auto m = Qwen3ModelFacts(1024, 28);
  m.rope.scaling_kind = "linear";
  m.rope.scaling_factor = 1;
  const std::vector<uint32_t> higher_precision_layers{
      0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27};
  for (auto &layer : m.layers) {
    layer.feed_forward_width = 3072;
    const bool higher = std::find(higher_precision_layers.begin(),
                                  higher_precision_layers.end(),
                                  layer.index) != higher_precision_layers.end();
    for (auto &binding : layer.tensors) {
      auto &tensor = binding.tensor;
      if (binding.role == "value" || binding.role == "ffn_down")
        tensor.storage_type = higher ? 14 : 12;
      if (binding.role == "ffn_gate" || binding.role == "ffn_up")
        tensor.normalized_extents[1] = 3072;
      if (binding.role == "ffn_down")
        tensor.normalized_extents[0] = 3072;
      if (!model::EncodedTensorByteSize(
              tensor.storage_type, tensor.normalized_extents[0],
              tensor.normalized_extents[1], &tensor.byte_size))
        std::abort();
    }
  }
  return m;
}
} // namespace hrx::loom_port::testing
#endif
