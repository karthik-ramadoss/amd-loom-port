// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_LAGUNA_FIXTURE_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_LAGUNA_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
namespace hrx::loom_port::testing::laguna {
inline model::GgufCatalog
Catalog(uint32_t layers = 5, uint32_t global_heads = 48,
        uint32_t local_heads = 64, uint32_t window = 512,
        bool alternate_formats = false, uint32_t leading = 1,
        uint32_t dense_width = 8192, uint32_t shared_width = 512,
        uint32_t fanout = 8) {
  model::GgufCatalog c;
  c.architecture = "laguna";
  c.name = "Laguna header fixture";
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", layers},
           {"context_length", 262144},
           {"embedding_length", 2048},
           {"feed_forward_length", dense_width},
           {"attention.head_count_kv", 8},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"expert_count", 256},
           {"expert_used_count", fanout},
           {"expert_feed_forward_length", 512},
           {"expert_shared_feed_forward_length", shared_width},
           {"expert_gating_func", 2},
           {"leading_dense_block_count", leading},
           {"attention.sliding_window", window},
           {"rope.dimension_count", 64},
           {"rope.dimension_count_swa", 128},
           {"rope.scaling.original_context_length", 8192}})
    c.metadata.push_back({std::string("laguna.") + key, 4, value});
  for (auto [key, value] : std::vector<std::pair<const char *, double>>{
           {"rope.freq_base", 500000},
           {"rope.freq_base_swa", 10000},
           {"rope.scaling.factor", 32},
           {"rope.scaling.yarn_attn_factor", 1.3465735912322998},
           {"rope.scaling.yarn_beta_fast", 64},
           {"rope.scaling.yarn_beta_slow", 1},
           {"expert_weights_scale", 2.5},
           {"attention.layer_norm_rms_epsilon", double(float(1e-6))}})
    c.metadata.push_back({std::string("laguna.") + key, 6, value});
  c.metadata.push_back({"laguna.rope.scaling.type", 8, std::string("yarn")});
  c.metadata.push_back({"laguna.expert_weights_norm", 7, true});
  model::MetadataRecord heads;
  heads.key = "laguna.attention.head_count";
  heads.source_type = 9;
  heads.element_type = 4;
  heads.element_count = layers;
  for (uint32_t i = 0; i < layers; ++i)
    heads.elements.push_back(uint64_t(i % 4 ? local_heads : global_heads));
  c.metadata.push_back(heads);
  model::MetadataRecord vocab;
  vocab.key = "tokenizer.ggml.tokens";
  vocab.source_type = 9;
  vocab.element_type = 8;
  vocab.element_count = 100352;
  vocab.elements_omitted = true;
  c.metadata.push_back(vocab);
  uint64_t next = 4096;
  const auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                          uint64_t b = 1, uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.storage_type = tag;
    t.rank = x != 1 ? 3 : b != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(x), 1};
    // Independent on-disk block facts; do not call the producer's byte-size
    // helper.
    uint64_t block = 1, bytes = 4;
    switch (tag) {
    case 0:
      break;
    case 6:
      block = 32;
      bytes = 22;
      break;
    case 8:
      block = 32;
      bytes = 34;
      break;
    case 12:
      block = 256;
      bytes = 144;
      break;
    case 13:
      block = 256;
      bytes = 176;
      break;
    case 14:
      block = 256;
      bytes = 210;
      break;
    default:
      std::abort();
    }
    if (a % block)
      std::abort();
    t.byte_size = a / block * bytes * b * x;
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 12, 2048, 100352);
  tensor("output.weight", 14, 2048, 100352);
  tensor("output_norm.weight", 0, 2048);
  for (uint32_t i = 0; i < layers; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    const uint64_t qh = i % 4 ? local_heads : global_heads, q = qh * 128;
    tensor(p + "attn_norm.weight", 0, 2048);
    tensor(p + "ffn_norm.weight", 0, 2048);
    tensor(p + "attn_q_norm.weight", 0, 128);
    tensor(p + "attn_k_norm.weight", 0, 128);
    tensor(p + "attn_q.weight", alternate_formats ? 12 : 8, 2048, q);
    tensor(p + "attn_k.weight", 8, 2048, 1024);
    tensor(p + "attn_v.weight", 8, 2048, 1024);
    tensor(p + "attn_output.weight", alternate_formats ? 8 : 14, q, 2048);
    tensor(p + "attn_gate.weight", alternate_formats ? 6 : 8, 2048, qh);
    if (i < leading) {
      tensor(p + "ffn_gate.weight", alternate_formats ? 8 : 12, 2048,
             dense_width);
      tensor(p + "ffn_up.weight", 12, 2048, dense_width);
      tensor(p + "ffn_down.weight", 12, dense_width, 2048);
      continue;
    }
    tensor(p + "ffn_gate_inp.weight", 0, 2048, 256);
    tensor(p + "exp_probs_b.bias", 0, 256);
    tensor(p + "ffn_gate_exps.weight", alternate_formats ? 13 : 12, 2048, 512,
           256);
    tensor(p + "ffn_up_exps.weight", 12, 2048, 512, 256);
    tensor(p + "ffn_down_exps.weight", 12, 512, 2048, 256);
    tensor(p + "ffn_gate_shexp.weight", alternate_formats ? 12 : 8, 2048,
           shared_width);
    tensor(p + "ffn_up_shexp.weight", 8, 2048, shared_width);
    tensor(p + "ffn_down_shexp.weight", 8, shared_width, 2048);
  }
  return c;
}
} // namespace hrx::loom_port::testing::laguna
#endif
