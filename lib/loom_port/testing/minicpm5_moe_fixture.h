// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_MINICPM5_MOE_FIXTURE_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_MINICPM5_MOE_FIXTURE_H_

#include "tools/model/model_descriptor.h"
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace hrx::loom_port::testing::minicpm5_moe {
inline model::GgufCatalog Catalog() {
  model::GgufCatalog c;
  c.architecture = "minicpm5_moe";
  c.name = "MiniCPM5 MoE header fixture";
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 2},
           {"embedding_length", 2048},
           {"context_length", 524288},
           {"feed_forward_length", 8192},
           {"attention.head_count", 32},
           {"attention.head_count_kv", 2},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"expert_count", 160},
           {"expert_used_count", 16},
           {"expert_feed_forward_length", 512},
           {"expert_shared_count", 1},
           {"leading_dense_block_count", 1},
           {"expert_gating_func", 2}})
    c.metadata.push_back({std::string("minicpm5_moe.") + key, 4, value});
  c.metadata.push_back({"minicpm5_moe.rope.freq_base", 6, 5e6});
  c.metadata.push_back(
      {"minicpm5_moe.attention.layer_norm_rms_epsilon", 6, 1e-6});
  c.metadata.push_back(
      {"minicpm5_moe.expert_weights_scale", 6, 3.6600000858306885});
  c.metadata.push_back({"minicpm5_moe.expert_weights_norm", 7, true});
  model::MetadataRecord vocabulary;
  vocabulary.key = "tokenizer.ggml.tokens";
  vocabulary.source_type = 9;
  vocabulary.element_type = 8;
  vocabulary.element_count = 73448;
  vocabulary.elements_omitted = true;
  c.metadata.push_back(vocabulary);
  uint64_t next = 4096;
  const auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                          uint64_t b = 1, uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = x != 1 ? 3 : b != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(x), 1};
    t.storage_type = tag;
    if (!model::EncodedTensorByteSize(tag, a, b * x, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(std::move(t));
  };
  tensor("token_embd.weight", 12, 2048, 73448);
  tensor("output.weight", 14, 2048, 73448);
  tensor("output_norm.weight", 0, 2048);
  for (uint32_t i = 0; i < 2; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2048);
    tensor(p + "ffn_norm.weight", 0, 2048);
    tensor(p + "attn_q.weight", 12, 2048, 4096);
    tensor(p + "attn_k.weight", 12, 2048, 256);
    tensor(p + "attn_v.weight", 14, 2048, 256);
    tensor(p + "attn_output.weight", 12, 4096, 2048);
    tensor(p + "attn_gate.weight", 12, 2048, 4096);
    if (!i) {
      tensor(p + "ffn_gate.weight", 12, 2048, 8192);
      tensor(p + "ffn_up.weight", 12, 2048, 8192);
      tensor(p + "ffn_down.weight", 14, 8192, 2048);
      continue;
    }
    tensor(p + "ffn_gate_inp.weight", 0, 2048, 160);
    tensor(p + "exp_probs_b.bias", 0, 160);
    tensor(p + "ffn_gate_exps.weight", 12, 2048, 512, 160);
    tensor(p + "ffn_up_exps.weight", 12, 2048, 512, 160);
    tensor(p + "ffn_down_exps.weight", 14, 512, 2048, 160);
    tensor(p + "ffn_gate_shexp.weight", 12, 2048, 512);
    tensor(p + "ffn_up_shexp.weight", 12, 2048, 512);
    tensor(p + "ffn_down_shexp.weight", 14, 512, 2048);
  }
  return c;
}
} // namespace hrx::loom_port::testing::minicpm5_moe
#endif
