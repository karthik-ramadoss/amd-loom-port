// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_QWEN_ROUTED_GDN_FIXTURE_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_QWEN_ROUTED_GDN_FIXTURE_H_

#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"

namespace hrx::loom_port::testing {
inline model::GgufCatalog QwenRoutedGdnCatalog(uint64_t E = 2048,
                                               uint64_t F = 0, uint64_t L = 0,
                                               uint32_t down_tag = 12,
                                               uint32_t shared_down_tag = 8,
                                               bool grouped = false) {
  if (!F)
    F = E == 3072 ? 1024 : 512;
  if (!L)
    L = E == 3072 ? 48 : 40;
  const uint64_t Q = E == 3072 ? 32 : 16;
  const uint64_t G = E == 3072 ? 64 : 32;
  const uint64_t W = G * 128, QKV = 4096 + W;
  model::GgufCatalog c;
  c.architecture = grouped ? "qwen3next" : "qwen35moe";
  const uint64_t X = grouped ? 512 : 256;
  auto integer = [&](const char *key, uint64_t value) {
    c.metadata.push_back({c.architecture + "." + key, 4, value});
  };
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", L},
           {"embedding_length", E},
           {"context_length", 262144},
           {"vocab_size", 248320},
           {"attention.head_count", Q},
           {"attention.head_count_kv", 2},
           {"attention.key_length", 256},
           {"attention.value_length", 256},
           {"expert_count", X},
           {"expert_used_count", grouped ? 10 : 8},
           {"expert_feed_forward_length", F},
           {"expert_shared_feed_forward_length", F},
           {"ssm.conv_kernel", 4},
           {"ssm.inner_size", W},
           {"ssm.state_size", 128},
           {"ssm.group_count", 16},
           {"ssm.time_step_rank", G},
           {"rope.dimension_count", 64}})
    integer(key, value);
  c.metadata.push_back(
      {c.architecture + ".attention.layer_norm_rms_epsilon", 6, 1e-6});
  c.metadata.push_back({c.architecture + ".rope.freq_base", 6, 1e7});
  model::MetadataRecord sections;
  sections.key = c.architecture + ".rope.dimension_sections";
  sections.source_type = 9;
  sections.element_type = 4;
  sections.element_count = 4;
  for (uint64_t v : {11, 11, 10, 0})
    sections.elements.push_back(v);
  if (!grouped)
    c.metadata.push_back(sections);
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t k, uint64_t n = 1,
                    uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = x != 1 ? 3 : n != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(k), int64_t(n), int64_t(x), 1};
    t.storage_type = tag;
    t.byte_size = tag == 0   ? k * n * x * 4
                  : tag == 8 ? k / 32 * n * x * 34
                             : k / 256 * n * x * (tag == 14 ? 210 : 144);
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 12, E, 248320);
  tensor("output.weight", 8, E, 248320);
  tensor("output_norm.weight", 0, E);
  for (unsigned i = 0; i < L; ++i) {
    auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, E);
    tensor(p + "post_attention_norm.weight", 0, E);
    tensor(p + "ffn_gate_inp.weight", 0, E, X);
    tensor(p + "ffn_gate_exps.weight", 12, E, F, X);
    tensor(p + "ffn_up_exps.weight", 12, E, F, X);
    tensor(p + "ffn_down_exps.weight", down_tag, F, E, X);
    tensor(p + "ffn_gate_shexp.weight", 8, E, F);
    tensor(p + "ffn_up_shexp.weight", 8, E, F);
    tensor(p + "ffn_down_shexp.weight", shared_down_tag, F, E);
    tensor(p + "ffn_gate_inp_shexp.weight", grouped ? 1 : 0, E);
    if ((i + 1) % 4) {
      if (grouped) {
        tensor(p + "ssm_in.weight", 8, E, QKV + W);
      } else {
        tensor(p + "attn_qkv.weight", 8, E, QKV);
        tensor(p + "attn_gate.weight", 8, E, W);
      }
      tensor(p + "ssm_conv1d.weight", 0, 4, QKV);
      tensor(p + "ssm_dt.bias", 0, G);
      tensor(p + "ssm_a", 0, G);
      if (grouped) {
        tensor(p + "ssm_ba.weight", 8, E, 2 * G);
      } else {
        tensor(p + "ssm_alpha.weight", 8, E, G);
        tensor(p + "ssm_beta.weight", 8, E, G);
      }
      tensor(p + "ssm_norm.weight", 0, 128);
      tensor(p + "ssm_out.weight", 8, W, E);
    } else {
      tensor(p + "attn_q.weight", 8, E, 2 * Q * 256);
      tensor(p + "attn_k.weight", 8, E, 512);
      tensor(p + "attn_v.weight", 8, E, 512);
      tensor(p + "attn_output.weight", 8, Q * 256, E);
      tensor(p + "attn_q_norm.weight", 0, 256);
      tensor(p + "attn_k_norm.weight", 0, 256);
    }
  }
  return c;
}
inline void RelayoutQwenRoutedGdn(model::GgufCatalog &c) {
  uint64_t next = 4096;
  for (auto &t : c.tensors) {
    // Some rejection fixtures deliberately have a non-aligned row. Size the
    // whole tensor here so admission can diagnose its invalid row geometry.
    const auto elements = uint64_t(t.normalized_extents[0]) *
                          t.normalized_extents[1] * t.normalized_extents[2];
    ASSERT_TRUE(model::EncodedTensorByteSize(t.storage_type, elements, 1,
                                             &t.byte_size));
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
  }
  c.file_size = next;
}

} // namespace hrx::loom_port::testing
#endif
