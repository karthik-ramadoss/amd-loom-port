// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_BAILINGMOE3_FIXTURE_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_BAILINGMOE3_FIXTURE_H_

#include "tools/model/gguf_catalog.h"

#include <map>
#include <string>
#include <vector>

namespace hrx::loom_port::testing {
inline model::GgufCatalog BailingMoe3Catalog(bool wide = false,
                                             uint32_t value_tag = 8) {
  constexpr uint64_t vocabulary = 256, heads = 4;
  const uint64_t hidden = wide ? 2048 : 512, ffn = wide ? 512 : 256;
  constexpr uint64_t kda_width = 64, channels = heads * kda_width;
  constexpr uint64_t taps = 3, rope = 32, original_qk = 96, value = 64;
  const uint64_t rank = value_tag == 17 ? 256 : 64;
  const uint64_t experts = wide ? 512 : 64;
  model::GgufCatalog catalog;
  catalog.architecture = "bailingmoe3";
  for (auto [key, value] : std::map<std::string, uint64_t>{
           {"block_count", 2},
           {"embedding_length", hidden},
           {"vocab_size", vocabulary},
           {"context_length", 1024},
           {"feed_forward_length", ffn},
           {"attention.head_count", heads},
           {"attention.key_length", rank + rope},
           {"attention.value_length", rank},
           {"attention.key_length_mla", original_qk},
           {"attention.value_length_mla", value},
           {"attention.kv_lora_rank", rank},
           {"rope.dimension_count", rope},
           {"ssm.conv_kernel", taps},
           {"kda.head_dim", kda_width},
           {"expert_count", experts},
           {"expert_used_count", 4},
           {"expert_group_count", 4},
           {"expert_group_used_count", 2},
           {"expert_feed_forward_length", ffn},
           {"expert_shared_count", 1},
           {"leading_dense_block_count", 1},
           {"expert_gating_func", 2}}) {
    catalog.metadata.push_back({"bailingmoe3." + key, 4, value});
  }
  const auto array = [&](std::string key, uint32_t type,
                         std::vector<model::MetadataScalar> values) {
    model::MetadataRecord field{"bailingmoe3." + key, 9};
    field.element_type = type;
    field.element_count = values.size();
    field.elements = std::move(values);
    catalog.metadata.push_back(std::move(field));
  };
  array("attention.head_count_kv", 4, {uint64_t{0}, uint64_t{1}});
  if (wide) {
    array("rope.dimension_sections", 4,
          {uint64_t{4}, uint64_t{6}, uint64_t{6}, uint64_t{0}});
    array("swiglu_clamp_exp", 6, {0.0, 1.25});
    array("swiglu_clamp_shexp", 6, {0.0, 1.75});
  }
  catalog.metadata.push_back(
      {"bailingmoe3.attention.layer_norm_rms_epsilon", 6, 1e-6});
  catalog.metadata.push_back({"bailingmoe3.kda.gate_lower_bound", 6, -5.0});
  catalog.metadata.push_back({"bailingmoe3.expert_weights_scale", 6, 2.5});
  catalog.metadata.push_back({"bailingmoe3.expert_weights_norm", 7, true});

  uint64_t offset = 4096;
  const auto tensor = [&](std::string name, uint32_t tag,
                          std::initializer_list<uint64_t> shape) {
    model::TensorRecord record;
    record.name = std::move(name);
    record.rank = shape.size();
    size_t axis = 0;
    uint64_t rows = 1;
    for (const auto extent : shape) {
      record.normalized_extents[axis] = extent;
      if (axis++)
        rows *= extent;
    }
    record.storage_type = tag;
    model::EncodedTensorByteSize(tag, *shape.begin(), rows, &record.byte_size);
    record.absolute_offset = offset;
    offset += (record.byte_size + 255) / 256 * 256;
    catalog.tensors.push_back(std::move(record));
  };
  tensor("token_embd.weight", 8, {hidden, vocabulary});
  tensor("output_norm.weight", 0, {hidden});
  for (int i = 0; i < 2; ++i) {
    const auto layer = "blk." + std::to_string(i) + ".";
    tensor(layer + "attn_norm.weight", 0, {hidden});
    tensor(layer + "ffn_norm.weight", 0, {hidden});
    tensor(layer + "attn_output.weight", 8, {channels, hidden});
    if (i == 0) {
      for (auto role : {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                        "ssm_f.weight", "ssm_g_a.weight"})
        tensor(layer + role, 8, {hidden, channels});
      tensor(layer + "ssm_beta.weight", 8, {hidden, heads});
      for (auto role : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight",
                        "ssm_conv1d_v.weight"})
        tensor(layer + role, 0, {taps, 1, channels});
      tensor(layer + "ssm_a", 0, {1, heads});
      tensor(layer + "ssm_dt.bias", 0, {channels});
      tensor(layer + "ssm_norm.weight", 0, {kda_width});
      tensor(layer + "ffn_gate.weight", 8, {hidden, ffn});
      tensor(layer + "ffn_up.weight", 8, {hidden, ffn});
      tensor(layer + "ffn_down.weight", 8, {ffn, hidden});
    } else {
      tensor(layer + "attn_q.weight", 8, {hidden, heads * original_qk});
      tensor(layer + "attn_kv_a_mqa.weight", 8, {hidden, rank + rope});
      tensor(layer + "attn_kv_a_norm.weight", 0, {rank});
      tensor(layer + "attn_k_b.weight", wide ? 20 : 6,
             {original_qk - rope, rank, heads});
      tensor(layer + "attn_v_b.weight", value_tag, {rank, value, heads});
      tensor(layer + "attn_gate.weight", 12, {hidden, heads});
      tensor(layer + "ffn_gate_inp.weight", 0, {hidden, experts});
      tensor(layer + "exp_probs_b.bias", 0, {experts});
      tensor(layer + "ffn_gate_exps.weight", 12, {hidden, ffn, experts});
      tensor(layer + "ffn_up_exps.weight", 12, {hidden, ffn, experts});
      tensor(layer + "ffn_down_exps.weight", 12, {ffn, hidden, experts});
      tensor(layer + "ffn_gate_shexp.weight", 8, {hidden, ffn});
      tensor(layer + "ffn_up_shexp.weight", 8, {hidden, ffn});
      tensor(layer + "ffn_down_shexp.weight", 8, {ffn, hidden});
    }
  }
  return catalog;
}
} // namespace hrx::loom_port::testing

#endif
