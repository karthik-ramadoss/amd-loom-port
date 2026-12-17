// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_TOOLS_MODEL_TESTING_INKLING2_FIXTURE_H_
#define LOOM_PORT_TOOLS_MODEL_TESTING_INKLING2_FIXTURE_H_
#include "tools/model/model_descriptor.h"
#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace hrx::model::testing {
// Geometry and tensor directory of the selected Unsloth Mainline_Support file.
// Synthetic offsets only; neither weights nor tokenizer content are embedded.
inline GgufCatalog
Inkling2Catalog(uint64_t logical_vocab = 200058, uint64_t padded_vocab = 201024,
                uint32_t nv_layers = 20, bool mixed_quant = false,
                bool mixed_experts = false, uint32_t mixed_gate_tag = 12) {
  GgufCatalog c;
  c.architecture = "inkling2_loop";
  c.name = "Inkling 2 Mini constructed directory";
  const std::string prefix = c.architecture + ".";
  for (const auto &v : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 24},
           {"embedding_length", 2304},
           {"context_length", 1048576},
           {"vocab_size", padded_vocab},
           {"vocab_size_unpadded", logical_vocab},
           {"feed_forward_length", 1152},
           {"expert_feed_forward_length", 1152},
           {"attention.head_count", 24},
           {"attention.head_count_kv", 8},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"attention.key_length_swa", 128},
           {"attention.value_length_swa", 128},
           {"rope.dimension_count", 0},
           {"attention.sliding_window", 1024},
           {"attention.relative_length", 16},
           {"attention.relative_extent", 1024},
           {"attention.log_scale_floor", 8192},
           {"shortconv.l_cache", 4},
           {"attn_res.block_size", 6},
           {"loop.start", 6},
           {"loop.end", 18},
           {"loop.count", 3},
           {"loop.gate_rank", 64},
           {"expert_count", 128},
           {"expert_used_count", 8}})
    c.metadata.push_back({prefix + v.first, 4, v.second});
  for (const auto &v : std::vector<std::pair<const char *, double>>{
           {"attention.layer_norm_rms_epsilon", 1e-6},
           {"attention.qk_clip", 22.627416610717773},
           {"attention.relative_clip", 8},
           {"attention.log_scale_alpha", .1},
           {"expert_weights_scale", 8},
           {"activation.situ_beta", 4},
           {"activation.situ_linear_beta", 25},
           {"final_logit_softcapping", 30}})
    c.metadata.push_back({prefix + v.first, 6, v.second});
  c.metadata.push_back({prefix + "loop.varying", 7, false});
  MetadataRecord pattern;
  pattern.key = prefix + "attention.sliding_window_pattern";
  pattern.source_type = 9;
  pattern.element_type = 7;
  pattern.element_count = 24;
  for (int i = 0; i < 24; ++i)
    pattern.elements.push_back(bool(i % 6 != 5));
  c.metadata.push_back(pattern);
  uint64_t next = 4096;
  auto tensor = [&](const std::string &name, uint32_t tag,
                    std::initializer_list<uint64_t> dims) {
    TensorRecord t;
    t.name = name;
    t.rank = dims.size();
    t.storage_type = tag;
    t.normalized_extents = {1, 1, 1, 1};
    uint64_t rows = 1;
    size_t i = 0;
    for (auto d : dims) {
      t.normalized_extents[i++] = d;
      if (i > 1)
        rows *= d;
    }
    if (!EncodedTensorByteSize(tag, *dims.begin(), rows, &t.byte_size))
      std::abort();
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(std::move(t));
  };
  tensor("token_embd.weight", mixed_quant ? 12 : 8, {2304, padded_vocab});
  tensor("token_embd_norm.weight", 0, {2304});
  tensor("output.weight", mixed_quant ? 14 : 8, {2304, padded_vocab});
  tensor("output_norm.weight", 0, {2304});
  tensor("output_res_query.weight", 0, {2304});
  for (int i = 0; i < 24; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    for (const auto *name : {"attn_q", "attn_gate"})
      tensor(p + name + ".weight", mixed_quant ? 12 : 8, {2304, 3072});
    for (const auto *name : {"attn_k", "attn_v"})
      tensor(p + name + ".weight",
             mixed_quant
                 ? (std::string_view(name) == "attn_v" && i % 2 ? 14 : 12)
                 : 8,
             {2304, 1024});
    tensor(p + "attn_output.weight", 8, {3072, 2304});
    tensor(p + "attn_q_clip.weight", 0, {128, 24});
    tensor(p + "attn_rel.weight", mixed_quant ? 12 : 8, {2304, 384});
    tensor(p + "attn_rel_bias.weight", 0, {16, 1024});
    tensor(p + "attn_rel_clip.weight", 0, {16, 24});
    tensor(p + "attn_sink_proj.weight", mixed_quant ? 12 : 30, {2304, 24});
    for (const auto *name : {"attn_k_conv", "attn_v_conv"})
      tensor(p + name + ".weight", 0, {4, 1024});
    for (const auto *name : {"attn_post_conv", "ffn_post_conv"})
      tensor(p + name + ".weight", 0, {4, 2304});
    if (i % 6 == 5) {
      for (const auto *name :
           {"attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"})
        tensor(p + name + ".weight", 0, {2304});
      for (const auto *name : {"attn_k_conv_proj", "attn_v_conv_proj"})
        tensor(p + name + ".weight", mixed_quant ? 12 : 30, {2304, 32});
      tensor(p + "attn_res_query.weight", 0, {2304, 3});
    } else {
      tensor(p + "attn_norm.weight", 0, {2304});
      if (i)
        tensor(p + "attn_res_query.weight", 0, {2304});
    }
    tensor(p + "ffn_norm.weight", 0, {2304});
    tensor(p + "ffn_res_query.weight", 0, {2304});
    tensor(p + "ffn_gate_inp.weight", 0, {2304, 128});
    tensor(p + "exp_probs_b.bias", 0, {128});
    const auto paired_tag = uint32_t(i) < nv_layers ? 40u : 8u;
    tensor(p + "ffn_gate_up_exps.weight",
           mixed_experts ? mixed_gate_tag : paired_tag, {2304, 2304, 128});
    tensor(p + "ffn_down_exps.weight",
           mixed_experts ? (i % 2 ? 6 : 8) : paired_tag, {1152, 2304, 128});
    if (!mixed_experts && paired_tag == 40) {
      tensor(p + "ffn_gate_up_exps.scale", 0, {128});
      tensor(p + "ffn_down_exps.scale", 0, {128});
    }
    if (i >= 6 && i < 18) {
      tensor(p + "loop_msg_query.weight", 0, {2304, 4});
      for (const char *kind : {"q", "k", "v", "ffn"}) {
        const auto ctrl = p + "loop_" + kind + "_ctrl_";
        tensor(ctrl + "down.weight", 0, {4608, 64});
        tensor(ctrl + "gain.weight", 0, {64, 2304});
        tensor(ctrl + "forget.weight", 0, {64, 2304});
      }
    }
  }
  return c;
}
inline GgufCatalog LegacyInkling2Catalog() {
  auto c = Inkling2Catalog(200058, 201024, 0, true, true);
  c.architecture = "inkling2";
  for (auto &field : c.metadata) {
    const auto key =
        field.key.substr(std::string_view("inkling2_loop.").size());
    field.key = "inkling2." + key;
    if (key == "block_count")
      field.scalar = uint64_t{48};
    else if (key == "loop.start")
      field.key = "inkling2.loop.core_start";
    else if (key == "loop.end")
      field.key = "inkling2.loop.core_end";
    else if (key == "loop.count")
      field.key = "inkling2.num_loops";
    else if (key == "attention.sliding_window_pattern") {
      const auto physical = field.elements;
      for (size_t repeat = 0; repeat < 2; ++repeat)
        field.elements.insert(field.elements.end() - 6, physical.begin() + 6,
                              physical.begin() + 18);
      field.element_count = field.elements.size();
    }
  }
  c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                 [](const auto &t) {
                                   return t.name.find(".loop_msg_query.") !=
                                          std::string::npos;
                                 }),
                  c.tensors.end());
  for (auto &tensor : c.tensors)
    for (const auto &[canonical, legacy] :
         {std::pair<std::string_view, std::string_view>{".loop_q_ctrl_",
                                                        ".loop_attn_"},
          {".loop_k_ctrl_", ".loop_k_"},
          {".loop_v_ctrl_", ".loop_v_"},
          {".loop_ffn_ctrl_", ".loop_mlp_"}}) {
      const auto pos = tensor.name.find(canonical);
      if (pos != std::string::npos)
        tensor.name.replace(pos, canonical.size(), legacy);
    }
  uint64_t next = c.tensors.back().absolute_offset + c.tensors.back().byte_size;
  for (const auto *name :
       {"loop_res_query.weight", "loop_kv_res_query.weight"}) {
    TensorRecord tensor;
    tensor.name = name;
    tensor.rank = 2;
    tensor.normalized_extents = {2304, 24, 1, 1};
    tensor.absolute_offset = next;
    tensor.byte_size = 2304 * 24 * sizeof(float);
    next += tensor.byte_size;
    c.tensors.push_back(tensor);
  }
  c.file_size = next;
  return c;
}
} // namespace hrx::model::testing
#endif
