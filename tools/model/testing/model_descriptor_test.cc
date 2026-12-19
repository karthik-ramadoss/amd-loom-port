// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/model_descriptor.h"
#include "tools/model/tensor_names.h"
#include "tools/model/testing/f32_gguf_fixture.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
namespace hrx::model {
namespace {
void Scalar(GgufCatalog &c, const std::string &key, MetadataScalar value,
            uint32_t type = 4) {
  c.metadata.push_back({key, type, std::move(value)});
}
void Array(GgufCatalog &c, const std::string &key,
           std::vector<MetadataScalar> values, uint32_t type = 4) {
  MetadataRecord f;
  f.key = key;
  f.source_type = 9;
  f.element_type = type;
  f.element_count = values.size();
  f.elements = std::move(values);
  c.metadata.push_back(std::move(f));
}
void Tensor(GgufCatalog &c, const std::string &name,
            std::initializer_list<int64_t> shape) {
  TensorRecord t;
  t.name = name;
  std::copy(shape.begin(), shape.end(), t.normalized_extents.begin());
  t.storage_name = "f32";
  t.absolute_offset = 32;
  t.byte_size = 4;
  for (auto n : t.normalized_extents)
    t.byte_size *= n;
  c.tensors.push_back(t);
}
GgufCatalog Model(bool qwen = false, bool tie = false) {
  GgufCatalog c;
  c.architecture = qwen ? "qwen35" : "llama";
  c.name = "tiny structural fixture";
  const auto p = c.architecture + ".";
  for (const auto &item : std::vector<std::pair<std::string, uint64_t>>{
           {"block_count", 2},
           {"embedding_length", 8},
           {"context_length", 128},
           {"feed_forward_length", 16},
           {"attention.head_count", 2},
           {"attention.head_count_kv", 1},
           {"attention.key_length", 4},
           {"attention.value_length", 4},
           {"vocab_size", 16}})
    Scalar(c, p + item.first, item.second);
  Scalar(c, p + "attention.layer_norm_rms_epsilon", 1e-5, 6);
  Tensor(c, "token_embd.weight", {8, 16});
  Tensor(c, "output_norm.weight", {8});
  if (!tie)
    Tensor(c, "output.weight", {8, 16});
  if (qwen) {
    for (const auto &item : std::vector<std::pair<std::string, uint64_t>>{
             {"ssm.conv_kernel", 4},
             {"ssm.inner_size", 8},
             {"ssm.state_size", 4},
             {"ssm.group_count", 1},
             {"ssm.time_step_rank", 2}})
      Scalar(c, p + item.first, item.second);
    Array(c, p + "rope.dimension_sections",
          {uint64_t(1), uint64_t(1), uint64_t(0), uint64_t(0)});
    Array(c, p + "attention.recurrent_layers", {true, false}, 7);
  }
  for (int i = 0; i < 2; ++i) {
    auto b = "blk." + std::to_string(i) + ".";
    Tensor(c, b + "attn_norm.weight", {8});
    Tensor(c, b + (qwen ? "post_attention_norm.weight" : "ffn_norm.weight"),
           {8});
    Tensor(c, b + "ffn_gate.weight", {8, 16});
    Tensor(c, b + "ffn_up.weight", {8, 16});
    Tensor(c, b + "ffn_down.weight", {16, 8});
    if (qwen && i == 0) {
      Tensor(c, b + "attn_qkv.weight", {8, 16});
      Tensor(c, b + "attn_gate.weight", {8, 8});
      Tensor(c, b + "ssm_conv1d.weight", {4, 16});
      Tensor(c, b + "ssm_dt.bias", {2});
      Tensor(c, b + "ssm_a", {2});
      Tensor(c, b + "ssm_beta.weight", {8, 2});
      Tensor(c, b + "ssm_alpha.weight", {8, 2});
      Tensor(c, b + "ssm_norm.weight", {4});
      Tensor(c, b + "ssm_out.weight", {8, 8});
    } else {
      Tensor(c, b + "attn_q.weight", {8, qwen ? 16 : 8});
      Tensor(c, b + "attn_k.weight", {8, 4});
      Tensor(c, b + "attn_v.weight", {8, 4});
      Tensor(c, b + "attn_output.weight", {8, 8});
      if (qwen) {
        Tensor(c, b + "attn_q_norm.weight", {4});
        Tensor(c, b + "attn_k_norm.weight", {4});
      }
    }
  }
  return c;
}
TEST(ModelDescriptor, NemotronHAcceptsMixedAttentionSharedAndSsmStorage) {
  GgufCatalog c;
  c.architecture = "nemotron_h_moe";
  const auto prefix = c.architecture + ".";
  constexpr uint64_t E = 1024, W = 512, S = 256, F = 128, X = 32;
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", 3},
           {"embedding_length", E},
           {"context_length", 2048},
           {"vocab_size", 256},
           {"attention.head_count", 4},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"rope.dimension_count", 64},
           {"expert_used_count", 4},
           {"expert_count", X},
           {"expert_feed_forward_length", F},
           {"expert_shared_feed_forward_length", S},
           {"expert_shared_count", 1},
           {"ssm.conv_kernel", 4},
           {"ssm.state_size", 32},
           {"ssm.inner_size", W},
           {"ssm.group_count", 2},
           {"ssm.time_step_rank", 8}})
    Scalar(c, prefix + key, value);
  Array(c, prefix + "attention.head_count_kv",
        {uint64_t(0), uint64_t(0), uint64_t(2)});
  Array(c, prefix + "feed_forward_length", {uint64_t(0), F, uint64_t(0)});
  Scalar(c, prefix + "attention.layer_norm_rms_epsilon", 1e-5, 6);
  Scalar(c, prefix + "expert_weights_scale", 2.5, 6);
  Scalar(c, prefix + "expert_weights_norm", true, 7);

  auto tensor = [&](const char *name, uint32_t tag,
                    std::initializer_list<int64_t> shape) {
    Tensor(c, name, shape);
    auto &t = c.tensors.back();
    t.rank = shape.size();
    t.storage_type = tag;
    const auto k = *shape.begin();
    ASSERT_TRUE(
        EncodedTensorByteSize(tag, k, t.byte_size / (4 * k), &t.byte_size));
  };
  tensor("token_embd.weight", 6, {E, 256});
  tensor("output.weight", 8, {E, 256});
  tensor("output_norm.weight", 0, {E});
  tensor("blk.0.attn_norm.weight", 0, {E});
  tensor("blk.0.ssm_in.weight", 6, {E, 2 * W + 4 * 32 + 8});
  tensor("blk.0.ssm_conv1d.weight", 0, {4, W + 4 * 32});
  tensor("blk.0.ssm_conv1d.bias", 0, {W + 4 * 32});
  tensor("blk.0.ssm_dt.bias", 0, {8});
  tensor("blk.0.ssm_a", 0, {1, 8});
  tensor("blk.0.ssm_d", 0, {1, 8});
  tensor("blk.0.ssm_norm.weight", 0, {W / 2, 2});
  tensor("blk.0.ssm_out.weight", 14, {W, E});
  tensor("blk.1.attn_norm.weight", 0, {E});
  tensor("blk.1.ffn_gate_inp.weight", 0, {E, X});
  tensor("blk.1.exp_probs_b.bias", 0, {X});
  tensor("blk.1.ffn_up_exps.weight", 6, {E, F, X});
  tensor("blk.1.ffn_down_exps.weight", 7, {F, E, X});
  tensor("blk.1.ffn_up_shexp.weight", 6, {E, S});
  tensor("blk.1.ffn_down_shexp.weight", 8, {S, E});
  tensor("blk.2.attn_norm.weight", 0, {E});
  tensor("blk.2.attn_q.weight", 7, {E, 512});
  tensor("blk.2.attn_k.weight", 6, {E, 256});
  tensor("blk.2.attn_v.weight", 7, {E, 256});
  tensor("blk.2.attn_output.weight", 12, {512, E});

  ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &descriptor, &error)) << error;
  ASSERT_EQ(descriptor.layers.size(), 3u);
  EXPECT_EQ(descriptor.layers[0].kind, LayerKind::kMamba2);
  EXPECT_EQ(descriptor.layers[1].kind, LayerKind::kFeedForward);
  EXPECT_EQ(descriptor.layers[2].kind, LayerKind::kAttention);
}

MetadataRecord &Field(GgufCatalog &c, const std::string &suffix) {
  return *std::find_if(c.metadata.begin(), c.metadata.end(), [&](auto &f) {
    return f.key == c.architecture + "." + suffix;
  });
}
void Reject(const GgufCatalog &c, const std::string &message) {
  ModelDescriptor m;
  m.name = "unchanged";
  std::string error;
  EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
  EXPECT_EQ(m.name, "unchanged");
  EXPECT_NE(error.find(message), std::string::npos) << error;
}
TEST(ModelDescriptor, DenseGqaReadsGroupedNormAndXDRoPE) {
  const auto catalog_for = [](std::string family, bool tied) {
    auto catalog = Model(false, tied);
    catalog.architecture = std::move(family);
    for (auto &field : catalog.metadata)
      field.key.replace(0, 5, catalog.architecture);
    return catalog;
  };
  auto k2 = catalog_for("k2-horizon", false);
  Scalar(k2, "k2-horizon.attention.group_norm_groups", uint64_t{4});
  ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(k2, &descriptor, &error)) << error;
  EXPECT_EQ(descriptor.rms_norm_groups, 4u);
  EXPECT_FALSE(descriptor.output_tied_to_embedding);
  Field(k2, "attention.group_norm_groups").scalar = uint64_t{0};
  ASSERT_TRUE(LoadModelDescriptor(k2, &descriptor, &error)) << error;
  EXPECT_EQ(descriptor.rms_norm_groups, 1u);
  Field(k2, "attention.group_norm_groups").scalar = uint64_t{3};
  Reject(k2, "attention.group_norm_groups must divide embedding_length");

  auto hunyuan = catalog_for("hunyuan-dense", true);
  Scalar(hunyuan, "hunyuan-dense.rope.freq_base", 10000.0, 6);
  Scalar(hunyuan, "hunyuan-dense.rope.scaling.alpha", 2.0, 6);
  for (int layer = 0; layer < 2; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    Tensor(hunyuan, prefix + "attn_q_norm.weight", {4});
    Tensor(hunyuan, prefix + "attn_k_norm.weight", {4});
  }
  ASSERT_TRUE(LoadModelDescriptor(hunyuan, &descriptor, &error)) << error;
  EXPECT_EQ(descriptor.rope.base, 40000.0);
  EXPECT_TRUE(descriptor.output_tied_to_embedding);
}

TEST(ModelDescriptor, RepeatedStackRetainsPhysicalBindings) {
  auto catalog = Model();
  catalog.architecture = "nanbeige";
  for (auto &field : catalog.metadata)
    field.key.replace(0, 5, catalog.architecture);
  Scalar(catalog, "nanbeige.rope.freq_base", 10000.0, 6);
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
  ASSERT_TRUE(model.repeated_stack);
  EXPECT_EQ(model.repeated_stack->passes, 1u);
  EXPECT_TRUE(model.repeated_stack->normalize_between);

  Scalar(catalog, "nanbeige.num_loops", uint64_t{3});
  Scalar(catalog, "nanbeige.skip_loop_final_norm", true, 7);
  Scalar(catalog, "nanbeige.attention.scale", 0.125, 6);
  ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
  ASSERT_TRUE(model.repeated_stack);
  EXPECT_EQ(model.repeated_stack->passes, 3u);
  EXPECT_FALSE(model.repeated_stack->normalize_between);
  EXPECT_EQ(model.repeated_stack->attention_scale, 0.125);
  EXPECT_EQ(model.layers.size(), 2u);
  EXPECT_EQ(model.layers.back().attention_ordinal, 1u);
  EXPECT_FALSE(model.output_tied_to_embedding);

  Field(catalog, "num_loops").scalar = uint64_t{257};
  Reject(catalog, "exceeds the logical layer limit");
  Field(catalog, "num_loops").scalar = uint64_t{1};
  Field(catalog, "skip_loop_final_norm").scalar = uint64_t{1};
  Reject(catalog, "expected boolean metadata");
}

TEST(ModelDescriptor, Exaone4CouplesSlidingWindowAndRopeInTrunk) {
  auto c = Model();
  c.architecture = "exaone4";
  for (auto &field : c.metadata)
    field.key.replace(0, 5, "exaone4");
  Field(c, "block_count").scalar = uint64_t(65);
  Field(c, "attention.key_length").scalar = uint64_t(128);
  Field(c, "attention.value_length").scalar = uint64_t(128);
  Scalar(c, "exaone4.nextn_predict_layers", uint64_t(1));
  Scalar(c, "exaone4.rope.dimension_count", uint64_t(128));
  Scalar(c, "exaone4.rope.freq_base", 500000.0, 6);
  Scalar(c, "exaone4.rope.freq_base_swa", 10000.0, 6);
  c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                 [](const auto &t) {
                                   return t.name.compare(0, 4, "blk.") == 0;
                                 }),
                  c.tensors.end());
  for (int i = 0; i < 64; ++i) {
    const auto b = "blk." + std::to_string(i) + ".";
    for (const char *norm :
         {"attn_norm.weight", "ffn_norm.weight", "post_attention_norm.weight",
          "post_ffw_norm.weight"})
      Tensor(c, b + norm, {8});
    Tensor(c, b + "attn_q.weight", {8, 256});
    Tensor(c, b + "attn_k.weight", {8, 128});
    Tensor(c, b + "attn_v.weight", {8, 128});
    Tensor(c, b + "attn_output.weight", {256, 8});
    Tensor(c, b + "attn_q_norm.weight", {128});
    Tensor(c, b + "attn_k_norm.weight", {128});
    Tensor(c, b + "ffn_gate.weight", {8, 16});
    Tensor(c, b + "ffn_up.weight", {8, 16});
    Tensor(c, b + "ffn_down.weight", {16, 8});
  }
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 64u);
  for (const auto &layer : m.layers) {
    const bool local = layer.index % 4 != 3;
    EXPECT_EQ(layer.attention_window, local ? 4096u : 0u);
    EXPECT_EQ(layer.rope_enabled, local);
    EXPECT_EQ(layer.rope_base, 500000.0);
  }
  std::vector<MetadataScalar> schedule(65, false);
  schedule[1] = true;
  schedule[64] = true;
  Array(c, "exaone4.attention.sliding_window_pattern", schedule, 7);
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_FALSE(m.layers.front().rope_enabled);
  EXPECT_TRUE(m.layers[1].rope_enabled);
  EXPECT_EQ(m.layers[1].attention_window, 4096u);
  EXPECT_FALSE(m.layers.back().rope_enabled);
}
TEST(ModelDescriptor, GroupedMoeExcludesOnlyDeclaredPredictorBlocks) {
  auto c = Model();
  c.architecture = "bailingmoe2";
  for (auto &field : c.metadata)
    field.key.replace(0, 5, c.architecture);
  Field(c, "embedding_length").scalar = uint64_t(256);
  Field(c, "attention.key_length").scalar = uint64_t(128);
  Field(c, "attention.value_length").scalar = uint64_t(128);
  for (const auto &item : std::vector<std::pair<std::string, uint64_t>>{
           {"nextn_predict_layers", 1},
           {"rope.dimension_count", 64},
           {"leading_dense_block_count", 0},
           {"expert_count", 256},
           {"expert_used_count", 8},
           {"expert_group_count", 8},
           {"expert_group_used_count", 4},
           {"expert_feed_forward_length", 16},
           {"expert_shared_count", 1},
           {"expert_gating_func", 2}})
    Scalar(c, c.architecture + "." + item.first, item.second);
  Scalar(c, c.architecture + ".expert_weights_scale", 2.5, 6);
  Scalar(c, c.architecture + ".expert_weights_norm", true, 7);
  c.tensors.clear();
  Tensor(c, "token_embd.weight", {256, 16});
  Tensor(c, "output.weight", {256, 16});
  Tensor(c, "output_norm.weight", {256});
  Tensor(c, "blk.0.attn_qkv.weight", {256, 512});
  Tensor(c, "blk.0.attn_output.weight", {256, 256});
  Tensor(c, "blk.0.attn_q_norm.weight", {128});
  Tensor(c, "blk.0.attn_k_norm.weight", {128});
  Tensor(c, "blk.0.attn_norm.weight", {256});
  Tensor(c, "blk.0.ffn_norm.weight", {256});
  Tensor(c, "blk.0.ffn_gate_inp.weight", {256, 256});
  Tensor(c, "blk.0.exp_probs_b.bias", {256});
  Tensor(c, "blk.0.ffn_gate_exps.weight", {256, 16, 256});
  c.tensors.back().rank = 3;
  Tensor(c, "blk.0.ffn_up_exps.weight", {256, 16, 256});
  c.tensors.back().rank = 3;
  Tensor(c, "blk.0.ffn_down_exps.weight", {16, 256, 256});
  c.tensors.back().rank = 3;
  Tensor(c, "blk.0.ffn_gate_shexp.weight", {256, 16});
  Tensor(c, "blk.0.ffn_up_shexp.weight", {256, 16});
  Tensor(c, "blk.0.ffn_down_shexp.weight", {16, 256});
  Tensor(c, "blk.1.nextn.eh_proj.weight", {512, 256});
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.stored_layer_count, 2u);
  ASSERT_EQ(m.layers.size(), 1u);
  Tensor(c, "blk.0.nextn.eh_proj.weight", {512, 256});
  Reject(c, "unsupported decoder tensor: blk.0.nextn.eh_proj.weight");
}
TEST(ModelDescriptor, Glm4BindsBiasedTrunkAndOmitsPredictor) {
  auto c = Model();
  c.architecture = "glm4";
  for (auto &field : c.metadata)
    field.key.replace(0, 5, "glm4");
  Scalar(c, "glm4.nextn_predict_layers", uint64_t(1));
  Scalar(c, "glm4.rope.dimension_count", uint64_t(2));
  const std::string prefix = "blk.0.";
  c.tensors.erase(
      std::remove_if(c.tensors.begin(), c.tensors.end(),
                     [&](const auto &tensor) {
                       return tensor.name == prefix + "ffn_up.weight" ||
                              tensor.name == prefix + "ffn_gate.weight";
                     }),
      c.tensors.end());
  Tensor(c, prefix + "ffn_up.weight", {8, 32});
  Tensor(c, prefix + "post_attention_norm.weight", {8});
  Tensor(c, prefix + "post_ffw_norm.weight", {8});
  Tensor(c, prefix + "attn_q.bias", {8});
  Tensor(c, prefix + "attn_k.bias", {4});
  Tensor(c, prefix + "attn_v.bias", {4});
  Tensor(c, "blk.1.attn_q.bias", {8});
  Tensor(c, "blk.1.nextn.eh_proj.weight", {16, 8});
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &model, &error)) << error;
  EXPECT_EQ(model.stored_layer_count, 2u);
  ASSERT_EQ(model.layers.size(), 1u);
  EXPECT_EQ(model.rope.width, 2u);
  for (const auto &binding : model.layers.front().tensors)
    EXPECT_EQ(binding.tensor.name.find(prefix), 0u);
  auto mrope = c;
  Array(mrope, "glm4.rope.dimension_sections",
        {uint64_t(1), uint64_t(1), uint64_t(0), uint64_t(0)});
  Reject(mrope, "rope.dimension_sections");
  for (auto &field : mrope.metadata)
    if (field.key == "glm4.rope.dimension_count")
      field.scalar = uint64_t(4);
  ASSERT_TRUE(LoadModelDescriptor(mrope, &model, &error)) << error;
  EXPECT_EQ(model.rope.sections, (std::array<uint64_t, 4>{1, 1, 0, 0}));
  auto no_bias = mrope;
  no_bias.tensors.erase(
      std::remove_if(no_bias.tensors.begin(), no_bias.tensors.end(),
                     [&](const auto &t) {
                       return t.name == prefix + "attn_q.bias" ||
                              t.name == prefix + "attn_k.bias" ||
                              t.name == prefix + "attn_v.bias";
                     }),
      no_bias.tensors.end());
  ASSERT_TRUE(LoadModelDescriptor(no_bias, &model, &error)) << error;
  Tensor(no_bias, prefix + "attn_v.bias", {4});
  Reject(no_bias, "inconsistent sectioned QKV bias");
  Tensor(c, prefix + "unbound.bias", {8});
  Reject(c, "unsupported");
}

TEST(ModelDescriptor, Phi2BindsFusedAndVocabularyBiases) {
  GgufCatalog catalog;
  catalog.architecture = "phi2";
  for (const auto &[key, value] : std::vector<std::pair<std::string, uint64_t>>{
           {"block_count", 1},
           {"embedding_length", 1280},
           {"context_length", 2048},
           {"feed_forward_length", 1024},
           {"attention.head_count", 16},
           {"attention.head_count_kv", 16},
           {"rope.dimension_count", 32},
           {"vocab_size", 51200}})
    Scalar(catalog, "phi2." + key, value);
  Scalar(catalog, "phi2.attention.layer_norm_epsilon", 1e-5, 6);
  Tensor(catalog, "token_embd.weight", {1280, 51200});
  Tensor(catalog, "output.weight", {1280, 51200});
  Tensor(catalog, "output_norm.weight", {1280});
  Tensor(catalog, "output_norm.bias", {1280});
  Tensor(catalog, "blk.0.attn_norm.weight", {1280});
  Tensor(catalog, "blk.0.attn_norm.bias", {1280});
  Tensor(catalog, "blk.0.attn_qkv.weight", {1280, 3840});
  Tensor(catalog, "blk.0.attn_qkv.bias", {3840});
  Tensor(catalog, "blk.0.attn_output.weight", {1280, 1280});
  Tensor(catalog, "blk.0.attn_output.bias", {1280});
  Tensor(catalog, "blk.0.ffn_up.weight", {1280, 1024});
  Tensor(catalog, "blk.0.ffn_up.bias", {1024});
  Tensor(catalog, "blk.0.ffn_down.weight", {1024, 1280});
  Tensor(catalog, "blk.0.ffn_down.bias", {1280});
  Tensor(catalog, "output.bias", {51200});
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
  EXPECT_EQ(model.key_head_width, 80u);
  EXPECT_EQ(model.rope.width, 32u);
  ASSERT_EQ(model.layers.size(), 1u);
  const auto has_role = [](const auto &tensors, std::string_view role,
                           std::string_view name) {
    return std::any_of(tensors.begin(), tensors.end(), [&](const auto &tensor) {
      return tensor.role == role && tensor.tensor.name == name;
    });
  };
  EXPECT_TRUE(has_role(model.layers[0].tensors, "fused_qkv_bias",
                       "blk.0.attn_qkv.bias"));
  EXPECT_TRUE(has_role(model.globals, "vocabulary_bias", "output.bias"));
  catalog.tensors.back().normalized_extents[0] = 51199;
  Reject(catalog, "output.bias");
}

TEST(ModelDescriptor, DenseLlamaAndOwnedDtypeBindings) {
  auto c = Model();
  c.tensors[0].storage_type = 14;
  c.tensors[0].storage_name = "q6_k";
  ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  EXPECT_EQ(m.layers.size(), 2);
  EXPECT_EQ(m.layers[1].attention_ordinal, 1);
  EXPECT_FALSE(m.output_tied_to_embedding);
  EXPECT_EQ(m.rope.width, 4);
  EXPECT_EQ(m.rope.base, 10000);
  EXPECT_EQ(m.rope.original_context, 128);
  EXPECT_EQ(m.globals[0].tensor.storage_type, 14);
  c.tensors.clear();
  EXPECT_EQ(m.globals[0].tensor.name, "token_embd.weight");
}
TEST(ModelDescriptor, QwenHybridStateAndExplicitMapPrecedence) {
  auto c = Model(true, true);
  Scalar(c, "qwen35.full_attention_interval", uint64_t(0));
  ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  EXPECT_TRUE(m.output_tied_to_embedding);
  EXPECT_EQ(m.globals[2].tensor.name, "token_embd.weight");
  EXPECT_EQ(m.layers[0].kind, LayerKind::kGatedDeltaNet);
  EXPECT_EQ(m.layers[0].recurrent_ordinal, 0);
  EXPECT_EQ(m.layers[1].attention_ordinal, 0);
  EXPECT_EQ(m.ssm->convolution_history_elements, 48);
  EXPECT_EQ(m.ssm->recurrent_state_elements, 32);
  EXPECT_EQ(m.stored_layer_count, 2);
}
GgufCatalog QwenWithAuxiliaryTail(uint64_t stored = 3, uint64_t auxiliary = 1) {
  auto c = Model(true);
  const auto prototype = c.tensors;
  c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                 [](const auto &t) {
                                   return t.name.rfind("blk.", 0) == 0;
                                 }),
                  c.tensors.end());
  Field(c, "block_count").scalar = stored;
  Scalar(c, "qwen35.nextn_predict_layers", auxiliary);
  auto &map = Field(c, "attention.recurrent_layers");
  map.element_count = stored;
  map.elements.clear();
  for (uint64_t i = 0; i < stored; ++i) {
    const bool recurrent = i % 4 != 3;
    map.elements.push_back(recurrent);
    if (i >= stored - auxiliary)
      continue;
    const std::string prefix = recurrent ? "blk.0." : "blk.1.";
    for (auto tensor : prototype)
      if (tensor.name.rfind(prefix, 0) == 0) {
        tensor.name = "blk." + std::to_string(i) + "." +
                      tensor.name.substr(prefix.size());
        tensor.absolute_offset = 4096 + i * 8192;
        c.tensors.push_back(std::move(tensor));
      }
  }
  // The excluded tail need not expose decoder roles. Keep opaque graph data
  // in the catalog instead of fabricating a stripped replacement checkpoint.
  Tensor(c, "blk." + std::to_string(stored - 1) + ".nextn.eh_proj.weight",
         {16, 8});
  return c;
}
TEST(ModelDescriptor, QwenSelectsOrdinaryPrefixAndRetainsStoredIdentities) {
  auto c = QwenWithAuxiliaryTail(65);
  const auto catalog_size = c.tensors.size();
  const auto untouched_tail = c.tensors.back();
  Tensor(c, "blk.64.nextn.optional.bias", {8});
  Tensor(c, "blk.64.nextn.optional.scale", {8});
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 64);
  EXPECT_EQ(m.stored_layer_count, 65);
  size_t recurrent = 0, attention = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &layer = m.layers[i];
    EXPECT_EQ(layer.index, i);
    if (layer.kind == LayerKind::kGatedDeltaNet)
      EXPECT_EQ(layer.recurrent_ordinal, recurrent++);
    else
      EXPECT_EQ(layer.attention_ordinal, attention++);
    for (const auto &binding : layer.tensors) {
      EXPECT_EQ(binding.tensor.name.rfind("blk." + std::to_string(i) + ".", 0),
                0);
      EXPECT_EQ(binding.tensor.absolute_offset, 4096 + i * 8192);
    }
  }
  EXPECT_EQ(recurrent, 48);
  EXPECT_EQ(attention, 16);
  EXPECT_EQ(c.tensors.size(), catalog_size + 2);
  EXPECT_EQ(c.tensors[catalog_size - 1].name, untouched_tail.name);
  EXPECT_EQ(c.tensors[catalog_size - 1].absolute_offset,
            untouched_tail.absolute_offset);
}
TEST(ModelDescriptor, QwenTailValidatesStoredDimensionAndRecurrentArrays) {
  auto c = QwenWithAuxiliaryTail();
  auto &ff = Field(c, "feed_forward_length");
  ff.source_type = 9;
  ff.element_count = 3;
  ff.elements = {uint64_t(16), uint64_t(16), uint64_t(48)};
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.layers.size(), 2);
  EXPECT_EQ(m.layers.back().feed_forward_width, 16);
  ff.element_count = 2;
  ff.elements.pop_back();
  Reject(c, "array length");
  c = QwenWithAuxiliaryTail();
  Field(c, "attention.recurrent_layers").element_count = 2;
  Field(c, "attention.recurrent_layers").elements.pop_back();
  Reject(c, "recurrent array length");
  c = QwenWithAuxiliaryTail();
  Field(c, "attention.recurrent_layers").elements.back() = uint64_t(2);
  Reject(c, "boolean recurrent map");
}
TEST(ModelDescriptor, QwenTailFailuresDoNotPublishPartialDescriptor) {
  auto c = QwenWithAuxiliaryTail();
  Field(c, "nextn_predict_layers").scalar = uint64_t(3);
  Reject(c, "ordinary layer");
  Field(c, "nextn_predict_layers").scalar = uint64_t(4);
  Reject(c, "ordinary layer");
  Field(c, "nextn_predict_layers").scalar = int64_t(-1);
  Reject(c, "integer");
  c = QwenWithAuxiliaryTail();
  c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                 [](const auto &t) {
                                   return t.name == "blk.1.ffn_down.weight";
                                 }),
                  c.tensors.end());
  Reject(c, "blk.1.ffn_down.weight");
  c = QwenWithAuxiliaryTail();
  Tensor(c, "blk.1.unknown.bias", {8});
  Reject(c, "optional bias");
  c = QwenWithAuxiliaryTail();
  Tensor(c, "blk.3.unknown.scale", {8});
  Reject(c, "optional scale");
  c = Model();
  Scalar(c, "llama.nextn_predict_layers", uint64_t(1));
  Reject(c, "MoE/MTP");
}
TEST(ModelDescriptor, FallbackAndMalformedRecurrentMap) {
  auto c = Model(true);
  c.metadata.erase(std::remove_if(c.metadata.begin(), c.metadata.end(),
                                  [](auto &f) {
                                    return f.key ==
                                           "qwen35.attention.recurrent_layers";
                                  }),
                   c.metadata.end());
  Scalar(c, "qwen35.full_attention_interval", uint64_t(2));
  ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  Field(c, "full_attention_interval").scalar = uint64_t(0);
  Reject(c, "geometry");
  c = Model(true);
  Field(c, "attention.recurrent_layers").elements.pop_back();
  Reject(c, "length");
  c = Model(true);
  Field(c, "attention.recurrent_layers").elements[0] = double(1);
  Reject(c, "integer");
}
TEST(ModelDescriptor, PerLayerDimensionsAndDefaults) {
  auto c = Model();
  Field(c, "feed_forward_length").source_type = 9;
  Field(c, "feed_forward_length").element_count = 2;
  Field(c, "feed_forward_length").elements = {uint64_t(16), uint64_t(24)};
  for (auto &t : c.tensors)
    if (t.name == "blk.1.ffn_gate.weight" || t.name == "blk.1.ffn_up.weight")
      t.normalized_extents[1] = 24;
    else if (t.name == "blk.1.ffn_down.weight")
      t.normalized_extents[0] = 24;
  c.metadata.erase(std::remove_if(c.metadata.begin(), c.metadata.end(),
                                  [](auto &f) {
                                    return f.key ==
                                           "llama.attention.head_count_kv";
                                  }),
                   c.metadata.end());
  for (auto &t : c.tensors)
    if (t.name.find("attn_k.weight") != std::string::npos ||
        t.name.find("attn_v.weight") != std::string::npos)
      t.normalized_extents[1] = 8;
  ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  EXPECT_EQ(m.layers[1].feed_forward_width, 24);
  EXPECT_EQ(m.layers[0].kv_heads, 2);
}
TEST(ModelDescriptor, BadMetadataGeometryAndShapeRollback) {
  auto c = Model();
  c.metadata.erase(c.metadata.begin());
  Reject(c, "missing required");
  c = Model();
  Field(c, "embedding_length").scalar = std::string("8");
  Reject(c, "integer");
  c = Model();
  Field(c, "attention.layer_norm_rms_epsilon").scalar =
      std::numeric_limits<double>::infinity();
  Reject(c, "finite");
  c = Model();
  Field(c, "attention.value_length").scalar = uint64_t(2);
  Reject(c, "unequal");
  c = Model();
  c.tensors[0].normalized_extents[3] = 2;
  Reject(c, "shape mismatch");
  c = Model();
  Field(c, "attention.head_count_kv").scalar = uint64_t(3);
  Reject(c, "divisible");
  c = Model();
  Field(c, "feed_forward_length").source_type = 9;
  Reject(c, "array length");
}
TEST(ModelDescriptor, UnsupportedVariantsRemainCatalogFacts) {
  auto c = Model();
  c.architecture = "unknown_test_architecture";
  Reject(c, "unsupported architecture: unknown_test_architecture");
  c = Model();
  Scalar(c, "llama.expert_count", uint64_t(8));
  Reject(c, "missing required metadata: llama.expert_used_count");
  c = Model();
  Scalar(c, "llama.rope.scaling.type", std::string("unknown_scaling"), 8);
  Reject(c, "RoPE scaling");
  c = Model();
  Tensor(c, "blk.0.attn_qkv.weight", {8, 16});
  Reject(c, "fused attention");
  c = Model();
  Tensor(c, "blk.0.attn_q.bias", {8});
  Reject(c, "optional bias");
}
TEST(ModelDescriptor, DraftsAndEncodersCannotBeAdmittedAsCausalDecoders) {
  const auto causal = Model();
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(causal, &model, &error)) << error;

  for (const char *family :
       {"dflash", "eagle3", "hy_v4_next_dfly", "strata-ple", "strata-embd",
        "termite-gliner-head", "bert", "t5encoder", "gemma-embedding",
        "kimodo-llm2vec"}) {
    SCOPED_TRACE(family);
    auto catalog = causal;
    catalog.architecture = family;
    // Even complete decoder geometry and tensor roles must not override the
    // artifact's declared execution contract.
    for (auto &field : catalog.metadata)
      field.key.replace(0, causal.architecture.size(), family);
    Reject(catalog, "unsupported architecture: " + catalog.architecture);
  }
}
TEST(ModelDescriptor, Qwen3MoeRequiresArchitectureAndExpertMetadata) {
  auto c = Model();
  c.architecture = "qwen3moe";
  // Admission must not allow another family's metadata to supply geometry.
  Reject(c, "missing required metadata: qwen3moe.block_count");
  for (auto &field : c.metadata)
    field.key.replace(0, std::string("llama").size(), c.architecture);
  // Valid decoder geometry still requires the routed-expert facts.
  Reject(c, "missing required metadata: qwen3moe.expert_count");
  Scalar(c, "qwen3moe.expert_count", std::string("8"), 8);
  Reject(c, "expected integer metadata: qwen3moe.expert_count");
}
TEST(ModelDescriptor, ExplicitHeadWidthsAndPreferredRopeFactor) {
  auto c = Model();
  Field(c, "embedding_length").scalar = uint64_t(7);
  // Explicit widths define independent projected dimensions, even if H%Q!=0.
  for (auto &t : c.tensors)
    for (auto &n : t.normalized_extents)
      if (n == 8)
        n = 7;
  // Restore query/output projected widths (4*2), and down FFN input16.
  for (auto &t : c.tensors) {
    if (t.name.find("attn_q.weight") != std::string::npos)
      t.normalized_extents[1] = 8;
    if (t.name.find("attn_output.weight") != std::string::npos)
      t.normalized_extents[0] = 8;
  }
  Scalar(c, "llama.rope.scaling.factor", double(2), 6);
  Scalar(c, "llama.rope.scale_linear", std::string("ignored legacy"), 8);
  ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  EXPECT_EQ(m.rope.scaling_factor, 2);
  EXPECT_EQ(m.key_head_width, 4);
  Tensor(c, "blk.0.attn_q.scale", {1});
  Reject(c, "optional scale");
}
TEST(ModelDescriptor, PerLayerHeadArraysAndScalarRecurrence) {
  auto c = Model();
  auto &heads = Field(c, "attention.head_count");
  heads.source_type = 9;
  heads.element_count = 2;
  heads.elements = {uint64_t(2), uint64_t(4)};
  auto &kv = Field(c, "attention.head_count_kv");
  kv.source_type = 9;
  kv.element_count = 2;
  kv.elements = {uint64_t(1), uint64_t(2)};
  for (auto &t : c.tensors) {
    if (t.name == "blk.1.attn_q.weight")
      t.normalized_extents[1] = 16;
    if (t.name == "blk.1.attn_k.weight" || t.name == "blk.1.attn_v.weight")
      t.normalized_extents[1] = 8;
    if (t.name == "blk.1.attn_output.weight")
      t.normalized_extents[0] = 16;
  }
  ModelDescriptor m;
  std::string e;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  EXPECT_EQ(m.layers[1].query_heads, 4);
  EXPECT_EQ(m.layers[1].kv_heads, 2);
  c = Model(true);
  auto &map = Field(c, "attention.recurrent_layers");
  map.source_type = 7;
  map.scalar = true;
  map.elements.clear();
  c.tensors.erase(
      std::remove_if(c.tensors.begin(), c.tensors.end(),
                     [](auto &t) { return t.name.rfind("blk.1.", 0) == 0; }),
      c.tensors.end());
  auto originals = c.tensors;
  for (auto t : originals)
    if (t.name.rfind("blk.0.", 0) == 0) {
      t.name.replace(0, 6, "blk.1.");
      c.tensors.push_back(std::move(t));
    }
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &e)) << e;
  EXPECT_EQ(m.layers[1].recurrent_ordinal, 1);
}
void Number(std::string &s, uint64_t n, unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    s.push_back(char(n >> (8 * i)));
}
void String(std::string &s, const std::string &v) {
  Number(s, v.size(), 8);
  s += v;
}
TEST(GgufCatalog, CompleteTypedSparseHeaderAndNoPayloadRead) {
  std::string s = "GGUF";
  Number(s, 3, 4);
  Number(s, 40, 8);
  Number(s, 74, 8);
  String(s, "general.architecture");
  Number(s, 8, 4);
  String(s, "unimplemented-inspectable");
  for (int i = 0; i < 70; ++i) {
    String(s,
           (i == 69 ? std::string(190, 'm') : "metadata.") + std::to_string(i));
    Number(s, i == 0 ? 6 : i == 1 ? 5 : 4, 4);
    Number(s, i == 0 ? 0x3fc00000 : i == 1 ? uint32_t(-5) : i, 4);
  }
  String(s, "test.boolean.array");
  Number(s, 9, 4);
  Number(s, 7, 4);
  Number(s, 2, 8);
  Number(s, 1, 1);
  Number(s, 0, 1);
  String(s, "tokenizer.ggml.tokens");
  Number(s, 9, 4);
  Number(s, 8, 4);
  Number(s, 2, 8);
  String(s, "secret");
  String(s, "token");
  String(s, "architecture.integer.array");
  Number(s, 9, 4);
  Number(s, 5, 4);
  Number(s, 2, 8);
  Number(s, uint32_t(-1), 4);
  Number(s, 7, 4);
  uint64_t offset = 0;
  for (int i = 0; i < 40; ++i) {
    String(s, std::string(55, 'a') + std::to_string(i));
    Number(s, 2, 4);
    Number(s, 256, 8);
    Number(s, 2, 8);
    const uint32_t types[] = {0, 1, 12, 14};
    Number(s, types[i % 4], 4);
    Number(s, offset, 8);
    const uint64_t sizes[] = {2048, 1024, 288, 420};
    offset += (sizes[i % 4] + 31) / 32 * 32;
  }
  while (s.size() % 32)
    s.push_back(0);
  auto data_offset = s.size();
  std::unique_ptr<FILE, decltype(&fclose)> f(tmpfile(), fclose);
  ASSERT_TRUE(f);
  ASSERT_EQ(setvbuf(f.get(), nullptr, _IONBF, 0), 0);
  ASSERT_EQ(fwrite(s.data(), 1, s.size(), f.get()), s.size());
  ASSERT_EQ(fseeko(f.get(), data_offset + offset - 1, SEEK_SET), 0);
  ASSERT_NE(fputc(0, f.get()), EOF);
  GgufCatalog c;
  std::string e;
  ASSERT_TRUE(ReadGgufCatalog(f.get(), &c, &e)) << e;
  EXPECT_EQ(c.metadata.size(), 74);
  EXPECT_EQ(c.tensors.size(), 40);
  EXPECT_EQ(c.tensors[39].name, std::string(55, 'a') + "39");
  EXPECT_EQ(c.tensors[3].storage_type, 14);
  EXPECT_EQ(c.tensors[3].storage_name, "q6_K");
  EXPECT_EQ(c.tensors[2].byte_size, 288);
  EXPECT_EQ(c.tensors[1].normalized_extents,
            (std::array<int64_t, 4>{256, 2, 1, 1}));
  EXPECT_EQ(std::get<double>(FindMetadata(c, "metadata.0")->scalar), 1.5);
  EXPECT_EQ(std::get<int64_t>(FindMetadata(c, "metadata.1")->scalar), -5);
  const auto *integers = FindMetadata(c, "architecture.integer.array");
  ASSERT_TRUE(integers);
  EXPECT_FALSE(integers->elements_omitted);
  EXPECT_EQ(integers->element_type, 5);
  EXPECT_EQ(std::get<int64_t>(integers->elements[0]), -1);
  auto *array = FindMetadata(c, "test.boolean.array");
  ASSERT_TRUE(array);
  EXPECT_EQ(array->element_type, 7);
  EXPECT_TRUE(std::get<bool>(array->elements[0]));
  auto *tokens = FindMetadata(c, "tokenizer.ggml.tokens");
  EXPECT_TRUE(tokens->elements_omitted);
  EXPECT_EQ(tokens->element_count, 2);
  EXPECT_EQ(FindMetadata(c, std::string(190, 'm') + "69")->source_type, 4);
  EXPECT_EQ(std::get<uint64_t>(FindMetadata(c, "metadata.68")->scalar), 68);
  EXPECT_LE(c.bytes_read, data_offset + 24);
  // A second failed read cannot publish a partial catalog.
  ASSERT_EQ(fseeko(f.get(), 0, SEEK_SET), 0);
  ASSERT_NE(fputc('X', f.get()), EOF);
  c.name = "unchanged";
  EXPECT_FALSE(ReadGgufCatalog(f.get(), &c, &e));
  EXPECT_EQ(c.name, "unchanged");
  ModelDescriptor model;
  EXPECT_FALSE(LoadModelDescriptor(c, &model, &e));
}
} // namespace

TEST(LlamaConfiguration, RejectsExactUnsupportedNormsWithoutChangingOutput) {
  for (const auto &name :
       {"blk.0.attn_q_norm.weight", "blk.123.attn_k_norm.weight"}) {
    auto catalog = Model();
    Tensor(catalog, name, {4});
    ModelDescriptor output;
    output.name = "sentinel";
    std::string error;
    EXPECT_FALSE(LoadModelDescriptor(catalog, &output, &error));
    EXPECT_EQ(output.name, "sentinel");
    EXPECT_NE(error.find("Q/K normalization"), std::string::npos);
  }
  auto catalog = Model();
  Tensor(catalog, "blk.x.attn_q_norm.weight", {4});
  ModelDescriptor output;
  std::string error;
  EXPECT_TRUE(LoadModelDescriptor(catalog, &output, &error)) << error;
}
TEST(LlamaConfiguration,
     ExtractedFactsOutliveBorrowedFileAndPreserveTiedWeights) {
  auto catalog = Model(false, true);
  std::string bytes = "GGUF";
  auto number = [&](uint64_t n, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
      bytes.push_back(char(n >> (i * 8)));
  };
  auto text = [&](const std::string &s) {
    number(s.size(), 8);
    bytes += s;
  };
  number(3, 4);
  number(catalog.tensors.size(), 8);
  number(catalog.metadata.size() + 1, 8);
  text("general.architecture");
  number(8, 4);
  text("llama");
  for (const auto &field : catalog.metadata) {
    text(field.key);
    number(field.source_type, 4);
    if (const auto *v = std::get_if<uint64_t>(&field.scalar))
      number(*v, 4);
    else if (const auto *v = std::get_if<double>(&field.scalar)) {
      float value = *v;
      uint32_t bits;
      std::memcpy(&bits, &value, 4);
      number(bits, 4);
    } else
      FAIL() << "unexpected fixture metadata";
  }
  uint64_t relative = 0;
  for (const auto &tensor : catalog.tensors) {
    text(tensor.name);
    auto rank = tensor.normalized_extents[1] == 1 ? 1u : 2u;
    number(rank, 4);
    for (unsigned i = 0; i < rank; ++i)
      number(tensor.normalized_extents[i], 8);
    number(0, 4);
    number(relative, 8);
    relative += (tensor.byte_size + 31) / 32 * 32;
  }
  while (bytes.size() % 32)
    bytes.push_back(0);
  bytes.append(relative, 0);
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file.get()),
            bytes.size());
  ModelDescriptor extracted;
  std::string error;
  GgufCatalog parsed;
  ASSERT_TRUE(ReadGgufCatalog(file.get(), &parsed, &error)) << error;
  ASSERT_TRUE(LoadModelDescriptor(parsed, &extracted, &error)) << error;
  EXPECT_EQ(parsed.architecture, "llama");
  EXPECT_EQ(std::fseek(file.get(), 0, SEEK_SET),
            0); // Extractor does not close it.
  file.reset();
  catalog = {};
  EXPECT_EQ(extracted.family, "llama");
  EXPECT_EQ(extracted.layers.size(), 2u);
  EXPECT_TRUE(extracted.output_tied_to_embedding);
  auto saved = extracted;
  std::unique_ptr<FILE, decltype(&std::fclose)> bad(std::tmpfile(),
                                                    &std::fclose);
  ASSERT_TRUE(bad);
  ASSERT_EQ(std::setvbuf(bad.get(), nullptr, _IONBF, 0), 0);
  EXPECT_FALSE(ReadGgufCatalog(bad.get(), &parsed, &error));
  EXPECT_EQ(extracted.globals.size(), saved.globals.size());
  EXPECT_EQ(extracted.globals[0].tensor.name, saved.globals[0].tensor.name);
}
TEST(ModelDescriptor, F32PayloadRangesAgreeWithNativeNamedIndex) {
  for (const uint32_t width : {4, 8}) {
    GgufCatalog catalog;
    ModelDescriptor descriptor;
    std::string error;
    const auto bytes = testing::EmbeddingGguf(width, 3);
    ASSERT_TRUE(testing::ReadFixture(bytes, &catalog, &descriptor, &error))
        << error;
    ASSERT_EQ(descriptor.family, "llama");
    EXPECT_EQ(descriptor.embedding_width, width);
    EXPECT_EQ(descriptor.vocabulary_size, 3u);
    const auto *tensor = FindTensor(catalog, "token_embd.weight");
    ASSERT_NE(tensor, nullptr);
    EXPECT_GT(tensor->absolute_offset, catalog.data_offset);
    EXPECT_EQ(tensor->byte_size, width * 3 * sizeof(float));
    std::vector<float> payload;
    ASSERT_TRUE(
        testing::ReadNamedF32(bytes, "token_embd.weight", &payload, &error))
        << error;
    ASSERT_EQ(payload.size(), width * 3);
    EXPECT_EQ(payload[width], 110);
    EXPECT_EQ(payload[2 * width + width - 1], 210 + width - 1);
  }
}
TEST(ModelDescriptorQwen3, OrdinaryLayerHasIndependentQueryWidthAndHeadNorms) {
  auto c = Model(false, true);
  c.architecture = "qwen3";
  for (auto &metadata : c.metadata)
    if (metadata.key.rfind("llama.", 0) == 0)
      metadata.key.replace(0, 6, "qwen3.");
  Field(c, "attention.head_count").scalar = uint64_t{4};
  Field(c, "attention.head_count_kv").scalar = uint64_t{2};
  for (auto &tensor : c.tensors) {
    if (tensor.name.find("attn_q.weight") != std::string::npos)
      tensor.normalized_extents = {8, 16, 1, 1};
    if (tensor.name.find("attn_k.weight") != std::string::npos ||
        tensor.name.find("attn_v.weight") != std::string::npos)
      tensor.normalized_extents = {8, 8, 1, 1};
    if (tensor.name.find("attn_output.weight") != std::string::npos)
      tensor.normalized_extents = {16, 8, 1, 1};
  }
  for (int layer = 0; layer < 2; ++layer) {
    const auto p = "blk." + std::to_string(layer) + ".";
    Tensor(c, p + "attn_q_norm.weight", {4});
    Tensor(c, p + "attn_k_norm.weight", {4});
  }
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.family, "qwen3");
  EXPECT_EQ(m.embedding_width, 8u);
  EXPECT_EQ(m.layers[0].query_heads * m.key_head_width, 16u);
  EXPECT_EQ(m.layers[0].kv_heads * m.value_head_width, 8u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  EXPECT_FALSE(m.ssm);
  EXPECT_EQ(m.layers[0].tensors.size(), 11u);
  const auto norm = std::find_if(
      m.layers[0].tensors.begin(), m.layers[0].tensors.end(),
      [](const auto &binding) { return binding.role == "post_norm"; });
  ASSERT_NE(norm, m.layers[0].tensors.end());
  EXPECT_EQ(norm->tensor.name, "blk.0.ffn_norm.weight");
  auto missing = c;
  missing.tensors.erase(
      std::remove_if(
          missing.tensors.begin(), missing.tensors.end(),
          [](const auto &t) { return t.name == "blk.1.attn_k_norm.weight"; }),
      missing.tensors.end());
  EXPECT_FALSE(LoadModelDescriptor(missing, &m, &error));
  EXPECT_NE(error.find("attn_k_norm.weight"), std::string::npos);
  EXPECT_EQ(m.layers.size(), 2u);
  // A declared no-pooling mode is a generative decoder. A pooled checkpoint
  // requires a different output contract even if all decoder tensors match.
  auto pooling = c;
  Scalar(pooling, "qwen3.pooling_type", uint64_t{0});
  ASSERT_TRUE(LoadModelDescriptor(pooling, &m, &error)) << error;
  Field(pooling, "pooling_type").scalar = uint64_t{3};
  EXPECT_FALSE(LoadModelDescriptor(pooling, &m, &error));
  EXPECT_NE(error.find("qwen3.pooling_type=3 requires a pooled output"),
            std::string::npos);
  Scalar(c, "qwen3.rope.dimension_count", uint64_t{2});
  EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
  EXPECT_NE(error.find("RoPE width"), std::string::npos);
}
} // namespace hrx::model

namespace hrx::model {
TEST(ModelTensorNames, SharedSpellingFamilyExceptionsAndRoleScope) {
  for (const std::string family :
       {"llama", "qwen2", "qwen3", "gemma3", "qwen35"}) {
    ModelDescriptor m;
    m.family = family;
    std::string name;
    ASSERT_TRUE(ExpectedTensorName(m, "query", 7, &name));
    EXPECT_EQ(name, "blk.7.attn_q.weight");
    ASSERT_TRUE(ExpectedTensorName(m, "ffn_down", 0, &name));
    EXPECT_EQ(name, "blk.0.ffn_down.weight");
    ASSERT_TRUE(ExpectedTensorName(m, "output", std::nullopt, &name));
    EXPECT_EQ(name, "output.weight");
    m.output_tied_to_embedding = true;
    ASSERT_TRUE(ExpectedTensorName(m, "output", std::nullopt, &name));
    EXPECT_EQ(name, "token_embd.weight");
    for (const auto &invalid :
         std::vector<std::pair<std::string, std::optional<uint32_t>>>{
             {"query", std::nullopt},
             {"output", 0},
             {"unknown", 0},
             {"unknown", std::nullopt},
             {"rope_frequencies", 0},
             {"post_norm", std::nullopt},
             {"query_bias", std::nullopt}}) {
      name = "unchanged";
      EXPECT_FALSE(ExpectedTensorName(m, invalid.first, invalid.second, &name));
      EXPECT_EQ(name, "unchanged");
    }
    ASSERT_TRUE(ExpectedTensorName(m, "post_norm", 2, &name));
    EXPECT_EQ(name, family == "qwen35" ? "blk.2.post_attention_norm.weight"
                                       : "blk.2.ffn_norm.weight");
    EXPECT_EQ(ExpectedTensorName(m, "query_norm", 2, &name),
              family != "llama" && family != "qwen2");
    EXPECT_EQ(ExpectedTensorName(m, "convolution", 2, &name),
              family == "qwen35");
    EXPECT_EQ(ExpectedTensorName(m, "rope_frequencies", std::nullopt, &name),
              family == "llama");
    if (family == "llama")
      EXPECT_EQ(name, "rope_freqs.weight");
    EXPECT_EQ(ExpectedTensorName(m, "query_bias", 12, &name),
              family == "qwen2");
    if (family == "qwen2")
      EXPECT_EQ(name, "blk.12.attn_q.bias");
    EXPECT_EQ(ExpectedTensorName(m, "ffn_post_norm", 2, &name),
              family == "gemma3");
  }
  ModelDescriptor unknown;
  unknown.family = "unimplemented";
  std::string name = "unchanged";
  EXPECT_FALSE(ExpectedTensorName(unknown, "query", 0, &name));
  EXPECT_EQ(name, "unchanged");
}
} // namespace hrx::model
