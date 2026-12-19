// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/platform_fixture.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <map>
namespace hrx::loom_port {
namespace {
model::GgufCatalog LatentCatalog(bool direct, uint64_t E = 512,
                                 uint64_t F = 256, uint64_t X = 32,
                                 uint64_t groups = 1,
                                 uint64_t selected_groups = 1,
                                 uint64_t kv_rank = 64) {
  constexpr uint64_t vocabulary = 256;
  model::GgufCatalog c;
  c.architecture = "deepseek2";
  c.name = "Absorbed latent decoder";
  for (auto [key, value] : std::map<std::string, uint64_t>{
           {"block_count", 2},
           {"embedding_length", E},
           {"vocab_size", vocabulary},
           {"context_length", 512},
           {"feed_forward_length", F},
           {"attention.head_count", 2},
           {"attention.head_count_kv", 1},
           {"attention.key_length", kv_rank + 32},
           {"attention.value_length", kv_rank},
           {"attention.key_length_mla", 96},
           {"attention.value_length_mla", 64},
           {"rope.dimension_count", 32},
           {"attention.q_lora_rank", direct ? 0 : 256},
           {"attention.kv_lora_rank", kv_rank},
           {"expert_count", X},
           {"expert_used_count", groups == 1 ? 4
                                 : direct    ? 6
                                             : 8},
           {"expert_group_count", groups},
           {"expert_group_used_count", selected_groups},
           {"expert_feed_forward_length", F},
           {"expert_shared_count", 1},
           {"leading_dense_block_count", 1},
           {"expert_gating_func", direct ? 1 : 2}})
    c.metadata.push_back({"deepseek2." + key, 4, value});
  c.metadata.push_back(
      {"deepseek2.attention.layer_norm_rms_epsilon", 6, double(float(1e-5))});
  c.metadata.push_back({"deepseek2.expert_weights_norm", 7, !direct});
  c.metadata.push_back(
      {"deepseek2.expert_weights_scale", 6,
       direct ? (groups == 1 ? 1.0 : 16.0) : double(float(1.8))});
  uint64_t offset = 4096;
  const auto tensor = [&](std::string name, uint32_t tag, uint64_t input,
                          uint64_t output = 1, uint64_t heads = 1) {
    model::TensorRecord record;
    record.name = std::move(name);
    record.rank = heads != 1 ? 3 : output != 1 ? 2 : 1;
    record.normalized_extents = {int64_t(input), int64_t(output),
                                 int64_t(heads), 1};
    record.storage_type = tag;
    record.byte_size = input * output * heads * (tag == 0 ? 4 : 1);
    if (tag == 8)
      record.byte_size = record.byte_size / 32 * 34;
    if (tag == 12)
      record.byte_size = record.byte_size / 256 * 144;
    record.absolute_offset = offset;
    offset += (record.byte_size + 255) / 256 * 256;
    c.tensors.push_back(std::move(record));
  };
  tensor("token_embd.weight", 8, E, vocabulary);
  tensor("output_norm.weight", 0, E);
  for (int i = 0; i < 2; ++i) {
    const auto layer = "blk." + std::to_string(i) + ".";
    tensor(layer + "attn_norm.weight", 0, E);
    tensor(layer + "ffn_norm.weight", 0, E);
    if (direct) {
      tensor(layer + "attn_q.weight", 8, E, 192);
    } else {
      tensor(layer + "attn_q_a.weight", 8, E, 256);
      tensor(layer + "attn_q_a_norm.weight", 0, 256);
      tensor(layer + "attn_q_b.weight", 8, 256, 192);
    }
    tensor(layer + "attn_kv_a_mqa.weight", 8, E, kv_rank + 32);
    tensor(layer + "attn_kv_a_norm.weight", 0, kv_rank);
    tensor(layer + "attn_k_b.weight", 8, 64, kv_rank, 2);
    tensor(layer + "attn_v_b.weight", 8, kv_rank, 64, 2);
    tensor(layer + "attn_output.weight", 8, 128, E);
    if (i == 0) {
      tensor(layer + "ffn_gate.weight", 12, E, F);
      tensor(layer + "ffn_up.weight", 12, E, F);
      tensor(layer + "ffn_down.weight", 12, F, E);
    } else {
      tensor(layer + "ffn_gate_inp.weight", 0, E, X);
      if (!direct)
        tensor(layer + "exp_probs_b.bias", 0, X);
      tensor(layer + "ffn_gate_exps.weight", 12, E, F, X);
      tensor(layer + "ffn_up_exps.weight", 12, E, F, X);
      tensor(layer + "ffn_down_exps.weight", 12, F, E, X);
      tensor(layer + "ffn_gate_shexp.weight", 12, E, F);
      tensor(layer + "ffn_up_shexp.weight", 12, E, F);
      tensor(layer + "ffn_down_shexp.weight", 12, F, E);
    }
  }
  return c;
}

#ifdef LOOM_PORT_TEST_HAS_SPIRV
TEST(DeepSeek2Configuration, MaterializesPortableAbsorbedAttention) {
  std::string ir;
  testing::CheckPlatformMaterialization(LatentCatalog(false), &ir, 17,
                                        "spirv:vulkan1.3+coop-matrix");
  EXPECT_NE(ir.find("attend_latent_prefix"), std::string::npos);
  EXPECT_NE(ir.find("llm.portable.attention.mma_prefill"), std::string::npos);
}
#endif

TEST(DeepSeek2Configuration, SelectsNativePartitionedAbsorbedDecode) {
  for (uint64_t rank : {64, 256, 512}) {
    SCOPED_TRACE(rank);
    std::string ir;
    testing::CheckPlatformMaterialization(
        LatentCatalog(false, 512, 256, 32, 1, 1, rank), &ir, 1,
        "amdgpu:gfx1151");
    const bool native =
        ir.find("kernel.launch @llm.gfx11.attention.latent_decode_part") !=
        std::string::npos;
    EXPECT_EQ(native, rank != 64);
  }
}

TEST(DeepSeek2Configuration, MaterializesLowRankAndDirectQueryLayouts) {
  for (bool direct : {false, true}) {
    model::ModelDescriptor model;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        model::LoadModelDescriptor(LatentCatalog(direct), &model, &error))
        << error;
    EXPECT_EQ(model.low_rank_attention->query_rank, direct ? 0u : 256u);
    EXPECT_EQ(model.low_rank_attention->kv_rank, 64u);
    EXPECT_EQ(model.routed_experts->leading_dense_layers, 1u);
    EXPECT_FLOAT_EQ(model.low_rank_attention->score_scale, 1 / std::sqrt(96.f));
    ASSERT_TRUE(
        DeriveConfiguration(model, "latent.gguf", {8, 512}, &facts, &error))
        << error;
    EXPECT_NE(facts.source.find("loom_port.serving.kv_size = 96"),
              std::string::npos);
    EXPECT_NE(facts.source.find("loom_port.model.qk_nope_head_dim = 64"),
              std::string::npos);
    testing::CheckPlatformMaterialization(model, nullptr, 8);
  }
}

TEST(DeepSeek2Configuration,
     MaterializesGroupedScaledExpertsAtWideHiddenSizes) {
  testing::CheckPlatformMaterialization(
      LatentCatalog(true, 5120, 1536, 160, 8, 3), nullptr, 8);
  testing::CheckPlatformMaterialization(
      LatentCatalog(false, 7168, 2048, 256, 8, 4), nullptr, 8);
}

TEST(DeepSeek2Configuration, RejectsNonHeadwiseKeyMatrix) {
  auto catalog = LatentCatalog(false);
  const auto weight = std::find_if(
      catalog.tensors.begin(), catalog.tensors.end(), [](const auto &record) {
        return record.name == "blk.0.attn_k_b.weight";
      });
  ASSERT_NE(weight, catalog.tensors.end());
  weight->rank = 2;
  weight->normalized_extents = {64, 128, 1, 1};
  model::ModelDescriptor model;
  std::string error;
  EXPECT_FALSE(model::LoadModelDescriptor(catalog, &model, &error));
  EXPECT_NE(error.find("blk.0.attn_k_b.weight"), std::string::npos);
}
} // namespace
} // namespace hrx::loom_port
