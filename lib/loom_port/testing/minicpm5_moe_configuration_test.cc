// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/minicpm5_moe_fixture.h"
#include "lib/loom_port/testing/platform_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>

namespace hrx::loom_port {
namespace {
TEST(MiniCpm5MoeConfiguration, PreservesGraphSemanticsAndMaterializes) {
  auto catalog = testing::minicpm5_moe::Catalog();
  model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
  ASSERT_EQ(model.family, "minicpm5_moe");
  ASSERT_EQ(model.layers.size(), 2u);
  EXPECT_EQ(model.embedding_width, 2048u);
  EXPECT_EQ(model.key_head_width, 128u);
  EXPECT_EQ(model.layers[0].query_heads, 32u);
  EXPECT_EQ(model.layers[0].kv_heads, 2u);
  ASSERT_TRUE(model.routed_experts);
  EXPECT_EQ(model.routed_experts->expert_count, 160u);
  EXPECT_EQ(model.routed_experts->experts_per_token, 16u);
  EXPECT_EQ(model.routed_experts->feed_forward_width, 512u);
  EXPECT_EQ(model.routed_experts->shared_feed_forward_width, 512u);
  EXPECT_EQ(model.routed_experts->leading_dense_layers, 1u);
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(model, "fixture.gguf", {512, 32768}, &facts, &error))
      << error;
  EXPECT_NE(facts.source.find("@loom_port.model.experts_per_token = 16"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.leading_dense_layers = 1"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.corrected_shared_router = 1"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.shared_expert_gate = 0"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.shared_router_scale = "),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.config.layer_gate"),
            std::string::npos);
  testing::CheckPlatformMaterialization(model, nullptr, 512);
}

TEST(MiniCpm5MoeConfiguration, RejectsMissingCorrectionAndWrongFanout) {
  for (int trial = 0; trial < 2; ++trial) {
    auto catalog = testing::minicpm5_moe::Catalog();
    if (trial == 0) {
      auto found = std::find_if(
          catalog.tensors.begin(), catalog.tensors.end(),
          [](const auto &t) { return t.name == "blk.1.exp_probs_b.bias"; });
      ASSERT_NE(found, catalog.tensors.end());
      catalog.tensors.erase(found);
    } else {
      for (auto &entry : catalog.metadata)
        if (entry.key == "minicpm5_moe.expert_used_count")
          entry.scalar = uint64_t{17};
    }
    model::ModelDescriptor model;
    std::string error;
    const bool loaded = model::LoadModelDescriptor(catalog, &model, &error);
    if (trial == 0) {
      EXPECT_FALSE(loaded);
    } else {
      ASSERT_TRUE(loaded) << error;
      ConfigurationFacts facts;
      EXPECT_FALSE(DeriveConfiguration(model, "invalid.gguf", {17, 512}, &facts,
                                       &error));
    }
    EXPECT_FALSE(error.empty());
  }
}
} // namespace
} // namespace hrx::loom_port
