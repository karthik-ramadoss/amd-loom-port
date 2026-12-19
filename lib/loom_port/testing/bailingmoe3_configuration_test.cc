// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/bailingmoe3_fixture.h"
#include "tools/model/model_descriptor.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace hrx::loom_port {
namespace {

TEST(BailingMoe3Configuration, SeparatesRecurrentAndAttentionArenas) {
  model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::BailingMoe3Catalog(), &model, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(model, "fixture.gguf", {17, 1024}, &facts, &error))
      << error;
  EXPECT_NE(facts.source.find("@loom_port.serving.layer_count = 1"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.kda.history_bytes = 6144"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.serving.recurrent_bytes = 71680"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.absorbed_adjacent_rope = 1"),
            std::string::npos);
  EXPECT_TRUE(facts.pool_geometry_valid);
}

TEST(BailingMoe3Configuration, SectionedYarnUsesOrdinaryRotaryScale) {
  auto catalog = testing::BailingMoe3Catalog(true);
  catalog.metadata.push_back(
      {"bailingmoe3.rope.scaling.type", 8, std::string("yarn")});
  catalog.metadata.push_back({"bailingmoe3.rope.scaling.factor", 6, 4.0});
  catalog.metadata.push_back(
      {"bailingmoe3.rope.scaling.original_context_length", 4,
       uint64_t{262144}});
  catalog.metadata.push_back(
      {"bailingmoe3.rope.scaling.yarn_log_multiplier", 6, 1.0});
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  EXPECT_FLOAT_EQ(descriptor.rope.yarn_amplitude, 1);
  ASSERT_TRUE(descriptor.low_rank_attention);
  EXPECT_FLOAT_EQ(descriptor.low_rank_attention->score_scale,
                  1 / std::sqrt(96.f));
  descriptor.training_context = 40960;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {512, 40960}, &facts, &error))
      << error;
  EXPECT_NE(facts.source.find("@loom_port.model.rope_yarn = 1 : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.absorbed_adjacent_rope = 0"),
            std::string::npos);
}

TEST(BailingMoe3Configuration, RejectsUnsafeDecayAndAmbiguousProjection) {
  {
    auto catalog = testing::BailingMoe3Catalog();
    catalog.metadata.push_back({"bailingmoe3.kda.safe_gate", 7, false});
    model::ModelDescriptor model;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(catalog, &model, &error));
    EXPECT_NE(error.find("vector-decay recurrence geometry"),
              std::string::npos);
  }
  {
    auto catalog = testing::BailingMoe3Catalog();
    const auto original = std::find_if(
        catalog.tensors.begin(), catalog.tensors.end(),
        [](const auto &tensor) { return tensor.name == "blk.0.ssm_f.weight"; });
    ASSERT_NE(original, catalog.tensors.end());
    auto duplicate = *original;
    duplicate.name = "blk.0.ssm_f_a.weight";
    catalog.tensors.push_back(std::move(duplicate));
    model::ModelDescriptor model;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(catalog, &model, &error));
    EXPECT_NE(error.find("exactly one vector-decay projection"),
              std::string::npos);
  }
}

} // namespace
} // namespace hrx::loom_port
