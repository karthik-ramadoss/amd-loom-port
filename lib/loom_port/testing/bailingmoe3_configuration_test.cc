// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/bailingmoe3_fixture.h"
#include "tools/model/model_descriptor.h"

#include "gtest/gtest.h"

#include <algorithm>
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
