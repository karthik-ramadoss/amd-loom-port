// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/laguna_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <set>
namespace hrx::loom_port {
namespace {
[[maybe_unused]] model::MetadataRecord &Field(model::GgufCatalog &c,
                                              const std::string &key) {
  auto i = std::find_if(c.metadata.begin(), c.metadata.end(),
                        [&](const auto &f) { return f.key == key; });
  if (i == c.metadata.end())
    std::abort();
  return *i;
}
[[maybe_unused]] model::TensorBinding &
Binding(model::ModelDescriptor &m, const std::string &role, size_t layer = 1) {
  auto &ts = m.layers[layer].tensors;
  auto i = std::find_if(ts.begin(), ts.end(),
                        [&](const auto &t) { return t.role == role; });
  if (i == ts.end())
    std::abort();
  return *i;
}
void CheckOriginal(const model::GgufCatalog &c,
                   const model::ModelDescriptor &m) {
  std::string error;
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->leading_dense_layers, 1u);
  EXPECT_EQ(m.routed_experts->shared_feed_forward_width, 512u);
  EXPECT_EQ(m.rope.width, 64u);
  EXPECT_EQ(m.rope.original_context, 8192u);
  EXPECT_FLOAT_EQ(m.rope.yarn_low, 7);
  EXPECT_FLOAT_EQ(m.rope.yarn_high, 18);
  EXPECT_FLOAT_EQ(m.rope.yarn_amplitude, 1.3465735912322998f);
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    EXPECT_EQ(l.query_heads, i % 4 ? 64u : 48u);
    EXPECT_EQ(l.kv_heads, 8u);
    EXPECT_EQ(l.rope_width, i % 4 ? 128u : 64u);
    EXPECT_EQ(l.attention_window, i % 4 ? 512u : 0u);
    EXPECT_EQ(l.rope_base, i % 4 ? 10000 : 500000);
  }
  for (uint32_t rows : {1, 17, 128}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture.gguf", {rows, 640}, &f, &error))
        << error;
    ASSERT_EQ(f.parameters.size(), c.tensors.size());
    std::set<std::string> names;
    for (const auto &p : f.parameters) {
      EXPECT_TRUE(names.insert(p.tensor.name).second);
      const auto *t = model::FindTensor(c, p.tensor.name);
      ASSERT_NE(t, nullptr);
      EXPECT_EQ(p.tensor.rank, t->rank);
      EXPECT_EQ(p.tensor.normalized_extents, t->normalized_extents);
      EXPECT_EQ(p.tensor.byte_size, t->byte_size);
      EXPECT_EQ(p.tensor.absolute_offset, t->absolute_offset);
      EXPECT_EQ(p.tensor.storage_type, t->storage_type);
    }
    EXPECT_NE(f.source.find("@loom_port.config.layer_info"), std::string::npos);
    EXPECT_NE(f.source.find("@loom_port.config.layer_shared_ffn"),
              std::string::npos);
  }
}
#ifndef LOOM_PORT_LAGUNA_REAL_ASSETS
TEST(PlatformMaterialization, laguna) {
  for (uint64_t rows : {1, 17, 64, 129, 512}) {
    std::string ir;
    ::hrx::loom_port::testing::CheckPlatformMaterialization(
        testing::laguna::Catalog(), &ir, rows);
    EXPECT_EQ(ir.find("kernel.launch @llm.platform.paired_projection[") !=
                  std::string::npos,
              rows > 16);
  }
}
TEST(PlatformMaterialization, lagunaGroupedPrefillPreservesSmallDecode) {
  {
    std::string ir;
    testing::CheckPlatformMaterialization(testing::laguna::Catalog(), &ir, 256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
  }
}

TEST(LagunaConfiguration, CorrectedRoutingFanoutIsBoundedByCapacity) {
  for (const auto fanout : {9u, 10u, 16u, 17u}) {
    auto catalog = testing::laguna::Catalog();
    Field(catalog, "laguna.expert_used_count").scalar = uint64_t{fanout};
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    EXPECT_EQ(
        DeriveConfiguration(descriptor, "fixture", {17, 32768}, &facts, &error),
        fanout <= 16)
        << error;
  }
}

TEST(LagunaConfiguration, PreservesDenseRoutedSharedAndBothAttentionProfiles) {
  const auto c = testing::laguna::Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 5u);
  ASSERT_EQ(c.tensors.size(), 83u);
  CheckOriginal(c, m);
}
TEST(LagunaConfiguration, UnusedResolvedAnnotationsDoNotRestrictSelectedMath) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::laguna::Catalog(), &original, &error))
      << error;
  ConfigurationFacts expected;
  ASSERT_TRUE(DeriveConfiguration(original, "fixture.gguf", {17, 640},
                                  &expected, &error))
      << error;
  for (uint64_t annotation : {0u, 7u}) {
    auto m = original;
    m.routed_experts->shared_expert_count = annotation;
    m.training_context = annotation ? 65536 : 0;
    for (auto &l : m.layers) {
      l.attention_ordinal = annotation;
      l.rope_enabled = annotation != 0;
    }
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(m, "fixture.gguf", {17, 640}, &facts, &error))
        << error;
    EXPECT_EQ(facts.source, expected.source);
    EXPECT_EQ(facts.parameters.size(), expected.parameters.size());
  }
}
TEST(LagunaConfiguration, MaterializesAlternateAttentionGeometryAndFormats) {
  testing::CheckPlatformMaterialization(
      testing::laguna::Catalog(5, 40, 56, 384, true, 2, 4096, 768));
}
TEST(LagunaConfiguration, RejectsMalformedFactsTransactionally) {
  const auto c = testing::laguna::Catalog();
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &original, &error)) << error;
  for (int test = 0; test < 28; ++test) {
    SCOPED_TRACE(test);
    auto m = original;
    ConfigurationSettings s{17, 640};
    switch (test) {
    case 0:
      m.rope.original_context = 0;
      break;
    case 1:
      m.rope.yarn_low = std::numeric_limits<float>::quiet_NaN();
      break;
    case 2:
      m.rope.yarn_high = std::numeric_limits<float>::infinity();
      break;
    case 3:
      m.rope.yarn_low = -1;
      break;
    case 4:
      m.rope.yarn_low = m.rope.yarn_high + 1;
      break;
    case 5:
      m.rope.yarn_high = 64;
      break;
    case 6:
      m.layers[1].query_heads = 130;
      break;
    case 7:
      m.layers[0].query_heads = 64;
      break;
    case 8:
      m.layers[1].rope_width = 64;
      break;
    case 9:
      m.layers[0].rope_width = 128;
      break;
    case 10:
      m.layers[1].attention_window = 513;
      break;
    case 11:
      m.layers[0].attention_window = 512;
      break;
    case 12:
      m.routed_experts->shared_feed_forward_width = 1024;
      break;
    case 13:
      m.routed_experts->experts_per_token = 17;
      break;
    case 14:
      Binding(m, "expert_gate").tensor.rank = 2;
      break;
    case 15:
      --Binding(m, "expert_down").tensor.byte_size;
      break;
    case 16:
      Binding(m, "expert_bias").tensor.storage_type = 1;
      break;
    case 17:
      Binding(m, "shared_gate").tensor.storage_type = 12;
      break;
    case 18:
      Binding(m, "attention_gate").tensor.normalized_extents[1] = 2048;
      break;
    case 19:
      Binding(m, "ffn_gate", 0).tensor.storage_type = 14;
      break;
    case 20:
      m.layers[1].tensors.erase(
          std::find_if(m.layers[1].tensors.begin(), m.layers[1].tensors.end(),
                       [](const auto &t) { return t.role == "expert_bias"; }));
      break;
    case 21:
      m.output_tied_to_embedding = true;
      break;
    case 22:
      m.layers[1].rope_base = 500000;
      break;
    case 23:
      s.context_capacity = 262145;
      break;
    case 26:
      m.layers[1].recurrent_ordinal = 0;
      break;
    case 27:
      m.layers[1].convolution_ordinal = 0;
      break;
    case 25: {
      auto &router = Binding(m, "expert_router").tensor;
      router.storage_type = 30;
      ASSERT_TRUE(
          model::EncodedTensorByteSize(30, 2048, 256, &router.byte_size));
      break;
    }
    case 24:
      m.routed_experts->leading_dense_layers = 0;
      break;
    }
    ConfigurationFacts f;
    f.source = "preserved";
    EXPECT_FALSE(DeriveConfiguration(m, "fixture.gguf", s, &f, &error));
    EXPECT_EQ(f.source, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
TEST(LagunaReader, RejectsUnsupportedRoutingAndMissingRoles) {
  for (int test = 0; test < 12; ++test) {
    SCOPED_TRACE(test);
    auto c = testing::laguna::Catalog();
    switch (test) {
    case 0:
      Field(c, "laguna.expert_gating_func").scalar = uint64_t{1};
      break;
    case 1:
      Field(c, "laguna.expert_weights_norm").scalar = false;
      break;
    case 2:
      Field(c, "laguna.expert_weights_scale").scalar = 1.0;
      break;
    case 3:
      Field(c, "laguna.leading_dense_block_count").scalar = uint64_t{2};
      break;
    case 4:
      Field(c, "laguna.attention.head_count").elements.pop_back();
      break;
    case 5:
      Field(c, "laguna.attention.head_count").elements_omitted = true;
      break;
    case 6:
      c.metadata.push_back({"laguna.expert_shared_count", 4, uint64_t{2}});
      break;
    case 7:
      c.metadata.push_back(
          {"laguna.attention.sliding_window_pattern", 4, uint64_t{3}});
      break;
    case 8:
      c.tensors.erase(
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.1.exp_probs_b.bias";
          }));
      break;
    case 9:
      c.tensors.erase(
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.0.ffn_down.weight";
          }));
      break;
    case 10:
      c.tensors.erase(
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.1.ffn_down_shexp.weight";
          }));
      break;
    case 11: {
      auto i =
          std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "blk.1.ffn_down_exps.weight";
          });
      i->rank = 2;
      break;
    }
    }
    model::ModelDescriptor m;
    m.name = "preserved";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    EXPECT_EQ(m.name, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
#else
TEST(LagunaRealAssets, All678RecordsAnd40LayerProfiles) {
  const char *p = std::getenv("HRX_LAGUNA_GGUF");
  ASSERT_TRUE(p && *p);
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(p, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_EQ(c.tensors.size(), 678u);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 40u);
  CheckOriginal(c, m);
}
#endif
} // namespace
} // namespace hrx::loom_port
