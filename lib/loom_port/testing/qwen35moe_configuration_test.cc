// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/testing/qwen_routed_gdn_fixture.h"
#include "lib/loom_port/testing/publication_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/linking.h"
#include "loomc/target/amdgpu.h"
#include <filesystem>
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
namespace hrx::loom_port {
namespace {
using testing::QwenRoutedGdnCatalog;
using testing::RelayoutQwenRoutedGdn;

class Qwen35MoePlatformMaterialization
    : public ::testing::TestWithParam<uint64_t> {};
TEST_P(Qwen35MoePlatformMaterialization, MaterializesActualRows) {
  const uint64_t rows = GetParam();
  std::string ir;
  // One cycle of recurrent and attention layers covers projection selection.
  testing::CheckPlatformMaterialization(QwenRoutedGdnCatalog(2048, 512, 4), &ir,
                                        rows);
  EXPECT_EQ(ir.find("kernel.launch @llm.platform.paired_projection[") !=
                std::string::npos,
            rows > 16);
  // All public buckets survive. Independent bodies are needed only below
  // capacity, where the wrapper would otherwise change the execution row count.
  for (uint64_t bucket : {2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
    const auto name = "@generated.qwen_t" + std::to_string(bucket) + "_epoch()";
    const auto start = ir.find(name);
    ASSERT_NE(start, std::string::npos) << name;
    const auto end = ir.find("\n}", start);
    ASSERT_NE(end, std::string::npos) << name;
    const auto body = std::string_view(ir).substr(start, end - start);
    EXPECT_EQ(body.find("command.launch @generated.qwen_epoch(") !=
                  std::string_view::npos,
              bucket >= rows)
        << name;
  }
}
INSTANTIATE_TEST_SUITE_P(Geometries, Qwen35MoePlatformMaterialization,
                         ::testing::Values(1u, 17u, 64u, 129u, 512u));

TEST(PlatformMaterialization, qwen35moeGroupedPrefillPreservesSmallDecode) {
  {
    std::string ir;
    testing::CheckPlatformMaterialization(
        QwenRoutedGdnCatalog(2048, 512, 4, 14), &ir, 129);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_r8_swiglu_64["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_r8_down_32["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_down_w1_small["),
              std::string::npos);
  }
  {
    std::string ir;
    testing::CheckPlatformMaterialization(
        QwenRoutedGdnCatalog(2048, 512, 4, 14), &ir, 256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_down_w1_small["),
              std::string::npos);
  }
  {
    std::string ir;
    testing::CheckPlatformMaterialization(QwenRoutedGdnCatalog(2048, 512, 4),
                                          &ir, 256);
    EXPECT_EQ(ir.find("kernel.launch @llm.experts.indexed_r8_down_"),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_down_w1_small["),
              std::string::npos);
  }
  {
    std::string ir;
    testing::CheckPlatformMaterialization(QwenRoutedGdnCatalog(3072, 1024, 4),
                                          &ir, 256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
    EXPECT_EQ(ir.find("kernel.launch @llm.experts.indexed_r8_swiglu_"),
              std::string::npos);
  }
}

TEST(PlatformMaterialization, MixedCodecPrefillClipsUnusedGroupedRows) {
  auto catalog = QwenRoutedGdnCatalog(2048, 512, 4, 13);
  RelayoutQwenRoutedGdn(catalog);
  std::string ir;
  testing::CheckPlatformMaterialization(catalog, &ir, 512);
  const auto launch = ir.find(
      "kernel.launch @llm.platform.experts.grouped_generic_swiglu_large[");
  ASSERT_NE(launch, std::string::npos);
  const auto end = ir.find('\n', launch);
  ASSERT_NE(end, std::string::npos);
  EXPECT_NE(std::string_view(ir).substr(launch, end - launch).find("%yes"),
            std::string_view::npos);
}

TEST(PlatformMaterialization, IndexedR8AcceptsAlignedExpertWidth) {
  std::string ir;
  testing::CheckPlatformMaterialization(QwenRoutedGdnCatalog(2048, 768, 4, 14),
                                        &ir, 129);
  EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_r8_swiglu_64["),
            std::string::npos);
  EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_r8_down_32["),
            std::string::npos);
}

TEST(Qwen35Moe, WiderRoutedGeometryUsesExistingConfigurationFacts) {
  auto c = QwenRoutedGdnCatalog(3072);
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 128}, &f, &error))
      << error;
  EXPECT_EQ(m.layers.size(), 48u);
  EXPECT_EQ(f.parameters.size(), 879u);
  EXPECT_NE(f.source.find("@loom_port.model.hidden_size = 3072"),
            std::string::npos);
  EXPECT_NE(f.source.find("@qwen.model.ffn_size = 1024"), std::string::npos);
  EXPECT_NE(f.source.find("@qwen.model.gdn_value_heads = 64"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loom_port.model.query_heads = 32"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loom_port.model.attention_layer_count = 12"),
            std::string::npos);
  m.layers.pop_back();
  EXPECT_TRUE(DeriveConfiguration(m, "fixture", {17, 128}, &f, &error));
  m.layers.back().index++;
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 128}, &f, &error));
  c = QwenRoutedGdnCatalog(3072);
  for (auto &v : c.metadata)
    if (v.key == "qwen35moe.expert_shared_feed_forward_length")
      v.scalar = uint64_t(512);
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
}

TEST(Qwen35Moe, CorrelatedSiblingRoleTuplesRemainIndependentPerLayer) {
  const std::vector<std::array<uint32_t, 6>> tuples = {
      {12, 12, 12, 8, 8, 8},    {12, 12, 14, 12, 12, 14},
      {12, 12, 12, 12, 12, 12}, {12, 14, 14, 8, 8, 8},
      {12, 14, 13, 8, 8, 8},    {12, 14, 12, 8, 8, 8},
      {12, 12, 14, 8, 8, 8},    {14, 8, 8, 8, 8, 8},
      {12, 12, 12, 14, 14, 14}};
  const std::array<const char *, 6> roles = {
      "ffn_gate_exps.weight",  "ffn_up_exps.weight",  "ffn_down_exps.weight",
      "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
  auto c = QwenRoutedGdnCatalog();
  for (unsigned layer = 0; layer < 40; ++layer)
    for (size_t role = 0; role < roles.size(); ++role) {
      const auto name = "blk." + std::to_string(layer) + "." + roles[role];
      auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                             [&](const auto &t) { return t.name == name; });
      ASSERT_NE(it, c.tensors.end());
      it->storage_type = tuples[layer % tuples.size()][role];
    }
  RelayoutQwenRoutedGdn(c);
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  for (unsigned layer = 0; layer < 40; ++layer)
    for (size_t role = 0; role < roles.size(); ++role) {
      const auto name = "blk." + std::to_string(layer) + "." + roles[role];
      auto it =
          std::find_if(f.parameters.begin(), f.parameters.end(),
                       [&](const auto &p) { return p.tensor.name == name; });
      ASSERT_NE(it, f.parameters.end());
      EXPECT_EQ(it->tensor.storage_type, tuples[layer % tuples.size()][role]);
    }
}

TEST(Qwen35Moe, ReusedMtpExclusionPreservesOrdinaryLayers) {
  for (uint64_t width : {2048u, 3072u}) {
    const uint64_t layers = width == 3072 ? 48 : 40;
    auto c = QwenRoutedGdnCatalog(width);
    for (auto &field : c.metadata)
      if (field.key == "qwen35moe.block_count")
        field.scalar = uint64_t(layers + 1);
    c.metadata.push_back({"qwen35moe.nextn_predict_layers", 4, uint64_t(1)});
    // An auxiliary source tensor remains physical input, never an ordinary
    // role.
    auto tail =
        *std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
          return t.name == "blk.0.ffn_down_exps.weight";
        });
    tail.name = "blk." + std::to_string(layers) + ".ffn_down_exps.weight";
    c.tensors.push_back(tail);
    RelayoutQwenRoutedGdn(c);
    model::ModelDescriptor m;
    ConfigurationFacts f;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
        << error;
    EXPECT_EQ(m.stored_layer_count, layers + 1);
    EXPECT_EQ(m.layers.size(), layers);
    EXPECT_EQ(f.parameters.size(), width == 3072 ? 879u : 733u);
    for (const auto &p : f.parameters)
      EXPECT_NE(p.tensor.name.find("blk." + std::to_string(layers) + "."), 0u);
    c.metadata.back().scalar = uint64_t(layers + 1);
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
  }
}

TEST(Qwen35Moe, ValidEncodedBytesCannotBypassRoleSpecificTypePolicy) {
  const std::vector<std::pair<const char *, uint32_t>> invalid = {
      {"ffn_gate_exps.weight", 0}, {"ffn_up_exps.weight", 0},
      {"ffn_down_exps.weight", 0}, {"ffn_gate_shexp.weight", 0},
      {"ffn_up_shexp.weight", 0},  {"ffn_down_shexp.weight", 0}};
  for (auto [suffix, tag] : invalid) {
    auto c = QwenRoutedGdnCatalog();
    const auto name = "blk.39." + std::string(suffix);
    auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                           [&](const auto &t) { return t.name == name; });
    ASSERT_NE(it, c.tensors.end());
    it->storage_type = tag;
    RelayoutQwenRoutedGdn(c);
    model::ModelDescriptor m;
    ConfigurationFacts f;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << suffix;
    // Programmatic callers receive the same capability rejection.
    ASSERT_TRUE(model::LoadModelDescriptor(QwenRoutedGdnCatalog(), &m, &error))
        << error;
    auto &bindings = m.layers.back().tensors;
    auto binding = std::find_if(bindings.begin(), bindings.end(),
                                [&](auto &b) { return b.tensor.name == name; });
    ASSERT_NE(binding, bindings.end());
    binding->tensor = *it;
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
        << suffix << " tag " << tag;
  }
}

TEST(Qwen35Moe, CompleteFactsPreserveHybridOrdinalsAndTrueExpertRanks) {
  auto c = QwenRoutedGdnCatalog();
  model::ModelDescriptor m;
  std::string error;
  ConfigurationFacts f;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  ASSERT_EQ(m.layers.size(), 40u);
  ASSERT_TRUE(m.routed_experts);
  unsigned gdn = 0, attention = 0;
  for (auto &l : m.layers) {
    EXPECT_EQ(l.feed_forward_width, 512u);
    if ((l.index + 1) % 4)
      EXPECT_EQ(l.recurrent_ordinal, gdn++);
    else
      EXPECT_EQ(l.attention_ordinal, attention++);
    for (auto &t : l.tensors)
      if (t.role == "expert_gate") {
        EXPECT_EQ(t.tensor.rank, 3u);
        EXPECT_EQ(t.tensor.normalized_extents[2], 256);
        EXPECT_EQ(t.tensor.byte_size, 150994944u);
      }
  }
  EXPECT_EQ(gdn, 30u);
  EXPECT_EQ(attention, 10u);
  EXPECT_NE(f.source.find("@loom_port.config.layer_experts"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loom_port.config.layer_shared_ffn"),
            std::string::npos);
  EXPECT_EQ(f.source.find("@loom_port.config.layer_ffn("), std::string::npos);
  EXPECT_EQ(f.parameters.size(), 733u);
}
TEST(Qwen35Moe, MixedExpertDownFormatsPreserveEachLayerBinding) {
  auto c = QwenRoutedGdnCatalog();
  const std::string suffix = ".ffn_down_exps.weight";
  for (auto &t : c.tensors) {
    if (t.name.size() >= suffix.size() &&
        t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) ==
            0) {
      const auto end = t.name.find('.', 4);
      const auto layer = std::stoul(t.name.substr(4, end - 4));
      t.storage_type = layer == 0 ? 12 : layer < 37 ? 13 : 14;
    }
  }
  uint64_t next = 4096;
  for (auto &t : c.tensors) {
    const uint64_t elements = uint64_t(t.normalized_extents[0]) *
                              uint64_t(t.normalized_extents[1]) *
                              uint64_t(t.normalized_extents[2]);
    const uint64_t block_bytes = t.storage_type == 13 ? 176 : 210;
    if (t.storage_type == 13 || t.storage_type == 14)
      t.byte_size = elements / 256 * block_bytes;
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
  }
  c.file_size = next;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  ASSERT_EQ(m.layers.size(), 40u);
  for (const auto &layer : m.layers) {
    const auto tag = layer.index == 0 ? 12u : layer.index < 37 ? 13u : 14u;
    const auto down =
        std::find_if(layer.tensors.begin(), layer.tensors.end(),
                     [](const auto &t) { return t.role == "expert_down"; });
    ASSERT_NE(down, layer.tensors.end());
    EXPECT_EQ(down->tensor.storage_type, tag);
    EXPECT_EQ(down->tensor.byte_size, uint64_t(512) * 2048 * 256 / 256 *
                                          (tag == 12   ? 144
                                           : tag == 13 ? 176
                                                       : 210));
  }
  EXPECT_EQ(f.parameters.size(), 733u);
}

TEST(Qwen35Moe, RejectsMissingRankExtentAndPerLayerEncodingChanges) {
  for (const char *suffix :
       {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
        "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"}) {
    auto c = QwenRoutedGdnCatalog();
    auto name = std::string("blk.39.") + suffix;
    auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                           [&](auto &t) { return t.name == name; });
    ASSERT_NE(it, c.tensors.end());
    c.tensors.erase(it);
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << name;
  }
  for (int mutation = 0; mutation < 4; ++mutation) {
    auto c = QwenRoutedGdnCatalog();
    auto &t = *std::find_if(c.tensors.begin(), c.tensors.end(), [](auto &t) {
      return t.name == "blk.39.ffn_down_exps.weight";
    });
    if (mutation == 0)
      t.rank = 2;
    if (mutation == 1)
      t.normalized_extents[2] = 128;
    if (mutation == 2)
      t.byte_size--;
    if (mutation == 3)
      t.storage_type = 14;
    model::ModelDescriptor m;
    std::string error;
    ConfigurationFacts f;
    bool accepted = model::LoadModelDescriptor(c, &m, &error);
    if (accepted)
      accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
    EXPECT_FALSE(accepted) << mutation;
  }
}
TEST(Qwen35Moe, GroupedSharedRouterPreservesPerLayerStorage) {
  auto c = QwenRoutedGdnCatalog(2048, 512, 4, 8, 8, true);
  for (auto &tensor : c.tensors) {
    if (tensor.name == "blk.0.ffn_gate_inp_shexp.weight")
      tensor.storage_type = 0;
    if (tensor.name == "blk.1.ffn_gate_inp_shexp.weight")
      tensor.storage_type = 30;
  }
  testing::RelayoutQwenRoutedGdn(c);
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {}, &f, &error)) << error;
  const auto gate = [&](std::string_view name) {
    return std::find_if(f.parameters.begin(), f.parameters.end(),
                        [&](const auto &p) { return p.tensor.name == name; });
  };
  const auto first = gate("blk.0.ffn_gate_inp_shexp.weight");
  const auto second = gate("blk.1.ffn_gate_inp_shexp.weight");
  ASSERT_NE(first, f.parameters.end());
  ASSERT_NE(second, f.parameters.end());
  EXPECT_EQ(first->tensor.storage_type, 0u);
  EXPECT_EQ(first->tensor.byte_size, 8192u);
  EXPECT_EQ(second->tensor.storage_type, 30u);
  EXPECT_EQ(second->tensor.byte_size, 4096u);
}

TEST(Qwen35Moe, AcceptsDescriptorNormalizedScalarGateMatrix) {
  auto c = QwenRoutedGdnCatalog();
  for (auto &t : c.tensors)
    if (t.name == "blk.39.ffn_gate_inp_shexp.weight")
      t.rank = 2;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_TRUE(DeriveConfiguration(m, "fixture", {}, &f, &error)) << error;
}
TEST(Qwen35Moe, RejectsEveryLateLayerRoleWithInvalidRankExtentTagOrRange) {
  for (const char *suffix :
       {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
        "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"})
    for (int mutation = 0; mutation < 5; ++mutation) {
      auto c = QwenRoutedGdnCatalog();
      auto name = std::string("blk.39.") + suffix;
      auto &t = *std::find_if(c.tensors.begin(), c.tensors.end(),
                              [&](auto &t) { return t.name == name; });
      if (mutation == 0)
        t.rank = 4;
      if (mutation == 1)
        t.normalized_extents[0]--;
      if (mutation == 2)
        t.byte_size--;
      if (mutation == 3)
        t.storage_type = 1;
      if (mutation == 4)
        t.absolute_offset = UINT64_MAX - 2;
      model::ModelDescriptor m;
      ConfigurationFacts f;
      std::string error;
      bool accepted = model::LoadModelDescriptor(c, &m, &error);
      if (accepted)
        accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
      EXPECT_FALSE(accepted) << name << " mutation " << mutation;
    }
}
TEST(Qwen35Moe, NonCheckpointLayerCountUsesActualOrdinalBounds) {
  auto c = QwenRoutedGdnCatalog();
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  m.layers.pop_back();
  EXPECT_TRUE(DeriveConfiguration(m, "fixture", {}, &f, &error)) << error;
  m.layers.front().recurrent_ordinal = 1;
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {}, &f, &error));
}
TEST(Qwen35Moe, CapabilityIntersectionDependsOnActualDownEncoding) {
  for (uint64_t E : {2048u, 2304u, 2560u, 2816u, 3072u})
    for (uint64_t F :
         {512u, 640u, 768u, 896u, 1024u, 1152u, 1280u, 1408u, 1536u})
      for (uint32_t tag : {8u, 12u, 13u, 14u}) {
        SCOPED_TRACE(std::to_string(E) + "/" + std::to_string(F) + "/" +
                     std::to_string(tag));
        auto c = QwenRoutedGdnCatalog(E, F, 4, tag);
        RelayoutQwenRoutedGdn(c);
        const bool expected =
            F % 256 == 0 &&
            (tag == 8 ? (F <= 1024 || (F == 1536 && E <= 2304))
                      : (F % 256 == 0 && ((F <= 1024 && E % 1024 == 0) ||
                                          (F == 1536 && E == 2048))));
        model::ModelDescriptor m;
        ConfigurationFacts facts;
        std::string error;
        const bool admitted = model::LoadModelDescriptor(c, &m, &error);
        EXPECT_EQ(admitted, expected) << error;
        if (admitted)
          EXPECT_TRUE(
              DeriveConfiguration(m, "fixture", {17, 128}, &facts, &error))
              << error;
      }
}
TEST(Qwen35Moe, RejectsMisalignedGeometryAndPreservesOutputs) {
  for (uint64_t E : {0u, 1792u, 2049u, 3328u}) {
    auto c = QwenRoutedGdnCatalog();
    for (auto &f : c.metadata)
      if (f.key == "qwen35moe.embedding_length")
        f.scalar = E;
    model::ModelDescriptor m;
    m.family = "unchanged";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    EXPECT_EQ(m.family, "unchanged");
  }
  for (auto mutate : {0, 1, 2, 3, 4, 5}) {
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(
        QwenRoutedGdnCatalog(2304, 768, 4, 8), &m, &error))
        << error;
    if (mutate == 0)
      m.routed_experts->shared_feed_forward_width++;
    if (mutate == 1)
      m.routed_experts->expert_count = 128;
    if (mutate == 2)
      m.layers.front().query_heads = 33;
    if (mutate == 3)
      m.ssm->value_heads = 65;
    if (mutate == 4)
      m.layers.front().tensors.back().tensor.byte_size = UINT64_MAX;
    if (mutate == 5)
      m.layers.front().tensors.back().tensor.normalized_extents[0] = INT64_MAX;
    ConfigurationFacts facts;
    facts.source = "unchanged";
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 128}, &facts, &error))
        << mutate;
    EXPECT_EQ(facts.source, "unchanged");
  }
  auto c = QwenRoutedGdnCatalog(2304, 640, 4, 8, 12);
  RelayoutQwenRoutedGdn(c);
  model::ModelDescriptor m;
  std::string error;
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
}
TEST(Qwen35Moe, LayerCountFollowsRecurrentAndAttentionConsumers) {
  for (uint64_t count : {4u, 8u, 64u}) {
    auto c = QwenRoutedGdnCatalog(2048, 768, count);
    RelayoutQwenRoutedGdn(c);
    model::ModelDescriptor m;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    EXPECT_TRUE(DeriveConfiguration(m, "fixture", {1, 128}, &facts, &error))
        << error;
  }
  for (uint64_t count : {1u, 3u, 65u}) {
    auto c = QwenRoutedGdnCatalog(2048, 768, count);
    RelayoutQwenRoutedGdn(c);
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << count;
  }
}
struct NonCheckpointShape {
  const char *name;
  uint64_t hidden;
  uint64_t expert_width;
  uint32_t down_tag;
  const char *down_launch;
  bool late_pool;
};

bool HasIndexedDownCodec(std::string_view ir, const char *kernel,
                         uint32_t codec) {
  const std::string launch = std::string("kernel.launch @") + kernel + "[";
  const std::string constant =
      "index.constant " + std::to_string(codec) + " : index";
  for (auto pos = ir.find(launch); pos != std::string_view::npos;
       pos = ir.find(launch, pos + launch.size())) {
    const auto start = pos + launch.size();
    const auto end = ir.find(',', start);
    if (end == std::string_view::npos)
      continue;
    const auto assignment = std::string(ir.substr(start, end - start)) + " = ";
    const auto definition = ir.rfind(assignment, pos);
    if (definition != std::string_view::npos &&
        ir.substr(definition + assignment.size(), constant.size()) == constant)
      return true;
  }
  return false;
}

class Qwen35MoeMaterialization
    : public ::testing::TestWithParam<NonCheckpointShape> {};

TEST_P(Qwen35MoeMaterialization, NonCheckpointShapeSelectsExpertDown) {
  const auto &shape = GetParam();
  auto ok = [](loomc_status_t status) {
    const bool success = loomc_status_is_ok(status);
    if (!success) {
      auto m = loomc_status_message(status);
      ADD_FAILURE() << std::string(m.data, m.size);
    }
    loomc_status_free(status);
    return success;
  };
  loomc_target_environment_t *raw_environment = nullptr;
  ASSERT_TRUE(ok(loomc_target_environment_create_amdgpu(
      loomc_allocator_system(), &raw_environment)));
  std::unique_ptr<loomc_target_environment_t,
                  decltype(&loomc_target_environment_release)>
      environment(raw_environment, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment.get();
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(ok(
      loomc_context_create(&options, loomc_allocator_system(), &raw_context)));
  std::unique_ptr<loomc_context_t, decltype(&loomc_context_release)> context(
      raw_context, loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                        &raw_workspace)));
  std::unique_ptr<loomc_workspace_t, decltype(&loomc_workspace_release)>
      workspace(raw_workspace, loomc_workspace_release);
  const auto root = std::filesystem::path(std::getenv("TEST_SRCDIR")) /
                    std::getenv("TEST_WORKSPACE");
  auto c =
      QwenRoutedGdnCatalog(shape.hidden, shape.expert_width, 4, shape.down_tag);
  RelayoutQwenRoutedGdn(c);
  model::ModelDescriptor m;
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ConfigurationSettings settings{17, 128};
  if (shape.late_pool)
    settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ASSERT_TRUE(DeriveConfiguration(m, "synthetic-compile-only", settings, &facts,
                                  &error))
      << error;
  std::vector<std::string> bytecode_launches;
  // The epoch case checks the late pool and provider-format parity. The other
  // cases materialize only the production layer's FFN.
  for (bool bc : {true, false}) {
    if (!shape.late_pool && !bc)
      break;
    SCOPED_TRACE(bc ? "Bytecode provider" : "Source provider");
    const char *product = "block_fixture.loombc";
    if (shape.late_pool)
      product = bc ? "implementation.loombc" : "implementation_text.loom";
    const char *entry = shape.late_pool ? "generated.qwen_epoch"
                                        : "validated.qwen35moe.ffn0_t17";
    loomc_module_t *raw_module = nullptr;
    ASSERT_TRUE(LinkConfiguredProducts(
        context.get(), workspace.get(),
        facts.source + ::hrx::loom_port::testing::StopFacts({}),
        {(root / "lib/architectures/qwen35moe" / product).string(),
         (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
         (root / "lib/platforms/amdgpu/gfx11/wmma_abi.loombc").string(),
         (root / "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
             .string(),
         (root /
          "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc")
             .string(),
         (root /
          "lib/platforms/amdgpu/gfx11/attention_h256_implementation.loombc")
             .string()},
        {entry}, true, &raw_module, &error, nullptr, nullptr,
        facts.runtime_pool_defaults))
        << error;
    std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module(
        raw_module, loomc_module_release);
    if (shape.late_pool)
      for (const auto *capacity : {"4096", "74880", "4613696", "8388608"})
        ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
            context.get(), workspace.get(), raw_module,
            {{"loom_port.attention.pool_capacity", capacity}}, &error))
            << error;
    loomc_source_t *raw_text = nullptr;
    ASSERT_TRUE(ok(loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text)));
    std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> text(
        raw_text, loomc_source_release);
    const auto bytes = loomc_source_contents(text.get());
    const std::string_view ir(reinterpret_cast<const char *>(bytes.data),
                              bytes.data_length);
    std::vector<std::string> launches;
    constexpr std::string_view launch = "kernel.launch @";
    for (size_t offset = ir.find(launch); offset != std::string_view::npos;
         offset = ir.find(launch, offset)) {
      offset += launch.size();
      launches.emplace_back(
          ir.substr(offset, ir.find_first_of("[ (", offset) - offset));
    }
    EXPECT_NE(std::find(launches.begin(), launches.end(), shape.down_launch),
              launches.end())
        << shape.down_launch;
    EXPECT_TRUE(HasIndexedDownCodec(ir, shape.down_launch, shape.down_tag))
        << shape.down_launch << " codec " << shape.down_tag;
    EXPECT_NE(std::find(launches.begin(), launches.end(),
                        "loom_port.qwen35moe.combine"),
              launches.end());
    if (shape.late_pool) {
      if (bc)
        bytecode_launches = std::move(launches);
      else
        EXPECT_EQ(launches, bytecode_launches);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Geometries, Qwen35MoeMaterialization,
    ::testing::Values(
        NonCheckpointShape{"Q4K_2048_768_LatePool", 2048, 768, 12,
                           "llm.experts.indexed_down_w1_small", true},
        NonCheckpointShape{"Q8_2816_1024", 2816, 1024, 8,
                           "llm.experts.indexed_down_w1_small", false},
        NonCheckpointShape{"Q4K_2048_1536", 2048, 1536, 12,
                           "llm.experts.indexed_down_w2_small", false},
        NonCheckpointShape{"Q8_2304_1536", 2304, 1536, 8,
                           "llm.experts.indexed_down_w2_small", false}),
    [](const ::testing::TestParamInfo<NonCheckpointShape> &info) {
      return info.param.name;
    });

TEST(Qwen35Moe, ExactAssetFactsWhenExplicitlySupplied) {
  auto path = std::getenv("LOOM_PORT_QWEN35MOE_GGUF");
  if (!path)
    GTEST_SKIP() << "exact asset not supplied";
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ConfigurationFacts f;
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, path, {17, 512}, &f, &error)) << error;
  EXPECT_EQ(m.layers.size(), 40u);
  EXPECT_EQ(f.parameters.size(), 733u);
  ASSERT_GE(m.stored_layer_count, m.layers.size());
  size_t auxiliary_tensors = 0;
  for (const auto &tensor : c.tensors)
    for (auto layer = m.layers.size(); layer < m.stored_layer_count; ++layer)
      if (tensor.name.rfind("blk." + std::to_string(layer) + ".", 0) == 0) {
        ++auxiliary_tensors;
        EXPECT_EQ(std::count_if(f.parameters.begin(), f.parameters.end(),
                                [&](const auto &p) {
                                  return p.tensor.name == tensor.name;
                                }),
                  0);
        break;
      }
  EXPECT_EQ(c.tensors.size(), f.parameters.size() + auxiliary_tensors);
  EXPECT_EQ(auxiliary_tensors > 0, m.stored_layer_count > m.layers.size());
}
} // namespace
} // namespace hrx::loom_port
