// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/publication.h"
#include "lib/loom_port/platforms.h"
#include "tools/model/text_metadata.h"
#include "lib/loom_port/testing/gptoss_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <set>
namespace hrx::loom_port {
namespace {
[[maybe_unused]] model::TensorBinding &Binding(model::ModelDescriptor &m,
                                               const std::string &role) {
  auto &v = m.layers.back().tensors;
  auto i =
      std::find_if(v.begin(), v.end(), [&](auto &b) { return b.role == role; });
  if (i == v.end())
    std::abort();
  return *i;
}
void Preserved(const model::GgufCatalog &c, const ConfigurationFacts &f) {
  ASSERT_EQ(c.tensors.size(), f.parameters.size());
  std::set<std::string> seen;
  for (const auto &p : f.parameters) {
    ASSERT_TRUE(seen.insert(p.tensor.name).second);
    const auto *t = model::FindTensor(c, p.tensor.name);
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->rank, p.tensor.rank);
    EXPECT_EQ(t->normalized_extents, p.tensor.normalized_extents);
    EXPECT_EQ(t->storage_type, p.tensor.storage_type);
    EXPECT_EQ(t->absolute_offset, p.tensor.absolute_offset);
    EXPECT_EQ(t->byte_size, p.tensor.byte_size);
  }
}
#ifndef LOOM_PORT_GPTOSS_REAL_ASSETS
TEST(GptOssConfiguration, VulkanServingBoundsPrefillEpoch) {
  const auto *vulkan = SelectPlatform("spirv:vulkan1.3+coopmat+coop-experts");
  const auto *native = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(vulkan, nullptr);
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(ServingPrefillCapacity(*vulkan, "gpt-oss", 512, 4096), 256u);
  EXPECT_EQ(ServingPrefillCapacity(*vulkan, "gpt-oss", 128, 4096), 128u);
  EXPECT_EQ(ServingPrefillCapacity(*vulkan, "gpt-oss", 512, 128), 512u);
  EXPECT_EQ(ServingPrefillCapacity(*vulkan, "gpt-oss", 513, 4096), 513u);
  EXPECT_EQ(ServingPrefillCapacity(*native, "gpt-oss", 512, 4096), 512u);
  EXPECT_EQ(ServingPrefillCapacity(*vulkan, "llama", 512, 4096), 512u);
}
TEST(GptOssConfiguration, RoutedVocabularyFollowsSelectedOrdinaryGather) {
  for (const uint64_t vocabulary : {262144u, 262145u, 262207u, 262208u}) {
    SCOPED_TRACE(vocabulary);
    auto catalog = testing::gptoss::Catalog();
    for (auto &metadata : catalog.metadata)
      if (metadata.key == "tokenizer.ggml.tokens")
        metadata.element_count = vocabulary;
    uint64_t next = 4096;
    for (auto &tensor : catalog.tensors) {
      if (tensor.name == "token_embd.weight" ||
          tensor.name == "output.weight") {
        tensor.storage_type = 8;
        tensor.normalized_extents[1] = vocabulary;
        ASSERT_TRUE(model::EncodedTensorByteSize(
            8, tensor.normalized_extents[0], vocabulary, &tensor.byte_size));
      }
      tensor.absolute_offset = next;
      next += (tensor.byte_size + 31) / 32 * 32;
    }
    model::ModelDescriptor model;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
    ConfigurationFacts facts;
    facts.source = "preserved";
    if (vocabulary == 262144) {
      ASSERT_TRUE(
          DeriveConfiguration(model, "boundary", {17, 512}, &facts, &error))
          << error;
      EXPECT_NE(facts.source.find("@loom_port.model.vocabulary_size = 262144"),
                std::string::npos);
      testing::CheckPlatformMaterialization(model);
    } else {
      EXPECT_FALSE(DeriveConfiguration(model, "rejected-tail", {17, 512},
                                       &facts, &error));
      EXPECT_EQ(facts.source, "preserved");
      EXPECT_FALSE(error.empty());
    }
  }
}
TEST(PlatformMaterialization, gptoss) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(
      testing::gptoss::Catalog());
}
TEST(GptOssConfiguration, CompleteLayerRolesAndDerivedFacts) {
  auto c = testing::gptoss::Catalog(24, 201088);
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(m.layers.size(), 24u);
  ASSERT_EQ(c.tensors.size(), 459u);
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->experts_per_token, 4u);
  for (const auto &l : m.layers) {
    EXPECT_EQ(l.attention_window, l.index % 2 ? 0u : 128u);
    EXPECT_EQ(l.attention_ordinal, l.index);
  }
  EXPECT_FLOAT_EQ(m.rope.yarn_low, 8);
  EXPECT_FLOAT_EQ(m.rope.yarn_high, 18);
  EXPECT_FLOAT_EQ(m.rope.yarn_amplitude, 1 + 0.1f * std::log(32.0f));
  ASSERT_TRUE(DeriveConfiguration(m, "fixture.gguf", {17, 576}, &f, &error))
      << error;
  Preserved(c, f);
  EXPECT_NE(f.source.find("@loom_port.model.output_tag = 8"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loom_port.config.layer_window"), std::string::npos);
  EXPECT_EQ(Binding(m, "expert_gate").tensor.byte_size, 141004800u);
  EXPECT_EQ(Binding(m, "expert_gate_bias").tensor.rank, 2u);
}
TEST(GptOssConfiguration, BiasedExpertBankAcceptsQ8AndRequiresOneCodec) {
  for (bool mixed : {false, true}) {
    SCOPED_TRACE(mixed);
    auto catalog = testing::gptoss::Catalog();
    uint64_t offset = 4096;
    for (auto &tensor : catalog.tensors) {
      if (tensor.name.find("_exps.weight") != std::string::npos &&
          (!mixed ||
           tensor.name.find("ffn_gate_exps.weight") != std::string::npos))
        tensor.storage_type = 8;
      ASSERT_TRUE(model::EncodedTensorByteSize(
          tensor.storage_type, tensor.normalized_extents[0],
          uint64_t(tensor.normalized_extents[1]) * tensor.normalized_extents[2],
          &tensor.byte_size));
      tensor.absolute_offset = offset;
      offset += (tensor.byte_size + 31) / 32 * 32;
    }
    catalog.file_size = offset;
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    if (mixed) {
      EXPECT_FALSE(DeriveConfiguration(descriptor, "fixture", {17, 576}, &facts,
                                       &error));
      EXPECT_NE(error.find("biased expert matrices must share a storage codec"),
                std::string::npos);
    } else {
      ASSERT_TRUE(
          DeriveConfiguration(descriptor, "fixture", {17, 576}, &facts, &error))
          << error;
      Preserved(catalog, facts);
      EXPECT_NE(facts.source.find("@loom_port.config.layer_experts"),
                std::string::npos);
      testing::CheckPlatformMaterialization(descriptor);
    }
  }
}

TEST(GptOssReader, RejectsMissingRolesRanksAndGeometry) {
  for (const auto *name :
       {"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias",
        "attn_sinks.weight", "ffn_gate_inp.bias", "ffn_gate_exps.bias",
        "ffn_up_exps.bias", "ffn_down_exps.bias",
        "post_attention_norm.weight"}) {
    auto c = testing::gptoss::Catalog();
    const auto full = std::string("blk.1.") + name;
    c.tensors.erase(std::remove_if(c.tensors.begin(), c.tensors.end(),
                                   [&](auto &t) { return t.name == full; }),
                    c.tensors.end());
    model::ModelDescriptor m;
    m.name = "untouched";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << name;
    EXPECT_EQ(m.name, "untouched");
  }
  for (auto field : std::vector<model::MetadataRecord>{
           {"gpt-oss.expert_gating_func", 4, uint64_t{1}},
           {"gpt-oss.expert_weights_norm", 7, true},
           {"gpt-oss.expert_weights_scale", 6, 2.0},
           {"gpt-oss.expert_shared_count", 4, uint64_t{1}},
           {"gpt-oss.attention.sliding_window_pattern", 4, uint64_t{3}}}) {
    auto c = testing::gptoss::Catalog();
    c.metadata.push_back(field);
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << field.key;
  }
}
TEST(GptOssConfiguration, RejectsWidthsOutsideTheBiasedExpertProduct) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::gptoss::Catalog(), &m, &error))
      << error;
  m.routed_experts->feed_forward_width = 2912;
  ConfigurationFacts facts;
  facts.source = "prior";
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 2048}, &facts, &error));
  EXPECT_NE(error.find("routing operation geometry"), std::string::npos)
      << error;
  EXPECT_EQ(facts.source, "prior");
}

TEST(GptOssReader, RequiredWindowCannotDefaultToGlobalAttention) {
  auto catalog = testing::gptoss::Catalog();
  catalog.metadata.erase(
      std::remove_if(catalog.metadata.begin(), catalog.metadata.end(),
                     [](const auto &field) {
                       return field.key == "gpt-oss.attention.sliding_window";
                     }),
      catalog.metadata.end());
  model::ModelDescriptor model;
  model.name = "unchanged";
  std::string error;
  EXPECT_FALSE(model::LoadModelDescriptor(catalog, &model, &error));
  EXPECT_EQ(model.name, "unchanged");
  EXPECT_NE(error.find("gpt-oss.attention.sliding_window"), std::string::npos);
}
TEST(GptOssConfiguration, RejectsInvalidRoleContractsAndPreservesOutput) {
  for (const auto *role :
       {"query_bias", "key_bias", "value_bias", "attention_output_bias",
        "attention_sink", "expert_router", "expert_router_bias", "expert_gate",
        "expert_up", "expert_down", "expert_gate_bias", "expert_up_bias",
        "expert_down_bias"})
    for (int kind = 0; kind < 7; ++kind) {
      SCOPED_TRACE(role);
      SCOPED_TRACE(kind);
      model::ModelDescriptor m;
      std::string error;
      ASSERT_TRUE(
          model::LoadModelDescriptor(testing::gptoss::Catalog(), &m, &error))
          << error;
      auto &t = Binding(m, role).tensor;
      if (kind == 0)
        t.rank = t.rank == 1 ? 2 : 1;
      if (kind == 1)
        t.storage_type = 1;
      if (kind == 2)
        t.normalized_extents[0]--;
      if (kind == 3)
        t.byte_size--;
      if (kind == 4)
        t.absolute_offset = std::numeric_limits<uint64_t>::max();
      if (kind == 5)
        t.name = "wrong.physical.name";
      if (kind == 6) {
        auto &v = m.layers.back().tensors;
        v.erase(std::remove_if(v.begin(), v.end(),
                               [&](auto &b) { return b.role == role; }),
                v.end());
      }
      ConfigurationFacts f;
      f.source = "untouched";
      EXPECT_FALSE(DeriveConfiguration(m, "fixture", {}, &f, &error));
      EXPECT_EQ(f.source, "untouched");
      EXPECT_FALSE(error.empty());
    }
}
TEST(GptOssConfiguration, RejectsUnsupportedScheduleAndExpertGeometry) {
  for (int trial = 0; trial < 8; ++trial) {
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(
        model::LoadModelDescriptor(testing::gptoss::Catalog(), &m, &error))
        << error;
    switch (trial) {
    case 0:
      m.layers.back().attention_window = 128;
      break;
    case 1:
      m.layers.back().query_heads = 32;
      break;
    case 2:
      m.layers.back().rope_enabled = false;
      break;
    case 3:
      m.routed_experts->experts_per_token = 8;
      break;
    case 4:
      m.routed_experts->shared_expert_count = 1;
      break;
    case 5:
      m.rope.scaling_kind = "linear";
      break;
    case 6:
      m.rope.yarn_high = 64;
      break;
    case 7:
      m.layers.back().index = 0;
      break;
    }
    ConfigurationFacts f;
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", {}, &f, &error)) << trial;
  }
}
#else
TEST(GptOssConfiguration, ActualCompleteHeader) {
  const auto *path = std::getenv("HRX_GPTOSS_GGUF");
  ASSERT_NE(path, nullptr) << "set immutable maintained GGUF";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(c.tensors.size(), 459u);
  ASSERT_EQ(m.layers.size(), 24u);
  ASSERT_TRUE(DeriveConfiguration(m, path, {17, 256}, &f, &error)) << error;
  Preserved(c, f);
  model::TextMetadata metadata;
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(model::ReadTextMetadata(file.get(), c, &metadata, &error))
      << error;
  ASSERT_TRUE(DerivePublicationTokenFacts(file.get(), m.family, metadata,
                                          &publication, &error))
      << error;
  ASSERT_TRUE(publication);
  ASSERT_EQ(publication->raw_stops.size(), 3u);
  EXPECT_EQ(publication->raw_stops[0].id, 199999);
  EXPECT_EQ(publication->raw_stops[1].id, 200012);
  EXPECT_EQ(publication->raw_stops[2].id, 200002);
  EXPECT_EQ(publication->terminal_index, 2u);
}
#endif
} // namespace
} // namespace hrx::loom_port
