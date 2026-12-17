// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/gguf_model_builder.h"
#include "lib/loom_port/testing/gemma4_fixture.h"
#include <gtest/gtest.h>
#include <memory>
#include <algorithm>
namespace hrx::loom_port {
namespace {
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
model::TensorRecord &Tensor(model::GgufCatalog &c, const char *name) {
  return *std::find_if(c.tensors.begin(), c.tensors.end(),
                       [&](const auto &t) { return t.name == name; });
}
const model::TensorRecord *Role(const std::vector<model::TensorBinding> &b,
                                const char *name) {
  auto i = std::find_if(b.begin(), b.end(),
                        [&](const auto &t) { return t.role == name; });
  return i == b.end() ? nullptr : &i->tensor;
}
File FrequencyFile(const model::ModelDescriptor &m) {
  File file(std::tmpfile(), std::fclose);
  if (!file)
    return file;
  const auto *t = Role(m.globals, "rope_frequencies");
  if (!t)
    return file;
  return file;
}
void Check(const model::ModelDescriptor &m) {
  ASSERT_EQ(m.family, "gemma4");
  ASSERT_EQ(m.layers.size(), 30u);
  EXPECT_EQ(m.embedding_width, 2816u);
  EXPECT_EQ(m.vocabulary_size, 262144u);
  EXPECT_EQ(m.key_head_width, 512u);
  EXPECT_EQ(m.rope.width, 512u);
  EXPECT_EQ(m.rope.proportional_pairs, 64u);
  EXPECT_EQ(m.final_logit_softcap, 30);
  EXPECT_TRUE(m.output_tied_to_embedding);
  auto expected = testing::Gemma4Catalog();
  int q4 = 0, q6 = 0, v4 = 0, v6 = 0, roles = m.globals.size();
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    bool local = i % 6 != 5;
    uint64_t H = local ? 256 : 512;
    EXPECT_EQ(l.key_head_width, H);
    EXPECT_EQ(l.value_head_width, H);
    EXPECT_EQ(l.rope_width, H);
    EXPECT_EQ(l.attention_window, local ? 1024u : 0u);
    EXPECT_EQ(l.kv_heads, local ? 8u : 2u);
    EXPECT_EQ(l.query_heads, 16u);
    EXPECT_EQ(l.attention_ordinal, i);
    EXPECT_EQ(l.rope_base, local ? 1e4 : 1e6);
    EXPECT_EQ(Role(l.tensors, "value") != nullptr, local);
    for (const auto &b : l.tensors) {
      auto t =
          std::find_if(expected.tensors.begin(), expected.tensors.end(),
                       [&](const auto &v) { return v.name == b.tensor.name; });
      ASSERT_NE(t, expected.tensors.end());
      EXPECT_EQ(b.tensor.rank, t->rank);
      EXPECT_EQ(b.tensor.storage_type, t->storage_type);
      EXPECT_EQ(b.tensor.normalized_extents, t->normalized_extents);
      EXPECT_EQ(b.tensor.byte_size, t->byte_size);
      if (b.role == "ffn_down") {
        q4 += b.tensor.storage_type == 8;
        q6 += b.tensor.storage_type == 6;
      }
      if (b.role == "value") {
        v4 += b.tensor.storage_type == 12;
        v6 += b.tensor.storage_type == 14;
      }
    }
    roles += l.tensors.size();
  }
  EXPECT_EQ(roles, 659);
  EXPECT_EQ(q4, 14);
  EXPECT_EQ(q6, 16);
  EXPECT_EQ(v4, 12);
  EXPECT_EQ(v6, 13);
  for (uint64_t C : {1, 17, 512}) {
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(m, "fixture.gguf", {C, 1088}, &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 659u);
    // Routed down weights use their own provider and do not size a dense route.
    for (const char *prefix :
         {"ggml.linear_q5_0_q8_1_x4.", "ggml.linear_q8_0_q8_1_x4."})
      EXPECT_NE(facts.source.find(std::string("@") + prefix +
                                  "output_capacity = 1 : index"),
                std::string::npos);

    EXPECT_NE(facts.source.find("@gemma4.model.ffn_kind = 1 : index"),
              std::string::npos);
    EXPECT_NE(
        facts.source.find("@loom_port.serving.recurrent_origin = 256 : offset"),
        std::string::npos);
    EXPECT_NE(
        facts.source.find("@loom_port.serving.recurrent_bytes = 4 : index"),
        std::string::npos);
    EXPECT_NE(facts.source.find("@gemma4.model.padded_kv_width = 2048 : index"),
              std::string::npos);
    EXPECT_NE(
        facts.source.find("@gemma4.model.cache_bytes = " +
                          std::to_string(768 + 4 * std::max<uint64_t>(C, 129) +
                                         60 * 1088 * 4096) +
                          " : index"),
        std::string::npos);
  }
}
void CheckDense(const model::ModelDescriptor &m, bool large) {
  ASSERT_FALSE(m.routed_experts);
  ASSERT_EQ(m.layers.size(), large ? 60u : 48u);
  EXPECT_EQ(m.embedding_width, large ? 5376u : 3840u);
  EXPECT_EQ(m.rope.proportional_pairs, 64u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool local = i % 6 != 5;
    EXPECT_EQ(l.query_heads, large ? 32u : 16u);
    EXPECT_EQ(l.kv_heads, local ? (large ? 16u : 8u) : (large ? 4u : 1u));
    EXPECT_EQ(l.key_head_width, local ? 256u : 512u);
    EXPECT_EQ(l.feed_forward_width, large ? 21504u : 15360u);
    EXPECT_EQ(Role(l.tensors, "value") != nullptr, local);
    EXPECT_EQ(Role(l.tensors, "expert_router"), nullptr);
  }
  for (uint64_t C : {1, 17, 512}) {
    ConfigurationFacts f;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {C, 1088}, &f, &error))
        << error;
    EXPECT_EQ(f.parameters.size(), large ? 834u : 668u);
    EXPECT_NE(f.source.find("@gemma4.model.ffn_kind = 0 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@gemma4.model.padded_kv_width = " +
                            std::to_string(large ? 4096 : 2048) + " : index"),
              std::string::npos);
    for (const auto &p : f.parameters)
      EXPECT_EQ(p.tensor.name.find("exps"), std::string::npos);
  }
}
TEST(PlatformMaterialization, gemma4) {
  const auto c = testing::Gemma4Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  auto file = FrequencyFile(m);
  ASSERT_TRUE(file);
  ASSERT_TRUE(SelectArchitecture("gemma4")->source_facts_reader(
      file.get(), c.file_size, &m, &error))
      << error;
  ::hrx::loom_port::testing::CheckPlatformMaterialization(m);
}
TEST(Gemma4Facts, PlainDenseProfilesAndStorage) {
  for (bool large : {false, true})
    for (uint32_t tag : {12, 30, 8}) {
      SCOPED_TRACE(std::to_string(large) + ":" + std::to_string(tag));
      auto c = testing::Gemma4DenseCatalog(large, tag);
      model::ModelDescriptor m;
      std::string error;
      ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
      EXPECT_FALSE(m.routed_experts);
      auto file = FrequencyFile(m);
      ASSERT_TRUE(file);
      ASSERT_TRUE(SelectArchitecture("gemma4")->source_facts_reader(
          file.get(), c.file_size, &m, &error))
          << error;
      CheckDense(m, large);
    }
}
TEST(Gemma4Facts, ActualPlainDenseBuilders) {
  for (const char *env :
       {"LOOM_PORT_GEMMA4_DENSE12_GGUF", "LOOM_PORT_GEMMA4_BF16_GGUF",
        "LOOM_PORT_GEMMA4_Q8_GGUF", "LOOM_PORT_GEMMA4_DENSE31_GGUF"}) {
    SCOPED_TRACE(env);
    const char *path = std::getenv(env);
    if (!path || !*path)
      GTEST_SKIP() << "actual dense Gemma4 fixture not supplied: " << env;
    std::unique_ptr<GgufModelBuilder> builder;
    std::string error;
    ASSERT_TRUE(GgufModelBuilder::Open(path, &builder, &error)) << error;
    CheckDense(builder->descriptor(),
               builder->descriptor().layers.size() == 60);
  }
}
TEST(Gemma4Facts, MaterializesAlternateDenseLayerCountAndSoftcap) {
  auto catalog = testing::Gemma4DenseCatalog(false, 12, 6);
  auto softcap = std::find_if(
      catalog.metadata.begin(), catalog.metadata.end(), [](const auto &field) {
        return field.key == "gemma4.final_logit_softcapping";
      });
  ASSERT_NE(softcap, catalog.metadata.end());
  softcap->scalar = 24.0;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
  ASSERT_TRUE(SelectArchitecture("gemma4")->source_facts_reader(
      nullptr, catalog.file_size, &m, &error))
      << error;
  EXPECT_EQ(m.rope.proportional_pairs, 64u);
  testing::CheckPlatformMaterialization(m);
}
TEST(Gemma4Facts, MaterializesUnlistedGroupedHeadsWithPaddedRows) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(
      testing::Gemma4DenseCatalog(false, 12, 6), &m, &error))
      << error;
  m.rope.proportional_pairs = 64;
  auto &layer = m.layers.front();
  layer.query_heads = 12;
  layer.kv_heads = 4;
  for (auto &binding : layer.tensors) {
    auto &tensor = binding.tensor;
    if (binding.role == "query")
      tensor.normalized_extents[1] = 12 * 256;
    else if (binding.role == "key" || binding.role == "value")
      tensor.normalized_extents[1] = 4 * 256;
    else if (binding.role == "attention_output")
      tensor.normalized_extents[0] = 12 * 256;
    else
      continue;
    ASSERT_TRUE(model::EncodedTensorByteSize(
        tensor.storage_type, tensor.normalized_extents[0],
        tensor.normalized_extents[1], &tensor.byte_size));
  }
  ConfigurationFacts facts;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &facts, &error))
      << error;
  testing::CheckPlatformMaterialization(m);
}
TEST(Gemma4Facts, DenseRejectsStrayExpertTensorAndUnsupportedGeometry) {
  auto c = testing::Gemma4DenseCatalog();
  auto expert = testing::Gemma4Catalog();
  c.tensors.push_back(Tensor(expert, "blk.0.ffn_gate_inp.weight"));
  model::ModelDescriptor m;
  std::string error;
  EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::Gemma4DenseCatalog(), &m, &error))
      << error;
  m.rope.proportional_pairs = 64;
  for (const char *mutation :
       {"heads", "pattern", "pairs", "width", "down_bytes"}) {
    auto bad = m;
    if (std::string(mutation) == "heads")
      bad.layers[5].kv_heads = 2;
    if (std::string(mutation) == "pattern")
      bad.layers[5].attention_window = 513;
    if (std::string(mutation) == "pairs")
      bad.rope.proportional_pairs = 0;
    if (std::string(mutation) == "width")
      ++bad.layers[0].feed_forward_width;
    if (std::string(mutation) == "down_bytes")
      for (auto &binding : bad.layers[0].tensors)
        if (binding.role == "ffn_down")
          --binding.tensor.byte_size;
    ConfigurationFacts out;
    out.source = "prior";
    EXPECT_FALSE(DeriveConfiguration(bad, "fixture", {17, 512}, &out, &error))
        << mutation;
    EXPECT_EQ(out.source, "prior");
  }
}
TEST(Gemma4Facts, RejectsPartialOrZeroExpertMetadata) {
  for (const char *key :
       {"expert_count", "expert_used_count", "expert_feed_forward_length"}) {
    auto c = testing::Gemma4DenseCatalog();
    c.metadata.push_back({std::string("gemma4.") + key, 4, uint64_t(0)});
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << key;
    EXPECT_FALSE(error.empty());
  }
}
TEST(Gemma4Facts, LogicalAndProfileFactsRemainSeparate) {
  auto c = testing::Gemma4Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.rope.proportional_pairs, 0u);
  ConfigurationFacts out;
  out.source = "prior";
  EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 1088}, &out, &error));
  EXPECT_EQ(out.source, "prior");
  auto file = FrequencyFile(m);
  ASSERT_TRUE(file);
  auto *a = SelectArchitecture("gemma4");
  ASSERT_NE(a, nullptr);
  ASSERT_NE(a->source_facts_reader, nullptr);
  ASSERT_TRUE(a->source_facts_reader(file.get(), c.file_size, &m, &error))
      << error;
  EXPECT_EQ(std::fseek(file.get(), 0, SEEK_SET), 0);
  Check(m);
}
TEST(Gemma4Facts, FailedFrequencyDescriptorIsTransactionalAndFileBorrowed) {
  auto c = testing::Gemma4Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error));
  m.rope.proportional_pairs = 77;
  auto *frequency =
      const_cast<model::TensorRecord *>(Role(m.globals, "rope_frequencies"));
  ASSERT_NE(frequency, nullptr);
  frequency->normalized_extents[0] = 255;
  auto file = FrequencyFile(m);
  ASSERT_TRUE(file);
  auto *a = SelectArchitecture("gemma4");
  ASSERT_FALSE(a->source_facts_reader(file.get(), c.file_size, &m, &error));
  EXPECT_EQ(m.rope.proportional_pairs, 77u);
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(std::fseek(file.get(), 0, SEEK_SET), 0);
  m.globals.erase(std::remove_if(m.globals.begin(), m.globals.end(),
                                 [](const auto &b) {
                                   return b.role == "rope_frequencies";
                                 }),
                  m.globals.end());
  error.clear();
  EXPECT_FALSE(a->source_facts_reader(file.get(), c.file_size, &m, &error));
  EXPECT_FALSE(error.empty());
}
TEST(Gemma4Facts, FrequencySourceFactsRejectOutOfContractGeometry) {
  for (int change = 0; change < 6; ++change) {
    auto c = testing::Gemma4LayerInputCatalog(true, true);
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    if (change == 0)
      ++m.embedding_width;
    if (change == 1)
      m.layers.resize(257, m.layers.back());
    if (change == 2)
      m.layers.front().query_heads = 129;
    if (change == 3)
      ++m.layer_input_width;
    if (change == 4)
      m.shared_kv_layers = m.layers.size() - 1;
    if (change == 5)
      m.rope.width /= 2;
    const auto before = m.rope.proportional_pairs;
    auto file = FrequencyFile(m);
    ASSERT_TRUE(file);
    EXPECT_FALSE(SelectArchitecture("gemma4")->source_facts_reader(
        file.get(), c.file_size, &m, &error));
    EXPECT_EQ(m.rope.proportional_pairs, before);
    EXPECT_EQ(std::fseek(file.get(), 0, SEEK_SET), 0);
  }
}
TEST(Gemma4Facts, ExistingFamiliesHaveNoPayloadHook) {
  for (const char *family : {"lfm2", "lfm2moe", "llama", "qwen3", "gemma3"}) {
    auto *a = SelectArchitecture(family);
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a->source_facts_reader, nullptr);
  }
}
TEST(Gemma4Facts, ActualBuilderUsesQualifiedFrequencyProfile) {
  const char *p = std::getenv("LOOM_PORT_GEMMA4_ROUTED_GGUF");
  if (!p || !*p)
    GTEST_SKIP() << "actual Gemma4 fixture not supplied";
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  ASSERT_TRUE(GgufModelBuilder::Open(p, &builder, &error)) << error;
  Check(builder->descriptor());
}
void CheckBolt(const model::ModelDescriptor &m) {
  ASSERT_EQ(m.layers.size(), 42u);
  EXPECT_EQ(m.embedding_width, 2560u);
  EXPECT_EQ(m.layer_input_width, 256u);
  EXPECT_EQ(m.shared_kv_layers, 18u);
  EXPECT_FALSE(m.routed_experts);
  EXPECT_EQ(m.globals.size(), 7u); // tied output aliases embedding
  size_t bound = m.globals.size() - 1;
  for (const auto &l : m.layers) {
    EXPECT_EQ(l.query_heads, 8u);
    EXPECT_EQ(l.kv_heads, 2u);
    EXPECT_EQ(l.attention_window, l.index % 6 == 5 ? 0u : 512u);
    EXPECT_EQ(l.key_head_width, l.index % 6 == 5 ? 512u : 256u);
    EXPECT_NE(Role(l.tensors, "value"), nullptr);
    EXPECT_NE(Role(l.tensors, "layer_input_gate"), nullptr);
    EXPECT_EQ(l.tensors.size(), 17u);
    bound += l.tensors.size();
  }
  EXPECT_EQ(bound, 720u);
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture.gguf", {17, 128}, &facts, &error))
      << error;
  EXPECT_NE(facts.source.find("@gemma4.model.ffn_kind = 0 : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@gemma4.model.layer_input_width = 256 : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@gemma4.model.padded_kv_width = 1024 : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.config.layer_cache_role"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.config.layer_ple"),
            std::string::npos);
  const auto roles = facts.source.substr(facts.source.find(
      "func.def public pure inline @loom_port.config.layer_cache_role"));
  for (size_t i = 0; i < 41; ++i) {
    const auto owner = i < 24 ? i : i % 6 == 5 ? 23u : 22u;
    const std::string row = "%c" + std::to_string(i);
    EXPECT_NE(roles.find(row + "_0 = index.constant " + std::to_string(owner) +
                         " : index"),
              std::string::npos);
    EXPECT_NE(roles.find(row + "_1 = index.constant " + (i < 24 ? "1" : "0") +
                         " : index"),
              std::string::npos);
    EXPECT_NE(roles.find(row + "_2 = index.constant 1 : index"),
              std::string::npos);
  }
  EXPECT_NE(roles.find("%v0_0 = index.constant 23 : index"), std::string::npos);
  EXPECT_NE(roles.find("%v0_1 = index.constant 0 : index"), std::string::npos);
}
TEST(Gemma4Facts, DenseLayerInputsBindStoredConsumerWeights) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::Gemma4BoltCatalog(), &m, &error))
      << error;
  m.rope.proportional_pairs = 64;
  CheckBolt(m);
}
TEST(Gemma4Facts, ActualBoltUsesQualifiedFrequencyProfile) {
  const char *path = std::getenv("LOOM_PORT_GEMMA4_BOLT_GGUF");
  if (!path || !*path)
    GTEST_SKIP() << "actual Bolt fixture not supplied";
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error;
  ASSERT_TRUE(GgufModelBuilder::Open(path, &builder, &error)) << error;
  CheckBolt(builder->descriptor());
}
void CheckEfficient(const model::ModelDescriptor &m, bool small) {
  const uint64_t layers = small ? 35 : 42, producers = small ? 15 : 24;
  ASSERT_EQ(m.layers.size(), layers);
  EXPECT_EQ(m.embedding_width, small ? 1536u : 2560u);
  EXPECT_EQ(m.shared_kv_layers, layers - producers);
  EXPECT_EQ(m.layer_input_width, 256u);
  for (const auto &l : m.layers) {
    EXPECT_EQ(l.feed_forward_width,
              small ? (l.index < 15 ? 6144u : 12288u) : 10240u);
    EXPECT_EQ(l.kv_heads, small ? 1u : 2u);
    EXPECT_EQ(Role(l.tensors, "layer_input_gate")->storage_type, 0u);
    EXPECT_EQ(Role(l.tensors, "layer_input_output")->storage_type, 0u);
  }
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(
      DeriveConfiguration(m, "fixture.gguf", {17, 1088}, &facts, &error))
      << error;
  const auto roles = facts.source.substr(facts.source.find(
      "func.def public pure inline @loom_port.config.layer_cache_role"));
  for (uint64_t i = producers; i < layers - 1; ++i) {
    const auto owner =
        m.layers[i].attention_window ? producers - 2 : producers - 1;
    const auto row = "%c" + std::to_string(i);
    EXPECT_NE(roles.find(row + "_0 = index.constant " + std::to_string(owner) +
                         " : index"),
              std::string::npos);
    EXPECT_NE(roles.find(row + "_1 = index.constant 0 : index"),
              std::string::npos);
  }
  EXPECT_NE(roles.find("%v0_0 = index.constant " +
                       std::to_string(producers - 1) + " : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@gemma4.model.padded_kv_width = " +
                              std::to_string(small ? 512 : 1024) + " : index"),
            std::string::npos);
}
TEST(Gemma4Facts, EfficientProfilesUsePublicationEncodingsAndLayerSchedules) {
  for (bool small : {true, false}) {
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(
        testing::Gemma4LayerInputCatalog(small, true), &m, &error))
        << error;
    m.rope.proportional_pairs = 64;
    CheckEfficient(m, small);
  }
}
TEST(Gemma4Facts, SharedConsumersNeedNoKvWeightsAndProducerCanAliasValue) {
  for (bool small : {true, false}) {
    SCOPED_TRACE(small);
    auto catalog = testing::Gemma4LayerInputCatalog(small, true);
    const unsigned producers = small ? 15 : 24;
    auto remove = [&](unsigned layer, std::string_view suffix) {
      const auto name =
          "blk." + std::to_string(layer) + "." + std::string(suffix);
      auto &tensors = catalog.tensors;
      tensors.erase(
          std::remove_if(tensors.begin(), tensors.end(),
                         [&](const auto &t) { return t.name == name; }),
          tensors.end());
    };
    for (unsigned i = producers; i < (small ? 35u : 42u); ++i)
      for (const auto *suffix :
           {"attn_k.weight", "attn_v.weight", "attn_k_norm.weight"})
        remove(i, suffix);
    remove(producers - 2, "attn_v.weight");
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    EXPECT_EQ(Role(m.layers[producers].tensors, "key"), nullptr);
    EXPECT_EQ(Role(m.layers[producers].tensors, "key_norm"), nullptr);
    EXPECT_EQ(Role(m.layers[producers - 2].tensors, "value"), nullptr);
    m.rope.proportional_pairs = 64;
    CheckEfficient(m, small);
    remove(producers - 2, "attn_k.weight");
    EXPECT_FALSE(model::LoadModelDescriptor(catalog, &m, &error));
    EXPECT_NE(error.find("attn_k.weight"), std::string::npos);
  }
}
TEST(Gemma4Facts, ActualEfficientProfiles) {
  for (bool small : {true, false}) {
    const char *path = std::getenv(small ? "LOOM_PORT_GEMMA4_E2B_GGUF"
                                         : "LOOM_PORT_GEMMA4_E4B_GGUF");
    if (!path || !*path)
      GTEST_SKIP() << "actual efficient fixture not supplied";
    std::unique_ptr<GgufModelBuilder> builder;
    std::string error;
    ASSERT_TRUE(GgufModelBuilder::Open(path, &builder, &error)) << error;
    CheckEfficient(builder->descriptor(), small);
  }
}
TEST(Gemma4Facts,
     EfficientProfilesRejectUnsupportedSchedulesAndProjectionExtents) {
  for (bool small : {true, false}) {
    model::ModelDescriptor original;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(
        testing::Gemma4LayerInputCatalog(small, true), &original, &error))
        << error;
    original.rope.proportional_pairs = 64;
    for (int change : {0, 1, 2, 3, 4}) {
      auto m = original;
      if (change == 0)
        m.layers[0].attention_window = 0;
      if (change == 1)
        m.layers[small ? 15 : 24].feed_forward_width += 256;
      if (change == 2)
        m.shared_kv_layers = m.layers.size();
      for (auto &binding : m.layers[0].tensors) {
        if (binding.role == "layer_input_gate" && change == 3)
          binding.tensor.byte_size -= 4;
        if (binding.role == "layer_input_output" && change == 4)
          binding.tensor.storage_type = 99;
      }
      ConfigurationFacts facts;
      facts.source = "unchanged";
      EXPECT_FALSE(
          DeriveConfiguration(m, "fixture.gguf", {17, 1088}, &facts, &error));
      EXPECT_EQ(facts.source, "unchanged");
    }
  }
}
TEST(Gemma4Facts, DenseLayerInputsRejectMalformedBindings) {
  for (const char *name :
       {"per_layer_model_proj.weight", "per_layer_token_embd.weight",
        "per_layer_proj_norm.weight", "blk.24.inp_gate.weight",
        "blk.41.proj.weight", "blk.29.post_norm.weight"}) {
    SCOPED_TRACE(name);
    auto c = testing::Gemma4BoltCatalog();
    Tensor(c, name).normalized_extents[0] += 1;
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    EXPECT_FALSE(error.empty());
  }
}
TEST(Gemma4Facts, RejectsMalformedLayerRolesAndMetadata) {
  for (const std::string kind :
       {"missing", "duplicate", "headnorm", "global_v", "scale_shape",
        "local_h", "pattern_type", "pattern_short", "kh_short", "shared", "ple",
        "mtp", "freq_rank", "fused_rank", "fused_half", "router_scale",
        "expert_count"}) {
    SCOPED_TRACE(kind);
    auto c = testing::Gemma4Catalog();
    if (kind == "missing")
      c.tensors.erase(c.tensors.begin() + 20);
    if (kind == "duplicate")
      c.tensors.push_back(c.tensors[20]);
    if (kind == "headnorm")
      Tensor(c, "blk.0.attn_q_norm.weight").normalized_extents[0] = 512;
    if (kind == "global_v") {
      auto t = Tensor(c, "blk.0.attn_v.weight");
      t.name = "blk.5.attn_v.weight";
      c.tensors.push_back(t);
    }
    if (kind == "scale_shape")
      Tensor(c, "blk.0.layer_output_scale.weight").normalized_extents[0] = 2;
    if (kind == "fused_rank")
      Tensor(c, "blk.0.ffn_gate_up_exps.weight").rank = 2;
    if (kind == "fused_half")
      Tensor(c, "blk.0.ffn_gate_up_exps.weight").normalized_extents[1] = 704;
    if (kind == "router_scale")
      Tensor(c, "blk.0.ffn_gate_inp.scale").normalized_extents[0] = 1;
    if (kind == "expert_count")
      Tensor(c, "blk.0.ffn_down_exps.weight").normalized_extents[2] = 127;
    if (kind == "freq_rank")
      Tensor(c, "rope_freqs.weight").normalized_extents[0] = 255;
    for (auto &f : c.metadata) {
      if (kind == "local_h" && f.key == "gemma4.attention.key_length_swa")
        f.scalar = uint64_t(512);
      if (kind == "pattern_type" &&
          f.key == "gemma4.attention.sliding_window_pattern")
        f.element_type = 4;
      if (kind == "pattern_short" &&
          f.key == "gemma4.attention.sliding_window_pattern")
        f.elements.pop_back();
      if (kind == "kh_short" && f.key == "gemma4.attention.head_count_kv")
        f.elements.pop_back();
      if (kind == "shared" && f.key == "gemma4.attention.shared_kv_layers")
        f.scalar = uint64_t(1);
      if (kind == "ple" && f.key == "gemma4.embedding_length_per_layer_input")
        f.scalar = uint64_t(256);
    }
    if (kind == "mtp")
      c.metadata.push_back({"gemma4.nextn_predict_layers", 4, uint64_t(1)});
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    EXPECT_FALSE(error.empty());
  }
}
TEST(Gemma4Facts, ConfigurationRejectsMalformedBindingsTransactionally) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::Gemma4Catalog(), &original, &error));
  original.rope.proportional_pairs = 64;
  for (const std::string kind : {"pairs0",
                                 "pairs257",
                                 "softcap",
                                 "layer_h",
                                 "tag",
                                 "bytes",
                                 "overflow",
                                 "overlap",
                                 "duplicate",
                                 "scale_rank",
                                 "global_value",
                                 "rope_base",
                                 "global_subunit",
                                 "local_subunit",
                                 "fused_bytes",
                                 "fused_tag",
                                 "expert_down_tag",
                                 "expert_down_bytes",
                                 "router_tag",
                                 "expert_scale_shape",
                                 "expert_geometry"}) {
    SCOPED_TRACE(kind);
    auto m = original;
    auto &b = m.layers[0].tensors;
    auto role = [&](const char *n) -> model::TensorRecord & {
      return *const_cast<model::TensorRecord *>(Role(b, n));
    };
    if (kind == "fused_bytes")
      --role("expert_gate_up").byte_size;
    if (kind == "fused_tag")
      role("expert_gate_up").storage_type = 14;
    if (kind == "expert_down_tag")
      role("expert_down").storage_type = 12;
    if (kind == "expert_down_bytes")
      --role("expert_down").byte_size;
    if (kind == "router_tag")
      role("expert_router").storage_type = 30;
    if (kind == "expert_scale_shape")
      role("expert_down_scale").normalized_extents[0] = 1;
    if (kind == "expert_geometry")
      m.routed_experts->experts_per_token = 7;
    if (kind == "pairs0")
      m.rope.proportional_pairs = 0;
    if (kind == "pairs257")
      m.rope.proportional_pairs = 257;
    if (kind == "softcap")
      m.final_logit_softcap = 31;
    if (kind == "layer_h")
      m.layers[0].key_head_width = 512;
    if (kind == "tag")
      role("query").storage_type = 999;
    if (kind == "bytes")
      --role("ffn_down").byte_size;
    if (kind == "overflow")
      role("ffn_up").absolute_offset = UINT64_MAX - 1;
    if (kind == "overlap")
      role("ffn_up").absolute_offset = role("ffn_gate").absolute_offset;
    if (kind == "duplicate")
      b.push_back(b.front());
    if (kind == "scale_rank")
      role("layer_output_scale").rank = 2;
    if (kind == "global_value")
      m.layers[5].tensors.push_back(*std::find_if(
          b.begin(), b.end(), [](const auto &v) { return v.role == "value"; }));
    if (kind == "rope_base")
      m.layers[1].rope_base = 12345;
    if (kind == "global_subunit") {
      m.rope.base = 1e-40;
      for (auto &layer : m.layers)
        if (!layer.attention_window)
          layer.rope_base = m.rope.base;
    }
    if (kind == "local_subunit") {
      for (auto &layer : m.layers)
        if (layer.attention_window)
          layer.rope_base = 1e-40;
    }
    ConfigurationFacts out;
    out.source = "prior";
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", {17, 1088}, &out, &error));
    EXPECT_TRUE(out.source == "prior");
  }
}
} // namespace
} // namespace hrx::loom_port
