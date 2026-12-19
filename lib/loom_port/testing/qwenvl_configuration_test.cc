// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/qwen2_fixture.h"
#include "lib/loom_port/testing/qwen3_fixture.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
namespace hrx::loom_port {
namespace {
model::GgufCatalog Catalog(bool third) {
  model::GgufCatalog c;
  const std::string family = third ? "qwen3vl" : "qwen2vl";
  if (!third) {
    c = testing::qwen2::Catalog(1536, 2, 8960);
    for (auto &v : c.metadata)
      if (v.key.rfind("qwen2.", 0) == 0)
        v.key.replace(0, 5, family);
  } else {
    const auto m = testing::Qwen3ModelFacts(2560, 1, true);
    for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
             {"block_count", 1},
             {"embedding_length", 2560},
             {"context_length", 262144},
             {"feed_forward_length", 3072},
             {"attention.head_count", 16},
             {"attention.head_count_kv", 8},
             {"attention.key_length", 128},
             {"attention.value_length", 128}})
      c.metadata.push_back({family + "." + key, 4, value});
    c.metadata.push_back({family + ".rope.freq_base", 6, 5e6});
    c.metadata.push_back(
        {family + ".attention.layer_norm_rms_epsilon", 6, 1e-6});
    c.metadata.push_back({family + ".n_deepstack_layers", 4, uint64_t(1)});
    model::MetadataRecord vocab;
    vocab.key = "tokenizer.ggml.tokens";
    vocab.source_type = 9;
    vocab.element_type = 8;
    vocab.element_count = m.vocabulary_size;
    vocab.elements_omitted = true;
    c.metadata.push_back(vocab);
    std::set<std::string> names;
    auto copy = [&](const auto &bindings) {
      for (const auto &b : bindings)
        if (names.insert(b.tensor.name).second)
          c.tensors.push_back(b.tensor);
    };
    copy(m.globals);
    for (const auto &layer : m.layers)
      copy(layer.tensors);
  }
  c.architecture = family;
  model::MetadataRecord sections;
  sections.key = family + ".rope.dimension_sections";
  sections.source_type = 9;
  sections.element_type = 5;
  sections.element_count = 4;
  for (int64_t n : (third ? std::vector<int64_t>{24, 20, 20, 0}
                          : std::vector<int64_t>{16, 24, 24, 0}))
    sections.elements.push_back(n);
  c.metadata.push_back(sections);
  return c;
}
#ifndef LOOM_PORT_QWENVL_REAL_ASSETS
TEST(PlatformMaterialization, qwenvl) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(Catalog(false));
  ::hrx::loom_port::testing::CheckPlatformMaterialization(Catalog(true));
}
TEST(QwenVlConfiguration, RequiresDeclaredTextBlockCount) {
  auto catalog = Catalog(true);
  const auto count = std::find_if(
      catalog.metadata.begin(), catalog.metadata.end(),
      [](const auto &entry) { return entry.key == "qwen3vl.block_count"; });
  ASSERT_NE(count, catalog.metadata.end());
  catalog.metadata.erase(count);

  model::ModelDescriptor descriptor;
  std::string error;
  EXPECT_FALSE(model::LoadModelDescriptor(catalog, &descriptor, &error));
  EXPECT_EQ(error, "missing required metadata: qwen3vl.block_count");
}

TEST(QwenVlConfiguration, KeepsSourceFamilyAndUsesExistingBackbone) {
  for (bool third : {false, true}) {
    auto c = Catalog(third);
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    EXPECT_EQ(m.family, third ? "qwen3vl" : "qwen2vl");
    ASSERT_TRUE(m.vision_language);
    EXPECT_EQ(m.vision_language->interleaved_rope, third);
    EXPECT_EQ(m.vision_language->deepstack_layers, third ? 1u : 0u);
    EXPECT_EQ(m.vision_language->rope_sections,
              (third ? std::array<uint64_t, 4>{24, 20, 20, 0}
                     : std::array<uint64_t, 4>{16, 24, 24, 0}));
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, "weights.gguf", {8, 128}, &f, &error))
        << error;
    EXPECT_NE(f.source.find(third ? "@loom_port.model.hidden_size = 2560"
                                  : "@loom_port.model.hidden_size = 1536"),
              std::string::npos);
    EXPECT_TRUE(m.output_tied_to_embedding);
  }
}
TEST(QwenVlConfiguration, RejectsMalformedSourceFactsTransactionally) {
  for (bool third : {false, true})
    for (int mutation = 0; mutation < 7; ++mutation) {
      auto c = Catalog(third);
      auto &field = c.metadata.back();
      if (mutation == 0)
        field.key += ".missing";
      if (mutation == 1)
        field.source_type = 4;
      if (mutation == 2)
        field.element_count = 3;
      if (mutation == 3)
        field.elements_omitted = true;
      if (mutation == 4)
        field.elements[0] = int64_t(-1);
      if (mutation == 5)
        field.elements[0] = uint64_t(65);
      if (mutation == 6)
        field.elements[3] = uint64_t(1);
      model::ModelDescriptor m;
      m.family = "unchanged";
      std::string error;
      EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << mutation;
      EXPECT_EQ(m.family, "unchanged");
      EXPECT_FALSE(error.empty());
    }
}
TEST(QwenVlConfiguration, RejectsMissingRolesAndPhysicalFaults) {
  for (bool third : {false, true}) {
    auto c = Catalog(third);
    std::string error;
    model::ModelDescriptor m;
    const std::string required =
        third ? "blk.0.attn_q_norm.weight" : "blk.0.attn_q.bias";
    c.tensors.erase(
        std::find_if(c.tensors.begin(), c.tensors.end(),
                     [&](const auto &t) { return t.name == required; }));
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error));
    c = Catalog(third);
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
    for (int mutation = 0; mutation < 7; ++mutation) {
      auto bad = m;
      if (mutation == 0)
        bad.vision_language.reset();
      if (mutation == 1)
        bad.vision_language->interleaved_rope = !third;
      if (mutation == 2)
        bad.vision_language->rope_sections[0] = 65;
      if (mutation == 3)
        bad.vision_language->deepstack_layers = bad.layers.size() + 1;
      if (mutation == 4)
        bad.layers[0].tensors[0].tensor.byte_size++;
      if (mutation == 5)
        bad.layers[0].tensors[0].tensor.rank = 2;
      if (mutation == 6)
        bad.globals[0].tensor.absolute_offset = UINT64_MAX;
      ConfigurationFacts out;
      out.source = "unchanged";
      EXPECT_FALSE(
          DeriveConfiguration(bad, "weights.gguf", {8, 128}, &out, &error))
          << mutation;
      EXPECT_EQ(out.source, "unchanged");
    }
  }
}
#else
TEST(QwenVlConfiguration, AllThreeActualHeadersRetainEveryPhysicalBinding) {
  struct Case {
    const char *env;
    const char *family;
    uint64_t hidden, layers, ffn, qheads, kheads;
    bool tied;
  };
  for (const auto &c :
       std::vector<Case>{{"LOOM_PORT_TEST_QWEN2VL_GGUF", "qwen2vl", 3584, 28,
                          18944, 28, 4, false},
                         {"LOOM_PORT_TEST_QWEN3VL_4B_GGUF", "qwen3vl", 2560, 36,
                          9728, 32, 8, true},
                         {"LOOM_PORT_TEST_QWEN3VL_8B_GGUF", "qwen3vl", 4096, 36,
                          12288, 32, 8, false}}) {
    const char *path = std::getenv(c.env);
    ASSERT_NE(path, nullptr) << c.env;
    std::unique_ptr<FILE, decltype(&std::fclose)> input(std::fopen(path, "rb"),
                                                        &std::fclose);
    ASSERT_TRUE(input);
    model::GgufCatalog catalog;
    std::string error;
    ASSERT_TRUE(model::ReadGgufCatalog(input.get(), &catalog, &error)) << error;
    model::ModelDescriptor m;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    EXPECT_EQ(m.family, c.family);
    EXPECT_EQ(m.embedding_width, c.hidden);
    ASSERT_EQ(m.layers.size(), c.layers);
    ASSERT_TRUE(m.vision_language);
    EXPECT_EQ(m.vision_language->deepstack_layers,
              m.family == "qwen3vl" ? 3u : 0u);
    for (const auto &layer : m.layers) {
      EXPECT_EQ(layer.feed_forward_width, c.ffn);
      EXPECT_EQ(layer.query_heads, c.qheads);
      EXPECT_EQ(layer.kv_heads, c.kheads);
    }
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, path, {8, 128}, &f, &error)) << error;
    std::set<std::string> physical;
    for (const auto &p : f.parameters)
      physical.insert(p.tensor.name);
    EXPECT_EQ(physical.size(), catalog.tensors.size());
    EXPECT_EQ(m.output_tied_to_embedding, c.tied);
    for (const auto &p : f.parameters) {
      const auto *t = model::FindTensor(catalog, p.tensor.name);
      ASSERT_NE(t, nullptr);
      EXPECT_EQ(p.tensor.absolute_offset, t->absolute_offset);
      EXPECT_EQ(p.tensor.byte_size, t->byte_size);
      EXPECT_EQ(p.tensor.storage_type, t->storage_type);
      EXPECT_EQ(p.tensor.rank, t->rank);
      EXPECT_EQ(p.tensor.normalized_extents, t->normalized_extents);
    }
  }
}
#endif
} // namespace
} // namespace hrx::loom_port
