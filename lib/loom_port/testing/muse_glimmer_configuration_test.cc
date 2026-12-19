// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "gtest/gtest.h"
#include "tools/model/dflash_descriptor.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <set>
namespace hrx::loom_port {
namespace {
model::GgufCatalog Catalog(bool q8, uint64_t hidden = 6656,
                           uint64_t ffn = 19968, uint64_t qh = 32,
                           uint64_t kh = 2, uint32_t layers = 52,
                           uint64_t vocabulary = 202048) {
  model::GgufCatalog c;
  c.architecture = "muse-glimmer";
  c.name = "Muse header fixture";
  for (auto [key, v] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", layers},
           {"context_length", 131072},
           {"embedding_length", hidden},
           {"feed_forward_length", ffn},
           {"attention.head_count", qh},
           {"attention.head_count_kv", kh},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"attention.sliding_window", 2048}})
    c.metadata.push_back({std::string("muse-glimmer.") + key, 4, v});
  for (auto [key, v] : std::vector<std::pair<const char *, double>>{
           {"rope.freq_base", 500000},
           {"attention.layer_norm_rms_epsilon", double(float(1e-5))},
           {"logit_scale", double(float(.1961161345243454))},
           {"final_logit_softcapping", 20}})
    c.metadata.push_back({std::string("muse-glimmer.") + key, 6, v});
  model::MetadataRecord pattern;
  pattern.key = "muse-glimmer.attention.sliding_window_pattern";
  if (q8) {
    pattern.source_type = 9;
    pattern.element_type = 7;
    pattern.element_count = layers;
    for (uint32_t i = 0; i < layers; ++i)
      pattern.elements.push_back(bool(i % 4 != 3));
  } else {
    pattern.source_type = 4;
    pattern.scalar = uint64_t{4};
  }
  c.metadata.push_back(pattern);
  model::MetadataRecord vocab;
  vocab.key = "tokenizer.ggml.tokens";
  vocab.source_type = 9;
  vocab.element_type = 8;
  vocab.element_count = vocabulary;
  vocab.elements_omitted = true;
  c.metadata.push_back(vocab);
  uint64_t next = 4096;
  const auto tensor = [&](std::string name, uint32_t tag, uint64_t a,
                          uint64_t b = 1, uint64_t x = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.storage_type = tag;
    t.rank = x != 1 ? 3 : b != 1 ? 2 : 1;
    t.normalized_extents = {int64_t(a), int64_t(b), int64_t(x), 1};
    // Independent on-disk block facts; do not call the producer's byte-size
    // helper.
    uint64_t block = 1, bytes = 4;
    switch (tag) {
    case 0:
      break;
    case 6:
      block = 32;
      bytes = 22;
      break;
    case 8:
      block = 32;
      bytes = 34;
      break;
    case 12:
      block = 256;
      bytes = 144;
      break;
    case 13:
      block = 256;
      bytes = 176;
      break;
    case 14:
      block = 256;
      bytes = 210;
      break;
    default:
      std::abort();
    }
    if (a % block)
      std::abort();
    t.byte_size = a / block * bytes * b * x;
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };

  tensor("token_embd.weight", q8 ? 8 : 14, hidden, vocabulary);
  tensor("output.weight", q8 ? 8 : 14, hidden, vocabulary);
  tensor("output_norm.weight", 0, hidden);
  for (uint32_t i = 0; i < layers; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    for (const char *r :
         {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
      tensor(p + r + ".weight", 0, hidden);
    for (const char *r : {"attn_q_norm", "attn_k_norm"})
      tensor(p + r + ".weight", 0, 128);
    tensor(p + "attn_q.weight", q8 ? 8 : 12, hidden, qh * 128);
    tensor(p + "attn_k.weight", q8 ? 8 : 14, hidden, kh * 128);
    tensor(p + "attn_v.weight", q8 ? 8 : 14, hidden, kh * 128);
    tensor(p + "attn_gate.weight", q8 ? 8 : 12, hidden, qh * 128);
    tensor(p + "attn_output.weight", q8 ? 8 : 13, qh * 128, hidden);
    tensor(p + "ffn_gate.weight", q8 ? 12 : 13, hidden, ffn);
    tensor(p + "ffn_up.weight", q8 ? 12 : 13, hidden, ffn);
    tensor(p + "ffn_down.weight", q8 ? 12 : 13, ffn, hidden);
  }
  return c;
}
void Preserved(const model::GgufCatalog &c, const ConfigurationFacts &f) {
  ASSERT_EQ(f.parameters.size(), 731u);
  std::set<std::string> names;
  for (const auto &p : f.parameters) {
    EXPECT_TRUE(names.insert(p.tensor.name).second);
    const auto *t = model::FindTensor(c, p.tensor.name);
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(p.tensor.rank, t->rank);
    EXPECT_EQ(p.tensor.normalized_extents, t->normalized_extents);
    EXPECT_EQ(p.tensor.absolute_offset, t->absolute_offset);
    EXPECT_EQ(p.tensor.byte_size, t->byte_size);
    EXPECT_EQ(p.tensor.storage_type, t->storage_type);
  }
}
#ifndef LOOM_PORT_MUSE_REAL_ASSETS
TEST(MuseConfiguration, MissingBaseKeepsLogicalFallbackAndNumericalRejection) {
  auto catalog = Catalog(false);
  catalog.metadata.erase(
      std::remove_if(catalog.metadata.begin(), catalog.metadata.end(),
                     [](const auto &field) {
                       return field.key == "muse-glimmer.rope.freq_base";
                     }),
      catalog.metadata.end());
  model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
  EXPECT_EQ(model.rope.base, 0);
  ConfigurationFacts facts;
  facts.source = "unchanged";
  EXPECT_FALSE(
      DeriveConfiguration(model, "logical-only", {17, 2048}, &facts, &error));
  EXPECT_EQ(facts.source, "unchanged");
  EXPECT_FALSE(error.empty());
}
TEST(PlatformMaterialization, muse_glimmer) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(Catalog(false));
}
TEST(MuseGlimmerConfiguration, BothCompleteProfilesAndEquivalentSchedules) {
  for (bool q8 : {false, true}) {
    auto c = Catalog(q8);
    model::ModelDescriptor m;
    std::string e;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
    for (size_t i = 0; i < 52; ++i) {
      EXPECT_EQ(m.layers[i].attention_window, i % 4 == 3 ? 0u : 2048u);
      EXPECT_EQ(m.layers[i].rope_width, i % 4 == 3 ? 0u : 128u);
      EXPECT_EQ(m.layers[i].rope_enabled, i % 4 != 3);
    }
    for (uint32_t rows : {1, 17, 128}) {
      ConfigurationFacts f;
      ASSERT_TRUE(DeriveConfiguration(m, "fixture.gguf", {rows, 2112}, &f, &e))
          << e;
      Preserved(c, f);
      EXPECT_NE(f.source.find("@loom_port.model.post_epsilon"),
                std::string::npos);
    }
  }
}
TEST(MuseGlimmerConfiguration, DFlashReservesHistoryAndProgressBeforeKv) {
  model::ModelDescriptor target;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(Catalog(false), &target, &error))
      << error;
  model::DFlashDescriptor draft{};
  ConfigurationSettings settings{32, 1024};
  settings.dflash = &draft;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(target, "fixture.gguf", settings, &facts, &error))
      << error;
  EXPECT_NE(facts.source.find(
                "config.def @loom_port.attention.cache_base = 2560 : offset"),
            std::string::npos);
}
TEST(MuseGlimmerConfiguration, NewSizeAndMixedFormatsNeedNoFamilyAlgorithm) {
  auto c = Catalog(false, 2048, 4096, 16, 2, 4, 512);
  // An existing canonical-only format replaces one projection while physical
  // source identity and an independent block-size calculation remain explicit.
  auto &query =
      *std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
        return t.name == "blk.0.attn_q.weight";
      });
  query.storage_type = 23;
  query.byte_size = 2048u / 256u * 136u * 2048u;
  model::ModelDescriptor m;
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, "mixed-muse", {17, 2112}, &facts, &error))
      << error;
  EXPECT_EQ(facts.parameters.size(), 3u + 14u * 4u);
  EXPECT_TRUE(error.empty());
  testing::CheckPlatformMaterialization(m);
}
TEST(MuseGlimmerConfiguration, RejectsDescriptorMutationsTransactionally) {
  for (bool q8 : {false, true}) {
    auto c = Catalog(q8);
    model::ModelDescriptor original;
    std::string e;
    ASSERT_TRUE(model::LoadModelDescriptor(c, &original, &e)) << e;
    for (int test = 0; test < 19; ++test) {
      SCOPED_TRACE(test);
      auto m = original;
      ConfigurationSettings s{17, 2112};
      switch (test) {
      case 0:
        m.embedding_width--;
        break;
      case 1:
        m.vocabulary_size--;
        break;
      case 2:
        m.layers.back().index++;
        break;
      case 3:
        m.key_head_width = 64;
        break;
      case 4:
        m.rope.base = 1;
        break;
      case 5:
        m.rms_epsilon = std::numeric_limits<double>::quiet_NaN();
        break;
      case 6:
        m.rope.scaling_factor = 2;
        break;
      case 7:
        m.output_tied_to_embedding = true;
        break;
      case 8:
        m.layers[3].attention_window = 2048;
        break;
      case 9:
        m.layers[2].rope_width = 0;
        break;
      case 10:
        m.layers[0].query_heads = 16;
        break;
      case 11:
        m.layers[0].feed_forward_width--;
        break;
      case 12:
        m.layers[0].tensors[0].tensor.byte_size--;
        break;
      case 13:
        s.context_capacity = 131073;
        break;
      case 14:
        m.rope.scaling_kind = "yarn";
        break;
      case 15:
        m.layers[0].rope_base = 10000;
        break;
      case 16:
        m.value_head_width = 64;
        break;
      case 17:
        m.training_context = 0;
        break;
      case 18:
        m.layers[2].rope_enabled = false;
        break;
      }
      ConfigurationFacts f;
      f.source = "preserved";
      EXPECT_FALSE(DeriveConfiguration(m, "fixture.gguf", s, &f, &e));
      EXPECT_EQ(f.source, "preserved");
      EXPECT_FALSE(e.empty());
    }
  }
}
TEST(MuseGlimmerConfiguration, RejectsMalformedSourceMetadataTransactionally) {
  for (int test = 0; test < 8; ++test) {
    auto c = Catalog(true);
    auto field = [&](const std::string &key) -> model::MetadataRecord & {
      return *std::find_if(
          c.metadata.begin(), c.metadata.end(),
          [&](const auto &r) { return r.key == "muse-glimmer." + key; });
    };
    switch (test) {
    case 0:
      field("attention.sliding_window_pattern").elements[3] = true;
      break;
    case 1:
      field("attention.sliding_window_pattern").element_type = 4;
      break;
    case 2:
      field("attention.sliding_window_pattern").element_count = 1;
      break;
    case 3:
      field("logit_scale").scalar = 1.0;
      break;
    case 4:
      field("final_logit_softcapping").scalar =
          std::numeric_limits<double>::infinity();
      break;
    case 5:
      c.tensors.erase(c.tensors.begin());
      break;
    case 6:
      field("attention.sliding_window_pattern").elements_omitted = true;
      break;
    case 7:
      field("attention.sliding_window_pattern").source_type = 7;
      field("attention.sliding_window_pattern").scalar = true;
      break;
    }
    model::ModelDescriptor m;
    m.name = "preserved";
    std::string e;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &e));
    EXPECT_EQ(m.name, "preserved");
    EXPECT_FALSE(e.empty());
  }
}
#else
TEST(MuseGlimmerRealAssets, BothOriginalCompleteRoleProfiles) {
  for (const char *key : {"HRX_MUSE_GGML_GGUF", "HRX_MUSE_UNSLOTH_GGUF"}) {
    const char *path = std::getenv(key);
    ASSERT_TRUE(path && *path) << key;
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                       std::fclose);
    ASSERT_TRUE(file);
    ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
    model::GgufCatalog c;
    model::ModelDescriptor m;
    std::string e;
    ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &e)) << e;
    ASSERT_EQ(c.tensors.size(), 731u);
    ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &e)) << e;
    for (uint32_t rows : {1, 17, 128}) {
      ConfigurationFacts f;
      ASSERT_TRUE(DeriveConfiguration(m, path, {rows, 2112}, &f, &e)) << e;
      Preserved(c, f);
    }
  }
}
#endif
} // namespace
} // namespace hrx::loom_port
