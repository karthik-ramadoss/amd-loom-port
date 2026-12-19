// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <limits>
#include <memory>
#include <set>
namespace hrx::loom_port {
namespace {
struct MlaGeometry {
  uint64_t heads = 40, key = 96, value = 64, rope = 32;
  uint64_t query_rank = 768, kv_rank = 256;
};
model::GgufCatalog
MiniCpm3Catalog(uint64_t ffn = 6400, int down = -1, uint64_t layers = 62,
                uint64_t vocabulary = 73448, uint32_t embedding_tag = 14,
                uint32_t query_tag = 12, MlaGeometry mla = {}) {
  model::GgufCatalog c;
  c.architecture = "minicpm3";
  c.name = "MiniCPM3 low-rank fixture";
  for (auto [key, value] : std::map<std::string, uint64_t>{
           {"block_count", layers},
           {"embedding_length", 2560},
           {"vocab_size", vocabulary},
           {"context_length", 32768},
           {"feed_forward_length", ffn},
           {"attention.head_count", mla.heads},
           {"attention.head_count_kv", mla.heads},
           {"attention.key_length", mla.key},
           {"attention.value_length", mla.value},
           {"rope.dimension_count", mla.rope},
           {"attention.q_lora_rank", mla.query_rank},
           {"attention.kv_lora_rank", mla.kv_rank}})
    c.metadata.push_back({"minicpm3." + key, 4, value});
  c.metadata.push_back(
      {"minicpm3.attention.layer_norm_rms_epsilon", 12, double(float(1e-5))});
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t in,
                    uint64_t out = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = out == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(in), int64_t(out), 1, 1};
    t.storage_type = tag;
    t.byte_size =
        tag == 0 ? in * out * 4 : in * out / 256 * (tag == 12 ? 144 : 210);
    t.absolute_offset = next;
    next += (t.byte_size + 255) / 256 * 256;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", embedding_tag, 2560, vocabulary);
  tensor("output_norm.weight", 0, 2560);
  tensor("rope_factors_short.weight", 0, mla.rope / 2);
  tensor("rope_factors_long.weight", 0, mla.rope / 2);
  for (uint32_t i = 0; i < layers; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, 2560);
    tensor(p + "ffn_norm.weight", 0, 2560);
    tensor(p + "attn_q_a.weight", query_tag, 2560, mla.query_rank);
    tensor(p + "attn_q_a_norm.weight", 0, mla.query_rank);
    tensor(p + "attn_q_b.weight", 12, mla.query_rank, mla.heads * mla.key);
    tensor(p + "attn_kv_a_mqa.weight", 12, 2560, mla.kv_rank + mla.rope);
    tensor(p + "attn_kv_a_norm.weight", 0, mla.kv_rank);
    tensor(p + "attn_kv_b.weight", 12, mla.kv_rank,
           mla.heads * (mla.key - mla.rope + mla.value));
    tensor(p + "attn_output.weight", 12, mla.heads * mla.value, 2560);
    tensor(p + "ffn_gate.weight", 12, 2560, ffn);
    tensor(p + "ffn_up.weight", 12, 2560, ffn);
    tensor(p + "ffn_down.weight", down < 0 ? (i % 2 ? 12 : 14) : down, ffn,
           2560);
  }
  return c;
}
#ifdef LOOM_PORT_TEST_HAS_SPIRV
TEST(MiniCpm3, MaterializesPortableAbsorbedAttention) {
  std::string ir;
  testing::CheckPlatformMaterialization(MiniCpm3Catalog(), &ir, 17,
                                        "spirv:vulkan1.3+coop-matrix");
  EXPECT_NE(ir.find("absorb_combined_key"), std::string::npos);
  EXPECT_NE(ir.find("kernel.def target(@llm.platform.target.wave32) "
                    "@llm.projection.q6k_add_residual"),
            std::string::npos);
  EXPECT_NE(ir.find("kernel.launch @llm.attention.attend_latent_prefix"),
            std::string::npos);
  EXPECT_EQ(ir.find("kernel.launch @llm.portable.attention.mma_prefill"),
            std::string::npos);
}
#endif

TEST(PlatformMaterialization, minicpm3) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(MiniCpm3Catalog());
}
TEST(MiniCpm3, MaterializesAlternateVocabularyDepthAndFormats) {
  auto c = MiniCpm3Catalog(6400, -1, 3, 32768, 12, 14);
  c.metadata.push_back({"minicpm3.rope.freq_base", 6, 20000.0});
  auto epsilon =
      std::find_if(c.metadata.begin(), c.metadata.end(), [](const auto &field) {
        return field.key == "minicpm3.attention.layer_norm_rms_epsilon";
      });
  ASSERT_NE(epsilon, c.metadata.end());
  epsilon->scalar = 0.00002;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.rope.base, 20000.0);
  EXPECT_EQ(m.rms_epsilon, 0.00002);
  testing::CheckPlatformMaterialization(m);
}
TEST(MiniCpm3, MaterializesAlternateMlaRanksAndKvStride) {
  const MlaGeometry mla{32, 104, 80, 40, 512, 512};
  const auto catalog = MiniCpm3Catalog(6400, -1, 3, 32768, 14, 12, mla);
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
  m.training_context = 65536;
  ConfigurationFacts facts;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 65536}, &facts, &error))
      << error;
  for (const auto &definition : {
           "q_lora_rank = 512",
           "kv_lora_rank = 512",
           "qk_rope_head_dim = 40",
           "qk_nope_head_dim = 64",
           "head_size = 128",
           "kv_size = 4096",
       })
    EXPECT_NE(facts.source.find(std::string("@loom_port.model.") + definition),
              std::string::npos);
  testing::CheckPlatformMaterialization(m);
}
TEST(MiniCpm3, OriginalRanksAndDistinctLogicalPhysicalHeads) {
  const auto c = MiniCpm3Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(m.low_rank_attention);
  EXPECT_EQ(m.low_rank_attention->query_rank, 768u);
  EXPECT_EQ(m.low_rank_attention->kv_rank, 256u);
  EXPECT_EQ(m.key_head_width, 96u);
  EXPECT_EQ(m.value_head_width, 64u);
  EXPECT_EQ(m.rope.original_context, 32768u);
  EXPECT_EQ(m.layers[0].rope_width, 32u);
  EXPECT_EQ(m.layers[61].tensors.size(), 12u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  for (const auto rows : {1u, 8u, 17u, 65u}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {rows, 4096}, &f, &error))
        << error;
    EXPECT_EQ(f.parameters.size(), 749u);
    EXPECT_NE(f.source.find("@loom_port.model.qk_nope_head_dim = 64 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loom_port.model.qk_rope_head_dim = 32 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loom_port.model.value_head_size = 64 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loom_port.model.head_size = 128 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loom_port.serving.kv_size = 5120 : index"),
              std::string::npos);
    EXPECT_NE(f.source.find("@loom_port.serving.layer_count = 62 : index"),
              std::string::npos);
    std::set<std::string> names;
    for (const auto &b : f.parameters) {
      names.insert(b.tensor.name);
      EXPECT_NE(b.role, "query");
      EXPECT_NE(b.role, "key");
      EXPECT_NE(b.role, "value");
    }
    EXPECT_EQ(names.size(), 748u);
  }
}
TEST(MiniCpm3, DeclarativeSizeAndQuantVariantsUseExistingOperations) {
  for (const auto &[width, tag] :
       std::vector<std::pair<uint64_t, int>>{{6144, 12}, {6656, 14}}) {
    model::ModelDescriptor m;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        model::LoadModelDescriptor(MiniCpm3Catalog(width, tag), &m, &error))
        << error;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 4096}, &facts, &error))
        << error;
    ::hrx::loom_port::testing::CheckPlatformMaterialization(m);
    EXPECT_EQ(m.layers[61].feed_forward_width, width);
    EXPECT_NE(facts.source.find("@loom_port.model.hidden_size = 2560 : index"),
              std::string::npos);
    EXPECT_EQ(facts.source.find("config.def @minicpm3.attention."),
              std::string::npos);
    for (const auto &p : facts.parameters)
      if (p.role == "ffn_down") {
        EXPECT_EQ(p.tensor.storage_type, uint32_t(tag));
        EXPECT_EQ(p.tensor.normalized_extents[0], int64_t(width));
      }
  }
}
TEST(MiniCpm3, SelectedFfnBoundsAndUnsupportedEncodingRemainTransactional) {
  for (const auto width : {256u, 32768u, 255u, 33024u}) {
    model::ModelDescriptor m;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        model::LoadModelDescriptor(MiniCpm3Catalog(width, 12), &m, &error))
        << error;
    facts.source = "prior";
    EXPECT_EQ(DeriveConfiguration(m, "fixture", {17, 32768}, &facts, &error),
              width == 256 || width == 32768)
        << width << ": " << error;
    if (width == 255 || width == 33024)
      EXPECT_EQ(facts.source, "prior");
  }
  {
    model::ModelDescriptor wide_q6;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(MiniCpm3Catalog(27904, 14), &wide_q6,
                                           &error))
        << error;
    EXPECT_TRUE(
        DeriveConfiguration(wide_q6, "fixture", {17, 32768}, &facts, &error))
        << error;
  }
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(MiniCpm3Catalog(), &m, &error))
      << error;
  for (int mutation = 0; mutation < 9; ++mutation) {
    auto bad = m;
    auto &tensor =
        std::find_if(bad.layers[0].tensors.begin(), bad.layers[0].tensors.end(),
                     [](const auto &b) { return b.role == "query_a"; })
            ->tensor;
    if (mutation == 0)
      tensor.rank = 1;
    if (mutation == 1)
      tensor.byte_size--;
    if (mutation == 2)
      bad.layers[0].tensors.push_back(bad.layers[0].tensors[2]);
    if (mutation == 3)
      bad.rms_epsilon = std::numeric_limits<double>::infinity();
    if (mutation == 4)
      bad.rope.scaling_factor = 2;
    if (mutation == 5)
      bad.globals.push_back(bad.globals[3]);
    if (mutation == 6)
      bad.layers[0].feed_forward_width = 0;
    if (mutation == 7)
      bad.layers[0].attention_window = 64;
    if (mutation == 8)
      bad.layers[0].rope_width = 0;
    ConfigurationFacts facts;
    facts.source = "prior";
    EXPECT_FALSE(DeriveConfiguration(bad, "fixture", {8, 64}, &facts, &error))
        << mutation;
    EXPECT_EQ(facts.source, "prior");
  }
}
TEST(MiniCpm3, LogicalRotaryParsingRemainsSeparateFromSelectedAdmission) {
  auto catalog = MiniCpm3Catalog();
  catalog.metadata.push_back(
      {"minicpm3.rope.scaling.type", 8, std::string("yarn")});
  catalog.metadata.push_back({"minicpm3.rope.scaling.factor", 12, 4.0});
  model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
  EXPECT_EQ(model.rope.scaling_kind, "yarn");
  ConfigurationFacts facts;
  facts.source = "prior";
  EXPECT_FALSE(DeriveConfiguration(model, "fixture", {8, 64}, &facts, &error));
  EXPECT_EQ(facts.source, "prior");
}
TEST(MiniCpm3, RejectMalformedNativeFactsTransactionally) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(MiniCpm3Catalog(), &original, &error))
      << error;
  for (int mutation = 0; mutation < 18; ++mutation) {
    auto m = original;
    ConfigurationSettings s{8, 4096};
    if (mutation == 0)
      m.low_rank_attention.reset();
    if (mutation == 1)
      m.low_rank_attention->query_rank = 769;
    if (mutation == 2)
      m.low_rank_attention->kv_rank = 255;
    if (mutation == 3)
      m.key_head_width = 128;
    if (mutation == 4)
      m.value_head_width = 96;
    if (mutation == 5)
      m.layers[2].kv_heads = 20;
    if (mutation == 6)
      m.layers[3].rope_width = 96;
    if (mutation == 7)
      m.layers[7].attention_window = 32;
    if (mutation == 8)
      m.rope.original_context = 4096;
    if (mutation == 9)
      m.rope.longrope_amplitude = 1.2;
    if (mutation == 10)
      m.globals[2].tensor.absolute_offset += 256;
    if (mutation == 11)
      m.globals[3].tensor.byte_size -= 4;
    if (mutation == 12)
      m.layers[0].tensors[3].tensor.normalized_extents[0] = 256;
    if (mutation == 13)
      m.layers[61].tensors[7].tensor.byte_size--;
    if (mutation == 14)
      m.layers[0].tensors[2].tensor.storage_type = 14;
    if (mutation == 15)
      s.context_capacity = 32769;
    if (mutation == 16)
      m.family = "qwen3";
    if (mutation == 17)
      m.vision_language = model::VisionLanguageDescriptor{};
    ConfigurationFacts out;
    out.source = "prior";
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", s, &out, &error))
        << mutation;
    EXPECT_EQ(out.source, "prior");
    EXPECT_FALSE(error.empty());
  }
}
TEST(MiniCpm3, RejectMalformedOriginalTensorShapesTransactionally) {
  for (const auto *name :
       {"blk.0.attn_q_a.weight", "blk.61.attn_q_b.weight",
        "blk.7.attn_kv_a_mqa.weight", "blk.1.attn_kv_a_norm.weight",
        "blk.2.attn_kv_b.weight", "rope_factors_long.weight"}) {
    auto c = MiniCpm3Catalog();
    auto t = std::find_if(c.tensors.begin(), c.tensors.end(),
                          [&](const auto &t) { return t.name == name; });
    ASSERT_NE(t, c.tensors.end());
    --t->normalized_extents[0];
    model::ModelDescriptor out;
    out.family = "prior";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &out, &error)) << name;
    EXPECT_EQ(out.family, "prior");
  }
}
#ifdef LOOM_PORT_MINICPM3_REAL_ASSETS
TEST(MiniCpm3RealAssets, AllOriginalRecordsAndBoundedCapacities) {
  const char *path = std::getenv("HRX_MINICPM3_GGUF");
  ASSERT_NE(path, nullptr);
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_EQ(c.tensors.size(), 748u);
  ASSERT_EQ(m.layers.size(), 62u);
  for (auto rows : {1u, 8u, 65u}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, path, {rows, 4096}, &f, &error))
        << error;
    std::set<std::string> names;
    for (const auto &b : f.parameters) {
      const auto *t = model::FindTensor(c, b.tensor.name);
      ASSERT_NE(t, nullptr);
      EXPECT_EQ(b.tensor.normalized_extents, t->normalized_extents);
      EXPECT_EQ(b.tensor.storage_type, t->storage_type);
      EXPECT_EQ(b.tensor.byte_size, t->byte_size);
      EXPECT_EQ(b.tensor.absolute_offset, t->absolute_offset);
      names.insert(b.tensor.name);
    }
    EXPECT_EQ(names.size(), c.tensors.size());
  }
}
#endif
} // namespace
} // namespace hrx::loom_port
