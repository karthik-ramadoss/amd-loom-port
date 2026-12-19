// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/phi3_fixture.h"
#include "tools/model/gguf_catalog.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
namespace hrx::loom_port {
namespace {
TEST(PlatformMaterialization, phi3) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(
      testing::Phi3ModelFacts());
}
TEST(Phi3Configuration, OriginalFusedRecordsAndShortFactorOnly) {
  const auto m = testing::Phi3ModelFacts();
  for (const auto rows : {1u, 17u, 65u}) {
    ConfigurationFacts f;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {rows, 4096}, &f, &error))
        << error;
    EXPECT_EQ(f.parameters.size(), 4 + 6 * m.layers.size());
    size_t short_factors = 0, qkv = 0, gate_up = 0;
    for (const auto &b : f.parameters) {
      short_factors += b.role == "rope_factors_short";
      qkv += b.role == "qkv";
      gate_up += b.role == "gate_up";
      EXPECT_NE(b.role, "rope_factors_long");
      EXPECT_NE(b.role, "ffn_gate");
      EXPECT_NE(b.role, "query");
      EXPECT_NE(b.role, "key");
      EXPECT_NE(b.role, "value");
      if (b.role == "qkv") {
        EXPECT_EQ(b.tensor.storage_type, 13u);
        EXPECT_EQ(b.tensor.normalized_extents[1], 5120);
        EXPECT_EQ(b.tensor.byte_size, 3072u * 5120u / 256u * 176u);
      }
      if (b.role == "gate_up") {
        EXPECT_EQ(b.tensor.storage_type, 12u);
        EXPECT_EQ(b.tensor.normalized_extents[1], 16384);
        EXPECT_EQ(b.tensor.byte_size, 3072u * 16384u / 256u * 144u);
      }
    }
    EXPECT_EQ(short_factors, 1u);
    EXPECT_EQ(qkv, m.layers.size());
    EXPECT_EQ(gate_up, m.layers.size());
    const auto step = f.source.find("@loom_port.model.rope_log_step = ");
    ASSERT_NE(step, std::string::npos);
    const auto number = f.source.find("= ", step) + 2;
    EXPECT_NEAR(std::stod(f.source.substr(number)), -0.19188209108283716, 1e-8);
    EXPECT_NE(
        f.source.find("@loom_port.model.rope_amplitude = 1.190238118e+00"),
        std::string::npos);
  }
}
TEST(Phi3Configuration, FusedMatrixDomainTracksTagsAndCapacity) {
  for (uint64_t kh : {64u, 128u}) {
    auto m = testing::Phi3ModelFacts(1, 1024, 4096, 128, kh, 512);
    auto &qkv =
        *std::find_if(m.layers[0].tensors.begin(), m.layers[0].tensors.end(),
                      [](const auto &b) { return b.role == "qkv"; });
    // Q5_K remains canonical at the wider fused extent; Q4_K bulk has the
    // independently stated32768-column matrix bound. Short rows stay canonical.
    for (uint32_t tag : {13u, 12u}) {
      qkv.tensor.storage_type = tag;
      qkv.tensor.byte_size =
          1024u / 256u * (tag == 13 ? 176u : 144u) * (128 + 2 * kh) * 128;
      for (uint64_t rows : {16u, 17u}) {
        ConfigurationFacts f;
        f.source = "prior";
        std::string error;
        const bool supported = tag == 13 || rows == 16 || kh == 64;
        EXPECT_EQ(
            DeriveConfiguration(m, "fused-variant", {rows, 4096}, &f, &error),
            supported)
            << error;
        if (supported)
          EXPECT_TRUE(error.empty());
        else {
          EXPECT_EQ(f.source, "prior");
          EXPECT_FALSE(error.empty());
        }
      }
    }
  }
}
TEST(Phi3Configuration,
     RejectsMalformedFactsAndOversizedContextTransactionally) {
  for (int mutation = 0; mutation < 12; ++mutation) {
    auto m = testing::Phi3ModelFacts();
    ConfigurationSettings s{17, 4096};
    if (mutation == 0)
      s.context_capacity = 131073;
    if (mutation == 1)
      m.rope.width = 130;
    if (mutation == 2)
      m.rope.original_context = 0;
    if (mutation == 3)
      m.rope.longrope_amplitude = 0;
    if (mutation == 4)
      m.rope.longrope_amplitude = std::numeric_limits<float>::infinity();
    if (mutation == 5)
      m.globals[3].tensor.normalized_extents[0] = 47;
    if (mutation == 6)
      m.layers[0].tensors[2].tensor.normalized_extents[1] = 3072;
    if (mutation == 7)
      m.layers[0].tensors[4].tensor.normalized_extents[1] = 8192;
    if (mutation == 8)
      m.layers[0].tensors[2].tensor.byte_size -= 1;
    if (mutation == 9)
      m.layers[0].query_heads = 1;
    if (mutation == 10)
      m.layers[0].attention_window = 2048;
    if (mutation == 11)
      m.value_head_width = 80;
    ConfigurationFacts f;
    f.source = "prior";
    std::string error;
    EXPECT_FALSE(DeriveConfiguration(m, "fixture", s, &f, &error)) << mutation;
    EXPECT_EQ(f.source, "prior");
    EXPECT_FALSE(error.empty());
  }
}
TEST(Phi3Configuration, SelectsOriginalFactorsOnceFromConfiguredCapacity) {
  for (const auto capacity : {4096u, 4160u, 8192u, 131072u}) {
    auto m = testing::Phi3ModelFacts();
    const bool use_long = capacity > 4096;
    const std::string selected =
        use_long ? "rope_factors_long" : "rope_factors_short";
    const std::string unused =
        use_long ? "rope_factors_short" : "rope_factors_long";
    // Routing must not require the unselected parameter, even if it is absent.
    m.globals.erase(
        std::remove_if(m.globals.begin(), m.globals.end(),
                       [&](const auto &b) { return b.role == unused; }),
        m.globals.end());
    ConfigurationFacts f;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, capacity}, &f, &error))
        << capacity << ": " << error;
    size_t factors = 0;
    for (const auto &b : f.parameters) {
      EXPECT_NE(b.role, unused);
      if (b.role != selected)
        continue;
      ++factors;
      EXPECT_EQ(b.tensor.name, selected + ".weight");
      EXPECT_EQ(b.tensor.byte_size, 192u);
      EXPECT_EQ(b.tensor.storage_type, 0u);
    }
    EXPECT_EQ(factors, 1u);
    EXPECT_NE(f.source.find("@loom_port.model.long_rope = " +
                            std::to_string(use_long) + " : index"),
              std::string::npos);
    auto selected_tensor =
        std::find_if(m.globals.begin(), m.globals.end(),
                     [&](const auto &b) { return b.role == selected; });
    ASSERT_NE(selected_tensor, m.globals.end());
    for (int mutation = 0; mutation < 4; ++mutation) {
      auto bad = m;
      auto &t = std::find_if(bad.globals.begin(), bad.globals.end(),
                             [&](const auto &b) { return b.role == selected; })
                    ->tensor;
      if (mutation == 0)
        t.normalized_extents[0] = 47;
      if (mutation == 1)
        t.byte_size = 191;
      if (mutation == 2)
        t.storage_type = 1;
      if (mutation == 3)
        t.absolute_offset = std::numeric_limits<uint64_t>::max() - 100;
      ConfigurationFacts rejected;
      rejected.source = "prior";
      EXPECT_FALSE(DeriveConfiguration(bad, "fixture", {17, capacity},
                                       &rejected, &error))
          << capacity << ": " << mutation;
      EXPECT_EQ(rejected.source, "prior");
    }
  }
}
TEST(Phi3Configuration, SelectsFactorsAtAlternateSourceContext) {
  constexpr uint32_t original_context = 2048;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(testing::Phi3Catalog(original_context),
                                         &m, &error))
      << error;
  EXPECT_EQ(m.rope.original_context, original_context);
  for (const auto capacity : {original_context, original_context + 64}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, capacity}, &f, &error))
        << error;
    const bool use_long = capacity > original_context;
    EXPECT_NE(f.source.find("@loom_port.model.long_rope = " +
                            std::to_string(use_long) + " : index"),
              std::string::npos);
    const std::string selected =
        use_long ? "rope_factors_long" : "rope_factors_short";
    const std::string unused =
        use_long ? "rope_factors_short" : "rope_factors_long";
    EXPECT_EQ(std::count_if(f.parameters.begin(), f.parameters.end(),
                            [&](const auto &b) { return b.role == selected; }),
              1);
    EXPECT_TRUE(std::none_of(f.parameters.begin(), f.parameters.end(),
                             [&](const auto &b) { return b.role == unused; }));
  }
  model::ModelDescriptor rejected;
  rejected.family = "prior";
  EXPECT_FALSE(
      model::LoadModelDescriptor(testing::Phi3Catalog(0), &rejected, &error));
  EXPECT_EQ(rejected.family, "prior");
}
TEST(Phi3Descriptor, MissingAmplitudeDefaultsToOne) {
  for (bool full_width : {false, true}) {
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(
        testing::Phi3CatalogWithoutAmplitude(full_width), &m, &error))
        << error;
    EXPECT_FLOAT_EQ(m.rope.longrope_amplitude, 1.0f);
    EXPECT_EQ(m.rope.width, full_width ? 128u : 96u);
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 32768}, &facts, &error))
        << error;
    EXPECT_NE(facts.source.find("@loom_port.model.rope_amplitude = 1"),
              std::string::npos);
  }
}
TEST(Phi3Descriptor, BindsOriginalFusedStorageAndBothSourceFactorVectors) {
  auto c = testing::Phi3Catalog();
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(m.family, "phi3");
  EXPECT_EQ(m.rope.width, 96u);
  EXPECT_EQ(m.rope.original_context, 4096u);
  EXPECT_TRUE(m.output_tied_to_embedding);
  EXPECT_EQ(m.globals.size(), 5u);
  for (const auto &l : m.layers) {
    EXPECT_EQ(l.tensors.size(), 6u);
    EXPECT_EQ(l.query_heads, 24u);
    EXPECT_EQ(l.kv_heads, 8u);
  }
  for (int mutation = 0; mutation < 5; ++mutation) {
    auto bad = c;
    if (mutation < 3) {
      const char *name = mutation == 0   ? "blk.0.attn_qkv.weight"
                         : mutation == 1 ? "blk.0.ffn_up.weight"
                                         : "rope_factors_short.weight";
      auto t = std::find_if(bad.tensors.begin(), bad.tensors.end(),
                            [&](const auto &t) { return t.name == name; });
      ASSERT_NE(t, bad.tensors.end());
      t->normalized_extents[mutation == 2 ? 0 : 1] -= 1;
    }
    if (mutation == 3) {
      auto t = bad.tensors.back();
      t.name = "rope_unclaimed.weight";
      bad.tensors.push_back(t);
    }
    if (mutation == 4) {
      auto t = bad.tensors.back();
      t.name = "blk.0.attn_q_norm.weight";
      bad.tensors.push_back(t);
    }
    model::ModelDescriptor out;
    out.family = "prior";
    EXPECT_FALSE(model::LoadModelDescriptor(bad, &out, &error)) << mutation;
    EXPECT_EQ(out.family, "prior");
  }
}
#ifdef LOOM_PORT_PHI3_REAL_ASSETS
TEST(Phi3RealAssets, EveryOriginalRangeAndLongRoPECapacities) {
  const auto *path = std::getenv("HRX_PHI3_GGUF");
  ASSERT_NE(path, nullptr);
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  std::setvbuf(file.get(), nullptr, _IONBF, 0);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_EQ(c.tensors.size(), 196u);
  ASSERT_EQ(m.layers.size(), 32u);
  EXPECT_EQ(m.embedding_width, 3072u);
  EXPECT_EQ(m.vocabulary_size, 200064u);
  EXPECT_FLOAT_EQ(m.rope.longrope_amplitude, 1.190238118171692f);
  for (const auto capacity : {4096u, 4160u, 8192u, 131072u}) {
    ConfigurationFacts f;
    ASSERT_TRUE(DeriveConfiguration(m, path, {17, capacity}, &f, &error))
        << error;
    EXPECT_EQ(f.parameters.size(), 196u);
    for (const auto &b : f.parameters) {
      const auto *t = model::FindTensor(c, b.tensor.name);
      ASSERT_NE(t, nullptr);
      EXPECT_EQ(b.tensor.normalized_extents, t->normalized_extents);
      EXPECT_EQ(b.tensor.byte_size, t->byte_size);
      EXPECT_EQ(b.tensor.absolute_offset, t->absolute_offset);
      EXPECT_EQ(b.tensor.storage_type, t->storage_type);
      EXPECT_NE(b.role,
                capacity > 4096 ? "rope_factors_short" : "rope_factors_long");
    }
  }
}
#endif
} // namespace
} // namespace hrx::loom_port
