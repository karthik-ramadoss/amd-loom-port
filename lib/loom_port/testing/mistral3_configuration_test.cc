// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <cmath>
#include <limits>
namespace hrx::loom_port {
namespace {
model::GgufCatalog Catalog(uint64_t layers = 26, uint64_t hidden = 3072,
                           uint64_t ffn = 9216, uint64_t qh = 32,
                           uint64_t kh = 8, uint64_t vocab = 131072) {
  model::GgufCatalog c;
  c.architecture = "mistral3";
  for (auto [key, value] : std::vector<std::pair<const char *, uint64_t>>{
           {"block_count", layers},
           {"embedding_length", hidden},
           {"feed_forward_length", ffn},
           {"context_length", 262144},
           {"vocab_size", vocab},
           {"attention.head_count", qh},
           {"attention.head_count_kv", kh},
           {"attention.key_length", 128},
           {"attention.value_length", 128},
           {"rope.dimension_count", 128},
           {"rope.scaling.original_context_length", 16384}})
    c.metadata.push_back({std::string("mistral3.") + key, 4, value});
  for (auto [key, value] : std::vector<std::pair<const char *, double>>{
           {"rope.freq_base", 1e6},
           {"attention.layer_norm_rms_epsilon", double(1e-5f)},
           {"rope.scaling.factor", 16},
           {"rope.scaling.yarn_beta_fast", 32},
           {"rope.scaling.yarn_beta_slow", 1},
           {"rope.scaling.yarn_log_multiplier", 1},
           {"attention.temperature_scale", double(.1f)}})
    c.metadata.push_back({std::string("mistral3.") + key, 6, value});
  c.metadata.push_back({"mistral3.rope.scaling.type", 8, std::string("yarn")});
  uint64_t next = 4096;
  auto tensor = [&](std::string name, uint32_t tag, uint64_t k,
                    uint64_t n = 1) {
    model::TensorRecord t;
    t.name = std::move(name);
    t.rank = n == 1 ? 1 : 2;
    t.normalized_extents = {int64_t(k), int64_t(n), 1, 1};
    t.storage_type = tag;
    t.byte_size = tag == 0 ? k * n * 4 : k / 256 * n * (tag == 12 ? 144 : 210);
    t.absolute_offset = next;
    next += (t.byte_size + 31) / 32 * 32;
    c.tensors.push_back(t);
  };
  tensor("token_embd.weight", 14, hidden, vocab);
  tensor("output_norm.weight", 0, hidden);
  for (unsigned i = 0; i < layers; ++i) {
    auto p = "blk." + std::to_string(i) + ".";
    tensor(p + "attn_norm.weight", 0, hidden);
    tensor(p + "ffn_norm.weight", 0, hidden);
    tensor(p + "attn_q.weight", 12, hidden, qh * 128);
    tensor(p + "attn_k.weight", 12, hidden, kh * 128);
    tensor(p + "attn_v.weight", (i < 3 || i >= 22 || i % 3 == 2) ? 14 : 12,
           hidden, kh * 128);
    tensor(p + "attn_output.weight", 12, qh * 128, hidden);
    tensor(p + "ffn_gate.weight", 12, hidden, ffn);
    tensor(p + "ffn_up.weight", 12, hidden, ffn);
    tensor(p + "ffn_down.weight", (i < 3 || i >= 22 || i % 3 == 2) ? 14 : 12,
           ffn, hidden);
  }
  return c;
}
TEST(PlatformMaterialization, mistral3) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(Catalog());
}
TEST(Mistral3, DerivesIndependentQueryWidthTiedHeadAndResolvedYarn) {
  auto c = Catalog();
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  EXPECT_TRUE(m.output_tied_to_embedding);
  ASSERT_EQ(m.layers.size(), 26u);
  EXPECT_FLOAT_EQ(m.rope.yarn_amplitude, 1);
  EXPECT_FLOAT_EQ(m.attention_temperature_scale, .1f);
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {17, 512}, &f, &error))
      << error;
  EXPECT_NE(f.source.find("@loom_port.model.query_size = 4096"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loom_port.model.hidden_size = 3072"),
            std::string::npos);
  EXPECT_NE(f.source.find("@loom_port.model.kv_size = 1024"),
            std::string::npos);
  EXPECT_EQ(f.parameters.size(),
            237u); // Explicit output alias preserves the source identity.
}
TEST(Mistral3, RejectsMissingDuplicateAndEveryLateMatrixShapeRangeTagFailure) {
  for (const char *suffix :
       {"attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight",
        "attn_v.weight", "attn_output.weight", "ffn_gate.weight",
        "ffn_up.weight", "ffn_down.weight"})
    for (int kind = 0; kind < 7; ++kind) {
      auto c = Catalog();
      auto name = std::string("blk.25.") + suffix;
      auto it = std::find_if(c.tensors.begin(), c.tensors.end(),
                             [&](auto &t) { return t.name == name; });
      ASSERT_NE(it, c.tensors.end());
      if (kind == 0)
        c.tensors.erase(it);
      if (kind == 1)
        c.tensors.push_back(*it);
      if (kind == 2)
        it->normalized_extents[0]--;
      if (kind == 3)
        it->byte_size--;
      if (kind == 4)
        it->absolute_offset = UINT64_MAX - 2;
      if (kind == 5)
        it->storage_type = 999;
      if (kind == 6)
        it->rank = 4;
      model::ModelDescriptor m;
      ConfigurationFacts f;
      std::string error;
      f.source = "preserved";
      bool accepted = model::LoadModelDescriptor(c, &m, &error);
      if (accepted)
        accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
      EXPECT_FALSE(accepted) << name << ":" << kind;
      EXPECT_EQ(f.source, "preserved");
    }
}
TEST(Mistral3, RejectsInvalidRotaryTemperatureAndUnexpectedGraphFeatures) {
  for (const char *key :
       {"rope.scaling.factor", "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow", "attention.temperature_scale"}) {
    auto c = Catalog();
    for (auto &f : c.metadata)
      if (f.key == std::string("mistral3.") + key)
        f.scalar =
            std::string(key) == "attention.temperature_scale" ? -1.0 : 0.0;
    model::ModelDescriptor m;
    ConfigurationFacts f;
    std::string error;
    bool accepted = model::LoadModelDescriptor(c, &m, &error);
    if (accepted)
      accepted = DeriveConfiguration(m, "fixture", {}, &f, &error);
    EXPECT_FALSE(accepted) << key;
  }
  for (const char *key :
       {"expert_count", "nextn_predict_layers", "attention.sliding_window"}) {
    auto c = Catalog();
    c.metadata.push_back({std::string("mistral3.") + key, 4, uint64_t(1)});
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << key;
  }
  for (const char *suffix :
       {"attn_q_norm.weight", "attn_q.bias", "rope_freqs.weight"}) {
    auto c = Catalog();
    auto t = c.tensors.front();
    t.name = std::string("blk.0.") + suffix;
    c.tensors.push_back(t);
    model::ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &m, &error)) << suffix;
  }
}
TEST(Mistral3, NonDefaultGeometryUsesTheSameLogicalAndNumericalPath) {
  for (const auto hidden : {2048u, 2560u}) {
    auto catalog = Catalog(4, hidden, 8192, 16, 8, 32768);
    model::ModelDescriptor model;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
    ASSERT_TRUE(
        DeriveConfiguration(model, "nondefault", {17, 576}, &facts, &error))
        << error;
    EXPECT_EQ(model.layers.size(), 4u);
    EXPECT_NE(facts.source.find("@loom_port.model.hidden_size = " +
                                std::to_string(hidden)),
              std::string::npos);
    auto &late = model.layers.back().tensors.back().tensor;
    ++late.byte_size;
    facts.source = "preserved";
    EXPECT_FALSE(
        DeriveConfiguration(model, "corrupt", {17, 576}, &facts, &error));
    EXPECT_EQ(facts.source, "preserved");
  }
}

TEST(Mistral3, AdmitsResolvedYarnAndTemperatureOperationDomains) {
  struct Profile {
    double base, factor, fast, slow, amplitude, scale;
    uint64_t original;
  };
  for (const auto profile : {Profile{500000, 8, 16, 2, 1.25, .25, 8193},
                             Profile{10000, .5, 8, 2, 1.125, 0, 31},
                             Profile{1e30, 2, 32, 1, 1.125, .5, 1ULL << 30}}) {
    auto catalog = Catalog(4, 2048, 8192, 16, 8, 8192);
    for (auto &field : catalog.metadata) {
      const auto &key = field.key;
      if (key == "mistral3.rope.freq_base")
        field.scalar = profile.base;
      if (key == "mistral3.rope.scaling.factor")
        field.scalar = profile.factor;
      if (key == "mistral3.rope.scaling.original_context_length")
        field.scalar = profile.original;
      if (key == "mistral3.rope.scaling.yarn_beta_fast")
        field.scalar = profile.fast;
      if (key == "mistral3.rope.scaling.yarn_beta_slow")
        field.scalar = profile.slow;
      if (key == "mistral3.rope.scaling.yarn_log_multiplier")
        field.scalar = 0.0;
      if (key == "mistral3.attention.temperature_scale")
        field.scalar = profile.scale;
    }
    catalog.metadata.push_back(
        {"mistral3.rope.scaling.yarn_attn_factor", 6, profile.amplitude});
    model::ModelDescriptor model;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
    EXPECT_DOUBLE_EQ(model.rope.scaling_factor, profile.factor);
    EXPECT_FLOAT_EQ(model.rope.yarn_amplitude, float(profile.amplitude));
    EXPECT_EQ(model.rope.original_context, profile.original);
    EXPECT_GE(model.rope.yarn_low, 0);
    EXPECT_LE(model.rope.yarn_low, model.rope.yarn_high);
    EXPECT_LE(model.rope.yarn_high, 127);
    ASSERT_TRUE(
        DeriveConfiguration(model, "generalized", {17, 576}, &facts, &error))
        << error;
    EXPECT_NE(
        facts.source.find("@loom_port.model.temperature_original_context = " +
                          std::to_string(profile.original) + " : index"),
        std::string::npos);
  }
}
TEST(Mistral3, RejectsInvalidResolvedTemperatureFactsTransactionally) {
  model::ModelDescriptor baseline;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(Catalog(4, 2048, 8192, 16, 8, 8192),
                                         &baseline, &error))
      << error;
  for (int mutation = 0; mutation < 24; ++mutation) {
    SCOPED_TRACE(mutation);
    auto model = baseline;
    auto &rope = model.rope;
    const auto inf = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    switch (mutation) {
    case 0:
      rope.scaling_factor = 0;
      break;
    case 1:
      rope.scaling_factor = std::numeric_limits<float>::denorm_min();
      break;
    case 2:
      rope.scaling_factor = 1e-35;
      break;
    case 3:
      rope.scaling_factor = inf;
      break;
    case 4:
      rope.yarn_amplitude = 0;
      break;
    case 5:
      rope.yarn_amplitude = nan;
      break;
    case 6:
      rope.yarn_low = -1;
      break;
    case 7:
      rope.yarn_high = 128;
      break;
    case 8:
      rope.yarn_low = rope.yarn_high + 1;
      break;
    case 9:
      rope.yarn_low = nan;
      break;
    case 10:
      model.attention_temperature_scale = -1;
      break;
    case 11:
      model.attention_temperature_scale = nan;
      break;
    case 12:
      model.attention_temperature_scale = inf;
      break;
    case 13:
      model.attention_temperature_scale = 1e300;
      break;
    case 14:
      model.attention_temperature_scale = 1e-300;
      break;
    case 15:
      model.attention_temperature_scale = std::numeric_limits<float>::max();
      rope.original_context = 1;
      break;
    case 16:
      rope.original_context = 0;
      break;
    case 17:
      rope.original_context = uint64_t(INT64_MAX) + 1;
      break;
    case 18:
      rope.yarn_beta_fast = 0;
      break;
    case 19:
      rope.yarn_beta_slow = 0;
      break;
    case 20:
      rope.yarn_beta_fast = nan;
      break;
    case 21:
      rope.yarn_beta_slow = rope.yarn_beta_fast + 1;
      break;
    case 22:
      rope.base = 1;
      break;
    case 23:
      rope.base = std::nextafter(1.0, 2.0);
      break;
    }
    ConfigurationFacts facts;
    facts.source = "preserved";
    EXPECT_FALSE(
        DeriveConfiguration(model, "invalid", {17, 262144}, &facts, &error));
    EXPECT_EQ(facts.source, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
TEST(Mistral3, ExactAssetWhenSupplied) {
  auto path = std::getenv("LOOM_PORT_MISTRAL3_GGUF");
  if (!path)
    GTEST_SKIP() << "exact Ministral3 asset not supplied";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog c;
  model::ModelDescriptor m;
  ConfigurationFacts f;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  EXPECT_EQ(c.tensors.size(), 236u);
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, path, {17, 512}, &f, &error)) << error;
  EXPECT_EQ(m.embedding_width, 3072u);
  EXPECT_EQ(m.layers.front().query_heads, 32u);
}
} // namespace
} // namespace hrx::loom_port
