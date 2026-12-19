// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/qwen3moe_fixture.h"
#include "tools/model/gguf_catalog.h"
#include "gtest/gtest.h"
#ifdef LOOM_PORT_QWEN3MOE_REAL_ASSETS
#include "lib/loom_port/gguf_model_builder.h"
#include <filesystem>
#include <iomanip>
#include <sstream>
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>

namespace hrx::loom_port {
namespace {
template <class Model> auto &Binding(Model &m, const std::string &role) {
  auto &bindings = m.layers.front().tensors;
  auto found = std::find_if(bindings.begin(), bindings.end(),
                            [&](const auto &b) { return b.role == role; });
  if (found == bindings.end())
    std::abort();
  return *found;
}
void ExpectPreserved(const model::GgufCatalog &catalog,
                     const ConfigurationFacts &facts) {
  ASSERT_EQ(facts.parameters.size(), catalog.tensors.size());
  std::set<std::string> names;
  for (const auto &p : facts.parameters) {
    EXPECT_TRUE(names.insert(p.tensor.name).second) << p.tensor.name;
    const auto *t = model::FindTensor(catalog, p.tensor.name);
    ASSERT_NE(t, nullptr) << p.tensor.name;
    EXPECT_EQ(p.tensor.source_member, t->source_member);
    EXPECT_EQ(p.tensor.rank, t->rank);
    EXPECT_EQ(p.tensor.normalized_extents, t->normalized_extents);
    EXPECT_EQ(p.tensor.absolute_offset, t->absolute_offset);
    EXPECT_EQ(p.tensor.byte_size, t->byte_size);
    EXPECT_EQ(p.tensor.storage_type, t->storage_type);
  }
}
void ExpectConfiguration(const model::ModelDescriptor &m,
                         const ConfigurationFacts &facts, uint32_t head_tag) {
  EXPECT_NE(facts.source.find("@loom_port.model.output_tag = " +
                              std::to_string(head_tag) + " : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.vocabulary_size = 151936"),
            std::string::npos);
  EXPECT_NE(
      facts.source.find("@loom_port.config.layer_experts(%layer: index) -> "
                        "(index, index, index, index, index, index)"),
      std::string::npos);
  EXPECT_EQ(facts.source.find("layer_ffn"), std::string::npos);
  EXPECT_EQ(facts.source.find("command."), std::string::npos);
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.routed_experts->expert_count, 128u);
  EXPECT_EQ(m.routed_experts->experts_per_token, 8u);
  EXPECT_EQ(m.routed_experts->feed_forward_width, 768u);
}
#ifndef LOOM_PORT_QWEN3MOE_REAL_ASSETS
TEST(Qwen3MoeConfiguration, RoutedVocabularyFollowsSelectedOrdinaryGather) {
  for (const uint64_t vocabulary : {262144u, 262145u, 262207u, 262208u}) {
    SCOPED_TRACE(vocabulary);
    auto catalog = testing::qwen3moe::Catalog(2, true);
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
TEST(ClassicMoeConfiguration, PreservesCheckpointExpertGeometry) {
  for (bool shared_gate : {false, true}) {
    const std::string family = shared_gate ? "qwen2moe" : "deepseek";
    const uint64_t dense_width = shared_gate ? 5632 : 10944;
    const uint64_t count = shared_gate ? 60 : 64;
    const uint64_t fanout = shared_gate ? 4 : 6;
    const uint64_t shared_width = shared_gate ? 5632 : 2816;
    SCOPED_TRACE(family);
    auto catalog =
        testing::qwen3moe::Catalog(2, false, dense_width, count, fanout, 1280);
    catalog.architecture = family;
    for (auto &entry : catalog.metadata) {
      if (entry.key.rfind("qwen3moe.", 0) == 0)
        entry.key.replace(0, 8, family);
      if (entry.key == family + ".expert_feed_forward_length")
        entry.scalar = uint64_t{1408};
      if (entry.key == family + ".attention.head_count")
        entry.scalar = uint64_t{16};
      if (entry.key == family + ".attention.head_count_kv")
        entry.scalar = uint64_t{16};
    }
    if (shared_gate) {
      catalog.metadata.erase(
          std::remove_if(catalog.metadata.begin(), catalog.metadata.end(),
                         [&](const auto &entry) {
                           return entry.key ==
                                  family + ".expert_feed_forward_length";
                         }),
          catalog.metadata.end());
    } else {
      catalog.metadata.push_back(
          {"deepseek.leading_dense_block_count", 4, uint64_t{1}});
      catalog.metadata.push_back(
          {"deepseek.expert_shared_count", 4, uint64_t{2}});
    }
    const auto suffix = [](const std::string &name, std::string_view expected) {
      return name.size() >= expected.size() &&
             name.compare(name.size() - expected.size(), expected.size(),
                          expected) == 0;
    };
    catalog.tensors.erase(
        std::remove_if(catalog.tensors.begin(), catalog.tensors.end(),
                       [&](const auto &tensor) {
                         return suffix(tensor.name, "attn_q_norm.weight") ||
                                suffix(tensor.name, "attn_k_norm.weight") ||
                                (!shared_gate &&
                                 tensor.name.rfind("blk.0.ffn_", 0) == 0 &&
                                 !suffix(tensor.name, "ffn_norm.weight"));
                       }),
        catalog.tensors.end());
    const auto add = [&](std::string name, uint32_t tag, uint32_t rank,
                         uint64_t first, uint64_t second = 1) {
      model::TensorRecord tensor;
      tensor.name = std::move(name);
      tensor.rank = rank;
      tensor.normalized_extents = {int64_t(first), int64_t(second), 1, 1};
      tensor.storage_type = tag;
      catalog.tensors.push_back(std::move(tensor));
    };
    for (unsigned i = 0; i < 2; ++i) {
      const auto prefix = "blk." + std::to_string(i) + ".";
      if (shared_gate)
        for (const char *bias : {"attn_q.bias", "attn_k.bias", "attn_v.bias"})
          add(prefix + bias, 0, 1, 2048);
      if (!i && !shared_gate) {
        add(prefix + "ffn_gate.weight", 12, 2, 2048, dense_width);
        add(prefix + "ffn_up.weight", 12, 2, 2048, dense_width);
        add(prefix + "ffn_down.weight", 8, 2, dense_width, 2048);
        continue;
      }
      add(prefix + "ffn_gate_shexp.weight", 12, 2, 2048, shared_width);
      add(prefix + "ffn_up_shexp.weight", 12, 2, 2048, shared_width);
      add(prefix + "ffn_down_shexp.weight", i ? 14 : 12, 2, shared_width, 2048);
      if (shared_gate)
        add(prefix + "ffn_gate_inp_shexp.weight", 0, 1, 2048);
    }
    uint64_t next = 4096;
    for (auto &tensor : catalog.tensors) {
      if (suffix(tensor.name, "attn_q.weight") ||
          suffix(tensor.name, "attn_k.weight") ||
          suffix(tensor.name, "attn_v.weight") ||
          suffix(tensor.name, "attn_output.weight"))
        tensor.normalized_extents = {2048, 2048, 1, 1};
      if (suffix(tensor.name, "ffn_gate_exps.weight") ||
          suffix(tensor.name, "ffn_up_exps.weight"))
        tensor.normalized_extents[1] = 1408;
      if (suffix(tensor.name, "ffn_down_exps.weight")) {
        tensor.normalized_extents[0] = 1408;
        tensor.storage_type = tensor.name.rfind("blk.0.", 0) == 0 ? 6 : 8;
      }
      ASSERT_TRUE(model::EncodedTensorByteSize(
          tensor.storage_type, tensor.normalized_extents[0],
          tensor.normalized_extents[1] * tensor.normalized_extents[2],
          &tensor.byte_size))
          << tensor.name;
      tensor.absolute_offset = next;
      next += (tensor.byte_size + 31) / 32 * 32;
    }
    model::ModelDescriptor descriptor;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ASSERT_TRUE(descriptor.routed_experts);
    EXPECT_EQ(descriptor.routed_experts->feed_forward_width, 1408u);
    EXPECT_EQ(descriptor.routed_experts->expert_count, count);
    EXPECT_EQ(descriptor.routed_experts->shared_feed_forward_width,
              shared_width);
    ASSERT_TRUE(DeriveConfiguration(descriptor, "classic-moe", {17, 512},
                                    &facts, &error))
        << error;
    ExpectPreserved(catalog, facts);
    EXPECT_NE(facts.source.find("@loom_port.model.shared_expert_gate = " +
                                std::to_string(shared_gate)),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loom_port.model.rope_adjacent = " +
                                std::to_string(!shared_gate)),
              std::string::npos);
    testing::CheckPlatformMaterialization(descriptor);
    if (!shared_gate) {
      auto normalized_catalog = catalog;
      normalized_catalog.architecture = "bailingmoe";
      for (auto &entry : normalized_catalog.metadata)
        if (entry.key.rfind("deepseek.", 0) == 0)
          entry.key.replace(0, 8, "bailingmoe");
      EXPECT_FALSE(
          model::LoadModelDescriptor(normalized_catalog, &descriptor, &error));
      EXPECT_NE(error.find("normalization"), std::string::npos) << error;
      normalized_catalog.metadata.push_back(
          {"bailingmoe.expert_weights_norm", 7, false});
      EXPECT_FALSE(
          model::LoadModelDescriptor(normalized_catalog, &descriptor, &error));
      EXPECT_NE(error.find("normalization"), std::string::npos) << error;
      normalized_catalog.metadata.back().scalar = true;
      ASSERT_TRUE(
          model::LoadModelDescriptor(normalized_catalog, &descriptor, &error))
          << error;
      catalog.tensors.erase(std::remove_if(catalog.tensors.begin(),
                                           catalog.tensors.end(),
                                           [](const auto &t) {
                                             return t.name == "output.weight";
                                           }),
                            catalog.tensors.end());
      ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
          << error;
      EXPECT_TRUE(descriptor.output_tied_to_embedding);
      catalog.metadata.push_back({"deepseek.attention.scale", 6, 0.25});
      EXPECT_FALSE(model::LoadModelDescriptor(catalog, &descriptor, &error));
      EXPECT_NE(error.find("attention.scale"), std::string::npos) << error;
    }
  }
}
TEST(PlatformMaterialization, qwen3moeAlternateExpertCountAndFanout) {
  testing::CheckPlatformMaterialization(
      testing::qwen3moe::Catalog(2, false, 5472, 64, 4, 512));
}
TEST(PlatformMaterialization, qwen3moe) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(
      testing::qwen3moe::Catalog());
}
TEST(PlatformMaterialization, qwen3vlmoeText) {
  auto catalog = testing::qwen3moe::Catalog(4, false, 6144);
  catalog.architecture = "qwen3vlmoe";
  for (auto &entry : catalog.metadata)
    if (entry.key.rfind("qwen3moe.", 0) == 0)
      entry.key.replace(0, 8, catalog.architecture);
  catalog.metadata.push_back({"qwen3vlmoe.n_deepstack_layers", 4, uint64_t{3}});
  model::MetadataRecord sections;
  sections.key = "qwen3vlmoe.rope.dimension_sections";
  sections.source_type = 9;
  sections.element_type = 5;
  sections.element_count = 4;
  for (int64_t n : {24, 20, 20, 0})
    sections.elements.push_back(n);
  catalog.metadata.push_back(sections);
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_TRUE(descriptor.vision_language);
  EXPECT_TRUE(descriptor.vision_language->interleaved_rope);
  EXPECT_EQ(descriptor.vision_language->deepstack_layers, 3u);
  ASSERT_TRUE(descriptor.routed_experts);
  EXPECT_EQ(descriptor.routed_experts->experts_per_token, 8u);
  testing::CheckPlatformMaterialization(catalog);
}
TEST(PlatformMaterialization, qwen3moeGroupedPrefillPreservesSmallDecode) {
  {
    std::string ir;
    testing::CheckPlatformMaterialization(testing::qwen3moe::Catalog(2), &ir,
                                          256);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_counts_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
    EXPECT_NE(ir.find("kernel.launch @llm.experts.pack_split_q8_small["),
              std::string::npos);
  }
}

TEST(Qwen3MoeReader, PreservesOrdinaryAttentionAndTrueExpertRanks) {
  for (bool q8 : {false, true}) {
    auto catalog = testing::qwen3moe::Catalog(48, q8);
    // Explicit zero is present in an actual Coder publication.
    catalog.metadata.push_back(
        {"qwen3moe.expert_shared_count", 4, uint64_t{0}});
    model::ModelDescriptor m;
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    ASSERT_EQ(m.family, "qwen3moe");
    ASSERT_EQ(m.layers.size(), 48u);
    ASSERT_EQ(catalog.tensors.size(), 579u);
    for (uint32_t i = 0; i < m.layers.size(); ++i) {
      EXPECT_EQ(m.layers[i].kind, model::LayerKind::kAttention);
      EXPECT_EQ(m.layers[i].index, i);
      EXPECT_EQ(m.layers[i].attention_ordinal, i);
      EXPECT_EQ(m.layers[i].feed_forward_width, 5472u);
    }
    ASSERT_TRUE(
        DeriveConfiguration(m, "fixture.gguf", {17, 576}, &facts, &error))
        << error;
    ExpectPreserved(catalog, facts);
    ExpectConfiguration(m, facts, q8 ? 8 : 14);
    EXPECT_EQ(Binding(m, "expert_router").tensor.byte_size, 1048576u);
    EXPECT_EQ(Binding(m, "expert_gate").tensor.rank, 3u);
    EXPECT_EQ(Binding(m, "expert_gate").tensor.byte_size, 113246208u);
    EXPECT_EQ(Binding(m, "expert_down").tensor.byte_size, 113246208u);
    if (!q8) {
      const auto &last = m.layers.back().tensors;
      const auto down =
          std::find_if(last.begin(), last.end(),
                       [](const auto &b) { return b.role == "expert_down"; });
      ASSERT_NE(down, last.end());
      EXPECT_EQ(down->tensor.byte_size, 165150720u);
    }
  }
}
TEST(Qwen3MoeReader, RejectsMissingWrongRankShapeAndUnboundFeatures) {
  for (int trial = 0; trial < 15; ++trial) {
    SCOPED_TRACE(trial);
    auto c = testing::qwen3moe::Catalog();
    auto &gate = *std::find_if(c.tensors.begin(), c.tensors.end(), [](auto &t) {
      return t.name == "blk.0.ffn_gate_exps.weight";
    });
    switch (trial) {
    case 0:
      gate.name = "missing.weight";
      break;
    case 1:
      gate.rank = 2;
      break;
    case 2:
      gate.normalized_extents[2] = 127;
      break;
    case 3:
      gate.normalized_extents[3] = 2;
      break;
    case 4:
      c.tensors.push_back(gate);
      break;
    case 5:
      c.metadata.erase(
          std::remove_if(c.metadata.begin(), c.metadata.end(),
                         [](const auto &r) {
                           return r.key ==
                                  "qwen3moe.expert_feed_forward_length";
                         }),
          c.metadata.end());
      break;
    case 6:
    case 7:
    case 8:
    case 9: {
      const char *key[] = {"expert_shared_count", "expert_group_count",
                           "expert_group_used_count", "nextn_predict_layers"};
      c.metadata.push_back(
          {std::string("qwen3moe.") + key[trial - 6], 4, uint64_t{1}});
      break;
    }
    default: {
      const char *name[] = {"blk.0.ffn_gate_up_exps.weight",
                            "blk.0.ffn_gate_shexp.weight",
                            "blk.0.ffn_exp_probs_b.bias", "mtp.0.weight",
                            "blk.0.ffn_down_exps.bias"};
      auto extra = gate;
      extra.name = name[trial - 10];
      c.tensors.push_back(extra);
      break;
    }
    }
    model::ModelDescriptor out;
    out.name = "unchanged";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &out, &error));
    EXPECT_EQ(out.name, "unchanged");
    EXPECT_FALSE(error.empty());
  }
}
TEST(Qwen3MoeReader, RejectsUnsupportedRoutingMetadata) {
  const std::vector<model::MetadataRecord> unsupported{
      {"qwen3moe.expert_gating_func", 4, uint64_t{2}},
      {"qwen3moe.expert_weights_scale", 6, 2.0},
      {"qwen3moe.expert_weights_norm", 7, false},
      {"qwen3moe.expert_shared_feed_forward_length", 4, uint64_t{768}},
      {"qwen3moe.leading_dense_block_count", 4, uint64_t{1}}};
  for (const auto &field : unsupported) {
    SCOPED_TRACE(field.key);
    auto c = testing::qwen3moe::Catalog();
    c.metadata.push_back(field);
    model::ModelDescriptor out;
    out.name = "unchanged";
    std::string error;
    EXPECT_FALSE(model::LoadModelDescriptor(c, &out, &error));
    EXPECT_EQ(out.name, "unchanged");
    EXPECT_FALSE(error.empty());
  }
}
TEST(Qwen3MoeConfiguration, IndependentExpertTagsAndLookupColumnOrder) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::qwen3moe::Catalog(), &m, &error))
      << error;
  // Deliberately use independently selected codecs, including down-only Q5_0.
  for (auto [role, tag] : std::vector<std::pair<const char *, uint32_t>>{
           {"expert_gate", 13}, {"expert_up", 8}, {"expert_down", 6}}) {
    auto &t = Binding(m, role).tensor;
    t.storage_type = tag;
    ASSERT_TRUE(model::EncodedTensorByteSize(
        tag, t.normalized_extents[0],
        t.normalized_extents[1] * t.normalized_extents[2], &t.byte_size));
  }
  ConfigurationFacts facts;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {}, &facts, &error)) << error;
  const std::array<uint64_t, 6> values{
      13,
      8,
      6,
      Binding(m, "expert_gate").tensor.byte_size,
      Binding(m, "expert_up").tensor.byte_size,
      Binding(m, "expert_down").tensor.byte_size};
  for (size_t column = 0; column < values.size(); ++column)
    EXPECT_NE(facts.source.find("%c0_" + std::to_string(column) +
                                " = index.constant " +
                                std::to_string(values[column]) + " : index"),
              std::string::npos)
        << column;
}
TEST(Qwen3MoeConfiguration,
     RejectsMalformedBindingsWithoutPublishingPartialFacts) {
  model::ModelDescriptor good;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(testing::qwen3moe::Catalog(), &good, &error))
      << error;
  for (int trial = 0; trial < 22; ++trial) {
    SCOPED_TRACE(trial);
    auto m = good;
    auto &b = Binding(m, "expert_gate");
    auto &t = b.tensor;
    switch (trial) {
    case 0:
      b.role = "missing";
      break;
    case 1:
      m.layers.front().tensors.push_back(b);
      break;
    case 2:
      t.name = "blk.0.ffn_up_exps.weight";
      break;
    case 3:
      t.rank = 2;
      break;
    case 4:
      t.rank = 4;
      break;
    case 5:
      t.normalized_extents[0] = 0;
      break;
    case 6:
      t.normalized_extents[0] = 2047;
      break;
    case 7:
      t.normalized_extents[1] = 767;
      break;
    case 8:
      t.normalized_extents[2] = 127;
      break;
    case 9:
      t.normalized_extents[3] = 2;
      break;
    case 10:
      --t.byte_size;
      break;
    case 11:
      t.absolute_offset = std::numeric_limits<int64_t>::max();
      break;
    case 12:
      t.normalized_extents[1] = std::numeric_limits<int64_t>::max();
      break;
    case 13:
      t.storage_type = 0;
      break;
    case 14:
      Binding(m, "expert_router").tensor.storage_type = 8;
      break;
    case 15:
      m.routed_experts.reset();
      break;
    case 16:
      m.routed_experts->expert_count = 64;
      break;
    case 17:
      m.routed_experts->experts_per_token = 5;
      break;
    case 18:
      m.routed_experts->feed_forward_width = 1024;
      break;
    case 19:
      m.layers[1].index = 0;
      break;
    case 20:
      m.layers[1].index = 2;
      break;
    case 21:
      Binding(m, "expert_up").tensor.storage_type = 6;
      break;
    }
    ConfigurationFacts out;
    out.source = "unchanged";
    out.specialized_decode = true;
    out.parameters.push_back({"sentinel", {}, "sentinel", {}});
    EXPECT_FALSE(DeriveConfiguration(m, "bad", {}, &out, &error));
    EXPECT_EQ(out.source, "unchanged");
    EXPECT_TRUE(out.specialized_decode);
    ASSERT_EQ(out.parameters.size(), 1u);
    EXPECT_EQ(out.parameters[0].role, "sentinel");
    EXPECT_FALSE(error.empty());
  }
}
#endif
#ifdef LOOM_PORT_QWEN3MOE_REAL_ASSETS
void CheckActualFacts(const model::GgufCatalog &c,
                      const model::ModelDescriptor &m,
                      const ConfigurationFacts &facts, bool q8,
                      uint64_t dense_width, uint64_t context,
                      double rope_base) {
  ASSERT_EQ(c.architecture, "qwen3moe");
  ASSERT_EQ(c.tensors.size(), 579u);
  ASSERT_EQ(m.layers.size(), 48u);
  EXPECT_EQ(m.embedding_width, 2048u);
  EXPECT_EQ(m.vocabulary_size, 151936u);
  EXPECT_EQ(m.training_context, context);
  EXPECT_EQ(m.key_head_width, 128u);
  EXPECT_EQ(m.value_head_width, 128u);
  EXPECT_EQ(m.rope.base, rope_base);
  EXPECT_NEAR(m.rms_epsilon, 1e-6, 1e-12);
  EXPECT_FALSE(m.output_tied_to_embedding);
  ExpectConfiguration(m, facts, q8 ? 8 : 14);
  ExpectPreserved(c, facts);
  EXPECT_EQ(Binding(m, "expert_router").tensor.byte_size, 1048576u);
  unsigned q6_values = 0, q6_down = 0;
  for (const auto &layer : m.layers) {
    SCOPED_TRACE(layer.index);
    EXPECT_EQ(layer.kind, model::LayerKind::kAttention);
    EXPECT_EQ(layer.query_heads, 32u);
    EXPECT_EQ(layer.kv_heads, 4u);
    EXPECT_EQ(layer.feed_forward_width, dense_width);
    ASSERT_EQ(layer.tensors.size(), 12u);
    for (const auto &binding : layer.tensors) {
      const auto &t = binding.tensor;
      const auto &role = binding.role;
      if (role == "expert_gate" || role == "expert_up") {
        EXPECT_EQ(t.rank, 3u);
        EXPECT_EQ(t.normalized_extents,
                  (std::array<int64_t, 4>{2048, 768, 128, 1}));
        EXPECT_EQ(t.storage_type, 12u);
        EXPECT_EQ(t.byte_size, 113246208u);
      } else if (role == "expert_down") {
        EXPECT_EQ(t.rank, 3u);
        EXPECT_EQ(t.normalized_extents,
                  (std::array<int64_t, 4>{768, 2048, 128, 1}));
        EXPECT_TRUE(t.storage_type == 12 || (!q8 && t.storage_type == 14));
        q6_down += t.storage_type == 14;
        EXPECT_EQ(t.byte_size, t.storage_type == 14 ? 165150720u : 113246208u);
      } else if (role == "value") {
        EXPECT_TRUE(q8 ? t.storage_type == 8
                       : t.storage_type == 12 || t.storage_type == 14);
        q6_values += t.storage_type == 14;
      } else if (role == "query" || role == "key" ||
                 role == "attention_output") {
        EXPECT_EQ(t.storage_type, q8 ? 8u : 12u);
      } else {
        EXPECT_EQ(t.storage_type, 0u);
      }
    }
  }
  EXPECT_EQ(q6_values, q8 ? 0u : 24u);
  EXPECT_EQ(q6_down, q8 ? 0u : 24u);
  for (const auto &g : m.globals) {
    if (g.role == "token_embedding")
      EXPECT_EQ(g.tensor.storage_type, q8 ? 8u : 12u);
    if (g.role == "output")
      EXPECT_EQ(g.tensor.storage_type, q8 ? 8u : 14u);
  }
}
void CheckActualHeader(const char *env, bool q8, uint64_t dense_width) {
  SCOPED_TRACE(env);
  const char *path = std::getenv(env);
  ASSERT_NE(path, nullptr) << "explicit immutable GGUF fixture required: "
                           << env;
  ASSERT_NE(*path, '\0') << env;
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file) << path;
  ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
  model::GgufCatalog c;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &c, &error)) << error;
  model::ModelDescriptor m;
  ConfigurationFacts facts;
  ASSERT_TRUE(model::LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(DeriveConfiguration(m, path, {128, 512}, &facts, &error))
      << error;
  CheckActualFacts(c, m, facts, q8, dense_width, 262144, 1e7);
}
TEST(Qwen3MoeConfigurationRealAssets, LegacySplitSetOwnsAll579Bindings) {
  const char *directory = std::getenv("HRX_QWEN3MOE_LEGACY_DIR");
  ASSERT_TRUE(directory && *directory)
      << "explicit immutable legacy split directory required";
  std::vector<std::string> paths;
  std::vector<std::unique_ptr<FILE, decltype(&std::fclose)>> files;
  std::vector<FILE *> borrowed;
  for (unsigned i = 1; i <= 20; ++i) {
    std::ostringstream name;
    name << "qwen3-30b-a3b-q4_k_m-" << std::setfill('0') << std::setw(5) << i
         << "-of-00020.gguf";
    paths.push_back((std::filesystem::path(directory) / name.str()).string());
    files.emplace_back(std::fopen(paths.back().c_str(), "rb"), &std::fclose);
    ASSERT_TRUE(files.back()) << paths.back();
    ASSERT_EQ(std::setvbuf(files.back().get(), nullptr, _IONBF, 0), 0);
    borrowed.push_back(files.back().get());
  }
  model::GgufCatalogSet set;
  std::string error;
  ASSERT_TRUE(model::ReadGgufCatalogSet(borrowed, &set, &error)) << error;
  std::unique_ptr<GgufModelBuilder> builder;
  ASSERT_TRUE(GgufModelBuilder::OpenSplit(paths, &builder, &error)) << error;
  const auto &m = builder->descriptor();
  ConfigurationSettings settings{17, 512, paths};
  ConfigurationFacts facts;
  ASSERT_TRUE(DeriveConfiguration(m, paths[0], settings, &facts, &error))
      << error;
  CheckActualFacts(set.merged, m, facts, false, 6144, 40960, 1e6);
  std::array<unsigned, 20> members{};
  std::array<std::string, 20> digests{};
  for (const auto &p : facts.parameters) {
    const auto &t = p.tensor;
    ASSERT_LT(t.source_member, paths.size());
    EXPECT_EQ(p.source_asset,
              std::filesystem::canonical(paths[t.source_member]).string());
    EXPECT_EQ(p.source_asset, t.source_asset);
    EXPECT_EQ(t.source_header_sha256.size(), 64u);
    auto &digest = digests[t.source_member];
    if (digest.empty())
      digest = t.source_header_sha256;
    EXPECT_EQ(digest, t.source_header_sha256);
    const auto &member = set.members[t.source_member];
    EXPECT_LE(t.absolute_offset + t.byte_size, member.file_size);
    ++members[t.source_member];
  }
  for (size_t i = 0; i < members.size(); ++i)
    EXPECT_EQ(members[i], set.members[i].tensors.size());
  GgufBuildOptions options;
  options.prefill_capacity = 17;
  std::unique_ptr<GgufConfiguration> configured;
  ASSERT_TRUE(builder->ConfigureNumerical(options, &configured, &error))
      << error;
  EXPECT_FALSE(configured->has_package_configuration());
  EXPECT_NE(configured->configuration_source().find("@source_append"),
            std::string::npos);
}
TEST(Qwen3MoeConfigurationRealAssets, Instruct2507HeaderAndAll579Bindings) {
  CheckActualHeader("HRX_QWEN3MOE_GGUF", false, 6144);
}
TEST(Qwen3MoeConfigurationRealAssets, GgmlCoderHeaderAndAll579Bindings) {
  CheckActualHeader("HRX_QWEN3CODER_GGML_GGUF", true, 6144);
}
TEST(Qwen3MoeConfigurationRealAssets, UnslothCoderRetains5472DenseMetadata) {
  CheckActualHeader("HRX_QWEN3CODER_UNSLOTH_GGUF", false, 5472);
}
#endif
} // namespace
} // namespace hrx::loom_port
