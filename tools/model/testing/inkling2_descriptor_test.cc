// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/testing/inkling2_fixture.h"
#include "tools/model/tensor_names.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <unordered_set>

namespace hrx::model::testing {
namespace {
MetadataRecord &Fact(GgufCatalog &c, const char *name) {
  return *std::find_if(c.metadata.begin(), c.metadata.end(),
                       [&](const auto &v) {
                         return v.key == std::string("inkling2_loop.") + name;
                       });
}
TensorRecord &Tensor(GgufCatalog &c, const char *name) {
  return *std::find_if(c.tensors.begin(), c.tensors.end(),
                       [&](const auto &v) { return v.name == name; });
}
TEST(Inkling2Descriptor, OwnsAll744PhysicalBindingsWithLogicalVocabulary) {
  auto c = Inkling2Catalog();
  ASSERT_EQ(c.tensors.size(), 744u);
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(m.inkling2);
  EXPECT_EQ(m.layers.size(), 24u);
  EXPECT_EQ(m.stored_layer_count, 24u);
  EXPECT_EQ(m.vocabulary_size, 200058u);
  EXPECT_EQ(m.inkling2->padded_vocabulary_size, 201024u);
  EXPECT_EQ(m.inkling2->loop_start, 6u);
  EXPECT_EQ(m.inkling2->loop_end, 18u);
  EXPECT_EQ(m.inkling2->loop_passes, 3u);
  EXPECT_EQ(m.inkling2->final_logit_softcap, 30);
  EXPECT_EQ(m.rope.width, 0u);
  std::unordered_set<std::string> names;
  unsigned scales = 0, nvfp4 = 0, bf16 = 0;
  auto check = [&](const auto &bindings, std::optional<uint32_t> layer) {
    for (const auto &b : bindings) {
      std::string expected;
      ASSERT_TRUE(ExpectedTensorName(m, b.role, layer, &expected));
      EXPECT_EQ(expected, b.tensor.name);
      EXPECT_TRUE(names.insert(expected).second);
      scales += expected.find(".scale") != std::string::npos;
      nvfp4 += b.tensor.storage_type == 40;
      bf16 += b.tensor.storage_type == 30;
    }
  };
  check(m.globals, {});
  for (uint32_t i = 0; i < 24; ++i) {
    EXPECT_EQ(m.layers[i].index, i);
    EXPECT_EQ(m.layers[i].attention_ordinal, i);
    EXPECT_FALSE(m.layers[i].rope_enabled);
    EXPECT_EQ(m.layers[i].attention_window, i % 6 == 5 ? 0u : 1024u);
    check(m.layers[i].tensors, i);
  }
  EXPECT_EQ(names.size(), 744u);
  EXPECT_EQ(scales, 40u);
  EXPECT_EQ(nvfp4, 40u);
  EXPECT_EQ(bf16, 32u);
  c.tensors.clear();
  EXPECT_EQ(m.layers[0].tensors[0].tensor.name, "blk.0.attn_q.weight");
}
TEST(Inkling2Descriptor, LegacyVisitDirectoryOwnsPhysicalLoopBindings) {
  auto c = LegacyInkling2Catalog();
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(m.inkling2);
  EXPECT_TRUE(m.inkling2->legacy_loop_layout);
  EXPECT_EQ(m.family, "inkling2_loop");
  EXPECT_EQ(m.stored_layer_count, 24u);
  EXPECT_EQ(m.layers.size(), 24u);
  EXPECT_EQ(m.globals.size(), 7u);
  std::string name;
  ASSERT_TRUE(ExpectedTensorName(m, "loop_q_gain", 6, &name));
  EXPECT_EQ(name, "blk.6.loop_attn_gain.weight");
  EXPECT_EQ(m.layers[17].attention_window, 0u);
  EXPECT_EQ(m.layers[18].attention_window, 1024u);
  for (auto &field : c.metadata)
    if (field.key == "inkling2.attention.sliding_window_pattern")
      field.elements[18] = false;
  EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
  EXPECT_NE(error.find("varying legacy Inkling loop geometry"),
            std::string::npos);
}

TEST(Inkling2Descriptor, PreservesQuantizedGlobalStorage) {
  auto catalog = Inkling2Catalog(200058, 201024, 0, true);
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
  for (const auto &pair :
       {std::pair<const char *, uint32_t>{"token_embd.weight", 12},
        {"output.weight", 14}}) {
    const auto bound = std::find_if(
        model.globals.begin(), model.globals.end(),
        [&](const auto &binding) { return binding.tensor.name == pair.first; });
    ASSERT_NE(bound, model.globals.end());
    EXPECT_EQ(bound->tensor.storage_type, pair.second);
    EXPECT_EQ(bound->tensor.normalized_extents[1], 201024);
  }
}

TEST(Inkling2Descriptor, OwnsIndependentMixedExpertBanks) {
  const auto catalog = Inkling2Catalog(200058, 201024, 0, true, true);
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
  ASSERT_EQ(model.layers.size(), 24u);
  for (const auto &layer : model.layers) {
    const auto prefix = "blk." + std::to_string(layer.index) + ".";
    struct Bank {
      std::string_view role, suffix;
      unsigned tag;
    };
    for (const auto &bank :
         {Bank{"expert_gate_up", "ffn_gate_up_exps.weight", 12},
          Bank{"expert_down", "ffn_down_exps.weight",
               layer.index % 2 ? 6u : 8u}}) {
      const auto binding = std::find_if(
          layer.tensors.begin(), layer.tensors.end(),
          [&](const auto &value) { return value.role == bank.role; });
      ASSERT_NE(binding, layer.tensors.end());
      const auto *tensor =
          FindTensor(catalog, prefix + std::string(bank.suffix));
      ASSERT_NE(tensor, nullptr);
      EXPECT_EQ(binding->tensor.storage_type, bank.tag);
      EXPECT_EQ(binding->tensor.byte_size, tensor->byte_size);
      EXPECT_EQ(binding->tensor.normalized_extents[2], 128u);
    }
  }
}

TEST(Inkling2Descriptor,
     RejectsMalformedLoopAndNoPeFactsWithoutChangingOutput) {
  for (const auto &v : std::vector<std::pair<const char *, uint64_t>>{
           {"rope.dimension_count", 128},
           {"loop.count", 1},
           {"loop.count", 512},
           {"loop.start", 7},
           {"loop.end", 30},
           {"shortconv.l_cache", 1},
           {"vocab_size_unpadded", 201025},
           {"attention.key_length_swa", 64}}) {
    SCOPED_TRACE(v.first);
    auto c = Inkling2Catalog();
    Fact(c, v.first).scalar = v.second;
    ModelDescriptor m;
    m.name = "unchanged";
    std::string error;
    EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
    EXPECT_EQ(m.name, "unchanged");
    EXPECT_FALSE(error.empty());
  }
  auto c = Inkling2Catalog();
  Fact(c, "loop.varying").scalar = uint64_t{1};
  ModelDescriptor m;
  std::string error;
  EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
  c = Inkling2Catalog();
  Fact(c, "attention.sliding_window_pattern").elements.pop_back();
  EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
}
TEST(Inkling2Descriptor, ReadsBoundedVariableDepth) {
  auto catalog = Inkling2Catalog();
  Fact(catalog, "loop.varying").scalar = true;
  ModelDescriptor descriptor;
  std::string error;
  for (uint64_t passes : {1u, 3u, 6u}) {
    Fact(catalog, "loop.count").scalar = passes;
    ASSERT_TRUE(LoadModelDescriptor(catalog, &descriptor, &error)) << error;
    ASSERT_TRUE(descriptor.inkling2);
    EXPECT_TRUE(descriptor.inkling2->loop_varying);
    EXPECT_EQ(descriptor.inkling2->loop_passes, passes);
    EXPECT_EQ(descriptor.stored_layer_count, 24u);
  }
  for (uint64_t passes : {0u, 7u}) {
    Fact(catalog, "loop.count").scalar = passes;
    EXPECT_FALSE(LoadModelDescriptor(catalog, &descriptor, &error));
  }
}

TEST(Inkling2Descriptor, RejectsScaleRankTypeMissingAndUnboundTensors) {
  for (int mutation = 0; mutation != 6; ++mutation) {
    auto c = Inkling2Catalog();
    const char *name = "blk.6.ffn_gate_up_exps.scale";
    if (mutation == 0)
      Tensor(c, name).rank = 2;
    if (mutation == 1)
      Tensor(c, name).storage_type = 1;
    if (mutation == 2)
      Tensor(c, name).normalized_extents[0] = 127;
    if (mutation == 3)
      Tensor(c, name).name = "blk.6.extra.scale";
    if (mutation == 4)
      Tensor(c, "blk.6.loop_msg_query.weight").name = "blk.6.unused.weight";
    if (mutation == 5) {
      auto t = Tensor(c, name);
      t.name = "blk.20.ffn_gate_up_exps.scale";
      c.tensors.push_back(t);
    }
    SCOPED_TRACE(mutation);
    ModelDescriptor m;
    std::string error;
    EXPECT_FALSE(LoadModelDescriptor(c, &m, &error));
    EXPECT_FALSE(error.empty());
  }
}
} // namespace
} // namespace hrx::model::testing
