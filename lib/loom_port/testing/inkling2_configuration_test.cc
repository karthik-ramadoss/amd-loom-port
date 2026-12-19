// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/architectures/ordinary_decoder.h"
#include "tools/model/testing/inkling2_fixture.h"
#include "gtest/gtest.h"
#include <cstdio>
#include <cstdlib>
#include <set>
#include <algorithm>
#include <vector>
#include <limits>

namespace hrx::loom_port::internal {
namespace {
TEST(PlatformMaterialization, inkling2) {
  ::hrx::loom_port::testing::CheckPlatformMaterialization(
      model::testing::Inkling2Catalog());
}
#ifdef LOOM_PORT_INKLING2_REAL_ASSETS

TEST(Inkling2Configuration, ActualHeaderAndAllBindings) {
  const char *path = std::getenv("LOOM_PORT_TEST_INKLING2_GGUF");
  ASSERT_NE(path, nullptr);
  FILE *file = std::fopen(path, "rb");
  ASSERT_NE(file, nullptr);
  model::GgufCatalog catalog;
  std::string error;
  const bool read = model::ReadGgufCatalog(file, &catalog, &error);
  std::fclose(file);
  ASSERT_TRUE(read) << error;
  ASSERT_EQ(catalog.tensors.size(), 744u);
  model::ModelDescriptor descriptor;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  for (const ConfigurationSettings &settings :
       {ConfigurationSettings{128, 512}, ConfigurationSettings{512, 4096}}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(EmitArchitecture(descriptor, "immutable-input", settings,
                                 &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 744u);
    for (const auto &binding : facts.parameters) {
      const auto *tensor = model::FindTensor(catalog, binding.tensor.name);
      ASSERT_NE(tensor, nullptr);
      EXPECT_EQ(binding.tensor.absolute_offset, tensor->absolute_offset);
      EXPECT_EQ(binding.tensor.byte_size, tensor->byte_size);
      EXPECT_EQ(binding.tensor.storage_type, tensor->storage_type);
    }
  }
}
#endif
TEST(Inkling2Configuration, ExactPhysicalBindingsAndChronologicalState) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(
      model::LoadModelDescriptor(model::testing::Inkling2Catalog(), &m, &error))
      << error;
  for (const auto t : {1u, 128u, 512u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(EmitArchitecture(m, "synthetic", {t, 4096}, &facts, &error))
        << error;
    EXPECT_EQ(facts.specialized_decode, t > 1);
    EXPECT_EQ(facts.parameters.size(), 744u);
    const uint64_t history = std::max<uint64_t>(t, 129);
    const uint64_t history_origin = (768 + 4 * history + 255) / 256 * 256;
    const uint64_t cache_base = history_origin + 3833856;
    for (const auto &[key, value] :
         std::vector<std::pair<const char *, uint64_t>>{
             {"inkling2.convolution.history_base", history_origin},
             {"loom_port.serving.recurrent_origin", history_origin},
             {"loom_port.serving.recurrent_bytes", 3833856},
             {"loom_port.attention.cache_base", cache_base},
             {"loom_port.serving.cache_base", cache_base}}) {
      EXPECT_NE(facts.source.find(std::string("@") + key + " = " +
                                  std::to_string(value) + " : "),
                std::string::npos)
          << key;
    }
    std::set<std::string> identities;
    uint32_t scales = 0;
    for (const auto &binding : facts.parameters) {
      EXPECT_TRUE(identities.insert(binding.tensor.name).second);
      EXPECT_EQ(binding.source_asset, "synthetic");
      if (binding.role == "expert_gate_up_scale" ||
          binding.role == "expert_down_scale") {
        ++scales;
        ASSERT_TRUE(binding.layer);
        EXPECT_LT(*binding.layer, 20u);
      }
    }
    EXPECT_EQ(scales, 40u);
    EXPECT_NE(facts.source.find("@loom_port.serving.layer_count = 48"),
              std::string::npos);
    EXPECT_NE(facts.source.find("@loom_port.model.vocabulary_size = 200058"),
              std::string::npos);
    EXPECT_NE(
        facts.source.find("@inkling2.model.padded_vocabulary_size = 201024"),
        std::string::npos);
    EXPECT_NE(facts.source.find("@inkling2.convolution.slot_bytes = 79872"),
              std::string::npos);
  }
}

TEST(Inkling2Configuration, VariableDepthSizesEveryVisit) {
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(model::testing::Inkling2Catalog(),
                                         &descriptor, &error))
      << error;
  descriptor.inkling2->loop_varying = true;
  for (const auto &[passes, visits] :
       {std::pair{1u, 24u}, std::pair{3u, 48u}, std::pair{6u, 84u}}) {
    descriptor.inkling2->loop_passes = passes;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        EmitArchitecture(descriptor, "fixture", {512, 32768}, &facts, &error))
        << error;
    EXPECT_EQ(facts.parameters.size(), 744u);
    for (const auto &[key, value] :
         std::vector<std::pair<const char *, uint64_t>>{
             {"inkling2.model.loop_passes", passes},
             {"loom_port.serving.layer_count", visits},
             {"loom_port.serving.recurrent_bytes", 79872u * visits}}) {
      EXPECT_NE(facts.source.find(std::string("@") + key + " = " +
                                  std::to_string(value) + " : "),
                std::string::npos)
          << key;
    }
  }
}

TEST(Inkling2Configuration, MixedQuantizedGlobalsAndSharedProjections) {
  model::ModelDescriptor descriptor;
  auto catalog = model::testing::Inkling2Catalog(200058, 201024, 0, true);
  auto embedding = std::find_if(
      catalog.tensors.begin(), catalog.tensors.end(),
      [](const auto &tensor) { return tensor.name == "token_embd.weight"; });
  ASSERT_NE(embedding, catalog.tensors.end());
  embedding->storage_type = 20;
  ASSERT_TRUE(model::EncodedTensorByteSize(
      embedding->storage_type, embedding->normalized_extents[0],
      embedding->normalized_extents[1], &embedding->byte_size));
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      EmitArchitecture(descriptor, "synthetic", {512, 32768}, &facts, &error))
      << error;
  EXPECT_EQ(facts.parameters.size(), 704u);
  EXPECT_NE(facts.source.find("@loom_port.model.embedding_tag = 20 : index"),
            std::string::npos);
  EXPECT_NE(facts.source.find("@loom_port.model.output_tag = 14 : index"),
            std::string::npos);
  for (const auto &binding : facts.parameters) {
    const auto *tensor = model::FindTensor(catalog, binding.tensor.name);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(binding.tensor.storage_type, tensor->storage_type);
    EXPECT_EQ(binding.tensor.byte_size, tensor->byte_size);
  }
}

TEST(Inkling2Configuration, AdmitsMixedExpertsAndRejectsUnsupportedPairs) {
  auto catalog =
      model::testing::Inkling2Catalog(200058, 201024, 0, true, true, 14);
  model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(EmitArchitecture(model, "mixed", {512, 32768}, &facts, &error))
      << error;
  EXPECT_EQ(facts.parameters.size(), 704u);
  for (const auto &binding : facts.parameters) {
    if (binding.role != "expert_gate_up" && binding.role != "expert_down")
      continue;
    const auto *tensor = model::FindTensor(catalog, binding.tensor.name);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(binding.tensor.storage_type, tensor->storage_type);
    EXPECT_EQ(binding.tensor.byte_size, tensor->byte_size);
  }

  auto &tensors = model.layers.front().tensors;
  auto down = std::find_if(tensors.begin(), tensors.end(), [](const auto &b) {
    return b.role == "expert_down";
  });
  ASSERT_NE(down, tensors.end());
  for (const uint32_t tag : {12u, 40u}) {
    down->tensor.storage_type = tag;
    EXPECT_FALSE(
        EmitArchitecture(model, "invalid", {512, 32768}, &facts, &error));
    EXPECT_NE(error.find("SiTU expert codec pair"), std::string::npos);
  }
}

TEST(Inkling2Configuration, AdmitsIq4NlGateWithQ5_1Down) {
  auto catalog =
      model::testing::Inkling2Catalog(200058, 201024, 0, true, true, 20);
  for (auto &tensor : catalog.tensors)
    if (tensor.name == "blk.0.ffn_down_exps.weight") {
      tensor.storage_type = 7;
      ASSERT_TRUE(model::EncodedTensorByteSize(7, tensor.normalized_extents[0],
                                               tensor.normalized_extents[1] *
                                                   tensor.normalized_extents[2],
                                               &tensor.byte_size));
    }
  model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &model, &error)) << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(EmitArchitecture(model, "mixed", {512, 32768}, &facts, &error))
      << error;
  EXPECT_EQ(facts.parameters.size(), 704u);
}

TEST(Inkling2Configuration, LegacyAndMixedAttentionKeepEncodedBindings) {
  auto catalog = model::testing::LegacyInkling2Catalog();
  for (auto &tensor : catalog.tensors) {
    const auto name = std::string_view(tensor.name);
    if (name == "blk.0.attn_q.weight")
      tensor.storage_type = 1;
    else if (name == "blk.0.attn_k.weight")
      tensor.storage_type = 30;
    else if (name == "blk.0.attn_sink_proj.weight" ||
             name == "blk.5.attn_k_conv_proj.weight")
      tensor.storage_type = 8;
    else if (name == "blk.6.loop_attn_down.weight")
      tensor.storage_type = 12;
    else if (name == "blk.6.loop_attn_gain.weight")
      tensor.storage_type = 6;
    else if (name == "blk.6.loop_attn_forget.weight")
      tensor.storage_type = 8;
    else
      continue;
    ASSERT_TRUE(model::EncodedTensorByteSize(
        tensor.storage_type, tensor.normalized_extents[0],
        tensor.normalized_extents[1], &tensor.byte_size));
  }
  uint64_t next = 4096;
  for (auto &tensor : catalog.tensors) {
    tensor.absolute_offset = next;
    next += (tensor.byte_size + 31) / 32 * 32;
  }
  catalog.file_size = next;
  model::ModelDescriptor m;
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
  ASSERT_TRUE(EmitArchitecture(m, "legacy", {512, 32768}, &facts, &error))
      << error;
  EXPECT_EQ(facts.parameters.size(), 694u);
  EXPECT_NE(facts.source.find("inkling2.model.legacy_loop_layout = 1"),
            std::string::npos);
  for (const auto &physical : facts.parameters) {
    const auto *tensor = model::FindTensor(catalog, physical.tensor.name);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(physical.tensor.storage_type, tensor->storage_type);
    EXPECT_EQ(physical.tensor.byte_size, tensor->byte_size);
  }
}

TEST(Inkling2Configuration, LongContextsKeepLoopAndPoolGeometry) {
  for (const auto &catalog : {model::testing::Inkling2Catalog(),
                              model::testing::LegacyInkling2Catalog()}) {
    SCOPED_TRACE(catalog.architecture);
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    EXPECT_EQ(descriptor.family, "inkling2_loop");
    EXPECT_EQ(descriptor.training_context, 1048576u);
    for (const uint64_t capacity :
         {32768u, 40960u, 65536u, 262144u, 524288u, 1048576u}) {
      SCOPED_TRACE(capacity);
      ConfigurationSettings settings{512, capacity};
      settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
      ConfigurationFacts facts;
      ASSERT_TRUE(
          DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
          << error;
      EXPECT_TRUE(facts.pool_geometry_valid);
      ASSERT_EQ(facts.runtime_pool_defaults.size(), 1u);
      EXPECT_EQ(facts.runtime_pool_defaults.front().first,
                "loom_port.attention.pool_capacity");
      EXPECT_EQ(facts.runtime_pool_defaults.front().second,
                std::to_string(capacity));
      EXPECT_NE(facts.source.find("@loom_port.attention.cache_capacity = " +
                                  std::to_string(capacity) + " : index"),
                std::string::npos);
      EXPECT_NE(
          facts.source.find("@loom_port.serving.layer_count = 48 : index"),
          std::string::npos);
      EXPECT_NE(facts.source.find("@loom_port.serving.kv_size = 1024 : index"),
                std::string::npos);
      EXPECT_NE(facts.source.find(
                    "@loom_port.serving.recurrent_bytes = 3833856 : index"),
                std::string::npos);
    }
  }
}

TEST(Inkling2Configuration,
     CapacityDiagnosticIncludesRequestedAndAllowedBounds) {
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(model::testing::Inkling2Catalog(),
                                         &descriptor, &error))
      << error;
  for (const auto &settings :
       {ConfigurationSettings{512, 40961}, ConfigurationSettings{513, 65536},
        ConfigurationSettings{512, 1048640}, ConfigurationSettings{512, 511},
        ConfigurationSettings{0, 65536},
        ConfigurationSettings{512, UINT64_MAX}}) {
    SCOPED_TRACE(settings.context_capacity);
    ConfigurationFacts facts;
    facts.source = "untouched";
    EXPECT_FALSE(
        DeriveConfiguration(descriptor, "fixture", settings, &facts, &error));
    EXPECT_EQ(error,
              "unsupported configuration token/context capacities for "
              "inkling2_loop: requested token=" +
                  std::to_string(settings.token_capacity) +
                  ", context=" + std::to_string(settings.context_capacity) +
                  "; allowed token=1..512, context=1..1048576 with context >= "
                  "token and context aligned to 64 tokens (kernel maximum "
                  "4194304, training context 1048576)");
    EXPECT_EQ(facts.source, "untouched");
  }
}

TEST(Inkling2Configuration, RejectsContextBeyondPageMapIndexRange) {
  model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(model::testing::Inkling2Catalog(),
                                         &descriptor, &error))
      << error;
  descriptor.training_context = UINT64_MAX;
  for (const auto capacity : {uint64_t{4194368}, UINT64_MAX}) {
    ConfigurationFacts facts;
    EXPECT_FALSE(DeriveConfiguration(descriptor, "fixture", {512, capacity},
                                     &facts, &error));
    EXPECT_NE(error.find("context=" + std::to_string(capacity)),
              std::string::npos);
    EXPECT_NE(error.find("kernel maximum 4194304"), std::string::npos);
  }
}

TEST(Inkling2Configuration,
     RejectsMalformedFactsWithoutPublishingPartialOutput) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(model::testing::Inkling2Catalog(),
                                         &original, &error))
      << error;
  for (int mutation = 0; mutation < 17; ++mutation) {
    auto m = original;
    ConfigurationSettings settings{128, 512};
    switch (mutation) {
    case 0:
      m.layers[0].tensors[0].tensor.rank = 3;
      break;
    case 1:
      m.layers[0].tensors[0].tensor.byte_size--;
      break;
    case 2:
      m.layers[0].tensors[0].tensor.storage_type = 12;
      break;
    case 3:
      m.layers[0].tensors.pop_back();
      break;
    case 4:
      m.globals[0].tensor.absolute_offset = m.globals[1].tensor.absolute_offset;
      break;
    case 5:
      m.inkling2->loop_passes = 2;
      break;
    case 6:
      m.inkling2->padded_vocabulary_size = 200058;
      break;
    case 7:
      m.inkling2->situ_beta = 1;
      break;
    case 8:
      m.layers[5].attention_window = 1024;
      break;
    case 9:
      m.layers[0].query_heads = 16;
      break;
    case 10:
      m.routed_experts->experts_per_token = 4;
      break;
    case 11:
      settings.token_capacity = 513;
      break;
    case 12:
      settings.context_capacity = 1048640;
      break;
    case 13:
      settings.context_capacity = 127;
      break;
    case 14:
      settings.token_capacity = 0;
      break;
    case 15:
      m.globals[0].tensor.name = "bad.weight";
      break;
    case 16:
      m.globals[0].tensor.absolute_offset = UINT64_MAX;
      break;
    }
    ConfigurationFacts result;
    result.source = "untouched";
    EXPECT_FALSE(DeriveConfiguration(m, "synthetic", settings, &result, &error))
        << mutation;
    EXPECT_FALSE(error.empty()) << mutation;
    EXPECT_EQ(result.source, "untouched") << mutation;
    EXPECT_TRUE(result.parameters.empty()) << mutation;
  }
}
TEST(Inkling2Configuration, RawEpsilonRemainsAdmittedWithFixedNumericalPolicy) {
  ConfigurationFacts baseline;
  for (const auto epsilon : {1e-6, 1e-3, 1e-12}) {
    auto catalog = model::testing::Inkling2Catalog();
    for (auto &field : catalog.metadata)
      if (field.key == "inkling2_loop.attention.layer_norm_rms_epsilon")
        field.scalar = epsilon;
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    EXPECT_DOUBLE_EQ(descriptor.rms_epsilon, epsilon);
    ConfigurationFacts facts;
    ASSERT_TRUE(
        EmitArchitecture(descriptor, "fixture", {17, 512}, &facts, &error))
        << error;
    if (epsilon == 1e-6)
      baseline = facts;
    EXPECT_TRUE(facts.source == baseline.source);
    EXPECT_DOUBLE_EQ(descriptor.rms_epsilon, epsilon);
  }
}

TEST(Inkling2Configuration, VocabularyAndPairedExpertCodecsNeedNoSourceEdits) {
  for (const auto V : {256u, 1025u, 262144u}) {
    auto catalog =
        model::testing::Inkling2Catalog(V - 1, V, V == 1025 ? 24 : 0);
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(EmitArchitecture(m, "variant", {17, 512}, &facts, &error))
        << error;
    EXPECT_EQ(m.vocabulary_size, V - 1);
    EXPECT_EQ(facts.parameters.size(), V == 1025 ? 752u : 704u);
    EXPECT_NE(facts.source.find("@loom_port.model.vocabulary_size = " +
                                std::to_string(V - 1)),
              std::string::npos);
    EXPECT_NE(facts.source.find("@qwen38.greedy_argmax.output_capacity = " +
                                std::to_string(V)),
              std::string::npos);
  }
}
TEST(Inkling2Configuration, SelectedVocabularyAndCodecBoundsAreTransactional) {
  for (int mutation = 0; mutation != 11; ++mutation) {
    auto catalog = mutation == 2 ? model::testing::Inkling2Catalog(254, 255)
                   : mutation == 3
                       ? model::testing::Inkling2Catalog(262144, 262145)
                       : model::testing::Inkling2Catalog();
    model::ModelDescriptor m;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
    if (mutation == 0)
      m.vocabulary_size = 0;
    if (mutation == 1)
      m.vocabulary_size = 201025;
    if (mutation == 2)
      m.inkling2->padded_vocabulary_size = 255;
    if (mutation == 3)
      m.inkling2->padded_vocabulary_size = 262145;
    if (mutation == 4)
      m.rms_epsilon = std::numeric_limits<double>::infinity();
    auto &bindings = m.layers[20].tensors;
    auto down =
        std::find_if(bindings.begin(), bindings.end(),
                     [](const auto &b) { return b.role == "expert_down"; });
    if (mutation == 5)
      down->tensor.storage_type = 40;
    if (mutation == 6)
      down->tensor.storage_type = 12;
    if (mutation == 7)
      bindings.push_back(bindings.front());
    if (mutation == 8)
      m.globals[1].tensor.rank = 2;
    if (mutation == 9)
      m.layers[0].tensors.back().tensor.byte_size--;
    if (mutation == 10)
      m.inkling2.reset();
    ConfigurationFacts facts;
    facts.source = "unchanged";
    EXPECT_FALSE(EmitArchitecture(m, "variant", {17, 512}, &facts, &error))
        << mutation;
    EXPECT_FALSE(error.empty()) << mutation;
    EXPECT_EQ(facts.source, "unchanged") << mutation;
    EXPECT_TRUE(facts.parameters.empty()) << mutation;
  }
}
} // namespace
} // namespace hrx::loom_port::internal
