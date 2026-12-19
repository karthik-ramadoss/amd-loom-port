// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/qwen4exp.h"
#include "lib/loom_port/architectures/qwen4exp.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string_view>

namespace hrx::model {
namespace {

TEST(Qwen4ExpQ8Facts, ActiveTrunkUsesExactShardedBindingsAndGeometry) {
  const char *directory = std::getenv("HRX_QWEN4_Q8_GGUF_DIR");
  ASSERT_NE(directory, nullptr);
  const auto open = [&](const char *name) {
    return std::unique_ptr<FILE, decltype(&std::fclose)>(
        std::fopen((std::string(directory) + "/" + name).c_str(), "rb"),
        std::fclose);
  };
  const auto first = open("Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf");
  const auto second = open("Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf");
  ASSERT_TRUE(first && second);

  GgufCatalogSet catalogs;
  std::string error;
  ASSERT_TRUE(
      ReadGgufCatalogSet({first.get(), second.get()}, &catalogs, &error))
      << error;
  ModelDescriptor model;
  ASSERT_TRUE(ReadQwen4ExpDescriptor(catalogs.merged, &model, &error)) << error;
  ASSERT_TRUE(
      ResolveQwen4ExpVocabulary(first.get(), catalogs.merged, &model, &error))
      << error;
  ASSERT_TRUE(model.qwen4exp && model.ssm && model.routed_experts);
  EXPECT_EQ(model.stored_layer_count, 41u);
  ASSERT_EQ(model.layers.size(), 40u);
  ASSERT_TRUE(model.qwen4exp->next_token_predictor);
  EXPECT_EQ(model.qwen4exp->next_token_predictor->index, 40u);
  EXPECT_EQ(model.qwen4exp->next_token_predictor->kind, LayerKind::kAttention);
  EXPECT_EQ(model.qwen4exp->next_token_predictor->tensors.size(), 30u);
  EXPECT_EQ(model.embedding_width, 2048u);
  EXPECT_EQ(model.qwen4exp->hyperconnection_rank, 256u);
  EXPECT_EQ(model.qwen4exp->compression_ratios.size(), 40u);
  EXPECT_EQ(model.qwen4exp->ple_width, 128u);
  EXPECT_EQ(model.routed_experts->expert_count, 256u);
  EXPECT_EQ(model.routed_experts->experts_per_token, 8u);
  EXPECT_EQ(model.ssm->value_heads, 32u);
  EXPECT_EQ(model.layers[3].query_heads, 16u);
  EXPECT_EQ(model.layers[39].attention_ordinal, 9u);
  EXPECT_EQ(model.layers[38].recurrent_ordinal, 29u);

  using namespace hrx::loom_port;
  ConfigurationSettings settings;
  settings.token_capacity = 128;
  settings.context_capacity = 2048;
  settings.weight_members = {"primary", "ple"};
  ConfigurationFacts configuration;
  ASSERT_TRUE(EmitQwen4ExpConfiguration(model, "primary", settings,
                                        &configuration, &error))
      << error;
  EXPECT_EQ(configuration.parameters.size(), 912u);
  EXPECT_NE(configuration.source.find("ple_embedding_tag = 8"),
            std::string::npos);
  EXPECT_NE(configuration.source.find("qsa_state_bytes = 43261440 : i64"),
            std::string::npos);
  const auto ple =
      std::find_if(configuration.parameters.begin(),
                   configuration.parameters.end(), [](const auto &p) {
                     return p.tensor.name == "per_layer_token_embd.weight";
                   });
  ASSERT_NE(ple, configuration.parameters.end());
  EXPECT_EQ(ple->source_asset, "ple");
  EXPECT_EQ(ple->tensor.storage_type, 8u);
  // Missing or truncated PLE cannot provide every logical hash row.
  auto incomplete = catalogs.merged;
  const auto table = std::find_if(
      incomplete.tensors.begin(), incomplete.tensors.end(),
      [](const auto &t) { return t.name == "per_layer_token_embd.weight"; });
  ASSERT_NE(table, incomplete.tensors.end());
  table->normalized_extents[1] = model.qwen4exp->ple_logical_rows - 1;
  ModelDescriptor rejected;
  EXPECT_FALSE(ReadQwen4ExpDescriptor(incomplete, &rejected, &error));
  EXPECT_NE(error.find("physical rows, but the hash ranges require"),
            std::string::npos);
  incomplete.tensors.erase(table);
  EXPECT_FALSE(ReadQwen4ExpDescriptor(incomplete, &rejected, &error));
  EXPECT_NE(error.find("missing per_layer_token_embd.weight for PLE"),
            std::string::npos);
  EXPECT_EQ(std::count_if(configuration.parameters.begin(),
                          configuration.parameters.end(),
                          [](const auto &p) {
                            return p.tensor.name.rfind("blk.40.", 0) == 0;
                          }),
            30u);
  EXPECT_NE(configuration.source.find("predictor_enabled = 1"),
            std::string::npos);
  EXPECT_NE(configuration.source.find("predictor_layer = 40"),
            std::string::npos);

  struct StorageCase {
    const char *tensor;
    const char *config_key;
    uint32_t tag;
  };
  const StorageCase cases[] = {
      {"token_embd.weight", "embedding_tag", 12},
      {"token_embd.weight", "embedding_tag", 13},
      {"token_embd.weight", "embedding_tag", 14},
      {"token_embd.weight", "embedding_tag", 20},
      {"token_embd.weight", "embedding_tag", 1},
      {"token_embd.weight", "embedding_tag", 21},
      {"token_embd.weight", "embedding_tag", 22},
      {"token_embd.weight", "embedding_tag", 39},
      {"output.weight", "output_tag", 12},
      {"output.weight", "output_tag", 14},
      {"output_hc_norm.weight", "output_norm_tag", 30},
      {"output_hc_down.weight", "output_down_tag", 12},
      {"output_hc_down.weight", "output_down_tag", 13},
      {"output_hc_down.weight", "output_down_tag", 30},
      {"output_hc_up.weight", "output_up_tag", 12},
      {"output_hc_up.weight", "output_up_tag", 13},
      {"output_hc_up.weight", "output_up_tag", 30},
      {"per_layer_token_embd.weight", "ple_embedding_tag", 2},
      {"per_layer_token_embd.weight", "ple_embedding_tag", 6},
      {"per_layer_token_embd.weight", "ple_embedding_tag", 7},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(std::string(test.tensor) + " tag " + std::to_string(test.tag));
    auto catalog = catalogs.merged;
    const auto tensor = std::find_if(
        catalog.tensors.begin(), catalog.tensors.end(),
        [&](const auto &entry) { return entry.name == test.tensor; });
    ASSERT_NE(tensor, catalog.tensors.end());
    tensor->storage_type = test.tag;
    ASSERT_TRUE(EncodedTensorByteSize(test.tag, tensor->normalized_extents[0],
                                      tensor->normalized_extents[1],
                                      &tensor->byte_size));
    ModelDescriptor variant;
    ASSERT_TRUE(ReadQwen4ExpDescriptor(catalog, &variant, &error)) << error;
    ASSERT_TRUE(
        ResolveQwen4ExpVocabulary(first.get(), catalog, &variant, &error))
        << error;
    ConfigurationFacts variant_configuration;
    ASSERT_TRUE(EmitQwen4ExpConfiguration(variant, "primary", settings,
                                          &variant_configuration, &error))
        << error;
    EXPECT_NE(variant_configuration.source.find(
                  std::string("qwen4exp.model.") + test.config_key + " = " +
                  std::to_string(test.tag) + " : index"),
              std::string::npos);
    if (std::string_view(test.config_key) == "ple_embedding_tag") {
      const auto bytes = test.tag == 2 ? 18 : test.tag == 6 ? 22 : 24;
      EXPECT_NE(variant_configuration.source.find("ple_block_bytes = " +
                                                  std::to_string(bytes)),
                std::string::npos);
    }
    if (std::string_view(test.config_key) == "output_norm_tag") {
      EXPECT_NE(variant_configuration.source.find(
                    "output_norm_bytes = " + std::to_string(tensor->byte_size)),
                std::string::npos);
    }
  }
  {
    auto catalog = catalogs.merged;
    auto router = std::find_if(
        catalog.tensors.begin(), catalog.tensors.end(), [](const auto &entry) {
          return entry.name == "blk.0.ffn_gate_inp_shexp.weight";
        });
    ASSERT_NE(router, catalog.tensors.end());
    router->rank = 2;
    ModelDescriptor variant;
    ASSERT_TRUE(ReadQwen4ExpDescriptor(catalog, &variant, &error)) << error;
    ASSERT_TRUE(
        ResolveQwen4ExpVocabulary(first.get(), catalog, &variant, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        EmitQwen4ExpConfiguration(variant, "primary", settings, &facts, &error))
        << error;
    router->normalized_extents[1] = 2;
    EXPECT_FALSE(ReadQwen4ExpDescriptor(catalog, &variant, &error));
    EXPECT_NE(error.find("tensor logical shape mismatch"), std::string::npos);
  }
  struct LayerStorageCase {
    const char *tensor;
    const char *role;
    std::vector<uint32_t> tags;
    size_t layer = 0;
  };
  for (const auto &test : std::vector<LayerStorageCase>{
           {"blk.0.ffn_gate_exps.weight", "expert_gate", {2, 14, 23, 40}},
           {"blk.0.ffn_up_exps.weight", "expert_up", {2, 14, 23, 40}},
           {"blk.0.ffn_down_exps.weight", "expert_down", {2, 12, 13, 14, 40}},
           {"blk.0.ffn_gate_shexp.weight", "shared_gate", {12, 13}},
           {"blk.0.ffn_up_shexp.weight", "shared_up", {12, 13}},
           {"blk.0.ffn_down_shexp.weight", "shared_down", {12, 13, 14}},
           {"blk.0.hc_attn_down_inject.weight",
            "hc_attn_down_inject",
            {13, 30}},
           {"blk.0.hc_attn_up.weight", "hc_attn_up", {13, 30}},
           {"blk.0.hc_ffn_down_inject.weight", "hc_ffn_down_inject", {13, 30}},
           {"blk.0.hc_ffn_up.weight", "hc_ffn_up", {13, 30}},
           {"blk.0.attn_qkv_gate.weight", "recurrent_qkv_gate", {12, 14}},
           {"blk.0.ssm_out.weight", "recurrent_output", {12}},
           {"blk.0.ssm_beta_alpha.weight", "beta_alpha", {0, 12, 30}},
           {"blk.1.ple_key.weight", "ple_key", {12, 30}, 1},
           {"blk.1.ple_value.weight", "ple_value", {12, 30}, 1},
           {"blk.1.ple_conv1d.weight", "ple_convolution", {1, 30}, 1},
           {"blk.3.attn_q.weight", "query", {12, 13}, 3},
           {"blk.3.attn_k.weight", "key", {12, 13}, 3},
           {"blk.3.attn_v.weight", "value", {12, 13, 14}, 3},
           {"blk.3.attn_output.weight", "attention_output", {12, 13}, 3},
           {"blk.3.indexer.q_proj.weight", "indexer_query", {8, 30}, 3},
           {"blk.3.indexer.k_proj.weight", "indexer_key", {8, 30}, 3},
           {"blk.40.nextn.eh_proj.weight", "nextn_projection", {12, 13}, 40},
           {"blk.40.nextn.hc_head_down.weight",
            "nextn_head_down",
            {13, 30},
            40},
           {"blk.40.nextn.hc_head_up.weight", "nextn_head_up", {13, 30}, 40},
       }) {
    const auto *tensor_name = test.tensor;
    const auto *role = test.role;
    for (uint32_t tag : test.tags) {
      SCOPED_TRACE(std::string(tensor_name) + " tag " + std::to_string(tag));
      auto catalog = catalogs.merged;
      const auto tensor = std::find_if(
          catalog.tensors.begin(), catalog.tensors.end(),
          [&](const auto &entry) { return entry.name == tensor_name; });
      ASSERT_NE(tensor, catalog.tensors.end());
      tensor->storage_type = tag;
      const auto extents = tensor->normalized_extents;
      ASSERT_TRUE(EncodedTensorByteSize(
          tag, extents[0], extents[1] * (tensor->rank == 3 ? extents[2] : 1),
          &tensor->byte_size));
      ModelDescriptor variant;
      if (tag == 40) {
        auto malformed = catalog;
        auto &short_tensor =
            malformed.tensors[tensor - catalog.tensors.begin()];
        --short_tensor.byte_size;
        EXPECT_FALSE(ReadQwen4ExpDescriptor(malformed, &variant, &error));
        EXPECT_NE(error.find("tensor encoded extent mismatch"),
                  std::string::npos);
        const auto stem = tensor->name.substr(
            0, tensor->name.size() - std::string_view(".weight").size());
        for (const char *suffix : {".scale", ".input_scale"}) {
          auto scaled = catalog;
          TensorRecord sidecar;
          sidecar.name = stem + suffix;
          sidecar.rank = 1;
          sidecar.normalized_extents = {extents[2], 1, 1, 1};
          sidecar.byte_size = extents[2] * sizeof(float);
          scaled.tensors.push_back(sidecar);
          EXPECT_FALSE(ReadQwen4ExpDescriptor(scaled, &variant, &error));
          EXPECT_EQ(error, "unsupported NVFP4 expert scale sidecars: " + stem);
        }
      }
      ASSERT_TRUE(ReadQwen4ExpDescriptor(catalog, &variant, &error)) << error;
      const auto &bindings =
          test.layer == variant.layers.size()
              ? variant.qwen4exp->next_token_predictor->tensors
              : variant.layers.at(test.layer).tensors;
      auto binding =
          std::find_if(bindings.begin(), bindings.end(),
                       [&](const auto &b) { return b.role == role; });
      ASSERT_NE(binding, bindings.end());
      EXPECT_EQ(binding->tensor.storage_type, tag);
      EXPECT_EQ(binding->tensor.byte_size, tensor->byte_size);
      ASSERT_TRUE(
          ResolveQwen4ExpVocabulary(first.get(), catalog, &variant, &error))
          << error;
      ConfigurationFacts facts;
      ASSERT_TRUE(EmitQwen4ExpConfiguration(variant, "primary", settings,
                                            &facts, &error))
          << error;
      const auto lookup =
          facts.source.find("@qwen4exp.config." + std::string(role));
      ASSERT_NE(lookup, std::string::npos);
      const auto end = facts.source.find("func.return", lookup);
      ASSERT_NE(end, std::string::npos);
      const auto columns = facts.source.substr(lookup, end - lookup);
      EXPECT_NE(
          columns.find(" = index.constant " + std::to_string(tag) + " : index"),
          std::string::npos);
      EXPECT_NE(columns.find(" = index.constant " +
                             std::to_string(tensor->byte_size) + " : index"),
                std::string::npos);
      const auto parameter = std::find_if(
          facts.parameters.begin(), facts.parameters.end(),
          [&](const auto &p) { return p.tensor.name == tensor_name; });
      ASSERT_NE(parameter, facts.parameters.end());
      EXPECT_EQ(parameter->tensor.storage_type, tag);
      EXPECT_EQ(parameter->tensor.byte_size, tensor->byte_size);
    }
  }

  auto trunk_only = catalogs.merged;
  trunk_only.tensors.erase(
      std::remove_if(trunk_only.tensors.begin(), trunk_only.tensors.end(),
                     [](const auto &tensor) {
                       return tensor.name.rfind("blk.40.", 0) == 0;
                     }),
      trunk_only.tensors.end());
  ModelDescriptor trunk_model;
  ASSERT_TRUE(ReadQwen4ExpDescriptor(trunk_only, &trunk_model, &error))
      << error;
  ASSERT_TRUE(
      ResolveQwen4ExpVocabulary(first.get(), trunk_only, &trunk_model, &error))
      << error;
  ASSERT_TRUE(trunk_model.qwen4exp);
  EXPECT_FALSE(trunk_model.qwen4exp->next_token_predictor);
  ConfigurationFacts trunk_configuration;
  ASSERT_TRUE(EmitQwen4ExpConfiguration(trunk_model, "primary", settings,
                                        &trunk_configuration, &error))
      << error;
  EXPECT_EQ(trunk_configuration.parameters.size(), 882u);
  EXPECT_NE(trunk_configuration.source.find("predictor_enabled = 0"),
            std::string::npos);
  EXPECT_NE(trunk_configuration.source.find("draft_depth = 0"),
            std::string::npos);
}

} // namespace
} // namespace hrx::model
