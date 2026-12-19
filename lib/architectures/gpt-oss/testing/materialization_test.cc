// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/publication_fixture.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/gptoss_fixture.h"
#include "gtest/gtest.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace hrx::loom_port {
namespace {
bool Ok(loomc_status_t status) {
  const bool success = loomc_status_is_ok(status);
  if (!success) {
    const auto message = loomc_status_message(status);
    ADD_FAILURE() << std::string(message.data, message.size);
  }
  loomc_status_free(status);
  return success;
}

TEST(GptOssMaterialization, FullRootConsumesBiasedAttentionAndExperts) {
  const char *runfiles = std::getenv("TEST_SRCDIR");
  const char *workspace_name = std::getenv("TEST_WORKSPACE");
  ASSERT_TRUE(runfiles && workspace_name);
  const auto root = std::filesystem::path(runfiles) / workspace_name;
  loomc_target_environment_t *raw_environment = nullptr;
  ASSERT_TRUE(Ok(loomc_target_environment_create_amdgpu(
      loomc_allocator_system(), &raw_environment)));
  std::unique_ptr<loomc_target_environment_t,
                  decltype(&loomc_target_environment_release)>
      environment(raw_environment, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment.get();
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *raw_context = nullptr;
  ASSERT_TRUE(Ok(
      loomc_context_create(&options, loomc_allocator_system(), &raw_context)));
  std::unique_ptr<loomc_context_t, decltype(&loomc_context_release)> context(
      raw_context, loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  ASSERT_TRUE(Ok(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                        &raw_workspace)));
  std::unique_ptr<loomc_workspace_t, decltype(&loomc_workspace_release)>
      workspace(raw_workspace, loomc_workspace_release);
  model::ModelDescriptor descriptor;
  std::string error;
#ifdef LOOM_PORT_GPTOSS_REAL_ASSETS
  const auto *path = std::getenv("HRX_GPTOSS_GGUF");
  ASSERT_NE(path, nullptr);
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                     std::fclose);
  ASSERT_TRUE(file);
  model::GgufCatalog catalog;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.layers.size(), 24u);
  ASSERT_EQ(descriptor.vocabulary_size, 201088u);
#else
  ASSERT_TRUE(model::LoadModelDescriptor(testing::gptoss::Catalog(),
                                         &descriptor, &error))
      << error;
#endif
  for (uint64_t rows : {1u, 8u, 17u, 64u}) {
    SCOPED_TRACE(rows);
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "materialization-fixture",
                                    {rows, 256}, &facts, &error))
        << error;
    const auto configuration =
        ::hrx::loom_port::testing::StopFacts({199999, 200012, 200002}) +
        facts.source +
        "config.def @gpt-oss.publication.end_text_id = 199999 : i32\n"
        "config.def @gpt-oss.publication.end_message_id = 200012 : i32\n"
        "config.def @gpt-oss.publication.end_turn_id = 200002 : i32\n";
    for (bool bytecode : {false, true}) {
      SCOPED_TRACE(bytecode);
      const auto product =
          root / "lib/architectures/gpt-oss" /
          (bytecode ? "implementation.loombc" : "implementation_text.loom");
      const auto projection =
          root / "lib/platforms/amdgpu/gfx11/projection" /
          (bytecode ? "implementation.loombc" : "implementation_text.loom");
      const auto targets = root / "lib/platforms/amdgpu/gfx11" /
                           (bytecode ? "targets.loombc" : "targets.loom");
      const auto wmma = root / "lib/platforms/amdgpu/gfx11" /
                        (bytecode ? "wmma_abi.loombc" : "wmma_abi.loom");
      const auto attention =
          root / "lib/platforms/amdgpu/gfx11" /
          (bytecode ? "attention_h128_implementation.loombc"
                    : "attention_h128_implementation_text.loom");
      const auto descriptor = root / "lib/kernels/attention/descriptor.loom";
      loomc_module_t *raw_module = nullptr;
      ASSERT_TRUE(LinkConfiguredProducts(
          context.get(), workspace.get(), configuration,
          {product.string(), targets.string(), wmma.string(),
           projection.string(), attention.string(), descriptor.string()},
          {"generated.gpt-oss_epoch"}, true, &raw_module, &error))
          << error;
      std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module(
          raw_module, loomc_module_release);
      loomc_source_t *raw_text = nullptr;
      ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
          module.get(), nullptr, loomc_allocator_system(), &raw_text)));
      std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> printed(
          raw_text, loomc_source_release);
      const auto bytes = loomc_source_contents(printed.get());
      const std::string text(reinterpret_cast<const char *>(bytes.data),
                             bytes.data_length);
      EXPECT_NE(text.find("@generated.gpt-oss_epoch"), std::string::npos);
      EXPECT_EQ(text.find("@generated.qwen3_epoch"), std::string::npos);
      for (const auto *kernel :
           {"llm.decoder.prepare_qk_bias_yarn_h64",
            "llm.decoder.add_bias_active", "llm.decoder.publish_kv_h64",
            "llm.attention.attend_sink_h64"})
        EXPECT_NE(text.find(std::string("kernel.launch @") + kernel + "["),
                  std::string::npos)
            << kernel;
      const auto weighted =
          text.find("kernel.launch @llm.routing.weighted_topk[");
      if (rows == 1)
        EXPECT_EQ(weighted, std::string::npos);
      else
        EXPECT_NE(weighted, std::string::npos);
      std::vector<const char *> small_route;
      if (rows == 1) {
        EXPECT_NE(
            text.find("kernel.launch @llm.routing.singleton_expert_logits["),
            std::string::npos);
        EXPECT_NE(
            text.find("kernel.launch @llm.routing.singleton_select_logits("),
            std::string::npos);
        small_route = {"llm.experts.mxfp4_gate_up_decode",
                       "llm.experts.mxfp4_down_residual"};
      } else if (rows == 8) {
        small_route = {"llm.routing.softmax_selected_top4_pairs",
                       "llm.experts.mxfp4_gate_up_cohort",
                       "llm.experts.mxfp4_down_cohort"};
      } else {
        small_route = {"llm.routing.softmax_selected_topk",
                       "llm.experts.mxfp4_gate_up_small",
                       "llm.experts.mxfp4_down_small"};
      }
      for (const auto *kernel : small_route)
        EXPECT_NE(text.find(std::string("kernel.launch @") + kernel + "["),
                  std::string::npos)
            << kernel;
      // The 17-row epoch retains both paths because grouped execution depends
      // on the live rows' expert reuse. The smaller epochs use indexed paths.
      const auto small_grouping =
          text.find("kernel.launch @llm.experts.mxfp4_small_grouping_count");
      EXPECT_EQ(small_grouping != std::string::npos, rows == 17);
      for (const auto *kernel :
           {"llm.experts.group_counts_g64_x32_t4_large",
            "llm.platform.experts.grouped_half.mxfp4_gate_up_large",
            "llm.platform.experts.grouped_half.mxfp4_down_large"}) {
        const auto launch =
            text.find(std::string("kernel.launch @") + kernel + "[");
        if (rows == 17 || rows >= 64)
          EXPECT_NE(launch, std::string::npos) << kernel;
        else
          EXPECT_EQ(launch, std::string::npos) << kernel;
      }
      EXPECT_EQ(text.find("kernel.launch @llm.experts.mxfp4_gate_up["),
                std::string::npos);
      EXPECT_EQ(text.find("kernel.launch @llm.experts.mxfp4_down["),
                std::string::npos);
      EXPECT_EQ(text.find(".attn_q_norm.weight\""), std::string::npos);
      EXPECT_EQ(text.find(".ffn_gate.weight\""), std::string::npos);
      for (const auto *role :
           {"post_attention_norm.weight", "ffn_gate_inp.bias",
            "ffn_gate_exps.bias", "ffn_up_exps.bias", "ffn_down_exps.bias"})
        EXPECT_NE(text.find(role), std::string::npos) << role;
    }
  }
}
} // namespace
} // namespace hrx::loom_port
