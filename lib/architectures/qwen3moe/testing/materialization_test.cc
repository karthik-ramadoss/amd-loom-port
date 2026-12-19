// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/publication_fixture.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/qwen3moe_fixture.h"
#include "gtest/gtest.h"
#include "loomc/module_config.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>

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

bool HasIndexedDownCodec(const std::string &text, const char *kernel,
                         int codec) {
  const std::string launch = std::string("kernel.launch @") + kernel + "[";
  const std::string constant =
      "index.constant " + std::to_string(codec) + " : index";
  for (auto pos = text.find(launch); pos != std::string::npos;
       pos = text.find(launch, pos + launch.size())) {
    const auto start = pos + launch.size();
    const auto end = text.find(',', start);
    if (end == std::string::npos)
      continue;
    const auto assignment = text.substr(start, end - start) + " = ";
    const auto definition = text.rfind(assignment, pos);
    if (definition != std::string::npos &&
        text.compare(definition + assignment.size(), constant.size(),
                     constant) == 0)
      return true;
  }
  return false;
}

TEST(Qwen3MoeMaterialization, PublicEpochConsumesExpertsAndActualOutputPolicy) {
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
  for (bool q8 : {false, true}) {
    SCOPED_TRACE(q8);
    model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(model::LoadModelDescriptor(testing::qwen3moe::Catalog(2, q8),
                                           &descriptor, &error))
        << error;
    ASSERT_EQ(descriptor.vocabulary_size, 151936u);
    for (uint64_t rows : {1u, 8u, 17u, 512u}) {
      SCOPED_TRACE(rows);
      ConfigurationFacts facts;
      const uint64_t context_capacity = rows < 128 ? 128 : rows;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "materialization-fixture",
                                      {rows, context_capacity}, &facts, &error))
          << error;
      const auto configuration =
          ::hrx::loom_port::testing::StopFacts({2, 4}) + facts.source +
          "config.def @qwen3moe.publication.end_text_id = 2 : i32\n"
          "config.def @qwen3moe.publication.end_turn_id = 4 : i32\n";
      for (bool bytecode : {false, true}) {
        SCOPED_TRACE(bytecode);
        const auto product =
            root / "lib/architectures/qwen3moe" /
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
        const auto decode =
            root /
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc";
        std::vector<const char *> roots = {"generated.qwen3moe_epoch"};
        if (rows == 1)
          roots.push_back("generated.qwen3moe_decode_epoch");
        loomc_module_t *raw_provider = nullptr;
        ASSERT_TRUE(::hrx::loom::ReadLinkProduct(
            context.get(), workspace.get(), product.string(), &raw_provider,
            &error, nullptr, nullptr))
            << error;
        std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)>
            provider(raw_provider, loomc_module_release);
        loomc_config_binding_t binding{
            loomc_make_cstring_view(
                "llm.platform.routing.parallel_softmax_top8"),
            loomc_make_cstring_view("1")};
        loomc_module_config_options_t config_options{};
        config_options.config.bindings = &binding;
        config_options.config.binding_count = 1;
        loomc_result_t *raw_config_result = nullptr;
        ASSERT_TRUE(Ok(loomc_module_apply_config(
            provider.get(), workspace.get(), &config_options,
            loomc_allocator_system(), &raw_config_result)));
        std::unique_ptr<loomc_result_t, decltype(&loomc_result_release)>
            config_result(raw_config_result, loomc_result_release);
        ASSERT_TRUE(config_result &&
                    loomc_result_succeeded(config_result.get()));
        loomc_module_t *raw_module = nullptr;
        ASSERT_TRUE(LinkConfiguredProducts(
            context.get(), workspace.get(), configuration,
            {product.string(), targets.string(), wmma.string(),
             projection.string(), attention.string(), decode.string()},
            roots, true, &raw_module, &error, nullptr, nullptr, {},
            provider.get()))
            << error;
        std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module(
            raw_module, loomc_module_release);
        loomc_source_t *raw_text = nullptr;
        ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
            module.get(), nullptr, loomc_allocator_system(), &raw_text)));
        std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)>
            printed(raw_text, loomc_source_release);
        const auto bytes = loomc_source_contents(printed.get());
        const std::string text(reinterpret_cast<const char *>(bytes.data),
                               bytes.data_length);
        EXPECT_NE(text.find("@generated.qwen3moe_epoch"), std::string::npos);
        if (rows == 1)
          EXPECT_NE(text.find("@generated.qwen3moe_decode_epoch"),
                    std::string::npos);
        EXPECT_EQ(text.find("@generated.qwen3_epoch"), std::string::npos);
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_precise_bulk[") !=
                std::string::npos,
            rows >= 17);
        if (rows == 17)
          EXPECT_NE(
              text.find("kernel.launch @llm.decoder.attention_rows_h128["),
              std::string::npos);

        EXPECT_NE(text.find("kernel.launch @loom_port_publish_epoch_id"),
                  std::string::npos);
        const char *down = rows == 1 ? "llm.experts.indexed_down_w1_decode"
                                     : "llm.experts.indexed_down_w1_small";
        const char *swiglu = rows == 1 ? "llm.experts.indexed_swiglu_split_q8"
                                       : "llm.experts.indexed_swiglu_w2_small";
        const char *pack = rows == 1 ? "llm.experts.pack_singleton_wave32"
                                     : "llm.experts.pack_split_q8_small";
        for (const char *kernel : {pack, swiglu, down})
          EXPECT_NE(text.find(std::string("kernel.launch @") + kernel + "["),
                    std::string::npos)
              << kernel;
        if (rows != 1) {
          EXPECT_EQ(
              text.find("kernel.launch @llm.experts.indexed_down_w1_decode["),
              std::string::npos);
        }
        EXPECT_EQ(
            text.find("kernel.launch @llm.routing.weighted_topk_residual[") !=
                std::string::npos,
            rows != 1 && rows != 512);
        constexpr const char *accumulate =
            "llm.experts.indexed_down_accumulate";
        if (rows == 1) {
          EXPECT_TRUE(HasIndexedDownCodec(text, accumulate, q8 ? 12 : 14));
          EXPECT_EQ(
              text.find("kernel.launch @llm.experts.indexed_swiglu_w2_small["),
              std::string::npos);
        } else {
          EXPECT_EQ(
              text.find(std::string("kernel.launch @") + accumulate + "["),
              std::string::npos);
        }
        EXPECT_EQ(
            text.find("kernel.launch @llm.routing.softmax_top8_parallel(") !=
                std::string::npos,
            rows == 1);
        EXPECT_EQ(text.find("kernel.launch @llm.routing.softmax_topk[") !=
                      std::string::npos,
                  rows != 1 && rows != 512);
        EXPECT_EQ(text.find("kernel.launch @llm.routing.softmax_top8_pair[") !=
                      std::string::npos,
                  rows == 512);
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.routing.weighted_top8_grouped_2048[") !=
                std::string::npos,
            rows == 512);
        if (rows == 512)
          EXPECT_EQ(
              text.find("kernel.launch @llm.experts.group64_scatter_large["),
              std::string::npos);
        EXPECT_EQ(text.find("kernel.launch @llm.routing.weighted_topk["),
                  std::string::npos);
        EXPECT_EQ(text.find("kernel.launch @llm.routing.weighted_next_norm[") !=
                      std::string::npos,
                  rows == 1);
        EXPECT_TRUE(HasIndexedDownCodec(text, down, 12));
        if (!q8 && rows != 1)
          EXPECT_TRUE(HasIndexedDownCodec(text, down, 14));
        EXPECT_EQ(text.find(".ffn_gate.weight\""), std::string::npos);
        EXPECT_EQ(text.find(".ffn_up.weight\""), std::string::npos);
        EXPECT_EQ(text.find(".ffn_down.weight\""), std::string::npos);
        EXPECT_NE(text.find(".ffn_gate_exps.weight\""), std::string::npos);
        EXPECT_NE(text.find(".ffn_up_exps.weight\""), std::string::npos);
        EXPECT_NE(text.find(".ffn_down_exps.weight\""), std::string::npos);
        // Q6 consumes policy0's compatibility kernel; Q8 consumes policy1's
        // canonical kernel. Follow the final head weight operand as well, so
        // a tag-only change or embedding-as-head shortcut cannot pass.
        const auto launch =
            text.rfind(q8 ? "kernel.launch @ggml_linear_q8_0_q8_1_x4["
                          : "kernel.launch @ggml_linear_q6k_q8_1_x4_compat[");
        ASSERT_NE(launch, std::string::npos);
        const auto args = text.find("](", launch);
        ASSERT_NE(args, std::string::npos);
        const auto end = text.find(')', args);
        ASSERT_NE(end, std::string::npos);
        std::istringstream arguments(text.substr(args + 2, end - args - 2));
        std::string weight;
        for (int i = 0; i <= (q8 ? 4 : 8); ++i)
          ASSERT_TRUE(bool(std::getline(arguments, weight, ',')));
        weight.erase(0, weight.find_first_not_of(" \t"));
        weight.erase(weight.find_last_not_of(" \t") + 1);
        const auto definition =
            text.rfind(weight + " = command.parameter ", launch);
        ASSERT_NE(definition, std::string::npos) << weight;
        const auto parameter =
            text.substr(definition, text.find('\n', definition) - definition);
        EXPECT_NE(parameter.find(", \"output.weight\""), std::string::npos)
            << parameter;
      }
    }
  }
}
} // namespace
} // namespace hrx::loom_port
