// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/linked_config_test_support.h"

#include "lib/loom_port/configuration.h"
#include <cmath>
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "lib/loom_port/testing/gemma4_fixture.h"
#include "lib/loom_port/testing/gemma3_fixture.h"
#include "lib/loom_port/testing/publication_fixture.h"
#include "loomc/artifact.h"
#include "loomc/compile.h"
#include "loomc/context.h"
#include "loomc/interop.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loomc/module.h"
#include "loomc/module_config.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd/program.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <set>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

namespace {
using namespace hrx::loom_port;
using namespace loom_port_linked_config;

TEST_P(LinkedConfigTest, LlamaAndGemmaBucketsReduceActualEmbeddingRows) {
  for (const auto &descriptor :
       {hrx::loom_port::testing::LlamaModelFacts(),
        hrx::loom_port::testing::gemma3::ModelFacts()}) {
    for (uint32_t rows : {2u, 4u, 16u, 64u}) {
      SCOPED_TRACE(descriptor.family);
      SCOPED_TRACE(rows);
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {128, 1024},
                                      &facts, &error))
          << error;
      facts.source += hrx::loom_port::testing::StopFacts({});
      const auto root = "generated." + descriptor.family + "_t" +
                        std::to_string(rows) + "_epoch";
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      CheckExecutionRows(module.get(), rows);
    }
  }
}

TEST_P(LinkedConfigTest, Gemma4RoutedAndLayerInputCodecs) {
  for (const uint32_t tag : {2u, 7u, 8u, 20u, 23u}) {
    SCOPED_TRACE(tag);
    const bool routed = tag == 2 || tag == 7 || tag == 8;
    auto catalog = routed ? hrx::loom_port::testing::Gemma4Catalog()
                          : hrx::loom_port::testing::Gemma4LayerInputCatalog();
    uint64_t offset = 4096;
    for (auto &tensor : catalog.tensors) {
      if (routed && tensor.name == "blk.0.ffn_gate_up_exps.weight")
        tensor.storage_type = tag == 7 ? 13 : tag;
      if (routed && tensor.name == "blk.0.ffn_down_exps.weight")
        tensor.storage_type = tag;
      if (tag == 2 && tensor.name == "blk.0.ffn_down.weight")
        tensor.storage_type = tag;
      if (!routed && tensor.name == "per_layer_token_embd.weight")
        tensor.storage_type = tag;
      ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
          tensor.storage_type, tensor.normalized_extents[0],
          tensor.normalized_extents[1] * tensor.normalized_extents[2],
          &tensor.byte_size));
      tensor.absolute_offset = offset;
      offset += (tensor.byte_size + 31) / 32 * 32;
    }
    catalog.file_size = offset;
    hrx::model::ModelDescriptor model;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &model, &error))
        << error;
    ASSERT_TRUE(SelectArchitecture("gemma4")->source_facts_reader(
        nullptr, catalog.file_size, &model, &error))
        << error;
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment("lib/architectures/gemma4", "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts("gemma4", *platform))
      products.push_back(Product(provider));
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(model, "fixture", {17, 1088}, &facts, &error))
        << error;
    const auto module = Link(facts.source + (routed ? R"loom(
command.decl @loom_port.gemma4.ffn(%layer: index, %C: index) launch(%parameters: buffer, %residual: buffer, %count: buffer)
command.def public @proof.root() launch(%parameters: buffer, %residual: buffer, %count: buffer) {
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %prefill = index.constant 17 : index
  command.launch @loom_port.gemma4.ffn[%zero, %one](%parameters, %residual, %count) : [index, index](buffer, buffer, buffer)
  command.launch @loom_port.gemma4.ffn[%zero, %prefill](%parameters, %residual, %count) : [index, index](buffer, buffer, buffer)
  command.return
}
)loom"
                                                    : R"loom(
command.decl @loom_port.gemma4.ple_prepare(%C: index, %origin: offset) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %count: buffer, %ids: buffer, %ple: buffer)
command.def public @proof.root() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %count: buffer, %ids: buffer, %ple: buffer) {
  %rows = index.constant 17 : index
  %origin = index.constant 0 : offset
  command.launch @loom_port.gemma4.ple_prepare[%rows, %origin](%parameters, %residual, %epoch, %count, %ids, %ple) : [index, offset](buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}
)loom"),
                             products);
    ASSERT_TRUE(module);
    const char *launch = tag == 2   ? "llm.projection.block32_raw_q4_0"
                         : tag == 7 ? "gemma4_expert_down_q5_small"
                         : tag == 8 ? "gemma4_expert_geglu_small"
                                    : "llm.embedding.ordinary_f32_kernel";
    EXPECT_NE(Text(module.get()).find(std::string("kernel.launch @") + launch),
              std::string::npos);
  }
}

TEST_P(LinkedConfigTest, PairedSoftmaxRouterRespectsGeometryAndProfile) {
  const char *directory = "lib/architectures/gemma4";
  auto product = Read(root / directory / "implementation_text.loom");
  const std::string disabled =
      "config.def @llm.platform.routing.paired_softmax_prefill = 0 : ";
  const auto position = product.find(disabled);
  ASSERT_NE(position, std::string::npos);
  product.replace(
      position, disabled.size(),
      "config.def @llm.platform.routing.paired_softmax_prefill = 1 : ");
  const auto enabled = SaveVariant(product, "paired-softmax-prefill");
  ASSERT_FALSE(enabled.empty()) << parse_error;
  for (const auto &[rows, width, policy, paired] :
       std::vector<std::tuple<int, int, bool, bool>>{
           {512, 2560, true, true},
           {512, 2816, true, true},
           {512, 3328, true, false},
           {1, 2816, true, false},
           {512, 2816, false, false}}) {
    SCOPED_TRACE(std::to_string(rows) + "/" + std::to_string(width) + "/" +
                 std::to_string(policy));
    const auto source = std::string(R"loom(
template.decl @llm.routing.softmax_launch(%tokens: index, %experts: index, %width: index, %top: index, %input: buffer, %router: view<[%experts]x[%width]xf32>, %count: buffer, %ids: buffer, %weights: buffer)
command.def public @proof.root() launch(%input: buffer, %weight: buffer, %count: buffer, %ids: buffer, %weights: buffer) {
  %rows = index.constant )loom") +
                        std::to_string(rows) + R"loom( : index
  %width = index.constant )loom" +
                        std::to_string(width) + R"loom( : index
  %experts = index.constant 128 : index
  %top = index.constant 8 : index
  %zero = index.constant 0 : offset
  %router = buffer.view %weight[%zero] : buffer -> view<[%experts]x[%width]xf32>
  template.apply<@llm.routing.softmax_launch>(%rows, %experts, %width, %top, %input, %router, %count, %ids, %weights) : (index, index, index, index, buffer, view<[%experts]x[%width]xf32>, buffer, buffer, buffer)
  command.return
}
)loom";
    const auto module =
        Link(source, {policy ? enabled : Fragment(directory, "implementation"),
                      Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
    ASSERT_TRUE(module);
    const auto ir = Text(module.get());
    EXPECT_EQ(ir.find("kernel.launch @llm.routing.softmax_top8_pair[") !=
                  std::string::npos,
              paired);
    EXPECT_EQ(ir.find("kernel.launch @llm.routing.softmax_topk[") !=
                  std::string::npos,
              !paired);
  }
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
