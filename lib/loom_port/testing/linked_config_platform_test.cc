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

TEST_P(LinkedConfigTest, PreservesEncodingReferencesAboveUint16) {
  std::string source = "func.def @ordinary_values() {\n";
  for (uint32_t i = 0; i <= UINT16_MAX; ++i) {
    source += "  %v" + std::to_string(i) + " = index.constant 1 : index\n";
  }
  source += R"loom(
  func.return
}
func.def public @encoded_view(%storage: buffer, %width: index) -> (f32) {
  %zero = index.constant 0 : offset
  %layout = encoding.layout.strided [%width, 1] : encoding<layout>
  %view = buffer.view %storage[%zero] : buffer -> view<2x4xf32, %layout>
  %value = view.load %view[1, 2] : view<2x4xf32, %layout> -> f32
  func.return %value : f32
}
)loom";
  const auto path = SaveVariant(source, "large-scoped-encoding");
  ASSERT_FALSE(path.empty()) << parse_error;
  loomc_module_t *raw = nullptr;
  std::string error;
  ASSERT_TRUE(hrx::loom::ReadLinkProduct(context.get(), workspace.get(), path,
                                         &raw, &error, nullptr, nullptr))
      << error;
  Module reloaded(raw, loomc_module_release);
  const auto text = Text(reloaded.get());
  EXPECT_NE(text.find("view<2x4xf32, %layout>"), std::string::npos);
}

TEST_P(LinkedConfigTest, ProductionPlatformProductsRejectEmptyAndDuplicates) {
  const auto *arch = SelectArchitecture("qwen3");
  const auto *actual_platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(arch, nullptr);
  ASSERT_NE(actual_platform, nullptr);
  ASSERT_EQ(actual_platform->products.size(), 7u);
  auto expect_failure = [&](const PlatformProfile &platform,
                            const char *message) {
    loomc_module_t *out = nullptr;
    std::string error;
    EXPECT_FALSE(LinkNumericalProducts(context.get(), workspace.get(),
                                       root.string(), "", *arch, platform, &out,
                                       &error));
    EXPECT_EQ(out, nullptr);
    EXPECT_NE(error.find(message), std::string::npos) << error;
  };
  auto platform = *actual_platform;
  platform.products.push_back(platform.products.back());
  expect_failure(platform, "duplicate platform product");
  platform = *actual_platform;
  platform.products.push_back(nullptr);
  expect_failure(platform, "empty platform product");
  platform = *actual_platform;
  platform.mma_product = nullptr;
  expect_failure(platform, "platform MMA ABI and provider product disagree");
  platform = *actual_platform;
  platform.isa.mma = MmaAbi::kNone;
  expect_failure(platform, "platform MMA ABI and provider product disagree");
  platform = *actual_platform;
  platform.isa.mma = MmaAbi::kWmmaGfx12;
  expect_failure(platform, "platform MMA ABI has no matching provider product");
}

TEST_P(LinkedConfigTest, ConflictingDefinitionFailsNativeLink) {
  const auto source = MatrixRoot(17) + std::string("config.def @") +
                      kAlignment + " = 128 : index\n";
  loomc_module_t *raw = nullptr;
  std::string error;
  const auto success = LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), source, MatrixProducts(), {"proof.root"},
      true, &raw, &error);
  Module module(raw, loomc_module_release);
  EXPECT_FALSE(success);
  EXPECT_EQ(raw, nullptr);
  EXPECT_NE(error.find(kAlignment), std::string::npos) << error;
  EXPECT_NE(error.find("incompatible contract field 'value'"),
            std::string::npos)
      << error;
}

TEST_P(LinkedConfigTest, CanonicalSharedRootNeedsNoMatrixOrAttentionFacts) {
  auto source = MatrixRoot(1);
  source.resize(
      source.find("func.decl pure @llm.projection.matrix_output_rows"));
  source +=
      "template.decl @llm.projection.pack_input(%policy:index,%rows:index,%capacity:index,%K:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer)\n"
      "command.def public @proof.root() launch(%count:buffer,%input:buffer,%output:buffer) {\n"
      "%one = index.constant 1 : index\n%zero = index.constant 0 : index\n"
      "%K = index.constant 256 : index\n%origin = index.constant 0 : offset\n"
      "%dynamic = scalar.constant -1 : i32\n"
      "template.apply<@llm.projection.pack_input>(%one,%one,%one,%K,%zero,%dynamic,%origin,%count,%input,%output):(index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
      "command.return\n}\n";
  auto module =
      Link(source, {Fragment("lib/programs/projection", "packed"),
                    Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  Observe(module.get(), "sparse-canonical", false);
}

TEST_P(LinkedConfigTest, ProviderAndModuleSerializationParity) {
  for (const bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    format_override = bytecode;
    auto module = Link(MatrixRoot(17), MatrixProducts());
    ASSERT_NE(module, nullptr);
    EXPECT_EQ(FirstAllocation(module.get()), 64 * 256 * 4);
    Observe(module.get(), "format-parity", true, {4u, 1u, 1u}, "proof.root",
            false);

    auto products = H128Products(false);
    auto adapter =
        SaveVariant(Read(root / "lib/programs/decoder/attention_gqa2.loom"),
                    "format-parity-incomplete-provider");
    ASSERT_FALSE(adapter.empty());
    products.push_back(adapter);
    Link(H128Root(128, 16, 8), products, false,
         "llm.platform.attention.h128_gqa2_rows");
  }
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
