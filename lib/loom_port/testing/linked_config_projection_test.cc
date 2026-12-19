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
#include "lib/loom_port/testing/qwen3_fixture.h"
#include "lib/loom_port/testing/qwen2_fixture.h"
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
#include <initializer_list>
#include <optional>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include <utility>

namespace {
using namespace hrx::loom_port;
using namespace loom_port_linked_config;

TEST_P(LinkedConfigTest, MatrixAllocationsAndActualRequests) {
  for (int rows : {1, 16, 17, 64, 65, 128, 129, 256, 257, 512}) {
    SCOPED_TRACE(rows);
    auto module = Link(MatrixRoot(rows), MatrixProducts());
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const auto padded = rows <= 16 ? rows : (rows + 63) / 64 * 64;
    // Actual first caller allocation uses the selected query, before dispatch.
    EXPECT_EQ(FirstAllocation(module.get()), padded * 256 * 4) << text;
    const bool counted = rows == 256;
    const std::regex wide(
        R"(kernel\.launch @llm\.platform\.regular_projection\.codec12_m128\[)");
    EXPECT_EQ(std::regex_search(text, wide), counted) << text;
    const std::vector<uint32_t> direct_grid =
        rows > 16 && !counted
            ? std::vector<uint32_t>{4u, uint32_t(padded / 64), 1u}
            : std::vector<uint32_t>{};
    Observe(module.get(), "matrix-t" + std::to_string(rows), rows == 17,
            direct_grid, "proof.root", true, counted);
  }
}

TEST_P(LinkedConfigTest, WideAlignedBulkProjectionReusesWeightAcrossRows) {
  for (int tag : {2, 8, 12}) {
    SCOPED_TRACE(tag);
    const auto wide = "kernel.launch @llm.platform.regular_projection.codec" +
                      std::to_string(tag) + "_m128_n64[";
    for (int rows : {128, 384}) {
      SCOPED_TRACE(rows);
      const auto selected =
          Link(MatrixRoot(rows, 2048, 2048, tag), MatrixProducts());
      ASSERT_NE(selected, nullptr);
      EXPECT_NE(Text(selected.get()).find(wide), std::string::npos);
      Observe(selected.get(), "rectangular-prefill-" + std::to_string(tag),
              true, {32u, uint32_t(rows / 128), 1u});
    }
    for (auto [rows, columns] :
         {std::pair{127, 2048}, std::pair{128, 1984}, std::pair{128, 2112}}) {
      const auto fallback =
          Link(MatrixRoot(rows, columns, 2048, tag), MatrixProducts());
      ASSERT_NE(fallback, nullptr);
      EXPECT_EQ(Text(fallback.get()).find(wide), std::string::npos)
          << rows << " rows, " << columns << " columns";
    }
  }
}

TEST_P(LinkedConfigTest, WideHalfPrefillUsesTunedGeometry) {
  auto matrix = Read(root / "lib/programs/projection/matrix_text.loom");
  const std::string disabled =
      "config.def @llm.platform.projection.m128_block32_prefill = 0 : ";
  const auto pos = matrix.find(disabled);
  ASSERT_NE(pos, std::string::npos);
  matrix.replace(
      pos, disabled.size(),
      "config.def @llm.platform.projection.m128_block32_prefill = 1 : ");
  const auto tuned = SaveVariant(matrix, "wide-half-prefill");
  ASSERT_FALSE(tuned.empty()) << parse_error;

  for (const int tag : {1, 30}) {
    SCOPED_TRACE(tag);
    const std::string launch =
        "kernel.launch @llm.platform.regular_projection.codec" +
        std::to_string(tag);
    for (const auto &[rows, width, columns, use_tuning, rectangular] :
         std::vector<std::tuple<int, int, int, bool, bool>>{
             {512, 2048, 2048, true, true},
             {512, 3072, 3072, true, true},
             {512, 1024, 3072, true, false},
             {512, 2048, 2112, true, true},
             {512, 2048, 1920, true, false},
             {512, 2048, 2048, false, false},
             {256, 2048, 2048, false, true},
             {384, 2048, 2048, true, true},
             {512, 2080, 2048, true, false},
             {512, 2048, 2080, true, false},
             {128, 2048, 2048, true, false}}) {
      SCOPED_TRACE(std::to_string(rows) + "/" + std::to_string(width) + "/" +
                   std::to_string(columns));
      auto products = MatrixProducts();
      if (use_tuning)
        products[2] = tuned;
      const auto module = Link(MatrixRoot(rows, columns, width, tag), products);
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      EXPECT_EQ(text.find(launch + "_m128_n64[") != std::string::npos,
                rectangular);
      EXPECT_EQ(text.find(launch + "_m128["), std::string::npos);
    }
  }
}

TEST_P(LinkedConfigTest, Q6DecodeRowsSelectsAlignedWidths) {
  const auto variant = DecodeRowsVariant();
  ASSERT_FALSE(variant.empty());
  for (int width : {4096, 7680, 8192, 9728, 9984, 10240}) {
    SCOPED_TRACE(width);
    const auto module =
        Link(MatrixRoot(16, 4096, width, 14), MatrixProducts(variant));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_NE(
        text.find("kernel.launch @llm.platform.projection.q6k_decode_tile16["),
        std::string::npos);
    if (width == 9984)
      Observe(module.get(), "q6-decode-width-9984", true);
  }
  for (int width : {256, 3840, 10496, 10752}) {
    SCOPED_TRACE(width);
    auto source = MatrixRoot(16, 4096, width, 14);
    for (const auto &[original, replacement] :
         std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {"group_capacity = 1024", "group_capacity = 2048"},
             {"linear_q6k_q8_1_x4.output_capacity = 256",
              "linear_q6k_q8_1_x4.output_capacity = 4096"}}) {
      const auto position = source.find(original);
      ASSERT_NE(position, std::string::npos);
      source.replace(position, original.size(), replacement);
    }
    const auto module = Link(source, MatrixProducts(variant));
    ASSERT_NE(module, nullptr);
    EXPECT_EQ(
        Text(module.get())
            .find("kernel.launch @llm.platform.projection.q6k_decode_tile16["),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Q6PrefillUsesFullTilesOnSyntheticShape) {
  const auto module = Link(MatrixRoot(128, 3328, 4352, 14), MatrixProducts());
  ASSERT_NE(module, nullptr);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find("kernel.launch @llm.platform.regular_projection.codec14_m128["),
      std::string::npos);
  Observe(module.get(), "q6-prefill-width-4352", true);
}

TEST_P(LinkedConfigTest, Block32PolicyDerivesWidthAndEncodedStride) {
  auto source = MatrixRoot(64, 2432, 2176, 6);
  source.resize(
      source.find("func.decl pure @llm.projection.matrix_output_rows"));
  const auto module = Link(source + R"loom(
template.decl @llm.projection.dense(%A: index, %C: index, %K: index, %N: index, %tag: index, %B: index, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)
command.def public @proof.root() launch(%count: buffer, %input: buffer, %weight: buffer, %output: buffer) {
  %arithmetic = index.constant 2 : index
  %rows = index.constant 64 : index
  %width = index.constant 2176 : index
  %columns = index.constant 2432 : index
  %tag = index.constant 6 : index
  %bytes = index.constant 3638272 : index
  %origin = index.constant 0 : offset
  %table = buffer.view %weight[%origin] : buffer -> view<3638272xi8>
  template.apply<@llm.projection.dense>(%arithmetic, %rows, %width, %columns, %tag, %bytes, %count, %input, %table, %output) : (index, index, index, index, index, index, buffer, buffer, view<3638272xi8>, buffer)
  command.return
}
)loom",
                           MatrixProducts());
  ASSERT_NE(module, nullptr);
  const auto text = Text(module.get());
  EXPECT_NE(text.find("kernel.launch @llm.projection.block32_raw_q5_0["),
            std::string::npos);
  EXPECT_NE(
      text.find("kernel.launch @llm.platform.q5_0_block32_scaled_f16_store["),
      std::string::npos);
  Observe(module.get(), "block32-width-2176", true);
}

TEST_P(LinkedConfigTest, MatrixAlignmentComesFromSelectedProduct) {
  const auto config =
      std::string("config.def @") + kAlignment + " = 128 : index\n";
  const auto variant = MatrixVariant(config);
  ASSERT_FALSE(variant.empty()) << parse_error;
  auto module = Link(MatrixRoot(17), MatrixProducts(variant));
  ASSERT_NE(module, nullptr);
  const auto text = Text(module.get());
  EXPECT_EQ(FirstAllocation(module.get()), 131072) << text;
  Observe(module.get(), "matrix-t17-overaligned", true, {4u, 2u, 1u});
}

TEST_P(LinkedConfigTest, MissingAndInvalidMatrixDefinitionsFail) {
  for (const auto &definition :
       {std::string(),
        std::string("config.def @") + kAlignment + " = 0 : index\n",
        std::string("config.def @") + kAlignment + " = -1 : index\n",
        std::string("config.def @") + kAlignment + " = 513 : index\n",
        std::string("config.def @") + kAlignment + " = 32 : index\n",
        std::string("config.def @") + kAlignment + " = 64.0 : f32\n"}) {
    SCOPED_TRACE(definition);
    const auto variant = MatrixVariant(definition);
    if (!variant.empty()) {
      Link(MatrixRoot(17), MatrixProducts(variant), false);
    } else {
      EXPECT_NE(parse_error.find("llm.platform."), std::string::npos)
          << parse_error;
    }
  }
}

TEST_P(LinkedConfigTest, SelectedMatrixOutputContractIsRequired) {
  constexpr auto *contract =
      "llm.platform.projection.scaled_f16.output_contract";
  // Actual selected leaves still provide a working control after relocation.
  ASSERT_NE(Link(MatrixRoot(17), MatrixProducts()), nullptr);
  for (const auto &definition :
       {std::string(),
        std::string(
            "template.def<@llm.platform.projection.scaled_f16.output_contract> "
            "@llm_gfx11_scaled_f16_output_contract(%rows:index,%columns:index) "
            "where [eq(%rows, 0)] { template.return }\n")}) {
    SCOPED_TRACE(definition);
    const auto variant = MatrixContractVariant(definition);
    ASSERT_FALSE(variant.empty()) << parse_error;
    Link(MatrixRoot(17), MatrixProducts(variant), false, contract);
  }
}

TEST_P(LinkedConfigTest, SelectedMatrixTileLegalityRemainsStrict) {
  // Encoded extents are independently correct for each width. Generic
  // preparation accepting 32 rows does not make the selected leaf legal.
  for (const int columns : {64, 256}) {
    auto module = Link(MatrixRoot(17, columns), MatrixProducts());
    ASSERT_NE(module, nullptr);
    EXPECT_EQ(FirstAllocation(module.get()), 64 * columns * 4);
    Observe(module.get(), "matrix-t17-n" + std::to_string(columns), false,
            {uint32_t(columns / 64), 1u, 1u});
  }
  const auto row_variant = MatrixVariant(std::string("config.def @") +
                                         kAlignment + " = 32 : index\n");
  ASSERT_FALSE(row_variant.empty()) << parse_error;
  Link(MatrixRoot(17), MatrixProducts(row_variant), false);
}

TEST_P(LinkedConfigTest, RegularMatrixUsesTiledProjectionForTails) {
  for (const auto &[width, columns, tag] :
       {std::array{288, 288, 8}, std::array{288, 768, 8},
        std::array{768, 288, 8}, std::array{288, 2112, 8},
        std::array{288, 272, 8}, std::array{288, 300, 8},
        std::array{4096, 2880, 12}, std::array{32, 17, 8}, std::array{32, 1, 2},
        std::array{288, 511, 2}, std::array{288, 511, 8},
        std::array{256, 63, 13}, std::array{768, 511, 13},
        std::array{256, 127, 23}, std::array{768, 255, 23},
        std::array{768, 511, 23}}) {
    SCOPED_TRACE(std::to_string(width) + "x" + std::to_string(columns));
    auto module = Link(MatrixRoot(17, columns, width, tag), MatrixProducts());
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_NE(text.find("kernel.launch @llm.platform.regular_projection.codec" +
                        std::to_string(tag) + "["),
              std::string::npos);
    EXPECT_EQ(FirstAllocation(module.get()), 64 * columns * 4);
    Observe(module.get(),
            "matrix-t17-k" + std::to_string(width) + "-n" +
                std::to_string(columns),
            false, {static_cast<uint32_t>((columns + 63) / 64), 1u, 1u});
  }
}

TEST_P(LinkedConfigTest, LowBitPrefillUsesSharedTiledProjection) {
  for (int tag : {10, 11, 16, 17, 18, 19, 21, 22, 29, 42}) {
    SCOPED_TRACE(tag);
    const auto module =
        Link(MatrixRoot(17, 65, tag == 42 ? 192 : 768, tag), MatrixProducts());
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const char *codec = tag == 11                ? "codec11"
                        : tag == 16 || tag == 17 ? "codec_iq2"
                        : tag == 21              ? "codec21"
                        : tag == 22              ? "codec22"
                                                 : "codec_lowbit";
    EXPECT_NE(text.find(std::string(
                            "kernel.launch @llm.platform.regular_projection.") +
                        codec + "["),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.projection.prepare_scaled_f16["),
              std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @nm.copy"), std::string::npos);
    EXPECT_EQ(FirstAllocation(module.get()), 64u * 65u * 4u);
  }
}

TEST_P(LinkedConfigTest, MixedQkvMatrixFallbackSharesOnlyCanonicalPackets) {
  for (const int rows : {1, 17}) {
    SCOPED_TRACE(rows);
    auto module =
        Link(MatrixCompositionRoot(rows, false, true), MatrixProducts());
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const std::string pack =
        "kernel.launch @ggml_quantize_q8_1_x4_counted_f32[";
    const auto first = text.find(pack);
    ASSERT_NE(first, std::string::npos);
    EXPECT_EQ(text.find(pack, first + pack.size()), std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @llm.projection.prepare_scaled_f16[") !=
                  std::string::npos,
              rows == 17);
    Observe(module.get(), "mixed-qkv-t" + std::to_string(rows), false);
  }
}

TEST_P(LinkedConfigTest, SharedMatrixRouteBoundaryPreservesPreparationReuse) {
  for (const bool gated : {false, true})
    for (const int rows : {16, 17}) {
      SCOPED_TRACE(gated);
      SCOPED_TRACE(rows);
      auto products = MatrixProducts();
      if (gated) {
        products.push_back(Fragment("lib/programs/ffn", "gate_up"));
        products.push_back(Fragment("lib/programs/ffn", "matrix_gate_up"));
      }
      auto module = Link(MatrixCompositionRoot(rows, gated), products);
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const auto count = [&](const std::string &needle) {
        size_t result = 0;
        for (size_t pos = 0;
             (pos = text.find(needle, pos)) != std::string::npos;
             pos += needle.size())
          ++result;
        return result;
      };
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_scaled_f16["),
                rows == 17 ? 1u : 0u);
      EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_counted_f32["),
                rows == 16 && !gated ? 1u : 0u);
      EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_f32["), 0u);
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_f32_prefix["), 0u);
      EXPECT_EQ(
          count("kernel.launch @llm.platform.projection.pack_split_q8_pair["),
          rows == 16 && gated ? 1u : 0u);
      EXPECT_EQ(
          count("kernel.launch @llm.platform.projection.split_q8_gate_up["),
          rows == 16 && gated ? 1u : 0u);
      EXPECT_EQ(
          count("kernel.launch @llm.platform.regular_projection.codec12["),
          rows == 17 && !gated ? 3u : 0u);
      EXPECT_EQ(count("kernel.launch @llm.platform.q4k_scaled_f16_swiglu["),
                0u);
      EXPECT_EQ(count("kernel.launch @llm.platform.paired_projection["),
                rows == 17 && gated ? 1u : 0u);
      Observe(module.get(),
              std::string(gated ? "gated-t" : "qkv-t") + std::to_string(rows),
              false);
    }
}

TEST_P(LinkedConfigTest, BulkQkvPreservesQ8PolicyAndSelectsBlockedRows) {
  for (const int profile : {0, 1})
    for (const int rows : {1, 16, 17, 64, 128}) {
      SCOPED_TRACE(profile);
      SCOPED_TRACE(rows);
      auto source = MatrixCompositionRoot(rows, false);
      const auto replace = [&](const std::string &from, const std::string &to) {
        for (size_t position = 0;
             (position = source.find(from, position)) != std::string::npos;
             position += to.size())
          source.replace(position, from.size(), to);
      };
      replace("@llm.projection.matrix_qkv", "@llm.projection.policy_qkv");
      replace("(%T:index,%K:index", "(%P:index,%T:index,%K:index");
      replace("(%T,%K,%N,%N", "(%P,%T,%K,%N,%N");
      replace(
          "):(index,index,index,index,index,index,index,index,index,index,buffer",
          "):(index,index,index,index,index,index,index,index,index,index,index,buffer");
      replace("%T = index.constant", "%P = index.constant " +
                                         std::to_string(profile) +
                                         " : index\n%T = index.constant");
      auto module = Link(source, MatrixProducts());
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const auto count = [&](const std::string &needle) {
        size_t result = 0;
        for (size_t position = 0;
             (position = text.find(needle, position)) != std::string::npos;
             position += needle.size())
          ++result;
        return result;
      };
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_scaled_f16["), 0u);
      EXPECT_EQ(count("kernel.launch @llm.projection.q8_bulk_p" +
                      std::to_string(profile) + "_q12["),
                rows > 16 ? 3u : 0u);
      Observe(module.get(),
              "q8-bulk-qkv-p" + std::to_string(profile) + "-t" +
                  std::to_string(rows),
              false);
    }
}

TEST_P(LinkedConfigTest, CheckedSwiGLUPrefillUsesSameGateAcrossQwenFamilies) {
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  auto qwen = hrx::loom_port::testing::qwen2::ModelFacts(1536, 1, 8960);
  auto vision = qwen;
  vision.family = "qwen2vl";
  vision.vision_language.emplace();
  vision.vision_language->rope_sections = {16, 16, 16, 16};
  vision.vision_language->interleaved_rope = false;

  for (const auto &descriptor : {qwen, vision}) {
    SCOPED_TRACE(descriptor.family);
    const auto *architecture = SelectArchitecture(descriptor.family);
    ASSERT_NE(architecture, nullptr);
    std::string error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {512, 2048}, &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, 512))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(
        text.find(
            "kernel.launch @llm.platform.paired_projection.donor_m256_swiglu_f16["),
        std::string::npos);
    EXPECT_NE(
        text.find("kernel.launch @llm.platform.paired_projection.donor_m256["),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Qwen3P256K2560UsesQualifiedQ6Donor) {
  auto descriptor =
      hrx::loom_port::testing::Qwen3ModelFacts(2560, 1, true, 32, 8, 9728);
  for (const auto &[platform_name, capacity, expected] :
       std::vector<std::tuple<const char *, uint64_t, bool>>{
           {"amdgpu:gfx1151", 512, true},
           {"amdgpu:gfx1151", 128, false},
           {"amdgpu:gfx11-generic", 512, false},
       }) {
    SCOPED_TRACE(std::string(platform_name) + "/" + std::to_string(capacity));
    const auto *architecture = SelectArchitecture(descriptor.family);
    const auto *platform = SelectPlatform(platform_name);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    std::string error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {capacity, 2048},
                                    &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, capacity))
        << error;
    Module module(raw, loomc_module_release);
    const bool selected =
        Text(module.get())
            .find("kernel.launch @llm.platform.q6k_donor_m256[") !=
        std::string::npos;
    EXPECT_EQ(selected, expected);
  }
}

TEST_P(LinkedConfigTest, Q1DecodePacksAtBothNormsAndFusesQkv) {
  auto descriptor =
      hrx::loom_port::testing::Qwen3ModelFacts(1024, 1, true, 16, 2, 3072);
  for (auto &binding : descriptor.layers[0].tensors) {
    auto &tensor = binding.tensor;
    if (tensor.rank != 2)
      continue;
    tensor.storage_type = 41;
    ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
        tensor.storage_type, tensor.normalized_extents[0],
        tensor.normalized_extents[1], &tensor.byte_size));
  }
  const auto *architecture = SelectArchitecture(descriptor.family);
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(architecture, nullptr);
  ASSERT_NE(platform, nullptr);
  std::string error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {128, 2048}, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkNumericalProducts(context.get(), workspace.get(),
                                    root.string(), facts.source, *architecture,
                                    *platform, &raw, &error, false, nullptr,
                                    nullptr, facts.runtime_pool_defaults, 128))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  for (const std::string launch : {
           "kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_singleton[",
           "kernel.launch @llm.projection.q1_0_qkv_decode[",
           "kernel.launch @llm.rmsnorm.post_add_canonical_q8[",
           "kernel.launch @llm.projection.q1_0_swiglu_decode[",
       }) {
    const auto position = text.find(launch);
    ASSERT_NE(position, std::string::npos) << launch;
    EXPECT_EQ(text.find(launch, position + 1), std::string::npos) << launch;
  }
}

TEST_P(LinkedConfigTest, P256K2048UsesQualifiedQ4Donors) {
  auto descriptor =
      hrx::loom_port::testing::Qwen3ModelFacts(2048, 1, true, 16, 2, 4096);
  for (const auto &[platform_name, capacity, expected] :
       std::vector<std::tuple<const char *, uint64_t, bool>>{
           {"amdgpu:gfx1151", 512, true},
           {"amdgpu:gfx1151", 128, false},
           {"amdgpu:gfx11-generic", 512, false},
       }) {
    SCOPED_TRACE(std::string(platform_name) + "/" + std::to_string(capacity));
    const auto *architecture = SelectArchitecture(descriptor.family);
    const auto *platform = SelectPlatform(platform_name);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    std::string error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {capacity, 2048},
                                    &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, capacity))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q4k_donor_m256[") !=
                  std::string::npos,
              expected);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.paired_projection.donor_m256[") !=
            std::string::npos,
        expected);
  }
}

TEST_P(LinkedConfigTest, CanonicalSingletonStagesAlignedSyntheticProjection) {
  const auto source = R"loom(
config.def @ggml.linear_q8_0_q8_1_x4.token_capacity = 1 : index
config.def @ggml.linear_q8_0_q8_1_x4.output_capacity = 3328 : index
kernel.decl @llm.rmsnorm.pack_canonical_q8_1_x4_singleton(%K: index) launch(%width: index, %epsilon: f32, %count: buffer, %input: buffer, %gamma: buffer, %packed: buffer)
kernel.decl @ggml_linear_q8_0_q8_1_x4(%T: index, %K: index, %N: index) launch(%rows: index, %width: index, %columns: index, %packed: buffer, %weight: buffer, %output: buffer)
command.def public @proof.root() launch(%count: buffer, %input: buffer, %gamma: buffer, %weight: buffer, %output: buffer) {
  %one = index.constant 1 : index
  %width = index.constant 896 : index
  %columns = index.constant 3328 : index
  %groups = index.constant 7 : index
  %packet = index.constant 144 : offset
  %bytes = index.scale %groups, %packet : index, offset -> offset
  %packed = buffer.alloca<global> align(256) %bytes : buffer
  %epsilon = scalar.constant 0.000001 : f32
  kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_singleton[%width](%width, %epsilon, %count, %input, %gamma, %packed) : [index](index, f32, buffer, buffer, buffer, buffer)
  kernel.launch @ggml_linear_q8_0_q8_1_x4[%one, %width, %columns](%one, %width, %columns, %packed, %weight, %output) : [index, index, index](index, index, index, buffer, buffer, buffer)
  command.return
}
)loom";
  auto module =
      Link(source, {
                       Fragment("lib/architectures/gemma3", "implementation"),
                       Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
                   });
  ASSERT_TRUE(module);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find("kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_singleton"),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @ggml_linear_q8_0_q8_1_x4"),
            std::string::npos);
  EXPECT_EQ(text.find("kernel.launch @ggml_quantize_q8_1_x4"),
            std::string::npos);
}

TEST_P(LinkedConfigTest, Q8ScaledM256UsesSharedTileGeometry) {
  auto product = Read(root / "lib/programs/projection/matrix_text.loom");
  const std::string disabled =
      "config.def @llm.platform.projection.m256 = 0 : ";
  const auto position = product.find(disabled);
  ASSERT_NE(position, std::string::npos);
  product.replace(position, disabled.size(),
                  "config.def @llm.platform.projection.m256 = 1 : ");
  const auto enabled = SaveVariant(product, "q8-scaled-m256-tiled");
  ASSERT_FALSE(enabled.empty()) << parse_error;
  for (const auto &[rows, width, columns, tuned, tiled] :
       std::vector<std::tuple<int, int, int, bool, bool>>{
           {256, 768, 384, true, true},
           {512, 768, 384, true, true},
           {256, 1024, 384, true, true},
           {256, 640, 384, true, false},
           {256, 768, 320, true, false},
           {128, 768, 384, true, false},
           {256, 768, 384, false, false}}) {
    SCOPED_TRACE(std::to_string(rows) + "/" + std::to_string(width) + "/" +
                 std::to_string(columns) + "/" + std::to_string(tuned));
    auto products = MatrixProducts();
    if (tuned)
      products[2] = enabled;
    const auto module = Link(MatrixRoot(rows, columns, width, 8), products);
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q8_scaled_m256[") !=
                  std::string::npos,
              tiled);
    if (tiled) {
      EXPECT_NE(
          text.find(
              "kernel.launch @llm.projection.prepare_scaled_f16_vector4["),
          std::string::npos);
      EXPECT_NE(
          text.find("kernel.launch @llm.platform.regular_projection.codec8["),
          std::string::npos);
    }
    EXPECT_EQ(text.find("nm.copy"), std::string::npos);
  }
}

TEST_P(LinkedConfigTest, DeepQ6UsesCooperativePanelsForSmallGrids) {
  auto product = Read(root / "lib/programs/projection/matrix_text.loom");
  const std::string disabled =
      "config.def @llm.platform.projection.m256 = 0 : ";
  const auto position = product.find(disabled);
  ASSERT_NE(position, std::string::npos);
  product.replace(position, disabled.size(),
                  "config.def @llm.platform.projection.m256 = 1 : ");
  const auto enabled = SaveVariant(product, "deep-q6-cooperative");
  ASSERT_FALSE(enabled.empty()) << parse_error;
  for (const auto &[width, columns, tuned, cooperative] :
       std::vector<std::tuple<int, int, bool, bool>>{
           {4352, 384, true, true},
           {8192, 512, true, true},
           {8192, 640, true, false},
           {3840, 384, true, false},
           {4352, 384, false, false}}) {
    SCOPED_TRACE(std::to_string(width) + "/" + std::to_string(columns) + "/" +
                 std::to_string(tuned));
    auto products = MatrixProducts();
    if (tuned)
      products[2] = enabled;
    auto module = Link(MatrixRoot(512, columns, width, 14), products);
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q6k_cooperative_m128[") !=
                  std::string::npos,
              cooperative);
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q6k_donor_m256[") !=
                  std::string::npos,
              tuned && !cooperative);
    EXPECT_NE(
        text.find("kernel.launch @llm.platform.regular_projection.codec14["),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, ShortQuantizedPrefillUsesQualifiedDoubleBuffering) {
  auto projection = Read(
      root / "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
  const std::string disabled =
      "config.def @llm.platform.projection.short_f16_panel_enabled = 0 : ";
  const auto position = projection.find(disabled);
  ASSERT_NE(position, std::string::npos);
  projection.replace(
      position, disabled.size(),
      "config.def @llm.platform.projection.short_f16_panel_enabled = 1 : ");
  const auto enabled = SaveVariant(projection, "short-f16-panel");
  ASSERT_FALSE(enabled.empty()) << parse_error;
  for (const auto &[rows, width, columns, tag, expected] :
       std::vector<std::tuple<int, int, int, int, bool>>{
           {128, 1536, 2304, 2, true},
           {128, 1536, 2304, 8, true},
           {128, 1536, 2304, 12, true},
           {128, 1536, 2304, 13, true},
           {64, 2048, 2048, 13, false},
           {128, 2048, 1024, 13, false},
           {128, 2048, 4096, 13, false},
           {128, 512, 2048, 13, false}}) {
    SCOPED_TRACE(std::to_string(rows) + "/" + std::to_string(width) + "/" +
                 std::to_string(columns) + "/" + std::to_string(tag));
    auto module =
        Link(MatrixRoot(rows, columns, width, tag), MatrixProducts(enabled));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.projection.short_f16_panel_" +
                  std::to_string(tag) + "[") != std::string::npos,
        expected);
  }
}

TEST_P(LinkedConfigTest, Q4M256SupportsHalfOutputTiles) {
  auto product = Read(root / "lib/programs/projection/matrix_text.loom");
  const std::string disabled =
      "config.def @llm.platform.projection.donor_q4_prefill_shapes = 0 : ";
  const auto position = product.find(disabled);
  ASSERT_NE(position, std::string::npos);
  product.replace(
      position, disabled.size(),
      "config.def @llm.platform.projection.donor_q4_prefill_shapes = 1 : ");
  const std::string disabled_m256 =
      "config.def @llm.platform.projection.m256 = 0 : ";
  const auto m256_position = product.find(disabled_m256);
  ASSERT_NE(m256_position, std::string::npos);
  product.replace(m256_position, disabled_m256.size(),
                  "config.def @llm.platform.projection.m256 = 1 : ");
  const auto variant = SaveVariant(product, "q4-m256-half-output-tiles");
  ASSERT_FALSE(variant.empty()) << parse_error;
  auto products = MatrixProducts();
  products[2] = variant;
  for (const auto &[columns, donor] : std::vector<std::pair<int, bool>>{
           {2112, true}, {2880, true}, {2881, false}, {4096, true}}) {
    SCOPED_TRACE(columns);
    for (const auto residual : {false, true}) {
      // The public residual template requires a four-column alignment.
      if (residual && !donor)
        continue;
      SCOPED_TRACE(residual);
      auto module =
          Link(MatrixRoot(512, columns, 4096, 12, residual), products);
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const auto *launch =
          residual ? "kernel.launch @llm.platform.q4k_donor_m256_residual["
                   : "kernel.launch @llm.platform.q4k_donor_m256[";
      EXPECT_EQ(text.find(launch) != std::string::npos,
                donor && columns % 128 == 0);
      EXPECT_EQ(text.find("kernel.launch @llm.platform.q4k_donor_m256_tail[") !=
                    std::string::npos,
                columns % 128 == 64);
      EXPECT_EQ(text.find("nm.copy"), std::string::npos);
      if (donor) {
        const auto *stage = "kernel.launch @llm.projection.prepare_scaled_f16";
        const auto first = text.find(stage);
        ASSERT_NE(first, std::string::npos);
        EXPECT_EQ(text.find(stage, first + 1), std::string::npos);
      } else {
        EXPECT_NE(
            text.find(
                "kernel.launch @llm.platform.regular_projection.codec12["),
            std::string::npos);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
