// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/linked_config_test_support.h"

#include "lib/loom_port/configuration.h"
#include <cmath>
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "tools/model/testing/smollm3_fixture.h"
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

TEST_P(LinkedConfigTest, AttentionActualDenseAndSpanRequests) {
  for (int rows : {1, 17, 128})
    for (bool spans : {false, true}) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(spans);
      auto module = Link(AttentionRoot(rows, spans), AttentionProducts());
      ASSERT_NE(module, nullptr);
      Observe(module.get(),
              std::string(spans ? "span-t" : "dense-t") + std::to_string(rows),
              rows == 17, {uint32_t((rows + 15) / 16), 8u, 1u});
    }
}

TEST_P(LinkedConfigTest, H128OperationSelectsGqa2AndKeepsRawAndGroupFallbacks) {
  const std::string generic = "kernel.launch @llm.decoder.attention_rows_h128[";
  const std::string wave =
      "kernel.launch @llm.platform.attention.h128_gqa2_rows[";
  const std::string paired =
      "kernel.launch @llm.platform.attention.h128_gqa2_rows_pair[";
  for (const int rows : {1, 2, 3, 63, 64, 127, 128, 512})
    for (const auto heads : {std::pair<int, int>{8, 8},
                             {16, 8},
                             {32, 8},
                             {28, 4},
                             {32, 4},
                             {2, 1},
                             {128, 64},
                             {65, 65}})
      for (const bool selected : {false, true}) {
        SCOPED_TRACE(std::to_string(rows) + "/" + std::to_string(heads.first) +
                     "/" + std::to_string(heads.second) +
                     (selected ? "/selected" : "/raw"));
        auto module = Link(H128Root(rows, heads.first, heads.second),
                           H128Products(selected));
        ASSERT_NE(module, nullptr);
        const auto text = Text(module.get());
        const bool gqa2 = selected && heads.first == 2 * heads.second;
        const bool gqa2_prefill = gqa2 && rows >= 17;
        const bool gqa2_donor = gqa2_prefill && rows % 16 == 0;
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa2[") !=
                std::string::npos,
            gqa2_donor);
        const bool gqa1_prefill = selected && rows >= 17 &&
                                  heads.first == heads.second &&
                                  heads.second <= 64;
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa1_precise_bulk[") !=
                std::string::npos,
            gqa1_prefill);
        const bool gqa4_prefill = selected && rows >= 17 &&
                                  heads.first == 4 * heads.second &&
                                  heads.first <= 128 && heads.second <= 32;
        EXPECT_EQ(
            text.find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_precise_bulk[") !=
                std::string::npos,
            gqa4_prefill);
        const bool gqa7_or_8_prefill = selected && rows >= 17 &&
                                       (heads.first == 7 * heads.second ||
                                        heads.first == 8 * heads.second);
        const bool shared_flash2 = (gqa4_prefill || gqa7_or_8_prefill) &&
                                   rows >= 64 && rows % 16 == 0 &&
                                   heads.second >= 4 && heads.second <= 8;
        const bool residual_flash2 =
            (gqa1_prefill || (gqa4_prefill && !shared_flash2)) && rows >= 64 &&
            rows % 16 == 0;
        for (const int ratio : {4, 7, 8}) {
          const std::string flash2 =
              "kernel.launch @llm.platform.attention.flash2_h128_gqa" +
              std::to_string(ratio) + "[";
          EXPECT_EQ(text.find(flash2) != std::string::npos,
                    shared_flash2 && heads.first == ratio * heads.second);
        }
        for (const int ratio : {1, 4}) {
          const auto kernel =
              "kernel.launch @llm.platform.attention.flash2_h128_residual_gqa" +
              std::to_string(ratio) + "[";
          EXPECT_EQ(text.find(kernel) != std::string::npos,
                    residual_flash2 && heads.first == ratio * heads.second);
        }
        const bool native_gqa2 = gqa2 && heads.first == 16 && heads.second == 8;
        const bool native_singleton =
            selected && rows == 1 && (!gqa2 || native_gqa2);
        const std::string native =
            "kernel.launch @llm.platform.attention.native_partition_h128[";
        const std::string native_combine =
            "kernel.launch @llm.platform.attention.combine_decode_state[";
        EXPECT_NE(
            text.find(native_singleton
                          ? native
                          : (gqa2 ? (rows > 1 ? paired : wave) : generic)),
            std::string::npos);
        EXPECT_EQ(text.find(gqa2 || native_singleton ? generic : wave),
                  std::string::npos);
        EXPECT_EQ(text.find(native) != std::string::npos, native_singleton);
        EXPECT_EQ(text.find(native_combine) != std::string::npos,
                  native_singleton);
        EXPECT_EQ(text.find(paired) != std::string::npos, gqa2 && rows > 1);
        if (gqa2 && rows > 1)
          EXPECT_EQ(text.find(wave), std::string::npos);
        const auto launch = text.find("kernel.launch @");
        ASSERT_NE(launch, std::string::npos);
        const auto partial =
            text.find("kernel.launch @llm.attention.split_context_h128[");
        const auto combine =
            text.find("kernel.launch @llm.attention.combine_context_h128[");
        const auto adaptive_partial = text.find(
            "kernel.launch @llm.attention.split_context_h128_adaptive[");
        const auto adaptive_combine = text.find(
            "kernel.launch @llm.attention.combine_context_h128_adaptive[");
        EXPECT_EQ(partial, std::string::npos);
        EXPECT_EQ(combine, std::string::npos);
        EXPECT_EQ(adaptive_partial, std::string::npos);
        EXPECT_EQ(adaptive_combine, std::string::npos);
        size_t count = 0;
        for (size_t pos = 0;
             (pos = text.find("kernel.launch @", pos)) != std::string::npos;
             ++pos)
          ++count;
        EXPECT_EQ(count,
                  gqa2_donor || shared_flash2 || residual_flash2
                      ? 3u
                      : (native_singleton || gqa1_prefill || gqa2_prefill ||
                                 gqa4_prefill || gqa7_or_8_prefill
                             ? 2u
                             : 1u));
      }
}

TEST_P(LinkedConfigTest, NonstandardH128ScaleUsesResidentContinuationTiles) {
  for (const auto geometry : {std::pair<int, int>{1023, 1024},
                              {1024, 960},
                              {1024, 1024},
                              {2560, 2560}}) {
    const auto [capacity, pool] = geometry;
    const auto module =
        Link(H128Root(512, 32, 8, capacity, pool, false, "0.0078125"),
             H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch "
                        "@llm.platform.attention.flash2_h128_residual_gqa4[") !=
                  std::string::npos,
              capacity >= 1024 && pool >= capacity);
    EXPECT_EQ(text.find("kernel.launch "
                        "@llm.platform.attention.flash2_h128_gqa4["),
              std::string::npos);
  }
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa6PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 12, 2, 512, 512, true},
                       {127, 12, 2, 512, 512, true},
                       {1, 12, 2, 512, 512, false},
                       {128, 24, 4, 512, 512, true},
                       {128, 12, 2, 1024, 1024, true},
                       {128, 12, 2, 512, 0, true},
                       {128, 12, 2, 512, 8192, true},
                       {128, 12, 2, 512, 576, true},
                       {128, 12, 2, 512, 448, false},
                       {128, 12, 2, 512, 575, false},
                       {128, 16, 8, 512, 512, false},
                       {17, 126, 21, 64, 128, true},
                       {32, 12, 2, 17, 64, true},
                       {32, 12, 2, 16, 64, false},
                       {16, 12, 2, 512, 512, false},
                       {64, 12, 2, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa6-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H128Root(128, 12, 2, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa8PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 8, 1, 65, 128, true},
                       {32, 32, 4, 512, 576, true},
                       {128, 16, 2, 512, 0, true},
                       {512, 8, 1, 512, 512, true},
                       {17, 128, 16, 64, 128, true},
                       {32, 32, 4, 17, 64, true},
                       {32, 32, 4, 16, 64, false},
                       {16, 32, 4, 512, 576, false},
                       {1, 32, 4, 512, 576, false},
                       {32, 32, 4, 512, 448, false},
                       {32, 32, 4, 512, 575, false},
                       // G8 remains absent; G7 has its own selection proof.
                       {32, 28, 4, 512, 576, false},
                       {17, 8, 1, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa8-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H128Root(128, 32, 4, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
  Link(H128Root(513, 32, 4, 1024, 1024), H128Products(true), false,
       "llm.decoder.attend_h128");
  Link(H128Root(32, 129, 16, 512, 576), H128Products(true), false,
       "llm.decoder.attend_h128");
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa7H64PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 14, 2, 512, 512, true},
                       {127, 14, 2, 512, 512, true},
                       {1, 14, 2, 512, 512, false},
                       {128, 24, 4, 512, 512, false},
                       {128, 14, 2, 1024, 1024, true},
                       {128, 14, 2, 512, 0, true},
                       {128, 14, 2, 512, 8192, true},
                       {128, 14, 2, 512, 576, true},
                       {128, 14, 2, 512, 448, false},
                       {128, 14, 2, 512, 575, false},
                       {128, 16, 8, 512, 512, false},
                       {17, 126, 18, 64, 128, true},
                       {32, 14, 2, 17, 64, true},
                       {32, 14, 2, 16, 64, false},
                       {16, 14, 2, 512, 512, false},
                       {64, 14, 2, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H64Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa7_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(
          text.find("kernel.launch @llm.decoder.attention_rows_h64_or_empty["),
          std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa7-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H64Root(128, 14, 2, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa7_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h64["),
            std::string::npos);
}

TEST_P(LinkedConfigTest, H64HybridPrefillForwardingTerminatesAcrossItsDomain) {
  struct Case {
    int rows, qh, kh, capacity, pool, group;
  };
  for (const auto c : {
           Case{32, 32, 8, 512, 576, 4},
           {17, 128, 32, 64, 128, 4},
           {512, 4, 1, 512, 0, 4},
           {32, 14, 2, 512, 576, 7},
           {17, 126, 18, 64, 128, 7},
           {32, 24, 8, 512, 576, 0},
           {32, 64, 8, 512, 576, 0},
           {32, 32, 8, 16, 64, 0},
           {32, 32, 8, 17, 64, 4},
           {32, 32, 8, 512, 448, 0},
           {32, 32, 8, 512, 575, 0},
           {16, 32, 8, 512, 512, 0},
           {1, 32, 8, 512, 512, 0},
           {32, 128, 64, 512, 512, 0},
       })
    for (bool forward : {false, true})
      for (bool selected : {false, true}) {
        SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                     std::to_string(c.kh) + "/" + std::to_string(c.capacity) +
                     "/" + std::to_string(c.pool) +
                     (forward ? "/forward" : "/direct") +
                     (selected ? "/selected" : "/raw"));
        auto module =
            Link(H64Root(c.rows, c.qh, c.kh, c.capacity, c.pool, forward),
                 H128Products(selected));
        ASSERT_NE(module, nullptr);
        const auto text = Text(module.get());
        for (int group : {4, 7})
          EXPECT_EQ(
              text.find(
                  "kernel.launch @llm.platform.attention.flash_prefill_h64_gqa" +
                  std::to_string(group) + "_precise_bulk[") !=
                  std::string::npos,
              selected && c.group == group);
        if (selected && c.group)
          Observe(module.get(),
                  "ordinary-prefill-gqa" + std::to_string(c.group) + "-h64-r" +
                      std::to_string(c.rows) + "-qh" + std::to_string(c.qh) +
                      "-kh" + std::to_string(c.kh) + "-c" +
                      std::to_string(c.capacity) + "-p" +
                      std::to_string(c.pool) +
                      (forward ? "-forward" : "-direct"),
                  false);
      }
}

TEST_P(LinkedConfigTest, OrdinaryGqa2PrefillRetainsPairedFallbackAndRawScope) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 16, 8, 512, 512, true},
                       {127, 16, 8, 512, 512, true},
                       {1, 16, 8, 512, 512, false},
                       {128, 32, 16, 512, 512, true},
                       {128, 16, 8, 1024, 1024, true},
                       {128, 16, 8, 512, 0, true},
                       {128, 16, 8, 512, 8192, true},
                       {128, 16, 8, 512, 576, true},
                       {128, 16, 8, 512, 448, false},
                       {128, 16, 8, 512, 575, false},
                       {17, 128, 64, 64, 128, true},
                       {32, 16, 8, 17, 64, true},
                       {32, 16, 8, 16, 64, false},
                       {16, 16, 8, 512, 512, false},
                       {64, 16, 8, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa2_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.h128_gqa2_rows_pair[") !=
            std::string::npos,
        c.rows > 1);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_precise_bulk["),
        std::string::npos);
    if (c.bulk)
      Observe(module.get(),
              "ordinary-prefill-gqa2-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
  }
  auto raw = Link(H128Root(128, 16, 8, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa2_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa4PrefillUsesStructuralBoundsAndOldFallbacks) {
  struct Case {
    int rows, qh, kh, capacity, pool, group;
    bool paired;
  };
  for (const auto c : {
           Case{17, 4, 1, 65, 128, 4, false},
           {32, 32, 8, 63, 64, 4, false},
           {128, 4, 1, 65, 128, 4, false},
           {64, 16, 4, 512, 512, 4, false},
           {64, 20, 5, 1024, 1088, 4, false},
           {128, 16, 4, 512, 0, 4, false},
           {128, 16, 4, 512, 576, 4, false},
           {512, 4, 1, 512, 512, 4, false},
           {17, 128, 32, 128, 192, 4, false},
           {17, 4, 1, 4096, 4224, 4, false},
           {17, 4, 1, 262144, 0, 4, false},
           {128, 28, 7, 2048, 4194304, 4, false},
           {17, 4, 1, 1, 0, 0, false},
           {16, 16, 4, 512, 512, 0, false},
           {1, 16, 4, 512, 512, 0, false},
           {128, 16, 4, 512, 448, 0, false},
           {128, 16, 4, 512, 575, 0, false},
           {128, 32, 4, 512, 512, 8, false},
           {17, 18, 9, 128, 192, 2, true},
           {128, 16, 8, 512, 512, 2, true},
           {128, 16, 8, 512, 448, 0, true},
           {128, 12, 2, 512, 512, 6, false},
           {17, 128, 64, 64, 128, 2, true},
           {17, 126, 21, 64, 128, 6, false},
           {32, 4, 1, 17, 64, 4, false},
           {32, 4, 1, 16, 64, 0, false},
           {32, 8, 8, 512, 512, 0, false},
           {32, 24, 8, 512, 512, 0, false},
       }) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    for (const int group : {2, 4, 6, 8})
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa" +
              std::to_string(group) + "_precise_bulk[") != std::string::npos,
          c.group == group);
    if (c.paired)
      EXPECT_NE(
          text.find(
              "kernel.launch @llm.platform.attention.h128_gqa2_rows_pair["),
          std::string::npos);
    if (c.group != 0)
      Observe(module.get(),
              "ordinary-prefill-gqa" + std::to_string(c.group) + "-r" +
                  std::to_string(c.rows) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-p" + std::to_string(c.pool),
              false);
  }
  auto raw = Link(H128Root(128, 16, 4, 512, 512), H128Products(false));
  ASSERT_NE(raw, nullptr);
  EXPECT_EQ(
      Text(raw.get()).find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_precise_bulk["),
      std::string::npos);
  EXPECT_NE(
      Text(raw.get()).find("kernel.launch @llm.decoder.attention_rows_h128["),
      std::string::npos);
}

TEST_P(LinkedConfigTest, OrdinaryGroupedPrefillRetainsCheckedLatePoolRoutes) {
  const auto qwen2 = hrx::loom_port::testing::qwen2::ModelFacts(1536, 1, 8960);
  const auto qwen3 = hrx::loom_port::testing::Qwen3ModelFacts(1024, 1);
  const auto qwen2_g8 =
      hrx::loom_port::testing::qwen2::ModelFacts(2048, 1, 8960);
  hrx::model::ModelDescriptor qwen64;
  std::string fixture_error;
  ASSERT_TRUE(Qwen2H64Facts(&qwen64, &fixture_error)) << fixture_error;
  hrx::model::ModelDescriptor smollm3;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::SmolLm3Catalog(1), &smollm3, &fixture_error))
      << fixture_error;
  for (const auto &route :
       {std::make_pair(qwen2, "6"), std::make_pair(qwen3, "2"),
        std::make_pair(qwen64, "7"), std::make_pair(smollm3, "4"),
        std::make_pair(qwen2_g8, "8")}) {
    const auto &descriptor = route.first;
    for (const uint64_t capacity : {512u, 4096u}) {
      ConfigurationFacts facts;
      ConfigurationSettings settings{128, capacity};
      settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
      std::string error;
      ASSERT_TRUE(
          DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
          << error;
      facts.source += hrx::loom_port::testing::StopFacts({});
      const auto root = "generated." + descriptor.family + "_epoch";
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
          {root.c_str()}, true, &raw, &error, nullptr, nullptr,
          facts.runtime_pool_defaults))
          << error;
      Module module(raw, loomc_module_release);
      const auto text = Text(module.get());
      const std::string group = route.second;
      const std::string bulk = "flash_prefill_h" +
                               std::string(group == "7" ? "64" : "128") +
                               "_gqa" + group + "_precise_bulk";
      EXPECT_NE(
          text.find("kernel.launch @llm.platform.attention." + bulk + "["),
          std::string::npos);
      EXPECT_NE(text.find("config.get @loom_port.attention.pool_capacity"),
                std::string::npos);
      for (const auto &pool :
           {std::to_string(capacity), std::to_string(capacity + 64)}) {
        ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
            context.get(), workspace.get(), module.get(),
            {{"loom_port.attention.pool_capacity", pool}}, &error))
            << error;
        loomc_module_t *copy = nullptr;
        ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                          loomc_allocator_system(), &copy)));
        Module bound(copy, loomc_module_release);
        loomc_config_binding_t binding{
            loomc_make_cstring_view("loom_port.attention.pool_capacity"),
            loomc_make_cstring_view(pool.c_str())};
        loomc_module_config_options_t options{};
        options.config.bindings = &binding;
        options.config.binding_count = 1;
        options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
        loomc_result_t *configured = nullptr;
        ASSERT_TRUE(Ok(
            loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                      loomc_allocator_system(), &configured)));
        Owner<loomc_result_t, loomc_result_release> configured_result(
            configured, loomc_result_release);
        ASSERT_TRUE(configured && loomc_result_succeeded(configured))
            << Diagnostics(configured);
        Observe(bound.get(),
                "ordinary-prefill-gqa" + group + "-c" +
                    std::to_string(capacity) + "-pool-" + pool,
                false, {}, root);
      }
    }
  }
}

TEST_P(LinkedConfigTest, H128Gqa2NativePreservesSmallAndUnalignedPoolRoutes) {
  for (const int capacity :
       {127, 128, 129, 255, 256, 257, 511, 512, 513, 1353, 1354, 2047, 2048}) {
    for (const int pool : {0, 8192, 8193}) {
      SCOPED_TRACE(capacity);
      SCOPED_TRACE(pool);
      auto module =
          Link(H128Root(1, 16, 8, capacity, pool), H128Products(true));
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const bool native = capacity >= 512 && pool % 64 == 0;
      const bool adaptive = capacity >= 128 && !native;
      EXPECT_EQ(text.find("kernel.launch @llm.attention.split_context_h128["),
                std::string::npos);
      EXPECT_EQ(text.find("kernel.launch @llm.attention.combine_context_h128["),
                std::string::npos);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.native_partition_h128[") !=
              std::string::npos,
          native);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.combine_decode_state[") !=
              std::string::npos,
          native);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.attention.split_context_h128_adaptive[") !=
              std::string::npos,
          adaptive);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.attention.combine_context_h128_adaptive[") !=
              std::string::npos,
          adaptive);
      EXPECT_EQ(text.find("buffer.alloca<global>") != std::string::npos,
                native || adaptive);
      if (native) {
        EXPECT_EQ(FirstAllocation(module.get()), 16 * 64 * 130 * 4);
      } else if (adaptive) {
        const int parts = std::max(8, std::min(64, (capacity + 31) / 32));
        EXPECT_EQ(FirstAllocation(module.get()), 16 * parts * 130 * 4);
      }
    }
  }
}

TEST_P(LinkedConfigTest, H128SelectedProductRequiresItsConcreteBody) {
  auto products = H128Products(false);
  const auto adapter =
      SaveVariant(Read(root / "lib/programs/decoder/attention_gqa2.loom"),
                  "h128-adapter-only");
  ASSERT_FALSE(adapter.empty());
  products.push_back(adapter);
  Link(H128Root(128, 16, 8), products, false,
       "llm.platform.attention.h128_gqa2_rows");
  // Strict native LINK validates the selected product declarations even when
  // this geometry would use its generic branch. A partial product is invalid;
  // raw consumers omit it altogether and retain the tested default above.
  Link(H128Root(128, 32, 8), products, false,
       "llm.platform.attention.h128_gqa2_rows");
}

TEST_P(LinkedConfigTest, H128SelectedProductRequiresContextSplitBodies) {
  auto products = H128Products(false);
  products.push_back(Product("lib/programs/decoder/attention_gqa2.loom"));
  products.push_back(
      Product("lib/platforms/amdgpu/gfx11/attention_h128_rows.loom"));
  Link(H128Root(1, 16, 8), products, false, "llm.attention.");
}

TEST_P(LinkedConfigTest, H128SelectedProductRequiresAdaptiveBodies) {
  const auto adapter = Read(root / "lib/programs/decoder/attention_gqa2.loom");
  for (const std::string name :
       {"split_context_h128_adaptive", "combine_context_h128_adaptive"}) {
    SCOPED_TRACE(name);
    auto text = Read(Product(
        "lib/platforms/amdgpu/gfx11/attention_h128_implementation_text.loom"));
    const std::string symbol = "@llm.attention." + name;
    const auto definition = text.find("kernel.def " + symbol + "(");
    ASSERT_NE(definition, std::string::npos);
    text.insert(definition + std::string("kernel.def ").size() + symbol.size(),
                "_absent");
    const auto declaration = adapter.find("kernel.decl " + symbol + "(");
    ASSERT_NE(declaration, std::string::npos);
    const auto end = adapter.find('\n', declaration);
    ASSERT_NE(end, std::string::npos);
    text = adapter.substr(declaration, end - declaration + 1) + text;
    auto products = H128Products(false);
    const auto variant = SaveVariant(text, "h128-missing-" + name);
    ASSERT_FALSE(variant.empty());
    products.push_back(variant);
    Link(H128Root(1, 16, 8), products, false, symbol.c_str());
  }
}

TEST_P(LinkedConfigTest, MissingAndInconsistentAttentionDefinitionsFail) {
  const auto current =
      Read(root / "lib/platforms/amdgpu/gfx11/attention_h256_config.loom");
  const auto valid = AttentionVariant(current);
  ASSERT_FALSE(valid.empty());
  ASSERT_NE(Link(AttentionRoot(17, true), AttentionProducts(valid)), nullptr);
  std::vector<std::string> variants{std::string()};
  for (const auto &pair :
       {std::pair<std::string, std::string>{"= 16 :", "= 32 :"},
        {"= 256 :", "= 128 :"},
        {"= 16 :", "= 0 :"}}) {
    auto text = current;
    const auto at = text.find(pair.first);
    ASSERT_NE(at, std::string::npos);
    text.replace(at, pair.first.size(), pair.second);
    variants.push_back(text);
  }
  for (const auto &text : variants) {
    SCOPED_TRACE(text);
    const auto variant = AttentionVariant(text);
    if (!variant.empty()) {
      Link(AttentionRoot(17, true), AttentionProducts(variant), false);
    } else {
      EXPECT_NE(parse_error.find("llm.platform."), std::string::npos)
          << parse_error;
    }
  }
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa7H128PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 7, 1, 65, 128, true},
                       {32, 28, 4, 512, 576, true},
                       {128, 14, 2, 512, 0, true},
                       {512, 7, 1, 512, 512, true},
                       {17, 126, 18, 64, 128, true},
                       {32, 28, 4, 17, 64, true},
                       {32, 28, 4, 16, 64, false},
                       {16, 28, 4, 512, 576, false},
                       {1, 28, 4, 512, 576, false},
                       {32, 28, 4, 512, 448, false},
                       {32, 28, 4, 512, 575, false},
                       {32, 20, 4, 512, 576, false},
                       {17, 7, 1, 4096, 4224, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.kh) + "/" + std::to_string(c.capacity) + "/" +
                 std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk) {
      EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                std::string::npos);
      Observe(module.get(),
              "ordinary-prefill-gqa7-h128-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-kh" + std::to_string(c.kh) + "-c" +
                  std::to_string(c.capacity) + "-pool-" +
                  std::to_string(c.pool),
              false);
    }
  }
  auto raw = Link(H128Root(128, 28, 4, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  const auto text = Text(raw.get());
  EXPECT_EQ(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
            std::string::npos);
  Link(H128Root(513, 28, 4, 1024, 1024), H128Products(true), false,
       "llm.decoder.attend_h128");
  Link(H128Root(32, 129, 16, 512, 576), H128Products(true), false,
       "llm.decoder.attend_h128");
}

TEST_P(LinkedConfigTest, DirectFlash2UsesTargetAndExistingGeometry) {
  auto qwen3 =
      hrx::loom_port::testing::Qwen3ModelFacts(4096, 1, true, 32, 8, 4096);
  auto qwen2 = hrx::loom_port::testing::qwen2::ModelFacts(1536, 1, 8960);
  auto vision = qwen2;
  vision.family = "qwen2vl";
  vision.vision_language.emplace();
  vision.vision_language->rope_sections = {16, 16, 16, 16};
  vision.vision_language->interleaved_rope = false;
  auto incompatible = hrx::loom_port::testing::Qwen3ModelFacts();
  struct Case {
    const hrx::model::ModelDescriptor *model;
    const char *platform;
    uint64_t prefill;
    bool direct;
    bool donor_preparation;
  };
  for (const auto &c : {
           Case{&qwen3, "amdgpu:gfx1151", 512, true, false},
           Case{&qwen3, "amdgpu:gfx11-generic", 512, false, false},
           Case{&qwen3, "amdgpu:gfx1151", 128, false, false},
           Case{&incompatible, "amdgpu:gfx1151", 512, false, false},
           Case{&qwen2, "amdgpu:gfx1151", 512, true, true},
           Case{&qwen2, "amdgpu:gfx1151", 128, false, false},
           Case{&vision, "amdgpu:gfx1151", 512, true, true},
       }) {
    SCOPED_TRACE(c.model->family + "/" + c.platform + "/" +
                 std::to_string(c.prefill));
    const auto *architecture = SelectArchitecture(c.model->family);
    const auto *platform = SelectPlatform(c.platform);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(*c.model, "fixture", {c.prefill, 4096},
                                    &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, c.prefill))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const bool direct =
        text.find(
            "kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa4[") !=
            std::string::npos ||
        text.find(
            "kernel.launch @llm.platform.attention.loomfun_flash2_h128_gqa6[") !=
            std::string::npos;
    EXPECT_EQ(direct, c.direct);
    if (c.model == &qwen3 && c.direct) {
      EXPECT_NE(text.find("kernel.launch "
                          "@llm.platform.attention.flash2_h128_residual_gqa4["),
                std::string::npos);
    }
    EXPECT_EQ(
        text.find("kernel.launch @llm.attention.qwen2_donor_rope_store[") !=
            std::string::npos,
        c.donor_preparation);
  }
}

TEST_P(LinkedConfigTest, Qwen2Gqa7RopeSelectsFullPrefillProduct) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::qwen2::Catalog(3584, 1, 18944, 4), &descriptor,
      &error))
      << error;
  hrx::model::ModelDescriptor synthetic;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::qwen2::Catalog(2560, 1, 7168, 4), &synthetic,
      &error))
      << error;
  hrx::model::ModelDescriptor h64;
  ASSERT_TRUE(Qwen2H64Facts(&h64, &error)) << error;
  const auto *architecture = SelectArchitecture(descriptor.family);
  ASSERT_NE(architecture, nullptr);
  for (const auto &[model, selector, rows, token_owned] :
       std::vector<std::tuple<const hrx::model::ModelDescriptor *, const char *,
                              uint64_t, bool>>{
           {&descriptor, "amdgpu:gfx1151", 512, true},
           {&synthetic, "amdgpu:gfx1151", 512, true},
           {&descriptor, "amdgpu:gfx1151", 128, false},
           {&descriptor, "amdgpu:gfx11-generic", 512, false},
           {&h64, "amdgpu:gfx1151", 512, false},
       }) {
    SCOPED_TRACE(std::string(selector) + "/" + std::to_string(rows) + "/h" +
                 std::to_string(model->key_head_width));
    const auto *platform = SelectPlatform(selector);
    ASSERT_NE(platform, nullptr);
    ConfigurationSettings settings{rows, 2560};
    settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(*model, "fixture", settings, &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, rows))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const auto check_root = [&](std::string_view name, bool expected) {
      const auto begin = text.find(name);
      ASSERT_NE(begin, std::string::npos);
      const auto end = text.find("\n}", begin);
      ASSERT_NE(end, std::string::npos);
      const std::string_view body(text.data() + begin, end - begin);
      EXPECT_EQ(
          body.find("kernel.launch @llm.attention.qwen2_donor_rope_store[") !=
              std::string::npos,
          expected);
      const bool small_head = model == &h64;
      EXPECT_EQ(body.find("kernel.launch @llm.attention.qk_rope_store_h64[") !=
                    std::string::npos,
                small_head);
      EXPECT_EQ(body.find("kernel.launch @llm.attention.qk_rope_store_h128[") !=
                    std::string::npos,
                !small_head);
    };
    check_root("@generated.qwen2_epoch(", token_owned);
    check_root("@generated.qwen2_decode_epoch(", false);
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loom_port.attention.pool_capacity", "2688"}}, &error))
        << error;
  }
}

TEST_P(LinkedConfigTest, LlamaFusedRopeUsesTargetGeometryAndBulkRows) {
  auto llama = hrx::loom_port::testing::LlamaModelFacts(4096, 128256, 14336, 1,
                                                        32, 14, false, true);
  auto synthetic = hrx::loom_port::testing::LlamaModelFacts(
      3072, 128256, 8192, 1, 24, 14, false, true);
  struct Case {
    const hrx::model::ModelDescriptor *model;
    const char *platform;
    uint64_t prefill;
    bool fused;
  };
  for (const auto &c : {
           Case{&llama, "amdgpu:gfx1151", 64, true},
           Case{&llama, "amdgpu:gfx1151", 128, true},
           Case{&llama, "amdgpu:gfx1151", 256, true},
           Case{&llama, "amdgpu:gfx1151", 512, true},
           Case{&llama, "amdgpu:gfx1151", 32, false},
           Case{&llama, "amdgpu:gfx11-generic", 512, false},
           Case{&synthetic, "amdgpu:gfx1151", 128, true},
       }) {
    SCOPED_TRACE(std::string(c.platform) + "/" + std::to_string(c.prefill));
    const auto *architecture = SelectArchitecture(c.model->family);
    const auto *platform = SelectPlatform(c.platform);
    ASSERT_NE(architecture, nullptr);
    ASSERT_NE(platform, nullptr);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(*c.model, "fixture", {c.prefill, 131072},
                                    &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(
        context.get(), workspace.get(), root.string(), facts.source,
        *architecture, *platform, &raw, &error, false, nullptr, nullptr,
        facts.runtime_pool_defaults, c.prefill))
        << error;
    Module module(raw, loomc_module_release);
    const bool fused =
        Text(module.get()).find("kernel.launch @llama32_rotary_publish_kv[") !=
        std::string::npos;
    EXPECT_EQ(fused, c.fused);
  }
}

TEST_P(LinkedConfigTest, Qwen2GroupedDecodeRequiresTunedGqa7Geometry) {
  const auto *registered = SelectArchitecture("qwen2");
  ASSERT_NE(registered, nullptr);
  auto architecture = *registered;
  if (!Bytecode())
    architecture.implementation =
        "lib/architectures/qwen2/implementation_text.loom";

  struct Route {
    const char *platform;
    uint64_t hidden;
    uint64_t context;
    bool grouped;
    bool split_norm;
  };
  for (const auto &route : {
           Route{"amdgpu:gfx1151", 3584, 2048, true, true},
           Route{"amdgpu:gfx11-generic", 3584, 2048, false, false},
           Route{"amdgpu:gfx1151", 4096, 2048, false, true},
           Route{"amdgpu:gfx1151", 3584, 256, false, true},
       }) {
    SCOPED_TRACE(std::string(route.platform) + "/" +
                 std::to_string(route.hidden) + "/" +
                 std::to_string(route.context));
    const auto *platform = SelectPlatform(route.platform);
    ASSERT_NE(platform, nullptr);
    const auto catalog =
        hrx::loom_port::testing::qwen2::Catalog(route.hidden, 1, 18944, 4);
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {32, route.context},
                                    &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkNumericalProducts(context.get(), workspace.get(),
                                      root.string(), facts.source, architecture,
                                      *platform, &raw, &error, false, nullptr,
                                      nullptr, facts.runtime_pool_defaults, 32))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const auto start = text.find("@generated.qwen2_decode_epoch(");
    ASSERT_NE(start, std::string::npos);
    const auto end = text.find("\n}", start);
    ASSERT_NE(end, std::string::npos);
    const std::string_view decode(text.data() + start, end - start);
    EXPECT_EQ(decode.find("kernel.launch @llm.rmsnorm.decoder_split_q8[") !=
                  std::string::npos,
              route.split_norm);
    if (route.split_norm) {
      EXPECT_EQ(decode.find("kernel.launch @llm.platform.projection."
                            "pack_split_q8_pair["),
                std::string::npos);
      EXPECT_NE(decode.find("blk.{}.attn_q.bias"), std::string::npos);
      EXPECT_NE(decode.find("blk.{}.attn_k.bias"), std::string::npos);
      EXPECT_NE(decode.find("blk.{}.attn_v.bias"), std::string::npos);
    }

    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.attention.decode_state[") !=
            std::string::npos,
        route.grouped);
    EXPECT_EQ(text.find("kernel.launch @llm.platform.attention."
                        "combine_decode_state_grouped[") != std::string::npos,
              route.grouped);
    EXPECT_NE(text.find("kernel.launch @llm.platform.attention."
                        "native_partition_h128["),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.platform.attention."
                        "combine_decode_state["),
              std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Qwen2VlG7PrefillUsesCanonicalTextProductsAndLatePool) {
  // Reuse the owned ordinary fixture and the existing text-MRoPE conversion.
  auto catalog = hrx::loom_port::testing::qwen2::Catalog(3584, 2, 18944, 4);
  catalog.architecture = "qwen2vl";
  for (auto &value : catalog.metadata)
    if (value.key.rfind("qwen2.", 0) == 0)
      value.key.replace(0, 5, "qwen2vl");
  hrx::model::MetadataRecord sections;
  sections.key = "qwen2vl.rope.dimension_sections";
  sections.source_type = 9;
  sections.element_type = 5;
  sections.element_count = 4;
  for (const int64_t value : {16, 24, 24, 0})
    sections.elements.push_back(value);
  catalog.metadata.push_back(sections);
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ASSERT_EQ(descriptor.family, "qwen2vl");
  // Ordinary readers own the width at model level; mixed-head overrides are
  // optional.
  ASSERT_EQ(descriptor.key_head_width, 128u);
  for (const auto &layer : descriptor.layers) {
    ASSERT_EQ(layer.query_heads, 28u);
    ASSERT_EQ(layer.kv_heads, 4u);
  }
  ConfigurationSettings settings{32, 512};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/qwen2vl", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("qwen2vl", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.qwen2vl_epoch"}, true, &raw, &error, nullptr, nullptr,
      facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa7_precise_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("config.get @loom_port.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"512", "576"}) {
    ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loom_port.attention.pool_capacity", pool}}, &error))
        << error;
    loomc_module_t *copy = nullptr;
    ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                      loomc_allocator_system(), &copy)));
    Module bound(copy, loomc_module_release);
    loomc_config_binding_t binding{
        loomc_make_cstring_view("loom_port.attention.pool_capacity"),
        loomc_make_cstring_view(pool)};
    loomc_module_config_options_t options{};
    options.config.bindings = &binding;
    options.config.binding_count = 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_result_t *configured = nullptr;
    ASSERT_TRUE(
        Ok(loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                     loomc_allocator_system(), &configured)));
    Owner<loomc_result_t, loomc_result_release> result(configured,
                                                       loomc_result_release);
    ASSERT_TRUE(configured && loomc_result_succeeded(configured))
        << Diagnostics(configured);
    Observe(bound.get(),
            "ordinary-prefill-gqa7-h128-actual-qwen2vl-pool-" +
                std::string(pool),
            false, {}, "generated.qwen2vl_epoch");
  }
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa1H128PrefillUsesProductionProductsAndCustomForwarding) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 1, 1, 65, 128, true},
                       {32, 40, 40, 512, 576, true},
                       {128, 4, 4, 512, 0, true},
                       {512, 1, 1, 512, 512, true},
                       {17, 64, 64, 64, 128, true},
                       {32, 40, 40, 17, 64, true},
                       {32, 40, 40, 16, 64, false},
                       {16, 40, 40, 512, 576, false},
                       {1, 40, 40, 512, 576, false},
                       {32, 40, 40, 512, 448, false},
                       {32, 40, 40, 512, 575, false},
                       {32, 12, 4, 512, 576, false},
                       {32, 65, 65, 512, 576, false}}) {
    for (const bool forwarded : {false, true}) {
      SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                   std::to_string(c.capacity) + "/" + std::to_string(c.pool) +
                   (forwarded ? "/custom" : "/ordinary"));
      auto module =
          Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool, forwarded),
               H128Products(true));
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa1_precise_bulk[") !=
              std::string::npos,
          c.bulk);
      if (c.bulk) {
        EXPECT_NE(text.find("kernel.launch @llm.decoder.attention_rows_h128["),
                  std::string::npos);
        Observe(module.get(),
                "ordinary-prefill-gqa1-h128-r" + std::to_string(c.rows) +
                    "-qh" + std::to_string(c.qh) + "-c" +
                    std::to_string(c.capacity) + "-p" + std::to_string(c.pool) +
                    (forwarded ? "-custom" : "-ordinary"),
                false);
      }
    }
  }
  auto raw = Link(H128Root(32, 40, 40, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  EXPECT_EQ(Text(raw.get()).find("flash_prefill_h128_gqa1_precise_bulk"),
            std::string::npos);
}

TEST_P(LinkedConfigTest,
       OrdinaryGqa3H128PrefillUsesProductionProductsAndBoundedGeometry) {
  struct Case {
    int rows, qh, kh, capacity, pool;
    bool bulk;
  };
  for (const auto c : {Case{17, 3, 1, 65, 128, true},
                       {32, 24, 8, 512, 576, true},
                       {128, 6, 2, 512, 0, true},
                       {512, 3, 1, 512, 512, true},
                       {17, 126, 42, 64, 128, true},
                       {32, 24, 8, 17, 64, true},
                       {32, 24, 8, 16, 64, false},
                       {16, 24, 8, 512, 576, false},
                       {1, 24, 8, 512, 576, false},
                       {32, 24, 8, 512, 448, false},
                       {32, 24, 8, 512, 575, false},
                       {32, 40, 8, 512, 576, false},
                       {32, 24, 8, 8192, 8256, true}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.capacity) + "/" + std::to_string(c.pool));
    auto module = Link(H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool),
                       H128Products(true));
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa3_precise_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.bulk)
      Observe(module.get(),
              "ordinary-prefill-gqa3-h128-r" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-c" + std::to_string(c.capacity) +
                  "-p" + std::to_string(c.pool),
              false);
  }
  auto raw = Link(H128Root(32, 24, 8, 512, 576), H128Products(false));
  ASSERT_NE(raw, nullptr);
  EXPECT_EQ(Text(raw.get()).find("flash_prefill_h128_gqa3_precise_bulk"),
            std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
