// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/linked_config_test_support.h"

#include "lib/loom_port/configuration.h"
#include <cmath>
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "tools/model/testing/inkling2_fixture.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "lib/loom_port/testing/lfm3_fixture.h"
#include "lib/loom_port/testing/mellum_fixture.h"
#include "lib/loom_port/testing/laguna_fixture.h"
#include "lib/loom_port/testing/phi3_fixture.h"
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

TEST_P(LinkedConfigTest,
       NongatedWindowPrefillUsesBoundsAndRetainsNativePolicy) {
  struct Case {
    int rows, qh, kh, capacity, pool, window;
    bool bulk;
  };
  for (const auto c : {Case{17, 8, 1, 64, 128, 1024, true},
                       {32, 32, 4, 2048, 2112, 1024, true},
                       {32, 32, 4, 1152, 0, 0, true},
                       {32, 32, 4, 16, 64, 1024, false},
                       {16, 32, 4, 1152, 1152, 1024, false},
                       {1, 32, 4, 1152, 1152, 1024, false},
                       {32, 16, 4, 1152, 1152, 1024, false},
                       {32, 32, 4, 2048, 1984, 1024, false},
                       {32, 32, 4, 2048, 2111, 1024, false},
                       {512, 8, 1, 512, 512, 0, true},
                       {17, 128, 16, 64, 128, 1024, true}}) {
    for (bool selected : {false, true}) {
      auto source = H128Root(c.rows, c.qh, c.kh, c.capacity, c.pool);
      const std::string before = "@llm.decoder.attend_h128";
      const std::string after = "@llm.attention.decode_window_rows";
      for (size_t pos = 0;
           (pos = source.find(before, pos)) != std::string::npos;
           pos += after.size())
        source.replace(pos, before.size(), after);
      auto replace = [&](const std::string &a, const std::string &b) {
        const auto pos = source.find(a);
        ASSERT_NE(pos, std::string::npos);
        source.replace(pos, a.size(), b);
      };
      replace("(%R:index", "(%H:index,%R:index");
      replace("%C:index,%P:index", "%C:index,%W:index,%P:index");
      replace("%R = index.constant",
              "%H=index.constant 128:index\n%W=index.constant " +
                  std::to_string(c.window) + ":index\n%R = index.constant");
      replace(">(%R,", ">(%H,%R,");
      replace("%layers,%C,%P", "%layers,%C,%W,%P");
      replace("):(index", "):(index,index,index");
      source =
          "func.def public pure @loom_port.config.layer_window(%layer:index)->(index,index) { %W=index.constant " +
          std::to_string(c.window) + ":index\n%local=index.constant " +
          std::to_string(int(c.window != 0)) +
          ":index\nfunc.return %W,%local:index,index }\n" + source;
      std::vector<std::string> products{
          Fragment("lib/architectures/mellum", "implementation"),
          Product("lib/platforms/amdgpu/gfx11/targets.loombc")};
      if (selected) {
        products.push_back(Product(
            "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
        products.push_back(Fragment("lib/platforms/amdgpu/gfx11",
                                    "attention_h128_implementation"));
      }
      auto module = Link(source, products);
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const bool half_query = c.rows == 512;
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk[") !=
              std::string::npos,
          selected && c.bulk && !half_query);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk_half_query[") !=
              std::string::npos,
          selected && c.bulk && half_query);
      if (!(selected && c.rows == 1))
        EXPECT_NE(
            text.find("kernel.launch @llm.attention.window_rows_h128_plain["),
            std::string::npos);
      else
        EXPECT_NE(
            text.find(
                "kernel.launch @llm.platform.attention.native_window_partition_h128["),
            std::string::npos);
      if (selected && c.bulk)
        Observe(module.get(),
                "window-prefill-gqa8-r" + std::to_string(c.rows) + "-q" +
                    std::to_string(c.qh) + "-k" + std::to_string(c.kh) + "-c" +
                    std::to_string(c.capacity) + "-p" + std::to_string(c.pool) +
                    "-w" + std::to_string(c.window),
                false);
    }
  }
}

TEST_P(LinkedConfigTest, MellumPrefillPreservesActualWindowMapAndLatePool) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::mellum::Catalog(4), &descriptor, &error))
      << error;
  ConfigurationSettings settings{32, 1152};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/mellum", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("mellum", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.mellum_epoch"}, true, &raw, &error, nullptr, nullptr,
      facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("config.get @loom_port.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"1152", "1216"}) {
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
            "window-prefill-gqa8-actual-mellum-pool-" + std::string(pool),
            false, {}, "generated.mellum_epoch");
  }
}

TEST_P(LinkedConfigTest, MellumMixedCodecLargePrefillCompiles) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::mellum::Catalog(), &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {512, 2560}, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *architecture = SelectArchitecture(descriptor.family);
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_TRUE(architecture && platform);
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkNumericalProducts(
      context.get(), workspace.get(), root.string(), facts.source,
      *architecture, *platform, &raw, &error, false, nullptr, nullptr, {}, 512))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.experts.grouped_generic_swiglu_large["),
      std::string::npos);
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk_half_query["),
      std::string::npos);
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_window_bulk["),
      std::string::npos);
  Observe(module.get(), "mellum-mixed-codec-prefill", true, {},
          "generated.mellum_epoch", false, false, platform->selector);
}

TEST_P(LinkedConfigTest,
       MellumNativeZeroGridMaterializesWithoutPositiveDispatch) {
  const std::string source = R"(
kernel.decl @llm.attention.window_rows_h128_plain(%R:index,%QH:index,%KH:index) launch(%KH:index, %layer:index, %layers:index, %C:index, %P:index, %scale:f32, %window: index, %cb:offset, %co:offset, %mo:offset, %epoch:buffer, %map:buffer, %q:buffer, %gate: buffer, %cache:buffer, %out:buffer)
command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {
 %zero=index.constant 0:index
 %one=index.constant 1:index
 %QH=index.constant 32:index
 %KH=index.constant 4:index
 %C=index.constant 64:index
 %scale=scalar.constant 0.088388346135616302:f32
 %cb=index.constant 16:offset
 %co=index.constant 12:offset
 %mo=index.constant 0:offset
 %W=index.constant 1024:index
 kernel.launch @llm.attention.window_rows_h128_plain[%zero,%QH,%KH](%KH, %zero, %one, %C, %zero, %scale, %W, %cb, %co, %mo, %epoch, %map, %q, %q, %cache, %out):[index, index, index](index, index, index, index, index, f32, index, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)
 command.return
}
)";
  auto module =
      Link(source, {Fragment("lib/architectures/mellum", "implementation"),
                    Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  Observe(module.get(), "mellum-native-zero", false, {32u, 0u, 1u});
}

TEST_P(LinkedConfigTest, GatedSingletonSelectionKeepsModelScalarPolicies) {
  for (const std::string family : {"lfm3", "laguna", "muse-glimmer"}) {
    const int kind = family == "lfm3" ? 0 : family == "laguna" ? 1 : 2;
    const int qh = kind == 0 ? 16 : kind == 1 ? 48 : 32;
    const int kh = kind == 0 ? 4 : kind == 1 ? 8 : 2;
    const int window = kind == 0 ? 256 : kind == 1 ? 512 : 2048;
    const std::string scalar =
        kind == 0   ? "llm.attention.window_rows_h128_sigmoid"
        : kind == 1 ? "llm.attention.window_rows_h128_softplus"
                    : "llm.attention.window_rows_h128_element";
    for (const int rows : {1, 17})
      for (const bool selected : {false, true}) {
        SCOPED_TRACE(family + "/" + std::to_string(rows) +
                     (selected ? "/selected" : "/default"));
        std::ostringstream source;
        source
            << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n";
        if (kind == 1)
          source
              << "func.def public pure inline @loom_port.config.layer_info(%layer:index)->(index,index,index,index){ %qh=index.constant "
              << qh << ":index\n %width=index.constant " << qh * 128
              << ":index\n %W=index.constant " << window
              << ":index\n %local=index.constant 1:index\n func.return %qh,%width,%W,%local:index,index,index,index }\n";
        if (kind == 2)
          source
              << "func.def public pure inline @loom_port.config.layer_window(%layer:index)->(index,index){ %W=index.constant "
              << window
              << ":index\n %local=index.constant 1:index\n func.return %W,%local:index,index }\n";
        source
            << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
            << "%kind=index.constant " << kind << ":index\n"
            << "%H=index.constant 128:index\n%rows=index.constant " << rows
            << ":index\n"
            << "%qh=index.constant " << qh << ":index\n%kh=index.constant "
            << kh << ":index\n"
            << "%layer=index.constant 1:index\n%layers=index.constant 2:index\n%C=index.constant 4096:index\n%P=index.constant 8192:index\n"
            << "%W=index.constant " << window
            << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 256:offset\n%co=index.constant 12:offset\n%mo=index.constant 2048:offset\n"
            << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
        std::vector<std::string> products{
            Fragment(("lib/architectures/" + family).c_str(), "implementation"),
            Product("lib/platforms/amdgpu/gfx11/targets.loombc")};
        if (selected) {
          products.push_back(Product(
              "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
          products.push_back(Fragment("lib/platforms/amdgpu/gfx11",
                                      "attention_h128_implementation"));
        }
        auto module = Link(source.str(), products);
        ASSERT_NE(module, nullptr);
        const auto text = Text(module.get());
        const bool native = selected && rows == 1;
        for (const std::string launch :
             {"llm.platform.attention.native_window_partition_h128",
              "llm.platform.attention.combine_decode_state",
              "llm.attention.decode_gate_h128"})
          EXPECT_EQ(text.find("kernel.launch @" + launch + "[") !=
                        std::string::npos,
                    native)
              << launch;
        EXPECT_EQ(text.find("kernel.launch @" + scalar + "[") !=
                      std::string::npos,
                  !native);
      }
  }
}

TEST_P(LinkedConfigTest, GatedPrefillSupportsLfm3LatePoolGlobalAndLocalPolicy) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::Lfm3Catalog(), &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ConfigurationSettings settings{128, 512};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/lfm3", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("lfm3", *platform))
    products.push_back(Product(provider));
  const std::string root = "generated.lfm3_epoch";
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products, {root.c_str()},
      true, &raw, &error, nullptr, nullptr, facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  const std::string bulk =
      "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_bulk[";
  const auto first = text.find(bulk);
  ASSERT_NE(first, std::string::npos);
  // This catalog has one global and one local attention layer. Each keeps
  // its own tiled evaluator; convolution and query/gate preparation stay
  // family-owned.
  EXPECT_EQ(text.find(bulk, first + bulk.size()), std::string::npos);
  const std::string local =
      "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_window_bulk[";
  const auto local_first = text.find(local);
  ASSERT_NE(local_first, std::string::npos);
  EXPECT_EQ(text.find(local, local_first + local.size()), std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.attention.window_rows_h128_sigmoid["),
            std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.convolution.shortconv7["),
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
    Observe(bound.get(), std::string("gated-prefill-pool-") + pool, false, {},
            root);
  }
}

TEST_P(LinkedConfigTest, RepeatedStackReusesPhysicalWeightsWithLateKvPool) {
  using Descriptor = hrx::model::ModelDescriptor;
  auto descriptor = hrx::loom_port::testing::LlamaModelFacts(
      3072, 256, 1024, 2, 24, 14, false, false);
  descriptor.family = "nanbeige";
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/nanbeige", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("nanbeige", *platform))
    products.push_back(Product(provider));
  ConfigurationSettings settings{8, 128};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  for (const bool normalize_between : {true, false}) {
    SCOPED_TRACE(normalize_between);
    descriptor.repeated_stack =
        Descriptor::RepeatedStack{3, normalize_between, 0.125};
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
        << error;
    EXPECT_NE(
        facts.source.find("config.def @loom_port.serving.layer_count = 6"),
        std::string::npos);
    EXPECT_NE(facts.source.find("config.def @loom_port.model.layer_count = 2"),
              std::string::npos);
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products,
        {"generated.nanbeige_epoch", "generated.nanbeige_decode_epoch"}, true,
        &raw, &error, nullptr, nullptr, facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.rmsnorm.active_in_place[") !=
                  std::string::npos,
              normalize_between);
    EXPECT_NE(text.find(R"("blk.{}.attn_q.weight")"), std::string::npos);
    const auto is_query = [](const TensorRequirement &parameter) {
      return parameter.role == "query";
    };
    EXPECT_EQ(std::count_if(facts.parameters.begin(), facts.parameters.end(),
                            is_query),
              2);
    for (const auto &parameter : facts.parameters)
      if (is_query(parameter)) {
        ASSERT_TRUE(parameter.layer);
        EXPECT_LT(*parameter.layer, 2u);
      }
    for (const char *pool : {"128", "256"}) {
      ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
          context.get(), workspace.get(), module.get(),
          {{"loom_port.attention.pool_capacity", pool}}, &error))
          << error;
    }
  }
}

TEST_P(LinkedConfigTest, InklingModelMaterializesNestedMmaProviders) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::Inkling2Catalog(), &descriptor, &error))
      << error;
  for (const uint32_t rows : {17u, 128u, 512u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {rows, 4096}, &facts,
                                    &error))
        << error;
    facts.source +=
        "\nconfig.def @loom_port.publication.raw_first = 200006 : i32\n"
        "config.def @loom_port.publication.terminal_id = 200006 : i32\n";
    const std::string root_name = "generated.inkling2_loop_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root_name.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("template.apply"), std::string::npos);
    EXPECT_NE(text.find("llm.platform.experts.compressed_mma"),
              std::string::npos);
    Observe(module.get(), "inkling-t" + std::to_string(rows), false, {},
            root_name);
  }
}

TEST_P(LinkedConfigTest, InklingVariableDepthMaterializesDistinctVisitSlots) {
  auto catalog = hrx::model::testing::Inkling2Catalog(1024, 1025, 0, true);
  for (auto &field : catalog.metadata)
    if (field.key == "inkling2_loop.loop.varying")
      field.scalar = true;
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  for (const auto passes : {1u, 6u}) {
    descriptor.inkling2->loop_passes = passes;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {8, 4096}, &facts, &error))
        << error;
    facts.source +=
        "\nconfig.def @loom_port.publication.raw_first = 1000 : i32\n"
        "config.def @loom_port.publication.terminal_id = 1000 : i32\n";
    const char *root_name = "generated.inkling2_loop_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root_name}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    Observe(module.get(), "inkling-variable-" + std::to_string(passes), false,
            {}, root_name);
  }
}

TEST_P(LinkedConfigTest, InklingMixedLowbitLayersSelectBothRoots) {
  auto catalog =
      hrx::model::testing::Inkling2Catalog(1024, 1025, 0, true, true);
  for (auto &tensor : catalog.tensors) {
    if (tensor.name == "blk.0.ffn_gate_up_exps.weight")
      tensor.storage_type = 10;
    else if (tensor.name == "blk.1.ffn_gate_up_exps.weight")
      tensor.storage_type = 18;
    else
      continue;
    ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
        tensor.storage_type, tensor.normalized_extents[0],
        tensor.normalized_extents[1] * tensor.normalized_extents[2],
        &tensor.byte_size));
  }
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "mixed", {17, 32768}, &facts, &error))
      << error;
  facts.source += "config.def @loom_port.publication.raw_first = 1 : i32\n"
                  "config.def @loom_port.publication.terminal_id = 1 : i32\n";
  for (const char *root : {"generated.inkling2_loop_epoch",
                           "generated.inkling2_loop_decode_epoch"}) {
    SCOPED_TRACE(root);
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(
        text.find("kernel.launch @llm.platform.experts.compressed_mixed_mma["),
        std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.platform.experts.compressed_mma["),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.experts.situ_grouped["),
              std::string::npos);
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.experts.situ_gate_up_decode("),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, InklingMixedExpertsSelectEachCodecAtBothRoots) {
  for (const uint32_t tag : {12u, 16u, 17u, 21u, 22u}) {
    SCOPED_TRACE(tag);
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(
        hrx::model::testing::Inkling2Catalog(1024, 1025, 0, true, true, tag),
        &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "mixed", {17, 32768}, &facts, &error))
        << error;
    facts.source += "config.def @loom_port.publication.raw_first = 1 : i32\n"
                    "config.def @loom_port.publication.terminal_id = 1 : i32\n";
    for (const char *root : {"generated.inkling2_loop_epoch",
                             "generated.inkling2_loop_decode_epoch"}) {
      SCOPED_TRACE(root);
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source,
          {Fragment("lib/architectures/inkling2_loop", "implementation"),
           Fragment("lib/platforms/amdgpu/gfx11/experts",
                    "inkling2_implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
          {root}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      const auto text = Text(module.get());
      EXPECT_NE(
          text.find(
              "kernel.launch @llm.platform.experts.compressed_mixed_mma["),
          std::string::npos);
      EXPECT_NE(
          text.find("kernel.launch @llm.platform.experts.compressed_mma["),
          std::string::npos);
      EXPECT_NE(text.find("kernel.launch @llm.experts.situ_grouped["),
                std::string::npos);
      EXPECT_EQ(
          text.find("kernel.launch @llm.platform.experts.situ_gate_up_decode("),
          std::string::npos);
    }
  }
}

TEST_P(LinkedConfigTest, InklingServingPoolRemainsLateForBothStageRoots) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::Inkling2Catalog(), &descriptor, &error))
      << error;
  ConfigurationSettings settings{512, 1048576};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  EXPECT_EQ(facts.runtime_pool_defaults,
            (hrx::loom::LateConfiguration{
                {"loom_port.attention.pool_capacity", "1048576"}}));
  facts.source +=
      "\nconfig.def @loom_port.publication.raw_first = 200006 : i32\n"
      "config.def @loom_port.publication.terminal_id = 200006 : i32\n";
  for (const char *name : {"generated.inkling2_loop_epoch",
                           "generated.inkling2_loop_decode_epoch"}) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {name}, true, &raw, &error, nullptr, nullptr,
        facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_NE(Text(module.get())
                  .find("config.get @loom_port.attention.pool_capacity"),
              std::string::npos);
    for (const auto *capacity : {"1048576", "1114112"})
      ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
          context.get(), workspace.get(), module.get(),
          {{"loom_port.attention.pool_capacity", capacity}}, &error))
          << error;
    EXPECT_FALSE(hrx::loom::ValidateLateConfiguration(
        context.get(), workspace.get(), module.get(),
        {{"loom_port.attention.pool_capacity", "4194368"}}, &error));
  }
}

TEST_P(LinkedConfigTest, InklingDecodeRootMaterializesDirectExperts) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::Inkling2Catalog(), &descriptor, &error))
      << error;
  for (const uint32_t rows : {1u, 17u, 128u, 512u}) {
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {rows, 4096}, &facts,
                                    &error))
        << error;
    EXPECT_EQ(facts.specialized_decode, rows > 1);
    facts.source +=
        "\nconfig.def @loom_port.publication.raw_first = 200006 : i32\n"
        "config.def @loom_port.publication.terminal_id = 200006 : i32\n";
    const std::string root_name = rows == 1
                                      ? "generated.inkling2_loop_epoch"
                                      : "generated.inkling2_loop_decode_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root_name.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_EQ(Text(module.get()).find("template.apply"), std::string::npos);
    Observe(module.get(), "inkling-direct-decode-t" + std::to_string(rows),
            false, {}, root_name);
  }
}

TEST_P(LinkedConfigTest,
       InklingVocabularyAndCodecVariantsMaterializeBothRoots) {
  for (const auto V : {256u, 1025u, 262144u}) {
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(
        hrx::model::testing::Inkling2Catalog(V - 1, V, V == 1025 ? 24 : 0,
                                             V == 1025),
        &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "variant", {17, 512}, &facts, &error))
        << error;
    facts.source += "config.def @loom_port.publication.raw_first = 1 : i32\n"
                    "config.def @loom_port.publication.terminal_id = 1 : i32\n";
    for (const char *root : {"generated.inkling2_loop_epoch",
                             "generated.inkling2_loop_decode_epoch"}) {
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source,
          {Fragment("lib/architectures/inkling2_loop", "implementation"),
           Fragment("lib/platforms/amdgpu/gfx11/experts",
                    "inkling2_implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
          {root}, true, &raw, &error))
          << V << ": " << error;
      Module module(raw, loomc_module_release);
      const auto text = Text(module.get());
      EXPECT_EQ(text.find("template.apply"), std::string::npos);
      if (V == 1025) {
        EXPECT_NE(text.find("kernel.launch @llm.embedding.ordinary_f32_kernel"),
                  std::string::npos);
        EXPECT_NE(text.find("kernel.launch @ggml_linear_q6k_q8_1_x4"),
                  std::string::npos);
      }
      Observe(module.get(), "inkling-v" + std::to_string(V), false, {}, root);
    }
  }
}

TEST_P(LinkedConfigTest, InklingRawEpsilonDoesNotChangeSelectedNormalization) {
  std::string baseline;
  for (const auto epsilon : {1e-6, 1e-3, 1e-12}) {
    auto catalog = hrx::model::testing::Inkling2Catalog();
    for (auto &field : catalog.metadata)
      if (field.key == "inkling2_loop.attention.layer_norm_rms_epsilon")
        field.scalar = epsilon;
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ASSERT_DOUBLE_EQ(descriptor.rms_epsilon, epsilon);
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {17, 512}, &facts, &error))
        << error;
    facts.source +=
        "config.def @loom_port.publication.raw_first = 200006 : i32\n"
        "config.def @loom_port.publication.terminal_id = 200006 : i32\n";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/inkling2_loop", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11/experts",
                  "inkling2_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {"generated.inkling2_loop_epoch",
         "generated.inkling2_loop_decode_epoch"},
        true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(text.find("llm.decoder.rmsnorm_active"), std::string::npos);
    EXPECT_NE(text.find("llm.decoder.output_norm_last"), std::string::npos);
    if (epsilon == 1e-6)
      baseline = text;
    EXPECT_TRUE(text == baseline)
        << "raw epsilon must not alter any selected operand";
    Observe(module.get(), "inkling-epsilon-" + std::to_string(epsilon), false,
            {}, "generated.inkling2_loop_epoch");
  }
}

TEST_P(LinkedConfigTest, Qwen35FusedGdnRowsKeepOnePhysicalWeightPerPair) {
  auto products = AttentionProducts();
  products.push_back(Product(
      "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
  products.push_back(Product("lib/platforms/amdgpu/gfx11/wmma_abi.loombc"));
  const auto descriptor = hrx::loom_port::testing::WithFusedGdnInputs(
      hrx::loom_port::testing::QwenModelFacts(), true, true);
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {1, 32768}, &facts, &error))
      << error;
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProducts(
      context.get(), workspace.get(),
      facts.source + hrx::loom_port::testing::StopFacts({}), products,
      {"generated.qwen_epoch"}, true, &raw, &error))
      << error;
  Module module(raw, loomc_module_release);
  ASSERT_NE(module, nullptr);
  const auto count = [&](std::string_view name) {
    return std::count_if(facts.parameters.begin(), facts.parameters.end(),
                         [&](const auto &p) { return p.tensor.name == name; });
  };
  EXPECT_EQ(count("blk.0.attn_qkv_gate.weight"), 1);
  EXPECT_EQ(count("blk.0.ssm_beta_alpha.weight"), 1);
  EXPECT_EQ(count("blk.0.attn_qkv.weight"), 0);
  EXPECT_EQ(count("blk.0.attn_gate.weight"), 0);
  EXPECT_EQ(count("blk.0.ssm_beta.weight"), 0);
  EXPECT_EQ(count("blk.0.ssm_alpha.weight"), 0);
}

TEST_P(LinkedConfigTest, Qwen35OutputEncodingsSelectHeadProjection) {
  auto products = AttentionProducts();
  products.push_back(Product(
      "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
  products.push_back(Product("lib/platforms/amdgpu/gfx11/wmma_abi.loombc"));
  for (const auto &[tag, kernel] :
       std::initializer_list<std::pair<uint32_t, const char *>>{
           {8, "ggml_linear_q8_0"},
           {12, "ggml_linear_q4k"},
           {13, "llm.platform.q5k_decode_q8"},
           {14, "ggml_linear_q6k"},
           {30, "llm.projection.bf16_rows_kernel"},
           {41, "llm.projection.q1_0_rows2"},
           {42, "ggml_ultralow_q8_1_x4"},
           {1, nullptr}}) {
    SCOPED_TRACE(tag);
    auto descriptor = hrx::loom_port::testing::QwenModelFacts();
    for (auto &binding : descriptor.globals) {
      if (binding.role != "output" && binding.role != "token_embedding")
        continue;
      binding.tensor.storage_type = tag;
      ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
          tag, descriptor.embedding_width, descriptor.vocabulary_size,
          &binding.tensor.byte_size));
    }
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {1, 512}, &facts, &error))
        << error;
    loomc_module_t *raw = nullptr;
    const bool linked = LinkConfiguredProducts(
        context.get(), workspace.get(),
        facts.source + hrx::loom_port::testing::StopFacts({}), products,
        {"generated.qwen_epoch"}, true, &raw, &error);
    Module module(raw, loomc_module_release);
    EXPECT_EQ(linked, kernel != nullptr) << error;
    if (!kernel) {
      EXPECT_NE(error.find("loom_port.qwen.output_encoding"), std::string::npos)
          << error;
      continue;
    }
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    if (tag == 42)
      EXPECT_NE(text.find("kernel.launch @llm.embedding.gather_f32_kernel"),
                std::string::npos);
    const std::string launch_prefix = std::string("kernel.launch @") + kernel;
    std::istringstream lines(text);
    std::string line;
    bool writes_logits = false;
    while (std::getline(lines, line)) {
      if (line.find(launch_prefix) != std::string::npos &&
          line.find("%logits") != std::string::npos) {
        writes_logits = true;
        break;
      }
    }
    EXPECT_TRUE(writes_logits) << launch_prefix;
    EXPECT_EQ(text.find("kernel.launch @qwen38_output_normalize_q8") ==
                  std::string::npos,
              tag == 30);
  }
}

TEST(ArchitectureRegistry, GatedDeltaRetainsCustomHostManagedStateBoundary) {
  for (const char *family : {"qwen35", "qwen35moe"}) {
    const auto *entry = SelectArchitecture(family);
    ASSERT_NE(entry, nullptr);
    ASSERT_EQ(entry->roots.size(), 10u);
    EXPECT_STREQ(entry->roots[0], "generated.qwen_epoch");
    EXPECT_STREQ(entry->roots[1], "generated.qwen_decode_epoch");
    for (size_t i = 0, rows = 2; i < 8; ++i, rows *= 2) {
      const auto expected =
          "generated.qwen_t" + std::to_string(rows) + "_epoch";
      EXPECT_STREQ(entry->roots[i + 2], expected.c_str());
    }
    EXPECT_STREQ(entry->decode_root, entry->roots[1]);
    EXPECT_EQ(entry->publication_layout, PublicationLayout::kHostManaged);
    ASSERT_EQ(entry->runtime_pool_keys.size(), 1u);
    EXPECT_STREQ(entry->runtime_pool_keys[0],
                 "loom_port.attention.pool_capacity");
  }
}

TEST_P(LinkedConfigTest, LagunaPrefillPreservesActualWindowMapAndLatePool) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::laguna::Catalog(5), &descriptor, &error))
      << error;
  ConfigurationSettings settings{32, 1024};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/laguna", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("laguna", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.laguna_epoch"}, true, &raw, &error, nullptr, nullptr,
      facts.runtime_pool_defaults))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_softplus_window_bulk["),
      std::string::npos);
  EXPECT_NE(
      text.find(
          "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa6_softplus_window_bulk["),
      std::string::npos);
  EXPECT_NE(text.find("config.get @loom_port.attention.pool_capacity"),
            std::string::npos);
  for (const char *pool : {"1024", "1088"}) {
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
            "softplus-prefill-actual-laguna-pool-" + std::string(pool), false,
            {}, "generated.laguna_epoch");
  }
}

TEST_P(LinkedConfigTest,
       LagunaNativeZeroGridMaterializesWithoutPositiveDispatch) {
  const std::string source = R"(
kernel.decl @llm.attention.window_rows_h128_softplus(%R:index,%QH:index,%KH:index) launch(%KH:index, %layer:index, %layers:index, %C:index, %P:index, %scale:f32, %window: index, %cb:offset, %co:offset, %mo:offset, %epoch:buffer, %map:buffer, %q:buffer, %gate:buffer, %cache:buffer, %out:buffer)
command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%q:buffer,%gate:buffer,%cache:buffer,%out:buffer) {
 %zero=index.constant 0:index
 %one=index.constant 1:index
 %QH=index.constant 64:index
 %KH=index.constant 8:index
 %C=index.constant 64:index
 %scale=scalar.constant 0.088388346135616302:f32
 %cb=index.constant 16:offset
 %co=index.constant 12:offset
 %mo=index.constant 0:offset
 %W=index.constant 512:index
 kernel.launch @llm.attention.window_rows_h128_softplus[%zero,%QH,%KH](%KH, %zero, %one, %C, %zero, %scale, %W, %cb, %co, %mo, %epoch, %map, %q, %gate, %cache, %out):[index, index, index](index, index, index, index, index, f32, index, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)
 command.return
}
)";
  auto module =
      Link(source, {Fragment("lib/architectures/laguna", "implementation"),
                    Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  Observe(module.get(), "laguna-native-zero", false, {64u, 0u, 1u});
}

TEST_P(LinkedConfigTest, LagunaPrefillUnsupportedGeometryKeepsNative) {
  struct Shape {
    int qh, window, pool;
  };
  for (const auto shape :
       {Shape{32, 512, 1088}, Shape{48, 512, 1088}, Shape{64, 512, 960}}) {
    SCOPED_TRACE(std::to_string(shape.qh) + "/" + std::to_string(shape.window) +
                 "/" + std::to_string(shape.pool));
    std::ostringstream source;
    source
        << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
        << "func.def public pure inline @loom_port.config.layer_info(%layer:index)->(index,index,index,index){ %qh=index.constant "
        << shape.qh << ":index\n %width=index.constant " << shape.qh * 128
        << ":index\n %W=index.constant " << shape.window
        << ":index\n %local=index.constant 1:index\n func.return %qh,%width,%W,%local:index,index,index,index }\n"
        << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
        << "%kind=index.constant 1:index\n%H=index.constant 128:index\n%rows=index.constant 32:index\n%qh=index.constant "
        << shape.qh
        << ":index\n%kh=index.constant 8:index\n%layer=index.constant 0:index\n%layers=index.constant 1:index\n%C=index.constant 1024:index\n%P=index.constant "
        << shape.pool << ":index\n%W=index.constant " << shape.window
        << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 16:offset\n%co=index.constant 12:offset\n%mo=index.constant 4:offset\n"
        << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
    auto module = Link(
        source.str(),
        {Fragment("lib/architectures/laguna", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_h128_implementation")});
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_NE(
        text.find("kernel.launch @llm.attention.window_rows_h128_softplus["),
        std::string::npos);
    for (const auto *leaf : {"gqa8", "gqa6"})
      EXPECT_EQ(
          text.find(
              std::string(
                  "kernel.launch @llm.platform.attention.flash_prefill_h128_") +
              leaf + "_softplus_window_bulk["),
          std::string::npos);
    Observe(module.get(),
            "laguna-native-fallback-" + std::to_string(shape.qh) + "-" +
                std::to_string(shape.pool),
            false);
  }
}

TEST_P(LinkedConfigTest, LearnedSinkPrefillKeepsTypedBindingAndFallback) {
  struct Case {
    int h, rows, qh, kh, window, pool;
    bool bulk;
  };
  for (const auto c : {Case{128, 32, 32, 4, 513, 576, true},
                       {64, 32, 64, 8, 128, 576, true},
                       {128, 16, 32, 4, 0, 576, false},
                       {64, 1, 64, 8, 128, 576, false},
                       {128, 32, 16, 4, 513, 576, false},
                       {64, 32, 64, 8, 128, 448, false}}) {
    SCOPED_TRACE(std::to_string(c.h) + "/" + std::to_string(c.rows) + "/" +
                 std::to_string(c.pool));
    std::ostringstream source;
    source
        << "template.decl @llm.attention.decode_sink_rows(%H:index,%R:index,%QH:index,%KH:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:view<[%QH]xf32>,%out:buffer)\n"
        << "command.def public @proof.root() launch(%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%sinks:buffer,%out:buffer){\n"
        << "%H=index.constant " << c.h << ":index\n%R=index.constant " << c.rows
        << ":index\n%QH=index.constant " << c.qh
        << ":index\n%KH=index.constant " << c.kh
        << ":index\n%C=index.constant 512:index\n%W=index.constant " << c.window
        << ":index\n%P=index.constant " << c.pool
        << ":index\n%stride=index.constant " << c.kh * c.h * 2
        << ":offset\n%origin=index.constant 0:offset\n%vo=index.constant "
        << c.pool * c.kh * c.h * 2
        << ":offset\n%scale=scalar.constant 0.125:f32\n%sink_view=buffer.view %sinks[%origin]:buffer -> view<[%QH]xf32>\n"
        << "template.apply<@llm.attention.decode_sink_rows>(%H,%R,%QH,%KH,%C,%W,%P,%scale,%stride,%origin,%vo,%origin,%origin,%origin,%origin,%control,%map,%query,%cache,%sink_view,%out):(index,index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,view<[%QH]xf32>,buffer)\ncommand.return\n}\n";
    auto module = Link(
        source.str(),
        {Fragment("lib/architectures/flint", "implementation"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_paged16_implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_h128_implementation")});
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const auto leaf = "kernel.launch @llm.platform.attention.flash_prefill_h" +
                      std::to_string(c.h) + "_gqa8_sink_window_bulk[";
    EXPECT_EQ(text.find(leaf) != std::string::npos, c.bulk);
    Observe(module.get(),
            "sink-prefill-" + std::to_string(c.h) + "-" +
                std::to_string(c.rows) + "-" + std::to_string(c.qh) + "-" +
                std::to_string(c.pool),
            false);
  }
}

TEST_P(LinkedConfigTest, MusePreparedElementPrefillKeepsFallbackAndZeroGrid) {
  struct Case {
    int rows, qh, kh, capacity, pool, window;
    bool bulk;
  };
  for (const auto c : {Case{32, 32, 2, 512, 576, 0, true},
                       {32, 32, 2, 512, 576, 2048, true},
                       {17, 128, 8, 128, 256, 2048, true},
                       {16, 32, 2, 512, 576, 0, false},
                       {1, 32, 2, 512, 576, 2048, false},
                       {32, 16, 2, 512, 576, 0, false},
                       {32, 32, 2, 512, 448, 0, false},
                       {0, 32, 2, 512, 576, 0, false}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                 std::to_string(c.pool) + "/" + std::to_string(c.window));
    std::ostringstream source;
    source
        << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
        << "func.def public pure inline @loom_port.config.layer_window(%layer:index)->(index,index){ %W=index.constant "
        << c.window << ":index\n %local=index.constant " << int(c.window != 0)
        << ":index\n func.return %W,%local:index,index }\n"
        << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
        << "%kind=index.constant 2:index\n%H=index.constant 128:index\n%rows=index.constant "
        << c.rows << ":index\n%qh=index.constant " << c.qh
        << ":index\n%kh=index.constant " << c.kh
        << ":index\n%layer=index.constant 1:index\n%layers=index.constant 2:index\n%C=index.constant "
        << c.capacity << ":index\n%P=index.constant " << c.pool
        << ":index\n%W=index.constant " << c.window
        << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 256:offset\n%co=index.constant 12:offset\n%mo=index.constant 2048:offset\n"
        << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
    auto module = Link(
        source.str(),
        {Fragment("lib/architectures/muse-glimmer", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11",
                  "attention_h128_implementation")});
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa16_element_window_bulk[") !=
            std::string::npos,
        c.bulk);
    if (c.rows == 0)
      Observe(module.get(), "muse-element-native-zero", false, {32u, 0u, 1u});
    else
      Observe(module.get(),
              "muse-element-" + std::to_string(c.rows) + "-qh" +
                  std::to_string(c.qh) + "-pool" + std::to_string(c.pool) +
                  "-window" + std::to_string(c.window),
              false);
  }
}

TEST_P(LinkedConfigTest, PartialGatedPrefillRetainsMinimumAndStaticExtent) {
  struct Case {
    int rows, qh, kh, capacity, pool, window;
    bool bulk;
  };
  for (const int kind : {0, 2}) {
    for (const auto c : {Case{32, 32, 2, 128, 256, 0, true},
                         {32, 32, 2, 17, 64, 0, true},
                         {32, 32, 2, 16, 64, 0, false},
                         {32, 32, 2, 128, 256, 2048, true},
                         {16, 32, 2, 128, 256, 0, false},
                         {32, 32, 2, 128, 64, 0, false}}) {
      const int heads = kind == 0 ? c.qh / 4 : c.qh;
      SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.qh) + "/" +
                   std::to_string(c.pool) + "/" + std::to_string(c.window));
      std::ostringstream source;
      source
          << "template.decl @llm.attention.decode_gated_rows(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%W:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)\n"
          << "func.def public pure inline @loom_port.config.layer_window(%layer:index)->(index,index){ %W=index.constant "
          << c.window << ":index\n %local=index.constant " << int(c.window != 0)
          << ":index\n func.return %W,%local:index,index }\n"
          << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer){\n"
          << "%kind=index.constant " << kind
          << ":index\n%H=index.constant 128:index\n%rows=index.constant "
          << c.rows << ":index\n%qh=index.constant " << heads
          << ":index\n%kh=index.constant " << c.kh
          << ":index\n%layer=index.constant 1:index\n%layers=index.constant 2:index\n%C=index.constant "
          << c.capacity << ":index\n%P=index.constant " << c.pool
          << ":index\n%W=index.constant " << c.window
          << ":index\n%scale=scalar.constant 0.0883883461356163:f32\n%cb=index.constant 256:offset\n%co=index.constant 12:offset\n%mo=index.constant 2048:offset\n"
          << "template.apply<@llm.attention.decode_gated_rows>(%kind,%H,%rows,%qh,%kh,%layer,%layers,%C,%W,%P,%scale,%cb,%co,%mo,%epoch,%map,%query,%gate,%cache,%out):(index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
      auto module = Link(
          source.str(),
          {Fragment(kind == 0 ? "lib/architectures/lfm3"
                              : "lib/architectures/muse-glimmer",
                    "implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"),
           Fragment("lib/platforms/amdgpu/gfx11",
                    "attention_h128_implementation")});
      ASSERT_NE(module, nullptr);
      const auto text = Text(module.get());
      const std::string leaf =
          kind == 2
              ? "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa16_element_window_bulk["
          : c.window
              ? "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_window_bulk["
              : "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa4_sigmoid_bulk[";
      const auto at = text.find(leaf);
      EXPECT_EQ(at != std::string::npos, c.bulk);
      if (c.bulk) {
        const auto root = text.substr(0, text.find("\nkernel.def"));
        std::smatch minimum;
        ASSERT_TRUE(std::regex_search(
            root, minimum,
            std::regex(R"(index\.cmp uge, [^,\n]+, (%[\w.$]+) : index)")));
        EXPECT_NE(root.find(minimum[1].str() + " = index.constant 17 : index"),
                  std::string::npos);
        const auto args = text.find("](", at) + 2;
        const auto extent = text.substr(args, text.find(',', args) - args);
        EXPECT_NE(root.find(extent + " = index.constant " +
                            std::to_string(c.rows) + " : index"),
                  std::string::npos);
      }
      Observe(module.get(),
              "partial-gate-k" + std::to_string(kind) + "-r" +
                  std::to_string(c.rows) + "-qh" + std::to_string(c.qh) +
                  "-pool" + std::to_string(c.pool) + "-window" +
                  std::to_string(c.window),
              false);
    }
  }
}

TEST_P(LinkedConfigTest, Phi3G3PrefillPreservesPartialFactorsAndLatePool) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::Phi3CatalogWithoutAmplitude(), &descriptor,
      &error))
      << error;
  ASSERT_EQ(descriptor.family, "phi3");
  ASSERT_EQ(descriptor.key_head_width, 128u);
  ASSERT_EQ(descriptor.rope.width, 96u);
  EXPECT_FLOAT_EQ(descriptor.rope.longrope_amplitude, 1.0f);
  for (const auto &layer : descriptor.layers) {
    ASSERT_EQ(layer.query_heads, 24u);
    ASSERT_EQ(layer.kv_heads, 8u);
  }
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  for (const int capacity : {512, 8192}) {
    SCOPED_TRACE(capacity);
    ConfigurationSettings settings{32, uint64_t(capacity)};
    settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
        << error;
    const std::string factor =
        capacity > 4096 ? "rope_factors_long" : "rope_factors_short";
    const std::string other =
        capacity > 4096 ? "rope_factors_short" : "rope_factors_long";
    EXPECT_EQ(std::count_if(facts.parameters.begin(), facts.parameters.end(),
                            [&](const auto &p) { return p.role == factor; }),
              1);
    EXPECT_EQ(std::count_if(facts.parameters.begin(), facts.parameters.end(),
                            [&](const auto &p) { return p.role == other; }),
              0);
    facts.source += hrx::loom_port::testing::StopFacts({});
    std::vector<std::string> products{
        Fragment("lib/architectures/phi3", "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts("phi3", *platform))
      products.push_back(Product(provider));
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products,
        {"generated.phi3_epoch"}, true, &raw, &error, nullptr, nullptr,
        facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_NE(
        Text(module.get())
            .find(
                "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa3_precise_bulk["),
        std::string::npos);
    EXPECT_NE(Text(module.get())
                  .find("config.get @loom_port.attention.pool_capacity"),
              std::string::npos);
    for (const int pool : {capacity, capacity + 64}) {
      const auto value = std::to_string(pool);
      ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
          context.get(), workspace.get(), module.get(),
          {{"loom_port.attention.pool_capacity", value}}, &error))
          << error;
      loomc_module_t *copy = nullptr;
      ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                        loomc_allocator_system(), &copy)));
      Module bound(copy, loomc_module_release);
      loomc_config_binding_t binding{
          loomc_make_cstring_view("loom_port.attention.pool_capacity"),
          loomc_make_cstring_view(value.c_str())};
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
              "ordinary-prefill-gqa3-h128-phi-c" + std::to_string(capacity) +
                  "-pool" + value,
              false, {}, "generated.phi3_epoch");
    }
  }
}

TEST_P(LinkedConfigTest, Phi3NonG3PrefillKeepsNativeOwner) {
  // GQA2 is an admitted custom shape whose prior fallback is raw F32 rows,
  // rather than the ordinary decoder's paired GQA2 arithmetic policy.
  for (uint64_t head : {96, 128}) {
    SCOPED_TRACE(head);
    auto descriptor = hrx::loom_port::testing::Phi3ModelFacts(2, 2048, 8192, 16,
                                                              8, 200064, head);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {32, 512}, &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment("lib/architectures/phi3", "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts("phi3", *platform))
      products.push_back(Product(provider));
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products,
        {"generated.phi3_epoch"}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const char *entry = head == 128 ? "llm.decoder.attention_rows_h128"
                                    : "llm.decoder.attention_rows_compact";
    EXPECT_NE(text.find(std::string("kernel.launch @") + entry + "["),
              std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @llm.platform.attention.flash_prefill_"),
              std::string::npos);
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.attention.h128_gqa2_rows_pair["),
        std::string::npos);
    Observe(module.get(),
            "phi-native-nong3-prefill-gqa2-h" + std::to_string(head), false, {},
            "generated.phi3_epoch");
  }
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
