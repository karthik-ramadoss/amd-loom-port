// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/schedule_router.h"

#include "lib/loom_port/platforms.h"
#include "lib/serving/library_resources.h"
#include "tools/model/model_descriptor.h"
#include "gtest/gtest.h"
#include <filesystem>
#include <fstream>
#include <set>

namespace hrx::loom_port {
namespace {
std::vector<std::string_view> Keys(ScheduleFacts facts) {
  auto keys = SelectEarlyScheduleBindings(facts);
  return {keys.begin(), keys.end()};
}

PlatformProfile OptionalProductsProfile(std::string_view selector) {
  const auto *registered = SelectPlatform(selector);
  auto profile = registered ? *registered : PlatformProfile{};
  profile.products.clear();
  return profile;
}

TEST(ScheduleRouter, RetainsTheOrderedEarlyBindings) {
  const std::vector<std::string_view> baseline_attention{
      "llm.platform.attention.compact_h64",
      "llm.platform.attention.wide_split_rows",
  };
  const auto check_baseline = [&](uint64_t capacity) {
    for (const char *selector : {"amdgpu:gfx11-generic", "amdgpu:gfx1100"}) {
      SCOPED_TRACE(selector);
      const auto *profile = SelectPlatform(selector);
      ASSERT_NE(profile, nullptr);
      EXPECT_EQ(Keys({*profile, capacity}), baseline_attention);
    }
  };
  const std::vector<std::string_view> shared{
      "llm.platform.normalization.flat_scaled_f16_prefill",
      "llm.platform.normalization.fused_q8_prefill",
      "llm.platform.embedding.rms_q8_prefill",
      "llm.platform.routing.parallel_softmax_top8",
      "llm.platform.routing.paired_softmax_prefill",
      "llm.platform.experts.bucket_q8_wmma_enabled",
      "llm.platform.projection.cooperative_raw_singleton",
      "llm.platform.projection.block32_pair_decode",
      "llm.platform.projection.decode_rows_enabled",
      "llm.platform.projection.q6k_wide_singleton",
      "llm.platform.projection.full_count_f16_qkv",
      "llm.platform.normalization.post_add",
      "llm.platform.normalization.branch_residual_decode",
      "llm.platform.attention.paged16.enabled",
      "llm.platform.attention.fused_factor_rope_decode",
      "llm.platform.attention.grouped_h128_decode",
      "llm.platform.attention.inkling2_packed_decode",
      "llm.platform.attention.qsa_score_cohort",
      "loom_port.attention.grouped_h128_gqa7",
      "llm.platform.attention.compact_h64",
      "llm.platform.attention.wide_split_rows",
      "llm.platform.projection.singleton_qkv",
      "llm.platform.projection.q1_0_half_wave",
      "llm.platform.projection.gemma4_singleton_gemv",
      "llm.platform.projection.raw_bulk_prefill",
  };
  const struct {
    uint64_t capacity;
    std::string_view binding;
  } cases[] = {
      {0, {}},
      {4, "llm.platform.projection.split_q8_t4"},
      {8, "llm.platform.projection.split_q8_t8"},
      {32, {}},
      {128, "llm.platform.projection.q4_0_attention_residual"},
      {256, {}},
  };
  for (const auto &[capacity, binding] : cases) {
    auto expected = shared;
    if (capacity == 128)
      expected.insert(expected.begin() + 11,
                      "llm.platform.projection.short_f16_panel_enabled");
    if (!binding.empty())
      expected.push_back(binding);
    expected.push_back("llm.platform.attention.llama_short_split");
    expected.push_back("llm.platform.attention.llama_fused_rope");
    EXPECT_EQ(Keys({*SelectPlatform("amdgpu:gfx1151"), capacity}), expected);
    check_baseline(capacity);
  }
  auto full = shared;
  full.insert(full.begin() + 9,
              {"llm.platform.projection.checked_gated_prefill",
               "llm.platform.projection.donor_q4_prefill_shapes",
               "llm.platform.projection.m256",
               "llm.platform.projection.m128_block32_prefill"});
  full.insert(full.end(), {"llm.platform.attention.direct_flash2",
                           "llm.platform.attention.llama_short_split",
                           "llm.platform.attention.llama_direct_value_cache",
                           "llm.platform.attention.llama_fused_rope"});
  EXPECT_EQ(Keys({*SelectPlatform("amdgpu:gfx1151"), 512}), full);
  check_baseline(512);
}

TEST(ScheduleRouter, SelectsDirectF32ProjectionForTheQualifiedProfile) {
  model::ModelDescriptor model;
  const auto includes_direct_projection = [&](std::string_view selector) {
    const auto plan =
        PlanSchedules(model, {*SelectPlatform(selector), 512}, 4096, true);
    const std::set<std::string_view> products(plan.products.begin(),
                                              plan.products.end());
    return products.count(resources::kGfx11DirectF32Projection) != 0;
  };
  EXPECT_TRUE(includes_direct_projection("amdgpu:gfx1151"));
  EXPECT_FALSE(includes_direct_projection("amdgpu:gfx11-generic"));
}

TEST(ScheduleRouter, AddsH256Flash2ForGlobalGqa4And8Prefill) {
  model::ModelDescriptor model;
  model.key_head_width = model.value_head_width = 256;
  auto &layer = model.layers.emplace_back();
  layer.kind = model::LayerKind::kAttention;
  layer.kv_heads = 2;
  layer.query_heads = 16;
  const auto products = [&](std::string_view platform, uint64_t rows,
                            uint64_t context) {
    return PlanSchedules(model, {OptionalProductsProfile(platform), rows},
                         context, true)
        .products;
  };
  const std::vector<const char *> expected{
      resources::kGfx11AttentionH256Flash2};
  EXPECT_EQ(products("amdgpu:gfx11-generic", 128, 32768), expected);
  EXPECT_TRUE(products("amdgpu:gfx1151", 127, 32768).empty());
  EXPECT_TRUE(products("amdgpu:gfx1151", 128, 65536).empty());
  EXPECT_TRUE(products("vm", 128, 32768).empty());
  layer.kv_heads = 4;
  layer.query_heads = 32;
  EXPECT_EQ(products("amdgpu:gfx1151", 512, 8192), expected);
  layer.query_heads = 16;
  EXPECT_EQ(products("amdgpu:gfx1151", 512, 8192), expected);
  layer.kv_heads = 2;
  layer.query_heads = 8;
  EXPECT_EQ(products("amdgpu:gfx11-generic", 128, 32768), expected);
  layer.query_heads = 12;
  EXPECT_TRUE(products("amdgpu:gfx1151", 512, 8192).empty());
  layer.kv_heads = 4;
  layer.query_heads = 32;
  layer.attention_window = 512;
  EXPECT_TRUE(products("amdgpu:gfx1151", 512, 8192).empty());
}

TEST(ScheduleRouter, AddsChunkedGdnForQualifiedPrefillGeometry) {
  model::ModelDescriptor model;
  auto &ssm = model.ssm.emplace();
  ssm.state_width = 128;
  ssm.key_heads = 16;
  ssm.value_heads = 48;
  auto &layer = model.layers.emplace_back();
  layer.kind = model::LayerKind::kGatedDeltaNet;
  const auto products = [&](std::string_view platform, uint64_t rows) {
    return PlanSchedules(model, {OptionalProductsProfile(platform), rows}, 512,
                         true)
        .products;
  };
  const std::vector<const char *> expected{resources::kGfx11ChunkedGdn};
  EXPECT_EQ(products("amdgpu:gfx11-generic", 128), expected);
  EXPECT_EQ(products("amdgpu:gfx1151", 512), expected);
  EXPECT_TRUE(products("amdgpu:gfx1151", 127).empty());
  EXPECT_TRUE(products("vm", 512).empty());
  ssm.value_heads = 64;
  EXPECT_TRUE(products("amdgpu:gfx1151", 512).empty());
  ssm.value_heads = 16;
  EXPECT_EQ(products("amdgpu:gfx11-generic", 128), expected);
  ssm.state_width = 64;
  EXPECT_TRUE(products("amdgpu:gfx1151", 512).empty());
}

TEST(ScheduleRouter, EachBindingKeyHasOneWinner) {
  for (uint64_t rows : {0, 4, 8, 32, 128, 512}) {
    SCOPED_TRACE(rows);
    const auto keys = Keys({*SelectPlatform("amdgpu:gfx1151"), rows});
    EXPECT_EQ(std::set<std::string_view>(keys.begin(), keys.end()).size(),
              keys.size());
  }
}

TEST(ScheduleRouter, AddsIndexedExpertsOnlyForMatchingOrderedOperands) {
  model::ModelDescriptor model;
  model.routed_experts.emplace();
  model.routed_experts->experts_per_token = 8;
  const auto weight = [](const char *role, uint32_t codec, int64_t k, int64_t n,
                         int64_t experts) {
    model::TensorBinding binding;
    binding.role = role;
    binding.tensor.storage_type = codec;
    binding.tensor.rank = 3;
    binding.tensor.normalized_extents = {k, n, experts, 1};
    return binding;
  };
  auto &layer = model.layers.emplace_back();
  const auto set_shape = [&](int64_t hidden, int64_t ffn, int64_t experts) {
    layer.tensors = {weight("expert_gate", 12, hidden, ffn, experts),
                     weight("expert_up", 12, hidden, ffn, experts),
                     weight("expert_down", 14, ffn, hidden, experts)};
  };
  const auto products = [&](std::string_view platform) {
    return PlanSchedules(model, {OptionalProductsProfile(platform), 512}, 4096,
                         true)
        .products;
  };
  const std::vector<const char *> expected{resources::kGfx11IndexedExpertsR8};
  set_shape(2048, 512, 256);
  EXPECT_EQ(products("amdgpu:gfx11-generic"), expected);
  set_shape(2048, 768, 128);
  EXPECT_EQ(products("amdgpu:gfx1151"), expected);
  EXPECT_TRUE(products("vm").empty());
  set_shape(2048, 1024, 64);
  EXPECT_EQ(products("amdgpu:gfx11-generic"), expected);
  set_shape(2304, 768, 128);
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  set_shape(2048, 640, 128);
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  set_shape(2048, 768, 96);
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  set_shape(2048, 512, 256);
  layer.tensors[2].tensor.storage_type = 12;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[2].tensor.storage_type = 13;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[2].tensor.storage_type = 14;
  layer.tensors[0].tensor.storage_type = 14;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  layer.tensors[0].tensor.storage_type = 12;
  layer.tensors[1].tensor.normalized_extents[1] = 768;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  set_shape(2048, 512, 256);
  layer.tensors[2].tensor.normalized_extents[2] = 128;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
  set_shape(2048, 512, 256);
  model.routed_experts->experts_per_token = 6;
  EXPECT_TRUE(products("amdgpu:gfx11-generic").empty());
}

TEST(ScheduleRouter, SelectsAttentionGeometryAndKeepsUnknownProducts) {
  const std::vector<const char *> products = {
      resources::kGfx11AttentionDecode, resources::kGfx11AttentionH256Schedule,
      resources::kGfx11AttentionH512Schedule,
      resources::kGfx11AttentionH128Gqa2};
  model::ModelDescriptor model;
  model.family = "llama";
  model.key_head_width = model.value_head_width = 128;
  model::LayerDescriptor layer;
  layer.query_heads = 32;
  layer.kv_heads = 8;
  model.layers = {layer, layer};
  model.layers.back().index = 1;
  auto platform = *SelectPlatform("amdgpu:gfx1151");
  platform.products = products;
  ScheduleFacts facts{platform, 512};
  const auto plan = PlanSchedules(model, facts, 4096, true);
  EXPECT_EQ(plan.products, (std::vector<const char *>{
                               resources::kGfx11AttentionDecode,
                               resources::kGfx11AttentionH128Gqa2,
                           }));
  EXPECT_EQ(PlanSchedules(model, facts, 4096, false).products, products);
  model.layers.back().value_head_width = 256;
  EXPECT_EQ(PlanSchedules(model, facts, 4096, true).products, products);

  for (auto &attention : model.layers)
    attention.key_head_width = attention.value_head_width = 64;
  for (auto family : {"lfm2", "qwen2", "qwen3"}) {
    model.family = family;
    EXPECT_EQ(PlanSchedules(model, facts, 4096, true).products, plan.products);
  }
  model.family = "gemma2";
  for (auto &attention : model.layers)
    attention.key_head_width = attention.value_head_width = 128;
  EXPECT_EQ(PlanSchedules(model, facts, 4096, true).products,
            (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                       resources::kGfx11AttentionH512Schedule,
                                       resources::kGfx11AttentionH128Gqa2}));
  model.family = "gemma4";
  model.layers[0].key_head_width = model.layers[0].value_head_width = 256;
  model.layers[1].key_head_width = model.layers[1].value_head_width = 512;
  EXPECT_EQ(
      PlanSchedules(model, facts, 4096, true).products,
      (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                 resources::kGfx11AttentionH512Schedule}));
  model.layers[0].key_head_width = model.layers[0].value_head_width = 128;
  EXPECT_EQ(PlanSchedules(model, facts, 4096, true).products,
            (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                       resources::kGfx11AttentionH512Schedule,
                                       resources::kGfx11AttentionH128Gqa2}));
}
TEST(ScheduleRouterTest, SelectsProductsForTheirConsumerArchitectures) {
  auto platform = *SelectPlatform("amdgpu:gfx1151");
  platform.products = {resources::kGfx11AttentionDecode,
                       resources::kGfx11AttentionPaged16,
                       resources::kGfx11Inkling2};
  model::ModelDescriptor model;
  for (bool selective : {false, true}) {
    for (const char *family : {"gemma3", "gemma4", "flint", "spark2_5"}) {
      model.family = family;
      EXPECT_EQ(PlanSchedules(model, {platform, 512}, 4096, selective).products,
                (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                           resources::kGfx11AttentionPaged16}));
    }
    model.family = "inkling2_loop";
    EXPECT_EQ(PlanSchedules(model, {platform, 512}, 4096, selective).products,
              (std::vector<const char *>{resources::kGfx11AttentionDecode,
                                         resources::kGfx11Inkling2}));
    model.family = "llama";
    EXPECT_EQ(PlanSchedules(model, {platform, 512}, 4096, selective).products,
              (std::vector<const char *>{resources::kGfx11AttentionDecode}));
  }
}

TEST(ScheduleRouter, InheritsSchedulesFromSyntheticGpuCapabilities) {
  constexpr const char *narrow = "test-gpu/narrow.loombc";
  constexpr const char *wide = "test-gpu/wide.loombc";
  constexpr const char *flash = "test-gpu/flash2.loombc";
  constexpr const char *binding = "test-gpu.prefill";
  PlatformProfile synthetic{
      "test-gpu:second",
      "test-gpu",
      "test-gpu/targets.loombc",
      nullptr,
      {narrow, wide},
      {.attention_narrow = narrow,
       .attention_wide = wide,
       .attention_h256_flash2 = flash},
      {},
      {.early_bindings = {{binding, 128}}},
  };
  EXPECT_EQ(SelectPlatform(synthetic.selector), nullptr);

  model::ModelDescriptor model;
  auto &layer = model.layers.emplace_back();
  layer.kind = model::LayerKind::kAttention;
  layer.key_head_width = layer.value_head_width = 256;
  layer.kv_heads = 2;
  layer.query_heads = 16;

  const auto enabled = PlanSchedules(model, {synthetic, 128}, 4096, true);
  EXPECT_EQ(enabled.products, (std::vector<const char *>{wide, flash}));
  EXPECT_EQ(enabled.early_bindings, std::vector<const char *>{binding});
  EXPECT_TRUE(PlanSchedules(model, {synthetic, 512}, 4096, true)
                  .early_bindings.empty());

  synthetic.capabilities.attention_h256_flash2 = nullptr;
  synthetic.tuning.early_bindings.clear();
  const auto disabled = PlanSchedules(model, {synthetic, 128}, 4096, true);
  EXPECT_EQ(disabled.products, std::vector<const char *>{wide});
  EXPECT_TRUE(disabled.early_bindings.empty());
}

TEST(PlatformProfile, ResolvesLiveAndOfflineTargets) {
  const auto *generic = SelectPlatform("amdgpu:gfx11-generic");
  const auto *halo = SelectPlatform("amdgpu:gfx1151");
  EXPECT_EQ(ResolvePlatform("auto", {}).profile, generic);
  EXPECT_EQ(ResolvePlatform("auto", {110000}).profile, generic);
  EXPECT_EQ(ResolvePlatform("auto", {110501, 110501}).profile, halo);
  EXPECT_EQ(ResolvePlatform("auto", {110000, 110501}).profile, nullptr);
  EXPECT_EQ(ResolvePlatform("auto", {94002}).profile, nullptr);
  EXPECT_EQ(ResolvePlatform("amdgpu:gfx1151", {94002}).profile, halo);
  const auto *desktop = SelectPlatform("amdgpu:gfx1100");
  ASSERT_NE(desktop, nullptr);
  ASSERT_NE(generic, nullptr);
  EXPECT_EQ(ResolvePlatform("amdgpu:gfx1100", {110501}).profile, desktop);
  EXPECT_STREQ(desktop->targets, resources::kGfx1100Targets);
  EXPECT_NE(std::string_view(desktop->targets), generic->targets);
  for (const uint64_t capacity : {1, 512})
    EXPECT_EQ(Keys({*desktop, capacity}),
              (std::vector<std::string_view>{
                  "llm.platform.attention.compact_h64",
                  "llm.platform.attention.wide_split_rows"}));
  EXPECT_EQ(desktop->products, generic->products);
  const auto *rdna4 = SelectPlatform("amdgpu:gfx1201");
  ASSERT_NE(rdna4, nullptr);
  EXPECT_EQ(ResolvePlatform("amdgpu:gfx1201", {}).profile, rdna4);
  EXPECT_STREQ(rdna4->targets, resources::kGfx1201Targets);
  EXPECT_EQ(rdna4->isa.mma, MmaAbi::kWmmaGfx12);
  EXPECT_STREQ(rdna4->mma_product, resources::kWmmaGfx12);
  EXPECT_EQ(rdna4->products,
            (std::vector<const char *>{resources::kPortableDense,
                                       resources::kPortableRecurrent}));
  EXPECT_EQ(Keys({*rdna4, 512}).back(), "llm.platform.projection.opaque_mma");
  EXPECT_EQ(ResolvePlatform("auto", {120001}).profile, nullptr);
  EXPECT_EQ(ResolvePlatform("invalid", {}).profile, nullptr);
}

#ifdef __linux__
TEST(PlatformProfile, LinuxOfflineDiscoveryIgnoresVisibility) {
  const auto inaccessible = [](const char *) { return false; };
  const auto accessible = [](const char *) { return true; };
  const auto unexpected_lookup = [](const char *) -> const char * {
    ADD_FAILURE() << "Offline discovery must bypass visibility filters";
    return "0";
  };
  const auto *generic = SelectPlatform("amdgpu:gfx11-generic");
  // An invalid topology path must never be probed without KFD.
  EXPECT_EQ(platform_internal::DetectLinuxPlatform(
                "/dev/null/no-topology", inaccessible, unexpected_lookup)
                .profile,
            generic);
  EXPECT_EQ(
      platform_internal::DetectLinuxPlatform("/proc/self/loom-port-no-topology",
                                             accessible, unexpected_lookup)
          .profile,
      generic);
}

TEST(PlatformProfile, LinuxDiscoveryIgnoresEmptyVisibility) {
  namespace fs = std::filesystem;
  const auto topology =
      fs::path(testing::TempDir()) / "loom-port-platform-nodes";
  ASSERT_TRUE(fs::create_directories(topology / "0") ||
              fs::is_directory(topology / "0"));
  std::ofstream(topology / "0" / "properties")
      << "gfx_target_version 110501\ndrm_render_minor 128\n";
  const auto accessible = [](const char *) { return true; };
  const auto empty_environment = [](const char *) { return ""; };
  const auto set_environment = [](const char *) { return "0"; };
  EXPECT_EQ(platform_internal::DetectLinuxPlatform(topology.c_str(), accessible,
                                                   empty_environment)
                .profile,
            SelectPlatform("amdgpu:gfx1151"));
  const auto filtered = platform_internal::DetectLinuxPlatform(
      topology.c_str(), accessible, set_environment);
  EXPECT_EQ(filtered.profile, nullptr);
  EXPECT_NE(filtered.diagnostic.find("ROCR_VISIBLE_DEVICES"),
            std::string::npos);
}
#endif

TEST(PlatformProfile, DeviceTuningCannotMakeOtherMmaAbisLegal) {
  auto tuned = *SelectPlatform("amdgpu:gfx1151");
  const auto *generic = SelectPlatform("amdgpu:gfx11-generic");
  EXPECT_EQ(generic->isa.mma, tuned.isa.mma);
  EXPECT_TRUE(tuned.isa.Supports(tuned.capabilities.required_isa));
  model::ModelDescriptor model;
  EXPECT_FALSE(PlanSchedules(model, {tuned, 128}, 4096, true).products.empty());
  tuned.isa = {true, true, MmaAbi::kWmmaGfx12, true};
  EXPECT_FALSE(tuned.isa.Supports(tuned.capabilities.required_isa));
  EXPECT_TRUE(PlanSchedules(model, {tuned, 128}, 4096, true).products.empty());
  tuned.isa = {false, true, MmaAbi::kMfmaGfx942, true};
  EXPECT_FALSE(tuned.isa.Supports(tuned.capabilities.required_isa));
}

TEST(ScheduleRouter, ExplicitSpirvUsesPortableProviders) {
  const auto *platform = SelectPlatform("spirv:vulkan1.3");
  const auto *cooperative = SelectPlatform("spirv:vulkan1.3+coopmat");
  ASSERT_NE(platform, nullptr);
  ASSERT_NE(cooperative, nullptr);
  EXPECT_EQ(cooperative->isa.mma, MmaAbi::kNone);
  EXPECT_STREQ(cooperative->targets, resources::kSpirvTargets);
  const std::vector<std::string_view> portable_bindings = {
      "llm.platform.projection.portable",
      "llm.platform.normalization.portable_fusion",
      "llm.platform.routing.portable_dot",
      "llm.platform.routing.portable_weighted_sum",
      "llm.platform.experts.portable_math",
      "llm.platform.attention.portable_fused_prepare",
      "llm.routing.separate_accumulation",
      "llm.platform.separate_multiply_add",
      "llm.platform.projection.q1_qkv_direct_load",
      "llm.platform.attention.inkling2_packed_head"};

  auto expected_products = platform->products;
  expected_products.push_back(resources::kPortableAttentionMma);
  EXPECT_EQ(cooperative->products, expected_products);
  auto cooperative_bindings = portable_bindings;
  cooperative_bindings.push_back("llm.platform.projection.opaque_mma");
  cooperative_bindings.push_back("llm.platform.projection.fused_gated_mma");
  EXPECT_EQ(Keys({*cooperative, 512}), cooperative_bindings);
  EXPECT_EQ(SelectPlatform("spirv"), platform);
  EXPECT_EQ(ResolvePlatform("spirv", {110501}).profile, platform);
  EXPECT_EQ(ResolvePlatform("auto", {110501}).profile,
            SelectPlatform("amdgpu:gfx1151"));
  EXPECT_EQ(ResolvePlatform("auto", {}).profile,
            SelectPlatform("amdgpu:gfx11-generic"));
  EXPECT_EQ(platform->isa.mma, MmaAbi::kNone);
  EXPECT_TRUE(platform->isa.wave32);
  EXPECT_TRUE(platform->isa.wave64);
  EXPECT_FALSE(platform->isa.dot4);
  EXPECT_EQ(platform->mma_product, nullptr);
  EXPECT_STREQ(platform->targets, resources::kSpirvTargets);
  ASSERT_EQ(platform->products.size(), 2u);
  EXPECT_STREQ(platform->products[0], resources::kPortableDense);
  EXPECT_STREQ(platform->products[1], resources::kPortableRecurrent);
  EXPECT_STREQ(platform->capabilities.grouped_experts,
               resources::kPortableExperts);
  model::ModelDescriptor model;
  EXPECT_EQ(PlanSchedules(model, {*platform, 512}, 4096, true).products.size(),
            2u);
  model.routed_experts.emplace();
  const auto routed = PlanSchedules(model, {*platform, 512}, 4096, true);
  ASSERT_EQ(routed.products.size(), 3u);
  EXPECT_STREQ(routed.products.back(), resources::kPortableExperts);

  const auto routed_cooperative =
      PlanSchedules(model, {*cooperative, 512}, 4096, true);
  EXPECT_STREQ(routed_cooperative.products.back(), resources::kPortableExperts);
  EXPECT_EQ(Keys({*platform, 512}), portable_bindings);
}

TEST(ScheduleRouter, ExplicitSpirvCooperativeExpertsUseBucketedProvider) {
  const auto *platform = SelectPlatform("spirv:vulkan1.3+coop-experts");
  ASSERT_NE(platform, nullptr);
  model::ModelDescriptor model;
  EXPECT_EQ(PlanSchedules(model, {*platform, 512}, 4096, true).products.size(),
            2u);
  model.routed_experts.emplace();
  const auto routed = PlanSchedules(model, {*platform, 512}, 4096, true);
  ASSERT_EQ(routed.products.size(), 3u);
  EXPECT_STREQ(routed.products.back(), resources::kPortableCooperativeExperts);
}

TEST(ScheduleRouter, ExplicitSpirvCombinesCooperativePrefillAndExperts) {
  const auto *prefill = SelectPlatform("spirv:vulkan1.3+coopmat");
  const auto *combined = SelectPlatform("spirv:vulkan1.3+coopmat+coop-experts");
  ASSERT_NE(prefill, nullptr);
  ASSERT_NE(combined, nullptr);
  EXPECT_EQ(Keys({*combined, 512}), Keys({*prefill, 512}));
  EXPECT_EQ(combined->products, prefill->products);
  model::ModelDescriptor model;
  const auto dense = PlanSchedules(model, {*combined, 512}, 4096, true);
  EXPECT_EQ(dense.products,
            PlanSchedules(model, {*prefill, 512}, 4096, true).products);
  model.routed_experts.emplace();
  const auto routed = PlanSchedules(model, {*combined, 512}, 4096, true);
  auto expected = dense.products;
  expected.push_back(resources::kPortableCooperativeExperts);
  EXPECT_EQ(routed.products, expected);
}

TEST(ScheduleRouter, MaintainedPlatformDiagnosticUsesRegistryOrder) {
  const auto *cooperative = SelectPlatform("spirv:vulkan1.3+coop-matrix");
  ASSERT_NE(cooperative, nullptr);
  ASSERT_EQ(cooperative->products.size(),
            SelectPlatform("spirv")->products.size() + 1);
  EXPECT_STREQ(cooperative->products.back(), resources::kPortableAttentionMma);
  EXPECT_EQ(
      MaintainedPlatforms(),
      "amdgpu:gfx11-generic, amdgpu:gfx1100, amdgpu:gfx1151, amdgpu:gfx1201, "
      "spirv:vulkan1.3, spirv:vulkan1.3+coopmat, "
      "spirv:vulkan1.3+coop-matrix, "
      "spirv:vulkan1.3+coop-experts, spirv:vulkan1.3+coopmat+coop-experts");
}
} // namespace
} // namespace hrx::loom_port
