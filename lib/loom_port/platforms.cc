// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/platforms.h"
#include "lib/serving/library_resources.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#ifdef __linux__
#include <unistd.h>
#endif
#include <utility>

namespace hrx::loom_port {
#ifdef LOOM_PORT_VULKAN_DISCOVERY
bool VulkanSupportsPortableMma();
#endif

namespace {

using BindingGroup = std::initializer_list<EarlyScheduleBinding>;

constexpr BindingGroup kGfx11Attention = {
    {"llm.platform.attention.compact_h64"},
    {"llm.platform.attention.wide_split_rows"},
};

std::vector<EarlyScheduleBinding> Gfx1151EarlyBindings() {
  // Fusion and dispatch choices selected by the Strix Halo recipe.
  const BindingGroup fusion_and_routing = {
      {"llm.platform.normalization.flat_scaled_f16_prefill"},
      {"llm.platform.normalization.fused_q8_prefill"},
      {"llm.platform.embedding.rms_q8_prefill"},
      {"llm.platform.routing.parallel_softmax_top8"},
      {"llm.platform.routing.paired_softmax_prefill"},
  };
  // Projection and expert schedules that depend on gfx11 providers.
  const BindingGroup gfx11_projection_tiles = {
      {"llm.platform.experts.bucket_q8_wmma_enabled"},
      {"llm.platform.projection.cooperative_raw_singleton"},
      {"llm.platform.projection.block32_pair_decode"},
      {"llm.platform.projection.decode_rows_enabled"},
      {"llm.platform.projection.checked_gated_prefill", 512},
      {"llm.platform.projection.donor_q4_prefill_shapes", 512},
      {"llm.platform.projection.m256", 512},
      {"llm.platform.projection.m128_block32_prefill", 512},
      {"llm.platform.projection.q6k_wide_singleton"},
      {"llm.platform.projection.full_count_f16_qkv"},
      {"llm.platform.projection.short_f16_panel_enabled", 128},
  };
  // Residual fusion and specialized attention dispatch on Strix Halo.
  const BindingGroup halo_attention_and_residual = {
      {"llm.platform.normalization.post_add"},
      {"llm.platform.normalization.branch_residual_decode"},
      {"llm.platform.attention.paged16.enabled"},
      {"llm.platform.attention.fused_factor_rope_decode"},
      {"llm.platform.attention.grouped_h128_decode"},
      {"llm.platform.attention.inkling2_packed_decode"},
      {"llm.platform.attention.qsa_score_cohort"},
      {"loom_port.attention.grouped_h128_gqa7"},
  };
  // Strix Halo projection and cache-policy variants. Capacity predicates
  // keep the disjoint row and cache schedules on their qualified roots.
  const BindingGroup halo_projection_and_cache = {
      {"llm.platform.projection.singleton_qkv"},
      {"llm.platform.projection.q1_0_half_wave"},
      {"llm.platform.projection.gemma4_singleton_gemv"},
      {"llm.platform.projection.raw_bulk_prefill"},
      {"llm.platform.projection.split_q8_t4", 4},
      {"llm.platform.projection.split_q8_t8", 8},
      {"llm.platform.projection.q4_0_attention_residual", 128},
      {"llm.platform.attention.direct_flash2", 512},
      {"llm.platform.attention.llama_short_split"},
      {"llm.platform.attention.llama_direct_value_cache", 512},
      {"llm.platform.attention.llama_fused_rope"},
  };
  std::vector<EarlyScheduleBinding> bindings;
  for (const auto &group :
       {fusion_and_routing, gfx11_projection_tiles, halo_attention_and_residual,
        kGfx11Attention, halo_projection_and_cache})
    bindings.insert(bindings.end(), group.begin(), group.end());
  return bindings;
}

const auto &RegisteredPlatforms() {
  static const auto profiles = [] {
    constexpr PlatformIsa isa{true, true, MmaAbi::kWmmaGfx11, true};
    PlatformCapabilities capabilities{
        .attention_narrow = resources::kGfx11AttentionH128Gqa2,
        .attention_wide = resources::kGfx11AttentionH512Schedule,
        .attention_h256_wmma = resources::kGfx11AttentionH256Schedule,
        .attention_paged16 = resources::kGfx11AttentionPaged16,
        .inkling2 = resources::kGfx11Inkling2,
        .indexed_experts_r8 = resources::kGfx11IndexedExpertsR8,
        .attention_h256_flash2 = resources::kGfx11AttentionH256Flash2,
        .chunked_gdn = resources::kGfx11ChunkedGdn,
        .required_isa = isa,
    };
    PlatformProfile generic{
        "amdgpu:gfx11-generic",
        "amdgpu",
        resources::kGfx11Targets,
        resources::kWmmaGfx11,
        {resources::kGfx11AttentionDecode, resources::kGfx11ScaledF16Projection,
         capabilities.attention_h256_wmma, capabilities.attention_wide,
         capabilities.attention_narrow, capabilities.attention_paged16,
         capabilities.inkling2},
        std::move(capabilities),
        isa,
        {.wide_partition_tokens = 32,
         .wide_split_min_context = 128,
         .integer_m256_min_rows = 256,
         .early_bindings = kGfx11Attention},
    };
    // Desktop shares the gfx11 providers and attention bindings.
    auto desktop = generic;
    desktop.selector = "amdgpu:gfx1100";
    desktop.targets = resources::kGfx1100Targets;
    auto tuned = generic;
    tuned.selector = "amdgpu:gfx1151";
    tuned.targets = resources::kGfx1151Targets;
    tuned.products.push_back(resources::kGfx11DirectF32Projection);
    tuned.products.push_back(resources::kGfx1151Recurrent);
    tuned.tuning.early_bindings = Gfx1151EarlyBindings();
    auto rdna4 = PortableDensePlatform("amdgpu:gfx1201", "amdgpu",
                                       resources::kGfx1201Targets);
    rdna4.isa.mma = MmaAbi::kWmmaGfx12;
    rdna4.mma_product = MmaProductFor(rdna4.isa.mma);
    rdna4.products.push_back(resources::kPortableRecurrent);
    rdna4.tuning.early_bindings.push_back(
        {"llm.platform.projection.opaque_mma"});
    auto spirv = PortableDensePlatform("spirv:vulkan1.3", "spirv",
                                       resources::kSpirvTargets);
    spirv.isa.wave64 = true;
    spirv.tuning.early_bindings.push_back(
        {"llm.routing.separate_accumulation"});
    spirv.tuning.early_bindings.push_back(
        {"llm.platform.separate_multiply_add"});
    spirv.tuning.early_bindings.push_back(
        {"llm.platform.projection.q1_qkv_direct_load"});
    spirv.tuning.early_bindings.push_back(
        {"llm.platform.attention.inkling2_packed_head"});
    spirv.products.push_back(resources::kPortableRecurrent);
    spirv.capabilities.grouped_experts = resources::kPortableExperts;
    auto cooperative = spirv;
    cooperative.selector = "spirv:vulkan1.3+coopmat";
    cooperative.products.push_back(resources::kPortableAttentionMma);
    cooperative.tuning.early_bindings.push_back(
        {"llm.platform.projection.opaque_mma"});
    cooperative.tuning.early_bindings.push_back(
        {"llm.platform.projection.fused_gated_mma"});
    auto mla_cooperative = spirv;
    mla_cooperative.selector = "spirv:vulkan1.3+coop-matrix";
    mla_cooperative.products.push_back(resources::kPortableAttentionMma);
    // This explicit profile requires the subgroup 16x16x16 F16/F32
    // cooperative matrix row. Keep generic Vulkan on the scalar fallback.
    auto spirv_cooperative = spirv;
    spirv_cooperative.selector = "spirv:vulkan1.3+coop-experts";
    spirv_cooperative.capabilities.grouped_experts =
        resources::kPortableCooperativeExperts;
    auto cooperative_all = cooperative;
    cooperative_all.selector = "spirv:vulkan1.3+coopmat+coop-experts";
    cooperative_all.capabilities.grouped_experts =
        spirv_cooperative.capabilities.grouped_experts;
    return std::array{std::move(generic),         std::move(desktop),
                      std::move(tuned),           std::move(rdna4),
                      std::move(spirv),           std::move(cooperative),
                      std::move(mla_cooperative), std::move(spirv_cooperative),
                      std::move(cooperative_all)};
  }();
  return profiles;
}

} // namespace

const char *MmaProductFor(MmaAbi abi) {
  switch (abi) {
  case MmaAbi::kWmmaGfx11:
    return resources::kWmmaGfx11;
  case MmaAbi::kWmmaGfx12:
    return resources::kWmmaGfx12;
  case MmaAbi::kNone:
  case MmaAbi::kMfmaGfx942:
  case MmaAbi::kMfmaGfx950:
    return nullptr;
  }
  return nullptr;
}

PlatformProfile PortableDensePlatform(const char *selector, const char *backend,
                                      const char *targets) {
  constexpr PlatformIsa wave32{.wave32 = true};
  return {
      selector,
      backend,
      targets,
      nullptr,
      {resources::kPortableDense},
      {.required_isa = wave32},
      wave32,
      {.early_bindings = {{"llm.platform.projection.portable"},
                          {"llm.platform.normalization.portable_fusion"},
                          {"llm.platform.routing.portable_dot"},
                          {"llm.platform.routing.portable_weighted_sum"},
                          {"llm.platform.experts.portable_math"},
                          {"llm.platform.attention.portable_fused_prepare"}}}};
}

uint64_t ServingPrefillCapacity(const PlatformProfile &platform,
                                std::string_view family, uint64_t requested,
                                uint64_t context_capacity) {
  // gfx1151 RADV can reset the compute ring during a full GPT-OSS P512
  // epoch. Two P256 epochs retire separately with the same retained KV cache.
  // Leave invalid requests to the ordinary configuration validator.
  if (family == "gpt-oss" && std::string_view(platform.backend) == "spirv" &&
      requested <= 512 && requested <= context_capacity)
    return std::min<uint64_t>(requested, 256);
  return requested;
}
const PlatformProfile *SelectPlatform(std::string_view selector) {
  if (selector == "spirv")
    selector = "spirv:vulkan1.3";
  for (const auto &profile : RegisteredPlatforms()) {
    if (selector == profile.selector)
      return &profile;
  }
  return nullptr;
}

std::string MaintainedPlatforms() {
  std::string selectors;
  for (const auto &profile : RegisteredPlatforms()) {
    if (!selectors.empty())
      selectors += ", ";
    selectors += profile.selector;
  }
  return selectors;
}

PlatformResolution ResolvePlatform(std::string_view requested,
                                   const std::vector<uint32_t> &live_targets) {
  if (requested != "auto") {
    if (const auto *profile = SelectPlatform(requested))
      return {profile, {}};
    return {nullptr, "unsupported platform '" + std::string(requested) +
                         "'; maintained platforms: " + MaintainedPlatforms()};
  }
  if (live_targets.empty())
    return {
        SelectPlatform("amdgpu:gfx11-generic"),
        "no accessible AMD GPU detected; using the offline gfx11-generic recipe"};
  const auto target = live_targets.front();
  if (std::any_of(live_targets.begin(), live_targets.end(),
                  [target](uint32_t other) { return target != other; }))
    return {
        nullptr,
        "different live AMD GPU targets detected; select --platform explicitly"};
  // KFD reports AMD GPU target IDs. Explicit selectors use the full registry.
  const auto *profile = target == 110501 ? SelectPlatform("amdgpu:gfx1151")
                        : target / 10000 == 11
                            ? SelectPlatform("amdgpu:gfx11-generic")
                            : nullptr;
  if (!profile)
    return {nullptr, "no maintained recipe for live AMD GPU target " +
                         std::to_string(target) +
                         "; select --platform for offline export"};
  return {profile, "detected AMD GPU target " + std::to_string(target) +
                       "; using " + profile->selector};
}

#ifdef __linux__
PlatformResolution
platform_internal::DetectLinuxPlatform(const char *topology_nodes,
                                       bool (*can_access)(const char *),
                                       const char *(*getenv)(const char *)) {
  if (!can_access("/dev/kfd"))
    return ResolvePlatform("auto", {});
  std::vector<uint32_t> targets;
  std::error_code error;
  namespace fs = std::filesystem;
  fs::directory_iterator nodes(topology_nodes, error);
  for (; !error && nodes != fs::directory_iterator(); nodes.increment(error)) {
    std::ifstream properties(nodes->path() / "properties");
    std::string key;
    uint32_t target = 0;
    uint32_t render_minor = 0;
    uint32_t value;
    while (properties >> key >> value) {
      if (key == "gfx_target_version")
        target = value;
      if (key == "drm_render_minor")
        render_minor = value;
    }
    const auto render_node = "/dev/dri/renderD" + std::to_string(render_minor);
    if (target && render_minor && can_access(render_node.c_str()))
      targets.push_back(target);
  }
  if (error && error != std::errc::no_such_file_or_directory)
    return {nullptr,
            "cannot enumerate AMD GPU topology; select --platform explicitly"};
  if (targets.empty())
    return ResolvePlatform("auto", targets);
  // KFD sysfs has no process-local ordinals. A runtime visibility filter must
  // be resolved by the caller rather than guessed from physical node order.
  for (const char *visibility :
       {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL", "HSA_OVERRIDE_GFX_VERSION"})
    if (const auto *value = getenv(visibility); value && *value)
      return {nullptr, std::string(visibility) +
                           " is set; select --platform explicitly"};
  return ResolvePlatform("auto", targets);
}
#endif

PlatformResolution DetectPlatform(std::string_view requested) {
  if (requested == "spirv") {
#ifdef LOOM_PORT_VULKAN_DISCOVERY
    if (VulkanSupportsPortableMma())
      return {SelectPlatform("spirv:vulkan1.3+coopmat"),
              "using Vulkan cooperative-matrix prefill"};
#endif
    return {
        SelectPlatform("spirv:vulkan1.3"),
        "using portable Vulkan prefill (no compatible cooperative-matrix device detected)"};
  }
#ifdef __linux__
  if (requested == "auto")
    return platform_internal::DetectLinuxPlatform(
        "/sys/class/kfd/kfd/topology/nodes",
        [](const char *path) { return access(path, R_OK | W_OK) == 0; },
        [](const char *name) -> const char * { return std::getenv(name); });
#endif
  return ResolvePlatform(requested, {});
}

} // namespace hrx::loom_port
