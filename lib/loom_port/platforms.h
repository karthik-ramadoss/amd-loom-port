// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_PLATFORMS_H_
#define LOOM_PORT_LIB_LOOM_PORT_PLATFORMS_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::loom_port {

struct EarlyScheduleBinding {
  const char *key;
  // Zero enables the binding for every prefill capacity.
  uint64_t capacity = 0;
};

enum class MmaAbi { kNone, kWmmaGfx11, kWmmaGfx12, kMfmaGfx942, kMfmaGfx950 };

// Returns the mandatory numerical provider for an implemented MMA ABI.
// Unsupported and kNone ABIs have no provider.
const char *MmaProductFor(MmaAbi abi);

struct PlatformIsa {
  bool wave32 = false;
  bool wave64 = false;
  MmaAbi mma = MmaAbi::kNone;
  bool dot4 = false;

  bool Supports(const PlatformIsa &required) const {
    return (!required.wave32 || wave32) && (!required.wave64 || wave64) &&
           (required.mma == MmaAbi::kNone || required.mma == mma) &&
           (!required.dot4 || dot4);
  }
};

struct PlatformTuning {
  uint32_t wide_partition_tokens = 0;
  uint32_t wide_split_min_context = 0;
  uint32_t integer_m256_min_rows = 0;
  std::vector<EarlyScheduleBinding> early_bindings;
};

struct PlatformCapabilities {
  // Optional stock products with geometry or model-family constraints.
  const char *attention_narrow = nullptr;
  const char *attention_wide = nullptr;
  const char *attention_h256_wmma = nullptr;
  const char *attention_paged16 = nullptr;
  const char *inkling2 = nullptr;

  // Optional products added only when the workload qualifies.
  const char *indexed_experts_r8 = nullptr;
  const char *grouped_experts = nullptr;
  const char *attention_h256_flash2 = nullptr;
  const char *chunked_gdn = nullptr;
  PlatformIsa required_isa;
};

// A maintained generation recipe, not a physical device or a numerical policy.
struct PlatformProfile {
  const char *selector;
  const char *backend;
  const char *targets;
  // Mandatory hardware-fragment implementation for non-kNone MMA profiles.
  // This product is part of the numerical ABI and is never schedule-pruned.
  const char *mma_product;
  std::vector<const char *> products;
  PlatformCapabilities capabilities;
  PlatformIsa isa;
  PlatformTuning tuning;
};

// Wave32 dense numerical recipe with a caller-supplied physical target product.
// The target must export wave32 and greedy (both with a 32-lane subgroup).
PlatformProfile PortableDensePlatform(const char *selector, const char *backend,
                                      const char *targets);

// Bounds a serving epoch without changing the accepted logical prompt length.
uint64_t ServingPrefillCapacity(const PlatformProfile &platform,
                                std::string_view family, uint64_t requested,
                                uint64_t context_capacity);
const PlatformProfile *SelectPlatform(std::string_view selector);
std::string MaintainedPlatforms();

struct PlatformResolution {
  const PlatformProfile *profile;
  std::string diagnostic;
};

// Linux KFD topology encodes gfx1151 as 110501. An empty inventory permits
// offline export, and an explicit selector bypasses discovery.
PlatformResolution ResolvePlatform(std::string_view requested,
                                   const std::vector<uint32_t> &live_targets);
PlatformResolution DetectPlatform(std::string_view requested);

#ifdef __linux__
namespace platform_internal {
// Resolve automatic discovery using the supplied Linux device and topology.
PlatformResolution DetectLinuxPlatform(const char *topology_nodes,
                                       bool (*can_access)(const char *),
                                       const char *(*getenv)(const char *));
} // namespace platform_internal
#endif

} // namespace hrx::loom_port
#endif
