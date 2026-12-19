// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_TOOLS_MODEL_ARCHITECTURES_SPEC_REGISTRY_H_
#define LOOM_PORT_TOOLS_MODEL_ARCHITECTURES_SPEC_REGISTRY_H_

#include "tools/model/architecture_spec.h"

#include <cstddef>

namespace hrx::model::internal {

inline constexpr AttentionSpec kBiasedAttention{AttentionGeometry::kOrdinary,
                                                true};
inline constexpr AttentionSpec kHeadNormalizedAttention{
    AttentionGeometry::kOrdinary, false, true};

// Each registration unit owns its immutable storage. The public lookup returns
// a pointer to the selected registration for the lifetime of the process.
template <std::size_t N>
const ArchitectureSpec *
FindInArchitectureSpecs(const ArchitectureSpec (&entries)[N],
                        std::string_view family) {
  for (const auto &entry : entries)
    if (family == entry.family)
      return &entry;
  return nullptr;
}

const ArchitectureSpec *FindDenseArchitectureSpec(std::string_view family);
const ArchitectureSpec *FindGemmaArchitectureSpec(std::string_view family);
const ArchitectureSpec *FindHybridArchitectureSpec(std::string_view family);
const ArchitectureSpec *FindMoeArchitectureSpec(std::string_view family);
const ArchitectureSpec *FindMlaArchitectureSpec(std::string_view family);

} // namespace hrx::model::internal
#endif
