// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"

namespace hrx::model {

const ArchitectureSpec *FindArchitectureSpec(std::string_view family) {
  if (family == "nemochonk")
    family = "mistral5";
  for (auto find :
       {internal::FindDenseArchitectureSpec,
        internal::FindGemmaArchitectureSpec,
        internal::FindHybridArchitectureSpec, internal::FindMoeArchitectureSpec,
        internal::FindMlaArchitectureSpec}) {
    if (const auto *spec = find(family))
      return spec;
  }
  return nullptr;
}

} // namespace hrx::model
