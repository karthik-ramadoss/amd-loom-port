// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#pragma once
#include "tools/model/model_descriptor.h"
#include <string>
#include <string_view>
#include <cstdint>
namespace hrx::loom_port::testing {
// Exercise the production platform composition using the owning family's
// supported descriptor fixture; this is CPU materialization, not execution.
void CheckPlatformMaterialization(
    const model::ModelDescriptor &, std::string *materialized = nullptr,
    uint64_t prefill_capacity = 17,
    std::string_view platform_selector = "amdgpu:gfx11-generic");
void CheckPlatformMaterialization(
    const model::GgufCatalog &, std::string *materialized = nullptr,
    uint64_t prefill_capacity = 17,
    std::string_view platform_selector = "amdgpu:gfx11-generic");
} // namespace hrx::loom_port::testing
