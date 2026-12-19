// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "iree/base/api.h"
#include "iree/hal/driver/vulkan/physical_device.h"
#include "iree/hal/driver/vulkan/util/libvulkan.h"

namespace hrx::loom_port {
namespace {

bool SupportsMacroTile(
    const iree_hal_vulkan_physical_device_snapshot_t &device) {
  const auto &limits = device.properties2.properties.limits;
  const auto &subgroups = device.subgroup_size_control_properties;
  if (!device.cooperative_matrix_features.cooperativeMatrix ||
      !(device.cooperative_matrix_properties.cooperativeMatrixSupportedStages &
        VK_SHADER_STAGE_COMPUTE_BIT) ||
      !device.features12.shaderFloat16 ||
      !device.workgroup_memory_features
           .workgroupMemoryExplicitLayout16BitAccess ||
      !device.features13.subgroupSizeControl ||
      !device.features13.computeFullSubgroups ||
      !(subgroups.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
      subgroups.minSubgroupSize > 32 || subgroups.maxSubgroupSize < 32 ||
      subgroups.maxComputeWorkgroupSubgroups < 8 ||
      limits.maxComputeWorkGroupInvocations < 256 ||
      limits.maxComputeWorkGroupSize[0] < 256 ||
      limits.maxComputeSharedMemorySize < 32768)
    return false;
  for (uint32_t i = 0; i < device.cooperative_matrix_property_count; ++i) {
    const auto &row = device.cooperative_matrix_property_rows[i];
    if (row.MSize == 16 && row.NSize == 16 && row.KSize == 16 &&
        row.scope == VK_SCOPE_SUBGROUP_KHR && !row.saturatingAccumulation &&
        row.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        row.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        row.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        row.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
      return true;
  }
  return false;
}

} // namespace

bool VulkanSupportsPortableMma() {
  const auto allocator = iree_allocator_system();
  iree_hal_vulkan_libvulkan_t loader{};
  auto status = iree_hal_vulkan_libvulkan_initialize(0, {}, allocator, &loader);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }

  iree_hal_vulkan_driver_options_t options{};
  iree_hal_vulkan_driver_options_initialize(&options);
  iree_hal_vulkan_instance_t instance{};
  status = iree_hal_vulkan_instance_initialize(&loader, &options, allocator,
                                               &instance);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    iree_hal_vulkan_libvulkan_deinitialize(&loader);
    return false;
  }

  // Export has no device ordinal. Require the tile on every eligible visible
  // device, so the resulting artifact is valid for any runtime choice.
  VkPhysicalDevice *devices = nullptr;
  uint32_t count = 0;
  status = iree_hal_vulkan_enumerate_physical_device_handles(
      &instance, allocator, &count, &devices);
  bool supported = iree_status_is_ok(status);
  iree_status_ignore(status);
  bool eligible = false;
  for (uint32_t i = 0; supported && i < count; ++i) {
    iree_hal_vulkan_physical_device_snapshot_t snapshot{};
    status = iree_hal_vulkan_physical_device_snapshot_initialize(
        &instance, devices[i], i, allocator, &snapshot);
    supported = iree_status_is_ok(status);
    iree_status_ignore(status);
    if (supported &&
        !iree_hal_vulkan_physical_device_missing_requirement(&snapshot)) {
      eligible = true;
      supported = SupportsMacroTile(snapshot);
    }
    iree_hal_vulkan_physical_device_snapshot_deinitialize(allocator, &snapshot);
  }
  iree_allocator_free(allocator, devices);
  iree_hal_vulkan_instance_deinitialize(&instance);
  iree_hal_vulkan_libvulkan_deinitialize(&loader);
  return supported && eligible;
}

} // namespace hrx::loom_port
