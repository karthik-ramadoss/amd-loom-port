// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/schedule_router.h"

#include "lib/loom_port/platforms.h"
#include "tools/model/model_descriptor.h"
#include <algorithm>

namespace hrx::loom_port {
namespace {

// The shared wide product provides H256 and H512 decode. The separate H256
// product supplies the non-Gemma WMMA prefill schedule.
bool MatchesProduct(std::string_view path, const char *product) {
  return product && path == product;
}

struct AttentionProducts {
  bool narrow = false;
  bool wide = false;
  bool wmma_h256 = false;

  bool Includes(std::string_view product,
                const PlatformCapabilities &capabilities) const {
    if (MatchesProduct(product, capabilities.attention_narrow))
      return narrow;
    if (MatchesProduct(product, capabilities.attention_wide))
      return wide;
    if (MatchesProduct(product, capabilities.attention_h256_wmma))
      return wmma_h256;
    return true;
  }
};

AttentionProducts SelectAttentionProducts(const model::ModelDescriptor &model) {
  AttentionProducts selected;
  for (const auto &layer : model.layers) {
    if (layer.kind != model::LayerKind::kAttention)
      continue;
    const auto key =
        layer.key_head_width ? layer.key_head_width : model.key_head_width;
    const auto value = layer.value_head_width ? layer.value_head_width
                                              : model.value_head_width;
    if (key != value || (key != 64 && key != 128 && key != 256 && key != 512) ||
        !layer.query_heads || !layer.kv_heads)
      return {true, true, true};
    selected.narrow |= key <= 128;
    selected.wide |= key >= 256;
    selected.wmma_h256 |= key == 256 && model.family != "gemma4";
  }
  if (!selected.narrow && !selected.wide)
    return {true, true, true};
  // The classic Gemma graph references the padded H256 provider during
  // linking even when its head-width branch ultimately uses scalar attention.
  selected.wide |= model.family == "gemma" || model.family == "gemma2";
  return selected;
}

bool HasH256Flash2(const model::ModelDescriptor &model,
                   uint64_t prefill_capacity, uint64_t context_capacity) {
  if (prefill_capacity < 128 || context_capacity > 32768)
    return false;
  return std::any_of(
      model.layers.begin(), model.layers.end(), [&](const auto &layer) {
        const auto key =
            layer.key_head_width ? layer.key_head_width : model.key_head_width;
        const auto value = layer.value_head_width ? layer.value_head_width
                                                  : model.value_head_width;
        return layer.kind == model::LayerKind::kAttention &&
               layer.attention_window == 0 && key == 256 && value == key &&
               layer.kv_heads >= 1 && layer.kv_heads <= 4 &&
               (layer.query_heads == 4 * layer.kv_heads ||
                layer.query_heads == 8 * layer.kv_heads);
      });
}

bool HasChunkedGdn(const model::ModelDescriptor &model,
                   uint64_t prefill_capacity) {
  if (prefill_capacity < 128 || !model.ssm)
    return false;
  const auto &ssm = *model.ssm;
  // The wave32 scan uses H128, with complete head groups and an ordinary
  // single recurrent state. The Loom provider checks the live span length.
  return ssm.state_width == 128 && ssm.key_heads >= 16 &&
         ssm.key_heads % 16 == 0 && ssm.value_heads <= 48 &&
         ssm.value_heads > 0 && ssm.value_heads % ssm.key_heads == 0 &&
         std::any_of(model.layers.begin(), model.layers.end(),
                     [](const auto &layer) {
                       return layer.kind == model::LayerKind::kGatedDeltaNet;
                     });
}

bool HasIndexedExpertsR8(const model::ModelDescriptor &model) {
  if (!model.routed_experts || model.routed_experts->experts_per_token != 8)
    return false;
  constexpr uint32_t q4_k = 12;
  constexpr uint32_t q6_k = 14;
  const auto weight = [](const model::LayerDescriptor &layer,
                         std::string_view role, uint32_t codec) {
    const auto it = std::find_if(
        layer.tensors.begin(), layer.tensors.end(),
        [role](const auto &binding) { return binding.role == role; });
    return it != layer.tensors.end() && it->tensor.rank == 3 &&
                   it->tensor.storage_type == codec
               ? &it->tensor
               : nullptr;
  };
  return std::any_of(
      model.layers.begin(), model.layers.end(), [&](const auto &layer) {
        const auto *gate = weight(layer, "expert_gate", q4_k);
        const auto *up = weight(layer, "expert_up", q4_k);
        const auto *down = weight(layer, "expert_down", q6_k);
        if (!gate || !up || !down)
          return false;
        const auto &[hidden, ffn, experts, unused] = gate->normalized_extents;
        const auto &down_shape = down->normalized_extents;
        // Match indexed_r8.loom: two gate/up waves and one down
        // wave, with complete Q4_K and Q6_K blocks.
        return hidden == 2048 && ffn >= 512 && ffn <= 1024 && ffn % 256 == 0 &&
               experts >= 64 && experts <= 256 && experts % 64 == 0 &&
               up->normalized_extents == gate->normalized_extents &&
               down_shape[0] == ffn && down_shape[1] == hidden &&
               down_shape[2] == experts;
      });
}

} // namespace

std::vector<const char *> SelectEarlyScheduleBindings(ScheduleFacts facts) {
  std::vector<const char *> bindings;
  for (const auto &rule : facts.platform.tuning.early_bindings) {
    if (rule.capacity == 0 || rule.capacity == facts.prefill_capacity)
      bindings.push_back(rule.key);
  }
  return bindings;
}

std::vector<const char *>
SelectArchitectureProducts(std::string_view family,
                           const PlatformProfile &platform) {
  const auto &capabilities = platform.capabilities;
  if (!platform.isa.Supports(capabilities.required_isa))
    return {};
  std::vector<const char *> products;
  products.reserve(platform.products.size());
  for (const char *product : platform.products) {
    const std::string_view path = product ? product : "";
    if (MatchesProduct(path, capabilities.attention_paged16) &&
        family != "gemma3" && family != "gemma3n" && family != "gemma4" &&
        family != "flint" && family != "spark2_5")
      continue;
    if (MatchesProduct(path, capabilities.inkling2) &&
        family != "inkling2_loop")
      continue;
    products.push_back(product);
  }
  return products;
}

SchedulePlan PlanSchedules(const model::ModelDescriptor &model,
                           ScheduleFacts facts, uint64_t context_capacity,
                           bool selective_platform_products) {
  const auto &capabilities = facts.platform.capabilities;
  SchedulePlan plan{
      .products = SelectArchitectureProducts(model.family, facts.platform),
      .early_bindings = SelectEarlyScheduleBindings(facts),
  };
  if (selective_platform_products) {
    const auto selected = SelectAttentionProducts(model);
    plan.products.erase(
        std::remove_if(plan.products.begin(), plan.products.end(),
                       [&](const char *product) {
                         return product &&
                                !selected.Includes(product, capabilities);
                       }),
        plan.products.end());
  }
  const bool legal = facts.platform.isa.Supports(capabilities.required_isa);
  if (legal && capabilities.grouped_experts && model.routed_experts)
    plan.products.push_back(capabilities.grouped_experts);
  if (legal && capabilities.indexed_experts_r8 && HasIndexedExpertsR8(model))
    plan.products.push_back(capabilities.indexed_experts_r8);
  if (legal && capabilities.attention_h256_flash2 &&
      HasH256Flash2(model, facts.prefill_capacity, context_capacity))
    plan.products.push_back(capabilities.attention_h256_flash2);
  if (legal && capabilities.chunked_gdn &&
      HasChunkedGdn(model, facts.prefill_capacity))
    plan.products.push_back(capabilities.chunked_gdn);
  return plan;
}

} // namespace hrx::loom_port
