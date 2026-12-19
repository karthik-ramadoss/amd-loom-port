// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_CONFIGURATION_H_
#define LOOM_PORT_LIB_LOOM_PORT_CONFIGURATION_H_
#include "tools/model/model_descriptor.h"
#include <optional>
#include <string>
#include <vector>
#include <utility>
namespace hrx::model {
struct DFlashDescriptor;
}
namespace hrx::loom_port {
namespace internal {
struct Producer;

// Preserve the established target tile for short draft blocks. A 16-row
// sidecar uses its full verifier tile (15 guesses and one anchor).
inline uint64_t DFlashVerificationRows(uint64_t proposal_rows) {
  if (proposal_rows == 16)
    return 16;
  return proposal_rows < 4 ? proposal_rows : 4;
}
} // namespace internal
struct ConfigurationSettings {
  ConfigurationSettings(uint64_t token_capacity = 128,
                        uint64_t context_capacity = 512,
                        std::vector<std::string> weight_members = {},
                        std::vector<std::string> runtime_pool_keys = {})
      : token_capacity(token_capacity), context_capacity(context_capacity),
        weight_members(std::move(weight_members)),
        runtime_pool_keys(std::move(runtime_pool_keys)) {}

  uint64_t token_capacity;
  uint64_t context_capacity;
  // Complete ordered explicit member aliases; empty selects one runtime input.
  std::vector<std::string> weight_members;
  // Serving-only finite provider keys; direct numerical generation stays fixed.
  std::vector<std::string> runtime_pool_keys;
  // Optional, admitted draft geometry borrowed during configuration.
  const model::DFlashDescriptor *dflash = nullptr;
  bool prepare_q8_panel16 = false;

private:
  friend class GgufModelBuilder;
  friend struct internal::Producer;
  // Only the builder can associate these settings with an admitted descriptor.
  const model::ModelDescriptor *resolved_model_ = nullptr;
};
struct TensorRequirement {
  std::string role;
  std::optional<uint32_t> layer;
  std::string source_asset;
  model::TensorRecord tensor;
};
struct ConfigurationFacts {
  std::vector<TensorRequirement> parameters;
  std::string source;
  // Derived numerical execution policy, not a GGUF metadata field.
  bool specialized_decode = false;
  bool pool_geometry_valid = true;
  std::vector<std::string> attention_pool_keys;
  std::vector<std::pair<std::string, std::string>> runtime_pool_defaults;
};
// Shared preparation source; the first member is supplied by the runtime's
// primary weights argument. Additional members are explicit immutable aliases.
// An empty primary argument selects the model card's "model" parameter scope.
std::string
EmitWeightSourceConfiguration(const std::vector<std::string> & = {});
// Data only: no file I/O, native module or numerical invocation construction.
// Input facts are borrowed; output owns names/ranges/source and may outlive
// them. Family selects the maintained architecture fact mapping. Deployment
// bounds are explicit, with physical pool rounded to 64. Failure preserves
// *out; success clears error. Native parsing/linking belongs to the caller.
bool DeriveConfiguration(const model::ModelDescriptor &,
                         const std::string &source_asset,
                         const ConfigurationSettings &, ConfigurationFacts *out,
                         std::string *error);
} // namespace hrx::loom_port
#endif
