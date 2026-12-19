// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "lib/loom_port/testing/gemma3_fixture.h"
#include "lib/loom_port/testing/publication_fixture.h"
#include "lib/loom_port/testing/qwen3_fixture.h"
#include "lib/loom_port/testing/qwen3moe_fixture.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include <cstdlib>
#include <fstream>
#include <memory>
#include <iostream>
#include <string_view>

namespace {
hrx::model::ModelDescriptor TinyStoriesFacts() {
  constexpr uint64_t hidden = 288;
  constexpr uint64_t heads = 6;
  auto model = hrx::loom_port::testing::LlamaModelFacts(hidden, 32000, 768, 6,
                                                        heads, 8, false, false);
  model.key_head_width = model.value_head_width = model.rope.width =
      hidden / heads;
  uint64_t offset = 4096;
  const auto store = [&](hrx::model::TensorBinding &binding) {
    auto &tensor = binding.tensor;
    if (binding.role == "key" || binding.role == "value")
      tensor.normalized_extents[1] = hidden;
    if (tensor.rank == 2)
      tensor.storage_type = 8;
    if (!hrx::model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.normalized_extents[1], &tensor.byte_size))
      std::abort();
    tensor.absolute_offset = offset;
    offset += (tensor.byte_size + 255) / 256 * 256;
  };
  for (auto &binding : model.globals)
    store(binding);
  for (auto &layer : model.layers) {
    layer.kv_heads = heads;
    for (auto &binding : layer.tensors)
      store(binding);
  }
  return model;
}
hrx::model::ModelDescriptor DenseQwenFacts(bool desktop) {
  constexpr uint64_t ffn_width = 9728;
  auto model = hrx::loom_port::testing::Qwen3ModelFacts(
      2560, desktop ? 36 : 6, false, 32, 8, ffn_width, 128);
  for (auto &layer : model.layers) {
    if (desktop)
      layer.feed_forward_width = ffn_width;
    for (auto &binding : layer.tensors) {
      auto &tensor = binding.tensor;
      if (binding.role == "value" && layer.index % 2 == 0)
        tensor.storage_type = 12;
      else if (desktop &&
               (binding.role == "ffn_gate" || binding.role == "ffn_up"))
        tensor.normalized_extents[1] = ffn_width;
      else if (desktop && binding.role == "ffn_down")
        tensor.normalized_extents[0] = ffn_width;
      else
        continue;
      if (!hrx::model::EncodedTensorByteSize(
              tensor.storage_type, tensor.normalized_extents[0],
              tensor.normalized_extents[1], &tensor.byte_size))
        std::abort();
    }
  }
  return model;
}
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;

void Check(loomc_status_t status) {
  if (!loomc_status_is_ok(status)) {
    const auto message = loomc_status_message(status);
    std::cerr.write(message.data, message.size) << '\n';
    loomc_status_free(status);
    std::exit(1);
  }
}

bool WriteOfflineModule(const hrx::loom_port::ArchitectureFiles &architecture,
                        const hrx::loom_port::PlatformProfile &platform,
                        const hrx::loom_port::SchedulePlan &plan,
                        const std::string &configuration, uint64_t prefill,
                        const char *destination, std::string *error) {
  using namespace hrx::loom_port;
  auto allocator = loomc_allocator_system();
  loomc_target_environment_t *environment = nullptr;
  Check(loomc_target_environment_create_amdgpu(allocator, &environment));
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      target_owner(environment, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.structure_size = sizeof(target);
  target.target_environment = environment;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *context = nullptr;
  Check(loomc_context_create(&options, allocator, &context));
  Owner<loomc_context_t, loomc_context_release> context_owner(
      context, loomc_context_release);
  loomc_workspace_t *workspace = nullptr;
  Check(loomc_workspace_create(nullptr, allocator, &workspace));
  Owner<loomc_workspace_t, loomc_workspace_release> workspace_owner(
      workspace, loomc_workspace_release);

  loomc_module_t *module = nullptr;
  if (!LinkNumericalProducts(context, workspace, ".", configuration,
                             architecture, platform, &module, error, false,
                             nullptr, nullptr, {}, prefill, &plan))
    return false;
  Owner<loomc_module_t, loomc_module_release> module_owner(
      module, loomc_module_release);
  loomc_source_t *bytecode = nullptr;
  Check(loomc_module_serialize_bytecode_to_source(module, nullptr, allocator,
                                                  &bytecode));
  Owner<loomc_source_t, loomc_source_release> source_owner(
      bytecode, loomc_source_release);
  const auto contents = loomc_source_contents(bytecode);
  std::ofstream out(destination, std::ios::binary);
  out.write(reinterpret_cast<const char *>(contents.data),
            contents.data_length);
  if (out)
    return true;
  *error = "could not write the offline test module";
  return false;
}
} // namespace

int main(int argc, char **argv) {
  using namespace hrx::loom_port;
  if (argc != 3 && argc != 4)
    return 2;
  const std::string_view family = argv[1];
  const std::string_view backend = argv[2];
  const bool gfx1100 = backend == "amdgpu:gfx1100";
  const bool gfx1201 = backend == "amdgpu:gfx1201";
  const bool desktop = gfx1100 || gfx1201;
  if ((gfx1100 && argc != 4) || (!desktop && argc == 4))
    return 2;
  const auto platform = desktop || backend == "spirv"
                            ? *SelectPlatform(backend)
                            : PortableDensePlatform("amdgpu:gfx1151", argv[2],
                                                    "portable-targets.loom");
  const auto expected_mma = gfx1201 ? MmaAbi::kWmmaGfx12 : MmaAbi::kNone;
  if (!gfx1100 && (platform.isa.mma != expected_mma ||
                   (platform.mma_product != nullptr) != gfx1201 ||
                   !platform.isa.wave32 || platform.isa.dot4)) {
    std::cerr << "unexpected portable matrix ABI\n";
    return 1;
  }
  hrx::model::ModelDescriptor model;
  if (family == "llama") {
    model = TinyStoriesFacts();
  } else if (family == "qwen35") {
    model = testing::QwenModelFacts(false, 1024, desktop ? 24 : 4);
  } else if (family == "gemma3" && !desktop) {
    model = testing::gemma3::ModelFacts();
  } else if (family == "qwen3") {
    model = DenseQwenFacts(desktop);
  } else if (desktop && (family == "gemma3" || family == "qwen3moe")) {
    const auto catalog = family == "gemma3"
                             ? testing::gemma3::Catalog(26, 262144)
                             : testing::qwen3moe::Catalog(48);
    std::string error;
    if (!hrx::model::LoadModelDescriptor(catalog, &model, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
  } else {
    return 2;
  }
  const ConfigurationSettings settings{512, 2048};
  ConfigurationFacts configuration;
  std::string error;
  if (!DeriveConfiguration(model, "fixture.gguf", settings, &configuration,
                           &error) ||
      !configuration.specialized_decode) {
    std::cerr << error << '\n';
    return 1;
  }
  auto plan = PlanSchedules(model, {platform, settings.token_capacity},
                            settings.context_capacity, true);
  if (plan.products.empty() || plan.early_bindings.empty()) {
    std::cerr
        << "expected a portable provider bundle and its numerical policy\n";
    return 1;
  }
  if (argc == 4) {
    const auto *architecture = SelectArchitecture(family);
    if (!architecture || !architecture->decode_root || !platform.mma_product)
      return 1;
    if (!WriteOfflineModule(*architecture, platform, plan,
                            configuration.source + testing::StopFacts({2}),
                            settings.token_capacity, argv[3], &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    std::cout << architecture->roots.front() << ' ' << architecture->decode_root
              << '\n';
    return 0;
  }
  std::cout << plan.products.front() << '\n' << plan.early_bindings.front();
  for (size_t i = 1; i < plan.early_bindings.size(); ++i)
    std::cout << ',' << plan.early_bindings[i];
  std::cout << '\n' << configuration.source << testing::StopFacts({2});
}
