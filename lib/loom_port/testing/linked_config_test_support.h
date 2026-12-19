// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_LINKED_CONFIG_TEST_SUPPORT_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_LINKED_CONFIG_TEST_SUPPORT_H_

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "lib/loom_port/linking.h"
#include "loomc/context.h"
#include "loomc/module.h"
#include "loomc/result.h"
#include "loomc/target/amdgpu.h"
#include "loomc/workspace.h"
#include "tools/model/model_descriptor.h"

namespace loom_port_linked_config {
namespace fs = std::filesystem;
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
using Module = Owner<loomc_module_t, loomc_module_release>;
inline constexpr const char *kAlignment =
    "llm.platform.projection.scaled_f16.row_alignment";

::testing::AssertionResult Ok(loomc_status_t status);

std::string Diagnostics(loomc_result_t *result);

std::string Read(const fs::path &path);

bool LinkConfiguredProductsWithMma(
    loomc_context_t *context, loomc_workspace_t *workspace,
    const std::string &configuration,
    const std::vector<std::string> &product_paths,
    const std::vector<const char *> &roots, bool normalize_numerical,
    loomc_module_t **out, std::string *error,
    bool *resources_unavailable = nullptr, bool *internal_error = nullptr,
    const hrx::loom::LateConfiguration &late = {},
    loomc_module_t *first_product = nullptr);

bool Qwen2H64Facts(hrx::model::ModelDescriptor *facts, std::string *error);

std::vector<bool> LinkedConfigFormats();

class LinkedConfigTest : public ::testing::TestWithParam<bool> {
protected:
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      environment{nullptr, loomc_target_environment_release};
  Owner<loomc_context_t, loomc_context_release> context{nullptr,
                                                        loomc_context_release};
  Owner<loomc_workspace_t, loomc_workspace_release> workspace{
      nullptr, loomc_workspace_release};
  fs::path root;
  std::string parse_error;
  std::optional<bool> format_override;
  bool Bytecode() const { return format_override.value_or(GetParam()); }

  void SetUp() override;
  std::string Product(const std::string &relative);
  std::string Fragment(const char *directory, const char *name);
  std::string SaveVariant(const std::string &text, const std::string &name);
  Module Link(const std::string &source,
              const std::vector<std::string> &products, bool expected = true,
              const char *expected_error = nullptr);
  std::string Text(loomc_module_t *module);
  void CheckArchitectureCaller(loomc_module_t *module, const std::string &root,
                               bool ffn);
  int64_t FirstAllocation(loomc_module_t *module);
  std::string MatrixRoot(int rows, int columns = 256, int width = 256,
                         int tag = 12, bool residual = false);
  std::vector<std::string> MatrixProducts(const std::string &variant = {});
  std::string MatrixVariant(const std::string &config);
  std::string DecodeRowsVariant();
  std::string MatrixContractVariant(const std::string &definition);
  std::string MatrixCompositionRoot(int rows, bool gated,
                                    bool mixed_fallback = false);
  std::string H128Root(int rows, int qh, int kh, int capacity = 4096,
                       int pool = 8192, bool native_or_scalar = false,
                       const char *scale = "0.088388346135616302");
  std::string H64Root(int rows, int qh, int kh, int capacity = 512,
                      int pool = 512, bool native_or_scalar = false);
  std::vector<std::string> H128Products(bool selected);
  std::string AttentionRoot(int rows, bool spans);
  std::vector<std::string> AttentionProducts(const std::string &variant = {});
  std::string AttentionVariant(const std::string &config);
  void CheckExecutionRows(loomc_module_t *module, int64_t rows);
  void Observe(loomc_module_t *module, const std::string &name, bool compile,
               const std::vector<uint32_t> &expected_grid = {},
               const std::string &root_name = "proof.root",
               bool export_proof = true, bool counted_projection = false,
               const char *target_selector = "amdgpu:gfx1100");
};

} // namespace loom_port_linked_config

#endif // LOOM_PORT_LIB_LOOM_PORT_TESTING_LINKED_CONFIG_TEST_SUPPORT_H_
