// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/platform_fixture.h"
#include "lib/loom_port/prefill_audit.h"
#include "lib/loom_port/testing/publication_fixture.h"
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/schedule_router.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/configured.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <fstream>
namespace hrx::loom_port::testing {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
bool Ok(loomc_status_t status) {
  bool ok = loomc_status_is_ok(status);
  if (!ok) {
    auto m = loomc_status_message(status);
    ADD_FAILURE() << std::string(m.data, m.size);
  }
  loomc_status_free(status);
  return ok;
}
} // namespace
void CheckPlatformMaterialization(const model::GgufCatalog &catalog,
                                  std::string *materialized,
                                  uint64_t prefill_capacity,
                                  std::string_view platform_selector) {
  model::ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &m, &error)) << error;
  CheckPlatformMaterialization(m, materialized, prefill_capacity,
                               platform_selector);
}
void CheckPlatformMaterialization(const model::ModelDescriptor &m,
                                  std::string *materialized,
                                  uint64_t prefill_capacity,
                                  std::string_view platform_selector) {
  SCOPED_TRACE(m.family);
  SCOPED_TRACE(platform_selector);
  const auto *arch = SelectArchitecture(m.family);
  const auto *platform = SelectPlatform(platform_selector);
  ASSERT_NE(arch, nullptr);
  ASSERT_NE(platform, nullptr);
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(m, "fixture", {prefill_capacity, 512}, &facts,
                                  &error))
      << error;
  auto source = facts.source + StopFacts({1, 2, 3});
  // Preserve the original synthetic one/two raw slots, separately from the
  // deliberately larger effective convention set above.
  source += "config.def @loom_port.publication.raw_count = " +
            std::to_string(m.family == "minicpm3" ? 1 : 2) +
            " : index\n"
            "config.def @loom_port.publication.raw_first = 2 : i32\n"
            "config.def @loom_port.publication.raw_second = 2 : i32\n";

  // Explicit fixture publication slots. The numerical test has no vocabulary
  // or publication-rule admission claim.
  for (const auto *slot :
       {"eos_id", "end_text_id", "end_message_id", "end_turn_id"})
    source +=
        "config.def @" + m.family + ".publication." + slot + " = 2 : i32\n";
  loomc_target_environment_t *e = nullptr;
  const bool spirv = std::string_view(platform->backend) == "spirv";
  ASSERT_TRUE(Ok(spirv ? loomc_target_environment_create_configured(
                             loomc_allocator_system(), &e)
                       : loomc_target_environment_create_amdgpu(
                             loomc_allocator_system(), &e)));
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      environment(e, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.structure_size = sizeof(target);
  target.target_environment = e;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *c = nullptr;
  ASSERT_TRUE(Ok(loomc_context_create(&options, loomc_allocator_system(), &c)));
  Owner<loomc_context_t, loomc_context_release> context(c,
                                                        loomc_context_release);
  loomc_workspace_t *w = nullptr;
  ASSERT_TRUE(
      Ok(loomc_workspace_create(nullptr, loomc_allocator_system(), &w)));
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      w, loomc_workspace_release);
  const auto root = (std::filesystem::path(std::getenv("TEST_SRCDIR")) /
                     std::getenv("TEST_WORKSPACE"))
                        .string();
  loomc_module_t *raw = nullptr;
  const auto schedule =
      PlanSchedules(m, {*platform, prefill_capacity}, 512, false);
  ASSERT_TRUE(LinkNumericalProducts(c, w, root, source, *arch, *platform, &raw,
                                    &error, false, nullptr, nullptr, {},
                                    prefill_capacity, &schedule))
      << error;
  Owner<loomc_module_t, loomc_module_release> module(raw, loomc_module_release);
  PrefillAuditReport audit;
  ASSERT_TRUE(AuditPrefill(raw, {}, {}, &audit, &error)) << error;
  EXPECT_FALSE(audit.roots.empty());
  EXPECT_GT(audit.visits, 0u);
  // Existing correct fallback routes may intentionally fail opt-in strict
  // policy. Materialization proves report production, not a universal strict
  // PASS.
  const auto audit_json = PrefillAuditJson(audit);
  EXPECT_LT(audit_json.size(), 24576u);
  loomc_source_t *text = nullptr;
  ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
      raw, nullptr, loomc_allocator_system(), &text)));
  Owner<loomc_source_t, loomc_source_release> printed(text,
                                                      loomc_source_release);
  const auto bytes = loomc_source_contents(text);
  const std::string ir(reinterpret_cast<const char *>(bytes.data),
                       bytes.data_length);
  if (materialized)
    *materialized = ir;
  EXPECT_EQ(ir.find("kernel.decl"), std::string::npos);
  EXPECT_EQ(ir.find("kernel.template"), std::string::npos);
  if (const char *out = std::getenv("LOOM_PORT_PLATFORM_MATERIALIZATION_DIR")) {
    std::filesystem::create_directories(out);
    std::ofstream report(std::filesystem::path(out) /
                         (m.family + ".prefill-audit.json"));
    report << audit_json << "\n";
    ASSERT_TRUE(report.good());
    std::ofstream file(std::filesystem::path(out) / (m.family + ".loom"));
    file << ir;
    ASSERT_TRUE(file.good());
  }
}
} // namespace hrx::loom_port::testing
