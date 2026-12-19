// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/serving/testing/ordinary_prepare_harness.h"
#include "lib/loom_port/testing/gemma3_fixture.h"
#include "gtest/gtest.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/linking.h"
#include "loomc/target/amdgpu.h"
#include <filesystem>
#include <regex>
#include <sstream>

namespace hrx::loom_port::testing {
namespace {
const OrdinaryPreparationCase kCase{
    "gemma3",
    +[]() { return gemma3::ModelFacts(); },
    "lib/architectures/gemma3/generated_prepare.loom",
    "lib/architectures/gemma3/prepare_library.loombc",
    1152,
    6,
    256,
    "generated.gemma3_epoch",
    "<end_of_turn>",
    0,
    "generated.gemma3_decode_epoch"};

TEST(Gemma3PreparationTest, SingletonStagesSelectOneRowExecution) {
  CheckReturnedCommandStages(kCase);
}

TEST(Gemma3PreparationTest, CompleteRecordsRegistrationsAndNativeImports) {
  CheckPreparationRecords(
      kCase, {{1, 64}, {8, 256}, {128, 192}, {129, 192}, {512, 576}});
}

TEST(Gemma3PreparationTest, LargeGeometryUsesCompletePooledKVPlanes) {
  auto large = kCase;
  large.model = +[]() { return gemma3::LargeModelFacts(); };
  large.hidden = 3840;
  large.layers = 48;
  large.kv = 2048;
  CheckPreparationRecords(large, {{1, 64}, {8, 1088}, {128, 2048}});
}

TEST(Gemma3PreparationTest, UnsupportedRequestsReachRealRequireImport) {
  CheckRejectedPreparationRequests(kCase);
}

TEST(Gemma3PreparationTest, MissingLiveConfigCannotLink) {
  CheckMissingPreparationConfig(kCase);
}

TEST(Gemma3PreparationTest,
     PrefillFfnSharesPreparationAndBoundsLegacyConsumers) {
  const auto root = std::filesystem::path(std::getenv("TEST_SRCDIR")) /
                    std::getenv("TEST_WORKSPACE");
  auto ok = [](loomc_status_t status) {
    const bool result = loomc_status_is_ok(status);
    loomc_status_free(status);
    return result;
  };
  loomc_target_environment_t *environment = nullptr;
  ASSERT_TRUE(ok(loomc_target_environment_create_amdgpu(
      loomc_allocator_system(), &environment)));
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *context = nullptr;
  loomc_workspace_t *workspace = nullptr;
  ASSERT_TRUE(
      ok(loomc_context_create(&options, loomc_allocator_system(), &context)));
  ASSERT_TRUE(ok(
      loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace)));
  for (uint64_t rows : {1, 17, 64, 129, 512}) {
    for (uint64_t phase : {0, 1}) {
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(gemma3::ModelFacts(), "fixture.gguf",
                                      {rows, 1024}, &facts, &error))
          << error;
      facts.source +=
          "command.decl @loom_port.gemma3.ffn(%layer:index,%phase:index,%C:index) launch(%p:buffer,%r:buffer,%c:buffer)\n"
          "command.def public @probe() launch(%p:buffer,%r:buffer,%c:buffer) {\n"
          " %z=index.constant 0 : index\n %phase=index.constant " +
          std::to_string(phase) + " : index\n %C=index.constant " +
          std::to_string(rows) +
          " : index\n"
          " command.launch @loom_port.gemma3.ffn[%z,%phase,%C](%p,%r,%c) : [index,index,index](buffer,buffer,buffer)\n command.return\n}\n";
      loomc_module_t *module = nullptr;
      ASSERT_TRUE(LinkConfiguredProducts(
          context, workspace, facts.source,
          {(root / "lib/architectures/gemma3/implementation.loombc").string(),
           (root / "lib/platforms/amdgpu/gfx11/targets.loombc").string(),
           (root / "lib/platforms/amdgpu/gfx11/wmma_abi.loombc").string(),
           (root /
            "lib/platforms/amdgpu/gfx11/projection/testing/raw_bulk/finite_fragment.loom")
               .string(),
           (root /
            "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
               .string()},
          {"probe"}, true, &module, &error))
          << error;
      loomc_source_t *text = nullptr;
      ASSERT_TRUE(ok(loomc_module_serialize_text_to_source(
          module, nullptr, loomc_allocator_system(), &text)));
      const auto bytes = loomc_source_contents(text);
      const std::string source(reinterpret_cast<const char *>(bytes.data),
                               bytes.data_length);
      const auto start = source.find("@probe(");
      ASSERT_NE(start, std::string::npos);
      const auto body = source.substr(start, source.find("\n}", start) - start);
      const bool promoted = phase == 0 && rows > 16;
      EXPECT_EQ(body.find("kernel.launch @gemma3_ffn_consumer_count") !=
                    std::string::npos,
                promoted);
      const std::regex preparation(
          "kernel.launch @llm\\.projection\\.prepare_scaled_f16");
      EXPECT_EQ(std::distance(
                    std::sregex_iterator(body.begin(), body.end(), preparation),
                    std::sregex_iterator()),
                promoted ? 2 : 0);
      if (promoted) {
        const std::regex products(
            "kernel.launch @llm\\.platform\\.regular_projection\\.codec");
        EXPECT_EQ(std::distance(
                      std::sregex_iterator(body.begin(), body.end(), products),
                      std::sregex_iterator()),
                  3);
        // Every typed product/preparer uses the untouched original packet.
        std::smatch snapshot;
        ASSERT_TRUE(std::regex_search(
            body, snapshot,
            std::regex(
                "kernel.launch @gemma3_ffn_consumer_count[^\\n]*\\([^,]+, (%[^,]+), (%[^)]+)\\)")));
        const std::string original = snapshot[1], checked = snapshot[2];
        for (std::istringstream lines(body); lines;) {
          std::string line;
          std::getline(lines, line);
          if (line.find("kernel.launch @llm.projection.prepare_scaled_f16") !=
                  std::string::npos ||
              line.find(
                  "kernel.launch @llm.platform.regular_projection.codec") !=
                  std::string::npos) {
            EXPECT_NE(line.find(", " + original + ","), std::string::npos);
            EXPECT_EQ(line.find(", " + checked + ","), std::string::npos);
          }
        }
      }
      loomc_source_release(text);
      loomc_module_release(module);
    }
  }
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  loomc_target_environment_release(environment);
}
} // namespace
} // namespace hrx::loom_port::testing
