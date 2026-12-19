// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/gguf_model_builder.h"
#include "lib/loom_port/testing/public_builder_test_support.h"
#include "gtest/gtest.h"
#include "loomc/target/amdgpu.h"
#include "loomc/source.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <csignal>
#include <sys/resource.h>
namespace hrx::loom_port::testing {

bool Ok(loomc_status_t status) {
  bool ok = loomc_status_is_ok(status);
  if (!ok) {
    auto message = loomc_status_message(status);
    ADD_FAILURE() << std::string(message.data, message.size);
  }
  loomc_status_free(status);
  return ok;
}
bool CreateContext(loomc_context_t **context) {
  loomc_target_environment_t *environment = nullptr;
  if (!Ok(loomc_target_environment_create_amdgpu(loomc_allocator_system(),
                                                 &environment)))
    return false;
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment;
  loomc_context_options_t options{};
  options.next = &target;
  auto status =
      loomc_context_create(&options, loomc_allocator_system(), context);
  loomc_target_environment_release(environment);
  return Ok(status);
}
// A header-only sparse fixture changes chat metadata without copying weights.
// It is linked for this API test and never executed as a numerical model.
bool HeaderWithUnlistedTemplate(const char *asset,
                                const std::filesystem::path &path) {
  std::unique_ptr<FILE, decltype(&std::fclose)> input(std::fopen(asset, "rb"),
                                                      std::fclose);
  if (!input || std::setvbuf(input.get(), nullptr, _IONBF, 0) != 0)
    return false;
  model::GgufCatalog catalog;
  std::string error;
  if (!model::ReadGgufCatalog(input.get(), &catalog, &error))
    return false;
  std::string header(catalog.header_end, '\0');
  if (fseeko(input.get(), 0, SEEK_SET) != 0 ||
      std::fread(header.data(), 1, header.size(), input.get()) != header.size())
    return false;
  auto number = [](std::string &out, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
      out.push_back(char(value >> (8 * i)));
  };
  std::string field;
  const std::string key = "tokenizer.chat_template.s1_unlisted_fixture",
                    source = "unlisted-source";
  number(field, key.size(), 8);
  field += key;
  number(field, 8, 4);
  number(field, source.size(), 8);
  field += source;
  header.insert(24, field);
  const uint64_t count = catalog.metadata.size() + 1;
  for (unsigned i = 0; i < 8; ++i)
    header[16 + i] = char(count >> (8 * i));
  while (header.size() % catalog.alignment)
    header.push_back(0);
  const uint64_t size = header.size() + catalog.file_size - catalog.data_offset;
  std::unique_ptr<FILE, decltype(&std::fclose)> output(
      std::fopen(path.c_str(), "wbx"), std::fclose);
  if (!output ||
      std::fwrite(header.data(), 1, header.size(), output.get()) !=
          header.size() ||
      size > INT64_MAX ||
      fseeko(output.get(), int64_t(size - 1), SEEK_SET) != 0 ||
      std::fputc(0, output.get()) == EOF)
    return false;
  return std::fclose(output.release()) == 0;
}
void RunRealModuleLifecycle(const char *asset_environment,
                            const char *expected_family,
                            const char *scratch_name) {
  const char *asset = std::getenv(asset_environment);
  if (!asset)
    GTEST_SKIP() << asset_environment << " not supplied";
  const auto *runfiles = std::getenv("TEST_SRCDIR");
  const auto *workspace_name = std::getenv("TEST_WORKSPACE");
  const auto *temporary = std::getenv("TEST_TMPDIR");
  ASSERT_TRUE(runfiles && workspace_name && temporary);
  const auto root = std::filesystem::path(runfiles) / workspace_name;
  std::unique_ptr<GgufModelBuilder> builder;
  std::string error = "stale";
  ASSERT_TRUE(GgufModelBuilder::Open(asset, &builder, &error)) << error;
  EXPECT_TRUE(error.empty());
  const auto text_snapshot = builder->text_metadata();
  ASSERT_TRUE(text_snapshot.vocabulary);
  EXPECT_FALSE(text_snapshot.templates.empty());
  EXPECT_TRUE(text_snapshot.template_issues.empty());
  auto *previous = builder.get();
  EXPECT_FALSE(GgufModelBuilder::Open("/nonexistent-loom-port-test.gguf",
                                      &builder, &error));
  EXPECT_EQ(builder.get(), previous);
  const std::string architecture = builder->descriptor().family;
  ASSERT_EQ(architecture, expected_family);
  auto directory = std::filesystem::path(temporary) / scratch_name;
  std::filesystem::create_directories(directory / "lib/architectures" /
                                      architecture);
  // Deliberately copy only the actual numerical product, with all Serve-only
  // preparation/control/weight-policy companions absent.
  std::filesystem::copy_file(
      root / "lib/architectures" / architecture / "implementation.loombc",
      directory / "lib/architectures" / architecture / "implementation.loombc");
  loomc_context_t *context = nullptr;
  ASSERT_TRUE(CreateContext(&context));
  loomc_workspace_t *workspace = nullptr;
  ASSERT_TRUE(Ok(
      loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace)));
  GgufBuildOptions options;
  options.library_root = directory.string();
  options.context_capacity = 576;
  // Configuration/selector admission is product-independent and preserves
  // out.
  std::unique_ptr<GgufConfiguration> selected;
  ASSERT_TRUE(builder->Configure(options, nullptr, &selected, &error)) << error;
  EXPECT_EQ(selected->platform(), "amdgpu:gfx11-generic");
  const auto default_source = selected->configuration_source();
  options.platform = "amdgpu:gfx11-generic";
  ASSERT_TRUE(builder->Configure(options, nullptr, &selected, &error)) << error;
  EXPECT_EQ(selected->configuration_source(), default_source);
  auto *saved_selection = selected.get();
  options.platform = "amdgpu:gfx942";
  EXPECT_FALSE(builder->Configure(options, nullptr, &selected, &error));
  EXPECT_EQ(selected.get(), saved_selection);
  EXPECT_NE(error.find("unsupported generation platform: amdgpu:gfx942"),
            std::string::npos);
  options.platform = "amdgpu:gfx11-generic";
  const auto copy_product = [&](const char *product) {
    const auto path = std::filesystem::path(product);
    std::filesystem::create_directories((directory / path).parent_path());
    std::filesystem::copy_file(root / path, directory / path);
  };
  for (
      const char *product :
      {"lib/platforms/amdgpu/gfx11/targets.loombc",
       "lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
       "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
       "lib/platforms/amdgpu/gfx11/projection/implementation.loombc",
       "lib/platforms/amdgpu/gfx11/attention_h256_implementation.loombc",
       "lib/platforms/amdgpu/gfx11/attention_h256_flash2_implementation.loombc",
       "lib/platforms/amdgpu/gfx11/attention_h512_implementation.loombc",
       "lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc"}) {
    copy_product(product);
  }
  if (architecture == "gemma3")
    copy_product(
        "lib/platforms/amdgpu/gfx11/attention_paged16_implementation.loombc");
  if (architecture == "qwen35")
    copy_product(
        "lib/platforms/amdgpu/gfx11/gdn_chunked_implementation.loombc");
  const auto malformed_path = directory / "unlisted-template.gguf";
  ASSERT_TRUE(HeaderWithUnlistedTemplate(asset, malformed_path));
  std::unique_ptr<GgufModelBuilder> malformed;
  ASSERT_TRUE(
      GgufModelBuilder::Open(malformed_path.string(), &malformed, &error))
      << error;
  EXPECT_FALSE(malformed->text_metadata().template_issues.empty());
  EXPECT_TRUE(malformed->text_metadata().token_issues.empty());
  std::unique_ptr<GgufConfiguration> malformed_configuration;
  ASSERT_TRUE(
      malformed->Configure(options, nullptr, &malformed_configuration, &error))
      << error;
  malformed.reset();
  EXPECT_FALSE(malformed_configuration->configuration_source().empty());
  std::unique_ptr<GgufConfiguration> prepared, other, missing;
  ASSERT_TRUE(builder->Configure(options, nullptr, &prepared, &error)) << error;
  EXPECT_FALSE(prepared->has_package_configuration());
  EXPECT_TRUE(prepared->package_data_source().empty());
  const auto configuration = prepared->configuration_source();
  EXPECT_FALSE(configuration.empty());
  options.prefill_capacity = 1;
  ASSERT_TRUE(builder->Configure(options, nullptr, &other, &error)) << error;
  EXPECT_NE(other->configuration_source(), configuration);
  auto *saved_configuration = prepared.get();
  options.prefill_capacity = 0;
  EXPECT_FALSE(builder->Configure(options, nullptr, &prepared, &error));
  EXPECT_EQ(prepared.get(), saved_configuration);
  options.prefill_capacity = 128;
  options.library_root = (directory / "missing-library").string();
  // Preparation owns its root and needs no product files. A native error
  // later must not destroy either the inspected configuration or an earlier
  // module.
  ASSERT_TRUE(builder->Configure(options, nullptr, &missing, &error)) << error;
  EXPECT_EQ(missing->configuration_source(), configuration);
  builder.reset();
  std::unique_ptr<BuiltGgufModule> first;
  ASSERT_TRUE(prepared->BuildModule(context, workspace, &first, &error))
      << error;
  EXPECT_EQ(first->configuration_source(), configuration);
  EXPECT_EQ(first->platform(), "amdgpu:gfx11-generic");
  auto *saved = first.get();
  EXPECT_FALSE(missing->BuildModule(context, workspace, &first, &error));
  EXPECT_EQ(first.get(), saved);
  EXPECT_FALSE(prepared->WritePackage(context, workspace, &error));
  EXPECT_EQ(prepared->configuration_source(), configuration);
  prepared.reset();
  other.reset();
  EXPECT_FALSE(text_snapshot.templates.front().text.empty());
  EXPECT_FALSE(text_snapshot.token_pieces.empty());
  loomc_workspace_release(workspace);
  loomc_context_release(context);
  ASSERT_TRUE(first->module());
  const auto text_path = directory / "model.loom";
  const auto bytecode_path = directory / "model.loombc";
  ASSERT_TRUE(
      first->WriteModule(text_path.string(), LOOMC_SOURCE_FORMAT_TEXT, &error))
      << error;
  ASSERT_TRUE(first->WriteModule(bytecode_path.string(),
                                 LOOMC_SOURCE_FORMAT_BYTECODE, &error))
      << error;
  const auto before = std::filesystem::file_size(bytecode_path);
  EXPECT_FALSE(first->WriteModule(bytecode_path.string(),
                                  LOOMC_SOURCE_FORMAT_BYTECODE, &error));
  EXPECT_EQ(std::filesystem::file_size(bytecode_path), before);
  EXPECT_FALSE(first->WriteModule(asset, LOOMC_SOURCE_FORMAT_TEXT, &error));
  auto alias = directory / "weights-alias";
  std::filesystem::create_symlink(asset, alias);
  EXPECT_FALSE(
      first->WriteModule(alias.string(), LOOMC_SOURCE_FORMAT_BYTECODE, &error));
  EXPECT_TRUE(std::filesystem::is_symlink(alias));
  auto invalid = directory / "invalid";
  EXPECT_FALSE(first->WriteModule(invalid.string(), LOOMC_SOURCE_FORMAT_UNKNOWN,
                                  &error));
  EXPECT_FALSE(std::filesystem::exists(invalid));
  // Force an actual write/close failure without touching shared disk state.
  // Restore the process limit and handler before retrying the same new path.
  struct rlimit original {};
  ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &original), 0);
  auto limited = original;
  limited.rlim_cur = 0;
  auto handler = std::signal(SIGXFSZ, SIG_IGN);
  ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &limited), 0);
  const auto failed = directory / "retry.loombc";
  bool wrote =
      first->WriteModule(failed.string(), LOOMC_SOURCE_FORMAT_BYTECODE, &error);
  int restored = setrlimit(RLIMIT_FSIZE, &original);
  std::signal(SIGXFSZ, handler);
  ASSERT_EQ(restored, 0);
  EXPECT_FALSE(wrote);
  EXPECT_FALSE(std::filesystem::exists(failed));
  ASSERT_TRUE(
      first->WriteModule(failed.string(), LOOMC_SOURCE_FORMAT_BYTECODE, &error))
      << error;
  // Reload both formats in an independent fresh context/workspace after the
  // producing builder and all caller-owned native references were released.
  ASSERT_TRUE(CreateContext(&context));
  ASSERT_TRUE(Ok(
      loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace)));
  for (const auto &path : {text_path, bytecode_path}) {
    loomc_module_t *module = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(path.c_str()), nullptr,
        loomc_allocator_system(), &module, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result));
    loomc_result_release(result);
    loomc_module_serialize_options_t inspect{};
    inspect.format = LOOMC_SOURCE_FORMAT_TEXT;
    loomc_source_t *source = nullptr;
    ASSERT_TRUE(Ok(loomc_module_serialize_to_source(
        module, &inspect, loomc_allocator_system(), &source)));
    const auto contents = loomc_source_contents(source);
    const std::string text(reinterpret_cast<const char *>(contents.data),
                           contents.data_length);
    EXPECT_EQ(text.find("target.decl"), std::string::npos) << path;
    EXPECT_NE(text.find("subgroup_size = 32"), std::string::npos) << path;
    EXPECT_NE(text.find("subgroup_size = 64"), std::string::npos) << path;
    EXPECT_NE(text.find("target(@llm.platform.target.wave64)"),
              std::string::npos)
        << path;
    EXPECT_NE(
        text.find("amdgpu.target<gfx11-generic> @llm.platform.target.wave64"),
        std::string::npos)
        << path;
    loomc_source_release(source);
    loomc_module_release(module);
  }
  loomc_workspace_release(workspace);
  loomc_context_release(context);
}

} // namespace hrx::loom_port::testing
