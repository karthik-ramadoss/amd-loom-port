// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/native_linking.h"
#include "lib/loom_port/architectures/qwen4exp.h"
#include "lib/loom_port/testing/prepare_vm.h"
#include "lib/loom_port/token_policy.h"
#include "loomc/target/vm.h"
#include "tools/model/architectures/qwen4exp.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <sstream>

namespace hrx::loom_port::testing {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Path(const char *leaf) {
  std::filesystem::path root =
      std::getenv("TEST_SRCDIR") ? std::getenv("TEST_SRCDIR") : ".";
  root /=
      std::getenv("TEST_WORKSPACE") ? std::getenv("TEST_WORKSPACE") : "_main";
  return (root / "lib/architectures/qwen4exp" / leaf).string();
}
std::vector<int64_t> Words(const std::vector<uint8_t> &bytes,
                           unsigned width = 8) {
  EXPECT_EQ(bytes.size() % width, 0u);
  std::vector<int64_t> out;
  for (size_t i = 0; i + width <= bytes.size(); i += width) {
    uint64_t n = 0;
    for (unsigned j = 0; j < width; ++j)
      n |= uint64_t(bytes[i + j]) << (8 * j);
    out.push_back(int64_t(n));
  }
  return out;
}
std::string Config(int64_t T, int64_t C, int64_t dflash_depth = 0) {
#ifdef LOOM_PORT_FLASH_REAL_ASSETS
  const char *dir = std::getenv("HRX_FLASH_NEXT_GGUF_DIR");
  if (!dir) {
    ADD_FAILURE() << "HRX_FLASH_NEXT_GGUF_DIR required";
    return {};
  }
  struct Close {
    void operator()(FILE *f) const {
      if (f)
        std::fclose(f);
    }
  };
  std::vector<std::unique_ptr<FILE, Close>> files;
  std::vector<FILE *> raw;
  for (unsigned i = 1; i <= 4; ++i) {
    files.emplace_back(std::fopen(
        (std::string(dir) + "/model-0000" + std::to_string(i) + ".gguf")
            .c_str(),
        "rb"));
    if (!files.back()) {
      ADD_FAILURE() << "missing split input";
      return {};
    }
    raw.push_back(files.back().get());
  }
  model::GgufCatalogSet set;
  model::ModelDescriptor descriptor;
  std::string error;
  if (!model::ReadGgufCatalogSet(raw, &set, &error) ||
      !model::ReadQwen4ExpDescriptor(set.merged, &descriptor, &error) ||
      !model::ResolveQwen4ExpVocabulary(raw.front(), set.merged, &descriptor,
                                        &error)) {
    ADD_FAILURE() << error;
    return {};
  }
  ConfigurationSettings settings;
  settings.token_capacity = T;
  settings.context_capacity = C;
  (void)dflash_depth;
  settings.weight_members = {"primary", "part1", "part2", "part3"};
  ConfigurationFacts facts;
  if (!DeriveConfiguration(descriptor, "primary", settings, &facts, &error)) {
    ADD_FAILURE() << error;
    return {};
  }
  return facts.source;
#else
  const int64_t recurrent = 115642624, qsa = 12 * (2112 * C + 768);
  std::ostringstream out;
  out << "config.def @loom_port.model.token_capacity = " << T << " : index\n"
      << "config.def @loom_port.model.context_capacity = " << C << " : index\n"
      << "config.def @loom_port.model.hidden_size = 2048 : index\n"
      << "config.def @qwen4exp.model.packet_capacity = 256 : index\n"
      << "config.def @qwen4exp.model.map_origin = 640 : offset\n"
      << "config.def @qwen4exp.model.predictor_enabled = 1 : index\n"
      << "config.def @qwen4exp.model.dflash_depth = " << dflash_depth
      << " : index\n"
      << "config.def @qwen4exp.model.ple_table_rows = 320001536 : index\n"
      << "config.def @qwen4exp.model.ple_row_blocks = 5 : index\n"
      << "config.def @qwen4exp.model.ple_block_bytes = 18 : index\n";
  for (auto [name, n] : std::map<std::string, int64_t>{
           {"hidden_capacity_bytes", T * 20480},
           {"dflash_feature_bytes", dflash_depth ? T * 5 * 2048 * 4 : 0},
           {"dflash_cache_bytes", dflash_depth ? C * 5 * 2 * 256 * 2 : 0},
           {"private_row_stride", 256 + recurrent + qsa + 2048 + 256},
           {"recurrent_origin", 256},
           {"recurrent_state_bytes", recurrent},
           {"qsa_origin", 256 + recurrent + 2304},
           {"qsa_layer_state_bytes", 2112 * C + 768},
           {"qsa_state_bytes", qsa},
           {"backbone_bytes", int64_t{35} << 30},
           {"ple_table_bytes", int64_t{20} << 30},
           {"placement_scratch_bytes", int64_t{1} << 30},
           {"token_history_origin", 256 + recurrent},
           {"progress_origin", 256 + recurrent + 2048}})
    out << "config.def @qwen4exp.model." << name << " = " << n << " : i64\n";
  if (dflash_depth)
    out << R"(template.decl @qwen4exp.dflash_weight_source() -> (i32)
template.def<@qwen4exp.dflash_weight_source> priority(10) @test_dflash_weight_source() -> (i32) {
  %directory = buffer.constant utf8("") : buffer
  %file = buffer.constant utf8("draft-external.gguf") : buffer
  %source = func.call @source(%directory, %file) : (buffer, buffer) -> (i32)
  template.return %source : i32
}
)";
  return out.str() +
         EmitWeightSourceConfiguration({"primary", "part1", "part2", "part3"});
#endif
}
bool RunProfile(const std::string &config, bool bc,
                const PreparationRequest &request, PreparationObservation *out,
                std::string *error) {
  auto ok = [&](loomc_status_t status) {
    bool valid = loomc_status_is_ok(status);
    if (!valid) {
      auto m = loomc_status_message(status);
      error->assign(m.data, m.size);
    }
    loomc_status_free(status);
    return valid;
  };
  loomc_target_environment_t *e = nullptr;
  if (!ok(loomc_target_environment_create_vm(loomc_allocator_system(), &e)))
    return false;
  Owner<loomc_target_environment_t, loomc_target_environment_release> env(
      e, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = e;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *c = nullptr;
  if (!ok(loomc_context_create(&options, loomc_allocator_system(), &c)))
    return false;
  Owner<loomc_context_t, loomc_context_release> context(c,
                                                        loomc_context_release);
  loomc_workspace_t *w = nullptr;
  if (!ok(loomc_workspace_create(nullptr, loomc_allocator_system(), &w)))
    return false;
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      w, loomc_workspace_release);
  loomc_module_t *m = nullptr;
  if (!loom::LinkConfiguredProducts(
          c, w, config + EmitTerminalMarkerSource("<|im_end|>"),
          {Path(bc ? "prepare_library.loombc" : "prepare_library_text.loom")},
          {"prepare"}, &m, error))
    return false;
  Owner<loomc_module_t, loomc_module_release> module(m, loomc_module_release);
  return RunPreparation(e, c, w, m, request, out, error);
}
TEST(FlashPreparation, CompleteCurrentAbiAndFourMemberStages) {
  for (bool bc : {false, true})
    for (int64_t pages : {0, 1, 3, 1024})
      for (auto [T, C] : std::vector<std::pair<int64_t, int64_t>>{
               {8, 128}, {17, 2048}, {1024, 4096}, {2048, 4096}, {8, 262144}}) {
        const bool pooled = pages != 0;
        SCOPED_TRACE(::testing::Message() << "T=" << T << " C=" << C << " BC="
                                          << bc << " pages=" << pages);
        PreparationRequest r;
        r.prefill = T;
        r.context = C;
        r.pool = pages * C;
        r.weights = "primary";
        r.span_capacity = 1;
#ifdef LOOM_PORT_FLASH_REAL_ASSETS
        // The admitted predictor increases the exact checkpoint extent enough
        // for the default 88 GiB auto policy to select file-backed PLE. This
        // test covers the resident ABI; file placement has a separate case.
        r.memory_limit_bytes = int64_t{128} << 30;
#endif
        PreparationObservation out;
        std::string error;
        ASSERT_TRUE(RunProfile(Config(T, C), bc, r, &out, &error)) << error;
        const int64_t recurrent = 115642624, qsa = 12 * (2112 * C + 768);
        const int64_t tokens = 256 + recurrent, progress = tokens + 2048;
        const int64_t cache = progress + 256, stride = cache + qsa;
        std::vector<int64_t> allocations;
        for (auto [bytes, clear] : std::vector<std::pair<int64_t, int64_t>>{
                 {T * 20480, T * 20480},
                 {pooled ? cache + pages * qsa : stride,
                  pooled ? cache : stride},
                 {4192, 0},
                 {pooled ? 768 : 512, 0},
                 {std::max<int64_t>(4096, T * 4), 0},
                 {64, 0},
                 {0, 0},
                 {0, 0},
                 {0, 0},
                 {0, 0},
                 {0, 0}}) {
          allocations.insert(allocations.end(), {bytes, 256, clear});
        }
        EXPECT_EQ(Words(out.buffers[2]), allocations);
        EXPECT_EQ(
            Words(out.buffers[3]),
            (std::vector<int64_t>{0, 12, pooled ? 0 : cache, pooled ? 0 : qsa,
                                  tokens, 2048, progress, 32}));
        std::vector<int64_t> origins(64, 0);
        origins[0] = origins[1] = 256;
        origins[2] = cache;
        EXPECT_EQ(Words(out.buffers[4]), origins);
        EXPECT_EQ(Words(out.buffers[5]), std::vector<int64_t>(64, 0));
        std::vector<int64_t> geometry{pooled ? C : 64, 512,       0, 384, 256,
                                      stride,          recurrent, 1};
        if (pooled)
          geometry.insert(geometry.end(), {1, cache, 1, pages * qsa, qsa});
        EXPECT_EQ(Words(out.buffers[6]), geometry);
        const auto control = Words(out.buffers[0], 4);
        ASSERT_GE(control.size(), 10u);
        EXPECT_EQ((std::vector<int64_t>(control.begin(), control.begin() + 4)),
                  (std::vector<int64_t>{101, 102, T, UINT32_MAX}));
        EXPECT_EQ(std::string(out.buffers[1].begin(), out.buffers[1].end()),
                  "<|im_end|>");
        EXPECT_EQ(out.effective_prefill, T);
        EXPECT_EQ(out.shared, 2);
        ASSERT_EQ(out.stages.size(), 2u);
        ASSERT_EQ(out.parameters.size(), 2u);
        ASSERT_EQ(out.source_files.size(), 2u);
        std::vector<int64_t> tags{T, 1};
        std::vector<std::string> roots{
            pooled ? "generated.qwen4exp_paged_epoch"
                   : "generated.qwen4exp_epoch",
            pooled ? "generated.qwen4exp_paged_decode_epoch"
                   : "generated.qwen4exp_decode_epoch"};
        for (size_t i = 0; i < roots.size(); ++i) {
          EXPECT_EQ(out.stages[i].root, roots[i]);
          EXPECT_EQ(out.stages[i].tag, tags[i]);
          EXPECT_EQ(out.parameters[i].binding, 0);
          EXPECT_EQ(out.parameters[i].stage, 101 + i);
          // The existing observer's `source` field records native input slot2;
          // it separately resolves and checks source ID slot3 before recording
          // path.
          EXPECT_EQ(out.parameters[i].source, 0);
          EXPECT_TRUE(out.parameters[i].directory.empty());
          EXPECT_EQ(out.parameters[i].path, "primary");
          EXPECT_EQ(out.parameters[i].policy, "weights.loom");
          EXPECT_EQ(out.source_files[i],
                    (std::vector<std::pair<std::string, std::string>>{
                        {"", "primary"},
                        {"", "part1"},
                        {"", "part2"},
                        {"", "part3"}}));
        }
      }
}
TEST(FlashPreparation, LowBudgetDeclaresFileStagesAndRetainedBuffers) {
  for (bool bytecode : {false, true}) {
    PreparationRequest request;
    request.prefill = 8;
    request.context = 128;
    request.pool = 128;
    request.memory_limit_bytes = int64_t{48} << 30;
    PreparationObservation observed;
    std::string error;
    ASSERT_TRUE(
        RunProfile(Config(8, 128), bytecode, request, &observed, &error))
        << error;
    EXPECT_EQ(observed.shared, 0);
    ASSERT_EQ(observed.stages.size(), 7u);
    EXPECT_EQ(observed.stages[0].root,
              "generated.qwen4exp_file_prefix_paged_prefill");
    EXPECT_EQ(observed.stages[2].root,
              "generated.qwen4exp_file_suffix_paged_prefill");
    EXPECT_EQ(observed.stages[4].root, "generated.qwen4exp_file_produce_paged");
    EXPECT_EQ(observed.stages[6].root, "generated.qwen4exp_file_publish");
    EXPECT_EQ(observed.parameters.size(), 4u);
    EXPECT_EQ(observed.source_files.size(), 1u);
    EXPECT_EQ(observed.storage_bytes.size(), 3u);
  }
}

#ifndef LOOM_PORT_FLASH_REAL_ASSETS
TEST(FlashPreparation, DFlashBindsIndependentDraftStorageAndStages) {
  struct Case {
    int64_t depth;
    int64_t prefill;
    int64_t context;
    size_t shapes;
  };
  for (const auto [depth, prefill, context, shapes] :
       {Case{3, 8, 128, 3}, Case{15, 16, 128, 4}, Case{3, 128, 4096, 7}}) {
    for (bool bytecode : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "depth=" << depth << " prefill=" << prefill
                   << " context=" << context << " bytecode=" << bytecode);
      PreparationRequest request;
      request.prefill = prefill;
      request.context = context;
      request.pool = context;
      request.draft_depth = depth;
      request.memory_limit_bytes = int64_t{88} << 30;
      request.weights = "primary";
      PreparationObservation out;
      std::string error;
      const auto config = Config(prefill, context, depth);
      ASSERT_TRUE(RunProfile(config, bytecode, request, &out, &error)) << error;
      EXPECT_EQ(out.effective_prefill, prefill);
      const size_t proposal = 2 + shapes;
      const size_t warm = proposal + 1;
      const size_t verify = warm + shapes;
      const size_t continuation = verify + shapes;
      ASSERT_EQ(out.stages.size(), continuation + 1);
      ASSERT_EQ(out.parameters.size(), continuation + 1);
      EXPECT_EQ(out.stages[proposal].root, "loom_port.dflash.propose");
      EXPECT_EQ(out.stages[warm].root, "loom_port.dflash.warm");
      EXPECT_EQ(out.stages[verify].root, "qwen4exp_verify");
      EXPECT_EQ(out.stages[continuation].root, "qwen4exp_continue");
      for (size_t ordinal = 0; ordinal < shapes; ++ordinal) {
        const int64_t tag = int64_t{2} << ordinal;
        EXPECT_EQ(out.stages[2 + ordinal].tag, tag);
        EXPECT_EQ(out.stages[warm + ordinal].tag, tag);
        EXPECT_EQ(out.stages[verify + ordinal].tag, tag);
      }
      EXPECT_EQ(out.parameters[proposal].policy,
                "proposal-target-weights.loom");
      EXPECT_EQ(out.parameters[proposal].path, "primary");
      EXPECT_EQ(out.parameters[proposal + 1].policy,
                "proposal-draft-weights.loom");
      EXPECT_EQ(out.parameters[proposal + 1].path, "draft-external.gguf");
      EXPECT_EQ(out.parameters[warm + 1].policy, "draft-weights.loom");
      EXPECT_EQ(out.parameters[warm + 1].path, "draft-external.gguf");
      const auto state = Words(out.buffers[0], 4);
      EXPECT_EQ(state.at(2), shapes);
      EXPECT_EQ(state.at(4), 1);
      const auto allocations = Words(out.buffers[2]);
      EXPECT_EQ(allocations.at(0), request.prefill * (20480 + 5 * 2048 * 4));
      EXPECT_EQ(allocations.at(9 * 3), context * 5 * 2 * 256 * 2);
      request.draft_depth = 1;
      EXPECT_FALSE(RunProfile(config, bytecode, request, &out, &error));
    }
  }
}

TEST(FlashPreparation, DeclaresMtpCatalogAndTransactionalStorage) {
  for (bool bc : {false, true}) {
    PreparationRequest r;
    r.prefill = 8;
    r.context = 128;
    r.pool = 128;
    r.span_capacity = 1;
    r.draft_depth = 1;
    r.memory_limit_bytes = int64_t{128} << 30;
    r.weights = "primary";
    PreparationObservation out;
    std::string error;
    ASSERT_TRUE(RunProfile(Config(8, 128), bc, r, &out, &error)) << error;
    ASSERT_EQ(out.stages.size(), 36u);
    ASSERT_EQ(out.parameters.size(), 61u);
    auto state = Words(out.buffers[0], 4);
    ASSERT_GE(state.size(), 10u);
    state.resize(10);
    EXPECT_EQ(state,
              (std::vector<int64_t>{101, 102, 8, 111, 0, 103, 0, 0, 120, 0}));
    EXPECT_EQ(out.stages[10].root, "qwen4exp_mtp_propose");
    EXPECT_EQ(out.stages[10].tag, 1);
    EXPECT_EQ(out.stages[18].tag, 256);
    EXPECT_EQ(out.stages[19].root, "qwen4exp_mtp_warm");
    EXPECT_EQ(out.stages[27].root, "qwen4exp_verify");
    EXPECT_EQ(out.stages[35].root, "qwen4exp_continue");
    size_t predictor_capacities = 0;
    for (const auto &config : out.configurations) {
      if (config.key != "loom_port.model.token_capacity")
        continue;
      const auto &stage = out.stages.at(config.stage - 101);
      if (stage.root == "qwen4exp_mtp_propose" ||
          stage.root == "qwen4exp_mtp_warm") {
        EXPECT_EQ(config.value, std::min(stage.tag, int64_t{8}));
        ++predictor_capacities;
      }
    }
    EXPECT_EQ(predictor_capacities, 17u);
    size_t parameter = 10;
    for (size_t stage = 10; stage < 19; ++stage) {
      for (int binding = 0; binding < 3; ++binding, ++parameter) {
        EXPECT_EQ(out.parameters[parameter].stage, 101 + stage);
        EXPECT_EQ(out.parameters[parameter].binding, binding);
      }
    }
    for (size_t stage = 19; stage < 27; ++stage) {
      for (int binding = 0; binding < 2; ++binding, ++parameter) {
        EXPECT_EQ(out.parameters[parameter].stage, 101 + stage);
        EXPECT_EQ(out.parameters[parameter].binding, binding);
      }
    }
    for (size_t stage = 27; stage < 35; ++stage, ++parameter) {
      EXPECT_EQ(out.parameters[parameter].stage, 101 + stage);
      EXPECT_EQ(out.parameters[parameter].binding, 0);
    }
    EXPECT_EQ(parameter, out.parameters.size());
    const int64_t recurrent = 115642624;
    const int64_t qsa_layer = 2112 * 128 + 768;
    const int64_t qsa = 12 * qsa_layer;
    const int64_t cache = 256 + recurrent + 2304;
    const int64_t arena = cache + qsa;
    std::vector<int64_t> expected;
    int64_t carry_bytes = 16384;
#ifdef LOOM_PORT_FLASH_REAL_ASSETS
    carry_bytes = 20480;
#endif
    for (auto [bytes, clear] : std::vector<std::pair<int64_t, int64_t>>{
             {8 * 20480, 8 * 20480},
             {arena + recurrent, cache + recurrent},
             {40 + 136 * 256, 0},
             {768, 0},
             {4096, 0},
             {4 * 256, 0},
             {carry_bytes, carry_bytes},
             {12 + 24 * 256, 0},
             {84 * 256, 0},
             {qsa_layer, qsa_layer},
             {768, 0}})
      expected.insert(expected.end(), {bytes, 256, clear});
    EXPECT_EQ(Words(out.buffers[2]), expected);
    const auto origins = Words(out.buffers[4]);
    ASSERT_EQ(origins.size(), 16u * 5u);
    const auto geometry = Words(out.buffers[6]);
    ASSERT_EQ(geometry.size(), 13u);
    const int64_t shadow = origins[15 * 5];
    EXPECT_EQ(shadow, geometry[4] + recurrent);
    EXPECT_LE(shadow + recurrent, geometry[4] + geometry[6]);
    EXPECT_EQ(origins[2], cache + recurrent);
    EXPECT_EQ(geometry[9], origins[2]);
  }
}
#endif

TEST(FlashPreparation, MissingPredictorPermitsOnlyDepthZero) {
  auto config = Config(8, 128);
  const std::string name = "config.def @qwen4exp.model.predictor_enabled = ";
  const auto position = config.find(name);
  ASSERT_NE(position, std::string::npos);
  config[position + name.size()] = '0';
  for (bool bytecode : {false, true}) {
    PreparationRequest request;
    request.prefill = 8;
    request.context = 128;
    request.memory_limit_bytes = int64_t{128} << 30;
    PreparationObservation observed;
    std::string error;
    ASSERT_TRUE(RunProfile(config, bytecode, request, &observed, &error))
        << error;
    ASSERT_EQ(observed.stages.size(), 2u);
    request.draft_depth = 1;
    PreparationObservation rejected;
    EXPECT_FALSE(RunProfile(config, bytecode, request, &rejected, &error));
  }
}

TEST(FlashPreparation, RejectsUnsupportedProfilesAndMissingConfiguration) {
  const auto config = Config(8, 128);
  for (bool bc : {false, true}) {
    for (unsigned bad = 0; bad < 16; ++bad) {
      SCOPED_TRACE(::testing::Message() << "bad=" << bad << " BC=" << bc);
      PreparationRequest r;
      r.prefill = 8;
      r.context = 128;
      r.pool = 0;
      r.span_capacity = 1;
      switch (bad) {
      case 0:
        r.prefill = 7;
        break;
      case 1:
        r.context = 64;
        break;
      case 2:
        r.pool = 129;
        break;
      case 3:
        r.rows = 2;
        break;
      case 4:
        r.pins = 1;
        break;
      case 5:
        r.draft_depth = 8;
        break;
      case 6:
        r.options_fields = 1;
        break;
      case 7:
        r.options_type = 0;
        break;
      case 8:
        r.span_capacity = 0;
        break;
      case 9:
        r.span_capacity = 9;
        break;
      case 10:
        r.span_capacity = -1;
        break;
      case 11:
        r.span_capacity = 9223372036854775807;
        break;
      case 12:
        r.span_capacity = INT64_MIN;
        break;
      case 13:
        r.pool = -128;
        break;
      case 14:
        r.pool = int64_t{4294967296} * r.context;
        break;
      case 15:
        r.pool = INT64_MAX - (INT64_MAX % r.context);
        break;
      }
      PreparationObservation out;
      std::string error;
      EXPECT_FALSE(RunProfile(config, bc, r, &out, &error));
      EXPECT_FALSE(error.empty());
    }
    PreparationRequest r;
    PreparationObservation out;
    std::string error;
    EXPECT_FALSE(RunProfile("", bc, r, &out, &error));
  }
}
} // namespace
} // namespace hrx::loom_port::testing
