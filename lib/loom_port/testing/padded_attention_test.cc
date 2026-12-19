// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/padded_attention.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/prepare_vm.h"
#include "lib/loom_port/token_policy.h"
#include "loomc/target/vm.h"
#include "loomc/target/amdgpu.h"
#include <fstream>
#include <iterator>
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
using namespace hrx::loom_port;
namespace {
template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Runfile(const char *p) {
  return std::string(std::getenv("TEST_SRCDIR")) + "/" +
         std::getenv("TEST_WORKSPACE") + "/" + p;
}
std::vector<PaddedAttentionLayer> Layers(int L, int Q, int local, int global) {
  std::vector<PaddedAttentionLayer> result;
  for (int l = 0; l < L; ++l)
    result.push_back({uint64_t(l % 6 == 5 ? 512 : 256), uint64_t(Q),
                      uint64_t(l % 6 == 5 ? global : local)});
  return result;
}
TEST(H512Native, CheckedPaddedPlanes) {
  std::string error;
  for (auto profile : std::vector<std::array<int, 4>>{
           {48, 16, 8, 1}, {60, 32, 16, 4}, {30, 16, 8, 2}}) {
    auto ls = Layers(profile[0], profile[1], profile[2], profile[3]);
    for (uint64_t P : {64, 128, 1088}) {
      const uint64_t M = 256 * profile[2], B = 1284,
                     expected = B + 4 * profile[0] * P * M;
      PaddedAttentionCache out;
      ASSERT_TRUE(
          DerivePaddedAttentionCache(ls, P, B, expected, true, &out, &error))
          << error;
      EXPECT_EQ(out.row_stride, 2 * M);
      EXPECT_EQ(out.plane_stride, 2 * P * M);
      EXPECT_EQ(out.arena_end, expected);
      EXPECT_EQ(out.plane_count, 2 * profile[0]);
      uint64_t previous = B;
      for (size_t l = 0; l < ls.size(); ++l) {
        EXPECT_EQ(out.planes[l][0], previous);
        EXPECT_EQ(out.planes[l][1], previous + 2 * P * M);
        EXPECT_LE(2 * ls[l].kv_heads * ls[l].head_size, out.row_stride);
        previous = out.planes[l][1] + out.plane_stride;
      }
      EXPECT_EQ(previous, expected);
      const auto original = out.planes;
      EXPECT_FALSE(DerivePaddedAttentionCache(ls, P, B, expected - 1, true,
                                              &out, &error));
      EXPECT_EQ(out.planes, original);
    }
  }
  PaddedAttentionCache out;
  auto ls = Layers(48, 16, 8, 1);
  for (uint64_t P : {0, 1, 63, 65, 262145})
    EXPECT_FALSE(DerivePaddedAttentionCache(ls, P, 1284, UINT64_MAX, true, &out,
                                            &error));
  EXPECT_FALSE(DerivePaddedAttentionCache(ls, 64, UINT64_MAX - 3, UINT64_MAX,
                                          true, &out, &error));
  EXPECT_FALSE(
      DerivePaddedAttentionCache(ls, 64, 1285, UINT64_MAX, true, &out, &error));
  EXPECT_FALSE(
      DerivePaddedAttentionCache({}, 64, 1284, UINT64_MAX, true, &out, &error));
  for (auto bad : std::vector<PaddedAttentionLayer>{{128, 16, 8},
                                                    {512, 0, 1},
                                                    {512, 129, 1},
                                                    {512, 16, 0},
                                                    {512, 16, 3},
                                                    {512, 16, 32}}) {
    auto wrong = ls;
    wrong[5] = bad;
    EXPECT_FALSE(DerivePaddedAttentionCache(wrong, 64, 1284, UINT64_MAX, true,
                                            &out, &error));
  }
  EXPECT_TRUE(DerivePaddedAttentionCache(ls, 17, 1284, UINT64_MAX, false, &out,
                                         &error));
}
TEST(H512Native, OwningHostPageMapAdmission) {
  std::string error;
  EXPECT_TRUE(ValidatePaddedAttentionMap(128, 128, {1, 0}, &error));
  EXPECT_TRUE(ValidatePaddedAttentionMap(65, 256, {3, 1}, &error));
  EXPECT_TRUE(ValidatePaddedAttentionMap(1, 64, {0}, &error));
  std::vector<int32_t> full(4096);
  for (int i = 0; i < 4096; ++i)
    full[i] = 65535 - i;
  EXPECT_TRUE(ValidatePaddedAttentionMap(262144, 4194304, full, &error));
  for (const auto &bad : std::vector<std::vector<int32_t>>{
           {}, {0}, {0, 1, 2}, {-1, 0}, {0, 2}, {1, 1}})
    EXPECT_FALSE(ValidatePaddedAttentionMap(128, 128, bad, &error));
  EXPECT_FALSE(ValidatePaddedAttentionMap(128, 64, {0, 1}, &error));
  for (uint64_t P : {0, 63, 65, 4194368})
    EXPECT_FALSE(ValidatePaddedAttentionMap(64, P, {0}, &error));
  for (uint64_t C : {0, 262145})
    EXPECT_FALSE(ValidatePaddedAttentionMap(C, 4194304, full, &error));
}
TEST(H512Native, FrequencyDescriptorAdmissionIsTransactional) {
  hrx::model::TensorRecord t;
  t.rank = 1;
  t.storage_type = 0;
  t.absolute_offset = 64;
  t.byte_size = 1024;
  t.normalized_extents = {256, 1, 1, 1};
  for (int mode = 0; mode < 7; ++mode) {
    auto bad = t;
    if (mode == 1)
      bad.storage_type = 30;
    if (mode == 2)
      bad.normalized_extents[0] = 255;
    if (mode == 3)
      bad.byte_size = 1020;
    if (mode == 4)
      bad.rank = 2;
    if (mode == 5)
      bad.absolute_offset = 65;
    if (mode == 6)
      bad.absolute_offset = uint64_t(std::numeric_limits<int64_t>::max()) + 1;
    uint64_t pairs = 777;
    std::string error;
    bool ok = DeriveGemma4ProportionalRotaryPairs(bad, 512, &pairs, &error);
    EXPECT_EQ(ok, mode == 0);
    EXPECT_EQ(pairs, mode == 0 ? 64 : 777);
  }
  uint64_t pairs = 777;
  std::string error;
  EXPECT_FALSE(DeriveGemma4ProportionalRotaryPairs(t, 256, &pairs, &error));
  EXPECT_EQ(pairs, 777);
}
TEST(H512Native, ActualPayloadAndLayerMap) {
  struct Input {
    const char *env;
    int L, Q, local, global;
    uint64_t size;
  };
  for (auto i : std::vector<Input>{
           {"LOOM_PORT_H512_12B_GGUF", 48, 16, 8, 1, 7121861440ull},
           {"LOOM_PORT_H512_31B_GGUF", 60, 32, 16, 4, 18323733440ull},
           {"LOOM_PORT_H512_26B_GGUF", 30, 16, 8, 2, 16796017248ull}}) {
    const char *p = std::getenv(i.env);
    if (!p || !*p)
      GTEST_SKIP() << i.env << " missing";
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(p, "rb"),
                                                       std::fclose);
    ASSERT_TRUE(file);
    ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
    hrx::model::GgufCatalog c;
    std::string error;
    ASSERT_TRUE(hrx::model::ReadGgufCatalog(file.get(), &c, &error)) << error;
    EXPECT_EQ(c.file_size, i.size);
    auto tensor =
        std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
          return t.name == "rope_freqs.weight";
        });
    ASSERT_NE(tensor, c.tensors.end());
    uint64_t pairs = 0;
    ASSERT_TRUE(
        DeriveGemma4ProportionalRotaryPairs(*tensor, 512, &pairs, &error))
        << error;
    EXPECT_EQ(pairs, 64);
    auto windows =
        hrx::model::FindMetadata(c, "gemma4.attention.sliding_window_pattern");
    auto heads = hrx::model::FindMetadata(c, "gemma4.attention.head_count_kv");
    ASSERT_TRUE(windows && heads);
    ASSERT_EQ(windows->elements.size(), i.L);
    ASSERT_EQ(heads->elements.size(), i.L);
    std::vector<PaddedAttentionLayer> ls;
    for (int l = 0; l < i.L; ++l) {
      auto local = std::get_if<bool>(&windows->elements[l]);
      auto ku = std::get_if<uint64_t>(&heads->elements[l]);
      auto ki = std::get_if<int64_t>(&heads->elements[l]);
      ASSERT_TRUE(local && (ku || ki));
      uint64_t kh = ku ? *ku : uint64_t(*ki);
      EXPECT_EQ(kh, *local ? i.local : i.global);
      ls.push_back({*local ? 256u : 512u, uint64_t(i.Q), kh});
    }
    PaddedAttentionCache out;
    ASSERT_TRUE(DerivePaddedAttentionCache(ls, 128, 1284, UINT64_MAX, true,
                                           &out, &error))
        << error;
    EXPECT_EQ(out.row_stride, uint64_t(i.local) * 512);
    const int E = i.L == 48 ? 3840 : i.L == 60 ? 5376 : 2816;
    for (int layer : {0, 5}) {
      int H = layer == 0 ? 256 : 512;
      int KH = layer == 0 ? i.local : i.global;
      for (const auto &role :
           {"attn_q.weight", "attn_k.weight", "attn_v.weight",
            "attn_q_norm.weight", "attn_k_norm.weight"}) {
        std::string name = "blk." + std::to_string(layer) + "." + role;
        auto t = std::find_if(c.tensors.begin(), c.tensors.end(),
                              [&](const auto &t) { return t.name == name; });
        if (layer == 5 && std::string(role) == "attn_v.weight") {
          EXPECT_EQ(t, c.tensors.end());
          continue;
        }
        ASSERT_NE(t, c.tensors.end());
        const bool norm = std::string(role).find("norm") != std::string::npos;
        const bool query = std::string(role) == "attn_q.weight";
        EXPECT_EQ(t->rank, norm ? 1 : 2);
        EXPECT_EQ(t->normalized_extents[0], norm ? H : E);
        EXPECT_EQ(t->normalized_extents[1], norm ? 1 : (query ? i.Q : KH) * H);
        EXPECT_EQ(t->storage_type, norm                                   ? 0
                                   : std::string(role) == "attn_v.weight" ? 14
                                                                          : 12);
        uint64_t expected =
            norm ? H * 4
                 : uint64_t(E / 256) * (query ? i.Q : KH) * H *
                       (std::string(role) == "attn_v.weight" ? 210 : 144);
        EXPECT_EQ(t->byte_size, expected);
        EXPECT_LT(t->absolute_offset, c.file_size);
        EXPECT_LE(t->byte_size, c.file_size - t->absolute_offset);
      }
    }
  }
}
TEST(H512Native, OrdinaryThirteenWordGeometry) {
  for (auto profile : std::vector<std::array<int, 4>>{
           {48, 16, 8, 1}, {60, 32, 16, 4}, {30, 16, 8, 2}}) {
    for (bool bc : {false, true})
      for (int requested_context : {128, 1025}) {
        loomc_target_environment_t *raw_env = nullptr;
        ASSERT_TRUE(loomc_status_is_ok(loomc_target_environment_create_vm(
            loomc_allocator_system(), &raw_env)));
        Owner<loomc_target_environment_t, loomc_target_environment_release> env(
            raw_env, loomc_target_environment_release);
        loomc_context_target_options_t target{};
        target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
        target.target_environment = env.get();
        loomc_context_options_t options{};
        options.next = &target;
        loomc_context_t *raw_context = nullptr;
        ASSERT_TRUE(loomc_status_is_ok(loomc_context_create(
            &options, loomc_allocator_system(), &raw_context)));
        Owner<loomc_context_t, loomc_context_release> context(
            raw_context, loomc_context_release);
        loomc_workspace_t *raw_ws = nullptr;
        ASSERT_TRUE(loomc_status_is_ok(loomc_workspace_create(
            nullptr, loomc_allocator_system(), &raw_ws)));
        Owner<loomc_workspace_t, loomc_workspace_release> ws(
            raw_ws, loomc_workspace_release);
        const int L = profile[0], M = profile[2] * 256, C = requested_context,
                  P = (C + 63) / 64 * 64, T = 17, B = 1284;
        std::ostringstream config;
        config
            << "config.def @loom_port.serving.recurrent_origin = 256 : offset\n";
        for (auto p : std::vector<std::pair<const char *, int>>{
                 {"hidden_size", L == 48   ? 3840
                                 : L == 60 ? 5376
                                           : 2816},
                 {"layer_count", L},
                 {"kv_size", M},
                 {"history_capacity", 129},
                 {"token_capacity", T},
                 {"cache_capacity", C},
                 {"pool_capacity", P},
                 {"max_pool_capacity", 1 << 22},
                 {"recurrent_bytes", 4}})
          config << "config.def @loom_port.serving." << p.first << " = "
                 << p.second << " : index\n";
        config << "config.def @loom_port.serving.cache_base = " << B
               << " : offset\n";
        auto text =
            EmitWeightSourceConfiguration() + config.str() +
            "config.def @loom_port.serving.map_origin = 2048 : offset\n";
        // This geometry-only fixture supplies its own stage root and records
        // the same cold pool binding required from generated ordinary joins.
        text += R"loom(
global.rodata.def @root = bytes("68656164")
global.rodata.def @pool_key = bytes("666978747572652e706f6f6c5f6361706163697479")
func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)
func.def public @ordinary.bind_pool(%stage: i32, %pool: i64) {
  %key = global.load @pool_key : buffer
  func.call @config_i64(%stage, %key, %pool) : (i32, buffer, i64)
  func.return
}
func.def public @ordinary.epoch_root(%tokens: i64) -> (buffer) {
  %v = global.load @root : buffer
  func.return %v : buffer
}
func.def public @ordinary.state_bytes() -> (offset) {
  %bytes = index.constant 12 : offset
  func.return %bytes : offset
}
func.def public @ordinary.prepare_shapes(%state: buffer, %capacity: i64, %fallback: i32, %weights: buffer, %pool: i64) -> (i32) {
  %extra = scalar.constant 0 : i32
  func.return %extra : i32
}
func.def public @ordinary.unsupported() -> (buffer) {
  %v = global.load @root : buffer
  func.return %v : buffer
}
)loom" + EmitTerminalMarkerSource("</s>");
        loomc_module_t *raw_module = nullptr;
        std::string error;
        ASSERT_TRUE(LinkConfiguredProducts(
            context.get(), ws.get(), text,
            {Runfile("lib/serving/ordinary_prepare.loom")}, {"prepare"}, false,
            &raw_module, &error))
            << error;
        Owner<loomc_module_t, loomc_module_release> module(
            raw_module, loomc_module_release);
        // Exercise the same actual source and serialized BC module through the
        // ordinary native VM preparation helper.
        if (bc) {
          loomc_source_t *source = nullptr;
          loomc_module_serialize_options_t serialize{};
          serialize.format = LOOMC_SOURCE_FORMAT_BYTECODE;
          ASSERT_TRUE(loomc_status_is_ok(loomc_module_serialize_to_source(
              module.get(), &serialize, loomc_allocator_system(), &source)));
          Owner<loomc_source_t, loomc_source_release> serialized(
              source, loomc_source_release);
          loomc_module_t *reloaded = nullptr;
          loomc_result_t *result = nullptr;
          ASSERT_TRUE(loomc_status_is_ok(loomc_module_deserialize_from_source(
              context.get(), ws.get(), source, nullptr,
              loomc_allocator_system(), &reloaded, &result)));
          ASSERT_TRUE(result && loomc_result_succeeded(result));
          loomc_result_release(result);
          module.reset(reloaded);
        }
        hrx::loom_port::testing::PreparationRequest request;
        request.prefill = T;
        request.context = C;
        request.pool = P;
        request.span_capacity = 1;
        hrx::loom_port::testing::PreparationObservation out;
        ASSERT_TRUE(hrx::loom_port::testing::RunPreparation(
            env.get(), context.get(), ws.get(), module.get(), request, &out,
            &error))
            << error;
        ASSERT_EQ(out.buffers[6].size(), 104);
        std::array<int64_t, 13> geometry;
        std::memcpy(geometry.data(), out.buffers[6].data(), 104);
        EXPECT_EQ(geometry,
                  (std::array<int64_t, 13>{64, 2048, 0, 64, 256, B, 4, 1, 1, B,
                                           2 * L, 2 * P * M, 128 * M}));
        ASSERT_EQ(out.stages.size(), 2u);
        ASSERT_EQ(out.configurations.size(), out.stages.size());
        for (size_t i = 0; i < out.stages.size(); ++i) {
          EXPECT_EQ(out.configurations[i].stage, out.stages[i].id);
          EXPECT_EQ(out.configurations[i].key, "fixture.pool_capacity");
          EXPECT_EQ(out.configurations[i].value, P);
        }
      }
  }
}

TEST(H512Native, TypedProductionAdmission) {
  std::ifstream input(Runfile("lib/programs/decoder/padded_attention.loom"));
  ASSERT_TRUE(input);
  std::string file((std::istreambuf_iterator<char>(input)),
                   std::istreambuf_iterator<char>());
  for (unsigned mode = 0; mode < 4; ++mode) {
    const bool read_only = mode / 2, bc = mode % 2;
    const std::string operation =
        read_only ? "llm.attention.padded_read" : "llm.attention.padded";
    auto begin = file.find("template.decl @" + operation + "(");
    ASSERT_NE(begin, std::string::npos);
    const auto declaration =
        file.substr(begin, file.find(')', begin) - begin + 1) + "\n";
    loomc_target_environment_t *raw_env = nullptr;
    ASSERT_TRUE(loomc_status_is_ok(loomc_target_environment_create_amdgpu(
        loomc_allocator_system(), &raw_env)));
    Owner<loomc_target_environment_t, loomc_target_environment_release> env(
        raw_env, loomc_target_environment_release);
    loomc_context_target_options_t target{};
    target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target.target_environment = env.get();
    loomc_context_options_t options{};
    options.next = &target;
    loomc_context_t *raw_context = nullptr;
    ASSERT_TRUE(loomc_status_is_ok(loomc_context_create(
        &options, loomc_allocator_system(), &raw_context)));
    Owner<loomc_context_t, loomc_context_release> context(
        raw_context, loomc_context_release);
    loomc_workspace_t *raw_ws = nullptr;
    ASSERT_TRUE(loomc_status_is_ok(
        loomc_workspace_create(nullptr, loomc_allocator_system(), &raw_ws)));
    Owner<loomc_workspace_t, loomc_workspace_release> ws(
        raw_ws, loomc_workspace_release);
    for (const auto &kind : {"valid_global12",
                             "valid_odd_heads",
                             "valid_compact_row",
                             "valid_unlisted_local",
                             "valid_unlisted_global",
                             "valid_max_row",
                             "valid_global26",
                             "valid_global31",
                             "valid_local16",
                             "valid_local32",
                             "valid_local_c16",
                             "valid_local_c17",
                             "valid_local_c128",
                             "valid_local_c512",
                             "valid_h256_global",
                             "valid_dense",
                             "valid_bolt_local",
                             "valid_bolt_local_c17",
                             "valid_bolt_local_c128",
                             "valid_bolt_global",
                             "bad_bolt_window",
                             "valid_c16",
                             "valid_c17",
                             "valid_split_c1",
                             "valid_split_c17",
                             "valid_c512",
                             "short_cache",
                             "overlap",
                             "same_origins",
                             "reversed",
                             "misaligned_k",
                             "misaligned_v",
                             "overflow",
                             "bad_H",
                             "bad_QH",
                             "bad_KH",
                             "bad_M",
                             "bad_M_alignment",
                             "bad_M_high",
                             "bad_C0",
                             "bad_C513",
                             "bad_context0",
                             "bad_context_high",
                             "bad_pool",
                             "bad_pool_high",
                             "short_pool",
                             "bad_map_short",
                             "bad_map_long",
                             "bad_q_extent",
                             "bad_k_rank",
                             "bad_v_type",
                             "bad_gamma",
                             "bad_out_extent",
                             "bad_control"}) {
      std::string k = kind;
      SCOPED_TRACE(k);
      SCOPED_TRACE(bc);
      uint64_t C = 1, H = 512, QH = 16, KH = 1, M = 2048, capacity = 64,
               pool = 64, maps = 1, ko = 64, vo = 262208, bytes = 524352,
               pairs = 64, window = 0;
      if (k == "valid_global26")
        KH = 2;
      if (k == "valid_global31") {
        QH = 32;
        KH = 4;
        M = 4096;
        vo = 524352;
        bytes = 1048640;
      }
      if (k.rfind("valid_local", 0) == 0 || k == "valid_h256_global") {
        H = 256;
        QH = k == "valid_local32" ? 32 : 16;
        KH = QH / 2;
        M = KH * H;
        window = k == "valid_h256_global" ? 0 : 1024;
        pairs = 128;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k.rfind("valid_bolt_local", 0) == 0 || k == "valid_bolt_global" ||
          k == "bad_bolt_window") {
        H = k == "valid_bolt_global" ? 512 : 256;
        QH = 8;
        KH = 2;
        M = 1024;
        window = H == 256 ? (k == "bad_bolt_window" ? 511 : 512) : 0;
        pairs = H == 256 ? 128 : 64;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k == "valid_dense") {
        pool = 0;
        capacity = 17;
        vo = ko + capacity * 2 * M;
        bytes = vo + capacity * 2 * M;
      }
      if (k == "valid_c16")
        C = 16;
      if (k == "valid_c17")
        C = 17;
      if (k == "valid_split_c1" || k == "valid_split_c17") {
        C = k == "valid_split_c1" ? 1 : 17;
        KH = 2;
        capacity = pool = 1024;
        maps = 16;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k == "valid_c512") {
        C = capacity = pool = 512;
        maps = 8;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k.find("_local_c") != std::string::npos) {
        C = std::stoull(k.substr(k.rfind('c') + 1));
        capacity = pool = C > 64 ? C : 64;
        maps = capacity / 64;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k == "valid_odd_heads")
        QH = 15;
      if (k == "valid_compact_row" || k == "valid_max_row") {
        M = k == "valid_compact_row" ? 512 : 65536;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k == "valid_unlisted_local" || k == "valid_unlisted_global") {
        H = k == "valid_unlisted_local" ? 256 : 512;
        QH = 24;
        KH = 3;
        M = H == 256 ? 1024 : 2048;
        window = H == 256 ? 1024 : 0;
        vo = ko + pool * 2 * M;
        bytes = vo + pool * 2 * M;
      }
      if (k == "short_cache")
        --bytes;
      if (k == "overlap")
        vo -= 4;
      if (k == "same_origins") {
        ko = vo = 0;
        bytes = 1;
      }
      if (k == "reversed")
        std::swap(ko, vo);
      if (k == "misaligned_k")
        ++ko;
      if (k == "misaligned_v")
        ++vo;
      if (k == "overflow") {
        ko = uint64_t(INT64_MAX) - 3;
        vo = ko;
        bytes = INT64_MAX;
      }
      if (k == "bad_H")
        H = 128;
      if (k == "bad_QH")
        QH = 129;
      if (k == "bad_KH")
        KH = 3;
      if (k == "bad_M")
        M = 256;
      if (k == "bad_M_alignment")
        M = 2049;
      if (k == "bad_M_high")
        M = 65792;
      if (k == "bad_C0")
        C = 0;
      if (k == "bad_C513")
        C = 513;
      if (k == "short_pool") {
        capacity = 128;
        maps = 2;
      }
      if (k == "bad_context0")
        capacity = 0;
      if (k == "bad_context_high")
        capacity = 262145;
      if (k == "bad_pool")
        pool = 65;
      if (k == "bad_pool_high")
        pool = 4194368;
      if (k == "bad_map_short")
        maps = 0;
      if (k == "bad_map_long")
        maps = 2;
      std::vector<std::pair<std::string, std::string>> views = {
          {"control", k == "bad_control" ? "4xi32" : "5xi32"},
          {"map", "[%maps]xi32"},
          {"q",
           k == "bad_q_extent" ? "[%C]x[%QH]x511xf32" : "[%C]x[%QH]x[%H]xf32"},
          {"k", k == "bad_k_rank" ? "[%C]x512xf32" : "[%C]x[%KH]x[%H]xf32"},
          {"v",
           k == "bad_v_type" ? "[%C]x[%KH]x[%H]xbf16" : "[%C]x[%KH]x[%H]xf32"},
          {"qg", k == "bad_gamma" ? "511xf32" : "[%H]xf32"},
          {"kg", "[%H]xf32"},
          {"query", "[%C]x[%QH]x[%H]xf32"},
          {"key", "[%C]x[%KH]x[%H]xf32"},
          {"cache", "[%bytes]xi8"},
          {"out", k == "bad_out_extent" ? "[%C]x[%QH]x513xf32"
                                        : "[%C]x[%QH]x[%H]xf32"}};
      if (read_only) {
        // Consumers cannot accept K/V/gamma-key operands or publish cache
        // rows.
        views.erase(std::remove_if(views.begin(), views.end(),
                                   [](const auto &v) {
                                     return v.first == "k" || v.first == "v" ||
                                            v.first == "kg" || v.first == "key";
                                   }),
                    views.end());
        if (k == "bad_k_rank" || k == "bad_v_type")
          continue;
      }
      std::ostringstream source;
      source << declaration << "command.def public @probe() launch(";
      for (size_t i = 0; i < views.size(); ++i) {
        if (i)
          source << ",";
        source << "%" << views[i].first << ":buffer";
      }
      source << ") {\n";
      for (auto [name, value] : std::vector<std::pair<const char *, uint64_t>>{
               {"C", C},
               {"H", H},
               {"QH", QH},
               {"KH", KH},
               {"M", M},
               {"capacity", capacity},
               {"pool", pool},
               {"window", window},
               {"pairs", pairs},
               {"maps", maps},
               {"bytes", bytes},
               {"ko", ko},
               {"vo", vo}})
        source << " %" << name << " = index.constant " << value << " : index\n";
      source
          << " %origin = index.constant 16 : offset\n %step = scalar.constant -0.053966838121414185 : f32\n %eps = scalar.constant 1e-6 : f32\n";
      for (auto &[name, shape] : views)
        source << " %" << name << "v = buffer.view %" << name
               << "[%origin] : buffer -> view<" << shape << ">\n";
      source
          << " template.apply<@" << operation
          << ">(%C,%H,%QH,%KH,%M,%capacity,%pool,%window,%pairs,%maps,%bytes,%ko,%vo,%step,%eps";
      for (auto &[name, shape] : views)
        source << ",%" << name << "v";
      source
          << ") : (index,index,index,index,index,index,index,index,index,index,index,index,index,f32,f32";
      for (auto &[name, shape] : views)
        source << ",view<" << shape << ">";
      source << ")\n command.return\n}\n";
      loomc_module_t *raw = nullptr;
      std::string error;
      bool ok = LinkConfiguredProducts(
          context.get(), ws.get(), source.str(),
          {Runfile(bc ? "lib/programs/decoder/padded_attention.loombc"
                      : "lib/programs/decoder/padded_attention_text.loom"),
           Runfile(
               bc ? "lib/platforms/amdgpu/gfx11/attention_paged16_implementation.loombc"
                  : "lib/platforms/amdgpu/gfx11/attention_paged16_implementation_text.loom"),
           Runfile(
               "lib/platforms/amdgpu/gfx11/attention_h512_implementation.loombc"),
           Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc"),
           Runfile("lib/platforms/amdgpu/gfx11/targets.loombc")},
          {"probe"}, true, &raw, &error);
      Owner<loomc_module_t, loomc_module_release> result(raw,
                                                         loomc_module_release);
      const bool expected = k.rfind("valid", 0) == 0;
      EXPECT_EQ(ok, expected) << error;
      if (ok) {
        loomc_module_serialize_options_t serialization{};
        serialization.format = LOOMC_SOURCE_FORMAT_TEXT;
        loomc_source_t *text = nullptr;
        ASSERT_TRUE(loomc_status_is_ok(loomc_module_serialize_to_source(
            result.get(), &serialization, loomc_allocator_system(), &text)));
        const auto contents = loomc_source_contents(text);
        std::string emitted(reinterpret_cast<const char *>(contents.data),
                            contents.data_length);
        loomc_source_release(text);
        const auto probe = emitted.find("command.def");
        ASSERT_NE(probe, std::string::npos);
        const auto body = emitted.substr(probe);
        const bool split =
            H == 512 && C == 1 && QH == 16 && KH == 2 && capacity >= 1024;
        EXPECT_EQ(
            body.find(
                "kernel.launch @llm.attention.attend_padded_split4_h512[") !=
                std::string::npos,
            split)
            << k;
        EXPECT_EQ(
            body.find(
                "kernel.launch @llm.attention.merge_padded_split4_h512[") !=
                std::string::npos,
            split)
            << k;
        const bool grouped_h256 =
            H == 256 && C > 16 && window != 0 && (QH / KH) % 4 == 0;
        EXPECT_EQ(
            body.find(
                "kernel.launch @llm.attention.attend_padded_h256_scaled_grouped[") !=
                std::string::npos,
            grouped_h256)
            << k;
        EXPECT_EQ(body.find("kernel.launch @llm.attention.attend_padded_h" +
                            std::to_string(H) + "_bulk[") != std::string::npos,
                  C > 16 && !grouped_h256)
            << k;
        EXPECT_EQ(body.find("kernel.launch @llm.attention.attend_padded_h" +
                            std::to_string(H) + "_small[") != std::string::npos,
                  C > 16)
            << k;
        EXPECT_EQ(body.find("kernel.launch @llm.attention.attend_padded_h" +
                            std::to_string(H) + "[") != std::string::npos,
                  C <= 16 && !split)
            << k;
      }
      if (!expected) {
        EXPECT_EQ(raw, nullptr);
        EXPECT_FALSE(error.empty());
      }
    }
  }
}
} // namespace
