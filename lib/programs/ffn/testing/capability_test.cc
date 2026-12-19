// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "loomc/module.h"
#include "lib/loom_port/testing/prepared_linker_fixture.h"
#include "loomc/status.h"
#include "lib/loom_port/linking.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
std::unique_ptr<hrx::loom_port::PreparedNumericalLinker> linker;

template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Message(loomc_status_t status) {
  auto v = loomc_status_message(status);
  std::string text(v.data ? v.data : "", v.size);
  loomc_status_free(status);
  return text;
}
std::string Runfile(const std::string &path) {
  const char *dir = std::getenv("TEST_SRCDIR");
  const char *workspace = std::getenv("TEST_WORKSPACE");
  return std::string(dir ? dir : ".") + "/" +
         (workspace ? workspace : "_main") + "/" + path;
}
struct Input {
  std::string name;
  int profile = 1;
  int hidden = 2048;
  int ffn = 4096;
  int rows = 1;
  int phase = 1;
  int gate_tag = 12;
  int down_tag = 13;
  int up_tag = 12;
  bool bad_gate_bytes = false;
  bool bad_up_bytes = false;
  bool bad_down_bytes = false;
  bool expected = true;
  bool matrix_pair = false;
  bool matrix_ffn = false;
  bool unit_f16 = false;
};
// Fixture byte sizes, not a production admission table.
int Bytes(int tag, int input, int output) {
  if (tag == 1)
    return input * output * 2;
  if (tag == 41)
    return input / 128 * output * 18;
  if (tag == 6)
    return input / 32 * output * 22;
  if (tag == 8)
    return input / 32 * output * 34;
  const int block = tag == 12 ? 144 : tag == 13 ? 176 : 210;
  return input / 256 * output * block;
}
std::vector<Input> Inputs() {
  std::vector<Input> result;
  for (int profile : {0, 1}) {
    for (int down_tag :
         (profile == 0 ? std::vector<int>{12, 14} : std::vector<int>{13, 14})) {
      for (int rows : {1, 3}) {
        Input v;
        v.name = "positive_" + std::to_string(profile) + "_" +
                 std::to_string(down_tag) + "_" + std::to_string(rows);
        v.profile = profile;
        v.hidden = profile == 0 ? 3072 : 2048;
        v.ffn = profile == 0 ? 6144 : 4096;
        v.down_tag = down_tag;
        v.rows = rows;
        v.phase = rows == 1 ? 1 : 0;
        result.push_back(v);
      }
    }
  }
  // Native import must also materialize the changed large-capacity default,
  // rather than proving only the canonical short-row/fallback composition.
  for (int rows : {17, 128}) {
    Input v;
    v.name = "paired_matrix_default_" + std::to_string(rows);
    v.matrix_pair = true;
    v.hidden = 1024;
    v.ffn = 3072;
    v.rows = rows;
    v.phase = 0;
    v.down_tag = 14;
    result.push_back(v);
  }
  // Actual shared full-FFN root: paired launch, exact producer admission,
  // down projection and residual publication, SOURCE and BC products.
  for (const auto &[gt, ut] :
       {std::pair{12, 14}, std::pair{14, 12}, std::pair{14, 14},
        std::pair{13, 13}, std::pair{8, 8}}) {
    for (int rows : {1, 16, 17, 64, 128, 129, 256, 512}) {
      if (rows != 16 && rows != 17 && !(gt == 12 && ut == 14))
        continue;
      Input v;
      v.name = "matrix_ffn_g" + std::to_string(gt) + "_u" + std::to_string(ut) +
               "_c" + std::to_string(rows);
      v.matrix_ffn = true;
      v.profile = 0;
      v.hidden = v.ffn = 256;
      v.rows = rows;
      v.gate_tag = gt;
      v.up_tag = ut;
      v.down_tag = 12;
      result.push_back(v);
    }
  }
  // Identical shapes and formats use the default dynamic handoff unless
  // the containing architecture explicitly elects unit scale.
  for (bool enabled : {false, true}) {
    Input v;
    v.name = enabled ? "matrix_ffn_unit_f16" : "matrix_ffn_dynamic_f16";
    v.matrix_ffn = true;
    v.unit_f16 = enabled;
    v.profile = 0;
    v.hidden = 3072;
    v.ffn = 8192;
    v.rows = 512;
    v.gate_tag = v.up_tag = 12;
    v.down_tag = 14;
    result.push_back(v);
    if (enabled) {
      v.name = "matrix_ffn_unit_f16_synthetic_width";
      v.hidden = 3328;
      v.ffn = 7168;
      result.push_back(v);
      v.name = "matrix_ffn_unit_f16_bad_down_extent";
      v.bad_down_bytes = true;
      v.expected = false;
      result.push_back(v);
    }
  }
  for (int hidden : {128, 192, 256, 8192, 8256}) {
    Input v;
    v.name = "matrix_ffn_producer_k" + std::to_string(hidden);
    v.matrix_ffn = true;
    v.profile = 0;
    v.hidden = hidden;
    v.ffn = 256;
    v.rows = 17;
    v.gate_tag = v.up_tag = v.down_tag = 1;
    result.push_back(v);
  }
  for (int rows : {1, 3}) {
    Input v;
    v.name = "same_hidden_changed_ffn_" + std::to_string(rows);
    v.hidden = 1024;
    v.rows = rows;
    v.phase = rows == 1 ? 1 : 0;
    result.push_back(v);
  }
  for (int profile : {0, 1}) {
    for (int down : {12, 14}) {
      for (int rows : {1, 3}) {
        Input v;
        v.name = "tail512_" + std::to_string(profile) + "_" +
                 std::to_string(down) + "_" + std::to_string(rows);
        v.profile = profile;
        v.hidden = profile == 0 ? 1536 : 2560;
        v.ffn = profile == 0 ? 4608 : 9216;
        v.down_tag = down;
        v.rows = rows;
        v.phase = rows == 1 ? 1 : 0;
        result.push_back(v);
      }
    }
  }
  for (int rows : {1, 8, 16, 17}) {
    for (int profile : {0, 1}) {
      for (int operand : {0, 1, 2, 3}) {
        Input v;
        v.name = "q1_mixed_" + std::to_string(rows) + "_" +
                 std::to_string(profile) + "_" + std::to_string(operand);
        v.rows = rows;
        v.phase = rows == 1 ? 1 : 0;
        v.profile = profile;
        v.gate_tag = operand == 0 || operand == 3 ? 41 : 12;
        v.up_tag = operand == 1 || operand == 3 ? 41 : 12;
        v.down_tag = operand == 2 || operand == 3 ? 41 : 14;
        result.push_back(v);
      }
    }
  }
  auto bad = [&](const char *name) -> Input & {
    result.push_back(Input{});
    result.back().name = name;
    result.back().expected = false;
    return result.back();
  };
  for (int profile : {0, 1}) {
    for (int rows : {1, 16, 17}) {
      for (const auto &tags : {std::tuple{12, 14, 14}, std::tuple{12, 13, 14},
                               std::tuple{8, 12, 14}, std::tuple{12, 8, 8},
                               std::tuple{8, 8, 8}, std::tuple{6, 13, 8}}) {
        Input v;
        std::tie(v.gate_tag, v.up_tag, v.down_tag) = tags;
        v.profile = profile;
        v.rows = rows;
        v.phase = rows == 1 ? 1 : 0;
        v.name = "independent_" + std::to_string(profile) + "_" +
                 std::to_string(rows) + "_" + std::to_string(v.gate_tag) + "_" +
                 std::to_string(v.up_tag) + "_" + std::to_string(v.down_tag);
        result.push_back(v);
      }
    }
  }
  // The shared Q6 projection can exceed the independent SwiGLU shape limit.
  // Cover the old projection boundary and the still-bounded SwiGLU admission.
  for (int profile : {0, 1}) {
    for (int rows : {1, 3}) {
      for (const auto &[ffn, expected] :
           {std::tuple{17664, true}, std::tuple{27648, true},
            std::tuple{27904, true}, std::tuple{32768, true},
            std::tuple{33024, false}}) {
        Input v;
        v.name = "q6_input_capability_" + std::to_string(profile) + "_" +
                 std::to_string(rows) + "_" + std::to_string(ffn);
        v.profile = profile;
        v.ffn = ffn;
        v.down_tag = 14;
        v.rows = rows;
        v.phase = rows == 1 ? 1 : 0;
        v.expected = expected;
        result.push_back(v);
      }
    }
  }
  bad("unknown_down_tag").down_tag = 99;
  bad("wrong_gate_bytes").bad_gate_bytes = true;
  bad("wrong_up_bytes").bad_up_bytes = true;
  bad("wrong_down_bytes").bad_down_bytes = true;
  bad("hidden_row_alignment").hidden = 1408;
  bad("ffn_block_alignment").ffn = 640;
  bad("decode_more_than_one_row").rows = 3;
  bad("unknown_profile").profile = 2;
  bad("unknown_up_tag").up_tag = 99;
  return result;
}
std::string CapabilityProduct(const Input &input, bool bytecode) {
  return Runfile(
      (input.matrix_pair
           ? std::string("lib/programs/projection/testing/matrix/dense_paired")
           : std::string("lib/programs/ffn/testing/capability_") +
                 (input.profile == 0 ? "compatible" : "canonical")) +
      "_provider_" + (bytecode ? "bc.loombc" : "text.loom"));
}

using Case = std::tuple<Input, bool>;

std::vector<Case> Cases() {
  const auto inputs = Inputs();
  std::map<std::string, const Input *> source_witnesses;
  std::vector<Case> cases;
  for (const auto &input : inputs) {
    cases.emplace_back(input, true);
    auto [witness, inserted] =
        source_witnesses.try_emplace(CapabilityProduct(input, false), &input);
    if (!inserted && !witness->second->expected && input.expected)
      witness->second = &input;
  }
  for (const auto &[product, input] : source_witnesses)
    cases.emplace_back(*input, false);
  return cases;
}

class FfnCapabilityTest : public ::testing::TestWithParam<Case> {};
TEST_P(FfnCapabilityTest, ActualFactsReachNativeOperationCapabilities) {
  const Input &v = std::get<0>(GetParam());
  SCOPED_TRACE(v.name);
  const bool bytecode = std::get<1>(GetParam());
  const bool compatible_provider = v.profile == 0;
  const char *family = "loom_port";
  std::string setup_error;
  if (!linker)
    linker = hrx::loom_port::testing::CreatePreparedAmdgpuLinker(&setup_error);
  ASSERT_TRUE(linker) << setup_error;
  loomc_status_t status;
  std::ifstream interface(Runfile("lib/programs/ffn/interface.loom"));
  ASSERT_TRUE(interface);
  std::ostringstream source;
  source << interface.rdbuf();
  std::ifstream capacities(Runfile(
      "lib/programs/projection/testing/generated_ffn_capability_config.loom"));
  ASSERT_TRUE(capacities);
  source << capacities.rdbuf();
  if (v.matrix_pair)
    source
        << "template.decl @llm.projection.gated_matrix(%C: index, %K: index, %N: index, %gt: index, %ut: index, %gb: index, %ub: index, %count: buffer, %input: buffer, %gate: view<[%gb]xi8>, %up: view<[%ub]xi8>, %output: buffer)\n";

  if (v.matrix_ffn)
    source
        << "template.decl @llm.ffn.matrix_swiglu(%C:index,%K:index,%N:index,%epsilon:f32,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%residual:buffer,%count:buffer,%gamma:view<[%K]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>)\n";
  if (v.unit_f16)
    source
        << "template.decl @llm.ffn.matrix_swiglu_unit_f16_policy(%rows:index) -> (i1)\n"
        << "template.def<@llm.ffn.matrix_swiglu_unit_f16_policy> priority(20) @capability.unit_f16(%rows:index) -> (i1) where [eq(%rows,512)] {\n"
        << "  %enabled = scalar.constant true : i1\n"
        << "  template.return %enabled : i1\n}\n";
  source << "config.def @" << family << ".model.hidden_size = " << v.hidden
         << " : index\n"
         << "config.def @" << family << ".model.rms_epsilon = 0.000001 : f32\n";
  if (!compatible_provider)
    source << "config.def @qwen.model.hidden_divisor = " << v.hidden
           << ".0 : f32\n";
  source
      << "command.def public @capability.root() launch(%residual: buffer, %count: buffer, %gamma_bytes: buffer, %gate_bytes: buffer, %up_bytes: buffer, %down_bytes: buffer) {\n";
  const int gate_bytes =
      v.bad_gate_bytes ? 1 : Bytes(v.gate_tag, v.hidden, v.ffn);
  const int up_bytes = v.bad_up_bytes ? 1 : Bytes(v.up_tag, v.hidden, v.ffn);
  const int down_bytes =
      v.bad_down_bytes ? 1 : Bytes(v.down_tag, v.ffn, v.hidden);
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, int>>{{"hidden", v.hidden},
                                                 {"ffn", v.ffn},
                                                 {"rows", v.rows},
                                                 {"phase", v.phase},
                                                 {"profile", v.profile},
                                                 {"gate_tag", v.gate_tag},
                                                 {"up_tag", v.up_tag},
                                                 {"down_tag", v.down_tag},
                                                 {"gate_size", gate_bytes},
                                                 {"up_size", up_bytes},
                                                 {"down_size", down_bytes}})
    source << "  %" << key << " = index.constant " << value << " : index\n";
  source
      << "  %epsilon = scalar.constant 0.000001 : f32\n"
      << "  %origin = index.constant 0 : offset\n"
      << "  %gamma = buffer.view %gamma_bytes[%origin] : buffer -> view<[%hidden]xf32>\n"
      << "  %gate = buffer.view %gate_bytes[%origin] : buffer -> view<[%gate_size]xi8>\n"
      << "  %up = buffer.view %up_bytes[%origin] : buffer -> view<[%up_size]xi8>\n"
      << "  %down = buffer.view %down_bytes[%origin] : buffer -> view<[%down_size]xi8>\n";
  if (v.matrix_pair) {
    source
        << "  %out_bytes = index.constant "
        << ((v.rows + 63) / 64 * 64 * v.ffn * 4) << " : offset\n"
        << "  %output = buffer.alloca<global> align(256) %out_bytes : buffer\n"
        << "  template.apply<@llm.projection.gated_matrix>(%rows, %hidden, %ffn, %gate_tag, %up_tag, %gate_size, %up_size, %count, %residual, %gate, %up, %output) : (index, index, index, index, index, index, index, buffer, buffer, view<[%gate_size]xi8>, view<[%up_size]xi8>, buffer)\n";
  } else if (v.matrix_ffn) {
    source
        << "  template.apply<@llm.ffn.matrix_swiglu>(%rows,%hidden,%ffn,%epsilon,%gate_tag,%up_tag,%down_tag,%gate_size,%up_size,%down_size,%residual,%count,%gamma,%gate,%up,%down) : (index,index,index,f32,index,index,index,index,index,index,buffer,buffer,view<[%hidden]xf32>,view<[%gate_size]xi8>,view<[%up_size]xi8>,view<[%down_size]xi8>)\n";
  } else {
    source
        << "  template.apply<@loom_port.ffn>(%hidden, %ffn, %rows, %phase, %profile, %epsilon, %gate_tag, %up_tag, %down_tag, %gate_size, %up_size, %down_size, %residual, %count, %gamma, %gate, %up, %down) : (index, index, index, index, index, f32, index, index, index, index, index, index, buffer, buffer, view<[%hidden]xf32>, view<[%gate_size]xi8>, view<[%up_size]xi8>, view<[%down_size]xi8>)\n";
  }
  source << "  command.return\n}\n";
  const auto wmma = Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc");
  const std::vector<std::string> products{CapabilityProduct(v, bytecode), wmma};
  std::string error;
  loomc_module_t *raw_module = nullptr;
  ASSERT_TRUE(linker->Prepare(products, &setup_error)) << setup_error;
  bool internal_error = false;
  const bool ok = linker->Link(source.str(), products, {"capability.root"},
                               &raw_module, &error, &internal_error);
  ASSERT_FALSE(internal_error) << error;
  Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                     loomc_module_release);
  if (!bytecode && ok)
    hrx::loom_port::testing::ExpectPreparedParity(
        *linker, source.str(), {CapabilityProduct(v, true), wmma},
        {"capability.root"}, module.get());
  EXPECT_EQ(ok, v.expected) << error;
  if (ok && v.matrix_ffn) {
    loomc_source_t *raw = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const auto count = [&](const std::string &needle) {
      size_t n = 0;
      for (size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos;
           pos += needle.size())
        ++n;
      return n;
    };
    const bool paired = v.rows > 16;
    const bool norm_packet =
        paired && v.hidden >= 256 && v.hidden <= 8192 && v.hidden % 256 == 0;
    EXPECT_EQ(count("kernel.launch @llm.platform.paired_projection["),
              paired && !v.unit_f16 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.platform.paired_projection.unit_f16["),
              v.unit_f16 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.projection.rmsnorm_scaled_f16["),
              norm_packet ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.decoder.rmsnorm_active["),
              norm_packet ? 0u : 1u)
        << text;
    // Bulk Q4 and Q6 fuse residual publication. Unaligned rows use a
    // logical-extent store.
    const bool singleton_fused = v.down_tag == 12 && v.rows == 1;
    const bool scaled_fused = (v.down_tag == 12 || v.down_tag == 14) && paired;
    const bool aligned_fused = scaled_fused && v.rows % 64 == 0;
    const bool residual_fused = singleton_fused || scaled_fused;
    EXPECT_EQ(count("kernel.launch @llm.decoder.residual["),
              residual_fused ? 0u : 1u)
        << text;
    const bool split_q8 = singleton_fused && v.ffn >= 256 && v.ffn <= 32768 &&
                          v.ffn % 256 == 0 && v.hidden >= 1 &&
                          v.hidden <= 262144;
    EXPECT_EQ(count("kernel.launch "
                    "@llm.platform.projection.pack_split_q8_singleton["),
              split_q8 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.platform.projection.split_q8_gemv_"),
              split_q8 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.projection.q4k_add_residual["),
              singleton_fused && !split_q8 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.platform.q4k_scaled_f16_add_residual["),
              aligned_fused && v.down_tag == 12 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.platform.q6k_scaled_f16_add_residual["),
              aligned_fused && v.down_tag == 14 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch "
                    "@llm.platform.q4k_scaled_f16_add_logical_residual["),
              scaled_fused && !aligned_fused && v.down_tag == 12 ? 1u : 0u)
        << text;
    if (paired) {
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_scaled_f16["),
                v.unit_f16    ? 0u
                : norm_packet ? 1u
                              : 2u)
          << text;
      EXPECT_EQ(count("kernel.launch @llm.platform.regular_projection.codec"),
                residual_fused ? 0u : 1u)
          << text;
      EXPECT_EQ(count("kernel.launch @llm.projection.active_swiglu["), 0u)
          << text;
    }
  }
  if (!v.expected) {
    EXPECT_EQ(raw_module, nullptr);
    EXPECT_NE(error.find("all_rejected"), std::string::npos) << error;
    EXPECT_EQ(error.find("unresolved exact declaration"), std::string::npos)
        << error;
  }
}
INSTANTIATE_TEST_SUITE_P(ActualConsumers, FfnCapabilityTest,
                         ::testing::ValuesIn(Cases()));
} // namespace
