// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Public expert composition contract through the ordinary native product
// linker.
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/prepared_linker_fixture.h"
#include "loomc/module.h"
#include "loomc/source.h"
#include "loomc/status.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
std::unique_ptr<hrx::loom_port::PreparedNumericalLinker> linker;

template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;

std::string Message(loomc_status_t status) {
  const auto message = loomc_status_message(status);
  std::string text(message.data ? message.data : "", message.size);
  loomc_status_free(status);
  return text;
}

std::string Runfile(const std::string &relative) {
  const char *directory = std::getenv("TEST_SRCDIR");
  const char *workspace = std::getenv("TEST_WORKSPACE");
  return std::string(directory ? directory : ".") + "/" +
         (workspace ? workspace : "_main") + "/" + relative;
}

struct Case {
  std::string name;
  int capacity = 1;
  int gate_tag = 12;
  int up_tag = 12;
  int down_tag = 12;
  int64_t gate_bytes = 0;
  int64_t up_bytes = 0;
  int64_t down_bytes = 0;
  bool expected = true;
  bool bad_router_shape = false;
  bool bad_gate_rank = false;
  bool matmul = false;
  int width = 512;
  int columns = 2048;
  int experts = 64;
  int assignments_per_token = 8;
  int input_repeat = 1;
  int hidden = 2048;
  int expert_width = 512;
  int topk = 8;
  bool selected = false;
  int assignment_delta = 0;
  bool seeded = false;
  bool residual = false;
  bool small_matmul = false;
  int minimum = 0;
  int expected_grouped = -1;
  bool expected_packed_singleton = false;
};

int64_t WeightBytes(int k, int n, int experts, int tag) {
  int block_values = 0;
  int block_bytes = 0;
  switch (tag) {
  case 10:
    block_values = 256;
    block_bytes = 84;
    break;
  case 18:
    block_values = 256;
    block_bytes = 98;
    break;
  case 16:
  case 17:
    block_values = 256;
    block_bytes = tag == 16 ? 66 : 74;
    break;
  case 12:
    block_values = 256;
    block_bytes = 144;
    break;
  case 13:
    block_values = 256;
    block_bytes = 176;
    break;
  case 14:
    block_values = 256;
    block_bytes = 210;
    break;
  case 8:
    block_values = 32;
    block_bytes = 34;
    break;
  case 2:
    block_values = 32;
    block_bytes = 18;
    break;
  case 6:
    block_values = 32;
    block_bytes = 22;
    break;
  default:
    return 0;
  }
  if (k <= 0 || n <= 0 || experts <= 0 || k % block_values != 0)
    return 0;
  return int64_t(experts) * n * (k / block_values) * block_bytes;
}

Case RoutedCase(std::string name, int capacity, int hidden, int expert_width,
                int experts, int topk, int gate_tag = 12, int up_tag = 12,
                int down_tag = 12) {
  Case result;
  result.name = std::move(name);
  result.capacity = capacity;
  result.hidden = hidden;
  result.expert_width = expert_width;
  result.experts = experts;
  result.topk = topk;
  result.assignments_per_token = topk;
  result.gate_tag = gate_tag;
  result.up_tag = up_tag;
  result.down_tag = down_tag;
  result.gate_bytes = WeightBytes(hidden, expert_width, experts, gate_tag);
  result.up_bytes = WeightBytes(hidden, expert_width, experts, up_tag);
  result.down_bytes = WeightBytes(expert_width, hidden, experts, down_tag);
  return result;
}

Case SingleCase(std::string name, bool gate, bool wide, int tag) {
  const int hidden = wide ? 3072 : 2048;
  const int expert_width = wide ? 1536 : 512;
  const int experts = wide ? 256 : 64;
  Case result =
      RoutedCase(std::move(name), 1, hidden, expert_width, experts, 8);
  result.matmul = true;
  result.width = gate ? hidden : expert_width;
  result.columns = gate ? expert_width : hidden;
  result.input_repeat = gate ? result.topk : 1;
  result.down_tag = tag;
  result.down_bytes = WeightBytes(result.width, result.columns, experts, tag);
  return result;
}

std::vector<Case> BytecodeCases() {
  std::vector<Case> cases;

  // Coverage map from the former geometry x codec x capacity matrix:
  // - base and G1 pair/down/single products -> pair_* and single_* cover every
  //   distinct launch definition and width arm; their other geometries repeat
  //   the same definitions and profiles;
  // - G2a -> pair_* covers its gate/up codecs, single_down_mid_* preserves its
  //   unique F896 block32-versus-block256 boundary, and profile/extent/shape
  //   witnesses cover its negative cases;
  // - G2b/G2c -> selected_seeded_top6 and selected_policy_* cover fanout and
  //   indexed/grouped policy boundaries without repeating every capacity;
  // - seeded/residual wrappers -> selected_seeded_top6 and
  //   direct_routed_residual;
  // - structural, raw-domain, and maximum-value failures -> profile_*,
  //   tag/extent failures, and router/gate shape failures;
  // - raw indexed-matmul/minimum/oversized-packet families -> indexed_*,
  //   assignment/input-repeat, and small_minimum_*;
  // - source-mode groups -> SourceParityCase covers parsing and bytecode
  // parity. Repeated geometry, capacity, and extent combinations within those
  // families exercise the same constraints and are intentionally omitted.

  // Each of the 16 ordered gate/up codec definitions has a distinct small and
  // wide launch branch. Exercise those 32 production branches exactly once.
  for (const auto &[suffix, hidden, expert_width, experts] :
       std::vector<std::tuple<std::string, int, int, int>>{
           {"small", 2048, 512, 64}, {"wide", 3072, 1536, 256}}) {
    for (int gate : {12, 13, 14, 8}) {
      for (int up : {12, 13, 14, 8}) {
        cases.push_back(
            RoutedCase("pair_" + suffix + "_g" + std::to_string(gate) + "_u" +
                           std::to_string(up),
                       1, hidden, expert_width, experts, 8, gate, up));
      }
    }
  }

  cases.push_back(RoutedCase("pair_iq2_xxs_xs", 17, 2048, 512, 32, 8, 16, 17));
  cases.push_back(SingleCase("single_iq2_xxs_down", false, false, 16));
  cases.push_back(SingleCase("single_iq2_xs_down", false, true, 17));

  // The four gate and five down codec definitions each have two width-based
  // launch branches. Keep one independently reported case for every branch.
  for (bool wide : {false, true}) {
    const std::string suffix = wide ? "wide" : "small";
    for (int tag : {12, 13, 14, 8})
      cases.push_back(
          SingleCase("single_gate_" + suffix + "_q" + std::to_string(tag), true,
                     wide, tag));
    for (int tag : {12, 13, 14, 8, 6})
      cases.push_back(
          SingleCase("single_down_" + suffix + "_q" + std::to_string(tag),
                     false, wide, tag));
  }

  // F896 is the one supported down width that distinguishes 32-value Q8/Q5_0
  // encodings from the 256-value K-quants. Retain one named witness per codec.
  for (int tag : {8, 6}) {
    auto input = SingleCase("single_down_mid_q" + std::to_string(tag), false,
                            false, tag);
    input.width = 896;
    input.columns = 2304;
    input.down_bytes =
        WeightBytes(input.width, input.columns, input.experts, tag);
    cases.push_back(input);
  }
  for (int tag : {12, 13, 14}) {
    auto input = SingleCase("single_down_mid_rejects_q" + std::to_string(tag),
                            false, false, tag);
    input.width = 896;
    input.columns = 2304;
    input.expected = false;
    cases.push_back(input);
  }

  // Public wrapper and packet-capacity boundaries.
  for (int capacity : {0, 513}) {
    auto input = RoutedCase("capacity_" + std::to_string(capacity), capacity,
                            2048, 512, 64, 8);
    input.expected = false;
    cases.push_back(input);
  }
  auto residual = RoutedCase("direct_routed_residual", 17, 2048, 512, 64, 8);
  residual.residual = true;
  cases.push_back(residual);
  auto seeded = RoutedCase("selected_seeded_top6", 17, 2048, 512, 256, 6);
  seeded.selected = seeded.seeded = true;
  cases.push_back(seeded);
  cases.push_back(
      RoutedCase("direct_routed_down_q5_0", 17, 2048, 512, 64, 8, 12, 12, 6));

  for (int capacity : {1, 512}) {
    auto wide = RoutedCase("wide_q4_q6_selected_" + std::to_string(capacity),
                           capacity, 3584, 2560, 64, 8, 12, 12, 14);
    wide.selected = true;
    wide.expected_grouped = capacity == 512;
    cases.push_back(wide);
  }

  auto singleton =
      RoutedCase("selected_split_q8_top6", 1, 2560, 1280, 64, 6, 12, 8, 14);
  singleton.selected = true;
  singleton.expected_grouped = 0;
  singleton.expected_packed_singleton = true;
  cases.push_back(singleton);

  auto same_width = RoutedCase("selected_equal_hidden_and_expert_width", 1,
                               2048, 2048, 64, 8, 12, 12, 14);
  same_width.selected = true;
  same_width.expected_grouped = 0;
  cases.push_back(same_width);

  for (int capacity : {128, 256, 512}) {
    for (int down : {6, 8}) {
      auto tail = RoutedCase("selected_x60_c" + std::to_string(capacity) +
                                 "_down" + std::to_string(down),
                             capacity, 2048, 1408, 60, 4, 12, 12, down);
      tail.selected = true;
      tail.expected_grouped = capacity >= 256;
      cases.push_back(tail);
    }
  }

  // One failure for each independent routed/selected profile constraint.
  auto hidden_low = RoutedCase("profile_hidden_low", 1, 1792, 512, 64, 8);
  hidden_low.expected = false;
  cases.push_back(hidden_low);
  auto hidden_unaligned =
      RoutedCase("profile_hidden_unaligned", 1, 2305, 512, 64, 8);
  hidden_unaligned.expected = false;
  cases.push_back(hidden_unaligned);
  auto expert_width_high =
      RoutedCase("profile_expert_width_high", 1, 2048, 2688, 64, 8);
  expert_width_high.expected = false;
  cases.push_back(expert_width_high);
  auto expert_count_high =
      RoutedCase("profile_expert_count_high", 1, 2048, 512, 257, 8);
  expert_count_high.expected = false;
  cases.push_back(expert_count_high);
  cases.push_back(RoutedCase("routed_top4", 17, 2048, 512, 64, 4));
  cases.push_back(RoutedCase("routed_top6", 17, 2048, 512, 128, 6));
  auto routed_top17 = RoutedCase("routed_rejects_top17", 17, 2048, 512, 64, 17);
  routed_top17.expected = false;
  cases.push_back(routed_top17);
  auto selected_top17 =
      RoutedCase("selected_rejects_top17", 1, 2048, 512, 64, 17);
  selected_top17.selected = true;
  selected_top17.expected = false;
  cases.push_back(selected_top17);

  // Tag admission and exact-extent failures are independent contracts; avoid
  // repeating them for every geometry and role combination.
  cases.push_back(RoutedCase("gate_supports_q5_0", 1, 2048, 512, 64, 8, 6));
  cases.push_back(RoutedCase("up_supports_q5_0", 1, 2048, 512, 64, 8, 12, 6));
  auto unknown_gate =
      RoutedCase("gate_rejects_unknown_tag", 1, 2048, 512, 64, 8, 6);
  unknown_gate.gate_tag = 99;
  unknown_gate.expected = false;
  cases.push_back(unknown_gate);
  auto unknown_up =
      RoutedCase("up_rejects_unknown_tag", 1, 2048, 512, 64, 8, 12, 6);
  unknown_up.up_tag = 99;
  unknown_up.expected = false;
  cases.push_back(unknown_up);
  auto unknown_down =
      RoutedCase("down_rejects_unknown_tag", 1, 2048, 512, 64, 8, 12, 12, 99);
  unknown_down.expected = false;
  cases.push_back(unknown_down);
  auto auxiliary_down =
      RoutedCase("down_supports_classic_q4_0", 1, 2048, 512, 64, 8, 12, 12, 2);
  cases.push_back(auxiliary_down);
  for (int tag : {10, 18}) {
    auto lowbit = RoutedCase("selected_lowbit_q" + std::to_string(tag), 17,
                             2048, 512, 64, 8, tag, tag, tag);
    lowbit.selected = true;
    lowbit.expected_grouped = false;
    cases.push_back(lowbit);
    lowbit.name += "_bad_down_extent";
    --lowbit.down_bytes;
    lowbit.expected = false;
    cases.push_back(lowbit);
  }
  auto gate_short = RoutedCase("gate_extent_short", 1, 2048, 512, 64, 8);
  --gate_short.gate_bytes;
  gate_short.expected = false;
  cases.push_back(gate_short);
  auto up_long = RoutedCase("up_extent_long", 1, 2048, 512, 64, 8);
  ++up_long.up_bytes;
  up_long.expected = false;
  cases.push_back(up_long);
  auto down_overflow = RoutedCase("down_extent_overflow", 1, 2048, 512, 64, 8);
  down_overflow.down_bytes = INT64_MAX;
  down_overflow.expected = false;
  cases.push_back(down_overflow);

  auto bad_router = RoutedCase("router_shape_mismatch", 1, 2048, 512, 64, 8);
  bad_router.bad_router_shape = true;
  bad_router.expected = false;
  cases.push_back(bad_router);
  auto bad_gate_rank = RoutedCase("gate_rank_mismatch", 1, 2048, 512, 64, 8);
  bad_gate_rank.bad_gate_rank = true;
  bad_gate_rank.expected = false;
  cases.push_back(bad_gate_rank);

  auto assignment_mismatch =
      SingleCase("assignment_count_mismatch", true, false, 12);
  assignment_mismatch.assignment_delta = 1;
  assignment_mismatch.expected = false;
  cases.push_back(assignment_mismatch);
  auto repeat_mismatch = SingleCase("input_repeat_mismatch", false, false, 12);
  repeat_mismatch.input_repeat = 8;
  repeat_mismatch.expected = false;
  cases.push_back(repeat_mismatch);

  // The indexed matmul entry point is public independently of the routed
  // wrappers, so retain one rejection for each of its profile dimensions.
  auto indexed_k = SingleCase("indexed_k_unaligned", false, false, 12);
  indexed_k.width = 513;
  indexed_k.expected = false;
  cases.push_back(indexed_k);
  auto indexed_n = SingleCase("indexed_n_unaligned", false, false, 12);
  indexed_n.columns = 2049;
  indexed_n.expected = false;
  cases.push_back(indexed_n);
  auto indexed_experts =
      SingleCase("indexed_experts_unaligned", false, false, 12);
  indexed_experts.experts = 97;
  indexed_experts.down_bytes =
      WeightBytes(indexed_experts.width, indexed_experts.columns,
                  indexed_experts.experts, indexed_experts.down_tag);
  cases.push_back(indexed_experts);
  auto indexed_per_token =
      SingleCase("indexed_per_token_too_large", false, false, 12);
  indexed_per_token.assignments_per_token = 17;
  indexed_per_token.expected = false;
  cases.push_back(indexed_per_token);
  auto indexed_capacity = SingleCase("indexed_capacity_513", false, false, 12);
  indexed_capacity.capacity = 513;
  indexed_capacity.topk = indexed_capacity.assignments_per_token = 4;
  indexed_capacity.expected = false;
  cases.push_back(indexed_capacity);

  for (int minimum : {0, 512, 513}) {
    auto input = SingleCase("small_minimum_" + std::to_string(minimum), false,
                            false, 12);
    input.small_matmul = true;
    input.minimum = minimum;
    input.expected = minimum <= 512;
    cases.push_back(input);
  }

  // Public selected-expert policy boundaries: ordinary indexed execution,
  // grouped execution, unsupported X192 grouping, and insufficient density.
  auto selected_c17 = RoutedCase("selected_policy_c17", 17, 2048, 512, 128, 8);
  selected_c17.selected = true;
  selected_c17.expected_grouped = 0;
  cases.push_back(selected_c17);
  auto selected_c512 =
      RoutedCase("selected_policy_c512", 512, 2048, 512, 128, 8);
  selected_c512.selected = true;
  selected_c512.expected_grouped = 1;
  cases.push_back(selected_c512);
  auto indexed_x192 =
      RoutedCase("selected_policy_x192", 256, 2560, 768, 192, 6);
  indexed_x192.selected = true;
  indexed_x192.expected_grouped = 0;
  cases.push_back(indexed_x192);
  auto sparse_density =
      RoutedCase("selected_policy_low_density", 256, 2048, 512, 256, 4);
  sparse_density.selected = true;
  sparse_density.expected_grouped = 0;
  cases.push_back(sparse_density);

  return cases;
}

Case SourceParityCase() {
  auto input = RoutedCase("selected_policy_c256", 256, 2048, 512, 128, 8);
  input.selected = true;
  input.expected_grouped = 1;
  return input;
}

struct MaterializationParam {
  bool bytecode;
  Case input;
};

class RoutedMaterializationTest
    : public ::testing::TestWithParam<MaterializationParam> {};

TEST_P(RoutedMaterializationTest, MaterializesExpectedContract) {
  const bool bytecode = GetParam().bytecode;
  const auto &input = GetParam().input;
  std::string setup_error;
  if (!linker)
    linker = hrx::loom_port::testing::CreatePreparedAmdgpuLinker(&setup_error);
  ASSERT_TRUE(linker) << setup_error;

  const std::string router_shape =
      input.bad_router_shape ? "64x4096xf32"
                             : std::to_string(input.experts) + "x" +
                                   std::to_string(input.hidden) + "xf32";
  const std::string gate_shape =
      input.bad_gate_rank ? "128x884736xi8" : "[%GB]xi8";
  std::ostringstream source;
  const std::string selected =
      input.seeded ? "selected_experts_seeded" : "selected_experts";
  if (input.matmul)
    source
        << "template.decl @llm.experts.indexed_matmul"
        << (input.small_matmul ? "_small" : "")
        << "(%R:index,%K:index,%N:index,%E:index,%A:index,%I:index,%tag:index,%B:index,"
        << (input.small_matmul ? "%minimum:index," : "")
        << "%count:buffer,%ids:buffer,%packed:buffer,%weight:view<[%B]xi8>,%out:buffer)\n";
  else if (input.selected)
    source
        << "template.decl @llm.ffn." << selected
        << "(%C:index,%D:index,%F:index,%X:index,%T:index,%GT:index,%UT:index,%DT:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%ids:buffer,%weights:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%out:buffer"
        << (input.seeded ? ",%seed:buffer" : "") << ")\n";
  else
    source
        << "template.decl @llm.ffn.direct_routed"
        << (input.residual ? "_residual" : "")
        << "(%C:index,%D:index,%F:index,%X:index,%T:index,%GT:index,%UT:index,%DT:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%router:view<[%X]x[%D]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%out:buffer)\n";
  source
      << "command.def public @probe.root() launch(%count:buffer,%x:buffer,%router:buffer,%gate:buffer,%up:buffer,%down:buffer,%out:buffer,%ids:buffer,%weights:buffer"
      << (input.seeded ? ",%seed:buffer" : "") << ") {\n"
      << "  %C = index.constant " << input.capacity << " : index\n"
      << "  %D = index.constant " << input.hidden << " : index\n"
      << "  %F = index.constant " << input.expert_width << " : index\n"
      << "  %X = index.constant " << input.experts << " : index\n"
      << "  %T = index.constant " << input.topk << " : index\n"
      << "  %GT = index.constant " << input.gate_tag << " : index\n"
      << "  %UT = index.constant " << input.up_tag << " : index\n"
      << "  %DT = index.constant " << input.down_tag << " : index\n"
      << "  %GB = index.constant " << input.gate_bytes << " : index\n"
      << "  %UB = index.constant " << input.up_bytes << " : index\n"
      << "  %DB = index.constant " << input.down_bytes << " : index\n"
      << "  %origin = index.constant 0 : offset\n"
      << "  %rv = buffer.view %router[%origin] : buffer -> view<"
      << router_shape << ">\n"
      << "  %gv = buffer.view %gate[%origin] : buffer -> view<" << gate_shape
      << ">\n"
      << "  %uv = buffer.view %up[%origin] : buffer -> view<[%UB]xi8>\n"
      << "  %dv = buffer.view %down[%origin] : buffer -> view<[%DB]xi8>\n";
  if (input.matmul) {
    source
        << "  %R = index.constant "
        << input.topk * input.capacity + input.assignment_delta << " : index\n"
        << "  %K = index.constant " << input.width << " : index\n"
        << "  %N = index.constant " << input.columns << " : index\n"
        << "  %E = index.constant " << input.experts << " : index\n"
        << "  %A = index.constant " << input.assignments_per_token
        << " : index\n"
        << "  %I = index.constant " << input.input_repeat << " : index\n"
        << "  %minimum = index.constant " << input.minimum << " : index\n"
        << "  template.apply<@llm.experts.indexed_matmul"
        << (input.small_matmul ? "_small" : "")
        << ">(%R,%K,%N,%E,%A,%I,%DT,%DB,"
        << (input.small_matmul ? "%minimum," : "")
        << "%count,%router,%x,%dv,%out) : (index,index,index,index,index,index,index,index,"
        << (input.small_matmul ? "index," : "")
        << "buffer,buffer,buffer,view<[%DB]xi8>,buffer)\n";
  } else if (input.selected) {
    source
        << "  template.apply<@llm.ffn." << selected
        << ">(%C,%D,%F,%X,%T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%ids,%weights,%gv,%uv,%dv,%out"
        << (input.seeded ? ",%seed" : "")
        << ") : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,view<"
        << gate_shape << ">,view<[%UB]xi8>,view<[%DB]xi8>,buffer"
        << (input.seeded ? ",buffer" : "") << ")\n";
  } else {
    source
        << "  template.apply<@llm.ffn.direct_routed"
        << (input.residual ? "_residual" : "")
        << ">(%C,%D,%F,%X,%T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%rv,%gv,%uv,%dv,%out) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<"
        << router_shape << ">,view<" << gate_shape
        << ">,view<[%UB]xi8>,view<[%DB]xi8>,buffer)\n";
  }
  source << "  command.return\n}\n";

  std::string error;
  loomc_module_t *raw_module = nullptr;
  const std::vector<std::string> products = {
      Runfile(std::string("lib/programs/ffn/testing/routed/direct_routed") +
              (bytecode ? ".loombc" : "_text.loom")),
      Runfile("lib/platforms/amdgpu/gfx11/targets.loom"),
      Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc")};
  ASSERT_TRUE(linker->Prepare(products, &setup_error)) << setup_error;
  bool internal_error = false;
  const bool succeeded = linker->Link(source.str(), products, {"probe.root"},
                                      &raw_module, &error, &internal_error);
  ASSERT_FALSE(internal_error) << error;
  Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                     loomc_module_release);
  if (!bytecode && succeeded) {
    auto products_bc = products;
    products_bc.front() =
        Runfile("lib/programs/ffn/testing/routed/direct_routed.loombc");
    hrx::loom_port::testing::ExpectPreparedParity(
        *linker, source.str(), products_bc, {"probe.root"}, module.get());
  }
  EXPECT_EQ(succeeded, input.expected) << error;
  if (succeeded && input.expected_grouped >= 0) {
    loomc_source_t *raw_text = nullptr;
    auto status = loomc_module_serialize_text_to_source(
        raw_module, nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> text(raw_text,
                                                     loomc_source_release);
    const auto bytes = loomc_source_contents(raw_text);
    const std::string ir(reinterpret_cast<const char *>(bytes.data),
                         bytes.data_length);
    EXPECT_EQ(ir.find("kernel.launch @llm.experts.group64_counts_large[") !=
                  std::string::npos,
              input.expected_grouped != 0);
    if (input.expected_packed_singleton) {
      EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_swiglu_split_q8["),
                std::string::npos);
      EXPECT_NE(ir.find("kernel.launch @llm.experts.indexed_down_accumulate["),
                std::string::npos);
    }
  }
  if (!input.expected) {
    EXPECT_EQ(raw_module, nullptr);
    EXPECT_FALSE(error.empty());
  }
}

INSTANTIATE_TEST_SUITE_P(
    SourceAndBytecode, RoutedMaterializationTest, ::testing::ValuesIn([] {
      std::vector<MaterializationParam> parameters;
      parameters.push_back({false, SourceParityCase()});
      for (auto &input : BytecodeCases())
        parameters.push_back({true, std::move(input)});
      return parameters;
    }()),
    [](const ::testing::TestParamInfo<MaterializationParam> &info) {
      return std::string(info.param.bytecode ? "Bytecode_" : "Source_") +
             info.param.input.name;
    });
} // namespace
