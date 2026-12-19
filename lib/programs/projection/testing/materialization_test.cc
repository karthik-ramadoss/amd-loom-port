// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
// Actual operation admission through normal configured product construction.
// Numerical execution is covered by the accompanying GPU fixtures.
#include "loomc/module.h"
#include "lib/loom_port/testing/prepared_linker_fixture.h"
#include "loomc/pass.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "loomc/status.h"
#include "gtest/gtest.h"
#include "lib/loom_port/linking.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>
#include <map>
#include <memory>
#include <string>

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
std::string Diagnostics(loomc_result_t *result) {
  std::string text;
  for (size_t i = 0; result && i < loomc_result_diagnostic_count(result); ++i) {
    const auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->code.data, d->code.size)
        .append(": ")
        .append(d->message.data, d->message.size)
        .append("\n");
  }
  return text;
}

std::string Runfile(const std::string &relative) {
  const char *directory = std::getenv("TEST_SRCDIR");
  const char *workspace = std::getenv("TEST_WORKSPACE");
  return std::string(directory ? directory : ".") + "/" +
         (workspace ? workspace : "_main") + "/" + relative;
}
std::vector<std::string> FixtureFormats() {
  std::ifstream stream(
      Runfile("lib/programs/projection/testing/fixture_formats.txt"));
  EXPECT_TRUE(stream);
  std::vector<std::string> formats;
  for (std::string format; stream >> format;)
    formats.push_back(std::move(format));
  EXPECT_FALSE(formats.empty());
  return formats;
}
struct Input {
  std::string name;
  int policy = 1;
  int tag = 12;
  int width = 768;
  int rows = 1;
  int capacity = 4;
  int bytes = 21168;
  int group_capacity = 524288;
  int output_limit = 262144;
  bool expected = true;
  int columns = 49;
  bool prepacked_rows = false;
  bool paired = false;
  int up_tag = 12;
  int up_bytes = 14155776;
  int fixed_count = 1;
  bool matrix_route = false;
  bool prepared_dispatch = false;
  int row_origin = 0;
  int count_origin = 0;
  bool residual_route = false;
  bool bulk_prepared = false;
  int dense_arithmetic = -1;
  bool legacy_half = false;
  bool gated_dense_route = false;
  bool gated_matrix_route = false;
  bool regular_pair = false;
  bool enable_m256 = false;
  bool distinct_gate_up = false;
};
std::vector<Input> Inputs() {
  const auto codecs = std::vector<std::tuple<int, int, int>>{
      {0, 1, 4},      {1, 1, 2},      {2, 32, 18},    {3, 32, 20},
      {6, 32, 22},    {7, 32, 24},    {8, 32, 34},    {11, 256, 110},
      {12, 256, 144}, {13, 256, 176}, {14, 256, 210}, {20, 32, 18},
      {16, 256, 66},  {17, 256, 74},  {21, 256, 110}, {22, 256, 82},
      {23, 256, 136}, {30, 1, 2},     {41, 128, 18}};
  std::vector<Input> cases = {
      {"canonical_q4"},
      {"canonical_q5_1_k640", 1, 7, 640, 1, 4, 23520},
      {"canonical_q5_1_full_root", 1, 7, 640, 1, 4, 125829120, 524288, 262144,
       true, 262144},
      {"canonical_iq2_xxs_tail", 1, 16, 512, 1, 4, 1716, 524288, 262144, true,
       13},
      {"canonical_iq2_xs_tail", 1, 17, 512, 1, 4, 1924, 524288, 262144, true,
       13},
      {"iq2_xs_wrong_extent", 1, 17, 512, 1, 4, 1716, 524288, 262144, false,
       13},
      {"iq2_xxs_bad_block", 1, 16, 128, 1, 4, 858, 524288, 262144, false, 13},
      {"canonical_iq2_s_down", 1, 22, 2048, 1, 4, 419840, 524288, 262144, true,
       640},
      {"q5_1_short", 1, 7, 640, 1, 4, 23519, 524288, 262144, false},
      {"q5_1_long", 1, 7, 640, 1, 4, 23521, 524288, 262144, false},
      {"iq2_s_short", 1, 22, 2048, 1, 4, 419839, 524288, 262144, false, 640},
      {"iq2_s_long", 1, 22, 2048, 1, 4, 419841, 524288, 262144, false, 640},
      {"iq2_s_bad_block", 1, 22, 128, 1, 4, 2009, 524288, 262144, false},
      {"q5_1_bad_canonical_packet", 1, 7, 32, 1, 4, 1176, 524288, 262144,
       false},
      {"q5_1_compatible_rejected", 0, 7, 640, 1, 4, 23520, 524288, 262144,
       false},
      {"iq2_s_compatible_rejected", 0, 22, 2048, 1, 4, 419840, 524288, 262144,
       false, 640},
      {"canonical_q5", 1, 13, 768, 1, 4, 25872},
      {"canonical_q6", 1, 14, 768, 1, 4, 30870},
      {"canonical_q8", 1, 8, 768, 1, 4, 39984},
      {"canonical_q6_full_vocabulary", 1, 14, 256, 1, 1, 55063680, 524288,
       262208, true, 262208},
      {"canonical_q8_full_vocabulary", 1, 8, 256, 1, 1, 71320576, 524288,
       262208, true, 262208},
      {"compatible_q6_full_vocabulary_rejected", 0, 14, 256, 1, 1, 55063680,
       524288, 262208, false, 262208},
      {"canonical_q6_past_vocabulary_rejected", 1, 14, 256, 1, 1, 55063890,
       524288, 262208, false, 262209},
      {"canonical_q4_0", 1, 2, 128, 1, 4, 3528},
      {"canonical_q4_1", 1, 3, 128, 1, 4, 3920},
      {"canonical_iq4_xs", 1, 23, 256, 1, 4, 6664},
      {"canonical_iq4_nl_minimum", 1, 20, 128, 1, 4, 3528},
      {"canonical_iq3_s", 1, 21, 256, 1, 4, 5390},
      {"canonical_q3k", 1, 11, 256, 1, 4, 5390},
      {"canonical_q2_k", 1, 10, 256, 1, 4, 4116},
      {"canonical_iq3_xxs", 1, 18, 256, 1, 4, 4802},
      {"bad_q2_k_wire_extent", 1, 10, 256, 1, 4, 4115, 524288, 262144, false},
      {"bad_iq3_xxs_block_alignment", 1, 18, 128, 1, 4, 2401, 524288, 262144,
       false},
      {"canonical_q1_rows2_boundary_retained", 1, 41, 2048, 1, 4, 294912,
       524288, 262144, true, 1024},
      {"canonical_q1_rows2_boundary_enabled", 1, 41, 2048, 1, 4, 295200, 524288,
       262144, true, 1025},
      {"canonical_q1_rows2_wave_tile_square", 1, 41, 2048, 1, 4, 589824, 524288,
       262144, true, 2048},
      {"canonical_q1_rows2_wave_tile_head", 1, 41, 2048, 1, 4, 43680672, 524288,
       262144, true, 151669},
      {"canonical_q1_rows2_wide_aligned", 1, 41, 2048, 1, 4, 1769472, 524288,
       262144, true, 6144},
      {"canonical_q1_rows2_wave_tile_non_square", 1, 41, 2560, 1, 4, 552960,
       524288, 262144, true, 1536},
      {"canonical_q1_rows2_k_tail", 1, 41, 2304, 1, 4, 497664, 524288, 262144,
       true, 1536},
      {"canonical_q1_rows2_t2_retained", 1, 41, 2048, 2, 2, 1769472, 524288,
       262144, true, 6144},
      {"bad_iq4_nl_wire_extent", 1, 20, 128, 1, 4, 3527, 524288, 262144, false},
      {"bad_iq3_s_wire_extent", 1, 21, 256, 1, 4, 5389, 524288, 262144, false},
      {"bad_q3k_wire_extent", 1, 11, 256, 1, 4, 5391, 524288, 262144, false},
      {"bad_iq4_nl_packet_alignment", 1, 20, 64, 1, 4, 1764, 524288, 262144,
       false},
      {"bad_iq3_s_block_alignment", 1, 21, 128, 1, 4, 2695, 524288, 262144,
       false},
      {"bad_q3k_block_alignment", 1, 11, 128, 1, 4, 2695, 524288, 262144,
       false},
      {"unsupported_compatible_iq4_nl", 0, 20, 128, 1, 4, 3528, 524288, 262144,
       false},
      {"unsupported_compatible_iq3_s", 0, 21, 256, 1, 4, 5390, 524288, 262144,
       false},
      {"unsupported_compatible_q3k", 0, 11, 256, 1, 4, 5390, 524288, 262144,
       false},
      {"bad_q4_0_weight_bytes", 1, 2, 128, 1, 4, 3527, 524288, 262144, false},
      {"bad_q4_1_weight_bytes", 1, 3, 128, 1, 4, 3921, 524288, 262144, false},
      {"bad_iq4_xs_weight_bytes", 1, 23, 256, 1, 4, 6663, 524288, 262144,
       false},
      {"bad_iq4_xs_alignment", 1, 23, 128, 1, 4, 3332, 524288, 262144, false},
      {"unsupported_compatible_q4_0", 0, 2, 128, 1, 4, 3528, 524288, 262144,
       false},
      {"unsupported_compatible_q4_1", 0, 3, 128, 1, 4, 3920, 524288, 262144,
       false},
      {"unsupported_compatible_iq4_xs", 0, 23, 256, 1, 4, 6664, 524288, 262144,
       false},
      {"compatible_q4", 0},
      {"compatible_q6", 0, 14, 768, 1, 4, 30870},
      {"canonical_q5_0_minimum", 1, 6, 128, 1, 4, 4312},
      {"canonical_q5_0_gemma_kv", 1, 6, 1152, 1, 4, 202752, 524288, 262144,
       true, 256},
      {"canonical_q5_0_gemma_query", 1, 6, 1152, 1, 4, 811008, 524288, 262144,
       true, 1024},
      {"canonical_q5_0_gemma_ffn", 1, 6, 1152, 3, 4, 5474304, 524288, 262144,
       true, 6912},
      {"unsupported_compatible_q5_0", 0, 6, 1152, 1, 4, 202752, 524288, 262144,
       false, 256},
      {"bad_q5_0_weight_bytes", 1, 6, 1152, 1, 4, 202751, 524288, 262144, false,
       256},
      {"canonical_q5_0_tail_k1120", 1, 6, 1120, 1, 4, 37730},
      {"bad_q5_0_block_alignment", 1, 6, 1119, 1, 4, 37730, 524288, 262144,
       false},
      {"bad_q5_0_width", 1, 6, 32896, 1, 4, 1108184, 524288, 262144, false},
      {"bad_q5_0_capacity", 1, 6, 1152, 4, 1, 202752, 524288, 262144, false,
       256},
      {"bad_q5_0_packed_capacity", 1, 6, 1152, 1, 4, 202752, 1, 262144, false,
       256},
      {"bad_q5_0_output_capacity", 1, 6, 1152, 1, 4, 202752, 524288, 255, false,
       256},
      {"bad_policy", 2, 12, 768, 1, 4, 21168, 524288, 262144, false},
      {"bad_tag", 1, 99, 768, 1, 4, 21168, 524288, 262144, false},
      {"unsupported_compatible_q5", 0, 13, 768, 1, 4, 25872, 524288, 262144,
       false},
      {"unsupported_compatible_q8", 0, 8, 768, 1, 4, 39984, 524288, 262144,
       false},
      {"bad_q6_width", 1, 14, 37120, 1, 4, 1492050, 524288, 262144, false},
      {"bad_q8_alignment", 1, 8, 64, 1, 4, 3332, 524288, 262144, false},
      {"bad_weight_bytes", 1, 12, 768, 1, 4, 1, 524288, 262144, false},
      {"bad_capacity", 1, 12, 768, 4, 1, 21168, 524288, 262144, false},
      {"bad_packed_capacity", 1, 12, 768, 1, 4, 21168, 1, 262144, false},
      {"bad_output_capacity", 1, 12, 768, 1, 4, 21168, 524288, 48, false},
      {"packed_f32_ornith_rejected", 1, 0, 4096, 17, 512, 524288, 524288,
       262144, false, 32},
  };
  for (int tag : {6, 8}) {
    for (int rows : {1, 17}) {
      Input tail;
      tail.name = "canonical_tail_q" + std::to_string(tag) + "_t" +
                  std::to_string(rows);
      tail.tag = tag;
      tail.width = 2880;
      tail.rows = tail.capacity = rows;
      tail.columns = 3;
      tail.bytes = 90 * (tag == 6 ? 22 : 34) * tail.columns;
      tail.group_capacity = rows * 23;
      cases.push_back(tail);
      if (rows == 1) {
        auto partial = tail;
        partial.name += "_partial_capacity";
        partial.capacity = 17;
        partial.group_capacity = 17 * 23;
        cases.push_back(partial);
      }
      auto bad_capacity = tail;
      bad_capacity.name += "_short_pack";
      --bad_capacity.group_capacity;
      bad_capacity.expected = false;
      cases.push_back(bad_capacity);
      auto bad_weight = tail;
      bad_weight.name += "_short_weight";
      --bad_weight.bytes;
      bad_weight.expected = false;
      cases.push_back(bad_weight);
      auto bad_block = tail;
      bad_block.name += "_bad_block";
      ++bad_block.width;
      bad_block.expected = false;
      cases.push_back(bad_block);
      tail.matrix_route = true;
      tail.name += "_matrix";
      cases.push_back(tail);
      tail.matrix_route = false;
      tail.prepared_dispatch = true;
      tail.name += "_prepared";
      cases.push_back(tail);
    }
  }
  for (int tag : {12, 14}) {
    Input bad;
    bad.name = "k256_codec_rejects_k2880";
    bad.tag = tag;
    bad.width = 2880;
    bad.expected = false;
    cases.push_back(bad);
  }
  for (int policy : {0, 1}) {
    for (int width : {17408, 17664, 21504, 22016, 27648, 36864}) {
      Input input;
      input.name = "wide_q6_packed_provider";
      input.policy = policy;
      input.tag = 14;
      input.width = width;
      input.rows = input.capacity = 1;
      input.columns = 9;
      input.bytes = width / 256 * 210 * input.columns;
      cases.push_back(input);
      if (width == 36864) {
        input.name = "wide_q6_short_weight_range";
        --input.bytes;
        input.expected = false;
        cases.push_back(input);
      }
    }
  }
  for (int tag : {12, 14}) {
    for (int rows : {1, 8, 32}) {
      Input input;
      input.name = "wide_k_quant_canonical_rows";
      input.fixed_count = -1;
      input.policy = 1;
      input.tag = tag;
      input.width = 36864;
      input.rows = input.capacity = rows;
      input.columns = 64;
      input.bytes = input.width / 256 * (tag == 12 ? 144 : 210) * input.columns;
      input.prepared_dispatch = true;
      cases.push_back(input);
    }
  }
  for (int tag : {20, 21, 11}) {
    for (int rows : {1, 17}) {
      Input input;
      input.name = "new_format_matrix_prefix";
      input.tag = tag;
      input.width = tag == 20 ? 128 : 256;
      input.rows = input.capacity = rows;
      input.columns = 7;
      input.bytes = tag == 20 ? 504 : 770;
      input.matrix_route = true;
      cases.push_back(input);
    }
  }
  for (int rows : {1, 17}) {
    Input input;
    input.name = "bf16_matrix_canonical";
    input.tag = 30;
    input.width = 128;
    input.rows = input.capacity = rows;
    input.columns = 7;
    input.bytes = 1792;
    input.matrix_route = true;
    cases.push_back(input);
  }
  for (int rows : {1, 17}) {
    for (bool valid : {true, false}) {
      Input input;
      input.name = std::string("f32_matrix_") + std::to_string(rows) +
                   (valid ? "_valid" : "_bad_bytes");
      input.tag = 0;
      input.width = 1536;
      input.rows = input.capacity = rows;
      input.columns = 256;
      input.bytes = 4 * 1536 * 256 - (valid ? 0 : 4);
      input.matrix_route = true;
      input.expected = valid;
      cases.push_back(input);
    }
  }
  auto routed = [&](const char *name, int tag, int width, int columns, int rows,
                    int capacity, int bytes, bool expected) {
    Input input;
    input.name = name;
    input.tag = tag;
    input.width = width;
    input.columns = columns;
    input.rows = rows;
    input.capacity = capacity;
    input.bytes = bytes;
    input.expected = expected;
    input.prepacked_rows = true;
    cases.push_back(input);
  };
  routed("routed_f32_ornith", 0, 4096, 32, 17, 512, 524288, true);
  routed("routed_f32_nonsquare", 0, 7, 5, 3, 5, 140, true);
  routed("routed_q5_preserved", 13, 4096, 32, 17, 512, 90112, true);
  routed("routed_q8_preserved", 8, 4096, 32, 17, 512, 139264, true);
  routed("routed_f32_short_weights", 0, 4096, 32, 17, 512, 524284, false);
  routed("routed_f32_long_weights", 0, 4096, 32, 17, 512, 524292, false);
  routed("routed_bf16", 30, 4096, 32, 17, 512, 262144, true);
  routed("routed_bf16_odd", 30, 7, 5, 3, 5, 70, true);
  routed("routed_bf16_short", 30, 1024, 16, 8, 17, 32766, false);
  routed("routed_bf16_long", 30, 1024, 16, 8, 17, 32770, false);
  routed("routed_bf16_gemma_head", 30, 3840, 262208, 1, 1, 2013757440, true);
  routed("routed_bf16_output_limit", 30, 128, 262208, 1, 1, 67125248, true);
  routed("routed_bf16_past_output_limit", 30, 128, 262209, 1, 1, 67125504,
         false);
  routed("routed_f16", 1, 4096, 32, 17, 512, 262144, true);
  routed("routed_f16_state", 1, 1024, 16, 8, 17, 32768, true);
  routed("routed_f16_short_weights", 1, 1024, 16, 8, 17, 32766, false);
  routed("routed_f16_long_weights", 1, 1024, 16, 8, 17, 32770, false);
  routed("routed_f16_small_capacity", 1, 1024, 16, 17, 8, 32768, false);
  routed("routed_f16_large_output", 1, 1024, 32769, 8, 17, 67110912, true);
  routed("routed_f16_actual_head", 1, 3072, 128256, 1, 1, 788004864, true);
  routed("routed_f16_shared_output_limit", 1, 128, 262208, 1, 1, 67125248,
         true);
  routed("routed_f16_past_shared_output_limit", 1, 128, 262209, 1, 1, 67125504,
         false);
  for (const auto &[name, policy, tag, valid] :
       std::vector<std::tuple<const char *, int, int, bool>>{
           {"prepared_bf16_raw", 2, 30, true},
           {"prepared_bf16_adapter", 1, 30, true},
           {"prepared_bf16_compatible_rejected", 0, 30, false},
           {"prepared_bf16_unknown_policy", 3, 30, false},
           {"prepared_raw", 2, 1, true},
           {"prepared_f32_raw", 2, 0, true},
           {"prepared_raw_adapter", 1, 1, true},
           {"prepared_raw_compatible_rejected", 0, 1, false},
           {"prepared_raw_unknown_policy", 3, 1, false},
           {"prepared_quantized_raw_policy", 2, 8, false},
           {"prepared_quantized_canonical", 1, 8, true},
           {"prepared_quantized_compatible", 0, 12, true},
           {"prepared_quantized_bad_compatible", 0, 8, false},
           {"prepared_f32_bad_compatible", 0, 0, false},
           {"prepared_unknown_tag", 2, 99, false}}) {
    Input input;
    input.name = name;
    input.policy = policy;
    input.tag = tag;
    input.width = tag == 12 ? 256 : 128;
    input.columns = 7;
    input.rows = input.capacity = 1;
    input.bytes = tag == 0 ? 3584 : tag == 8 ? 952 : tag == 12 ? 1008 : 1792;
    input.expected = valid;
    input.prepared_dispatch = true;
    cases.push_back(input);
  }
  routed("routed_bad_tag", 99, 4096, 32, 17, 512, 524288, false);
  routed("routed_f32_zero_rows", 0, 4096, 32, 0, 512, 524288, false);
  routed("routed_f32_large_capacity", 0, 4096, 32, 17, 513, 524288, false);
  routed("routed_f32_small_capacity", 0, 4096, 32, 17, 16, 524288, false);
  routed("routed_f32_zero_width", 0, 0, 32, 17, 512, 4, false);
  routed("routed_f32_large_width", 0, 32769, 32, 17, 512, 4194432, false);
  routed("routed_f32_large_output", 0, 4096, 32769, 17, 512, 536887296, false);
  for (int variant = 0; variant < 5; ++variant) {
    Input paired;
    static const char *names[] = {"compatible_pair", "pair_up_format",
                                  "pair_up_extent", "pair_other_rows",
                                  "pair_fixed_count"};
    paired.name = names[variant];
    paired.policy = 0;
    paired.width = 3072;
    paired.columns = 8192;
    paired.rows = paired.capacity = 128;
    paired.bytes = 14155776;
    paired.paired = true;
    paired.fixed_count = -1;
    paired.expected = variant == 0;
    if (variant == 1) {
      paired.up_tag = 14;
      paired.up_bytes = 20643840;
    }
    if (variant == 2)
      --paired.up_bytes;
    if (variant == 3)
      paired.rows = 1;
    if (variant == 4)
      paired.fixed_count = 1;
    cases.push_back(paired);
  }
  // Cover the public endpoints and both sides of the four-row cohort cutoff.
  for (int rows : {1, 3, 4, 512}) {
    Input v;
    v.name = "q1_capacity_" + std::to_string(rows);
    v.tag = 41;
    v.width = 128;
    v.rows = rows;
    v.capacity = rows;
    v.bytes = 882;
    cases.push_back(v);
    v.name += "_prepared";
    v.prepared_dispatch = true;
    cases.push_back(v);
    v.prepared_dispatch = false;
    v.matrix_route = true;
    v.name += "_matrix";
    cases.push_back(v);
  }
  for (auto mutation : {0, 1, 2, 3, 4, 5}) {
    Input v;
    v.name = "q1_rejection_" + std::to_string(mutation);
    v.tag = 41;
    v.width = 128;
    v.bytes = 882;
    v.expected = false;
    if (mutation == 0)
      --v.bytes;
    if (mutation == 1)
      ++v.bytes;
    if (mutation == 2)
      v.policy = 0;
    if (mutation == 3)
      v.policy = 2;
    if (mutation == 4)
      v.width = 64;
    if (mutation == 5)
      v.tag = 40;
    cases.push_back(v);
  }
  {
    Input v;
    v.name = "q1_maximum_K";
    v.tag = 41;
    v.width = 32768;
    v.bytes = 225792;
    cases.push_back(v);
  }
  {
    Input v;
    v.name = "q1_full_vocabulary";
    v.tag = 41;
    v.width = 128;
    v.columns = 262144;
    v.bytes = 4718592;
    cases.push_back(v);
  }
  for (int tag : {12, 13, 14}) {
    const std::string format = tag == 12 ? "q4" : tag == 13 ? "q5" : "q6";
    const int block_bytes = tag == 12 ? 144 : tag == 13 ? 176 : 210;
    // Keep the quad cutoffs and both aligned and ragged quad sizes.
    for (int rows : {1, 3, 4, 5, 8, 16, 17}) {
      Input v;
      v.name = format + "_row_reuse_" + std::to_string(rows);
      v.tag = tag;
      v.bytes = v.columns * (v.width / 256) * block_bytes;
      v.rows = v.capacity = rows;
      v.fixed_count = -1;
      cases.push_back(v);
    }
    for (int variant = 0; variant < 5; ++variant) {
      Input v;
      v.name = format + "_row_reuse_fallback_" + std::to_string(variant);
      v.tag = tag;
      v.rows = v.capacity = 8;
      v.fixed_count = -1;
      if (variant == 0)
        v.row_origin = 1;
      if (variant == 1)
        v.count_origin = 4;
      if (variant == 2)
        v.fixed_count = 1;
      if (variant == 3)
        v.rows = 4;
      if (variant == 4) {
        v.columns = 32769;
      }
      v.bytes = v.columns * (v.width / 256) * block_bytes;
      cases.push_back(v);
    }
  }
  for (int tag : {13, 14}) {
    const std::string format = tag == 13 ? "q5" : "q6";
    const int block_bytes = tag == 13 ? 176 : 210;
    for (int capacity : {64, 512, 2048}) {
      Input v;
      v.name = format + "_row_reuse_prefix_" + std::to_string(capacity);
      v.tag = tag;
      v.rows = 8;
      v.capacity = capacity;
      v.fixed_count = -1;
      v.bytes = v.columns * (v.width / 256) * block_bytes;
      cases.push_back(v);
      v.name += "_prepacked";
      v.prepacked_rows = true;
      // The higher-level prepared-rows API independently limits storage to 512.
      v.expected = capacity <= 512;
      cases.push_back(v);
    }
    for (int variant : {0, 1, 2, 3}) {
      Input v;
      v.name = format + "_prefix_rejected_" + std::to_string(variant);
      v.tag = tag;
      v.rows = 8;
      v.capacity = 512;
      v.fixed_count = -1;
      v.bytes = v.columns * (v.width / 256) * block_bytes;
      v.expected = false;
      if (variant == 0)
        --v.bytes;
      if (variant == 1)
        ++v.bytes;
      if (variant == 2)
        v.capacity = 2049;
      if (variant == 3)
        v.capacity = 7;
      cases.push_back(v);
    }
  }
  {
    Input v;
    v.name = "q6_row_reuse_large_head_fallback";
    v.tag = 14;
    v.rows = 8;
    v.capacity = 512;
    v.width = 1024;
    v.columns = 248320;
    v.bytes = v.columns * (v.width / 256) * 210;
    v.fixed_count = -1;
    cases.push_back(v);
  }
  for (int tag : {12, 14, 13, 8}) {
    const bool fused_codec = tag == 12 || tag == 14;
    for (int rows : {1, 2, 4, 16, 17, 64, 65, 128}) {
      // Keep representative fallback sizes and the Q5_K quad launch.
      const bool fallback_witness =
          rows == 1 || rows == 17 || rows == 65 || (tag == 13 && rows == 4);
      if (!fused_codec && !fallback_witness)
        continue;
      Input v;
      v.name = "matrix_residual_q" + std::to_string(tag) + "_r" +
               std::to_string(rows);
      v.tag = tag;
      v.width = 768;
      v.columns = 64;
      v.rows = v.capacity = rows;
      const int block_bytes = tag == 12 ? 144 : tag == 14 ? 210 : 176;
      v.bytes =
          tag == 8 ? 64 * (768 / 32) * 34 : 64 * (768 / 256) * block_bytes;
      v.matrix_route = v.residual_route = true;
      cases.push_back(v);
      // Check short weights once for singleton, ragged and aligned fusion.
      if (fused_codec && (rows == 1 || rows == 17 || rows == 64)) {
        --v.bytes;
        v.name += "_short_weight";
        v.expected = false;
        cases.push_back(v);
      }
    }
  }
  // A prepared operation must not inherit the low-level packed API's 2048-row
  // admission when it delegates to the common bulk selector.
  for (int tag : {12, 14}) {
    for (int rows : {512, 513, 2048}) {
      Input v;
      v.name = "direct_vs_prepared_q" + std::to_string(tag) + "_c" +
               std::to_string(rows);
      v.tag = tag;
      v.width = 256;
      v.columns = 7;
      v.bytes = 7 * (tag == 12 ? 144 : 210);
      v.rows = v.capacity = rows;
      v.fixed_count = -1;
      cases.push_back(v);
      v.name += "_bulk_prepared";
      v.bulk_prepared = true;
      v.expected = rows <= 512;
      cases.push_back(v);
    }
  }
  // Canonical prepacked raw callers use policy1; raw policy2 is not the only
  // valid typed route. Quantized policy2 must still be rejected.
  for (int tag : {0, 1, 30, 12, 41}) {
    for (int policy : {0, 1, 2}) {
      Input v;
      v.name = "bulk_prepared_q" + std::to_string(tag) + "_p" +
               std::to_string(policy);
      v.tag = tag;
      v.policy = policy;
      v.width = 256;
      v.rows = v.capacity = 1;
      v.columns = 7;
      v.bytes = tag == 0 ? 7168 : tag == 12 ? 1008 : tag == 41 ? 252 : 3584;
      v.bulk_prepared = true;
      v.expected = tag == 12   ? policy <= 1
                   : tag == 41 ? policy == 1
                               : policy >= 1;
      cases.push_back(v);
    }
  }
  // The generic operation can fall back on a non-matrix-aligned N; legacy
  // half-only APIs must retain their original admission even on short rows.
  for (int tag : {8, 13}) {
    const auto dense_case = [&](int rows, int columns, int arithmetic,
                                bool legacy = false) {
      Input v;
      v.name = "dense_q" + std::to_string(tag) + "_c" + std::to_string(rows) +
               "_n" + std::to_string(columns) + "_a" +
               std::to_string(arithmetic);
      v.tag = tag;
      v.width = 256;
      v.rows = v.capacity = rows;
      v.columns = columns;
      v.bytes = columns * (tag == 13 ? 176 : 272);
      v.matrix_route = true;
      v.dense_arithmetic = arithmetic;
      v.legacy_half = legacy;
      if (legacy) {
        v.name += "_legacy";
        v.expected = columns == 64;
      }
      cases.push_back(v);
    };
    // Check capacity endpoints, the 16/17 cutoff, and output alignment.
    for (int rows : {1, 16, 17, 512})
      dense_case(rows, 64, 1);
    dense_case(17, 65, 1);
    for (int arithmetic : {0, 2})
      dense_case(17, 64, arithmetic);
    for (int rows : {1, 512})
      dense_case(rows, 64, 1, true);
    for (int rows : {1, 17})
      dense_case(rows, 65, 1, true);
    if (tag == 13) {
      // The Q5_K quad fallback is distinct from the singleton and matrix
      // routes.
      for (int arithmetic : {0, 2})
        dense_case(16, 64, arithmetic);
      dense_case(16, 64, 1, true);
    }
  }
  for (const auto &[tag, row_bytes] :
       std::vector<std::pair<int, int>>{{8, 4352}, {12, 2304}, {13, 2816}}) {
    Input v;
    v.name = "medium_split_q8_codec" + std::to_string(tag);
    v.tag = tag;
    v.width = 4096;
    v.rows = v.capacity = 1;
    v.columns = 4096;
    v.bytes = row_bytes * v.columns;
    v.matrix_route = true;
    cases.push_back(v);
  }
  // Paired routes validate each operand's own codec and byte extent.
  for (const auto &[gate, up, wide] :
       std::vector<std::tuple<int, int, bool>>{{13, 13, false},
                                               {23, 23, false},
                                               {13, 13, true},
                                               {23, 23, true},
                                               {12, 13, true},
                                               {13, 12, true},
                                               {12, 23, true},
                                               {23, 12, true},
                                               {13, 23, true},
                                               {23, 13, true},
                                               {11, 23, true},
                                               {23, 11, true},
                                               {13, 14, true},
                                               {14, 13, true},
                                               {20, 13, true},
                                               {13, 20, true},
                                               {21, 23, true},
                                               {23, 21, true}}) {
    Input v;
    v.name = "gated_dense_m256_codec" + std::to_string(gate) + "_" +
             std::to_string(up);
    if (gate == up && wide)
      v.name += "_wide";
    v.tag = gate;
    v.up_tag = up;
    v.enable_m256 = wide;
    v.width = wide ? 5120 : 1024;
    v.rows = v.capacity = wide ? 512 : 256;
    v.columns = wide ? 16384 : 1024;
    const auto bytes = [&](int tag, const Input &shape) {
      for (const auto &[value, block, wire] : codecs)
        if (tag == value)
          return shape.columns * (shape.width / block) * wire;
      return 0;
    };
    v.bytes = bytes(gate, v);
    v.up_bytes = bytes(up, v);
    v.matrix_route = v.gated_dense_route = v.distinct_gate_up = true;
    v.dense_arithmetic = 1;
    cases.push_back(v);
    auto short_gate = v;
    --short_gate.bytes;
    short_gate.name += "_short_gate";
    short_gate.expected = false;
    cases.push_back(short_gate);
    auto short_up = v;
    --short_up.up_bytes;
    short_up.name += "_short_up";
    short_up.expected = false;
    cases.push_back(short_up);
    if (gate == 13 && up == 12) {
      auto short_capacity = v;
      short_capacity.name += "_short_capacity";
      short_capacity.rows = short_capacity.capacity = 256;
      cases.push_back(short_capacity);
      auto narrow_input = v;
      narrow_input.name += "_narrow_input";
      narrow_input.width -= 256;
      narrow_input.bytes = bytes(gate, narrow_input);
      narrow_input.up_bytes = bytes(up, narrow_input);
      cases.push_back(narrow_input);
      auto narrow_output = v;
      narrow_output.name += "_narrow_output";
      narrow_output.columns -= 128;
      narrow_output.bytes = bytes(gate, narrow_output);
      narrow_output.up_bytes = bytes(up, narrow_output);
      cases.push_back(narrow_output);
      auto disabled_m256 = v;
      disabled_m256.name += "_m256_disabled";
      disabled_m256.enable_m256 = false;
      cases.push_back(disabled_m256);
    }
    v.name += "_arithmetic_disabled";
    v.dense_arithmetic = 0;
    cases.push_back(v);
  }
  for (const auto &[tag, columns] :
       std::vector<std::pair<int, int>>{{8, 1024}, {13, 512}}) {
    Input v;
    v.name = "gated_dense_integer_m256_control_codec" + std::to_string(tag) +
             "_n" + std::to_string(columns);
    v.tag = v.up_tag = tag;
    v.width = 1024;
    v.rows = v.capacity = 256;
    v.columns = columns;
    v.bytes = v.up_bytes =
        v.columns * (v.width / (tag == 8 ? 32 : 256)) * (tag == 8 ? 34 : 176);
    v.matrix_route = v.gated_dense_route = v.distinct_gate_up = true;
    v.dense_arithmetic = 1;
    cases.push_back(v);
  }
  // IQ4_XS uses the same integer body with a separately qualified N1024
  // boundary; smaller output widths retain the scaled-F16 route.
  for (const auto &[suffix, rows, width, columns] :
       std::vector<std::tuple<const char *, int, int, int>>{
           {"integer_t256", 256, 1024, 1024},
           {"integer_t512", 512, 1024, 1024},
           {"integer_n_control", 256, 2048, 576},
           {"integer_k_control", 256, 768, 1024},
           {"integer_exact_control", 256, 256, 64}}) {
    Input v;
    v.name = "dense_iq4_xs_" + std::string(suffix);
    v.tag = 23;
    v.width = width;
    v.rows = v.capacity = rows;
    v.columns = columns;
    v.bytes = columns * (width / 256) * 136;
    v.matrix_route = true;
    v.dense_arithmetic = 1;
    cases.push_back(v);
  }
  // Raw Q8/Q5 integer-WMMA qualification and measured fallback boundaries.
  for (int tag : {8, 13}) {
    const std::string format = tag == 8 ? "q8" : "q5";
    for (const auto &[suffix, rows, width, columns] :
         std::vector<std::tuple<const char *, int, int, int>>{
             {"integer_t256", 256, 1024, 1024},
             {"integer_t512", 512, 2048, 1024},
             {"integer_n64_control", 256, 2048, tag == 8 ? 1088 : 576},
             {"integer_k_control", 512, 1024, 1024}}) {
      Input v;
      v.name = "dense_" + format + "_" + suffix;
      v.tag = tag;
      v.width = width;
      v.rows = v.capacity = rows;
      v.columns = columns;
      v.bytes =
          columns * (width / (tag == 8 ? 32 : 256)) * (tag == 8 ? 34 : 176);
      v.matrix_route = true;
      v.dense_arithmetic = 1;
      cases.push_back(v);
    }
  }
  // Arithmetic permission belongs to the shared operation, not a model name.
  for (int columns : {17408, 17472}) {
    for (int arithmetic : {0, 1}) {
      Input v;
      v.name = "gated_dense_n" + std::to_string(columns) + "_a" +
               std::to_string(arithmetic);
      v.tag = 13;
      v.width = 5120;
      v.rows = v.capacity = 128;
      v.columns = columns;
      v.bytes = columns * 20 * 176;
      v.matrix_route = true;
      v.dense_arithmetic = arithmetic;
      v.gated_dense_route = true;
      cases.push_back(v);
      if (arithmetic == 0) {
        v.name += "_legacy";
        v.gated_matrix_route = true;
        cases.push_back(v);
      }
    }
  }
  for (const auto &[rows, width, columns] :
       {std::tuple{1, 2048, 6144}, std::tuple{1, 2560, 1536},
        std::tuple{1, 1280, 1536}, std::tuple{2, 2560, 1536}}) {
    Input v;
    v.name = "q1_gated_" + std::to_string(rows) + "_" + std::to_string(width) +
             "_" + std::to_string(columns);
    v.tag = v.up_tag = 41;
    v.width = width;
    v.rows = v.capacity = rows;
    v.columns = columns;
    v.bytes = v.up_bytes = columns * (width / 128) * 18;
    v.gated_dense_route = v.gated_matrix_route = v.distinct_gate_up = true;
    v.dense_arithmetic = 1;
    v.matrix_route = true;
    cases.push_back(v);
  }
  // Public fusion boundaries, ordered codec roles and arithmetic permission.
  for (const auto &[gt, ut] :
       {std::pair{12, 14}, std::pair{14, 12}, std::pair{14, 14},
        std::pair{13, 13}, std::pair{8, 8}}) {
    for (int rows : {1, 16, 17, 64, 128, 129, 256, 512}) {
      // Exercise ordered codecs at the fusion boundary and one mixed pair
      // over the capacity range.
      if (rows != 16 && rows != 17 && !(gt == 12 && ut == 14))
        continue;
      // The legacy entry point forwards to gated_dense. Check it on both
      // sides of the cutoff with the same mixed-codec pair.
      const bool wrapper_boundary =
          gt == 12 && ut == 14 && (rows == 16 || rows == 17);
      for (int route : {0, 1}) {
        if (route == 0 && !wrapper_boundary)
          continue;
        Input v;
        v.name = "public_gated_" + std::to_string(route) + "_g" +
                 std::to_string(gt) + "_u" + std::to_string(ut) + "_c" +
                 std::to_string(rows);
        v.tag = gt;
        v.up_tag = ut;
        v.width = 256;
        v.columns = 128;
        v.rows = v.capacity = rows;
        auto bytes = [&](int tag) {
          for (const auto &[t, block, wire] : codecs)
            if (t == tag)
              return v.columns * (v.width / block) * wire;
          return 0;
        };
        v.bytes = bytes(gt);
        v.up_bytes = bytes(ut);
        v.matrix_route = v.gated_dense_route = v.distinct_gate_up = true;
        v.gated_matrix_route = route == 0;
        v.dense_arithmetic = 1;
        cases.push_back(v);
      }
    }
  }
  for (const auto &[gate, up, width, columns, gate_row, up_row] :
       {std::tuple{8, 8, 96, 67, 102, 102},
        std::tuple{13, 8, 256, 65, 176, 272},
        std::tuple{14, 23, 256, 65, 210, 136},
        std::tuple{23, 14, 256, 65, 136, 210}}) {
    Input v;
    v.name =
        "gated_matrix_tail_" + std::to_string(gate) + "_" + std::to_string(up);
    v.tag = gate;
    v.up_tag = up;
    v.width = width;
    v.columns = columns;
    v.rows = v.capacity = 17;
    v.bytes = columns * gate_row;
    v.up_bytes = columns * up_row;
    v.matrix_route = v.gated_dense_route = v.distinct_gate_up = true;
    v.gated_matrix_route = true;
    v.dense_arithmetic = 1;
    cases.push_back(v);
  }
  // The shared operation exposes the finite block32 cell without an FFN name.
  for (int tag : {6, 8}) {
    for (int rows : {16, 64, 65}) {
      Input v;
      v.name =
          "dense_block32_q" + std::to_string(tag) + "_c" + std::to_string(rows);
      v.tag = tag;
      v.width = 2112;
      v.columns = 2816;
      v.rows = v.capacity = rows;
      v.bytes = tag == 6 ? 4088832 : 6319104;
      v.matrix_route = true;
      v.dense_arithmetic = 2;
      cases.push_back(v);
      v.name += "_bad_bytes";
      --v.bytes;
      v.expected = false;
      cases.push_back(v);
    }
  }
  // Public selector proof is separate from direct codec/tile capability.
  for (const auto &[tag, block, block_bytes] : codecs) {
    const auto regular_case = [tag = tag, block = block,
                               block_bytes = block_bytes](int width,
                                                          int capacity) {
      Input v;
      v.tag = tag;
      v.rows = v.capacity = capacity;
      v.width = width;
      v.columns = 64;
      v.bytes = width / block * block_bytes * v.columns;
      v.matrix_route = true;
      return v;
    };
    const std::string name = "regular_codec" + std::to_string(tag);
    for (int capacity : {17, 64, 128, 129, 256, 512}) {
      // Reuse the same public selector across codecs; retain the full
      // aligned/ragged capacity sweep for Q4 and every codec at 17 rows.
      if (capacity != 17 && tag != 12)
        continue;
      auto v = regular_case(256, capacity);
      v.name = name + "_c" + std::to_string(capacity);
      cases.push_back(v);
    }
    // Prove the smallest legal width and exact byte extent per codec. The
    // 256-wide selector above already covers the minimum for K-quants.
    const int minimum_width = block > 64 ? block : 64;
    auto minimum = regular_case(minimum_width, 17);
    minimum.name = name + "_k" + std::to_string(minimum_width);
    if (minimum_width < 256)
      cases.push_back(minimum);
    --minimum.bytes;
    minimum.name += "_short";
    minimum.expected = false;
    cases.push_back(minimum);
    if (block > 64) {
      // Tile-aligned K can still be too small for the codec's wire block.
      const int width = block / 2;
      auto misaligned = regular_case(width, 17);
      misaligned.name = "regular_illegal_wire_codec" + std::to_string(tag) +
                        "_k" + std::to_string(width);
      misaligned.bytes = block_bytes * misaligned.columns;
      misaligned.expected = false;
      cases.push_back(misaligned);
    }
    if (tag == 8) {
      auto odd_tiles = regular_case(192, 17);
      odd_tiles.name = name + "_k192";
      cases.push_back(odd_tiles);
    }
  }
  {
    Input v;
    v.name = "regular_codec14_retained_m128";
    v.tag = 14;
    v.rows = v.capacity = 128;
    v.width = 8192;
    v.columns = 3072;
    v.bytes = 20643840;
    v.matrix_route = true;
    cases.push_back(v);
  }
  for (int capacity : {129, 255, 256, 257, 512}) {
    Input v;
    v.name = "regular_codec14_local_c" + std::to_string(capacity);
    v.tag = 14;
    v.rows = v.capacity = capacity;
    v.width = 8192;
    v.columns = 3072;
    v.bytes = 20643840;
    v.matrix_route = true;
    cases.push_back(v);
  }
  for (int rows : {1, 16}) {
    Input v;
    v.name = "raw_f16_small_admission";
    v.tag = 1;
    v.rows = v.capacity = rows;
    v.width = v.columns = 64;
    v.bytes = 64 * 64 * 2;
    v.matrix_route = true;
    cases.push_back(v);
  }
  Input unknown;
  unknown.name = "unknown_regular_codec";
  unknown.tag = 99;
  unknown.rows = unknown.capacity = 17;
  unknown.width = 256;
  unknown.columns = 64;
  unknown.bytes = 65536;
  unknown.matrix_route = true;
  unknown.expected = false;
  cases.push_back(unknown);
  // Each codec occupies both ordered operand roles with a Q4_K partner.
  // Per-codec byte extents are checked by the single-codec tests above.
  for (const auto &[gt, gblock, gsize] : codecs) {
    for (const auto &[ut, ublock, usize] : codecs) {
      if (gt != 12 && ut != 12)
        continue;
      Input v;
      v.name =
          "regular_codec_pair" + std::to_string(gt) + "_" + std::to_string(ut);
      v.tag = gt;
      v.up_tag = ut;
      v.rows = v.capacity = 17;
      v.width = 256;
      v.columns = 128;
      v.bytes = v.width / gblock * gsize * v.columns;
      v.up_bytes = v.width / ublock * usize * v.columns;
      v.matrix_route = v.gated_dense_route = v.regular_pair = true;
      cases.push_back(v);
      // Independently reject a short gate and up operand, with both equal
      // and mixed codecs so the checks cannot use the other operand's tag.
      if (ut == 12 && (gt == 12 || gt == 8)) {
        auto bad = v;
        --bad.bytes;
        bad.name += "_short_gate";
        bad.expected = false;
        cases.push_back(bad);
      }
      if (gt == 12 && (ut == 12 || ut == 8)) {
        auto bad = v;
        --bad.up_bytes;
        bad.name += "_short_up";
        bad.expected = false;
        cases.push_back(bad);
      }
    }
  }
  for (int capacity : {64, 127, 128, 129, 256, 512}) {
    Input v;
    v.name = "regular_codec_pair_local_c" + std::to_string(capacity);
    v.tag = v.up_tag = 12;
    v.rows = v.capacity = capacity;
    v.width = 1024;
    v.columns = 3072;
    v.bytes = v.up_bytes = 1769472;
    v.matrix_route = v.gated_dense_route = v.regular_pair = true;
    cases.push_back(v);
  }
  {
    Input v;
    v.name = "regular_codec_pair_k_tail_q8";
    v.tag = v.up_tag = 8;
    v.rows = v.capacity = 128;
    v.width = 288;
    v.columns = 768;
    v.bytes = v.up_bytes = 768 * (288 / 32) * 34;
    v.matrix_route = v.gated_dense_route = v.regular_pair = true;
    cases.push_back(v);
  }
  for (const auto &[gt, ut] : {std::pair{99, 12}, std::pair{12, 99}}) {
    Input v;
    v.name = "regular_codec_pair_unknown" + std::to_string(gt) + "_" +
             std::to_string(ut);
    v.tag = gt;
    v.up_tag = ut;
    v.rows = v.capacity = 17;
    v.width = 256;
    v.columns = 128;
    v.bytes = v.up_bytes = 128 * 144;
    v.matrix_route = v.gated_dense_route = v.regular_pair = true;
    v.expected = false;
    cases.push_back(v);
  }
  return cases;
}
std::vector<std::string> ProjectionProducts(const Input &input, bool bytecode) {
  const auto product =
      Runfile(std::string("lib/programs/projection/testing/provider_") +
              (bytecode ? "bc.loombc" : "text.loom"));
  std::vector<std::string> products = {
      product, Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc")};
  if (input.matrix_route) {
    for (const char *name : {"matrix", "prepared_rows"})
      products.push_back(Runfile(std::string("lib/programs/projection/") +
                                 name + (bytecode ? ".loombc" : "_text.loom")));
    products.push_back(
        Runfile("lib/platforms/amdgpu/gfx11/projection/implementation.loombc"));
    // provider_text/provider_bc already owns the concrete target definitions.
  }
  if (input.gated_dense_route)
    products.push_back(Runfile(std::string("lib/programs/ffn/matrix_gate_up") +
                               (bytecode ? ".loombc" : "_text.loom")));
  if (input.legacy_half && input.tag == 8)
    products.push_back(
        Runfile(std::string("lib/programs/projection/q8_matrix") +
                (bytecode ? ".loombc" : "_text.loom")));
  if (input.paired || input.gated_dense_route)
    products.push_back(Runfile(std::string("lib/programs/ffn/gate_up") +
                               (bytecode ? ".loombc" : "_text.loom")));
  return products;
}

using Case = std::tuple<Input, bool>;

std::vector<Case> Cases() {
  const auto inputs = Inputs();
  std::map<std::vector<std::string>, const Input *> source_witnesses;
  std::vector<Case> cases;
  for (const auto &input : inputs) {
    cases.emplace_back(input, true);
    auto [witness, inserted] =
        source_witnesses.try_emplace(ProjectionProducts(input, false), &input);
    if (!inserted && !witness->second->expected && input.expected)
      witness->second = &input;
  }
  for (const auto &[product, input] : source_witnesses)
    cases.emplace_back(*input, false);
  return cases;
}

class ProjectionMaterializationTest : public ::testing::TestWithParam<Case> {};
TEST_P(ProjectionMaterializationTest,
       NormalConstructionEnforcesActualOperations) {
  const auto &input = std::get<0>(GetParam());
  const bool bytecode = std::get<1>(GetParam());
  SCOPED_TRACE(input.name);
  std::string setup_error;
  if (!linker)
    linker = hrx::loom_port::testing::CreatePreparedAmdgpuLinker(&setup_error);
  ASSERT_TRUE(linker) << setup_error;
  loomc_status_t status;
  std::ifstream stream(Runfile("lib/programs/projection/interface.loom"));
  ASSERT_TRUE(stream);
  std::ostringstream source;
  source << stream.rdbuf();
  if (input.enable_m256)
    source
        << "template.decl @llm.platform.projection.m256_enabled() -> (i1)\n"
        << "template.def<@llm.platform.projection.m256_enabled> priority(20) @probe_enable_m256() -> (i1) {\n"
        << "  %yes = scalar.constant true : i1\n"
        << "  template.return %yes : i1\n"
        << "}\n";
  if (input.regular_pair)
    source
        << "template.decl @llm.projection.regular_pair_store(%C:index,%P:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%scales:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n";
  if (input.matrix_route)
    source
        << "template.decl @llm.projection."
        << (input.residual_route ? "matrix_add_residual" : "matrix")
        << "(%T:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n";
  if (input.gated_dense_route) {
    source
        << "template.decl @llm.projection.gated_dense(%A:index,%C:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n"
        << "template.decl @llm.projection.gated_matrix(%C:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n";
  }
  if (input.dense_arithmetic >= 0) {
    source
        << "template.decl @llm.projection.dense(%A:index,%T:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n";
    if (input.legacy_half)
      source
          << "template.decl @llm.projection."
          << (input.tag == 13 ? "q5k_matrix" : "q8_matrix")
          << "(%T:index,%K:index,%N:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n";
  }
  if (input.paired)
    source
        << "template.decl @llm.ffn.swiglu_packed(%policy:index,%rows:index,%capacity:index,%width:index,%ffn:index,%gt:index,%ut:index,%gb:index,%ub:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)\n";
  if (input.prepacked_rows)
    source
        << "template.decl @llm.projection.canonical_rows_prepacked(%rows: index, %capacity: index, %input_width: index, %output_width: index, %tag: index, %weight_bytes: index, %count: buffer, %raw: buffer, %packed: buffer, %weight: view<[%weight_bytes]xi8>, %output: buffer)\n";
  if (input.bulk_prepared)
    source
        << "template.decl @llm.projection.bulk_prepared(%policy:index,%rows:index,%capacity:index,%K:index,%N:index,%tag:index,%B:index,%fixed:i32,%origin:offset,%count:buffer,%raw:buffer,%packed:buffer,%weight:view<[%B]xi8>,%output:buffer)\n";
  if (input.prepared_dispatch)
    source
        << "template.decl @llm.projection.project_prepared(%policy:index,%rows:index,%capacity:index,%K:index,%N:index,%tag:index,%B:index,%fixed:i32,%origin:offset,%count:buffer,%raw:buffer,%packed:buffer,%weight:view<[%B]xi8>,%output:buffer)\n";
  for (const auto &format : FixtureFormats())
    source << "config.def @ggml.linear_" << format
           << "_q8_1_x4.token_capacity = 2048 : index\n"
           << "config.def @ggml.linear_" << format
           << "_q8_1_x4.output_capacity = "
           // Extended vocabulary is a Q6/Q8 contract. Unselected formats
           // retain their existing declaration limits in the complete product.
           << ((input.output_limit > 262144 && std::string(format) != "q6k" &&
                std::string(format) != "q8_0")
                   ? 262144
                   : input.output_limit)
           << " : index\n";
  source
      << "config.def @ggml.quantize_q8_1_x4.group_capacity = "
      << input.group_capacity << " : index\n"
      << "command.def public @probe.root() launch(%count: buffer, %raw: buffer, %packed: buffer, %weights: buffer,"
      << (input.paired || input.regular_pair || input.distinct_gate_up
              ? "%up_weights: buffer,"
              : "")
      << "%output: buffer) {\n";
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, int>>{{"policy", input.policy},
                                                 {"tag", input.tag},
                                                 {"rows", input.rows},
                                                 {"capacity", input.capacity},
                                                 {"width", input.width},
                                                 {"cols", input.columns},
                                                 {"bytes", input.bytes},
                                                 {"begin", input.row_origin}})
    source << "  %" << key << " = index.constant " << value << " : index\n";
  source
      << "  %origin = index.constant " << input.count_origin << " : offset\n"
      << "  %fixed = scalar.constant " << input.fixed_count << " : i32\n"
      << "  %weight = buffer.view %weights[%origin] : buffer -> view<[%bytes]xi8>\n";
  if (input.regular_pair) {
    source
        << "  %ut = index.constant " << input.up_tag << " : index\n"
        << "  %ub = index.constant " << input.up_bytes << " : index\n"
        << "  %P = index.constant " << ((input.rows + 63) / 64) * 64
        << " : index\n"
        << "  %up = buffer.view %up_weights[%origin] : buffer -> view<[%ub]xi8>\n"
        << "  template.apply<@llm.projection.regular_pair_store>(%rows,%P,%width,%cols,%tag,%ut,%bytes,%ub,%count,%raw,%packed,%weight,%up,%output) : (index,index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%bytes]xi8>,view<[%ub]xi8>,buffer)\n";
  } else if (input.paired) {
    source
        << "  %ut = index.constant " << input.up_tag << " : index\n"
        << "  %ub = index.constant " << input.up_bytes << " : index\n"
        << "  %up = buffer.view %up_weights[%origin] : buffer -> view<[%ub]xi8>\n"
        << "  template.apply<@llm.ffn.swiglu_packed>(%policy,%rows,%capacity,%width,%cols,%tag,%ut,%bytes,%ub,%begin,%fixed,%origin,%count,%packed,%weight,%up,%output) : (index,index,index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%bytes]xi8>,view<[%ub]xi8>,buffer)\n";
  } else if (input.gated_dense_route) {
    source << "  %arithmetic = index.constant " << input.dense_arithmetic
           << " : index\n";
    const std::string ut = input.distinct_gate_up ? "%ut" : "%tag";
    const std::string ub = input.distinct_gate_up ? "%ub" : "%bytes";
    const std::string up = input.distinct_gate_up ? "%up" : "%weight";
    if (input.distinct_gate_up)
      source
          << "  %ut = index.constant " << input.up_tag << " : index\n"
          << "  %ub = index.constant " << input.up_bytes << " : index\n"
          << "  %up = buffer.view %up_weights[%origin] : buffer -> view<[%ub]xi8>\n";
    source
        << "  template.apply<@llm.projection."
        << (input.gated_matrix_route ? "gated_matrix>("
                                     : "gated_dense>(%arithmetic,")
        << "%rows,%width,%cols,%tag," << ut << ",%bytes," << ub
        << ",%count,%raw,%weight," << up << ",%output) : ("
        << (input.gated_matrix_route ? "" : "index,")
        << "index,index,index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,view<["
        << ub << "]xi8>,buffer)\n";
  } else if (input.dense_arithmetic >= 0) {
    if (input.legacy_half) {
      source
          << "  template.apply<@llm.projection."
          << (input.tag == 13 ? "q5k_matrix" : "q8_matrix")
          << ">(%rows,%width,%cols,%bytes,%count,%raw,%weight,%output) : (index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)\n";
    } else {
      source
          << "  %arithmetic = index.constant " << input.dense_arithmetic
          << " : index\n"
          << "  template.apply<@llm.projection.dense>(%arithmetic,%rows,%width,%cols,%tag,%bytes,%count,%raw,%weight,%output) : (index,index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)\n";
    }
  } else if (input.matrix_route) {
    source
        << "  template.apply<@llm.projection."
        << (input.residual_route ? "matrix_add_residual" : "matrix")
        << ">(%rows,%width,%cols,%tag,%bytes,%count,%raw,%weight,%output) : (index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)\n";
  } else if (input.bulk_prepared) {
    source
        << "  template.apply<@llm.projection.bulk_prepared>(%policy,%rows,%capacity,%width,%cols,%tag,%bytes,%fixed,%origin,%count,%raw,%packed,%weight,%output) : (index,index,index,index,index,index,index,i32,offset,buffer,buffer,buffer,view<[%bytes]xi8>,buffer)\n";
  } else if (input.prepared_dispatch) {
    source
        << "  template.apply<@llm.projection.project_prepared>(%policy,%rows,%capacity,%width,%cols,%tag,%bytes,%fixed,%origin,%count,%raw,%packed,%weight,%output) : (index,index,index,index,index,index,index,i32,offset,buffer,buffer,buffer,view<[%bytes]xi8>,buffer)\n";
  } else if (input.prepacked_rows) {
    source
        << "  template.apply<@llm.projection.canonical_rows_prepacked>(%rows, %capacity, %width, %cols, %tag, %bytes, %count, %raw, %packed, %weight, %output) : (index, index, index, index, index, index, buffer, buffer, buffer, view<[%bytes]xi8>, buffer)\n";
  } else {
    source
        << "  template.apply<@llm.projection.pack_input>(%policy, %rows, %capacity, %width, %begin, %fixed, %origin, %count, %raw, %packed) : (index, index, index, index, index, i32, offset, buffer, buffer, buffer)\n"
        << "  template.apply<@llm.projection.project_packed>(%policy, %tag, %rows, %capacity, %width, %cols, %bytes, %begin, %fixed, %origin, %count, %packed, %weight, %output) : (index, index, index, index, index, index, index, index, i32, offset, buffer, buffer, view<[%bytes]xi8>, buffer)\n";
  }
  source << "  command.return\n}\n";
  std::string error;
  loomc_module_t *raw_module = nullptr;
  const auto products = ProjectionProducts(input, bytecode);
  ASSERT_TRUE(linker->Prepare(products, &setup_error)) << setup_error;
  bool internal_error = false;
  const bool succeeded = linker->Link(source.str(), products, {"probe.root"},
                                      &raw_module, &error, &internal_error);
  ASSERT_FALSE(internal_error) << error;
  Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                     loomc_module_release);
  if (!bytecode && succeeded)
    hrx::loom_port::testing::ExpectPreparedParity(
        *linker, source.str(), ProjectionProducts(input, true), {"probe.root"},
        module.get());
  EXPECT_EQ(succeeded, input.expected) << error;
  if (succeeded && input.dense_arithmetic >= 0 && !input.gated_dense_route) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const bool q5_prefill = input.dense_arithmetic == 1 && input.tag == 13 &&
                            input.rows >= 256 && input.rows <= 512 &&
                            input.rows % 256 == 0 && input.width >= 1024 &&
                            input.width <= 32768 && input.width % 256 == 0 &&
                            input.columns >= 512 && input.columns <= 32768 &&
                            input.columns % 128 == 0;
    const bool integer_q8_q5 =
        input.dense_arithmetic == 1 && (input.tag == 8 || input.tag == 13) &&
        input.rows >= 256 && input.rows % 256 == 0 && input.width >= 1024 &&
        input.width % 256 == 0 && input.columns >= 512 &&
        input.columns % 128 == 0 && (input.rows == 256 || input.width >= 2048);
    const bool integer_iq4_xs =
        input.dense_arithmetic == 1 && input.tag == 23 && input.rows >= 256 &&
        input.rows % 256 == 0 && input.width >= 1024 &&
        input.width % 256 == 0 && input.columns >= 1024 &&
        input.columns % 128 == 0;
    const bool integer_m256 = integer_q8_q5 || integer_iq4_xs;
    const bool half = input.dense_arithmetic == 1 && input.rows > 16 &&
                      input.width % 32 == 0 && !integer_m256 && !q5_prefill;
    EXPECT_EQ(text.find("kernel.launch @llm.platform." +
                        std::string("regular_projection.codec") +
                        std::to_string(input.tag) + "[") != std::string::npos,
              half)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q8_integer_m256[") !=
                  std::string::npos,
              integer_m256 && input.tag == 8)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q5_integer_m256[") !=
                  std::string::npos,
              integer_m256 && input.tag == 13 && !q5_prefill)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.platform.q5k_prefill_m256[") !=
                  std::string::npos,
              q5_prefill)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.platform.iq4_xs_integer_m256[") !=
                  std::string::npos,
              integer_m256 && input.tag == 23)
        << text;
  }
  if (succeeded && input.gated_dense_route && !input.regular_pair) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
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
    if (input.tag == 41 && input.up_tag == 41) {
      const bool q1_fused = input.rows == 1 && input.width % 512 == 0;
      EXPECT_EQ(count("kernel.launch @llm.projection.q1_0_swiglu_decode["),
                q1_fused ? 1u : 0u)
          << text;
      EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_counted_f32["),
                q1_fused ? 1u : 2u)
          << text;
      EXPECT_EQ(count("kernel.launch @llm.projection.active_swiglu["),
                q1_fused ? 0u : 1u)
          << text;
      EXPECT_EQ(count("kernel.launch @llm.projection.prepare_f32_prefix["),
                q1_fused ? 0u : 1u)
          << text;
    }
    const auto supported = [](int tag) {
      return tag == 12 || tag == 13 || tag == 23;
    };
    const auto order = std::minmax(input.tag, input.up_tag);
    const bool mixed = input.tag != input.up_tag;
    std::string variant;
    const bool standard =
        mixed && supported(input.tag) && supported(input.up_tag);
    if (order.first == 11 && order.second == 23)
      variant = "_q3_iq4_xs";
    if (order.first == 13 && order.second == 14)
      variant = "_q5_q6";
    if (order.first == 13 && order.second == 20)
      variant = "_iq4_nl_q5";
    if (order.first == 21 && order.second == 23)
      variant = "_iq3_s_iq4_xs";
    const bool wide = input.enable_m256 && input.dense_arithmetic == 1 &&
                      input.rows == 512 && input.width >= 5120 &&
                      input.width <= 32768 && input.width % 256 == 0 &&
                      input.columns >= 16384 && input.columns <= 32768 &&
                      input.columns % 128 == 0;
    const bool mixed_m256 = wide && (standard || !variant.empty());
    const bool same_f16 =
        wide && !mixed && (input.tag == 13 || input.tag == 23);
    const bool integer_m256 = input.dense_arithmetic == 1 && !mixed &&
                              (input.tag == 13 || input.tag == 23) &&
                              input.rows >= 256 && input.rows <= 512 &&
                              input.rows % 256 == 0 && input.width >= 1024 &&
                              input.width % 256 == 0 && input.columns >= 1024 &&
                              input.columns % 128 == 0;
    const bool fused =
        !integer_m256 && !mixed_m256 && input.rows > 16 &&
        (input.gated_matrix_route || input.dense_arithmetic == 1);
    EXPECT_EQ(count("kernel.launch @llm.platform.paired_projection["),
              fused || mixed_m256 ? 1u : 0u)
        << text;
    if (integer_m256 || mixed_m256 || fused || !mixed) {
      EXPECT_EQ(
          count("kernel.launch @llm.projection.prepare_scaled_f16[") +
              count(
                  "kernel.launch @llm.projection.prepare_scaled_f16_vector4["),
          mixed_m256 || same_f16 || fused ? 1u : 0u)
          << text;
    }
    if (mixed_m256 || fused || integer_m256) {
      EXPECT_EQ(count("kernel.launch @llm.projection.active_swiglu["), 0u)
          << text;
      EXPECT_EQ(count("kernel.launch @llm.platform.regular_projection.codec"),
                0u)
          << text;
    }
    EXPECT_EQ(count("kernel.launch @llm.platform.q5_integer_m256_swiglu["),
              integer_m256 && input.tag == 13 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.platform.iq4_xs_integer_m256_swiglu["),
              integer_m256 && input.tag == 23 ? 1u : 0u)
        << text;
    EXPECT_EQ(count("kernel.launch @llm.platform.paired_projection.mixed_m256" +
                    variant + "["),
              mixed_m256 || same_f16 ? 1u : 0u)
        << text;
  }
  if (succeeded && (input.name.find("q4_row_reuse_") == 0 ||
                    input.name.find("q6_row_reuse_") == 0 ||
                    input.name.find("q5_row_reuse_") == 0)) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const int reuse_min_rows = input.tag == 13 ? 4 : 2;
    const bool reuse = input.rows >= reuse_min_rows && input.rows <= 16 &&
                       (input.tag != 12 || input.rows == input.capacity) &&
                       input.row_origin == 0 && input.count_origin == 0 &&
                       input.fixed_count == -1 && input.columns <= 32768;
    const std::string format = input.tag == 12   ? "q4k"
                               : input.tag == 13 ? "q5k"
                                                 : "q6k";
    EXPECT_EQ(text.find("kernel.launch @llm.projection." + format +
                        "_q8_quad[") != std::string::npos,
              reuse)
        << text;
    EXPECT_EQ(text.find("kernel.launch @ggml_linear_" + format + "_q8_1_x4[") !=
                  std::string::npos,
              !reuse)
        << text;
  }
  if (succeeded && input.residual_route) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const bool fused = input.rows == 1 && (input.tag == 12 || input.tag == 14);
    const bool split_q8 = fused && input.width >= 256 && input.width <= 32768 &&
                          input.width % 256 == 0 && input.columns >= 1 &&
                          input.columns <= 262144;
    EXPECT_EQ(text.find("kernel.launch "
                        "@llm.platform.projection.pack_split_q8_singleton[") !=
                  std::string::npos,
              split_q8)
        << text;
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.projection.split_q8_gemv_") !=
            std::string::npos,
        split_q8)
        << text;
    const bool scaled_fused =
        input.rows > 16 && (input.tag == 12 || input.tag == 14);
    const bool aligned_fused = scaled_fused && input.rows % 64 == 0;
    EXPECT_EQ(text.find("kernel.launch @llm.projection.q4k_add_residual[") !=
                  std::string::npos,
              fused && !split_q8 && input.tag == 12)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.projection.q6k_add_residual[") !=
                  std::string::npos,
              fused && !split_q8 && input.tag == 14)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.decoder.residual[") !=
                  std::string::npos,
              !fused && !scaled_fused)
        << text;
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.q4k_scaled_f16_add_residual[") !=
            std::string::npos,
        aligned_fused && input.tag == 12)
        << text;
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.q6k_scaled_f16_add_residual[") !=
            std::string::npos,
        aligned_fused && input.tag == 14)
        << text;
    for (const auto &codec : {std::pair{12, "q4k"}, std::pair{14, "q6k"}}) {
      EXPECT_EQ(text.find(std::string("kernel.launch @llm.platform.") +
                          codec.second + "_scaled_f16_add_logical_residual[") !=
                    std::string::npos,
                scaled_fused && !aligned_fused && input.tag == codec.first)
          << text;
    }
    if (!fused && (input.tag == 12 || input.tag == 14)) {
      const auto format =
          input.tag == 12 ? std::string("q4k") : std::string("q6k");
      const bool quad = input.rows >= 2 && input.rows <= 16;
      const bool scaled = input.rows > 16 && !scaled_fused;
      EXPECT_EQ(text.find("kernel.launch @llm.projection." + format +
                          "_q8_quad[") != std::string::npos,
                quad)
          << text;
      EXPECT_EQ(
          text.find("kernel.launch @llm.platform.regular_projection.codec" +
                    std::to_string(input.tag) + "[") != std::string::npos,
          scaled)
          << text;
      EXPECT_EQ(text.find("kernel.launch @ggml_linear_" + format +
                          "_q8_1_x4[") != std::string::npos,
                !quad && !scaled && !scaled_fused)
          << text;
    }
  }
  if (succeeded && input.name.find("medium_split_q8_codec") == 0) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const bool split = input.tag == 12;
    EXPECT_EQ(text.find("kernel.launch "
                        "@llm.platform.projection.pack_split_q8_wave[") !=
                  std::string::npos,
              split)
        << text;
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.projection.split_q8_gemv_") !=
            std::string::npos,
        split)
        << text;
    EXPECT_EQ(text.find("kernel.launch @ggml_quantize_q8_1_x4_counted_f32[") !=
                  std::string::npos,
              !split)
        << text;
  }
  if (succeeded && input.tag == 30 && input.name.find("regular_codec") != 0) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const bool tiled = input.matrix_route && input.rows > 16;
    EXPECT_EQ(text.find("kernel.launch @llm.projection.bf16_rows_kernel[") !=
                  std::string::npos,
              !tiled);
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.regular_projection.codec30[") !=
            std::string::npos,
        tiled);
    EXPECT_EQ(text.find("kernel.launch @ggml_quantize_q8_1_x4_f32["),
              std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @llm.projection.prepare_scaled_f16[") !=
                  std::string::npos,
              tiled);
  }
  if (succeeded && !input.gated_dense_route &&
      input.name.find("regular_codec") != 0 &&
      (input.tag == 20 || input.tag == 21 || input.tag == 11 ||
       input.tag == 41)) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
                                                        loomc_source_release);
    const auto bytes = loomc_source_contents(printed.get());
    const std::string text(reinterpret_cast<const char *>(bytes.data),
                           bytes.data_length);
    const bool tiled = input.matrix_route && !input.residual_route &&
                       input.rows > 16 && input.columns <= 32768;
    for (const auto &[tag, name] : std::vector<std::pair<int, const char *>>{
             {20, "iq4_nl"}, {21, "iq3_s"}, {11, "q3k"}, {41, "q1_0"}}) {
      const auto launch =
          std::string("kernel.launch @ggml_linear_") + name + "_q8_1_x4[";
      const bool rows2 =
          input.tag == 41 && input.rows == 1 && input.columns > 1024;
      const bool original =
          input.tag == tag && (tag != 41 || input.rows < 4) && !rows2 && !tiled;
      EXPECT_EQ(text.find(launch) != std::string::npos, original) << text;
    }
    const bool rows2 =
        input.tag == 41 && input.rows == 1 && input.columns > 1024;
    const bool wave_tile = rows2 && input.width % 512 == 0 &&
                           (input.columns % 8 == 0 || input.columns >= 4096);
    EXPECT_EQ(text.find("kernel.launch @llm.projection.q1_0_rows2[") !=
                  std::string::npos,
              rows2 && !wave_tile)
        << text;
    EXPECT_EQ(
        text.find("kernel.launch @llm.projection.q1_0_rows2_wave_tile[") !=
            std::string::npos,
        wave_tile && input.columns <= 32768)
        << text;
    EXPECT_EQ(
        text.find("kernel.launch @llm.projection.q1_0_rows2_wave_tile_wide[") !=
            std::string::npos,
        wave_tile && input.columns > 32768)
        << text;
    EXPECT_EQ(text.find("kernel.launch @llm.projection.q1_0_cohort[") !=
                  std::string::npos,
              input.tag == 41 && input.rows >= 4 && !tiled)
        << text;
    if (input.matrix_route && !input.residual_route) {
      EXPECT_EQ(text.find("kernel.launch @llm.projection.prepare_f32_prefix["),
                std::string::npos);
      EXPECT_EQ(text.find("kernel.launch @ggml_quantize_q8_1_x4_f32["),
                std::string::npos);
      EXPECT_EQ(
          text.find("kernel.launch @ggml_quantize_q8_1_x4_counted_f32[") !=
              std::string::npos,
          !tiled);
      const bool vector4 = tiled && input.rows >= 64 && input.rows % 64 == 0 &&
                           input.width >= 64 && input.width % 64 == 0;
      EXPECT_EQ(
          text.find("kernel.launch @llm.projection.prepare_scaled_f16[") !=
              std::string::npos,
          tiled && !vector4);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.projection.prepare_scaled_f16_vector4[") !=
              std::string::npos,
          vector4);
      EXPECT_EQ(
          text.find("kernel.launch @llm.platform.regular_projection.codec" +
                    std::to_string(input.tag) + "[") != std::string::npos,
          tiled);
    }
  }
  if (succeeded && input.name.find("regular_codec") == 0) {
    loomc_source_t *raw_text = nullptr;
    status = loomc_module_serialize_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw_text);
    ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
    Owner<loomc_source_t, loomc_source_release> printed(raw_text,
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
    EXPECT_EQ(
        count("kernel.launch @llm.projection.prepare_scaled_f16[") +
            count("kernel.launch @llm.projection.prepare_scaled_f16_vector4["),
        input.regular_pair ? 0u : 1u)
        << text;
    EXPECT_EQ(
        count(input.name == "regular_codec_pair_local_c128"
                  ? "kernel.launch @llm.platform.paired_projection.full_m128["
              : input.regular_pair
                  ? "kernel.launch @llm.platform.paired_projection["
                  : "kernel.launch @llm.platform.regular_projection.codec" +
                        (input.tag == 16 || input.tag == 17
                             ? "_iq2"
                             : std::to_string(input.tag)) +
                        (input.name == "regular_codec14_retained_m128"
                             ? "_m128["
                             : "[")),
        1u)
        << text;
    EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_f32["), 0u) << text;
  }
  if (!input.expected) {
    EXPECT_NE(error.find("all_rejected"), std::string::npos) << error;
    EXPECT_NE(error.find("llm.projection."), std::string::npos) << error;
    EXPECT_EQ(error.find("unresolved exact declaration"), std::string::npos)
        << error;
    EXPECT_EQ(raw_module, nullptr);
  }
}
INSTANTIATE_TEST_SUITE_P(ActualOperations, ProjectionMaterializationTest,
                         ::testing::ValuesIn(Cases()));

class ProjectionComponents : public ::testing::TestWithParam<bool> {};
TEST_P(ProjectionComponents, SeparateProductsAcceptLateConfiguration) {
  // Each input is already independently merged. Supplying configuration here
  // exercises actual cross-product references, not a flattened source closure.
  const bool bytecode = GetParam();
  {
    SCOPED_TRACE(bytecode);
    std::string setup_error;
    if (!linker)
      linker =
          hrx::loom_port::testing::CreatePreparedAmdgpuLinker(&setup_error);
    ASSERT_TRUE(linker) << setup_error;
    loomc_status_t status;
    const auto product = [&](const char *directory, const char *name) {
      return Runfile(std::string(directory) + "/" + name +
                     (bytecode ? ".loombc" : "_text.loom"));
    };
    const auto packed = product("lib/programs/projection", "packed");
    const auto prepared = product("lib/programs/projection", "prepared_rows");
    const auto gate_up = product("lib/programs/ffn", "gate_up");
    const auto matrix = product("lib/programs/projection", "matrix");
    const auto matrix_gate_up = product("lib/programs/ffn", "matrix_gate_up");
    const auto schedule =
        Runfile("lib/platforms/amdgpu/gfx11/projection/implementation.loombc");
    const auto targets = Runfile("lib/platforms/amdgpu/gfx11/targets.loom");
    const auto wmma = Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc");
    std::set<std::vector<std::string>> compared_products;
    const std::string matrix_declaration =
        "template.decl @llm.projection.matrix(%T: index, %K: index, %N: index, %tag: index, %B: index, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)\n";
    const std::string matrix_gate_up_declaration =
        "template.decl @llm.projection.gated_matrix(%T: index, %K: index, %N: index, %gt: index, %ut: index, %GB: index, %UB: index, %count: buffer, %input: buffer, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: buffer)\n";
    const std::string prepared_declaration =
        "template.decl @llm.projection.policy_rows(%profile: index, %rows: index, %K: index, %N: index, %tag: index, %B: index, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)\n";
    const std::string packed_declarations =
        "template.decl @llm.projection.pack_input(%policy: index, %rows: index, %capacity: index, %K: index, %begin: index, %fixed: i32, %origin: offset, %count: buffer, %input: buffer, %packed: buffer)\n"
        "template.decl @llm.projection.project_packed(%policy: index, %tag: index, %rows: index, %capacity: index, %K: index, %N: index, %B: index, %begin: index, %fixed: i32, %origin: offset, %count: buffer, %packed: buffer, %weight: view<[%B]xi8>, %output: buffer)\n";
    const std::string qkv_declaration =
        "template.decl @llm.projection.policy_qkv(%profile: index, %rows: index, %K: index, %Q: index, %KV: index, %qt: index, %kt: index, %vt: index, %QB: index, %KB: index, %VB: index, %count: buffer, %input: buffer, %qweight: view<[%QB]xi8>, %kweight: view<[%KB]xi8>, %vweight: view<[%VB]xi8>, %q: buffer, %k: buffer, %v: buffer)\n";
    const std::string matrix_qkv_declaration =
        "template.decl @llm.projection.matrix_qkv(%rows: index, %K: index, %Q: index, %KV: index, %qt: index, %kt: index, %vt: index, %QB: index, %KB: index, %VB: index, %count: buffer, %input: buffer, %qweight: view<[%QB]xi8>, %kweight: view<[%KB]xi8>, %vweight: view<[%VB]xi8>, %q: buffer, %k: buffer, %v: buffer)\n";
    const std::string gate_up_declaration =
        "template.decl @llm.ffn.swiglu_packed(%policy: index, %rows: index, %capacity: index, %K: index, %N: index, %gt: index, %ut: index, %GB: index, %UB: index, %begin: index, %fixed: i32, %origin: offset, %count: buffer, %packed: buffer, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: buffer)\n";
    struct Probe {
      const char *name;
      bool prepared, gate_up, omit_dependency;
      int up_tag;
      int qkv = 0;
      int matrix = 0;
      bool tail = false;
    };
    for (const auto &probe :
         {Probe{"packed_only", false, false, false, 14},
          Probe{"qkv_canonical_tail", true, false, false, 14, 0, 0, true},
          Probe{"prepared", true, false, false, 14},
          Probe{"gate_up_mixed", false, true, false, 14},
          Probe{"gate_up_fused", false, true, false, 12},
          Probe{"missing_prepared", true, false, true, 14},
          Probe{"missing_gate_up", false, true, true, 14},
          Probe{"qkv_compatible", true, false, false, 14, 1},
          Probe{"qkv_canonical", true, false, false, 14, 2},
          Probe{"qkv_mixed", true, false, false, 14, 3},
          Probe{"qkv_iq_profile0_t16", true, false, false, 14, 4},
          Probe{"qkv_iq_profile1_t16", true, false, false, 14, 5},
          Probe{"qkv_iq_profile0_t17", true, false, false, 14, 6},
          Probe{"qkv_iq_profile1_t17", true, false, false, 14, 7},
          Probe{"matrix_qkv_iq_t16", true, false, false, 14, 8},
          Probe{"matrix_qkv_iq_t17", true, false, false, 14, 9},
          Probe{"matrix_qkv_mixed", true, false, false, 14, 10},
          Probe{"matrix_qkv_narrow", true, false, false, 14, 11},
          Probe{"matrix", true, false, false, 14, 0, 1},
          Probe{"matrix_gate_up", true, true, false, 14, 0, 2}}) {
      SCOPED_TRACE(probe.name);
      std::ostringstream source;
      source << (probe.tail          ? qkv_declaration
                 : probe.qkv >= 8    ? matrix_qkv_declaration
                 : probe.matrix == 2 ? matrix_gate_up_declaration
                 : probe.matrix == 1 ? matrix_declaration
                 : probe.qkv         ? qkv_declaration
                 : probe.gate_up     ? gate_up_declaration
                 : probe.prepared    ? prepared_declaration
                                     : packed_declarations);
      for (const auto &format : FixtureFormats())
        source << "config.def @ggml.linear_" << format
               << "_q8_1_x4.token_capacity = "
               << (probe.tail || probe.matrix || probe.qkv >= 4 ? 17 : 1)
               << " : index\n"
               << "config.def @ggml.linear_" << format
               << "_q8_1_x4.output_capacity = " << (probe.tail ? 4096 : 256)
               << " : index\n";
      source
          << "config.def @ggml.quantize_q8_1_x4.group_capacity = "
          << (probe.tail ? 391 : 34) << " : index\n"
          << "command.def public @component.root() launch(%count: buffer, %input: buffer, %packed: buffer, %weights: buffer, %up: buffer, %output: buffer, %vweights: buffer, %koutput: buffer, %voutput: buffer) {\n"
          << "  %one = index.constant 1 : index\n"
          << "  %zero = index.constant 0 : index\n"
          << "  %origin = index.constant 0 : offset\n"
          << "  %fixed = scalar.constant -1 : i32\n"
          << "  %K = index.constant " << (probe.tail ? 2880 : 256)
          << " : index\n"
          << "  %N = index.constant 256 : index\n"
          << "  %tag = index.constant " << (probe.gate_up ? 12 : 8)
          << " : index\n"
          << "  %B = index.constant " << (probe.gate_up ? 36864 : 69632)
          << " : index\n"
          << "  %weight = buffer.view %weights[%origin] : buffer -> view<[%B]xi8>\n";
      if (probe.tail) {
        source
            << "  %rows = index.constant 17 : index\n"
            << "  %Q = index.constant 4096 : index\n"
            << "  %KV = index.constant 512 : index\n"
            << "  %qt = index.constant 6 : index\n"
            << "  %vt = index.constant 8 : index\n"
            << "  %QB = index.constant 8110080 : index\n"
            << "  %KB = index.constant 1013760 : index\n"
            << "  %VB = index.constant 1566720 : index\n"
            << "  %qw = buffer.view %weights[%origin] : buffer -> view<[%QB]xi8>\n"
            << "  %kw = buffer.view %up[%origin] : buffer -> view<[%KB]xi8>\n"
            << "  %vw = buffer.view %vweights[%origin] : buffer -> view<[%VB]xi8>\n"
            << "  template.apply<@llm.projection.policy_qkv>(%one,%rows,%K,%Q,%KV,%qt,%qt,%vt,%QB,%KB,%VB,%count,%input,%qw,%kw,%vw,%output,%koutput,%voutput) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%QB]xi8>,view<[%KB]xi8>,view<[%VB]xi8>,buffer,buffer,buffer)\n";
      } else if (probe.matrix) {
        source
            << "  %rows = index.constant 17 : index\n"
            << "  %mt = index.constant 12 : index\n"
            << "  %MB = index.constant 36864 : index\n"
            << "  %mw = buffer.view %weights[%origin] : buffer -> view<[%MB]xi8>\n";
        if (probe.matrix == 2) {
          source
              << "  %mu = buffer.view %up[%origin] : buffer -> view<[%MB]xi8>\n"
              << "  template.apply<@llm.projection.gated_matrix>(%rows, %K, %N, %mt, %mt, %MB, %MB, %count, %input, %mw, %mu, %output) : (index, index, index, index, index, index, index, buffer, buffer, view<[%MB]xi8>, view<[%MB]xi8>, buffer)\n";
        } else {
          source
              << "  template.apply<@llm.projection.matrix>(%rows, %K, %N, %mt, %MB, %count, %input, %mw, %output) : (index, index, index, index, index, buffer, buffer, view<[%MB]xi8>, buffer)\n";
        }
      } else if (probe.qkv >= 10) {
        const int kv = probe.qkv == 11 ? 32 : 256;
        source
            << "  %R = index.constant 17 : index\n"
            << "  %KV = index.constant " << kv << " : index\n"
            << "  %qt = index.constant 12 : index\n"
            << "  %kt = index.constant 13 : index\n"
            << "  %vt = index.constant 8 : index\n"
            << "  %QB = index.constant 36864 : index\n"
            << "  %KB = index.constant " << kv * 176 << " : index\n"
            << "  %VB = index.constant " << kv * 272 << " : index\n"
            << "  %qw = buffer.view %weights[%origin] : buffer -> view<[%QB]xi8>\n"
            << "  %kw = buffer.view %up[%origin] : buffer -> view<[%KB]xi8>\n"
            << "  %vw = buffer.view %vweights[%origin] : buffer -> view<[%VB]xi8>\n"
            << "  template.apply<@llm.projection.matrix_qkv>(%R,%K,%N,%KV,%qt,%kt,%vt,%QB,%KB,%VB,%count,%input,%qw,%kw,%vw,%output,%koutput,%voutput) : (index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%QB]xi8>,view<[%KB]xi8>,view<[%VB]xi8>,buffer,buffer,buffer)\n";
      } else if (probe.qkv) {
        const bool iq = probe.qkv >= 4;
        const bool canonical =
            probe.tail || probe.qkv == 2 || probe.qkv == 5 || probe.qkv == 7;
        const int qt = probe.qkv == 1 || iq ? 12 : 8;
        const int qb = qt == 12 ? 36864 : 69632;
        source
            << "  %profile = index.constant " << (canonical ? 1 : 0)
            << " : index\n"
            << "  %R = index.constant "
            << (probe.qkv == 6 || probe.qkv == 7 || probe.qkv == 9 ? 17
                : iq                                               ? 16
                                                                   : 1)
            << " : index\n"
            << "  %qt = index.constant " << qt << " : index\n"
            << "  %kt = index.constant " << (iq ? 23 : 12) << " : index\n"
            << "  %vt = index.constant 14 : index\n"
            << "  %QB = index.constant " << qb << " : index\n"
            << "  %KB = index.constant " << (iq ? 34816 : 36864) << " : index\n"
            << "  %VB = index.constant 53760 : index\n"
            << "  %qw = buffer.view %weights[%origin] : buffer -> view<[%QB]xi8>\n"
            << "  %kw = buffer.view %up[%origin] : buffer -> view<[%KB]xi8>\n"
            << "  %vw = buffer.view %vweights[%origin] : buffer -> view<[%VB]xi8>\n";
        if (probe.qkv >= 8)
          source
              << "  template.apply<@llm.projection.matrix_qkv>(%R, %K, %N, %N, %qt, %kt, %vt, %QB, %KB, %VB, %count, %input, %qw, %kw, %vw, %output, %koutput, %voutput) : (index, index, index, index, index, index, index, index, index, index, buffer, buffer, view<[%QB]xi8>, view<[%KB]xi8>, view<[%VB]xi8>, buffer, buffer, buffer)\n";
        else
          source
              << "  template.apply<@llm.projection.policy_qkv>(%profile, %R, %K, %N, %N, %qt, %kt, %vt, %QB, %KB, %VB, %count, %input, %qw, %kw, %vw, %output, %koutput, %voutput) : (index, index, index, index, index, index, index, index, index, index, index, buffer, buffer, view<[%QB]xi8>, view<[%KB]xi8>, view<[%VB]xi8>, buffer, buffer, buffer)\n";
      } else if (probe.gate_up) {
        source
            << "  %ut = index.constant " << probe.up_tag << " : index\n"
            << "  %UB = index.constant " << (probe.up_tag == 12 ? 36864 : 53760)
            << " : index\n"
            << "  %up_weight = buffer.view %up[%origin] : buffer -> view<[%UB]xi8>\n"
            << "  template.apply<@llm.ffn.swiglu_packed>(%one, %one, %one, %K, %N, %tag, %ut, %B, %UB, %zero, %fixed, %origin, %count, %packed, %weight, %up_weight, %output) : (index, index, index, index, index, index, index, index, index, index, i32, offset, buffer, buffer, view<[%B]xi8>, view<[%UB]xi8>, buffer)\n";
      } else if (probe.prepared) {
        source
            << "  template.apply<@llm.projection.policy_rows>(%zero, %one, %K, %N, %tag, %B, %count, %input, %weight, %output) : (index, index, index, index, index, index, buffer, buffer, view<[%B]xi8>, buffer)\n";
      } else {
        source
            << "  template.apply<@llm.projection.pack_input>(%one, %one, %one, %K, %zero, %fixed, %origin, %count, %input, %packed) : (index, index, index, index, index, i32, offset, buffer, buffer, buffer)\n"
            << "  template.apply<@llm.projection.project_packed>(%one, %tag, %one, %one, %K, %N, %B, %zero, %fixed, %origin, %count, %packed, %weight, %output) : (index, index, index, index, index, index, index, index, i32, offset, buffer, buffer, view<[%B]xi8>, buffer)\n";
      }
      source << "  command.return\n}\n";
      std::vector<std::string> products{packed, targets, wmma};
      if (!probe.omit_dependency && probe.prepared)
        products.push_back(prepared);
      if (!probe.omit_dependency && probe.gate_up)
        products.push_back(gate_up);
      if (probe.matrix || probe.qkv >= 8) {
        products.push_back(matrix);
        products.push_back(schedule);
        if (probe.matrix == 2)
          products.push_back(matrix_gate_up);
      }
      std::string error;
      loomc_module_t *raw_module = nullptr;
      ASSERT_TRUE(linker->Prepare(products, &setup_error)) << setup_error;
      bool internal_error = false;
      const bool succeeded =
          linker->Link(source.str(), products, {"component.root"}, &raw_module,
                       &error, &internal_error);
      ASSERT_FALSE(internal_error) << error;
      Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                         loomc_module_release);
      EXPECT_EQ(succeeded, !probe.omit_dependency) << error;
      if (!bytecode && succeeded && compared_products.insert(products).second) {
        auto alternate = products;
        constexpr std::string_view source_suffix = "_text.loom";
        for (auto &path : alternate) {
          if (path.size() >= source_suffix.size() &&
              path.compare(path.size() - source_suffix.size(),
                           source_suffix.size(), source_suffix) == 0)
            path.replace(path.size() - source_suffix.size(),
                         source_suffix.size(), ".loombc");
        }
        hrx::loom_port::testing::ExpectPreparedParity(
            *linker, source.str(), alternate, {"component.root"}, module.get());
      }
      if (succeeded && ((probe.qkv && probe.qkv < 10) || probe.tail)) {
        loomc_source_t *raw_printed = nullptr;
        status = loomc_module_serialize_text_to_source(
            module.get(), nullptr, loomc_allocator_system(), &raw_printed);
        ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
        Owner<loomc_source_t, loomc_source_release> printed(
            raw_printed, loomc_source_release);
        const auto bytes = loomc_source_contents(printed.get());
        const std::string text(reinterpret_cast<const char *>(bytes.data),
                               bytes.data_length);
        const auto count = [&](const std::string &needle) {
          size_t n = 0;
          for (size_t pos = 0;
               (pos = text.find(needle, pos)) != std::string::npos;
               pos += needle.size())
            ++n;
          return n;
        };
        const bool canonical =
            probe.tail || probe.qkv == 2 || probe.qkv == 5 || probe.qkv == 7;
        EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_qk_compat_f32["),
                  canonical || probe.qkv >= 8 ? 0u : 1u)
            << text;
        EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_counted_f32["),
                  (probe.qkv == 1 || probe.qkv == 9) ? 0u : 1u)
            << text;
        EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_f32["), 0u)
            << text;
        EXPECT_EQ(count("kernel.launch @llm.projection.prepare_f32_prefix["),
                  0u)
            << text;
        EXPECT_EQ(count("kernel.launch @llm.projection.pad_f32_rows["), 0u)
            << text;
        if (probe.tail) {
          EXPECT_EQ(count("kernel.launch @ggml_linear_q5_0_q8_1_x4["), 2u)
              << text;
          EXPECT_EQ(count("kernel.launch @ggml_linear_q8_0_q8_1_x4["), 1u)
              << text;
        }
        if (probe.qkv >= 4 && probe.qkv != 9)
          EXPECT_EQ(count("kernel.launch @ggml_linear_iq4_xs_q8_1_x4["), 1u)
              << text;
        if (probe.qkv >= 8) {
          EXPECT_EQ(
              count("kernel.launch @llm.projection.prepare_scaled_f16[") +
                  count(
                      "kernel.launch @llm.projection.prepare_scaled_f16_vector4["),
              probe.qkv == 9 ? 1u : 0u)
              << text;
          EXPECT_EQ(
              count("kernel.launch @llm.platform.regular_projection.codec12["),
              probe.qkv == 9 ? 1u : 0u)
              << text;
          EXPECT_EQ(
              count("kernel.launch @llm.platform.regular_projection.codec14["),
              probe.qkv == 9 ? 1u : 0u)
              << text;
        }
      }
      if (succeeded && probe.qkv >= 10) {
        loomc_source_t *raw_text = nullptr;
        status = loomc_module_serialize_text_to_source(
            module.get(), nullptr, loomc_allocator_system(), &raw_text);
        ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
        Owner<loomc_source_t, loomc_source_release> printed(
            raw_text, loomc_source_release);
        const auto bytes = loomc_source_contents(printed.get());
        const std::string text(reinterpret_cast<const char *>(bytes.data),
                               bytes.data_length);
        const auto count = [&](const std::string &needle) {
          size_t n = 0;
          for (size_t pos = 0;
               (pos = text.find(needle, pos)) != std::string::npos;
               pos += needle.size())
            ++n;
          return n;
        };
        EXPECT_EQ(
            count("kernel.launch @llm.projection.prepare_scaled_f16[") +
                count(
                    "kernel.launch @llm.projection.prepare_scaled_f16_vector4["),
            1u)
            << text;
        EXPECT_EQ(count("kernel.launch @llm.platform.regular_projection.codec"),
                  3u)
            << text;
        EXPECT_EQ(count("kernel.launch @ggml_quantize_q8_1_x4_counted_f32["),
                  0u)
            << text;
      }
      if (probe.omit_dependency) {
        EXPECT_EQ(raw_module, nullptr);
        EXPECT_NE(error.find(probe.prepared ? "policy_rows" : "swiglu_packed"),
                  std::string::npos)
            << error;
      }
    }
  }
}
INSTANTIATE_TEST_SUITE_P(Forms, ProjectionComponents, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool> &info) {
                           return info.param ? "Bytecode" : "Source";
                         });
} // namespace
