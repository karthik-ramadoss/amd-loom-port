// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/linked_config_test_support.h"

#include "lib/loom_port/configuration.h"
#include <cmath>
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "lib/loom_port/testing/qwen2_fixture.h"
#include "loomc/artifact.h"
#include "loomc/compile.h"
#include "loomc/context.h"
#include "loomc/interop.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loomc/module.h"
#include "loomc/module_config.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd/program.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <set>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

namespace loom_port_linked_config {
using namespace hrx::loom_port;

::testing::AssertionResult Ok(loomc_status_t status) {
  auto m = loomc_status_message(status);
  std::string message(m.data ? m.data : "", m.size);
  const bool ok = loomc_status_is_ok(status);
  loomc_status_free(status);
  return ok ? ::testing::AssertionSuccess()
            : ::testing::AssertionFailure() << message;
}
std::string Diagnostics(loomc_result_t *result) {
  std::string text;
  for (size_t i = 0; result && i < loomc_result_diagnostic_count(result); ++i) {
    const auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->message.data, d->message.size).append("\n");
  }
  return text;
}
std::string Read(const fs::path &path) {
  std::ifstream stream(path);
  EXPECT_TRUE(stream) << path;
  return {std::istreambuf_iterator<char>(stream), {}};
}

bool LinkConfiguredProductsWithMma(
    loomc_context_t *context, loomc_workspace_t *workspace,
    const std::string &configuration,
    const std::vector<std::string> &product_paths,
    const std::vector<const char *> &roots, bool normalize_numerical,
    loomc_module_t **out, std::string *error, bool *resources_unavailable,
    bool *internal_error, const hrx::loom::LateConfiguration &late,
    loomc_module_t *first_product) {
  auto complete = product_paths;
  for (const auto &path : product_paths) {
    const auto marker = path.rfind("/lib/");
    if (marker == std::string::npos)
      continue;
    const auto provider =
        path.substr(0, marker) + "/lib/platforms/amdgpu/gfx11/wmma_abi.loom";
    if (std::find(complete.begin(), complete.end(), provider) == complete.end())
      complete.push_back(provider);
    break;
  }
  return hrx::loom_port::LinkConfiguredProducts(
      context, workspace, configuration, complete, roots, normalize_numerical,
      out, error, resources_unavailable, internal_error, late, first_product);
}
// Shared synthetic H64 geometry; real checkpoint answers remain separate.
bool Qwen2H64Facts(hrx::model::ModelDescriptor *facts, std::string *error) {
  auto catalog = hrx::loom_port::testing::qwen2::Catalog(1536, 1, 8960);
  for (auto &metadata : catalog.metadata) {
    if (metadata.key == "qwen2.embedding_length")
      metadata.scalar = uint64_t{896};
    if (metadata.key == "qwen2.attention.head_count")
      metadata.scalar = uint64_t{14};
  }
  uint64_t offset = 4096;
  for (auto &tensor : catalog.tensors) {
    for (auto &extent : tensor.normalized_extents)
      if (extent == 1536)
        extent = 896;
    if (tensor.name.find("attn_k.") != std::string::npos ||
        tensor.name.find("attn_v.") != std::string::npos)
      tensor.normalized_extents[tensor.rank == 2 ? 1 : 0] = 128;
    if (tensor.rank == 2)
      tensor.storage_type = 1;
    if (!hrx::model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.rank == 2 ? tensor.normalized_extents[1] : 1,
            &tensor.byte_size)) {
      *error = "invalid synthetic H64 tensor extent";
      return false;
    }
    tensor.absolute_offset = offset;
    offset += (tensor.byte_size + 31) / 32 * 32;
  }
  return hrx::model::LoadModelDescriptor(catalog, facts, error);
}

void LinkedConfigTest::SetUp() {
  ASSERT_NE(std::getenv("TEST_SRCDIR"), nullptr);
  ASSERT_NE(std::getenv("TEST_WORKSPACE"), nullptr);
  root = fs::path(std::getenv("TEST_SRCDIR")) / std::getenv("TEST_WORKSPACE");
  loomc_target_environment_t *e = nullptr;
  ASSERT_TRUE(
      Ok(loomc_target_environment_create_amdgpu(loomc_allocator_system(), &e)));
  environment.reset(e);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.structure_size = sizeof(target);
  target.target_environment = e;
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *c = nullptr;
  ASSERT_TRUE(Ok(loomc_context_create(&options, loomc_allocator_system(), &c)));
  context.reset(c);
  loomc_workspace_t *w = nullptr;
  ASSERT_TRUE(
      Ok(loomc_workspace_create(nullptr, loomc_allocator_system(), &w)));
  workspace.reset(w);
}

std::string LinkedConfigTest::Product(const std::string &relative) {
  if (const auto *baseline = std::getenv("LOOM_PORT_LINKED_CONFIG_BASELINE"))
    return (fs::path(baseline) / relative).string();
  return (root / relative).string();
}

std::string LinkedConfigTest::Fragment(const char *directory,
                                       const char *name) {
  return Product(std::string(directory) + "/" + name +
                 (Bytecode() ? ".loombc" : "_text.loom"));
}

std::string LinkedConfigTest::SaveVariant(const std::string &text,
                                          const std::string &name) {
  const auto path = fs::path(std::getenv("TEST_TMPDIR")) /
                    (name + (Bytecode() ? ".loombc" : ".loom"));
  loomc_source_options_t options{};
  options.format = LOOMC_SOURCE_FORMAT_TEXT;
  options.storage = LOOMC_SOURCE_STORAGE_COPY;
  options.contents = loomc_make_byte_span(text.data(), text.size());
  loomc_source_t *s = nullptr;
  EXPECT_TRUE(Ok(loomc_source_create(&options, loomc_allocator_system(), &s)));
  Owner<loomc_source_t, loomc_source_release> source(s, loomc_source_release);
  loomc_module_t *m = nullptr;
  loomc_result_t *r = nullptr;
  const auto status = loomc_module_deserialize_from_source(
      context.get(), workspace.get(), s, nullptr, loomc_allocator_system(), &m,
      &r);
  Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
  Owner<loomc_module_t, loomc_module_release> module(m, loomc_module_release);
  const auto parsed_ok = Ok(status);
  parse_error = Diagnostics(r);
  if (!parsed_ok || !r || !loomc_result_succeeded(r)) {
    std::fprintf(stderr, "VARIANT_PARSE %s: %s\n", name.c_str(),
                 parse_error.c_str());
    return {}; // Invalid typed definitions may fail before native linking.
  }
  loomc_module_serialize_options_t serialize{};
  serialize.format =
      Bytecode() ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
  EXPECT_TRUE(Ok(loomc_module_serialize_to_path(
      m, &serialize, loomc_make_cstring_view(path.c_str()),
      loomc_allocator_system())));
  return path.string();
}

Module LinkedConfigTest::Link(const std::string &source,
                              const std::vector<std::string> &products,
                              bool expected, const char *expected_error) {
  loomc_module_t *module = nullptr;
  std::string error;
  auto complete_products = products;
  complete_products.push_back(
      Product("lib/platforms/amdgpu/gfx11/wmma_abi.loom"));
  const bool success = LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), source, complete_products, {"proof.root"},
      true, &module, &error);
  EXPECT_EQ(success, expected) << error;
  if (!expected) {
    EXPECT_EQ(module, nullptr);
    EXPECT_FALSE(error.empty());
    if (expected_error)
      EXPECT_NE(error.find(expected_error), std::string::npos) << error;
  }
  return Module(module, loomc_module_release);
}

std::string LinkedConfigTest::Text(loomc_module_t *module) {
  loomc_source_t *s = nullptr;
  EXPECT_TRUE(Ok(loomc_module_serialize_text_to_source(
      module, nullptr, loomc_allocator_system(), &s)));
  Owner<loomc_source_t, loomc_source_release> source(s, loomc_source_release);
  const auto bytes = loomc_source_contents(s);
  return {reinterpret_cast<const char *>(bytes.data), bytes.data_length};
}

void LinkedConfigTest::CheckArchitectureCaller(loomc_module_t *module,
                                               const std::string &root,
                                               bool ffn) {
  loomc_module_interop_view_t view{};
  loomc_result_t *r = nullptr;
  ASSERT_TRUE(Ok(loomc_module_get_interop_view(module, loomc_allocator_system(),
                                               &view, &r)));
  Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
  ASSERT_TRUE(r && loomc_result_succeeded(r)) << Diagnostics(r);
  const auto constant = [&](loom_value_id_t value) -> int64_t {
    const auto *op = loom_value_def_op(loom_module_value(view.module, value));
    EXPECT_TRUE(op && loom_index_constant_isa(op));
    return op && loom_index_constant_isa(op) ? loom_index_constant_value(op).i64
                                             : -1;
  };
  const auto allocation = [&](loom_value_id_t value) -> int64_t {
    const auto *op = loom_value_def_op(loom_module_value(view.module, value));
    EXPECT_TRUE(op && loom_buffer_alloca_isa(op));
    return op && loom_buffer_alloca_isa(op)
               ? constant(loom_buffer_alloca_byte_length(op))
               : -1;
  };
  std::vector<std::vector<int64_t>> prepared, selected;
  size_t fused_preparations = 0;
  size_t logical_residual_stores = 0;
  size_t separate_residual_adds = 0;
  loom_value_id_t residual = {};
  bool found = false;
  std::function<void(const loom_region_t *)> walk = [&](const loom_region_t
                                                            *region) {
    for (size_t b = 0; b < region->block_count; ++b)
      for (const auto *op = region->blocks[b]->first_op; op; op = op->next_op) {
        if (loom_kernel_launch_isa(op)) {
          const auto name_view = loom_string_table_get(
              &view.module->strings,
              view.module->symbols
                  .entries[loom_kernel_launch_callee(op).symbol_id]
                  .name_id);
          const std::string name(name_view.data, name_view.size);
          const bool regular =
              name == "llm.platform.regular_projection.codec12" ||
              name == "llm.platform.regular_projection.codec14";
          if (regular) {
            const auto workloads = loom_kernel_launch_workloads(op);
            const auto args = loom_kernel_launch_arguments(op);
            ASSERT_EQ(workloads.count, 2u) << name;
            ASSERT_EQ(args.count, 9u) << name;
            EXPECT_EQ(constant(args.values[0]), 17);
            const int64_t rows = constant(args.values[1]);
            const int64_t width = constant(args.values[2]);
            const int64_t columns = constant(args.values[3]);
            EXPECT_EQ(constant(workloads.values[0]), rows);
            EXPECT_EQ(constant(workloads.values[1]), columns);
            EXPECT_EQ(allocation(args.values[8]), rows * columns * 4);
            selected.push_back({rows, width, columns});
          }
          if (name == "llm.platform.q4k_scaled_f16_add_logical_residual" ||
              name == "llm.platform.q6k_scaled_f16_add_logical_residual") {
            EXPECT_EQ(name,
                      ffn ? "llm.platform.q6k_scaled_f16_add_logical_residual"
                          : "llm.platform.q4k_scaled_f16_add_logical_residual");
            const auto workloads = loom_kernel_launch_workloads(op);
            const auto args = loom_kernel_launch_arguments(op);
            ASSERT_EQ(workloads.count, 4u) << name;
            ASSERT_EQ(args.count, 9u) << name;
            for (size_t i = 0; i < workloads.count; ++i)
              EXPECT_EQ(constant(workloads.values[i]),
                        constant(args.values[i]));
            EXPECT_EQ(constant(args.values[0]), 17);
            const int64_t rows = constant(args.values[1]);
            const int64_t width = constant(args.values[2]);
            const int64_t columns = constant(args.values[3]);
            EXPECT_EQ(allocation(args.values[5]), rows * width * 2);
            EXPECT_EQ(allocation(args.values[6]), rows * 8);
            EXPECT_EQ(args.values[8], residual);
            selected.push_back({rows, width, columns});
            ++logical_residual_stores;
          }
          separate_residual_adds += name == "llm.decoder.residual";
          const bool prep = name == "llm.projection.prepare_scaled_f16";
          if (name == "llm.platform.paired_projection") {
            const auto workloads = loom_kernel_launch_workloads(op);
            const auto args = loom_kernel_launch_arguments(op);
            ASSERT_EQ(workloads.count, 6u);
            ASSERT_EQ(args.count, 12u);
            EXPECT_EQ(constant(args.values[0]), 12);
            EXPECT_EQ(constant(args.values[1]), 12);
            EXPECT_EQ(constant(args.values[2]), 17);
            const int64_t rows = constant(args.values[3]);
            const int64_t width = constant(args.values[4]);
            const int64_t columns = constant(args.values[5]);
            for (size_t i = 0; i < workloads.count; ++i)
              EXPECT_EQ(constant(workloads.values[i]),
                        constant(args.values[i]));
            EXPECT_EQ(allocation(args.values[11]), rows * columns * 4);
            selected.push_back({rows, width, columns});
          }
          const bool fused_prep = name == "llm.projection.rmsnorm_scaled_f16";
          const bool store = name == "llm.platform.q4k_scaled_f16_store" ||
                             name == "llm.platform.q6k_scaled_f16_store";
          const bool gated = name == "llm.platform.q4k_scaled_f16_swiglu";
          if (prep || fused_prep || store || gated) {
            const auto workloads = loom_kernel_launch_workloads(op);
            ASSERT_EQ(workloads.count, 3u) << name;
            std::vector<int64_t> shape;
            for (size_t i = 0; i < workloads.count; ++i)
              shape.push_back(constant(workloads.values[i]));
            const auto args = loom_kernel_launch_arguments(op);
            ASSERT_EQ(args.count, fused_prep ? 10u : gated ? 9u : 8u) << name;
            if (prep || fused_prep) {
              prepared.push_back(shape);
              fused_preparations += fused_prep;
              const size_t scales = fused_prep ? 8u : 6u;
              EXPECT_EQ(allocation(args.values[scales]), shape[1] * 8);
              EXPECT_EQ(allocation(args.values[scales + 1]),
                        shape[1] * shape[2] * 2);
              for (size_t i = 0; i < 3; ++i)
                EXPECT_EQ(constant(args.values[i]), shape[i]);
            } else {
              selected.push_back(shape);
              EXPECT_EQ(allocation(args.values[args.count - 1]),
                        shape[0] * shape[2] * 4);
              for (size_t i = 0; i < 3; ++i)
                EXPECT_EQ(constant(args.values[i]), shape[i]);
            }
          }
        }
        for (size_t i = 0; i < op->region_count; ++i)
          walk(loom_op_regions(op)[i]);
      }
  };
  for (size_t i = 0; i < view.module->symbols.count; ++i) {
    const auto &symbol = view.module->symbols.entries[i];
    const auto name =
        loom_string_table_get(&view.module->strings, symbol.name_id);
    if (std::string(name.data, name.size) == root) {
      ASSERT_TRUE(loom_command_def_isa(symbol.defining_op));
      found = true;
      const auto *body = loom_command_def_body(symbol.defining_op);
      const auto *entry = loom_region_const_entry_block(body);
      ASSERT_EQ(entry->arg_count, 5u);
      residual = loom_block_arg_id(entry, 1);
      walk(body);
    }
  }
  ASSERT_TRUE(found) << root;
  EXPECT_EQ(fused_preparations, ffn ? 1u : 0u);
  EXPECT_EQ(logical_residual_stores, 1u);
  EXPECT_EQ(separate_residual_adds, 0u);
  // Shapes come from the existing Qwen3ModelFacts fixture, while every
  // allocation/launch above is in the actual maintained architecture caller.
  EXPECT_EQ(prepared, (std::vector<std::vector<int64_t>>{
                          {17, 64, 1024}, {17, 64, ffn ? 3072 : 2048}}));
  EXPECT_EQ(selected,
            ffn ? (std::vector<std::vector<int64_t>>{{64, 1024, 3072},
                                                     {64, 3072, 1024}})
                : (std::vector<std::vector<int64_t>>{{64, 1024, 2048},
                                                     {64, 1024, 1024},
                                                     {64, 1024, 1024},
                                                     {64, 2048, 1024}}));
}

int64_t LinkedConfigTest::FirstAllocation(loomc_module_t *module) {
  loomc_module_interop_view_t view{};
  loomc_result_t *r = nullptr;
  EXPECT_TRUE(Ok(loomc_module_get_interop_view(module, loomc_allocator_system(),
                                               &view, &r)));
  Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
  EXPECT_TRUE(r && loomc_result_succeeded(r)) << Diagnostics(r);
  for (size_t i = 0; i < view.module->symbols.count; ++i) {
    const auto &symbol = view.module->symbols.entries[i];
    const auto name =
        loom_string_table_get(&view.module->strings, symbol.name_id);
    if (std::string(name.data, name.size) != "proof.root")
      continue;
    const auto *block = loom_region_const_entry_block(
        loom_command_def_body(symbol.defining_op));
    for (auto *op = block->first_op; op; op = op->next_op) {
      if (!loom_buffer_alloca_isa(op))
        continue;
      const auto value = loom_buffer_alloca_byte_length(op);
      const auto *constant =
          loom_value_def_op(loom_module_value(view.module, value));
      EXPECT_TRUE(constant && loom_index_constant_isa(constant));
      if (!constant || !loom_index_constant_isa(constant))
        return -1;
      return loom_index_constant_value(constant).i64;
    }
  }
  ADD_FAILURE() << "Missing actual root allocation";
  return -1;
}

std::string LinkedConfigTest::MatrixRoot(int rows, int columns, int width,
                                         int tag, bool residual) {
  const auto *projection = residual ? "matrix_add_residual" : "matrix";
  uint64_t weight_bytes = 0;
  hrx::model::EncodedTensorByteSize(tag, width, columns, &weight_bytes);
  std::ostringstream s;
  for (const auto *format :
       {"q4k", "q5k", "q6k", "q8_0", "q5_0", "q4_0", "q4_1", "iq4_xs", "iq4_nl",
        "iq3_s", "q5_1", "iq2_s", "q3k", "q1_0"})
    s << "config.def @ggml.linear_" << format
      << "_q8_1_x4.token_capacity = 512 : index\n"
      << "config.def @ggml.linear_" << format
      << "_q8_1_x4.output_capacity = 256 : index\n";
  s << "config.def @ggml.quantize_q8_1_x4.group_capacity = 1024 : index\n"
    << "func.decl pure @llm.projection.matrix_output_rows(%rows:index)->(index)\n"
    << "template.decl @llm.projection." << projection
    << "(%T:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
    << "command.def public @proof.root() launch(%count:buffer,%input:buffer,%weight:buffer) {\n"
    << "%T = index.constant " << rows << " : index\n"
    << "%K = index.constant " << width << " : index\n%N = index.constant "
    << columns << " : index\n%tag = index.constant " << tag
    << " : index\n%B = index.constant " << weight_bytes << " : index\n"
    << "%origin = index.constant 0 : offset\n%word = index.constant 4 : offset\n"
    << "%P = func.call pure @llm.projection.matrix_output_rows(%T):(index)->(index)\n"
    << "%elements = index.mul %P, %N : index\n"
    << "%bytes = index.scale %elements,%word : index,offset -> offset\n"
    << "%output = buffer.alloca<global> align(256) %bytes : buffer\n"
    << "%w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>\n"
    << "template.apply<@llm.projection." << projection
    << ">(%T,%K,%N,%tag,%B,%count,%input,%w,%output):(index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)\n"
    << "command.return\n}\n";
  return s.str();
}

std::vector<std::string>
LinkedConfigTest::MatrixProducts(const std::string &variant) {
  return {
      Fragment("lib/programs/projection", "packed"),
      Fragment("lib/programs/projection", "prepared_rows"),
      Fragment("lib/programs/projection", "matrix"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
      variant.empty()
          ? Product(
                "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")
          : variant};
}

std::string LinkedConfigTest::MatrixVariant(const std::string &config) {
  // Mutate only the fact in the actual merged product, retaining all leaf
  // definitions and native-MERGE declaration coalescing.
  auto text = Read(
      root / "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
  const auto begin =
      text.find(std::string("config.def @") + kAlignment + " = ");
  EXPECT_NE(begin, std::string::npos);
  if (begin == std::string::npos)
    return {};
  const auto end = text.find('\n', begin);
  text.replace(begin, end - begin, config);
  return SaveVariant(text, "matrix-variant");
}

std::string LinkedConfigTest::DecodeRowsVariant() {
  auto text = Read(
      root / "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
  const std::string name = "llm.platform.projection.decode_rows_enabled";
  const auto begin = text.find(std::string("config.def @") + name + " = ");
  EXPECT_NE(begin, std::string::npos);
  if (begin == std::string::npos)
    return {};
  const auto end = text.find('\n', begin);
  text.replace(begin, end - begin,
               std::string("config.def @") + name +
                   " = 1 : %enabled: index where [range(%enabled, 0, 1)]");
  return SaveVariant(text, "decode-rows-variant");
}

std::string
LinkedConfigTest::MatrixContractVariant(const std::string &definition) {
  auto text = Read(
      root / "lib/platforms/amdgpu/gfx11/projection/implementation_text.loom");
  const auto begin = text.find(
      "template.def<@llm.platform.projection.scaled_f16.output_contract>");
  EXPECT_NE(begin, std::string::npos);
  if (begin == std::string::npos)
    return {};
  const auto end = text.find('}', begin);
  EXPECT_NE(end, std::string::npos);
  if (end == std::string::npos)
    return {};
  text.replace(begin, end + 1 - begin, definition);
  return SaveVariant(text, "matrix-contract-variant");
}

std::string LinkedConfigTest::MatrixCompositionRoot(int rows, bool gated,
                                                    bool mixed_fallback) {
  auto source = MatrixRoot(rows);
  source.resize(
      source.find("func.decl pure @llm.projection.matrix_output_rows"));
  std::ostringstream s;
  s << source;
  const std::string qkv = mixed_fallback ? "matrix_qkv_fallback" : "matrix_qkv";
  if (gated)
    s << "template.decl @llm.projection.gated_matrix(%T:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n";
  else
    s << "template.decl @llm.projection." << qkv
      << "(%T:index,%K:index,%Q:index,%KV:index,%qt:index,%kt:index,%vt:index,%QB:index,%KB:index,%VB:index,%count:buffer,%input:buffer,%qw:view<[%QB]xi8>,%kw:view<[%KB]xi8>,%vw:view<[%VB]xi8>,%q:buffer,%k:buffer,%v:buffer)\n";
  s << "command.def public @proof.root() launch(%count:buffer,%input:buffer,%weight:buffer,%q:buffer,%k:buffer,%v:buffer) {\n"
    << "%T = index.constant " << rows << " : index\n"
    << "%K = index.constant 256 : index\n%N = index.constant 256 : index\n"
    << "%tag = index.constant 12 : index\n%B = index.constant 36864 : index\n"
    << "%origin = index.constant 0 : offset\n"
    << "%w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>\n";
  if (gated)
    s << "template.apply<@llm.projection.gated_matrix>(%T,%K,%N,%tag,%tag,%B,%B,%count,%input,%w,%w,%q):(index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,buffer)\n";
  else if (mixed_fallback)
    s << "%tag_k = index.constant 13 : index\n%tag_v = index.constant 8 : index\n"
      << "%KB = index.constant 45056 : index\n%VB = index.constant 69632 : index\n"
      << "%wk = buffer.view %weight[%origin] : buffer -> view<[%KB]xi8>\n"
      << "%wv = buffer.view %weight[%origin] : buffer -> view<[%VB]xi8>\n"
      << "template.apply<@llm.projection.matrix_qkv_fallback>(%T,%K,%N,%N,%tag,%tag_k,%tag_v,%B,%KB,%VB,%count,%input,%w,%wk,%wv,%q,%k,%v):(index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%KB]xi8>,view<[%VB]xi8>,buffer,buffer,buffer)\n";
  else
    s << "template.apply<@llm.projection.matrix_qkv>(%T,%K,%N,%N,%tag,%tag,%tag,%B,%B,%B,%count,%input,%w,%w,%w,%q,%k,%v):(index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,view<[%B]xi8>,buffer,buffer,buffer)\n";
  s << "command.return\n}\n";
  return s.str();
}

std::string LinkedConfigTest::H128Root(int rows, int qh, int kh, int capacity,
                                       int pool, bool native_or_scalar,
                                       const char *scale) {
  std::ostringstream s;
  s << "template.decl @llm.decoder.attend_h128(%R:index,%Q:index,%K:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)\n"
    << "command.def public @proof.root() launch(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer) {\n"
    << "%R = index.constant " << rows << " : index\n"
    << "%Q = index.constant " << qh << " : index\n"
    << "%K = index.constant " << kh << " : index\n"
    << "%layer = index.constant 1 : index\n%layers = index.constant 2 : index\n"
    << "%C = index.constant " << capacity << " : index\n%P = index.constant "
    << pool << " : index\n"
    << "%scale = scalar.constant " << scale << " : f32\n"
    << "%cb = index.constant 1284 : offset\n%co = index.constant 12 : offset\n%mo = index.constant 2048 : offset\n"
    << "template.apply<@llm.decoder.attend_h128>(%R,%Q,%K,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out):(index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
    << "command.return\n}\n";
  auto text = s.str();
  if (native_or_scalar) {
    const std::string old_symbol = "@llm.decoder.attend_h128";
    const std::string new_symbol = "@llm.attention.decode_native_or_scalar";
    for (size_t at = 0; (at = text.find(old_symbol, at)) != std::string::npos;)
      text.replace(at, old_symbol.size(), new_symbol);
    text.insert(text.find("(%R:index") + 1, "%H:index,");
    text.insert(text.find("%R = index.constant"),
                "%H = index.constant 128 : index\n");
    text.insert(text.find(">(%R,") + 2, "%H,");
    text.insert(text.find("):(index") + 3, "index,");
  }
  return text;
}

std::string LinkedConfigTest::H64Root(int rows, int qh, int kh, int capacity,
                                      int pool, bool native_or_scalar) {
  auto text = H128Root(rows, qh, kh, capacity, pool);
  const std::string old = "attend_h128";
  for (size_t at = 0; (at = text.find(old, at)) != std::string::npos;)
    text.replace(at, old.size(), "attend_h64");
  const auto scale = text.find("0.088388346135616302");
  EXPECT_NE(scale, std::string::npos);
  if (scale != std::string::npos)
    text.replace(scale, std::string("0.088388346135616302").size(), "0.125");
  if (native_or_scalar) {
    const std::string old_symbol = "@llm.decoder.attend_h64";
    const std::string new_symbol = "@llm.attention.decode_native_or_scalar";
    for (size_t at = 0; (at = text.find(old_symbol, at)) != std::string::npos;)
      text.replace(at, old_symbol.size(), new_symbol);
    const auto declaration = text.find("(%R:index");
    text.insert(declaration + 1, "%H:index,");
    const auto body = text.find("%R = index.constant");
    text.insert(body, "%H = index.constant 64 : index\n");
    const auto call = text.find(">(%R,");
    text.insert(call + 2, "%H,");
    const auto types = text.find("):(index");
    text.insert(types + 3, "index,");
  }
  return text;
}

std::vector<std::string> LinkedConfigTest::H128Products(bool selected) {
  std::vector<std::string> products{
      Fragment("lib/architectures/qwen3", "implementation"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc")};
  if (selected) {
    // Canonical platform composition provides the common descriptor once.
    products.push_back(Product(
        "lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc"));
    products.push_back(Fragment("lib/platforms/amdgpu/gfx11",
                                "attention_h128_implementation"));
  }
  return products;
}

std::string LinkedConfigTest::AttentionRoot(int rows, bool spans) {
  ConfigurationFacts facts;
  std::string error;
  EXPECT_TRUE(DeriveConfiguration(hrx::loom_port::testing::QwenModelFacts(),
                                  "fixture", {uint64_t(rows), 512}, &facts,
                                  &error))
      << error;
  std::ostringstream s;
  s << facts.source;
  if (spans)
    s << "kernel.decl @qwen38_attention_spans_f16_wmma(%T:index,%S:index) launch(%epoch:buffer,%rows:buffer,%origin:offset,%query:buffer,%gate:buffer,%state:buffer,%output:buffer)\n";
  else
    s << "kernel.decl @qwen38_attention_prefill_f16_wmma(%T:index) launch(%control:buffer,%query:buffer,%gate:buffer,%key:buffer,%value:buffer,%output:buffer)\n";
  s << "command.def public @proof.root() launch(%a:buffer,%b:buffer,%c:buffer,%d:buffer,%e:buffer,%f:buffer) {\n"
    << "%T = index.constant " << rows << " : index\n";
  if (spans)
    s << "%S = index.constant 1 : index\n%origin = index.constant 0 : offset\n"
      << "kernel.launch @qwen38_attention_spans_f16_wmma[%T,%S](%a,%b,%origin,%c,%d,%e,%f):[index,index](buffer,buffer,offset,buffer,buffer,buffer,buffer)\n";
  else
    s << "kernel.launch @qwen38_attention_prefill_f16_wmma[%T](%a,%b,%c,%d,%e,%f):[index](buffer,buffer,buffer,buffer,buffer,buffer)\n";
  s << "command.return\n}\n";
  return s.str();
}

std::vector<std::string>
LinkedConfigTest::AttentionProducts(const std::string &variant) {
  return {
      Fragment("lib/architectures/qwen35", "implementation"),
      Product("lib/platforms/amdgpu/gfx11/projection/implementation.loombc"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
      variant.empty()
          ? Product(
                "lib/platforms/amdgpu/gfx11/attention_h256_implementation.loombc")
          : variant};
}

std::string LinkedConfigTest::AttentionVariant(const std::string &config) {
  return SaveVariant(
      config + "\n" +
          Read(root /
               "lib/platforms/amdgpu/gfx11/attention_h256_schedule.loom"),
      "attention-variant");
}

void LinkedConfigTest::CheckExecutionRows(loomc_module_t *module,
                                          int64_t rows) {
  loomc_module_interop_view_t view{};
  loomc_result_t *raw = nullptr;
  ASSERT_TRUE(Ok(loomc_module_get_interop_view(module, loomc_allocator_system(),
                                               &view, &raw)));
  Owner<loomc_result_t, loomc_result_release> result(raw, loomc_result_release);
  ASSERT_TRUE(raw && loomc_result_succeeded(raw)) << Diagnostics(raw);
  size_t embeddings = 0;
  std::function<void(const loom_region_t *)> walk =
      [&](const loom_region_t *region) {
        for (size_t b = 0; b < region->block_count; ++b)
          for (const auto *op = region->blocks[b]->first_op; op;
               op = op->next_op) {
            if (loom_kernel_launch_isa(op)) {
              const auto symbol = loom_kernel_launch_callee(op).symbol_id;
              const auto name = loom_string_table_get(
                  &view.module->strings,
                  view.module->symbols.entries[symbol].name_id);
              if (std::set<std::string>{"llm.embedding.ordinary_f32_kernel",
                                        "llm.token_embedding_epoch_f32",
                                        "gemma3_token_embedding_epoch_q8_f32"}
                      .count(std::string(name.data, name.size))) {
                const auto workloads = loom_kernel_launch_workloads(op);
                ASSERT_EQ(workloads.count, 1u);
                const auto *value = loom_value_def_op(
                    loom_module_value(view.module, workloads.values[0]));
                ASSERT_TRUE(value && loom_index_constant_isa(value));
                EXPECT_EQ(loom_index_constant_value(value).i64, rows);
                ++embeddings;
              }
            }
            for (size_t i = 0; i < op->region_count; ++i)
              walk(loom_op_regions(op)[i]);
          }
      };
  for (size_t i = 0; i < view.module->symbols.count; ++i) {
    const auto *op = view.module->symbols.entries[i].defining_op;
    if (op && loom_command_def_isa(op))
      walk(loom_command_def_body(op));
  }
  EXPECT_GT(embeddings, 0u);
}

void LinkedConfigTest::Observe(loomc_module_t *module, const std::string &name,
                               bool compile,
                               const std::vector<uint32_t> &expected_grid,
                               const std::string &root_name, bool export_proof,
                               bool counted_projection,
                               const char *target_selector) {
  const char *directory =
      export_proof ? std::getenv("LOOM_PORT_LINKED_CONFIG_PROOF_DIR") : nullptr;
  const auto output = directory ? fs::path(directory) /
                                      (name + (Bytecode() ? "-bc" : "-source"))
                                : fs::path();
  if (directory) {
    fs::create_directories(output);
    for (const auto format :
         {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
      loomc_module_serialize_options_t options{};
      options.format = format;
      const auto path =
          output / (format == LOOMC_SOURCE_FORMAT_TEXT ? "module.loom"
                                                       : "module.loombc");
      ASSERT_TRUE(Ok(loomc_module_serialize_to_path(
          module, &options, loomc_make_cstring_view(path.c_str()),
          loomc_allocator_system())));
    }
  }
  // Compile the reloaded final product, not merely its in-memory precursor.
  loomc_module_serialize_options_t roundtrip_options{};
  roundtrip_options.format =
      Bytecode() ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
  loomc_source_t *roundtrip_source = nullptr;
  ASSERT_TRUE(Ok(loomc_module_serialize_to_source(module, &roundtrip_options,
                                                  loomc_allocator_system(),
                                                  &roundtrip_source)));
  Owner<loomc_source_t, loomc_source_release> retained(roundtrip_source,
                                                       loomc_source_release);
  loomc_module_t *roundtrip_module = nullptr;
  loomc_result_t *roundtrip_result = nullptr;
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
      context.get(), workspace.get(), roundtrip_source, nullptr,
      loomc_allocator_system(), &roundtrip_module, &roundtrip_result)));
  Module reloaded(roundtrip_module, loomc_module_release);
  Owner<loomc_result_t, loomc_result_release> reloaded_result(
      roundtrip_result, loomc_result_release);
  ASSERT_TRUE(roundtrip_result && loomc_result_succeeded(roundtrip_result))
      << Diagnostics(roundtrip_result);
  module = reloaded.get();
  if (root_name.rfind("validated.qwen3.", 0) == 0)
    CheckArchitectureCaller(module, root_name,
                            root_name == "validated.qwen3.ffn0");
  const auto text = Text(module);
  EXPECT_EQ(text.find("config.get @llm.platform."), std::string::npos);
  loomc_target_profile_t *p = nullptr;
  ASSERT_TRUE(Ok(loomc_target_profile_select(
      environment.get(), loomc_make_cstring_view(target_selector),
      loomc_allocator_system(), &p)));
  Owner<loomc_target_profile_t, loomc_target_profile_release> profile(
      p, loomc_target_profile_release);
  const auto symbol = loomc_make_cstring_view(root_name.c_str());
  std::vector<loomc_request_t *> raw_requests;
  loomc_cmd_program_module_options_t options{};
  options.root_symbols = &symbol;
  options.root_symbol_count = 1;
  options.target_profile = p;
  options.artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_TARGET_LISTING;
  options.request_sink.publish = [](void *user, loomc_request_t *request) {
    static_cast<std::vector<loomc_request_t *> *>(user)->push_back(request);
    return loomc_ok_status();
  };
  options.request_sink.user_data = &raw_requests;
  loomc_product_t *product = nullptr;
  loomc_result_t *r = nullptr;
  const auto status = loomc_cmd_program_product_build_module(
      workspace.get(), module, &options, loomc_allocator_system(), &product,
      &r);
  Owner<loomc_product_t, loomc_product_release> program(product,
                                                        loomc_product_release);
  Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
  std::vector<Owner<loomc_request_t, loomc_request_release>> requests;
  for (auto *request : raw_requests)
    requests.emplace_back(request, loomc_request_release);
  ASSERT_TRUE(Ok(status));
  ASSERT_TRUE(r && loomc_result_succeeded(r)) << Diagnostics(r);
  ASSERT_FALSE(requests.empty());
  ASSERT_EQ(loomc_cmd_program_product_program_count(product), 1u);
  loomc_cmd_program_t executable{};
  ASSERT_TRUE(loomc_cmd_program_product_program_at(product, 0, &executable));
  EXPECT_EQ(std::string(executable.symbol.data, executable.symbol.size),
            root_name);
  EXPECT_GT(executable.entry_requirement_count, 0u);
  if (name.rfind("ordinary-singleton-", 0) == 0 ||
      name.rfind("ordinary-small-shape-", 0) == 0) {
    std::set<std::string> selected;
    for (size_t i = 0; i < executable.entry_requirement_count; ++i) {
      loomc_cmd_entry_requirement_t entry{};
      ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
          product, executable.entry_requirement_ordinals[i], &entry));
      selected.emplace(entry.symbol.data, entry.symbol.size);
    }
    for (const auto &entry : selected) {
      EXPECT_EQ(entry.find("scaled_f16"), std::string::npos) << entry;
      EXPECT_EQ(entry.find("q1_0_cohort"), std::string::npos) << entry;
    }
    EXPECT_TRUE(
        std::any_of(selected.begin(), selected.end(), [&](const auto &entry) {
          return entry.find("ggml_linear_") != std::string::npos;
        }));
  }
  if (name.rfind("softplus-prefill-", 0) == 0 ||
      name.rfind("window-prefill-gqa8-", 0) == 0 ||
      name.rfind("ordinary-prefill-gqa", 0) == 0 ||
      name.rfind("gated-prefill-", 0) == 0) {
    const std::string expected =
        name.rfind("softplus-prefill-", 0) == 0
            ? "flash_prefill_h128_gqa8_softplus_window_bulk"
        : name.rfind("window-prefill-gqa8-", 0) == 0
            ? "flash_prefill_h128_gqa8_window_bulk"
        : name.rfind("gated-prefill-", 0) == 0
            ? "flash_prefill_h128_gqa4_sigmoid_bulk"
        : name.rfind("ordinary-prefill-gqa3-h128-", 0) == 0
            ? "flash_prefill_h128_gqa3_precise_bulk"
        : name.rfind("ordinary-prefill-gqa1-h128-", 0) == 0
            ? "flash_prefill_h128_gqa1_precise_bulk"
        : name.rfind("ordinary-prefill-gqa7-h128-", 0) == 0
            ? "flash_prefill_h128_gqa7_precise_bulk"
        : name.rfind("ordinary-prefill-gqa7-", 0) == 0
            ? "flash_prefill_h64_gqa7_precise_bulk"
        : name.rfind("ordinary-prefill-gqa4-h64-", 0) == 0
            ? "flash_prefill_h64_gqa4_precise_bulk"
        : name.rfind("ordinary-prefill-gqa2-", 0) == 0
            ? "flash_prefill_h128_gqa2_precise_bulk"
        : name.rfind("ordinary-prefill-gqa8-", 0) == 0
            ? "flash_prefill_h128_gqa8_precise_bulk"
        : name.rfind("ordinary-prefill-gqa4-", 0) == 0
            ? "flash_prefill_h128_gqa4_precise_bulk"
            : "flash_prefill_h128_gqa6_precise_bulk";
    std::set<std::string> selected;
    for (size_t i = 0; i < executable.entry_requirement_count; ++i) {
      loomc_cmd_entry_requirement_t entry{};
      ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
          product, executable.entry_requirement_ordinals[i], &entry));
      selected.emplace(entry.symbol.data, entry.symbol.size);
    }
    EXPECT_TRUE(std::any_of(selected.begin(), selected.end(),
                            [&](const auto &symbol) {
                              return symbol.find(expected) != std::string::npos;
                            }))
        << expected;
    if (name.rfind("softplus-prefill-", 0) == 0)
      EXPECT_TRUE(
          std::any_of(selected.begin(), selected.end(), [](const auto &symbol) {
            return symbol.find(
                       "flash_prefill_h128_gqa6_softplus_window_bulk") !=
                   std::string::npos;
          }));
    if (name.rfind("gated-prefill-", 0) == 0)
      EXPECT_TRUE(
          std::any_of(selected.begin(), selected.end(), [](const auto &symbol) {
            return symbol.find("flash_prefill_h128_gqa4_sigmoid_window_bulk") !=
                   std::string::npos;
          }));
    if (directory) {
      std::ofstream entries(output / "selected-entries.txt");
      for (const auto &symbol : selected)
        entries << symbol << '\n';
    }
  }
  if (name.rfind("inkling-direct-decode-", 0) == 0) {
    std::set<std::string> selected;
    for (size_t i = 0; i < executable.entry_requirement_count; ++i) {
      loomc_cmd_entry_requirement_t entry{};
      ASSERT_TRUE(loomc_cmd_program_product_entry_requirement_at(
          product, executable.entry_requirement_ordinals[i], &entry));
      selected.emplace(entry.symbol.data, entry.symbol.size);
    }
    for (const char *required :
         {"situ_gate_up_decode", "situ_down_decode", "combine_decode"})
      EXPECT_TRUE(std::any_of(selected.begin(), selected.end(),
                              [&](const auto &symbol) {
                                return symbol.find(required) !=
                                       std::string::npos;
                              }))
          << required;
    for (const auto &symbol : selected)
      for (const char *forbidden :
           {"compressed_mma", "group_counts", "group_offsets", "group_pack",
            "prepare_grouped_scaled_f16", "situ_grouped", "combine_grouped",
            "q8_scaled_f16_store", "prepare_scaled_f16"})
        EXPECT_EQ(symbol.find(forbidden), std::string::npos) << symbol;
    if (directory) {
      std::ofstream entries(output / "selected-entries.txt");
      for (const auto &symbol : selected)
        entries << symbol << '\n';
    }
  }
  if (directory) {
    const auto path = output / "command-program.bin";
    ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
        &executable.artifact, loomc_make_cstring_view(path.c_str()),
        loomc_allocator_system())));
  }
  // Public diagnostic listing replaces removed arbitrary-dispatch reflection.
  // Preserve the complete listing and command image for exact B0/C ABI,
  // operand, buffer binding, ordering and transient-storage comparisons.
  std::string listing;
  size_t listing_count = 0;
  for (size_t i = 0; i < loomc_result_artifact_count(r); ++i) {
    const auto *artifact = loomc_result_artifact_at(r, i);
    if (std::string(artifact->format.data, artifact->format.size) !=
        LOOMC_ARTIFACT_FORMAT_CMD_PROGRAM_LISTING)
      continue;
    ++listing_count;
    loomc_byte_sequence_callback_t callback{};
    callback.fn = [](void *user, loomc_byte_span_t bytes) {
      static_cast<std::string *>(user)->append(
          reinterpret_cast<const char *>(bytes.data), bytes.data_length);
      return loomc_ok_status();
    };
    callback.user_data = &listing;
    ASSERT_TRUE(
        Ok(loomc_byte_sequence_enumerate(artifact->contents, callback)));
    if (directory) {
      const auto path = output / "command-program.listing";
      ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
          artifact, loomc_make_cstring_view(path.c_str()),
          loomc_allocator_system())));
    }
  }
  ASSERT_EQ(listing_count, 1u);
  ASSERT_FALSE(listing.empty());
  if (counted_projection) {
    const std::regex dispatch(R"(cmd\.dispatch\.[^\n]+)");
    std::vector<std::string> dispatches;
    for (std::sregex_iterator it(listing.begin(), listing.end(), dispatch), end;
         it != end; ++it)
      dispatches.push_back(it->str());
    // The count producer runs after preparation and publishes separate
    // indirect grids for the wide product and the original fallback.
    ASSERT_EQ(dispatches.size(), 4u) << listing;
    EXPECT_NE(dispatches[0].find("cmd.dispatch.direct<"), std::string::npos);
    EXPECT_NE(dispatches[1].find("cmd.dispatch.direct.barrier<"),
              std::string::npos);
    const std::regex indirect(
        R"(cmd\.dispatch\.indirect\.barrier<[^>]+>\[([^\]]+)\])");
    std::smatch wide_grid, fallback_grid;
    ASSERT_TRUE(std::regex_search(dispatches[2], wide_grid, indirect))
        << listing;
    ASSERT_TRUE(std::regex_search(dispatches[3], fallback_grid, indirect))
        << listing;
    EXPECT_NE(wide_grid[1].str(), fallback_grid[1].str());
    EXPECT_NE(dispatches[2].find("target_domain = \"dispatch_and_indirect\""),
              std::string::npos);
  }
  if (!expected_grid.empty()) {
    ASSERT_EQ(expected_grid.size(), 3u);
    // The public cmd-assembly diagnostic spells direct counts as references
    // to u32 constants. This bounded check does not decode command bytecode
    // or reconstruct an executable/benchmark from its diagnostic output.
    const std::regex constant(
        R"((%[A-Za-z0-9_.$]+) = cmd\.constant\.u32 ([0-9]+))");
    std::map<std::string, uint32_t> values;
    for (std::sregex_iterator it(listing.begin(), listing.end(), constant), end;
         it != end; ++it)
      values[(*it)[1]] = uint32_t(std::stoul((*it)[2]));
    const std::regex dispatch(
        R"(cmd\.dispatch\.direct(?:\.barrier)?<[^>]+>\[([^\]]+)\])");
    const std::regex any_dispatch(R"(cmd\.dispatch\.[^\n]+)");
    std::string last_dispatch;
    for (std::sregex_iterator it(listing.begin(), listing.end(), any_dispatch),
         end;
         it != end; ++it)
      last_dispatch = it->str();
    std::smatch direct;
    ASSERT_TRUE(std::regex_search(last_dispatch, direct, dispatch)) << listing;
    std::istringstream grid(direct[1]);
    for (const auto expected : expected_grid) {
      std::string value;
      ASSERT_TRUE(bool(grid >> value)) << listing;
      if (value.back() == ',')
        value.pop_back();
      ASSERT_EQ(values.count(value), 1u) << value << '\n' << listing;
      EXPECT_EQ(values.at(value), expected);
    }
  }
  if (!compile)
    return;
  loomc_compiler_t *c = nullptr;
  ASSERT_TRUE(Ok(loomc_compiler_create(context.get(), nullptr,
                                       loomc_allocator_system(), &c)));
  Owner<loomc_compiler_t, loomc_compiler_release> compiler(
      c, loomc_compiler_release);
  for (size_t i = 0; i < requests.size(); ++i) {
    auto *source = loomc_request_source(requests[i].get());
    if (directory) {
      const auto bytes = loomc_source_contents(source);
      std::ofstream stream(output /
                               ("request-" + std::to_string(i) + ".request"),
                           std::ios::binary);
      stream.write(reinterpret_cast<const char *>(bytes.data),
                   bytes.data_length);
    }
    loomc_module_t *m = nullptr;
    loomc_result_t *parsed = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context.get(), workspace.get(), source, nullptr,
        loomc_allocator_system(), &m, &parsed)));
    Module leaf(m, loomc_module_release);
    Owner<loomc_result_t, loomc_result_release> parse_result(
        parsed, loomc_result_release);
    ASSERT_TRUE(parsed && loomc_result_succeeded(parsed))
        << Diagnostics(parsed);
    if (directory) {
      std::ofstream stream(output / ("request-" + std::to_string(i) + ".loom"));
      stream << Text(m);
    }
    loomc_compile_artifact_options_t artifact_options{};
    artifact_options.target_profile = p;
    loomc_result_t *compiled = nullptr;
    ASSERT_TRUE(Ok(loomc_compile_artifact(
        c, workspace.get(), nullptr, m, &artifact_options,
        loomc_allocator_system(), &compiled)));
    Owner<loomc_result_t, loomc_result_release> compiled_result(
        compiled, loomc_result_release);
    ASSERT_TRUE(compiled && loomc_result_succeeded(compiled))
        << Diagnostics(compiled);
    EXPECT_GT(loomc_result_artifact_count(compiled), 0u);
    if (directory)
      for (size_t j = 0; j < loomc_result_artifact_count(compiled); ++j) {
        const auto *a = loomc_result_artifact_at(compiled, j);
        const auto path = output / ("request-" + std::to_string(i) +
                                    "-artifact-" + std::to_string(j));
        ASSERT_TRUE(Ok(loomc_artifact_write_to_path(
            a, loomc_make_cstring_view(path.c_str()),
            loomc_allocator_system())));
      }
  }
}

std::vector<bool> LinkedConfigFormats() {
  // Both full arms produce the existing external SOURCE/BC proof layout.
  if (std::getenv("LOOM_PORT_LINKED_CONFIG_PROOF_DIR") ||
      std::getenv("LOOM_PORT_LINKED_CONFIG_BASELINE"))
    return {false, true};
  return {true};
}

} // namespace loom_port_linked_config
