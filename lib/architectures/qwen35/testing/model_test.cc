// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/publication_fixture.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "lib/loom_port/testing/alternating_qwen_fixture.h"
#include "tools/model/model_descriptor.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ir/context.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/template/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loomc/compile.h"
#include "loomc/interop.h"
#include "loomc/link.h"
#include "loomc/module_config.h"
#include "loomc/pass.h"
#include "loomc/source.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/cmd/program.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace hrx::loom_port {
namespace {
using Module = std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)>;
::testing::AssertionResult Ok(loomc_status_t status) {
  const auto view = loomc_status_message(status);
  std::string message(view.data ? view.data : "", view.size);
  const bool ok = loomc_status_is_ok(status);
  loomc_status_free(status);
  return ok ? ::testing::AssertionSuccess()
            : ::testing::AssertionFailure() << message;
}
std::string Diagnostics(const loomc_result_t *result) {
  std::string text;
  for (size_t i = 0; result && i < loomc_result_diagnostic_count(result); ++i) {
    const auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->message.data, d->message.size);
    text += '\n';
  }
  return text;
}
std::string Text(const loom_module_t *module, loom_string_id_t id) {
  const auto view = loom_string_table_get(&module->strings, id);
  return std::string(view.data, view.size);
}
const loom_op_t *Definition(const loom_module_t *module, const char *name) {
  for (size_t i = 0; i < module->symbols.count; ++i) {
    const auto &entry = module->symbols.entries[i];
    if (entry.name_id != LOOM_STRING_ID_INVALID &&
        Text(module, entry.name_id) == name)
      return entry.defining_op;
  }
  return nullptr;
}
int64_t Constant(const loom_module_t *module, loom_value_id_t value) {
  const auto *op = loom_value_def_op(loom_module_value(module, value));
  EXPECT_TRUE(op && loom_index_constant_isa(op));
  if (!op || !loom_index_constant_isa(op))
    return -1;
  const auto attr = loom_index_constant_value(op);
  EXPECT_EQ(attr.kind, LOOM_ATTR_I64);
  return attr.i64;
}
void Walk(const loom_region_t *region,
          const std::function<void(const loom_op_t *)> &visit) {
  for (size_t b = 0; b < region->block_count; ++b)
    for (const auto *op = region->blocks[b]->first_op; op; op = op->next_op) {
      visit(op);
      for (size_t i = 0; i < op->region_count; ++i)
        Walk(loom_op_regions(op)[i], visit);
    }
}
class QwenModelTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(Ok(loomc_target_environment_create_amdgpu(
        loomc_allocator_system(), &environment)));
    loomc_context_target_options_t target{};
    target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target.target_environment = environment;
    loomc_context_options_t options{};
    options.next = &target;
    ASSERT_TRUE(
        Ok(loomc_context_create(&options, loomc_allocator_system(), &context)));
    ASSERT_TRUE(Ok(
        loomc_workspace_create(nullptr, loomc_allocator_system(), &workspace)));
    ASSERT_NE(std::getenv("TEST_SRCDIR"), nullptr);
    ASSERT_NE(std::getenv("TEST_WORKSPACE"), nullptr);
    root = std::string(std::getenv("TEST_SRCDIR")) + "/" +
           std::getenv("TEST_WORKSPACE");
  }
  void TearDown() override {
    if (workspace)
      loomc_workspace_release(workspace);
    if (context)
      loomc_context_release(context);
    if (environment)
      loomc_target_environment_release(environment);
  }
  Module Parse(const std::string &text) {
    loomc_source_options_t options{};
    options.format = LOOMC_SOURCE_FORMAT_TEXT;
    options.identifier = loomc_make_cstring_view("qwen-test-config.loom");
    options.storage = LOOMC_SOURCE_STORAGE_COPY;
    options.contents = loomc_make_byte_span(text.data(), text.size());
    loomc_source_t *source = nullptr;
    EXPECT_TRUE(
        Ok(loomc_source_create(&options, loomc_allocator_system(), &source)));
    loomc_module_t *module = nullptr;
    loomc_result_t *result = nullptr;
    EXPECT_TRUE(Ok(loomc_module_deserialize_from_source(
        context, workspace, source, nullptr, loomc_allocator_system(), &module,
        &result)));
    EXPECT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    if (result)
      loomc_result_release(result);
    if (source)
      loomc_source_release(source);
    return Module(module, loomc_module_release);
  }
  Module Load(const std::string &path) {
    loomc_module_t *module = nullptr;
    loomc_result_t *result = nullptr;
    EXPECT_TRUE(Ok(loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(path.c_str()), nullptr,
        loomc_allocator_system(), &module, &result)));
    EXPECT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    if (result)
      loomc_result_release(result);
    return Module(module, loomc_module_release);
  }
  Module Link(loomc_module_t *config, loomc_module_t *implementation,
              bool succeeds = true, bool both_roots = false) {
    loomc_linker_t *linker = nullptr;
    EXPECT_TRUE(Ok(loomc_linker_create(context, nullptr,
                                       loomc_allocator_system(), &linker)));
    auto targets = Load(root + "/lib/platforms/amdgpu/gfx11/targets.loombc");
    auto wmma = Load(root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc");
    auto decode = Load(
        root +
        "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc");
    auto projection = Load(
        root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc");
    loomc_link_module_provider_t providers[] = {
        {config, loomc_make_cstring_view("configuration"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {implementation, loomc_make_cstring_view("implementation"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {targets.get(), loomc_make_cstring_view("platform"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {wmma.get(), loomc_make_cstring_view("WMMA ABI"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {projection.get(), loomc_make_cstring_view("projection schedule"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT},
        {decode.get(), loomc_make_cstring_view("decode attention"),
         LOOMC_LINK_PROVIDER_ROLE_INPUT}};
    const loomc_string_view_t symbols[] = {
        loomc_make_cstring_view("generated.qwen_epoch"),
        loomc_make_cstring_view("generated.qwen_decode_epoch")};
    loomc_link_options_t options{};
    options.mode = LOOMC_LINK_MODE_LINK;
    options.module_providers = providers;
    options.module_provider_count = 6;
    options.root_symbols = symbols;
    options.root_symbol_count = both_roots ? 2 : 1;
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_module_t *module = nullptr;
    loomc_result_t *result = nullptr;
    auto status =
        loomc_link_module(linker, workspace, &options, &module, &result);
    if (succeeds) {
      EXPECT_TRUE(Ok(status));
      EXPECT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      EXPECT_NE(module, nullptr);
    } else {
      const bool failed = !loomc_status_is_ok(status) || !result ||
                          !loomc_result_succeeded(result);
      loomc_status_free(status);
      EXPECT_TRUE(failed) << "missing live dependency unexpectedly linked";
      EXPECT_EQ(module, nullptr);
      EXPECT_FALSE(Diagnostics(result).empty());
    }
    if (result)
      loomc_result_release(result);
    if (linker)
      loomc_linker_release(linker);
    return Module(module, loomc_module_release);
  }
  void RunPasses(loomc_module_t *module, loomc_pass_program_t *passes) {
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_pass_program_run(passes, workspace, module, nullptr,
                                          loomc_allocator_system(), &result)));
    EXPECT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    if (result)
      loomc_result_release(result);
    loomc_pass_program_release(passes);
  }
  void Pass(loomc_module_t *module, const char *pipeline) {
    loomc_pass_program_t *passes = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_pass_program_create_from_pipeline_text(
        context, loomc_make_cstring_view(pipeline), nullptr,
        loomc_allocator_system(), &passes, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    RunPasses(module, passes);
  }
  void UnrollCommands(loomc_module_t *module) {
    // Inspect model hierarchy before target lowering; matrix loop scheduling
    // remains owned by the target pipeline, as in production materialization.
    auto policy = Parse(R"(pass.pipeline<module> @commands pipeline {
      for func {
        canonicalize
        where op(name = "command.def") { unroll-scf-for }
        canonicalize
      }
    })");
    ASSERT_TRUE(policy);
    loomc_pass_program_t *passes = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_pass_program_create_from_module_symbol(
        policy.get(), loomc_make_cstring_view("commands"), nullptr,
        loomc_allocator_system(), &passes, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    RunPasses(module, passes);
  }
  void InspectCalls(loomc_module_t *module, const model::ModelDescriptor &facts,
                    int64_t tokens,
                    const char *root_symbol = "generated.qwen_epoch") {
    loomc_module_interop_view_t view{};
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module, loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    const auto *root = Definition(view.module, root_symbol);
    ASSERT_TRUE(root && loom_command_def_isa(root));
    const auto *root_body =
        loom_region_const_entry_block(loom_command_def_body(root));
    ASSERT_EQ(root_body->arg_count, 7u);
    std::vector<const loom_op_t *> boundary;
    auto collect_boundary = [&](const loom_op_t *op) {
      if (loom_buffer_alloca_isa(op) || loom_command_launch_isa(op) ||
          loom_kernel_launch_isa(op) || loom_scf_for_isa(op))
        boundary.push_back(op);
    };
    Walk(loom_command_def_body(root), collect_boundary);
    ASSERT_EQ(boundary.size(), 1u);
    ASSERT_TRUE(loom_command_launch_isa(boundary[0]));
    EXPECT_EQ(
        Text(view.module,
             view.module->symbols
                 .entries[loom_command_launch_callee(boundary[0]).symbol_id]
                 .name_id),
        "loom_port.qwen.epoch");
    const auto root_rows = loom_command_launch_specializations(boundary[0]);
    ASSERT_EQ(root_rows.count, 1u);
    EXPECT_EQ(Constant(view.module, root_rows.values[0]), tokens);
    const auto root_args = loom_command_launch_bindings(boundary[0]);
    ASSERT_EQ(root_args.count, 7u);
    for (size_t i = 0; i < 7; ++i)
      EXPECT_EQ(root_args.values[i], root_body->arg_ids[i]);

    const auto *epoch = Definition(view.module, "loom_port.qwen.epoch");
    ASSERT_TRUE(epoch && loom_command_def_isa(epoch));
    const auto *epoch_body =
        loom_region_const_entry_block(loom_command_def_body(epoch));
    ASSERT_EQ(epoch_body->arg_count, 8u);
    boundary.clear();
    Walk(loom_command_def_body(epoch), collect_boundary);
    ASSERT_EQ(boundary.size(), 3u);
    ASSERT_TRUE(loom_buffer_alloca_isa(boundary[0]));
    EXPECT_EQ(
        Constant(view.module, loom_buffer_alloca_byte_length(boundary[0])), 4);
    EXPECT_EQ(loom_buffer_alloca_base_alignment(boundary[0]), 256);
    ASSERT_EQ(boundary[0]->result_count, 1u);
    const auto selected_ids = loom_op_const_results(boundary[0])[0];
    ASSERT_TRUE(loom_command_launch_isa(boundary[1]));
    EXPECT_EQ(
        Text(view.module,
             view.module->symbols
                 .entries[loom_command_launch_callee(boundary[1]).symbol_id]
                 .name_id),
        "loom_port.qwen.model");
    const auto model_rows = loom_command_launch_specializations(boundary[1]);
    ASSERT_EQ(model_rows.count, 1u);
    EXPECT_EQ(model_rows.values[0], epoch_body->arg_ids[0]);
    const auto model_args = loom_command_launch_bindings(boundary[1]);
    ASSERT_EQ(model_args.count, 7u);
    for (size_t i = 0; i < 6; ++i)
      EXPECT_EQ(model_args.values[i], epoch_body->arg_ids[i + 1]);
    EXPECT_EQ(model_args.values[6], selected_ids);
    ASSERT_TRUE(loom_kernel_launch_isa(boundary[2]));
    EXPECT_EQ(
        Text(view.module,
             view.module->symbols
                 .entries[loom_kernel_launch_callee(boundary[2]).symbol_id]
                 .name_id),
        "qwen08_publish_selected_ids");
    const auto publication_args = loom_kernel_launch_arguments(boundary[2]);
    ASSERT_EQ(publication_args.count, 3u);
    EXPECT_EQ(publication_args.values[0], epoch_body->arg_ids[3]);
    EXPECT_EQ(publication_args.values[1], selected_ids);
    EXPECT_EQ(publication_args.values[2], epoch_body->arg_ids[7]);
    const auto *head_def = Definition(view.module, "loom_port.qwen.head");
    ASSERT_TRUE(head_def && loom_command_def_isa(head_def));
    const auto *head_body =
        loom_region_const_entry_block(loom_command_def_body(head_def));
    // Native program bodies include two specialization arguments before
    // buffers.
    ASSERT_EQ(head_body->arg_count, 6u);
    const auto template_name = [&](const loom_op_t *op) {
      const auto family = loom_template_apply_family(op);
      return Text(view.module,
                  view.module->symbols.entries[family.symbol_id].name_id);
    };
    const auto kernel_name = [&](const loom_op_t *op) {
      return Text(
          view.module,
          view.module->symbols.entries[loom_kernel_launch_callee(op).symbol_id]
              .name_id);
    };

    // The portable head and packed fallback are mutually exclusive. Both
    // branches are still present before the platform provider is inlined.
    const loom_op_t *head_route = nullptr;
    Walk(loom_command_def_body(head_def), [&](const loom_op_t *op) {
      if (!loom_scf_if_isa(op))
        return;
      const auto *condition = loom_value_def_op(
          loom_module_value(view.module, loom_scf_if_condition(op)));
      if (!condition || !loom_template_apply_isa(condition) ||
          template_name(condition) != "llm.platform.output.wide_head_supported")
        return;
      EXPECT_EQ(head_route, nullptr);
      head_route = op;
    });
    ASSERT_NE(head_route, nullptr);
    loom_value_id_t wide_input = LOOM_VALUE_ID_INVALID;
    const loom_op_t *wide_projection = nullptr;
    Walk(loom_scf_if_then_region(head_route), [&](const loom_op_t *op) {
      if (loom_kernel_launch_isa(op)) {
        EXPECT_EQ(kernel_name(op), "qwen38_output_normalize_spans");
        EXPECT_EQ(wide_input, LOOM_VALUE_ID_INVALID);
        const auto args = loom_kernel_launch_arguments(op);
        ASSERT_EQ(args.count, 5u);
        wide_input = args.values[4];
      }
      if (loom_template_apply_isa(op)) {
        EXPECT_EQ(template_name(op), "llm.platform.output.wide_head");
        EXPECT_EQ(wide_projection, nullptr);
        wide_projection = op;
      }
    });
    ASSERT_NE(wide_input, LOOM_VALUE_ID_INVALID);
    ASSERT_NE(wide_projection, nullptr);
    ASSERT_EQ(wide_projection->operand_count, 8u);
    EXPECT_EQ(loom_op_const_operands(wide_projection)[5], wide_input);
    EXPECT_EQ(loom_op_const_operands(wide_projection)[7],
              head_body->arg_ids[5]);

    size_t reduce_calls = 0, packed_norm_calls = 0, norm_calls = 0,
           pack_calls = 0;
    Walk(loom_scf_if_else_region(head_route), [&](const loom_op_t *op) {
      if (loom_template_apply_isa(op))
        pack_calls += template_name(op) == "llm.projection.pack_input";
      if (!loom_kernel_launch_isa(op))
        return;
      const auto name = kernel_name(op);
      EXPECT_NE(name, "qwen08_publish_selected_ids");
      packed_norm_calls += name == "qwen38_output_normalize_q8";
      norm_calls += name == "qwen38_output_normalize_spans";
      pack_calls += name == "ggml_quantize_q8_1_x4_f32";
      if (name != "qwen38_greedy_argmax_reduce_rows_f32")
        return;
      ++reduce_calls;
      const auto args = loom_kernel_launch_arguments(op);
      ASSERT_EQ(args.count, 5u);
      EXPECT_EQ(args.values[4], head_body->arg_ids[5]);
    });
    EXPECT_EQ(reduce_calls, 1u);
    const bool packed_norm =
        facts.embedding_width <= 8192 && facts.embedding_width % 128 == 0;
    EXPECT_EQ(packed_norm_calls, packed_norm ? 1u : 0u);
    EXPECT_EQ(norm_calls, packed_norm ? 0u : 1u);
    // Count either phase: a pending preparation template or its expanded
    // kernel.
    EXPECT_EQ(pack_calls, packed_norm ? 0u : 1u);
    const auto *model = Definition(view.module, "loom_port.qwen.model");
    ASSERT_TRUE(model && loom_command_def_isa(model));
    const auto *model_body =
        loom_region_const_entry_block(loom_command_def_body(model));
    ASSERT_EQ(model_body->arg_count, 8u);
    std::vector<const loom_op_t *> model_calls;
    Walk(loom_command_def_body(model), [&](const loom_op_t *op) {
      if (loom_command_launch_isa(op))
        model_calls.push_back(op);
    });
    ASSERT_EQ(model_calls.size(), 2u);
    const auto decoder = loom_command_launch_callee(model_calls.front());
    EXPECT_EQ(Text(view.module,
                   view.module->symbols.entries[decoder.symbol_id].name_id),
              "loom_port.qwen.model_body");
    const auto decoder_specs =
        loom_command_launch_specializations(model_calls.front());
    ASSERT_EQ(decoder_specs.count, 3u);
    EXPECT_EQ(decoder_specs.values[0], model_body->arg_ids[0]);
    EXPECT_EQ(Constant(view.module, decoder_specs.values[1]), 0);
    EXPECT_EQ(Constant(view.module, decoder_specs.values[2]), 0);
    const auto decoder_bindings =
        loom_command_launch_bindings(model_calls.front());
    ASSERT_EQ(decoder_bindings.count, 9u);
    const std::array<size_t, 9> decoder_args = {1, 2, 3, 4, 5, 6, 3, 4, 2};
    for (size_t i = 0; i < decoder_args.size(); ++i)
      EXPECT_EQ(decoder_bindings.values[i],
                model_body->arg_ids[decoder_args[i]]);

    const auto *def = Definition(view.module, "loom_port.qwen.model_body");
    ASSERT_TRUE(def && loom_command_def_isa(def));
    const auto *body =
        loom_region_const_entry_block(loom_command_def_body(def));
    ASSERT_EQ(body->arg_count, 12u);
    std::vector<const loom_op_t *> kernels;
    Walk(loom_command_def_body(def), [&](const loom_op_t *op) {
      if (loom_kernel_launch_isa(op))
        kernels.push_back(op);
    });
    ASSERT_EQ(kernels.size(), 1u);
    const auto *embedding = kernels.front();
    EXPECT_EQ(Text(view.module,
                   view.module->symbols
                       .entries[loom_kernel_launch_callee(embedding).symbol_id]
                       .name_id),
              facts.globals.front().tensor.storage_type == 12
                  ? "qwen38_token_embedding_q4k_f32_prefill"
                  : "qwen38_token_embedding_q6k_f16_prefill");
    auto workloads = loom_kernel_launch_workloads(embedding);
    ASSERT_EQ(workloads.count, 1u);
    EXPECT_EQ(workloads.values[0], body->arg_ids[0]);
    auto args = loom_kernel_launch_arguments(embedding);
    ASSERT_EQ(args.count, 3u);
    EXPECT_EQ(args.values[0], body->arg_ids[8]);
    EXPECT_EQ(args.values[2], body->arg_ids[4]);
    const auto *parameter =
        loom_value_def_op(loom_module_value(view.module, args.values[1]));
    ASSERT_TRUE(parameter && loom_command_parameter_isa(parameter));
    EXPECT_EQ(Text(view.module, loom_command_parameter_pattern(parameter)),
              "token_embd.weight");
    EXPECT_EQ(loom_command_parameter_source(parameter), body->arg_ids[3]);
    // Native unrolling preserves both conditional IR branches until callable
    // inlining. These are 24 routing sites, not 48 executed layers.
    std::vector<const loom_op_t *> routes, branches;
    Walk(loom_command_def_body(def), [&](const loom_op_t *op) {
      const auto name = loom_op_vtable_name(loom_op_vtable(view.module, op));
      if (std::string(name.data, name.size) == "func.call")
        routes.push_back(op);
      if (loom_scf_if_isa(op) && !routes.empty()) {
        const auto *condition = loom_value_def_op(
            loom_module_value(view.module, loom_scf_if_condition(op)));
        if (condition && loom_index_cmp_isa(condition) &&
            loom_index_cmp_lhs(condition) ==
                loom_op_const_results(routes.back())[0])
          branches.push_back(op);
      }
    });
    ASSERT_EQ(routes.size(), facts.layers.size());
    ASSERT_EQ(branches.size(), facts.layers.size());
    loom_value_id_t attention_scratch = LOOM_VALUE_ID_INVALID;
    size_t selected_gdn = 0, selected_attention = 0;
    for (size_t i = 0; i < facts.layers.size(); ++i) {
      SCOPED_TRACE(i);
      const auto *route = routes[i];
      ASSERT_GE(route->attribute_count, 1u);
      const auto callee = loom_op_const_attrs(route)[0];
      ASSERT_EQ(callee.kind, LOOM_ATTR_SYMBOL);
      EXPECT_EQ(
          Text(view.module,
               view.module->symbols.entries[callee.symbol.symbol_id].name_id),
          "loom_port.config.layer_route");
      ASSERT_EQ(route->operand_count, 1u);
      EXPECT_EQ(Constant(view.module, loom_op_const_operands(route)[0]),
                int64_t(i));
      ASSERT_EQ(route->result_count, 3u);
      const auto *tuple = loom_op_const_results(route);
      const auto *condition = loom_value_def_op(
          loom_module_value(view.module, loom_scf_if_condition(branches[i])));
      ASSERT_TRUE(condition && loom_index_cmp_isa(condition));
      EXPECT_EQ(loom_index_cmp_predicate(condition),
                LOOM_INDEX_CMP_PREDICATE_EQ);
      EXPECT_EQ(loom_index_cmp_lhs(condition), tuple[0]);
      EXPECT_EQ(Constant(view.module, loom_index_cmp_rhs(condition)), 0);
      for (size_t arm = 0; arm < 2; ++arm) {
        const bool is_gdn = arm == 1;
        const auto *region = is_gdn ? loom_scf_if_else_region(branches[i])
                                    : loom_scf_if_then_region(branches[i]);
        ASSERT_NE(region, nullptr);
        std::vector<const loom_op_t *> arm_calls;
        Walk(region, [&](const loom_op_t *op) {
          if (loom_command_launch_isa(op))
            arm_calls.push_back(op);
        });
        ASSERT_EQ(arm_calls.size(), is_gdn ? 2u : 1u);
        for (size_t variant = 0; variant < arm_calls.size(); ++variant) {
          const auto *op = arm_calls[variant];
          const auto callee = loom_command_launch_callee(op);
          EXPECT_EQ(
              Text(view.module,
                   view.module->symbols.entries[callee.symbol_id].name_id),
              is_gdn ? "qwen38_gdn_layer_prefill"
                     : "qwen38_attention_layer_prefill");
          const auto specs = loom_command_launch_specializations(op);
          ASSERT_EQ(specs.count, 6u);
          EXPECT_EQ(specs.values[0], body->arg_ids[0]);
          EXPECT_EQ(specs.values[1], body->arg_ids[0]);
          EXPECT_EQ(specs.values[2], tuple[1]);
          EXPECT_EQ(specs.values[3], tuple[2]);
          const bool uses_speculative_packet = is_gdn && variant == 0;
          if (is_gdn && !uses_speculative_packet) {
            EXPECT_EQ(Constant(view.module, specs.values[4]), 0);
          }
          EXPECT_EQ(Constant(view.module, specs.values[5]), 1);
          const auto args = loom_command_launch_bindings(op);
          ASSERT_EQ(args.count, 6u);
          EXPECT_EQ(args.values[0], body->arg_ids[3]);
          EXPECT_EQ(args.values[1], body->arg_ids[4]);
          EXPECT_EQ(args.values[2], body->arg_ids[7]);
          EXPECT_EQ(args.values[3],
                    body->arg_ids[uses_speculative_packet ? 9 : 5]);
          EXPECT_EQ(args.values[5],
                    body->arg_ids[uses_speculative_packet ? 10 : 6]);
          if (is_gdn) {
            EXPECT_EQ(args.values[4], body->arg_ids[11]);
          } else {
            if (attention_scratch == LOOM_VALUE_ID_INVALID)
              attention_scratch = args.values[4];
            EXPECT_EQ(args.values[4], attention_scratch);
          }
        }
      }
      if (facts.layers[i].kind == model::LayerKind::kGatedDeltaNet) {
        ASSERT_TRUE(facts.layers[i].recurrent_ordinal);
        EXPECT_EQ(*facts.layers[i].recurrent_ordinal, selected_gdn++);
      } else {
        ASSERT_TRUE(facts.layers[i].attention_ordinal);
        EXPECT_EQ(*facts.layers[i].attention_ordinal, selected_attention++);
      }
    }
    const auto gdn_count = std::count_if(
        facts.layers.begin(), facts.layers.end(), [](const auto &layer) {
          return layer.kind == model::LayerKind::kGatedDeltaNet;
        });
    EXPECT_EQ(selected_gdn, gdn_count);
    EXPECT_EQ(selected_attention, facts.layers.size() - gdn_count);
    const auto *attended =
        loom_value_def_op(loom_module_value(view.module, attention_scratch));
    ASSERT_TRUE(attended && loom_buffer_alloca_isa(attended));
    EXPECT_EQ(Constant(view.module, loom_buffer_alloca_byte_length(attended)),
              int64_t(512 *
                      std::max(facts.ssm->inner_width,
                               facts.layers.front().query_heads *
                                   facts.key_head_width) *
                      4));
    EXPECT_EQ(loom_buffer_alloca_base_alignment(attended), 256);
    std::printf(
        "Prepared Qwen hierarchy: %zu route sites; selection %zu attention/%zu GDN\n",
        facts.layers.size(), selected_attention, selected_gdn);
    const auto *head = model_calls.back();
    EXPECT_EQ(Text(view.module,
                   view.module->symbols
                       .entries[loom_command_launch_callee(head).symbol_id]
                       .name_id),
              "loom_port.qwen.head");
    const auto specs = loom_command_launch_specializations(head);
    ASSERT_EQ(specs.count, 2u);
    EXPECT_EQ(specs.values[0], model_body->arg_ids[0]);
    EXPECT_EQ(Constant(view.module, specs.values[1]), 1);
    const auto bindings = loom_command_launch_bindings(head);
    ASSERT_EQ(bindings.count, 4u);
    const size_t expected[] = {0, 1, 2, 6};
    for (size_t j = 0; j < 4; ++j)
      EXPECT_EQ(bindings.values[j], model_body->arg_ids[expected[j] + 1]);
  }
  void InspectParameters(loomc_module_t *module,
                         const model::ModelDescriptor &facts,
                         uint64_t pool = 512) {
    loomc_module_interop_view_t view{};
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module, loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    const auto *def = Definition(view.module, "generated.qwen_epoch");
    ASSERT_TRUE(def && loom_command_def_isa(def));
    std::set<std::string> observed, expected;
    Walk(loom_command_def_body(def), [&](const loom_op_t *op) {
      if (!loom_command_parameter_isa(op))
        return;
      auto key = Text(view.module, loom_command_parameter_pattern(op));
      const auto substitutions = loom_command_parameter_substitutions(op);
      for (size_t i = 0; i < substitutions.count; ++i) {
        const auto position = key.find("{}");
        EXPECT_NE(position, std::string::npos);
        if (position != std::string::npos)
          key.replace(
              position, 2,
              std::to_string(Constant(view.module, substitutions.values[i])));
      }
      observed.insert(key);
    });
    for (const auto &tensor : facts.globals)
      expected.insert(tensor.tensor.name);
    for (const auto &layer : facts.layers)
      for (const auto &tensor : layer.tensors)
        expected.insert(tensor.tensor.name);
    EXPECT_EQ(
        observed,
        expected); // Every actual parameter identity, including embedded FFNs.
    // One metadata value reaches all four GDN normalization consumers. Inspect
    // actual linked operands, not source spelling or a second preset table.
    size_t rms_calls = 0, l2_calls = 0, gated_calls = 0;
    Walk(loom_command_def_body(def), [&](const loom_op_t *op) {
      if (!loom_kernel_launch_isa(op))
        return;
      const auto name = Text(
          view.module,
          view.module->symbols.entries[loom_kernel_launch_callee(op).symbol_id]
              .name_id);
      size_t epsilon_arg;
      if (name == "qwen38_rmsnorm_f32_prefill") {
        epsilon_arg = 1;
        ++rms_calls;
      } else if (name == "qwen38_gdn_conv_spans") {
        epsilon_arg = 3;
        ++l2_calls;
      } else if (name == "qwen38_gdn_norm_gate_q8_prefill" ||
                 name == "qwen38_gdn_norm_gate_prefill") {
        epsilon_arg = 1;
        ++gated_calls;
      } else
        return;
      const auto args = loom_kernel_launch_arguments(op);
      ASSERT_GT(args.count, epsilon_arg);
      const auto *value = loom_value_def_op(
          loom_module_value(view.module, args.values[epsilon_arg]));
      ASSERT_TRUE(value && loom_scalar_constant_isa(value)) << name;
      const auto attribute = loom_scalar_constant_value(value);
      ASSERT_EQ(attribute.kind, LOOM_ATTR_F64);
      EXPECT_FLOAT_EQ(float(attribute.f64), float(facts.rms_epsilon)) << name;
    });
    const auto recurrent_count = std::count_if(
        facts.layers.begin(), facts.layers.end(), [](const auto &layer) {
          return layer.kind == model::LayerKind::kGatedDeltaNet;
        });
    EXPECT_EQ(rms_calls, 2 * facts.layers.size());
    EXPECT_EQ(l2_calls, recurrent_count);
    EXPECT_EQ(gated_calls, recurrent_count);
    // After the native inliner folds route facts, one stateful marker remains
    // for each selected complete layer. Check order AND actual state ordinals.
    std::vector<const loom_op_t *> selected;
    Walk(loom_command_def_body(def), [&](const loom_op_t *op) {
      if (!loom_kernel_launch_isa(op))
        return;
      const auto name = Text(
          view.module,
          view.module->symbols.entries[loom_kernel_launch_callee(op).symbol_id]
              .name_id);
      if (name == "qwen38_gdn_conv_spans" ||
          name == "qwen38_attention_kv_prepare_spans")
        selected.push_back(op);
    });
    ASSERT_EQ(selected.size(), facts.layers.size());
    const auto &ssm = *facts.ssm;
    const uint64_t recurrent_bytes = ssm.recurrent_state_elements * 4;
    const uint64_t history_bytes = ssm.convolution_history_elements * 4;
    for (size_t i = 0; i < facts.layers.size(); ++i) {
      const auto *op = selected[i];
      const bool gdn = facts.layers[i].kind == model::LayerKind::kGatedDeltaNet;
      EXPECT_EQ(Text(view.module,
                     view.module->symbols
                         .entries[loom_kernel_launch_callee(op).symbol_id]
                         .name_id),
                gdn ? "qwen38_gdn_conv_spans"
                    : "qwen38_attention_kv_prepare_spans");
      const auto args = loom_kernel_launch_arguments(op);
      ASSERT_GE(args.count, 3u);
      const uint64_t origin =
          gdn ? *facts.layers[i].recurrent_ordinal *
                        (recurrent_bytes + history_bytes) +
                    recurrent_bytes
              : *facts.layers[i].attention_ordinal * 2 * pool *
                    (2 * facts.layers.front().kv_heads * facts.key_head_width);
      EXPECT_EQ(Constant(view.module, args.values[2]), int64_t(origin));
    }
  }
  void Compile(loomc_module_t *module,
               const char *root_symbol = "generated.qwen_epoch") {
    loomc_target_profile_t *profile = nullptr;
    ASSERT_TRUE(Ok(loomc_target_profile_select(
        environment, loomc_make_cstring_view("amdgpu:gfx1100"),
        loomc_allocator_system(), &profile)));
    const auto symbol = loomc_make_cstring_view(root_symbol);
    std::vector<loomc_request_t *> requests;
    loomc_cmd_program_module_options_t options{};
    options.root_symbols = &symbol;
    options.root_symbol_count = 1;
    options.target_profile = profile;
    options.request_sink.publish = [](void *user, loomc_request_t *request) {
      static_cast<std::vector<loomc_request_t *> *>(user)->push_back(request);
      return loomc_ok_status();
    };
    options.request_sink.user_data = &requests;
    loomc_product_t *product = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_cmd_program_product_build_module(
        workspace, module, &options, loomc_allocator_system(), &product,
        &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    if (product)
      loomc_product_release(product);
    ASSERT_FALSE(requests.empty());
    loomc_compiler_t *compiler = nullptr;
    ASSERT_TRUE(Ok(loomc_compiler_create(context, nullptr,
                                         loomc_allocator_system(), &compiler)));
    for (auto *request : requests) {
      loomc_module_t *raw = nullptr;
      result = nullptr;
      ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
          context, workspace, loomc_request_source(request), nullptr,
          loomc_allocator_system(), &raw, &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      Module leaf(raw, loomc_module_release);
      result = nullptr;
      loomc_compile_artifact_options_t compile{};
      compile.target_profile = profile;
      ASSERT_TRUE(Ok(
          loomc_compile_artifact(compiler, workspace, nullptr, leaf.get(),
                                 &compile, loomc_allocator_system(), &result)));
      EXPECT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      EXPECT_GT(result ? loomc_result_artifact_count(result) : 0u, 0u);
      if (result)
        loomc_result_release(result);
      loomc_request_release(request);
    }
    std::printf(
        "Full Qwen materialization and target compilation: %zu kernel requests\n",
        requests.size());
    loomc_compiler_release(compiler);
    loomc_target_profile_release(profile);
  }
  Module MaterializeModel(const std::string &configuration,
                          const char *provider,
                          loomc_module_t *bound = nullptr) {
    std::string error;
    loomc_module_t *module = nullptr;
    EXPECT_TRUE(LinkConfiguredProducts(
        context, workspace,
        configuration + ::hrx::loom_port::testing::StopFacts({}),
        {root + "/lib/architectures/qwen35/testing/model_test_" + provider,
         root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"generated.qwen_epoch"}, true, &module, &error, nullptr, nullptr, {},
        bound))
        << error;
    return Module(module, loomc_module_release);
  }
  Module MaterializeGates(const model::ModelDescriptor &facts, uint64_t tokens,
                          const char *provider, bool enable_fused_q8 = false) {
    ConfigurationFacts configuration;
    std::string error;
    const uint64_t capacity =
        std::max<uint64_t>(((tokens + 63) / 64) * 64, 128);
    EXPECT_TRUE(DeriveConfiguration(facts, "immutable-gguf", {tokens, capacity},
                                    &configuration, &error))
        << error;
    const auto path =
        root + "/lib/architectures/qwen35/testing/model_test_" + provider;
    Module bound(nullptr, loomc_module_release);
    if (enable_fused_q8) {
      loomc_module_t *raw = nullptr;
      if (!::hrx::loom::ReadLinkProduct(context, workspace, path, &raw, &error,
                                        nullptr, nullptr)) {
        ADD_FAILURE() << error;
        return bound;
      }
      bound.reset(raw);
      loomc_config_binding_t binding{
          loomc_make_cstring_view(
              "llm.platform.normalization.fused_q8_prefill"),
          loomc_make_cstring_view("1")};
      loomc_module_config_options_t options{};
      options.config.bindings = &binding;
      options.config.binding_count = 1;
      loomc_result_t *result = nullptr;
      const auto status = loomc_module_apply_config(
          bound.get(), workspace, &options, loomc_allocator_system(), &result);
      const bool applied =
          Ok(status) && result && loomc_result_succeeded(result);
      if (result)
        loomc_result_release(result);
      if (!applied) {
        ADD_FAILURE() << "The mixed-packet capability could not be bound";
        return Module(nullptr, loomc_module_release);
      }
    }
    return MaterializeModel(configuration.source, provider, bound.get());
  }
  void InspectGdnGateInputs(loomc_module_t *module,
                            const model::ModelDescriptor &facts,
                            uint64_t tokens = 3, bool expect_fused_q8 = false) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(Ok(
        loomc_module_clone(module, workspace, loomc_allocator_system(), &raw)));
    Module expanded(raw, loomc_module_release);
    Pass(expanded.get(), "inline-callables,canonicalize");
    loomc_module_interop_view_t view{};
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        expanded.get(), loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    const auto *definition = Definition(view.module, "generated.qwen_epoch");
    ASSERT_TRUE(definition && loom_command_def_isa(definition));
    struct Projection {
      std::string kernel;
      loom_value_id_t normalized, count, output, prepared, scales;
    };
    std::map<std::string, Projection> projections;
    std::map<loom_value_id_t, loom_value_id_t> packed_inputs;
    std::set<loom_value_id_t> normalized_outputs;
    std::vector<const loom_op_t *> recurrences;
    size_t canonical_preparations = 0;
    size_t fused_preparations = 0;
    Walk(loom_command_def_body(definition), [&](const loom_op_t *op) {
      if (!loom_kernel_launch_isa(op))
        return;
      const auto kernel = Text(
          view.module,
          view.module->symbols.entries[loom_kernel_launch_callee(op).symbol_id]
              .name_id);
      const auto args = loom_kernel_launch_arguments(op);
      if (kernel == "qwen38_rmsnorm_f32_prefill") {
        ASSERT_EQ(args.count, 5u);
        normalized_outputs.insert(args.values[4]);
      } else if (kernel == "llm.rmsnorm.weighted_f32_q8_1_x4") {
        ++canonical_preparations;
        ++fused_preparations;
        ASSERT_EQ(args.count, 7u);
        normalized_outputs.insert(args.values[5]);
        packed_inputs.emplace(args.values[6], args.values[5]);
      } else if (kernel == "ggml_quantize_q8_1_x4_f32") {
        ++canonical_preparations;
        ASSERT_EQ(args.count, 4u);
        packed_inputs.emplace(args.values[3], args.values[2]);
      } else if (kernel == "ggml_quantize_q8_1_x4_counted_f32") {
        ASSERT_EQ(args.count, 5u);
        packed_inputs.emplace(args.values[4], args.values[3]);
      } else if (kernel == "qwen38_output_normalize_q8") {
        ASSERT_EQ(args.count, 5u);
        packed_inputs.emplace(args.values[4], args.values[2]);
      } else if (kernel == "qwen38_gdn_norm_gate_q8_prefill") {
        ASSERT_EQ(args.count, 6u);
        // Fused preparation consumes the recurrent readout directly.
        packed_inputs.emplace(args.values[5], args.values[2]);
      } else if (kernel == "qwen38_gdn_norm_gate_prefill") {
        ASSERT_EQ(args.count, 6u);
        packed_inputs.emplace(args.values[5], args.values[2]);
      } else if (kernel == "llm.projection.prepare_scaled_f16") {
        ASSERT_EQ(args.count, 8u);
        EXPECT_EQ(Constant(view.module, args.values[0]), int64_t(tokens));
        const auto physical = Constant(view.module, args.values[1]);
        EXPECT_GE(physical, int64_t(tokens));
        EXPECT_LE(physical, 512);
        EXPECT_EQ(physical % 64, 0);
        packed_inputs.emplace(args.values[7], args.values[5]);
      } else if (kernel == "llm.projection.prepare_scaled_f16_vector4") {
        ASSERT_EQ(args.count, 6u);
        const auto physical = Constant(view.module, args.values[0]);
        EXPECT_EQ(physical, int64_t(tokens));
        EXPECT_LE(physical, 512);
        EXPECT_EQ(physical % 64, 0);
        packed_inputs.emplace(args.values[5], args.values[3]);
      } else if (kernel == "qwen38_gdn_recurrent_spans") {
        recurrences.push_back(op);
      }
      const bool raw = kernel == "llm.projection.f32_rows_kernel";
      const bool regular =
          kernel.find("llm.platform.regular_projection.codec") == 0;
      const bool integer = kernel == "llm.platform.q5_integer_m256";
      const bool q5_prefill = kernel == "llm.platform.q5k_prefill_m256";
      const bool short_batch = kernel == "llm.projection.q8_short_batch" ||
                               kernel == "llm.projection.q8_short_batch_wide" ||
                               kernel == "llm.projection.q5k_q8_quad" ||
                               kernel == "llm.projection.q6k_q8_quad";
      if (args.count != (regular ? 9u : (raw ? 8u : (q5_prefill ? 7u : 6u))) ||
          (!raw && !regular && !integer && !q5_prefill && !short_batch &&
           kernel.find("ggml_linear_") != 0))
        return;
      const size_t count_index = regular || raw ? 4u : 2u;
      const size_t input_index = regular || raw ? 5u : 3u;
      const size_t weight_index =
          regular ? 7u : (raw ? 6u : (q5_prefill ? 5u : 4u));
      const size_t output_index = weight_index + 1u;
      if (regular || q5_prefill) {
        EXPECT_EQ(Constant(view.module, args.values[0]), int64_t(tokens));
        const auto physical =
            Constant(view.module, args.values[regular ? 1u : 0u]);
        const auto columns =
            Constant(view.module, args.values[regular ? 3u : 2u]);
        const auto *allocation = loom_value_def_op(
            loom_module_value(view.module, args.values[output_index]));
        ASSERT_TRUE(allocation && loom_buffer_alloca_isa(allocation));
        EXPECT_GE(
            Constant(view.module, loom_buffer_alloca_byte_length(allocation)),
            physical * columns * 4);
      }
      const auto *weight = loom_value_def_op(
          loom_module_value(view.module, args.values[weight_index]));
      ASSERT_TRUE(weight && loom_command_parameter_isa(weight));
      auto name = Text(view.module, loom_command_parameter_pattern(weight));
      const auto substitutions = loom_command_parameter_substitutions(weight);
      for (size_t i = 0; i < substitutions.count; ++i) {
        const auto position = name.find("{}");
        ASSERT_NE(position, std::string::npos);
        name.replace(
            position, 2,
            std::to_string(Constant(view.module, substitutions.values[i])));
      }
      // Recover the original activation producer through the actual packer
      // operand. F32 projections must bypass this map entirely.
      auto normalized = args.values[input_index];
      if (kernel != "llm.projection.f32_rows_kernel") {
        auto packed = packed_inputs.find(normalized);
        ASSERT_NE(packed, packed_inputs.end()) << name << kernel;
        normalized = packed->second;
        // GDN's F32 publication then scaled packet has two producer edges.
        auto publication = packed_inputs.find(normalized);
        if (publication != packed_inputs.end())
          normalized = publication->second;
      } else {
        EXPECT_EQ(packed_inputs.count(normalized), 0u) << name;
        EXPECT_EQ(normalized_outputs.count(normalized), 1u) << name;
      }
      projections.emplace(
          name, Projection{kernel, normalized,
                           (integer || q5_prefill || short_batch)
                               ? LOOM_VALUE_ID_INVALID
                               : args.values[count_index],
                           args.values[output_index], args.values[input_index],
                           regular || q5_prefill ? args.values[input_index + 1]
                                                 : LOOM_VALUE_ID_INVALID});
    });
    size_t ordinal = 0;
    size_t expected_canonical_preparations = 0;
    for (const auto &layer : facts.layers) {
      if (layer.kind != model::LayerKind::kGatedDeltaNet)
        continue;
      ASSERT_LT(ordinal, recurrences.size());
      const auto recurrent =
          loom_kernel_launch_arguments(recurrences[ordinal++]);
      ASSERT_EQ(recurrent.count, 11u);
      const auto prefix = "blk." + std::to_string(layer.index) + ".";
      const auto qkv = projections.find(prefix + "attn_qkv.weight");
      ASSERT_NE(qkv, projections.end());
      const auto output = projections.find(prefix + "ssm_out.weight");
      ASSERT_NE(output, projections.end());
      EXPECT_EQ(output->second.normalized, recurrent.values[10]);
      if (tokens > 16) {
        EXPECT_EQ(
            qkv->second.kernel.find("llm.platform.regular_projection.codec"),
            0u);
        if (output->second.kernel == "llm.platform.q5_integer_m256" ||
            output->second.kernel == "llm.platform.q5k_prefill_m256") {
          EXPECT_EQ(tokens, 512u);
          const auto role =
              std::find_if(layer.tensors.begin(), layer.tensors.end(),
                           [](const auto &tensor) {
                             return tensor.role == "recurrent_output";
                           });
          ASSERT_NE(role, layer.tensors.end());
          EXPECT_EQ(role->tensor.storage_type, 13u);
        } else {
          EXPECT_EQ(output->second.kernel.find(
                        "llm.platform.regular_projection.codec"),
                    0u);
        }
        const auto gate = projections.find(prefix + "attn_gate.weight");
        ASSERT_NE(gate, projections.end());
        EXPECT_EQ(
            gate->second.kernel.find("llm.platform.regular_projection.codec"),
            0u);
        EXPECT_EQ(qkv->second.prepared, gate->second.prepared);
        EXPECT_EQ(qkv->second.scales, gate->second.scales);
        EXPECT_EQ(qkv->second.count, gate->second.count);
        bool all_raw = true;
        for (const auto &binding : layer.tensors)
          if ((binding.role == "alpha" || binding.role == "beta") &&
              binding.tensor.storage_type != 0)
            all_raw = false;
        expected_canonical_preparations += !all_raw;
      }
      for (const char *role : {"alpha", "beta"}) {
        const auto binding = std::find_if(
            layer.tensors.begin(), layer.tensors.end(),
            [&](const auto &binding) { return binding.role == role; });
        ASSERT_NE(binding, layer.tensors.end());
        const auto actual = projections.find(binding->tensor.name);
        ASSERT_NE(actual, projections.end());
        SCOPED_TRACE(binding->tensor.name);
        const auto &projection = actual->second;
        if (binding->tensor.storage_type == 0) {
          EXPECT_EQ(projection.kernel, "llm.projection.f32_rows_kernel");
          EXPECT_EQ(projection.count, recurrent.values[0]);
        } else if (binding->tensor.storage_type == 8) {
          EXPECT_EQ(projection.kernel, "ggml_linear_q8_0_q8_1_x4");
        } else {
          EXPECT_EQ(binding->tensor.storage_type, 13u);
          EXPECT_EQ(projection.kernel, "ggml_linear_q5k_q8_1_x4");
        }
        EXPECT_EQ(projection.normalized, qkv->second.normalized);
        EXPECT_EQ(projection.output,
                  recurrent.values[std::string(role) == "alpha" ? 5 : 6]);
      }
    }
    EXPECT_EQ(ordinal, recurrences.size());
    EXPECT_EQ(fused_preparations,
              expect_fused_q8 ? expected_canonical_preparations : 0u);
    if (tokens > 16) {
      EXPECT_EQ(canonical_preparations, expected_canonical_preparations);
      for (const auto &layer : facts.layers) {
        if (layer.kind == model::LayerKind::kGatedDeltaNet)
          continue;
        const auto prefix = "blk." + std::to_string(layer.index) + ".";
        const auto q = projections.find(prefix + "attn_q.weight");
        const auto k = projections.find(prefix + "attn_k.weight");
        const auto v = projections.find(prefix + "attn_v.weight");
        ASSERT_NE(q, projections.end());
        ASSERT_NE(k, projections.end());
        ASSERT_NE(v, projections.end());
        for (const auto *projection : {&q->second, &k->second, &v->second}) {
          EXPECT_EQ(
              projection->kernel.find("llm.platform.regular_projection.codec"),
              0u);
          EXPECT_EQ(projection->prepared, q->second.prepared);
          EXPECT_EQ(projection->scales, q->second.scales);
          EXPECT_EQ(projection->count, q->second.count);
        }
      }
    }
  }
  loomc_target_environment_t *environment = nullptr;
  loomc_context_t *context = nullptr;
  loomc_workspace_t *workspace = nullptr;
  std::string root;
};
TEST_F(QwenModelTest, PreparedSingletonEvaluatorCompilesWithSelectedProducts) {
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "fixture",
                                  {128, 128}, &configuration, &error))
      << error;
  // Exercise model-owned packet glue and hardware math across the actual public
  // product boundary, without selecting the candidate in a production root.
  const std::string probe = R"(
    template.decl @llm.attention.decode_qwen(%C:index,%spans:index,%layer:offset,%epoch:buffer,%rows:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)
    kernel.decl @qwen38_attention_clear_attended(%C:index) launch(%C:index,%out:buffer)
    command.def public @qwen_prepared_probe() launch(%epoch:buffer,%rows:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer) {
      %one=index.constant 1:index
      %layer=index.constant 0:offset
      template.apply<@llm.attention.decode_qwen>(%one,%one,%layer,%epoch,%rows,%query,%gate,%cache,%out):(index,index,offset,buffer,buffer,buffer,buffer,buffer,buffer)
      command.return
    }
  )";
  for (const char *form :
       {"implementation.loombc", "implementation_text.loom"}) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProducts(
        context, workspace,
        configuration.source + testing::StopFacts({}) + probe,
        {root + "/lib/architectures/qwen35/testing/model_test_" + form,
         root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"qwen_prepared_probe"}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    ASSERT_TRUE(module);
    Compile(module.get(), "qwen_prepared_probe");
  }
}
TEST_F(QwenModelTest, FusedEmbeddingFeedsOnlyTheFirstPrefillLayer) {
  for (const bool large : {false, true}) {
    const uint32_t gate_format = large ? 8 : 13;
    auto facts = testing::WithGdnGateFormats(testing::QwenModelFacts(large),
                                             gate_format, gate_format);
    ConfigurationFacts configuration;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(facts, "fixture", {128, 1024},
                                    &configuration, &error))
        << error;
    for (const char *form :
         {"implementation.loombc", "implementation_text.loom"}) {
      SCOPED_TRACE(form);
      const std::string path =
          root + "/lib/architectures/qwen35/testing/model_test_" + form;
      auto provider = Load(path);
      ASSERT_TRUE(provider);
      loomc_config_binding_t binding{
          loomc_make_cstring_view("llm.platform.embedding.rms_q8_prefill"),
          loomc_make_cstring_view("1")};
      loomc_module_config_options_t options{};
      options.config.bindings = &binding;
      options.config.binding_count = 1;
      loomc_result_t *result = nullptr;
      ASSERT_TRUE(
          Ok(loomc_module_apply_config(provider.get(), workspace, &options,
                                       loomc_allocator_system(), &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProducts(
          context, workspace, configuration.source + testing::StopFacts({}),
          {path, root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
           root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
           root +
               "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
           root +
               "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
          {"generated.qwen_epoch", "generated.qwen_decode_epoch"}, true, &raw,
          &error, nullptr, nullptr, {}, provider.get()))
          << error;
      Module module(raw, loomc_module_release);
      ASSERT_TRUE(module);
      loomc_module_interop_view_t view{};
      result = nullptr;
      ASSERT_TRUE(Ok(loomc_module_get_interop_view(
          module.get(), loomc_allocator_system(), &view, &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      for (const char *name :
           {"generated.qwen_epoch", "generated.qwen_decode_epoch"}) {
        const auto *def = Definition(view.module, name);
        ASSERT_TRUE(def && loom_command_def_isa(def));
        size_t fused = 0;
        size_t separate = 0;
        Walk(loom_command_def_body(def), [&](const loom_op_t *op) {
          if (!loom_kernel_launch_isa(op))
            return;
          const auto key = Text(
              view.module, view.module->symbols
                               .entries[loom_kernel_launch_callee(op).symbol_id]
                               .name_id);
          fused += key == "llm.embedding.rms_q8";
          separate += key == (large ? "qwen38_token_embedding_q4k_f32_prefill"
                                    : "qwen38_token_embedding_q6k_f16_prefill");
        });
        const bool fused_prefill =
            !large && std::string_view(name) == "generated.qwen_epoch";
        EXPECT_EQ(fused, fused_prefill ? 1u : 0u);
        EXPECT_EQ(separate, fused_prefill ? 0u : 1u);
      }
    }
  }
}

TEST_F(QwenModelTest, NormalAndDecodeRootsShareOneModelBody) {
  for (const bool large : {false, true}) {
    const auto facts = testing::QwenModelFacts(large);
    for (const uint64_t tokens : {8u, 128u, 512u}) {
      ConfigurationFacts configuration;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(facts, "immutable fixture",
                                      {tokens, 1024}, &configuration, &error))
          << error;
      ASSERT_TRUE(configuration.specialized_decode);
      auto config = Parse(configuration.source +
                          ::hrx::loom_port::testing::StopFacts({}));
      auto implementation = Load(
          root +
          "/lib/architectures/qwen35/testing/model_test_implementation.loombc");
      ASSERT_TRUE(config && implementation);
      auto module = Link(config.get(), implementation.get(), true, true);
      ASSERT_TRUE(module);
      UnrollCommands(module.get());
      InspectCalls(module.get(), facts, tokens, "generated.qwen_epoch");
      InspectCalls(module.get(), facts, 1, "generated.qwen_decode_epoch");
    }
  }
}
TEST_F(QwenModelTest, WideHeadKeepsSeparateNormalizationAndPacking) {
  const auto facts = testing::QwenModelFacts(false, 8448);
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(facts, "wide-head fixture", {8, 128},
                                  &configuration, &error))
      << error;
  for (const char *form :
       {"implementation.loombc", "implementation_text.loom"}) {
    auto config = Parse(configuration.source + testing::StopFacts({}));
    auto implementation =
        Load(root + "/lib/architectures/qwen35/testing/model_test_" + form);
    ASSERT_TRUE(config && implementation);
    auto module = Link(config.get(), implementation.get(), true, true);
    ASSERT_TRUE(module);
    UnrollCommands(module.get());
    InspectCalls(module.get(), facts, 8, "generated.qwen_epoch");
    InspectCalls(module.get(), facts, 1, "generated.qwen_decode_epoch");
  }
}
TEST_F(QwenModelTest, CompleteSequenceSurvivesBothProviderEncodings) {
  auto facts = testing::QwenModelFacts();
#ifdef LOOM_PORT_QWEN_LARGE_GGUF
  facts = testing::QwenModelFacts(true);
#endif
#ifdef LOOM_PORT_QWEN_REAL_GGUF
  const char *asset = std::getenv(
#ifdef LOOM_PORT_QWEN_LARGE_GGUF
      "LOOM_PORT_TEST_QWEN_27_GGUF"
#else
      "LOOM_PORT_TEST_QWEN_GGUF"
#endif
  );
  ASSERT_NE(asset, nullptr)
      << "real header fixture required; no checkpoint download/substitution";
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(asset, "rb"),
                                                     &std::fclose);
  ASSERT_TRUE(file);
  std::setvbuf(file.get(), nullptr, _IONBF, 0);
  std::string extraction_error;
  model::GgufCatalog catalog;
  ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &extraction_error))
      << extraction_error;
  ASSERT_TRUE(model::LoadModelDescriptor(catalog, &facts, &extraction_error))
      << extraction_error;
  ASSERT_EQ(facts.family, "qwen35");
  if (facts.embedding_width == 2560) {
    ASSERT_EQ(facts.layers.size(), 32u);
    EXPECT_EQ(facts.vocabulary_size, 248320u);
    EXPECT_TRUE(facts.output_tied_to_embedding);
    ASSERT_TRUE(facts.ssm);
    EXPECT_EQ(facts.ssm->convolution_history_elements, 24576u);
    EXPECT_EQ(facts.ssm->recurrent_state_elements, 524288u);
    const std::set<uint32_t> q6_down{0,  1,  2,  3,  6,  9,  12, 15,
                                     18, 21, 24, 27, 28, 29, 30, 31};
    const std::set<uint32_t> q6_value{3, 7, 11, 15, 27};
    uint32_t attention = 0, recurrent = 0;
    for (const auto &layer : facts.layers) {
      EXPECT_EQ(layer.feed_forward_width, 9216u);
      EXPECT_EQ(layer.query_heads, 16u);
      EXPECT_EQ(layer.kv_heads, 4u);
      if (layer.index % 4 == 3) {
        EXPECT_EQ(layer.kind, model::LayerKind::kAttention);
        EXPECT_EQ(layer.attention_ordinal, attention++);
      } else {
        EXPECT_EQ(layer.kind, model::LayerKind::kGatedDeltaNet);
        EXPECT_EQ(layer.recurrent_ordinal, recurrent++);
      }
      for (const auto &binding : layer.tensors) {
        SCOPED_TRACE(binding.tensor.name);
        if (binding.role == "ffn_down")
          EXPECT_EQ(binding.tensor.storage_type,
                    q6_down.count(layer.index) ? 14u : 12u);
        if (binding.role == "value")
          EXPECT_EQ(binding.tensor.storage_type,
                    q6_value.count(layer.index) ? 14u : 12u);
      }
    }
    EXPECT_EQ(attention, 8u);
    EXPECT_EQ(recurrent, 24u);
  }
#endif
  ConfigurationSettings settings;
  settings.token_capacity = 4;
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(facts, "immutable-gguf", settings,
                                  &configuration, &error))
      << error;
  auto config =
      Parse(configuration.source + ::hrx::loom_port::testing::StopFacts({}));
  ASSERT_TRUE(config);
  for (const char *name :
       {"implementation_text.loom", "implementation.loombc"}) {
    SCOPED_TRACE(name);
    auto implementation =
        Load(root + "/lib/architectures/qwen35/testing/model_test_" + name);
    ASSERT_TRUE(implementation);
    auto module = Link(config.get(), implementation.get());
    ASSERT_TRUE(module);
    UnrollCommands(module.get());
    InspectCalls(module.get(), facts, 4);
    // Parameter and state witnesses require selected numerical templates.
    auto numerical = MaterializeModel(configuration.source, name);
    ASSERT_TRUE(numerical);
    InspectParameters(numerical.get(), facts);
    const bool f32_gates = std::any_of(
        facts.layers.front().tensors.begin(),
        facts.layers.front().tensors.end(), [](const auto &binding) {
          return binding.role == "alpha" && binding.tensor.storage_type == 0;
        });
    if (f32_gates) {
      auto materialized = MaterializeGates(facts, 4, name);
      ASSERT_TRUE(materialized);
      InspectGdnGateInputs(materialized.get(), facts);
      Compile(materialized.get());
    } else {
      Compile(module.get());
    }
  }
}
TEST_F(QwenModelTest, F32GdnGatesSelectOriginalNormalizedInputsIndependently) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(testing::LoadAlternatingQwenFixture(&original, nullptr, &error))
      << error;
  for (const auto &[alpha, beta] :
       std::vector<std::pair<uint32_t, uint32_t>>{{0, 0}, {0, 13}, {13, 0}}) {
    SCOPED_TRACE(std::to_string(alpha) + "/" + std::to_string(beta));
    const auto facts = testing::WithGdnGateFormats(original, alpha, beta);
    for (const char *provider :
         {"implementation_text.loom", "implementation.loombc"}) {
      SCOPED_TRACE(provider);
      auto module = MaterializeGates(facts, 3, provider);
      ASSERT_TRUE(module);
      InspectGdnGateInputs(module.get(), facts);
      if (alpha == beta)
        Compile(module.get());
    }
  }
}
TEST_F(QwenModelTest, WideGdnUsesFlatInputsAndLogicalMatrixCapacity) {
  model::ModelDescriptor original;
  std::string error;
  ASSERT_TRUE(testing::LoadAlternatingQwenFixture(&original, nullptr, &error))
      << error;
  for (const bool raw_gates : {false, true}) {
    const auto facts = testing::WithGdnGateFormats(original, raw_gates ? 0 : 13,
                                                   raw_gates ? 0 : 13);
    for (const uint64_t tokens : {17u, 64u, 129u, 512u}) {
      SCOPED_TRACE(tokens);
      SCOPED_TRACE(raw_gates);
      for (const char *provider :
           {"implementation_text.loom", "implementation.loombc"}) {
        SCOPED_TRACE(provider);
        auto module = MaterializeGates(facts, tokens, provider);
        ASSERT_TRUE(module);
        InspectGdnGateInputs(module.get(), facts, tokens);
        Compile(module.get());
      }
    }
  }
}
TEST_F(QwenModelTest, MixedGdnUsesOneF32AndCanonicalQ8Publication) {
  for (const bool mixed_packets : {false, true}) {
    const auto facts = testing::WithGdnGateFormats(
        testing::QwenModelFacts(true), mixed_packets ? 8 : 0,
        mixed_packets ? 8 : 0);
    for (const char *provider :
         {"implementation_text.loom", "implementation.loombc"}) {
      SCOPED_TRACE(provider);
      auto module = MaterializeGates(facts, 128, provider, true);
      ASSERT_TRUE(module);
      InspectGdnGateInputs(module.get(), facts, 128, mixed_packets);
    }
  }
}
TEST_F(QwenModelTest, AlteredScalarDataReachesAllGdnConsumers) {
  auto facts = testing::QwenModelFacts();
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(facts, "fixture", {}, &configuration, &error))
      << error;
  // U1 does not widen model admission. Change the linked leaf data only, so a
  // stale literal in any complete-layer consumer is nevertheless observable.
  const auto start =
      configuration.source.find("config.def @loom_port.model.rms_epsilon = ");
  ASSERT_NE(start, std::string::npos);
  configuration.source.replace(
      start, configuration.source.find('\n', start) - start,
      "config.def @loom_port.model.rms_epsilon = 0.00002 : f32");
  facts.rms_epsilon = 2e-5;
  for (const char *name :
       {"implementation_text.loom", "implementation.loombc"}) {
    auto module = MaterializeModel(configuration.source, name);
    ASSERT_TRUE(module);
    InspectParameters(module.get(), facts);
  }
}
TEST_F(QwenModelTest, IndependentAlternatingGgufUsesUnchangedCompleteBlocks) {
  model::ModelDescriptor facts;
  std::string error;
  ASSERT_TRUE(testing::LoadAlternatingQwenFixture(&facts, nullptr, &error))
      << error;
  ConfigurationFacts configuration;
  ASSERT_TRUE(DeriveConfiguration(facts, "independent.gguf", {3, 128},
                                  &configuration, &error))
      << error;
  for (const char *name :
       {"implementation_text.loom", "implementation.loombc"}) {
    auto config =
        Parse(configuration.source + ::hrx::loom_port::testing::StopFacts({}));
    auto implementation =
        Load(root + "/lib/architectures/qwen35/testing/model_test_" + name);
    auto module = Link(config.get(), implementation.get());
    ASSERT_TRUE(module);
    UnrollCommands(module.get());
    InspectCalls(module.get(), facts, 3);
    auto numerical = MaterializeModel(configuration.source, name);
    ASSERT_TRUE(numerical);
    InspectParameters(numerical.get(), facts, 128);
    Compile(module.get());
  }
}
TEST_F(QwenModelTest, ChangedGgufFactsReachTheNormalConstructor) {
  for (bool tied : {true, false}) {
    model::ModelDescriptor facts;
    std::string error;
    ASSERT_TRUE(testing::LoadAlternatingQwenFixture(&facts, nullptr, &error,
                                                    4096, 8, tied))
        << error;
    ConfigurationFacts configuration;
    ASSERT_TRUE(DeriveConfiguration(facts, "changed.gguf", {3, 128},
                                    &configuration, &error))
        << error;
    for (const char *name :
         {"implementation_text.loom", "implementation.loombc"}) {
      auto config = Parse(configuration.source +
                          ::hrx::loom_port::testing::StopFacts({}));
      auto implementation =
          Load(root + "/lib/architectures/qwen35/testing/model_test_" + name);
      auto module = Link(config.get(), implementation.get());
      ASSERT_TRUE(module);
      UnrollCommands(module.get());
      InspectCalls(module.get(), facts, 3);
      auto constructed = MaterializeModel(configuration.source, name);
      ASSERT_TRUE(constructed);
      InspectParameters(constructed.get(), facts, 128);
      Compile(constructed.get());
    }
  }
}
TEST_F(QwenModelTest, UnsupportedQueryEncodingFailsBeforeNumericalPublication) {
  model::ModelDescriptor facts;
  std::string error;
  ASSERT_TRUE(
      testing::LoadAlternatingQwenFixture(&facts, nullptr, &error, 4096, 0))
      << error;
  ConfigurationFacts configuration;
  // F32 is a valid GGUF tensor representation; no F32 matrix provider is
  // implemented by this operation. Reject at the operation, not an E preset.
  ASSERT_TRUE(DeriveConfiguration(facts, "unsupported.gguf", {3, 128},
                                  &configuration, &error))
      << error;
  for (const char *name :
       {"implementation_text.loom", "implementation.loombc"}) {
    loomc_module_t *raw = nullptr;
    EXPECT_FALSE(LinkConfiguredProducts(
        context, workspace,
        configuration.source + ::hrx::loom_port::testing::StopFacts({}),
        {root + "/lib/architectures/qwen35/testing/model_test_" + name,
         root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"generated.qwen_epoch"}, true, &raw, &error));
    EXPECT_EQ(raw, nullptr);
    EXPECT_FALSE(error.empty());
  }
}
TEST_F(QwenModelTest,
       UnsupportedConvolutionKeyHeadCountFailsBeforePublication) {
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "fixture",
                                  {3, 128}, &configuration, &error))
      << error;
  // A linked-data sensitivity probe, not a second coherent GGUF architecture:
  // the production convolution has K-channel assumptions for sixteen heads.
  const std::string prefix = "config.def @qwen.model.gdn_key_heads = ";
  const auto start = configuration.source.find(prefix);
  ASSERT_NE(start, std::string::npos);
  configuration.source.replace(start,
                               configuration.source.find('\n', start) - start,
                               prefix + "8 : index");
  for (const char *name :
       {"implementation_text.loom", "implementation.loombc"}) {
    loomc_module_t *raw = nullptr;
    EXPECT_FALSE(LinkConfiguredProducts(
        context, workspace,
        configuration.source + ::hrx::loom_port::testing::StopFacts({}),
        {root + "/lib/architectures/qwen35/testing/model_test_" + name,
         root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"generated.qwen_epoch"}, true, &raw, &error));
    EXPECT_EQ(raw, nullptr);
    EXPECT_FALSE(error.empty());
  }
}
TEST_F(QwenModelTest, SeparatePlatformScheduleMaterializesAcrossModules) {
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "immutable-gguf",
                                  {3, 128}, &configuration, &error))
      << error;
  ASSERT_NE(std::getenv("TEST_TMPDIR"), nullptr);
  const std::string temporary = std::getenv("TEST_TMPDIR");
  const auto bytecode =
      root +
      "/lib/architectures/qwen35/testing/model_test_implementation.loombc";
  auto implementation = Load(bytecode);
  const auto source = temporary + "/schedule_free.loom";
  loomc_module_serialize_options_t serialization{};
  serialization.format = LOOMC_SOURCE_FORMAT_TEXT;
  ASSERT_TRUE(Ok(loomc_module_serialize_to_path(
      implementation.get(), &serialization,
      loomc_make_cstring_view(source.c_str()), loomc_allocator_system())));
  for (const auto &input : {source, bytecode}) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProducts(
        context, workspace,
        configuration.source + ::hrx::loom_port::testing::StopFacts({}),
        {input, root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"generated.qwen_epoch"}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    for (const auto format :
         {LOOMC_SOURCE_FORMAT_TEXT, LOOMC_SOURCE_FORMAT_BYTECODE}) {
      serialization.format = format;
      const auto path = temporary + (format == LOOMC_SOURCE_FORMAT_TEXT
                                         ? "/separate_schedule.loom"
                                         : "/separate_schedule.loombc");
      ASSERT_TRUE(Ok(loomc_module_serialize_to_path(
          module.get(), &serialization, loomc_make_cstring_view(path.c_str()),
          loomc_allocator_system())));
      auto reloaded = Load(path);
      Compile(reloaded.get());
    }
  }
}
TEST_F(QwenModelTest, ExcludingPlatformSchedulePredicateFailsMaterialization) {
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "immutable-gguf",
                                  {3, 128}, &configuration, &error))
      << error;
  std::ifstream input(
      root + "/lib/platforms/amdgpu/gfx11/attention_h256_schedule.loom");
  ASSERT_TRUE(input);
  std::string schedule((std::istreambuf_iterator<char>(input)),
                       std::istreambuf_iterator<char>());
  const std::string predicate = "where [eq(%c256, 256)]";
  const auto position = schedule.find(predicate);
  ASSERT_NE(position, std::string::npos);
  ASSERT_EQ(schedule.find(predicate, position + predicate.size()),
            std::string::npos);
  schedule.replace(position, predicate.size(), "where [eq(%c256, 257)]");
  ASSERT_NE(std::getenv("TEST_TMPDIR"), nullptr);
  const auto path =
      std::string(std::getenv("TEST_TMPDIR")) + "/excluding_schedule.loom";
  {
    std::ofstream output(path);
    ASSERT_TRUE(output);
    output << schedule;
    output.close();
    ASSERT_TRUE(output);
  }
  loomc_module_t *raw = nullptr;
  EXPECT_FALSE(LinkConfiguredProducts(
      context, workspace,
      configuration.source + ::hrx::loom_port::testing::StopFacts({}),
      {root + "/lib/architectures/qwen35/testing/"
              "model_test_without_h256_schedule.loombc",
       root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
       root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
       root +
           "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
       root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc",
       path},
      {"generated.qwen_epoch"}, true, &raw, &error));
  Module module(raw, loomc_module_release);
  EXPECT_FALSE(module);
  EXPECT_NE(error.find("llm.attention.prefill_wmma_h256"), std::string::npos)
      << error;
}
TEST_F(QwenModelTest, MissingPlatformScheduleFailsFinalMaterialization) {
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "immutable-gguf",
                                  {}, &configuration, &error))
      << error;
  loomc_module_t *raw = nullptr;
  EXPECT_FALSE(LinkConfiguredProducts(
      context, workspace,
      configuration.source + ::hrx::loom_port::testing::StopFacts({}),
      {root + "/lib/architectures/qwen35/testing/"
              "model_test_without_h256_schedule.loombc",
       root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
       root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
       root +
           "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
       root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
      {"generated.qwen_epoch"}, true, &raw, &error));
  Module module(raw, loomc_module_release);
  EXPECT_FALSE(module);
  EXPECT_NE(error.find("llm.attention.prefill_wmma_h256"), std::string::npos)
      << error;
}
TEST_F(QwenModelTest, MissingLiveConfigurationAndProvidersFailStrictLink) {
  ConfigurationFacts configuration;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "immutable-gguf",
                                  {}, &configuration, &error))
      << error;
  auto implementation = Load(
      root +
      "/lib/architectures/qwen35/testing/model_test_implementation.loombc");
  ASSERT_TRUE(implementation);
  auto line =
      configuration.source.find("config.def @loom_port.serving.token_capacity");
  ASSERT_NE(line, std::string::npos);
  configuration.source.erase(line,
                             configuration.source.find('\n', line) - line + 1);
  auto missing =
      Parse(configuration.source + ::hrx::loom_port::testing::StopFacts({}));
  ASSERT_TRUE(missing);
  auto rejected = Link(missing.get(), implementation.get(), false);
  EXPECT_FALSE(rejected);
  ASSERT_TRUE(DeriveConfiguration(testing::QwenModelFacts(), "immutable-gguf",
                                  {}, &configuration, &error))
      << error;
  auto config =
      Parse(configuration.source + ::hrx::loom_port::testing::StopFacts({}));
  auto model_only = Load(root + "/lib/architectures/qwen35/model.loom");
  ASSERT_TRUE(config && model_only);
  rejected = Link(config.get(), model_only.get(), false);
  EXPECT_FALSE(rejected);
}
} // namespace
} // namespace hrx::loom_port
