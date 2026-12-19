// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/architectures/llama/testing/configured_model_test_support.h"

namespace hrx::loom_port {

::testing::AssertionResult Ok(loomc_status_t status) {
  auto message = loomc_status_message(status);
  std::string copy(message.data ? message.data : "", message.size);
  bool ok = loomc_status_is_ok(status);
  loomc_status_free(status);
  return ok ? ::testing::AssertionSuccess()
            : ::testing::AssertionFailure() << copy;
}
std::string Diagnostics(loomc_result_t *result) {
  std::string text;
  if (!result)
    return "no result";
  for (size_t i = 0; i < loomc_result_diagnostic_count(result); ++i) {
    auto *d = loomc_result_diagnostic_at(result, i);
    text.append(d->message.data, d->message.size);
    text += '\n';
  }
  return text;
}
void Compile(loomc_context_t *context, loomc_workspace_t *workspace,
             loomc_target_environment_t *environment, loomc_module_t *module,
             const char *name, bool expect_success) {
  std::vector<loomc_request_t *> requests;
  loomc_target_profile_t *profile = nullptr;
  ASSERT_TRUE(Ok(loomc_target_profile_select(
      environment, loomc_make_cstring_view("amdgpu:gfx1100"),
      loomc_allocator_system(), &profile)));
  auto root = loomc_make_cstring_view(name);
  loomc_cmd_program_module_options_t options{};
  options.type = LOOMC_STRUCTURE_TYPE_CMD_PROGRAM_MODULE_OPTIONS;
  options.structure_size = sizeof(options);
  options.root_symbols = &root;
  options.root_symbol_count = 1;
  options.target_profile = profile;
  options.request_sink.publish = [](void *user, loomc_request_t *request) {
    static_cast<std::vector<loomc_request_t *> *>(user)->push_back(request);
    return loomc_ok_status();
  };
  options.request_sink.user_data = &requests;
  loomc_product_t *product = nullptr;
  loomc_result_t *result = nullptr;
  const auto build_status = loomc_cmd_program_product_build_module(
      workspace, module, &options, loomc_allocator_system(), &product, &result);
  const bool built = loomc_status_is_ok(build_status) && result &&
                     loomc_result_succeeded(result) && product;
  loomc_status_free(build_status);
  if (!built) {
    EXPECT_FALSE(expect_success) << Diagnostics(result);
    // Rejection may originate in the operation or its shared encoding/extent
    // admission helpers; unrelated materialization failures are not evidence.
    if (!expect_success)
      EXPECT_NE(Diagnostics(result).find("llm.embedding."), std::string::npos)
          << Diagnostics(result);
    if (result)
      loomc_result_release(result);
    if (product)
      loomc_product_release(product);
    for (auto *request : requests)
      loomc_request_release(request);
    loomc_target_profile_release(profile);
    return;
  }
  if (result)
    loomc_result_release(result);
  if (product)
    loomc_product_release(product);
  EXPECT_FALSE(requests.empty());
  loomc_compiler_t *compiler = nullptr;
  ASSERT_TRUE(Ok(loomc_compiler_create(context, nullptr,
                                       loomc_allocator_system(), &compiler)));
  bool rejected = false;
  for (auto *request : requests) {
    loomc_module_t *leaf = nullptr;
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context, workspace, loomc_request_source(request), nullptr,
        loomc_allocator_system(), &leaf, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    result = nullptr;
    loomc_compile_artifact_options_t compile{};
    compile.type = LOOMC_STRUCTURE_TYPE_COMPILE_ARTIFACT_OPTIONS;
    compile.structure_size = sizeof(compile);
    compile.target_profile = profile;
    const auto compile_status =
        loomc_compile_artifact(compiler, workspace, nullptr, leaf, &compile,
                               loomc_allocator_system(), &result);
    const bool accepted = loomc_status_is_ok(compile_status) && result &&
                          loomc_result_succeeded(result);
    loomc_status_free(compile_status);
    if (expect_success) {
      EXPECT_TRUE(accepted) << Diagnostics(result);
    } else if (!accepted) {
      rejected = true;
      EXPECT_NE(Diagnostics(result).find("llm.embedding."), std::string::npos)
          << Diagnostics(result);
    }
    if (result && loomc_result_succeeded(result)) {
      EXPECT_GT(loomc_result_artifact_count(result), 0u);
    }
    if (result)
      loomc_result_release(result);
    loomc_module_release(leaf);
    loomc_request_release(request);
  }
  if (!expect_success)
    EXPECT_TRUE(rejected);
  loomc_compiler_release(compiler);
  loomc_target_profile_release(profile);
}

void ConfiguredLlamaModelTest::SetUp() {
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
  const char *directory = std::getenv("TEST_SRCDIR");
  const char *name = std::getenv("TEST_WORKSPACE");
  ASSERT_NE(directory, nullptr);
  ASSERT_NE(name, nullptr);
  root = std::string(directory) + "/" + name;
}

void ConfiguredLlamaModelTest::TearDown() {
  if (workspace)
    loomc_workspace_release(workspace);
  if (context)
    loomc_context_release(context);
  if (environment)
    loomc_target_environment_release(environment);
}

std::string ConfiguredLlamaModelTest::Text(const loom_module_t *module,
                                           loom_string_id_t id) {
  auto text = loom_string_table_get(&module->strings, id);
  return std::string(text.data, text.size);
}

const loom_op_t *
ConfiguredLlamaModelTest::Definition(const loom_module_t *module,
                                     const char *name) {
  for (size_t i = 0; i < module->symbols.count; ++i) {
    const auto &symbol = module->symbols.entries[i];
    if (symbol.name_id != LOOM_STRING_ID_INVALID &&
        Text(module, symbol.name_id) == name)
      return symbol.defining_op;
  }
  return nullptr;
}

int64_t ConfiguredLlamaModelTest::Constant(const loom_module_t *module,
                                           loom_value_id_t value) {
  auto *op = loom_value_def_op(loom_module_value(module, value));
  EXPECT_TRUE(op && loom_index_constant_isa(op));
  if (!op || !loom_index_constant_isa(op))
    return -1;
  auto attribute = loom_index_constant_value(op);
  EXPECT_EQ(attribute.kind, LOOM_ATTR_I64);
  return attribute.i64;
}

void ConfiguredLlamaModelTest::InspectPrepared(
    loomc_module_t *module, const model::ModelDescriptor &descriptor) {
  const size_t layers = descriptor.layers.size();
  const uint64_t hidden = descriptor.embedding_width;
  const uint64_t vocabulary = descriptor.vocabulary_size;
  loomc_module_interop_view_t view{};
  loomc_result_t *result = nullptr;
  ASSERT_TRUE(Ok(loomc_module_get_interop_view(module, loomc_allocator_system(),
                                               &view, &result)));
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  const auto *epoch = Definition(view.module, "generated.llama_epoch");
  ASSERT_TRUE(epoch && loom_command_def_isa(epoch));
  const auto *epoch_body =
      loom_region_const_entry_block(loom_command_def_body(epoch));
  ASSERT_EQ(epoch_body->arg_count, 7u);
  std::vector<const loom_op_t *> boundary;
  for (const auto *op = epoch_body->first_op; op; op = op->next_op)
    if (loom_buffer_alloca_isa(op) || loom_command_launch_isa(op) ||
        loom_kernel_launch_isa(op))
      boundary.push_back(op);
  ASSERT_EQ(boundary.size(), 3u);
  ASSERT_TRUE(loom_buffer_alloca_isa(boundary[0]));
  EXPECT_EQ(Constant(view.module, loom_buffer_alloca_byte_length(boundary[0])),
            16);
  const auto selected_ids = loom_op_const_results(boundary[0])[0];
  ASSERT_TRUE(loom_command_launch_isa(boundary[1]));
  EXPECT_EQ(Text(view.module,
                 view.module->symbols
                     .entries[loom_command_launch_callee(boundary[1]).symbol_id]
                     .name_id),
            "loom_port.model.model");
  const auto model_args = loom_command_launch_bindings(boundary[1]);
  ASSERT_EQ(model_args.count, 7u);
  for (size_t j = 0; j < 6; ++j)
    EXPECT_EQ(model_args.values[j], epoch_body->arg_ids[j]);
  EXPECT_EQ(model_args.values[6], selected_ids);
  ASSERT_TRUE(loom_kernel_launch_isa(boundary[2]));
  EXPECT_EQ(Text(view.module,
                 view.module->symbols
                     .entries[loom_kernel_launch_callee(boundary[2]).symbol_id]
                     .name_id),
            "loom_port_publish_epoch_id");
  const auto publication_args = loom_kernel_launch_arguments(boundary[2]);
  ASSERT_EQ(publication_args.count, 3u);
  EXPECT_EQ(publication_args.values[0], epoch_body->arg_ids[2]);
  EXPECT_EQ(publication_args.values[1], selected_ids);
  EXPECT_EQ(publication_args.values[2], epoch_body->arg_ids[6]);
  const auto *model = Definition(view.module, "loom_port.model.model");
  ASSERT_TRUE(model && loom_command_def_isa(model));
  const auto *wrapper =
      loom_region_const_entry_block(loom_command_def_body(model));
  ASSERT_EQ(wrapper->arg_count, 7u);
  std::vector<const loom_op_t *> execution_calls;
  for (const auto *op = wrapper->first_op; op; op = op->next_op)
    if (loom_command_launch_isa(op))
      execution_calls.push_back(op);
  ASSERT_EQ(execution_calls.size(), 1u);
  const auto *call = execution_calls.front();
  EXPECT_EQ(
      Text(view.module, view.module->symbols
                            .entries[loom_command_launch_callee(call).symbol_id]
                            .name_id),
      "loom_port.model.execute");
  const auto execution_rows = loom_command_launch_specializations(call);
  ASSERT_EQ(execution_rows.count, 1u);
  const auto rows = Constant(view.module, execution_rows.values[0]);
  EXPECT_GT(rows, 0);
  EXPECT_LE(rows, 512);
  const auto execution_args = loom_command_launch_bindings(call);
  ASSERT_EQ(execution_args.count, 7u);
  for (size_t j = 0; j < 7; ++j)
    EXPECT_EQ(execution_args.values[j], wrapper->arg_ids[j]);
  const auto *execute = Definition(view.module, "loom_port.model.execute");
  ASSERT_TRUE(execute && loom_command_def_isa(execute));
  const auto *body =
      loom_region_const_entry_block(loom_command_def_body(execute));
  ASSERT_EQ(body->arg_count, 8u);

  size_t layer_sequence_calls = 0;
  for (const auto *op = body->first_op; op; op = op->next_op) {
    const bool application = loom_template_apply_isa(op);
    if (!application && !loom_template_call_isa(op))
      continue;
    const auto callee = application ? loom_template_apply_family(op)
                                    : loom_template_call_callee(op);
    ASSERT_LT(callee.symbol_id, view.module->symbols.count);
    const auto name = Text(
        view.module, view.module->symbols.entries[callee.symbol_id].name_id);
    if (name != "loom_port.decoder.run_layers" &&
        name != "loom_port_decoder_run_layers")
      continue;
    ++layer_sequence_calls;
    const auto args = application ? loom_template_apply_operands(op)
                                  : loom_template_call_operands(op);
    ASSERT_EQ(args.count, 12u);
    EXPECT_EQ(args.values[0], body->arg_ids[0]);
    EXPECT_EQ(Constant(view.module, args.values[2]), 0);
    EXPECT_EQ(Constant(view.module, args.values[3]), 12);
    // The prepared flag and first-layer input come from the same embedding
    // preparation call, before the original parameter and state bindings.
    const auto *initial_input =
        loom_value_def_op(loom_module_value(view.module, args.values[4]));
    ASSERT_TRUE(initial_input && (loom_template_apply_isa(initial_input) ||
                                  loom_template_call_isa(initial_input)));
    ASSERT_EQ(initial_input->result_count, 2u);
    EXPECT_EQ(args.values[4], loom_op_const_results(initial_input)[0]);
    EXPECT_EQ(args.values[5], loom_op_const_results(initial_input)[1]);
    for (size_t i = 0; i < 5; ++i)
      EXPECT_EQ(args.values[i + 6], body->arg_ids[i + 1]);
    const auto *count_alloc =
        loom_value_def_op(loom_module_value(view.module, args.values[11]));
    ASSERT_TRUE(count_alloc && loom_buffer_alloca_isa(count_alloc));
    EXPECT_EQ(
        Constant(view.module, loom_buffer_alloca_byte_length(count_alloc)), 12);
  }
  EXPECT_EQ(layer_sequence_calls, 1u);
  // Inspect the production materializer, which specializes command routes
  // before target compilation expands device-only callable bodies.
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(Ok(
      loomc_module_clone(module, workspace, loomc_allocator_system(), &raw)));
  std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> expanded(
      raw, loomc_module_release);
  {
    loomc_source_t *raw_source = nullptr;
    ASSERT_TRUE(Ok(loomc_module_serialize_text_to_source(
        module, nullptr, loomc_allocator_system(), &raw_source)));
    std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> source(
        raw_source, loomc_source_release);
    const auto contents = loomc_source_contents(source.get());
    const std::string text(reinterpret_cast<const char *>(contents.data),
                           contents.data_length);
    loomc_module_t *normalized = nullptr;
    std::string error;
    ASSERT_TRUE(LinkConfiguredProducts(context, workspace, text, {},
                                       {"generated.llama_epoch"}, true,
                                       &normalized, &error))
        << error;
    expanded.reset(normalized);
  }
  result = nullptr;
  ASSERT_TRUE(Ok(loomc_module_get_interop_view(
      expanded.get(), loomc_allocator_system(), &view, &result)));
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  const auto *root = Definition(view.module, "generated.llama_epoch");
  ASSERT_TRUE(root && loom_command_def_isa(root));
  std::vector<std::string> keys;
  std::set<std::string> global_keys;
  std::set<std::string> embedding_kernels;
  size_t embedding_count = 0;
  size_t raw_projections = 0, fixed_raw_heads = 0, activation_packs = 0;
  size_t pending_projections = 0;
  std::multiset<std::string> observed_launches;
  uint32_t embedding_tag = 0;
  for (const auto &binding : descriptor.globals)
    if (binding.role == "token_embedding")
      embedding_tag = binding.tensor.storage_type;
  std::function<void(const loom_region_t *)> collect =
      [&](const loom_region_t *region) {
        for (size_t b = 0; b < region->block_count; ++b)
          for (const auto *op = region->blocks[b]->first_op; op;
               op = op->next_op) {
            const auto spelling =
                loom_op_vtable_name(loom_op_vtable(view.module, op));
            if (std::string(spelling.data, spelling.size) == "template.apply")
              ++pending_projections;
            if (loom_command_parameter_isa(op)) {
              auto key = Text(view.module, loom_command_parameter_pattern(op));
              auto substitutions = loom_command_parameter_substitutions(op);
              for (size_t i = 0; i < substitutions.count; ++i) {
                auto position = key.find("{}");
                EXPECT_NE(position, std::string::npos);
                if (position != std::string::npos)
                  key.replace(position, 2,
                              std::to_string(Constant(
                                  view.module, substitutions.values[i])));
              }
              if (key.rfind("blk.", 0) == 0)
                keys.push_back(std::move(key));
              else
                global_keys.insert(std::move(key));
            }
            if (loom_kernel_launch_isa(op)) {
              const auto callee = loom_kernel_launch_callee(op);
              const auto name =
                  Text(view.module,
                       view.module->symbols.entries[callee.symbol_id].name_id);
              observed_launches.insert(name);
              if (name == "llm.projection.f16_rows_kernel") {
                ++raw_projections;
                const auto args = loom_kernel_launch_arguments(op);
                ASSERT_EQ(args.count, 8u);
                const auto *fixed_op = loom_value_def_op(
                    loom_module_value(view.module, args.values[2]));
                ASSERT_TRUE(fixed_op && loom_scalar_constant_isa(fixed_op));
                const auto fixed_attr = loom_scalar_constant_value(fixed_op);
                ASSERT_EQ(fixed_attr.kind, LOOM_ATTR_I64);
                const auto fixed = fixed_attr.i64;
                if (fixed == 1) {
                  ++fixed_raw_heads;
                  EXPECT_EQ(Constant(view.module, args.values[1]), vocabulary);
                } else {
                  EXPECT_EQ(fixed, -1);
                }
              }
              if (name.rfind("ggml_quantize_q8_1_x4", 0) == 0)
                ++activation_packs;
              if (name == "llm.token_embedding_epoch_f32") {
                ++embedding_count;
                embedding_kernels.insert(name);
                const auto workloads = loom_kernel_launch_workloads(op);
                ASSERT_EQ(workloads.count, 1u);
                EXPECT_EQ(Constant(view.module, workloads.values[0]), rows);
                const auto args = loom_kernel_launch_arguments(op);
                ASSERT_EQ(args.count, 8u);
                EXPECT_EQ(Constant(view.module, args.values[0]), hidden);
                EXPECT_EQ(Constant(view.module, args.values[1]), vocabulary);
                EXPECT_EQ(Constant(view.module, args.values[2]), embedding_tag);
              }
            }
            for (size_t i = 0; i < op->region_count; ++i)
              collect(loom_op_regions(op)[i]);
          }
      };
  collect(loom_command_def_body(root));
  std::vector<std::string> expected;
  for (size_t i = 0; i < layers; ++i)
    for (const char *suffix :
         {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm",
          "ffn_gate", "ffn_up", "ffn_down"})
      expected.push_back("blk." + std::to_string(i) + "." + suffix + ".weight");
  EXPECT_EQ(keys, expected);
  std::set<std::string> expected_globals;
  for (const auto &binding : descriptor.globals) {
    expected_globals.insert(binding.tensor.name);
  }
  EXPECT_EQ(global_keys, expected_globals);
  EXPECT_EQ(embedding_count, 1u);
  if (embedding_tag == 1) {
    EXPECT_EQ(pending_projections, 0u);
    std::ostringstream launches;
    const size_t expected_raw = rows > 16 ? 1 : layers * 7 + 1;
    if (raw_projections != expected_raw)
      for (const auto &name : observed_launches)
        launches << name << '\n';
    EXPECT_EQ(raw_projections, expected_raw) << launches.str();
    if (rows > 16) {
      EXPECT_EQ(
          observed_launches.count("llm.platform.regular_projection.codec1"),
          layers * 5);
      EXPECT_EQ(observed_launches.count("llm.platform.paired_projection"),
                layers);
    }
    EXPECT_EQ(fixed_raw_heads, 1u);
    EXPECT_EQ(activation_packs, 0u);
  }
  EXPECT_EQ(embedding_kernels,
            std::set<std::string>{"llm.token_embedding_epoch_f32"});
}

void ConfiguredLlamaModelTest::Link(const ConfigurationFacts &facts,
                                    const char *product, Module *out,
                                    bool success,
                                    const std::string &extra_source,
                                    const char *entry_symbol) {
  loomc_source_options_t source_options{};
  source_options.format = LOOMC_SOURCE_FORMAT_TEXT;
  source_options.storage = LOOMC_SOURCE_STORAGE_COPY;
  source_options.identifier =
      loomc_make_cstring_view("llama-model-test-config");
  // Plain descriptor fixture: explicit publication identities are test data,
  // while the public builder derives these from its real GGUF vocabulary.
  const std::string source_text =
      ::hrx::loom_port::testing::StopFacts({128001, 128008, 128009}) +
      facts.source + extra_source;
  source_options.contents =
      loomc_make_byte_span(source_text.data(), source_text.size());
  loomc_source_t *source = nullptr;
  ASSERT_TRUE(Ok(
      loomc_source_create(&source_options, loomc_allocator_system(), &source)));
  loomc_module_t *raw_config = nullptr;
  loomc_result_t *result = nullptr;
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
      context, workspace, source, nullptr, loomc_allocator_system(),
      &raw_config, &result)));
  Module config(raw_config, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  loomc_source_release(source);
  loomc_module_t *raw_product = nullptr;
  result = nullptr;
  auto path = root + "/lib/architectures/llama/" + product;
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
      context, workspace, loomc_make_cstring_view(path.c_str()), nullptr,
      loomc_allocator_system(), &raw_product, &result)));
  Module implementation(raw_product, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  loomc_module_t *raw_targets = nullptr;
  result = nullptr;
  const auto target_path = root + "/lib/platforms/amdgpu/gfx11/targets.loombc";
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
      context, workspace, loomc_make_cstring_view(target_path.c_str()), nullptr,
      loomc_allocator_system(), &raw_targets, &result)));
  Module targets(raw_targets, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  // This standalone native-link fixture supplies its platform providers
  // explicitly, including the sole owner of split-context definitions.
  loomc_module_t *raw_projection = nullptr;
  result = nullptr;
  const auto projection_path =
      root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc";
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
      context, workspace, loomc_make_cstring_view(projection_path.c_str()),
      nullptr, loomc_allocator_system(), &raw_projection, &result)));
  Module projection(raw_projection, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  loomc_module_t *raw_attention = nullptr;
  result = nullptr;
  const auto attention_path =
      root + "/lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc";
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
      context, workspace, loomc_make_cstring_view(attention_path.c_str()),
      nullptr, loomc_allocator_system(), &raw_attention, &result)));
  Module attention(raw_attention, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  loomc_module_t *raw_decode = nullptr;
  result = nullptr;
  const auto decode_path =
      root +
      "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc";
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
      context, workspace, loomc_make_cstring_view(decode_path.c_str()), nullptr,
      loomc_allocator_system(), &raw_decode, &result)));
  Module decode(raw_decode, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  loomc_module_t *raw_wmma = nullptr;
  result = nullptr;
  const auto wmma_path = root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc";
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
      context, workspace, loomc_make_cstring_view(wmma_path.c_str()), nullptr,
      loomc_allocator_system(), &raw_wmma, &result)));
  Module wmma(raw_wmma, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  loomc_linker_t *raw_linker = nullptr;
  ASSERT_TRUE(Ok(loomc_linker_create(context, nullptr, loomc_allocator_system(),
                                     &raw_linker)));
  std::unique_ptr<loomc_linker_t, decltype(&loomc_linker_release)> linker(
      raw_linker, loomc_linker_release);
  const loomc_link_module_provider_t providers[] = {
      {config.get(), loomc_make_cstring_view("configuration"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {implementation.get(), loomc_make_cstring_view("implementation"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {targets.get(), loomc_make_cstring_view("platform"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {projection.get(), loomc_make_cstring_view("scaled-F16 projection"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {attention.get(), loomc_make_cstring_view("H128 attention"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {wmma.get(), loomc_make_cstring_view("WMMA ABI"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {decode.get(), loomc_make_cstring_view("singleton decode attention"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT}};
  const loomc_string_view_t roots[] = {loomc_make_cstring_view(entry_symbol)};
  loomc_link_options_t options{};
  options.type = LOOMC_STRUCTURE_TYPE_LINK_OPTIONS;
  options.structure_size = sizeof(options);
  options.mode = LOOMC_LINK_MODE_LINK;
  options.module_providers = providers;
  options.module_provider_count = std::size(providers);
  options.root_symbols = roots;
  options.root_symbol_count = 1;
  options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
  loomc_module_t *raw = nullptr;
  result = nullptr;
  const auto status =
      loomc_link_module(linker.get(), workspace, &options, &raw, &result);
  Module linked(raw, loomc_module_release);
  const bool accepted = loomc_status_is_ok(status) && result &&
                        loomc_result_succeeded(result) && linked;
  if (success)
    EXPECT_TRUE(accepted) << Diagnostics(result);
  else
    EXPECT_FALSE(accepted);
  loomc_status_free(status);
  if (result)
    loomc_result_release(result);
  if (accepted)
    *out = std::move(linked);
}

void ConfiguredLlamaModelTest::Build(const model::ModelDescriptor &descriptor,
                                     uint64_t rows,
                                     BuildOptions build_options) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(descriptor, "immutable-gguf", {rows, 576},
                                  &facts, &error))
      << error;
  Module built(nullptr, loomc_module_release);
  Link(facts,
       build_options.product == ProductForm::kSource
           ? "implementation_text.loom"
           : "implementation.loombc",
       &built);
  ASSERT_TRUE(built);
  loomc_pass_program_t *raw_passes = nullptr;
  loomc_result_t *result = nullptr;
  // Match the production command-only unroll scope. Generic device matrix
  // loops retain their own target-compilation schedule.
  const std::string pipeline_text = R"loom(
pass.pipeline<module> @prepare pipeline {
  for func {
    canonicalize
    where op(name = "command.def") {
      unroll-scf-for
    }
    canonicalize
  }
}
)loom";
  loomc_source_options_t pipeline_options{};
  pipeline_options.format = LOOMC_SOURCE_FORMAT_TEXT;
  pipeline_options.storage = LOOMC_SOURCE_STORAGE_COPY;
  pipeline_options.identifier = loomc_make_cstring_view("llama-test-passes");
  pipeline_options.contents =
      loomc_make_byte_span(pipeline_text.data(), pipeline_text.size());
  loomc_source_t *raw_pipeline_source = nullptr;
  ASSERT_TRUE(Ok(loomc_source_create(
      &pipeline_options, loomc_allocator_system(), &raw_pipeline_source)));
  std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)>
      pipeline_source(raw_pipeline_source, loomc_source_release);
  loomc_module_t *raw_pipeline = nullptr;
  ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
      context, workspace, pipeline_source.get(), nullptr,
      loomc_allocator_system(), &raw_pipeline, &result)));
  Module pipeline(raw_pipeline, loomc_module_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  result = nullptr;
  ASSERT_TRUE(Ok(loomc_pass_program_create_from_module_symbol(
      pipeline.get(), loomc_make_cstring_view("prepare"), nullptr,
      loomc_allocator_system(), &raw_passes, &result)));
  std::unique_ptr<loomc_pass_program_t, decltype(&loomc_pass_program_release)>
      passes(raw_passes, loomc_pass_program_release);
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  result = nullptr;
  ASSERT_TRUE(
      Ok(loomc_pass_program_run(passes.get(), workspace, built.get(), nullptr,
                                loomc_allocator_system(), &result)));
  ASSERT_TRUE(result && loomc_result_succeeded(result)) << Diagnostics(result);
  loomc_result_release(result);
  InspectPrepared(built.get(), descriptor);
  facts = {}; // linked source owns its configuration independently.
  std::vector<loomc_source_format_t> formats;
  if (build_options.roundtrip != RoundtripPolicy::kBytecodeOnly)
    formats.push_back(LOOMC_SOURCE_FORMAT_TEXT);
  if (build_options.roundtrip != RoundtripPolicy::kSourceOnly)
    formats.push_back(LOOMC_SOURCE_FORMAT_BYTECODE);
  for (auto format : formats) {
    loomc_module_serialize_options_t options{};
    options.format = format;
    loomc_source_t *source = nullptr;
    ASSERT_TRUE(Ok(loomc_module_serialize_to_source(
        built.get(), &options, loomc_allocator_system(), &source)));
    loomc_module_t *loaded = nullptr;
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context, workspace, source, nullptr, loomc_allocator_system(), &loaded,
        &result)));
    Module roundtrip(loaded, loomc_module_release);
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_source_release(source);
    if (build_options.compile == CompilePolicy::kCompileBytecode &&
        format == LOOMC_SOURCE_FORMAT_BYTECODE) {
      Compile(context, workspace, environment, loaded, "generated.llama_epoch");
    }
  }
}

} // namespace hrx::loom_port
