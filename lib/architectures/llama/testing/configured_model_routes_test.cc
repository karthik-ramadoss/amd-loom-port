// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/architectures/llama/testing/configured_model_test_support.h"
namespace hrx::loom_port {
namespace {
class ConfiguredLlamaRoutesTest : public ConfiguredLlamaModelTest {
protected:
  void CheckRoute(uint64_t rows, int phase, bool attention,
                  ProductForm product) {
    auto print = [&](loomc_module_t *module) {
      loomc_source_t *raw = nullptr;
      EXPECT_TRUE(Ok(loomc_module_serialize_text_to_source(
          module, nullptr, loomc_allocator_system(), &raw)));
      if (!raw)
        return std::string{};
      std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> text(
          raw, loomc_source_release);
      const auto bytes = loomc_source_contents(raw);
      return std::string(reinterpret_cast<const char *>(bytes.data),
                         bytes.data_length);
    };
    auto occurrences = [](const std::string &text, const std::string &needle) {
      size_t count = 0, at = 0;
      while ((at = text.find(needle, at)) != std::string::npos) {
        ++count;
        at += needle.size();
      }
      return count;
    };
    const auto descriptor = testing::LlamaModelFacts(3072, 128256, 8192, 1);
    const bool text_product = product == ProductForm::kSource;
    const std::string label = std::string(attention ? "attention" : "ffn") +
                              "_c" + std::to_string(rows) + "_p" +
                              std::to_string(phase) +
                              (text_product ? "_source" : "_bc");
    SCOPED_TRACE(label);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "immutable-gguf", {rows, 1024},
                                    &facts, &error))
        << error;
    const std::string entry = "probe." + label;
    std::ostringstream extra;
    extra
        << (attention
                ? "command.decl @loom_port.llama.attention(%L:index,%phase:index,%C:index,%origin:offset) launch(%parameters:buffer,%normalized:buffer,%residual:buffer,%count:buffer,%control:buffer,%map:buffer,%cache:buffer)\n"
                : "command.decl @loom_port.llama.ffn(%L:index,%phase:index,%C:index) launch(%parameters:buffer,%residual:buffer,%count:buffer)\n");
    extra
        << "command.def public @" << entry
        << "() launch(%parameters:buffer,%normalized:buffer,%residual:buffer,%count:buffer,%control:buffer,%map:buffer,%cache:buffer) {\n"
        << "  %L=index.constant 0:index\n  %phase=index.constant " << phase
        << ":index\n  %C=index.constant " << rows
        << ":index\n  %origin=index.constant 12:offset\n";
    if (attention)
      extra
          << "  command.launch @loom_port.llama.attention[%L,%phase,%C,%origin](%parameters,%normalized,%residual,%count,%control,%map,%cache):[index,index,index,offset](buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n";
    else
      extra
          << "  command.launch @loom_port.llama.ffn[%L,%phase,%C](%parameters,%residual,%count):[index,index,index](buffer,buffer,buffer)\n";
    extra << "  command.return\n}\n";
    Module linked(nullptr, loomc_module_release);
    Link(facts,
         text_product ? "implementation_text.loom" : "implementation.loombc",
         &linked, true, extra.str(), entry.c_str());
    ASSERT_TRUE(linked);
    loomc_module_t *raw = nullptr;
    const bool expanded =
        LinkConfiguredProducts(context, workspace, print(linked.get()), {},
                               {entry.c_str()}, true, &raw, &error);
    Module materialized(raw, loomc_module_release);
    const char *dump = std::getenv("LOOM_PORT_PLATFORM_MATERIALIZATION_DIR");
    if (dump) {
      std::filesystem::create_directories(dump);
      std::ofstream(std::filesystem::path(dump) /
                    (label + ".configuration.loom"))
          << testing::StopFacts({128001, 128008, 128009}) << facts.source
          << extra.str();
    }
    if (!attention && phase == 1 && rows != 1) {
      EXPECT_FALSE(expanded);
      EXPECT_NE(error.find("loom_port.ffn.decode_rows"), std::string::npos)
          << error;
      if (dump)
        std::ofstream(std::filesystem::path(dump) / (label + ".rejection.txt"))
            << error;
      return;
    }
    ASSERT_TRUE(expanded) << error;
    ASSERT_TRUE(materialized);
    const std::string ir = print(materialized.get());
    const bool promoted = phase == 0 && rows > 16;
    const size_t scalar_preparations =
        occurrences(ir, "kernel.launch @llm.projection.prepare_scaled_f16[");
    const size_t vector_preparations = occurrences(
        ir, "kernel.launch @llm.projection.prepare_scaled_f16_vector4[");
    const size_t expected_vector =
        promoted && attention && rows % 64 == 0 ? 1 : 0;
    EXPECT_EQ(vector_preparations, expected_vector) << ir;
    const size_t pairs =
        occurrences(ir, "kernel.launch @llm.platform.paired_projection[");
    if (promoted) {
      EXPECT_EQ(scalar_preparations, (attention ? 2u : 1u) - expected_vector)
          << ir;
      EXPECT_EQ(pairs, attention ? 0u : 1u) << ir;
      if (attention)
        EXPECT_EQ(
            occurrences(ir,
                        "kernel.launch @llm.platform.regular_projection.codec"),
            4u)
            << ir;
      else
        EXPECT_EQ(occurrences(
                      ir, "kernel.launch @llm.projection.rmsnorm_scaled_f16["),
                  1u)
            << ir;
    } else {
      EXPECT_EQ(scalar_preparations, 0u) << ir;
      EXPECT_EQ(pairs, 0u) << ir;
      EXPECT_EQ(occurrences(
                    ir, "kernel.launch @llm.platform.regular_projection.codec"),
                0u)
          << ir;
      EXPECT_EQ(
          occurrences(ir, "kernel.launch @llm.projection.rmsnorm_scaled_f16["),
          0u)
          << ir;
    }
    loomc_module_interop_view_t view{};
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        materialized.get(), loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    const auto *root = Definition(view.module, entry.c_str());
    ASSERT_TRUE(root && loom_command_def_isa(root));
    const auto *block =
        loom_region_const_entry_block(loom_command_def_body(root));
    const int64_t physical = promoted ? ((rows + 63) / 64) * 64 : rows;
    std::multiset<int64_t> allocations;
    for (const auto *op = block->first_op; op; op = op->next_op) {
      if (loom_buffer_alloca_isa(op))
        allocations.insert(
            Constant(view.module, loom_buffer_alloca_byte_length(op)));
      if (!loom_kernel_launch_isa(op))
        continue;
      const auto callee = loom_kernel_launch_callee(op);
      const auto name = Text(
          view.module, view.module->symbols.entries[callee.symbol_id].name_id);
      const auto args = loom_kernel_launch_arguments(op);
      if (name.rfind("llm.platform.regular_projection.codec", 0) == 0) {
        ASSERT_GE(args.count, 2u);
        EXPECT_EQ(Constant(view.module, args.values[0]), rows);
        EXPECT_EQ(Constant(view.module, args.values[1]), physical);
      }
      if (name == "llm.platform.paired_projection") {
        ASSERT_GE(args.count, 4u);
        EXPECT_EQ(Constant(view.module, args.values[2]), rows);
        EXPECT_EQ(Constant(view.module, args.values[3]), physical);
      }
    }
    if (attention && promoted) {
      EXPECT_GE(allocations.count(physical * 3072 * 4), 2u);
      EXPECT_GE(allocations.count(physical * 1024 * 4), 2u);
      EXPECT_GE(allocations.count(rows * 3072 * 4), 2u);
    }
    if (dump) {
      const auto path = std::filesystem::path(dump) / (label + ".loombc");
      loomc_module_serialize_options_t options{};
      options.format = LOOMC_SOURCE_FORMAT_BYTECODE;
      ASSERT_TRUE(Ok(loomc_module_serialize_to_path(
          materialized.get(), &options, loomc_make_cstring_view(path.c_str()),
          loomc_allocator_system())));
      std::ofstream(std::filesystem::path(dump) / (label + ".loom")) << ir;
    }
  }
};

TEST_F(ConfiguredLlamaRoutesTest, PhaseZeroAttentionRoutes) {
  for (uint64_t rows : {1u, 16u, 17u, 128u, 512u})
    CheckRoute(rows, 0, true, ProductForm::kBytecode);
}

TEST_F(ConfiguredLlamaRoutesTest, PhaseZeroFfnRoutes) {
  for (uint64_t rows : {1u, 16u, 17u, 128u, 512u})
    CheckRoute(rows, 0, false, ProductForm::kBytecode);
}

TEST_F(ConfiguredLlamaRoutesTest, PhaseOneAttentionRoutes) {
  for (uint64_t rows : {1u, 16u, 17u, 128u, 512u})
    CheckRoute(rows, 1, true, ProductForm::kBytecode);
}

TEST_F(ConfiguredLlamaRoutesTest, PhaseOneFfnRoutes) {
  for (uint64_t rows : {1u, 16u, 17u, 128u, 512u})
    CheckRoute(rows, 1, false, ProductForm::kBytecode);
}

TEST_F(ConfiguredLlamaRoutesTest, SourceAndBytecodeBoundaryRoutesAgree) {
  for (bool attention : {true, false})
    for (uint64_t rows : {16u, 17u})
      CheckRoute(rows, 0, attention, ProductForm::kSource);
  for (uint64_t rows : {1u, 17u})
    CheckRoute(rows, 1, true, ProductForm::kSource);
  CheckRoute(1, 1, false, ProductForm::kSource);
  CheckRoute(17, 1, false, ProductForm::kSource);
}

} // namespace
} // namespace hrx::loom_port
