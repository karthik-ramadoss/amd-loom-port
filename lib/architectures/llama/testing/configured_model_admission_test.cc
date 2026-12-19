// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/architectures/llama/testing/configured_model_test_support.h"
namespace hrx::loom_port {
namespace {
TEST_F(ConfiguredLlamaModelTest,
       AlteredScalarDataReachesRotaryAndAttentionProviders) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::LlamaModelFacts(), "fixture", {},
                                  &facts, &error))
      << error;
  // Scalar leaf sensitivity does not widen full-model geometry admission.
  for (const auto &entry : std::vector<std::pair<std::string, std::string>>{
           {"loom_port.model.rotary_step", "0.75"},
           {"loom_port.model.attention_scale", "0.125"}}) {
    const auto start = facts.source.find("config.def @" + entry.first + " = ");
    ASSERT_NE(start, std::string::npos);
    facts.source.replace(start, facts.source.find('\n', start) - start,
                         "config.def @" + entry.first + " = " + entry.second +
                             " : f32");
  }
  for (const char *product :
       {"implementation_text.loom", "implementation.loombc"}) {
    Module module(nullptr, loomc_module_release);
    Link(facts, product, &module);
    ASSERT_TRUE(module);
    // LINK resolves configuration definitions but need not fold config.get.
    // Inspect the same canonicalized representation used by prepared products.
    loomc_pass_program_t *passes = nullptr;
    loomc_result_t *result = nullptr;
    ASSERT_TRUE(Ok(loomc_pass_program_create_from_pipeline_text(
        context, loomc_make_cstring_view("canonicalize"), nullptr,
        loomc_allocator_system(), &passes, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    result = nullptr;
    ASSERT_TRUE(
        Ok(loomc_pass_program_run(passes, workspace, module.get(), nullptr,
                                  loomc_allocator_system(), &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    loomc_pass_program_release(passes);
    loomc_module_interop_view_t view{};
    result = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module.get(), loomc_allocator_system(), &view, &result)));
    ASSERT_TRUE(result && loomc_result_succeeded(result))
        << Diagnostics(result);
    loomc_result_release(result);
    for (const auto &entry : std::vector<std::pair<const char *, float>>{
             {"llama32_rotary_query_head", 0.75f},
             {"llama32_publish_kv_head", 0.75f},
             {"llama32_attention_rows", 0.125f}}) {
      const auto *definition = Definition(view.module, entry.first);
      ASSERT_TRUE(definition) << entry.first;
      const loom_region_t *body = nullptr;
      const auto kind =
          loom_op_vtable_name(loom_op_vtable(view.module, definition));
      if (std::string(kind.data, kind.size) == "func.def") {
        ASSERT_EQ(definition->region_count, 1u);
        body = loom_op_regions(definition)[0];
      } else if (loom_kernel_def_isa(definition)) {
        body = loom_kernel_def_body(definition);
      }
      ASSERT_TRUE(body) << entry.first;
      size_t uses = 0;
      std::function<void(const loom_region_t *)> inspect =
          [&](const loom_region_t *region) {
            for (size_t b = 0; b < region->block_count; ++b)
              for (const auto *op = region->blocks[b]->first_op; op;
                   op = op->next_op) {
                const auto spelling =
                    loom_op_vtable_name(loom_op_vtable(view.module, op));
                if (std::string(spelling.data, spelling.size) ==
                    "template.apply") {
                  for (size_t i = 0; i < op->operand_count; ++i) {
                    const auto *operand = loom_module_value(
                        view.module, loom_op_const_operands(op)[i]);
                    // Buffer and position arguments have no defining operation.
                    // The public IR accessor requires excluding block
                    // arguments.
                    if (loom_value_is_block_arg(operand))
                      continue;
                    const auto *value = loom_value_def_op(operand);
                    if (!value || !loom_scalar_constant_isa(value))
                      continue;
                    const auto attribute = loom_scalar_constant_value(value);
                    if (attribute.kind == LOOM_ATTR_F64 &&
                        float(attribute.f64) == entry.second)
                      ++uses;
                  }
                }
                for (size_t i = 0; i < op->region_count; ++i)
                  inspect(loom_op_regions(op)[i]);
              }
          };
      inspect(body);
      EXPECT_GT(uses, 0u) << entry.first;
    }
  }
}
struct EmbeddingCase {
  uint64_t rows;
  uint64_t hidden;
  uint64_t vocabulary;
  uint32_t tag;
  uint64_t bytes;
  bool accepted;
};

class ConfiguredLlamaAdmissionTest : public ConfiguredLlamaModelTest {
protected:
  void SetUp() override {
    ConfiguredLlamaModelTest::SetUp();
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(testing::LlamaPlainModelFacts(), "asset",
                                    {}, &facts, &error))
        << error;
  }

  void CheckEmbeddingCase(const EmbeddingCase &c, ProductForm product) {
    const char *product_path = product == ProductForm::kSource
                                   ? "implementation_text.loom"
                                   : "implementation.loombc";
    SCOPED_TRACE(::testing::Message()
                 << product_path << " rows=" << c.rows << " hidden=" << c.hidden
                 << " vocab=" << c.vocabulary << " tag=" << c.tag
                 << " bytes=" << c.bytes);
    if (c.accepted) {
      uint64_t encoded_bytes = 0;
      ASSERT_TRUE(model::EncodedTensorByteSize(c.tag, c.hidden, c.vocabulary,
                                               &encoded_bytes));
      EXPECT_EQ(encoded_bytes, c.bytes);
    }
    // Root the real production operation directly. A full-model root would
    // let unrelated FFN/projection templates mask the intended failure.
    const std::string entry =
        "template.decl @llm.embedding.epoch_f32(%r:index,%h:index,%v:index,%t:index,%b:index,%e:buffer,%c:buffer,%i:buffer,%w:view<[%b]xi8>,%o:view<[%r]x[%h]xf32>)\n"
        "command.def @embedding.contract() launch(%e:buffer,%c:buffer,%i:buffer,%w:buffer,%o:buffer) {\n"
        " %r = index.constant " +
        std::to_string(c.rows) +
        " : index\n"
        " %h = index.constant " +
        std::to_string(c.hidden) +
        " : index\n"
        " %v = index.constant " +
        std::to_string(c.vocabulary) +
        " : index\n"
        " %t = index.constant " +
        std::to_string(c.tag) +
        " : index\n"
        " %b = index.constant " +
        std::to_string(c.bytes) +
        " : index\n"
        " %z = index.constant 0 : offset\n"
        " %table = buffer.view %w[%z] : buffer -> view<[%b]xi8>\n"
        " %out = buffer.view %o[%z] : buffer -> view<[%r]x[%h]xf32>\n"
        " template.apply<@llm.embedding.epoch_f32>(%r,%h,%v,%t,%b,%e,%c,%i,%table,%out) : (index,index,index,index,index,buffer,buffer,buffer,view<[%b]xi8>,view<[%r]x[%h]xf32>)\n"
        " command.return\n}\n";
    Module module(nullptr, loomc_module_release);
    Link(facts, product_path, &module, true, entry, "embedding.contract");
    ASSERT_TRUE(module);
    Compile(context, workspace, environment, module.get(), "embedding.contract",
            c.accepted);
  }

  ConfigurationFacts facts;
};

TEST_F(ConfiguredLlamaAdmissionTest,
       EmbeddingOperationAdmitsSupportedStaticFacts) {
  for (const auto c : {
           EmbeddingCase{8, 512, 3, 12, 864, true},
           EmbeddingCase{8, 512, 3, 13, 1056, true},
           EmbeddingCase{8, 512, 3, 14, 1260, true},
           EmbeddingCase{513, 256, 128257, 12, 18469008, true},
           EmbeddingCase{513, 256, 128257, 13, 22573232, true},
           EmbeddingCase{513, 256, 128257, 14, 26933970, true},
           EmbeddingCase{2048, 256, 3, 12, 432, true},
           EmbeddingCase{8, 512, 3, 8, 1632, true},
           EmbeddingCase{8, 32768, 3, 8, 104448, true},
           EmbeddingCase{8, 512, 3, 1, 3072, true},
       })
    CheckEmbeddingCase(c, ProductForm::kBytecode);
}

TEST_F(ConfiguredLlamaAdmissionTest,
       EmbeddingOperationRejectsInvalidStaticFacts) {
  for (const auto c : {
           EmbeddingCase{8, 33024, 3, 8, 105264, false},
           EmbeddingCase{8, 512, 3, 1, 3071, false},
           EmbeddingCase{8, 512, 3, 1, 3073, false},
           EmbeddingCase{8, 512, 3, 99, 3072, false},
           EmbeddingCase{8, 513, 3, 12, 864, false},
           EmbeddingCase{8, 512, 0, 12, 864, false},
           EmbeddingCase{0, 512, 3, 12, 864, false},
           EmbeddingCase{2049, 512, 3, 12, 864, false},
           EmbeddingCase{8, 512, 3, 14, 1259, false},
           EmbeddingCase{8, 512, 3, 14, 1261, false},
           EmbeddingCase{8, 256, 2147483649, 12, 309237645456, false},
           EmbeddingCase{8, 1099511627776, 2147483648, 14, 1, false},
           EmbeddingCase{8, 1152921504606846976, 1, 12, 648518346341351424,
                         false},
       })
    CheckEmbeddingCase(c, ProductForm::kBytecode);
}

TEST_F(ConfiguredLlamaAdmissionTest,
       EmbeddingProductFormsAgreeForRepresentativeFacts) {
  for (const auto c : {
           EmbeddingCase{8, 512, 3, 12, 864, true},
           EmbeddingCase{8, 512, 3, 1, 3072, true},
           EmbeddingCase{8, 512, 3, 1, 3071, false},
           EmbeddingCase{8, 1099511627776, 2147483648, 14, 1, false},
       })
    CheckEmbeddingCase(c, ProductForm::kSource);
}
TEST_F(ConfiguredLlamaModelTest, ServingPoolRemainsLateThroughMaterialization) {
  auto model = testing::LlamaModelFacts();
  model.layers.resize(1);
  ConfigurationSettings settings{8, 4096};
  settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(model, "asset", settings, &facts, &error))
      << error;
  const std::string config =
      facts.source + testing::StopFacts({128001, 128008, 128009});
  for (const auto *product :
       {"implementation_text.loom", "implementation.loombc"}) {
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProducts(
        context, workspace, config,
        {root + "/lib/architectures/llama/" + product,
         root + "/lib/platforms/amdgpu/gfx11/targets.loombc",
         root + "/lib/platforms/amdgpu/gfx11/wmma_abi.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_h128_implementation.loombc",
         root +
             "/lib/platforms/amdgpu/gfx11/attention_decode_implementation.loombc",
         root + "/lib/platforms/amdgpu/gfx11/projection/implementation.loombc"},
        {"generated.llama_epoch"}, true, &raw, &error, nullptr, nullptr,
        {{"loom_port.attention.pool_capacity", "4096"}}))
        << error;
    Module module(raw, loomc_module_release);
    for (bool bytecode : {false, true}) {
      loomc_source_t *source = nullptr;
      loomc_module_serialize_options_t options{};
      options.format =
          bytecode ? LOOMC_SOURCE_FORMAT_BYTECODE : LOOMC_SOURCE_FORMAT_TEXT;
      ASSERT_TRUE(Ok(loomc_module_serialize_to_source(
          module.get(), &options, loomc_allocator_system(), &source)));
      std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> owned(
          source, loomc_source_release);
      loomc_module_t *roundtrip = nullptr;
      loomc_result_t *result = nullptr;
      ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
          context, workspace, source, nullptr, loomc_allocator_system(),
          &roundtrip, &result)));
      ASSERT_TRUE(result && loomc_result_succeeded(result))
          << Diagnostics(result);
      loomc_result_release(result);
      Module reloaded(roundtrip, loomc_module_release);
      const bool source_product =
          std::string(product) == "implementation_text.loom";
      const char *capacity = source_product == !bytecode ? "4096" : "74880";
      ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
          context, workspace, reloaded.get(),
          {{"loom_port.attention.pool_capacity", capacity}}, &error))
          << error;
    }
  }
}
TEST_F(ConfiguredLlamaModelTest, LatePoolAdmissionRemainsStrict) {
  const auto check = [&](const std::string &declarations,
                         const hrx::loom::LateConfiguration &late,
                         bool accepted) {
    const auto text = declarations +
                      "func.def public @pool_probe() -> (index) {\n"
                      " %pool = config.get @pool : index\n"
                      " func.return %pool : index\n}\n";
    loomc_module_t *raw = nullptr;
    std::string error;
    EXPECT_EQ(LinkConfiguredProducts(
                  context, workspace, text, {},
                  declarations.find("@other_probe") == std::string::npos
                      ? std::vector<const char *>{"pool_probe"}
                      : std::vector<const char *>{"pool_probe", "other_probe"},
                  true, &raw, &error, nullptr, nullptr, late),
              accepted)
        << error;
    if (raw)
      loomc_module_release(raw);
  };
  check("config.decl @pool : index\n", {{"pool", "4096"}}, true);
  check("config.decl @pool : index\n", {}, false);
  check("config.decl @pool : f32\n", {{"pool", "4096"}}, false);
  check("config.decl @pool : index\n", {{"absent", "4096"}}, false);
  check("config.decl @pool : index\n", {{"pool", "4096"}, {"pool", "4096"}},
        false);
  check("config.decl @pool : index\n", {{"pool", "invalid"}}, false);
  check("config.def @pool = 4096 : index\n", {{"pool", "74880"}}, false);
  check(
      "config.decl @pool : index\nconfig.decl @other : index\n"
      "func.def public @other_probe() -> (index) {\n %o = config.get @other : index\n func.return %o : index\n}\n",
      {{"pool", "4096"}}, false);
}
TEST_F(ConfiguredLlamaModelTest, MissingLiveConfigOrProviderRejects) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(testing::LlamaModelFacts(), "asset", {},
                                  &facts, &error))
      << error;
  // The real relocatable product has its shared declarations. Omit its
  // platform implementations to isolate provider rejection from source parsing.
  loomc_module_t *missing_provider = nullptr;
  EXPECT_FALSE(LinkConfiguredProducts(
      context, workspace,
      facts.source + testing::StopFacts({128001, 128008, 128009}),
      {root + "/lib/architectures/llama/implementation.loombc"},
      {"generated.llama_epoch"}, true, &missing_provider, &error));
  EXPECT_EQ(missing_provider, nullptr);
  EXPECT_FALSE(error.empty());
  Module out(nullptr, loomc_module_release);
  const auto begin =
      facts.source.find("config.def @loom_port.model.hidden_size");
  ASSERT_NE(begin, std::string::npos);
  facts.source.erase(begin, facts.source.find('\n', begin) - begin + 1);
  Link(facts, "implementation.loombc", &out, false);
  EXPECT_FALSE(out);
}
} // namespace
} // namespace hrx::loom_port
