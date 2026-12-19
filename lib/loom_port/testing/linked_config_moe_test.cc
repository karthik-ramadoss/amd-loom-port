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
#include "lib/loom_port/testing/bailingmoe3_fixture.h"
#include "lib/loom_port/testing/qwen_routed_gdn_fixture.h"
#include "lib/loom_port/testing/laguna_fixture.h"
#include "lib/loom_port/testing/minicpm5_moe_fixture.h"
#include "lib/loom_port/testing/publication_fixture.h"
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
#include <tuple>

namespace {
using namespace hrx::loom_port;
using namespace loom_port_linked_config;

TEST_P(LinkedConfigTest, NemotronExpertActivationCompilesOnGfx11) {
  const auto module = Link(
      R"loom(
kernel.decl @nemotron.relu_squared(%rows: index, %width: index, %repeat: index) launch(%rows_arg: index, %width_arg: index, %repeat_arg: index, %count: buffer, %values: buffer)
command.def public @proof.root() launch(%count: buffer, %values: buffer) {
  %rows = index.constant 2048 : index
  %width = index.constant 2048 : index
  %repeat = index.constant 4 : index
  kernel.launch @nemotron.relu_squared[%rows, %width, %repeat](%rows, %width, %repeat, %count, %values) : [index, index, index](index, index, index, buffer, buffer)
  command.return
}
)loom",
      {Fragment("lib/architectures/nemotron_h", "implementation"),
       Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_TRUE(module);
  for (auto target : {"amdgpu:gfx1100", "amdgpu:gfx1151"}) {
    SCOPED_TRACE(target);
    Observe(module.get(), "nemotron-expert-activation", true, {}, "proof.root",
            false, false, target);
  }
}

TEST_P(LinkedConfigTest, MetadataSelectsRoutedLlamaAndCorrectedWideFanout) {
  for (auto catalog : {hrx::loom_port::testing::LlamaRoutedCatalog(),
                       hrx::loom_port::testing::LlamaRoutedCatalog(4096, 14336),
                       hrx::loom_port::testing::laguna::Catalog(
                           5, 48, 64, 512, false, 1, 8192, 512, 10)}) {
    const auto &family = catalog.architecture;
    SCOPED_TRACE(family);
    hrx::model::ModelDescriptor descriptor;
    std::string error;
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
        << error;
    ConfigurationFacts facts;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {17, 32768}, &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment(("lib/architectures/" + family).c_str(), "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts(family, *platform))
      products.push_back(Product(provider));
    const auto root = "generated." + family + "_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products, {root.c_str()},
        true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(text.find(family == "llama"
                            ? "kernel.launch @llm.routing.softmax_topk"
                            : "kernel.launch @llm.routing.sigmoid_topk"),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.experts.indexed_"),
              std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Mxfp4DecodeResidualGeneralizesAlignedWidths) {
  const std::vector<std::string> products = {
      Fragment("lib/architectures/gpt-oss", "implementation"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
  };
  const std::string source = R"loom(
template.decl @llm.ffn.mxfp4_decode_residual(%C: index, %D: index, %F: index, %X: index, %GU: index, %DB: index, %count: view<3xi32>, %ids: view<[%C]x4xi32>, %weights: view<[%C]x4xf32>, %input: view<[%C]x[%D]xf32>, %gate: view<[%GU]xi8>, %up: view<[%GU]xi8>, %down: view<[%DB]xi8>, %bg: view<[%X]x[%F]xf32>, %bu: view<[%X]x[%F]xf32>, %bd: view<[%X]x[%D]xf32>, %residual: view<[%C]x[%D]xf32>)
command.def public @proof.root() launch(%count: buffer, %ids: buffer, %weights: buffer, %input: buffer, %gate: buffer, %up: buffer, %down: buffer, %bg: buffer, %bu: buffer, %bd: buffer, %residual: buffer) {
  %C = index.constant 1 : index
  %D = index.constant 128 : index
  %F = index.constant 96 : index
  %X = index.constant 4 : index
  %B = index.constant 26112 : index
  %zero = index.constant 0 : offset
  %cv = buffer.view %count[%zero] : buffer -> view<3xi32>
  %iv = buffer.view %ids[%zero] : buffer -> view<1x4xi32>
  %wv = buffer.view %weights[%zero] : buffer -> view<1x4xf32>
  %xv = buffer.view %input[%zero] : buffer -> view<1x128xf32>
  %gv = buffer.view %gate[%zero] : buffer -> view<26112xi8>
  %uv = buffer.view %up[%zero] : buffer -> view<26112xi8>
  %dv = buffer.view %down[%zero] : buffer -> view<26112xi8>
  %bgv = buffer.view %bg[%zero] : buffer -> view<4x96xf32>
  %buv = buffer.view %bu[%zero] : buffer -> view<4x96xf32>
  %bdv = buffer.view %bd[%zero] : buffer -> view<4x128xf32>
  %sv = buffer.view %residual[%zero] : buffer -> view<1x128xf32>
  template.apply<@llm.ffn.mxfp4_decode_residual>(%C, %D, %F, %X, %B, %B, %cv, %iv, %wv, %xv, %gv, %uv, %dv, %bgv, %buv, %bdv, %sv) : (index, index, index, index, index, index, view<3xi32>, view<1x4xi32>, view<1x4xf32>, view<1x128xf32>, view<26112xi8>, view<26112xi8>, view<26112xi8>, view<4x96xf32>, view<4x96xf32>, view<4x128xf32>, view<1x128xf32>)
  command.return
}
)loom";
  const auto module = Link(source, products);
  ASSERT_TRUE(module);
  const auto text = Text(module.get());
  EXPECT_NE(text.find("kernel.launch @llm.experts.mxfp4_gate_up_decode"),
            std::string::npos);
  EXPECT_NE(text.find("kernel.launch @llm.experts.mxfp4_down_residual"),
            std::string::npos);
  EXPECT_EQ(text.find("kernel.launch @llm.routing.weighted_topk"),
            std::string::npos);
}

TEST_P(LinkedConfigTest, BailingMoe3MixedLayerExecutionAndRouting) {
  for (bool wide : {false, true}) {
    SCOPED_TRACE(wide);
    hrx::model::ModelDescriptor model;
    std::string error;
    auto catalog =
        hrx::loom_port::testing::BailingMoe3Catalog(wide, wide ? 17 : 8);
    if (wide) {
      catalog.metadata.push_back(
          {"bailingmoe3.rope.scaling.type", 8, std::string("yarn")});
      catalog.metadata.push_back({"bailingmoe3.rope.scaling.factor", 6, 4.0});
    }
    ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &model, &error))
        << error;
    ASSERT_TRUE(model.vector_decay);
    EXPECT_EQ(model.vector_decay->width, 64);
    EXPECT_EQ(model.vector_decay->taps, 3);
    EXPECT_EQ(model.layers[0].kind, hrx::model::LayerKind::kVectorDecay);
    EXPECT_EQ(model.layers[0].recurrent_ordinal, 0u);
    EXPECT_EQ(model.layers[1].attention_ordinal, 0u);
    EXPECT_EQ(model.routed_experts->leading_dense_layers, 1u);
    EXPECT_EQ(model.routed_experts->weight_scale, 2.5f);
    EXPECT_FLOAT_EQ(model.low_rank_attention->score_scale, 1 / std::sqrt(96.f));
    EXPECT_FLOAT_EQ(model.layers[1].routed_swiglu_limit, wide ? 1.25f : 0);
    ConfigurationFacts facts;
    ASSERT_TRUE(DeriveConfiguration(model, "fixture", {4, 512}, &facts, &error))
        << error;
    const auto module = Link(
        facts.source + R"loom(
command.decl @loom_port.decoder.layer(%layer: index, %phase: index, %rows: index, %control_origin: offset) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %count: buffer)
command.def public @proof.root() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %count: buffer) {
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %four = index.constant 4 : index
  %offset = index.constant 12 : offset
  command.launch @loom_port.decoder.layer[%zero, %zero, %four, %offset](%parameters, %residual, %epoch, %map, %cache, %count) : [index, index, index, offset](buffer, buffer, buffer, buffer, buffer, buffer)
  command.launch @loom_port.decoder.layer[%one, %one, %one, %offset](%parameters, %residual, %epoch, %map, %cache, %count) : [index, index, index, offset](buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}
)loom",
        {Fragment("lib/architectures/bailingmoe3", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets_gfx1151.loombc"),
         Fragment("lib/platforms/amdgpu/gfx11/projection", "implementation")});
    ASSERT_TRUE(module);
    const auto text = Text(module.get());
    EXPECT_NE(text.find("kernel.launch @llm.decoder.kda_rows"),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.attention.prepare_latent_qk"),
              std::string::npos);
    EXPECT_NE(text.find("kernel.launch @llm.projection.per_head_rows"),
              std::string::npos);
    if (wide) {
      EXPECT_NE(text.find("kernel.launch @llm.routing.wide_singleton_logits"),
                std::string::npos);
      EXPECT_NE(
          text.find("kernel.launch @llm.routing.select_wide_singleton_logits"),
          std::string::npos);
    } else {
      EXPECT_NE(text.find("kernel.launch @llm.routing.probability_topk_policy"),
                std::string::npos);
    }
    EXPECT_EQ(text.find("nm.copy"), std::string::npos);
  }
}

TEST_P(LinkedConfigTest, MiniCpm5MoeDenseAndTop16RoutedLayers) {
  hrx::model::ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::loom_port::testing::minicpm5_moe::Catalog(), &model, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(model, "fixture", {512, 32768}, &facts, &error))
      << error;
  const auto module = Link(
      facts.source + R"loom(
command.decl @loom_port.decoder.layer(%layer: index, %phase: index, %rows: index, %control_origin: offset) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %count: buffer)
command.def public @proof.root() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %count: buffer) {
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %full = index.constant 512 : index
  %origin = index.constant 12 : offset
  command.launch @loom_port.decoder.layer[%zero, %zero, %full, %origin](%parameters, %residual, %epoch, %map, %cache, %count) : [index, index, index, offset](buffer, buffer, buffer, buffer, buffer, buffer)
  command.launch @loom_port.decoder.layer[%one, %one, %one, %origin](%parameters, %residual, %epoch, %map, %cache, %count) : [index, index, index, offset](buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}
)loom",
      {Fragment("lib/architectures/minicpm5_moe", "implementation"),
       Product("lib/platforms/amdgpu/gfx11/targets_gfx1151.loombc"),
       Fragment("lib/platforms/amdgpu/gfx11/projection", "implementation")});
  ASSERT_TRUE(module);
  const auto text = Text(module.get());
  EXPECT_NE(text.find("kernel.launch @minicpm5_moe.sigmoid"),
            std::string::npos);
  EXPECT_EQ(text.find("nm.copy"), std::string::npos);
}

TEST_P(LinkedConfigTest, WideSoftmaxSingletonSplitsRouterProjection) {
  auto product =
      Read(root / "lib/architectures/qwen35moe/implementation_text.loom");
  const std::string default_policy =
      "config.def @llm.platform.routing.parallel_softmax_top8 = 0";
  const auto flag = product.find(default_policy);
  ASSERT_NE(flag, std::string::npos);
  product[flag + default_policy.size() - 1] = '1';
  const auto enabled = SaveVariant(product, "wide-softmax-routing");
  ASSERT_FALSE(enabled.empty());
  for (const auto &[rows, experts, split] :
       {std::tuple{1, 224, true}, std::tuple{1, 256, true},
        std::tuple{1, 192, false}, std::tuple{2, 256, false}}) {
    SCOPED_TRACE(::testing::Message() << rows << 'x' << experts);
    std::ostringstream source;
    source << R"loom(
template.decl @llm.ffn.route_softmax(%C: index, %D: index, %F: index, %X: index, %T: index, %count: buffer, %input: buffer, %router: view<[%X]x[%D]xf32>, %ids: buffer, %weights: buffer)
command.def public @proof.root() launch(%count: buffer, %input: buffer, %router: buffer, %ids: buffer, %weights: buffer) {
)loom"
           << "  %C = index.constant " << rows << " : index\n"
           << "  %X = index.constant " << experts << " : index\n"
           << R"loom(
  %origin = index.constant 0 : offset
  %D = index.constant 2048 : index
  %F = index.constant 512 : index
  %T = index.constant 8 : index
  %w = buffer.view %router[%origin] : buffer -> view<[%X]x[%D]xf32>
  template.apply<@llm.ffn.route_softmax>(%C, %D, %F, %X, %T, %count, %input, %w, %ids, %weights) : (index, index, index, index, index, buffer, buffer, view<[%X]x[%D]xf32>, buffer, buffer)
  command.return
}
)loom";
    const auto module =
        Link(source.str(),
             {enabled,
              Product("lib/platforms/amdgpu/gfx11/targets_gfx1151.loombc")});
    ASSERT_TRUE(module);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.routing.wide_singleton_logits") !=
                  std::string::npos,
              split);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.routing.select_softmax_singleton_logits") !=
            std::string::npos,
        split);
    EXPECT_EQ(text.find("kernel.launch @llm.routing.softmax_topk[") !=
                  std::string::npos,
              !split);
    if (split)
      Observe(module.get(), "wide-softmax-routing", true, {}, "proof.root",
              false, false, "amdgpu:gfx1151");
  }
}

TEST_P(LinkedConfigTest, QwenRoutedGdnMixedExpertAndSharedCodecs) {
  for (const bool grouped : {false, true}) {
    for (const uint32_t tag :
         {8u, 10u, 13u, 16u, 17u, 18u, 21u, 22u, 23u, 30u}) {
      SCOPED_TRACE(::testing::Message() << grouped << '/' << tag);
      const bool expert_only =
          tag == 10 || tag == 18 || (tag >= 21 && tag <= 23);
      const auto base = expert_only || tag == 30 ? 8u : tag;
      auto catalog = hrx::loom_port::testing::QwenRoutedGdnCatalog(
          2048, 512, 4, base, base, grouped);
      const uint32_t router_tag = !grouped || tag == 8 ? 0 : tag == 13 ? 30 : 1;
      for (auto &tensor : catalog.tensors) {
        if (tensor.name == "blk.0.ffn_gate_inp_shexp.weight")
          tensor.storage_type = router_tag;
        if (tensor.name.find("ffn_gate_exps.weight") != std::string::npos ||
            tensor.name.find("ffn_up_exps.weight") != std::string::npos ||
            tensor.name.find("ffn_down_exps.weight") != std::string::npos)
          tensor.storage_type =
              expert_only || (tag >= 16 && tag <= 17) ? tag : base;
        if (tensor.name.find("ffn_gate_shexp.weight") != std::string::npos ||
            tensor.name.find("ffn_up_shexp.weight") != std::string::npos ||
            tensor.name.find("ffn_down_shexp.weight") != std::string::npos)
          tensor.storage_type = tag == 10 || tag == 18 ? base : tag;
      }
      hrx::loom_port::testing::RelayoutQwenRoutedGdn(catalog);
      hrx::model::ModelDescriptor model;
      std::string error;
      ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &model, &error))
          << error;
      const char *family = grouped ? "qwen3next" : "qwen35moe";
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      const std::vector<std::string> products{
          Fragment(grouped ? "lib/architectures/qwen3next"
                           : "lib/architectures/qwen35moe",
                   "implementation"),
          Product(platform->targets),
          Fragment("lib/platforms/amdgpu/gfx11/projection", "implementation")};
      ConfigurationFacts facts;
      ASSERT_TRUE(
          DeriveConfiguration(model, "fixture", {512, 1024}, &facts, &error))
          << family << ' ' << error;
      const auto module = Link(facts.source + R"loom(
command.decl @loom_port.qwen35moe.ffn_body(%rows: index, %schedule: index, %layer: index, %verification: index, %spans: index, %post_add: index) launch(%parameters: buffer, %residual: buffer, %count: buffer, %addend: buffer)
command.def public @proof.root() launch(%parameters: buffer, %residual: buffer, %count: buffer) {
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %prefill = index.constant 512 : index
  command.launch @loom_port.qwen35moe.ffn_body[%one, %one, %zero, %zero, %zero, %zero](%parameters, %residual, %count, %residual) : [index, index, index, index, index, index](buffer, buffer, buffer, buffer)
  command.launch @loom_port.qwen35moe.ffn_body[%prefill, %prefill, %zero, %zero, %zero, %zero](%parameters, %residual, %count, %residual) : [index, index, index, index, index, index](buffer, buffer, buffer, buffer)
  command.return
}
)loom",
                               products);
      ASSERT_TRUE(module);
      const auto text = Text(module.get());
      EXPECT_NE(text.find("kernel.launch @llm.experts.indexed_"),
                std::string::npos);
      const char *router_kernel =
          router_tag == 0   ? "loom_port.qwen35moe.shared_gate_ordered"
          : router_tag == 1 ? "llm.projection.f16_rows_kernel"
                            : "llm.projection.bf16_rows_kernel";
      EXPECT_NE(text.find(std::string("kernel.launch @") + router_kernel),
                std::string::npos);
      const char *shared_projection =
          grouped ? (tag == 13 || tag == 30
                         ? "kernel.launch @llm.projection.bf16_rows_kernel"
                         : "kernel.launch @llm.platform.paired_projection")
                  : "kernel.launch @loom_port.qwen35moe.shared_gate_ordered";
      EXPECT_NE(text.find(shared_projection), std::string::npos);
    }
  }
}

TEST_P(LinkedConfigTest, Qwen4ExpEndpointStorage) {
  struct StorageCase {
    const char *kernel;
    const char *config;
    int tag;
  };
  const StorageCase cases[] = {
      {"qwen4exp_embedding", "embedding_tag", 12},
      {"qwen4exp_embedding", "embedding_tag", 13},
      {"qwen4exp_embedding", "embedding_tag", 14},
      {"qwen4exp_embedding", "embedding_tag", 20},
      {"qwen4exp_embedding", "embedding_tag", 1},
      {"qwen4exp_embedding", "embedding_tag", 21},
      {"qwen4exp_embedding", "embedding_tag", 22},
      {"qwen4exp_embedding", "embedding_tag", 39},
      {"qwen4exp_vocabulary", "output_tag", 12},
      {"qwen4exp_vocabulary", "output_tag", 14},
      {"qwen4exp_hc_normalize", "output_norm_tag", 30},
      {"qwen4exp_output_hc_down", "output_down_tag", 12},
      {"qwen4exp_output_hc_down", "output_down_tag", 13},
      {"qwen4exp_output_hc_down", "output_down_tag", 30},
      {"qwen4exp_hc_up_mix", "output_up_tag", 12},
      {"qwen4exp_hc_up_mix", "output_up_tag", 13},
      {"qwen4exp_hc_up_mix", "output_up_tag", 30},
      {"qwen4exp_ple_lookup", "ple_embedding_tag", 2},
      {"qwen4exp_ple_lookup", "ple_embedding_tag", 6},
      {"qwen4exp_ple_lookup", "ple_embedding_tag", 7},
      {"qwen4exp_ple_lookup", "ple_embedding_tag", 42},
  };
  const std::vector<std::string> products = {
      Fragment("lib/architectures/qwen4exp", "implementation"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(std::string(test.kernel) + " tag " + std::to_string(test.tag));
    std::ostringstream source;
    source << R"loom(
config.def @loom_port.model.hidden_size = 2048 : index
config.def @loom_port.model.vocabulary_size = 256 : index
config.def @loom_port.model.token_capacity = 1 : index
config.def @qwen4exp.model.hyperconnection_rank = 256 : index
config.def @qwen4exp.model.ple_width = 128 : index
config.def @qwen4exp.model.ple_table_rows = 2 : index
)loom";
    source << "config.def @qwen4exp.model.ple_block_bytes = "
           << (test.tag == 42  ? 9
               : test.tag == 2 ? 18
               : test.tag == 7 ? 24
                               : 22)
           << " : index\n";
    source << "config.def @qwen4exp.model." << test.config << " = " << test.tag
           << " : index\n";
    if (std::string_view(test.config) == "output_up_tag") {
      source << R"loom(
kernel.decl @qwen4exp_hc_up_mix(%enabled: i1, %rows: index, %tag: index) launch(%capacity: index, %weight_tag: index, %count: buffer, %normalized: buffer, %lowrank: buffer, %weight: buffer, %mixed: buffer)
command.def public @proof.root() launch(%count: buffer, %normalized: buffer, %lowrank: buffer, %weight: buffer, %mixed: buffer) {
  %yes = scalar.constant true : i1
  %one = index.constant 1 : index
  %tag = config.get @qwen4exp.model.output_up_tag : index
  kernel.launch @qwen4exp_hc_up_mix[%yes, %one, %tag](%one, %tag, %count, %normalized, %lowrank, %weight, %mixed) : [i1, index, index](index, index, buffer, buffer, buffer, buffer, buffer)
  command.return
}
)loom";
    } else if (std::string_view(test.config) == "output_norm_tag") {
      source << R"loom(
kernel.decl @qwen4exp_hc_normalize(%enabled: i1, %rows: index, %bf16: i1) launch(%bf16: i1, %capacity: index, %count: buffer, %a: buffer, %b: buffer, %c: buffer)
command.def public @proof.root() launch(%count: buffer, %a: buffer, %b: buffer, %c: buffer) {
  %yes = scalar.constant true : i1
  %one = index.constant 1 : index
  %tag = config.get @qwen4exp.model.output_norm_tag : index
  %bf16 = index.constant 30 : index
  %packed_gamma = index.cmp eq, %tag, %bf16 : index
  kernel.launch @qwen4exp_hc_normalize[%yes, %one, %packed_gamma](%packed_gamma, %one, %count, %a, %b, %c) : [i1, index, i1](i1, index, buffer, buffer, buffer, buffer)
  command.return
}
)loom";
    } else if (std::string_view(test.config) == "output_down_tag") {
      source << R"loom(
kernel.decl @qwen4exp_output_hc_down(%tag: index) launch(%tag: index, %a: buffer, %b: buffer, %c: buffer, %d: buffer)
command.def public @proof.root() launch(%a: buffer, %b: buffer, %c: buffer, %d: buffer) {
  %tag = config.get @qwen4exp.model.output_down_tag : index
  kernel.launch @qwen4exp_output_hc_down[%tag](%tag, %a, %b, %c, %d) : [index](index, buffer, buffer, buffer, buffer)
  command.return
}
)loom";
    } else {
      source << "kernel.decl @" << test.kernel
             << "() launch(%a: buffer, %b: buffer, %c: buffer, %d: buffer)\n"
             << "command.def public @proof.root() launch(%a: buffer, "
                "%b: buffer, %c: buffer, %d: buffer) {\n"
             << "  kernel.launch @" << test.kernel
             << "(%a, %b, %c, %d) : (buffer, buffer, buffer, buffer)\n"
             << "  command.return\n}\n";
    }
    const auto module = Link(source.str(), products);
    ASSERT_TRUE(module);
    EXPECT_NE(
        Text(module.get()).find("kernel.launch @" + std::string(test.kernel)),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, Qwen4ExpPackedCoefficientStorage) {
  const std::vector<std::string> products = {
      Fragment("lib/architectures/qwen4exp", "implementation"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
  };
  for (int tag : {0, 12, 13}) {
    SCOPED_TRACE(tag);
    std::ostringstream source;
    source << "config.def @fixture.coefficient_tag = " << tag << " : index\n";
    source << R"loom(
config.def @loom_port.model.hidden_size = 2048 : index
config.def @loom_port.model.token_capacity = 1 : index
config.def @qwen4exp.model.ssm_value_heads = 32 : index
kernel.decl @qwen4exp_gdn_coefficients(%rows: index, %layout: index) launch(%tag: index, %packed: i1, %count: buffer, %input: buffer, %aw: buffer, %bw: buffer, %alpha: buffer, %beta: buffer)
command.def public @proof.root() launch(%count: buffer, %input: buffer, %weight: buffer, %alpha: buffer, %beta: buffer) {
  %one = index.constant 1 : index
  %tag = config.get @fixture.coefficient_tag : index
  %packed = scalar.constant true : i1
  kernel.launch @qwen4exp_gdn_coefficients[%one, %tag](%tag, %packed, %count, %input, %weight, %weight, %alpha, %beta) : [index, index](index, i1, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}
)loom";
    const auto module = Link(source.str(), products);
    ASSERT_TRUE(module);
    EXPECT_NE(
        Text(module.get()).find("kernel.launch @qwen4exp_gdn_coefficients"),
        std::string::npos);
  }
}

TEST_P(LinkedConfigTest, PairedRouterSelectsByWaveAndActivationGeometry) {
  const auto module =
      Link(R"loom(
template.decl @llm.ffn.route_softmax(%C: index, %D: index, %F: index, %X: index, %T: index, %count: buffer, %input: buffer, %router: view<[%X]x[%D]xf32>, %ids: buffer, %weights: buffer)
command.def public @proof.root() launch(%count: buffer, %input: buffer, %router: buffer, %ids: buffer, %weights: buffer) {
  %rows = index.constant 512 : index
  %width = index.constant 2304 : index
  %inner = index.constant 1024 : index
  %experts = index.constant 192 : index
  %top = index.constant 8 : index
  %origin = index.constant 0 : offset
  %table = buffer.view %router[%origin] : buffer -> view<192x2304xf32>
  template.apply<@llm.ffn.route_softmax>(%rows, %width, %inner, %experts, %top, %count, %input, %table, %ids, %weights) : (index, index, index, index, index, buffer, buffer, view<192x2304xf32>, buffer, buffer)
  command.return
}
)loom",
           {Fragment("lib/architectures/qwen3moe", "implementation"),
            Product("lib/platforms/amdgpu/gfx11/targets.loombc")});
  ASSERT_NE(module, nullptr);
  EXPECT_NE(
      Text(module.get()).find("kernel.launch @llm.routing.softmax_top8_pair["),
      std::string::npos);
  Observe(module.get(), "paired-router-experts-192", true);
}

TEST_P(LinkedConfigTest, Qwen4ExpRoutedExpertStorage) {
  const std::vector<std::string> products = {
      Fragment("lib/architectures/qwen4exp", "implementation"),
      Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
      Product("lib/platforms/amdgpu/gfx11/experts/bucket_q8.loom"),
  };
  for (int capacity : {1, 17, 128, 2048}) {
    for (const auto &tags :
         {std::array<int, 3>{23, 12, 12}, std::array<int, 3>{13, 23, 13},
          std::array<int, 3>{23, 23, 14}, std::array<int, 3>{10, 18, 10},
          std::array<int, 3>{18, 10, 18}, std::array<int, 3>{16, 17, 16},
          std::array<int, 3>{17, 16, 17}, std::array<int, 3>{19, 29, 42},
          std::array<int, 3>{21, 22, 21}, std::array<int, 3>{22, 21, 22},
          std::array<int, 3>{42, 42, 42}, std::array<int, 3>{12, 14, 12},
          std::array<int, 3>{14, 14, 12}, std::array<int, 3>{2, 2, 2},
          std::array<int, 3>{39, 39, 39}, std::array<int, 3>{40, 40, 40},
          std::array<int, 3>{40, 8, 40}, std::array<int, 3>{8, 8, 8}}) {
      const bool bucket = capacity >= 128;
      if (bucket && tags != std::array<int, 3>{8, 8, 8})
        continue;
      SCOPED_TRACE(::testing::Message()
                   << "capacity " << capacity << " tags " << tags[0] << '/'
                   << tags[1] << '/' << tags[2]);
      constexpr uint64_t E = 2048, F = 512, N = 256;
      uint64_t g = 0, u = 0, d = 0;
      ASSERT_TRUE(hrx::model::EncodedTensorByteSize(tags[0], E, N * F, &g));
      ASSERT_TRUE(hrx::model::EncodedTensorByteSize(tags[1], E, N * F, &u));
      ASSERT_TRUE(hrx::model::EncodedTensorByteSize(tags[2], F, N * E, &d));
      std::ostringstream source;
      source << "config.def @loom_port.model.token_capacity = " << capacity
             << " : index\n"
             << R"loom(
config.def @llm.experts.bf16.hidden_size = 2048 : index
config.def @llm.experts.bf16.expert_width = 512 : index
config.def @llm.experts.bf16.expert_count = 256 : index
config.def @llm.experts.bf16.active_experts = 8 : index
template.decl @llm.ffn.bf16_routed_mixed(%prefill: i1, %C: index, %E: index, %F: index, %N: index, %EB: index, %FB: index, %GT: index, %UT: index, %DT: index, %G: index, %U: index, %D: index, %SG: index, %SU: index, %SD: index, %count: view<3xi32>, %input: view<[%C]x[%E]xbf16>, %router: view<[%N]x[%E]xf32>, %shared_gate: view<[%E]xf32>, %gate: view<[%G]xi8>, %up: view<[%U]xi8>, %down: view<[%D]xi8>, %sg: buffer, %su: buffer, %sd: buffer, %output: view<[%C]x[%E]xbf16>)
command.def public @proof.root() launch(%count: buffer, %input: buffer, %router: buffer, %shared_gate: buffer, %gate: buffer, %up: buffer, %down: buffer, %sg: buffer, %su: buffer, %sd: buffer, %output: buffer) {
  %zero = index.constant 0 : offset
  %C = config.get @loom_port.model.token_capacity : index
  %E = index.constant 2048 : index
  %F = index.constant 512 : index
  %N = index.constant 256 : index
  %EB = index.constant 64 : index
  %FB = index.constant 16 : index
)loom";
      source << "  %SG = index.constant " << (bucket ? 8 : 12) << " : index\n"
             << "  %SU = index.constant " << (bucket ? 8 : 13) << " : index\n"
             << "  %SD = index.constant " << (bucket ? 8 : 14) << " : index\n";
      source << "  %prefill = scalar.constant "
             << (capacity == 1 ? "false" : "true") << " : i1\n";
      for (const auto &[name, value] :
           std::vector<std::pair<const char *, uint64_t>>{
               {"GT", static_cast<uint64_t>(tags[0])},
               {"UT", static_cast<uint64_t>(tags[1])},
               {"DT", static_cast<uint64_t>(tags[2])},
               {"G", g},
               {"U", u},
               {"D", d}}) {
        source << "  %" << name << " = index.constant " << value
               << " : index\n";
      }
      const std::vector<std::pair<const char *, std::string>> views = {
          {"count", "3xi32"},
          {"input", "[%C]x2048xbf16"},
          {"router", "256x2048xf32"},
          {"shared_gate", "2048xf32"},
          {"gate", "[%G]xi8"},
          {"up", "[%U]xi8"},
          {"down", "[%D]xi8"},
          {"sg", "buffer"},
          {"su", "buffer"},
          {"sd", "buffer"},
          {"output", "[%C]x2048xbf16"},
      };
      for (const auto &[name, type] : views) {
        if (type == "buffer")
          continue;
        source << "  %v_" << name << " = buffer.view %" << name
               << "[%zero] : buffer -> view<" << type << ">\n";
      }
      source
          << "  template.apply<@llm.ffn.bf16_routed_mixed>(%prefill, %C, %E, %F, "
             "%N, %EB, %FB, %GT, %UT, %DT, %G, %U, %D, %SG, %SU, %SD";
      for (const auto &[name, type] : views)
        source << (type == "buffer" ? ", %" : ", %v_") << name;
      source << ") : (i1, index, index, index, index, index, index, index, "
                "index, index, index, index, index, index, index, index";
      for (const auto &[name, type] : views)
        source << (type == "buffer" ? ", buffer" : ", view<" + type + ">");
      source << ")\n  command.return\n}\n";
      Module module(nullptr, loomc_module_release);
      if (bucket) {
        std::string error;
        loomc_module_t *raw_provider = nullptr;
        ASSERT_TRUE(hrx::loom::ReadLinkProduct(
            context.get(), workspace.get(), products.front(), &raw_provider,
            &error, nullptr, nullptr, nullptr))
            << error;
        Module provider(raw_provider, loomc_module_release);
        const loomc_config_binding_t binding{
            loomc_make_cstring_view(
                "llm.platform.experts.bucket_q8_wmma_enabled"),
            loomc_make_cstring_view("1")};
        loomc_module_config_options_t options{};
        options.config.bindings = &binding;
        options.config.binding_count = 1;
        loomc_result_t *raw_config_result = nullptr;
        ASSERT_TRUE(Ok(loomc_module_apply_config(
            provider.get(), workspace.get(), &options, loomc_allocator_system(),
            &raw_config_result)));
        Owner<loomc_result_t, loomc_result_release> config_result(
            raw_config_result, loomc_result_release);
        ASSERT_TRUE(config_result &&
                    loomc_result_succeeded(config_result.get()))
            << Diagnostics(config_result.get());
        loomc_module_t *raw_module = nullptr;
        ASSERT_TRUE(LinkConfiguredProductsWithMma(
            context.get(), workspace.get(), source.str(), products,
            {"proof.root"}, true, &raw_module, &error, nullptr, nullptr, {},
            provider.get()))
            << error;
        module.reset(raw_module);
      } else {
        module = Link(source.str(), products);
      }
      ASSERT_TRUE(module);
      const auto text = Text(module.get());
      EXPECT_NE(text.find("kernel.launch @llm.experts.bf16_project"),
                std::string::npos);
      const bool compact = bucket;
      const std::string plan = "kernel.launch @llm.experts.short_q8_plan[";
      const auto planner = text.find(plan);
      EXPECT_EQ(planner != std::string::npos, compact);
      if (compact) {
        EXPECT_EQ(text.find(plan, planner + plan.size()), std::string::npos);
        const std::string project =
            "kernel.launch @llm.experts.short_q8_project";
        const auto gate_up = text.find(project);
        ASSERT_NE(gate_up, std::string::npos);
        EXPECT_NE(text.find(project, gate_up + project.size()),
                  std::string::npos);
      }
      if (bucket) {
        const std::string launch =
            "kernel.launch @llm.platform.experts.bucket_q8_wmma[";
        size_t offset = 0;
        for (int i = 0; i < 4; ++i) {
          offset = text.find(launch, offset);
          ASSERT_NE(offset, std::string::npos) << "bucket launch " << i;
          offset += launch.size();
        }
        Observe(module.get(), "qwen4-bf16-q8-bucket", true);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
