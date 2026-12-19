// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/linked_config_test_support.h"

#include "lib/loom_port/configuration.h"
#include <cmath>
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "tools/model/testing/smollm3_fixture.h"
#include "lib/loom_port/linking.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "lib/loom_port/testing/qwen3_fixture.h"
#include "lib/loom_port/testing/qwen2_fixture.h"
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

namespace {
using namespace hrx::loom_port;
using namespace loom_port_linked_config;

TEST_P(LinkedConfigTest, ActualQwen3CallersAllocateAndPreparePaddedRows) {
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(DeriveConfiguration(hrx::loom_port::testing::Qwen3ModelFacts(),
                                  "fixture", {17, 128}, &facts, &error))
      << error;
  for (const bool ffn : {false, true}) {
    const auto name =
        std::string("validated.qwen3.") + (ffn ? "ffn0" : "attention0");
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Product("lib/architectures/qwen3/layer_fixture.loombc"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {name.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    ASSERT_NE(module, nullptr);
    Observe(module.get(), ffn ? "qwen3-ffn-t17" : "qwen3-qkv-t17", false, {},
            name);
  }
}

TEST_P(LinkedConfigTest, EveryOrdinaryBucketResolvesTheModelEntrypoint) {
  for (const char *family :
       {"inkling2_loop",  "smollm3", "gemma4",       "gpt-oss", "minicpm3",
        "qwen2vl",        "qwen3vl", "muse-glimmer", "flint",   "mellum",
        "laguna",         "phi3",    "lfm2",         "lfm2moe", "spark2_5",
        "lfm3",           "qwen2",   "mistral3",     "qwen3",   "qwen3moe",
        "nemotron_h_moe", "llama",   "gemma3"}) {
    SCOPED_TRACE(family);
    const auto *assembly = SelectArchitecture(family);
    ASSERT_NE(assembly, nullptr);
    ASSERT_EQ(assembly->roots.size(), 10u);
    const std::string package =
        std::string("lib/architectures/") +
        (std::string_view(family) == "nemotron_h_moe" ? "nemotron_h" : family);
    const auto path = Fragment(package.c_str(), "implementation");
    loomc_module_t *raw = nullptr;
    loomc_result_t *diagnostics = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_path(
        context.get(), workspace.get(), loomc_make_cstring_view(path.c_str()),
        nullptr, loomc_allocator_system(), &raw, &diagnostics)));
    Owner<loomc_result_t, loomc_result_release> parsed(diagnostics,
                                                       loomc_result_release);
    ASSERT_TRUE(diagnostics && loomc_result_succeeded(diagnostics))
        << Diagnostics(diagnostics);
    Module module(raw, loomc_module_release);
    loomc_module_interop_view_t view{};
    loomc_result_t *converted = nullptr;
    ASSERT_TRUE(Ok(loomc_module_get_interop_view(
        module.get(), loomc_allocator_system(), &view, &converted)));
    Owner<loomc_result_t, loomc_result_release> inspected(converted,
                                                          loomc_result_release);
    ASSERT_TRUE(converted && loomc_result_succeeded(converted))
        << Diagnostics(converted);
    std::map<std::string, const loom_op_t *> definitions;
    for (size_t i = 0; i < view.module->symbols.count; ++i) {
      const auto &symbol = view.module->symbols.entries[i];
      const auto name =
          loom_string_table_get(&view.module->strings, symbol.name_id);
      if (symbol.defining_op)
        definitions.emplace(std::string(name.data, name.size),
                            symbol.defining_op);
    }
    // Each configured ordinary closure chooses one attention and FFN body.
    // Aliases and routed/sink consumers must not pull in a second dense body.
    const std::set<std::string> shared_decoder_families = {
        "qwen2",   "qwen3",    "mistral3", "qwen2vl",
        "qwen3vl", "qwen3moe", "flint",    "gpt-oss"};
    if (shared_decoder_families.count(family)) {
      for (const std::string role : {"layer", "attention", "ffn"}) {
        const auto shared = "loom_port.decoder." + role;
        ASSERT_TRUE(definitions.count(shared)) << shared;
        ASSERT_TRUE(loom_command_def_isa(definitions.at(shared))) << shared;
        EXPECT_EQ(loom_command_def_specialization_count(definitions.at(shared)),
                  role == "ffn" ? 3u : 4u)
            << shared;
        for (const std::string prefix : {"qwen2", "qwen3", "mistral3"})
          EXPECT_EQ(definitions.count("loom_port." + prefix + "." + role), 0u);
      }
    }
    const std::string owner = "loom_port.model.execute";
    ASSERT_TRUE(definitions.count(owner)) << owner;
    ASSERT_TRUE(loom_command_def_isa(definitions.at(owner)));
    EXPECT_EQ(loom_command_def_specialization_count(definitions.at(owner)), 1);
    for (size_t i = 2, rows = 2; i < assembly->roots.size(); ++i, rows *= 2) {
      const auto root_name = std::string("generated.") + family + "_t" +
                             std::to_string(rows) + "_epoch";
      EXPECT_EQ(assembly->roots[i], root_name);
      ASSERT_TRUE(definitions.count(root_name)) << root_name;
      const auto *root = definitions.at(root_name);
      ASSERT_TRUE(loom_command_def_isa(root));
      size_t calls = 0;
      const auto *body = loom_command_def_body(root);
      for (size_t b = 0; b < body->block_count; ++b)
        for (const auto *op = body->blocks[b]->first_op; op; op = op->next_op)
          if (loom_command_launch_isa(op)) {
            const auto callee = loom_command_launch_callee(op).symbol_id;
            const auto name = loom_string_table_get(
                &view.module->strings,
                view.module->symbols.entries[callee].name_id);
            EXPECT_EQ(std::string(name.data, name.size), owner);
            EXPECT_EQ(loom_command_launch_specializations(op).count, 1u);
            EXPECT_EQ(loom_command_launch_bindings(op).count, 7u);
            ++calls;
          }
      EXPECT_EQ(calls, 1u);
    }
  }
}

TEST_P(LinkedConfigTest,
       CanonicalDescriptorsMaterializeNonDefaultShapesAndFormats) {
  for (const std::string family : {"qwen3", "mistral3", "qwen2vl", "qwen3vl"}) {
    const bool mistral = family == "mistral3";
    const auto tags = family == "qwen3" ? std::vector<uint32_t>{10, 12, 13, 18}
                                        : std::vector<uint32_t>{12, 13};
    for (const uint32_t tag : tags) {
      SCOPED_TRACE(family);
      SCOPED_TRACE(tag);
      auto descriptor = hrx::loom_port::testing::Qwen3ModelFacts(
          2048, mistral ? 4 : 5, true, 16, mistral ? 8 : 4, 8192);
      if (family == "qwen2vl")
        descriptor = hrx::loom_port::testing::qwen2::ModelFacts(1536, 2, 8192);
      descriptor.family = family;
      if (family == "qwen2vl" || family == "qwen3vl") {
        descriptor.vision_language.emplace();
        descriptor.vision_language->rope_sections = {16, 16, 16, 16};
        descriptor.vision_language->interleaved_rope = family == "qwen3vl";
      }
      if (mistral) {
        descriptor.rope.scaling_kind = "yarn";
        descriptor.rope.scaling_factor = 16;
        descriptor.rope.original_context = 16384;
        descriptor.rope.yarn_low = 10;
        descriptor.rope.yarn_high = 41;
        descriptor.attention_temperature_scale = .1f;
        for (auto &layer : descriptor.layers)
          layer.tensors.erase(std::remove_if(layer.tensors.begin(),
                                             layer.tensors.end(),
                                             [](const auto &b) {
                                               return b.role == "query_norm" ||
                                                      b.role == "key_norm";
                                             }),
                              layer.tensors.end());
      }
      for (auto &layer : descriptor.layers)
        for (auto &binding : layer.tensors)
          if (binding.tensor.rank == 2) {
            auto &t = binding.tensor;
            t.storage_type = tag;
            ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
                tag, t.normalized_extents[0], t.normalized_extents[1],
                &t.byte_size));
          }
      if (mistral) {
        // Prove the actual global embedding/output routes, not only layer tags.
        for (auto &binding : descriptor.globals)
          if (binding.tensor.rank == 2) {
            auto &tensor = binding.tensor;
            tensor.storage_type = tag;
            ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
                tag, tensor.normalized_extents[0], tensor.normalized_extents[1],
                &tensor.byte_size));
          }
        // Direct resolved descriptors have a separate native index boundary
        // from the logical reader's metadata ceiling.
        if (tag == 13)
          descriptor.rope.original_context = uint64_t(INT64_MAX);
      }
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "nondefault", {17, 576},
                                      &facts, &error))
          << error;
      EXPECT_NE(
          facts.source.find("@loom_port.serving.token_capacity = 17 : index"),
          std::string::npos);
      EXPECT_EQ(facts.source.find("@loom_port.model.prefill_token_count"),
                std::string::npos);
      facts.source += hrx::loom_port::testing::StopFacts({2, 4});
      const auto root = "generated." + descriptor.family + "_epoch";
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      EXPECT_NE(module, nullptr);
    }
  }
}

TEST_P(LinkedConfigTest, OrdinarySingletonSelectsOneRowProjectionRequests) {
  for (const bool q1 : {false, true}) {
    auto descriptor = hrx::loom_port::testing::Qwen3ModelFacts();
    if (q1) {
      auto retag = [](auto &bindings) {
        for (auto &binding : bindings) {
          auto &tensor = binding.tensor;
          if (tensor.rank != 2)
            continue;
          tensor.storage_type = 41;
          ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
              41, tensor.normalized_extents[0], tensor.normalized_extents[1],
              &tensor.byte_size));
        }
      };
      retag(descriptor.globals);
      for (auto &layer : descriptor.layers)
        retag(layer.tensors);
    }
    for (const uint32_t capacity : {1u, 8u, 128u, 512u}) {
      SCOPED_TRACE(capacity);
      SCOPED_TRACE(q1);
      ConfigurationFacts facts;
      std::string error;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {capacity, 1024},
                                      &facts, &error))
          << error;
      EXPECT_EQ(facts.specialized_decode, capacity > 1);
      facts.source += hrx::loom_port::testing::StopFacts({151643, 151645});
      const std::string root = capacity == 1 ? "generated.qwen3_epoch"
                                             : "generated.qwen3_decode_epoch";
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source,
          {Fragment("lib/architectures/qwen3", "implementation"),
           Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
           Product(
               "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
          {root.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      Observe(module.get(),
              "ordinary-singleton-" + std::to_string(capacity) +
                  (q1 ? "-q1" : "-q4q6"),
              false, {}, root);
    }
  }
}

TEST_P(LinkedConfigTest, OrdinaryShapesSelectActualExecutionRowsAndPolicy) {
  struct Shape {
    uint32_t capacity, bucket, rows;
    bool full_profile = true;
  };
  for (const auto &shape : std::vector<Shape>{{1, 256, 1},
                                              {17, 32, 17},
                                              {128, 2, 2},
                                              {128, 4, 4},
                                              {128, 8, 8},
                                              {128, 16, 16},
                                              {128, 32, 32},
                                              {128, 128, 128},
                                              {129, 256, 129},
                                              {512, 256, 256},
                                              {128, 2, 2, false}}) {
    SCOPED_TRACE(::testing::Message() << shape.capacity << "/" << shape.bucket);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(
        shape.full_profile ? hrx::loom_port::testing::Qwen3ShapeModelFacts()
                           : hrx::loom_port::testing::Qwen3ModelFacts(2560),
        "fixture", {shape.capacity, 1024}, &facts, &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({151643, 151645});
    const auto root =
        "generated.qwen3_t" + std::to_string(shape.bucket) + "_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source,
        {Fragment("lib/architectures/qwen3", "implementation"),
         Product("lib/platforms/amdgpu/gfx11/targets.loombc"),
         Product(
             "lib/platforms/amdgpu/gfx11/projection/implementation.loombc")},
        {root.c_str()}, true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    CheckExecutionRows(module.get(), shape.rows);
    Observe(module.get(),
            std::string(shape.rows <= 16 ? "ordinary-small-shape-"
                                         : "ordinary-shape-") +
                std::to_string(shape.capacity) + "-" +
                std::to_string(shape.bucket),
            false, {}, root);
  }
}

TEST_P(LinkedConfigTest, GeneralizedDecoderGeometryLinksBothPhases) {
  const ConfigurationSettings settings{512, 2048};
  struct Geometry {
    const char *family;
    int hidden, width, experts, fanout, q_heads, kv_heads, key, value;
    int dense_layers;
    const char *route;
  };
  for (const auto &g : {Geometry{"llama", 288, 768, 0, 0, 6, 6, 48, 48, 0,
                                 "native_partition_compact_h64"},
                        Geometry{"llama", 384, 640, 0, 0, 8, 4, 48, 48, 0,
                                 "native_partition_compact_h64"},
                        Geometry{"llama4", 2560, 1280, 32, 1, 20, 4, 128, 128,
                                 0, "sigmoid_top1_preweight"},
                        Geometry{"olmoe", 2048, 1024, 128, 6, 16, 16, 128, 128,
                                 0, "softmax_topk"},
                        Geometry{"mimo2", 3072, 3200, 96, 6, 16, 4, 192, 128, 2,
                                 "sigmoid_topk"},
                        Geometry{"step35", 3072, 1536, 288, 8, 16, 2, 128, 128,
                                 0, "sigmoid_wide_corrected"},
                        Geometry{"step35", 3072, 1536, 192, 6, 16, 2, 128, 128,
                                 0, "sigmoid_topk"}}) {
    SCOPED_TRACE(::testing::Message()
                 << g.family << " E=" << g.hidden << " X=" << g.experts);
    const std::string family = g.family;
    auto m = hrx::loom_port::testing::LlamaModelFacts(
        g.hidden, 4096, g.width, g.dense_layers + 1, g.q_heads, 8, false, true);
    m.family = family;
    m.training_context = 32768;
    const bool olmoe = family == "olmoe";
    const bool shared = family == "llama4" || family == "step35";
    m.key_head_width = g.key;
    m.value_head_width = g.value;
    m.rope.width = (family == "step35" || family == "mimo2") ? 64 : g.key;
    using Extents = std::array<int64_t, 4>;
    const auto tensor = [](std::string role, std::string name, int rank,
                           Extents extents, uint32_t tag = 0) {
      hrx::model::TensorRecord t;
      t.name = std::move(name);
      t.rank = rank;
      t.normalized_extents = extents;
      t.storage_type = tag;
      return hrx::model::TensorBinding{std::move(role), std::move(t)};
    };
    if (g.experts) {
      hrx::model::RoutedExpertsDescriptor e;
      e.expert_count = g.experts;
      e.experts_per_token = g.fanout;
      e.feed_forward_width = g.width;
      if (shared) {
        e.shared_feed_forward_width = g.width;
        e.shared_expert_count = 1;
      }
      e.leading_dense_layers = g.dense_layers;
      m.routed_experts = e;
    }
    if (family == "mimo2" || olmoe)
      m.globals.erase(std::remove_if(m.globals.begin(), m.globals.end(),
                                     [](const auto &b) {
                                       return b.role == "rope_frequencies";
                                     }),
                      m.globals.end());
    for (auto &binding : m.globals)
      if (binding.role == "rope_frequencies")
        binding.tensor.normalized_extents[0] = g.key / 2;
    for (auto &layer : m.layers) {
      layer.rope_width = m.rope.width;
      layer.kv_heads = g.kv_heads;
      if (family == "llama4")
        layer.attention_window = 8192;
      const auto prefix = "blk." + std::to_string(layer.index) + ".";
      for (auto &binding : layer.tensors) {
        auto &extent = binding.tensor.normalized_extents;
        if (binding.role == "query")
          extent[1] = g.q_heads * g.key;
        if (binding.role == "key")
          extent[1] = g.kv_heads * g.key;
        if (binding.role == "value")
          extent[1] = g.kv_heads * g.value;
        if (binding.role == "attention_output")
          extent[0] = g.q_heads * g.value;
      }
      if (family == "step35" || olmoe) {
        const auto norm_width = olmoe ? g.hidden : g.key;
        layer.tensors.push_back(tensor("query_norm",
                                       prefix + "attn_q_norm.weight", 1,
                                       {norm_width, 1, 1, 1}));
        layer.tensors.push_back(tensor("key_norm",
                                       prefix + "attn_k_norm.weight", 1,
                                       {norm_width, 1, 1, 1}));
        if (!olmoe)
          layer.tensors.push_back(tensor("attention_gate",
                                         prefix + "attn_gate.weight", 2,
                                         {g.hidden, g.q_heads, 1, 1}));
      }
      if (!g.experts || layer.index < uint64_t(g.dense_layers))
        continue;
      for (auto &binding : layer.tensors) {
        const auto role = binding.role;
        if (role != "ffn_gate" && role != "ffn_up" && role != "ffn_down")
          continue;
        binding.role = "expert_" + role.substr(4);
        binding.tensor.name.insert(binding.tensor.name.find(".weight"),
                                   "_exps");
        binding.tensor.rank = 3;
        binding.tensor.normalized_extents[2] = g.experts;
      }
      layer.tensors.push_back(tensor("expert_router",
                                     prefix + "ffn_gate_inp.weight", 2,
                                     {g.hidden, g.experts, 1, 1}));
      if (family != "llama4" && !olmoe)
        layer.tensors.push_back(tensor("expert_correction_bias",
                                       prefix + "exp_probs_b.bias", 1,
                                       {g.experts, 1, 1, 1}));
      if (!shared)
        continue;
      for (const std::string projection : {"gate", "up", "down"})
        layer.tensors.push_back(
            tensor("shared_" + projection,
                   prefix + "ffn_" + projection + "_shexp.weight", 2,
                   projection == "down" ? Extents{g.width, g.hidden, 1, 1}
                                        : Extents{g.hidden, g.width, 1, 1},
                   8));
    }
    uint64_t offset = 4096;
    const auto assign_storage = [&](auto &bindings) {
      for (auto &binding : bindings) {
        auto &t = binding.tensor;
        if (binding.role != "expert_router" &&
            binding.role != "attention_gate" && t.rank >= 2)
          t.storage_type = 8;
        const auto &e = t.normalized_extents;
        ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
            t.storage_type, e[0], e[1] * e[2], &t.byte_size))
            << t.name;
        t.absolute_offset = offset;
        offset += (t.byte_size + 255) / 256 * 256;
      }
    };
    ASSERT_NO_FATAL_FAILURE(assign_storage(m.globals));
    for (auto &layer : m.layers)
      ASSERT_NO_FATAL_FAILURE(assign_storage(layer.tensors));
    ConfigurationFacts facts;
    std::string error;
    if (!DeriveConfiguration(m, "fixture", settings, &facts, &error)) {
      ADD_FAILURE() << error;
      continue;
    }
    facts.source += hrx::loom_port::testing::StopFacts({});
    const auto *platform = SelectPlatform("amdgpu:gfx1151");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment(("lib/architectures/" + family).c_str(), "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts(family, *platform))
      products.push_back(Product(provider));
    const auto prefill = "generated." + family + "_epoch";
    const auto decode = "generated." + family + "_decode_epoch";
    loomc_module_t *raw = nullptr;
    if (!LinkConfiguredProductsWithMma(
            context.get(), workspace.get(), facts.source, products,
            {prefill.c_str(), decode.c_str()}, true, &raw, &error)) {
      ADD_FAILURE() << error;
      continue;
    }
    Module module(raw, loomc_module_release);
    const auto linked = Text(module.get());
    const auto resolved =
        family == "llama"
            ? std::string(g.route)
            : std::string("kernel.launch @llm.routing.") + g.route;
    EXPECT_NE(linked.find(resolved), std::string::npos);

    auto bad = m;
    const auto preserved = facts.source;
    if (family == "llama")
      bad.key_head_width = bad.value_head_width = bad.rope.width = 47;
    else if (family == "llama4")
      bad.routed_experts->expert_count = 31;
    else if (family == "mimo2")
      bad.routed_experts->expert_count = 95;
    else if (olmoe)
      bad.routed_experts->expert_count = 129;
    else
      bad.routed_experts->experts_per_token = g.experts == 288 ? 7 : 17;
    EXPECT_FALSE(DeriveConfiguration(bad, "fixture", settings, &facts, &error));
    EXPECT_EQ(facts.source, preserved);
    EXPECT_NE(error.find(g.experts ? "routing operation geometry"
                                   : "decoder geometry"),
              std::string::npos)
        << error;
    if (family == "mimo2") {
      bad = m;
      bad.routed_experts->feed_forward_width = 16512;
      EXPECT_FALSE(
          DeriveConfiguration(bad, "fixture", settings, &facts, &error));
      EXPECT_EQ(facts.source, preserved);
      EXPECT_NE(error.find("routing operation geometry"), std::string::npos)
          << error;
    }
  }
}

TEST_P(LinkedConfigTest, ClassicDecoderUsesBoundedLearnedPositions) {
  hrx::model::GgufCatalog catalog;
  catalog.architecture = "gpt2";
  for (const auto &[key, value] :
       std::map<std::string, uint64_t>{{"block_count", 1},
                                       {"embedding_length", 128},
                                       {"context_length", 1024},
                                       {"feed_forward_length", 512},
                                       {"attention.head_count", 2},
                                       {"vocab_size", 256}})
    catalog.metadata.push_back({"gpt2." + key, 4, value});
  catalog.metadata.push_back({"gpt2.attention.layer_norm_epsilon", 6, 1e-5});

  uint64_t offset = 4096;
  const auto append = [&](const char *name, int64_t width, int64_t rows = 1,
                          uint32_t tag = 0) {
    hrx::model::TensorRecord tensor;
    tensor.name = name;
    tensor.rank = rows == 1 ? 1 : 2;
    tensor.normalized_extents = {width, rows, 1, 1};
    tensor.storage_type = tag;
    ASSERT_TRUE(
        hrx::model::EncodedTensorByteSize(tag, width, rows, &tensor.byte_size));
    tensor.absolute_offset = offset;
    offset += (tensor.byte_size + 31) / 32 * 32;
    catalog.tensors.push_back(tensor);
  };
  append("token_embd.weight", 128, 256, 8);
  append("position_embd.weight", 128, 1024);
  for (const char *name :
       {"output_norm.weight", "output_norm.bias", "blk.0.attn_norm.weight",
        "blk.0.attn_norm.bias", "blk.0.ffn_norm.weight", "blk.0.ffn_norm.bias",
        "blk.0.attn_output.bias", "blk.0.ffn_down.bias"})
    append(name, 128);
  append("blk.0.attn_qkv.bias", 384);
  append("blk.0.ffn_up.bias", 512);
  append("blk.0.attn_qkv.weight", 128, 384, 8);
  append("blk.0.attn_output.weight", 128, 128, 8);
  append("blk.0.ffn_up.weight", 128, 512, 8);
  append("blk.0.ffn_down.weight", 512, 128, 8);
  catalog.file_size = offset;

  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error))
      << error;
  EXPECT_EQ(descriptor.rope.width, 0u);
  EXPECT_FALSE(descriptor.layers.front().rope_enabled);
  EXPECT_TRUE(descriptor.output_tied_to_embedding);
  ConfigurationFacts facts;
  EXPECT_FALSE(
      DeriveConfiguration(descriptor, "fixture", {512, 1088}, &facts, &error));
  EXPECT_NE(error.find("requested token=512, context=1088"), std::string::npos);
  EXPECT_NE(error.find("training context 1024"), std::string::npos);
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {512, 1024}, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/gpt2", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("gpt2", *platform))
    products.push_back(Product(provider));
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkConfiguredProductsWithMma(
      context.get(), workspace.get(), facts.source, products,
      {"generated.gpt2_epoch", "generated.gpt2_decode_epoch"}, true, &raw,
      &error))
      << error;
  Module module(raw, loomc_module_release);
  const auto text = Text(module.get());
  for (const char *required :
       {"position_embd.weight", "@llm.decoder.add_position_embedding",
        "@llm.normalization.affine_layernorm_f32", "@llm.decoder.activate_ffn",
        "attn_qkv.bias"})
    EXPECT_NE(text.find(required), std::string::npos) << required;

  // Tying a missing language head to the embedding does not imply that a
  // publication with only a language head can replace its missing embedding.
  catalog.tensors.front().name = "output.weight";
  EXPECT_FALSE(hrx::model::LoadModelDescriptor(catalog, &descriptor, &error));
  EXPECT_EQ(error, "missing required tensor: token_embd.weight");
}

TEST_P(LinkedConfigTest, LlamaIndependentFfnAdmitsHalfKBlockWidthsForQ8Down) {
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/llama", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("llama", *platform))
    products.push_back(Product(provider));
  for (const uint64_t width : {384, 5504}) {
    auto descriptor = hrx::loom_port::testing::LlamaModelFacts(
        2048, 64000, width, 1, 16, 12, false, false);
    uint64_t offset = 0;
    for (auto &binding : descriptor.layers.front().tensors) {
      auto &tensor = binding.tensor;
      if (binding.role == "ffn_down")
        tensor.storage_type = 8;
      ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
          tensor.storage_type, tensor.normalized_extents[0],
          tensor.normalized_extents[1], &tensor.byte_size));
      tensor.absolute_offset =
          descriptor.globals.back().tensor.absolute_offset +
          descriptor.globals.back().tensor.byte_size + offset;
      offset += (tensor.byte_size + 255) / 256 * 256;
    }
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {512, 32768}, &facts,
                                    &error))
        << error;
    facts.source += hrx::loom_port::testing::StopFacts({});
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products,
        {"generated.llama_epoch", "generated.llama_decode_epoch"}, true, &raw,
        &error))
        << error;
    Module module(raw, loomc_module_release);
    EXPECT_NE(Text(module.get()).find("ggml_linear_q8_0_q8_1_x4"),
              std::string::npos);
    for (auto &binding : descriptor.layers.front().tensors)
      if (binding.role == "ffn_down")
        binding.tensor.storage_type = 14;
    EXPECT_FALSE(DeriveConfiguration(descriptor, "fixture", {512, 32768},
                                     &facts, &error));
  }
}

TEST_P(LinkedConfigTest, CompactLlamaHeadsUseGfx11PrefillAndDecode) {
  const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/llama", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("llama", *platform))
    products.push_back(Product(provider));

  loomc_module_t *raw_provider = nullptr;
  std::string error;
  ASSERT_TRUE(hrx::loom::ReadLinkProduct(context.get(), workspace.get(),
                                         products.front(), &raw_provider,
                                         &error, nullptr, nullptr))
      << error;
  Module provider(raw_provider, loomc_module_release);
  loomc_config_binding_t binding{
      loomc_make_cstring_view("llm.platform.attention.compact_h64"),
      loomc_make_cstring_view("1")};
  loomc_module_config_options_t options{};
  options.config.bindings = &binding;
  options.config.binding_count = 1;
  loomc_result_t *raw_result = nullptr;
  ASSERT_TRUE(
      Ok(loomc_module_apply_config(provider.get(), workspace.get(), &options,
                                   loomc_allocator_system(), &raw_result)));
  Owner<loomc_result_t, loomc_result_release> configured(raw_result,
                                                         loomc_result_release);
  ASSERT_TRUE(loomc_result_succeeded(configured.get()))
      << Diagnostics(configured.get());

  for (const int width : {32, 37, 48, 64}) {
    for (const int rows : {1, 17, 512}) {
      SCOPED_TRACE(::testing::Message() << "H=" << width << " rows=" << rows);
      std::ostringstream source;
      source
          << "config.def @loom_port.model.query_heads = 6 : index\n"
          << "config.def @loom_port.model.kv_heads = 2 : index\n"
          << "config.def @loom_port.model.head_size = " << width << " : index\n"
          << "config.def @loom_port.model.hidden_size = " << 6 * width
          << " : index\n"
          << "config.def @loom_port.model.layer_count = 1 : index\n"
          << "config.def @loom_port.model.kv_size = " << 2 * width
          << " : index\n"
          << "config.def @loom_port.model.attention_scale = 0.125 : f32\n"
          << "config.def @loom_port.attention.cache_capacity = 2560 : index\n"
          << "config.def @loom_port.attention.pool_capacity = 2560 : index\n"
          << R"loom(template.decl @loom_port.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)
command.def public @proof.root() launch(%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer){
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
)loom"
          << "  %rows = index.constant " << rows << " : index\n"
          << R"loom(  template.apply<@loom_port.llama.attend_rows>(%zero,%zero,%rows,%origin,%origin,%origin,%control,%map,%query,%cache,%out):(index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)
  command.return
}
)loom";
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), source.str(), products,
          {"proof.root"}, true, &raw, &error, nullptr, nullptr, {},
          provider.get()))
          << error;
      Module module(raw, loomc_module_release);
      const auto linked = Text(module.get());
      EXPECT_EQ(linked.find("nm.copy"), std::string::npos);
      EXPECT_EQ(linked.find("kernel.launch @llama32_attention_rows["),
                std::string::npos);
      const std::string leaf =
          rows == 1 ? (width == 64 ? "native_partition_h64"
                                   : "native_partition_compact_h64")
                    : "flash2_compact_h64";
      EXPECT_NE(
          linked.find("kernel.launch @llm.platform.attention." + leaf + "["),
          std::string::npos);
    }
  }
}

TEST_P(LinkedConfigTest, LlamaPrefillPreservesFreshPrecisionAndFallback) {
  struct Case {
    int rows, phase, capacity, heads;
    bool bulk;
    int width = 128;
    bool flash2 = false;
    size_t layers = 1;
  };
  for (const auto c : {Case{17, 0, 1024, 24, true},
                       {32, 0, 512, 24, true},
                       {128, 0, 8192, 24, true},
                       {16, 0, 512, 24, false},
                       {32, 1, 512, 24, false},
                       {1, 0, 4096, 24, false},
                       {1, 0, 2560, 32, false},
                       {32, 0, 512, 32, true},
                       {64, 0, 1024, 32, true, 128, true},
                       {65, 0, 1024, 32, true},
                       {512, 0, 2560, 32, true, 128, true},
                       {512, 0, 4096, 32, true, 128, true},
                       {32, 0, 512, 16, false},
                       {17, 0, 512, 32, true, 64},
                       {16, 0, 512, 32, false, 64},
                       {32, 1, 512, 32, false, 64},
                       {17, 0, 512, 32, false, 32},
                       {17, 0, 512, 32, false, 96},
                       {1, 0, 2048, 64, false, 128, false, 80}}) {
    SCOPED_TRACE(std::to_string(c.rows) + "/" + std::to_string(c.phase) + "/" +
                 std::to_string(c.capacity) + "/" + std::to_string(c.heads) +
                 "/h" + std::to_string(c.width));
    auto descriptor = hrx::loom_port::testing::LlamaModelFacts(
        c.heads * c.width, 128256, 8192, c.layers, c.heads);
    if (c.width != 128) {
      descriptor.key_head_width = descriptor.value_head_width = c.width;
      descriptor.rope.width = c.width;
      uint64_t offset = 4096;
      std::map<std::string, hrx::model::TensorRecord> tensors;
      auto resize = [&](hrx::model::TensorBinding &binding) {
        auto &tensor = binding.tensor;
        if (auto found = tensors.find(tensor.name); found != tensors.end()) {
          tensor = found->second;
          return;
        }
        if (binding.role == "rope_frequencies")
          tensor.normalized_extents[0] = c.width / 2;
        if (binding.role == "key" || binding.role == "value")
          tensor.normalized_extents[1] = 8 * c.width;
        ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
            tensor.storage_type, tensor.normalized_extents[0],
            tensor.rank == 2 ? tensor.normalized_extents[1] : 1,
            &tensor.byte_size));
        tensor.absolute_offset = offset;
        offset += (tensor.byte_size + 255) / 256 * 256;
        tensors.emplace(tensor.name, tensor);
      };
      for (auto &binding : descriptor.globals)
        resize(binding);
      for (auto &layer : descriptor.layers)
        for (auto &binding : layer.tensors)
          resize(binding);
    }
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture",
                                    {uint64_t(c.rows), uint64_t(c.capacity)},
                                    &facts, &error))
        << error;
    std::ostringstream source;
    source
        << facts.source << hrx::loom_port::testing::StopFacts({})
        << "template.decl @loom_port.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)\n"
        << "command.def public @proof.root() launch(%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer){\n"
        << "%rows=index.constant " << c.rows << ":index\n%phase=index.constant "
        << c.phase << ":index\n%layer=index.constant " << c.layers - 1
        << ":index\n%co=index.constant 12:offset\n%cb=index.constant 64:offset\n%mo=index.constant 16:offset\n"
        << "template.apply<@loom_port.llama.attend_rows>(%layer,%phase,%rows,%co,%cb,%mo,%control,%map,%query,%cache,%out):(index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\ncommand.return\n}\n";
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment("lib/architectures/llama", "implementation"),
        Product(platform->targets)};
    for (const auto *provider : SelectArchitectureProducts("llama", *platform))
      products.push_back(Product(provider));
    auto module = Link(source.str(), products);
    ASSERT_NE(module, nullptr);
    const auto text = Text(module.get());
    const auto leaf = "flash_prefill_h" + std::to_string(c.width) +
                      (c.heads == 24 ? "_gqa3" : "_gqa4") + "_precise_bulk";
    const std::regex call(
        std::string(R"(kernel\.launch @llm\.platform\.attention\.)") + leaf +
        R"(\[[^\n]*?\]\([^,]+, [^,]+, (%[^, ]+),)");
    std::smatch match;
    EXPECT_EQ(std::regex_search(text, match, call), c.bulk);
    EXPECT_EQ(
        text.find("kernel.launch @llm.platform.attention.flash2_h128_gqa4[") !=
            std::string::npos,
        c.flash2);
    if (c.bulk) {
      ASSERT_EQ(match.size(), 2u);
      EXPECT_NE(text.find(match[1].str() + " = index.constant 256 : index"),
                std::string::npos);
    }
    Observe(module.get(),
            "llama-general-r" + std::to_string(c.rows) + "-phase" +
                std::to_string(c.phase) + "-c" + std::to_string(c.capacity) +
                "-qh" + std::to_string(c.heads) + "-h" +
                std::to_string(c.width),
            false);
  }
}

TEST_P(LinkedConfigTest, Qwen3H64PublishesNormalizedAttentionAtItsActualWidth) {
  const auto descriptor =
      hrx::loom_port::testing::Qwen3ModelFacts(768, 1, true, 12, 4, 2048, 64);
  ConfigurationFacts facts;
  std::string error;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {17, 4096}, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  std::vector<std::string> products{
      Fragment("lib/architectures/qwen3", "implementation"),
      Product(platform->targets)};
  for (const auto *provider : SelectArchitectureProducts("qwen3", *platform))
    products.push_back(Product(provider));
  for (const auto *root :
       {"generated.qwen3_epoch", "generated.qwen3_decode_epoch"}) {
    SCOPED_TRACE(root);
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(context.get(), workspace.get(),
                                              facts.source, products, {root},
                                              true, &raw, &error))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_NE(text.find("kernel.launch @llm.attention.qk_rope_store_h64["),
              std::string::npos);
    EXPECT_EQ(text.find("kernel.launch @llm.attention.qk_rope_store_h128["),
              std::string::npos);
  }
}

TEST_P(LinkedConfigTest, SharedSingletonSelectionPreservesLlamaPolicy) {
  auto catalog = hrx::loom_port::testing::qwen2::Catalog(1536, 1, 8960);
  for (auto &metadata : catalog.metadata)
    if (metadata.key == "qwen2.attention.head_count")
      metadata.scalar = uint64_t{24};
  uint64_t offset = 4096;
  for (auto &tensor : catalog.tensors) {
    if (tensor.name.find("attn_k.") != std::string::npos ||
        tensor.name.find("attn_v.") != std::string::npos)
      tensor.normalized_extents[tensor.rank == 2 ? 1 : 0] = 128;
    ASSERT_TRUE(hrx::model::EncodedTensorByteSize(
        tensor.storage_type, tensor.normalized_extents[0],
        tensor.rank == 2 ? tensor.normalized_extents[1] : 1,
        &tensor.byte_size));
    tensor.absolute_offset = offset;
    offset += (tensor.byte_size + 31) / 32 * 32;
  }
  hrx::model::ModelDescriptor qwen;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(catalog, &qwen, &error)) << error;
  auto alias = hrx::loom_port::testing::qwen2::ModelFacts(1536, 1, 8960);
  alias.family = "qwen2vl";
  alias.vision_language.emplace();
  alias.vision_language->rope_sections = {16, 16, 16, 16};
  alias.vision_language->interleaved_rope = false;
  auto llama =
      hrx::loom_port::testing::LlamaModelFacts(3072, 128256, 8192, 1, 24);
  auto qwen128 = hrx::loom_port::testing::qwen2::ModelFacts(1536, 1, 8960);
  for (const auto &descriptor : {qwen, alias, qwen128, llama}) {
    for (const bool singleton : {true, false}) {
      SCOPED_TRACE(descriptor.family);
      SCOPED_TRACE(singleton);
      ConfigurationFacts facts;
      ASSERT_TRUE(DeriveConfiguration(descriptor, "fixture", {17, 4096}, &facts,
                                      &error))
          << error;
      facts.source += hrx::loom_port::testing::StopFacts({});
      const auto root_name = "generated." + descriptor.family +
                             (singleton ? "_decode_epoch" : "_epoch");
      const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
      ASSERT_NE(platform, nullptr);
      std::vector<std::string> products{
          Fragment(("lib/architectures/" + descriptor.family).c_str(),
                   "implementation"),
          Product(platform->targets)};
      for (const auto *provider :
           SelectArchitectureProducts(descriptor.family, *platform))
        products.push_back(Product(provider));
      loomc_module_t *raw = nullptr;
      ASSERT_TRUE(LinkConfiguredProductsWithMma(
          context.get(), workspace.get(), facts.source, products,
          {root_name.c_str()}, true, &raw, &error))
          << error;
      Module module(raw, loomc_module_release);
      const auto text = Text(module.get());
      const bool expected = singleton && descriptor.family == "llama";
      EXPECT_EQ(
          text.find("kernel.launch @llm.platform.attention.decode_state[") !=
              std::string::npos,
          expected);
      const bool native = singleton && descriptor.family != "llama";
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.combine_decode_state[") !=
              std::string::npos,
          native);
      EXPECT_EQ(text.find("kernel.launch @llm.platform.attention."
                          "combine_decode_state_grouped[") != std::string::npos,
                expected);
      EXPECT_EQ(
          text.find("kernel.launch @llm.rmsnorm.pack_q8_1_x4_singleton[") !=
              std::string::npos,
          expected);
      const bool h64 =
          descriptor.family == "qwen2" &&
          descriptor.embedding_width / descriptor.layers.front().query_heads ==
              64;
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.native_partition_h64[") !=
              std::string::npos,
          native && h64);
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.platform.attention.native_partition_h128[") !=
              std::string::npos,
          native && !h64);
      if (descriptor.family != "llama")
        EXPECT_EQ(
            text.find(
                h64 ? "kernel.launch @llm.decoder.attention_rows_h64["
                    : "kernel.launch @llm.decoder.attention_rows_h128[") !=
                std::string::npos,
            !singleton);
      CheckExecutionRows(module.get(), singleton ? 1 : 17);
      if (expected)
        Observe(module.get(), "nongated-" + descriptor.family + "-decode",
                false, {}, root_name);
    }
  }
}

TEST_P(LinkedConfigTest, NativeSingletonUsesStructuralCapacityAndPool) {
  hrx::model::ModelDescriptor qwen;
  std::string error;
  ASSERT_TRUE(Qwen2H64Facts(&qwen, &error)) << error;
  // The maintained VL contract admits H128; do not invent H64 M-RoPE support.
  auto alias = hrx::loom_port::testing::qwen2::ModelFacts(1536, 1, 8960);
  alias.family = "qwen2vl";
  alias.vision_language.emplace();
  alias.vision_language->rope_sections = {16, 16, 16, 16};
  alias.vision_language->interleaved_rope = false;
  struct Route {
    bool vision;
    bool singleton;
    uint32_t context;
    uint32_t pool;
    bool late = false;
  };
  for (const auto &route : std::array<Route, 6>{{
           {false, true, 4096, 4096},
           {false, false, 4096, 4096},
           {false, true, 8192, 8192},
           {false, true, 4096, 8192},
           {true, true, 4096, 4096},
           {false, true, 4096, 4096, true},
       }}) {
    const auto &descriptor = route.vision ? alias : qwen;
    SCOPED_TRACE(descriptor.family);
    SCOPED_TRACE(route.singleton);
    SCOPED_TRACE(route.context);
    SCOPED_TRACE(route.pool);
    ConfigurationFacts facts;
    ConfigurationSettings settings{17, route.context};
    if (route.late)
      settings.runtime_pool_keys = {"loom_port.attention.pool_capacity"};
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", settings, &facts, &error))
        << error;
    if (route.pool != route.context) {
      const std::string key =
          "@loom_port.attention.pool_capacity = 4096 : index";
      const auto at = facts.source.find(key);
      ASSERT_NE(at, std::string::npos);
      facts.source.replace(at, key.size(),
                           "@loom_port.attention.pool_capacity = 8192 : index");
    }
    facts.source += hrx::loom_port::testing::StopFacts({});
    const auto root = "generated." + descriptor.family +
                      (route.singleton ? "_decode_epoch" : "_epoch");
    const auto *platform = SelectPlatform("amdgpu:gfx11-generic");
    ASSERT_NE(platform, nullptr);
    std::vector<std::string> products{
        Fragment(("lib/architectures/" + descriptor.family).c_str(),
                 "implementation"),
        Product(platform->targets)};
    for (const auto *provider :
         SelectArchitectureProducts(descriptor.family, *platform))
      products.push_back(Product(provider));
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products, {root.c_str()},
        true, &raw, &error, nullptr, nullptr, facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    const bool selected = !route.vision && route.singleton;
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.native_partition_h64[") !=
            std::string::npos,
        selected);
    EXPECT_EQ(
        text.find(
            "kernel.launch @llm.platform.attention.native_partition_h128[") !=
            std::string::npos,
        route.vision && route.singleton);
    if (!route.vision)
      EXPECT_EQ(
          text.find(
              "kernel.launch @llm.decoder.attention_rows_h64_or_empty[") !=
              std::string::npos,
          !selected);
    if (route.late) {
      EXPECT_NE(text.find("config.get @loom_port.attention.pool_capacity"),
                std::string::npos);
      for (const char *pool : {"4096", "8192"}) {
        ASSERT_TRUE(hrx::loom::ValidateLateConfiguration(
            context.get(), workspace.get(), module.get(),
            {{"loom_port.attention.pool_capacity", pool}}, &error))
            << error;
        loomc_module_t *copy = nullptr;
        ASSERT_TRUE(Ok(loomc_module_clone(module.get(), workspace.get(),
                                          loomc_allocator_system(), &copy)));
        Module bound(copy, loomc_module_release);
        loomc_config_binding_t binding{
            loomc_make_cstring_view("loom_port.attention.pool_capacity"),
            loomc_make_cstring_view(pool)};
        loomc_module_config_options_t options{};
        options.config.bindings = &binding;
        options.config.binding_count = 1;
        options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
        loomc_result_t *configured = nullptr;
        ASSERT_TRUE(Ok(
            loomc_module_apply_config(bound.get(), workspace.get(), &options,
                                      loomc_allocator_system(), &configured)));
        Owner<loomc_result_t, loomc_result_release> configured_result(
            configured, loomc_result_release);
        ASSERT_TRUE(configured && loomc_result_succeeded(configured))
            << Diagnostics(configured);
        Observe(bound.get(), std::string("qwen2-native-h64-pool-") + pool, true,
                {}, root);
      }
    }
    CheckExecutionRows(module.get(), route.singleton ? 1 : 17);
    if (selected && !route.late)
      Observe(module.get(), "qwen2-native-h64-decode", true, {}, root);
  }
}

TEST_P(LinkedConfigTest, SmolLm3SplitQ8DecodeCompiles) {
  hrx::model::ModelDescriptor descriptor;
  std::string error;
  ASSERT_TRUE(hrx::model::LoadModelDescriptor(
      hrx::model::testing::SmolLm3Catalog(), &descriptor, &error))
      << error;
  ConfigurationFacts facts;
  ASSERT_TRUE(
      DeriveConfiguration(descriptor, "fixture", {512, 2560}, &facts, &error))
      << error;
  facts.source += hrx::loom_port::testing::StopFacts({});
  const auto *architecture = SelectArchitecture(descriptor.family);
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_TRUE(architecture && platform);
  loomc_module_t *raw = nullptr;
  ASSERT_TRUE(LinkNumericalProducts(
      context.get(), workspace.get(), root.string(), facts.source,
      *architecture, *platform, &raw, &error, false, nullptr, nullptr, {}, 512))
      << error;
  Module module(raw, loomc_module_release);
  EXPECT_NE(
      Text(module.get())
          .find("kernel.launch @llm.platform.projection.split_q8_gate_up["),
      std::string::npos);
  Observe(module.get(), "smollm3-split-q8-decode", true, {},
          "generated.smollm3_decode_epoch", false, false, platform->selector);
}

TEST_P(LinkedConfigTest, DenseGqaNormOrderAndPlacement) {
  const auto *platform = SelectPlatform("amdgpu:gfx1151");
  ASSERT_NE(platform, nullptr);
  for (bool grouped : {false, true}) {
    auto descriptor =
        hrx::loom_port::testing::Qwen3ModelFacts(512, 1, !grouped, 4, 2, 768);
    descriptor.family = grouped ? "k2-horizon" : "hunyuan-dense";
    SCOPED_TRACE(descriptor.family);
    if (grouped) {
      descriptor.rms_norm_groups = 4;
      auto &tensors = descriptor.layers.front().tensors;
      tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                   [](const auto &binding) {
                                     return binding.role == "query_norm" ||
                                            binding.role == "key_norm";
                                   }),
                    tensors.end());
    }

    const auto *architecture = SelectArchitecture(descriptor.family);
    ASSERT_NE(architecture, nullptr);
    ConfigurationFacts facts;
    std::string error;
    ASSERT_TRUE(
        DeriveConfiguration(descriptor, "fixture", {16, 32768}, &facts, &error))
        << error;
    const auto policy = grouped ? "loom_port.model.rms_norm_groups = 4"
                                : "loom_port.model.qk_prep_mode = 6";
    EXPECT_NE(facts.source.find(policy), std::string::npos);
    facts.source += hrx::loom_port::testing::StopFacts({});
    std::vector<std::string> products{
        Fragment(("lib/architectures/" + descriptor.family).c_str(),
                 "implementation"),
        Product(platform->targets)};
    for (const auto *provider :
         SelectArchitectureProducts(descriptor.family, *platform))
      products.push_back(Product(provider));
    const auto root = "generated." + descriptor.family + "_epoch";
    loomc_module_t *raw = nullptr;
    ASSERT_TRUE(LinkConfiguredProductsWithMma(
        context.get(), workspace.get(), facts.source, products, {root.c_str()},
        true, &raw, &error, nullptr, nullptr, facts.runtime_pool_defaults))
        << error;
    Module module(raw, loomc_module_release);
    const auto text = Text(module.get());
    EXPECT_EQ(text.find("kernel.launch @llm.normalization.grouped_rmsnorm[") !=
                  std::string::npos,
              grouped);
    EXPECT_EQ(text.find("kernel.launch @llm.attention.qk_rope_store_h128[") !=
                  std::string::npos,
              !grouped);
  }
}

INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, LinkedConfigTest,
                         ::testing::ValuesIn(LinkedConfigFormats()));
} // namespace
