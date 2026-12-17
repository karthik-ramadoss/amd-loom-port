// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/linking.h"
#include "tools/model/gguf_catalog.h"
#include "loomc/context.h"
#include "loomc/module.h"
#include "loomc/status.h"
#include "loomc/target/amdgpu.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
namespace {
template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Runfile(const std::string &path) {
  return std::string(std::getenv("TEST_SRCDIR")) + "/" +
         std::getenv("TEST_WORKSPACE") + "/" + path;
}
TEST(SigmoidMaterialization, FiniteTypedProfiles) {
  for (bool bc : {false, true}) {
    loomc_target_environment_t *raw_env = nullptr;
    ASSERT_TRUE(loomc_status_is_ok(loomc_target_environment_create_amdgpu(
        loomc_allocator_system(), &raw_env)));
    Owner<loomc_target_environment_t, loomc_target_environment_release> env(
        raw_env, loomc_target_environment_release);
    loomc_context_target_options_t target{};
    target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target.target_environment = env.get();
    loomc_context_options_t options{};
    options.next = &target;
    loomc_context_t *raw_context = nullptr;
    ASSERT_TRUE(loomc_status_is_ok(loomc_context_create(
        &options, loomc_allocator_system(), &raw_context)));
    Owner<loomc_context_t, loomc_context_release> context(
        raw_context, loomc_context_release);
    loomc_workspace_t *raw_workspace = nullptr;
    ASSERT_TRUE(loomc_status_is_ok(loomc_workspace_create(
        nullptr, loomc_allocator_system(), &raw_workspace)));
    Owner<loomc_workspace_t, loomc_workspace_release> workspace(
        raw_workspace, loomc_workspace_release);
    for (int policy = 0; policy < 4; ++policy) {
      const bool bias = policy != 1;
      const std::string entry = policy == 0   ? "sigmoid_bias_top4"
                                : policy == 1 ? "sigmoid_top6"
                                : policy == 2 ? "sigmoid_bias_top8"
                                              : "softmax_bias_top4";
      const int X = policy == 3   ? 32
                    : policy == 0 ? 64
                                  : 256,
                T = (policy == 0 || policy == 3) ? 4
                    : policy == 1                ? 6
                                                 : 8;
      for (const auto &kind :
           {"valid1",       "valid17",      "valid512",    "capacity0",
            "capacity513",  "wrong_D",      "wrong_X",     "wrong_T",
            "count_short",  "count_long",   "count_type",  "count_rank",
            "input_short",  "input_long",   "input_rank",  "input_type",
            "router_short", "router_long",  "router_rank", "router_bf16",
            "bias_short",   "bias_long",    "bias_type",   "bias_rank",
            "bias_missing", "id_short",     "id_long",     "id_type",
            "id_rank",      "weight_short", "weight_long", "weight_type",
            "weight_rank"}) {
        std::string k = kind;
        if (!bias && k.rfind("bias_", 0) == 0)
          continue;
        SCOPED_TRACE(entry + "/" + k + (bc ? "/BC" : "/SOURCE"));
        int C = k == "valid17"       ? 17
                : k == "valid512"    ? 512
                : k == "capacity0"   ? 0
                : k == "capacity513" ? 513
                                     : 1;
        int D = k == "wrong_D" ? 1025 : policy == 3 ? 2880 : 2048;
        int experts = k == "wrong_X" ? 48 : X;
        int topk = k == "wrong_T" ? (policy == 2 ? 17 : T + 1) : T;
        std::vector<std::pair<std::string, std::string>> views = {
            {"count", k == "count_short"  ? "2xi32"
                      : k == "count_long" ? "4xi32"
                      : k == "count_type" ? "3xf32"
                                          : "3xi32"},
            {"input", std::to_string(C) + "x" + std::to_string(D) + "xf32"},
            {"router",
             std::to_string(experts) + "x" + std::to_string(D) + "xf32"}};
        if (bias)
          views.push_back({"bias", std::to_string(experts) + "xf32"});
        views.push_back(
            {"ids", std::to_string(C) + "x" + std::to_string(topk) + "xi32"});
        views.push_back({"weights", std::to_string(C) + "x" +
                                        std::to_string(topk) + "xf32"});
        for (auto &v : views) {
          const auto prefix = v.first == "ids"       ? "id"
                              : v.first == "weights" ? "weight"
                                                     : v.first;
          if (k == prefix + "_short" || k == prefix + "_long") {
            int n = v.first == "input" || v.first == "router" ? D
                    : v.first == "bias"                       ? experts
                                                              : topk;
            int outer =
                v.first == "input" || v.first == "ids" || v.first == "weights"
                    ? C
                    : experts;
            v.second = (v.first == "bias" ? "" : std::to_string(outer) + "x") +
                       std::to_string(n + (k == prefix + "_short" ? -1 : 1)) +
                       (v.first == "ids" ? "xi32" : "xf32");
          }
          if (k == prefix + "_rank") {
            if (v.first == "count")
              v.second = "1x3xi32";
            else if (v.first == "bias")
              v.second = "1x" + std::to_string(experts) + "xf32";
            else if (v.first == "ids" || v.first == "weights")
              v.second = std::to_string(C * topk) +
                         (v.first == "ids" ? "xi32" : "xf32");
            else
              v.second =
                  std::to_string((v.first == "input" ? C : experts) * D) +
                  "xf32";
          }
          if (k == prefix + "_type" ||
              (k == "router_bf16" && v.first == "router")) {
            auto at = v.second.rfind('x');
            v.second.replace(at + 1, std::string::npos,
                             k == "router_bf16" ? "bf16"
                             : (v.first == "ids" || v.first == "count")
                                 ? "f32"
                                 : "i32");
          }
        }
        if (k == "bias_missing")
          views.erase(views.begin() + 3);
        std::ostringstream call, types, body;
        for (size_t i = 0; i < views.size(); ++i) {
          if (i) {
            call << ",";
            types << ",";
          }
          const auto &[n, shape] = views[i];
          call << "%" << n << "v";
          types << "view<" << shape << ">";
          body << "  %" << n << "v = buffer.view %" << n
               << "[%origin] : buffer -> view<" << shape << ">\n";
        }
        std::ostringstream source;
        source
            << "template.decl @llm.routing." << entry
            << "(%C:index,%D:index,%X:index,%T:index,"
            << "%count:view<3xi32>,%input:view<[%C]x[%D]xf32>,%router:view<[%X]x[%D]xf32>"
            << (bias ? ",%bias:view<[%X]xf32>" : "")
            << ",%ids:view<[%C]x[%T]xi32>,%weights:view<[%C]x[%T]xf32>)\ncommand.def public @probe() launch(";
        for (size_t i = 0; i < views.size(); ++i) {
          if (i)
            source << ",";
          source << "%" << views[i].first << ":buffer";
        }
        source << ") {\n  %C = index.constant " << C
               << " : index\n  %D = index.constant " << D
               << " : index\n  %X = index.constant " << experts
               << " : index\n  %T = index.constant " << topk
               << " : index\n  %origin = index.constant 64 : offset\n"
               << body.str() << "  template.apply<@llm.routing." << entry
               << ">(%C,%D,%X,%T," << call.str()
               << ") : (index,index,index,index," << types.str()
               << ")\n  command.return\n}\n";
        loomc_module_t *module = nullptr;
        std::string error;
        bool ok = hrx::loom_port::LinkConfiguredProducts(
            context.get(), workspace.get(), source.str(),
            {Runfile(std::string("lib/programs/ffn/routed_selection") +
                     (bc ? ".loombc" : "_text.loom")),
             Runfile("lib/platforms/amdgpu/gfx11/targets.loom")},
            {"probe"}, true, &module, &error);
        Owner<loomc_module_t, loomc_module_release> owner(module,
                                                          loomc_module_release);
        bool expected = k.rfind("valid", 0) == 0;
        EXPECT_EQ(ok, expected) << error;
        if (!expected) {
          EXPECT_EQ(module, nullptr);
          EXPECT_FALSE(error.empty());
        }
      }
    }
  }
}

TEST(SigmoidMaterialization, ActualF32RouterAndBiasCatalogs) {
  struct Input {
    const char *env;
    int layer, experts, tensors;
    uint64_t size, router_offset, bias_offset;
  };
  for (const auto &i :
       std::vector<Input>{{"LOOM_PORT_SIGMOID_LFM_GGUF", 2, 64, 428,
                           14526259296ull, 620661088, 342263904},
                          {"LOOM_PORT_SIGMOID_FLINT_GGUF", 2, 256, 779,
                           23387911136ull, 1065796832, 0},
                          {"LOOM_PORT_SIGMOID_LAGUNA_GGUF", 1, 256, 678,
                           19563570240ull, 683809856, 380704832}}) {
    const char *path = std::getenv(i.env);
    if (!path || !*path)
      GTEST_SKIP() << i.env << " missing";
    SCOPED_TRACE(i.env);
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path, "rb"),
                                                       std::fclose);
    ASSERT_TRUE(file);
    ASSERT_EQ(std::setvbuf(file.get(), nullptr, _IONBF, 0), 0);
    hrx::model::GgufCatalog catalog;
    std::string error;
    ASSERT_TRUE(hrx::model::ReadGgufCatalog(file.get(), &catalog, &error))
        << error;
    EXPECT_EQ(catalog.tensors.size(), i.tensors);
    EXPECT_EQ(catalog.file_size, i.size);
    for (bool bias : {false, true}) {
      if (bias && !i.bias_offset)
        continue;
      const std::string name =
          "blk." + std::to_string(i.layer) +
          (bias ? ".exp_probs_b.bias" : ".ffn_gate_inp.weight");
      auto t = std::find_if(catalog.tensors.begin(), catalog.tensors.end(),
                            [&](const auto &t) { return t.name == name; });
      ASSERT_NE(t, catalog.tensors.end());
      EXPECT_EQ(t->storage_type, 0);
      EXPECT_EQ(t->rank, bias ? 1 : 2);
      EXPECT_EQ(t->normalized_extents[0], bias ? i.experts : 2048);
      EXPECT_EQ(t->normalized_extents[1], bias ? 1 : i.experts);
      EXPECT_EQ(t->byte_size, uint64_t(4 * i.experts) * (bias ? 1 : 2048));
      EXPECT_EQ(t->absolute_offset, bias ? i.bias_offset : i.router_offset);
    }
  }
}
} // namespace
