// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/linking.h"
#include "loomc/context.h"
#include "loomc/module.h"
#include "loomc/status.h"
#include "loomc/target/amdgpu.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {
template <typename T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
std::string Message(loomc_status_t status) {
  const auto m = loomc_status_message(status);
  std::string result(m.data ? m.data : "", m.size);
  loomc_status_free(status);
  return result;
}
std::string Runfile(const std::string &path) {
  return std::string(std::getenv("TEST_SRCDIR")) + "/" +
         std::getenv("TEST_WORKSPACE") + "/" + path;
}
int64_t Bytes(int tag, int width, int rows) {
  const int block = tag == 7 || tag == 8 ? 32 : 256;
  const int bytes = tag == 7    ? 24
                    : tag == 8  ? 34
                    : tag == 10 ? 84
                    : tag == 13 ? 176
                    : tag == 18 ? 98
                                : 144;
  return int64_t{512} * rows * (width / block) * bytes;
}
struct Case {
  int capacity = 1, gate = 12, up = 13, down = 7;
  int delta_role = -1, delta_bytes = 0;
  bool bad_router = false, bad_input = false, bad_shared = false;
  bool accepted = true;
};
std::vector<Case> Cases() {
  std::vector<Case> result;
  for (int g : {8, 12, 13})
    for (int u : {8, 12, 13})
      for (int d : {7, 8})
        result.push_back({1, g, u, d});
  result.push_back({1, 10, 18, 7});
  result.push_back({17, 18, 10, 8});
  Case partial_block{1, 10, 18, 18};
  partial_block.accepted = false;
  result.push_back(partial_block);
  for (int c : {17, 512, 513, 2048}) {
    Case x;
    x.capacity = c;
    result.push_back(x);
  }
  for (int c : {0, 2049}) {
    Case x;
    x.capacity = c;
    x.accepted = false;
    result.push_back(x);
  }
  for (int role = 0; role < 3; ++role)
    for (int delta : {-1, 1}) {
      Case x;
      x.delta_role = role;
      x.delta_bytes = delta;
      x.accepted = false;
      result.push_back(x);
    }
  for (int role = 0; role < 3; ++role) {
    Case x;
    (role == 0 ? x.gate : role == 1 ? x.up : x.down) = role == 2 ? 12 : 9;
    x.accepted = false;
    result.push_back(x);
  }
  Case router;
  router.bad_router = true;
  router.accepted = false;
  result.push_back(router);
  Case input;
  input.bad_input = true;
  input.accepted = false;
  result.push_back(input);
  Case shared;
  shared.bad_shared = true;
  shared.accepted = false;
  result.push_back(shared);
  return result;
}
std::string Probe(const Case &c) {
  int64_t sizes[] = {Bytes(c.gate, 2560, 640), Bytes(c.up, 2560, 640),
                     Bytes(c.down, 640, 2560)};
  if (c.delta_role >= 0)
    sizes[c.delta_role] += c.delta_bytes;
  std::vector<std::string> names = {"count", "input", "router", "shared_gate",
                                    "gate",  "up",    "down",   "sg",
                                    "su",    "sd",    "output"};
  const auto capacity = std::to_string(c.capacity);
  std::vector<std::string> types = {
      "3xi32",
      capacity + "x2560x" + (c.bad_input ? "f32" : "bf16"),
      std::string(c.bad_router ? "511" : "512") + "x2560xf32",
      "2560xf32",
      "[%G]xi8",
      "[%U]xi8",
      "[%D]xi8",
      c.bad_shared ? "639x80x34xi8" : "",
      "",
      "",
      capacity + "x2560xbf16"};
  std::ostringstream s;
  s << "template.decl @llm.ffn.bf16_routed(%allow_grouped:i1,%C:index,%E:index,%F:index,%N:index,%EB:index,%FB:index,%GT:index,%UT:index,%DT:index,%G:index,%U:index,%D:index,%count:view<3xi32>,%input:view<[%C]x[%E]xbf16>,%router:view<[%N]x[%E]xf32>,%shared_gate:view<[%E]xf32>,%gate:view<[%G]xi8>,%up:view<[%U]xi8>,%down:view<[%D]xi8>,%sg:buffer,%su:buffer,%sd:buffer,%output:view<[%C]x[%E]xbf16>)\ncommand.def public @probe.root() launch(";
  for (size_t i = 0; i < names.size(); ++i)
    s << (i ? "," : "") << '%' << names[i] << ":buffer";
  s << ") {\n%C=index.constant " << c.capacity << ":index\n%GT=index.constant "
    << c.gate << ":index\n%UT=index.constant " << c.up
    << ":index\n%DT=index.constant " << c.down << ":index\n%G=index.constant "
    << sizes[0] << ":index\n%U=index.constant " << sizes[1]
    << ":index\n%D=index.constant " << sizes[2]
    << ":index\n%E=index.constant 2560:index\n%F=index.constant 640:index\n%N=index.constant 512:index\n%EB=index.constant 80:index\n%FB=index.constant 20:index\n%origin=index.constant 0:offset\n%grouped=scalar.constant true:i1\n";
  for (size_t i = 0; i < names.size(); ++i)
    if (!types[i].empty())
      s << "%v" << i << "=buffer.view %" << names[i]
        << "[%origin]:buffer -> view<" << types[i] << ">\n";
  s << "template.apply<@llm.ffn.bf16_routed>(%grouped,%C,%E,%F,%N,%EB,%FB,%GT,%UT,%DT,%G,%U,%D";
  for (size_t i = 0; i < names.size(); ++i)
    s << (types[i].empty() ? ",%" + names[i] : ",%v" + std::to_string(i));
  s << "):(i1,index,index,index,index,index,index,index,index,index,index,index,index";
  for (const auto &type : types)
    s << (type.empty() ? ",buffer" : ",view<" + type + ">");
  s << ")\ncommand.return\n}\n";
  return s.str();
}
class Bf16RoutedMaterialization : public ::testing::TestWithParam<bool> {};
TEST_P(Bf16RoutedMaterialization, FormatsExtentsAndTypedInterfaces) {
  loomc_target_environment_t *raw_environment = nullptr;
  auto status = loomc_target_environment_create_amdgpu(loomc_allocator_system(),
                                                       &raw_environment);
  ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
  Owner<loomc_target_environment_t, loomc_target_environment_release>
      environment(raw_environment, loomc_target_environment_release);
  loomc_context_target_options_t target{};
  target.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  target.target_environment = environment.get();
  loomc_context_options_t options{};
  options.next = &target;
  loomc_context_t *raw_context = nullptr;
  status =
      loomc_context_create(&options, loomc_allocator_system(), &raw_context);
  ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
  Owner<loomc_context_t, loomc_context_release> context(raw_context,
                                                        loomc_context_release);
  loomc_workspace_t *raw_workspace = nullptr;
  status =
      loomc_workspace_create(nullptr, loomc_allocator_system(), &raw_workspace);
  ASSERT_TRUE(loomc_status_is_ok(status)) << Message(status);
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      raw_workspace, loomc_workspace_release);
  const auto cases = Cases();
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    SCOPED_TRACE(GetParam());
    const auto &c = cases[i];
    loomc_module_t *raw_module = nullptr;
    std::string error;
    const auto provider =
        Runfile(std::string("lib/kernels/experts/testing/bf16_ffn_provider_") +
                (GetParam() ? "bc.loombc" : "text.loom"));
    const bool success = hrx::loom_port::LinkConfiguredProducts(
        context.get(), workspace.get(), Probe(c),
        {provider, Runfile("lib/platforms/amdgpu/gfx11/wmma_abi.loombc")},
        {"probe.root"}, true, &raw_module, &error);
    Owner<loomc_module_t, loomc_module_release> module(raw_module,
                                                       loomc_module_release);
    EXPECT_EQ(success, c.accepted) << error;
    if (!c.accepted) {
      EXPECT_EQ(raw_module, nullptr);
      EXPECT_FALSE(error.empty());
    }
  }
}
INSTANTIATE_TEST_SUITE_P(SourceAndBytecode, Bf16RoutedMaterialization,
                         ::testing::Bool());
} // namespace
