// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/serving/testing/ordinary_prepare_harness.h"
#include "lib/loom_port/testing/gemma4_fixture.h"
#include "gtest/gtest.h"
namespace hrx::loom_port::testing {
namespace {
model::ModelDescriptor Dense(bool large) {
  model::ModelDescriptor m;
  std::string error;
  EXPECT_TRUE(model::LoadModelDescriptor(Gemma4DenseCatalog(large), &m, &error))
      << error;
  m.rope.proportional_pairs = 64;
  return m;
}
const OrdinaryPreparationCase kCase{
    "gemma4",
    +[]() { return Dense(false); },
    "lib/architectures/gemma4/generated_prepare.loom",
    "lib/architectures/gemma4/prepare_library.loombc",
    3840,
    48,
    2048,
    "generated.gemma4_epoch",
    "<turn|>",
    0,
    "generated.gemma4_decode_epoch"};
TEST(Gemma4Preparation, SingletonStagesSelectOneRowExecution) {
  CheckReturnedCommandStages(kCase);
}

TEST(Gemma4Preparation, DenseGeometriesAndPooledKVPlanes) {
  CheckPreparationRecords(kCase, {{1, 64}, {17, 512}, {512, 1152}});
  auto large = kCase;
  large.model = +[]() { return Dense(true); };
  large.hidden = 5376;
  large.layers = 60;
  large.kv = 4096;
  CheckPreparationRecords(large, {{1, 64}, {17, 512}, {512, 1152}});
}
TEST(Gemma4Preparation, UnsupportedRequestsAndMissingConfiguration) {
  CheckRejectedPreparationRequests(kCase);
  CheckMissingPreparationConfig(kCase);
}
} // namespace
} // namespace hrx::loom_port::testing
