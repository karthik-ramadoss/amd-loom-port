// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/serving/testing/ordinary_prepare_harness.h"
#include "tools/model/testing/inkling2_fixture.h"
#include "gtest/gtest.h"

namespace hrx::loom_port::testing {
namespace {
const OrdinaryPreparationCase kCase{
    "inkling2_loop",
    +[]() {
      model::ModelDescriptor result;
      std::string error;
      EXPECT_TRUE(model::LoadModelDescriptor(model::testing::Inkling2Catalog(),
                                             &result, &error))
          << error;
      return result;
    },
    "lib/architectures/inkling2_loop/generated_prepare.loom",
    "lib/architectures/inkling2_loop/prepare_library.loombc",
    2304,
    48,
    1024,
    "generated.inkling2_loop_epoch",
    "<|content_model_end_sampling|>",
    3833856,
    "generated.inkling2_loop_decode_epoch"};

TEST(Inkling2PreparationTest, ActualRootsAndDeploymentStateRecords) {
  CheckPreparationRecords(kCase, {{1, 64},
                                  {17, 512},
                                  {128, 512},
                                  {512, 32768},
                                  {512, 40960},
                                  {512, 65536},
                                  {512, 262144}});
}
TEST(Inkling2PreparationTest, SingletonShapesKeepNativeStageOrdinals) {
  CheckReturnedCommandStages(kCase);
}
TEST(Inkling2PreparationTest, RejectedPreparationRequests) {
  CheckRejectedPreparationRequests(kCase);
}
TEST(Inkling2PreparationTest, RequiredConfigurationRemainsRequired) {
  CheckMissingPreparationConfig(kCase);
}
} // namespace
} // namespace hrx::loom_port::testing
