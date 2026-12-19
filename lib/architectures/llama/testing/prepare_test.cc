// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/serving/testing/ordinary_prepare_harness.h"
#include "lib/loom_port/testing/configuration_fixture.h"
#include "gtest/gtest.h"

namespace hrx::loom_port::testing {
namespace {
const OrdinaryPreparationCase kCase{
    "llama",
    +[]() { return LlamaModelFacts(); },
    "lib/architectures/llama/generated_prepare.loom",
    "lib/architectures/llama/prepare_library.loombc",
    3072,
    28,
    1024,
    "generated.llama_epoch",
    "<|eot_id|>",
    0,
    "generated.llama_decode_epoch"};

TEST(LlamaPreparationTest, CompleteRecordsRegistrationsAndNativeImports) {
  CheckPreparationRecords(kCase, {{1, 64},
                                  {128, 128},
                                  {128, 192},
                                  {129, 192},
                                  {128, 4096},
                                  {512, 512},
                                  {512, 576},
                                  {512, 131072}});
}

TEST(LlamaPreparationTest, EffectivePrefillUsesRequestedShapes) {
  CheckDeclaredPrefill(kCase);
}

TEST(LlamaPreparationTest,
     NativeSingleRowShapeInventoryPreservesStageOrdinals) {
  CheckReturnedCommandStages(kCase);
}

TEST(LlamaPreparationTest, UnsupportedRequestsReachRealRequireImport) {
  CheckRejectedPreparationRequests(kCase);
}

TEST(LlamaPreparationTest, MissingLiveConfigCannotLink) {
  CheckMissingPreparationConfig(kCase);
}
} // namespace
} // namespace hrx::loom_port::testing
