// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/testing/alternating_qwen_fixture.h"
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  hrx::model::ModelDescriptor descriptor;
  hrx::loom_port::ConfigurationFacts facts;
  std::string error;
  if (!hrx::loom_port::testing::LoadAlternatingQwenFixture(&descriptor, nullptr,
                                                           &error) ||
      !hrx::loom_port::DeriveConfiguration(descriptor, "independent.gguf",
                                           {3, 128}, &facts, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  std::ofstream output(argv[1], std::ios::binary);
  output << facts.source;
  return output ? 0 : 1;
}
