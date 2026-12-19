// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_H_
#define LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_H_
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/publication.h"
#include <optional>
#include <string_view>
#include <cstdio>
#include <vector>
namespace hrx::loom_port {
// Borrowed source FILE for the finite profiles that require payload facts.
// Descriptor-only readers leave it untouched. Commit derived facts only after
// complete validation. The builder owns and closes the file in every outcome.
using SourceFactsReader = bool (*)(FILE *, uint64_t, model::ModelDescriptor *,
                                   std::string *);
struct ShapeBucket {
  uint64_t rows;
  const char *root;
};
// Private, finite BUILD-owned products and data-only architecture policy.
struct ArchitectureFiles {
  const char *family;
  const char *implementation;
  const char *preparation;
  const char *execution;
  const char *weights;
  const char *package_name;
  std::vector<const char *> roots;
  PublicationLayout publication_layout = PublicationLayout::kUnspecified;
  std::optional<uint64_t> context_capacity_limit = std::nullopt;
  // Optional numerical implementation; configuration decides whether it is
  // active.
  const char *decode_root = nullptr;
  SourceFactsReader source_facts_reader = nullptr;
  std::vector<const char *> runtime_pool_keys;
  const char *execution_backbone = nullptr;
  // These generated roots use min(bucket rows, configured prefill capacity).
  std::vector<ShapeBucket> clamped_prefill_buckets;
};
const ArchitectureFiles *SelectArchitecture(std::string_view family);
} // namespace hrx::loom_port
#endif
