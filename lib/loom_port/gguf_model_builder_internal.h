// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_GGUF_MODEL_BUILDER_INTERNAL_H_
#define LOOM_PORT_LIB_LOOM_PORT_GGUF_MODEL_BUILDER_INTERNAL_H_
#include "lib/loom_port/gguf_model_builder.h"
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/platforms.h"
#include "lib/loom_port/schedule_router.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/publication.h"
#include "lib/loom/file_snapshot.h"
namespace hrx::loom_port {
// Package implementation owns the complete text state; numerical callers only
// retain its lifetime without a text compiler or tokenizer dependency.
struct PackageConfiguration;
struct GgufSourceMember {
  std::string alias, canonical, header_sha256;
  uint64_t header_end = 0;
  loom::FileSnapshot snapshot;
};
bool ValidateGgufMembers(const std::vector<GgufSourceMember> &, std::string *);
std::string GgufSourceIdentity(const std::vector<GgufSourceMember> &,
                               const model::ModelDescriptor &);
bool SnapshotGgufMember(FILE *, uint64_t, const loom::FileSnapshot &,
                        GgufSourceMember *, std::string *);
std::string GgufIdentitySource(const std::string &);

struct GgufModelBuilder::Impl {
  std::unique_ptr<const model::ModelDescriptor> descriptor;
  bool has_resolved_bindings = false;
  std::vector<GgufSourceMember> members;
  model::TextMetadata text_metadata;
  std::optional<PublicationTokenFacts> publication_tokens;
  std::string publication_token_error;
  std::string source_asset;
  std::string source_alias;
};
struct BuiltGgufModule::Impl {
  std::unique_ptr<loomc_module_t, decltype(&loomc_module_release)> module{
      nullptr, loomc_module_release};
  std::string configuration_source;
  std::string platform;
  std::vector<GgufSourceMember> members;
};
struct GgufConfiguration::Impl {
  ConfigurationFacts numerical;
  std::vector<GgufSourceMember> members;
  std::string source_identity;
  std::string source_asset;
  std::string source_alias;
  GgufBuildOptions options;
  const ArchitectureFiles *architecture = nullptr;
  std::optional<ArchitectureFiles> dflash_architecture;
  std::vector<GgufSourceMember> draft_members;
  uint64_t draft_depth = 0;
  const PlatformProfile *platform = nullptr;
  SchedulePlan schedule;
  std::shared_ptr<PackageConfiguration> package;
};
} // namespace hrx::loom_port
#endif
