// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/gguf_model_builder_internal.h"
#include "lib/loom_port/dflash_attachment.h"
#include "lib/serving/library_resources.h"
#include "lib/loom_port/token_conventions.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/linking.h"
#include "tools/model/architectures/qwen4exp.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <utility>
namespace hrx::loom_port {
namespace {
bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
} // namespace
GgufModelBuilder::GgufModelBuilder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
GgufModelBuilder::~GgufModelBuilder() = default;
GgufConfiguration::GgufConfiguration(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
GgufConfiguration::~GgufConfiguration() = default;
GgufConfiguration::GgufConfiguration(GgufConfiguration &&) noexcept = default;
GgufConfiguration &
GgufConfiguration::operator=(GgufConfiguration &&) noexcept = default;
const std::string &GgufConfiguration::configuration_source() const {
  return impl_->numerical.source;
}
const std::string &GgufConfiguration::platform() const {
  return impl_->options.platform;
}
uint64_t GgufConfiguration::prefill_capacity() const {
  return impl_->options.prefill_capacity;
}
bool GgufConfiguration::has_package_configuration() const {
  return bool(impl_->package);
}
const char *GgufConfiguration::specialized_decode_root() const {
  return impl_->numerical.specialized_decode ? impl_->architecture->decode_root
                                             : nullptr;
}
BuiltGgufModule::BuiltGgufModule(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
BuiltGgufModule::~BuiltGgufModule() = default;
BuiltGgufModule::BuiltGgufModule(BuiltGgufModule &&) noexcept = default;
BuiltGgufModule &
BuiltGgufModule::operator=(BuiltGgufModule &&) noexcept = default;
const model::ModelDescriptor &GgufModelBuilder::descriptor() const {
  return *impl_->descriptor;
}
const model::TextMetadata &GgufModelBuilder::text_metadata() const {
  return impl_->text_metadata;
}
const std::optional<PublicationTokenFacts> &
GgufModelBuilder::publication_tokens() const {
  return impl_->publication_tokens;
}
const std::string &BuiltGgufModule::configuration_source() const {
  return impl_->configuration_source;
}
const std::string &BuiltGgufModule::platform() const { return impl_->platform; }
const loomc_module_t *BuiltGgufModule::module() const {
  return impl_->module.get();
}
bool GgufModelBuilder::Open(const std::string &path,
                            std::unique_ptr<GgufModelBuilder> *out,
                            std::string *error) {
  return OpenMembers({path}, out, error);
}
bool GgufModelBuilder::OpenSplit(const std::vector<std::string> &paths,
                                 std::unique_ptr<GgufModelBuilder> *out,
                                 std::string *error) {
  if (paths.size() < 2)
    return Fail(error, "OpenSplit requires the complete explicit member list");
  return OpenMembers(paths, out, error);
}
bool GgufModelBuilder::OpenMembers(const std::vector<std::string> &paths,
                                   std::unique_ptr<GgufModelBuilder> *out,
                                   std::string *error) {
  std::string ignored_error;
  if (!error)
    error = &ignored_error;
  if (!out || paths.empty() || paths.size() > 1024)
    return Fail(error, "GGUF input and builder output are required");
  std::vector<std::unique_ptr<FILE, decltype(&std::fclose)>> files;
  std::vector<FILE *> borrowed;
  std::vector<loom::FileSnapshot> before;
  auto impl = std::make_unique<Impl>();
  for (const auto &path : paths) {
    if (path.empty())
      return Fail(error, "GGUF member path must not be empty");
    std::error_code ec;
    GgufSourceMember member;
    member.canonical = std::filesystem::canonical(path, ec).string();
    if (ec)
      return Fail(error, "cannot resolve GGUF input: " + ec.message());
    member.alias = std::filesystem::absolute(path, ec).string();
    if (ec)
      return Fail(error, "cannot resolve GGUF input path: " + ec.message());
    if (paths.size() > 1 &&
        std::filesystem::path(member.alias).extension() != ".gguf")
      return Fail(error,
                  "split member aliases must retain the .gguf format suffix");
    files.emplace_back(std::fopen(member.alias.c_str(), "rb"), &std::fclose);
    if (!files.back())
      return Fail(error, "cannot open GGUF input: " +
                             std::string(std::strerror(errno)));
    if (std::setvbuf(files.back().get(), nullptr, _IONBF, 0))
      return Fail(error, "cannot disable GGUF input buffering");
    loom::FileSnapshot snapshot;
    if (!loom::ReadFileSnapshot(files.back().get(), &snapshot))
      return Fail(error, "GGUF input must be a regular file");
    before.push_back(snapshot);
    borrowed.push_back(files.back().get());
    impl->members.push_back(std::move(member));
  }
  model::GgufCatalogSet set;
  model::GgufCatalog catalog;
  if (paths.size() > 1) {
    if (!model::ReadGgufCatalogSet(borrowed, &set, error))
      return false;
    catalog = std::move(set.merged);
    for (size_t i = 0; i < paths.size(); ++i)
      if (!SnapshotGgufMember(files[i].get(), set.members[i].header_end,
                              before[i], &impl->members[i], error))
        return false;
    for (auto &tensor : catalog.tensors) {
      const auto &member = impl->members[tensor.source_member];
      tensor.source_asset = member.canonical;
      tensor.source_header_sha256 = member.header_sha256;
    }
    if (!ValidateGgufMembers(impl->members, error))
      return false;
  } else {
    if (!model::ReadGgufCatalog(files[0].get(), &catalog, error))
      return false;
    const auto *count = model::FindMetadata(catalog, "split.count");
    if (count && ((std::get_if<uint64_t>(&count->scalar) &&
                   std::get<uint64_t>(count->scalar) > 1) ||
                  (std::get_if<int64_t>(&count->scalar) &&
                   std::get<int64_t>(count->scalar) > 1)))
      return Fail(error, "split GGUF requires OpenSplit with all members");
  }
  model::ModelDescriptor descriptor;
  if (!model::LoadModelDescriptor(catalog, &descriptor, error) ||
      !model::ReadTextMetadata(files[0].get(), catalog, &impl->text_metadata,
                               error))
    return false;
  if (descriptor.qwen4exp && !model::ResolveQwen4ExpVocabulary(
                                 files[0].get(), catalog, &descriptor, error))
    return false;
  const auto *architecture = SelectArchitecture(descriptor.family);
  impl->has_resolved_bindings =
      !architecture || !architecture->source_facts_reader;
  if (architecture && architecture->source_facts_reader) {
    if (files.size() != 1)
      return Fail(error, "source factor facts require a single-member GGUF");
    if (!architecture->source_facts_reader(files[0].get(), catalog.file_size,
                                           &descriptor, error))
      return false;
  }
  DerivePublicationTokenFacts(files[0].get(), descriptor.family,
                              impl->text_metadata, &impl->publication_tokens,
                              &impl->publication_token_error);
  if (paths.size() > 1 && !ValidateGgufMembers(impl->members, error))
    return false;
  impl->source_asset = impl->members[0].canonical;
  impl->source_alias = impl->members[0].alias;
  if (paths.size() == 1)
    impl->members.clear();
  impl->descriptor =
      std::make_unique<const model::ModelDescriptor>(std::move(descriptor));
  auto built =
      std::unique_ptr<GgufModelBuilder>(new GgufModelBuilder(std::move(impl)));
  *out = std::move(built);
  error->clear();
  return true;
}
bool GgufModelBuilder::ConfigureNumerical(
    const GgufBuildOptions &options, std::unique_ptr<GgufConfiguration> *out,
    std::string *error) const {
  return ConfigureNumericalImpl(options, false, out, error);
}
bool GgufModelBuilder::ConfigureNumericalImpl(
    const GgufBuildOptions &options, bool serving,
    std::unique_ptr<GgufConfiguration> *out, std::string *error) const {
  std::string ignored_error;
  if (!error)
    error = &ignored_error;
  if (!out)
    return Fail(error, "configuration output is required");
  const auto *platform = SelectPlatform(options.platform);
  if (!platform)
    return Fail(error, "unsupported generation platform: " + options.platform +
                           "; maintained platforms: " + MaintainedPlatforms());
  const auto &m = descriptor();
  const auto *architecture = SelectArchitecture(m.family);
  if (!architecture)
    return Fail(error, "unsupported numerical architecture");
  if (!impl_->publication_token_error.empty())
    return Fail(error, impl_->publication_token_error);
  auto prepared = std::make_unique<GgufConfiguration::Impl>();
  const auto prefill = serving
                           ? ServingPrefillCapacity(*platform, m.family,
                                                    options.prefill_capacity,
                                                    options.context_capacity)
                           : options.prefill_capacity;
  ConfigurationSettings settings{prefill, options.context_capacity};
  if (options.prepare_q8_panel16) {
    if (!serving || m.family != "qwen4exp" ||
        options.platform != "amdgpu:gfx1151" || !options.dflash_sidecar.empty())
      return Fail(
          error,
          "Q8_0 panel preparation requires a gfx1151 Qwen4Exp package without a draft");
    settings.prepare_q8_panel16 = true;
  }
  if (impl_->has_resolved_bindings)
    settings.resolved_model_ = &m;
  if (serving)
    for (const auto *key : architecture->runtime_pool_keys)
      settings.runtime_pool_keys.emplace_back(key);
  for (const auto &member : impl_->members)
    settings.weight_members.push_back(member.alias);
  DFlashAttachment attachment;
  const bool has_dflash = !options.dflash_sidecar.empty();
  const bool qwen4_dflash = has_dflash && bool(m.qwen4exp);
  const bool muse_dflash = has_dflash && m.family == "muse-glimmer";
  if (has_dflash) {
    if (!ReadDFlashAttachment(options.dflash_sidecar, impl_->source_alias, m,
                              &attachment, error))
      return false;
    const auto &draft = attachment.descriptor;
    const bool qwen35_family = m.family == "qwen35" || m.family == "qwen35moe";
    const bool supported_value_heads =
        m.ssm && (m.ssm->value_heads == 32 || m.ssm->value_heads == 48);
    const bool qwen35_profile =
        qwen35_family && m.ssm && m.ssm->state_width == 128 &&
        m.ssm->key_heads == 16 && supported_value_heads &&
        m.ssm->convolution_kernel == 4;
    if ((!qwen35_profile && !qwen4_dflash && !muse_dflash) ||
        draft.proposal_rows > 16 || draft.head_width != 128 ||
        draft.embedding_width % 512 ||
        options.prefill_capacity < draft.proposal_rows ||
        options.prefill_capacity > (qwen4_dflash ? 128 : 256) ||
        options.context_capacity > 8192 ||
        options.context_capacity > draft.context_capacity)
      return Fail(
          error,
          "DFlash sidecar is outside the maintained verification "
          "profile: target=" +
              m.family + " target_state=" +
              std::to_string(m.ssm ? m.ssm->state_width : 0) +
              " target_kv_heads=" +
              std::to_string(m.ssm ? m.ssm->key_heads : 0) + "/" +
              std::to_string(m.ssm ? m.ssm->value_heads : 0) +
              " draft_rows=" + std::to_string(draft.proposal_rows) +
              " draft_head_width=" + std::to_string(draft.head_width) +
              " draft_context=" + std::to_string(draft.context_capacity));
    if (draft.selector_rank) {
      const auto codec = qwen4_dflash ? 8u : 12u;
      if (draft.selector_rank != 256 || draft.selector_top_k != 16 ||
          draft.convolution_group % 4 ||
          draft.globals[4].tensor.storage_type != codec ||
          draft.globals[5].tensor.storage_type != codec)
        return Fail(error,
                    "unsupported DFlash2 rank-256/top-16 selector codec");
    }
    settings.dflash = &draft;
  }
  const auto &configuration_asset = m.qwen4exp && !impl_->members.empty()
                                        ? impl_->source_alias
                                        : impl_->source_asset;
  if (!DeriveConfiguration(m, configuration_asset, settings,
                           &prepared->numerical, error))
    return false;
  if (has_dflash) {
    const auto &draft = attachment.descriptor;
    prepared->dflash_architecture = *architecture;
    auto &variant = *prepared->dflash_architecture;
    if (qwen4_dflash) {
      variant.implementation = resources::kQwen4ExpDFlash;
      variant.roots.push_back("loom_port.dflash.propose");
      variant.roots.push_back("loom_port.dflash.warm");
    } else {
      variant.implementation = muse_dflash ? resources::kMuseGlimmerDFlash
                               : m.family == "qwen35moe"
                                   ? resources::kQwen35MoeDFlash
                                   : resources::kQwen35DFlash;
      variant.preparation = resources::kQwen35DFlashPreparation;
      variant.execution = resources::kQwen35DFlashExecution;
      variant.roots = {"loom_port.dflash.target", "loom_port.dflash.propose",
                       "loom_port.dflash.warm", "loom_port.dflash.verify",
                       "loom_port.dflash.continue"};
    }
    variant.clamped_prefill_buckets.clear();
    variant.decode_root = nullptr;
    architecture = &variant;
    prepared->numerical.specialized_decode = false;
    const auto verification_rows =
        internal::DFlashVerificationRows(draft.proposal_rows);
    prepared->draft_depth = verification_rows - 1;
    prepared->numerical.source += DFlashConfigurationSource(draft);
    prepared->numerical.source +=
        "config.def @loom_port.dflash.verification_rows = " +
        std::to_string(verification_rows) + " : index\n";
    prepared->numerical.source +=
        "config.def @loom_port.dflash.span_capacity = 1 : index\n"
        "config.def @loom_port.dflash.mixed_inputs = 0 : index\n"
        "config.def @loom_port.dflash.packet_capacity = 256 : index\n"
        "config.def @qwen38.packet_capacity = 256 : index\n";
    prepared->numerical.source +=
        DFlashParameterSource(attachment.source.alias);
    if (qwen4_dflash) {
      // The draft owns a contiguous private context, distinct from QSA's
      // target cache and its whole-context pages.
      prepared->numerical.source +=
          R"(config.def @loom_port.attention.pool_capacity = 0 : index
template.decl @qwen4exp.dflash_weight_source() -> (i32)
template.def<@qwen4exp.dflash_weight_source> priority(10) @qwen4exp_attached_dflash_weight_source() -> (i32) {
  %source = func.call @loom_port.dflash.weight_source() : () -> (i32)
  template.return %source : i32
}
)";
    }
    prepared->members = impl_->members;
    if (prepared->members.empty())
      prepared->members.push_back(std::move(attachment.target));
    auto target_identity = GgufSourceIdentity(prepared->members, m);
    target_identity.pop_back();
    prepared->source_identity =
        target_identity + ",\"draft\":" + attachment.identity + "}";
    prepared->draft_members.push_back(std::move(attachment.source));
  }
  if (!impl_->members.empty() && prepared->source_identity.empty()) {
    prepared->members = impl_->members;
    prepared->source_identity = GgufSourceIdentity(impl_->members, m);
  }
  if (!prepared->source_identity.empty())
    prepared->numerical.source += GgufIdentitySource(prepared->source_identity);
  if (impl_->publication_tokens)
    prepared->numerical.source +=
        impl_->publication_tokens->configuration_source +
        impl_->publication_tokens->effective_source;
  else
    prepared->numerical.source += EmitTokenConventionSource({});
  prepared->numerical.source.insert(
      0, "// loom-port platform: " + options.platform + "\n");
  prepared->source_asset = impl_->source_asset;
  prepared->source_alias = impl_->source_alias;
  prepared->options = options;
  prepared->options.prefill_capacity = prefill;
  prepared->architecture = architecture;
  prepared->platform = platform;
  prepared->schedule = PlanSchedules(
      m, {*platform, prefill}, options.context_capacity,
      options.selective_platform_products && !prepared->draft_depth);
  auto configured = std::unique_ptr<GgufConfiguration>(
      new GgufConfiguration(std::move(prepared)));
  *out = std::move(configured);
  error->clear();
  return true;
}
bool GgufConfiguration::BuildModule(loomc_context_t *context,
                                    loomc_workspace_t *workspace,
                                    std::unique_ptr<BuiltGgufModule> *out,
                                    std::string *error,
                                    bool *resources_unavailable,
                                    bool *internal_error) const {
  std::string ignored_error;
  if (!error)
    error = &ignored_error;
  if (!impl_ || !context || !workspace || !out ||
      (!impl_->options.assets && impl_->options.library_root.empty()))
    return Fail(
        error,
        "module build requires context, workspace, library root and output");
  if (!ValidateGgufMembers(impl_->draft_members, error) ||
      (impl_->draft_depth && !ValidateGgufMembers(impl_->members, error)))
    return false;
  const auto &architecture = *impl_->architecture;
  loomc_module_t *module = nullptr;
  if (!LinkNumericalProducts(
          context, workspace, impl_->options.library_root,
          impl_->numerical.source, architecture, *impl_->platform, &module,
          error, !impl_->members.empty(), resources_unavailable, internal_error,
          impl_->numerical.runtime_pool_defaults,
          impl_->options.prefill_capacity, &impl_->schedule,
          impl_->options.assets.get()))
    return false;
  auto built_impl = std::make_unique<BuiltGgufModule::Impl>();
  built_impl->module.reset(module);
  built_impl->configuration_source = impl_->numerical.source;
  built_impl->platform = impl_->options.platform;
  built_impl->members = impl_->members;
  built_impl->members.insert(built_impl->members.end(),
                             impl_->draft_members.begin(),
                             impl_->draft_members.end());
  auto built = std::unique_ptr<BuiltGgufModule>(
      new BuiltGgufModule(std::move(built_impl)));
  *out = std::move(built);
  error->clear();
  return true;
}
bool BuiltGgufModule::WriteModule(const std::string &path,
                                  loomc_source_format_t format,
                                  std::string *error) const {
  if (!impl_ || !impl_->module || path.empty() ||
      (format != LOOMC_SOURCE_FORMAT_TEXT &&
       format != LOOMC_SOURCE_FORMAT_BYTECODE))
    return Fail(
        error, "module output requires a new path and text or bytecode format");
  if (!ValidateGgufMembers(impl_->members, error))
    return false;
  std::error_code ec;
  const auto existing = std::filesystem::symlink_status(path, ec);
  if (existing.type() != std::filesystem::file_type::not_found && !ec)
    return Fail(error,
                "module output must not already exist or alias an input asset");
  if (ec && ec != std::errc::no_such_file_or_directory)
    return Fail(error, "cannot inspect module output: " + ec.message());
  // Serialize before acquiring the new output path; native failure publishes
  // nothing.
  loomc_module_serialize_options_t options{};
  options.format = format;
  loomc_source_t *raw = nullptr;
  auto status = loomc_module_serialize_to_source(
      impl_->module.get(), &options, loomc_allocator_system(), &raw);
  std::unique_ptr<loomc_source_t, decltype(&loomc_source_release)> source(
      raw, loomc_source_release);
  const bool serialized = loomc_status_is_ok(status);
  if (!serialized) {
    auto message = loomc_status_message(status);
    if (error)
      error->assign(message.data, message.size);
  }
  loomc_status_free(status);
  if (!serialized)
    return false;
  if (!source)
    return Fail(error, "native serializer returned no source");
  FILE *file = std::fopen(path.c_str(), "wbx");
  if (!file)
    return Fail(error, "cannot create new module output: " +
                           std::string(std::strerror(errno)));
  const auto bytes = loomc_source_contents(source.get());
  bool written =
      std::fwrite(bytes.data, 1, bytes.data_length, file) == bytes.data_length;
  if (std::fclose(file) != 0)
    written = false;
  if (!written) {
    ec.clear();
    const bool removed = std::filesystem::remove(path, ec);
    std::string message = "cannot write or close module output";
    if (!removed || ec)
      message += "; cannot remove owned partial output: " + ec.message();
    return Fail(error, message);
  }
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loom_port
