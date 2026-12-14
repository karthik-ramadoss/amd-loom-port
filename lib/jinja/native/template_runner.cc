// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/native/template_runner.h"

#include "lib/jinja/native/helper_library.h"
#include "lib/loom/native_linking.h"
#include "lib/loom/asset_bundle.h"
#include "lib/loom/file_snapshot.h"
#include "iree/vm/buffer.h"
#include "iree/vm/bytecode/module.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/json.h"
#include "loom/runtime/program/program.h"
#include "loomc/compile.h"
#include "loomc/emit.h"
#include "loomc/pass.h"
#include "loomc/target/vm.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace hrx::jinja {
namespace {
iree_string_view_t View(std::string_view value) {
  return iree_make_string_view(value.data(), value.size());
}

bool Fail(std::string message, std::string *error) {
  if (error)
    *error = std::move(message);
  return false;
}

bool RuntimeOk(iree_status_t status, std::string *error) {
  if (iree_status_is_ok(status))
    return true;
  char text[4096] = {};
  iree_host_size_t size = 0;
  iree_status_format(status, sizeof(text), text, &size);
  iree_status_ignore(status);
  return Fail(std::string(text, std::min<size_t>(size, sizeof(text) - 1)),
              error);
}

bool CompilerOk(loomc_status_t status, std::string *error) {
  if (loomc_status_is_ok(status)) {
    loomc_status_free(status);
    return true;
  }
  const auto message = loomc_status_message(status);
  const std::string copy(message.data, message.size);
  loomc_status_free(status);
  return Fail(copy, error);
}

namespace fs = std::filesystem;

struct HelperFile {
  std::string path;
  std::string_view bundled_digest;
  loom::FileSnapshot snapshot;
  std::shared_ptr<const hrx::loom::AssetBundle> assets;

  bool operator==(const HelperFile &other) const {
    return assets == other.assets && path == other.path &&
           bundled_digest == other.bundled_digest && snapshot == other.snapshot;
  }
};

bool ResolveHelpers(const GeneratedTemplate &generated, const std::string &root,
                    const std::shared_ptr<const hrx::loom::AssetBundle> &assets,
                    std::vector<HelperFile> *out, std::string *error,
                    bool *resources_unavailable) {
  std::error_code ec;
  const auto absolute_root = assets ? fs::path() : fs::canonical(root, ec);
  if (!assets && (root.empty() || ec || !fs::is_directory(absolute_root, ec))) {
    if (resources_unavailable)
      *resources_unavailable = true;
    return Fail("template helper root must be an existing directory", error);
  }
  for (const auto &helper : generated.helper_requirements) {
    const fs::path relative(helper);
    if (relative.empty() || relative.is_absolute() || relative.has_root_path())
      return Fail("invalid template helper resource: " + helper, error);
    for (const auto &part : relative)
      if (part.empty() || part == "." || part == "..")
        return Fail("invalid template helper resource: " + helper, error);
    if (assets) {
      if (!assets->Contains(helper)) {
        if (resources_unavailable)
          *resources_unavailable = true;
        return Fail("missing bundled template helper: " + helper, error);
      }
      out->push_back(
          {helper, internal::BundledHelperDigest(helper), {}, assets});
      continue;
    }
    // BUILD-owned resources can be runfile symlinks. Resolve their identities
    // before caching, so a different cwd or symlink target cannot reuse them.
    const auto path = absolute_root / relative;
    const auto canonical = fs::canonical(path, ec);
    if (ec || !fs::is_regular_file(canonical, ec)) {
      if (resources_unavailable)
        *resources_unavailable = true;
      return Fail("missing template helper resource: " + path.string(), error);
    }
    // Keep checking read access and identity even when the helper is cached.
    std::unique_ptr<FILE, decltype(&std::fclose)> file(
#ifdef _WIN32
        _wfopen(canonical.c_str(), L"rb"), std::fclose);
#else
        std::fopen(canonical.c_str(), "rb"), std::fclose);
#endif
    loom::FileSnapshot snapshot;
    if (!file || !loom::ReadFileSnapshot(file.get(), &snapshot)) {
      if (resources_unavailable)
        *resources_unavailable = true;
      return Fail("cannot read selected Loom resource: " + path.string(),
                  error);
    }
    out->push_back({canonical.string(),
                    internal::BundledHelperDigest(relative.string()),
                    snapshot,
                    {}});
  }
  return true;
}

template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;

using Module = Owner<loomc_module_t, loomc_module_release>;
using Result = Owner<loomc_result_t, loomc_result_release>;
using VmModule = Owner<iree_vm_module_t, iree_vm_module_release>;

bool CompilerResult(loomc_status_t status, const Result &result,
                    std::string *error, bool *internal_error) {
  const bool ok = CompilerOk(status, error);
  if (ok && loomc_result_succeeded(result.get()))
    return true;
  const auto count = loomc_result_diagnostic_count(result.get());
  if (internal_error)
    *internal_error = !count;
  if (error) {
    if (ok)
      *error = "native Loom operation failed";
    for (size_t i = 0; i < count; ++i) {
      const auto *diagnostic = loomc_result_diagnostic_at(result.get(), i);
      error->append("\n").append(diagnostic->message.data,
                                 diagnostic->message.size);
    }
  }
  return false;
}

bool CreateVmModule(const loomc_byte_sequence_t *bytes,
                    iree_vm_environment_t *environment, iree_string_view_t name,
                    iree_vm_module_t **out, std::string *error) {
  // iree_allocator_system malloc provides the VM's required 8-byte alignment.
  const auto allocator = iree_allocator_system();
  const auto size = loomc_byte_sequence_length(bytes);
  void *image = nullptr;
  if (!RuntimeOk(iree_allocator_malloc(allocator, size, &image), error))
    return false;
  auto *cursor = static_cast<uint8_t *>(image);
  if (!CompilerOk(loomc_byte_sequence_enumerate(
                      bytes, {[](void *user, loomc_byte_span_t chunk) {
                                auto &destination =
                                    *static_cast<uint8_t **>(user);
                                std::memcpy(destination, chunk.data,
                                            chunk.data_length);
                                destination += chunk.data_length;
                                return loomc_ok_status();
                              },
                              &cursor}),
                  error)) {
    iree_allocator_free(allocator, image);
    return false;
  }
  if (RuntimeOk(iree_vm_bytecode_module_create_trusted(
                    environment, name,
                    {iree_make_const_byte_span(image, size), allocator},
                    allocator, out),
                error))
    return true;
  iree_allocator_free(allocator, image);
  return false;
}

struct NativeHelperLibrary {
  Owner<iree_vm_environment_t, iree_vm_environment_free> environment{
      nullptr, iree_vm_environment_free};
  VmModule module{nullptr, iree_vm_module_release};
  std::vector<Module> forwarders;
  std::vector<std::string> names;
  std::vector<loomc_link_module_provider_t> providers;
  Owner<loomc_link_index_t, loomc_link_index_release> index{
      nullptr, loomc_link_index_release};
};

struct HelperSet {
  std::vector<HelperFile> files;
  std::vector<Module> modules;
  std::vector<loomc_link_module_provider_t> providers;
  Owner<loomc_link_index_t, loomc_link_index_release> index{
      nullptr, loomc_link_index_release};
  std::vector<std::string> forwarded_sources;
  std::set<std::string> symbols;
  std::vector<std::string> exports;
  mutable std::atomic<bool> prepared_directly{false};
  mutable std::mutex library_mutex;
  mutable std::shared_ptr<const NativeHelperLibrary> library;
};

bool ParseHelper(loomc_context_t *context, loomc_workspace_t *workspace,
                 std::string_view text, const std::string &path, Module *out,
                 std::string *error, bool *internal_error) {
  loomc_source_options_t options{};
  options.format = LOOMC_SOURCE_FORMAT_TEXT;
  options.identifier = loomc_make_cstring_view(path.c_str());
  options.contents = loomc_make_byte_span(text.data(), text.size());
  options.storage = LOOMC_SOURCE_STORAGE_COPY;
  loomc_source_t *raw_source = nullptr;
  if (!CompilerOk(
          loomc_source_create(&options, loomc_allocator_system(), &raw_source),
          error)) {
    if (internal_error)
      *internal_error = true;
    return false;
  }
  Owner<loomc_source_t, loomc_source_release> source(raw_source,
                                                     loomc_source_release);
  loomc_module_t *raw_module = nullptr;
  loomc_result_t *raw_result = nullptr;
  const auto status = loomc_module_deserialize_from_source(
      context, workspace, source.get(), nullptr, loomc_allocator_system(),
      &raw_module, &raw_result);
  out->reset(raw_module);
  Result result(raw_result, loomc_result_release);
  return CompilerResult(status, result, error, internal_error);
}

bool CreateWorkspace(loomc_workspace_t **out, std::string *error,
                     bool *internal_error) {
  if (CompilerOk(loomc_workspace_create(nullptr, loomc_allocator_system(), out),
                 error))
    return true;
  if (internal_error)
    *internal_error = true;
  return false;
}

// Only immutable compiler infrastructure and bounded helper snapshots persist
// across calls. Generated modules and their workspace are invocation-owned.
class TemplateCompiler {
public:
  bool GetHelpers(std::vector<HelperFile> files, bool library_helpers,
                  std::shared_ptr<const HelperSet> *out, std::string *error,
                  bool *resources_unavailable, bool *internal_error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!linker_ && !Initialize(error)) {
      if (internal_error)
        *internal_error = true;
      return false;
    }
    auto entry =
        std::find_if(cache_.begin(), cache_.end(), [&](const auto &candidate) {
          return candidate->files == files;
        });
    if (entry == cache_.end()) {
      auto loaded = std::make_shared<HelperSet>();
      loaded->files = std::move(files);
      if (!Load(loaded.get(), error, resources_unavailable, internal_error))
        return false;
      cache_.push_front(std::move(loaded));
      constexpr size_t kMaxHelperSets = 16;
      if (cache_.size() > kMaxHelperSets)
        cache_.pop_back();
    } else {
      cache_.splice(cache_.begin(), cache_, entry);
    }
    auto &found = cache_.front();
    if (library_helpers && !found->index && !found->providers.empty()) {
      loomc_link_index_t *index = nullptr;
      if (!hrx::loom::IndexLinkProducts(context_.get(), found->providers,
                                        &index, error, internal_error))
        return false;
      found->index.reset(index);
    }
    *out = found;
    return true;
  }

  loomc_context_t *context() const { return context_.get(); }
  loomc_linker_t *linker() const { return linker_.get(); }

  std::vector<loomc_target_specialization_t>
  Specialize(const std::vector<const char *> &roots) const {
    std::vector<loomc_target_specialization_t> specializations;
    specializations.reserve(roots.size());
    for (const auto *root : roots)
      specializations.push_back(
          {loomc_make_cstring_view(root), profile_.get()});
    return specializations;
  }

  bool GetLibrary(const HelperSet &helpers, const GeneratedTemplate &generated,
                  const std::vector<std::string> &roots,
                  std::shared_ptr<const NativeHelperLibrary> *out,
                  bool *record_first_use, std::string *error,
                  bool *internal_error) const {
    if (helpers.exports.empty() ||
        !internal::CanUseHelperLibrary(generated, roots, helpers.symbols))
      return true;
    // A one-off preparation does not pay for all of the helper exports.
    // A succeeding direct preparation makes this snapshot eligible on reuse.
    if (!helpers.prepared_directly.load(std::memory_order_relaxed)) {
      *record_first_use = true;
      return true;
    }
    std::lock_guard<std::mutex> lock(helpers.library_mutex);
    if (!helpers.library) {
      auto library = std::make_shared<NativeHelperLibrary>();
      std::string diagnostic;
      if (!BuildLibrary(helpers, library.get(), &diagnostic)) {
        if (internal_error)
          *internal_error = true;
        return Fail("cannot build bundled Jinja runtime: " + diagnostic, error);
      }
      helpers.library = std::move(library);
    }
    *out = helpers.library;
    return true;
  }

  bool CompileVm(loomc_workspace_t *workspace, loomc_module_t *module,
                 const loomc_target_specialization_options_t &targets,
                 iree_vm_environment_t *environment, iree_string_view_t name,
                 iree_vm_module_t **out, std::string *error,
                 bool *internal_error) const {
    loomc_compile_options_t options{};
    options.next = &targets;
    options.config_flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_result_t *raw_result = nullptr;
    auto status = loomc_compile_module(compiler_.get(), workspace,
                                       pipeline_.get(), module, &options,
                                       loomc_allocator_system(), &raw_result);
    Result result(raw_result, loomc_result_release);
    if (!CompilerResult(status, result, error, internal_error))
      return false;
    loomc_emit_options_t emit{};
    emit.artifact_format = loomc_make_cstring_view(LOOMC_ARTIFACT_FORMAT_VM);
    emit.artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_PRIMARY;
    raw_result = nullptr;
    status = loomc_emit_module(target_.get(), workspace, module, &emit,
                               loomc_allocator_system(), &raw_result);
    result.reset(raw_result);
    if (!CompilerResult(status, result, error, internal_error))
      return false;
    const auto *artifact = loomc_result_artifact_at(result.get(), 0);
    if (internal_error)
      *internal_error = true;
    if (!artifact || !loomc_byte_sequence_length(artifact->contents))
      return Fail("Loom did not emit a VM image", error);
    return CreateVmModule(artifact->contents, environment, name, out, error);
  }

private:
  bool Initialize(std::string *error) {
    loomc_target_environment_t *raw_target = nullptr;
    if (!CompilerOk(loomc_target_environment_create_vm(loomc_allocator_system(),
                                                       &raw_target),
                    error))
      return false;
    Owner<loomc_target_environment_t, loomc_target_environment_release> target(
        raw_target, loomc_target_environment_release);
    loomc_context_target_options_t target_options{};
    target_options.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
    target_options.target_environment = target.get();
    loomc_context_options_t options{};
    options.next = &target_options;
    loomc_context_t *raw_context = nullptr;
    if (!CompilerOk(loomc_context_create(&options, loomc_allocator_system(),
                                         &raw_context),
                    error))
      return false;
    Owner<loomc_context_t, loomc_context_release> context(
        raw_context, loomc_context_release);
    loomc_linker_t *raw_linker = nullptr;
    if (!CompilerOk(loomc_linker_create(context.get(), nullptr,
                                        loomc_allocator_system(), &raw_linker),
                    error))
      return false;
    Owner<loomc_linker_t, loomc_linker_release> linker(raw_linker,
                                                       loomc_linker_release);
    loomc_compiler_t *raw_compiler = nullptr;
    if (!CompilerOk(loomc_compiler_create(context.get(), nullptr,
                                          loomc_allocator_system(),
                                          &raw_compiler),
                    error))
      return false;
    Owner<loomc_compiler_t, loomc_compiler_release> compiler(
        raw_compiler, loomc_compiler_release);
    loomc_target_pipeline_options_t pipeline_options{};
    pipeline_options.control_flow_lowering =
        LOOMC_TARGET_CONTROL_FLOW_LOWERING_CFG;
    loomc_pass_program_t *raw_pipeline = nullptr;
    loomc_result_t *raw_result = nullptr;
    auto status = loomc_pass_program_create_from_target_pipeline(
        context.get(), &pipeline_options, loomc_allocator_system(),
        &raw_pipeline, &raw_result);
    Owner<loomc_pass_program_t, loomc_pass_program_release> pipeline(
        raw_pipeline, loomc_pass_program_release);
    Result result(raw_result, loomc_result_release);
    if (!CompilerResult(status, result, error, nullptr))
      return false;
    loomc_target_profile_t *raw_profile = nullptr;
    if (!CompilerOk(loomc_target_profile_select(
                        target.get(), loomc_make_cstring_view("vm:core"),
                        loomc_allocator_system(), &raw_profile),
                    error))
      return false;
    profile_.reset(raw_profile);
    pipeline_ = std::move(pipeline);
    compiler_ = std::move(compiler);
    target_ = std::move(target);
    context_ = std::move(context);
    linker_ = std::move(linker);
    return true;
  }

  bool BuildLibrary(const HelperSet &helpers, NativeHelperLibrary *out,
                    std::string *error) const {
    loomc_workspace_t *raw_workspace = nullptr;
    if (!CreateWorkspace(&raw_workspace, error, nullptr))
      return false;
    Owner<loomc_workspace_t, loomc_workspace_release> workspace(
        raw_workspace, loomc_workspace_release);
    std::vector<const char *> roots;
    for (const auto &root : helpers.exports)
      roots.push_back(root.c_str());
    std::vector<loomc_string_view_t> root_names;
    for (const auto *root : roots)
      root_names.push_back(loomc_make_cstring_view(root));
    const auto specializations = Specialize(roots);
    loomc_target_specialization_options_t targets{};
    targets.type = LOOMC_STRUCTURE_TYPE_TARGET_SPECIALIZATION_OPTIONS;
    targets.structure_size = sizeof(targets);
    targets.specializations = specializations.data();
    targets.specialization_count = specializations.size();
    loomc_link_options_t options{};
    options.next = &targets;
    options.mode = LOOMC_LINK_MODE_LINK;
    options.root_symbols = root_names.data();
    options.root_symbol_count = root_names.size();
    options.module_providers = helpers.providers.data();
    options.module_provider_count = helpers.providers.size();
    options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
    loomc_module_t *raw_linked = nullptr;
    loomc_result_t *raw_result = nullptr;
    auto status = loomc_link_module(linker_.get(), workspace.get(), &options,
                                    &raw_linked, &raw_result);
    Module linked(raw_linked, loomc_module_release);
    Result result(raw_result, loomc_result_release);
    if (!CompilerResult(status, result, error, nullptr))
      return false;

    iree_vm_environment_t *environment = nullptr;
    if (!RuntimeOk(
            iree_vm_environment_allocate(iree_allocator_system(), &environment),
            error))
      return false;
    out->environment.reset(environment);
    iree_vm_module_t *vm_module = nullptr;
    if (!CompileVm(workspace.get(), linked.get(), targets, environment,
                   IREE_SV("jinja_rt"), &vm_module, error, nullptr))
      return false;
    out->module.reset(vm_module);

    // Cache-owned parsing storage is separate from compilation scratch.
    loomc_workspace_t *raw_forwarder_workspace = nullptr;
    if (!CreateWorkspace(&raw_forwarder_workspace, error, nullptr))
      return false;
    Owner<loomc_workspace_t, loomc_workspace_release> forwarder_workspace(
        raw_forwarder_workspace, loomc_workspace_release);
    out->names.reserve(helpers.files.size());
    for (size_t i = 0; i < helpers.files.size(); ++i) {
      const auto &file = helpers.files[i];
      Module module(nullptr, loomc_module_release);
      if (!ParseHelper(context_.get(), forwarder_workspace.get(),
                       helpers.forwarded_sources[i], file.path, &module, error,
                       nullptr))
        return false;
      const auto &name = out->names.emplace_back(file.path);
      out->providers.push_back({module.get(),
                                loomc_make_cstring_view(name.c_str()),
                                LOOMC_LINK_PROVIDER_ROLE_INPUT});
      out->forwarders.push_back(std::move(module));
    }
    loomc_link_index_t *index = nullptr;
    if (!hrx::loom::IndexLinkProducts(context_.get(), out->providers, &index,
                                      error, nullptr))
      return false;
    out->index.reset(index);
    return true;
  }

  bool Load(HelperSet *helpers, std::string *error, bool *resources_unavailable,
            bool *internal_error) {
    if (helpers->files.empty())
      return true;
    loomc_workspace_t *raw_workspace = nullptr;
    if (!CreateWorkspace(&raw_workspace, error, internal_error))
      return false;
    Owner<loomc_workspace_t, loomc_workspace_release> workspace(
        raw_workspace, loomc_workspace_release);
    std::set<std::string> dependencies;
    bool bundled = std::all_of(
        helpers->files.begin(), helpers->files.end(),
        [](const auto &file) { return !file.bundled_digest.empty(); });
    for (const auto &file : helpers->files) {
      Module module(nullptr, loomc_module_release);
      if (bundled) {
        std::string bytes;
        if (file.assets) {
          hrx::loom::asset_format::Format format;
          if (!file.assets->Read(file.path, &bytes, &format, error)) {
            if (resources_unavailable)
              *resources_unavailable = true;
            return false;
          }
          bundled = format == hrx::loom::asset_format::Format::kText;
        } else {
          std::ifstream input(file.path, std::ios::binary);
          bytes.assign(std::istreambuf_iterator<char>(input), {});
          bundled = !!input;
        }
        std::string forwarded;
        bundled = bundled &&
                  internal::MatchesBundledHelper(bytes, file.bundled_digest) &&
                  internal::PrepareHelperForwarders(
                      bytes, &forwarded, &helpers->exports, &helpers->symbols,
                      &dependencies);
        if (bundled) {
          if (!ParseHelper(context_.get(), workspace.get(), bytes, file.path,
                           &module, error, internal_error))
            return false;
          helpers->forwarded_sources.push_back(std::move(forwarded));
        }
      }
      if (!module) {
        loomc_module_t *raw_module = nullptr;
        if (!hrx::loom::ReadLinkProduct(
                context_.get(), workspace.get(), file.path, &raw_module, error,
                resources_unavailable, internal_error, file.assets.get()))
          return false;
        module.reset(raw_module);
      }
      helpers->providers.push_back({module.get(),
                                    loomc_make_cstring_view(file.path.c_str()),
                                    LOOMC_LINK_PROVIDER_ROLE_INPUT});
      helpers->modules.push_back(std::move(module));
    }
    // The original linker accepts a subset when the request does not reach
    // its missing dependencies. Only compile the entire closed helper set.
    if (!bundled ||
        !std::includes(helpers->symbols.begin(), helpers->symbols.end(),
                       dependencies.begin(), dependencies.end())) {
      helpers->exports.clear();
      helpers->symbols.clear();
      helpers->forwarded_sources.clear();
    }
    return true;
  }

  std::mutex mutex_;
  Owner<loomc_target_environment_t, loomc_target_environment_release> target_{
      nullptr, loomc_target_environment_release};
  Owner<loomc_context_t, loomc_context_release> context_{nullptr,
                                                         loomc_context_release};
  Owner<loomc_linker_t, loomc_linker_release> linker_{nullptr,
                                                      loomc_linker_release};
  Owner<loomc_compiler_t, loomc_compiler_release> compiler_{
      nullptr, loomc_compiler_release};
  Owner<loomc_pass_program_t, loomc_pass_program_release> pipeline_{
      nullptr, loomc_pass_program_release};
  Owner<loomc_target_profile_t, loomc_target_profile_release> profile_{
      nullptr, loomc_target_profile_release};
  std::list<std::shared_ptr<HelperSet>> cache_;
};

bool CompileInMemory(const GeneratedTemplate &generated,
                     const std::vector<std::string> &entrypoints,
                     std::vector<HelperFile> files, bool library_helpers,
                     bool bytecode, iree_vm_environment_t *environment,
                     iree_vm_module_t **out,
                     std::shared_ptr<const NativeHelperLibrary> *library,
                     std::shared_ptr<const HelperSet> *first_use,
                     std::string *error, bool *resources_unavailable,
                     bool *internal_error) {
  static TemplateCompiler compiler;
  std::shared_ptr<const HelperSet> helpers;
  if (!compiler.GetHelpers(std::move(files), library_helpers, &helpers, error,
                           resources_unavailable, internal_error))
    return false;
  bool record_first_use = false;
  if (!compiler.GetLibrary(*helpers, generated, entrypoints, library,
                           &record_first_use, error, internal_error))
    return false;
  if (record_first_use)
    *first_use = helpers;
  loomc_workspace_t *raw_workspace = nullptr;
  if (!CreateWorkspace(&raw_workspace, error, internal_error))
    return false;
  Owner<loomc_workspace_t, loomc_workspace_release> workspace(
      raw_workspace, loomc_workspace_release);

  std::vector<const char *> roots;
  roots.reserve(entrypoints.size());
  for (const auto &entrypoint : entrypoints)
    roots.push_back(entrypoint.c_str());
  const auto specializations = compiler.Specialize(roots);
  loomc_target_specialization_options_t targets{};
  targets.type = LOOMC_STRUCTURE_TYPE_TARGET_SPECIALIZATION_OPTIONS;
  targets.structure_size = sizeof(targets);
  targets.specializations = specializations.data();
  targets.specialization_count = specializations.size();

  loomc_module_t *raw_linked = nullptr;
  const std::vector<loomc_link_module_provider_t> no_primary_helpers;
  const auto &providers = *library ? (*library)->providers : helpers->providers;
  const auto &index = *library ? (*library)->index : helpers->index;
  if (!hrx::loom::LinkPreparedProducts(
          compiler.context(), compiler.linker(), workspace.get(),
          library_helpers ? index.get() : nullptr,
          library_helpers ? no_primary_helpers : providers, generated.source,
          roots, &raw_linked, error, internal_error, &targets))
    return false;
  Module linked(raw_linked, loomc_module_release);
  if (!hrx::loom::RequireRootDefinitions(compiler.context(), linked.get(),
                                         roots, error, internal_error))
    return false;

  if (bytecode) {
    if (internal_error)
      *internal_error = true;
    loomc_module_serialize_options_t options{};
    options.format = LOOMC_SOURCE_FORMAT_BYTECODE;
    loomc_source_t *raw_source = nullptr;
    if (!CompilerOk(loomc_module_serialize_to_source(linked.get(), &options,
                                                     loomc_allocator_system(),
                                                     &raw_source),
                    error))
      return false;
    Owner<loomc_source_t, loomc_source_release> source(raw_source,
                                                       loomc_source_release);
    loomc_module_t *raw_round_trip = nullptr;
    loomc_result_t *raw_result = nullptr;
    auto status = loomc_module_deserialize_from_source(
        compiler.context(), workspace.get(), source.get(), nullptr,
        loomc_allocator_system(), &raw_round_trip, &raw_result);
    Module round_trip(raw_round_trip, loomc_module_release);
    Result result(raw_result, loomc_result_release);
    if (!CompilerResult(status, result, error, internal_error))
      return false;
    linked = std::move(round_trip);
  }
  return compiler.CompileVm(workspace.get(), linked.get(), targets, environment,
                            IREE_SV("model"), out, error, internal_error);
}
} // namespace

struct PreparedTemplate::Impl {
  ~Impl() {
    loom_runtime_program_free(program);
    iree_vm_buffer_release(empty_call);
    iree_vm_module_release(input);
    iree_vm_module_release(json);
    iree_vm_environment_free(environment);
  }

  bool Initialize(const GeneratedTemplate &generated,
                  const std::vector<std::string> &entrypoints,
                  const std::string &helper_root, bool bytecode,
                  bool library_helpers, std::string *error,
                  const iree_tokenizer_t *tokenizer,
                  bool *resources_unavailable, bool *internal_error,
                  const std::shared_ptr<const hrx::loom::AssetBundle> &assets) {
    std::vector<HelperFile> helpers;
    if (!ResolveHelpers(generated, helper_root, assets, &helpers, error,
                        resources_unavailable))
      return false;
    if (!RuntimeOk(
            iree_vm_environment_allocate(iree_allocator_system(), &environment),
            error) ||
        !RuntimeOk(
            iree_vm_ref_types_resolve(iree_vm_environment_lookup_ref_type_table(
                                          environment, IREE_SV("vm")),
                                      &types),
            error) ||
        !RuntimeOk(loom_runtime_json_module_create(
                       environment, iree_allocator_system(), &json),
                   error) ||
        !RuntimeOk(loom_runtime_input_module_create(
                       environment, tokenizer, iree_allocator_system(), &input),
                   error))
      return false;
    std::vector<iree_vm_module_t *> libraries{json, input};
    std::vector<iree_string_view_t> runtime_roots;
    runtime_roots.reserve(entrypoints.size());
    for (const auto &entrypoint : entrypoints)
      runtime_roots.push_back(View(entrypoint));
    iree_vm_module_t *raw_module = nullptr;
    std::shared_ptr<const HelperSet> first_use;
    if (!CompileInMemory(generated, entrypoints, std::move(helpers),
                         library_helpers, bytecode, environment, &raw_module,
                         &helper_library, &first_use, error,
                         resources_unavailable, internal_error))
      return false;
    VmModule module(raw_module, iree_vm_module_release);
    if (helper_library)
      libraries.push_back(helper_library->module.get());
    if (!RuntimeOk(loom_runtime_program_link(
                       module.get(), {libraries.data(), libraries.size()},
                       iree_allocator_system(), &program),
                   error))
      return false;
    entries.resize(runtime_roots.size());
    for (size_t i = 0; i < runtime_roots.size(); ++i)
      if (!RuntimeOk(loom_runtime_program_lookup(program, runtime_roots[i],
                                                 &entries[i]),
                     error))
        return false;
    if (first_use)
      first_use->prepared_directly.store(true, std::memory_order_relaxed);
    return true;
  }

  iree_vm_environment_t *environment = nullptr;
  iree_vm_module_t *json = nullptr;
  iree_vm_module_t *input = nullptr;
  loom_runtime_program_t *program = nullptr;
  iree_vm_ref_types_t types{};
  std::vector<iree_vm_function_t> entries;
  std::shared_ptr<const NativeHelperLibrary> helper_library;
  std::mutex invocation_mutex;
  iree_vm_buffer_t *empty_call = nullptr;
};

PreparedTemplate::PreparedTemplate(std::shared_ptr<Impl> impl, size_t entry)
    : impl_(std::move(impl)), entry_(entry) {}
PreparedTemplate::~PreparedTemplate() = default;

bool PreparedTemplate::Prepare(
    const GeneratedTemplate &generated, const std::string &helper_root,
    const std::string & /*scratch_parent*/, bool bytecode,
    std::unique_ptr<PreparedTemplate> *out, std::string *error,
    const iree_tokenizer_t *tokenizer, bool *resources_unavailable,
    bool *internal_error) {
  if (!out)
    return Fail("template output must not be null", error);
  std::vector<std::unique_ptr<PreparedTemplate>> batch;
  if (!PrepareRoots(generated, {generated.entrypoint}, helper_root, bytecode,
                    false, &batch, error, tokenizer, resources_unavailable,
                    internal_error, {}))
    return false;
  *out = std::move(batch.front());
  return true;
}

bool PreparedTemplate::PrepareBatch(
    const GeneratedTemplate &combined,
    const std::vector<std::string> &entrypoints, const std::string &helper_root,
    bool bytecode, std::vector<std::unique_ptr<PreparedTemplate>> *out,
    std::string *error, const iree_tokenizer_t *tokenizer,
    bool *resources_unavailable, bool *internal_error,
    std::shared_ptr<const hrx::loom::AssetBundle> assets) {
  return PrepareRoots(combined, entrypoints, helper_root, bytecode, true, out,
                      error, tokenizer, resources_unavailable, internal_error,
                      assets);
}

bool PreparedTemplate::PrepareRoots(
    const GeneratedTemplate &combined,
    const std::vector<std::string> &entrypoints, const std::string &helper_root,
    bool bytecode, bool library_helpers,
    std::vector<std::unique_ptr<PreparedTemplate>> *out, std::string *error,
    const iree_tokenizer_t *tokenizer, bool *resources_unavailable,
    bool *internal_error,
    const std::shared_ptr<const hrx::loom::AssetBundle> &assets) {
  if (error)
    error->clear();
  if (!out)
    return Fail("template output must not be null", error);
  if (combined.source.empty() || entrypoints.empty())
    return Fail("template source and entrypoint must be nonempty", error);
  std::set<std::string> roots;
  for (const auto &entrypoint : entrypoints) {
    if (entrypoint.empty() || entrypoint.find('\0') != std::string::npos)
      return Fail("template source and entrypoint must be nonempty", error);
    if (!roots.insert(entrypoint).second)
      return Fail("duplicate template entrypoint: " + entrypoint, error);
  }
  auto impl = std::make_shared<Impl>();
  if (internal_error)
    *internal_error = false;
  if (!impl->Initialize(combined, entrypoints, helper_root, bytecode,
                        library_helpers, error, tokenizer,
                        resources_unavailable, internal_error, assets))
    return false;
  std::vector<std::unique_ptr<PreparedTemplate>> batch;
  batch.reserve(entrypoints.size());
  for (size_t i = 0; i < entrypoints.size(); ++i)
    batch.emplace_back(new PreparedTemplate(impl, i));
  *out = std::move(batch);
  if (internal_error)
    *internal_error = false;
  return true;
}

bool PreparedTemplate::Render(std::string_view environment_json,
                              std::string *out, std::string *error,
                              int32_t *native_status_code) {
  if (error)
    error->clear();
  if (native_status_code)
    *native_status_code = IREE_STATUS_OK;
  if (!out) {
    if (native_status_code)
      *native_status_code = IREE_STATUS_INVALID_ARGUMENT;
    return Fail("rendered output must not be null", error);
  }
  std::lock_guard<std::mutex> lock(impl_->invocation_mutex);
  iree_vm_buffer_t *input = nullptr;
  auto status =
      iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                           iree_make_const_byte_span(environment_json.data(),
                                                     environment_json.size()),
                           1, iree_allocator_system(), &input);
  if (native_status_code)
    *native_status_code = iree_status_code(status);
  if (!RuntimeOk(status, error))
    return false;
  iree_vm_variant_t argument =
      iree_vm_buffer_variant_from_ptr_move(&impl_->types, &input);
  iree_vm_variant_t result = {0};
  status = iree_vm_invoke(loom_runtime_program_invocation(impl_->program),
                          impl_->entries[entry_],
                          iree_vm_variant_span_from_ptr(&argument, 1),
                          iree_vm_variant_span_from_ptr(&result, 1));
  std::string rendered;
  if (iree_status_is_ok(status)) {
    iree_vm_buffer_t *buffer = nullptr;
    status = iree_vm_buffer_ptr_from_variant_borrowed(&impl_->types, result,
                                                      &buffer);
    if (iree_status_is_ok(status)) {
      if (!buffer)
        status = iree_make_status(IREE_STATUS_INTERNAL, "null rendered buffer");
      else if (iree_vm_buffer_length(buffer))
        rendered.assign(
            static_cast<const char *>(iree_vm_buffer_const_data(buffer)),
            iree_vm_buffer_length(buffer));
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_ptr(&result, 1));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_ptr(&argument, 1));
  if (native_status_code)
    *native_status_code = iree_status_code(status);
  if (!RuntimeOk(status, error))
    return false;
  *out = std::move(rendered);
  return true;
}

bool PreparedTemplate::SelectFormat(std::string_view environment_json,
                                    int64_t *format_id, int64_t *startup_mode,
                                    std::string *error) {
  if (error)
    error->clear();
  if (!format_id || !startup_mode)
    return Fail("selector outputs must not be null", error);
  std::lock_guard<std::mutex> lock(impl_->invocation_mutex);
  iree_vm_buffer_t *input = nullptr;
  if (!RuntimeOk(iree_vm_buffer_clone(
                     IREE_VM_BUFFER_ACCESS_FLAG_READ,
                     iree_make_const_byte_span(environment_json.data(),
                                               environment_json.size()),
                     1, iree_allocator_system(), &input),
                 error))
    return false;
  iree_vm_variant_t argument =
      iree_vm_buffer_variant_from_ptr_move(&impl_->types, &input);
  iree_vm_variant_t results[2] = {};
  auto status = iree_vm_invoke(loom_runtime_program_invocation(impl_->program),
                               impl_->entries[entry_],
                               iree_vm_variant_span_from_ptr(&argument, 1),
                               iree_vm_variant_span_from_array(results));
  int64_t selected_format = 0, selected_startup = 0;
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[0], &selected_format);
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[1], &selected_startup);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_ptr(&argument, 1));
  if (!RuntimeOk(status, error))
    return false;
  *format_id = selected_format;
  *startup_mode = selected_startup;
  return true;
}

bool PreparedTemplate::SelectAdaptation(
    std::string_view environment_json, std::string_view message_json,
    int64_t message_index, std::string_view call_json, int64_t call_index,
    bool has_call, int64_t *mask, int64_t *mode, std::string *error) {
  if (error)
    error->clear();
  if (!mask || !mode)
    return Fail("selector outputs must not be null", error);
  std::lock_guard<std::mutex> lock(impl_->invocation_mutex);
  if (!has_call && !impl_->empty_call &&
      !RuntimeOk(iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                                      iree_make_const_byte_span(nullptr, 0), 1,
                                      iree_allocator_system(),
                                      &impl_->empty_call),
                 error))
    return false;
  iree_vm_variant_t arguments[6] = {}, results[2] = {};
  const std::pair<size_t, std::string_view> buffers[] = {
      {0, environment_json}, {1, message_json}, {3, call_json}};
  for (const auto &[index, bytes] : buffers) {
    if (index == 3 && !has_call)
      continue;
    iree_vm_buffer_t *input = nullptr;
    auto status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(bytes.data(), bytes.size()), 1,
        iree_allocator_system(), &input);
    if (!iree_status_is_ok(status)) {
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
      return RuntimeOk(status, error);
    }
    arguments[index] =
        iree_vm_buffer_variant_from_ptr_move(&impl_->types, &input);
  }
  if (!has_call) {
    auto *empty_call = impl_->empty_call;
    iree_vm_buffer_retain(empty_call);
    arguments[3] =
        iree_vm_buffer_variant_from_ptr_move(&impl_->types, &empty_call);
  }
  arguments[2] = iree_vm_variant_from_i64(message_index);
  arguments[4] = iree_vm_variant_from_i64(call_index);
  arguments[5] = iree_vm_variant_from_i32(has_call ? 1 : 0);
  auto status = iree_vm_invoke(loom_runtime_program_invocation(impl_->program),
                               impl_->entries[entry_],
                               iree_vm_variant_span_from_array(arguments),
                               iree_vm_variant_span_from_array(results));
  int64_t selected_mask = 0, selected_mode = 0;
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[0], &selected_mask);
  if (iree_status_is_ok(status))
    status = iree_vm_i64_from_variant(results[1], &selected_mode);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  if (!RuntimeOk(status, error))
    return false;
  *mask = selected_mask;
  *mode = selected_mode;
  return true;
}

} // namespace hrx::jinja
