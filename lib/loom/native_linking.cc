// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/native_linking.h"
#include "lib/loom/asset_bundle.h"
#include "loomc/link.h"
#include "loomc/link_index.h"
#include "loomc/interop.h"
#include "loom/link/symbol_policy.h"
#include "loomc/module_config.h"
#include <set>
#include "iree/base/internal/json.h"
#include <memory>
#include <fstream>

namespace hrx::loom {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
bool Status(loomc_status_t status, std::string *error,
            bool *internal_error = nullptr) {
  if (!loomc_status_is_ok(status) && internal_error)
    *internal_error = true;
  const bool ok = loomc_status_is_ok(status);
  if (!ok && error) {
    auto message = loomc_status_message(status);
    error->assign(message.data, message.size);
  }
  loomc_status_free(status);
  return ok;
}
bool Result(loomc_result_t *result, std::string *error) {
  if (result && loomc_result_succeeded(result))
    return true;
  if (error) {
    *error = "native Loom operation failed";
    if (result)
      for (size_t i = 0; i < loomc_result_diagnostic_count(result); ++i) {
        auto *d = loomc_result_diagnostic_at(result, i);
        error->append("\n").append(d->message.data, d->message.size);
      }
  }
  return false;
}
} // namespace
bool ValidateLateConfiguration(loomc_context_t *context,
                               loomc_workspace_t *workspace,
                               loomc_module_t *module,
                               const LateConfiguration &late,
                               std::string *error, bool *internal_error) {
  loomc_result_t *raw_result = nullptr;
  auto status = loomc_module_query_config_schema(
      module, loomc_allocator_system(), &raw_result);
  Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                     loomc_result_release);
  if (!Status(status, error, internal_error) || !Result(result.get(), error))
    return false;
  const auto *artifact = loomc_result_artifact_at(result.get(), 0);
  if (!artifact)
    return false;
  std::string schema;
  if (!Status(loomc_byte_sequence_enumerate(
                  artifact->contents,
                  {[](void *user, loomc_byte_span_t bytes) {
                     static_cast<std::string *>(user)->append(
                         reinterpret_cast<const char *>(bytes.data),
                         bytes.data_length);
                     return loomc_ok_status();
                   },
                   &schema}),
              error, internal_error))
    return false;
  auto json = iree_make_string_view(schema.data(), schema.size());
  iree_string_view_t configs;
  auto json_status =
      iree_json_lookup_object_value(json, IREE_SV("configs"), &configs);
  iree_host_size_t count = 0;
  if (iree_status_is_ok(json_status))
    json_status = iree_json_array_length(configs, &count);
  if (!iree_status_is_ok(json_status)) {
    iree_status_ignore(json_status);
    if (error)
      *error = "invalid native configuration schema";
    return false;
  }
  std::set<std::string> names;
  std::vector<loomc_config_binding_t> bindings;
  for (const auto &[name, value] : late) {
    bool declaration = false;
    for (iree_host_size_t i = 0; i < count; ++i) {
      iree_string_view_t item, key, state, type;
      auto status = iree_json_array_get(configs, i, &item);
      if (iree_status_is_ok(status))
        status = iree_json_lookup_object_value(item, IREE_SV("name"), &key);
      if (iree_status_is_ok(status))
        status = iree_json_lookup_object_value(item, IREE_SV("state"), &state);
      if (iree_status_is_ok(status))
        status = iree_json_lookup_object_value(item, IREE_SV("type"), &type);
      if (!iree_status_is_ok(status)) {
        iree_status_ignore(status);
        continue;
      }
      if (iree_string_view_equal(
              key, iree_make_string_view(name.data(), name.size())))
        declaration = iree_string_view_equal(state, IREE_SV("decl")) &&
                      iree_string_view_equal(type, IREE_SV("index"));
    }
    if (!names.insert(name).second || !declaration) {
      if (error)
        *error =
            "late pool configuration requires a unique live index declaration: " +
            name;
      return false;
    }
    bindings.push_back({loomc_make_cstring_view(name.c_str()),
                        loomc_make_cstring_view(value.c_str())});
  }
  loomc_module_t *raw_clone = nullptr;
  if (!Status(loomc_module_clone(module, workspace, loomc_allocator_system(),
                                 &raw_clone),
              error, internal_error))
    return false;
  Owner<loomc_module_t, loomc_module_release> clone(raw_clone,
                                                    loomc_module_release);
  loomc_module_config_options_t options{};
  options.config.bindings = bindings.data();
  options.config.binding_count = bindings.size();
  options.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
  raw_result = nullptr;
  status = loomc_module_apply_config(clone.get(), workspace, &options,
                                     loomc_allocator_system(), &raw_result);
  result.reset(raw_result);
  return Status(status, error, internal_error) && Result(result.get(), error);
}
bool RequireRootDefinitions(loomc_context_t *context,
                            const loomc_module_t *module,
                            const std::vector<const char *> &roots,
                            std::string *error, bool *internal_error) {
  if (!context || !module) {
    if (internal_error)
      *internal_error = true;
    if (error)
      *error = "native root validation requires context and module";
    return false;
  }
  // Borrow verified IR rather than cloning the complete materialized program
  // into a link index merely to inspect its requested definitions.
  loomc_module_interop_view_t view{};
  loomc_result_t *raw_result = nullptr;
  auto status = loomc_module_get_interop_view(
      const_cast<loomc_module_t *>(module), loomc_allocator_system(), &view,
      &raw_result);
  Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                     loomc_result_release);
  if (!Status(status, error, internal_error) || !Result(result.get(), error))
    return false;
  for (const char *root : roots) {
    const auto name =
        loom_module_lookup_string(view.module, iree_make_cstring_view(root));
    const auto id = name == LOOM_STRING_ID_INVALID
                        ? LOOM_SYMBOL_ID_INVALID
                        : loom_module_find_symbol(view.module, name);
    const auto *symbol = id == LOOM_SYMBOL_ID_INVALID
                             ? nullptr
                             : &view.module->symbols.entries[id];
    // Use the same identity and declaration policies as native LINK, including
    // command/data roots and exclusion of module-internal helper definitions.
    if (!symbol || !loom_link_symbol_has_global_identity(view.module, symbol) ||
        !loom_link_symbol_is_concrete_definition(symbol)) {
      if (error)
        *error =
            std::string("native LINK root has no concrete definition: ") + root;
      return false;
    }
  }
  return true;
}

namespace {
using Module = Owner<loomc_module_t, loomc_module_release>;

bool ParseConfiguration(loomc_context_t *context, loomc_workspace_t *workspace,
                        const std::string &configuration, Module *out,
                        std::string *error, bool *internal_error,
                        const char *source_name = "gguf-configuration.loom") {
  loomc_source_options_t source_options{};
  source_options.format = LOOMC_SOURCE_FORMAT_TEXT;
  source_options.identifier = loomc_make_cstring_view(source_name);
  source_options.contents =
      loomc_make_byte_span(configuration.data(), configuration.size());
  source_options.storage = LOOMC_SOURCE_STORAGE_COPY;
  loomc_source_t *raw_source = nullptr;
  if (!Status(loomc_source_create(&source_options, loomc_allocator_system(),
                                  &raw_source),
              error, internal_error))
    return false;
  Owner<loomc_source_t, loomc_source_release> source(raw_source,
                                                     loomc_source_release);
  loomc_module_t *raw_config = nullptr;
  loomc_result_t *raw_result = nullptr;
  auto status = loomc_module_deserialize_from_source(
      context, workspace, source.get(), nullptr, loomc_allocator_system(),
      &raw_config, &raw_result);
  out->reset(raw_config);
  Owner<loomc_result_t, loomc_result_release> parsed(raw_result,
                                                     loomc_result_release);
  return Status(status, error, internal_error) && Result(parsed.get(), error);
}

bool LinkProducts(
    loomc_context_t *context, loomc_linker_t *linker,
    loomc_workspace_t *workspace, loomc_link_index_t *index,
    const std::vector<loomc_link_module_provider_t> &providers,
    const std::vector<const char *> &roots, const LateConfiguration &late,
    loomc_module_t **out, std::string *error, bool *internal_error,
    const loomc_target_specialization_options_t *targets = nullptr) {
  std::vector<loomc_string_view_t> root_names;
  for (const char *root : roots)
    root_names.push_back(loomc_make_cstring_view(root));
  // Retain requested late configuration contracts from the first INPUT
  // provider, even when executable providers only reference bare declarations.
  for (const auto &[name, value] : late)
    root_names.push_back(loomc_make_cstring_view(name.c_str()));
  loomc_link_options_t options{};
  options.type = LOOMC_STRUCTURE_TYPE_LINK_OPTIONS;
  options.structure_size = sizeof(options);
  options.next = targets;
  options.mode = LOOMC_LINK_MODE_LINK;
  options.link_index = index;
  options.module_providers = providers.data();
  options.module_provider_count = providers.size();
  options.root_symbols = root_names.data();
  options.root_symbol_count = root_names.size();
  options.config.flags =
      late.empty() ? LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED : 0;
  loomc_module_t *raw_linked = nullptr;
  loomc_result_t *raw_result = nullptr;
  auto status =
      loomc_link_module(linker, workspace, &options, &raw_linked, &raw_result);
  Module linked(raw_linked, loomc_module_release);
  Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                     loomc_result_release);
  if (!Status(status, error, internal_error) || !Result(result.get(), error))
    return false;
  if (!late.empty() &&
      !ValidateLateConfiguration(context, workspace, linked.get(), late, error,
                                 internal_error))
    return false;
  *out = linked.release();
  if (error)
    error->clear();
  return true;
}
} // namespace

bool ReadLinkProduct(loomc_context_t *context, loomc_workspace_t *workspace,
                     const std::string &path, loomc_module_t **out,
                     std::string *error, bool *resources_unavailable,
                     bool *internal_error, const AssetBundle *assets) {
  loomc_module_t *raw_product = nullptr;
  loomc_result_t *raw_result = nullptr;
  loomc_status_t status;
  // A deserialization diagnostic can retain the borrowed source until the
  // result is released, so keep the legacy backing bytes here too.
  std::string legacy_storage;
  if (assets) {
    std::string_view bytes;
    asset_format::Format format;
    if (!assets->ReadView(path, &legacy_storage, &bytes, &format, error)) {
      if (resources_unavailable)
        *resources_unavailable = true;
      return false;
    }
    loomc_source_options_t options{};
    options.format = format == asset_format::Format::kText
                         ? LOOMC_SOURCE_FORMAT_TEXT
                         : LOOMC_SOURCE_FORMAT_BYTECODE;
    options.identifier = loomc_make_cstring_view(path.c_str());
    options.contents = loomc_make_byte_span(bytes.data(), bytes.size());
    options.storage = LOOMC_SOURCE_STORAGE_BORROWED;
    loomc_source_t *raw = nullptr;
    if (!Status(loomc_source_create(&options, loomc_allocator_system(), &raw),
                error, internal_error))
      return false;
    Owner<loomc_source_t, loomc_source_release> source(raw,
                                                       loomc_source_release);
    status = loomc_module_deserialize_from_source(
        context, workspace, source.get(), nullptr, loomc_allocator_system(),
        &raw_product, &raw_result);
  } else {
    if (!std::ifstream(path, std::ios::binary)) {
      if (resources_unavailable)
        *resources_unavailable = true;
      if (error)
        *error = "cannot read selected Loom resource: " + path;
      return false;
    }
    status = loomc_module_deserialize_from_path(
        context, workspace, loomc_make_cstring_view(path.c_str()), nullptr,
        loomc_allocator_system(), &raw_product, &raw_result);
  }
  Module product(raw_product, loomc_module_release);
  Owner<loomc_result_t, loomc_result_release> loaded(raw_result,
                                                     loomc_result_release);
  if (!Status(status, error, internal_error) || !Result(loaded.get(), error))
    return false;
  *out = product.release();
  return true;
}

bool LinkConfiguredProducts(loomc_context_t *context,
                            loomc_workspace_t *workspace,
                            const std::string &configuration,
                            const std::vector<std::string> &product_paths,
                            const std::vector<const char *> &roots,
                            loomc_module_t **out, std::string *error,
                            bool *resources_unavailable, bool *internal_error,
                            const LateConfiguration &late,
                            loomc_module_t *first_product,
                            const AssetBundle *assets) {
  if (!context || !workspace || !out || roots.empty()) {
    if (error)
      *error = "native link requires context, workspace, roots and output";
    return false;
  }
  Module config(nullptr, loomc_module_release);
  if (!ParseConfiguration(context, workspace, configuration, &config, error,
                          internal_error))
    return false;
  std::vector<Module> products;
  std::vector<loomc_link_module_provider_t> providers;
  providers.reserve(product_paths.size() + 1);
  providers.push_back({config.get(), loomc_make_cstring_view("configuration"),
                       LOOMC_LINK_PROVIDER_ROLE_INPUT});
  for (const auto &path : product_paths) {
    loomc_module_t *product = first_product;
    first_product = nullptr;
    if (!product) {
      if (!ReadLinkProduct(context, workspace, path, &product, error,
                           resources_unavailable, internal_error, assets))
        return false;
      products.emplace_back(product, loomc_module_release);
    }
    providers.push_back({product, loomc_make_cstring_view(path.c_str()),
                         LOOMC_LINK_PROVIDER_ROLE_INPUT});
  }
  loomc_linker_t *raw_linker = nullptr;
  if (!Status(loomc_linker_create(context, nullptr, loomc_allocator_system(),
                                  &raw_linker),
              error, internal_error))
    return false;
  Owner<loomc_linker_t, loomc_linker_release> linker(raw_linker,
                                                     loomc_linker_release);
  return LinkProducts(context, linker.get(), workspace, nullptr, providers,
                      roots, late, out, error, internal_error);
}

bool IndexLinkProducts(loomc_context_t *context,
                       const std::vector<loomc_link_module_provider_t> &helpers,
                       loomc_link_index_t **out, std::string *error,
                       bool *internal_error) {
  loomc_link_index_builder_t *raw_builder = nullptr;
  if (!Status(loomc_link_index_builder_allocate(
                  context, nullptr, loomc_allocator_system(), &raw_builder),
              error, internal_error))
    return false;
  Owner<loomc_link_index_builder_t, loomc_link_index_builder_free> builder(
      raw_builder, loomc_link_index_builder_free);
  for (const auto &helper : helpers) {
    loomc_link_index_source_options_t options{helper.provider_name,
                                              LOOMC_LINK_PROVIDER_ROLE_LIBRARY};
    if (!Status(loomc_link_index_builder_add_module(
                    builder.get(), helper.module, &options, nullptr),
                error, internal_error))
      return false;
  }
  loomc_link_index_t *raw_index = nullptr;
  loomc_result_t *raw_result = nullptr;
  auto status =
      loomc_link_index_builder_finish(builder.get(), &raw_index, &raw_result);
  Owner<loomc_link_index_t, loomc_link_index_release> index(
      raw_index, loomc_link_index_release);
  Owner<loomc_result_t, loomc_result_release> result(raw_result,
                                                     loomc_result_release);
  if (!Status(status, error, internal_error) || !Result(result.get(), error))
    return false;
  *out = index.release();
  return true;
}

bool LinkPreparedProducts(
    loomc_context_t *context, loomc_linker_t *linker,
    loomc_workspace_t *workspace, loomc_link_index_t *index,
    const std::vector<loomc_link_module_provider_t> &primary_helpers,
    const std::string &configuration, const std::vector<const char *> &roots,
    loomc_module_t **out, std::string *error, bool *internal_error,
    const loomc_target_specialization_options_t *targets) {
  Module config(nullptr, loomc_module_release);
  if (!ParseConfiguration(context, workspace, configuration, &config, error,
                          internal_error))
    return false;
  std::vector<loomc_link_module_provider_t> providers{
      {config.get(), loomc_make_cstring_view("configuration"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT}};
  providers.insert(providers.end(), primary_helpers.begin(),
                   primary_helpers.end());
  return LinkProducts(context, linker, workspace, index, providers, roots, {},
                      out, error, internal_error, targets);
}
bool LinkAdditionalSource(loomc_context_t *context,
                          loomc_workspace_t *workspace, loomc_module_t *module,
                          const char *source_name, const std::string &source,
                          const std::vector<const char *> &roots,
                          const LateConfiguration &late, loomc_module_t **out,
                          std::string *error, bool *internal_error) {
  Module additional(nullptr, loomc_module_release);
  if (!ParseConfiguration(context, workspace, source, &additional, error,
                          internal_error, source_name))
    return false;
  loomc_linker_t *raw_linker = nullptr;
  if (!Status(loomc_linker_create(context, nullptr, loomc_allocator_system(),
                                  &raw_linker),
              error, internal_error))
    return false;
  Owner<loomc_linker_t, loomc_linker_release> linker(raw_linker,
                                                     loomc_linker_release);
  const std::vector<loomc_link_module_provider_t> providers = {
      {additional.get(), loomc_make_cstring_view(source_name),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
      {module, loomc_make_cstring_view("materialized"),
       LOOMC_LINK_PROVIDER_ROLE_INPUT},
  };
  return LinkProducts(context, linker.get(), workspace, nullptr, providers,
                      roots, late, out, error, internal_error);
}
} // namespace hrx::loom
