// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_GGUF_MODEL_BUILDER_H_
#define LOOM_PORT_LIB_LOOM_PORT_GGUF_MODEL_BUILDER_H_
#include "loomc/module.h"
#include "tools/model/model_descriptor.h"
#include "lib/loom_port/publication.h"
#include "tools/model/text_metadata.h"
#include <functional>
#include <memory>
#include <optional>
#include <string>
namespace hrx::loom {
class AssetBundle;
}
namespace hrx::loom_port {
struct GgufBuildOptions {
  std::string library_root;
  uint64_t prefill_capacity = 128;
  uint64_t context_capacity = 512;
  // Maintained generation recipe. The default is portable among supported
  // gfx11 devices. Tuned kernels require a compatible live device.
  std::string platform = "amdgpu:gfx11-generic";
  // Disable for custom provider fixtures that need the full platform list.
  bool selective_platform_products = true;
  bool prepare_q8_panel16 = false;
  // Optional immutable GGUF draft for the speculative serving profile.
  std::string dflash_sidecar;
  // When provided, resolves logical product names from this immutable archive.
  std::shared_ptr<const hrx::loom::AssetBundle> assets;
};
struct GgufPackageOptions {
  std::string output_directory;
  // Empty selects tokenizer metadata from the GGUF.
  std::string tokenizer;
  loomc_source_format_t format = LOOMC_SOURCE_FORMAT_BYTECODE;
  // Optional named entry from this GGUF; never a provider/profile override.
  std::optional<std::string> template_name;
  // Optional local Jinja source, mutually exclusive with a named GGUF entry.
  std::optional<std::string> template_file;
  // Explicit local policy, considered only after an unsupported stock template.
  std::optional<std::string> template_fallback_file;
  std::function<void(std::string_view)> template_warning;
};
class GgufConfiguration;
class BuiltGgufModule final {
public:
  ~BuiltGgufModule();
  BuiltGgufModule(BuiltGgufModule &&) noexcept;
  BuiltGgufModule &operator=(BuiltGgufModule &&) noexcept;
  BuiltGgufModule(const BuiltGgufModule &) = delete;
  BuiltGgufModule &operator=(const BuiltGgufModule &) = delete;
  const std::string &configuration_source() const;
  const std::string &platform() const;
  const loomc_module_t *module() const;
  // Only a new file is accepted. Failure removes this call's partial output;
  // existing files and input assets remain untouched, and this result is
  // usable.
  bool WriteModule(const std::string &new_path, loomc_source_format_t format,
                   std::string *error) const;

private:
  friend class GgufConfiguration;
  struct Impl;
  explicit BuiltGgufModule(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
// Owned source configuration. Numerical-only preparation is data-only; package
// preparation compiles and validates text on CPU using declared helper
// resources. No native context or output directory survives or is needed to
// inspect it.
class GgufConfiguration final {
public:
  ~GgufConfiguration();
  GgufConfiguration(GgufConfiguration &&) noexcept;
  GgufConfiguration &operator=(GgufConfiguration &&) noexcept;
  GgufConfiguration(const GgufConfiguration &) = delete;
  GgufConfiguration &operator=(const GgufConfiguration &) = delete;
  const std::string &configuration_source() const;
  const std::string &platform() const;
  uint64_t prefill_capacity() const;
  // Complete owned serving supplement, exactly as later consumed by LINK.
  const std::string &package_data_source() const;
  bool has_package_configuration() const;
  // Active specialized decode root, or nullptr when the ordinary root remains
  // active. Borrowed finite architecture metadata; no configuration is
  // rederived.
  const char *specialized_decode_root() const;
  // Native inputs are borrowed synchronously; workspace use is externally
  // synchronized. Failure preserves *out. The result owns its native reference
  // and may outlive this configuration and caller's context/workspace
  // references.
  bool BuildModule(loomc_context_t *, loomc_workspace_t *,
                   std::unique_ptr<BuiltGgufModule> *out, std::string *error,
                   bool *resources_unavailable = nullptr,
                   bool *internal_error = nullptr) const;
  // Uses the package options copied by Configure. Numerical and companion LINK
  // consume the prepared sources, without deriving configuration again.
  bool WritePackage(loomc_context_t *, loomc_workspace_t *,
                    std::string *error) const;

private:
  friend class GgufModelBuilder;
  struct Impl;
  explicit GgufConfiguration(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
class GgufModelBuilder final {
public:
  ~GgufModelBuilder();
  GgufModelBuilder(const GgufModelBuilder &) = delete;
  GgufModelBuilder &operator=(const GgufModelBuilder &) = delete;
  // Reads metadata/tensor ranges only; owns the copied facts and closes input.
  static bool Open(const std::string &gguf_path,
                   std::unique_ptr<GgufModelBuilder> *out, std::string *error);
  // Every member is explicit, primary first, in exact split.no order. No
  // directory discovery, repacking, or payload reads. Failure preserves *out.
  static bool OpenSplit(const std::vector<std::string> &gguf_members,
                        std::unique_ptr<GgufModelBuilder> *out,
                        std::string *error);
  const model::ModelDescriptor &descriptor() const;
  // Owned snapshot with independent issues; inspection needs no native build.
  const model::TextMetadata &text_metadata() const;
  // Source-only facts already derived during Open; no external tokenizer or
  // chat-template admission. Empty for host-managed numerical publication.
  const std::optional<PublicationTokenFacts> &publication_tokens() const;
  // Data-only numerical configuration, including GGUF source publication facts.
  // Links through :gguf_numerical_builder without package text/tokenizer code.
  // Failure preserves *out; all options/facts are copied and success clears
  // error.
  bool ConfigureNumerical(const GgufBuildOptions &,
                          std::unique_ptr<GgufConfiguration> *out,
                          std::string *error) const;
  // nullptr package prepares numerical data only, independently of tokenizer
  // or chat admission. This package-facing method links :gguf_model_builder.
  // Package preparation uses the existing native tokenizer parser and source
  // GGUF vocabulary, then compiles/probes the selected template with declared
  // helpers under library_root. Inspection requires that resource root, but
  // permits an empty output directory and publishes nothing. All inputs are
  // copied; failure preserves *out, success clears error.
  bool Configure(const GgufBuildOptions &, const GgufPackageOptions *package,
                 std::unique_ptr<GgufConfiguration> *out,
                 std::string *error) const;

private:
  bool ConfigureNumericalImpl(const GgufBuildOptions &, bool serving,
                              std::unique_ptr<GgufConfiguration> *,
                              std::string *) const;
  static bool OpenMembers(const std::vector<std::string> &,
                          std::unique_ptr<GgufModelBuilder> *, std::string *);
  struct Impl;
  explicit GgufModelBuilder(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};
} // namespace hrx::loom_port
#endif
