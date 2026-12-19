// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_TOOLS_MODEL_MODEL_DESCRIPTOR_INTERNAL_H_
#define LOOM_PORT_TOOLS_MODEL_MODEL_DESCRIPTOR_INTERNAL_H_
#include "tools/model/model_descriptor.h"
#include "tools/model/architecture_spec.h"
#include "tools/model/tensor_names.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string_view>
namespace hrx::model::internal {
// Logical structural bounds are separate from selected numerical support.
constexpr uint64_t kDimensionLimit = 1ULL << 30;
uint64_t Product(uint64_t a, uint64_t b);
bool IsAuxiliaryLayerTensor(const ModelDescriptor &, std::string_view name);
struct Loader {
  const GgufCatalog &catalog;
  std::string prefix;
  [[noreturn]] void Fail(const std::string &message) const {
    throw std::runtime_error(message);
  }
  const MetadataRecord *Field(const std::string &key) const {
    return FindMetadata(catalog, prefix + key);
  }
  uint64_t Integer(const MetadataScalar &value, const std::string &key,
                   bool positive = true) const {
    uint64_t n;
    if (auto v = std::get_if<uint64_t>(&value))
      n = *v;
    else if (auto v = std::get_if<int64_t>(&value); v && *v >= 0)
      n = static_cast<uint64_t>(*v);
    else
      Fail("expected integer metadata: " + prefix + key);
    if ((positive && n == 0) || n > kDimensionLimit)
      Fail("invalid/bounded geometry: " + prefix + key);
    return n;
  }
  uint64_t Int(const std::string &key, std::optional<uint64_t> fallback = {},
               bool positive = true) const {
    const auto *f = Field(key);
    if (!f) {
      if (fallback)
        return *fallback;
      Fail("missing required metadata: " + prefix + key);
    }
    if (f->source_type == 9)
      Fail("expected scalar integer metadata: " + prefix + key);
    return Integer(f->scalar, key, positive);
  }
  double Real(const std::string &key, std::optional<double> fallback = {},
              bool positive = true) const {
    const auto *f = Field(key);
    if (!f) {
      if (fallback)
        return *fallback;
      Fail("missing required metadata: " + prefix + key);
    }
    const auto *v = std::get_if<double>(&f->scalar);
    if (f->source_type == 9 || !v || !std::isfinite(*v) ||
        (positive && *v <= 0))
      Fail("expected finite floating metadata: " + prefix + key);
    return *v;
  }
  std::string String(const std::string &key,
                     const std::string &fallback) const {
    const auto *f = Field(key);
    if (!f)
      return fallback;
    const auto *s = std::get_if<std::string>(&f->scalar);
    if (f->source_type != 8 || !s)
      Fail("expected string metadata: " + prefix + key);
    return *s;
  }
  std::vector<uint64_t> Dimensions(const std::string &key, size_t count,
                                   const std::vector<uint64_t> &fallback = {},
                                   bool allow_zero = false) const {
    const auto *f = Field(key);
    if (!f) {
      if (!fallback.empty())
        return fallback;
      Fail("missing required metadata: " + prefix + key);
    }
    if (f->source_type != 9)
      return std::vector<uint64_t>(count, Integer(f->scalar, key, !allow_zero));
    if (f->elements_omitted || f->element_count != count ||
        f->elements.size() != count)
      Fail("wrong array length: " + prefix + key);
    std::vector<uint64_t> out;
    for (const auto &v : f->elements)
      out.push_back(Integer(v, key, !allow_zero));
    return out;
  }
  const TensorRecord *TensorShape(const std::string &name,
                                  std::initializer_list<uint64_t> shape,
                                  bool optional = false) const {
    const auto *t = FindTensor(catalog, name);
    if (!t) {
      if (optional)
        return nullptr;
      Fail("missing required tensor: " + name);
    }
    std::array<int64_t, 4> expected{1, 1, 1, 1};
    size_t i = 0;
    for (auto extent : shape) {
      if (extent > uint64_t(INT64_MAX))
        Fail("tensor geometry overflow: " + name);
      expected[i++] = extent;
    }
    if (t->normalized_extents != expected)
      Fail("tensor logical shape mismatch: " + name);
    return t;
  }
  void Bind(const ModelDescriptor &model, std::vector<TensorBinding> &out,
            const std::string &role, std::initializer_list<uint64_t> shape,
            std::optional<uint32_t> layer = std::nullopt,
            bool optional = false) const {
    std::string name;
    if (!ExpectedTensorName(model, role, layer, &name))
      Fail("unsupported tensor role/scope: " + role);
    if (const auto *t = TensorShape(name, shape, optional))
      out.push_back({role, *t});
  }
  // Standalone semantic roles supply names without joining public selection.
  void BindNamed(std::vector<TensorBinding> &out, const std::string &role,
                 const std::string &name, std::initializer_list<uint64_t> shape,
                 std::initializer_list<uint32_t> tags) const {
    uint64_t rows = 1;
    size_t i = 0;
    for (const auto n : shape) {
      if (!n || n > kDimensionLimit)
        Fail("invalid tensor shape: " + name);
      if (i++)
        rows = Product(rows, n);
    }
    const auto *t = TensorShape(name, shape);
    if (t->rank != shape.size() ||
        std::find(tags.begin(), tags.end(), t->storage_type) == tags.end())
      Fail("unsupported tensor rank or storage for role: " + name);
    uint64_t bytes = 0;
    if (!EncodedTensorByteSize(t->storage_type, *shape.begin(), rows, &bytes) ||
        bytes != t->byte_size)
      Fail("tensor encoded extent mismatch: " + name);
    out.push_back({role, *t});
  }
  void Unsupported(const std::string &key) const {
    if (Field(key))
      Fail("unsupported architecture feature: " + prefix + key);
  }
  void BindExpert(const ModelDescriptor &model, std::vector<TensorBinding> &out,
                  const std::string &role, uint64_t input, uint64_t output,
                  uint64_t experts, uint32_t layer) const {
    Bind(model, out, role, {input, output, experts}, layer);
    if (out.back().tensor.rank != 3)
      Fail("expert tensor requires rank3: " + out.back().tensor.name);
  }
};

uint64_t Product(uint64_t a, uint64_t b);
enum class DecoderCausality { kCausal, kNoncausal };
void ReadDecoderDimensions(const Loader &, ModelDescriptor &,
                           bool allow_zero_kv = false,
                           bool allow_auxiliary_tail = false,
                           DecoderCausality = DecoderCausality::kCausal,
                           bool allow_unequal_head_widths = false,
                           bool allow_attention_scale = false);
void ReadDecoderGeometry(const Loader &, ModelDescriptor &,
                         bool allow_zero_kv = false,
                         bool allow_auxiliary_tail = false,
                         const char *ffn_key = "feed_forward_length",
                         bool allow_unequal_head_widths = false,
                         DecoderCausality = DecoderCausality::kCausal,
                         bool allow_attention_scale = false,
                         bool allow_zero_ffn = false);
void ReadRope(const Loader &, ModelDescriptor &, double base,
              bool xdrope = false);
void ReadModelDimensions(const Loader &, ModelDescriptor &);
void ReadDecoderShape(const Loader &, ModelDescriptor &,
                      bool allow_zero_kv = false, uint64_t auxiliary = 0,
                      const char *ffn_key = "feed_forward_length",
                      bool allow_unequal_head_widths = false,
                      bool allow_zero_ffn = false);
void ReadDecisionFacts(const Loader &, ModelDescriptor &);
void ReadLoopFacts(const Loader &, ModelDescriptor &);
void ReadLegacyInklingLoop(const Loader &, ModelDescriptor &);
const char *LoopTensorSuffix(std::string_view, bool, bool legacy = false);
void BindGlobals(const Loader &, ModelDescriptor &,
                 uint64_t physical_vocab = 0);
void BindFeedForward(const Loader &, const ModelDescriptor &,
                     LayerDescriptor &);
const char *RoutedExpertWeightSuffix(std::string_view role);
void BindRoutedExpertWeights(const Loader &, const ModelDescriptor &,
                             const RoutedExpertsDescriptor &,
                             LayerDescriptor &);
void BindAttention(const Loader &, const ModelDescriptor &, LayerDescriptor &,
                   uint64_t query_width, bool alias_value = false,
                   bool optional_kv = false, bool optional_value = false);
void BindHeadNorms(const Loader &, const ModelDescriptor &, LayerDescriptor &,
                   bool optional_key = false);
void RejectHeadNorms(const Loader &, std::string_view architecture);
const char *HeadNormTensorSuffix(std::string_view role);
const char *OrdinaryTensorSuffix(std::string_view role, bool is_layer);
const char *DecoderTensorSuffix(std::string_view role, bool is_layer,
                                AttentionSpec,
                                const ArchitectureSpec * = nullptr);
void BindDecoderAttentionLayers(const Loader &, ModelDescriptor &,
                                AttentionSpec,
                                const ArchitectureSpec * = nullptr);
void ReadArchitecture(const Loader &, ModelDescriptor &,
                      const ArchitectureSpec &,
                      DecoderCausality = DecoderCausality::kCausal);
void ReadDecoderExpertsForArchitecture(const Loader &, ModelDescriptor &,
                                       const ArchitectureSpec &);

void BindDecoderExperts(const Loader &, const ModelDescriptor &,
                        const ArchitectureSpec &, LayerDescriptor &);

void ReadVisionLanguageTextFacts(const Loader &, ModelDescriptor &,
                                 bool interleaved);
const char *PaddedTensorSuffix(std::string_view, bool);
const char *GatedDeltaTensorSuffix(std::string_view, bool);
const char *Mamba2TensorSuffix(std::string_view, bool);
void ReadPaddedDecoderFacts(const Loader &, ModelDescriptor &);
void BindPaddedDecoderGlobals(const Loader &, ModelDescriptor &);
void BindPaddedDecoderLayer(const Loader &, const ModelDescriptor &,
                            LayerDescriptor &);
void ReadGatedDeltaFacts(const Loader &, ModelDescriptor &, bool);
void BindGatedDeltaLayer(const Loader &, const ModelDescriptor &,
                         LayerDescriptor &, bool);
void ReadMistral5(const Loader &, ModelDescriptor &, const ArchitectureSpec &);
void ReadNemotronH(const Loader &, ModelDescriptor &, const ArchitectureSpec &);
} // namespace hrx::model::internal
#endif
