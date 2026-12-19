// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_CONFIGURATION_INTERNAL_H_
#define LOOM_PORT_LIB_LOOM_PORT_CONFIGURATION_INTERNAL_H_
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/architectures/geometry.h"
#include "tools/model/dflash_descriptor.h"
#include "tools/model/tensor_names.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>
namespace hrx::loom_port::internal {
inline bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
inline constexpr uint64_t kCachePageSize = 64;
// qwen38_kv_position assumes physical page IDs in [0, 65535].
inline constexpr uint64_t kPagedCacheContextLimit = 65536 * kCachePageSize;

inline bool ValidateContextCapacity(const model::ModelDescriptor &model,
                                    const ConfigurationSettings &settings,
                                    uint64_t token_limit, uint64_t kernel_limit,
                                    uint64_t context_alignment,
                                    std::string *error) {
  const auto limit = model.training_context
                         ? std::min(kernel_limit, model.training_context)
                         : kernel_limit;
  if (settings.token_capacity && settings.token_capacity <= token_limit &&
      settings.context_capacity >= settings.token_capacity &&
      settings.context_capacity <= limit &&
      settings.context_capacity % context_alignment == 0)
    return true;
  if (error) {
    std::ostringstream message;
    message << "unsupported configuration token/context capacities for "
            << model.family << ": requested token=" << settings.token_capacity
            << ", context=" << settings.context_capacity
            << "; allowed token=1.." << token_limit << ", context=1.." << limit
            << " with context >= token";
    if (context_alignment > 1)
      message << " and context aligned to " << context_alignment << " tokens";
    message << " (kernel maximum " << kernel_limit;
    if (model.training_context)
      message << ", training context " << model.training_context;
    message << ")";
    *error = message.str();
  }
  return false;
}
inline const model::TensorRecord *
Role(const std::vector<model::TensorBinding> &items, const std::string &role) {
  const model::TensorRecord *found = nullptr;
  for (const auto &item : items)
    if (item.role == role) {
      if (found)
        return nullptr;
      found = &item.tensor;
    }
  return found;
}
inline bool SameTensor(const model::TensorRecord &a,
                       const model::TensorRecord &b) {
  return a.name == b.name && a.rank == b.rank &&
         a.normalized_extents == b.normalized_extents &&
         a.storage_type == b.storage_type &&
         a.absolute_offset == b.absolute_offset && a.byte_size == b.byte_size &&
         a.source_member == b.source_member &&
         a.source_asset == b.source_asset &&
         a.source_header_sha256 == b.source_header_sha256;
}
// Keep source checkpoint ranges separate from native origins. Restrict both
// metadata and derived geometry to the native signed index/offset domain.
inline bool PositiveF32(double value) {
  return std::isfinite(value) && std::isfinite(float(value)) &&
         float(value) > 0;
}
struct CanonicalProjectionFacts {
  uint32_t storage_tag;
  uint64_t weight_bytes, input_width, output_width;
};
struct OrdinaryEmbeddingFacts {
  uint32_t storage_tag;
  uint64_t weight_bytes, hidden_size, vocabulary_size;
};
inline bool CheckEncodedExtent(const model::TensorRecord &tensor,
                               uint64_t input, uint64_t output,
                               std::string *error) {
  uint64_t bytes;
  if (!model::EncodedTensorByteSize(tensor.storage_type, input, output,
                                    &bytes) ||
      bytes > uint64_t(INT64_MAX))
    return Fail(error, "invalid encoded tensor extent: " + tensor.name);
  if (bytes != tensor.byte_size)
    return Fail(error, "invalid encoded tensor byte range: " + tensor.name);
  return true;
}
inline constexpr uint64_t kWideKQuantProjectionWidth = 36864;

inline bool CheckCanonicalProjection(const model::TensorRecord &tensor,
                                     uint64_t input, uint64_t output,
                                     CanonicalProjectionFacts *facts,
                                     std::string *error) {
  uint64_t block = 0, maximum = 0;
  switch (tensor.storage_type) {
  case 0:
  case 1:
  case 30:
    block = 1;
    maximum = 32768;
    break;
  case 10:
  case 11:
  case 13:
  case 16:
  case 17:
  case 18:
  case 19:
  case 29:
  case 21:
  case 22:
  case 23:
    block = 256;
    maximum = 32768;
    break;
  case 12:
  case 14:
    block = 256;
    maximum = kWideKQuantProjectionWidth;
    break;
  case 2:
  case 3:
  case 20:
  case 41:
  case 42:
    block = 128;
    maximum = 32768;
    break;
  case 6:
  case 7:
  case 8:
    block = 32;
    maximum = 32768;
    break;
  default:
    return Fail(error,
                "unsupported canonical projection encoding: " + tensor.name);
  }
  const uint64_t output_limit =
      tensor.storage_type == 1 || tensor.storage_type == 30 ||
              tensor.storage_type == 8 || tensor.storage_type == 14
          ? 262208
          : 262144;
  if (!facts || (tensor.storage_type == 0 && output > 32768) || input < block ||
      ((tensor.storage_type == 6 || tensor.storage_type == 7 ||
        tensor.storage_type == 8) &&
       input < 128) ||
      input > maximum || input % block || !output || output > output_limit)
    return Fail(error,
                "unsupported canonical projection geometry: " + tensor.name);
  if (!CheckEncodedExtent(tensor, input, output, error))
    return false;
  *facts = {tensor.storage_type, tensor.byte_size, input, output};
  return true;
}
inline bool CheckOrdinaryEmbedding(const model::TensorRecord &tensor,
                                   uint64_t hidden, uint64_t vocabulary,
                                   OrdinaryEmbeddingFacts *facts,
                                   std::string *error) {
  const uint64_t block =
      (tensor.storage_type == 1 || tensor.storage_type == 30) ? 1
      : (tensor.storage_type == 2 || tensor.storage_type == 6 ||
         tensor.storage_type == 7 || tensor.storage_type == 8 ||
         tensor.storage_type == 20 || tensor.storage_type == 39)
          ? 32
      : tensor.storage_type == 42 ? 64
      : tensor.storage_type == 41 ? 128
                                  : 256;
  const uint64_t vocabulary_limit = tensor.storage_type == 8 ||
                                            tensor.storage_type == 14 ||
                                            tensor.storage_type == 30
                                        ? 262208
                                        : 262144;
  if (!facts ||
      (tensor.storage_type != 1 && tensor.storage_type != 2 &&
       tensor.storage_type != 6 && tensor.storage_type != 7 &&
       tensor.storage_type != 8 && tensor.storage_type != 11 &&
       tensor.storage_type != 12 && tensor.storage_type != 13 &&
       tensor.storage_type != 14 && tensor.storage_type != 20 &&
       tensor.storage_type != 21 && tensor.storage_type != 22 &&
       tensor.storage_type != 23 && tensor.storage_type != 30 &&
       tensor.storage_type != 39 && tensor.storage_type != 41 &&
       tensor.storage_type != 42) ||
      (tensor.storage_type == 30 && hidden % 32) ||
      hidden < (tensor.storage_type == 1 || tensor.storage_type == 30
                    ? 32
                    : block) ||
      hidden > 32768 || hidden % block || !vocabulary ||
      vocabulary > vocabulary_limit)
    return Fail(error, "unsupported ordinary embedding geometry or encoding: " +
                           tensor.name);
  if (!CheckEncodedExtent(tensor, hidden, vocabulary, error))
    return false;
  *facts = {tensor.storage_type, tensor.byte_size, hidden, vocabulary};
  return true;
}
struct LayerRotaryFacts {
  uint64_t window, width;
  float log_step;
};
struct Producer {
  Producer() = default;
  explicit Producer(const ConfigurationSettings &s)
      : runtime_pool_keys(s.runtime_pool_keys),
        resolved_model_(s.resolved_model_), dflash_(s.dflash) {}
  std::vector<std::string> runtime_pool_keys;
  static constexpr uint64_t kDefaultPoolCapacityLimit = 1u << 22;
  static constexpr uint64_t kWidePoolCapacityLimit = 1u << 23;
  uint64_t pool_capacity_limit = kDefaultPoolCapacityLimit;

private:
  const model::ModelDescriptor *resolved_model_ = nullptr;
  const model::DFlashDescriptor *dflash_ = nullptr;

public:
  ConfigurationFacts facts;
  std::map<std::string, model::TensorRecord> identities;
  std::ostringstream text;
  const model::ModelDescriptor *model = nullptr;
  std::string asset;
  std::string *error;
  std::map<uint32_t, uint64_t> projection_widths;
  uint64_t packed_input_width = 0;
  void Projection(const model::TensorRecord &tensor, uint64_t input,
                  uint64_t output) {
    Projection(tensor.storage_type, input, output);
  }
  void Projection(uint32_t tag, uint64_t input, uint64_t output) {
    projection_widths[tag] = std::max(projection_widths[tag], output);
    packed_input_width = std::max(packed_input_width, input);
  }
  void ProjectionCapacities() {
    if (dflash_) {
      const auto add_matrices = [&](const auto &bindings) {
        for (const auto &binding : bindings) {
          const auto &tensor = binding.tensor;
          if (tensor.rank == 2)
            Projection(tensor, tensor.normalized_extents[0],
                       tensor.normalized_extents[1]);
        }
      };
      add_matrices(dflash_->globals);
      for (const auto &layer : dflash_->layers)
        add_matrices(layer.tensors);
    }
    for (const auto &entry : std::vector<std::pair<uint32_t, const char *>>{
             {2, "ggml.linear_q4_0_q8_1_x4."},
             {3, "ggml.linear_q4_1_q8_1_x4."},
             {6, "ggml.linear_q5_0_q8_1_x4."},
             {7, "ggml.linear_q5_1_q8_1_x4."},
             {12, "ggml.linear_q4k_q8_1_x4."},
             {13, "ggml.linear_q5k_q8_1_x4."},
             {14, "ggml.linear_q6k_q8_1_x4."},
             {8, "ggml.linear_q8_0_q8_1_x4."},
             {23, "ggml.linear_iq4_xs_q8_1_x4."},
             {20, "ggml.linear_iq4_nl_q8_1_x4."},
             {41, "ggml.linear_q1_0_q8_1_x4."},
             {21, "ggml.linear_iq3_s_q8_1_x4."},
             {22, "ggml.linear_iq2_s_q8_1_x4."},
             {11, "ggml.linear_q3k_q8_1_x4."}}) {
      // The operation owns format support. This only sizes the reused product
      // from its actual tensor consumers; unused products receive a minimal
      // bound.
      Index(std::string(entry.second) + "token_capacity", 512);
      Index(std::string(entry.second) + "output_capacity",
            std::max<uint64_t>(1, projection_widths[entry.first]));
    }
    Index("ggml.quantize_q8_1_x4.group_capacity",
          std::max<uint64_t>(1, 512 * ((packed_input_width + 127) / 128)));
  }
  void Index(const std::string &name, uint64_t value,
             const char *type = "index") {
    if (name.size() >= 14 &&
        name.compare(name.size() - 14, 14, ".pool_capacity") == 0 &&
        name != "loom_port.serving.pool_capacity")
      facts.attention_pool_keys.push_back(name);
    if (std::find(runtime_pool_keys.begin(), runtime_pool_keys.end(), name) !=
        runtime_pool_keys.end()) {
      facts.runtime_pool_defaults.emplace_back(name, std::to_string(value));
      // Serving preparation checks this domain before binding the late pool.
      // Keep those checked facts available during numerical template selection.
      if (name == "loom_port.attention.pool_capacity")
        text << "config.decl @" << name
             << " : %pool: index where [range(%pool, 0, " << pool_capacity_limit
             << "), multiple_of(%pool, 64)]\n";
      return;
    }
    text << "config.def @" << name << " = " << value << " : " << type << '\n';
  }
  static bool OrdinaryPoolGeometryFits(uint64_t limit, uint64_t layers,
                                       uint64_t planes_per_layer, uint64_t kv,
                                       uint64_t cache_base) {
    // Page IDs fit the i32 map ABI. Keep all plane strides and the full
    // arena extent within signed native offsets.
    uint64_t planes, stride, arena, end;
    return Product(layers, planes_per_layer, &planes) &&
           Product(limit, kv, &stride) && Product(stride, 2, &stride) &&
           Product(planes, stride, &arena) && Sum(cache_base, arena, &end);
  }
  void OrdinaryPreparation(uint64_t hidden, uint64_t layers, uint64_t kv,
                           uint64_t history, uint64_t tokens, uint64_t context,
                           uint64_t pool, uint64_t cache_base,
                           uint64_t map_origin, uint64_t recurrent_origin = 256,
                           uint64_t recurrent_bytes = 4,
                           uint64_t planes_per_layer = 2) {
    facts.pool_geometry_valid = OrdinaryPoolGeometryFits(
        pool_capacity_limit, layers, planes_per_layer, kv, cache_base);
    facts.specialized_decode = tokens > 1;
    Index("loom_port.serving.hidden_size", hidden);
    Index("loom_port.serving.layer_count", layers);
    Index("loom_port.serving.kv_size", kv);
    Index("loom_port.serving.history_capacity", history);
    Index("loom_port.serving.token_capacity", tokens);
    Index("loom_port.serving.cache_capacity", context);
    Index("loom_port.serving.pool_capacity", pool);
    Index("loom_port.serving.max_pool_capacity", pool_capacity_limit);
    Index("loom_port.serving.cache_base", cache_base, "offset");
    Index("loom_port.serving.map_origin", map_origin, "offset");
    Index("loom_port.serving.recurrent_origin", recurrent_origin, "offset");
    Index("loom_port.serving.recurrent_bytes", recurrent_bytes);
  }
  void Real(const std::string &name, float value) {
    text << "config.def @" << name << " = " << std::scientific
         << std::setprecision(std::numeric_limits<float>::max_digits10) << value
         << " : f32\n";
  }
  bool TensorShape(const std::vector<model::TensorBinding> &bindings,
                   const std::string &role,
                   std::initializer_list<uint64_t> dimensions,
                   std::initializer_list<uint32_t> tags,
                   std::optional<uint32_t> layer = std::nullopt) {
    std::string expected_name;
    const bool resolved = model && model == resolved_model_;
    if (!resolved && (!model || !model::ExpectedTensorName(*model, role, layer,
                                                           &expected_name)))
      return Fail(error, "unsupported tensor role/scope: " + role);
    if (resolved && (layer ? *layer >= model->layers.size() ||
                                 model->layers[*layer].index != *layer ||
                                 &bindings != &model->layers[*layer].tensors
                           : &bindings != &model->globals))
      return Fail(error, "unsupported tensor role/scope: " + role);
    const auto *t = Role(bindings, role);
    if (!t)
      return Fail(error, "requires exactly one tensor role: " + role);
    const auto &key = resolved ? t->name : expected_name;
    if (dimensions.size() == 0 || dimensions.size() > 3)
      return Fail(error, "unsupported tensor rank: " + key);
    std::array<int64_t, 4> expected{1, 1, 1, 1};
    size_t dimension = 0;
    for (uint64_t extent : dimensions) {
      if (!extent || extent > uint64_t(INT64_MAX))
        return Fail(error, "overflowing tensor geometry: " + key);
      expected[dimension++] = int64_t(extent);
    }
    if (t->name != key || t->rank != dimensions.size() ||
        t->normalized_extents != expected ||
        (tags.size() &&
         std::find(tags.begin(), tags.end(), t->storage_type) == tags.end()))
      return Fail(error, "unsupported tensor name, shape or encoding: " + key);
    return Parameter(*t, role, layer);
  }
  bool Parameter(const model::TensorRecord &t, const std::string &role,
                 std::optional<uint32_t> layer,
                 const std::string &source = {}) {
    if (!t.rank || t.rank > 4 || t.normalized_extents[0] <= 0)
      return Fail(error, "invalid parameter rank: " + t.name);
    uint64_t rows = 1, bytes = 0, end = 0;
    for (uint32_t i = 1; i < t.rank; ++i)
      if (t.normalized_extents[i] <= 0 ||
          !Product(rows, uint64_t(t.normalized_extents[i]), &rows))
        return Fail(error, "invalid parameter shape: " + t.name);
    if (!model::EncodedTensorByteSize(t.storage_type, t.normalized_extents[0],
                                      rows, &bytes) ||
        bytes > uint64_t(INT64_MAX) || bytes != t.byte_size ||
        !Sum(t.absolute_offset, bytes, &end))
      return Fail(error, "invalid encoded tensor byte range: " + t.name);
    auto [existing, inserted] = identities.emplace(t.name, t);
    if (!inserted && !SameTensor(existing->second, t))
      return Fail(error, "inconsistent aliases for tensor: " + t.name);
    facts.parameters.push_back(
        {role, layer,
         source.empty() ? (t.source_asset.empty() ? asset : t.source_asset)
                        : source,
         t});
    return true;
  }
  bool Finish(ConfigurationFacts *out, std::string *error) {
    facts.source = text.str();
    *out = std::move(facts);
    if (error)
      error->clear();
    return true;
  }
  bool Tensor(const std::vector<model::TensorBinding> &bindings,
              const std::string &role, uint64_t in, uint64_t out,
              std::initializer_list<uint32_t> tags,
              std::optional<uint32_t> layer = std::nullopt,
              uint32_t expected_rank = 0) {
    const auto rank = expected_rank ? expected_rank : (out == 1 ? 1u : 2u);
    if (rank == 1 && out == 1)
      return TensorShape(bindings, role, {in}, tags, layer);
    if (rank == 2)
      return TensorShape(bindings, role, {in, out}, tags, layer);
    return Fail(error, "unsupported rank for tensor role: " + role);
  }
  bool CanonicalProjection(const std::vector<model::TensorBinding> &bindings,
                           const std::string &role, uint64_t input,
                           uint64_t output, std::optional<uint32_t> layer,
                           CanonicalProjectionFacts *result) {
    const auto *tensor = Role(bindings, role);
    CanonicalProjectionFacts checked;
    if (!result || !tensor)
      return Fail(error, "requires exactly one projection role: " + role);
    if (!CheckCanonicalProjection(*tensor, input, output, &checked, error) ||
        !Tensor(bindings, role, input, output, {}, layer, 2))
      return false;
    Projection(*tensor, input, output);
    *result = checked;
    return true;
  }
  bool OrdinaryEmbedding(const std::vector<model::TensorBinding> &bindings,
                         const std::string &role, uint64_t hidden,
                         uint64_t vocabulary, OrdinaryEmbeddingFacts *result) {
    const auto *tensor = Role(bindings, role);
    OrdinaryEmbeddingFacts checked;
    if (!result || !tensor)
      return Fail(error, "requires exactly one embedding role: " + role);
    if (!CheckOrdinaryEmbedding(*tensor, hidden, vocabulary, &checked, error) ||
        !Tensor(bindings, role, hidden, vocabulary, {}, std::nullopt, 2))
      return false;
    *result = checked;
    return true;
  }
  // The family admits nonempty layer facts; this writes only typed constants.
  void LayerRotaryLookup(const std::vector<LayerRotaryFacts> &rows) {
    text
        << "func.def public pure inline @loom_port.config.layer_rotary(%layer: index) -> (index, index, f32) where [range(%layer, 0, "
        << rows.size() - 1 << ")] {\n";
    const auto emit = [&](const std::string &prefix,
                          const LayerRotaryFacts &row, const char *indent) {
      text << indent << "%" << prefix << "w = index.constant " << row.window
           << " : index\n"
           << indent << "%" << prefix << "r = index.constant " << row.width
           << " : index\n"
           << indent << "%" << prefix << "s = scalar.constant "
           << std::scientific
           << std::setprecision(std::numeric_limits<float>::max_digits10)
           << row.log_step << " : f32\n";
    };
    emit("v0_", rows.back(), "  ");
    for (size_t i = 0; i + 1 < rows.size(); ++i) {
      const auto prior = "v" + std::to_string(i) + "_";
      const auto next = "v" + std::to_string(i + 1) + "_";
      const auto current = "c" + std::to_string(i) + "_";
      text << "  %l" << i << " = index.constant " << i << " : index\n"
           << "  %is" << i << " = index.cmp eq, %layer, %l" << i
           << " : index\n  %" << next << "w, %" << next << "r, %" << next
           << "s = scf.if %is" << i << " -> (index, index, f32) {\n";
      emit(current, rows[i], "    ");
      text << "    scf.yield %" << current << "w, %" << current << "r, %"
           << current << "s : index, index, f32\n  } else {\n"
           << "    scf.yield %" << prior << "w, %" << prior << "r, %" << prior
           << "s : index, index, f32\n  }\n";
    }
    const auto last = "v" + std::to_string(rows.size() - 1) + "_";
    text << "  func.return %" << last << "w, %" << last << "r, %" << last
         << "s : index, index, f32\n}\n";
  }
  // Scalar cases contain facts only. The layer range is a caller precondition;
  // the final arm represents the last valid layer rather than a new fallback.
  void Lookup(const std::string &name,
              const std::vector<std::vector<uint64_t>> &rows) {
    const auto width = rows.front().size();
    std::string types;
    for (size_t j = 0; j < width; ++j)
      types += (j ? ", index" : "index");
    text << "func.def public pure inline @" << name << "(%layer: index) -> ("
         << types << ") where [range(%layer, 0, " << rows.size() - 1
         << ")] {\n";
    for (size_t j = 0; j < width; ++j)
      text << "  %v0_" << j << " = index.constant " << rows.back()[j]
           << " : index\n";
    size_t version = 0;
    for (size_t i = 0; i + 1 < rows.size(); ++i) {
      text << "  %l" << i << " = index.constant " << i << " : index\n"
           << "  %is" << i << " = index.cmp eq, %layer, %l" << i
           << " : index\n  ";
      for (size_t j = 0; j < width; ++j)
        text << (j ? ", " : "") << "%v" << version + 1 << "_" << j;
      text << " = scf.if %is" << i << " -> (" << types << ") {\n";
      for (size_t j = 0; j < width; ++j)
        text << "    %c" << i << "_" << j << " = index.constant " << rows[i][j]
             << " : index\n";
      text << "    scf.yield ";
      for (size_t j = 0; j < width; ++j)
        text << (j ? ", " : "") << "%c" << i << "_" << j;
      text << " : " << types << "\n  } else {\n    scf.yield ";
      for (size_t j = 0; j < width; ++j)
        text << (j ? ", " : "") << "%v" << version << "_" << j;
      text << " : " << types << "\n  }\n";
      ++version;
    }
    text << "  func.return ";
    for (size_t j = 0; j < width; ++j)
      text << (j ? ", " : "") << "%v" << version << "_" << j;
    text << " : " << types << "\n}\n";
  }
  // Keep a layer table as one multi-result lookup so a constant layer can
  // forward its entire row before expanding the surrounding command templates.
  void KeyedLayerLookup(const std::string &name,
                        const std::vector<std::vector<uint64_t>> &rows) {
    const auto width = rows.front().size();
    const auto write_types = [&](size_t count) {
      for (size_t i = 0; i < count; ++i)
        text << (i ? ", index" : "index");
    };
    text << "func.def public pure inline @" << name << "(%layer: index) -> (";
    write_types(width);
    text << ") where [range(%layer, 0, " << rows.size() - 1 << ")] {\n";

    std::map<uint64_t, size_t> literals;
    const auto literal = [&](uint64_t value) {
      const auto [it, inserted] = literals.try_emplace(value, literals.size());
      const std::string ref = "%k" + std::to_string(it->second);
      if (inserted)
        text << "  " << ref << " = index.constant " << value << " : index\n";
      return ref;
    };
    const auto &fallback = rows.back();
    std::vector<size_t> varying;
    std::vector<std::string> results(width);
    for (size_t column = 0; column < width; ++column) {
      bool constant = true;
      bool identity = true;
      for (size_t layer = 0; layer < rows.size(); ++layer) {
        constant &= rows[layer][column] == fallback[column];
        identity &= rows[layer][column] == layer;
      }
      if (constant) {
        results[column] = literal(fallback[column]);
      } else if (identity) {
        // The declared input range covers exactly these identity rows.
        results[column] = "%layer";
      } else {
        results[column] = "%r" + std::to_string(column);
        varying.push_back(column);
      }
    }
    const auto write_list = [&](const std::vector<std::string> &values) {
      for (size_t i = 0; i < values.size(); ++i)
        text << (i ? ", " : "") << values[i];
    };
    if (!varying.empty()) {
      std::vector<std::string> lookup_results;
      std::vector<std::vector<std::string>> alternatives(rows.size());
      for (const auto column : varying)
        lookup_results.push_back(results[column]);
      for (size_t layer = 0; layer < rows.size(); ++layer)
        for (const auto column : varying)
          alternatives[layer].push_back(literal(rows[layer][column]));

      text << "  ";
      write_list(lookup_results);
      text << " = scf.lookup %layer {\n";
      bool first = true;
      for (size_t layer = 0; layer + 1 < rows.size(); ++layer) {
        if (alternatives[layer] == alternatives.back())
          continue;
        text << (first ? "" : ",\n") << "    " << layer << " = (";
        write_list(alternatives[layer]);
        text << ")";
        first = false;
      }
      text << "\n  } default(";
      write_list(alternatives.back());
      text << ") : ";
      write_types(varying.size());
      text << "\n";
    }
    text << "  func.return ";
    write_list(results);
    text << " : ";
    write_types(width);
    text << "\n}\n";
  }
};
} // namespace hrx::loom_port::internal
#endif
