// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/architectures/ordinary_decoder.h"

#include <map>

namespace hrx::loom_port::internal {
namespace {

// The descriptor has already assigned semantic roles to physical names.
// Keep checkpoint spellings out of the numerical graph.
bool BindWeights(Producer &p, const model::ModelDescriptor &m) {
  std::map<std::string, std::vector<std::vector<uint64_t>>> shapes;
  for (const auto &layer : m.layers) {
    for (const auto &[role, tensor] : layer.tensors) {
      if (!p.Parameter(tensor, role, layer.index))
        return false;
      if (tensor.normalized_extents[1] > 1 &&
          tensor.normalized_extents[2] == 1 &&
          role != "mixer_retention_matrix" && role != "ffn_retention_matrix" &&
          role.find("convolution") == std::string::npos)
        p.Projection(tensor, tensor.normalized_extents[0],
                     tensor.normalized_extents[1]);
      auto &rows = shapes[role];
      if (rows.empty()) {
        rows.resize(m.layers.size(), {0, 0});
        p.text << "template.decl @mistral5.weight." << role
               << "(%layer: index, %parameters: buffer) -> (buffer)\n";
      }
      rows[layer.index] = {tensor.storage_type, tensor.byte_size};

      p.text
          << "template.def<@mistral5.weight." << role << "> @mistral5.bind."
          << role << '_' << layer.index
          << "(%layer: index, %parameters: buffer) -> (buffer) where [eq(%layer, "
          << layer.index << ")] {\n"
          << "  %value = command.parameter %parameters, \"" << tensor.name
          << "\" : view<" << tensor.byte_size << "xi8>\n"
          << "  %binding = command.parameter.base %value : view<"
          << tensor.byte_size << "xi8> -> buffer\n"
          << "  template.return %binding : buffer\n}\n";
    }
  }
  for (const auto &[role, rows] : shapes)
    p.KeyedLayerLookup("mistral5.shape." + role, rows);

  const auto *read = Role(m.globals, "residual_readout");
  if (!read || !p.Parameter(*read, "residual_readout", std::nullopt))
    return false;
  p.text
      << "template.decl @mistral5.final_read(%parameters: buffer) -> (buffer)\n"
         "template.def<@mistral5.final_read> @mistral5.bind.final_read"
         "(%parameters: buffer) -> (buffer) {\n"
      << "  %value = command.parameter %parameters, \"" << read->name
      << "\" : view<3xf32>\n"
         "  %binding = command.parameter.base %value : view<3xf32> -> buffer\n"
         "  template.return %binding : buffer\n}\n";
  return true;
}

uint64_t AlignState(uint64_t size) { return (size + 255) / 256 * 256; }

} // namespace

bool EmitMistral5Facts(Producer &p, const model::ModelDescriptor &m,
                       const ConfigurationSettings &settings,
                       const model::ArchitectureSpec &spec) {
  if (!m.mistral5 || !m.ssm || !m.routed_experts || m.layers.size() != 40 ||
      m.embedding_width != 3072 || m.ssm->key_heads != 24 ||
      m.ssm->value_heads != 24 || m.ssm->convolution_kernel != 4 ||
      m.mistral5->gdp_key_width != 128 || m.mistral5->gdp_value_width != 64 ||
      m.mistral5->gdp_updates != 3 || m.key_head_width != 256 ||
      m.value_head_width != 256 || settings.token_capacity > 512 ||
      settings.context_capacity > spec.context_limit)
    return Fail(p.error, "unsupported Mistral 5 trunk geometry");
  const auto *embedding_tensor = Role(m.globals, "token_embedding");
  const auto *head = Role(m.globals, "output");
  const auto *norm = Role(m.globals, "output_norm");
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts head_projection;
  if (!embedding_tensor || !head || !norm)
    return Fail(p.error, "missing Mistral 5 embedding, head or output norm");
  if (!CheckOrdinaryEmbedding(*embedding_tensor, m.embedding_width,
                              m.vocabulary_size, &embedding, p.error) ||
      !CheckCanonicalProjection(*head, m.embedding_width, m.vocabulary_size,
                                &head_projection, p.error) ||
      !p.Parameter(*embedding_tensor, "token_embedding", std::nullopt) ||
      !p.Parameter(*head, "output", std::nullopt) ||
      !p.Parameter(*norm, "output_norm", std::nullopt))
    return false;
  p.Projection(*head, m.embedding_width, m.vocabulary_size);
  if (!BindWeights(p, m))
    return false;

  const auto &facts = *m.mistral5;
  const auto &ssm = *m.ssm;
  const auto q = ssm.key_heads * facts.gdp_key_width;
  const auto k = q * facts.gdp_updates;
  const auto v = ssm.inner_width * facts.gdp_updates;
  const auto layer_bytes = AlignState(4 * ssm.recurrent_state_elements) +
                           AlignState(6 * q) + AlignState(6 * k) +
                           AlignState(6 * v);
  std::vector<std::vector<uint64_t>> routes;
  uint64_t recurrent = 0, sparse = 0;
  for (const auto &layer : m.layers) {
    const bool gdp = layer.kind == model::LayerKind::kGatedDeltaProduct;
    const auto ffn = facts.physical_blocks[layer.index].ffn_kind;
    const auto *keep = Role(layer.tensors, "mixer_retention_matrix");
    const auto *ffn_keep = Role(layer.tensors, "ffn_retention_matrix");
    const auto mode = [](const auto *tensor) {
      return tensor ? (tensor->storage_type == 1 ? 2 : 1) : 0;
    };
    routes.push_back({gdp, gdp ? recurrent++ : sparse++,
                      static_cast<uint64_t>(ffn), uint64_t(mode(keep)),
                      uint64_t(mode(ffn_keep))});
  }
  if (recurrent != 32 || sparse != 8)
    return Fail(p.error, "unsupported Mistral 5 mixer schedule");

  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(settings.token_capacity, settings.context_capacity,
                             &layout, p.error))
    return false;
  // Shared preparation keeps row history and progress records below
  // layout.cache_base. Recurrent state shares that private arena, so place it
  // after the complete preparation header rather than at the legacy offset.
  const uint64_t recurrent_origin = AlignState(layout.cache_base);
  const auto recurrent_bytes = recurrent * layer_bytes;
  const auto cache_base = recurrent_origin + recurrent_bytes;
  // The sparse cache kernels consume the full 17-bit physical page map.
  constexpr uint64_t kPlanesPerLayer = 3;
  const uint64_t kv_width = m.key_head_width;
  if (Producer::OrdinaryPoolGeometryFits(Producer::kWidePoolCapacityLimit,
                                         sparse, kPlanesPerLayer, kv_width,
                                         cache_base))
    p.pool_capacity_limit = Producer::kWidePoolCapacityLimit;
  EmitDecoderRootFacts(p, m, settings, spec, embedding);
  EmitDecoderStateFacts(p, m, settings, layout, sparse, kv_width, cache_base,
                        recurrent_origin, recurrent_bytes, 0, kPlanesPerLayer);
  p.KeyedLayerLookup("mistral5.layer", routes);
  p.Index("mistral5.layer_state_bytes", layer_bytes, "offset");
  p.Index("mistral5.split_convolution",
          facts.storage_layout == model::Mistral5StorageLayout::kExpandedDense);
  // The vector-retention GGUF stores ssm_a as -exp(A_log).
  p.Index("mistral5.gdp_baked_decay",
          facts.storage_layout ==
              model::Mistral5StorageLayout::kFusedVectorRetention);
  p.Index("mistral5.baked_residual",
          facts.storage_layout ==
              model::Mistral5StorageLayout::kFusedMatrixRetention);
  return true;
}

} // namespace hrx::loom_port::internal
