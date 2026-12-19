// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/dflash_descriptor.h"
#include "lib/loom_port/architectures/qwen4exp.h"
#include "lib/loom_port/configuration_internal.h"
#include "lib/loom_port/architectures/ordinary_decoder.h"
#include <set>

namespace hrx::loom_port {
bool EmitQwen4ExpConfiguration(const model::ModelDescriptor &m,
                               const std::string &asset,
                               const ConfigurationSettings &settings,
                               ConfigurationFacts *out, std::string *error) {
  using namespace internal;
  if (!out || !error || asset.empty() || m.family != "qwen4exp" ||
      !m.qwen4exp || !m.ssm || !m.routed_experts || m.layers.empty())
    return Fail(error, "Qwen4Exp requires admitted source facts");
  // QSA selection admits at most 65536 candidates compressed by four.
  constexpr uint64_t qsa_context_limit = 4 * 65536;
  if (!m.training_context)
    return Fail(error, "Qwen4Exp requires a positive training context");
  if (!ValidateContextCapacity(m, settings, kQwen4ExpMaxPrefillCapacity,
                               qsa_context_limit, kCachePageSize, error))
    return false;
  const auto &f = *m.qwen4exp;
  const auto &s = *m.ssm;
  const auto &e = *m.routed_experts;
  const auto width = m.embedding_width;
  if ((width != 2048 && width != 2560) || m.layers.size() % 4 ||
      f.residual_streams != 4 || f.hyperconnection_rank != width / 8 ||
      m.key_head_width != 256 || m.value_head_width != 256 ||
      m.rope.width != 64 || m.rope.base != 10000000 ||
      m.rope.sections != std::array<uint64_t, 4>{11, 11, 10, 0} ||
      float(m.rms_epsilon) != 1e-6f || f.indexer_heads != 4 ||
      f.indexer_key_width != 128 || f.indexer_top_k != 2048 ||
      s.key_heads != 16 || s.state_width != 128 ||
      s.inner_width != s.value_heads * s.state_width ||
      (s.value_heads != 32 && s.value_heads != 48) ||
      s.convolution_kernel != 4 ||
      (e.expert_count != 256 && e.expert_count != 512) ||
      e.experts_per_token != (e.expert_count == 256 ? 8 : 10) ||
      e.feed_forward_width != width / 4 ||
      e.shared_feed_forward_width != e.feed_forward_width ||
      f.ple_layers != std::vector<uint64_t>{1} || f.ple_ngram != 3 ||
      f.ple_heads_per_ngram != 8 || f.ple_width != width / 16 ||
      f.ple_convolution != 4 || f.logical_vocabulary_size < 256 ||
      f.logical_vocabulary_size > 248320)
    return Fail(error, "unsupported ordinary Qwen4Exp numerical geometry");
  if (!f.logical_vocabulary_size ||
      f.logical_vocabulary_size > m.vocabulary_size ||
      m.layers.size() > m.stored_layer_count ||
      m.stored_layer_count - m.layers.size() > 1 ||
      f.compression_ratios.size() != m.layers.size() || !f.residual_streams ||
      !f.hyperconnection_rank || !PositiveF32(m.rms_epsilon))
    return Fail(error, "invalid Qwen4Exp vocabulary or geometry");
  if (!settings.weight_members.empty()) {
    std::set<std::string> aliases;
    for (const auto &a : settings.weight_members)
      if (a.empty() || !aliases.insert(a).second)
        return Fail(error, "invalid split source aliases");
    if (settings.weight_members.front() != asset)
      return Fail(error, "split primary alias mismatch");
  }
  Producer p(settings);
  p.asset = asset;
  p.error = error;
  std::set<std::string> names;
  // A storage spelling absent from every layer still has a zero-size table.
  std::set<std::string> roles{"hc_attn_down",
                              "hc_attn_inject",
                              "hc_attn_down_inject",
                              "hc_ffn_down",
                              "hc_ffn_inject",
                              "hc_ffn_down_inject",
                              "recurrent_qkv",
                              "recurrent_gate",
                              "recurrent_qkv_gate",
                              "alpha",
                              "beta",
                              "beta_alpha",
                              "nextn_projection",
                              "nextn_embedding_norm",
                              "nextn_head_down",
                              "nextn_head_norm",
                              "nextn_head_up",
                              "nextn_hidden_norm"};
  uint64_t members = 1;
  uint64_t backbone_bytes = 0;
  auto bind = [&](const std::vector<model::TensorBinding> &bindings,
                  std::optional<uint32_t> layer) {
    std::set<std::string> local;
    for (const auto &b : bindings) {
      const auto &t = b.tensor;
      if (b.role.empty() ||
          !std::all_of(b.role.begin(), b.role.end(),
                       [](char c) {
                         return (c >= 'a' && c <= 'z') ||
                                (c >= 'A' && c <= 'Z') ||
                                (c >= '0' && c <= '9') || c == '_';
                       }) ||
          !local.insert(b.role).second || !names.insert(t.name).second)
        return Fail(error, "invalid/duplicate parameter identity");
      const auto count =
          settings.weight_members.empty() ? 1 : settings.weight_members.size();
      if (t.source_member >= count)
        return Fail(error, "missing explicit split member alias");
      members = std::max(members, uint64_t(t.source_member) + 1);
      const auto &source = settings.weight_members.empty()
                               ? asset
                               : settings.weight_members[t.source_member];
      if (b.role != "ple_embedding") {
        uint64_t rounded_bytes = 0;
        if (!Sum(t.byte_size, 255, &rounded_bytes) ||
            !Sum(backbone_bytes, rounded_bytes & ~uint64_t{255},
                 &backbone_bytes))
          return Fail(error, "Qwen4Exp backbone byte extent overflow");
      }
      if (!p.Parameter(t, b.role, layer, source))
        return false;
      if (layer)
        roles.insert(b.role);
    }
    return true;
  };
  if (!bind(m.globals, {}))
    return false;
  const auto *ple_embedding = Role(m.globals, "ple_embedding");
  if (!ple_embedding ||
      (ple_embedding->storage_type != 2 && ple_embedding->storage_type != 6 &&
       ple_embedding->storage_type != 7 && ple_embedding->storage_type != 8 &&
       ple_embedding->storage_type != 20 && ple_embedding->storage_type != 42))
    return Fail(error, "invalid Qwen4Exp PLE embedding storage");
  const auto *ple_conv =
      Role(m.layers[f.ple_layers.front()].tensors, "ple_convolution");
  if (!ple_conv ||
      (ple_conv->storage_type != 0 && ple_conv->storage_type != 1 &&
       ple_conv->storage_type != 30))
    return Fail(error, "invalid Qwen4Exp PLE convolution storage");
  uint64_t expected = 6, attention_layers = 0, recurrent_layers = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool sparse = f.compression_ratios[i] != 0;
    if (sparse != (i % 4 == 3) ||
        f.compression_ratios[i] != (sparse ? 4u : 0u) ||
        (sparse &&
         (l.query_heads != (width == 2048 ? 16 : 24) || l.kv_heads != 2)) ||
        l.index != i ||
        l.kind != (sparse ? model::LayerKind::kAttention
                          : model::LayerKind::kGatedDeltaNet))
      return Fail(error, "invalid Qwen4Exp layer order");
    expected += 16 + (sparse ? 10 : 9);
    for (const auto *role : {"hc_attn_down_inject", "hc_ffn_down_inject",
                             "recurrent_qkv_gate", "beta_alpha"})
      if (Role(l.tensors, role))
        --expected;
    if (sparse)
      ++attention_layers;
    else
      ++recurrent_layers;
    if (std::binary_search(f.ple_layers.begin(), f.ple_layers.end(), i))
      expected += 6;
    if (!bind(l.tensors, uint32_t(i)))
      return false;
  }
  if (f.next_token_predictor) {
    const auto &l = *f.next_token_predictor;
    if (l.index != m.layers.size() || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != 0 || l.recurrent_ordinal ||
        !bind(l.tensors, l.index))
      return Fail(error, "invalid Qwen4Exp next-token predictor");
    expected += l.tensors.size();
  }
  if (p.facts.parameters.size() != expected ||
      (!settings.weight_members.empty() &&
       members != settings.weight_members.size()))
    return Fail(error, "incomplete parameter or split binding list");
  const auto prefix = std::string("qwen4exp.model.");
  // Keep component histories separate; QSA owns its index tail inside its
  // section, whereas GDN and PLE share the recurrent root. Byte quantities use
  // i64 configuration, since the admitted maximum cache exceeds index range.
  const uint64_t gdn_layer_bytes =
      s.value_heads * s.state_width * s.state_width * 4 +
      (s.convolution_kernel - 1) * (2 * s.key_heads + s.value_heads) *
          s.state_width * 2;
  const uint64_t ple_token_origin = recurrent_layers * gdn_layer_bytes;
  const uint64_t ple_conv_origin = ple_token_origin + 256;
  const uint64_t recurrent_bytes =
      ple_conv_origin + 9 * f.residual_streams * m.embedding_width * 2;
  uint64_t qsa_layer_bytes = 0, qsa_bytes = 0, qsa_origin = 0,
           tokens_origin = 0, progress_origin = 0, row_stride = 0;
  const uint64_t qsa_token_bytes =
      2 * 2 * m.key_head_width * 2 + f.indexer_key_width * 2 / 4;
  if (!Product(settings.context_capacity, qsa_token_bytes, &qsa_layer_bytes) ||
      !Sum(qsa_layer_bytes, 3 * f.indexer_key_width * 2, &qsa_layer_bytes) ||
      !Product(attention_layers, qsa_layer_bytes, &qsa_bytes) ||
      !Sum(256, recurrent_bytes, &tokens_origin) ||
      !Sum(tokens_origin, 2048, &progress_origin) ||
      !Sum(progress_origin, 256, &qsa_origin) ||
      !Sum(qsa_origin, qsa_bytes, &row_stride))
    return Fail(error, "Qwen4Exp requested context=" +
                           std::to_string(settings.context_capacity) +
                           " overflows state layout; allowed byte extent is " +
                           std::to_string(INT64_MAX));
  for (const auto &[key, value] : std::vector<std::pair<std::string, uint64_t>>{
           {"gdn_layer_state_bytes", gdn_layer_bytes},
           {"ple_token_origin", ple_token_origin},
           {"ple_conv_origin", ple_conv_origin},
           {"recurrent_state_bytes", recurrent_bytes},
           {"qsa_layer_state_bytes", qsa_layer_bytes},
           {"qsa_state_bytes", qsa_bytes},
           {"backbone_bytes", backbone_bytes},
           {"ple_table_bytes", ple_embedding->byte_size},
           {"placement_scratch_bytes",
            recurrent_bytes + 16 * settings.token_capacity *
                                  f.residual_streams * m.embedding_width * 2},
           {"recurrent_origin", 256},
           {"qsa_origin", qsa_origin},
           {"token_history_origin", tokens_origin},
           {"progress_origin", progress_origin},
           {"private_row_stride", row_stride},
           {"hidden_capacity_bytes", settings.token_capacity *
                                         f.residual_streams *
                                         m.embedding_width * 2}})
    p.Index(prefix + key, value, "i64");
  // Packet offsets can be folded during export. Preparation must consume
  // this same capacity before constructing the host transfer packet.
  const auto packet_capacity =
      ((std::max<uint64_t>(256, settings.token_capacity) + 1) / 2) * 2;
  p.Index(prefix + "packet_capacity", packet_capacity);
  p.Index(prefix + "span_capacity", 1);
  // Qwen4Exp carries exactly one built-in next-token predictor. These are
  // numerical geometry facts, while draft_depth in the Serve card only
  // selects whether the speculative stages are registered and dispatched.
  const auto *draft = settings.dflash;
  const auto verification_width =
      draft ? DFlashVerificationRows(draft->proposal_rows)
            : (f.next_token_predictor ? 2u : 1u);
  p.Index(prefix + "verification_width", verification_width);
  p.Index(prefix + "shadow_origin", 0, "i64");
  p.Index(prefix + "draft_depth", verification_width - 1);
  p.Index(prefix + "dflash_depth", draft ? verification_width - 1 : 0);
  p.Index("llm.platform.weights.q8_panel16",
          settings.prepare_q8_panel16 ? 1 : 0);
  uint64_t feature_bytes = 0, draft_cache_bytes = 0;
  if (draft) {
    if (!Product(settings.token_capacity,
                 draft->embedding_width * draft->target_layers.size() * 4,
                 &feature_bytes) ||
        !Product(settings.context_capacity,
                 draft->layers.size() * 2 * draft->kv_heads *
                     draft->head_width * 2,
                 &draft_cache_bytes))
      return Fail(error, "Qwen4Exp DFlash storage extent overflow");
    const auto *embedding = Role(m.globals, "token_embedding");
    const auto *output = Role(m.globals, "output");
    if (!embedding || !output)
      return Fail(error,
                  "Qwen4Exp DFlash requires checkpoint input/output weights");
    p.Projection(*output, draft->embedding_width, draft->vocabulary_size);
    p.ProjectionCapacities();
    p.Index("loom_port.model.embedding_tag", embedding->storage_type);
    p.Index("loom_port.model.embedding_weight_bytes", embedding->byte_size);
    p.Index("loom_port.model.output_tag", output->storage_type);
    p.Index("loom_port.model.output_weight_bytes", output->byte_size);
    p.Index("loom_port.model.tie_word_embeddings", 0);
    p.Index("loom_port.serving.token_capacity", settings.token_capacity);
    p.Index("qwen38.greedy_argmax.output_capacity", draft->vocabulary_size);
    p.Index("loom_port.attention.cache_capacity", settings.context_capacity);
    p.Index("qwen.model.hidden_capacity_bytes", settings.token_capacity *
                                                    f.residual_streams *
                                                    m.embedding_width * 2);
  }
  p.Index(prefix + "dflash_feature_bytes", feature_bytes, "i64");
  p.Index(prefix + "dflash_cache_bytes", draft_cache_bytes, "i64");
  // Ordinary Serve stages retain the four-word origin-table ABI. Speculative
  // stages consume their five-word rows directly and do not use this host
  // packet page-map offset.
  p.Index(prefix + "map_origin", 16 * 4 * sizeof(uint64_t), "offset");
  EmitModelRootFacts(p, m, settings, f.logical_vocabulary_size, m.rms_epsilon);
  p.Index("loom_port.model.query_heads", m.layers.front().query_heads);
  p.Index("loom_port.model.attention_layer_count", attention_layers);
  p.Index(prefix + "predictor_layer",
          f.next_token_predictor ? f.next_token_predictor->index : 0);
  p.Index(prefix + "predictor_enabled", f.next_token_predictor ? 1 : 0);
  p.Index(prefix + "ple_row_blocks", f.ple_width / 32);
  p.Index(prefix + "ple_block_bytes",
          ple_embedding->byte_size / f.ple_table_rows / (f.ple_width / 32));
  for (const auto &[role, key] :
       std::vector<std::pair<const char *, const char *>>{
           {"token_embedding", "embedding_weight_bytes"},
           {"output", "output_weight_bytes"},
           {"output_hc_norm", "output_norm_bytes"},
           {"output_hc_down", "output_down_bytes"},
           {"output_hc_up", "output_up_bytes"}}) {
    const auto *tensor = Role(m.globals, role);
    if (!tensor)
      return Fail(error, std::string("missing Qwen4Exp tensor: ") + role);
    p.Index(prefix + key, tensor->byte_size);
    if (std::string_view(role) == "token_embedding")
      p.Index(prefix + "embedding_tag", tensor->storage_type);
    if (std::string_view(role) == "output")
      p.Index(prefix + "output_tag", tensor->storage_type);
    if (std::string_view(role) == "output_hc_norm")
      p.Index(prefix + "output_norm_tag", tensor->storage_type);
    if (std::string_view(role) == "output_hc_down")
      p.Index(prefix + "output_down_tag", tensor->storage_type);
    if (std::string_view(role) == "output_hc_up")
      p.Index(prefix + "output_up_tag", tensor->storage_type);
  }
  p.Index("llm.experts.bf16.hidden_size", width);
  p.Index("llm.experts.bf16.expert_width", e.feed_forward_width);
  p.Index("llm.experts.bf16.expert_count", e.expert_count);
  p.Index("llm.experts.bf16.active_experts", e.experts_per_token);
  for (const auto &[key, value] : std::vector<std::pair<std::string, uint64_t>>{
           {"physical_vocabulary_size", m.vocabulary_size},
           {"residual_streams", f.residual_streams},
           {"hyperconnection_rank", f.hyperconnection_rank},
           {"expert_count", m.routed_experts->expert_count},
           {"experts_per_token", m.routed_experts->experts_per_token},
           {"expert_width", m.routed_experts->feed_forward_width},
           {"shared_width", m.routed_experts->shared_feed_forward_width},
           {"ssm_conv_kernel", m.ssm->convolution_kernel},
           {"ssm_state_width", m.ssm->state_width},
           {"ssm_inner_width", m.ssm->inner_width},
           {"ssm_key_heads", m.ssm->key_heads},
           {"ssm_value_heads", m.ssm->value_heads},
           {"indexer_heads", f.indexer_heads},
           {"indexer_key_width", f.indexer_key_width},
           {"indexer_top_k", f.indexer_top_k},
           {"ple_ngram", f.ple_ngram},
           {"ple_heads_per_ngram", f.ple_heads_per_ngram},
           {"ple_width", f.ple_width},
           {"ple_embedding_tag", ple_embedding->storage_type},
           {"ple_conv_kernel", f.ple_convolution},
           {"ple_conv_tag", ple_conv->storage_type},
           {"ple_reset_id", f.ple_reset_id},
           {"ple_image_id", f.ple_image_id},
           {"ple_table_rows", f.ple_table_rows},
           {"ple_logical_rows", f.ple_logical_rows}})
    p.Index(prefix + key, value);
  auto array = [&](const char *name, const std::vector<uint64_t> &values,
                   const char *type) {
    for (size_t i = 0; i < values.size(); ++i)
      p.Index(prefix + name + "_" + std::to_string(i), values[i], type);
  };
  array("ple_multiplier", f.ple_multipliers, "i64");
  array("ple_offset", f.ple_offsets, "i32");
  array("ple_prime", f.ple_vocabularies, "i64");
  array("ple_layer", f.ple_layers, "index");
  array("rope_section",
        std::vector<uint64_t>(m.rope.sections.begin(), m.rope.sections.end()),
        "index");
  std::vector<const model::LayerDescriptor *> configured_layers;
  for (const auto &l : m.layers)
    configured_layers.push_back(&l);
  if (f.next_token_predictor)
    configured_layers.push_back(&*f.next_token_predictor);
  std::vector<std::vector<uint64_t>> kinds;
  for (const auto *l : configured_layers)
    kinds.push_back(
        {l->kind == model::LayerKind::kAttention ? 1u : 0u,
         l->attention_ordinal.value_or(0), l->recurrent_ordinal.value_or(0),
         l->index < f.compression_ratios.size() ? f.compression_ratios[l->index]
                                                : 4u});
  p.Lookup("qwen4exp.config.layer_kind", kinds);
  for (const auto &role : roles) {
    std::vector<std::vector<uint64_t>> table;
    for (const auto *l : configured_layers) {
      const auto *t = Role(l->tensors, role);
      table.push_back(t ? std::vector<uint64_t>{t->storage_type, t->byte_size}
                        : std::vector<uint64_t>{0, 0});
    }
    p.Lookup("qwen4exp.config." + role, table);
  }
  return p.Finish(out, error);
}
} // namespace hrx::loom_port
