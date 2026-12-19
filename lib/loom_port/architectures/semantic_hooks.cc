// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/architectures/ordinary_decoder.h"
#include "lib/loom_port/architectures/ffn_binding.h"
#include "lib/loom_port/padded_attention.h"
#include "tools/model/architecture_spec.h"
#include <set>
#include "tools/model/architectures/qwen35moe_capabilities.h"
namespace hrx::loom_port::internal {
namespace {
bool PaddedDecoderDimensions(const model::ModelDescriptor &m) {
  const auto L = m.layers.size(), E = m.embedding_width;
  const auto P = m.layer_input_width, shared = m.shared_kv_layers;
  return L && L <= 256 && E >= 128 && E <= 32768 && E % 32 == 0 &&
         (P == 0 || P == 256) && P * L <= 32768 &&
         (!shared || (P && shared < L && L - shared >= 2));
}
} // namespace
bool ReadGemma4SourceFacts(FILE *, uint64_t, model::ModelDescriptor *m,
                           std::string *error) {
  if (!m || m->family != "gemma4")
    return Fail(error, "invalid Gemma4 source facts");
  const auto *frequency = Role(m->globals, "rope_frequencies");
  uint64_t pairs = 0;
  if (!frequency)
    return Fail(error, "missing Gemma4 frequency source role");
  if (!PaddedDecoderDimensions(*m) ||
      m->value_head_width != m->key_head_width ||
      m->rope.width != m->key_head_width)
    return Fail(error, "invalid Gemma4 proportional rotary geometry");
  for (const auto &layer : m->layers)
    if (!layer.query_heads || layer.query_heads > 128 || !layer.kv_heads ||
        layer.query_heads % layer.kv_heads)
      return Fail(error, "invalid Gemma4 proportional rotary head grouping");
  if (!DeriveGemma4ProportionalRotaryPairs(*frequency, m->key_head_width,
                                           &pairs, error))
    return false;
  m->rope.proportional_pairs = pairs;
  if (error)
    error->clear();
  return true;
}
bool EmitPaddedDecoderFacts(Producer &p, const model::ModelDescriptor &m,
                            const ConfigurationSettings &s,
                            const model::ArchitectureSpec &spec,
                            const OrdinaryLayout &layout,
                            const OrdinaryEmbeddingFacts &embedding,
                            const CanonicalProjectionFacts &output) {
  auto *error = p.error;
  const auto E = m.embedding_width, V = m.vocabulary_size;
  const bool routed = m.routed_experts.has_value();
  const bool altup = m.family == "gemma3n";
  const uint64_t global_head = altup ? 256 : 512;
  const auto P = m.layer_input_width;
  const auto L = m.layers.size();
  const auto global_pairs = altup ? global_head / 2 : m.rope.proportional_pairs;
  if (!V || V > 262208 || !L || L > 256 || m.shared_kv_layers >= L ||
      m.key_head_width != global_head || m.value_head_width != global_head ||
      m.rope.width != global_head || !global_pairs ||
      global_pairs > global_head / 2 || !PositiveF32(m.final_logit_softcap) ||
      (!altup && !m.output_tied_to_embedding) || m.ssm || m.short_convolution ||
      m.vision_language || !PositiveF32(m.rms_epsilon) ||
      !PositiveF32(m.rope.base) || m.rope.base < 1 ||
      m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "none" && m.rope.scaling_kind != "linear"))
    return Fail(error, "unsupported Gemma4 profile or missing source facts");
  uint64_t laurel_rank = 0;
  if (altup) {
    if (routed || !m.gemma3n || m.gemma3n->streams != 4 ||
        m.gemma3n->active_stream != 0 || m.gemma3n->laurel_rank != 64 ||
        m.gemma3n->kv_producer.size() != L || P != 256)
      return Fail(error, "invalid Gemma 3n stream and KV geometry");
    laurel_rank = m.gemma3n->laurel_rank;
    if (!p.TensorShape(m.globals, "altup_input", {E, E, 3}, {1}) ||
        !p.TensorShape(m.globals, "altup_output", {E, E, 3}, {1}))
      return false;
  } else if (!p.Tensor(m.globals, "rope_frequencies", 256, 1, {0})) {
    return false;
  }
  if (routed) {
    const auto &e = *m.routed_experts;
    if (E != 2816 || L != 30 || V != 262144 || m.final_logit_softcap != 30 ||
        P || m.shared_kv_layers || e.expert_count != 128 ||
        e.experts_per_token != 8 || e.feed_forward_width != 704 ||
        e.shared_feed_forward_width || e.leading_dense_layers)
      return Fail(error, "unsupported Gemma4 routed profile");
  } else if (!PaddedDecoderDimensions(m)) {
    return Fail(error, "unsupported Gemma4 dense geometry");
  }
  const auto pool = layout.pool_capacity, base = layout.cache_base;
  std::vector<PaddedAttentionLayer> layers;
  double local_base = 0;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const bool local = l.attention_window != 0;
    const uint64_t H = local ? 256 : global_head;
    const uint64_t F = l.feed_forward_width;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != i || l.recurrent_ordinal ||
        l.convolution_ordinal || l.key_head_width != H ||
        l.value_head_width != H || l.rope_width != H ||
        (local && l.attention_window != 512 && l.attention_window != 1024) ||
        (!PositiveF32(l.rope_base) || l.rope_base < 1) ||
        (!local && l.rope_base != m.rope.base))
      return Fail(error, "invalid Gemma4 mixed-width layer facts");
    if (routed) {
      if (local != (i % 6 != 5) || l.query_heads != 16 ||
          l.kv_heads != (local ? 8u : 2u) || F != 2112 ||
          (local && l.attention_window != 1024))
        return Fail(error, "invalid Gemma4 routed layer facts");
    } else if (F < 256 || F > 32768 || F % 64) {
      return Fail(error, "invalid Gemma4 dense feed-forward width");
    }
    if (local) {
      if (local_base && local_base != l.rope_base)
        return Fail(error, "inconsistent Gemma4 local rotary base");
      local_base = l.rope_base;
    }
    layers.push_back({H, l.query_heads, l.kv_heads});
  }
  if (!local_base)
    return Fail(error, "Gemma4 base requires local layers");
  PaddedAttentionCache cache;
  if (!DerivePaddedAttentionCache(layers, pool, base, UINT64_MAX, true, &cache,
                                  error))
    return false;
  const auto M = cache.row_stride / 2;
  std::vector<std::vector<uint64_t>> geometry, attention, ffn, experts, ple,
      cache_roles;
  const auto producers = m.layers.size() - m.shared_kv_layers;
  std::vector<size_t> owners;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    size_t owner = i;
    if (altup) {
      const bool local = m.layers[i].attention_window != 0;
      if (local != (i % 5 != 4) ||
          (local && m.layers[i].attention_window != 512) ||
          m.shared_kv_layers != (L > 20 ? L - 20 : 0))
        return Fail(error, "invalid Gemma 3n layer schedule");
      owner = m.gemma3n->kv_producer[i];
      const auto expected = i < producers ? i : (local ? 18u : 19u);
      if (owner != expected || m.layers[i].kv_heads != m.layers[owner].kv_heads)
        return Fail(error, "invalid Gemma 3n KV producer");
    } else if (i >= producers) {
      // llama.cpp reuses the penultimate producer for sliding attention and
      // the final producer for global attention.
      if (producers < 2)
        return Fail(error, "Gemma4 shared cache requires two KV producers");
      const auto &consumer = m.layers[i];
      owner = producers - (consumer.attention_window ? 2 : 1);
      const auto &producer = m.layers[owner];
      if (producer.attention_window != consumer.attention_window ||
          producer.key_head_width != consumer.key_head_width ||
          producer.value_head_width != consumer.value_head_width ||
          producer.kv_heads != consumer.kv_heads)
        return Fail(error, "Gemma4 shared cache has no compatible producer");
    }
    owners.push_back(owner);
  }
  CanonicalProjectionFacts ple_projection;
  OrdinaryEmbeddingFacts ple_embedding;
  if (P && (!p.CanonicalProjection(m.globals, "layer_input_projection", E,
                                   P * m.layers.size(), {}, &ple_projection) ||
            !p.OrdinaryEmbedding(m.globals, "layer_input_embedding",
                                 P * m.layers.size(), V, &ple_embedding) ||
            !p.Tensor(m.globals, "layer_input_norm", P, 1, {0})))
    return false;
  for (size_t i = 0; i < m.layers.size(); ++i) {
    const auto &l = m.layers[i];
    const auto H = l.key_head_width, Q = H * l.query_heads, KV = H * l.kv_heads,
               F = l.feed_forward_width;
    const bool local = l.attention_window != 0;
    for (const char *role :
         {"input_norm", "attention_post_norm", "ffn_norm", "ffn_post_norm"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
        return false;
    if ((!altup &&
         !p.Tensor(l.tensors, "layer_output_scale", 1, 1, {0}, l.index)) ||
        !p.Tensor(l.tensors, "query_norm", H, 1, {0}, l.index) ||
        (owners[i] == i &&
         !p.Tensor(l.tensors, "key_norm", H, 1, {0}, l.index)))
      return false;
    if (altup &&
        (!p.Tensor(l.tensors, "altup_router", E, 4, {1}, l.index, 2) ||
         !p.Tensor(l.tensors, "altup_router_norm", E, 1, {0}, l.index) ||
         !p.Tensor(l.tensors, "altup_predict", 4, 16, {0}, l.index, 2) ||
         !p.Tensor(l.tensors, "altup_correct", 4, 4, {0}, l.index, 2) ||
         !p.Tensor(l.tensors, "altup_correct_scale", E, 1, {0}, l.index) ||
         !p.Tensor(l.tensors, "laurel_left", E, laurel_rank, {1}, l.index, 2) ||
         !p.Tensor(l.tensors, "laurel_right", laurel_rank, E, {1}, l.index,
                   2) ||
         !p.Tensor(l.tensors, "laurel_norm", E, 1, {0}, l.index)))
      return false;
    CanonicalProjectionFacts q{}, k{}, v{}, o{}, g{}, u{}, d{};
    if (!p.CanonicalProjection(l.tensors, "query", E, Q, l.index, &q) ||
        !p.CanonicalProjection(l.tensors, "attention_output", Q, E, l.index,
                               &o))
      return false;
    const bool publish = owners[i] == i;
    const bool explicit_value = Role(l.tensors, "value") != nullptr;
    if (publish && !p.CanonicalProjection(l.tensors, "key", E, KV, l.index, &k))
      return false;
    if (publish && explicit_value) {
      if (!p.CanonicalProjection(l.tensors, "value", E, KV, l.index, &v))
        return false;
    }
    if (!p.CanonicalProjection(l.tensors, "ffn_gate", E, F, l.index, &g) ||
        !p.CanonicalProjection(l.tensors, "ffn_up", E, F, l.index, &u))
      return false;
    if (routed) {
      for (const char *role : {"expert_input_norm", "dense_branch_norm",
                               "expert_branch_norm", "expert_router_scale"})
        if (!p.Tensor(l.tensors, role, E, 1, {0}, l.index))
          return false;
      if (!p.Tensor(l.tensors, "ffn_down", F, E, {2, 6, 8}, l.index, 2) ||
          !p.Tensor(l.tensors, "expert_router", E, 128, {0}, l.index, 2) ||
          !p.Tensor(l.tensors, "expert_down_scale", 128, 1, {0}, l.index) ||
          !p.TensorShape(l.tensors, "expert_gate_up", {E, 1408, 128},
                         {2, 8, 12, 13}, l.index) ||
          !p.TensorShape(l.tensors, "expert_down", {704, E, 128}, {2, 6, 7, 8},
                         l.index))
        return false;
      const auto *down = Role(l.tensors, "ffn_down"),
                 *gu = Role(l.tensors, "expert_gate_up"),
                 *ed = Role(l.tensors, "expert_down");
      d = {down->storage_type, down->byte_size, F, E};
      AppendFusedExpertRow(experts,
                           {E, 704, 128, gu->storage_type, ed->storage_type,
                            gu->byte_size, ed->byte_size});
      ple.push_back({0, 0, 0, 0});
    } else {
      if (!p.CanonicalProjection(l.tensors, "ffn_down", F, E, l.index, &d))
        return false;
      if (P) {
        CanonicalProjectionFacts pg, po;
        if (!p.CanonicalProjection(l.tensors, "layer_input_gate", E, P, l.index,
                                   &pg) ||
            !p.CanonicalProjection(l.tensors, "layer_input_output", P, E,
                                   l.index, &po) ||
            !p.Tensor(l.tensors, "layer_input_post_norm", E, 1, {0}, l.index))
          return false;
        ple.push_back(
            {pg.storage_tag, po.storage_tag, pg.weight_bytes, po.weight_bytes});
      } else {
        ple.push_back({0, 0, 0, 0});
      }
      experts.push_back({0, 0, 0, 0});
    }
    cache_roles.push_back(
        {owners[i], publish ? 1u : 0u, explicit_value ? 1u : 0u});
    geometry.push_back({H, l.query_heads, l.kv_heads, Q, KV, l.attention_window,
                        local ? H / 2 : global_pairs,
                        cache.planes[owners[i]][0],
                        cache.planes[owners[i]][1]});
    attention.push_back({q.storage_tag, k.storage_tag,
                         explicit_value ? v.storage_tag : 0, o.storage_tag,
                         q.weight_bytes, k.weight_bytes,
                         explicit_value ? v.weight_bytes : 0, o.weight_bytes});
    const FfnValues ffn_values{E,
                               F,
                               g.storage_tag,
                               u.storage_tag,
                               d.storage_tag,
                               g.weight_bytes,
                               u.weight_bytes,
                               d.weight_bytes};
    // The routed down matrix is admitted separately and never contributes to
    // dense projection capacities. Its existing row still shares the
    // serializer.
    if (routed)
      AppendFfnRow(ffn, ffn_values);
    else if (!BuildFfnConfig(p, ffn_values, ffn))
      return false;
  }
  EmitDecoderRootFacts(p, m, s, spec, embedding);
  EmitDecoderStateFacts(p, m, s, layout, m.layers.size(), M, base);
  for (const auto &fact : std::vector<std::pair<const char *, uint64_t>>{
           {"padded_kv_width", M},
           {"cache_bytes", cache.arena_end},
           {"map_count", (s.context_capacity + 63) / 64}})
    p.Index(std::string("gemma4.model.") + fact.first, fact.second);
  p.Index("gemma4.model.ffn_kind", routed ? 1 : 0);
  if (altup)
    p.Index("gemma3n.model.laurel_rank", laurel_rank);
  p.Index("gemma4.model.layer_input_width", P);
  p.Index("gemma4.model.layer_input_projection_tag",
          P ? ple_projection.storage_tag : 0);
  p.Index("gemma4.model.layer_input_projection_bytes",
          P ? ple_projection.weight_bytes : 0);
  p.Index("gemma4.model.layer_input_embedding_tag",
          P ? ple_embedding.storage_tag : 0);
  p.Index("gemma4.model.layer_input_embedding_bytes",
          P ? ple_embedding.weight_bytes : 0);
  p.Real("gemma4.model.layer_input_model_scale",
         float(1 / std::sqrt(double(E))));
  p.Real("gemma4.model.layer_input_embedding_scale",
         float(std::sqrt(double(P))));
  p.Real("gemma4.model.layer_input_combine_scale", float(1 / std::sqrt(2.0)));
  p.Real("gemma4.model.local_rope_step",
         float(-2 * std::log(local_base) / 256));
  p.Real("gemma4.model.global_rope_step",
         float(-2 * std::log(m.rope.base) / global_head));
  p.Lookup("loom_port.config.layer_geometry", geometry);
  p.Lookup("loom_port.config.layer_attention", attention);
  p.Lookup("loom_port.config.layer_ffn", ffn);
  p.Lookup("loom_port.config.layer_experts", experts);
  p.Lookup("loom_port.config.layer_ple", ple);
  p.Lookup("loom_port.config.layer_cache_role", cache_roles);
  // Plane identities are fixed; their byte origins depend on the cold pool.
  // The serving-only assumptions follow from preparation's bounds and the
  // checked maximum geometry above. Direct numerical declarations stay intact.
  const bool late_pool = !s.runtime_pool_keys.empty();
  p.text
      << "func.def public pure inline @loom_port.config.layer_cache_geometry(%layer: index) -> (index, index, index, index) {\n"
         "  %owner, %publish, %value = func.call pure @loom_port.config.layer_cache_role(%layer) : (index) -> (index, index, index)\n"
         "  %pool = config.get @loom_port.attention.pool_capacity : index\n";
  if (late_pool)
    p.text << "  %bounded_pool = index.assume %pool [range(%pool, " << pool
           << ", 4194304), multiple_of(%pool, 64)] : index\n";
  p.text << "  %width = index.constant " << M << " : index\n"
         << "  %base = index.constant " << base << " : index\n"
         << "  %planes = index.constant " << 2 * m.layers.size()
         << " : index\n"
            "  %one = index.constant 1 : index\n"
            "  %two = index.constant 2 : index\n"
         << "  %elements = index.mul %" << (late_pool ? "bounded_pool" : "pool")
         << ", %width : index\n"
            "  %stride = index.mul %elements, %two : index\n"
            "  %kp = index.mul %owner, %two : index\n"
            "  %ko0 = index.mul %kp, %stride : index\n"
            "  %ko = index.add %base, %ko0 : index\n";
  if (late_pool)
    p.text
        << "  %bounded_ko = index.assume %ko [range(%ko, 0, 9223372036854775807), multiple_of(%ko, 4)] : index\n";
  p.text << "  %vo = index.add %" << (late_pool ? "bounded_ko" : "ko")
         << ", %stride : index\n";
  if (late_pool)
    p.text
        << "  %bounded_vo = index.assume %vo [range(%vo, 0, 9223372036854775807), multiple_of(%vo, 4)] : index\n";
  p.text << "  %bytes0 = index.mul %planes, %stride : index\n"
            "  %bytes = index.add %base, %bytes0 : index\n";
  // owner < layer_count, so the owner's V-plane end is a safe prefix of
  // the full admitted arena. Using that exact view extent also preserves the
  // native padded operation's containment predicate without correlated bounds.
  if (late_pool)
    p.text
        << "  %end = index.add %bounded_vo, %stride : index\n"
           "  %bounded_bytes = index.assume %end [range(%end, 1, 9223372036854775807)] : index\n"
           "  func.return %bounded_bytes, %bounded_ko, %bounded_vo, %bounded_pool : index, index, index, index\n}\n";
  else
    p.text
        << "  func.return %bytes, %ko, %vo, %pool : index, index, index, index\n}\n";
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const auto &x : p.identities)
    ranges.push_back({x.second.absolute_offset,
                      x.second.absolute_offset + x.second.byte_size});
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second)
      return Fail(error, "overlapping Gemma4 tensor ranges");
  return true;
}
bool EmitGatedDeltaFacts(Producer &p, const model::ModelDescriptor &m,
                         const ConfigurationSettings &o,
                         const model::ArchitectureSpec &spec,
                         const OrdinaryLayout &layout,
                         const OrdinaryEmbeddingFacts &embedding) {
  auto *error = p.error;
  std::optional<uint32_t> layer;
  auto tensor = [&](const auto &bindings, const std::string &role, uint64_t in,
                    uint64_t out, std::initializer_list<uint32_t> tags) {
    return p.Tensor(bindings, role, in, out, tags, layer);
  };
  const bool grouped = spec.mixer.grouped_gdn_inputs;
  const bool routed = spec.ffn == model::FeedForward::kRouted;
  if (!m.ssm || m.layers.empty() || m.layers.size() > 128 ||
      (m.stored_layer_count && m.stored_layer_count < m.layers.size()))
    return Fail(
        error,
        "Qwen configuration requires supported layer identities and SSM facts");
  const uint64_t E = m.embedding_width, V = m.vocabulary_size;
  const uint64_t F = m.layers.front().feed_forward_width;
  const uint64_t QH = m.layers.front().query_heads,
                 KH = m.layers.front().kv_heads;
  const uint64_t G = m.ssm->value_heads, K = m.ssm->key_heads;
  const uint64_t D = m.ssm->state_width, H = m.key_head_width;
  const uint64_t W = m.ssm->inner_width;
  const bool yarn = m.rope.scaling_kind == "yarn";
  if (!E || !V || !F || !QH || !KH || QH % KH || !H ||
      H != m.value_head_width || !K || !G || G % K || !D || !W || W % D ||
      W / D != G || !m.ssm->convolution_kernel || !PositiveF32(m.rms_epsilon) ||
      !m.rope.width || m.rope.width % 2 || m.rope.width > H ||
      !PositiveF32(m.rope.base) || m.rope.base < 1 ||
      (yarn ? grouped || m.rope.base <= 1 || !m.rope.original_context ||
                  !PositiveF32(m.rope.scaling_factor) ||
                  !PositiveF32(m.rope.yarn_amplitude) ||
                  !std::isfinite(m.rope.yarn_low) ||
                  !std::isfinite(m.rope.yarn_high) || m.rope.yarn_low < 0 ||
                  m.rope.yarn_high < m.rope.yarn_low ||
                  m.rope.yarn_high > m.rope.width - 1
            : m.rope.scaling_factor != 1 || (m.rope.scaling_kind != "none" &&
                                             m.rope.scaling_kind != "linear")))
    return Fail(error,
                "inconsistent Qwen numerical or unsupported rotary facts");
  uint64_t sections = 0;
  for (auto section : m.rope.sections)
    if (!Sum(sections, section, &sections))
      return Fail(error, "overflowing Qwen rotary sections");
  uint64_t section_width;
  if (!grouped &&
      (!Product(2, sections, &section_width) || section_width != m.rope.width))
    return Fail(error, "inconsistent Qwen rotary sections");
  if (!grouped) {
    // Token-only IMRoPE provides [position, position, position, 0].
    // Reject schedules that need the stationary fourth coordinate.
    const uint64_t pairs = m.rope.width / 2;
    for (uint64_t axis = 0; axis < 3; ++axis)
      if (m.rope.sections[axis] < (pairs + 2 - axis) / 3)
        return Fail(error, "unsupported stationary Qwen IMRoPE pairs");
  }
  uint64_t attention_width, query_gate_width, kv_width;
  if (!Product(QH, H, &attention_width) ||
      !Product(2, attention_width, &query_gate_width) ||
      !Product(KH, H, &kv_width))
    return Fail(error, "overflowing Qwen attention geometry");
  uint64_t key_channels, QKV, expected_history, expected_state;
  if (!Product(K, D, &key_channels) || !Product(2, key_channels, &QKV) ||
      !Sum(QKV, W, &QKV) ||
      !Product(m.ssm->convolution_kernel - 1, QKV, &expected_history) ||
      !Product(D, W, &expected_state) ||
      expected_history != m.ssm->convolution_history_elements ||
      expected_state != m.ssm->recurrent_state_elements)
    return Fail(error, "inconsistent or overflowing Qwen recurrent geometry");
  if (routed && !model::CheckRoutedGdnCapabilities(m, grouped, error))
    return false;
  if (!routed && m.routed_experts)
    return Fail(error, "dense Qwen35 cannot consume routed experts");
  uint64_t gdn_count = 0, attention_count = 0;
  std::vector<std::vector<uint64_t>> routes, ffn, attention_projections,
      gdn_projections, gdn_layouts, experts, shared, shared_router;
  for (size_t slot = 0; slot < m.layers.size(); ++slot) {
    const auto &l = m.layers[slot];
    layer = l.index;
    if (l.index != slot || l.feed_forward_width != F || l.query_heads != QH ||
        l.kv_heads != KH)
      return Fail(error, "unsupported Qwen layer identity or geometry");
    const auto &t = l.tensors;
    if (!tensor(t, "input_norm", E, 1, {0}) ||
        !tensor(t, "post_norm", E, 1, {0}))
      return false;
    if (routed) {
      const auto X = m.routed_experts->expert_count;
      const std::initializer_list<uint32_t> expert_formats{
          8, 10, 12, 13, 14, 16, 17, 18, 21, 22, 23};
      const auto *router = Role(t, "shared_router");
      if (!p.Tensor(t, "expert_router", E, X, {0}, l.index, 2) ||
          !BindExpertMatrices(p, l, E, F, X, experts, expert_formats,
                              expert_formats, expert_formats) ||
          !router ||
          !(grouped ? p.Tensor(t, "shared_router", E, 1, {0, 1, 30}, l.index,
                               router->rank)
                    : p.Tensor(t, "shared_router", E, 1, {0, 1}, l.index,
                               router->rank)))
        return false;
      shared_router.push_back({router->storage_type, router->byte_size});
      FfnValues values;
      if (!BindSharedFfn(p, l, E, F, &values,
                         {8, 12, 13, 14, 16, 17, 21, 22, 23, 30}))
        return false;
      AppendFfnFormatsRow(shared, values);
    } else if (!BindFfnProjections(p, l, E, {}, ffn))
      return false;
    if (l.kind == model::LayerKind::kGatedDeltaNet) {
      if (!l.recurrent_ordinal || *l.recurrent_ordinal != gdn_count ||
          l.attention_ordinal)
        return Fail(error,
                    "Qwen recurrent ordinal disagrees with descriptor order");
      routes.push_back({1, l.index, gdn_count++});
      if (!tensor(t, "convolution", m.ssm->convolution_kernel, QKV, {0}) ||
          !tensor(t, "dt_bias", G, 1, {0}) || !tensor(t, "decay", G, 1, {0}) ||
          !tensor(t, "recurrent_norm", D, 1, {0}) ||
          !tensor(t, "recurrent_output", W, E, {}))
        return false;
      const auto &output = *Role(t, "recurrent_output");
      if (grouped) {
        const bool packed = Role(t, "grouped_qkvz") != nullptr;
        CanonicalProjectionFacts qkv, gate{}, ba;
        if (!p.CanonicalProjection(t, packed ? "grouped_qkvz" : "recurrent_qkv",
                                   E, QKV + (packed ? W : 0), l.index, &qkv) ||
            (!packed && !p.CanonicalProjection(t, "recurrent_gate", E, W,
                                               l.index, &gate)) ||
            !p.CanonicalProjection(t, "grouped_beta_alpha", E, 2 * G, l.index,
                                   &ba))
          return false;
        if (packed && (Role(t, "recurrent_qkv") || Role(t, "recurrent_gate")))
          return Fail(error, "ambiguous grouped and split GDN projections");
        gdn_projections.push_back({qkv.storage_tag, gate.storage_tag,
                                   ba.storage_tag, 0, output.storage_type,
                                   qkv.weight_bytes, gate.weight_bytes,
                                   ba.weight_bytes, 0, output.byte_size});
        p.Projection(output, W, E);
        gdn_layouts.push_back({packed ? 1u : 0u});
      } else {
        const auto bind_pair = [&](const char *merged_role,
                                   const char *left_role, uint64_t left_rows,
                                   const char *right_role, uint64_t right_rows,
                                   uint32_t &left_tag, uint64_t &left_bytes,
                                   uint32_t &right_tag, uint64_t &right_bytes) {
          if (const auto *merged = Role(t, merged_role)) {
            if (Role(t, left_role) || Role(t, right_role))
              return Fail(error, "ambiguous fused GDN projection role: " +
                                     std::string(merged_role));
            uint64_t rows;
            if (!Sum(left_rows, right_rows, &rows) ||
                !tensor(t, merged_role, E, rows, {}))
              return false;
            left_tag = right_tag = merged->storage_type;
            return model::EncodedTensorByteSize(left_tag, E, left_rows,
                                                &left_bytes) &&
                   model::EncodedTensorByteSize(right_tag, E, right_rows,
                                                &right_bytes);
          }
          if (!tensor(t, left_role, E, left_rows, {}) ||
              !tensor(t, right_role, E, right_rows, {}))
            return false;
          const auto &left = *Role(t, left_role), &right = *Role(t, right_role);
          left_tag = left.storage_type;
          right_tag = right.storage_type;
          left_bytes = left.byte_size;
          right_bytes = right.byte_size;
          return true;
        };
        GdnProjectionValues values{E,
                                   QKV,
                                   W,
                                   G,
                                   0,
                                   0,
                                   0,
                                   0,
                                   output.storage_type,
                                   0,
                                   0,
                                   0,
                                   0,
                                   output.byte_size};
        if (!bind_pair("recurrent_qkv_gate", "recurrent_qkv", QKV,
                       "recurrent_gate", W, values.qkv_tag, values.qkv_bytes,
                       values.gate_tag, values.gate_bytes) ||
            !bind_pair("recurrent_beta_alpha", "beta", G, "alpha", G,
                       values.beta_tag, values.beta_bytes, values.alpha_tag,
                       values.alpha_bytes) ||
            !BuildGdnProjectionConfig(p, values, gdn_projections))
          return false;
        gdn_layouts.push_back({Role(t, "recurrent_qkv_gate") ? 1u : 0u,
                               Role(t, "recurrent_beta_alpha") ? 1u : 0u});
      }
    } else if (l.kind == model::LayerKind::kAttention) {
      if (!l.attention_ordinal || *l.attention_ordinal != attention_count ||
          l.recurrent_ordinal)
        return Fail(error,
                    "Qwen attention ordinal disagrees with descriptor order");
      routes.push_back({0, l.index, attention_count++});
      if (!tensor(t, "query", E, query_gate_width, {}) ||
          !tensor(t, "key", E, kv_width, {}) ||
          !tensor(t, "value", E, kv_width, {}) ||
          !tensor(t, "attention_output", attention_width, E, {}) ||
          !tensor(t, "query_norm", H, 1, {0}) ||
          !tensor(t, "key_norm", H, 1, {0}))
        return false;
      const auto &q = *Role(t, "query"), &k = *Role(t, "key"),
                 &v = *Role(t, "value"), &output = *Role(t, "attention_output");
      if (!BuildAttentionConfig(p,
                                {E, query_gate_width, kv_width, kv_width,
                                 attention_width, q.storage_type,
                                 k.storage_type, v.storage_type,
                                 output.storage_type, q.byte_size, k.byte_size,
                                 v.byte_size, output.byte_size},
                                attention_projections))
        return false;
    } else
      return Fail(error, "unsupported Qwen layer kind");
  }
  // The two lookup products require at least one row. Ordinals are compact
  // within each route and share the layer-count envelope above.
  if (!gdn_count || !attention_count)
    return Fail(error, "unsupported Qwen recurrent/attention ordinal counts");
  RecurrentSizes recurrent;
  uint64_t layer_bytes, state_bytes;
  uint64_t plane_token_bytes, all_token_bytes, capacity_bytes, private_stride,
      arena_bytes;
  const auto plane_count = 2 * attention_count;
  // Standalone Qwen maps signed i32 page IDs to byte offsets. Give elastic
  // sizing the full 17-bit physical page range used by its numerical paths.
  if (!o.dflash)
    p.pool_capacity_limit = Producer::kWidePoolCapacityLimit;
  if (!ComputeRecurrentSizes(m.ssm->convolution_kernel, QKV, D, W, &recurrent,
                             nullptr) ||
      !Sum(recurrent.convolution_history_bytes, recurrent.recurrent_state_bytes,
           &layer_bytes) ||
      !Product(gdn_count, layer_bytes, &state_bytes) ||
      !Product(KH, H, &plane_token_bytes) ||
      !Product(2, plane_token_bytes, &plane_token_bytes) ||
      !Product(plane_count, plane_token_bytes, &all_token_bytes) ||
      !Product(all_token_bytes, p.pool_capacity_limit, &capacity_bytes) ||
      !Sum(state_bytes, 256 + 2048 + 256, &private_stride) ||
      !Sum(private_stride, capacity_bytes, &arena_bytes))
    return Fail(error, "overflowing Qwen state or cache allocation");
  const auto history_bytes = recurrent.convolution_history_bytes,
             recurrent_bytes = recurrent.recurrent_state_bytes;
  for (auto width : {E, F, W, QKV, query_gate_width, kv_width, V})
    if (!Product(width, 512 * 4, &capacity_bytes))
      return Fail(error, "overflowing Qwen scratch allocation");
  EmitDecoderModelFacts(p, m, o, spec, attention_width, kv_width, embedding);
  EmitDecoderStateFacts(p, m, o, layout, attention_count, kv_width,
                        private_stride, 256, state_bytes);
  p.Index("qwen.model.ffn_size", F);
  p.Index("loom_port.model.attention_layer_count", attention_count);
  p.Index("qwen.model.query_gate_size", query_gate_width);
  p.Index("qwen.model.rope_size", m.rope.width);
  p.Index("qwen.model.rope_half", m.rope.width / 2);
  p.Real("qwen.model.head_divisor", H);
  p.Real("qwen.model.hidden_divisor", E);
  p.Real("qwen.model.gdn_divisor", D);
  p.Index("qwen.model.gdn_head_size", D);
  p.Index("qwen.model.gdn_key_heads", K);
  p.Index("qwen.model.gdn_value_heads", G);
  p.Index("qwen.model.gdn_width", W);
  p.Index("qwen.model.gdn_q_channels", K * D);
  p.Index("qwen.model.gdn_qkv_size", QKV);
  p.Index("qwen.model.gdn_v_base", 2 * K * D);
  p.Index("qwen.model.gdn_convolution_taps", m.ssm->convolution_kernel);
  p.Index("qwen.model.gdn_history_values", m.ssm->convolution_kernel - 1);
  p.Index("qwen.model.gdn_history_elements",
          m.ssm->convolution_history_elements);
  p.Index("qwen.model.gdn_history_bytes", history_bytes);
  p.Index("qwen.model.gdn_state_elements", m.ssm->recurrent_state_elements);
  p.Index("qwen.model.gdn_recurrent_bytes", recurrent_bytes);
  p.Index("qwen.model.gdn_layer_bytes", layer_bytes);
  p.Index("qwen.model.gdn_conv_elements", QKV * m.ssm->convolution_kernel);
  p.Index("qwen.model.gdn_value_channels_per_key_head", W / K);
  p.Index("qwen.model.gdn_column_tiles", D / 4);
  p.Index("qwen.model.gdn_qk_norm_elements", 2 * K);
  p.Index("qwen.model.gdn_inverse_row_bytes", 2 * K * 4);
  p.Index("qwen.model.gdn_gate_row_bytes", G * 4);
  p.Index("qwen.model.gdn_qkv_row_bytes", QKV * 4);
  // This inherited name is a byte row stride in the selected numerical body.
  p.Index("qwen.model.gdn_capture_qkv_elements", QKV * 4);
  p.Index("qwen.model.projection_row_bytes", W * 4);
  p.Index("qwen.model.hidden_row_bytes", E * 4);
  p.Index("qwen.model.ffn_row_bytes", F * 4);
  p.Index("qwen.model.query_gate_row_bytes", query_gate_width * 4);
  p.Index("qwen.model.kv_plane_token_bytes", plane_token_bytes);
  p.Index("qwen.model.kv_row_bytes", plane_token_bytes * 2);
  p.Index("qwen.model.target_kv_planes", plane_count);
  p.Index("qwen.model.target_kv_token_bytes", all_token_bytes);
  p.Index("qwen.model.max_pool_capacity", p.pool_capacity_limit);
  p.Index("qwen.model.head_gate_size", 2 * H);
  p.Index("qwen.model.hidden_q8_row_bytes", E / 128 * 144);
  p.Index("qwen.model.hidden_q8_depth4_bytes", 4 * E / 128 * 144);
  p.Index("qwen.model.logits_row_bytes", V * 4);
  p.Index("qwen.model.argmax_partial_row_bytes", ((V + 4095) / 4096) * 4);
  p.Index("qwen.model.embedding_row_bytes",
          Role(m.globals, "token_embedding")->byte_size / V);
  p.Index("qwen.model.projection_implementation", 1);
  p.Index("qwen.model.hidden_capacity_bytes", 512 * m.embedding_width * 4);
  p.Index("qwen.model.ffn_capacity_bytes", 512 * F * 4);
  p.Index("qwen.model.gdn_gate_capacity_bytes", 512 * G * 4);
  p.Index("qwen.model.hidden_q8_capacity_bytes", 512 * E / 128 * 144);
  p.Index("qwen.model.kv_capacity_bytes", 512 * kv_width * 4);
  p.Index("qwen.model.projection_capacity_bytes",
          512 * std::max(W, attention_width) * 4);
  p.Index("qwen.model.qkv_capacity_bytes", 512 * QKV * 4);
  p.Index("qwen.model.query_gate_capacity_bytes", 512 * query_gate_width * 4);
  p.Index("qwen.model.head_scratch_bytes", 1024);
  // The ordinary one-token root shares the configured persistent layout.
  p.facts.specialized_decode = o.token_capacity > 1;
  p.Index("runner.qwen38.specialized_decode", p.facts.specialized_decode);
  p.Index("loom_port.ffn.profile", 1);
  p.KeyedLayerLookup("loom_port.config.layer_route", routes);
  p.KeyedLayerLookup("loom_port.config.attention_projections",
                     attention_projections);
  p.KeyedLayerLookup("loom_port.config.gdn_projections", gdn_projections);
  if (!grouped)
    p.KeyedLayerLookup("loom_port.config.gdn_fused_projections", gdn_layouts);
  if (grouped) {
    p.KeyedLayerLookup("loom_port.config.gdn_grouped_qkvz", gdn_layouts);
    p.Index("llm.experts.bf16.expert_count", m.routed_experts->expert_count);
    p.Index("llm.experts.bf16.active_experts",
            m.routed_experts->experts_per_token);
  }
  if (routed) {
    p.Index("loom_port.model.expert_count", m.routed_experts->expert_count);
    p.Index("loom_port.model.experts_per_token",
            m.routed_experts->experts_per_token);
    p.KeyedLayerLookup("loom_port.config.layer_experts", experts);
    p.KeyedLayerLookup("loom_port.config.layer_shared_ffn", shared);
    p.KeyedLayerLookup("loom_port.config.layer_shared_router", shared_router);
  } else {
    p.KeyedLayerLookup("loom_port.config.layer_ffn", ffn);
  }
  return true;
}

bool EmitNemotronHFacts(Producer &p, const model::ModelDescriptor &m,
                        const ConfigurationSettings &o,
                        const model::ArchitectureSpec &spec,
                        const OrdinaryLayout &layout,
                        const OrdinaryEmbeddingFacts &embedding) {
  auto *error = p.error;
  if (!m.ssm || !m.routed_experts || m.layers.empty() || m.layers.size() > 64 ||
      m.embedding_width < 1024 || m.embedding_width > 8192 ||
      m.embedding_width % 128 || m.key_head_width != 128 ||
      m.value_head_width != 128 || !m.rope.width || m.rope.width > 128 ||
      m.rope.width % 2 || !PositiveF32(m.rms_epsilon) ||
      !PositiveF32(m.rope.base) || m.rope.scaling_factor != 1 ||
      (m.rope.scaling_kind != "linear" && m.rope.scaling_kind != "none"))
    return Fail(error, "unsupported Nemotron H numerical profile");
  const auto E = m.embedding_width, V = m.vocabulary_size;
  const auto H = m.key_head_width, W = m.ssm->inner_width;
  const auto D = m.ssm->state_width, G = m.ssm->key_heads;
  const auto N = m.ssm->value_heads, taps = m.ssm->convolution_kernel;
  const auto &x = *m.routed_experts;
  const auto F = x.feed_forward_width, S = x.shared_feed_forward_width;
  if (!W || !D || !G || !N || W % N || N % G || taps < 2 || taps > 8 ||
      x.expert_count < 32 || x.expert_count > 256 || x.experts_per_token < 1 ||
      x.experts_per_token > 8 || !F || !S)
    return Fail(error, "unsupported Nemotron H SSM or expert geometry");
  const uint64_t conv_width = W + 2 * G * D;
  const uint64_t input_width = W + conv_width + N;
  if (m.ssm->convolution_history_elements != (taps - 1) * conv_width ||
      m.ssm->recurrent_state_elements != D * W)
    return Fail(error, "inconsistent Nemotron H persistent state geometry");

  ConfigRows routes, attention, mamba, experts, shared;
  std::vector<LayerRotaryFacts> rotary;
  uint64_t attention_count = 0, recurrent_count = 0, expert_count = 0;
  uint64_t attention_query_width = 0, attention_kv_width = 0;
  for (size_t slot = 0; slot < m.layers.size(); ++slot) {
    const auto &l = m.layers[slot];
    if (l.index != slot ||
        !p.Tensor(l.tensors, "input_norm", E, 1, {0}, l.index))
      return Fail(error, "invalid Nemotron H layer identity or norm");
    if (l.kind == model::LayerKind::kAttention) {
      if (!l.attention_ordinal || *l.attention_ordinal != attention_count ||
          l.recurrent_ordinal || !l.kv_heads || l.feed_forward_width)
        return Fail(error, "invalid Nemotron H attention schedule");
      AttentionSizes sizes;
      ConfigRows row;
      if (!ComputeAttentionSizes(l.query_heads, l.kv_heads, H, H, &sizes,
                                 error) ||
          !BindCanonicalAttentionMatrices(p, l, E, sizes, row))
        return false;
      attention.push_back(row.front());
      if ((attention_query_width &&
           attention_query_width != sizes.query_width) ||
          (attention_kv_width && attention_kv_width != sizes.key_width))
        return Fail(error, "varying Nemotron attention geometry");
      attention_query_width = sizes.query_width;
      attention_kv_width = sizes.key_width;
      routes.push_back({0, l.index, attention_count++});
    } else if (l.kind == model::LayerKind::kMamba2) {
      if (!l.recurrent_ordinal || *l.recurrent_ordinal != recurrent_count ||
          l.attention_ordinal || l.kv_heads || l.feed_forward_width ||
          !p.Tensor(l.tensors, "mamba_convolution", taps, conv_width, {0},
                    l.index, 2) ||
          !p.Tensor(l.tensors, "mamba_convolution_bias", conv_width, 1, {0},
                    l.index) ||
          !p.Tensor(l.tensors, "mamba_dt_bias", N, 1, {0}, l.index) ||
          !p.TensorShape(l.tensors, "mamba_decay", {1, N}, {0}, l.index) ||
          !p.TensorShape(l.tensors, "mamba_skip", {1, N}, {0}, l.index) ||
          !p.TensorShape(l.tensors, "mamba_norm", {W / G, G}, {0}, l.index))
        return Fail(error, "invalid Nemotron H Mamba2 layer");
      CanonicalProjectionFacts input, output;
      if (!p.CanonicalProjection(l.tensors, "mamba_input", E, input_width,
                                 l.index, &input) ||
          !p.CanonicalProjection(l.tensors, "mamba_output", W, E, l.index,
                                 &output))
        return false;
      mamba.push_back({input.storage_tag, output.storage_tag,
                       input.weight_bytes, output.weight_bytes});
      attention.push_back({0, 0, 0, 0, 0, 0, 0, 0});
      routes.push_back({1, l.index, recurrent_count++});
    } else if (l.kind == model::LayerKind::kFeedForward) {
      if (l.attention_ordinal || l.recurrent_ordinal || l.kv_heads ||
          l.feed_forward_width != F ||
          !p.Tensor(l.tensors, "expert_router", E, x.expert_count, {0}, l.index,
                    2) ||
          !p.Tensor(l.tensors, "expert_correction_bias", x.expert_count, 1, {0},
                    l.index) ||
          !p.TensorShape(l.tensors, "expert_up", {E, F, x.expert_count},
                         {2, 6, 7, 8, 12, 13, 14}, l.index) ||
          !p.TensorShape(l.tensors, "expert_down", {F, E, x.expert_count},
                         {2, 6, 7, 8, 12, 13, 14}, l.index))
        return Fail(error, "invalid Nemotron H expert layer");
      CanonicalProjectionFacts up, down;
      if (!p.CanonicalProjection(l.tensors, "shared_up", E, S, l.index, &up) ||
          !p.CanonicalProjection(l.tensors, "shared_down", S, E, l.index,
                                 &down))
        return false;
      const auto &router = *Role(l.tensors, "expert_router");
      const auto &expert_up = *Role(l.tensors, "expert_up");
      const auto &expert_down = *Role(l.tensors, "expert_down");
      p.Projection(router, E, x.expert_count);
      p.Projection(expert_up, E, F);
      p.Projection(expert_down, F, E);
      experts.push_back({expert_up.storage_type, expert_down.storage_type,
                         expert_up.byte_size, expert_down.byte_size});
      shared.push_back({up.storage_tag, down.storage_tag, up.weight_bytes,
                        down.weight_bytes});
      attention.push_back({0, 0, 0, 0, 0, 0, 0, 0});
      routes.push_back({2, l.index, expert_count++});
    } else {
      return Fail(error, "unsupported Nemotron H layer kind");
    }
    rotary.push_back(
        {0, m.rope.width,
         float(-2 * std::log(l.rope_base ? l.rope_base : m.rope.base) /
               m.rope.width)});
  }
  if (!attention_count || !recurrent_count || !expert_count)
    return Fail(error, "Nemotron H requires all three layer kinds");

  uint64_t history_bytes, recurrent_bytes, layer_bytes, state_bytes;
  uint64_t plane_token_bytes, all_token_bytes, private_stride;
  if (!Product(m.ssm->convolution_history_elements, 4, &history_bytes) ||
      !Product(m.ssm->recurrent_state_elements, 4, &recurrent_bytes) ||
      !Sum(history_bytes, recurrent_bytes, &layer_bytes) ||
      !Product(recurrent_count, layer_bytes, &state_bytes) ||
      !Product(attention_kv_width, 1, &plane_token_bytes) ||
      !Product(2, plane_token_bytes, &plane_token_bytes) ||
      !Product(2 * m.layers.size(), plane_token_bytes, &all_token_bytes) ||
      !Sum(state_bytes, 256 + 2048 + 256, &private_stride))
    return Fail(error, "overflowing Nemotron H state allocation");

  EmitDecoderModelFacts(p, m, o, spec, attention_query_width,
                        attention_kv_width, embedding);
  EmitDecoderStateFacts(p, m, o, layout, m.layers.size(), attention_kv_width,
                        private_stride, 256, state_bytes);
  p.Index("loom_port.model.qk_prep_mode", 0);
  p.Index("loom_port.model.rope_adjacent", 0);
  p.Index("loom_port.model.attention_layer_count", attention_count);
  p.Index("loom_port.model.expert_count", x.expert_count);
  p.Index("loom_port.model.expert_width", F);
  p.Index("loom_port.model.experts_per_token", x.experts_per_token);
  p.Real("nemotron.model.expert_scale", float(spec.routing.corrected_scale));
  p.Index("nemotron.model.shared_width", S);
  p.Index("nemotron.model.rope_size", m.rope.width);
  p.Index("nemotron.model.mamba_inner", W);
  p.Index("nemotron.model.mamba_state", D);
  p.Index("nemotron.model.mamba_groups", G);
  p.Index("nemotron.model.mamba_heads", N);
  p.Index("nemotron.model.mamba_head_width", W / N);
  p.Index("nemotron.model.mamba_conv_width", conv_width);
  p.Index("nemotron.model.mamba_input_width", input_width);
  p.Index("nemotron.model.mamba_taps", taps);
  p.Index("nemotron.model.mamba_history_bytes", history_bytes);
  p.Index("nemotron.model.mamba_recurrent_bytes", recurrent_bytes);
  p.Index("nemotron.model.mamba_layer_bytes", layer_bytes);
  p.Index("qwen.model.kv_plane_token_bytes", plane_token_bytes);
  p.Index("qwen.model.target_kv_planes", 2 * m.layers.size());
  p.Index("qwen.model.target_kv_token_bytes", all_token_bytes);
  p.Index("qwen.model.hidden_capacity_bytes", 512 * E * 4);
  p.Index("qwen.model.projection_capacity_bytes",
          512 * std::max({W, input_width, attention_query_width}) * 4);
  p.Index("qwen.model.hidden_row_bytes", E * 4);
  p.Index("qwen.model.head_scratch_bytes", 1024);
  p.Index("qwen.model.logits_row_bytes", V * 4);
  p.Index("qwen.model.argmax_partial_row_bytes", ((V + 4095) / 4096) * 4);
  p.Index("qwen.model.embedding_row_bytes",
          Role(m.globals, "token_embedding")->byte_size / V);
  p.KeyedLayerLookup("loom_port.config.layer_route", routes);
  p.Lookup("loom_port.config.layer_attention", attention);
  p.LayerRotaryLookup(rotary);
  p.KeyedLayerLookup("nemotron.config.mamba_projections", mamba);
  p.KeyedLayerLookup("nemotron.config.experts", experts);
  p.KeyedLayerLookup("nemotron.config.shared", shared);
  p.facts.specialized_decode = o.token_capacity > 1;
  p.Index("runner.qwen38.specialized_decode", p.facts.specialized_decode);
  return true;
}
} // namespace hrx::loom_port::internal

namespace hrx::loom_port::internal {
bool EmitLoopFacts(Producer &p, const model::ModelDescriptor &m,
                   const ConfigurationSettings &s,
                   const model::ArchitectureSpec &spec,
                   const OrdinaryEmbeddingFacts &embedding) {
  auto *error = p.error;
  if (m.family != "inkling2_loop" || !m.inkling2 || !m.routed_experts ||
      m.layers.size() != 24 || m.stored_layer_count != 24 ||
      m.embedding_width != 2304 || !m.vocabulary_size ||
      m.key_head_width != 128 || m.value_head_width != 128 || m.rope.width ||
      m.rope.scaling_kind != "none" || !PositiveF32(m.rms_epsilon) || m.ssm ||
      m.short_convolution || m.low_rank_attention || m.vision_language ||
      m.decision || m.output_tied_to_embedding)
    return Fail(error, "unsupported Inkling numerical profile");
  const auto &f = *m.inkling2;
  const auto &e = *m.routed_experts;
  if (f.padded_vocabulary_size < 256 ||
      f.padded_vocabulary_size < m.vocabulary_size ||
      f.padded_vocabulary_size > 262144 || f.relative_width != 16 ||
      f.relative_extent != 1024 || f.convolution_taps != 4 ||
      f.residual_block_layers != 6 || f.loop_start != 6 || f.loop_end != 18 ||
      (f.loop_varying
           ? (f.legacy_loop_layout || !f.loop_passes || f.loop_passes > 6)
           : f.loop_passes != 3) ||
      f.loop_gate_rank != 64 || f.log_scale_floor != 8192 ||
      float(f.qk_clip) != float(22.627416610717773) || f.relative_clip != 8 ||
      float(f.log_scale_alpha) != float(.1) || f.expert_weights_scale != 8 ||
      f.situ_beta != 4 || f.situ_linear_beta != 25 ||
      f.final_logit_softcap != 30 || e.expert_count != 128 ||
      e.experts_per_token != 8 || e.feed_forward_width != 1152 ||
      e.shared_expert_count || e.shared_feed_forward_width ||
      e.leading_dense_layers)
    return Fail(error, "unsupported Inkling loop, attention or expert facts");
  const auto V = f.padded_vocabulary_size;
  const auto *output = Role(m.globals, "output");
  if (m.globals.size() != (f.legacy_loop_layout ? 7 : 5) ||
      (embedding.storage_tag != 8 && embedding.storage_tag != 12 &&
       embedding.storage_tag != 20 && embedding.storage_tag != 30) ||
      !output ||
      (output->storage_type != 8 && output->storage_type != 13 &&
       output->storage_type != 14) ||
      !p.TensorShape(m.globals, "embedding_norm", {2304}, {0}) ||
      !p.TensorShape(m.globals, "output_residual_query", {2304}, {0}))
    return Fail(error, "unsupported Inkling global bindings");
  if (f.legacy_loop_layout)
    for (const auto *role :
         {"loop_residual_queries", "loop_kv_residual_queries"})
      if (!p.TensorShape(m.globals, role,
                         {m.embedding_width, 2 * (f.loop_end - f.loop_start)},
                         {0}))
        return false;
  using Shape = std::vector<uint64_t>;
  std::map<std::string, Shape> common = {
      {"attention_gate", {2304, 3072}},
      {"query_clip", {128, 24}},
      {"relative_projection", {2304, 384}},
      {"relative_table", {16, 1024}},
      {"relative_clip", {16, 24}},
      {"sink_projection", {2304, 24}},
      {"key_convolution", {4, 1024}},
      {"value_convolution", {4, 1024}},
      {"attention_post_convolution", {4, 2304}},
      {"ffn_post_convolution", {4, 2304}},
      {"ffn_norm", {2304}},
      {"ffn_residual_query", {2304}},
      {"expert_router", {2304, 128}},
      {"expert_correction_bias", {128}},
      {"expert_gate_up", {2304, 2304, 128}},
      {"expert_down", {1152, 2304, 128}}};
  const std::set<std::string> dense_projections = {"attention_gate",
                                                   "relative_projection"};
  const std::set<std::string> narrow_projections = {
      "sink_projection", "key_dynamic_convolution",
      "value_dynamic_convolution"};
  std::map<std::string, ConfigRows> projections;
  ConfigRows attention;
  for (uint32_t i = 0; i < 24; ++i) {
    const auto &l = m.layers[i];
    const bool local = i % 6 != 5;
    if (l.index != i || l.kind != model::LayerKind::kAttention ||
        l.attention_ordinal != i || l.recurrent_ordinal ||
        l.convolution_ordinal || l.query_heads != 24 || l.kv_heads != 8 ||
        l.feed_forward_width != 1152 ||
        l.attention_window != (local ? 1024u : 0u) || l.rope_enabled ||
        l.rope_width)
      return Fail(error, "unsupported Inkling physical layer facts");
    auto shapes = common;
    if (local) {
      shapes["input_norm"] = {2304};
      if (i)
        shapes["attention_residual_query"] = {2304};
    } else {
      for (const auto *role :
           {"query_input_norm", "key_input_norm", "value_input_norm"})
        shapes[role] = {2304};
      shapes["attention_residual_query"] = {2304, 3};
      shapes["key_dynamic_convolution"] = {2304, 32};
      shapes["value_dynamic_convolution"] = {2304, 32};
    }
    const auto *gate = Role(l.tensors, "expert_gate_up");
    const auto *down = Role(l.tensors, "expert_down");
    if (!gate || !down)
      return Fail(error, "missing Inkling expert weights");
    const auto gate_tag = gate->storage_type;
    const auto down_tag = down->storage_type;
    const bool paired =
        gate_tag == down_tag && (gate_tag == 8 || gate_tag == 40);
    const auto in = [](auto tag, std::initializer_list<uint32_t> tags) {
      return std::find(tags.begin(), tags.end(), tag) != tags.end();
    };
    const bool mixed =
        in(gate_tag, {8, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 29, 42}) &&
        in(down_tag, {6, 7, 8, 20, 42}) &&
        gate->normalized_extents[0] % 256 == 0 &&
        down->normalized_extents[0] % (down_tag == 42 ? 64 : 32) == 0;
    if (!paired && !mixed)
      return Fail(error, "unsupported Inkling SiTU expert codec pair");
    if (gate->storage_type == 40) {
      shapes["expert_gate_up_scale"] = {128};
      shapes["expert_down_scale"] = {128};
    }
    if (i >= 6 && i < 18) {
      if (!f.legacy_loop_layout)
        shapes["loop_message_query"] = {2304, 4};
      for (const auto *kind : {"q", "k", "v", "ffn"}) {
        const auto prefix = std::string("loop_") + kind;
        shapes[prefix + "_down"] = {4608, 64};
        shapes[prefix + "_gain"] = {64, 2304};
        shapes[prefix + "_forget"] = {64, 2304};
      }
    }
    if (l.tensors.size() != shapes.size() + 4)
      return Fail(error, "Inkling requires exact physical layer roles");
    if (!BindCanonicalAttentionMatrices(p, l, 2304, {3072, 1024, 1024, 3072},
                                        attention,
                                        {1, 8, 12, 13, 14, 20, 23, 30}))
      return false;
    for (const auto &entry : shapes) {
      const auto &role = entry.first;
      const auto &shape = entry.second;
      const auto *t = Role(l.tensors, role);
      if (!t)
        return Fail(error, "missing Inkling tensor role: " + role);
      const auto bind = [&](std::initializer_list<uint32_t> formats) {
        switch (shape.size()) {
        case 1:
          return p.TensorShape(l.tensors, role, {shape[0]}, formats, i);
        case 2:
          return p.TensorShape(l.tensors, role, {shape[0], shape[1]}, formats,
                               i);
        default:
          return p.TensorShape(l.tensors, role, {shape[0], shape[1], shape[2]},
                               formats, i);
        }
      };
      if (dense_projections.count(role)) {
        if (!bind({1, 8, 12, 13, 14, 20, 23, 30}))
          return false;
      } else if (narrow_projections.count(role)) {
        if (!bind({0, 1, 8, 12, 20, 30}))
          return false;
      } else if (role.rfind("loop_", 0) == 0 && role != "loop_message_query") {
        const bool down_projection =
            role.size() >= 5 && role.compare(role.size() - 5, 5, "_down") == 0;
        if (!(down_projection ? bind({0, 8, 12}) : bind({0, 6, 8})))
          return false;
      } else if (!bind({role == "expert_gate_up" || role == "expert_down"
                            ? t->storage_type
                            : 0u})) {
        return false;
      }
      const auto tag = t->storage_type;
      if (shape.size() == 2) {
        projections[role].resize(24, {0, 0});
        projections[role][i] = {tag, t->byte_size};
        if (dense_projections.count(role) || narrow_projections.count(role) ||
            (tag == 12 && role.rfind("loop_", 0) == 0))
          p.Projection(*t, shape[0], shape[1]);
      }
      if (role == "expert_gate_up" || role == "expert_down") {
        projections[role].resize(24, {0, 0});
        projections[role][i] = {tag, t->byte_size};
      }
    }
  }
  EmitDecoderRootFacts(p, m, s, spec, embedding);
  p.Index("inkling2.model.padded_vocabulary_size", V);
  p.Index("inkling2.model.legacy_loop_layout", f.legacy_loop_layout);
  p.Index("inkling2.model.loop_start", f.loop_start);
  p.Index("inkling2.model.loop_passes", f.loop_passes);
  p.Index("inkling2.model.loop_query_rows", 2 * (f.loop_end - f.loop_start));
  EmitDecoderAttentionFacts(p, m, spec, 3072, 1024);
  OrdinaryLayout layout;
  if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                             error))
    return false;
  // Native storage keeps row-private views and recurrent slots in one private
  // interval. Put convolution history before paged KV, as in other recurrent
  // ordinary families, so that interval never encloses cache planes.
  const auto history_origin = (layout.cache_base + 255) / 256 * 256;
  const auto visits =
      m.layers.size() + (f.loop_passes - 1) * (f.loop_end - f.loop_start);
  constexpr uint64_t slot_bytes = 79872;
  const auto history_bytes = visits * slot_bytes;
  const auto base = history_origin + history_bytes;
  p.Index("inkling2.convolution.history_base", history_origin, "offset");
  p.Index("inkling2.convolution.slot_bytes", slot_bytes, "offset");
  EmitDecoderStateFacts(p, m, s, layout, visits, 1024, base, history_origin,
                        history_bytes, V);
  p.Lookup("loom_port.config.layer_attention", attention);
  for (const auto &[role, rows] : projections)
    p.Lookup("loom_port.config.inkling2_" + role, rows);
  return true;
}
} // namespace hrx::loom_port::internal

namespace hrx::loom_port::internal {
bool AdmitDecisionFacts(const model::ModelDescriptor &m, std::string *error) {
  if (m.family != "lfm3-d1" || !m.decision || m.decision->type != "lfm3-d1" ||
      m.embedding_width != 2048 || m.vocabulary_size != 128000 ||
      m.layers.size() != 24 || m.key_head_width != 128 ||
      m.value_head_width != 128 || !m.output_tied_to_embedding ||
      m.rope.base != 1e6)
    return Fail(error, "unsupported finite D1 task or backbone geometry");
  const auto &d = *m.decision;
  if (!PositiveF32(d.noul_temperature) || !PositiveF32(d.choice_temperature) ||
      !PositiveF32(d.score_temperature) ||
      float(d.noul_temperature) != float(d.choice_temperature) ||
      float(d.noul_temperature) != float(d.score_temperature))
    return Fail(error,
                "finite D1 requires equal positive F32 task temperatures");
  const auto *embedding = Role(m.globals, "token_embedding");
  const auto *output = Role(m.globals, "output");
  if (!embedding || !output || embedding->storage_type != 14 ||
      !SameTensor(*embedding, *output))
    return Fail(error, "finite D1 requires the tied Q6 embedding/output table");
  for (const auto &l : m.layers) {
    const bool attention = l.index >= 2 && l.index % 2 == 0;
    const uint64_t window = attention && l.index % 4 == 0 ? 256 : 0;
    if (l.feed_forward_width != 7680 || l.query_heads != 16 ||
        l.kind != (attention ? model::LayerKind::kAttention
                             : model::LayerKind::kShortConvolution) ||
        l.kv_heads != (attention ? 4u : 0u) || l.attention_window != window ||
        (attention && l.rope_base != (window ? 1e4 : 1e6)))
      return Fail(error, "unsupported finite D1 layer order or geometry");
  }
  return true;
}
bool EmitDecisionPacketFacts(Producer &p, const model::ModelDescriptor &m,
                             const ConfigurationSettings &s) {
  auto *error = p.error;
  uint64_t ids_bytes, ranges_bytes, ranges_origin, questions_origin,
      groups_origin, labels_origin, input_bytes;
  if (!Product(s.context_capacity, 4, &ids_bytes) ||
      !Product(s.context_capacity, 12, &ranges_bytes) ||
      !Sum(16, ids_bytes, &ranges_origin) ||
      !Sum(ranges_origin, ranges_bytes, &questions_origin) ||
      !Sum(questions_origin, 32 * 12, &groups_origin) ||
      !Sum(groups_origin, 256 * 8, &labels_origin) ||
      !Sum(labels_origin, 2048 * 8, &input_bytes))
    return Fail(error, "D1 packet extent overflow");
  p.Index("d1.model.question_capacity", 32);
  p.Index("d1.model.group_capacity", 256);
  p.Index("d1.model.label_capacity", 2048);
  p.Real("d1.model.temperature", float(m.decision->noul_temperature));
  p.Index("d1.packet.ids_origin", 16, "offset");
  p.Index("d1.packet.token_ranges_origin", ranges_origin, "offset");
  p.Index("d1.packet.question_ranges_origin", questions_origin, "offset");
  p.Index("d1.packet.group_ranges_origin", groups_origin, "offset");
  p.Index("d1.packet.label_records_origin", labels_origin, "offset");
  p.Index("d1.packet.input_bytes", input_bytes, "offset");
  p.Index("d1.packet.output_bytes", 256 * 4, "offset");
  return true;
}
} // namespace hrx::loom_port::internal
