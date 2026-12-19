// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/architectures/geometry.h"
#include "lib/loom_port/architectures/layer_values.h"
#include "lib/loom_port/architectures/ordinary_decoder.h"
#include "lib/loom_port/architectures/ffn_binding.h"
#include "lib/loom_port/rotary_frequencies.h"
#include "tools/model/architecture_spec.h"
#include <algorithm>
#include <cstring>
#include <set>
#include <string_view>

namespace hrx::loom_port::internal {
bool ValidateTextOnlyVisionFacts(const model::ModelDescriptor &m,
                                 bool interleaved, std::string *error) {
  if (!m.vision_language ||
      m.vision_language->interleaved_rope != interleaved ||
      m.vision_language->deepstack_layers > m.layers.size() ||
      (!interleaved && m.vision_language->deepstack_layers))
    return Fail(error, "unsupported text-only VL source profile");
  uint64_t total = 0;
  for (const auto section : m.vision_language->rope_sections) {
    if (section > 64)
      return Fail(error, "invalid text-only M-RoPE section extent");
    total += section;
  }
  if (total != 64 || m.key_head_width != 128 || m.value_head_width != 128 ||
      m.rope.width != 128)
    return Fail(error, "unsupported text-only M-RoPE head/section geometry");
  return true;
}
bool BindCanonicalAttentionMatrices(
    Producer &p, const model::LayerDescriptor &layer, uint64_t hidden,
    const AttentionSizes &sizes, ConfigRows &rows,
    std::initializer_list<uint32_t> formats, const char *encoding_error) {
  const char *roles[] = {"query", "key", "value", "attention_output"};
  const uint64_t inputs[] = {hidden, hidden, hidden, sizes.output_input_width};
  const uint64_t outputs[] = {sizes.query_width, sizes.key_width,
                              sizes.value_width, hidden};
  CanonicalProjectionFacts operands[4];
  for (size_t i = 0; i < 4; ++i) {
    if (formats.size()) {
      const auto *tensor = Role(layer.tensors, roles[i]);
      if (!tensor || std::find(formats.begin(), formats.end(),
                               tensor->storage_type) == formats.end())
        return Fail(p.error, encoding_error);
    }
    if (!p.CanonicalProjection(layer.tensors, roles[i], inputs[i], outputs[i],
                               layer.index, &operands[i]))
      return false;
  }
  AppendAttentionRow(rows,
                     {hidden, sizes.query_width, sizes.key_width,
                      sizes.value_width, sizes.output_input_width,
                      operands[0].storage_tag, operands[1].storage_tag,
                      operands[2].storage_tag, operands[3].storage_tag,
                      operands[0].weight_bytes, operands[1].weight_bytes,
                      operands[2].weight_bytes, operands[3].weight_bytes});
  return true;
}
void EmitModelRootFacts(Producer &p, const model::ModelDescriptor &m,
                        const ConfigurationSettings &s, uint64_t vocabulary,
                        double epsilon) {
  p.Index("loom_port.model.hidden_size", m.embedding_width);
  p.Index("loom_port.model.vocabulary_size", vocabulary);
  p.Index("loom_port.model.layer_count", m.layers.size());
  p.Real("loom_port.model.rms_epsilon", float(epsilon));
  p.Index("loom_port.model.token_capacity", s.token_capacity);
  p.Index("loom_port.model.context_capacity", s.context_capacity);
}
void EmitDecoderRootFacts(Producer &p, const model::ModelDescriptor &m,
                          const ConfigurationSettings &s,
                          const model::ArchitectureSpec &spec,
                          const OrdinaryEmbeddingFacts &embedding) {
  EmitModelRootFacts(p, m, s, m.vocabulary_size,
                     spec.layout.norm.epsilon.value_or(m.rms_epsilon));
  if (spec.layout.norm.grouped_rms)
    p.Index("loom_port.model.rms_norm_groups", m.rms_norm_groups);
  p.Index("loom_port.model.embedding_tag", embedding.storage_tag);
  p.Index("loom_port.model.embedding_weight_bytes", embedding.weight_bytes);
  const double embedding_scale =
      spec.sqrt_embedding
          ? std::sqrt(double(m.embedding_width))
          : (m.decoder_scales ? m.decoder_scales->embedding : 1.0);
  p.Real("loom_port.model.embedding_scale", float(embedding_scale));
  p.Index("loom_port.model.initial_embedding_norm_fusion",
          !spec.layout.learned_positions && !spec.mixer.repeated_stack);
  const auto &head = *Role(m.globals, "output");
  p.Index("loom_port.model.output_weight_bytes", head.byte_size);
  const auto tag = head.storage_type;
  const bool canonical =
      spec.output.arithmetic == model::ArithmeticMode::kCanonicalQ8;
  const auto arithmetic = tag == 0 || tag == 1 || tag == 30
                              ? model::ArithmeticMode::kOriginalF32
                          : !canonical && (tag == 12 || tag == 14)
                              ? model::ArithmeticMode::kCompatibleQ8
                              : model::ArithmeticMode::kCanonicalQ8;
  p.Index("loom_port.model.output_arithmetic",
          static_cast<uint64_t>(arithmetic));
  p.Index("loom_port.model.output_tag", tag);
  p.Index("loom_port.model.tie_word_embeddings", m.output_tied_to_embedding);
}
void EmitDecoderAttentionFacts(Producer &p, const model::ModelDescriptor &m,
                               const model::ArchitectureSpec &spec, uint64_t Q,
                               uint64_t KV) {
  const auto H = m.key_head_width;
  const auto QH = m.layers.front().query_heads;
  uint64_t KH = 0;
  for (const auto &l : m.layers)
    if (l.kind == model::LayerKind::kAttention) {
      KH = l.kv_heads;
      break;
    }
  p.Index("loom_port.model.query_size", Q);
  p.Index("loom_port.model.kv_size", KV);
  p.Index("loom_port.model.query_heads", QH);
  p.Index("loom_port.model.kv_heads", KH);
  p.Index("loom_port.model.head_size",
          spec.attention.geometry == model::AttentionGeometry::kLowRank ? 128
                                                                        : H);
}
void EmitDecoderModelFacts(Producer &p, const model::ModelDescriptor &m,
                           const ConfigurationSettings &s,
                           const model::ArchitectureSpec &spec, uint64_t Q,
                           uint64_t KV,
                           const OrdinaryEmbeddingFacts &embedding) {
  EmitDecoderRootFacts(p, m, s, spec, embedding);
  EmitDecoderAttentionFacts(p, m, spec, Q, KV);
  const auto H = m.key_head_width;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  p.Real("loom_port.model.rope_log_step",
         m.rope.width ? float(-2 * std::log(m.rope.base) / m.rope.width) : 0);
  const bool adjacent = spec.rotary == model::DecoderRotary::kAdjacent;
  uint64_t stationary_pairs = 0;
  if (m.family == "qwen3vlmoe" && m.vision_language) {
    // llama.cpp expands text positions to [p, p, p, 0]. Interleaved
    // channels outside their section use the stationary fourth coordinate.
    const auto &sections = m.vision_language->rope_sections;
    for (uint64_t pair = 0; pair < 64; ++pair)
      if (pair >= 3 * sections[pair % 3])
        stationary_pairs |= uint64_t{1} << pair;
  }
  if (!adjacent && !spec.mixer.required_frequencies &&
      !spec.mixer.optional_neox_frequencies && H == 128 && m.rope.width == H &&
      m.rope.scaling_kind != "yarn")
    p.text << EmitOrdinaryRotaryFrequencies(
        H, float(-2 * std::log(m.rope.base) / m.rope.width), stationary_pairs);
  const bool yarn = m.rope.scaling_kind == "yarn";
  p.Index("loom_port.model.rope_yarn", yarn);
  p.Real("loom_port.model.rope_factor",
         yarn || absorbed ? float(m.rope.scaling_factor) : 1);
  p.Real("loom_port.model.rope_correction_low", yarn ? m.rope.yarn_low : 0);
  p.Real("loom_port.model.rope_correction_high", yarn ? m.rope.yarn_high : 0);
  p.Real("loom_port.model.rope_amplitude",
         yarn ? m.rope.yarn_amplitude
         : (absorbed || m.rope.scaling_kind == "longrope")
             ? m.rope.longrope_amplitude
             : 1);
  p.Real("loom_port.model.query_prescale",
         spec.attention.query_prescale ? 1.0f / std::sqrt(float(H)) : 1.0f);
  p.Real("loom_port.model.attention_scale",
         spec.attention.query_prescale ? 1.0f
         : absorbed                    ? m.low_rank_attention->score_scale
         : m.decoder_scales            ? float(m.decoder_scales->attention)
         : m.repeated_stack && m.repeated_stack->attention_scale
             ? float(m.repeated_stack->attention_scale)
         : spec.attention.geometry == model::AttentionGeometry::kLowRank
             ? 1.0f / std::sqrt(float(H))
             : float(1 / std::sqrt(double(H))));
}
void EmitDecoderStateFacts(Producer &p, const model::ModelDescriptor &m,
                           const ConfigurationSettings &s,
                           const OrdinaryLayout &layout, uint64_t na,
                           uint64_t KV, uint64_t base, uint64_t historybase,
                           uint64_t historybytes, uint64_t output_capacity,
                           uint64_t planes_per_layer) {
  const auto E = m.embedding_width, V = m.vocabulary_size;
  p.Index("loom_port.attention.cache_capacity", s.context_capacity);
  p.Index("loom_port.attention.pool_capacity", layout.pool_capacity);
  p.Index("loom_port.attention.cache_base", base, "offset");
  p.Index("loom_port.attention.map_origin", 2048, "offset");
  p.Index("qwen38.greedy_argmax.output_capacity",
          output_capacity ? output_capacity : V);
  p.OrdinaryPreparation(E, na, KV, layout.history_capacity, s.token_capacity,
                        s.context_capacity, layout.pool_capacity, base, 2048,
                        historybase, historybytes, planes_per_layer);
}
namespace {
bool EmitDecoderBaseFacts(Producer &p, const model::ModelDescriptor &m,
                          const ConfigurationSettings &s,
                          const model::ArchitectureSpec &spec, uint64_t Q,
                          uint64_t KV, const OrdinaryEmbeddingFacts &embedding,
                          const ConfigRows &attention, uint64_t na, uint64_t nc,
                          bool decision) {
  EmitDecoderModelFacts(p, m, s, spec, Q, KV, embedding);
  const auto E = m.embedding_width;
  const auto taps = spec.mixer.shortconv_taps;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  if (taps)
    p.Index("loom_port.model.attention_layer_count", na);
  if (spec.mixer.repeated_stack) {
    if (!m.repeated_stack || !m.repeated_stack->passes || !na ||
        m.repeated_stack->passes > 512 / na)
      return Fail(p.error, "invalid repeated decoder stack");
    p.Index("loom_port.decoder.stack_passes", m.repeated_stack->passes);
    p.Index("loom_port.decoder.stack_norm_between",
            m.repeated_stack->normalize_between);
    na *= m.repeated_stack->passes;
  }
  if (!decision) {
    OrdinaryLayout layout;
    if (!ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &layout,
                               p.error))
      return false;
    uint64_t base = layout.cache_base, historybase = 256, historybytes = 4;
    if (taps) {
      uint64_t kvbytes, aligned, arena_end;
      KvStorageSizes storage;
      ShortConvSizes convolution;
      if (!ComputeKvStorageSizes(KV, KV, layout.pool_capacity, 2, &storage,
                                 nullptr) ||
          !ComputeShortConvSizes(taps, E, &convolution, nullptr) ||
          !Product(na, storage.layer_bytes, &kvbytes) ||
          !Product(nc, convolution.history_bytes, &historybytes) ||
          !Sum(base, 255, &aligned))
        return Fail(p.error, "hybrid state extent overflow");
      historybase = aligned & ~uint64_t(255);
      if (!Sum(historybase, historybytes, &base) ||
          !Sum(base, kvbytes, &arena_end))
        return Fail(p.error, "hybrid state extent overflow");
      p.Index("loom_port.shortconv.taps", taps);
      p.Index("loom_port.shortconv.history_base", historybase, "offset");
    }
    if (m.vector_decay) {
      const auto &kda = *m.vector_decay;
      const uint64_t channels = m.layers.front().query_heads * kda.width;
      const uint64_t history = 4 * 3 * channels * (kda.taps - 1);
      const uint64_t state = 4 * channels * kda.width;
      const uint64_t stride = (history + state + 255) & ~uint64_t(255);
      historybase = (base + 255) & ~uint64_t(255);
      if (!Product(nc, stride, &historybytes) ||
          !Sum(historybase, historybytes, &base))
        return Fail(p.error, "vector-decay state extent overflow");
      p.Index("loom_port.kda.history_origin", historybase, "offset");
      p.Index("loom_port.kda.history_bytes", history, "offset");
      p.Index("loom_port.kda.layer_stride", stride, "offset");
      p.Index("loom_port.kda.width", kda.width);
      p.Index("loom_port.kda.taps", kda.taps);
      p.Real("loom_port.kda.lower_bound", kda.lower_bound);
    }
    if (s.dflash && m.family == "muse-glimmer") {
      // DFlash uses the Qwen transaction header, including 512 history IDs
      // and a progress record, even when the target has no recurrent layers.
      base = std::max(base, uint64_t(256 + 2048 + 256));
      const auto V = m.vocabulary_size;
      p.Index("qwen.model.hidden_capacity_bytes", s.token_capacity * E * 4);
      p.Real("qwen.model.hidden_divisor", float(E));
      p.Index("qwen.model.hidden_q8_row_bytes", E / 128 * 144);
      p.Index("qwen.model.logits_row_bytes", V * 4);
      p.Index("qwen.model.argmax_partial_row_bytes", ((V + 4095) / 4096) * 4);
      p.Index("qwen.model.target_kv_planes", na * 2);
      p.Index("qwen.model.kv_plane_token_bytes", KV * 2);
    }
    EmitDecoderStateFacts(p, m, s, layout, na, KV, base, historybase,
                          historybytes, 0, absorbed ? 1 : 2);
  }
  p.Lookup(absorbed ? "loom_port.config.absorbed_attention"
           : spec.attention.geometry == model::AttentionGeometry::kLowRank
               ? "loom_port.config.minicpm3_attention"
               : "loom_port.config.layer_attention",
           attention);
  return true;
}
} // namespace
namespace {
bool UsesSharedDecoderFfn(const model::ArchitectureSpec &spec) {
  return spec.routing.shared_decoder;
}

// Admission mirrors the existing selected routing operation, never a model
// checkpoint name. General expert kernels do not broaden a narrower caller.
bool CheckDecoderRouting(const model::ModelDescriptor &m,
                         const model::ArchitectureSpec &spec,
                         std::string *error) {
  if (!m.routed_experts)
    return Fail(error, "missing routed expert facts");
  const auto &e = *m.routed_experts;
  const auto E = m.embedding_width, F = e.feed_forward_width;
  const auto X = e.expert_count, T = e.experts_per_token;
  const bool fixed_partial =
      spec.rope_schedule.layers == model::LayerRope::kFixedPartial;
  const bool corrected =
      spec.routing.dispatch == model::RoutingDispatch::kCorrectedTop8;
  const bool corrected4 =
      spec.routing.dispatch == model::RoutingDispatch::kCorrectedTop4;
  const bool preweighted =
      spec.routing.dispatch == model::RoutingDispatch::kPreweightedTop1;
  const bool selected_profile =
      E >= 2048 && E <= (fixed_partial ? 4096 : 3072) && E % 256 == 0 &&
      F >= 512 && F <= 1536 && F % 128 == 0 && X >= 64 && X <= 256 &&
      X % 64 == 0 && T >= 4 && T <= 8 && T % 2 == 0;
  const bool yarn = m.rope.scaling_kind == "yarn" && m.rope.original_context;
  const bool factored_partial =
      spec.rope_schedule.layers == model::LayerRope::kFactoredPartial;
  const bool full_shared = UsesSharedDecoderFfn(spec);
  const bool shared_gate =
      spec.routing.dispatch == model::RoutingDispatch::kGatedShared;
  // The shared decoder's routed branch uses the indexed expert fallback
  // in direct_routed.loom, including widths outside grouped tile schedules.
  const bool full_shared_profile = full_shared && E >= 2048 && E <= 4096 &&
                                   E % 256 == 0 && F >= 512 && F <= 16384 &&
                                   F % 128 == 0 && X >= 32 && X <= 256 &&
                                   T >= 4 && T <= 8 && T % 2 == 0 && !yarn;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  if (absorbed)
    return (E >= 512 && E <= 8192 && E % 256 == 0 && F >= 256 && F <= 8192 &&
            F % 128 == 0 && X >= 32 &&
            (X <= 256 || (spec.mixer.vector_decay && E >= 2048 && X <= 512)) &&
            (!spec.mixer.vector_decay || E < 2048 || F >= 512) && X % 32 == 0 &&
            T >= 4 && T <= 8 && T % 2 == 0 &&
            e.leading_dense_layers < m.layers.size() && e.shared_expert_count &&
            e.shared_feed_forward_width &&
            e.shared_feed_forward_width <= 32768 &&
            e.shared_feed_forward_width % 128 == 0 &&
            std::isfinite(e.weight_scale) && e.weight_scale > 0 &&
            e.expert_groups && e.expert_groups <= X / 2 &&
            X % e.expert_groups == 0 && e.selected_groups &&
            e.selected_groups <= e.expert_groups &&
            T <= e.selected_groups * (X / e.expert_groups) &&
            (e.scoring_function == 1 || e.scoring_function == 2))
               ? true
               : Fail(error,
                      "unsupported absorbed decoder expert geometry or policy");
  bool supported = false;
  switch (spec.routing.dispatch) {
  case model::RoutingDispatch::kRmsRouted:
    if (std::string_view(spec.backbone) == "llama") {
      supported = E >= 2048 && E <= 8192 && E % 256 == 0 && F >= 512 &&
                  F <= 16384 && F % 128 == 0 && X > 0 && X <= 256 && T > 0 &&
                  T <= 16 && T <= X && !yarn;
      break;
    }
    [[fallthrough]];
  case model::RoutingDispatch::kEncoded:
    supported = full_shared_profile || selected_profile;
    break;
  case model::RoutingDispatch::kGatedShared:
    supported = full_shared_profile;
    break;
  case model::RoutingDispatch::kDirect:
    supported = selected_profile && yarn;
    break;
  case model::RoutingDispatch::kCorrectedTop8: {
    const bool corrected_shared =
        full_shared_profile &&
        (spec.routing.score == model::RoutingScore::kSoftmax || X % 32 == 0);
    const bool corrected_profile = E >= 2048 && E <= 4096 && E % 256 == 0 &&
                                   F >= 512 && F <= 3072 && F % 128 == 0 &&
                                   X >= 32 && X <= 256 && X % 32 == 0 &&
                                   T > 0 && T <= 16 && T <= X;
    if (spec.routing.expert_groups) {
      // The grouped provider in grouped_sigmoid_routing.loom is selected
      // only at X=256, T=8. Other sizes would silently use ungrouped routing.
      supported =
          full_shared_profile && m.rope.width == 64 && X == 256 && T == 8;
    } else if (spec.attention.geometry ==
               model::AttentionGeometry::kAsymmetric) {
      supported = corrected_shared;
    } else if (factored_partial) {
      // routed_selection.loom supplies a general corrected sigmoid bank and
      // a separate wide bank with an exact X/T contract.
      const bool bank =
          (X >= 32 && X <= 256 && X % 32 == 0 && T >= 1 && T <= 16 && T <= X) ||
          (X == 288 && T == 8);
      supported = m.rope.width == 64 && E >= 2048 && E <= 4096 &&
                  E % 256 == 0 && F >= 512 && F <= 16384 && F % 128 == 0 &&
                  bank && e.shared_expert_count == 1 &&
                  e.shared_feed_forward_width == F && !yarn;
    } else {
      supported = (m.rope.width == 128 &&
                   (corrected_shared || (corrected_profile && !yarn))) ||
                  (m.rope.width == 64 && corrected_profile &&
                   (fixed_partial ? !yarn : yarn));
    }
    break;
  }
  case model::RoutingDispatch::kCorrectedTop4:
    // The selected router accepts whole waves of experts; expert byte
    // extents and the shortconv width are checked separately.
    supported = E >= 512 && E <= 8192 && E % 256 == 0 && F >= 256 &&
                F <= 8192 && F % 256 == 0 && X >= 32 && X <= 256 &&
                X % 32 == 0 && T >= 4 && T <= 8 && T % 2 == 0;
    break;
  case model::RoutingDispatch::kMxfp4:
    // gpt-oss/ffn.loom and the grouped MXFP4 providers use fixed views for
    // both phases, even though the singleton MXFP4 leaf is more general.
    supported = E == 2880 && F == 2880 && X == 32 && T == 4;
    break;
  case model::RoutingDispatch::kPreweightedTop1:
    // The top-1 router has 256 lanes. Its grouped expert consumer accepts
    // the 16-expert bank and banks of 32 through 256.
    supported =
        E >= 512 && E <= 5120 && E % 256 == 0 && F >= 256 && F <= 8192 &&
        F % 256 == 0 && (X == 16 || (X >= 32 && X <= 256)) && T == 1 &&
        e.shared_expert_count == 1 && e.shared_feed_forward_width == F &&
        !e.leading_dense_layers && !yarn;
    break;
  default:
    break;
  }
  if (!supported || e.leading_dense_layers >= m.layers.size() ||
      (spec.shared_experts
           ? ((!corrected && !shared_gate &&
               (!e.shared_expert_count ||
                e.shared_feed_forward_width % e.shared_expert_count)) ||
              !e.shared_feed_forward_width ||
              e.shared_feed_forward_width > 32768 ||
              e.shared_feed_forward_width % (fixed_partial ? 128 : 256) ||
              (!full_shared && !corrected && !preweighted &&
               !e.leading_dense_layers) ||
              (shared_gate &&
               (e.shared_expert_count || e.leading_dense_layers)))
           : ((!corrected4 && e.shared_expert_count) ||
              e.shared_feed_forward_width ||
              (spec.routing.dispatch !=
                   model::RoutingDispatch::kCorrectedTop4 &&
               !spec.routing.default_dense_layers && e.leading_dense_layers))))
    return Fail(error, "unsupported selected routing operation geometry");
  return true;
}
bool BindDecoderExpertLayer(Producer &p, const model::LayerDescriptor &l,
                            const model::ModelDescriptor &m,
                            const model::ArchitectureSpec &spec,
                            ConfigRows &dense, ConfigRows &experts,
                            ConfigRows &shared, ConfigRows &routers) {
  const auto &e = *m.routed_experts;
  const auto E = m.embedding_width, F = e.feed_forward_width,
             X = e.expert_count;
  const bool corrected =
      spec.routing.dispatch == model::RoutingDispatch::kCorrectedTop8;
  const bool corrected4 =
      spec.routing.dispatch == model::RoutingDispatch::kCorrectedTop4;
  if (corrected4) {
    const bool dense_layer = l.index < e.leading_dense_layers;
    for (const auto &b : l.tensors) {
      const bool expert_role = b.role == "expert_router" ||
                               b.role == spec.expert_correction_role ||
                               b.role == "expert_gate" ||
                               b.role == "expert_up" || b.role == "expert_down";
      const bool dense_role =
          b.role == "ffn_gate" || b.role == "ffn_up" || b.role == "ffn_down";
      if ((dense_layer && expert_role) || (!dense_layer && dense_role))
        return Fail(p.error,
                    "unexpected dense/routed feed-forward tensor role");
    }
  }
  const bool full_shared = UsesSharedDecoderFfn(spec);
  if (l.index < e.leading_dense_layers) {
    if (full_shared) {
      if (!l.feed_forward_width || l.feed_forward_width > 32768 ||
          l.feed_forward_width % 32 ||
          !BindCanonicalFfnProjections(p, l, E, dense))
        return false;
      experts.push_back(std::vector<uint64_t>(6, 0));
      shared.push_back(std::vector<uint64_t>(7, 0));
      return true;
    }
    if (corrected4) {
      if (!BindCanonicalFfnProjections(p, l, E, dense))
        return false;
      experts.push_back(std::vector<uint64_t>(6, 0));
      return true;
    }
    if (corrected) {
      const auto alignment =
          spec.rope_schedule.layers == model::LayerRope::kFixedPartial ? 32
                                                                       : 256;
      if (l.feed_forward_width < 256 || l.feed_forward_width > 32768 ||
          l.feed_forward_width % alignment ||
          !BindCanonicalFfnProjections(p, l, E, dense))
        return false;
      experts.push_back(std::vector<uint64_t>(6, 0));
      shared.push_back(std::vector<uint64_t>(7, 0));
      return true;
    }
    return l.feed_forward_width && l.feed_forward_width <= 32768 &&
           l.feed_forward_width % 256 == 0 &&
           BindFfnProjections(p, l, E, {2, 3, 6, 7, 8, 12, 13, 14, 20, 23, 41},
                              dense);
  }
  if (((spec.shared_experts || spec.expert_bias) && !corrected &&
       l.feed_forward_width != F) ||
      !p.Tensor(l.tensors, "expert_router", E, X,
                (spec.shared_experts && !corrected && !full_shared)
                    ? std::initializer_list<uint32_t>{0, 30}
                    : std::initializer_list<uint32_t>{0},
                l.index, 2))
    return false;
  if (spec.expert_correction_role &&
      (spec.attention.geometry != model::AttentionGeometry::kAbsorbedLowRank ||
       Role(l.tensors, spec.expert_correction_role)) &&
      !p.Tensor(l.tensors, spec.expert_correction_role, X, 1, {0}, l.index))
    return false;
  const auto &formats = spec.routing.ExpertFormats();
  if (spec.expert_bias) {
    if (!p.Tensor(l.tensors, "expert_router_bias", X, 1, {0}, l.index))
      return false;
    for (const auto *role : {"expert_gate", "expert_up"})
      if (!p.TensorShape(l.tensors, role, {E, F, X}, formats.expert_gate_up,
                         l.index))
        return false;
    if (!p.TensorShape(l.tensors, "expert_down", {E, F, X}, formats.expert_down,
                       l.index))
      return false;
    const auto &gate = *Role(l.tensors, "expert_gate");
    const auto &up = *Role(l.tensors, "expert_up");
    const auto &down = *Role(l.tensors, "expert_down");
    if (gate.storage_type != up.storage_type ||
        gate.storage_type != down.storage_type)
      return Fail(p.error, "biased expert matrices must share a storage codec");
    experts.push_back(
        {gate.storage_type, gate.byte_size, up.byte_size, down.byte_size});
    for (const auto *role : {"expert_gate_bias", "expert_up_bias"})
      if (!p.TensorShape(l.tensors, role, {F, X}, {0}, l.index))
        return false;
    if (!p.TensorShape(l.tensors, "expert_down_bias", {E, X}, {0}, l.index))
      return false;
  } else if (!BindExpertMatrices(p, l, E, F, X, experts, formats.expert_gate_up,
                                 formats.expert_gate_up, formats.expert_down))
    return false;
  if (corrected4)
    dense.push_back(std::vector<uint64_t>(7, 0));
  if (spec.shared_experts) {
    const auto &r = *Role(l.tensors, "expert_router");
    if (!corrected && !full_shared)
      AppendRouterRow(routers,
                      {E, X, e.experts_per_token, r.storage_type, r.byte_size});
    if (full_shared &&
        spec.routing.dispatch == model::RoutingDispatch::kGatedShared &&
        !p.Tensor(l.tensors, "shared_router", E, 1, {0}, l.index, 1))
      return false;
    FfnValues values;
    if (!BindCanonicalSharedFfn(p, l, E, e.shared_feed_forward_width, &values))
      return false;
    if (corrected) {
      AppendFfnRow(shared, values);
      dense.push_back(std::vector<uint64_t>(7, 0));
    } else
      AppendFfnRow(shared, values);
    p.Projection(r, E, X);
  } else if (full_shared) {
    shared.push_back(std::vector<uint64_t>(7, 0));
    dense.push_back(std::vector<uint64_t>(7, 0));
  }
  return true;
}
} // namespace
namespace {
bool UsesCompactLlamaGeometry(const model::ModelDescriptor &model,
                              const model::DecoderGeometry &geometry) {
  const auto H = model.key_head_width;
  // Q8_0 needs full 32-element blocks, while the compact H64 provider
  // accepts smaller even heads for paired rotary and F16 cache storage.
  return model.family == "llama" && !model.routed_experts && H >= 32 &&
         H <= 64 && H % 2 == 0 &&
         (model.embedding_width < geometry.hidden_min ||
          model.embedding_width % geometry.hidden_multiple ||
          (geometry.head_width_multiple &&
           H % geometry.head_width_multiple != 0));
}

bool BindDecoderGlobals(Producer &p, const model::ModelDescriptor &m,
                        bool decision, OrdinaryEmbeddingFacts *embedding,
                        CanonicalProjectionFacts *output,
                        uint64_t physical_vocab = 0) {
  const auto E = m.embedding_width,
             V = physical_vocab ? physical_vocab : m.vocabulary_size;
  return p.OrdinaryEmbedding(m.globals, "token_embedding", E, V, embedding) &&
         (decision
              ? p.Tensor(m.globals, "output", E, V, {14}, {}, 2)
              : p.CanonicalProjection(m.globals, "output", E, V, {}, output)) &&
         p.Tensor(m.globals, "output_norm", E, 1, {0});
}
struct OrdinaryDecoderGlobals {
  OrdinaryEmbeddingFacts embedding;
  bool has_rope_frequencies = false;
  bool long_rope_factors = false;
};
bool ValidateAndBindGlobals(Producer &p, const model::ModelDescriptor &m,
                            const ConfigurationSettings &s,
                            const model::ArchitectureSpec &spec, bool decision,
                            OrdinaryDecoderGlobals &globals) {
  const auto H = m.key_head_width, V = m.vocabulary_size;
  const bool low_rank =
      spec.attention.geometry == model::AttentionGeometry::kLowRank;
  const bool longrope = spec.rotary == model::DecoderRotary::kLongRope;
  const bool adjacent = spec.rotary == model::DecoderRotary::kAdjacent;
  CanonicalProjectionFacts output;
  std::set<std::string> global_roles{"token_embedding", "output_norm",
                                     "output"};
  const bool optional_frequencies =
      adjacent || spec.mixer.optional_neox_frequencies;
  if (spec.layout.norm.affine_layer_norm)
    global_roles.insert("output_norm_bias");
  if (spec.layout.vocabulary_bias)
    global_roles.insert("vocabulary_bias");
  if (spec.layout.learned_positions) {
    if (!m.training_context)
      return Fail(
          p.error,
          "learned position table requires a positive training context");
    global_roles.insert("position_embedding");
    if (!p.Tensor(m.globals, "position_embedding", m.embedding_width,
                  m.training_context, {0}, {}, 2))
      return false;
    p.Index("loom_port.model.learned_position_rows", m.training_context);
  }
  if (optional_frequencies || spec.mixer.required_frequencies)
    global_roles.insert("rope_frequencies");
  if ((longrope && m.rope.scaling_kind == "longrope") || low_rank)
    global_roles.insert({"rope_factors_short", "rope_factors_long"});
  for (const auto &binding : m.globals) {
    if (!global_roles.count(binding.role))
      return Fail(p.error,
                  "unexpected decoder global tensor role: " + binding.role);
    if (UsesCompactLlamaGeometry(m, spec.geometry) &&
        binding.tensor.rank == 2 && binding.tensor.storage_type != 8)
      return Fail(p.error, "compact Llama requires Q8_0 weights");
  }
  if (spec.layout.norm.affine_layer_norm &&
      !p.Tensor(m.globals, "output_norm_bias", m.embedding_width, 1, {0}))
    return false;
  if (spec.layout.vocabulary_bias &&
      !p.Tensor(m.globals, "vocabulary_bias", V, 1, {0}))
    return false;
  if (!BindDecoderGlobals(p, m, decision, &globals.embedding, &output))
    return false;
  if (low_rank &&
      (!p.Tensor(m.globals, "rope_factors_short", m.rope.width / 2, 1, {0}) ||
       !p.Tensor(m.globals, "rope_factors_long", m.rope.width / 2, 1, {0})))
    return Fail(p.error, "unsupported low-rank factor encoding");
  // Canonical admission above owns encoded input bounds. The selected
  // compatible Q6 head retains its smaller output domain than canonical Q6.
  if (output.storage_tag == 14 &&
      spec.output.arithmetic != model::ArithmeticMode::kCanonicalQ8 &&
      V > 262144)
    return Fail(p.error, "unsupported compatible output projection geometry");
  const auto frequency_count = std::count_if(
      m.globals.begin(), m.globals.end(),
      [](const auto &binding) { return binding.role == "rope_frequencies"; });
  if (optional_frequencies &&
      (frequency_count > 1 ||
       (frequency_count &&
        !p.Tensor(m.globals, "rope_frequencies", H / 2, 1, {0}))))
    return Fail(p.error, "invalid optional rotary frequency tensor");
  if (spec.mixer.required_frequencies &&
      !p.Tensor(m.globals, "rope_frequencies", H / 2, 1, {0}))
    return false;
  globals.has_rope_frequencies = frequency_count != 0;
  const bool factored = longrope && m.rope.scaling_kind == "longrope";
  globals.long_rope_factors =
      factored && s.context_capacity > m.rope.original_context;
  if (factored && !p.Tensor(m.globals,
                            globals.long_rope_factors ? "rope_factors_long"
                                                      : "rope_factors_short",
                            m.rope.width / 2, 1, {0}))
    return false;
  return true;
}
std::set<std::string> DecoderLayerRoles(const model::ArchitectureSpec &spec) {
  const auto &layout = spec.layout;
  const bool hybrid = spec.mixer.shortconv_taps != 0;
  const bool low_rank =
      spec.attention.geometry == model::AttentionGeometry::kLowRank;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  const bool biased = spec.attention.qkv_bias;
  const bool head_norm = spec.attention.head_norm;
  const bool routed = spec.ffn == model::FeedForward::kRouted;
  std::set<std::string> roles{"attention_output", "ffn_down"};
  if (!layout.norm.post_only)
    roles.insert("input_norm");
  if (!layout.norm.post_only && !layout.norm.centered_shared_input)
    roles.insert(layout.norm.post_role);
  if (hybrid)
    roles.insert({"convolution", "convolution_input", "convolution_output"});
  if (layout.qkv_role)
    roles.insert(layout.qkv_role);
  else if (absorbed)
    roles.insert({"query", "query_a", "query_a_norm", "query_b", "kv_a",
                  "kv_a_norm", "key_b", "value_b"});
  else if (low_rank)
    roles.insert(
        {"query_a", "query_a_norm", "query_b", "kv_a", "kv_a_norm", "kv_b"});
  else
    roles.insert({"query", "key", "value"});
  if (spec.mixer.vector_decay)
    roles.insert({"key", "value", "kda_conv_q", "kda_conv_k", "kda_conv_v",
                  "kda_decay", "kda_beta", "kda_gate", "kda_scale", "kda_bias",
                  "kda_norm", "kda_decay_legacy", "kda_gate_legacy"});
  if (layout.fused_ffn)
    roles.insert("gate_up");
  else if (layout.ffn_activation == model::FfnActivation::kSwiGlu)
    roles.insert({"ffn_gate", "ffn_up"});
  else
    roles.insert("ffn_up");
  if (layout.norm.affine_layer_norm) {
    roles.insert("input_norm_bias");
    if (!layout.norm.centered_shared_input)
      roles.insert("post_norm_bias");
  }
  if (layout.ffn_bias)
    roles.insert({"ffn_up_bias", "ffn_down_bias"});
  if (layout.norm.HasPostBranchNorms())
    roles.insert({"attention_post_norm", "ffn_post_norm"});
  if (head_norm || spec.attention.projection_norm)
    roles.insert({"query_norm", "key_norm"});
  if (biased)
    roles.insert({"query_bias", "key_bias", "value_bias"});
  if (layout.gate != model::AttentionGate::kNone)
    roles.insert("attention_gate");
  if (layout.attention_sink)
    roles.insert("attention_sink");
  if (layout.output_bias)
    roles.insert("attention_output_bias");
  if (layout.fused_qkv_bias)
    roles.insert("fused_qkv_bias");
  if (routed)
    roles.insert({"expert_router", "expert_gate", "expert_up", "expert_down"});
  if (spec.expert_correction_role)
    roles.insert(spec.expert_correction_role);
  if (spec.shared_experts)
    roles.insert({"shared_gate", "shared_up", "shared_down"});
  if (UsesSharedDecoderFfn(spec) &&
      spec.routing.dispatch == model::RoutingDispatch::kGatedShared)
    roles.insert("shared_router");
  if (spec.expert_bias)
    roles.insert({"expert_router_bias", "expert_gate_bias", "expert_up_bias",
                  "expert_down_bias"});
  return roles;
}
bool FinishDecoderFacts(Producer &p, ConfigurationFacts *out,
                        std::string *error) {
  const auto *spec = model::FindArchitectureSpec(p.model->family);
  if (spec && spec->mixer.require_all_tensors) {
    std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> ranges;
    for (const auto &entry : p.identities) {
      const auto &t = entry.second;
      ranges.push_back({t.source_member, t.absolute_offset,
                        t.absolute_offset + t.byte_size});
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      if (std::get<0>(ranges[i]) == std::get<0>(ranges[i - 1]) &&
          std::get<1>(ranges[i]) < std::get<2>(ranges[i - 1]))
        return Fail(error, "overlapping hybrid tensor byte ranges");
  }
  p.ProjectionCapacities();
  return p.Finish(out, error);
}
// The MLA adapters use configured ranks and padded cache heads. EmitDecoder
// owns the common embedding, FFN, state layout and publication.
bool BindLowRankAttention(Producer &p, const model::ModelDescriptor &m,
                          const model::LayerDescriptor &l,
                          ConfigRows &attention) {
  const auto &ranks = *m.low_rank_attention;
  const auto hidden = m.embedding_width, query_rank = ranks.query_rank,
             kv_rank = ranks.kv_rank;
  const auto query = l.query_heads * m.key_head_width;
  const auto kv_a = kv_rank + m.rope.width;
  const auto kv_b =
      l.kv_heads * (m.key_head_width - m.rope.width + m.value_head_width);
  const auto value = l.query_heads * m.value_head_width;
  if (!p.Tensor(l.tensors, "query_a_norm", query_rank, 1, {0}, l.index) ||
      !p.Tensor(l.tensors, "kv_a_norm", kv_rank, 1, {0}, l.index))
    return false;
  const char *roles[] = {"query_a", "query_b", "kv_a", "kv_b",
                         "attention_output"};
  const uint64_t inputs[] = {hidden, query_rank, hidden, kv_rank, value};
  const uint64_t outputs[] = {query_rank, query, kv_a, kv_b, hidden};
  CanonicalProjectionFacts v[5];
  for (size_t j = 0; j < 5; ++j)
    if (!p.CanonicalProjection(l.tensors, roles[j], inputs[j], outputs[j],
                               l.index, &v[j]))
      return false;
  return BuildLowRankAttentionConfig(
      p,
      {hidden, query_rank, query, kv_rank, kv_a, kv_b, value, v[0].storage_tag,
       v[1].storage_tag, v[2].storage_tag, v[3].storage_tag, v[4].storage_tag,
       v[0].weight_bytes, v[1].weight_bytes, v[2].weight_bytes,
       v[3].weight_bytes, v[4].weight_bytes},
      attention);
}
bool BindAbsorbedAttention(Producer &p, const model::ModelDescriptor &m,
                           const model::LayerDescriptor &l,
                           ConfigRows &attention) {
  const auto &r = *m.low_rank_attention;
  const auto E = m.embedding_width, H = l.query_heads;
  CanonicalProjectionFacts qa{}, q{}, kv{}, out{};
  const auto per_head = [&](const char *role, uint64_t input, uint64_t output) {
    return p.TensorShape(l.tensors, role, {input, output, H},
                         {0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 17, 20, 30},
                         l.index);
  };
  if ((r.query_rank &&
       (!p.CanonicalProjection(l.tensors, "query_a", E, r.query_rank, l.index,
                               &qa) ||
        !p.Tensor(l.tensors, "query_a_norm", r.query_rank, 1, {0}, l.index))) ||
      !p.CanonicalProjection(l.tensors, r.query_rank ? "query_b" : "query",
                             r.query_rank ? r.query_rank : E,
                             H * r.query_head_width, l.index, &q) ||
      !p.CanonicalProjection(l.tensors, "kv_a", E, m.key_head_width, l.index,
                             &kv) ||
      !p.Tensor(l.tensors, "kv_a_norm", r.kv_rank, 1, {0}, l.index) ||
      !per_head("key_b", r.query_head_width - m.rope.width, r.kv_rank) ||
      !per_head("value_b", r.kv_rank, r.projected_value_width) ||
      !p.CanonicalProjection(l.tensors, "attention_output",
                             H * r.projected_value_width, E, l.index, &out))
    return false;
  const auto &kb = *Role(l.tensors, "key_b");
  const auto &vb = *Role(l.tensors, "value_b");
  attention.push_back({qa.storage_tag, qa.weight_bytes, q.storage_tag,
                       q.weight_bytes, kv.storage_tag, kv.weight_bytes,
                       kb.storage_type, kb.byte_size, vb.storage_type,
                       vb.byte_size, out.storage_tag, out.weight_bytes});
  return true;
}
bool BindVectorDecay(Producer &p, const model::ModelDescriptor &m,
                     const model::LayerDescriptor &l, ConfigRows &facts) {
  const auto &kda = *m.vector_decay;
  const auto E = m.embedding_width, heads = l.query_heads;
  const auto channels = heads * kda.width;
  std::vector<uint64_t> row;
  for (auto role : {"query", "key", "value", "kda_decay", "kda_beta",
                    "kda_gate", "attention_output"}) {
    const std::string_view key(role);
    const bool output = key == "attention_output";
    const bool aliased = key == "kda_decay" || key == "kda_gate";
    const auto legacy = std::string(role) + "_legacy";
    const bool old = aliased && Role(l.tensors, legacy);
    if (old && Role(l.tensors, role))
      return Fail(p.error,
                  "ambiguous vector-decay projection: " + std::string(role));
    CanonicalProjectionFacts projection{};
    if (!p.CanonicalProjection(l.tensors, old ? legacy : role,
                               output ? channels : E,
                               output              ? E
                               : key == "kda_beta" ? heads
                                                   : channels,
                               l.index, &projection))
      return false;
    row.push_back(projection.storage_tag);
    row.push_back(projection.weight_bytes);
    if (aliased)
      row.push_back(old);
  }
  for (const char *role : {"kda_conv_q", "kda_conv_k", "kda_conv_v"})
    if (!p.TensorShape(l.tensors, role, {kda.taps, 1, channels}, {0}, l.index))
      return false;
  if (!p.TensorShape(l.tensors, "kda_scale", {1, heads}, {0}, l.index) ||
      !p.TensorShape(l.tensors, "kda_bias", {channels}, {0}, l.index) ||
      !p.TensorShape(l.tensors, "kda_norm", {kda.width}, {0}, l.index))
    return false;
  facts.push_back(std::move(row));
  return true;
}
struct DecoderLayerFacts {
  ConfigRows attention, ffn, gates, windows, experts, shared, routers, info,
      conv, swiglu_limits, asymmetric, correction, vector_decay, absorbed_slot;
  std::vector<LayerRotaryFacts> rotary;
  double local_rope_base = 0;
  uint64_t attention_count = 0, convolution_count = 0;
};
void EmitDecoderLookupsAndScalars(Producer &p, const model::ModelDescriptor &m,
                                  const model::ArchitectureSpec &spec,
                                  const OrdinaryDecoderGlobals &globals,
                                  const DecoderLayerFacts &layers) {
  const auto E = m.embedding_width, H = m.key_head_width;
  const auto &layout = spec.layout;
  const bool asymmetric =
      spec.attention.geometry == model::AttentionGeometry::kAsymmetric;
  const bool low_rank =
      spec.attention.geometry == model::AttentionGeometry::kLowRank;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  const bool routed = spec.ffn == model::FeedForward::kRouted;
  const bool hybrid = spec.mixer.shortconv_taps != 0;
  const bool partial = spec.rope_schedule.VariableQueryHeads();
  const bool periodic_rope =
      (spec.window.pattern == model::WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == model::LayerRope::kLocalBase);
  const bool local_bases =
      periodic_rope || partial ||
      (spec.window.pattern == model::WindowPattern::kLayerMap &&
       spec.rope_schedule.layers == model::LayerRope::kLocalBase);
  const bool adjacent = spec.rotary == model::DecoderRotary::kAdjacent;
  const bool longrope = spec.rotary == model::DecoderRotary::kLongRope;
  const bool temperature = spec.rotary == model::DecoderRotary::kTemperature;
  const std::string_view backbone = spec.backbone;
  const bool fixed_partial =
      spec.rope_schedule.layers == model::LayerRope::kFixedPartial;
  const bool scout =
      spec.routing.dispatch == model::RoutingDispatch::kPreweightedTop1;
  if (spec.checkpoint_scales || spec.attention.projection_norm ||
      UsesSharedDecoderFfn(spec) || spec.mixer.layer_adjacent_rope ||
      spec.mixer.optional_neox_frequencies || layout.learned_positions ||
      (spec.attention.qkv_bias && !routed) ||
      layout.norm.centered_shared_input || scout || backbone == "qwen2" ||
      backbone == "qwen3" || backbone == "mistral3" || fixed_partial ||
      backbone == "smollm3" || backbone == "qwen3moe") {
    // Shared command policy: legacy, fused bias, fused norm, or temperature.
    const bool sectioned =
        spec.mixer.sequential_text_mrope && m.rope.sections[0];
    const uint64_t bias_mode = spec.rotary == model::DecoderRotary::kPlain &&
                                       m.rope.scaling_kind == "yarn"
                                   ? 13
                                   : 1;
    const uint64_t mode = sectioned    ? (spec.attention.qkv_bias ? 1 : 12)
                          : asymmetric ? 11
                          : spec.mixer.optional_neox_frequencies      ? 0
                          : fixed_partial && spec.attention.head_norm ? 7
                          : scout                                     ? 5
                          : fixed_partial && !spec.attention.projection_norm &&
                                  !layout.norm.affine_layer_norm
                              ? 4
                          : temperature                     ? 3
                          : spec.attention.post_rotary_norm ? 6
                          : spec.attention.head_norm        ? 2
                          : spec.attention.qkv_bias         ? bias_mode
                                                            : 0;
    p.Index("loom_port.model.qk_prep_mode", mode);
    p.Index("loom_port.model.rope_adjacent", adjacent);
    if (spec.mixer.optional_neox_frequencies || layout.learned_positions)
      p.Index("loom_port.model.factored_qk_normalize",
              spec.attention.head_norm);
    if (spec.attention.projection_norm)
      p.Index("loom_port.model.projected_rotary_width", m.rope.width);
  }
  if (low_rank) {
    p.Index("loom_port.model.q_lora_rank", m.low_rank_attention->query_rank);
    p.Index("loom_port.model.kv_lora_rank", m.low_rank_attention->kv_rank);
    p.Index("loom_port.model.qk_rope_head_dim", m.rope.width);
    p.Index("loom_port.model.qk_nope_head_dim", H - m.rope.width);
    p.Index("loom_port.model.value_head_size", m.value_head_width);
    p.Real("llm.decoder.layer_residual_scale",
           1.4f / std::sqrt(float(m.layers.size())));
  }
  if (absorbed) {
    const auto &mla = *m.low_rank_attention;
    const auto &e = *m.routed_experts;
    p.Index("loom_port.model.q_lora_rank", mla.query_rank);
    p.Index("loom_port.model.kv_lora_rank", mla.kv_rank);
    p.Index("loom_port.model.qk_rope_head_dim", m.rope.width);
    p.Index("loom_port.model.qk_nope_head_dim",
            mla.query_head_width - m.rope.width);
    p.Index("loom_port.model.value_head_size", mla.projected_value_width);
    p.Index("loom_port.model.expert_groups",
            e.expert_groups > 1 ? e.expert_groups : 0);
    p.Index("loom_port.model.selected_expert_groups", e.selected_groups);
    p.Index("loom_port.model.expert_scoring_function", e.scoring_function);
    p.Index("loom_port.model.normalize_expert_weights", e.normalize_weights);
    p.Lookup("loom_port.config.layer_expert_correction", layers.correction);
    p.Lookup("loom_port.config.absorbed_slot", layers.absorbed_slot);
    p.Index("loom_port.model.absorbed_gate", spec.mixer.vector_decay);
    p.Index("loom_port.model.latent_grouped_products",
            !spec.mixer.vector_decay);
    p.Index("loom_port.model.absorbed_adjacent_rope",
            spec.mixer.vector_decay && !m.rope.sections[0] &&
                !m.rope.sections[1] && !m.rope.sections[2]);
    if (spec.mixer.vector_decay) {
      p.Lookup("loom_port.config.kda_projections", layers.vector_decay);
    }
    p.Lookup("loom_port.config.absorbed_gate",
             layers.gates.empty() ? ConfigRows{{0, 0}} : layers.gates);
  }
  if (layout.qkv_role)
    p.Index("loom_port.model.fused_qkv_bias", layout.fused_qkv_bias);
  if (layout.norm.affine_layer_norm) {
    p.Index("loom_port.model.vocabulary_bias", layout.vocabulary_bias);
    p.Index("loom_port.model.plain_ffn_gelu",
            layout.ffn_activation == model::FfnActivation::kGelu);
    p.Index("loom_port.model.plain_ffn_bias", layout.ffn_bias);
    p.Index("loom_port.model.classic_attention_bias", layout.output_bias);
    p.Index("loom_port.model.parallel_affine_ffn",
            layout.norm.centered_shared_input);
  }
  if (asymmetric) {
    p.Lookup("loom_port.config.layer_asymmetric_attention", layers.asymmetric);
    p.Index("loom_port.model.asymmetric_value_head_size", m.value_head_width);
    p.Real("loom_port.model.attention_output_scale",
           float(m.attention_output_scale));
  }
  if (!layers.info.empty())
    p.Lookup("loom_port.config.layer_info", layers.info);
  if (hybrid)
    p.Lookup("loom_port.config.layer_conv", layers.conv);
  if (!routed) {
    p.Lookup("loom_port.config.layer_ffn", layers.ffn);
    // Both adjacent FFN lookups resolve before the configured route folds.
    if (std::string_view(spec.backbone) == "llama") {
      p.Lookup("loom_port.config.layer_experts", {std::vector<uint64_t>(6, 0)});
      p.Index("loom_port.model.expert_count", 0);
      p.Index("loom_port.model.expert_width", 0);
      p.Index("loom_port.model.experts_per_token", 0);
    }
  } else {
    if (!layers.experts.empty())
      p.Lookup("loom_port.config.layer_experts", layers.experts);
    if (!layers.ffn.empty())
      p.Lookup(!UsesSharedDecoderFfn(spec) &&
                       (partial || fixed_partial || hybrid)
                   ? "loom_port.config.layer_ffn"
                   : "loom_port.config.layer_dense_ffn",
               layers.ffn);
    if (m.vector_decay)
      p.Lookup("loom_port.config.layer_ffn",
               layers.ffn.empty() ? ConfigRows{std::vector<uint64_t>(7, 0)}
                                  : layers.ffn);
    if (layers.ffn.empty() && UsesSharedDecoderFfn(spec))
      p.Lookup("loom_port.config.layer_dense_ffn",
               {std::vector<uint64_t>(7, 0)});
    if (!layers.shared.empty())
      p.Lookup("loom_port.config.layer_shared_ffn", layers.shared);
    if (!layers.routers.empty())
      p.Lookup("loom_port.config.layer_router", layers.routers);
    const auto &e = *m.routed_experts;
    if (std::string_view(spec.backbone) == "llama") {
      p.Lookup("loom_port.config.layer_ffn", {std::vector<uint64_t>(7, 0)});
    }
    p.Index("loom_port.model.leading_dense_layers", e.leading_dense_layers);
    // The shared decoder operation also owns the no-shared-expert branch.
    if (spec.shared_experts || UsesSharedDecoderFfn(spec)) {
      p.Index("loom_port.model.shared_expert_gate",
              spec.routing.dispatch == model::RoutingDispatch::kGatedShared);
      p.Index("loom_port.model.corrected_shared_router",
              spec.routing.dispatch == model::RoutingDispatch::kCorrectedTop8);
      p.Real("loom_port.model.shared_router_scale",
             absorbed ? e.weight_scale : spec.routing.corrected_scale);
    }
    if (spec.routing.expert_groups) {
      p.Index("loom_port.model.expert_groups", spec.routing.expert_groups);
      p.Index("loom_port.model.selected_expert_groups",
              spec.routing.selected_groups);
    }
    p.Index("loom_port.model.expert_count", e.expert_count);
    p.Index("loom_port.model.expert_width", e.feed_forward_width);
    p.Index("loom_port.model.experts_per_token", e.experts_per_token);
  }
  if (m.decoder_scales) {
    p.Real("llm.decoder.checkpoint_embedding_scale",
           float(m.decoder_scales->embedding));
    p.Real("llm.decoder.layer_residual_scale",
           float(m.decoder_scales->residual));
  }
  if (std::string_view(spec.backbone) == "gemma") {
    const auto divisor = m.family == "gemma2" && m.stored_layer_count == 46
                             ? E / m.layers.front().query_heads
                             : H;
    p.Real("loom_port.model.query_scale", 1.0f / std::sqrt(float(divisor)));
    p.Real("loom_port.model.attention_logit_cap",
           float(m.attention_logit_softcap));
    p.Real("loom_port.model.logit_cap", float(m.final_logit_softcap));
    p.Index("loom_port.model.gemma_post_norm", layout.norm.sandwich);
    p.Real("loom_port.model.rope_log_step_global",
           float(-2 * std::log(m.rope.base) / H));
    p.Real("loom_port.model.rope_factor_global", 1);
    if (!local_bases)
      p.Real("loom_port.model.rope_log_step_local",
             float(-2 * std::log(m.rope.base) / H));
  }
  if (local_bases) {
    const double rope_base =
        layers.local_rope_base ? layers.local_rope_base : m.rope.base;
    p.Real("loom_port.model.rope_log_step_local",
           float(-2 * std::log(rope_base) / H));
    if (periodic_rope) {
      p.Real("loom_port.model.rope_log_step_global",
             float(-2 * std::log(m.rope.base) / H));
      p.Real("loom_port.model.rope_factor_global",
             float(m.rope.scaling_factor));
    }
  }
  if (adjacent || spec.mixer.optional_neox_frequencies ||
      layout.learned_positions)
    p.Index("loom_port.model.has_rope_frequencies",
            globals.has_rope_frequencies);
  if (adjacent)
    p.Real("loom_port.model.rotary_step",
           float(std::pow(m.rope.base, -2.0 / double(m.rope.width))));
  if (!layers.rotary.empty())
    p.LayerRotaryLookup(layers.rotary);
  if (!layers.gates.empty() && !spec.mixer.vector_decay)
    p.Lookup(layout.gate == model::AttentionGate::kPerHead
                 ? "loom_port.config.layer_attention_gate"
                 : "loom_port.config.layer_gate",
             layers.gates);
  if (!layers.swiglu_limits.empty()) {
    p.Lookup("loom_port.config.layer_swiglu_limits", layers.swiglu_limits);
    p.Real("loom_port.model.limited_expert_scale",
           m.vector_decay ? m.routed_experts->weight_scale
                          : spec.routing.corrected_scale);
  }
  if (!layers.windows.empty())
    p.Lookup("loom_port.config.layer_window", layers.windows);
  if (longrope) {
    p.Index("loom_port.model.long_rope", globals.long_rope_factors);
    p.Index("loom_port.model.factored_rotary_width", m.rope.width);
    p.Index("loom_port.model.has_rope_factors",
            m.rope.scaling_kind == "longrope");
  }
  if (spec.output.cap) {
    p.Real("loom_port.model.post_epsilon", float(spec.output.post_epsilon));
    p.Real("loom_port.model.logit_cap", float(spec.output.cap));
  }
  if (temperature) {
    p.Real("loom_port.model.temperature_scale",
           float(m.attention_temperature_scale));
    p.Index("loom_port.model.temperature_original_context",
            m.rope.original_context);
  }
}
struct DecoderAttentionGeometry {
  uint64_t query_heads;
  uint64_t kv_heads;
  AttentionSizes widths;
};
bool ValidateDecoderGeometryAndRope(const model::ModelDescriptor &m,
                                    const ConfigurationSettings &s,
                                    const model::ArchitectureSpec &spec,
                                    bool decision,
                                    DecoderAttentionGeometry &attention,
                                    std::string *error) {
  const auto E = m.embedding_width, V = m.vocabulary_size, H = m.key_head_width;
  const auto &layout = spec.layout;
  const auto taps = spec.mixer.shortconv_taps;
  const bool hybrid = taps != 0;
  const bool low_rank =
      spec.attention.geometry == model::AttentionGeometry::kLowRank;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  const bool biased = spec.attention.qkv_bias;
  const bool temperature = spec.rotary == model::DecoderRotary::kTemperature;
  const bool longrope = spec.rotary == model::DecoderRotary::kLongRope;
  const bool adjacent = spec.rotary == model::DecoderRotary::kAdjacent;
  const auto &geometry = spec.geometry;
  const bool routed = spec.ffn == model::FeedForward::kRouted;
  const bool periodic_rope =
      (spec.window.pattern == model::WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == model::LayerRope::kLocalBase);
  const bool variable_rope =
      spec.rope_schedule.layers == model::LayerRope::kLocalWidth;
  const bool partial = spec.rope_schedule.VariableQueryHeads();
  const bool asymmetric =
      spec.attention.geometry == model::AttentionGeometry::kAsymmetric;
  const bool fixed_partial =
      spec.rope_schedule.layers == model::LayerRope::kFixedPartial;
  const bool direct_softmax =
      spec.routing.dispatch == model::RoutingDispatch::kDirect;
  const bool yarn = m.rope.scaling_kind == "yarn";
  const bool compact_llama = UsesCompactLlamaGeometry(m, spec.geometry);
  const bool admitted_head_width =
      geometry.head_width_multiple
          ? H >= geometry.alternate_head_width && H <= geometry.head_width &&
                H % geometry.head_width_multiple == 0
          : H == geometry.head_width || H == geometry.alternate_head_width;
  if (m.layers.empty() || m.layers.size() > geometry.layer_limit ||
      (!adjacent && !direct_softmax && !partial && !hybrid &&
       !m.training_context) ||
      E < (compact_llama ? 128 : geometry.hidden_min) ||
      E > geometry.hidden_max ||
      E % (compact_llama ? 32 : geometry.hidden_multiple) || !V ||
      V > geometry.vocabulary_limit ||
      (low_rank ? (!H || H > 128)
                : (!absorbed && !admitted_head_width && !(biased && H == 64) &&
                   !longrope && !compact_llama)) ||
      (!low_rank && !absorbed && !asymmetric && m.value_head_width != H) ||
      m.ssm || bool(m.vector_decay) != spec.mixer.vector_decay ||
      bool(m.decision) != decision ||
      (hybrid ? (!m.short_convolution || m.short_convolution->width != E ||
                 m.short_convolution->kernel != taps ||
                 m.short_convolution->history_rows != taps - 1)
              : bool(m.short_convolution)) ||
      (spec.tied_output_required && !m.output_tied_to_embedding &&
       !(longrope && m.rope.scaling_kind == "none")) ||
      (spec.untied_output_required && m.output_tied_to_embedding) ||
      (routed != bool(m.routed_experts)) ||
      (bool(m.low_rank_attention) != (low_rank || absorbed)) ||
      (spec.layout.learned_positions && m.rope.width) ||
      (!spec.layout.learned_positions && !longrope &&
       (!m.rope.width || m.rope.width > H || m.rope.width % 2 ||
        (!variable_rope && !partial && !fixed_partial && !low_rank &&
         !absorbed && m.rope.width != H))) ||
      (fixed_partial &&
       (H != geometry.head_width ||
        m.rope.width != spec.rope_schedule.fixed_width || yarn)) ||
      (asymmetric && (H != 192 || m.value_head_width != 128 ||
                      !std::isfinite(float(m.attention_output_scale)))) ||
      (!yarn && !longrope && !absorbed && !periodic_rope &&
       m.rope.scaling_factor != 1) ||
      (!longrope && m.rope.scaling_kind != "none" &&
       m.rope.scaling_kind != "linear" && !yarn) ||
      (yarn && ((spec.rotary == model::DecoderRotary::kPlain &&
                 !model::SupportsPlainDecoderYarn(spec, m)) ||
                adjacent || (H == 64 && spec.attention.head_norm))) ||
      !PositiveF32(m.rms_epsilon) || !PositiveF32(m.rope.base) ||
      m.rope.base < 1)
    return Fail(error, "unsupported decoder geometry or rotary policy");
  if (low_rank &&
      (!m.value_head_width || m.value_head_width > 128 || m.rope.width >= H ||
       !m.low_rank_attention->query_rank ||
       m.low_rank_attention->query_rank > 32768 ||
       m.low_rank_attention->query_rank % 32 ||
       !m.low_rank_attention->kv_rank ||
       m.low_rank_attention->kv_rank > 32768 ||
       m.low_rank_attention->kv_rank % 32 || m.rope.original_context != 32768 ||
       m.rope.scaling_kind != "linear" || m.rope.longrope_amplitude != 1))
    return Fail(error,
                "unsupported expanded low-rank scalar or operand geometry");
  if (absorbed) {
    const auto &r = *m.low_rank_attention;
    const auto heads = m.layers.front().query_heads;
    uint64_t q, v;
    if ((m.vector_decay &&
         (!m.vector_decay->width || m.vector_decay->width > 128 ||
          m.vector_decay->taps < 2 || m.vector_decay->taps > 16 ||
          !std::isfinite(m.vector_decay->lower_bound) ||
          m.vector_decay->lower_bound >= 0 ||
          (m.vector_decay->width * heads) % 32 || r.kv_rank % 4)) ||
        !r.kv_rank || m.value_head_width != r.kv_rank ||
        H != r.kv_rank + m.rope.width || H > 1024 || H % 32 ||
        m.rope.width > 256 || r.query_head_width <= m.rope.width ||
        r.query_rank > 32768 ||
        (r.query_rank && (r.query_rank < 128 || r.query_rank % 32)) ||
        !Product(heads, r.query_head_width, &q) || q > 32768 ||
        !Product(heads, r.projected_value_width, &v) || v < 128 || v % 32 ||
        v > 36864 || !PositiveF32(r.score_scale) ||
        !PositiveF32(m.rope.scaling_factor))
      return Fail(error, "unsupported absorbed latent attention geometry");
  }
  if (periodic_rope &&
      (!PositiveF32(m.rope.scaling_factor) ||
       (m.rope.scaling_kind == "none" && m.rope.scaling_factor != 1)))
    return Fail(error, "invalid local/global rotary factor");
  if (routed && !CheckDecoderRouting(m, spec, error))
    return false;
  if (longrope &&
      (H < 64 || H > 128 || H % 16 || !m.rope.width || m.rope.width % 2 ||
       m.rope.width > H || !m.rope.original_context || m.rope.base <= 1 ||
       !PositiveF32(m.rope.longrope_amplitude) ||
       (m.rope.scaling_kind != "longrope" &&
        (m.rope.scaling_kind != "none" || m.rope.width != H ||
         m.rope.longrope_amplitude != 1))))
    return Fail(error, "unsupported LongRoPE factor geometry");
  if (yarn &&
      (!PositiveF32(m.rope.scaling_factor) || m.rope.base <= 1 ||
       (!routed && !m.rope.original_context) ||
       !PositiveF32(m.rope.yarn_amplitude) || !std::isfinite(m.rope.yarn_low) ||
       !std::isfinite(m.rope.yarn_high) || m.rope.yarn_low < 0 ||
       m.rope.yarn_low > m.rope.yarn_high ||
       m.rope.yarn_high > m.rope.width - 1))
    return Fail(error, "unsupported resolved YaRN facts");
  if (temperature) {
    const auto scale = m.attention_temperature_scale;
    if (!yarn || float(m.rope.base) <= 1 || !m.rope.original_context ||
        m.rope.original_context > uint64_t(INT64_MAX) ||
        !PositiveF32(m.rope.yarn_beta_fast) ||
        !PositiveF32(m.rope.yarn_beta_slow) ||
        m.rope.yarn_beta_fast < m.rope.yarn_beta_slow ||
        !std::isfinite(scale) || scale < 0 ||
        (scale != 0 && !PositiveF32(scale)))
      return Fail(error,
                  "unsupported resolved adjacent YaRN temperature inputs");
    // A clamped ramp blends 1 and 1/factor. This sufficient F32 envelope
    // bounds its frequency and phase independently of the input activations.
    const float inverse = 1.0f / float(m.rope.scaling_factor);
    const float frequency_bound = 1.0f + inverse;
    const volatile float phase_bound =
        float(s.context_capacity) * frequency_bound;
    if (!std::isfinite(inverse) || !std::isfinite(frequency_bound) ||
        !std::isfinite(phase_bound))
      return Fail(error, "adjacent YaRN frequency/phase exceeds F32 bounds");
    const auto bucket = (s.context_capacity - 1) / m.rope.original_context;
    const float argument = float(bucket + 1);
    const float logarithm = std::log(argument);
    const volatile float term = float(scale) * logarithm;
    const float bound = 1.0f + term;
    if (!std::isfinite(logarithm) || !std::isfinite(term) ||
        !std::isfinite(bound))
      return Fail(error, "attention temperature exceeds F32 bounds");
  }
  if (spec.vision != model::TextVision::kNone &&
      !ValidateTextOnlyVisionFacts(
          m, spec.vision == model::TextVision::kInterleavedSections, error))
    return false;
  if (spec.vision == model::TextVision::kNone && m.vision_language)
    return Fail(error, "unexpected text-only vision facts");
  if (m.family == "qwen3vlmoe") {
    std::vector<uint32_t> frequency_bits;
    if (!OrdinaryRotaryFrequencyBits(
            H, float(-2 * std::log(m.rope.base) / m.rope.width),
            &frequency_bits))
      return Fail(error,
                  "Qwen3VL-MoE requires a static rotary frequency table");
  }
  const auto QH = m.layers.front().query_heads;
  uint64_t KH = 0;
  for (const auto &layer : m.layers)
    if (layer.kind == model::LayerKind::kAttention) {
      KH = std::max(KH, layer.kv_heads);
      if (!asymmetric)
        break;
    }
  AttentionSizes sizes;
  if (!QH || QH > geometry.query_heads_limit || !KH || KH > QH || QH % KH ||
      (spec.routing.dispatch == model::RoutingDispatch::kPreweightedTop1 &&
       (H != 128 || QH != 5 * KH)) ||
      (low_rank && QH != KH) || (absorbed && KH != 1) ||
      !ComputeAttentionSizes(QH, KH, low_rank ? 128 : H,
                             low_rank ? 128 : m.value_head_width, &sizes,
                             nullptr) ||
      (!absorbed && sizes.query_width > 32768) ||
      (layout.qkv_role && !layout.norm.affine_layer_norm &&
       (sizes.query_width < 256 || sizes.query_width % 256 ||
        sizes.key_width < 256 || sizes.key_width % 256)))
    return Fail(error, "unsupported decoder attention head geometry");
  attention = {QH, KH, sizes};
  return true;
}
bool BindDecoderLayer(Producer &p, const model::ModelDescriptor &m,
                      const ConfigurationSettings &s,
                      const model::ArchitectureSpec &spec,
                      const DecoderAttentionGeometry &attention_geometry,
                      const std::set<std::string> &roles, size_t i,
                      DecoderLayerFacts &layers, std::string *error) {
  const auto E = m.embedding_width, H = m.key_head_width;
  const auto &layout = spec.layout;
  const auto taps = spec.mixer.shortconv_taps;
  const bool hybrid = taps != 0;
  const bool low_rank =
      spec.attention.geometry == model::AttentionGeometry::kLowRank;
  const bool absorbed =
      spec.attention.geometry == model::AttentionGeometry::kAbsorbedLowRank;
  const bool biased = spec.attention.qkv_bias;
  const bool asymmetric =
      spec.attention.geometry == model::AttentionGeometry::kAsymmetric;
  const bool fixed_partial =
      spec.rope_schedule.layers == model::LayerRope::kFixedPartial;
  const bool head_norm = spec.attention.head_norm;
  const bool adjacent = spec.rotary == model::DecoderRotary::kAdjacent;
  const bool routed = spec.ffn == model::FeedForward::kRouted;
  const bool periodic_rope =
      (spec.window.pattern == model::WindowPattern::kPeriodic &&
       spec.rope_schedule.layers == model::LayerRope::kLocalBase);
  const bool independent =
      spec.rope_schedule.layers == model::LayerRope::kIndependent;
  const bool alternating =
      spec.window.pattern == model::WindowPattern::kAlternating;
  const bool variable_rope =
      spec.rope_schedule.layers == model::LayerRope::kLocalWidth;
  const bool boolean_window =
      (spec.window.pattern == model::WindowPattern::kLayerMap &&
       spec.rope_schedule.layers == model::LayerRope::kLocalBase);
  const bool partial = spec.rope_schedule.VariableQueryHeads();
  const bool local_bases = periodic_rope || boolean_window || partial;
  const bool direct_softmax =
      spec.routing.dispatch == model::RoutingDispatch::kDirect;
  const bool coupled = spec.window.pattern == model::WindowPattern::kRopeMap;
  const bool periodic =
      spec.window.pattern == model::WindowPattern::kRopeEnabled;
  const auto &[QH, KH, sizes] = attention_geometry;
  // Matrix Q4/Q6 bulk uses scaled-F16 columns; canonical row operations have
  // their larger encoded-format bounds. Keep this selected-operation boundary.
  const auto matrix_output_fits = [&](uint32_t tag, uint64_t columns) {
    return s.token_capacity <= 16 || (tag != 12 && tag != 14) ||
           columns <= 32768;
  };
  auto &na = layers.attention_count;
  auto &nc = layers.convolution_count;
  auto local_window = m.layers.front().attention_window;
  if (coupled) {
    const auto first_local =
        std::find_if(m.layers.begin(), m.layers.end(), [](const auto &layer) {
          return layer.attention_window != 0;
        });
    local_window =
        first_local == m.layers.end() ? 0 : first_local->attention_window;
  }
  const auto &l = m.layers[i];
  const bool factored_partial =
      spec.rope_schedule.layers == model::LayerRope::kFactoredPartial;
  if (spec.routing.swiglu_limits) {
    const auto bits = [](float value) {
      uint32_t raw;
      std::memcpy(&raw, &value, sizeof(raw));
      return raw;
    };
    if (!std::isfinite(l.routed_swiglu_limit) || l.routed_swiglu_limit < 0 ||
        !std::isfinite(l.shared_swiglu_limit) || l.shared_swiglu_limit < 0 ||
        (i < m.routed_experts->leading_dense_layers &&
         (l.routed_swiglu_limit || l.shared_swiglu_limit)))
      return Fail(error, "unsupported decoder SwiGLU limits");
    layers.swiglu_limits.push_back(
        {bits(l.routed_swiglu_limit), bits(l.shared_swiglu_limit)});
  }
  if (layout.norm.centered_shared_input && l.query_heads * H != E)
    return Fail(error,
                "centered parallel decoder requires model-width queries");
  const auto F = l.feed_forward_width;
  const auto maximum_ffn_width = std::string_view(spec.backbone) == "gemma"
                                     ? kWideKQuantProjectionWidth
                                     : 32768;
  // The independent FFN accepts full Q8 activation packets. Projection
  // binding below enforces the stricter wire alignment for K-quant down.
  auto alignment = 256;
  if (layout.fused_ffn && layout.norm.sandwich)
    alignment = 32;
  else if (!layout.fused_ffn &&
           layout.ffn_activation == model::FfnActivation::kSwiGlu)
    alignment = 128;
  if (l.index != i ||
      (!direct_softmax && !m.vector_decay && l.recurrent_ordinal) ||
      ((hybrid || !routed) && (!F || F > maximum_ffn_width || F % alignment)))
    return Fail(error, "unsupported decoder layer identity or FFN geometry");
  for (const auto &binding : l.tensors) {
    if (!roles.count(binding.role))
      return Fail(error,
                  "unexpected decoder layer tensor role: " + binding.role);
    if (UsesCompactLlamaGeometry(m, spec.geometry) &&
        binding.tensor.rank == 2 && binding.tensor.storage_type != 8)
      return Fail(error, "compact Llama requires Q8_0 weights");
  }
  if (!layout.norm.post_only &&
      !p.Tensor(l.tensors, "input_norm", E, 1, {0}, i))
    return false;
  if (!layout.norm.post_only && !layout.norm.centered_shared_input &&
      !p.Tensor(l.tensors, layout.norm.post_role, E, 1, {0}, i))
    return false;
  if (layout.norm.HasPostBranchNorms())
    for (const char *role : {"attention_post_norm", "ffn_post_norm"})
      if (!p.Tensor(l.tensors, role, E, 1, {0}, i))
        return false;
  if (layout.norm.affine_layer_norm &&
      (!p.Tensor(l.tensors, "input_norm_bias", E, 1, {0}, i) ||
       (!layout.norm.centered_shared_input &&
        !p.Tensor(l.tensors, "post_norm_bias", E, 1, {0}, i))))
    return false;
  const auto bind_ffn = [&]() {
    if (routed) {
      if (!BindDecoderExpertLayer(p, l, m, spec, layers.ffn, layers.experts,
                                  layers.shared, layers.routers))
        return false;
    } else if (layout.fused_ffn) {
      CanonicalProjectionFacts gu, down;
      if (!p.CanonicalProjection(l.tensors, "gate_up", E, 2 * F, i, &gu) ||
          !p.CanonicalProjection(l.tensors, "ffn_down", F, E, i, &down) ||
          !BuildFusedFfnConfig(p,
                               {E, F, gu.storage_tag, down.storage_tag,
                                gu.weight_bytes, down.weight_bytes},
                               layers.ffn))
        return false;
      if (!matrix_output_fits(
              gu.storage_tag,
              spec.rotary == model::DecoderRotary::kLongRope ? F : 2 * F))
        return Fail(error, "unsupported fused FFN matrix output geometry");
    } else if (layout.ffn_activation != model::FfnActivation::kSwiGlu) {
      CanonicalProjectionFacts up, down;
      if (!p.CanonicalProjection(l.tensors, "ffn_up", E, F, i, &up) ||
          !p.CanonicalProjection(l.tensors, "ffn_down", F, E, i, &down) ||
          (layout.ffn_bias &&
           (!p.Tensor(l.tensors, "ffn_up_bias", F, 1, {0}, i) ||
            !p.Tensor(l.tensors, "ffn_down_bias", E, 1, {0}, i))))
        return false;
      layers.ffn.push_back({F, 0, up.storage_tag, down.storage_tag, 0,
                            up.weight_bytes, down.weight_bytes});
    } else if (!BindCanonicalFfnProjections(p, l, E, layers.ffn))
      return false;
    return true;
  };
  if (m.vector_decay && l.kind == model::LayerKind::kVectorDecay) {
    if (l.query_heads != QH || l.kv_heads || l.attention_ordinal ||
        l.attention_window || !l.recurrent_ordinal ||
        *l.recurrent_ordinal != nc)
      return Fail(error, "invalid vector-decay layer");
    if (!BindVectorDecay(p, m, l, layers.vector_decay) || !bind_ffn())
      return false;
    layers.absorbed_slot.push_back({1, nc++});
    layers.attention.push_back(std::vector<uint64_t>(12, 0));
    layers.correction.push_back(
        {uint64_t(Role(l.tensors, "expert_correction_bias") != nullptr)});
    layers.gates.push_back({0, 0});
    return true;
  }
  if (hybrid && !bind_ffn())
    return false;
  if (hybrid && l.kind == model::LayerKind::kShortConvolution) {
    if (l.query_heads != QH || l.kv_heads || l.attention_ordinal ||
        l.attention_window || !l.convolution_ordinal ||
        *l.convolution_ordinal != nc)
      return Fail(error, "invalid short-convolution ordinal or routing");
    for (const auto *role : {"query", "key", "value", "attention_output",
                             "query_norm", "key_norm", "attention_gate"})
      if (Role(l.tensors, role))
        return Fail(error, "unexpected attention role on convolution");
    if (!BindCanonicalShortConv(p, l, E, taps, layers.conv))
      return false;
    layers.info.push_back({1, nc++, 0});
    layers.attention.push_back(std::vector<uint64_t>(8, 0));
    if (layout.gate != model::AttentionGate::kNone)
      layers.gates.push_back({0, 0});
    return true;
  }
  if (hybrid) {
    for (const auto *role :
         {"convolution", "convolution_input", "convolution_output"})
      if (Role(l.tensors, role))
        return Fail(error, "unexpected convolution role on attention");
    if (!l.attention_ordinal || *l.attention_ordinal != na)
      return Fail(error, "invalid dense attention ordinal");
  }
  // Adjacent rotary uses the model base, not per-layer NeoX overrides.
  const auto base = adjacent ? m.rope.base : l.rope_base;
  const bool enabled =
      !layout.learned_positions &&
      ((independent || coupled) ? l.rope_enabled
                                : spec.rope_schedule.Enabled(i));
  const auto rw = (variable_rope || partial)
                      ? (l.rope_width ? l.rope_width : m.rope.width)
                      : m.rope.width;
  if (l.index != i || l.kind != model::LayerKind::kAttention ||
      (!direct_softmax && !partial && !hybrid && !m.vector_decay &&
       ((!adjacent && !l.attention_ordinal) ||
        (l.attention_ordinal && *l.attention_ordinal != i))) ||
      (!direct_softmax && (l.recurrent_ordinal || l.convolution_ordinal)) ||
      (!partial && l.query_heads != QH) || (!asymmetric && l.kv_heads != KH) ||
      (!routed && (!F || F > maximum_ffn_width || F % alignment)) ||
      (!hybrid && !direct_softmax && !partial && l.rope_enabled != enabled) ||
      !PositiveF32(base) || base < 1 ||
      ((direct_softmax || partial) && base <= 1) ||
      (!variable_rope && !local_bases && !asymmetric && base != m.rope.base) ||
      (!layout.learned_positions && !rw) || rw > H || rw % 2 ||
      (spec.rope_schedule.disabled_every
           ? l.rope_width != (enabled ? H : 0)
           : (!variable_rope && !spec.mixer.required_frequencies &&
              l.rope_width && l.rope_width != rw)) ||
      l.attention_window > 262144 ||
      (spec.window.pattern == model::WindowPattern::kNone &&
       l.attention_window) ||
      (spec.window.pattern == model::WindowPattern::kUniform &&
       l.attention_window && l.attention_window < s.context_capacity) ||
      (periodic &&
       (!local_window || l.attention_window != (enabled ? local_window : 0))) ||
      (coupled && ((enabled && !local_window) ||
                   l.attention_window != (enabled ? local_window : 0) ||
                   l.rope_width != (enabled ? H : 0))) ||
      (alternating &&
       (!local_window ||
        l.attention_window != (i % spec.window.period ? 0 : local_window))))
    return Fail(error, "unsupported decoder layer identity or geometry");
  if (factored_partial) {
    const bool local = l.attention_window != 0;
    if (H != 128 || m.rope.width != 64 || !l.rope_enabled ||
        !l.attention_ordinal || *l.attention_ordinal != i ||
        l.query_heads != (local ? 12 : 8) * KH ||
        l.query_heads > spec.geometry.query_heads_limit ||
        l.rope_width != (local ? H : m.rope.width) ||
        (local && l.attention_window != 512))
      return Fail(error, "unsupported factored partial attention schedule");
  } else if (partial) {
    const bool local = i % spec.window.period != 0;
    if (!l.query_heads || l.query_heads > spec.geometry.query_heads_limit ||
        l.query_heads % KH || l.query_heads * H > 32768 ||
        l.rope_width != (local ? 128u : 64u) ||
        (local ? (!l.attention_window ||
                  l.attention_window != m.layers[1].attention_window)
               : l.attention_window != 0))
      return Fail(error, "unsupported partial rotary attention schedule");
  }
  if (asymmetric) {
    const auto sink = Role(l.tensors, "attention_sink");
    AttentionSizes layer_sizes;
    if (l.kv_heads > KH ||
        !ComputeAttentionSizes(l.query_heads, l.kv_heads, H, m.value_head_width,
                               &layer_sizes, error) ||
        (sink && !p.Tensor(l.tensors, "attention_sink", QH, 1, {0}, i)) ||
        !BindCanonicalAttentionMatrices(p, l, E, layer_sizes,
                                        layers.attention) ||
        !bind_ffn())
      return false;
    layers.asymmetric.push_back({l.kv_heads, uint64_t(sink != nullptr)});
    layers.rotary.push_back(
        {l.attention_window, rw, float(-2 * std::log(l.rope_base) / rw)});
    ++na;
    return true;
  }
  if (absorbed) {
    if (l.attention_window || l.rope_width != m.rope.width)
      return Fail(error,
                  "unsupported absorbed latent window or rotary schedule");
    layers.correction.push_back(
        {uint64_t(Role(l.tensors, "expert_correction_bias") != nullptr)});
    if (!BindAbsorbedAttention(p, m, l, layers.attention) || !bind_ffn())
      return false;
    if (!l.attention_ordinal || *l.attention_ordinal != na)
      return Fail(error, "invalid absorbed attention ordinal");
    layers.absorbed_slot.push_back({0, na++});
    if (m.vector_decay) {
      CanonicalProjectionFacts gate{};
      if (!p.CanonicalProjection(l.tensors, "attention_gate", E, QH, i, &gate))
        return false;
      layers.gates.push_back({gate.storage_tag, gate.weight_bytes});
      layers.vector_decay.push_back(std::vector<uint64_t>(16, 0));
    }
    return true;
  }
  if (low_rank) {
    if (l.attention_window || l.rope_width != m.rope.width)
      return Fail(error, "unsupported low-rank window or rotary schedule");
    if (!BindLowRankAttention(p, m, l, layers.attention) || !bind_ffn())
      return false;
    ++na;
    return true;
  }
  AttentionSizes layer_sizes = sizes;
  if (partial && !ComputeAttentionSizes(l.query_heads, l.kv_heads, H, H,
                                        &layer_sizes, error))
    return false;
  if (partial)
    layers.info.push_back({l.query_heads, layer_sizes.query_width,
                           l.attention_window, l.attention_window ? 1u : 0u});
  if (local_bases) {
    if (l.attention_window) {
      if (layers.local_rope_base && layers.local_rope_base != l.rope_base)
        return Fail(error, "inconsistent local rotary bases");
      layers.local_rope_base = l.rope_base;
    } else if (l.rope_base != m.rope.base)
      return Fail(error, "inconsistent global rotary base");
  }
  if (spec.attention.projection_norm &&
      ((!fixed_partial && sizes.query_width != E) ||
       (m.family == "olmoe" && sizes.key_width != E) ||
       !BindQkNorms(p, l, sizes.query_width, sizes.key_width)))
    return Fail(error, "unsupported projected query/key normalization");
  if ((head_norm && !BindQkNorms(p, l, H, H)) ||
      (biased && !BindQkvBiases(p, l, sizes.query_width, sizes.key_width,
                                sizes.value_width)))
    return false;
  if ((layout.attention_sink &&
       !p.Tensor(l.tensors, "attention_sink", QH, 1, {0}, i)) ||
      (layout.output_bias &&
       !p.Tensor(l.tensors, "attention_output_bias", E, 1, {0}, i)))
    return false;
  if (layout.qkv_role) {
    const auto *qkv = Role(l.tensors, layout.qkv_role);
    if (!qkv || (!layout.canonical_qkv &&
                 !matrix_output_fits(qkv->storage_type,
                                     sizes.query_width + 2 * sizes.key_width)))
      return Fail(error, "unsupported fused QKV matrix output geometry");
    if (layout.fused_qkv_bias &&
        !p.Tensor(l.tensors, "fused_qkv_bias",
                  sizes.query_width + 2 * sizes.key_width, 1, {0}, i))
      return false;
    if (!BindFusedQkvMatrices(p, l, E, sizes, layout.qkv_role,
                              layers.attention))
      return false;
    if (layout.norm.affine_layer_norm || UsesSharedDecoderFfn(spec)) {
      auto &facts = layers.attention.back();
      facts = {facts[0], 0, 0, facts[1], facts[2], 0, 0, facts[3]};
    }
  } else if (!BindCanonicalAttentionMatrices(p, l, E, layer_sizes,
                                             layers.attention))
    return false;
  if (!hybrid && !partial && !bind_ffn())
    return false;
  if (hybrid) {
    layers.info.push_back({0, na, l.attention_window});
    layers.conv.push_back(std::vector<uint64_t>(4, 0));
  }
  ++na;
  if (layout.gate != model::AttentionGate::kNone) {
    CanonicalProjectionFacts gate;
    const auto width = layout.gate == model::AttentionGate::kPerHead
                           ? l.query_heads
                           : sizes.query_width;
    if (hybrid) {
      if (!p.Tensor(l.tensors, "attention_gate", E, width, {}, i, 2))
        return false;
      const auto &t = *Role(l.tensors, "attention_gate");
      gate = {t.storage_type, t.byte_size, E, width};
      if (t.storage_type != 0) {
        if (!CheckCanonicalProjection(t, E, width, &gate, error))
          return false;
        p.Projection(t, E, width);
      }
    } else if (!p.CanonicalProjection(l.tensors, "attention_gate", E, width, i,
                                      &gate))
      return false;
    layers.gates.push_back({gate.storage_tag, gate.weight_bytes});
  }
  if (partial && !bind_ffn())
    return false;
  if (periodic || local_bases || std::string_view(spec.backbone) == "gemma")
    layers.windows.push_back(
        {l.attention_window, local_bases ? (l.attention_window ? 1u : 0u)
                             : enabled   ? 1u
                                         : 0u});
  if (alternating)
    layers.windows.push_back({l.attention_window});
  if (independent || coupled)
    layers.windows.push_back({l.attention_window, enabled ? H / 2 : 0});
  if (spec.rope_schedule.disabled_every || variable_rope || factored_partial ||
      spec.checkpoint_scales || layout.norm.centered_shared_input ||
      (layout.norm.affine_layer_norm && fixed_partial) ||
      UsesSharedDecoderFfn(spec) || spec.mixer.layer_adjacent_rope ||
      spec.mixer.optional_neox_frequencies || layout.learned_positions ||
      coupled)
    layers.rotary.push_back(
        {l.attention_window, enabled ? rw : 0,
         enabled ? float(-2 * std::log(l.rope_base) / rw) : 0});
  return true;
}
bool EmitDecoder(const model::ModelDescriptor &m, const std::string &asset,
                 const ConfigurationSettings &s,
                 const model::ArchitectureSpec *spec, bool decision,
                 ConfigurationFacts *out, std::string *error) {
  if (!spec || !out || asset.empty())
    return Fail(
        error,
        "configuration requires a decoder spec, output and source asset");
  Producer p(s);
  p.model = &m;
  p.asset = asset;
  p.error = error;
  OrdinaryEmbeddingFacts embedding;
  CanonicalProjectionFacts output;
  if (m.mistral5) {
    if (!EmitMistral5Facts(p, m, s, *spec))
      return false;
    return FinishDecoderFacts(p, out, error);
  }
  if (spec->mixer.repeated_loop) {
    if (!m.inkling2)
      return Fail(error, "Inkling requires its loop descriptor");
    if (!BindDecoderGlobals(p, m, false, &embedding, &output,
                            m.inkling2->padded_vocabulary_size) ||
        !EmitLoopFacts(p, m, s, *spec, embedding))
      return false;
    return FinishDecoderFacts(p, out, error);
  }
  if (spec->attention.geometry == model::AttentionGeometry::kMixedWidth ||
      spec->mixer.gated_delta || spec->mixer.mamba2) {
    OrdinaryLayout state;
    if (!BindDecoderGlobals(p, m, false, &embedding, &output) ||
        !ComputeOrdinaryLayout(s.token_capacity, s.context_capacity, &state,
                               error))
      return false;
    const bool ok =
        spec->mixer.mamba2
            ? EmitNemotronHFacts(p, m, s, *spec, state, embedding)
        : spec->mixer.gated_delta
            ? EmitGatedDeltaFacts(p, m, s, *spec, state, embedding)
            : EmitPaddedDecoderFacts(p, m, s, *spec, state, embedding, output);
    if (!ok)
      return false;
    return FinishDecoderFacts(p, out, error);
  }
  auto resolved_spec = *spec;
  if (spec->mixer.sequential_text_mrope && m.rope.sections[0]) {
    const auto &parts = m.rope.sections;
    const auto pairs = m.rope.width / 2;
    if (!parts[1] || parts[3] || m.rope.width % 2 ||
        m.rope.width != m.key_head_width || parts[0] > pairs ||
        parts[1] > pairs - parts[0] || parts[2] != pairs - parts[0] - parts[1])
      return Fail(error, "unsupported text MRoPE geometry");
    resolved_spec.rotary = model::DecoderRotary::kPlain;
    resolved_spec.rope_schedule.fixed_width = spec->geometry.head_width;
    resolved_spec.attention.qkv_bias =
        !m.layers.empty() && Role(m.layers.front().tensors, "query_bias");
    spec = &resolved_spec;
  }
  if (spec->checkpoint_scales) {
    if (!m.decoder_scales || !PositiveF32(m.decoder_scales->embedding) ||
        !PositiveF32(m.decoder_scales->residual) ||
        !PositiveF32(m.decoder_scales->attention) ||
        !PositiveF32(m.decoder_scales->logits_divisor))
      return Fail(error, "invalid checkpoint decoder multipliers");
  }
  DecoderAttentionGeometry attention_geometry;
  if (!ValidateDecoderGeometryAndRope(m, s, *spec, decision, attention_geometry,
                                      error))
    return false;
  OrdinaryDecoderGlobals globals;
  if (!ValidateAndBindGlobals(p, m, s, *spec, decision, globals))
    return false;
  const auto roles = DecoderLayerRoles(*spec);
  DecoderLayerFacts layers;
  for (size_t i = 0; i < m.layers.size(); ++i)
    if (!BindDecoderLayer(p, m, s, *spec, attention_geometry, roles, i, layers,
                          error))
      return false;
  if ((spec->mixer.shortconv_taps || m.vector_decay) &&
      (!layers.attention_count || !layers.convolution_count))
    return Fail(error,
                "hybrid decoder requires attention and convolution layers");
  const auto &sizes = attention_geometry.widths;
  if (!EmitDecoderBaseFacts(p, m, s, *spec, sizes.query_width, sizes.key_width,
                            globals.embedding, layers.attention,
                            layers.attention_count, layers.convolution_count,
                            decision))
    return false;
  EmitDecoderLookupsAndScalars(p, m, *spec, globals, layers);

  if (decision && !EmitDecisionPacketFacts(p, m, s))
    return false;
  return FinishDecoderFacts(p, out, error);
}
} // namespace
bool EmitArchitecture(const model::ModelDescriptor &m, const std::string &asset,
                      const ConfigurationSettings &s, ConfigurationFacts *out,
                      std::string *error) {
  const auto *spec = model::FindArchitectureSpec(m.family);
  if (!spec)
    return Fail(error, "configuration requires a decoder spec");
  const auto layer_spec = model::DecoderSpecForLayers(
      model::DecoderSpecForExperts(*spec, m.routed_experts.has_value()),
      m.layers.size());
  spec = &layer_spec;
  const bool decision =
      spec && spec->mixer.decision_policy &&
      spec->publication == model::SourcePublication::kHostManaged;
  if (decision && !AdmitDecisionFacts(m, error))
    return false;
  auto capacity = s;
  if (decision)
    capacity.token_capacity = s.context_capacity;
  return EmitDecoder(m, asset, capacity, spec, decision, out, error);
}
} // namespace hrx::loom_port::internal
