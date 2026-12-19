// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "tools/model/dflash_descriptor.h"

#include "tools/model/model_descriptor_internal.h"
#include <algorithm>
#include <set>

namespace hrx::model {
namespace {

bool Boolean(const internal::Loader &loader, const MetadataScalar &value,
             const std::string &key) {
  if (const auto *flag = std::get_if<bool>(&value))
    return *flag;
  loader.Fail("expected boolean metadata: " + loader.prefix + key);
}

std::vector<bool> LayerFlags(const internal::Loader &loader,
                             const std::string &key, size_t count) {
  const auto *field = loader.Field(key);
  if (!field)
    return std::vector<bool>(count, false);
  if (field->source_type != 9)
    return std::vector<bool>(count, Boolean(loader, field->scalar, key));
  if (field->elements.size() != count)
    loader.Fail("wrong array length: " + loader.prefix + key);
  std::vector<bool> flags;
  for (const auto &element : field->elements)
    flags.push_back(Boolean(loader, element, key));
  return flags;
}

DFlashDescriptor Describe(const GgufCatalog &catalog,
                          const ModelDescriptor &target) {
  const internal::Loader loader{catalog, "dflash."};
  if (catalog.architecture != "dflash")
    loader.Fail("draft GGUF architecture must be dflash");
  const internal::Loader tokenizer{catalog, "tokenizer.ggml."};
  const auto *tokens = tokenizer.Field("tokens");
  if (!tokens || !tokens->string_array ||
      tokens->element_count != target.vocabulary_size)
    loader.Fail("DFlash draft vocabulary size must match the target");
  if (FindMetadata(catalog, "split.count"))
    loader.Fail("DFlash attachment requires one unsplit draft GGUF");

  DFlashDescriptor result{};
  result.embedding_width = loader.Int("embedding_length");
  result.vocabulary_size = target.vocabulary_size;
  result.context_capacity = loader.Int("context_length");
  result.proposal_rows = loader.Int("block_size");
  result.mask_token = tokenizer.Int("mask_token_id", {}, false);
  result.query_heads = loader.Int("attention.head_count");
  result.kv_heads = loader.Int("attention.head_count_kv");
  result.head_width = loader.Int("attention.key_length");
  result.feed_forward_width = loader.Int("feed_forward_length");
  result.sliding_window = loader.Int("attention.sliding_window", 0, false);
  result.rms_epsilon = loader.Real("attention.layer_norm_rms_epsilon");
  result.rope_base = loader.Real("rope.freq_base", 10000.0);
  result.convolution_kernel = loader.Int("conv_kernel_size", 0, false);
  result.convolution_group = loader.Int("conv_group_size", 0, false);
  result.selector_rank = loader.Int("selector_rank", 0, false);
  result.selector_top_k = loader.Int("selector_top_k", 0, false);
  const size_t count = loader.Int("block_count");
  if (result.embedding_width != target.embedding_width ||
      !target.embedding_width || result.mask_token >= result.vocabulary_size ||
      result.query_heads % result.kv_heads ||
      result.head_width != loader.Int("attention.value_length") ||
      result.head_width % 2 || result.proposal_rows < 2 ||
      result.proposal_rows > result.context_capacity ||
      count > catalog.tensors.size())
    loader.Fail("incompatible DFlash target, attention, or block geometry");
  if (loader.String("hidden_act", "silu") != "silu")
    loader.Fail("unsupported DFlash activation");
  if (const auto *sections = loader.Field("rope.dimension_sections")) {
    const auto rope = loader.Dimensions("rope.dimension_sections", 4, {}, true);
    if (sections->source_type != 9 || rope[0] != result.head_width / 2 ||
        rope[1] || rope[2] || rope[3])
      loader.Fail("DFlash RoPE requires one full-width position section");
  }
  const auto *taps = loader.Field("target_layers");
  if (!taps || taps->source_type != 9 || taps->elements.empty() ||
      taps->elements_omitted)
    loader.Fail("DFlash requires target layer indices");
  std::set<uint64_t> seen;
  for (const auto &value : taps->elements) {
    const uint64_t layer = loader.Integer(value, "target_layers", false);
    if (layer >= target.layers.size() || !seen.insert(layer).second)
      loader.Fail("DFlash target layer index out of range or duplicated");
    result.target_layers.push_back(layer);
  }
  const bool dflash2 = result.selector_rank != 0;
  if (dflash2) {
    const auto scale = loader.Real("logit_scale", 0.0, false);
    result.logit_softcap = loader.Real("final_logit_softcapping", 0.0, false);
    if (scale < 0 || result.logit_softcap < 0)
      loader.Fail("DFlash2 requires nonnegative logit scale and softcap");
    result.logit_scale = scale == 0 ? 1 : scale;
  }
  result.confidence_floor_milli =
      loader.Int("confidence_floor_milli", 0, false);
  if (result.confidence_floor_milli > 1000 ||
      (result.confidence_floor_milli && !dflash2))
    loader.Fail("DFlash confidence_floor_milli requires DFlash2 and a value "
                "between 0 and 1000");
  if (dflash2 != bool(result.selector_top_k) ||
      dflash2 != bool(result.convolution_kernel) ||
      dflash2 != bool(result.convolution_group) ||
      (dflash2 &&
       (result.embedding_width % result.convolution_group ||
        result.selector_top_k > result.vocabulary_size ||
        internal::Product(result.selector_top_k, result.selector_top_k + 1) >
            result.embedding_width)))
    loader.Fail(
        "incomplete or incompatible DFlash2 selector/convolution geometry");
  const auto *anchor = loader.Field("sample_from_anchor");
  if (anchor && anchor->source_type == 9)
    loader.Fail("DFlash sample_from_anchor must be scalar");
  result.sample_from_anchor =
      anchor ? Boolean(loader, anchor->scalar, "sample_from_anchor") : false;
  if (dflash2 && result.sample_from_anchor)
    loader.Fail("DFlash2 selector does not sample the anchor row");

  const auto width = result.embedding_width;
  const auto head = result.head_width;
  const auto query = internal::Product(result.query_heads, head);
  const auto kv = internal::Product(result.kv_heads, head);
  const auto ff = result.feed_forward_width;
  const auto global = [&](const std::string &name,
                          std::initializer_list<uint64_t> shape,
                          std::initializer_list<uint32_t> types) {
    loader.BindNamed(result.globals, name, name, shape, types);
  };
  // The draft projection provider accepts raw BF16 weights with its
  // existing F32 activation input. The selector banks have their own codec.
  const std::initializer_list<uint32_t> projection_types = {8, 12, 14, 30};
  const auto feature_width =
      internal::Product(width, result.target_layers.size());
  global("fc.weight", {feature_width, width}, projection_types);
  if (result.globals.back().tensor.storage_type == 30 && feature_width > 32768)
    loader.Fail("DFlash BF16 feature projection input width exceeds 32768");
  global("enc.output_norm.weight", {width}, {0});
  global("output_norm.weight", {width}, {0});
  if (dflash2) {
    global("selector_hidden.weight", {width, result.selector_rank},
           projection_types);
    global("selector_predecessor.weight",
           {result.selector_rank, result.vocabulary_size}, {8, 12, 14});
    global("selector_successor.weight",
           {result.selector_rank, result.vocabulary_size}, {8, 12, 14});
  }

  const auto causal = LayerFlags(loader, "attention.causal", count);
  const auto sliding =
      LayerFlags(loader, "attention.sliding_window_pattern", count);
  size_t bound_tensors = result.globals.size();
  for (size_t i = 0; i < count; ++i) {
    if (sliding[i] && !result.sliding_window)
      loader.Fail("DFlash sliding layer requires a nonzero window");
    DFlashLayerDescriptor layer{causal[i], sliding[i], {}};
    const auto bind = [&](const std::string &role,
                          std::initializer_list<uint64_t> shape,
                          std::initializer_list<uint32_t> types) {
      loader.BindNamed(layer.tensors, role,
                       "blk." + std::to_string(i) + "." + role, shape, types);
    };
    bind("attn_norm.weight", {width}, {0});
    bind("attn_q_norm.weight", {head}, {0});
    bind("attn_k_norm.weight", {head}, {0});
    bind("attn_q.weight", {width, query}, projection_types);
    bind("attn_k.weight", {width, kv}, projection_types);
    bind("attn_v.weight", {width, kv}, projection_types);
    bind("attn_output.weight", {query, width}, projection_types);
    bind("ffn_norm.weight", {width}, {0});
    bind("ffn_gate.weight", {width, ff}, projection_types);
    bind("ffn_up.weight", {width, ff}, projection_types);
    bind("ffn_down.weight", {ff, width}, projection_types);
    if (dflash2) {
      const auto kernel = result.convolution_kernel;
      const auto groups = width / result.convolution_group;
      const auto projected =
          internal::Product(internal::Product(groups, kernel), 2);
      for (const std::string section : {"attn", "ffn"}) {
        bind(section + "_conv_base", {width, kernel, 2}, {0});
        bind(section + "_conv_proj.weight", {width, projected},
             projection_types);
      }
    }
    bound_tensors += layer.tensors.size();
    result.layers.push_back(std::move(layer));
  }
  if (bound_tensors != catalog.tensors.size())
    loader.Fail("DFlash GGUF contains unrecognized sidecar tensors");
  return result;
}

} // namespace

bool LoadDFlashDescriptor(const GgufCatalog &catalog,
                          const ModelDescriptor &target,
                          DFlashDescriptor *descriptor, std::string *error) {
  try {
    if (!descriptor)
      throw std::runtime_error("DFlash descriptor output is required");
    *descriptor = Describe(catalog, target);
    if (error)
      error->clear();
    return true;
  } catch (const std::runtime_error &ex) {
    if (error)
      *error = ex.what();
    return false;
  }
}

} // namespace hrx::model
