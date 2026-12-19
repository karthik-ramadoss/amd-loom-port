// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architecture_spec.h"
#include "tools/model/model_descriptor.h"
#include "tools/model/tensor_names.h"

#include <algorithm>
#include <cstdlib>
#include <unordered_set>

#include "gtest/gtest.h"

namespace hrx::model {
namespace {
enum class Storage { kAtomic, kOx, kMrfakename, kDanil, kFoobarbif };
using Shape = std::initializer_list<int64_t>;

// Logical positions from the reference schedule, and physical mixer indexes
// from the danil-van tensor directory.
constexpr uint32_t kSparse[] = {3, 7, 12, 17, 22, 27, 32, 36};
constexpr uint32_t kDense[] = {0, 1, 38, 39};
constexpr uint32_t kNoFfn[] = {2, 6, 11, 16, 21, 26, 31, 35};
constexpr uint32_t kExpandedMixer[] = {0,  2,  4,  5,  6,  7,  8,  9,  10, 11,
                                       12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                       22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                       32, 33, 34, 35, 36, 37, 38, 39, 40, 42};
constexpr char kPattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

template <size_t N> bool Has(const uint32_t (&indexes)[N], uint32_t i) {
  return std::find(std::begin(indexes), std::end(indexes), i) !=
         std::end(indexes);
}

struct Fixture {
  explicit Fixture(Storage storage)
      : ox(storage == Storage::kOx),
        inline_predictor(storage == Storage::kFoobarbif),
        matrix(storage == Storage::kAtomic || ox || inline_predictor),
        expanded(storage == Storage::kDanil), projection(ox         ? 30
                                                         : expanded ? 8
                                                                    : 12),
        downward(ox || expanded || inline_predictor ? projection : 14),
        expert(ox || expanded || inline_predictor ? 39 : 12),
        padded(!ox && !expanded && !inline_predictor) {
    catalog.architecture = matrix ? "nemochonk" : "mistral5";
  }
  const bool ox, inline_predictor, matrix, expanded;
  const uint32_t projection, downward, expert;
  const bool padded;
  GgufCatalog catalog;

  const char *Name(const char *a, const char *m, const char *d) const {
    return matrix ? a : expanded ? d : m;
  }
  void Field(const char *key, MetadataScalar value, uint32_t type = 4) {
    catalog.metadata.push_back(
        {catalog.architecture + "." + key, type, std::move(value)});
  }
  void Int(const char *key, uint64_t value) { Field(key, value); }
  void Real(const char *key, double value) { Field(key, value, 6); }
  void Array(const char *key, std::vector<MetadataScalar> values,
             uint32_t element = 4) {
    MetadataRecord field{catalog.architecture + "." + key, 9};
    field.element_type = element;
    field.element_count = values.size();
    field.elements = std::move(values);
    catalog.metadata.push_back(std::move(field));
  }
  void Tensor(std::string name, Shape shape, uint32_t tag = 0) {
    auto &t = catalog.tensors.emplace_back();
    t.name = std::move(name);
    t.rank = padded ? 4 : shape.size();
    t.storage_type = tag;
    auto index = catalog.tensors.size() - 1;
    t.source_member = expanded ? 0 : index % 2;
    t.source_asset = t.source_member ? "part-2.gguf" : "part-1.gguf";
    t.source_header_sha256 = t.source_member ? "second-header" : "first-header";
    t.absolute_offset = (index + 1) * (uint64_t{1} << 31);
    std::copy(shape.begin(), shape.end(), t.normalized_extents.begin());
    uint64_t rows = 1;
    for (auto dim = shape.begin() + 1; dim != shape.end(); ++dim)
      rows *= *dim;
    EXPECT_TRUE(EncodedTensorByteSize(tag, *shape.begin(), rows, &t.byte_size));
  }

  void Residual(const std::string &b, bool ffn) {
    if (ffn) {
      Tensor(b + Name("hc_ffn_read.weight", "ffn_wide_res_read.weight",
                      "ffn_read.weight"),
             {3});
      Tensor(b + Name("hc_ffn_write.weight", "ffn_wide_res_write.weight",
                      "ffn_write.weight"),
             {3});
      if (matrix)
        Tensor(b + "hc_ffn_mix.weight", {3, 3}, ox || inline_predictor ? 0 : 1);
      else
        Tensor(
            b + Name("", "ffn_wide_res_retention.weight", "ffn_retain.weight"),
            {3});
    } else {
      Tensor(b + Name("hc_attn_read.weight", "attn_wide_res_read.weight",
                      "attn_read.weight"),
             {3});
      Tensor(b + Name("hc_attn_write.weight", "attn_wide_res_write.weight",
                      "attn_write.weight"),
             {3});
      if (matrix)
        Tensor(b + "hc_attn_mix.weight", {3, 3},
               ox || inline_predictor ? 0 : 1);
      else
        Tensor(b + Name("", "attn_wide_res_retention.weight",
                        "attn_retain.weight"),
               {3});
    }
  }

  void Attention(const std::string &b, bool sparse) {
    Tensor(b + "attn_norm.weight", {3072});
    if (sparse) {
      Tensor(b + "attn_q.weight", {3072, 4096}, projection);
      Tensor(b + "attn_k.weight", {3072, 256}, projection);
      Tensor(b + "attn_v.weight", {3072, 256}, downward);
      Tensor(b + "attn_output.weight", {4096, 3072}, projection);
      const uint32_t index = !matrix && !expanded ? 30 : projection;
      Tensor(b + Name("indexer.attn_k.weight", "indexer.attn_k.weight",
                      "idx_wk.weight"),
             {3072, 128}, index);
      Tensor(b + Name("indexer.attn_q_b.weight", "indexer.attn_q_b.weight",
                      "idx_wq_b.weight"),
             {3072, 512}, index);
      Tensor(b + Name("indexer.proj.weight", "indexer.proj.weight",
                      "idx_weights.weight"),
             {3072, 4}, ox || inline_predictor ? 0 : index);
      Tensor(b + Name("indexer.q_norm.weight", "indexer.q_norm.weight",
                      "idx_q_norm.weight"),
             {3072});
      Tensor(b + Name("indexer.q_norm.bias", "indexer.q_norm.bias",
                      "idx_q_norm.bias"),
             {3072});
      Tensor(b + Name("indexer.k_norm.weight", "indexer.k_norm.weight",
                      "idx_k_norm.weight"),
             {128});
      Tensor(b + Name("indexer.k_norm.bias", "indexer.k_norm.bias",
                      "idx_k_norm.bias"),
             {128});
    } else {
      Tensor(b + Name("attn_q.weight", "attn_q.weight", "gdp_q.weight"),
             {3072, 3072}, projection);
      Tensor(b + Name("attn_k.weight", "attn_k.weight", "gdp_k.weight"),
             {3072, 9216}, projection);
      Tensor(b + Name("attn_v.weight", "attn_v.weight", "gdp_v.weight"),
             {3072, 4608}, downward);
      Tensor(
          b + Name("attn_gate.weight", "attn_gate.weight", "gdp_gate.weight"),
          {3072, 1536}, projection);
      Tensor(b + Name("attn_output.weight", "ssm_out.weight", "gdp_out.weight"),
             {1536, 3072}, projection);
      if (expanded) {
        Tensor(b + "gdp_q_conv.weight", {4, 3072});
        Tensor(b + "gdp_k_conv.weight", {4, 9216});
        Tensor(b + "gdp_v_conv.weight", {4, 4608});
      } else {
        Tensor(b + "ssm_conv1d.weight", {4, 16896});
      }
      Tensor(b + Name("ssm_a.weight", "ssm_a", "gdp_a_log.weight"), {24});
      Tensor(
          b + Name("ssm_alpha.weight", "ssm_alpha.weight", "gdp_decay.weight"),
          {3072, 24}, !matrix && !expanded ? 30 : projection);
      Tensor(b + Name("ssm_beta.weight", "ssm_beta.weight", "gdp_beta.weight"),
             {3072, 72}, !matrix && !expanded ? 30 : projection);
      Tensor(b + Name("ssm_dt.bias", "ssm_dt.bias", "gdp_dt_bias.weight"),
             {24});
      Tensor(
          b + Name("ssm_norm.weight", "ssm_norm.weight", "gdp_o_norm.weight"),
          {1536});
    }
  }

  void Ffn(const std::string &b, bool dense, bool predictor = false) {
    Tensor(b + "ffn_norm.weight", {3072});
    if (dense) {
      Tensor(b + "ffn_up.weight", {3072, 12288}, projection);
      Tensor(b + "ffn_down.weight", {12288, 3072}, downward);
      return;
    }
    if (!predictor)
      Tensor(b + Name("hc_moe_read.weight", "ffn_shortcut_wide_res_read.weight",
                      "moe_sc_read.weight"),
             {3});
    Tensor(b + Name("ffn_pre_exp_norm.weight", "ffn_shortcut_norm.weight",
                    "moe_sc_norm.weight"),
           {3072});
    Tensor(b + "ffn_gate_inp.weight", {3072, 512});
    Tensor(b + Name("exp_probs_b.bias", "exp_probs_b.bias", "ffn_exp_probs_b"),
           {512});
    Tensor(b + Name("ffn_latent_down.weight", "ffn_routed_down.weight",
                    "moe_down_proj.weight"),
           {3072, 768}, !matrix ? 8 : projection);
    Tensor(b + Name("ffn_routed_norm.weight", "ffn_routed_norm.weight",
                    "moe_up_norm.weight"),
           {768});
    Tensor(b + Name("ffn_latent_up.weight", "ffn_routed_up.weight",
                    "moe_up_proj.weight"),
           {768, 3072}, !matrix ? 8 : projection);
    Tensor(b + "ffn_up_shexp.weight", {3072, 4096}, projection);
    Tensor(b + "ffn_down_shexp.weight", {4096, 3072}, downward);
    Tensor(b + "ffn_up_exps.weight", {768, 4096, 512}, expert);
    Tensor(b + "ffn_down_exps.weight", {4096, 768, 512},
           expert == 12 ? 14 : expert);
  }

  GgufCatalog Build() {
    Int("block_count", expanded ? 44 : inline_predictor ? 41 : 40);
    Int("embedding_length", 3072);
    Int("context_length", 1048576);
    Int("attention.head_count", 16);
    Int("attention.key_length", 256);
    Int("attention.value_length", 256);
    Real("attention.layer_norm_rms_epsilon", double(1e-5f));
    Int(Name("hyper_connection.count", "wide_residual.stream_count",
             "wide_residual.count"),
        3);
    if (!matrix) {
      Real("wide_residual.max_forget", double(0.1f));
      Real(expanded ? "squared_relu_tanh_clamp_scale"
                    : "activation.relu_sqr_clamp",
           16);
      Int(expanded ? "gdp.num_householder" : "gdp.householder_count", 3);
    }
    Int(expanded ? "gdp.qk_head_count" : "ssm.group_count", 24);
    Int(expanded ? "gdp.v_head_count" : "ssm.time_step_rank", 24);
    Int(expanded ? "gdp.qk_head_dim" : "ssm.state_size", 128);
    Int(expanded ? "gdp.v_head_dim" : "ssm.inner_size", expanded ? 64 : 1536);
    Int(expanded ? "gdp.conv_kernel" : "ssm.conv_kernel", 4);
    Int(expanded ? "dsa.head_count" : "attention.indexer.head_count", 4);
    Int(expanded ? "dsa.head_dim" : "attention.indexer.key_length", 128);
    Int(expanded ? "dsa.top_k" : "attention.indexer.top_k", 2048);
    if (!expanded)
      Real("attention.layer_norm_epsilon", double(1e-6f));
    Int(Name("moe_latent_size", "expert_latent_length", "expert_latent_dim"),
        768);
    Int("expert_count", 512);
    Int("expert_used_count", 10);
    Int("expert_shared_count", 1);
    Real(expanded ? "expert_weight_scale" : "expert_weights_scale",
         double(3.16f));
    Tensor("token_embd.weight", {3072, 262144}, projection);
    Tensor("output.weight", {3072, 262144}, downward);
    Tensor("output_norm.weight", {3072});
    Tensor(Name("hc_head_read.weight", "wide_res_readout.weight",
                "output_wide_read.weight"),
           {3});
    std::vector<MetadataScalar> kv, dense, routed, indexer;
    for (uint32_t i = 0; i < 40; ++i) {
      const auto is_sparse = Has(kSparse, i);
      const auto is_dense = Has(kDense, i);
      const auto moe = !is_dense && !Has(kNoFfn, i);
      kv.emplace_back(uint64_t(is_sparse));
      dense.emplace_back(uint64_t(is_dense ? 12288 : 0));
      routed.emplace_back(uint64_t(moe ? 4096 : 0));
      indexer.emplace_back(is_sparse);
      const auto physical = expanded ? kExpandedMixer[i] : i;
      const auto mix = "blk." + std::to_string(physical) + ".";
      Residual(mix, false);
      Attention(mix, is_sparse);
      if (is_dense || moe) {
        const auto ffn =
            "blk." + std::to_string(physical + (expanded && is_dense)) + ".";
        Residual(ffn, true);
        Ffn(ffn, is_dense);
      }
    }
    if (expanded) {
      Field("hybrid_layer_pattern", std::string(kPattern), 8);
      Field("router_bias_space", std::string("score"), 8);
      Int("attention.head_count_kv", 1);
      Int("feed_forward_length", 12288);
      Int("expert_feed_forward_length", 4096);
    } else {
      Int("vocab_size", 262144);
      if (inline_predictor) {
        kv.emplace_back(uint64_t(1));
        dense.emplace_back(uint64_t(0));
        routed.emplace_back(uint64_t(4096));
      }
      Array("attention.head_count_kv", std::move(kv));
      Array("feed_forward_length", std::move(dense));
      Array("expert_feed_forward_length", std::move(routed));
      if (!matrix)
        Array("attention.indexer.types", std::move(indexer), 7);
    }
    if (expanded || inline_predictor) {
      Int("nextn_predict_layers", 1);
      const std::string b = inline_predictor ? "blk.40." : "mtp.";
      const auto input = b + (inline_predictor ? "nextn." : "");
      Tensor(input + "enorm.weight", {3072});
      Tensor(input + "hnorm.weight", {3072});
      Tensor(input + "eh_proj.weight", {6144, 3072}, 8);
      Tensor(input + "shared_head_norm.weight", {3072});
      Attention(b, true);
      Ffn(b, false, true);
    }
    return std::move(catalog);
  }
};

TEST(Mistral5Descriptor,
     BindsAllPublishedLayoutsWithoutChangingTensorIdentity) {
  EXPECT_EQ(FindArchitectureSpec("nemochonk"),
            FindArchitectureSpec("mistral5"));
  ASSERT_NE(FindArchitectureSpec("mistral5"), nullptr);
  EXPECT_STREQ(FindArchitectureSpec("mistral5")->backbone, "mistral5");

  for (const auto storage :
       {Storage::kAtomic, Storage::kOx, Storage::kMrfakename, Storage::kDanil,
        Storage::kFoobarbif}) {
    SCOPED_TRACE(int(storage));
    const bool expanded = storage == Storage::kDanil;
    const bool inline_predictor = storage == Storage::kFoobarbif;
    const auto catalog = Fixture(storage).Build();
    ASSERT_EQ(catalog.tensors.size(), expanded           ? 1139
                                      : inline_predictor ? 1075
                                                         : 1048);
    ModelDescriptor model;
    std::string error;
    ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
    EXPECT_EQ(model.family, "mistral5");
    EXPECT_EQ(model.stored_layer_count, expanded           ? 44
                                        : inline_predictor ? 41
                                                           : 40);
    ASSERT_EQ(model.layers.size(), 40u);
    EXPECT_EQ(model.embedding_width, 3072u);
    EXPECT_EQ(model.vocabulary_size, 262144u);
    EXPECT_EQ(model.training_context, 1048576u);
    EXPECT_FALSE(model.output_tied_to_embedding);
    ASSERT_TRUE(model.mistral5 && model.ssm && model.routed_experts);
    const auto &f = *model.mistral5;
    ASSERT_EQ(f.physical_blocks.size(), model.layers.size());
    EXPECT_EQ(f.sublayer_pattern, kPattern);
    EXPECT_EQ(f.sublayer_pattern.size(), 72u);
    EXPECT_EQ(f.residual_streams, 3u);
    EXPECT_EQ(f.max_forget, double(0.1f));
    EXPECT_EQ(f.indexer_epsilon, double(1e-6f));
    EXPECT_EQ(f.indexer_top_k, 2048u);
    EXPECT_EQ(f.gdp_updates, 3u);
    EXPECT_EQ(model.ssm->convolution_history_elements, 50688u);
    EXPECT_EQ(model.ssm->recurrent_state_elements, 196608u);
    EXPECT_EQ(model.routed_experts->expert_count, 512u);
    EXPECT_EQ(model.routed_experts->experts_per_token, 10u);
    EXPECT_FLOAT_EQ(model.routed_experts->weight_scale, 3.16f);

    std::unordered_set<std::string> bound;
    const auto check = [&](const auto &bindings) {
      for (const auto &b : bindings) {
        EXPECT_TRUE(bound.insert(b.tensor.name).second);
        const auto *source = FindTensor(catalog, b.tensor.name);
        ASSERT_NE(source, nullptr);
        EXPECT_EQ(b.tensor.absolute_offset, source->absolute_offset);
        EXPECT_EQ(b.tensor.source_member, source->source_member);
        EXPECT_EQ(b.tensor.source_asset, source->source_asset);
        EXPECT_EQ(b.tensor.source_header_sha256, source->source_header_sha256);
        EXPECT_EQ(b.tensor.normalized_extents, source->normalized_extents);
        EXPECT_EQ(b.tensor.storage_type, source->storage_type);
        EXPECT_EQ(b.tensor.rank, source->rank);
      }
    };
    check(model.globals);
    uint32_t attention = 0, gdp = 0;
    for (uint32_t i = 0; i < model.layers.size(); ++i) {
      const auto &layer = model.layers[i];
      EXPECT_EQ(layer.index, i);
      EXPECT_EQ(f.physical_blocks[i].mixer, expanded ? kExpandedMixer[i] : i);
      if (Has(kNoFfn, i)) {
        EXPECT_FALSE(f.physical_blocks[i].ffn);
        EXPECT_EQ(f.physical_blocks[i].ffn_kind,
                  Mistral5Descriptor::FfnKind::kNone);
        EXPECT_EQ(layer.feed_forward_width, 0u);
      } else {
        EXPECT_EQ(f.physical_blocks[i].ffn,
                  f.physical_blocks[i].mixer + (expanded && Has(kDense, i)));
        EXPECT_EQ(layer.feed_forward_width, Has(kDense, i) ? 12288u : 4096u);
        EXPECT_EQ(f.physical_blocks[i].ffn_kind,
                  Has(kDense, i) ? Mistral5Descriptor::FfnKind::kDense
                                 : Mistral5Descriptor::FfnKind::kLatentExperts);
      }
      if (Has(kSparse, i)) {
        EXPECT_EQ(layer.kind, LayerKind::kAttention);
        EXPECT_EQ(layer.attention_ordinal, attention++);
        EXPECT_FALSE(layer.recurrent_ordinal);
      } else {
        EXPECT_EQ(layer.kind, LayerKind::kGatedDeltaProduct);
        EXPECT_EQ(layer.key_head_width, 128u);
        EXPECT_EQ(layer.value_head_width, 64u);
        EXPECT_EQ(layer.recurrent_ordinal, gdp++);
        EXPECT_FALSE(layer.attention_ordinal);
      }
      check(layer.tensors);
    }
    EXPECT_EQ(attention, 8u);
    EXPECT_EQ(gdp, 32u);
    EXPECT_EQ(bound.size(), expanded ? 1112u : 1048u);
    EXPECT_EQ(f.predictor.has_value(), expanded || inline_predictor);
    if (f.predictor) {
      ASSERT_TRUE(f.predictor);
      EXPECT_EQ(f.predictor->depth, 3u);
      EXPECT_EQ(f.predictor->tensors.size(), 27u);
      ASSERT_EQ(f.predictor->metadata.size(), 1u);
      EXPECT_EQ(f.predictor->metadata[0].key,
                catalog.architecture + ".nextn_predict_layers");
      EXPECT_EQ(f.predictor->physical_block,
                inline_predictor ? std::optional<uint32_t>(40) : std::nullopt);
      check(f.predictor->tensors);
      std::string name;
      ASSERT_TRUE(ExpectedTensorName(model, "ffn_up", 39, &name));
      EXPECT_EQ(name,
                expanded ? "blk.43.ffn_up.weight" : "blk.39.ffn_up.weight");
    }
    EXPECT_EQ(bound.size(), catalog.tensors.size());
  }
}

TEST(Mistral5Descriptor, SelectsStorageFromEvidenceAndRetainsVision) {
  auto fixture = Fixture(Storage::kDanil);
  auto catalog = fixture.Build();
  catalog.architecture = "nemochonk";
  for (auto &field : catalog.metadata)
    field.key.replace(0, std::string_view("mistral5").size(),
                      catalog.architecture);
  catalog.metadata.push_back({"nemochonk.vision.image_size", 4, uint64_t(448)});
  catalog.metadata.push_back({"clip.vision.patch_size", 4, uint64_t(14)});
  fixture.Tensor("vision.patch_embd.weight", {14, 14, 3, 1024}, 1);
  catalog.tensors.push_back(fixture.catalog.tensors.back());
  ModelDescriptor model;
  std::string error;
  ASSERT_TRUE(LoadModelDescriptor(catalog, &model, &error)) << error;
  EXPECT_EQ(model.family, "mistral5");
  ASSERT_TRUE(model.mistral5);
  EXPECT_EQ(model.mistral5->storage_layout,
            Mistral5StorageLayout::kExpandedDense);
  ASSERT_EQ(model.mistral5->vision_tensors.size(), 1u);
  EXPECT_EQ(model.mistral5->vision_tensors[0].name, "vision.patch_embd.weight");
  EXPECT_EQ(model.mistral5->vision_tensors[0].normalized_extents,
            (std::array<int64_t, 4>{14, 14, 3, 1024}));
  ASSERT_EQ(model.mistral5->vision_metadata.size(), 2u);
  EXPECT_EQ(model.mistral5->vision_metadata[0].key,
            "nemochonk.vision.image_size");
  EXPECT_EQ(model.mistral5->vision_metadata[1].key, "clip.vision.patch_size");
}

MetadataRecord &Field(GgufCatalog &catalog, const char *key) {
  for (auto &field : catalog.metadata)
    if (field.key == catalog.architecture + "." + key)
      return field;
  std::abort();
}

TensorRecord &Tensor(GgufCatalog &catalog, const char *name) {
  for (auto &tensor : catalog.tensors)
    if (tensor.name == name)
      return tensor;
  std::abort();
}

void Reject(const GgufCatalog &catalog, const char *diagnostic) {
  ModelDescriptor model;
  model.family = "previous";
  model.layers.resize(1);
  std::string error;
  EXPECT_FALSE(LoadModelDescriptor(catalog, &model, &error));
  EXPECT_NE(error.find(diagnostic), std::string::npos) << error;
  EXPECT_EQ(model.family, "previous");
  EXPECT_EQ(model.layers.size(), 1u);
  EXPECT_FALSE(model.mistral5);
}

TEST(Mistral5Descriptor, RejectsMalformedPhysicalAndMetadataSchedules) {
  const auto fused = Fixture(Storage::kMrfakename).Build();
  auto catalog = fused;
  Field(catalog, "attention.head_count_kv").elements[0] = uint64_t(1);
  Reject(catalog, "indexer schedule disagrees");
  catalog = fused;
  Field(catalog, "feed_forward_length").elements[0] = uint64_t(0);
  Field(catalog, "feed_forward_length").elements[2] = uint64_t(12288);
  Reject(catalog, "FFN tensors disagree");
  catalog = fused;
  Field(catalog, "expert_feed_forward_length").elements.pop_back();
  Reject(catalog, "wrong array length");
  catalog = fused;
  Tensor(catalog, "blk.0.attn_wide_res_retention.weight")
      .normalized_extents[1] = 3;
  Reject(catalog, "tensor logical shape mismatch");
  catalog = fused;
  Tensor(catalog, "blk.0.attn_wide_res_read.weight").byte_size -= 4;
  Reject(catalog, "encoded extent mismatch");
  catalog = fused;
  auto alias = Tensor(catalog, "wide_res_readout.weight");
  alias.name = "output_wide_read.weight";
  catalog.tensors.push_back(alias);
  Reject(catalog, "exactly one residual readout");

  const auto expanded = Fixture(Storage::kDanil).Build();
  catalog = expanded;
  Field(catalog, "block_count").scalar = uint64_t(40);
  Reject(catalog, "block_count disagrees");
  catalog = expanded;
  Field(catalog, "hybrid_layer_pattern").scalar = std::string("M-M-");
  Reject(catalog, "hybrid_layer_pattern");
  catalog = expanded;
  Tensor(catalog, "blk.43.ffn_up.weight").name = "blk.44.ffn_up.weight";
  Reject(catalog, "mixer tensors disagree");
}

TEST(Mistral5Descriptor, RejectsPartialOrUnannouncedPredictor) {
  const auto expanded = Fixture(Storage::kDanil).Build();
  auto catalog = expanded;
  catalog.tensors.erase(std::remove_if(catalog.tensors.begin(),
                                       catalog.tensors.end(),
                                       [](const auto &t) {
                                         return t.name == "mtp.idx_k_norm.bias";
                                       }),
                        catalog.tensors.end());
  Reject(catalog, "missing required tensor: mtp.idx_k_norm.bias");
  catalog = expanded;
  Field(catalog, "nextn_predict_layers").scalar = uint64_t(0);
  Reject(catalog, "unbound mistral5 tensor: mtp.");
  catalog = expanded;
  Field(catalog, "nextn_predict_layers").scalar = uint64_t(2);
  Reject(catalog, "one MTP predictor layer");
  catalog = expanded;
  Tensor(catalog, "mtp.ffn_up_exps.weight").rank = 2;
  Reject(catalog, "rank or encoding: mtp.ffn_up_exps.weight");
  catalog = Fixture(Storage::kFoobarbif).Build();
  Field(catalog, "attention.head_count_kv").elements.back() = uint64_t(0);
  Reject(catalog, "inline predictor metadata");
  catalog = Fixture(Storage::kFoobarbif).Build();
  Field(catalog, "nextn_predict_layers").scalar = uint64_t(0);
  Reject(catalog, "block_count disagrees");
}
} // namespace
} // namespace hrx::model
