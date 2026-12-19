// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/qwen4exp.h"
#include "tools/model/architecture_spec.h"
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/architectures/qwen4exp.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <set>

namespace hrx::model {
namespace {
struct Close {
  void operator()(FILE *f) const {
    if (f)
      std::fclose(f);
  }
};
using File = std::unique_ptr<FILE, Close>;
struct Input {
  std::vector<File> files;
  GgufCatalogSet catalog;
  std::string error;
  Input() {
    const char *root = std::getenv("HRX_FLASH_NEXT_GGUF_DIR");
    if (!root || !*root) {
      error = "HRX_FLASH_NEXT_GGUF_DIR is required";
      return;
    }
    std::vector<FILE *> raw;
    for (unsigned i = 1; i <= 4; ++i) {
      files.emplace_back(std::fopen(
          (std::string(root) + "/model-0000" + std::to_string(i) + ".gguf")
              .c_str(),
          "rb"));
      if (!files.back()) {
        error = "cannot open explicit split member";
        return;
      }
      raw.push_back(files.back().get());
    }
    ReadGgufCatalogSet(raw, &catalog, &error);
  }
};
Input &Inputs() {
  static Input input;
  return input;
}
MetadataRecord &Field(GgufCatalog &c, const char *name) {
  auto it = std::find_if(c.metadata.begin(), c.metadata.end(),
                         [&](const auto &m) { return m.key == name; });
  if (it == c.metadata.end())
    std::abort();
  return *it;
}
TEST(Qwen4ExpFacts, SplitSetFailuresPreserveOutput) {
  auto &in = Inputs();
  ASSERT_TRUE(in.error.empty()) << in.error;
  for (unsigned bad = 0; bad < 3; ++bad) {
    std::vector<FILE *> files;
    for (const auto &f : in.files)
      files.push_back(f.get());
    if (bad == 0)
      files.pop_back();
    if (bad == 1)
      std::swap(files[0], files[1]);
    if (bad == 2)
      files[3] = files[2];
    GgufCatalogSet out;
    out.merged.name = "preserved";
    std::string error;
    EXPECT_FALSE(ReadGgufCatalogSet(files, &out, &error)) << bad;
    EXPECT_EQ(out.merged.name, "preserved");
    EXPECT_FALSE(error.empty());
  }
}
TEST(Qwen4ExpFacts, ExactAllMemberBindingsAndNewSourceFacts) {
  auto &in = Inputs();
  ASSERT_TRUE(in.error.empty()) << in.error;
  const auto &c = in.catalog.merged;
  ASSERT_EQ(in.catalog.members.size(), 4u);
  EXPECT_TRUE(in.catalog.members.front().tensors.empty());
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(ReadQwen4ExpDescriptor(c, &m, &error)) << error;
  ASSERT_TRUE(m.qwen4exp);
  ASSERT_TRUE(m.ssm);
  ASSERT_TRUE(m.routed_experts);
  EXPECT_EQ(m.family, "qwen4exp");
  EXPECT_NE(FindArchitectureSpec("qwen4exp"), nullptr);
  EXPECT_NE(hrx::loom_port::SelectArchitecture("qwen4exp"), nullptr);
  EXPECT_EQ(m.layers.size(), 48u);
  EXPECT_EQ(m.embedding_width, 2560u);
  EXPECT_EQ(m.vocabulary_size, 248320u);
  EXPECT_EQ(m.qwen4exp->logical_vocabulary_size, 0u);
  EXPECT_EQ(m.qwen4exp->residual_streams, 4u);
  EXPECT_EQ(m.qwen4exp->hyperconnection_rank, 320u);
  EXPECT_EQ(m.routed_experts->expert_count, 512u);
  EXPECT_EQ(m.routed_experts->experts_per_token, 10u);
  EXPECT_EQ(m.ssm->recurrent_state_elements, 786432u);
  EXPECT_EQ(m.ssm->convolution_history_elements, 30720u);
  EXPECT_GT(m.qwen4exp->ple_multipliers[0], uint64_t(1) << 30);
  EXPECT_EQ(m.qwen4exp->ple_layers, std::vector<uint64_t>({1}));
  EXPECT_EQ(m.qwen4exp->ple_table_rows, 320001536u);
  EXPECT_EQ(m.qwen4exp->ple_logical_rows, 320001446u);
  size_t count = 0, recurrent = 0, sparse = 0;
  std::set<std::string> names;
  std::set<uint32_t> members;
  auto check = [&](const auto &bindings) {
    for (const auto &b : bindings) {
      const auto &t = b.tensor;
      const auto *original = FindTensor(c, t.name);
      ASSERT_NE(original, nullptr);
      EXPECT_TRUE(names.insert(t.name).second);
      EXPECT_EQ(t.absolute_offset, original->absolute_offset);
      EXPECT_EQ(t.byte_size, original->byte_size);
      EXPECT_EQ(t.source_member, original->source_member);
      EXPECT_EQ(t.source_header_sha256, original->source_header_sha256);
      ASSERT_LT(t.source_member, in.catalog.members.size());
      EXPECT_LE(t.absolute_offset + t.byte_size,
                in.catalog.members[t.source_member].file_size);
      members.insert(t.source_member);
      ++count;
    }
  };
  check(m.globals);
  for (const auto &l : m.layers) {
    check(l.tensors);
    if (l.kind == LayerKind::kGatedDeltaNet)
      ++recurrent;
    else
      ++sparse;
    EXPECT_EQ(l.kind, (l.index + 1) % 4 ? LayerKind::kGatedDeltaNet
                                        : LayerKind::kAttention);
  }
  EXPECT_EQ(count, 1224u);
  EXPECT_EQ(recurrent, 36u);
  EXPECT_EQ(sparse, 12u);
  EXPECT_EQ(members, std::set<uint32_t>({1, 2, 3}));
  ModelDescriptor registered;
  ASSERT_TRUE(LoadModelDescriptor(c, &registered, &error)) << error;
  EXPECT_EQ(registered.family, m.family);
  EXPECT_EQ(registered.layers.size(), m.layers.size());
}
TEST(Qwen4ExpFacts, MalformedRolesMetadataAndGeometryAreTransactional) {
  auto &in = Inputs();
  ASSERT_TRUE(in.error.empty()) << in.error;
  for (unsigned bad = 0; bad < 15; ++bad) {
    auto c = in.catalog.merged;
    if (bad == 0)
      c.tensors.pop_back();
    if (bad == 1)
      c.tensors[0].storage_type = 30;
    if (bad == 2)
      ++c.tensors[0].rank;
    if (bad == 3)
      --c.tensors[0].normalized_extents[0];
    if (bad == 4)
      --c.tensors[0].byte_size;
    if (bad == 5)
      c.tensors.push_back(c.tensors.front());
    if (bad == 6) {
      auto t = c.tensors.front();
      t.name = "extra.weight";
      c.tensors.push_back(t);
    }
    if (bad == 7)
      Field(c, "qwen4exp.attention.compress_ratios").elements.pop_back();
    if (bad == 8)
      Field(c, "qwen4exp.hyper_connection.count").scalar = std::string("4");
    if (bad == 9)
      Field(c, "qwen4exp.attention.layer_norm_rms_epsilon").scalar = -1.0;
    if (bad == 10)
      Field(c, "qwen4exp.ple.head_offsets").elements[1] = uint64_t(1);
    if (bad == 11)
      Field(c, "qwen4exp.ple.layer_multipliers").elements[0] =
          uint64_t(INT64_MAX);
    if (bad == 12) {
      MetadataRecord f;
      f.key = "qwen4exp.attention.causal";
      f.source_type = 7;
      f.scalar = false;
      c.metadata.push_back(f);
    }
    if (bad == 13) {
      MetadataRecord f;
      f.key = "qwen4exp.nextn_predict_layers";
      f.source_type = 4;
      f.scalar = uint64_t(1);
      c.metadata.push_back(f);
    }
    if (bad == 14) {
      auto &t =
          *std::find_if(c.tensors.begin(), c.tensors.end(), [](const auto &t) {
            return t.name == "per_layer_token_embd.weight";
          });
      t.normalized_extents[1] = 320001445;
      ASSERT_TRUE(
          EncodedTensorByteSize(t.storage_type, 160, 320001445, &t.byte_size));
    }
    ModelDescriptor m;
    m.family = "preserved";
    m.vocabulary_size = 17;
    std::string error;
    EXPECT_FALSE(ReadQwen4ExpDescriptor(c, &m, &error)) << bad;
    EXPECT_EQ(m.family, "preserved");
    EXPECT_EQ(m.vocabulary_size, 17u);
    EXPECT_FALSE(error.empty());
  }
}
TEST(Qwen4ExpFacts, LogicalVocabularyUsesOriginalHeaderAndRestoresCursor) {
  auto &in = Inputs();
  ASSERT_TRUE(in.error.empty()) << in.error;
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(ReadQwen4ExpDescriptor(in.catalog.merged, &m, &error)) << error;
  FILE *f = in.files.front().get();
  ASSERT_EQ(std::fseek(f, 7, SEEK_SET), 0);
  ASSERT_TRUE(ResolveQwen4ExpVocabulary(f, in.catalog.merged, &m, &error))
      << error;
  EXPECT_EQ(std::ftell(f), 7);
  EXPECT_EQ(m.qwen4exp->logical_vocabulary_size, 248077u);
  EXPECT_EQ(m.qwen4exp->ple_reset_id, 248044u);
  EXPECT_NE(m.qwen4exp->ple_reset_id, 248046u);
  // The primary contains header only, so this copies no tensor payload.
  const auto bytes = in.catalog.members[0].file_size;
  std::vector<char> header(bytes);
  ASSERT_EQ(std::fseek(f, 0, SEEK_SET), 0);
  ASSERT_EQ(std::fread(header.data(), 1, header.size(), f), header.size());
  const auto *types =
      FindMetadata(in.catalog.merged, "tokenizer.ggml.token_type");
  ASSERT_TRUE(types && types->int32_array);
  for (unsigned bad = 0; bad < 5; ++bad) {
    File tmp(std::tmpfile());
    ASSERT_TRUE(tmp);
    auto data = header;
    auto set = [&](uint64_t id, int32_t v) {
      const auto at = types->int32_array->begin() + id * 4;
      for (unsigned j = 0; j < 4; ++j)
        data[at + j] = char(uint32_t(v) >> (8 * j));
    };
    if (bad == 0)
      set(1, 5);
    if (bad == 1)
      for (uint64_t i = 0; i < m.vocabulary_size; ++i)
        set(i, 5);
    if (bad == 2)
      set(0, 9);
    auto c = in.catalog.merged;
    if (bad == 3)
      Field(c, "tokenizer.ggml.eos_token_id").scalar = uint64_t(248319);
    if (bad == 4)
      --Field(c, "tokenizer.ggml.token_type").element_count;
    ASSERT_EQ(std::fwrite(data.data(), 1, data.size(), tmp.get()), data.size());
    ASSERT_EQ(std::fseek(tmp.get(), 11, SEEK_SET), 0);
    auto result = m;
    result.qwen4exp->logical_vocabulary_size = 9;
    EXPECT_FALSE(ResolveQwen4ExpVocabulary(tmp.get(), c, &result, &error))
        << bad;
    EXPECT_EQ(std::ftell(tmp.get()), 11);
    EXPECT_EQ(result.qwen4exp->logical_vocabulary_size, 9u);
  }
}
TEST(Qwen4ExpFacts, ConfigurationRetainsAliasesFormatsAndLogicalRange) {
  auto &in = Inputs();
  ASSERT_TRUE(in.error.empty()) << in.error;
  ModelDescriptor m;
  std::string error;
  ASSERT_TRUE(ReadQwen4ExpDescriptor(in.catalog.merged, &m, &error)) << error;
  ASSERT_TRUE(ResolveQwen4ExpVocabulary(in.files.front().get(),
                                        in.catalog.merged, &m, &error))
      << error;
  for (const auto [t, c] : std::vector<std::pair<uint64_t, uint64_t>>{
           {8, 64}, {17, 128}, {512, 262144}}) {
    hrx::loom_port::ConfigurationSettings s;
    s.token_capacity = t;
    s.context_capacity = c;
    s.weight_members = {"primary", "part1", "part2", "part3"};
    hrx::loom_port::ConfigurationFacts result;
    ASSERT_TRUE(hrx::loom_port::EmitQwen4ExpConfiguration(m, "primary", s,
                                                          &result, &error))
        << error;
    EXPECT_EQ(result.parameters.size(), 1224u);
    for (const auto &p : result.parameters)
      EXPECT_EQ(p.source_asset, s.weight_members[p.tensor.source_member]);
    EXPECT_NE(result.source.find("@loom_port.model.vocabulary_size = 248077"),
              std::string::npos);
    EXPECT_NE(result.source.find("physical_vocabulary_size = 248320"),
              std::string::npos);
    EXPECT_NE(result.source.find("ple_multiplier_0 = 23703573157769 : i64"),
              std::string::npos);
    EXPECT_EQ(result.source.find("command.def"), std::string::npos);
    EXPECT_NE(result.source.find("recurrent_state_bytes = 115642624 : i64"),
              std::string::npos);
    EXPECT_NE(result.source.find("ple_token_origin = 115458048 : i64"),
              std::string::npos);
    EXPECT_NE(result.source.find("ple_conv_origin = 115458304 : i64"),
              std::string::npos);
    EXPECT_NE(result.source.find("qsa_layer_state_bytes = " +
                                 std::to_string(2112 * c + 768) + " : i64"),
              std::string::npos);
    EXPECT_NE(result.source.find(
                  "qsa_state_bytes = " + std::to_string(12 * (2112 * c + 768)) +
                  " : i64"),
              std::string::npos);
    const char *dump = std::getenv("HRX_FLASH_NEXT_CONFIG_OUTPUT");
    if (dump && t == 17) {
      File f(std::fopen(dump, "wb"));
      ASSERT_TRUE(f);
      ASSERT_EQ(
          std::fwrite(result.source.data(), 1, result.source.size(), f.get()),
          result.source.size());
    }
    for (unsigned bad = 0; bad < 23; ++bad) {
      auto settings = s;
      auto descriptor = m;
      if (bad == 0)
        settings.weight_members.pop_back();
      if (bad == 1)
        settings.context_capacity = 1;
      if (bad == 2)
        descriptor.qwen4exp->logical_vocabulary_size = 0;
      if (bad == 3)
        descriptor.layers[0].tensors.pop_back();
      if (bad == 4)
        descriptor.qwen4exp->logical_vocabulary_size =
            descriptor.vocabulary_size + 1;
      if (bad == 5)
        settings.weight_members[3] = settings.weight_members[2];
      if (bad == 6)
        descriptor.layers[0].tensors[0].role = "bad;name";
      if (bad == 7)
        descriptor.layers[0].tensors[0].tensor.source_member = 99;
      if (bad == 8)
        descriptor.qwen4exp->indexer_heads = 8;
      if (bad == 9)
        descriptor.qwen4exp->indexer_key_width = 256;
      if (bad == 10)
        descriptor.qwen4exp->indexer_top_k = 512;
      if (bad == 11)
        descriptor.rms_epsilon = 1e-5;
      if (bad == 12)
        descriptor.qwen4exp->residual_streams = 2;
      if (bad == 13)
        descriptor.qwen4exp->compression_ratios[3] = 0;
      if (bad == 14)
        descriptor.qwen4exp->ple_layers = {2};
      if (bad == 15)
        settings.context_capacity = 65;
      if (bad == 16)
        descriptor.ssm->convolution_kernel = 3;
      if (bad == 17)
        descriptor.rope.base = 10000;
      if (bad == 18)
        descriptor.routed_experts->experts_per_token = 8;
      if (bad == 19)
        descriptor.layers[3].query_heads = 12;
      if (bad == 20)
        descriptor.qwen4exp->logical_vocabulary_size = 255;
      if (bad == 21)
        settings.context_capacity = 262208;
      if (bad == 22)
        descriptor.qwen4exp->ple_convolution = 3;
      result.source = "preserved";
      result.parameters.clear();
      EXPECT_FALSE(hrx::loom_port::EmitQwen4ExpConfiguration(
          descriptor, "primary", settings, &result, &error))
          << bad;
      if (bad == 15)
        EXPECT_NE(error.find("context aligned to 64 tokens"),
                  std::string::npos);
      if (bad == 21) {
        EXPECT_NE(error.find("context=262208"), std::string::npos);
        EXPECT_NE(error.find("kernel maximum 262144"), std::string::npos);
      }
      EXPECT_EQ(result.source, "preserved");
      EXPECT_TRUE(result.parameters.empty());
    }
  }
}
} // namespace
} // namespace hrx::model
