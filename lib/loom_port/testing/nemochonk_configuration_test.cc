// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "lib/loom_port/chat_policy.h"
#include "lib/loom_port/configuration.h"
#include "lib/loom_port/gguf_model_builder.h"
#include "lib/loom_port/testing/prepare_vm.h"
#include "lib/loom_port/tokenizer_materialization.h"
#include "tools/model/gguf_catalog.h"
#include "tools/model/text_metadata.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "iree/tokenizer/tokenizer.h"

namespace hrx::loom_port {
namespace {
namespace fs = std::filesystem;

uint64_t ConfigValue(const std::string &source, const std::string &name,
                     const std::string &type) {
  const std::string prefix = "config.def @" + name + " = ";
  const auto begin = source.find(prefix);
  EXPECT_NE(begin, std::string::npos) << name;
  if (begin == std::string::npos)
    return 0;
  const auto value = begin + prefix.size();
  const auto end = source.find(" : " + type, value);
  EXPECT_NE(end, std::string::npos) << name;
  return end == std::string::npos
             ? 0
             : std::stoull(source.substr(value, end - value));
}

struct Sample {
  const char *name;
  uint32_t blocks;
  uint32_t count;
  std::set<uint32_t> codecs;
  bool baked_decay = false;

  bool expanded() const { return blocks == 44; }
  fs::path directory() const {
    return fs::path(std::getenv("NEMOCHONK_FIXTURES")) / name;
  }
  std::vector<std::string> members() const {
    if (expanded())
      return {(directory() / "model.gguf").string()};
    return {(directory() / "model-00001-of-00002.gguf").string(),
            (directory() / "model-00002-of-00002.gguf").string()};
  }
};

const Sample kSamples[] = {
    {"atomic", 40, 1048, {0, 1, 12, 14}},
    {"ox", 40, 1048, {0, 30, 39}},
    {"mrfakename", 40, 1048, {0, 8, 12, 14, 30}, true},
    {"danil", 44, 1139, {0, 8, 39}},
};

using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
File Open(const std::string &path) {
  File file(std::fopen(path.c_str(), "rb"), &std::fclose);
  if (file && std::setvbuf(file.get(), nullptr, _IONBF, 0) != 0)
    file.reset();
  return file;
}

TEST(NemoChonkConfiguration, ElasticPoolProbeRespectsPreparationBounds) {
  const char *fixtures = std::getenv("NEMOCHONK_FIXTURES");
  ASSERT_NE(fixtures, nullptr);
  const auto path = fs::path(fixtures) / "elastic-prepare" / "prepare.loom";
  constexpr int64_t kMaximumPool = 1 << 23;
  constexpr int64_t kPageTokens = 64;
  for (const bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    testing::PreparationRequest request;
    request.prefill = 512;
    request.context = 4096;
    // The 88 GiB live Serve probe first accepts one context, then probes
    // progressively larger candidates. Pin the guard's nearest boundary
    // along with the recorded passing and failing candidates.
    for (const int64_t pool :
         {request.context, int64_t{(1 << 22) + kPageTokens}, int64_t{7689536},
          kMaximumPool}) {
      SCOPED_TRACE(pool);
      request.pool = pool;
      testing::PreparationObservation observed;
      std::string error;
      ASSERT_TRUE(testing::RunPreparationFromPath(path.string(), bytecode,
                                                  request, &observed, &error))
          << error;
      ASSERT_FALSE(observed.configurations.empty());
      for (const auto &configuration : observed.configurations)
        EXPECT_EQ(configuration.value, pool);
      std::array<int64_t, 13> geometry;
      ASSERT_EQ(observed.buffers[6].size(), sizeof(geometry));
      std::memcpy(geometry.data(), observed.buffers[6].data(),
                  sizeof(geometry));
      EXPECT_EQ(geometry[10], 24);
      EXPECT_EQ(geometry[11], pool * 512);
      EXPECT_EQ(geometry[12], 32768);
    }
    for (const int64_t pool :
         {kMaximumPool + kPageTokens, kMaximumPool - 1, INT64_MAX}) {
      SCOPED_TRACE(pool);
      request.pool = pool;
      testing::PreparationObservation observed;
      std::string error;
      EXPECT_FALSE(testing::RunPreparationFromPath(path.string(), bytecode,
                                                   request, &observed, &error));
      EXPECT_EQ(observed.requirements, std::vector<int32_t>{0});
      EXPECT_TRUE(observed.stages.empty());
      EXPECT_NE(error.find("Mistral 5 requires the 40-block Nano trunk"),
                std::string::npos);
    }
  }
}

TEST(NemoChonkConfiguration, PhysicalHeadersBindEveryTrunkAndPredictorRole) {
  ASSERT_NE(std::getenv("NEMOCHONK_FIXTURES"), nullptr);
  constexpr char kPattern[] =
      "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
  for (const auto &sample : kSamples) {
    SCOPED_TRACE(sample.name);
    auto paths = sample.members();
    std::vector<File> owners;
    std::vector<FILE *> files;
    for (const auto &path : paths) {
      owners.push_back(Open(path));
      ASSERT_TRUE(owners.back()) << path;
      files.push_back(owners.back().get());
    }
    model::GgufCatalogSet catalogs;
    std::string error;
    if (sample.expanded()) {
      ASSERT_TRUE(model::ReadGgufCatalog(files[0], &catalogs.merged, &error))
          << error;
      catalogs.members.push_back(catalogs.merged);
    } else {
      ASSERT_TRUE(model::ReadGgufCatalogSet(files, &catalogs, &error)) << error;
    }
    ASSERT_EQ(catalogs.members.size(), paths.size());
    ASSERT_EQ(catalogs.merged.tensors.size(), sample.count);
    for (const auto &member : catalogs.members) {
      EXPECT_LT(member.header_end, 128u * 1024);
      EXPECT_LT(member.bytes_read, 128u * 1024);
      EXPECT_GT(member.file_size, member.header_end);
    }
    std::unique_ptr<GgufModelBuilder> builder;
    const bool opened =
        sample.expanded()
            ? GgufModelBuilder::Open(paths[0], &builder, &error)
            : GgufModelBuilder::OpenSplit(paths, &builder, &error);
    ASSERT_TRUE(opened) << error;
    const auto &descriptor = builder->descriptor();
    ASSERT_TRUE(descriptor.mistral5);
    EXPECT_EQ(descriptor.family, "mistral5");
    EXPECT_EQ(descriptor.stored_layer_count, sample.blocks);
    ASSERT_EQ(descriptor.layers.size(), 40u);
    const auto &geometry = *descriptor.mistral5;
    ASSERT_EQ(geometry.physical_blocks.size(), 40u);
    EXPECT_EQ(geometry.sublayer_pattern, kPattern);
    EXPECT_EQ(geometry.predictor.has_value(), sample.expanded());
    EXPECT_EQ(geometry.residual_streams, 3u);
    EXPECT_EQ(geometry.gdp_updates, 3u);
    EXPECT_EQ(geometry.indexer_top_k, 2048u);

    std::set<std::string> names;
    std::set<uint32_t> codecs, members;
    const auto check_bindings = [&](const auto &bindings) {
      for (const auto &binding : bindings) {
        const auto &tensor = binding.tensor;
        EXPECT_FALSE(binding.role.empty()) << tensor.name;
        EXPECT_TRUE(names.insert(tensor.name).second) << tensor.name;
        const auto *record = model::FindTensor(catalogs.merged, tensor.name);
        ASSERT_NE(record, nullptr);
        EXPECT_EQ(tensor.normalized_extents, record->normalized_extents);
        EXPECT_EQ(tensor.rank, record->rank);
        EXPECT_EQ(tensor.storage_type, record->storage_type);
        EXPECT_EQ(tensor.byte_size, record->byte_size);
        EXPECT_EQ(tensor.absolute_offset, record->absolute_offset);
        EXPECT_EQ(tensor.source_member, record->source_member);
        ASSERT_LT(tensor.source_member, paths.size());
        if (!sample.expanded()) {
          EXPECT_FALSE(tensor.source_header_sha256.empty());
        }
        codecs.insert(tensor.storage_type);
        members.insert(tensor.source_member);
      }
    };
    uint32_t physical = 0, sparse = 0, gdp = 0;
    check_bindings(descriptor.globals);
    for (size_t i = 0; i < descriptor.layers.size(); ++i) {
      const auto &physical_block = geometry.physical_blocks[i];
      EXPECT_EQ(physical_block.mixer, physical);
      const auto &layer = descriptor.layers[i];
      if (layer.kind == model::LayerKind::kAttention)
        ++sparse;
      else if (layer.kind == model::LayerKind::kGatedDeltaProduct)
        ++gdp;
      if (physical_block.ffn) {
        if (sample.expanded() && physical_block.ffn_kind ==
                                     model::Mistral5Descriptor::FfnKind::kDense)
          ++physical;
        EXPECT_EQ(*physical_block.ffn, physical);
      }
      ++physical;
      check_bindings(layer.tensors);
    }
    EXPECT_EQ(sparse, 8u);
    EXPECT_EQ(gdp, 32u);
    EXPECT_EQ(physical, sample.blocks);

    ConfigurationFacts configuration;
    ASSERT_TRUE(DeriveConfiguration(descriptor, sample.name, {512, 4096},
                                    &configuration, &error))
        << error;
    EXPECT_EQ(
        ConfigValue(configuration.source, "mistral5.gdp_baked_decay", "index"),
        sample.baked_decay);
    const auto recurrent_origin = ConfigValue(
        configuration.source, "loom_port.serving.recurrent_origin", "offset");
    const auto recurrent_bytes = ConfigValue(
        configuration.source, "loom_port.serving.recurrent_bytes", "index");
    const auto cache_base = ConfigValue(
        configuration.source, "loom_port.serving.cache_base", "offset");
    // Preparation owns [0, 768 + 4 * history). At P512 the row history is
    // [512, 2560), followed by its progress record and reserved header tail.
    constexpr uint64_t kPreparationEnd = 768 + 4 * 512;
    EXPECT_GE(recurrent_origin, kPreparationEnd);
    EXPECT_EQ(recurrent_origin % 256, 0u);
    EXPECT_EQ(recurrent_bytes, 28409856u);
    EXPECT_EQ(cache_base, recurrent_origin + recurrent_bytes);
    EXPECT_EQ(ConfigValue(configuration.source,
                          "loom_port.serving.max_pool_capacity", "index"),
              1u << 23);
    if (geometry.predictor) {
      EXPECT_EQ(geometry.predictor->depth, 3u);
      EXPECT_EQ(geometry.predictor->tensors.size(), 27u);
      check_bindings(geometry.predictor->tensors);
    }
    EXPECT_EQ(names.size(), sample.count);
    EXPECT_EQ(codecs, sample.codecs);
    EXPECT_EQ(members.size(), paths.size());
  }
}

TEST(NemoChonkConfiguration, RejectsIncompleteAndReorderedSplitSets) {
  ASSERT_NE(std::getenv("NEMOCHONK_FIXTURES"), nullptr);
  for (const auto &sample : kSamples) {
    if (sample.expanded())
      continue;
    SCOPED_TRACE(sample.name);
    const auto paths = sample.members();
    std::unique_ptr<GgufModelBuilder> builder;
    std::string error;
    EXPECT_FALSE(GgufModelBuilder::Open(paths[0], &builder, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_FALSE(
        GgufModelBuilder::OpenSplit({paths[1], paths[0]}, &builder, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(builder, nullptr);
  }
}

TEST(NemoChonkConfiguration, QualifiesTekkenFromEachPrimaryHeader) {
  ASSERT_NE(std::getenv("NEMOCHONK_FIXTURES"), nullptr);
  for (const auto &sample : kSamples) {
    SCOPED_TRACE(sample.name);
    auto file = Open(sample.members()[0]);
    ASSERT_TRUE(file);
    model::GgufCatalog catalog;
    model::TextMetadata metadata;
    std::string error;
    ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
    ASSERT_TRUE(model::ReadTextMetadata(file.get(), catalog, &metadata, &error))
        << error;

    std::string json;
    ChatTemplateSelection selected;
    if (sample.expanded()) {
      std::optional<PublicationTokenFacts> publication;
      ASSERT_TRUE(DerivePublicationTokenFacts(file.get(), "mistral5", metadata,
                                              &publication, &error))
          << error;
      ASSERT_TRUE(publication);
      ASSERT_EQ(publication->effective_stops.size(), 1u);
      EXPECT_EQ(publication->effective_stops.front().id, 2);
      auto unclassified = metadata;
      unclassified.tekken_special_count = 2;
      EXPECT_FALSE(DerivePublicationTokenFacts(
          file.get(), "mistral5", unclassified, &publication, &error));
      EXPECT_NE(error.find("requires a classified special EOS"),
                std::string::npos);
      EXPECT_FALSE(ReconstructTokenizer(file.get(), metadata, &json, &error));
      EXPECT_NE(error.find("compact Tekken GGUF has no BPE merge table"),
                std::string::npos)
          << error;
      EXPECT_NE(error.find("--tokenizer"), std::string::npos) << error;
      EXPECT_FALSE(SelectChatTemplateSource(metadata, {}, &selected, &error));
      EXPECT_NE(error.find("--chat-template-file"), std::string::npos) << error;
      file = Open((sample.directory() / "tokenizer-donor.gguf").string());
      ASSERT_TRUE(file);
      ASSERT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error))
          << error;
      ASSERT_TRUE(
          model::ReadTextMetadata(file.get(), catalog, &metadata, &error))
          << error;
    } else {
      ASSERT_TRUE(SelectChatTemplateSource(metadata, {}, &selected, &error))
          << error;
      EXPECT_EQ(selected.source_key, "tokenizer.chat_template");
    }

    ASSERT_TRUE(ReconstructTokenizer(file.get(), metadata, &json, &error))
        << error;
    TokenConventions conventions;
    ASSERT_TRUE(
        ResolveTokenConventions(file.get(), metadata, &conventions, &error))
        << error;
    std::string repaired;
    NativeTokenizer tokenizer;
    ASSERT_TRUE(
        MaterializeTokenizer(json, conventions, &repaired, &error, &tokenizer))
        << error;
    int32_t ids[16];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        tokenizer.get(), iree_make_cstring_view("1234"),
        IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 16),
        iree_allocator_system(), &count)));
    const int32_t base = sample.expanded() ? 1000 : 17;
    EXPECT_EQ((std::vector<int32_t>(ids, ids + count)),
              (std::vector<int32_t>{1, base + '1', base + 256 + 3}));
    std::ofstream output(sample.directory() / "tokenizer.json",
                         std::ios::binary);
    output << (repaired.empty() ? json : repaired);
    EXPECT_TRUE(output.good());
  }
}

} // namespace
} // namespace hrx::loom_port
