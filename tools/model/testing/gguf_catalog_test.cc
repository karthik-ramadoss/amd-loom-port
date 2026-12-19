// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "tools/model/gguf_catalog.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

namespace hrx::model {
namespace {
void Number(std::string &bytes, uint64_t value, unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    bytes.push_back(static_cast<char>(value >> (8 * i)));
}
void String(std::string &bytes, const std::string &value) {
  Number(bytes, value.size(), 8);
  bytes += value;
}
std::string Metadata(bool architecture = true, bool bad_alignment = false,
                     const std::string &architecture_name = "llama") {
  std::string bytes;
  String(bytes, architecture ? "general.architecture" : "wrong.architecture");
  Number(bytes, 8, 4);
  String(bytes, architecture_name);
  String(bytes, "general.name");
  Number(bytes, 8, 4);
  String(bytes, "small test");
  String(bytes, "general.alignment");
  Number(bytes, bad_alignment ? 8 : 4, 4);
  if (bad_alignment)
    String(bytes, "wrong");
  else
    Number(bytes, 32, 4);
  String(bytes, "tokenizer.ggml.tokens");
  Number(bytes, 9, 4); // array
  Number(bytes, 8, 4); // strings
  Number(bytes, 200, 8);
  for (int i = 0; i < 200; ++i)
    String(bytes, "private-token-content");
  return bytes;
}
std::string Fixture(unsigned tensors = 1, uint64_t dimension = 4,
                    unsigned rank = 2, bool architecture = true,
                    bool bad_alignment = false, uint64_t offset = 0,
                    const std::string &extra_metadata = "",
                    unsigned extra_fields = 0,
                    const std::string &prefix = "test.weight.",
                    const std::string &architecture_name = "llama",
                    uint32_t storage_type = 0) {
  std::string bytes = "GGUF";
  Number(bytes, 3, 4);
  Number(bytes, tensors, 8);
  Number(bytes, 4 + extra_fields, 8);
  bytes += Metadata(architecture, bad_alignment, architecture_name);
  bytes += extra_metadata;
  for (unsigned i = 0; i < tensors; ++i) {
    String(bytes, prefix + std::to_string(i));
    Number(bytes, rank, 4);
    for (unsigned d = 0; d < rank; ++d)
      Number(bytes, d == 0 ? dimension : 2, 8);
    Number(bytes, storage_type, 4);
    Number(bytes, offset + i * 32, 8);
  }
  while (bytes.size() % 32)
    bytes.push_back(0);
  bytes.append(tensors * 32, '\0');
  return bytes;
}
bool Inspect(const std::string &bytes, GgufCatalog *catalog, std::string *error,
             const GgufCatalog *primary_context = nullptr) {
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(),
                                                     std::fclose);
  if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0) != 0 ||
      std::fwrite(bytes.data(), 1, bytes.size(), file.get()) != bytes.size()) {
    *error = "unable to prepare temporary fixture";
    return false;
  }
  return ReadGgufCatalog(file.get(), catalog, error, primary_context);
}

TEST(GgufCatalog, UnknownEncodingReportsTensorNameAndType) {
  const auto bytes =
      Fixture(1, 4, 2, true, false, 0, "", 0, "test.weight.", "llama", 9876);
  GgufCatalog catalog;
  std::string error;
  EXPECT_FALSE(Inspect(bytes, &catalog, &error));
  EXPECT_NE(error.find("unsupported GGUF tensor encoding: test.weight.0 "
                       "(GGML type 9876)"),
            std::string::npos);
}

TEST(GgufCatalog, CatalogsI64TensorWithExactByteExtent) {
  auto bytes = Fixture(1, 4, 1, true, false, 0, "", 0, "ids.", "llama", 27);
  GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(Inspect(bytes, &catalog, &error)) << error;
  ASSERT_EQ(catalog.tensors.size(), 1u);
  EXPECT_EQ(catalog.tensors.front().storage_name, "i64");
  EXPECT_EQ(catalog.tensors.front().byte_size, 32u);
  bytes.pop_back();
  EXPECT_FALSE(Inspect(bytes, &catalog, &error));
}

TEST(GgufCatalog, InvalidRankReportsTensorNameAndRank) {
  GgufCatalog catalog;
  std::string error;
  EXPECT_FALSE(Inspect(Fixture(1, 4, 5), &catalog, &error));
  EXPECT_NE(error.find("invalid GGUF tensor rank 5: test.weight.0"),
            std::string::npos);
}

// Context fixtures share the ordinary wire writer and all payload checks.
std::string SplitFixture(uint64_t part = 1, uint64_t parts = 2,
                         uint64_t total = 2, bool architecture = false,
                         const std::string &arch = "llama",
                         bool duplicate_name = false, bool array_index = false,
                         uint32_t file_type = 0) {
  std::string extra;
  for (const auto &entry : std::vector<std::pair<std::string, uint64_t>>{
           {"split.no", part},
           {"split.count", parts},
           {"split.tensors.count", total}}) {
    String(extra, entry.first);
    const bool array = array_index && entry.first == "split.no";
    Number(extra, array ? 9 : 10, 4);
    if (array) {
      Number(extra, 10, 4); // valid uint64 array, not an integer scalar
      Number(extra, 1, 8);
    }
    Number(extra, entry.second, 8);
  }
  if (file_type) {
    String(extra, "general.file_type");
    Number(extra, 4, 4);
    Number(extra, file_type, 4);
  }
  return Fixture(
      1, 4, 2, architecture, false, 0, extra, file_type ? 4 : 3,
      "part" + std::to_string(duplicate_name ? 0 : part) + ".weight.", arch);
}
bool InspectSet(const std::vector<std::string> &bytes, GgufCatalogSet *out,
                std::string *error) {
  std::vector<std::unique_ptr<FILE, decltype(&std::fclose)>> owned;
  std::vector<FILE *> files;
  for (const auto &member : bytes) {
    owned.emplace_back(std::tmpfile(), &std::fclose);
    if (!owned.back() || std::setvbuf(owned.back().get(), nullptr, _IONBF, 0) ||
        std::fwrite(member.data(), 1, member.size(), owned.back().get()) !=
            member.size())
      return false;
    files.push_back(owned.back().get());
  }
  return ReadGgufCatalogSet(files, out, error);
}
TEST(GgufCatalog, MixedShardFileTypesKeepPrimaryAndPerMemberFacts) {
  GgufCatalogSet out;
  std::string error;
  ASSERT_TRUE(
      InspectSet({SplitFixture(0, 2, 2, true, "llama", false, false, 7),
                  SplitFixture(1, 2, 2, true, "llama", false, false, 25)},
                 &out, &error))
      << error;
  const auto *primary = FindMetadata(out.merged, "general.file_type");
  const auto *secondary = FindMetadata(out.members[1], "general.file_type");
  ASSERT_TRUE(primary && secondary);
  EXPECT_EQ(primary->scalar, MetadataScalar(uint64_t{7}));
  EXPECT_EQ(secondary->scalar, MetadataScalar(uint64_t{25}));
  ASSERT_EQ(out.merged.tensors.size(), 2u);
  EXPECT_EQ(out.merged.tensors[1].source_member, 1u);
}

TEST(GgufCatalog, CompleteTwoAndThreeMemberSetsKeepLocalRangesAndPrimaryText) {
  for (unsigned count : {2u, 3u}) {
    std::vector<std::string> bytes;
    for (unsigned i = 0; i < count; ++i)
      bytes.push_back(SplitFixture(i, count, count, i == 0));
    GgufCatalogSet set;
    std::string error;
    ASSERT_TRUE(InspectSet(bytes, &set, &error)) << error;
    ASSERT_EQ(set.merged.tensors.size(), count);
    EXPECT_EQ(set.merged.architecture, "llama");
    EXPECT_EQ(set.merged.header_end, set.members[0].header_end);
    EXPECT_EQ(FindMetadata(set.merged, "tokenizer.ggml.tokens")
                  ->string_array->begin(),
              FindMetadata(set.members[0], "tokenizer.ggml.tokens")
                  ->string_array->begin());
    for (unsigned i = 0; i < count; ++i) {
      EXPECT_EQ(set.merged.tensors[i].source_member, i);
      EXPECT_EQ(set.merged.tensors[i].absolute_offset,
                set.members[i].data_offset);
      EXPECT_EQ(set.merged.tensors[i].byte_size, 32u);
    }
  }
}
TEST(GgufCatalog,
     IncompleteRepeatedSwappedConflictingAndInvalidSetsAreTransactional) {
  const auto p = SplitFixture(0, 3, 3, true), a = SplitFixture(1, 3, 3),
             b = SplitFixture(2, 3, 3);
  auto duplicate_secondary = b;
  const auto at = duplicate_secondary.find("part2.weight.");
  ASSERT_NE(at, std::string::npos);
  duplicate_secondary[at + 4] = '1';
  auto changed_tokens = b;
  const auto token_at = changed_tokens.find("private-token-content");
  ASSERT_NE(token_at, std::string::npos);
  changed_tokens[token_at] = 'P';
  auto changed_name = b;
  changed_name[changed_name.find("small test")] = 'S';
  auto truncated = b.substr(0, b.size() - 1);
  for (const auto &members : std::vector<std::vector<std::string>>{
           {},
           {p},
           {p, a},
           {a, p, b},
           {p, b, a},
           {p, a, a},
           {p, a, duplicate_secondary},
           {p, a, SplitFixture(2, 4, 3)},
           {p, a, SplitFixture(2, 3, 4)},
           {p, a, SplitFixture(2, 3, 3, true, "qwen3")},
           {p, a, SplitFixture(2, 3, 3, false, "qwen3")},
           {p, a, changed_name},
           {p, a, changed_tokens},
           {p, a, truncated}}) {
    GgufCatalogSet out;
    out.merged.name = "sentinel";
    std::string error;
    EXPECT_FALSE(InspectSet(members, &out, &error));
    EXPECT_EQ(out.merged.name, "sentinel");
    EXPECT_FALSE(error.empty());
  }
}
TEST(GgufCatalog, SecondaryCatalogRequiresExplicitMatchingPrimary) {
  GgufCatalog primary, secondary;
  std::string error;
  ASSERT_TRUE(Inspect(SplitFixture(0, 2, 2, true), &primary, &error)) << error;
  const auto bytes = SplitFixture();
  secondary.architecture = "unchanged";
  EXPECT_FALSE(Inspect(bytes, &secondary, &error));
  EXPECT_EQ(secondary.architecture, "unchanged");
  ASSERT_TRUE(Inspect(bytes, &secondary, &error, &primary)) << error;
  EXPECT_TRUE(secondary.architecture.empty());
  EXPECT_EQ(FindMetadata(secondary, "general.architecture"), nullptr);
  ASSERT_EQ(secondary.tensors.size(), 1);
  EXPECT_EQ(secondary.tensors[0].name, "part1.weight.0");
  EXPECT_EQ(secondary.tensors[0].absolute_offset, secondary.data_offset);
  EXPECT_EQ(secondary.file_size, bytes.size());
  EXPECT_EQ(primary.architecture, "llama");
  EXPECT_EQ(primary.tensors[0].name, "part0.weight.0");
  const auto *tokens = FindMetadata(secondary, "tokenizer.ggml.tokens");
  ASSERT_TRUE(tokens && tokens->string_array);
  EXPECT_EQ(tokens->string_array->header_end(), secondary.header_end);
  EXPECT_NE(
      tokens->string_array->begin(),
      FindMetadata(primary, "tokenizer.ggml.tokens")->string_array->begin());
  // Supplied matching architecture is accepted, but not manufactured if absent.
  EXPECT_TRUE(
      Inspect(SplitFixture(1, 2, 2, true), &secondary, &error, &primary))
      << error;
}
TEST(GgufCatalog, SecondaryCatalogRejectsInvalidContextWithoutMutatingOutput) {
  for (int change = 0; change < 13; ++change) {
    SCOPED_TRACE(change);
    GgufCatalog primary, output;
    std::string error;
    ASSERT_TRUE(Inspect(SplitFixture(0, 2, 2, true), &primary, &error))
        << error;
    auto bytes = SplitFixture();
    auto set = [&](const char *key, uint64_t value) {
      for (auto &field : primary.metadata)
        if (field.key == key)
          field.scalar = value;
    };
    if (change == 0)
      primary.architecture.clear();
    if (change == 1)
      set("split.no", 1);
    if (change == 2)
      set("split.count", 1);
    if (change == 3)
      set("split.tensors.count", 1);
    if (change == 4)
      bytes = SplitFixture(0);
    if (change == 5)
      bytes = SplitFixture(2);
    if (change == 6)
      bytes = SplitFixture(1, 3);
    if (change == 7)
      bytes = SplitFixture(1, 2, 3);
    if (change == 8)
      bytes = SplitFixture(1, 2, 2, true, "different");
    if (change == 9)
      bytes = SplitFixture(1, 2, 2, false, "llama", true);
    if (change == 10) {
      ASSERT_TRUE(Inspect(SplitFixture(0, 2, 2, true, "llama", false, true),
                          &primary, &error));
    }
    if (change == 11 || change == 12) {
      for (auto &field : primary.metadata)
        if (field.key == "split.no") {
          field.source_type = change == 11 ? 6 : 5;
          field.scalar =
              change == 11 ? MetadataScalar{0.0} : MetadataScalar{int64_t{-1}};
        }
    }
    output.architecture = "untouched";
    output.tensors.push_back(TensorRecord{});
    output.tensors[0].name = "sentinel";
    EXPECT_FALSE(Inspect(bytes, &output, &error, &primary));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(output.architecture, "untouched");
    ASSERT_EQ(output.tensors.size(), 1);
    EXPECT_EQ(output.tensors[0].name, "sentinel");
  }
}
TEST(GgufCatalog, PartialSplitCountsAndBorrowedPrimaryStayBounded) {
  GgufCatalog primary, secondary;
  std::string error;
  ASSERT_TRUE(Inspect(SplitFixture(0, 3, 3, true), &primary, &error));
  EXPECT_TRUE(Inspect(SplitFixture(1, 3, 3), &secondary, &error, &primary))
      << error;
  // Each part individually fits1, but their combined count2 does not.
  ASSERT_TRUE(Inspect(SplitFixture(0, 3, 1, true), &primary, &error));
  EXPECT_FALSE(Inspect(SplitFixture(1, 3, 1), &secondary, &error, &primary));
  ASSERT_TRUE(Inspect(SplitFixture(0, 2, 3, true), &primary, &error));
  EXPECT_FALSE(Inspect(SplitFixture(1, 2, 3), &secondary, &error, &primary));
  ASSERT_TRUE(Inspect(SplitFixture(0, 2, 2, true), &primary, &error));
  EXPECT_FALSE(Inspect(SplitFixture(), &primary, &error, &primary));
  EXPECT_EQ(primary.architecture, "llama");
  EXPECT_EQ(primary.tensors[0].name, "part0.weight.0");
}

// Header-only fixture with caller-selected wire fields. Payload is sparse so
// range validation can cover large offsets without allocating model bytes.
std::string TensorHeader(uint32_t type, const std::vector<uint64_t> &shape,
                         uint64_t relative = 0, uint32_t alignment = 32) {
  std::string s = "GGUF";
  Number(s, 3, 4);
  Number(s, 1, 8);
  Number(s, 2, 8);
  String(s, "general.architecture");
  Number(s, 8, 4);
  String(s, "llama");
  String(s, "general.alignment");
  Number(s, 4, 4);
  Number(s, alignment, 4);
  String(s, "blk.0.ffn_down.weight");
  Number(s, shape.size(), 4);
  for (auto d : shape)
    Number(s, d, 8);
  Number(s, type, 4);
  Number(s, relative, 8);
  return s;
}
bool InspectSparse(const std::string &header, uint64_t size,
                   GgufCatalog *catalog, std::string *error) {
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(),
                                                     std::fclose);
  if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0) != 0 ||
      std::fwrite(header.data(), 1, header.size(), file.get()) !=
          header.size() ||
      fseeko(file.get(), static_cast<int64_t>(size - 1), SEEK_SET) != 0 ||
      fputc(0, file.get()) == EOF) {
    *error = "unable to prepare sparse fixture";
    return false;
  }
  return ReadGgufCatalog(file.get(), catalog, error);
}

TEST(GgufCatalog, FirstModelEncodingsRetainRankIdentityAndSparseStorageSpans) {
  struct Case {
    uint32_t type;
    const char *name;
    uint64_t bytes;
  };
  const Case cases[] = {
      {0, "f32", 2048},     {1, "f16", 1024},    {2, "q4_0", 288},
      {3, "q4_1", 320},     {6, "q5_0", 352},    {8, "q8_0", 544},
      {12, "q4_K", 288},    {13, "q5_K", 352},   {14, "q6_K", 420},
      {23, "iq4_XS", 272},  {11, "q3_K", 220},   {20, "iq4_NL", 288},
      {16, "iq2_XXS", 132}, {17, "iq2_XS", 148}, {21, "iq3_S", 220},
      {30, "bf16", 1024},   {41, "q1_0", 72},    {39, "mxfp4", 272},
      {40, "nvfp4", 288},   {10, "q2_K", 168},   {18, "iq3_xxs", 196},
      {19, "iq1_S", 100},   {29, "iq1_M", 112},  {42, "q2_0", 144}};
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    const uint64_t relative = uint64_t{1} << 32;
    const auto header = TensorHeader(test.type, {256, 2, 1}, relative);
    const auto data = (header.size() + 31) / 32 * 32;
    GgufCatalog catalog;
    std::string error;
    ASSERT_TRUE(
        InspectSparse(header, data + relative + test.bytes, &catalog, &error))
        << error;
    ASSERT_EQ(catalog.tensors.size(), 1);
    const auto &tensor = catalog.tensors[0];
    EXPECT_EQ(tensor.name, "blk.0.ffn_down.weight");
    EXPECT_EQ(tensor.rank, 3);
    EXPECT_EQ(tensor.normalized_extents,
              (std::array<int64_t, 4>{256, 2, 1, 1}));
    EXPECT_EQ(tensor.storage_type, test.type);
    EXPECT_EQ(tensor.storage_name, test.name);
    EXPECT_EQ(tensor.absolute_offset, data + relative);
    EXPECT_EQ(tensor.byte_size, test.bytes);
    EXPECT_EQ(catalog.bytes_read, header.size());
  }
}

TEST(GgufCatalog, Mxfp4ExpertStorageRetainsRankAndExactSpans) {
  uint64_t bytes = 0;
  ASSERT_TRUE(EncodedTensorByteSize(39, 2880, 2880 * 32, &bytes));
  EXPECT_EQ(bytes, uint64_t{141004800});
  EXPECT_FALSE(EncodedTensorByteSize(39, 33, 1, &bytes));
  EXPECT_FALSE(EncodedTensorByteSize(39, 32, UINT64_MAX, &bytes));
  const auto header = TensorHeader(39, {2880, 2880, 32});
  const auto data = (header.size() + 31) / 32 * 32;
  GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(InspectSparse(header, data + 141004800, &catalog, &error))
      << error;
  ASSERT_EQ(catalog.tensors.size(), 1u);
  const auto &tensor = catalog.tensors.front();
  EXPECT_EQ(tensor.rank, 3u);
  EXPECT_EQ(tensor.normalized_extents,
            (std::array<int64_t, 4>{2880, 2880, 32, 1}));
  EXPECT_EQ(tensor.storage_name, "mxfp4");
  EXPECT_EQ(tensor.byte_size, uint64_t{141004800});
  catalog.name = "unchanged";
  EXPECT_FALSE(InspectSparse(header, data + 141004799, &catalog, &error));
  EXPECT_EQ(catalog.name, "unchanged");
  EXPECT_FALSE(InspectSparse(TensorHeader(39, {2879, 2880, 32}),
                             data + 141004800, &catalog, &error));
}

TEST(GgufCatalog, Nvfp4ExpertStorageRequiresComplete64ValueBlocks) {
  uint64_t bytes = 99;
  ASSERT_TRUE(EncodedTensorByteSize(40, 64, 1, &bytes));
  EXPECT_EQ(bytes, 36u);
  ASSERT_TRUE(EncodedTensorByteSize(40, 128, 1, &bytes));
  EXPECT_EQ(bytes, 72u);
  for (uint64_t width : {0u, 63u, 65u}) {
    EXPECT_FALSE(EncodedTensorByteSize(40, width, 1, &bytes));
    EXPECT_EQ(bytes, 72u);
  }
  EXPECT_FALSE(EncodedTensorByteSize(40, 64, UINT64_MAX, &bytes));
  EXPECT_EQ(bytes, 72u);
  ASSERT_TRUE(EncodedTensorByteSize(40, 2304, 2304 * 128, &bytes));
  EXPECT_EQ(bytes, 382205952u);
  const auto header = TensorHeader(40, {2304, 2304, 128});
  const auto data = (header.size() + 31) / 32 * 32;
  GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(InspectSparse(header, data + bytes, &catalog, &error)) << error;
  ASSERT_EQ(catalog.tensors.size(), 1u);
  EXPECT_EQ(catalog.tensors[0].storage_name, "nvfp4");
  EXPECT_EQ(catalog.tensors[0].rank, 3u);
  EXPECT_EQ(catalog.tensors[0].byte_size, bytes);
  catalog.name = "preserved";
  EXPECT_FALSE(InspectSparse(header, data + bytes - 1, &catalog, &error));
  EXPECT_EQ(catalog.name, "preserved");
  EXPECT_FALSE(InspectSparse(TensorHeader(40, {2303, 2304, 128}), data + bytes,
                             &catalog, &error));
}

TEST(GgufCatalog, AgentionTrellisGeometryRequiresVendorMetadata) {
  std::string metadata;
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, const char *>>{
           {"general.quantized_by", "Agention"},
           {"prism.hadamard.transform", "normalized-sylvester-walsh-hadamard"},
           {"prism.hadamard.axis", "input-last-dimension"}}) {
    String(metadata, key);
    Number(metadata, 8, 4);
    String(metadata, value);
  }
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, uint32_t>>{
           {"prism.hadamard.version", 1}, {"prism.hadamard.block_size", 128}}) {
    String(metadata, key);
    Number(metadata, 4, 4);
    Number(metadata, value, 4);
  }
  constexpr uint64_t offset = uint64_t{1} << 32;
  constexpr uint64_t bytes = 2 * 2 * 2 * 50;
  auto header = Fixture(1, 256, 3, true, false, offset, metadata, 5, "expert.",
                        "qwen4exp", 148);
  // Fixture appends 32 payload bytes after its aligned header.
  const uint64_t data = header.size() - 32;
  header.resize(data);
  GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(InspectSparse(header, data + offset + bytes, &catalog, &error))
      << error;
  ASSERT_EQ(catalog.tensors.size(), 1u);
  EXPECT_EQ(catalog.tensors[0].storage_type, 148u);
  EXPECT_EQ(catalog.tensors[0].storage_name, "tqp6");
  EXPECT_EQ(catalog.tensors[0].byte_size, bytes);
  EXPECT_EQ(catalog.tensors[0].absolute_offset, data + offset);
  EXPECT_FALSE(
      InspectSparse(header, data + offset + bytes - 1, &catalog, &error));
  EXPECT_NE(error.find("tensor range exceeds file size"), std::string::npos);
  const auto misaligned = Fixture(1, 192, 3, true, false, offset, metadata, 5,
                                  "expert.", "qwen4exp", 148);
  EXPECT_FALSE(
      InspectSparse(misaligned, data + offset + bytes, &catalog, &error));
  EXPECT_NE(error.find("not divisible by encoding block"), std::string::npos);
  const auto unknown = TensorHeader(148, {256, 2, 2}, offset);
  EXPECT_FALSE(InspectSparse(unknown, data + offset + bytes, &catalog, &error));
  EXPECT_NE(error.find("GGML type 148"), std::string::npos);
  EXPECT_EQ(catalog.tensors[0].byte_size, bytes);
  for (const auto &[tag, block_bytes] :
       std::vector<std::pair<uint32_t, uint64_t>>{{147, 42}, {149, 58}}) {
    const auto pair = Fixture(1, 256, 3, true, false, offset, metadata, 5,
                              "expert.", "qwen4exp", tag);
    ASSERT_TRUE(
        InspectSparse(pair, data + offset + 8 * block_bytes, &catalog, &error))
        << error;
    EXPECT_EQ(catalog.tensors[0].storage_type, tag);
    EXPECT_EQ(catalog.tensors[0].byte_size, 8 * block_bytes);
  }
  uint64_t unsupported_size = 0;
  EXPECT_FALSE(EncodedTensorByteSize(148, 256, 4, &unsupported_size));
}

TEST(GgufCatalog, RawBFloatStorageChecksExtentsWithoutHalfReinterpretation) {
  uint64_t bytes = 0;
  ASSERT_TRUE(EncodedTensorByteSize(30, 3840, 262208, &bytes));
  EXPECT_EQ(bytes, uint64_t{2013757440});
  EXPECT_FALSE(EncodedTensorByteSize(30, UINT64_MAX, 2, &bytes));
  auto header = TensorHeader(30, {33, 3});
  const auto data = (header.size() + 31) / 32 * 32;
  GgufCatalog catalog;
  std::string error;
  EXPECT_FALSE(InspectSparse(header, data + 197, &catalog, &error));
  ASSERT_TRUE(InspectSparse(header, data + 198, &catalog, &error)) << error;
  EXPECT_EQ(catalog.tensors.front().storage_name, "bf16");
  EXPECT_EQ(catalog.tensors.front().byte_size, 198u);
}

TEST(GgufCatalog, IQStorageCoversAuxiliaryRowsAndRejectsTruncatedPayloads) {
  for (const auto tag : {11u, 20u, 21u}) {
    SCOPED_TRACE(tag);
    const uint64_t width = tag == 20 ? 32 : 256;
    const uint64_t row_bytes = tag == 20 ? 18 : 110;
    // The catalog validates every tensor, including next-token auxiliary rows
    // that an ordinary model-prefix builder will never execute.
    auto header = TensorHeader(tag, {width, 3});
    const auto name = header.find("blk.0.ffn_down.weight");
    ASSERT_NE(name, std::string::npos);
    header.replace(name, std::string("blk.0.ffn_down.weight").size(),
                   "blk.9.ffn_down.weight");
    const auto data = (header.size() + 31) / 32 * 32;
    GgufCatalog catalog;
    std::string error;
    ASSERT_TRUE(InspectSparse(header, data + 3 * row_bytes, &catalog, &error))
        << error;
    EXPECT_EQ(catalog.tensors[0].byte_size, 3 * row_bytes);
    catalog.name = "unchanged";
    EXPECT_FALSE(
        InspectSparse(header, data + 3 * row_bytes - 1, &catalog, &error));
    EXPECT_EQ(catalog.name, "unchanged");
  }
}

TEST(GgufCatalog, RejectsBadStorageGeometryAndTruncationTransactionally) {
  std::vector<std::string> cases = {
      TensorHeader(99, {256, 2}),
      TensorHeader(11, {128, 2}),
      TensorHeader(20, {31, 2}),
      TensorHeader(21, {255, 2}),
      TensorHeader(11, {256, UINT64_MAX}),
      TensorHeader(20, {32, UINT64_MAX}),
      TensorHeader(21, {256, UINT64_MAX}),
      TensorHeader(2, {31, 2}),
      TensorHeader(3, {33, 2}),
      TensorHeader(23, {255, 2}),
      TensorHeader(23, {256, UINT64_MAX}),
      TensorHeader(12, {255, 2}),
      TensorHeader(14, {128, 2}),
      TensorHeader(13, {255, 2}),
      TensorHeader(13, {257, 2}),
      TensorHeader(13, {256, UINT64_MAX}),
      TensorHeader(0, {INT64_MAX, 4}),
      TensorHeader(0, {INT64_MAX}), // encoded byte multiplication overflow
      TensorHeader(0, {256, 2}, 1),
      TensorHeader(0, {256}, 0, 0),
      TensorHeader(0, {256}, 0, 3),
      TensorHeader(0, {256, 0}),
      TensorHeader(0, {256, UINT64_MAX})};
  const auto good = TensorHeader(12, {256, 2});
  // Every prefix includes truncated strings, dimensions, type and offset.
  for (size_t i = 0; i < good.size(); ++i)
    cases.push_back(good.substr(0, i));
  for (const auto &bytes : cases) {
    GgufCatalog catalog;
    catalog.name = "unchanged";
    TensorRecord sentinel;
    sentinel.name = "existing";
    catalog.tensors.push_back(sentinel);
    std::string error;
    EXPECT_FALSE(Inspect(bytes, &catalog, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(catalog.name, "unchanged");
    ASSERT_EQ(catalog.tensors.size(), 1);
    EXPECT_EQ(catalog.tensors[0].name, "existing");
  }
}

TEST(GgufCatalog, RejectsOverlappingInBoundsSpansWithoutPublishing) {
  // Each F32 [8,2] tensor occupies 64 bytes but starts only 32 bytes apart.
  const auto bytes = Fixture(2, 8);
  GgufCatalog catalog;
  catalog.name = "unchanged";
  std::string error;
  ASSERT_FALSE(InspectSparse(bytes, bytes.size() + 64, &catalog, &error));
  EXPECT_NE(error.find("overlapping"), std::string::npos) << error;
  EXPECT_EQ(catalog.name, "unchanged");
  EXPECT_TRUE(catalog.tensors.empty());
}

TEST(GgufCatalog, ReportsArithmeticOverflowBeforeFileRangeFailure) {
  for (const auto &shape :
       std::vector<std::vector<uint64_t>>{{INT64_MAX, 4}, {INT64_MAX}}) {
    GgufCatalog catalog;
    std::string error;
    EXPECT_FALSE(Inspect(TensorHeader(0, shape), &catalog, &error));
    EXPECT_NE(error.find("tensor size overflow"), std::string::npos) << error;
  }
}

TEST(GgufCatalog, Q5BlockRowsAndExactEncodedRange) {
  for (uint64_t width : {256, 512}) {
    const auto header = TensorHeader(13, {width, 3});
    const auto data = (header.size() + 31) / 32 * 32;
    const auto bytes = width / 256 * 3 * 176;
    GgufCatalog catalog;
    std::string error;
    ASSERT_TRUE(InspectSparse(header, data + bytes, &catalog, &error)) << error;
    EXPECT_EQ(catalog.tensors[0].byte_size, bytes);
    EXPECT_FALSE(InspectSparse(header, data + bytes - 1, &catalog, &error));
    EXPECT_EQ(catalog.tensors[0].byte_size, bytes);
  }
}

TEST(GgufCatalog, EnforcesHeaderLimitBeforeAllocatingOversizedStrings) {
  std::string bytes = "GGUF";
  Number(bytes, 3, 4);
  Number(bytes, 0, 8);
  Number(bytes, 1, 8);
  Number(bytes, 64 * 1024 * 1024, 8);
  GgufCatalog catalog;
  catalog.name = "unchanged";
  std::string error;
  EXPECT_FALSE(InspectSparse(bytes, 128 * 1024 * 1024, &catalog, &error));
  EXPECT_NE(error.find("64 MiB"), std::string::npos);
  EXPECT_EQ(catalog.name, "unchanged");
}

TEST(GgufCatalog, RejectsInvalidMetadataLengthsCountsAndTypes) {
  std::string base = "GGUF";
  Number(base, 3, 4);
  Number(base, 0, 8);
  Number(base, 1, 8);
  std::vector<std::string> cases;
  auto s = base;
  Number(s, UINT64_MAX, 8); // key length
  cases.push_back(s);
  for (auto type : {9u, 99u}) {
    s = base;
    String(s, "array");
    Number(s, 9, 4);
    Number(s, type, 4); // nested array or unknown scalar
    Number(s, 1, 8);
    cases.push_back(s);
  }
  s = base;
  String(s, "array");
  Number(s, 9, 4);
  Number(s, 4, 4);
  Number(s, UINT64_MAX, 8);
  cases.push_back(s);
  s = base;
  s[16] = 1;
  s[17] = 16; // 4097 metadata entries
  cases.push_back(s);
  for (const auto &bytes : cases) {
    GgufCatalog catalog;
    catalog.architecture = "unchanged";
    std::string error;
    EXPECT_FALSE(Inspect(bytes, &catalog, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(catalog.architecture, "unchanged");
  }
}

TEST(GgufCatalog, RetainsCompleteCatalogAfterFileCloses) {
  GgufCatalog catalog;
  std::string error;
  ASSERT_TRUE(Inspect(Fixture(40), &catalog, &error)) << error;
  EXPECT_EQ(catalog.version, 3);
  EXPECT_EQ(catalog.architecture, "llama");
  ASSERT_EQ(catalog.tensors.size(), 40);
  EXPECT_EQ(catalog.tensors[39].name, "test.weight.39");
  EXPECT_EQ(catalog.tensors[0].rank, 2);
  EXPECT_EQ(catalog.tensors[0].normalized_extents,
            (std::array<int64_t, 4>{4, 2, 1, 1}));
  EXPECT_EQ(catalog.tensors[0].absolute_offset, catalog.data_offset);
  EXPECT_EQ(catalog.tensors[0].byte_size, 32);
  EXPECT_LE(catalog.bytes_read, catalog.data_offset + 24);
  const auto *tokens = FindMetadata(catalog, "tokenizer.ggml.tokens");
  ASSERT_NE(tokens, nullptr);
  EXPECT_EQ(tokens->element_count, 200);
  EXPECT_TRUE(tokens->elements_omitted);
  EXPECT_TRUE(tokens->elements.empty());
}

TEST(GgufCatalog, RejectsMalformedInputsWithoutPublishingPartialData) {
  const auto valid = Fixture(40);
  auto bad_magic = valid;
  bad_magic[0] = 'X';
  auto bad_version = valid;
  bad_version[4] = 99;
  auto bad_counts = valid;
  for (unsigned i = 8; i < 16; ++i)
    bad_counts[i] = char(255);
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"bad magic", bad_magic},
      {"bad version", bad_version},
      {"truncated header", valid.substr(0, 12)},
      {"truncated metadata", valid.substr(0, 100)},
      {"truncated tensor span", valid.substr(0, valid.size() - 1)},
      {"required architecture", Fixture(1, 4, 2, false)},
      {"mistyped alignment", Fixture(1, 4, 2, true, true)},
      {"zero dimension", Fixture(1, 0)},
      {"negative dimension", Fixture(1, UINT64_MAX)},
      {"zero rank", Fixture(1, 4, 0)},
      {"oversized rank", Fixture(1, 4, 5)},
      {"overflow range", Fixture(1, 4, 2, true, false, UINT64_MAX)},
      {"bounded tensor count", bad_counts},
  };
  for (const auto &[label, bytes] : cases) {
    SCOPED_TRACE(label);
    GgufCatalog catalog;
    catalog.name = "unchanged";
    std::string error;
    EXPECT_FALSE(Inspect(bytes, &catalog, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(catalog.name, "unchanged");
    EXPECT_TRUE(catalog.tensors.empty());
  }
}
TEST(GgufCatalog, Q5ZeroBlockExtentsAreDistinctFromQ5K) {
  uint64_t bytes = 99;
  EXPECT_TRUE(EncodedTensorByteSize(6, 1152, 1, &bytes));
  EXPECT_EQ(bytes, 792);
  EXPECT_TRUE(EncodedTensorByteSize(6, 6912, 1, &bytes));
  EXPECT_EQ(bytes, 4752);
  bytes = 99;
  EXPECT_FALSE(EncodedTensorByteSize(6, 33, 1, &bytes));
  EXPECT_EQ(bytes, 99);
  EXPECT_FALSE(EncodedTensorByteSize(6, 32, UINT64_MAX, &bytes));
  EXPECT_EQ(bytes, 99);
}
TEST(GgufCatalog, Q2KAndIQ3XXSRequireCompleteBlocks) {
  for (const auto &[tag, stride] :
       std::array<std::pair<uint32_t, uint64_t>, 2>{{{10, 84}, {18, 98}}}) {
    uint64_t bytes = 99;
    ASSERT_TRUE(EncodedTensorByteSize(tag, 512, 7 * 64, &bytes));
    EXPECT_EQ(bytes, 2 * 7 * 64 * stride);
    bytes = 99;
    EXPECT_FALSE(EncodedTensorByteSize(tag, 255, 7, &bytes));
    EXPECT_FALSE(EncodedTensorByteSize(tag, 256, UINT64_MAX, &bytes));
    EXPECT_EQ(bytes, 99u);
  }
}
TEST(GgufCatalog, Q5AffineAndIQ2SmallStorageRetainExactBlockExtents) {
  uint64_t bytes = 99;
  ASSERT_TRUE(EncodedTensorByteSize(7, 640, 262144, &bytes));
  EXPECT_EQ(bytes, 125829120u);
  ASSERT_TRUE(EncodedTensorByteSize(22, 2048, 640, &bytes));
  EXPECT_EQ(bytes, 419840u);
  for (const auto tag : {7u, 22u}) {
    bytes = 99;
    EXPECT_FALSE(EncodedTensorByteSize(tag, 33, 1, &bytes));
    EXPECT_EQ(bytes, 99u);
    EXPECT_FALSE(EncodedTensorByteSize(tag, 32768, UINT64_MAX, &bytes));
    EXPECT_EQ(bytes, 99u);
  }
}

TEST(GgufCatalog, UltraLowBitStorageUsesWholeBlocks) {
  struct Case {
    uint32_t tag;
    uint64_t elements;
    uint64_t bytes;
  };
  for (const Case test : {Case{19, 256, 50}, {29, 256, 56}, {42, 64, 18}}) {
    uint64_t bytes = 0;
    ASSERT_TRUE(EncodedTensorByteSize(test.tag, test.elements * 3, 7, &bytes));
    EXPECT_EQ(bytes, test.bytes * 21);
    EXPECT_FALSE(EncodedTensorByteSize(test.tag, test.elements - 1, 7, &bytes));
    EXPECT_FALSE(EncodedTensorByteSize(test.tag, test.elements + 1, 7, &bytes));
    EXPECT_FALSE(
        EncodedTensorByteSize(test.tag, test.elements, UINT64_MAX, &bytes));
  }
}
} // namespace
} // namespace hrx::model

TEST(GgufCatalog, Q1ExactBlocksAndOverflow) {
  uint64_t bytes = 999;
  ASSERT_TRUE(hrx::model::EncodedTensorByteSize(41, 128, 1, &bytes));
  EXPECT_EQ(bytes, 18u);
  ASSERT_TRUE(hrx::model::EncodedTensorByteSize(41, 32768, 262144, &bytes));
  EXPECT_EQ(bytes, 1207959552u);
  EXPECT_FALSE(hrx::model::EncodedTensorByteSize(41, 127, 1, &bytes));
  EXPECT_FALSE(hrx::model::EncodedTensorByteSize(41, UINT64_MAX, 2, &bytes));
  EXPECT_FALSE(hrx::model::EncodedTensorByteSize(41, 128, UINT64_MAX, &bytes));
}
