// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/asset_bundle.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
#include "zdict.h"
#include "zstd.h"
#include "gtest/gtest.h"

namespace hrx::loom {
namespace {
namespace fs = std::filesystem;
using namespace asset_format;

fs::path BundlePath() {
  return fs::path(std::getenv("TEST_SRCDIR")) /
         "_main/lib/serving/export.assets";
}

TEST(AssetBundle, ReadsTextAndBytecodeByLogicalName) {
  std::string error, bytes;
  const auto bundle = AssetBundle::Open(BundlePath().string(), &error);
  ASSERT_TRUE(bundle) << error;
  Format format;
  ASSERT_TRUE(bundle->Read("lib/serving/weights.loom", &bytes, &format, &error))
      << error;
  EXPECT_EQ(format, Format::kText);
  EXPECT_NE(bytes.find("@prepare_weight"), bytes.npos);
  ASSERT_TRUE(bundle->Read("lib/serving/control_interface.loom", &bytes,
                           &format, &error))
      << error;
  EXPECT_EQ(format, Format::kBytecode);
  EXPECT_FALSE(bundle->Contains("missing.loom"));
  EXPECT_FALSE(bundle->Read("missing.loom", &bytes, &format, &error));
  EXPECT_NE(error.find("missing.loom"), error.npos);
}

TEST(AssetBundle, RejectsNonRegularInput) {
  std::string error;
  EXPECT_FALSE(AssetBundle::Open(std::getenv("TEST_TMPDIR"), &error));
  EXPECT_NE(error.find("expected a regular file"), error.npos);
}

void Record(std::string &index, std::string_view name, Format format,
            uint64_t offset, uint32_t packed_or_frame, uint32_t raw) {
  Append(index, name.size(), 2);
  Append(index, static_cast<uint8_t>(format), 1);
  Append(index, 0, 1);
  Append(index, offset, 8);
  Append(index, packed_or_frame, 4);
  Append(index, raw, 4);
  index += name;
}

std::string Header(std::string_view magic, std::string_view index,
                   uint32_t count, size_t auxiliary) {
  std::string header(magic);
  Append(header, count, 4);
  Append(header, index.size(), 4);
  Append(header, auxiliary, 4);
  return header + std::string(index);
}

std::string Frame(std::string_view bytes, std::string_view dictionary = {}) {
  std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> context(
      ZSTD_createCCtx(), ZSTD_freeCCtx);
  if (!context)
    return {};
  const auto flag =
      ZSTD_CCtx_setParameter(context.get(), ZSTD_c_checksumFlag, 1);
  const auto dict = ZSTD_CCtx_loadDictionary(context.get(), dictionary.data(),
                                             dictionary.size());
  if (ZSTD_isError(flag) || ZSTD_isError(dict))
    return {};
  std::string packed(ZSTD_compressBound(bytes.size()), '\0');
  const auto size = ZSTD_compress2(context.get(), packed.data(), packed.size(),
                                   bytes.data(), bytes.size());
  if (ZSTD_isError(size))
    return {};
  packed.resize(size);
  return packed;
}

class BundleFileTest : public ::testing::Test {
protected:
  fs::path path_ = fs::path(std::getenv("TEST_TMPDIR")) / "altered.assets";
  std::string error_;

  std::shared_ptr<const AssetBundle> Open(std::string_view content) {
    std::ofstream output(path_, std::ios::binary);
    output.write(content.data(), content.size());
    output.close();
    EXPECT_TRUE(output);
    return AssetBundle::Open(path_.string(), &error_);
  }
};

TEST_F(BundleFileTest, LegacyEntriesRetainBytesAndIsolateCorruptFrame) {
  constexpr std::string_view phrase = "loop.entry @program load store vector";
  std::string samples;
  std::vector<size_t> sizes;
  for (unsigned i = 0; i < 64; ++i) {
    auto sample = std::string(phrase) + std::to_string(i) + std::string(phrase);
    samples += sample;
    sizes.push_back(sample.size());
  }
  std::string dictionary(1024, '\0');
  const auto size =
      ZDICT_trainFromBuffer(dictionary.data(), dictionary.size(),
                            samples.data(), sizes.data(), sizes.size());
  ASSERT_FALSE(ZDICT_isError(size)) << ZDICT_getErrorName(size);
  dictionary.resize(size);
  auto first = Frame("first", dictionary), second = Frame("second", dictionary);
  ASSERT_FALSE(first.empty());
  ASSERT_FALSE(second.empty());
  std::string index;
  Record(index, "a.loom", Format::kText, 0, first.size(), 5);
  Record(index, "b.loombc", Format::kBytecode, first.size(), second.size(), 6);
  const auto prefix =
      Header(kLegacyMagic, index, 2, dictionary.size()) + dictionary;
  auto bundle = Open(prefix + first + second);
  ASSERT_TRUE(bundle) << error_;
  std::string bytes;
  Format format;
  ASSERT_TRUE(bundle->Read("a.loom", &bytes, &format, &error_)) << error_;
  EXPECT_EQ(bytes, "first");
  EXPECT_EQ(format, Format::kText);

  first.back() ^= 1;
  bundle = Open(prefix + first + second);
  ASSERT_TRUE(bundle) << error_;
  ASSERT_TRUE(bundle->Read("b.loombc", &bytes, &format, &error_)) << error_;
  EXPECT_EQ(bytes, "second");
  EXPECT_FALSE(bundle->Read("a.loom", &bytes, &format, &error_));
  EXPECT_EQ(bytes, "second");
  EXPECT_EQ(format, Format::kBytecode);
  EXPECT_NE(error_.find("a.loom"), error_.npos);
}

TEST_F(BundleFileTest, SharesFrameSlicesAndIsolatesCorruptFrame) {
  auto first = Frame("firstsecond");
  auto second = Frame("third");
  ASSERT_FALSE(first.empty());
  ASSERT_FALSE(second.empty());
  std::string index, table;
  Record(index, "a.loom", Format::kText, 0, 0, 5);
  Record(index, "alias.loombc", Format::kBytecode, 5, 0, 6);
  Record(index, "b.loom", Format::kText, 5, 0, 6);
  Record(index, "c.loom", Format::kText, 0, 1, 5);
  Append(table, first.size(), 4);
  Append(table, 11, 4);
  Append(table, second.size(), 4);
  Append(table, 5, 4);
  const auto header = Header(kMagic, index, 4, 2) + table;
  auto bundle = Open(header + first + second);
  ASSERT_TRUE(bundle) << error_;
  std::string bytes;
  Format format;
  ASSERT_TRUE(bundle->Read("b.loom", &bytes, &format, &error_)) << error_;
  EXPECT_EQ(bytes, "second");
  EXPECT_EQ(format, Format::kText);
  ASSERT_TRUE(bundle->Read("alias.loombc", &bytes, &format, &error_)) << error_;
  EXPECT_EQ(bytes, "second");
  EXPECT_EQ(format, Format::kBytecode);
  ASSERT_TRUE(bundle->Read("a.loom", &bytes, &format, &error_)) << error_;
  EXPECT_EQ(bytes, "first");

  std::string legacy;
  std::string_view alias, original;
  ASSERT_TRUE(
      bundle->ReadView("alias.loombc", &legacy, &alias, &format, &error_));
  ASSERT_TRUE(bundle->ReadView("b.loom", &legacy, &original, &format, &error_));
  EXPECT_EQ(alias, "second");
  EXPECT_EQ(alias.data(), original.data());
  EXPECT_TRUE(legacy.empty());

  first.back() ^= 1;
  bundle = Open(header + first + second);
  ASSERT_TRUE(bundle) << error_;
  for (const char *name : {"a.loom", "b.loom"}) {
    EXPECT_FALSE(bundle->Read(name, &bytes, &format, &error_));
    EXPECT_EQ(bytes, "first");
    EXPECT_NE(error_.find(name), error_.npos);
  }
  ASSERT_TRUE(bundle->Read("c.loom", &bytes, &format, &error_)) << error_;
  EXPECT_EQ(bytes, "third");
}

TEST_F(BundleFileTest, RejectsTruncatedOversizedAndTrailingFrameData) {
  const auto compressed = Frame("valid");
  ASSERT_FALSE(compressed.empty());
  const auto archive = [&](std::string_view frame, uint32_t raw,
                           uint64_t offset, uint32_t frame_id,
                           uint32_t entry_size) {
    std::string index;
    Record(index, "a.loom", Format::kText, offset, frame_id, entry_size);
    auto bytes = Header(kMagic, index, 1, 1);
    Append(bytes, frame.size(), 4);
    Append(bytes, raw, 4);
    return bytes + std::string(frame);
  };
  const auto valid = archive(compressed, 5, 0, 0, 5);
  EXPECT_FALSE(Open(std::string_view(valid).substr(0, kHeaderSize)));
  EXPECT_NE(error_.find("bounds"), error_.npos);
  EXPECT_FALSE(Open(std::string_view(valid).substr(0, valid.size() - 1)));
  EXPECT_NE(error_.find("frame bounds"), error_.npos);
  EXPECT_FALSE(Open(archive(compressed, kMaxAssetSize + 1, 0, 0, 5)));
  EXPECT_FALSE(Open(archive(compressed, 5, 1, 0, 5)));
  EXPECT_FALSE(Open(archive(compressed, 5, 0, 1, 5)));
  EXPECT_FALSE(Open(valid + "trailing"));

  std::string bytes = "untouched";
  Format format = Format::kBytecode;
  for (const auto &malformed : {archive(compressed, 6, 0, 0, 5),
                                archive(compressed + Frame(""), 5, 0, 0, 5)}) {
    const auto bundle = Open(malformed);
    ASSERT_TRUE(bundle) << error_;
    EXPECT_FALSE(bundle->Read("a.loom", &bytes, &format, &error_));
    EXPECT_EQ(bytes, "untouched");
    EXPECT_EQ(format, Format::kBytecode);
  }
}
} // namespace
} // namespace hrx::loom
