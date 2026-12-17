// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/asset_bundle.h"

#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include "zstd.h"

namespace hrx::loom {
namespace {
using namespace asset_format;
bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
const char *CheckFrame(std::string_view frame, size_t raw) {
  if (ZSTD_getFrameContentSize(frame.data(), frame.size()) != raw)
    return "unexpected frame content size";
  if (ZSTD_findFrameCompressedSize(frame.data(), frame.size()) != frame.size())
    return "invalid compressed frame extent";
  return nullptr;
}
} // namespace

struct AssetBundle::Impl {
  struct Entry {
    uint64_t offset;
    uint32_t packed_or_frame;
    uint32_t raw;
    Format format;
  };
  struct Frame {
    std::string_view packed;
    size_t raw;
    mutable std::once_flag once;
    mutable std::unique_ptr<char[]> decoded;
    mutable const char *error = nullptr;

    Frame(std::string_view packed, size_t raw) : packed(packed), raw(raw) {}

    void Decode() const {
      std::call_once(once, [&] {
        error = CheckFrame(packed, raw);
        if (error)
          return;
        std::unique_ptr<char[]> bytes(new char[raw]);
        const size_t actual =
            ZSTD_decompress(bytes.get(), raw, packed.data(), packed.size());
        if (ZSTD_isError(actual))
          error = ZSTD_getErrorName(actual);
        else if (actual != raw)
          error = "incorrect decompressed size";
        else
          decoded = std::move(bytes);
      });
    }
  };
  std::unique_ptr<char[]> storage;
  std::string_view legacy_frames;
  std::deque<Frame> frames;
  std::unordered_map<std::string_view, Entry> entries;
  std::unique_ptr<ZSTD_DDict, decltype(&ZSTD_freeDDict)> dictionary{
      nullptr, ZSTD_freeDDict};
};

AssetBundle::AssetBundle() : impl_(std::make_unique<Impl>()) {}
AssetBundle::~AssetBundle() = default;

std::shared_ptr<const AssetBundle> AssetBundle::Open(const std::string &path,
                                                     std::string *error) {
  const auto invalid = [&](const char *why) {
    Fail(error, "invalid Loom asset bundle '" + path + "': " + why);
    return std::shared_ptr<const AssetBundle>();
  };
  std::error_code status;
  if (!std::filesystem::is_regular_file(path, status))
    return invalid("expected a regular file");
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  if (!input || size < 0 || size > kMaxArchiveSize)
    return invalid("cannot read bundle or size exceeds limit");
  const size_t storage_size = static_cast<size_t>(size);
  if (storage_size < kHeaderSize)
    return invalid("unrecognized header");
  auto bundle = std::shared_ptr<AssetBundle>(new AssetBundle);
  auto &impl = *bundle->impl_;
  impl.storage.reset(new char[storage_size]);
  input.seekg(0);
  if (!input.read(impl.storage.get(), size))
    return invalid("incomplete read");
  std::string_view bytes(impl.storage.get(), storage_size);
  const auto magic = bytes.substr(0, kMagic.size());
  const bool legacy = magic == kLegacyMagic;
  if (!legacy && magic != kMagic)
    return invalid("unrecognized header");
  bytes.remove_prefix(kMagic.size());
  const auto count = Take(bytes, 4);
  const auto index_size = Take(bytes, 4);
  const auto auxiliary = Take(bytes, 4);
  if (!count || count > kMaxEntries || index_size < count * kEntrySize ||
      index_size > bytes.size() || !auxiliary)
    return invalid("invalid index or compression bounds");
  auto index = bytes.substr(0, index_size);
  bytes.remove_prefix(index_size);
  if (legacy) {
    if (auxiliary > kMaxDictionarySize || auxiliary > bytes.size())
      return invalid("invalid dictionary bounds");
    const auto dict = bytes.substr(0, auxiliary);
    if (ZSTD_getDictID_fromDict(dict.data(), dict.size()) == 0)
      return invalid("unrecognized dictionary");
    impl.dictionary.reset(ZSTD_createDDict(dict.data(), dict.size()));
    if (!impl.dictionary)
      return invalid("cannot prepare compression dictionary");
    impl.legacy_frames = bytes.substr(auxiliary);
  } else {
    if (auxiliary > count || auxiliary > bytes.size() / kFrameRecordSize)
      return invalid("invalid frame table bounds");
    auto table = bytes.substr(0, auxiliary * kFrameRecordSize);
    bytes.remove_prefix(table.size());
    size_t decoded_size = 0;
    while (!table.empty()) {
      const auto packed = Take(table, 4), raw = Take(table, 4);
      if (!packed || packed > bytes.size() || !raw || raw > kMaxAssetSize ||
          raw > kMaxArchiveSize - decoded_size)
        return invalid("invalid frame bounds");
      impl.frames.emplace_back(bytes.substr(0, packed), raw);
      decoded_size += raw;
      bytes.remove_prefix(packed);
    }
    if (!bytes.empty())
      return invalid("trailing frame bytes");
  }
  impl.entries.reserve(count);
  std::string_view previous;
  for (uint64_t i = 0; i < count; ++i) {
    if (index.size() < kEntrySize)
      return invalid("truncated index record");
    const auto name_size = Take(index, 2);
    const auto format = static_cast<Format>(Take(index, 1));
    const auto reserved = Take(index, 1);
    const auto offset = Take(index, 8);
    const auto packed_or_frame = static_cast<uint32_t>(Take(index, 4));
    const auto raw = static_cast<uint32_t>(Take(index, 4));
    if (name_size > index.size() || reserved ||
        (format != Format::kText && format != Format::kBytecode) || !raw ||
        raw > kMaxAssetSize)
      return invalid("invalid index record");
    if (legacy) {
      if (!packed_or_frame || offset > impl.legacy_frames.size() ||
          packed_or_frame > impl.legacy_frames.size() - offset)
        return invalid("invalid legacy entry bounds");
    } else {
      if (packed_or_frame >= impl.frames.size())
        return invalid("invalid entry frame index");
      const auto frame_size = impl.frames[packed_or_frame].raw;
      if (offset > frame_size || raw > frame_size - offset)
        return invalid("invalid entry slice bounds");
    }
    const auto name = index.substr(0, name_size);
    index.remove_prefix(name_size);
    if (!ValidName(name) || name <= previous)
      return invalid("invalid or unordered asset name");
    impl.entries.emplace(name,
                         Impl::Entry{offset, packed_or_frame, raw, format});
    previous = name;
  }
  if (!index.empty())
    return invalid("trailing index bytes");
  return bundle;
}

bool AssetBundle::Contains(std::string_view name) const {
  return impl_->entries.find(name) != impl_->entries.end();
}

bool AssetBundle::Read(std::string_view name, std::string *bytes,
                       Format *format, std::string *error) const {
  std::string legacy;
  std::string_view view;
  if (!ReadView(name, &legacy, &view, format, error))
    return false;
  if (legacy.empty())
    bytes->assign(view);
  else
    *bytes = std::move(legacy);
  return true;
}

bool AssetBundle::ReadView(std::string_view name, std::string *legacy_storage,
                           std::string_view *bytes, Format *format,
                           std::string *error) const {
  const auto fail = [&](const char *reason) {
    return Fail(error, "Loom asset '" + std::string(name) + "': " + reason);
  };
  const auto found = impl_->entries.find(name);
  if (found == impl_->entries.end())
    return fail("missing bundle entry");
  const auto &entry = found->second;
  if (!impl_->dictionary) {
    const auto &frame = impl_->frames[entry.packed_or_frame];
    frame.Decode();
    if (frame.error)
      return fail(frame.error);
    *bytes = std::string_view(frame.decoded.get() + entry.offset, entry.raw);
    *format = entry.format;
    return true;
  }
  const auto frame =
      impl_->legacy_frames.substr(entry.offset, entry.packed_or_frame);
  if (const char *invalid = CheckFrame(frame, entry.raw))
    return fail(invalid);
  std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> context(
      ZSTD_createDCtx(), ZSTD_freeDCtx);
  if (!context)
    return fail("cannot allocate decompression context");
  std::string decoded(entry.raw, '\0');
  const auto size = ZSTD_decompress_usingDDict(
      context.get(), decoded.data(), decoded.size(), frame.data(), frame.size(),
      impl_->dictionary.get());
  if (ZSTD_isError(size))
    return fail(ZSTD_getErrorName(size));
  if (size != entry.raw)
    return fail("incorrect decompressed size");
  *format = entry.format;
  *legacy_storage = std::move(decoded);
  *bytes = *legacy_storage;
  return true;
}
} // namespace hrx::loom
