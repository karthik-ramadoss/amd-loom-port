// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_ASSET_BUNDLE_FORMAT_H_
#define LOOM_PORT_LIB_LOOM_ASSET_BUNDLE_FORMAT_H_

#include <cstdint>
#include <string>
#include <string_view>

namespace hrx::loom::asset_format {
// Both little-endian versions have a magic, entry count, index byte size
// and a fourth u32 field. Each index record holds u16 name size, u8 format,
// u8 reserved, u64 offset, two u32 fields, and the name bytes.
//
// LOOMAS01 uses dictionary byte size in the header, then index, dictionary
// and per-entry frames. The offset is relative to the frames and the two
// u32 fields are compressed size and raw size.
//
// LOOMAS02 uses frame count in the header, then index and an ordered table
// of (u32 compressed size, u32 raw size) for contiguous Zstandard frames.
// Each entry points to a slice of one frame with the raw offset, frame
// index, and raw size. Several names may point at the same slice.
inline constexpr std::string_view kLegacyMagic = "LOOMAS01";
inline constexpr std::string_view kMagic = "LOOMAS02";
inline constexpr size_t kHeaderSize = 20;
inline constexpr size_t kEntrySize = 20;
inline constexpr size_t kFrameRecordSize = 8;
inline constexpr uint32_t kMaxEntries = 16384;
inline constexpr uint32_t kMaxAssetSize = 128u << 20;
inline constexpr uint32_t kMaxArchiveSize = 512u << 20;
inline constexpr uint32_t kMaxDictionarySize = 128u << 10;
enum class Format : uint8_t { kText = 1, kBytecode = 2 };

inline void Append(std::string &output, uint64_t value, unsigned bytes) {
  for (unsigned i = 0; i < bytes; ++i)
    output.push_back(static_cast<char>(value >> (8 * i)));
}

// Callers must check that the fixed-width record fits before consuming fields.
inline uint64_t Take(std::string_view &input, unsigned bytes) {
  uint64_t value = 0;
  for (unsigned i = 0; i < bytes; ++i)
    value |= static_cast<uint64_t>(static_cast<uint8_t>(input[i])) << (8 * i);
  input.remove_prefix(bytes);
  return value;
}

inline bool ValidName(std::string_view name) {
  if (name.empty() || name.back() == '/' ||
      name.find_first_of(std::string_view("\\:\0", 3)) != name.npos)
    return false;
  while (!name.empty()) {
    const auto slash = name.find('/');
    const auto part = name.substr(0, slash);
    if (part.empty() || part == "." || part == "..")
      return false;
    if (slash == name.npos)
      return true;
    name.remove_prefix(slash + 1);
  }
  return false;
}
} // namespace hrx::loom::asset_format
#endif // LOOM_PORT_LIB_LOOM_ASSET_BUNDLE_FORMAT_H_
