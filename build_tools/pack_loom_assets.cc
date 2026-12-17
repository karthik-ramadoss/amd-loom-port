// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/asset_bundle_format.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "zstd.h"

namespace {
using namespace hrx::loom::asset_format;

struct Product {
  std::string name;
  std::string bytes;
  Format format;
};

std::string Read(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  if (!input || size <= 0 || size > kMaxAssetSize)
    throw std::runtime_error("invalid asset size: " + path);
  std::string bytes(static_cast<size_t>(size), '\0');
  input.seekg(0);
  if (!input.read(bytes.data(), size))
    throw std::runtime_error("cannot read " + path);
  return bytes;
}

size_t Check(size_t result) {
  if (ZSTD_isError(result))
    throw std::runtime_error(ZSTD_getErrorName(result));
  return result;
}

void Pack(std::vector<Product> products, const char *output_path) {
  std::sort(products.begin(), products.end(),
            [](const auto &a, const auto &b) { return a.name < b.name; });
  std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> context(
      ZSTD_createCCtx(), ZSTD_freeCCtx);
  if (!context)
    throw std::runtime_error("cannot allocate compressor");
  Check(ZSTD_CCtx_setParameter(context.get(), ZSTD_c_compressionLevel, 18));
  Check(ZSTD_CCtx_setParameter(context.get(), ZSTD_c_windowLog, 23));
  Check(ZSTD_CCtx_setParameter(context.get(), ZSTD_c_checksumFlag, 1));
  // Bound the amount of unrelated data inflated on a cold asset lookup.
  constexpr size_t kTargetFrameSize = 8u << 20;
  std::string index, table, frames, raw;
  uint32_t frame_index = 0;
  const auto flush = [&] {
    if (raw.empty())
      return;
    const size_t offset = frames.size();
    frames.resize(offset + ZSTD_compressBound(raw.size()));
    const size_t packed =
        Check(ZSTD_compress2(context.get(), frames.data() + offset,
                             frames.size() - offset, raw.data(), raw.size()));
    frames.resize(offset + packed);
    Append(table, packed, 4);
    Append(table, raw.size(), 4);
    ++frame_index;
    raw.clear();
  };
  struct Slice {
    uint32_t frame;
    size_t offset;
  };
  std::unordered_map<std::string_view, Slice> slices;
  std::string_view previous;
  for (const auto &product : products) {
    const auto &name = product.name;
    if (!ValidName(name) || name <= previous ||
        name.size() > std::numeric_limits<uint16_t>::max())
      throw std::runtime_error("invalid or duplicate asset name: " + name);
    previous = name;
    auto entry = slices.find(product.bytes);
    if (entry == slices.end()) {
      if (raw.size() + product.bytes.size() > kTargetFrameSize)
        flush();
      entry =
          slices.emplace(product.bytes, Slice{frame_index, raw.size()}).first;
      raw += product.bytes;
    }
    Append(index, name.size(), 2);
    Append(index, static_cast<uint8_t>(product.format), 1);
    Append(index, 0, 1);
    Append(index, entry->second.offset, 8);
    Append(index, entry->second.frame, 4);
    Append(index, product.bytes.size(), 4);
    index += name;
  }
  flush();
  if (kHeaderSize + index.size() + table.size() + frames.size() >
      kMaxArchiveSize)
    throw std::runtime_error("bundle exceeds size limit");
  std::string header(kMagic);
  Append(header, products.size(), 4);
  Append(header, index.size(), 4);
  Append(header, frame_index, 4);
  std::ofstream output(output_path, std::ios::binary);
  output << header << index << table << frames;
  output.close();
  if (!output)
    throw std::runtime_error("cannot write asset bundle");
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 4 || (argc - 2) % 2 ||
      static_cast<unsigned>(argc - 2) / 2 > kMaxEntries) {
    std::fprintf(stderr, "usage: pack_loom_assets OUTPUT [NAME FILE]...\n");
    return 1;
  }
  try {
    std::vector<Product> products;
    size_t total = 0;
    for (int i = 2; i < argc; i += 2) {
      const std::string_view file(argv[i + 1]);
      const bool bytecode =
          file.size() >= 7 && file.substr(file.size() - 7) == ".loombc";
      auto bytes = Read(argv[i + 1]);
      if (bytes.size() > kMaxArchiveSize - total)
        throw std::runtime_error("uncompressed assets exceed size limit");
      total += bytes.size();
      products.push_back({argv[i], std::move(bytes),
                          bytecode ? Format::kBytecode : Format::kText});
    }
    Pack(std::move(products), argv[1]);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "pack_loom_assets: %s\n", error.what());
    return 1;
  }
}
