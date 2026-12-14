// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/gguf_model_builder_internal.h"
#include "loom/util/digest.h"
#include <array>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace hrx::loom_port {
namespace {
bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
std::string Hex(std::string_view value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (unsigned char c : value) {
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out;
}
std::string Json(std::string_view value) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\')
      out << '\\' << char(c);
    else if (c < 32)
      out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
          << unsigned(c);
    else
      out << char(c);
  }
  out << '"';
  return out.str();
}
} // namespace

bool SnapshotGgufMember(FILE *file, uint64_t header_end,
                        const loom::FileSnapshot &before,
                        GgufSourceMember *member, std::string *error) {
  if (header_end > 64 * 1024 * 1024 || model::Seek(file, 0, SEEK_SET))
    return Fail(error, "cannot fingerprint bounded GGUF header");
  loom_sha256_state_t hash;
  loom_sha256_initialize(&hash);
  std::array<unsigned char, 4096> data;
  uint64_t remaining = header_end;
  while (remaining) {
    const size_t size = std::min<uint64_t>(remaining, data.size());
    if (std::fread(data.data(), 1, size, file) != size)
      return Fail(error, "cannot read bounded GGUF header fingerprint");
    loom_sha256_update(&hash, iree_make_const_byte_span(data.data(), size));
    remaining -= size;
  }
  loom::FileSnapshot after;
  if (!loom::ReadFileSnapshot(file, &after) || !(before == after))
    return Fail(error, "GGUF member changed during metadata snapshot");
  loom_sha256_t digest;
  loom_sha256_finalize(&hash, &digest);
  member->snapshot = after;
  member->header_end = header_end;
  member->header_sha256 = Hex(std::string_view(
      reinterpret_cast<const char *>(digest.bytes), sizeof(digest.bytes)));
  return true;
}
bool ValidateGgufMembers(const std::vector<GgufSourceMember> &members,
                         std::string *error) {
  for (const auto &member : members) {
    std::error_code ec;
    const auto current = std::filesystem::canonical(member.alias, ec);
    if (ec || current != member.canonical)
      return Fail(error,
                  "GGUF member alias no longer resolves to opened source");
    std::unique_ptr<FILE, decltype(&std::fclose)> file(
        std::fopen(member.alias.c_str(), "rb"), std::fclose);
    loom::FileSnapshot before;
    if (!file || std::setvbuf(file.get(), nullptr, _IONBF, 0) ||
        !loom::ReadFileSnapshot(file.get(), &before) ||
        !(before == member.snapshot))
      return Fail(error, "GGUF member identity changed before publication");
    GgufSourceMember now;
    if (!SnapshotGgufMember(file.get(), member.header_end, before, &now, error))
      return false;
    if (now.header_sha256 != member.header_sha256)
      return Fail(error,
                  "GGUF member header digest changed before publication");
  }
  return true;
}
std::string GgufSourceIdentity(const std::vector<GgufSourceMember> &members,
                               const model::ModelDescriptor &descriptor) {
  std::ostringstream out;
  out << "{\"digest_scope\":\"sha256-header\",\"members\":[";
  for (size_t i = 0; i < members.size(); ++i) {
    const auto &m = members[i];
    out << (i ? "," : "") << "{\"alias\":" << Json(m.alias)
        << ",\"canonical\":" << Json(m.canonical)
        << ",\"header_sha256\":" << Json(m.header_sha256)
        << ",\"header_end\":" << m.header_end
        << ",\"file_size\":" << m.snapshot.size << '}';
  }
  out << "],\"tensors\":[";
  bool comma = false;
  const auto emit = [&](const auto &bindings) {
    for (const auto &binding : bindings) {
      const auto &t = binding.tensor;
      out << (comma ? "," : "") << "{\"name\":" << Json(t.name)
          << ",\"member\":" << t.source_member << ",\"rank\":" << t.rank
          << ",\"extents\":[";
      for (size_t d = 0; d < t.rank; ++d)
        out << (d ? "," : "") << t.normalized_extents[d];
      out << "],\"storage_type\":" << t.storage_type
          << ",\"local_offset\":" << t.absolute_offset
          << ",\"byte_size\":" << t.byte_size << '}';
      comma = true;
    }
  };
  emit(descriptor.globals);
  for (const auto &layer : descriptor.layers)
    emit(layer.tensors);
  if (descriptor.qwen4exp && descriptor.qwen4exp->next_token_predictor)
    emit(descriptor.qwen4exp->next_token_predictor->tensors);
  out << "]}";
  return out.str();
}
std::string GgufIdentitySource(const std::string &identity) {
  return "global.rodata.def @loom_port.source_identity_data = bytes(\"" +
         Hex(identity) +
         "\")\nfunc.def public @loom_port.source_identity() -> (buffer) {\n"
         "  %data = global.load @loom_port.source_identity_data : buffer\n"
         "  func.return %data : buffer\n}\n";
}
} // namespace hrx::loom_port
