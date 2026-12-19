// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/architectures.h"
#include "lib/loom_port/architectures/ordinary_decoder.h"
#include "lib/loom_port/architectures/qwen4exp.h"
#include "lib/loom_port/configuration_internal.h"
#include "tools/model/architecture_spec.h"
#include <algorithm>
#include <sstream>
namespace hrx::loom_port {
namespace {
bool Fail(std::string *error, const char *message) {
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
} // namespace
std::string
EmitWeightSourceConfiguration(const std::vector<std::string> &members) {
  std::ostringstream out;
  out << "func.decl import(\"prepare\") @source(%directory: buffer, %path: buffer) -> (i32)\n"
      << "func.decl import(\"prepare\") @source_scope(%scope: buffer) -> (i32)\n";
  if (members.size() > 1) {
    out << "func.decl import(\"prepare\") @source_append(%source: i32, %directory: buffer, %path: buffer)\n";
    for (size_t i = 1; i < members.size(); ++i)
      out << "global.rodata.def @loom_port.member_" << i << " = bytes(\""
          << Hex(members[i]) << "\")\n";
  }
  out << "global.rodata.def @loom_port.empty = bytes(\"\")\n"
      << "func.def public @loom_port.config.weight_source(%primary: buffer) -> (i32) {\n"
      << "  %empty = global.load @loom_port.empty : buffer\n"
      << "  %zero = index.constant 0 : offset\n"
      << "  %length = buffer.length %primary\n"
      << "  %card = index.cmp eq, %length, %zero : offset\n"
      << "  %source = scf.if %card -> (i32) {\n"
      << "    %scope = buffer.constant utf8(\"model\") : buffer\n"
      << "    %scoped = func.call @source_scope(%scope) : (buffer) -> (i32)\n"
      << "    scf.yield %scoped : i32\n"
      << "  } else {\n"
      << "    %direct = func.call @source(%empty, %primary) : (buffer, buffer) -> (i32)\n";
  for (size_t i = 1; i < members.size(); ++i)
    out << "    %member" << i << " = global.load @loom_port.member_" << i
        << " : buffer\n"
        << "    func.call @source_append(%direct, %empty, %member" << i
        << ") : (i32, buffer, buffer)\n";
  out << "    scf.yield %direct : i32\n  }\n"
      << "  func.return %source : i32\n}\n";
  return out.str();
}

bool DeriveConfiguration(const model::ModelDescriptor &m,
                         const std::string &asset,
                         const ConfigurationSettings &s,
                         ConfigurationFacts *out, std::string *error) {
  if (!out || asset.empty())
    return Fail(error,
                "configuration requires output and source asset identity");
  const auto *architecture = SelectArchitecture(m.family);
  const auto *base = model::FindArchitectureSpec(m.family);
  if (!architecture || !base)
    return Fail(error, "unsupported model family");
  const auto resolved =
      model::DecoderSpecForExperts(*base, m.routed_experts.has_value());
  const auto *spec = &resolved;
  if (m.low_rank_attention &&
      spec->attention.geometry != model::AttentionGeometry::kLowRank &&
      spec->attention.geometry != model::AttentionGeometry::kAbsorbedLowRank)
    return Fail(error,
                "unsupported low-rank attention for architecture operations");
  if (m.routed_experts && spec->ffn != model::FeedForward::kRouted)
    return Fail(error,
                "unsupported routed experts for architecture operations");
  if (!architecture->execution_backbone ||
      std::string_view(architecture->execution_backbone) != spec->backbone)
    return Fail(error, "architecture spec and execution backbone disagree");
  // The shared attention core assumes context positions below 262144.
  // Inkling uses a separate kernel that supports the entire page-map range.
  const auto provider_limit =
      spec->mixer.repeated_loop ? internal::kPagedCacheContextLimit : 262144;
  const auto kernel_limit =
      std::min(provider_limit, spec->context_limit.value_or(provider_limit));
  // The decision provider uses the capacity as a whole-question row count.
  const bool decision =
      spec->mixer.decision_policy &&
      spec->publication == model::SourcePublication::kHostManaged;
  if (!m.qwen4exp && !internal::ValidateContextCapacity(
                         m, s, 512, kernel_limit,
                         decision ? 1 : internal::kCachePageSize, error))
    return false;
  if (!s.runtime_pool_keys.empty()) {
    std::vector<std::string> expected;
    for (const auto *key : architecture->runtime_pool_keys)
      expected.emplace_back(key);
    if (s.runtime_pool_keys != expected)
      return Fail(error,
                  "runtime pool keys do not match architecture provider");
  }
  ConfigurationFacts facts;
  const auto emit =
      m.qwen4exp ? EmitQwen4ExpConfiguration : internal::EmitArchitecture;
  if (!emit(m, asset, s, &facts, error))
    return false;
  std::vector<std::string> provider_keys;
  for (const auto *key : architecture->runtime_pool_keys)
    provider_keys.emplace_back(key);
  if (facts.attention_pool_keys != provider_keys)
    return Fail(
        error,
        "attention pool facts do not match architecture provider metadata");
  if (!facts.pool_geometry_valid) {
    if (error)
      *error = "requested context=" + std::to_string(s.context_capacity) +
               " overflows runtime pool geometry; allowed byte extent is " +
               std::to_string(INT64_MAX);
    return false;
  }
  if (facts.runtime_pool_defaults.size() != s.runtime_pool_keys.size())
    return Fail(error, "runtime pool metadata does not match generated facts");
  facts.source += EmitWeightSourceConfiguration(s.weight_members);
  *out = std::move(facts);
  return true;
}
} // namespace hrx::loom_port
