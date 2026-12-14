// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_PADDED_ATTENTION_H_
#define LOOM_PORT_LIB_LOOM_PORT_PADDED_ATTENTION_H_
#include "tools/model/gguf_catalog.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
namespace hrx::loom_port {
struct PaddedAttentionLayer {
  uint64_t head_size = 0, query_heads = 0, kv_heads = 0;
};
struct PaddedAttentionCache {
  uint64_t row_stride = 0, plane_stride = 0, plane_count = 0, arena_end = 0;
  std::vector<std::array<uint64_t, 2>> planes;
};
// Checked padded F16 planes. The pool is physical tokens, never logical
// context. Native pooled preparation uses multiples64; dense direct fixtures
// may opt out. Failure leaves the caller's result unchanged.
bool DerivePaddedAttentionCache(const std::vector<PaddedAttentionLayer> &layers,
                                uint64_t physical_tokens, uint64_t cache_base,
                                uint64_t buffer_bytes, bool pooled,
                                PaddedAttentionCache *out, std::string *error);
// Owning host admission for the initial no-eviction pooled profile. Every
// logical page has a distinct in-range physical page before numerical launch.
bool ValidatePaddedAttentionMap(uint64_t logical_tokens,
                                uint64_t physical_tokens,
                                const std::vector<int32_t> &pages,
                                std::string *error);
// Admit the qualified Gemma4 proportional-frequency profile from its tensor
// descriptor. Current checkpoints encode 64 active pairs in an F32[256]
// transport tensor; the cutoff is profile policy, not an exported weight.
// Unknown head or descriptor layouts reject rather than inspecting payload.
bool DeriveGemma4ProportionalRotaryPairs(const model::TensorRecord &tensor,
                                         uint64_t head_size, uint64_t *pairs,
                                         std::string *error);
} // namespace hrx::loom_port
#endif
