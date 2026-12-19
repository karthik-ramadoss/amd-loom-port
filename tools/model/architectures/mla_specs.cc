// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/architectures/spec_registry.h"

namespace hrx::model::internal {
namespace {
constexpr ArchitectureSpec RawPublication(ArchitectureSpec s) {
  s.raw_publication = true;
  return s;
}

constexpr ArchitectureSpec AbsorbedMlaDecoder() {
  ArchitectureSpec s{"deepseek2",
                     "deepseek2",
                     {AttentionGeometry::kAbsorbedLowRank},
                     DecoderRotary::kYarn,
                     TextVision::kNone,
                     10000};
  s.publication = SourcePublication::kEos;
  s.ffn = FeedForward::kRouted;
  s.routing.dispatch = RoutingDispatch::kCorrectedTop8;
  s.routing.shared_decoder = true;
  s.routing.shared_width_from_count = true;
  s.routing.allow_trivial_groups = true;
  s.shared_experts = true;
  s.auxiliary_tail = true;
  s.expert_correction_role = "expert_correction_bias";
  return s;
}

constexpr ArchitectureSpec BailingMoe3Decoder() {
  auto s = AbsorbedMlaDecoder();
  s.family = s.backbone = "bailingmoe3";
  s.rotary = DecoderRotary::kPlain;
  s.mixer.vector_decay = true;
  s.mixer.require_all_tensors = true;
  s.layout.gate = AttentionGate::kPerHead;
  s.routing.score = RoutingScore::kSigmoid;
  s.routing.allow_trivial_groups = false;
  s.routing.swiglu_limits = true;
  s.required_routing_metadata = true;
  return s;
}

constexpr ArchitectureSpec kSpecs[] = {
    AbsorbedMlaDecoder(),
    BailingMoe3Decoder(),
    RawPublication({"minicpm3",
                    "minicpm3",
                    {AttentionGeometry::kLowRank},
                    DecoderRotary::kYarn,
                    TextVision::kNone,
                    10000,
                    SourcePublication::kEos,
                    std::nullopt,
                    FeedForward::kDense,
                    {},
                    true,
                    {},
                    {WindowPattern::kUniform},
                    {2560, 2560, 128, 0, 262144, 128, 2560}}),
};
} // namespace

const ArchitectureSpec *FindMlaArchitectureSpec(std::string_view family) {
  return FindInArchitectureSpecs(kSpecs, family);
}
} // namespace hrx::model::internal
