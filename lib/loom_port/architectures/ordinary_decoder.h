// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_ORDINARY_DECODER_H_
#define LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_ORDINARY_DECODER_H_
#include "lib/loom_port/configuration_internal.h"
#include "lib/loom_port/architectures/geometry.h"
#include "lib/loom_port/architectures/layer_values.h"
#include "tools/model/architecture_spec.h"
#include <initializer_list>
#include <string_view>

namespace hrx::loom_port::internal {
bool ValidateTextOnlyVisionFacts(const model::ModelDescriptor &,
                                 bool interleaved, std::string *error);
bool EmitArchitecture(const model::ModelDescriptor &, const std::string &,
                      const ConfigurationSettings &, ConfigurationFacts *,
                      std::string *);
// Owns canonical admission, binding, capacity accounting and attention row
// packing.
bool BindCanonicalAttentionMatrices(
    Producer &, const model::LayerDescriptor &, uint64_t hidden,
    const AttentionSizes &, ConfigRows &,
    std::initializer_list<uint32_t> formats = {},
    const char *encoding_error = "unsupported attention projection encoding");
void EmitModelRootFacts(Producer &, const model::ModelDescriptor &,
                        const ConfigurationSettings &, uint64_t, double);
void EmitDecoderRootFacts(Producer &, const model::ModelDescriptor &,
                          const ConfigurationSettings &,
                          const model::ArchitectureSpec &,
                          const OrdinaryEmbeddingFacts &);
void EmitDecoderAttentionFacts(Producer &, const model::ModelDescriptor &,
                               const model::ArchitectureSpec &, uint64_t,
                               uint64_t);
void EmitDecoderModelFacts(Producer &, const model::ModelDescriptor &,
                           const ConfigurationSettings &,
                           const model::ArchitectureSpec &, uint64_t, uint64_t,
                           const OrdinaryEmbeddingFacts &);
void EmitDecoderStateFacts(Producer &, const model::ModelDescriptor &,
                           const ConfigurationSettings &,
                           const OrdinaryLayout &, uint64_t, uint64_t, uint64_t,
                           uint64_t historybase = 256,
                           uint64_t historybytes = 4,
                           uint64_t output_capacity = 0,
                           uint64_t planes_per_layer = 2);
bool EmitLoopFacts(Producer &, const model::ModelDescriptor &,
                   const ConfigurationSettings &,
                   const model::ArchitectureSpec &,
                   const OrdinaryEmbeddingFacts &);
bool EmitPaddedDecoderFacts(Producer &, const model::ModelDescriptor &,
                            const ConfigurationSettings &,
                            const model::ArchitectureSpec &,
                            const OrdinaryLayout &,
                            const OrdinaryEmbeddingFacts &,
                            const CanonicalProjectionFacts &);
bool EmitGatedDeltaFacts(Producer &, const model::ModelDescriptor &,
                         const ConfigurationSettings &,
                         const model::ArchitectureSpec &,
                         const OrdinaryLayout &,
                         const OrdinaryEmbeddingFacts &);
bool EmitMistral5Facts(Producer &, const model::ModelDescriptor &,
                       const ConfigurationSettings &,
                       const model::ArchitectureSpec &);
bool EmitNemotronHFacts(Producer &, const model::ModelDescriptor &,
                        const ConfigurationSettings &,
                        const model::ArchitectureSpec &, const OrdinaryLayout &,
                        const OrdinaryEmbeddingFacts &);
bool AdmitDecisionFacts(const model::ModelDescriptor &, std::string *);
bool EmitDecisionPacketFacts(Producer &, const model::ModelDescriptor &,
                             const ConfigurationSettings &);
} // namespace hrx::loom_port::internal
#endif
