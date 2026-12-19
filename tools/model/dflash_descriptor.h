// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#ifndef LOOM_PORT_TOOLS_MODEL_DFLASH_DESCRIPTOR_H_
#define LOOM_PORT_TOOLS_MODEL_DFLASH_DESCRIPTOR_H_

#include "tools/model/model_descriptor.h"

namespace hrx::model {

struct DFlashLayerDescriptor {
  bool causal = false;
  bool sliding = false;
  std::vector<TensorBinding> tensors;
};

struct DFlashDescriptor {
  uint64_t embedding_width;
  uint64_t vocabulary_size;
  uint64_t context_capacity;
  uint64_t proposal_rows;
  uint64_t mask_token;
  uint64_t query_heads;
  uint64_t kv_heads;
  uint64_t head_width;
  uint64_t feed_forward_width;
  uint64_t sliding_window;
  double rms_epsilon;
  double rope_base;
  double logit_scale = 1.0;
  double logit_softcap = 0.0;
  bool sample_from_anchor;
  // Nonzero convolution and selector facts identify DFlash2.
  uint64_t convolution_kernel;
  uint64_t convolution_group;
  uint64_t selector_rank;
  uint64_t selector_top_k;
  uint64_t confidence_floor_milli;
  // GGUF layer-input indices in feature-fusion column order.
  std::vector<uint64_t> target_layers;
  std::vector<TensorBinding> globals;
  std::vector<DFlashLayerDescriptor> layers;
};

// Validates a standalone draft header against the admitted target geometry.
// Embeddings and output projection are borrowed from the target. Bindings
// retain file-local GGUF offsets. Failure preserves the caller's descriptor.
bool LoadDFlashDescriptor(const GgufCatalog &catalog,
                          const ModelDescriptor &target,
                          DFlashDescriptor *descriptor, std::string *error);

} // namespace hrx::model

#endif // LOOM_PORT_TOOLS_MODEL_DFLASH_DESCRIPTOR_H_
