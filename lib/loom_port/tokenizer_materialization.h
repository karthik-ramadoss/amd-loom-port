// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TOKENIZER_MATERIALIZATION_H_
#define LOOM_PORT_LIB_LOOM_PORT_TOKENIZER_MATERIALIZATION_H_
#include "lib/loom_port/token_conventions.h"
#include <string_view>
namespace hrx::loom_port {
// Reconstructs standard HF JSON from a qualified GGML profile's header spans.
bool ReconstructTokenizer(FILE *gguf, const model::TextMetadata &metadata,
                          std::string *out, std::string *error);

// Produces ordinary HF JSON. Empty output means original bytes are unchanged.
// No native behavior is installed that is absent from these serialized bytes.
// Failure preserves output and never mutates the caller's original tokenizer.
bool MaterializeTokenizer(std::string_view original, const TokenConventions &,
                          std::string *derived, std::string *error);
} // namespace hrx::loom_port
#endif
