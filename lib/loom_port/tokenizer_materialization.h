// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TOKENIZER_MATERIALIZATION_H_
#define LOOM_PORT_LIB_LOOM_PORT_TOKENIZER_MATERIALIZATION_H_
#include "lib/loom_port/token_conventions.h"
#include <memory>
#include <string_view>
struct iree_tokenizer_t;
namespace hrx::loom_port {
// Reconstructs standard HF JSON from a qualified GGML profile's header spans.
bool ReconstructTokenizer(FILE *gguf, const model::TextMetadata &metadata,
                          std::string *out, std::string *error);

// Extends a matching external base tokenizer with a contiguous GGUF suffix
// of user-defined tokens. Other external tokenizers remain unchanged.
bool ExtendTokenizerFromGguf(FILE *gguf, const model::TextMetadata &metadata,
                             std::string *json, std::string *error);

struct NativeTokenizerDeleter {
  void operator()(iree_tokenizer_t *) const;
};
using NativeTokenizer =
    std::unique_ptr<iree_tokenizer_t, NativeTokenizerDeleter>;

// Produces ordinary HF JSON. Empty output means original bytes are unchanged.
// No native behavior is installed that is absent from these serialized bytes.
// On success, validated receives the native tokenizer for the effective JSON
// (derived if nonempty, original otherwise), when requested.
// Failure preserves both outputs and never mutates the caller's original JSON.
bool MaterializeTokenizer(std::string_view original, const TokenConventions &,
                          std::string *derived, std::string *error,
                          NativeTokenizer *validated = nullptr);
} // namespace hrx::loom_port
#endif
