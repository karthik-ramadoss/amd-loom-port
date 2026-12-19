// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include "lib/loom_port/dflash_attachment.h"

#include "loom/util/digest.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace hrx::loom_port {
namespace {

bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}

using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

bool VocabularyDigest(FILE *file, const model::GgufCatalog &catalog,
                      loom_sha256_t *digest, std::string *error) {
  const auto *tokens = model::FindMetadata(catalog, "tokenizer.ggml.tokens");
  if (!tokens || !tokens->string_array)
    return Fail(error, "DFlash attachment requires tokenizer token IDs");
  loom_sha256_state_t hash;
  loom_sha256_initialize(&hash);
  if (!model::VisitGgufStringArray(
          file, *tokens->string_array,
          [&](uint64_t, std::string_view piece, std::string *) {
            uint64_t length = piece.size();
            uint8_t encoded[sizeof(length)];
            for (uint8_t &byte : encoded) {
              byte = static_cast<uint8_t>(length);
              length >>= 8;
            }
            loom_sha256_update(
                &hash, iree_make_const_byte_span(encoded, sizeof(encoded)));
            loom_sha256_update(
                &hash, iree_make_const_byte_span(piece.data(), piece.size()));
            return true;
          },
          error))
    return false;
  loom_sha256_finalize(&hash, digest);
  return true;
}

} // namespace

bool ReadDFlashAttachment(const std::string &draft_path,
                          const std::string &target_path,
                          const model::ModelDescriptor &target,
                          DFlashAttachment *attachment, std::string *error) {
  if (!attachment || draft_path.empty())
    return Fail(error, "DFlash attachment requires a sidecar path");
  DFlashAttachment result{};
  std::error_code ec;
  result.source.alias = std::filesystem::absolute(draft_path, ec).string();
  if (ec)
    return Fail(error, "cannot resolve DFlash sidecar path: " + ec.message());
  result.source.canonical =
      std::filesystem::canonical(result.source.alias, ec).string();
  if (ec)
    return Fail(error, "cannot resolve DFlash sidecar: " + ec.message());
  File draft(std::fopen(result.source.alias.c_str(), "rb"), &std::fclose);
  File primary(std::fopen(target_path.c_str(), "rb"), &std::fclose);
  loom::FileSnapshot before, target_before;
  if (!draft || !primary || std::setvbuf(draft.get(), nullptr, _IONBF, 0) ||
      std::setvbuf(primary.get(), nullptr, _IONBF, 0) ||
      !loom::ReadFileSnapshot(draft.get(), &before) ||
      !loom::ReadFileSnapshot(primary.get(), &target_before))
    return Fail(error, "cannot open regular GGUF files for DFlash attachment");
  model::GgufCatalog draft_catalog, target_catalog;
  if (!model::ReadGgufCatalog(draft.get(), &draft_catalog, error) ||
      !model::LoadDFlashDescriptor(draft_catalog, target, &result.descriptor,
                                   error) ||
      !model::ReadGgufCatalog(primary.get(), &target_catalog, error))
    return false;
  loom_sha256_t draft_vocab, target_vocab;
  if (!VocabularyDigest(draft.get(), draft_catalog, &draft_vocab, error) ||
      !VocabularyDigest(primary.get(), target_catalog, &target_vocab, error))
    return false;
  if (!std::equal(std::begin(draft_vocab.bytes), std::end(draft_vocab.bytes),
                  std::begin(target_vocab.bytes)))
    return Fail(error, "DFlash draft and target token IDs differ");
  if (!SnapshotGgufMember(draft.get(), draft_catalog.header_end, before,
                          &result.source, error))
    return false;
  result.target.alias = target_path;
  result.target.canonical =
      std::filesystem::canonical(target_path, ec).string();
  if (ec || !SnapshotGgufMember(primary.get(), target_catalog.header_end,
                                target_before, &result.target, error))
    return Fail(error, "target GGUF changed during DFlash admission");
  model::ModelDescriptor draft_identity;
  draft_identity.globals = result.descriptor.globals;
  for (const auto &layer : result.descriptor.layers) {
    model::LayerDescriptor identity;
    identity.tensors = layer.tensors;
    draft_identity.layers.push_back(std::move(identity));
  }
  result.identity = GgufSourceIdentity({result.source}, draft_identity);
  *attachment = std::move(result);
  if (error)
    error->clear();
  return true;
}

std::string DFlashParameterSource(std::string_view path) {
  constexpr char digits[] = "0123456789abcdef";
  std::string encoded;
  for (const unsigned char byte : path) {
    encoded += digits[byte >> 4];
    encoded += digits[byte & 15];
  }
  return "global.rodata.def @loom_port.dflash.path = bytes(\"" + encoded +
         "\")\nfunc.def public @loom_port.dflash.weight_source() -> (i32) {\n"
         "  %empty = buffer.constant utf8(\"\") : buffer\n"
         "  %path = global.load @loom_port.dflash.path : buffer\n"
         "  %source = func.call @source(%empty, %path) : (buffer, buffer) -> (i32)\n"
         "  func.return %source : i32\n}\n";
}

std::string DFlashConfigurationSource(const model::DFlashDescriptor &draft) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  const auto integer = [&](const std::string &name, uint64_t value) {
    out << "config.def @loom_port.dflash." << name << " = " << value
        << " : index\n";
  };
  const auto real = [&](const char *name, double value) {
    out << "config.def @loom_port.dflash." << name << " = " << std::scientific
        << std::setprecision(std::numeric_limits<float>::max_digits10)
        << static_cast<float>(value) << " : f32\n";
  };
  integer("hidden", draft.embedding_width);
  integer("vocabulary", draft.vocabulary_size);
  integer("block_rows", draft.proposal_rows);
  integer("mask_token", draft.mask_token);
  integer("query_heads", draft.query_heads);
  integer("kv_heads", draft.kv_heads);
  integer("head_width", draft.head_width);
  integer("ff_width", draft.feed_forward_width);
  integer("window", draft.sliding_window);
  integer("layer_count", draft.layers.size());
  integer("feature_count", draft.target_layers.size());
  integer("convolution_kernel", draft.convolution_kernel);
  integer("convolution_group", draft.convolution_group);
  integer("selector_rank", draft.selector_rank);
  integer("selector_top_k", draft.selector_top_k);
  integer("confidence_floor_milli", draft.confidence_floor_milli);
  integer("sample_from_anchor", draft.sample_from_anchor);
  real("epsilon", draft.rms_epsilon);
  real("logit_scale", draft.logit_scale);
  real("logit_softcap", draft.logit_softcap);
  real("rope_log_step", -2 * std::log(draft.rope_base) / draft.head_width);
  real("attention_scale", 1 / std::sqrt(double(draft.head_width)));
  for (const auto &binding : draft.globals) {
    integer(binding.role + ".tag", binding.tensor.storage_type);
    integer(binding.role + ".bytes", binding.tensor.byte_size);
  }
  if (!draft.selector_rank) {
    // Template selection precedes constant folding of the disabled selector
    // branch. Give its zero-byte views a valid provider codec.
    for (const char *name :
         {"selector_hidden.weight.tag", "selector_hidden.weight.bytes",
          "selector_predecessor.weight.tag",
          "selector_predecessor.weight.bytes",
          "selector_successor.weight.bytes"})
      integer(name,
              std::string(name) == "selector_predecessor.weight.tag" ? 12 : 0);
  }
  const auto layer_integer = [&](const char *name,
                                 const std::vector<uint64_t> &values) {
    out << "func.def public pure inline @loom_port.dflash." << name
        << "(%layer: index) -> (index) {\n";
    for (size_t i = 0; i < values.size(); ++i)
      out << "  %key" << i << " = index.constant " << i << " : index\n"
          << "  %value" << i << " = index.constant " << values[i]
          << " : index\n";
    for (size_t i = 1; i < values.size(); ++i) {
      out << "  %match" << i << " = index.cmp eq, %layer, %key" << i
          << " : index\n"
          << "  %selected" << i << " = scf.select %match" << i << ", %value"
          << i << ", "
          << (i == 1 ? "%value0" : "%selected" + std::to_string(i - 1))
          << " : index\n";
    }
    out << "  func.return "
        << (values.size() == 1
                ? "%value0"
                : "%selected" + std::to_string(values.size() - 1))
        << " : index\n}\n";
  };
  for (size_t i = 0; i < draft.layers.front().tensors.size(); ++i) {
    const auto &role = draft.layers.front().tensors[i].role;
    std::vector<uint64_t> tags, bytes;
    for (const auto &layer : draft.layers) {
      tags.push_back(layer.tensors[i].tensor.storage_type);
      bytes.push_back(layer.tensors[i].tensor.byte_size);
    }
    layer_integer((role + ".tag").c_str(), tags);
    layer_integer((role + ".bytes").c_str(), bytes);
  }
  if (!draft.convolution_kernel) {
    const std::vector<uint64_t> zeros(draft.layers.size(), 0);
    for (const char *role : {"attn_conv_proj.weight", "ffn_conv_proj.weight"}) {
      layer_integer((std::string(role) + ".tag").c_str(), zeros);
      layer_integer((std::string(role) + ".bytes").c_str(), zeros);
    }
  }
  std::vector<uint64_t> causal, sliding;
  for (const auto &layer : draft.layers) {
    causal.push_back(layer.causal);
    sliding.push_back(layer.sliding);
  }
  layer_integer("causal", causal);
  layer_integer("sliding", sliding);
  layer_integer("target_layer", draft.target_layers);
  return out.str();
}

} // namespace hrx::loom_port
