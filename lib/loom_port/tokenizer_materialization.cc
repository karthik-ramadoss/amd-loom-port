// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/tokenizer_materialization.h"
#include "tools/model/text_metadata.h"
#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/vocab/vocab.h"
#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <unordered_set>
namespace hrx::loom_port {
namespace {
using View = iree_string_view_t;
View V(std::string_view s) { return iree_make_string_view(s.data(), s.size()); }
std::string S(View s) { return {s.data, s.size}; }
bool Ok(iree_status_t status, std::string *error) {
  if (iree_status_is_ok(status))
    return true;
  char message[2048] = {};
  iree_host_size_t length = 0;
  iree_status_format(status, sizeof(message), message, &length);
  if (error)
    *error = message;
  iree_status_ignore(status);
  return false;
}
iree_status_t Invalid(const char *text) {
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", text);
}
std::string Quote(std::string_view text) {
  const char hex[] = "0123456789abcdef";
  std::string s = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      s += '\\';
      s += char(c);
    } else if (c < 32) {
      s += "\\u00";
      s += hex[c >> 4];
      s += hex[c & 15];
    } else
      s += char(c);
  }
  return s + '"';
}
struct Fields {
  std::map<std::string, View> values;
};
iree_status_t Field(void *opaque, View key, View value) {
  std::string decoded(key.size, '\0');
  iree_host_size_t size = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(key, decoded.size(), decoded.data(), &size));
  decoded.resize(size);
  if (!static_cast<Fields *>(opaque)->values.emplace(decoded, value).second)
    return Invalid("duplicate tokenizer JSON key");
  return iree_ok_status();
}
// An empty Sequence has the same matching semantics as a null normalizer.
bool HasIdentityNormalizer(View value) {
  value = iree_string_view_trim(value);
  if (iree_string_view_equal(value, IREE_SV("null")))
    return true;
  if (!value.size || value.data[0] != '{')
    return false;
  Fields fields;
  if (!Ok(iree_json_enumerate_object(value, Field, &fields), nullptr))
    return false;
  const auto type = fields.values.find("type");
  const auto list = fields.values.find("normalizers");
  if (type == fields.values.end() || list == fields.values.end())
    return false;
  char name[8];
  iree_host_size_t size = 0;
  if (!Ok(iree_json_lookup_string(
              value, IREE_SV("type"),
              iree_make_mutable_string_view(name, sizeof(name)), &size),
          nullptr) ||
      !iree_string_view_equal(iree_make_string_view(name, size),
                              IREE_SV("Sequence")))
    return false;
  const auto items = iree_string_view_trim(list->second);
  return items.size >= 2 && items.data[0] == '[' &&
         items.data[items.size - 1] == ']' &&
         !iree_string_view_trim(
              iree_make_string_view(items.data + 1, items.size - 2))
              .size;
}
struct Rows {
  const std::map<int32_t, const TokenRepair *> *repairs;
  std::set<int64_t> ids;
  std::set<std::string> pieces;
  std::set<int32_t> applied;
  std::vector<std::string> result;
  bool changed = false;
  bool identity_normalizer = false;
};
iree_status_t Row(void *opaque, iree_host_size_t, View value) {
  auto &rows = *static_cast<Rows *>(opaque);
  Fields fields;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object(value, Field, &fields));
  int64_t id = -1;
  IREE_RETURN_IF_ERROR(
      iree_json_try_lookup_int64(value, IREE_SV("id"), -1, &id));
  std::string content(value.size, '\0');
  iree_host_size_t size = 0;
  IREE_RETURN_IF_ERROR(iree_json_lookup_string(
      value, IREE_SV("content"),
      iree_make_mutable_string_view(content.data(), content.size()), &size));
  content.resize(size);
  if (!rows.ids.insert(id).second || !rows.pieces.insert(content).second)
    return Invalid("duplicate added-token identity");
  std::string result = S(value);
  auto repair = id >= 0 && id <= INT32_MAX ? rows.repairs->find(int32_t(id))
                                           : rows.repairs->end();
  if (repair != rows.repairs->end()) {
    const auto &r = *repair->second;
    if (r.token.piece != content)
      return Invalid("added-token identity disagrees with convention");
    for (const char *flag : {"normalized", "lstrip", "rstrip", "single_word"}) {
      bool set = false;
      IREE_RETURN_IF_ERROR(
          iree_json_try_lookup_bool(value, V(flag), false, &set));
      // With an identity normalizer, normalized matching is unchanged. Preserve
      // the source flag; all boundary-sensitive matching remains unsupported.
      if (set &&
          !(std::string_view(flag) == "normalized" && rows.identity_normalizer))
        return Invalid(
            "token convention requires exact unnormalized added-token matching");
    }
    bool special = false;
    IREE_RETURN_IF_ERROR(
        iree_json_try_lookup_bool(value, IREE_SV("special"), false, &special));
    if (special != r.special) {
      const std::string replacement = r.special ? "true" : "false";
      auto at = fields.values.find("special");
      if (at != fields.values.end())
        result.replace(size_t(at->second.data - value.data), at->second.size,
                       replacement);
      else
        result.insert(result.rfind('}'), ",\"special\":" + replacement);
      rows.changed = true;
    }
    rows.applied.insert(r.token.id);
  }
  rows.result.push_back(std::move(result));
  return iree_ok_status();
}
// ByteLevel maps the remaining bytes after printable Latin-1 to successive
// Unicode codepoints starting at 256.
bool HasByteAlphabet(const std::unordered_map<std::string, uint64_t> &vocab,
                     const std::vector<int32_t> &types) {
  unsigned next = 256;
  for (unsigned byte = 0; byte < 256; ++byte) {
    const unsigned cp = (byte >= 33 && byte <= 126) ||
                                (byte >= 161 && byte <= 172) || byte >= 174
                            ? byte
                            : next++;
    std::string piece;
    if (cp < 128) {
      piece += char(cp);
    } else {
      piece += char(0xc0 | (cp >> 6));
      piece += char(0x80 | (cp & 0x3f));
    }
    const auto entry = vocab.find(piece);
    if (entry == vocab.end() || types[entry->second] != 1)
      return false;
  }
  return true;
}

bool ReconstructionError(std::string_view reason, std::string *error) {
  *error = "cannot reconstruct GGUF tokenizer: " + std::string(reason) +
           "; supply --tokenizer";
  return false;
}

bool AppendSpecialProcessor(const model::TextMetadata &metadata, bool add_bos,
                            bool add_eos, std::string *json,
                            std::string *error) {
  *json += R"(,"post_processor":)";
  if (!add_bos && !add_eos) {
    *json += "null";
    return true;
  }
  std::map<uint64_t, std::string> special;
  std::string bos, eos;
  for (const char *kind : {"bos", "eos"}) {
    const bool begin = std::string_view(kind) == "bos";
    if (!(begin ? add_bos : add_eos))
      continue;
    const std::string key = std::string("tokenizer.ggml.") + kind + "_token_id";
    const auto declared = std::find_if(
        metadata.tokens.begin(), metadata.tokens.end(),
        [&](const auto &token) { return token.source_key == key; });
    if (declared == metadata.tokens.end())
      return ReconstructionError(key + " is required for automatic framing",
                                 error);
    const auto piece = metadata.token_pieces.find(declared->id);
    if (piece == metadata.token_pieces.end() || piece->second.empty())
      return ReconstructionError(key + " has no token piece", error);
    const std::string name = Quote(piece->second);
    special.emplace(declared->id, name);
    (begin ? bos : eos) =
        R"({"SpecialToken":{"id":)" + name + R"(,"type_id":0}})";
  }
  const std::string a = R"({"Sequence":{"id":"A","type_id":0}})";
  const std::string b = R"({"Sequence":{"id":"B","type_id":1}})";
  const auto wrap = [&](const std::string &sequence) {
    return (bos.empty() ? "" : bos + ",") + sequence +
           (eos.empty() ? "" : "," + eos);
  };
  *json += R"({"type":"TemplateProcessing","single":[)" + wrap(a) +
           R"(],"pair":[)" + wrap(a + "," + b) + R"(],"special_tokens":{)";
  bool first = true;
  for (const auto &[id, name] : special) {
    if (!first)
      *json += ',';
    first = false;
    *json += name + R"(:{"id":)" + name + R"(,"ids":[)" + std::to_string(id) +
             R"(],"tokens":[)" + name + "]}";
  }
  *json += "}}";
  return true;
}
} // namespace

bool ReconstructTokenizer(FILE *gguf, const model::TextMetadata &metadata,
                          std::string *out, std::string *error) {
  std::string ignored;
  if (!error)
    error = &ignored;
  if (!gguf || !out)
    return ReconstructionError("GGUF and output are required", error);
  const bool qwen2 = metadata.pre_tokenizer == "qwen2";
  const bool qwen35 = metadata.pre_tokenizer == "qwen35";
  const bool lfm2 = metadata.pre_tokenizer == "lfm2";
  const bool laguna = metadata.pre_tokenizer == "laguna";
  const bool mellum2 = metadata.pre_tokenizer == "mellum2";
  if (metadata.tokenizer_model != "gpt2" ||
      !(qwen2 || qwen35 || lfm2 || laguna || mellum2))
    return ReconstructionError(
        "unsupported tokenizer.ggml.model/pre '" +
            metadata.tokenizer_model.value_or("<missing>") + "/" +
            metadata.pre_tokenizer.value_or("<missing>") + "'",
        error);
  for (const auto *issues :
       {&metadata.vocabulary_issues, &metadata.token_type_issues,
        &metadata.token_issues, &metadata.reconstruction_issues})
    if (!issues->empty())
      return ReconstructionError(
          issues->front().source_key + ": " + issues->front().message, error);

  constexpr uint64_t kMaxBpeEntries = 1 << 20;
  if (!metadata.vocabulary || !metadata.merges || !metadata.token_types ||
      !metadata.vocabulary->count() || !metadata.merges->count() ||
      metadata.token_types->count() != metadata.vocabulary->count() ||
      metadata.vocabulary->count() > kMaxBpeEntries ||
      metadata.merges->count() > kMaxBpeEntries)
    return ReconstructionError(
        "expected bounded, nonempty tokenizer.ggml.tokens, merges and token_type",
        error);

  std::vector<int32_t> types;
  types.reserve(metadata.token_types->count());
  if (!model::VisitGgufInt32Array(
          gguf, *metadata.token_types,
          [&](uint64_t, int32_t type, std::string *reason) {
            if (type != 1 && type != 3 && type != 4 && type != 5) {
              *reason = "unsupported tokenizer.ggml.token_type";
              return false;
            }
            types.push_back(type);
            return true;
          },
          error))
    return ReconstructionError(*error, error);

  std::string json =
      R"({"version":"1.0","truncation":null,"padding":null,"normalizer":null,"added_tokens":[)";
  std::string vocabulary;
  std::unordered_map<std::string, uint64_t> ids;
  ids.reserve(metadata.vocabulary->count());
  bool first_special = true;
  if (!model::VisitGgufStringArray(
          gguf, *metadata.vocabulary,
          [&](uint64_t id, std::string_view piece, std::string *reason) {
            if (piece.empty() || !iree_unicode_utf8_validate(V(piece)) ||
                !ids.emplace(piece, id).second) {
              *reason =
                  "empty, invalid UTF-8 or duplicate tokenizer.ggml.tokens entry";
              return false;
            }
            const auto quoted = Quote(piece);
            if (id)
              vocabulary += ',';
            vocabulary += quoted + ':' + std::to_string(id);
            const auto type = types[id];
            if (type == 3 || type == 4) {
              if (!first_special)
                json += ',';
              first_special = false;
              json +=
                  R"({"id":)" + std::to_string(id) + R"(,"content":)" + quoted +
                  R"(,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":)" +
                  (type == 3 ? "true}" : "false}");
            }
            return true;
          },
          error))
    return ReconstructionError(*error, error);
  if (!HasByteAlphabet(ids, types))
    return ReconstructionError(
        "tokenizer.ggml.tokens lacks the ByteLevel alphabet", error);
  json += ']';
  if (!AppendSpecialProcessor(metadata, metadata.add_bos.value_or(lfm2),
                              metadata.add_eos.value_or(false), &json, error))
    return false;

  // These splits and LFM2's whole-piece fast path match llama-vocab.cpp at
  // 5a09582d80600fb5b0a8966e870061bddc8a3732.
  const std::string regex =
      R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?)" +
      std::string(qwen35 ? R"([\p{L}\p{M}]+)" : R"(\p{L}+)") + R"(|\p{N})" +
      (lfm2 ? "{1,3}" : "") + R"(| ?[^\s\p{L})" + (qwen35 ? R"(\p{M})" : "") +
      R"(\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  json += R"(,"pre_tokenizer":{"type":"Sequence","pretokenizers":[)";
  const auto split = [&](std::string_view pattern) {
    json += R"({"type":"Split","pattern":{"Regex":)" + Quote(pattern) +
            R"(},"behavior":"Isolated","invert":false},)";
  };
  if (laguna)
    split(R"([^\n]+|[\n]+)");
  if (mellum2) {
    split(R"(\p{N})");
    split(
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S))");
  } else {
    split(regex);
  }
  json +=
      R"({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":)" +
      std::string(lfm2 ? "true" : "false") + R"(,"vocab":{)" + vocabulary +
      R"(},"merges":[)";
  std::unordered_set<std::string> seen_merges;
  seen_merges.reserve(metadata.merges->count());
  if (!model::VisitGgufStringArray(
          gguf, *metadata.merges,
          [&](uint64_t rank, std::string_view merge, std::string *reason) {
            const auto separator = merge.find(' ');
            if (separator == std::string_view::npos || separator == 0 ||
                separator + 1 == merge.size() ||
                merge.find(' ', separator + 1) != std::string_view::npos) {
              *reason = "invalid pair in tokenizer.ggml.merges";
              return false;
            }
            const std::string left(merge.substr(0, separator));
            const std::string right(merge.substr(separator + 1));
            if (!ids.count(left) || !ids.count(right) ||
                !ids.count(left + right) ||
                !seen_merges.emplace(merge).second) {
              *reason = "duplicate or unknown token in tokenizer.ggml.merges";
              return false;
            }
            if (rank)
              json += ',';
            json += '[' + Quote(left) + ',' + Quote(right) + ']';
            return true;
          },
          error))
    return ReconstructionError(*error, error);
  json += "]}}";
  *out = std::move(json);
  error->clear();
  return true;
}

bool MaterializeTokenizer(std::string_view original, const TokenConventions &c,
                          std::string *derived, std::string *error) {
  if (!derived) {
    if (error)
      *error = "tokenizer output required";
    return false;
  }
  if (original.find('\0') != std::string_view::npos ||
      !iree_unicode_utf8_validate(V(original)))
    return Ok(Invalid("tokenizer JSON must be UTF-8 without raw NUL bytes"),
              error);
  auto rest = iree_string_view_trim(V(original));
  View object;
  if (!Ok(iree_json_consume_value(&rest, &object), error))
    return false;
  if (!Ok(iree_json_consume_insignificant(&rest), error))
    return false;
  if (rest.size)
    return Ok(Invalid("trailing data after tokenizer JSON"), error);
  Fields root;
  if (!Ok(iree_json_enumerate_object(object, Field, &root), error))
    return false;
  std::string compatible;
  if (const auto at = root.values.find("normalizer"); at != root.values.end()) {
    Fields normalizer;
    const auto value = at->second;
    if (Ok(iree_json_enumerate_object(value, Field, &normalizer), nullptr) &&
        normalizer.values.size() == 1 && normalizer.values.count("type") &&
        iree_string_view_equal(normalizer.values.at("type"), IREE_SV("NFKC"))) {
      // Compatibility decomposition followed by canonical composition is
      // NFKC. Keep the stock file and derive the native representation.
      compatible = original;
      compatible.replace(
          size_t(value.data - original.data()), value.size,
          R"({"type":"Sequence","normalizers":[{"type":"NFKD"},{"type":"NFC"}]})");
      original = compatible;
      root.values.clear();
      if (!Ok(iree_json_enumerate_object(iree_string_view_trim(V(original)),
                                         Field, &root),
              error))
        return false;
    }
  }
  iree_tokenizer_t *raw = nullptr;
  if (!Ok(iree_tokenizer_from_huggingface_json(V(original),
                                               iree_allocator_system(), &raw),
          error))
    return false;
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  const auto *vocab = iree_tokenizer_vocab(raw);
  std::map<int32_t, const TokenRepair *> repairs;
  std::set<int32_t> seen_repairs;
  for (const auto &repair : c.repairs) {
    if (repair.token.id < 0 || !seen_repairs.insert(repair.token.id).second) {
      if (error)
        *error = "invalid or duplicate convention repair identity";
      return false;
    }
    const auto native_id =
        iree_tokenizer_vocab_lookup(vocab, V(repair.token.piece));
    const auto native_piece =
        iree_tokenizer_vocab_token_text(vocab, repair.token.id);
    // GGUF model vocabularies can have unused padding beyond the HF tokenizer
    // capacity. Native decoding already drops those absent/gap IDs; do not add
    // fabricated HF vocabulary entries or hide a different existing token.
    if (repair.unused && native_id < 0 && native_piece.size == 0 &&
        (uint64_t(repair.token.id) >= iree_tokenizer_vocab_capacity(vocab) ||
         (iree_tokenizer_vocab_token_attrs(vocab, repair.token.id) &
          IREE_TOKENIZER_TOKEN_ATTR_UNUSED)))
      continue;
    if (iree_tokenizer_vocab_lookup(vocab, V(repair.token.piece)) !=
            repair.token.id ||
        !iree_string_view_equal(
            iree_tokenizer_vocab_token_text(vocab, repair.token.id),
            V(repair.token.piece)) ||
        !repairs.emplace(repair.token.id, &repair).second) {
      if (error)
        *error = "token convention " + repair.rule +
                 ": native ID/piece mismatch for " + repair.token.piece +
                 " at " + std::to_string(repair.token.id);
      return false;
    }
  }
  Rows rows{&repairs};
  const auto normalizer = root.values.find("normalizer");
  rows.identity_normalizer = normalizer == root.values.end() ||
                             HasIdentityNormalizer(normalizer->second);
  const auto added = root.values.find("added_tokens");
  if (added != root.values.end() &&
      !Ok(iree_json_enumerate_array(added->second, Row, &rows), error))
    return false;
  for (const auto &[id, repair] : repairs) {
    if (rows.applied.count(id))
      continue;
    if (rows.pieces.count(repair->token.piece)) {
      if (error)
        *error = "conflicting added token piece";
      return false;
    }
    rows.result.push_back(
        "{\"id\":" + std::to_string(id) +
        ",\"content\":" + Quote(repair->token.piece) +
        ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":" +
        (repair->special ? "true}" : "false}"));
    rows.changed = true;
  }
  std::string result;
  if (rows.changed) {
    std::string array = "[";
    for (size_t i = 0; i < rows.result.size(); ++i) {
      if (i)
        array += ',';
      array += rows.result[i];
    }
    array += ']';
    result = original;
    if (added != root.values.end())
      result.replace(size_t(added->second.data - original.data()),
                     added->second.size, array);
    else
      result.insert(result.rfind('}'), ",\"added_tokens\":" + array);
    iree_tokenizer_t *check = nullptr;
    if (!Ok(iree_tokenizer_from_huggingface_json(
                V(result), iree_allocator_system(), &check),
            error))
      return false;
    iree_tokenizer_free(check);
  }
  *derived = rows.changed ? std::move(result) : std::move(compatible);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loom_port
