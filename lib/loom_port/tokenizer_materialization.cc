// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/tokenizer_materialization.h"
#include "tools/model/text_metadata.h"
#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/vocab/vocab.h"
#include <algorithm>
#include <array>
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
  std::map<int64_t, View> identities;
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
  if (auto prior = rows.identities.find(id); prior != rows.identities.end()) {
    if (!iree_string_view_equal(prior->second, value))
      return Invalid("duplicate added-token identity");
    rows.changed = true;
    return iree_ok_status();
  }
  if (!rows.pieces.insert(content).second)
    return Invalid("duplicate added-token identity");
  rows.identities.emplace(id, value);
  std::string result = S(value);
  auto repair = id >= 0 && id <= INT32_MAX ? rows.repairs->find(int32_t(id))
                                           : rows.repairs->end();
  if (repair != rows.repairs->end()) {
    const auto &r = *repair->second;
    if (r.token.piece != content)
      return Invalid("added-token identity disagrees with convention");
    bool normalized = false, single_word = false;
    IREE_RETURN_IF_ERROR(iree_json_try_lookup_bool(value, IREE_SV("normalized"),
                                                   false, &normalized));
    IREE_RETURN_IF_ERROR(iree_json_try_lookup_bool(
        value, IREE_SV("single_word"), false, &single_word));
    // Visibility does not affect the raw matcher's whitespace stripping.
    if (single_word || (normalized && !rows.identity_normalizer))
      return Invalid(
          "token convention requires exact unnormalized added-token matching");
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
std::string AddedToken(uint64_t id, std::string_view piece, bool special) {
  return R"({"id":)" + std::to_string(id) + R"(,"content":)" + Quote(piece) +
         R"(,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":)" +
         (special ? "true}" : "false}");
}

// A greedy run of CRLF/LF units already ends where another unit cannot
// match. Drop that redundant lookahead, retaining the original Split behavior.
iree_status_t CompatibleSplit(void *opaque, iree_host_size_t, View value) {
  Fields fields;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object(value, Field, &fields));
  const auto type = fields.values.find("type");
  if (type == fields.values.end())
    return iree_ok_status();
  if (iree_string_view_equal(type->second, IREE_SV("Sequence"))) {
    const auto children = fields.values.find("pretokenizers");
    if (children != fields.values.end())
      return iree_json_enumerate_array(children->second, CompatibleSplit,
                                       opaque);
  }
  if (!iree_string_view_equal(type->second, IREE_SV("Split")))
    return iree_ok_status();
  const auto pattern = fields.values.find("pattern");
  if (pattern == fields.values.end())
    return iree_ok_status();
  char decoded[64];
  iree_host_size_t size = 0;
  if (Ok(iree_json_lookup_string(
             pattern->second, IREE_SV("Regex"),
             iree_make_mutable_string_view(decoded, sizeof(decoded)), &size),
         nullptr) &&
      std::string_view(decoded, size) == R"((?:\r?\n)+(?!\r?\n))") {
    static_cast<std::vector<std::pair<View, std::string>> *>(opaque)
        ->emplace_back(pattern->second, R"({"Regex":"(?:\\r?\\n)+"})");
  }
  return iree_ok_status();
}

// ByteLevel maps the remaining bytes after printable Latin-1 to successive
// Unicode codepoints starting at 256.
const auto &ByteAlphabet() {
  static const auto alphabet = [] {
    std::array<std::string, 256> pieces;
    unsigned next = 256;
    for (unsigned byte = 0; byte < pieces.size(); ++byte) {
      const unsigned cp = (byte >= 33 && byte <= 126) ||
                                  (byte >= 161 && byte <= 172) || byte >= 174
                              ? byte
                              : next++;
      auto &piece = pieces[byte];
      if (cp < 128) {
        piece += char(cp);
      } else {
        piece += char(0xc0 | (cp >> 6));
        piece += char(0x80 | (cp & 0x3f));
      }
    }
    return pieces;
  }();
  return alphabet;
}

void ClearUnreachableUnknown(const Fields &root,
                             std::vector<std::pair<View, std::string>> *edits) {
  const auto model = root.values.find("model");
  const auto pre = root.values.find("pre_tokenizer");
  if (model == root.values.end() || pre == root.values.end())
    return;
  Fields config, pre_config;
  if (!Ok(iree_json_enumerate_object(model->second, Field, &config), nullptr) ||
      !Ok(iree_json_enumerate_object(pre->second, Field, &pre_config), nullptr))
    return;
  const auto unk = config.values.find("unk_token");
  const auto vocab = config.values.find("vocab");
  const auto type = config.values.find("type");
  const auto children = pre_config.values.find("pretokenizers");
  if (unk == config.values.end() || vocab == config.values.end() ||
      type == config.values.end() ||
      !iree_string_view_equal(type->second, IREE_SV("BPE")) ||
      children == pre_config.values.end())
    return;
  for (const char *key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
    const auto at = config.values.find(key);
    if (at != config.values.end() && at->second.size &&
        !iree_string_view_equal(at->second, IREE_SV("null")))
      return;
  }
  View last{};
  if (!Ok(iree_json_enumerate_array(
              children->second,
              [](void *out, iree_host_size_t, View value) {
                *static_cast<View *>(out) = value;
                return iree_ok_status();
              },
              &last),
          nullptr))
    return;
  Fields segmenter;
  if (!Ok(iree_json_enumerate_object(last, Field, &segmenter), nullptr) ||
      !segmenter.values.count("type") ||
      !iree_string_view_equal(segmenter.values.at("type"),
                              IREE_SV("ByteLevel")))
    return;
  std::string spelling(unk->second.size, '\0');
  iree_host_size_t size = 0;
  if (!Ok(iree_json_lookup_string(
              model->second, IREE_SV("unk_token"),
              iree_make_mutable_string_view(spelling.data(), spelling.size()),
              &size),
          nullptr) ||
      !size)
    return;
  spelling.resize(size);
  Fields words;
  if (!Ok(iree_json_enumerate_object(vocab->second, Field, &words), nullptr) ||
      words.values.count(spelling))
    return;
  for (const auto &byte : ByteAlphabet())
    if (!words.values.count(byte))
      return;
  if (const auto at = root.values.find("added_tokens");
      at != root.values.end()) {
    bool present = false;
    std::pair<std::string_view, bool *> search{spelling, &present};
    if (!Ok(iree_json_enumerate_array(
                at->second,
                [](void *opaque, iree_host_size_t, View row) {
                  const auto &[name, found] =
                      *static_cast<std::pair<std::string_view, bool *> *>(
                          opaque);
                  std::string content(name.size(), '\0');
                  iree_host_size_t size = 0;
                  if (Ok(iree_json_lookup_string(
                             row, IREE_SV("content"),
                             iree_make_mutable_string_view(content.data(),
                                                           content.size()),
                             &size),
                         nullptr) &&
                      std::string_view(content.data(), size) == name)
                    *found = true;
                  return iree_ok_status();
                },
                &search),
            nullptr) ||
        present)
      return;
  }
  // The JSON field view excludes quotes. Replace the entire string literal.
  edits->emplace_back(
      iree_make_string_view(unk->second.data - 1, unk->second.size + 2),
      "null");
}

bool HasByteAlphabet(const std::unordered_map<std::string, uint64_t> &vocab,
                     const std::vector<int32_t> &types) {
  for (const auto &piece : ByteAlphabet()) {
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
  const bool gemma4 =
      metadata.tokenizer_model == "gemma4" && !metadata.pre_tokenizer;
  const bool gpt2_default =
      metadata.tokenizer_model == "gpt2" && !metadata.pre_tokenizer;
  const bool hybrid_dna = metadata.tokenizer_model == "hybriddna" &&
                          metadata.pre_tokenizer == "qwen2";
  const bool qwen2 = metadata.pre_tokenizer == "qwen2" ||
                     metadata.pre_tokenizer == "deepseek-r1-qwen";
  const bool qwen4 = metadata.pre_tokenizer == "qwen4";
  const bool qwen35_split = metadata.pre_tokenizer == "qwen35" || qwen4;
  const bool lfm2 = metadata.pre_tokenizer == "lfm2";
  const bool laguna = metadata.pre_tokenizer == "laguna";
  const bool mellum2 = metadata.pre_tokenizer == "mellum2";
  const bool minicpm5 = metadata.pre_tokenizer == "minicpm5";
  const bool llama_bpe = metadata.pre_tokenizer == "llama-bpe";
  const bool smaug =
      metadata.pre_tokenizer == "smaug-bpe" || metadata.pre_tokenizer == "dbrx";
  const bool tekken = metadata.pre_tokenizer == "tekken";
  const bool gpt4o =
      metadata.pre_tokenizer == "llama4" || metadata.pre_tokenizer == "gpt-4o";
  const bool granite = metadata.pre_tokenizer == "granite-docling";
  const bool gpt2 = metadata.pre_tokenizer == "gpt-2";
  const bool default_bos = lfm2 || llama_bpe || tekken;
  const bool ignore_merges = default_bos || minicpm5 || qwen4;
  if (!gemma4 && !hybrid_dna &&
      (metadata.tokenizer_model != "gpt2" ||
       !(gpt2_default || qwen2 || qwen35_split || lfm2 || laguna || mellum2 ||
         llama_bpe || smaug || tekken || gpt4o || granite || minicpm5 || gpt2)))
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
            if (type != 1 && type != 3 && type != 4 && type != 5 &&
                !(gemma4 && type == 6)) {
              *reason = "unsupported tokenizer.ggml.token_type";
              return false;
            }
            types.push_back(type);
            return true;
          },
          error))
    return ReconstructionError(*error, error);

  constexpr std::string_view kSpaceMarker = u8"▁";
  const auto replacement = [](std::string_view from, std::string_view to) {
    return R"({"type":"Replace","pattern":{"String":)" + Quote(from) +
           R"(},"content":)" + Quote(to) + "}";
  };
  std::string json =
      R"({"version":"1.0","truncation":null,"padding":null,"normalizer":)";
  json += gemma4 ? replacement(" ", kSpaceMarker) : "null";
  json += R"(,"added_tokens":[)";
  std::string vocabulary;
  std::unordered_map<std::string, uint64_t> ids;
  bool has_raw_replacement = false;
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
              has_raw_replacement |= piece == u8"�";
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
  if (!gemma4 && !HasByteAlphabet(ids, types))
    return ReconstructionError(
        "tokenizer.ggml.tokens lacks the ByteLevel alphabet", error);
  if (gemma4) {
    // Raw BPE uses GGUF's literal byte pieces, not the GPT-2 byte alphabet.
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (unsigned byte = 0; byte < 256; ++byte) {
      const char piece[] = {'<', '0', 'x', hex[byte >> 4], hex[byte & 15], '>'};
      const auto it = ids.find(std::string(piece, sizeof(piece)));
      if (it == ids.end() || types[it->second] != 6)
        return ReconstructionError(
            "Gemma4 requires all 256 classified byte fallback pieces", error);
    }
  }
  constexpr std::string_view kDnaMarker = u8"\ue000";
  if (hybrid_dna) {
    const auto oov = ids.find("<oov>");
    const auto begin = ids.find("<dna>");
    const auto end = ids.find("</dna>");
    if (oov == ids.end() || begin == ids.end() || end == ids.end() ||
        types[oov->second] != 1 || types[begin->second] != 1 ||
        types[end->second] != 1)
      return ReconstructionError("invalid hybrid DNA boundary tokens", error);
    size_t kmers = 0;
    for (const auto &[piece, id] : ids) {
      const auto marker = piece.find(kDnaMarker);
      if (marker == std::string::npos)
        continue;
      if (marker != 6 || piece.size() != 6 + kDnaMarker.size() ||
          std::string_view(piece).substr(0, 6).find_first_not_of("ACGT") !=
              std::string_view::npos ||
          id <= oov->second || types[id] != 1)
        return ReconstructionError("invalid hybrid DNA k-mer piece", error);
      ++kmers;
    }
    if (kmers != 4096)
      return ReconstructionError("incomplete hybrid DNA six-mer vocabulary",
                                 error);
  }
  json += ']';
  if (!AppendSpecialProcessor(metadata,
                              gemma4 || metadata.add_bos.value_or(default_bos),
                              metadata.add_eos.value_or(false), &json, error))
    return false;

  // Match the splits and whole-piece handling in llama-vocab.cpp at
  // dace2471abb49c118f95e6be09b4b8de2c1118b2. Qwen4 (added in 74e7f4465)
  // shares the Qwen3.5 split and enables whole-piece vocabulary lookup.
  constexpr std::string_view kContractions =
      R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]))";
  constexpr std::string_view kGpt2Split =
      R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S))";
  const bool grouped_digits = lfm2 || llama_bpe || smaug || gpt4o;
  std::string regex;
  if (tekken || gpt4o) {
    // The reference excludes ASCII lower/upper letters from its two word
    // classes. Non-ASCII letters belong to both classes.
    constexpr std::string_view kPrefix = R"([^\r\n\p{L}\p{N}]?)";
    constexpr std::string_view kUpper =
        R"([^a-z\s\p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}])";
    constexpr std::string_view kLower =
        R"([^A-Z\s\p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}])";
    const auto suffix = gpt4o ? std::string(kContractions) + "?" : "";
    regex = std::string(kPrefix) + std::string(kUpper) + "*" +
            std::string(kLower) + "+" + suffix + "|" + std::string(kPrefix) +
            std::string(kUpper) + "+" + std::string(kLower) + "*" + suffix;
  } else {
    regex = std::string(kContractions) + R"(|[^\r\n\p{L}\p{N}]?)" +
            (qwen35_split ? R"([\p{L}\p{M}]+)" : R"(\p{L}+)");
  }
  regex += R"(|\p{N})";
  if (grouped_digits)
    regex += "{1,3}";
  else if (minicpm5)
    regex += '+';
  regex += R"(| ?[^\s\p{L})";
  if (qwen35_split)
    regex += R"(\p{M})";
  regex += (tekken || gpt4o) ? R"(\p{N}]+[\r\n/]*)" : R"(\p{N}]+[\r\n]*)";
  regex += R"(|\s*[\r\n]+|\s+(?!\S)|\s+)";
  // The missing GPT-2 pre-tokenizer takes the reference's four successive
  // splits. Gemma4 first normalizes spaces, then isolates only newline runs.
  json += R"(,"pre_tokenizer":{"type":"Sequence","pretokenizers":[)";
  const auto split = [&](std::string_view pattern) {
    json += R"({"type":"Split","pattern":{"Regex":)" + Quote(pattern) +
            R"(},"behavior":"Isolated","invert":false},)";
  };
  if (gemma4 || laguna)
    split(R"([^\n]+|[\n]+)");
  if (minicpm5)
    split(R"(\p{N}{1,3})");
  if (gpt2_default) {
    split(R"([\p{P}\$\+<=>\^~\|]+)");
    split(kGpt2Split);
    split(R"(\p{N}+)");
    split(R"([0-9][0-9][0-9])");
  } else if (mellum2) {
    split(R"(\p{N})");
    split(kGpt2Split);
  } else if (granite || gpt2) {
    split(kGpt2Split);
  } else if (!gemma4 && !hybrid_dna) {
    split(regex);
  }
  constexpr std::string_view kByteLevel =
      R"({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false})";
  if (gemma4)
    json.pop_back();
  else
    json += kByteLevel;
  json += R"(]},"decoder":)";
  if (gemma4 || gpt2_default) {
    json += R"({"type":"Sequence","decoders":[)";
    if (gemma4) {
      json += replacement(kSpaceMarker, " ");
      json += R"(,{"type":"ByteFallback"})";
    } else {
      json += kByteLevel;
    }
    // These are the cleanup passes in the pinned llama.cpp detokenizer.
    json += R"(,{"type":"Fuse"})";
    for (const auto &[from, to] :
         std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {" ?", "?"},
             {" !", "!"},
             {" .", "."},
             {" ,", ","},
             {" ' ", "'"},
             {" 's", "'s"},
             {" 'm", "'m"},
             {" 're", "'re"},
             {" 've", "'ve"}})
      json += ',' + replacement(from, to);
    json += "]}";
  } else if (hybrid_dna) {
    // The marker disambiguates the vocabulary key, with no decoded bytes.
    json += R"({"type":"Sequence","decoders":[)" + replacement(kDnaMarker, "") +
            ',' + std::string(kByteLevel) + "]}";
  } else {
    json += kByteLevel;
  }
  json +=
      R"(,"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":)";
  json += gemma4 ? "true" : "false";
  if (gemma4)
    json += R"(,"gguf_newline_runs":true)";
  if (hybrid_dna)
    json += R"(,"gguf_hybrid_dna":true)";
  json += R"(,"ignore_merges":)" +
          std::string(ignore_merges ? "true" : "false") + R"(,"vocab":{)" +
          vocabulary + R"(},"merges":[)";
  std::unordered_set<std::string> seen_merges;
  seen_merges.reserve(metadata.merges->count());
  std::string encoded_replacement;
  for (unsigned char byte : std::string_view(u8"�"))
    encoded_replacement += ByteAlphabet()[byte];
  bool first_merge = true;
  if (!model::VisitGgufStringArray(
          gguf, *metadata.merges,
          [&](uint64_t, std::string_view merge, std::string *reason) {
            const auto separator = merge.find(' ');
            if (separator == std::string_view::npos || separator == 0 ||
                separator + 1 == merge.size() ||
                merge.find(' ', separator + 1) != std::string_view::npos) {
              *reason = "invalid pair in tokenizer.ggml.merges";
              return false;
            }
            const std::string left(merge.substr(0, separator));
            const std::string right(merge.substr(separator + 1));
            const auto combined = left + right;
            const bool unique = seen_merges.emplace(merge).second;
            if (!ids.count(left) || !ids.count(right) || !ids.count(combined)) {
              // The GGUF can store a raw replacement-character token where
              // the original vocabulary used its byte encoding. Raw matching
              // isolates that character before these merges could consume it.
              if (unique && has_raw_replacement &&
                  combined.find(encoded_replacement) != std::string::npos)
                return true;
              *reason = "unknown token in tokenizer.ggml.merges";
              return false;
            }
            if (!unique) {
              *reason = "duplicate or unknown token in tokenizer.ggml.merges";
              return false;
            }
            if (!first_merge)
              json += ',';
            first_merge = false;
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

bool ExtendTokenizerFromGguf(FILE *gguf, const model::TextMetadata &metadata,
                             std::string *json, std::string *error) {
  // SentencePiece exports can reuse a base tokenizer with the same IDs and
  // append exact-match user pieces without changing its lexical model.
  if (metadata.tokenizer_model != "llama" || !metadata.vocabulary ||
      !metadata.token_types ||
      metadata.token_types->count() != metadata.vocabulary->count() ||
      metadata.vocabulary->count() > (1 << 20) ||
      !metadata.vocabulary_issues.empty() ||
      !metadata.token_type_issues.empty())
    return true;
  iree_tokenizer_t *raw = nullptr;
  // Let the regular materializer handle diagnostics and compatibility rewrites.
  if (!Ok(iree_tokenizer_from_huggingface_json(V(*json),
                                               iree_allocator_system(), &raw),
          nullptr))
    return true;
  NativeTokenizer tokenizer(raw);
  const auto *vocab = iree_tokenizer_vocab(raw);
  const auto count = iree_tokenizer_vocab_capacity(vocab);
  if (!count || count >= metadata.vocabulary->count())
    return true;
  bool user_suffix = true;
  if (!model::VisitGgufInt32Array(
          gguf, *metadata.token_types,
          [&](uint64_t id, int32_t type, std::string *) {
            if (id >= count && type != 4)
              user_suffix = false;
            return true;
          },
          error))
    return false;
  if (!user_suffix)
    return true;

  std::unordered_set<std::string> added;
  std::string suffix;
  bool matching = true;
  if (!model::VisitGgufStringArray(
          gguf, *metadata.vocabulary,
          [&](uint64_t id, std::string_view piece, std::string *) {
            if (!matching)
              return true;
            const auto native_id = iree_tokenizer_vocab_lookup(vocab, V(piece));
            if (id < count) {
              matching = native_id == int32_t(id) &&
                         iree_string_view_equal(iree_tokenizer_vocab_token_text(
                                                    vocab, int32_t(id)),
                                                V(piece));
            } else if (piece.empty() || !iree_unicode_utf8_validate(V(piece)) ||
                       native_id >= 0 || !added.emplace(piece).second) {
              matching = false;
            } else {
              suffix += ',' + AddedToken(id, piece, false);
            }
            return true;
          },
          error))
    return false;
  if (!matching || suffix.empty())
    return true;

  Fields root;
  if (!Ok(iree_json_enumerate_object(iree_string_view_trim(V(*json)), Field,
                                     &root),
          error))
    return false;
  if (const auto at = root.values.find("added_tokens");
      at != root.values.end()) {
    const auto array = iree_string_view_trim(at->second);
    if (array.size < 2 || array.data[0] != '[' ||
        array.data[array.size - 1] != ']')
      return true;
    const auto begin = size_t(array.data - json->data());
    const bool empty =
        iree_string_view_trim(
            iree_make_string_view(array.data + 1, array.size - 2))
            .size == 0;
    json->insert(begin + array.size - 1, empty ? suffix.substr(1) : suffix);
  } else {
    json->insert(json->rfind('}'),
                 R"(,"added_tokens":[)" + suffix.substr(1) + ']');
  }
  return true;
}

void NativeTokenizerDeleter::operator()(iree_tokenizer_t *tokenizer) const {
  iree_tokenizer_free(tokenizer);
}

bool MaterializeTokenizer(std::string_view original, const TokenConventions &c,
                          std::string *derived, std::string *error,
                          NativeTokenizer *validated) {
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
  std::vector<std::pair<View, std::string>> edits;
  if (const auto at = root.values.find("normalizer"); at != root.values.end()) {
    Fields normalizer;
    const auto value = at->second;
    if (Ok(iree_json_enumerate_object(value, Field, &normalizer), nullptr) &&
        normalizer.values.size() == 1 && normalizer.values.count("type") &&
        iree_string_view_equal(normalizer.values.at("type"), IREE_SV("NFKC"))) {
      // Compatibility decomposition followed by canonical composition is NFKC.
      edits.emplace_back(
          value,
          R"({"type":"Sequence","normalizers":[{"type":"NFKD"},{"type":"NFC"}]})");
    }
  }
  const size_t normalizer_edits = edits.size();
  if (const auto at = root.values.find("pre_tokenizer");
      at != root.values.end() &&
      !iree_string_view_equal(at->second, IREE_SV("null")) &&
      !Ok(CompatibleSplit(&edits, 0, at->second), error))
    return false;
  if (edits.size() > normalizer_edits)
    ClearUnreachableUnknown(root, &edits);
  std::string compatible;
  if (!edits.empty()) {
    compatible = original;
    std::sort(edits.begin(), edits.end(), [](const auto &a, const auto &b) {
      return a.first.data > b.first.data;
    });
    for (const auto &[value, replacement] : edits)
      compatible.replace(size_t(value.data - original.data()), value.size,
                         replacement);
    original = compatible;
    root.values.clear();
    if (!Ok(iree_json_enumerate_object(iree_string_view_trim(V(original)),
                                       Field, &root),
            error))
      return false;
  }
  iree_tokenizer_t *raw = nullptr;
  if (!Ok(iree_tokenizer_from_huggingface_json(V(original),
                                               iree_allocator_system(), &raw),
          error))
    return false;
  NativeTokenizer tokenizer(raw);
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
    rows.result.push_back(AddedToken(id, repair->token.piece, repair->special));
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
    tokenizer.reset(check);
  }
  *derived = rows.changed ? std::move(result) : std::move(compatible);
  if (validated)
    *validated = std::move(tokenizer);
  if (error)
    error->clear();
  return true;
}
} // namespace hrx::loom_port
