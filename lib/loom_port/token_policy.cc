// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/token_policy.h"
#include "iree/base/internal/json.h"
#include "lib/loom_port/publication_internal.h"
#include "tools/model/text_metadata.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/vocab/vocab.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <set>
#include <utility>
namespace hrx::loom_port {
namespace {
bool Fail(std::string *error, std::string message) {
  if (error)
    *error = std::move(message);
  return false;
}
std::string Hex(std::string_view bytes) {
  const char *digits = "0123456789abcdef";
  std::string result;
  result.reserve(bytes.size() * 2);
  for (unsigned char byte : bytes) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}
bool CheckNative(const iree_tokenizer_t *tokenizer, const TokenIdentity &token,
                 std::string *error, bool visible = false) {
  const auto *vocab = iree_tokenizer_vocab(tokenizer);
  auto piece = iree_make_string_view(token.piece.data(), token.piece.size());
  if (iree_tokenizer_vocab_lookup(vocab, piece) != token.id ||
      !iree_string_view_equal(iree_tokenizer_vocab_token_text(vocab, token.id),
                              piece))
    return Fail(error, "tokenizer identity mismatch for " + token.piece +
                           " at ID " + std::to_string(token.id));
  if (!(iree_tokenizer_vocab_token_attrs(vocab, token.id) &
        IREE_TOKENIZER_TOKEN_ATTR_SPECIAL)) {
    if (!visible)
      return Fail(error,
                  "tokenizer does not recognize special piece " + token.piece);
    int32_t ids[2] = {};
    iree_host_size_t count = 0;
    const auto status = iree_tokenizer_encode(
        tokenizer, piece, 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 2),
        iree_allocator_system(), &count);
    const bool ok =
        iree_status_is_ok(status) && count == 1 && ids[0] == token.id;
    iree_status_ignore(status);
    if (!ok)
      return Fail(error,
                  "tokenizer does not recognize atomic piece " + token.piece);
  }
  return true;
}
// Only explicit, byte-exact non-special added tokens can be framing-only.
// Ordinary model vocabulary entries never acquire this provenance.
bool ReadOrdinaryAddedTokens(std::string_view json,
                             std::map<std::string, int32_t> *out) {
  struct Entries {
    std::map<std::string, int32_t> eligible;
    std::map<std::string, size_t> pieces;
    std::map<int32_t, size_t> ids;
  } entries;
  iree_string_view_t array;
  auto status = iree_json_try_lookup_object_value(
      iree_make_string_view(json.data(), json.size()), IREE_SV("added_tokens"),
      &array);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  if (!array.size)
    return true;
  status = iree_json_enumerate_array(
      array,
      [](void *user, iree_host_size_t,
         iree_string_view_t value) -> iree_status_t {
        auto &entries = *static_cast<Entries *>(user);
        bool unambiguous = true;
        std::set<std::string> keys;
        struct ObjectKeys {
          bool *unambiguous;
          std::set<std::string> *keys;
        } object_keys{&unambiguous, &keys};
        IREE_RETURN_IF_ERROR(iree_json_enumerate_object(
            value,
            [](void *user, iree_string_view_t key,
               iree_string_view_t) -> iree_status_t {
              auto &state = *static_cast<ObjectKeys *>(user);
              if (!state.keys->emplace(key.data, key.size).second)
                *state.unambiguous = false;
              return iree_ok_status();
            },
            &object_keys));
        iree_string_view_t raw_id;
        IREE_RETURN_IF_ERROR(
            iree_json_lookup_object_value(value, IREE_SV("id"), &raw_id));
        int64_t id;
        IREE_RETURN_IF_ERROR(iree_json_parse_int64(raw_id, &id));
        if (id < 0 || id > std::numeric_limits<int32_t>::max())
          return iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
        std::string piece(value.size, '\0');
        iree_host_size_t length;
        IREE_RETURN_IF_ERROR(iree_json_lookup_string(
            value, IREE_SV("content"),
            iree_make_mutable_string_view(piece.data(), piece.size()),
            &length));
        piece.resize(length);
        ++entries.pieces[piece];
        ++entries.ids[static_cast<int32_t>(id)];
        bool eligible = unambiguous;
        for (const char *key :
             {"special", "normalized", "single_word", "lstrip", "rstrip"}) {
          bool flag = true;
          auto flag_status =
              iree_json_lookup_bool(value, iree_make_cstring_view(key), &flag);
          if (!iree_status_is_ok(flag_status)) {
            iree_status_ignore(flag_status);
            eligible = false;
          } else if (flag) {
            eligible = false;
          }
        }
        if (eligible)
          entries.eligible.emplace(piece, static_cast<int32_t>(id));
        return iree_ok_status();
      },
      &entries);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  for (const auto &[piece, id] : entries.eligible)
    if (entries.pieces[piece] == 1 && entries.ids[id] == 1)
      out->emplace(piece, id);
  return true;
}
} // namespace
struct PreparedTokenBindings::Impl {
  NativeTokenizer tokenizer;
  NativeTokenFacts facts;
  std::map<std::string, int32_t> ordinary_added_tokens;
  std::set<int32_t> visible_controls;
  std::map<std::string, TokenIdentity> roles;
  std::map<std::string, std::string> globals;
  std::string globals_json = "{}";
  std::vector<std::string> global_names;
};
PreparedTokenBindings::PreparedTokenBindings()
    : impl_(std::make_unique<Impl>()) {}
PreparedTokenBindings::~PreparedTokenBindings() = default;
PreparedTokenBindings::PreparedTokenBindings(
    PreparedTokenBindings &&) noexcept = default;
PreparedTokenBindings &
PreparedTokenBindings::operator=(PreparedTokenBindings &&) noexcept = default;
const std::map<std::string, std::string> &
PreparedTokenBindings::globals() const {
  return impl_->globals;
}
const std::string &PreparedTokenBindings::globals_json() const {
  return impl_->globals_json;
}
const std::vector<std::string> &PreparedTokenBindings::global_names() const {
  return impl_->global_names;
}
const NativeTokenFacts &PreparedTokenBindings::facts() const {
  return impl_->facts;
}
namespace {
std::string JsonString(std::string_view value) {
  const char *hex = "0123456789abcdef";
  std::string result = "\"";
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      result += '\\';
      result += c;
    } else if (c < 32) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 15];
    } else {
      result += c;
    }
  }
  return result + '"';
}
std::string GlobalRole(std::string_view name) {
  if (name == "bos_token")
    return "tokenizer.ggml.bos_token_id";
  if (name == "eos_token")
    return "tokenizer.ggml.eos_token_id";
  if (name == "pad_token")
    return "tokenizer.ggml.padding_token_id";
  if (name == "unk_token")
    return "tokenizer.ggml.unknown_token_id";
  if (name == "sep_token")
    return "tokenizer.ggml.separator_token_id";
  if (name == "cls_token")
    return "tokenizer.ggml.cls_token_id";
  if (name == "mask_token")
    return "tokenizer.ggml.mask_token_id";
  return {};
}
bool OnlyFrameWhitespace(std::string_view bytes) {
  return bytes.find_first_not_of(" \t\r\n\f\v") == std::string_view::npos;
}
std::optional<size_t> TerminalTail(std::string_view suffix,
                                   std::string_view piece) {
  const auto at = suffix.rfind(piece);
  if (piece.empty() || at == std::string_view::npos ||
      !OnlyFrameWhitespace(suffix.substr(at + piece.size())))
    return std::nullopt;
  return at;
}
} // namespace
bool PrepareTokenBindings(const std::vector<std::string> &external_names,
                          const model::TextMetadata &text,
                          std::string_view tokenizer_json,
                          PreparedTokenBindings *out, std::string *error,
                          const std::vector<TokenIdentity> &visible_controls,
                          NativeTokenizer tokenizer) {
  if (!out)
    return Fail(error, "prepared token bindings output is required");
  PreparedTokenBindings prepared;
  auto &result = *prepared.impl_;
  if (!tokenizer) {
    iree_tokenizer_t *raw = nullptr;
    auto status = iree_tokenizer_from_huggingface_json(
        iree_make_string_view(tokenizer_json.data(), tokenizer_json.size()),
        iree_allocator_system(), &raw);
    if (!iree_status_is_ok(status)) {
      char message[2048] = {};
      iree_host_size_t length = 0;
      if (!iree_status_format(status, sizeof(message), message, &length))
        message[sizeof(message) - 1] = 0;
      iree_status_ignore(status);
      return Fail(error, "native tokenizer JSON: " + std::string(message));
    }
    tokenizer.reset(raw);
  }
  result.tokenizer = std::move(tokenizer);
  if (!ReadOrdinaryAddedTokens(tokenizer_json, &result.ordinary_added_tokens))
    return Fail(error, "invalid tokenizer added-token provenance");
  for (const auto &t : visible_controls)
    result.visible_controls.insert(t.id);
  result.facts = {text.tokenizer_model, text.pre_tokenizer};
  for (const auto &role : text.tokens) {
    TokenIdentity identity;
    if (internal::ReadTokenIdentity(text, role, &identity, nullptr))
      result.roles.emplace(role.source_key, std::move(identity));
  }
  for (const auto &name : external_names) {
    const auto key = GlobalRole(name);
    if (key.empty())
      continue;
    if (std::find(result.global_names.begin(), result.global_names.end(),
                  name) == result.global_names.end())
      result.global_names.push_back(name);
    for (const auto &issue : text.token_issues)
      if (issue.source_key == key)
        return Fail(error, key + ": " + issue.message);
    const auto found = result.roles.find(key);
    if (found == result.roles.end())
      continue;
    if (!CheckNative(result.tokenizer.get(), found->second, error,
                     result.visible_controls.count(found->second.id)))
      return false;
    result.globals.emplace(name, found->second.piece);
  }
  result.globals_json = "{";
  for (const auto &[name, value] : result.globals) {
    if (result.globals_json.size() > 1)
      result.globals_json += ',';
    result.globals_json += JsonString(name) + ':' + JsonString(value);
  }
  result.globals_json += '}';
  *out = std::move(prepared);
  if (error)
    error->clear();
  return true;
}
bool FinalizeTokenPolicy(
    FILE *gguf, const PreparedTokenBindings &prepared,
    const model::TextMetadata &text,
    const std::optional<PublicationTokenFacts> &publication,
    const std::vector<std::string> &frame_suffixes,
    const std::vector<std::string> &required_atomic_markers,
    BoundTokenPolicy *out, std::string *error, bool allow_literal_frame_suffix,
    bool prompt_only) {
  if (!out)
    return Fail(error, "bound token policy output is required");
  if (!prepared.impl_ || !prepared.impl_->tokenizer)
    return Fail(error,
                "native token bindings must be prepared before finalization");
  if (frame_suffixes.empty())
    return Fail(error, "analyzed assistant frame suffix is required");
  if (!gguf || !text.vocabulary)
    return Fail(error, "assistant terminal needs GGUF vocabulary");
  if (!text.vocabulary->count() ||
      text.vocabulary->count() >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
    return Fail(error, "generated text requires bounded GGUF vocabulary");
  const auto *vocab = iree_tokenizer_vocab(prepared.impl_->tokenizer.get());
  std::optional<TokenIdentity> declared_eos;
  const auto resolve_declared_eos = [&]() -> bool {
    // Resolve an unrendered stop from its declared role, never an arbitrary
    // representative of heterogeneous canonical chat closures.
    constexpr auto key = "tokenizer.ggml.eos_token_id";
    for (const auto &issue : text.token_issues)
      if (issue.source_key == key)
        return Fail(error, std::string(key) + ": " + issue.message);
    const model::DeclaredToken *eos = nullptr;
    for (const auto &role : text.tokens)
      if (role.source_key == key) {
        if (eos)
          return Fail(error, "ambiguous declared EOS identity");
        eos = &role;
      }
    TokenIdentity identity;
    if (!eos || eos->id >= text.vocabulary->count() ||
        !internal::ReadTokenIdentity(text, *eos, &identity, error))
      return Fail(error, "assistant framing requires valid declared EOS");
    if (!CheckNative(prepared.impl_->tokenizer.get(), identity, error,
                     prepared.impl_->visible_controls.count(identity.id)))
      return false;
    declared_eos = std::move(identity);
    return true;
  };
  if (std::find(frame_suffixes.begin(), frame_suffixes.end(), "") !=
          frame_suffixes.end() &&
      !resolve_declared_eos())
    return false;
  std::vector<std::optional<TokenIdentity>> terminals(frame_suffixes.size());
  std::vector<size_t> framing_marker_size(frame_suffixes.size(), 0);
  std::map<std::string, TokenIdentity> markers;
  const std::set<std::string> requested(required_atomic_markers.begin(),
                                        required_atomic_markers.end());
  if (!model::VisitGgufStringArray(
          gguf, *text.vocabulary,
          [&](uint64_t id, std::string_view piece, std::string *issue) {
            if (piece.empty())
              return true;
            const bool declared_candidate =
                declared_eos && piece == declared_eos->piece;
            bool terminal_candidate = declared_candidate;
            for (const auto &suffix : frame_suffixes)
              terminal_candidate |= TerminalTail(suffix, piece).has_value();
            if (!terminal_candidate && !requested.count(std::string(piece)))
              return true;
            if (id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
              return Fail(issue, "GGUF marker ID exceeds native token range");
            TokenIdentity identity{static_cast<int32_t>(id),
                                   std::string(piece)};
            if (requested.count(identity.piece)) {
              if (!markers.emplace(identity.piece, identity).second)
                return Fail(issue,
                            "ambiguous GGUF atomic marker " + identity.piece);
              if (!CheckNative(
                      prepared.impl_->tokenizer.get(), identity, issue,
                      prepared.impl_->visible_controls.count(identity.id)))
                return false;
            }
            if (!terminal_candidate)
              return true;
            // Ordinary delimiter tokens are not promoted to native stop tokens.
            const auto native_id = iree_tokenizer_vocab_lookup(
                vocab, iree_make_string_view(piece.data(), piece.size()));
            if (native_id < 0 ||
                (!(iree_tokenizer_vocab_token_attrs(vocab, native_id) &
                   IREE_TOKENIZER_TOKEN_ATTR_SPECIAL) &&
                 !prepared.impl_->visible_controls.count(native_id))) {
              const auto added =
                  prepared.impl_->ordinary_added_tokens.find(identity.piece);
              if (added == prepared.impl_->ordinary_added_tokens.end())
                return true;
              for (size_t i = 0; i < frame_suffixes.size(); ++i) {
                const std::string_view suffix = frame_suffixes[i];
                const auto at = TerminalTail(suffix, piece);
                // Preserve the whole suffix as history framing. Surrounding
                // whitespace does not turn an ordinary added token into a stop.
                if (!at || !OnlyFrameWhitespace(suffix.substr(0, *at)))
                  continue;
                if (added->second != identity.id || native_id != identity.id ||
                    !iree_string_view_equal(
                        iree_tokenizer_vocab_token_text(vocab, identity.id),
                        iree_make_string_view(piece.data(), piece.size())))
                  return Fail(issue,
                              "framing-only tokenizer identity mismatch");
                if (framing_marker_size[i])
                  return Fail(issue, "ambiguous GGUF framing-only marker");
                framing_marker_size[i] = piece.size();
              }
              return true;
            }
            if (!CheckNative(
                    prepared.impl_->tokenizer.get(), identity, issue,
                    prepared.impl_->visible_controls.count(identity.id)))
              return false;
            for (size_t i = 0; i < frame_suffixes.size(); ++i) {
              const auto &suffix = frame_suffixes[i];
              const auto at = suffix.empty() ? (declared_candidate
                                                    ? std::optional<size_t>(0)
                                                    : std::nullopt)
                                             : TerminalTail(suffix, piece);
              if (!at)
                continue;
              auto &selected = terminals[i];
              const auto prior =
                  selected && !suffix.empty()
                      ? TerminalTail(suffix, selected->piece).value()
                      : 0;
              if (selected && prior == *at &&
                  selected->piece.size() == piece.size())
                return Fail(issue, "ambiguous GGUF assistant terminal " +
                                       identity.piece);
              if (!selected || *at < prior ||
                  (*at == prior && selected->piece.size() < piece.size()))
                selected = identity;
            }
            return true;
          },
          error))
    return false;
  for (const auto &marker : requested)
    if (!markers.count(marker))
      return Fail(error, "GGUF missing required atomic marker: " + marker);
  // An empty rendered assistant frame in a chat may imply its declared EOS.
  // A prompt-only renderer has no such frame to match to publication.
  BoundTokenPolicy policy;
  policy.common_frame_terminal = !prompt_only;
  policy.roles = prepared.impl_->roles;
  for (size_t i = 0; i < terminals.size(); ++i) {
    const auto &terminal = terminals[i];
    // A whitespace-only closure belongs to the rendered history. If it
    // contains no special token, keep its bytes and use the runtime stop.
    const auto ordinary_marker_size = framing_marker_size[i];
    const bool exact_ordinary_frame =
        ordinary_marker_size &&
        ordinary_marker_size == frame_suffixes[i].size();
    if (exact_ordinary_frame ||
        (!terminal &&
         (ordinary_marker_size || allow_literal_frame_suffix ||
          (frame_suffixes[i].find_first_of("\r\n") != std::string::npos &&
           OnlyFrameWhitespace(frame_suffixes[i]))))) {
      policy.common_frame_terminal = false;
      continue;
    }
    if (!terminal)
      return Fail(error,
                  "analyzed assistant frame has no native special terminal: " +
                      JsonString(frame_suffixes[i]));
    if (policy.terminal.piece.empty())
      policy.terminal = *terminal;
    else if (policy.terminal.id != terminal->id ||
             policy.terminal.piece != terminal->piece)
      policy.common_frame_terminal = false;
  }
  if (publication) {
    if (publication->raw_stops.empty() ||
        publication->terminal_index >= publication->raw_stops.size())
      return Fail(error, "invalid numerical publication terminal index");
    for (const auto &token : publication->raw_stops)
      if (!CheckNative(prepared.impl_->tokenizer.get(), token, error,
                       prepared.impl_->visible_controls.count(token.id)))
        return false;
    for (const auto &token : publication->effective_stops)
      if (!CheckNative(prepared.impl_->tokenizer.get(), token, error,
                       prepared.impl_->visible_controls.count(token.id)))
        return false;
    const auto &terminal =
        publication->canonical_terminal
            ? *publication->canonical_terminal
            : publication->raw_stops[publication->terminal_index];
    if (policy.common_frame_terminal &&
        (policy.terminal.id != terminal.id ||
         policy.terminal.piece != terminal.piece)) {
      // A source frame may end at another effective stop while numerical
      // publication canonicalizes that stop to the actual GGUF EOS. Preserve
      // both identities and disable frame reuse instead of rewriting either.
      const bool effective_frame_stop = std::any_of(
          publication->effective_stops.begin(),
          publication->effective_stops.end(), [&](const TokenIdentity &stop) {
            return stop.id == policy.terminal.id &&
                   stop.piece == policy.terminal.piece;
          });
      const bool single_raw_stop = std::all_of(
          publication->raw_stops.begin(), publication->raw_stops.end(),
          [&](const TokenIdentity &stop) {
            return stop.id == terminal.id && stop.piece == terminal.piece;
          });
      const bool source_eos_publication =
          single_raw_stop && effective_frame_stop &&
          (declared_eos || resolve_declared_eos()) &&
          declared_eos->id == terminal.id &&
          declared_eos->piece == terminal.piece;
      if (prepared.impl_->visible_controls.count(policy.terminal.id) ||
          source_eos_publication)
        policy.common_frame_terminal = false;
      else
        return Fail(error,
                    "package terminal differs from numerical publication");
    }
    policy.terminal = terminal;
  } else if (!policy.common_frame_terminal) {
    if (!declared_eos && !resolve_declared_eos())
      return false;
    policy.terminal = *declared_eos;
  }
  // Bootstrap still receives a real EOS. Only optional text closure reuse is
  // disabled by the caller when canonical source endings are heterogeneous.
  policy.text_source = EmitTerminalMarkerSource(policy.terminal.piece);
  policy.text_source +=
      "func.def public @loom_port.tokens.vocabulary_size() -> (i64) {\n"
      "  %value = scalar.constant " +
      std::to_string(text.vocabulary->count()) +
      " : i64\n  func.return %value : i64\n}\n";
  *out = std::move(policy);
  if (error)
    error->clear();
  return true;
}
std::string EmitTerminalMarkerSource(std::string_view piece) {
  return "global.rodata.def @loom_port.tokens.terminal = bytes(\"" +
         Hex(piece) +
         "\")\nfunc.def public @loom_port.tokens.terminal_marker() -> (buffer) {\n"
         "  %value = global.load @loom_port.tokens.terminal : buffer\n"
         "  func.return %value : buffer\n}\n";
}
} // namespace hrx::loom_port
