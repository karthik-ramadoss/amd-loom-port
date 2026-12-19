// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/token_conventions.h"
#include "lib/loom_port/publication_internal.h"
#include "tools/model/text_metadata.h"
#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <sstream>
namespace hrx::loom_port {
namespace {
using internal::DeclaredRole;
using internal::ReadTokenIdentity;
bool Fail(std::string *error, std::string message) {
  if (error)
    *error = std::move(message);
  return false;
}
// Source identities and terminal semantics, without numerical config names.
struct SourceProfile {
  std::vector<std::string> pieces;
  size_t terminal_index;
  size_t eos_index;
  unsigned optional_stops = 0;
  bool require_special_eos = false;
  bool allow_sentence_text_stop = false;
  bool allow_chatml_turn = false;
};
bool SelectSourceProfile(PublicationLayout layout,
                         const model::TextMetadata &text,
                         SourceProfile *profile, std::string *error) {
  const auto *eos = DeclaredRole(text, "tokenizer.ggml.eos_token_id");
  TokenIdentity identity;
  if (!eos || !ReadTokenIdentity(text, *eos, &identity, error))
    return Fail(error, "publication requires declared EOS identity");
  constexpr std::string_view kSentenceEnd = u8"<｜end▁of▁sentence｜>";
  switch (layout) {
  case PublicationLayout::kEos:
    // A single stop is defined by its declared role, not its spelling.
    // ResolveSourceProfile still verifies the unique raw vocabulary identity.
    *profile = {{identity.piece}, 0, 0};
    return true;
  case PublicationLayout::kThreeStops:
    if (identity.piece == "<|return|>") {
      *profile = {{"<|endoftext|>", "<|call|>", "<|return|>"}, 2, 2};
      return true;
    }
    // A declared single sentence EOS occupies all three existing numerical
    // slots. The kernel ORs these comparisons, so aliases add no stop IDs.
    if (identity.piece == "</s>") {
      *profile = {{identity.piece, identity.piece, identity.piece}, 0, 0};
      return true;
    }
    if (identity.piece == "<|eot_id|>") {
      *profile = {
          {"<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"}, 2, 2, 1 << 1};
      return true;
    }
    if (identity.piece == kSentenceEnd) {
      *profile = {{identity.piece, "<|eom_id|>", "<|eot_id|>"},
                  0,
                  0,
                  (1 << 1) | (1 << 2),
                  true};
      return true;
    }
    if (identity.piece == "<|endoftext|>") {
      *profile = {{identity.piece, "<|im_end|>", "<|im_end|>"},
                  1,
                  0,
                  (1 << 1) | (1 << 2),
                  true};
      return true;
    }
    if (identity.piece == "<|im_end|>") {
      // ChatML has text and message stops. Alias the message identity into
      // the spare turn slot without introducing another source stop token.
      *profile = {
          {"<|endoftext|>", "<|im_end|>", "<|im_end|>"}, 1, 1, 0, false, true};
      return true;
    }
    if (identity.piece == "<|endofturn|>") {
      *profile = {{"<|endoftext|>", "<|im_end|>", "<|endofturn|>"}, 1, 2};
      return true;
    }
    break;
  case PublicationLayout::kTextAndTurn:
    if (identity.piece == "</s>" || identity.piece == kSentenceEnd) {
      *profile = {{identity.piece, "<|im_end|>"}, 1, 0, 1 << 1, true};
      return true;
    }
    if (identity.piece == "<|endoftext|>") {
      *profile = {{identity.piece, "<|end|>"}, 1, 0, 0, true, false, true};
      return true;
    }
    if (identity.piece == "<eos>") {
      *profile = {{"<eos>", "<turn|>"}, 1, 0};
      return true;
    }
    if (identity.piece == "<turn|>") {
      *profile = {{"<eos>", "<turn|>"}, 1, 1};
      return true;
    }
    if (identity.piece == "<|end_of_text|>") {
      *profile = {{identity.piece, "<|eot|>"}, 1, 0};
      return true;
    }
    if (identity.piece == u8"〈|EOS|〉") {
      *profile = {{identity.piece, "</assistant>"}, 1, 0};
      return true;
    }
    if (identity.piece == "<|end|>") {
      *profile = {{"<|endoftext|>", "<|end|>"}, 1, 1};
      return true;
    }
    if (identity.piece == "<|im_end|>") {
      const auto *text_stop = text.pre_tokenizer == "deepseek-v3"
                                  ? u8"<｜end▁of▁sentence｜>"
                                  : "<|endoftext|>";
      *profile = {{text_stop, identity.piece},        1, 1, 0, false,
                  text.pre_tokenizer != "deepseek-v3"};
      return true;
    }
    break;
  case PublicationLayout::kEosAndTurn:
    *profile = {{identity.piece, "<end_of_turn>"}, 1, 0};
    return true;
  default:
    return Fail(error, "unsupported numerical publication layout");
  }
  return Fail(
      error,
      "publication disagrees with declared EOS identity for selected layout");
}
bool ResolveSourceProfile(FILE *file, const model::TextMetadata &text,
                          const SourceProfile &profile,
                          PublicationTokenFacts *facts, std::string *error) {
  facts->terminal_index = profile.terminal_index;
  facts->raw_stops.resize(profile.pieces.size());
  std::vector<bool> present(profile.pieces.size());
  std::optional<TokenIdentity> sentence_stop, chatml_turn;
  bool duplicate_chatml_turn = false;
  bool duplicate_sentence_stop = false;
  if (!model::VisitGgufStringArray(
          file, *text.vocabulary,
          [&](uint64_t id, std::string_view piece, std::string *issue) {
            if (profile.allow_chatml_turn && piece == "<|im_end|>") {
              duplicate_chatml_turn |=
                  chatml_turn.has_value() || id > uint64_t(INT32_MAX);
              if (!duplicate_chatml_turn)
                chatml_turn =
                    TokenIdentity{static_cast<int32_t>(id), std::string(piece)};
            }
            if (profile.allow_sentence_text_stop && piece == "</s>") {
              duplicate_sentence_stop |=
                  sentence_stop.has_value() || id > uint64_t(INT32_MAX);
              if (!duplicate_sentence_stop)
                sentence_stop =
                    TokenIdentity{static_cast<int32_t>(id), std::string(piece)};
            }
            for (size_t i = 0; i < profile.pieces.size(); ++i) {
              if (piece != profile.pieces[i])
                continue;
              if (present[i] || id > static_cast<uint64_t>(
                                         std::numeric_limits<int32_t>::max()))
                return Fail(issue,
                            "invalid publication piece " + profile.pieces[i]);
              facts->raw_stops[i] = {static_cast<int32_t>(id),
                                     std::string(piece)};
              present[i] = true;
            }
            return true;
          },
          error))
    return false;
  const bool using_chatml_turn = profile.allow_chatml_turn && !present[1] &&
                                 chatml_turn && !duplicate_chatml_turn;
  if (using_chatml_turn) {
    facts->raw_stops[1] = *chatml_turn;
    present[1] = true;
  }
  // A missing optional source stop aliases the declared EOS in the fixed
  // numerical ABI. Ordinary vocabulary pieces cannot become optional stops.
  const auto is_special = [](int32_t type) { return type == 3 || type == 4; };
  const bool compact_tekken =
      !text.token_types && text.token_type_issues.empty() &&
      text.tokenizer_model == "gpt2" && text.pre_tokenizer == "tekken" &&
      text.merges && !text.merges->count() && text.tekken_special_count;
  std::vector<bool> special(profile.pieces.size(),
                            !text.token_types && !compact_tekken);
  bool sentence_special = false;
  if (compact_tekken) {
    const auto special_count = *text.tekken_special_count;
    for (size_t i = 0; i < profile.pieces.size(); ++i)
      special[i] = present[i] && static_cast<uint64_t>(facts->raw_stops[i].id) <
                                     special_count;
    sentence_special = sentence_stop &&
                       static_cast<uint64_t>(sentence_stop->id) < special_count;
  }
  if ((profile.require_special_eos || (!present[0] && sentence_stop)) &&
      text.token_types &&
      !model::VisitGgufInt32Array(
          file, *text.token_types,
          [&](uint64_t id, int32_t type, std::string *) {
            for (size_t i = 0; i < profile.pieces.size(); ++i)
              if (present[i] &&
                  id == static_cast<uint64_t>(facts->raw_stops[i].id))
                special[i] = is_special(type);
            if (sentence_stop && id == static_cast<uint64_t>(sentence_stop->id))
              sentence_special = is_special(type);
            return true;
          },
          error))
    return false;
  if (profile.require_special_eos &&
      ((!text.token_types && !compact_tekken) || !special[profile.eos_index]))
    return Fail(error, "publication requires a classified special EOS");
  if (using_chatml_turn && (!text.token_types || !special[1]))
    return Fail(error, "publication requires a classified ChatML turn stop");
  // ChatML can use a separate sentence stop without the GPT-style text stop.
  if (!present[0] && sentence_special && !duplicate_sentence_stop) {
    facts->raw_stops[0] = *sentence_stop;
    present[0] = true;
  }
  for (size_t i = 0; i < profile.pieces.size(); ++i) {
    if ((profile.optional_stops & (1u << i)) && present[profile.eos_index] &&
        (!present[i] || (profile.require_special_eos && !special[i]))) {
      facts->raw_stops[i] = facts->raw_stops[profile.eos_index];
      present[i] = true;
    }
    if (!present[i])
      return Fail(error, "publication requires " + profile.pieces[i]);
  }
  const auto *eos = DeclaredRole(text, "tokenizer.ggml.eos_token_id");
  if (!eos ||
      eos->id != static_cast<uint64_t>(facts->raw_stops[profile.eos_index].id))
    return Fail(error, "publication disagrees with declared EOS identity");
  return true;
}

} // namespace

// Compatibility catalog audited against llama.cpp 418fe97b, llama-vocab.cpp
// 3061-3418. Keep every protocol spelling and exception in this translation
// unit.
namespace {
const std::map<std::string, std::vector<std::string>> &Aliases() {
  static const std::map<std::string, std::vector<std::string>> aliases = {
      {"eot",
       {"<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>",
        "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]",
        u8"<｜end▁of▁sentence｜>", "<end_of_utterance>"}},
      {"eom", {"<|eom_id|>"}},
      {"fim_pre",
       {"<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", u8"<｜fim▁begin｜>",
        "<PRE>", u8"▁<PRE>", "<|code_prefix|>", "<|prefix|>",
        "<|plamo:fim_prefix|>"}},
      {"fim_suf",
       {"<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", u8"<｜fim▁hole｜>",
        "<SUF>", u8"▁<SUF>", "<|code_suffix|>", "<|suffix|>",
        "<|plamo:fim_suffix|>"}},
      {"fim_mid",
       {"<|fim_middle|>", "<fim-middle>", "<fim_middle>", u8"<｜fim▁end｜>",
        "<MID>", u8"▁<MID>", "<|code_middle|>", "<|middle|>",
        "<|plamo:fim_middle|>"}},
      {"fim_pad", {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"}},
      {"fim_rep",
       {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"}},
      {"fim_sep", {"<|file_sep|>", "<|plamo:file_separator|>"}},
  };
  return aliases;
}
const std::set<std::string> &EogPieces() {
  static const std::set<std::string> pieces = {"<|eot_id|>",
                                               "<|eot|>",
                                               "<|im_end|>",
                                               "<|end|>",
                                               "<|return|>",
                                               "<|call|>",
                                               "<|flush|>",
                                               "<|calls|>",
                                               "<end_of_turn>",
                                               "<|endoftext|>",
                                               "</s>",
                                               "<|eom_id|>",
                                               "<EOT>",
                                               "_<EOT>",
                                               "[EOT]",
                                               "[EOS]",
                                               "<|end_of_text|>",
                                               "<end_of_utterance>",
                                               "<eos>",
                                               "<turn|>",
                                               "<|tool_response>",
                                               u8"<｜end▁of▁sentence｜>",
                                               "[e~[",
                                               "<|ifm|im_end|>"};
  return pieces;
}
const std::set<std::string> &VisiblePieces() {
  static const std::set<std::string> pieces = {
      "<|channel|>", "<|message|>", "<|start|>", "<|constrain|>",
      "<function",   "</function>", "<param",    "</param>"};
  return pieces;
}
// These intermediate message markers must reach source-owned byte parsers;
// the native service always skips tokenizer-special tokens during decoding.
const std::set<std::string> &MessageFramePieces() {
  static const std::set<std::string> pieces{
      "<|message_user|>",     "<|message_model|>",
      "<|message_system|>",   "<|message_tool|>",
      "<|content_text|>",     "<|content_xml|>",
      "<|content_thinking|>", "<|content_invoke_tool_json|>",
      "<|end_message|>"};
  return pieces;
}
std::string RoleKey(const std::string &name) {
  return "tokenizer.ggml." + name + "_token_id";
}
std::string Quote(std::string_view s) {
  std::string out = "\"";
  const char hex[] = "0123456789abcdef";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c < 32) {
      out += "\\u00";
      out += hex[c >> 4];
      out += hex[c & 15];
    } else
      out += char(c);
  }
  return out + '"';
}
} // namespace
bool ResolveTokenConventions(FILE *file, const model::TextMetadata &text,
                             TokenConventions *out, std::string *error) {
  if (!out || !file || !text.vocabulary)
    return Fail(error, "token conventions require GGUF vocabulary");
  if (!text.token_type_issues.empty())
    return Fail(error, text.token_type_issues[0].source_key + ": " +
                           text.token_type_issues[0].message);
  for (const auto &issue : text.token_issues) {
    bool consumed = issue.source_key == RoleKey("eos") ||
                    issue.source_key == "tokenizer.ggml.pre" ||
                    issue.source_key == "tokenizer.ggml.model";
    for (const auto &[name, aliases] : Aliases())
      consumed |= issue.source_key == RoleKey(name);
    if (consumed)
      return Fail(error, issue.source_key + ": " + issue.message);
  }
  TokenConventions result;
  std::map<uint64_t, int32_t> classified;
  if (text.token_types &&
      !model::VisitGgufInt32Array(
          file, *text.token_types,
          [&](uint64_t id, int32_t type, std::string *issue) {
            if (type < 0 || type > 6)
              return Fail(issue,
                          "tokenizer.ggml.token_type: invalid classification");
            if (type == 3 || type == 5)
              classified[id] = type;
            return true;
          },
          error))
    return false;
  // Serve skips special tokens when decoding chat responses. Keep the tokens
  // that delimit Tekken reasoning and tool calls visible without moving IDs.
  const std::set<std::string> tekken_output =
      text.pre_tokenizer == "tekken" || text.pre_tokenizer == "tekken-num3"
          ? std::set<std::string>{"[THINK]", "[/THINK]", "[TOOL_CALLS]",
                                  "[ARGS]"}
          : std::set<std::string>{};
  std::set<std::string> wanted = EogPieces();
  wanted.insert(tekken_output.begin(), tekken_output.end());
  wanted.insert(VisiblePieces().begin(), VisiblePieces().end());
  wanted.insert(MessageFramePieces().begin(), MessageFramePieces().end());
  wanted.insert({"<|user|>", "<|observation|>", "<|plamo:eos|>",
                 "<rfl:parameter name=\""});
  for (const auto &[name, aliases] : Aliases())
    wanted.insert(aliases.begin(), aliases.end());
  for (const auto &role : text.tokens) {
    TokenIdentity token;
    if (!ReadTokenIdentity(text, role, &token, error))
      return false;
    if (!result.roles.emplace(role.source_key, token).second)
      return Fail(error, "duplicate token role " + role.source_key);
    wanted.insert(token.piece);
  }
  std::map<std::string, TokenIdentity> pieces;
  std::map<int32_t, TokenRepair> repairs;
  if (!model::VisitGgufStringArray(
          file, *text.vocabulary,
          [&](uint64_t id, std::string_view piece, std::string *issue) {
            const auto classification = classified.find(id);
            const bool unused =
                classification != classified.end() &&
                (classification->second == 5 ||
                 piece.find("unused") != std::string_view::npos);
            if (!wanted.count(std::string(piece)) && !unused)
              return true;
            if (id > uint64_t(INT32_MAX))
              return Fail(issue, "convention token ID exceeds I32");
            TokenIdentity token{int32_t(id), std::string(piece)};
            if (!pieces.emplace(token.piece, token).second)
              return Fail(issue,
                          "duplicate convention token piece " + token.piece);
            if (unused)
              repairs[token.id] = {token, true, true, "unused-control"};
            return true;
          },
          error))
    return false;
  result.raw_roles = result.roles;
  auto rule = [&](std::string name) {
    if (std::find(result.rules.begin(), result.rules.end(), name) ==
        result.rules.end())
      result.rules.push_back(std::move(name));
  };
  bool inferred_chatml = false;
  for (const auto &[name, aliases] : Aliases()) {
    const auto key = RoleKey(name);
    if (result.roles.count(key))
      continue;
    std::vector<TokenIdentity> candidates;
    for (const auto &piece : aliases)
      if (pieces.count(piece))
        candidates.push_back(pieces.at(piece));
    // An explicit EOS that names a recognized EOT anchors an otherwise missing
    // EOT role. This preserves existing declared-EOS source profiles.
    auto eos = result.roles.find(RoleKey("eos"));
    if (name == "eot" && eos != result.roles.end() &&
        std::find(aliases.begin(), aliases.end(), eos->second.piece) !=
            aliases.end()) {
      candidates = {eos->second};
      rule("declared-eos-anchors-eot");
    }
    if (name == "eot" && pieces.count("<|end|>") &&
        ((pieces.count("<|return|>") && pieces.count("<|call|>")) ||
         ((pieces.count("<|call|>") || pieces.count("<|calls|>")) &&
          pieces.count("<|flush|>")))) {
      candidates = {pieces.at("<|end|>")};
      rule("message-protocol-eot");
    }
    if (name == "eot" && eos != result.roles.end() &&
        eos->second.piece == "<|endofturn|>" && pieces.count("<|im_end|>")) {
      candidates = {pieces.at("<|im_end|>")};
      rule("chatml-declared-turn-eot");
    }
    if (name == "eot" && eos == result.roles.end() && candidates.size() == 2 &&
        pieces.count("<|im_end|>") && pieces.count("<|endoftext|>") &&
        classified.count(pieces.at("<|im_end|>").id) &&
        classified.at(pieces.at("<|im_end|>").id) == 3 &&
        classified.count(pieces.at("<|endoftext|>").id) &&
        classified.at(pieces.at("<|endoftext|>").id) == 3) {
      // ChatML has separate text and turn stops even without declared roles.
      candidates = {pieces.at("<|im_end|>")};
      inferred_chatml = true;
      rule("chatml-distinct-text-and-turn");
    }
    if (candidates.size() > 1) {
      std::string message = "ambiguous fallback token role " + key + ":";
      for (const auto &c : candidates)
        message += " " + c.piece;
      return Fail(error, message);
    }
    if (candidates.empty())
      continue;
    result.roles.emplace(key, candidates[0]);
    auto &repair = repairs[candidates[0].id];
    if (repair.rule.empty())
      repair = {candidates[0], true, false, "infer-" + name};
    rule("infer-" + name);
  }
  std::map<int32_t, TokenIdentity> stops;
  auto add = [&](const TokenIdentity &t, const std::string &why) {
    stops[t.id] = t;
    rule(why);
  };
  for (const auto &name :
       {"eos", "eot", "eom", "fim_pad", "fim_rep", "fim_sep"}) {
    auto at = result.roles.find(RoleKey(name));
    if (at != result.roles.end())
      add(at->second, "declared-or-inferred-stops");
  }
  for (const auto &[piece, token] : pieces) {
    if (EogPieces().count(piece) ||
        (inferred_chatml && piece == "<|endoftext|>") ||
        (text.pre_tokenizer == "flint" &&
         (piece == "<|user|>" || piece == "<|observation|>"))) {
      const std::string why =
          (piece == "<|user|>" || piece == "<|observation|>")
              ? "flint-role-stops"
              : "known-eog-spelling";
      add(token, why);
      if (!repairs.count(token.id))
        repairs[token.id] = {token, true, false, why};
    }
    if (MessageFramePieces().count(piece)) {
      if (stops.count(token.id) ||
          (repairs.count(token.id) && repairs.at(token.id).unused))
        return Fail(error,
                    "message frame conflicts with stop/unused semantics: " +
                        piece);
      repairs[token.id] = {token, false, false, "visible-message-frame"};
      rule("visible-message-frame");
    }
    if (VisiblePieces().count(piece) || tekken_output.count(piece)) {
      repairs[token.id] = {token, false, false, "visible-protocol-marker"};
      rule("visible-protocol-marker");
    }
  }
  if (text.pre_tokenizer == "soprano")
    rule("soprano-declared-eos");
  auto remove = [&](const std::string &piece, const std::string &why) {
    auto at = pieces.find(piece);
    if (at == pieces.end())
      return;
    stops.erase(at->second.id);
    result.removed_stops.push_back(at->second);
    repairs[at->second.id] = {at->second, false, false, why};
    rule(why);
  };
  if (pieces.count("<|end|>") &&
      ((pieces.count("<|return|>") && pieces.count("<|call|>")) ||
       ((pieces.count("<|call|>") || pieces.count("<|calls|>")) &&
        pieces.count("<|flush|>"))))
    remove("<|end|>", "message-end-is-not-generation-end");
  const auto is_stop = [&](const std::string &piece) {
    auto at = pieces.find(piece);
    return at != pieces.end() && stops.count(at->second.id);
  };
  if (is_stop("<|tool_response>") || is_stop("<|plamo:eos|>") ||
      pieces.count("<rfl:parameter name=\""))
    remove("</s>", "ordinary-sentence-marker");
  for (auto &[id, token] : stops)
    result.stops.push_back(std::move(token));
  if (text.token_types && !model::VisitGgufInt32Array(
                              file, *text.token_types,
                              [&](uint64_t id, int32_t type, std::string *) {
                                auto at = id <= uint64_t(INT32_MAX)
                                              ? repairs.find(int32_t(id))
                                              : repairs.end();
                                if (at != repairs.end())
                                  at->second.raw_type = type;
                                return true;
                              },
                              error))
    return false;
  for (auto &[id, repair] : repairs) {
    rule(repair.rule);
    result.repairs.push_back(std::move(repair));
  }
  if (result.stops.size() > kTokenConventionStopCapacity)
    return Fail(error, "token convention stop capacity exceeded");
  *out = std::move(result);
  if (error)
    error->clear();
  return true;
}
bool ResolvePublicationConventions(FILE *file, PublicationLayout layout,
                                   const model::TextMetadata &text,
                                   PublicationTokenFacts *out,
                                   std::string *error) {
  SourceProfile profile;
  PublicationTokenFacts facts;
  TokenConventions conventions;
  if (!SelectSourceProfile(layout, text, &profile, error) ||
      !ResolveSourceProfile(file, text, profile, &facts, error) ||
      !ResolveTokenConventions(file, text, &conventions, error))
    return false;
  std::map<int32_t, TokenIdentity> stops;
  for (const auto &t : facts.raw_stops)
    stops[t.id] = t;
  for (const auto &t : conventions.stops)
    stops[t.id] = t;
  for (const auto &t : conventions.removed_stops)
    stops.erase(t.id);
  for (const auto &[id, t] : stops)
    facts.effective_stops.push_back(t);
  TokenIdentity terminal;
  if (!ResolveCanonicalTerminal(facts.effective_stops,
                                facts.raw_stops[facts.terminal_index],
                                &terminal, error))
    return false;
  facts.canonical_terminal = terminal;
  if (facts.effective_stops.size() > kTokenConventionStopCapacity)
    return Fail(error, "publication stop capacity exceeded");
  *out = std::move(facts);
  if (error)
    error->clear();
  return true;
}
bool ResolveCanonicalTerminal(const std::vector<TokenIdentity> &stops,
                              const TokenIdentity &preferred,
                              TokenIdentity *out, std::string *error) {
  for (const auto &token : stops)
    if (token.id == preferred.id && token.piece == preferred.piece) {
      *out = token;
      return true;
    }
  for (const auto &piece :
       {"<|return|>", "<|flush|>", "<turn|>", "<|plamo:eos|>"})
    for (const auto &token : stops)
      if (token.piece == piece) {
        *out = token;
        return true;
      }
  return Fail(
      error,
      "canonical terminal is not an effective stop and has no protocol replacement");
}
std::string EmitTokenConventionSource(const std::vector<TokenIdentity> &stops,
                                      int32_t terminal) {
  std::ostringstream s;
  s << "config.def @loom_port.publication.terminal_id = " << terminal
    << " : i32\n";
  s << "config.def @loom_port.publication.stop_count = " << stops.size()
    << " : index\n";
  for (size_t i = 0; i < kTokenConventionStopCapacity; ++i)
    s << "config.def @loom_port.publication.stop_" << i << " = "
      << (i < stops.size() ? stops[i].id : 0) << " : i32\n";
  return s.str();
}
std::string TokenConventionProvenance(const TokenConventions &c) {
  std::ostringstream s;
  s << "{\"catalog\":\"llamacpp-418fe97b-v1\",\"rules\":[";
  bool comma = false;
  for (const auto &rule : c.rules) {
    if (comma)
      s << ',';
    comma = true;
    s << Quote(rule);
  }
  s << "],\"effective_stops\":[";
  comma = false;
  for (const auto &t : c.stops) {
    if (comma)
      s << ',';
    comma = true;
    s << "{\"id\":" << t.id << ",\"piece\":" << Quote(t.piece) << '}';
  }
  s << "],\"raw_roles\":{";
  comma = false;
  for (const auto &[key, t] : c.raw_roles) {
    if (comma)
      s << ',';
    comma = true;
    s << Quote(key) << ":{\"id\":" << t.id << ",\"piece\":" << Quote(t.piece)
      << '}';
  }
  s << "},\"removed_stops\":[";
  comma = false;
  for (const auto &t : c.removed_stops) {
    if (comma)
      s << ',';
    comma = true;
    s << "{\"id\":" << t.id << ",\"piece\":" << Quote(t.piece) << '}';
  }
  s << "],\"canonical_terminal\":";
  if (c.terminal)
    s << "{\"id\":" << c.terminal->id
      << ",\"piece\":" << Quote(c.terminal->piece) << '}';
  else
    s << "null";
  s << ",\"repairs\":[";
  comma = false;
  for (const auto &r : c.repairs) {
    if (comma)
      s << ',';
    comma = true;
    s << "{\"id\":" << r.token.id << ",\"piece\":" << Quote(r.token.piece)
      << ",\"raw_type\":" << r.raw_type
      << ",\"special\":" << (r.special ? "true" : "false")
      << ",\"unused\":" << (r.unused ? "true" : "false")
      << ",\"rule\":" << Quote(r.rule) << '}';
  }
  s << "],\"unused_decode_contract\":\"normal-serve-skip-special\"}\n";
  return s.str();
}
} // namespace hrx::loom_port
