// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/token_conventions.h"
#include "lib/loom_port/chat_policy.h"
#include "lib/text/serve/template_analysis.h"
#include <cstdlib>
#include <cstring>
#include <limits>
#include <filesystem>
#include "lib/loom_port/token_policy.h"
#include "lib/loom_port/tokenizer_materialization.h"
#include "tools/model/text_metadata.h"
#include "tools/model/architectures/qwen4exp.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/tokenizer.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
namespace hrx::loom_port {
namespace {
void N(std::string &b, uint64_t n, int width) {
  for (int i = 0; i < width; ++i)
    b += char(n >> (i * 8));
}
void Str(std::string &b, const std::string &s) {
  N(b, s.size(), 8);
  b += s;
}
struct Fixture {
  std::unique_ptr<FILE, decltype(&fclose)> file{std::tmpfile(), fclose};
  model::TextMetadata text;
  std::string error;
  Fixture(const std::vector<std::string> &pieces, std::string pre = "",
          std::vector<int32_t> types = {}, int eos = -1,
          const std::vector<std::string> &merges = {}, int bos = -1,
          std::string_view tokenizer_model = "gpt2",
          const std::vector<float> &scores = {},
          std::optional<bool> space_prefix = std::nullopt,
          std::optional<bool> add_bos = std::nullopt,
          std::optional<bool> add_eos = std::nullopt,
          bool compact_tekken = false) {
    const bool write_merges = !merges.empty() || compact_tekken;
    const bool has_model = write_merges || !scores.empty();
    std::string b = "GGUF";
    N(b, 3, 4);
    N(b, 0, 8);
    N(b,
      2 + !pre.empty() + !types.empty() + (eos >= 0) + has_model +
          write_merges + (bos >= 0) + !scores.empty() +
          space_prefix.has_value() + add_bos.has_value() + add_eos.has_value(),
      8);
    Str(b, "general.architecture");
    N(b, 8, 4);
    Str(b, "llama");
    Str(b, "tokenizer.ggml.tokens");
    N(b, 9, 4);
    N(b, 8, 4);
    N(b, pieces.size(), 8);
    for (auto &p : pieces)
      Str(b, p);
    if (!pre.empty()) {
      Str(b, "tokenizer.ggml.pre");
      N(b, 8, 4);
      Str(b, pre);
    }
    if (!types.empty()) {
      Str(b, "tokenizer.ggml.token_type");
      N(b, 9, 4);
      N(b, 5, 4);
      N(b, types.size(), 8);
      for (auto t : types)
        N(b, uint32_t(t), 4);
    }
    if (eos >= 0) {
      Str(b, "tokenizer.ggml.eos_token_id");
      N(b, 4, 4);
      N(b, eos, 4);
    }
    if (has_model) {
      Str(b, "tokenizer.ggml.model");
      N(b, 8, 4);
      Str(b, std::string(tokenizer_model));
    }
    if (write_merges) {
      Str(b, "tokenizer.ggml.merges");
      N(b, 9, 4);
      N(b, 8, 4);
      N(b, merges.size(), 8);
      for (const auto &merge : merges)
        Str(b, merge);
    }
    if (bos >= 0) {
      Str(b, "tokenizer.ggml.bos_token_id");
      N(b, 4, 4);
      N(b, bos, 4);
    }
    if (!scores.empty()) {
      Str(b, "tokenizer.ggml.scores");
      N(b, 9, 4);
      N(b, 6, 4);
      N(b, scores.size(), 8);
      for (float score : scores) {
        uint32_t bits = 0;
        std::memcpy(&bits, &score, sizeof(bits));
        N(b, bits, 4);
      }
    }
    for (const auto &[key, value] :
         {std::pair{"tokenizer.ggml.add_space_prefix", space_prefix},
          std::pair{"tokenizer.ggml.add_bos_token", add_bos},
          std::pair{"tokenizer.ggml.add_eos_token", add_eos}}) {
      if (value) {
        Str(b, key);
        N(b, 7, 4);
        N(b, *value, 1);
      }
    }
    while (b.size() % 32)
      b += '\0';
    fwrite(b.data(), 1, b.size(), file.get());
    fflush(file.get());
    rewind(file.get());
    model::GgufCatalog catalog;
    EXPECT_TRUE(model::ReadGgufCatalog(file.get(), &catalog, &error)) << error;
    EXPECT_TRUE(model::ReadTextMetadata(file.get(), catalog, &text, &error))
        << error;
  }
  bool Resolve(TokenConventions *c) {
    return ResolveTokenConventions(file.get(), text, c, &error);
  }
};
bool Has(const std::vector<TokenIdentity> &v, int32_t id) {
  return std::any_of(v.begin(), v.end(), [&](auto &t) { return t.id == id; });
}
const TokenRepair *Repair(const TokenConventions &c, int32_t id) {
  for (auto &r : c.repairs)
    if (r.token.id == id)
      return &r;
  return nullptr;
}
TEST(TokenConventions, DeclaredEosAndOptionalTurnStopsUseVocabularyIds) {
  struct Example {
    PublicationLayout layout;
    std::vector<std::string> pieces;
    std::vector<int32_t> types;
    int eos;
    std::vector<int32_t> slots;
  };
  const auto three = PublicationLayout::kThreeStops;
  const auto two = PublicationLayout::kTextAndTurn;
  const std::vector<Example> examples = {
      {three, {"</s>", "<|im_end|>"}, {3, 3}, 1, {0, 1, 1}},
      {two, {"</s>", "<|im_end|>"}, {3, 3}, 1, {0, 1}},
      {three, {"x", "<|im_end|>", "<|endoftext|>"}, {1, 3, 3}, 2, {2, 1, 1}},
      {three, {"<|im_end|>", "x", "<|endoftext|>"}, {1, 1, 3}, 2, {2, 2, 2}},
      {three, {"x", "<|endoftext|>"}, {1, 3}, 1, {1, 1, 1}},
      {three,
       {u8"<｜end▁of▁sentence｜>", "<|eot_id|>", "<|eom_id|>"},
       {3, 3, 3},
       0,
       {0, 2, 1}},
      {two, {"x", u8"<｜end▁of▁sentence｜>"}, {1, 3}, 1, {1, 1}},
      {two, {"<|im_end|>", "x", "</s>"}, {3, 1, 3}, 2, {2, 0}},
      {two, {"<|im_end|>", "x", "</s>"}, {4, 1, 3}, 0, {2, 0}},
      {two, {"<|end|>", "<|endoftext|>"}, {3, 3}, 1, {1, 0}},
      {two, {"<|im_end|>", "<|endoftext|>"}, {3, 3}, 1, {1, 0}},
  };
  for (const auto &example : examples) {
    SCOPED_TRACE(example.pieces[example.eos]);
    Fixture f(example.pieces, "", example.types, example.eos);
    PublicationTokenFacts facts;
    ASSERT_TRUE(ResolvePublicationConventions(f.file.get(), example.layout,
                                              f.text, &facts, &f.error))
        << f.error;
    std::vector<int32_t> ids;
    for (const auto &stop : facts.raw_stops)
      ids.push_back(stop.id);
    EXPECT_EQ(ids, example.slots);
  }
  const std::vector<Example> malformed = {
      {three, {"x", "<|im_end|>"}, {3, 3}, 0, {}},
      {three, {"<|im_end|>", "<|im_end|>"}, {3, 3}, 0, {}},
      {three, {"</s>", "<|im_end|>"}, {1, 3}, 1, {}},
      {three, {"<|endoftext|>", "<|im_end|>"}, {1, 3}, 0, {}},
      {two, {"x", "<|endoftext|>"}, {1, 3}, 1, {}},
      {two, {"<|im_end|>", "<|endoftext|>"}, {1, 3}, 1, {}},
  };
  for (const auto &example : malformed) {
    SCOPED_TRACE(example.pieces[example.eos]);
    Fixture f(example.pieces, "", example.types, example.eos);
    PublicationTokenFacts facts;
    facts.terminal_index = 42;
    EXPECT_FALSE(ResolvePublicationConventions(f.file.get(), example.layout,
                                               f.text, &facts, &f.error));
    EXPECT_EQ(facts.terminal_index, 42u);
  }
}

TEST(TokenConventions, UnframedChatMlHasDistinctInferredStops) {
  Fixture f({"a", "<|endoftext|>", "<|im_start|>", "<|im_end|>"}, "qwen4",
            {1, 3, 3, 3});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  EXPECT_TRUE(c.raw_roles.empty());
  EXPECT_EQ(c.roles.at("tokenizer.ggml.eot_token_id").id, 3);
  EXPECT_TRUE(Has(c.stops, 1));
  EXPECT_TRUE(Has(c.stops, 3));
  EXPECT_EQ(c.stops.size(), 2u);

  Fixture ordinary({"a", "<|endoftext|>", "<|im_start|>", "<|im_end|>"},
                   "qwen4", {1, 1, 3, 3});
  EXPECT_FALSE(ordinary.Resolve(&c));
  EXPECT_NE(ordinary.error.find("ambiguous fallback token role"),
            std::string::npos);
}

TEST(TokenConventions, Qwen4ExpAllowsAbsentPaddingAndDisabledFramingIds) {
  Fixture f({"a", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "[PAD]"},
            "qwen4", {1, 3, 3, 3, 5});
  model::GgufCatalog catalog;
  ASSERT_TRUE(model::ReadGgufCatalog(f.file.get(), &catalog, &f.error))
      << f.error;
  for (const auto *key :
       {"tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"}) {
    model::MetadataRecord record;
    record.key = key;
    record.source_type = 7;
    record.scalar = false;
    catalog.metadata.push_back(std::move(record));
  }
  model::ModelDescriptor descriptor;
  descriptor.family = "qwen4exp";
  descriptor.vocabulary_size = 5;
  descriptor.qwen4exp.emplace();
  descriptor.qwen4exp->ple_reset_id = 1;
  descriptor.qwen4exp->ple_image_id = 2;
  ASSERT_TRUE(model::ResolveQwen4ExpVocabulary(f.file.get(), catalog,
                                               &descriptor, &f.error))
      << f.error;
  EXPECT_EQ(descriptor.qwen4exp->logical_vocabulary_size, 4u);
  catalog.metadata.back().scalar = true;
  EXPECT_FALSE(model::ResolveQwen4ExpVocabulary(f.file.get(), catalog,
                                                &descriptor, &f.error));
  EXPECT_NE(f.error.find("tokenizer.ggml.eos_token_id"), std::string::npos);
}

std::vector<std::string> ByteVocabulary() {
  std::vector<std::string> pieces;
  unsigned next = 256;
  for (unsigned byte = 0; byte < 256; ++byte) {
    const unsigned codepoint = ((byte >= 33 && byte <= 126) ||
                                (byte >= 161 && byte <= 172) || byte >= 174)
                                   ? byte
                                   : next++;
    if (codepoint < 128)
      pieces.emplace_back(1, char(codepoint));
    else
      pieces.push_back(
          {char(0xc0 | (codepoint >> 6)), char(0x80 | (codepoint & 0x3f))});
  }
  return pieces;
}

TEST(TokenMaterialization, TekkenNum3PreservesControlIdsAndTextBoundaries) {
  auto bytes = ByteVocabulary();
  std::vector<std::string> pieces{"<unk>",
                                  "<s>",
                                  "</s>",
                                  "[INST]",
                                  "[/INST]",
                                  "[AVAILABLE_TOOLS]",
                                  "[/AVAILABLE_TOOLS]",
                                  "[TOOL_RESULTS]",
                                  "[/TOOL_RESULTS]",
                                  "[TOOL_CALLS]",
                                  "[IMG]",
                                  "<pad>",
                                  "[IMG_BREAK]",
                                  "[IMG_END]"};
  const int32_t think = pieces.size();
  pieces.insert(pieces.end(), {"[THINK]", "[/THINK]", "[ARGS]"});
  const int32_t specials = pieces.size();
  pieces.insert(pieces.end(), bytes.begin(), bytes.end());
  const int32_t d12 = pieces.size();
  pieces.insert(pieces.end(), {"12", "123", "23", "234", "34", "345", "45",
                               "456", "56", "567"});
  const auto acute = bytes[0xcc] + bytes[0x81];
  const auto accented_e = "e" + acute;
  const int32_t accented_pair = pieces.size();
  const auto a_tilde = bytes[0xc3] + bytes[0x83];
  const auto c_cedilla = bytes[0xc3] + bytes[0x87];
  const int32_t uppercase = accented_pair + 2;
  pieces.insert(pieces.end(), {accented_e + accented_e, "aB", a_tilde + "O",
                               c_cedilla + a_tilde + "O", bytes[' '] + "a"});
  auto types = std::vector<int32_t>(pieces.size(), 1);
  std::fill_n(types.begin(), specials, 3);
  Fixture f(pieces, "tekken-num3", types, 2,
            {"1 2", "12 3", "2 3", "23 4", "3 4", "34 5", "4 5", "45 6", "5 6",
             "56 7"},
            1);
  std::string json;
  ASSERT_TRUE(ReconstructTokenizer(f.file.get(), f.text, &json, &f.error))
      << f.error;
  TokenConventions conventions;
  ASSERT_TRUE(f.Resolve(&conventions)) << f.error;
  NativeTokenizer tokenizer;
  std::string derived;
  ASSERT_TRUE(
      MaterializeTokenizer(json, conventions, &derived, &f.error, &tokenizer))
      << f.error;
  const auto *raw = tokenizer.get();
  for (const auto &[source, expected] :
       std::vector<std::pair<const char *, std::vector<int32_t>>>{
           {"<unk></s><pad>[IMG_BREAK][IMG_END]", {1, 0, 2, 11, 12, 13}},
           {"1234", {1, specials + '1', d12 + 3}},
           {"12345", {1, d12, d12 + 5}},
           {"123456", {1, d12 + 1, d12 + 7}},
           {"1234567", {1, specials + '1', d12 + 3, d12 + 9}},
           {"e\u0301e\u0301", {1, accented_pair}},
           {"aB", {1, specials + 'a', specials + 'B'}},
           {"ÃO", {1, uppercase}},
           {"ÇÃO", {1, uppercase + 1}},
           {"  \n  aB",
            {1, specials + ' ', specials + ' ', specials + '\n', specials + ' ',
             uppercase + 2, specials + 'B'}}}) {
    SCOPED_TRACE(source);
    int32_t ids[32];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(source),
        IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 32),
        iree_allocator_system(), &count)));
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count), expected);
  }
  const int32_t markers[] = {1, think, think + 1, 9, think + 2, 2};
  char decoded[128];
  iree_host_size_t length = 0;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode(
      raw, iree_tokenizer_make_token_id_list(markers, 6),
      IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
      iree_make_mutable_string_view(decoded, sizeof(decoded)),
      iree_allocator_system(), &length)));
  EXPECT_EQ(std::string_view(decoded, length),
            "[THINK][/THINK][TOOL_CALLS][ARGS]");
}

TEST(TokenMaterialization, CompactTekkenRequiresTokenizerAndTemplateOverrides) {
  Fixture compact(ByteVocabulary(), "tekken", {}, 2, {}, 1, "gpt2", {}, {}, {},
                  {}, true);
  std::string json = "unchanged";
  EXPECT_FALSE(ReconstructTokenizer(compact.file.get(), compact.text, &json,
                                    &compact.error));
  EXPECT_EQ(json, "unchanged");
  EXPECT_NE(compact.error.find("compact Tekken GGUF has no BPE merge table"),
            std::string::npos);
  EXPECT_NE(compact.error.find("--tokenizer"), std::string::npos);
  ChatTemplateSelection selected;
  EXPECT_FALSE(
      SelectChatTemplateSource(compact.text, {}, &selected, &compact.error));
  EXPECT_NE(compact.error.find("--chat-template-file"), std::string::npos);
}

TEST(TokenMaterialization, ReconstructsAuditedBpeProfilesWithStableTokenIds) {
  auto pieces = ByteVocabulary();
  pieces.insert(pieces.end(),
                {"12", "123", "1234", "<bos>", "<eos>", "23", "234"});
  auto types = std::vector<int32_t>(pieces.size(), 1);
  types[259] = types[260] = 3;
  struct Example {
    const char *pre;
    bool bos;
    std::vector<int32_t> digits;
  };
  const std::vector<Example> examples = {
      {"llama-bpe", true, {257, '4'}},
      {"tekken", true, {'1', '2', '3', '4'}},
      {"tekken-num3", true, {'1', 262}},
      {"llama4", false, {257, '4'}},
      {"gpt-4o", false, {257, '4'}},
      {"deepseek-r1-qwen", false, {'1', '2', '3', '4'}},
      {"smaug-bpe", false, {257, '4'}},
      {"minicpm5", false, {257, '4'}},
      {"granite-docling", false, {258}},
  };
  for (const auto &example : examples) {
    SCOPED_TRACE(example.pre);
    Fixture f(pieces, example.pre, types, 260,
              {"1 2", "12 3", "123 4", "2 3", "23 4"}, 259);
    std::string json;
    ASSERT_TRUE(ReconstructTokenizer(f.file.get(), f.text, &json, &f.error))
        << f.error;
    iree_tokenizer_t *raw = nullptr;
    auto status = iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(), &raw);
    ASSERT_TRUE(iree_status_is_ok(status)) << json.substr(0, 1200);
    std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
        raw, iree_tokenizer_free);
    int32_t ids[32];
    iree_host_size_t count = 0;
    const auto source = std::string("1234 <eos>\t") + u8"é";
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(source.c_str()),
        IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 32),
        iree_allocator_system(), &count)));
    auto expected = example.digits;
    if (example.bos)
      expected.insert(expected.begin(), 259);
    expected.insert(expected.end(), {' ', 260, '\t', 0xc3, 0xa9});
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count), expected);
    char output[32];
    iree_host_size_t size = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode(
        raw, iree_tokenizer_make_token_id_list(ids, count),
        IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        iree_make_mutable_string_view(output, sizeof(output)),
        iree_allocator_system(), &size)));
    EXPECT_EQ(std::string(output, size), std::string("1234 \t") + u8"é");

    Fixture malformed(pieces, example.pre, types, 260, {"bad merge"}, 259);
    const auto previous = json;
    EXPECT_FALSE(ReconstructTokenizer(malformed.file.get(), malformed.text,
                                      &json, &malformed.error));
    EXPECT_NE(malformed.error.find("supply --tokenizer"), std::string::npos);
    EXPECT_EQ(json, previous);
  }
  Fixture unknown(pieces, "unknown", types, 260, {"1 2"}, 259);
  std::string json;
  EXPECT_FALSE(ReconstructTokenizer(unknown.file.get(), unknown.text, &json,
                                    &unknown.error));
  EXPECT_NE(unknown.error.find("unsupported tokenizer.ggml.model/pre"),
            std::string::npos);
}

struct TokenizerGolden {
  std::string_view input;
  std::vector<int32_t> ids;
  std::string_view decoded;
};

void ExpectSingleTokenCredit(const iree_tokenizer_t *tokenizer,
                             std::string_view input,
                             const std::vector<int32_t> &expected) {
  const auto allocator = iree_allocator_system();
  iree_host_size_t state_size = 0;
  ASSERT_TRUE(iree_status_is_ok(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size)));
  std::vector<uint8_t> storage(state_size);
  std::vector<uint8_t> transform(
      iree_tokenizer_transform_buffer_recommended_size(input.size()));
  iree_tokenizer_encode_state_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode_state_initialize(
      tokenizer, iree_make_byte_span(storage.data(), storage.size()),
      iree_make_byte_span(transform.data(), transform.size()), {}, 0, allocator,
      &raw)));
  std::unique_ptr<iree_tokenizer_encode_state_t,
                  decltype(&iree_tokenizer_encode_state_deinitialize)>
      state(raw, iree_tokenizer_encode_state_deinitialize);
  std::vector<int32_t> ids;
  int32_t token = -1;
  const auto output =
      iree_tokenizer_make_token_output(&token, nullptr, nullptr, 1);
  while (!input.empty()) {
    iree_host_size_t consumed = 0, produced = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode_state_feed(
        raw, iree_make_string_view(input.data(), input.size()), output,
        &consumed, &produced)));
    ASSERT_TRUE(consumed || produced);
    input.remove_prefix(consumed);
    if (produced)
      ids.push_back(token);
    ASSERT_LE(ids.size(), expected.size());
  }
  do {
    iree_host_size_t produced = 0;
    ASSERT_TRUE(iree_status_is_ok(
        iree_tokenizer_encode_state_finalize(raw, output, &produced)));
    if (produced)
      ids.push_back(token);
    else
      ASSERT_FALSE(iree_tokenizer_encode_state_has_pending(raw));
    ASSERT_LE(ids.size(), expected.size());
  } while (iree_tokenizer_encode_state_has_pending(raw));
  EXPECT_EQ(ids, expected);
}

// CPU llama_tokenize and llama_detokenize at
// dace2471abb49c118f95e6be09b4b8de2c1118b2 on GGUF fixtures with the vocabulary
// and merges declared by each test.
void ExpectTokenizerGoldens(Fixture &fixture,
                            const std::vector<TokenizerGolden> &examples,
                            std::optional<int32_t> bos = std::nullopt,
                            bool check_single_credit = false,
                            bool check_eos = false) {
  std::string json;
  ASSERT_TRUE(ReconstructTokenizer(fixture.file.get(), fixture.text, &json,
                                   &fixture.error))
      << fixture.error;
  iree_tokenizer_t *raw = nullptr;
  const auto status = iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(), &raw);
  ASSERT_TRUE(iree_status_is_ok(status));
  NativeTokenizer tokenizer(raw);
  for (const auto &example : examples) {
    SCOPED_TRACE(example.input);
    if (check_single_credit)
      ExpectSingleTokenCredit(raw, example.input, example.ids);
    for (bool add_special : {false, true}) {
      auto expected_ids = example.ids;
      std::string expected_decoded(example.decoded);
      if (add_special && bos) {
        if (fixture.text.add_space_prefix.value_or(false) &&
            !example.ids.empty())
          expected_decoded.insert(0, " ");
        expected_ids.insert(expected_ids.begin(), *bos);
        expected_decoded.insert(0, "<bos>");
      }
      if (add_special && check_eos) {
        expected_ids.push_back(2);
        expected_decoded += "</s>";
      }
      int32_t ids[64];
      iree_host_size_t count = 0;
      ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
          raw,
          iree_make_string_view(example.input.data(), example.input.size()),
          add_special ? IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS : 0,
          iree_tokenizer_make_token_output(ids, nullptr, nullptr, 64),
          iree_allocator_system(), &count)));
      EXPECT_EQ(std::vector<int32_t>(ids, ids + count), expected_ids);
      char bytes[256];
      iree_host_size_t size = 0;
      ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode(
          raw, iree_tokenizer_make_token_id_list(ids, count), 0,
          iree_make_mutable_string_view(bytes, sizeof(bytes)),
          iree_allocator_system(), &size)));
      EXPECT_EQ(std::string_view(bytes, size), expected_decoded);
    }
  }
}

struct SentencePieceVocabulary {
  std::vector<std::string> pieces = {"<unk>", "<bos>",  "</s>",    "a",
                                     "e",     "ae",     "ea",      u8"▁",
                                     u8"▁▁",  "<tool>", "<unused>"};
  std::vector<int32_t> types = {2, 3, 3, 1, 1, 1, 1, 1, 1, 4, 5};
  std::vector<float> scores = {0, 0, 0, -1, -1, 10, 10, -1, -5, 0, 0};
  static constexpr int32_t kByteBase = 11;

  SentencePieceVocabulary() {
    for (int byte = 0; byte < 256; ++byte) {
      char name[7];
      std::snprintf(name, sizeof(name), "<0x%02X>", byte);
      pieces.emplace_back(name);
      types.push_back(6);
      scores.push_back(0);
    }
  }
};

TEST(TokenMaterialization, ReconstructsSentencePieceWithTiedPriorities) {
  const SentencePieceVocabulary vocab;
  for (const std::string &pre : {std::string{}, std::string{"default"}}) {
    SCOPED_TRACE(pre);
    Fixture fixture(vocab.pieces, pre, vocab.types, 2, {}, 1, "llama",
                    vocab.scores, true, true, true);
    EXPECT_TRUE(fixture.text.IsSentencePieceBpe());
    constexpr int32_t byte = SentencePieceVocabulary::kByteBase;
    ExpectTokenizerGoldens(
        fixture,
        {{"", {}, ""},
         {"aea", {7, 5, 3}, "aea"},
         {"eae", {7, 6, 4}, "eae"},
         {"  a ", {8, 7, 3, 7}, "  a "},
         {u8"▁▁a", {8, 7, 3}, "  a"},
         {"a<tool>e", {7, 3, 9, 7, 4}, "a<tool> e"},
         {u8"🙂",
          {7, byte + 0xf0, byte + 0x9f, byte + 0x99, byte + 0x82},
          u8"🙂"}},
        1, true, true);
  }
}

TEST(TokenMaterialization, SentencePieceCanDisableDummyPrefixAndFraming) {
  const SentencePieceVocabulary vocab;
  Fixture fixture(vocab.pieces, "default", vocab.types, 2, {}, 1, "llama",
                  vocab.scores, false, false, false);
  ExpectTokenizerGoldens(fixture, {{"aea", {5, 3}, "aea"},
                                   {" e", {7, 4}, " e"},
                                   {"<tool>e", {9, 4}, "<tool>e"}});
}

TEST(TokenMaterialization, SentencePieceRejectsBadScoresAndByteAlphabet) {
  SentencePieceVocabulary vocab;
  auto check = [&](const char *expected) {
    Fixture fixture(vocab.pieces, "default", vocab.types, 2, {}, 1, "llama",
                    vocab.scores);
    std::string json = "untouched";
    EXPECT_FALSE(ReconstructTokenizer(fixture.file.get(), fixture.text, &json,
                                      &fixture.error));
    EXPECT_NE(fixture.error.find(expected), std::string::npos) << fixture.error;
    EXPECT_EQ(json, "untouched");
  };
  vocab.scores[3] = std::numeric_limits<float>::quiet_NaN();
  check("nonfinite SentencePiece score");
  vocab.scores[3] = -1;
  vocab.scores.pop_back();
  check("one score per vocabulary ID");
  vocab.types.pop_back();
  vocab.pieces.pop_back();
  check("complete byte fallback alphabet");
}

TEST(TokenMaterialization, ReconstructsLegacyDefaultBpeLikeLlamaCpp) {
  auto pieces = ByteVocabulary();
  pieces.insert(pieces.end(), {"12", "123", "1234", "<eos>", "?!"});
  std::vector<int32_t> types(pieces.size(), 1);
  types[259] = 3;
  Fixture f(pieces, "", types, 259, {"1 2", "12 3", "123 4", "? !"}, 259);
  EXPECT_FALSE(f.text.pre_tokenizer);
  ExpectTokenizerGoldens(
      f,
      {{"1234", {257, '4'}, "1234"},
       {"a1234 123.4", {'a', 257, '4', ' ', 257, '.', '4'}, "a1234 123.4"},
       {"Well?! 1234", {'W', 'e', 'l', 'l', 260, ' ', 257, '4'}, "Well?! 1234"},
       {"We 're . a !",
        {'W', 'e', ' ', '\'', 'r', 'e', ' ', '.', ' ', 'a', ' ', '!'},
        "We're. a!"},
       {u8" \t é", {' ', '\t', ' ', 195, 169}, u8" \t é"},
       {"<eos> 1234", {259, ' ', 257, '4'}, "<eos> 1234"},
       {u8"９８７６",
        {239, 188, 153, 239, 188, 152, 239, 188, 151, 239, 188, 150},
        u8"９８７６"}});
}

TEST(TokenMaterialization, Gpt2SharedEndOfTextUsesTheGgufVocabulary) {
  constexpr int32_t eot = 257;
  auto pieces = ByteVocabulary();
  pieces.insert(pieces.end(), {"ab", "<|endoftext|>"});
  auto types = std::vector<int32_t>(pieces.size(), 1);
  types[eot] = 3;
  Fixture f(pieces, "gpt-2", types, eot, {"a b"}, eot);
  TokenConventions conventions;
  ASSERT_TRUE(f.Resolve(&conventions)) << f.error;
  ASSERT_EQ(conventions.stops.size(), 1u);
  EXPECT_TRUE(Has(conventions.stops, eot));
  std::string json, derived;
  ASSERT_TRUE(ReconstructTokenizer(f.file.get(), f.text, &json, &f.error))
      << f.error;
  NativeTokenizer tokenizer;
  ASSERT_TRUE(
      MaterializeTokenizer(json, conventions, &derived, &f.error, &tokenizer))
      << f.error;
  int32_t ids[8];
  iree_host_size_t count = 0;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
      tokenizer.get(), IREE_SV("ab<|endoftext|>"),
      IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      iree_tokenizer_make_token_output(ids, nullptr, nullptr, 8),
      iree_allocator_system(), &count)));
  EXPECT_EQ(std::vector<int32_t>(ids, ids + count),
            (std::vector<int32_t>{256, eot}));

  // A supplied tokenizer with a different vocabulary must stay rejected.
  auto wrong = pieces;
  wrong[eot] = "<unrelated>";
  Fixture incompatible(wrong, "gpt-2", types, eot, {"a b"}, eot);
  ASSERT_TRUE(ReconstructTokenizer(incompatible.file.get(), incompatible.text,
                                   &json, &incompatible.error))
      << incompatible.error;
  EXPECT_FALSE(MaterializeTokenizer(json, conventions, &derived, &f.error));
  EXPECT_NE(f.error.find("native ID/piece mismatch for <|endoftext|>"),
            std::string::npos);
}

TEST(TokenMaterialization, ReconstructsGemma4RawBpeLikeLlamaCpp) {
  std::vector<std::string> pieces;
  for (unsigned byte = 0; byte < 256; ++byte) {
    char piece[7];
    std::snprintf(piece, sizeof(piece), "<0x%02X>", byte);
    pieces.emplace_back(piece);
  }
  pieces.insert(pieces.end(), {"\n", "\n\n", "\n\n\n", "a", "b", u8"▁", u8"▁a",
                               "ab", u8"é", "<bos>", "<eos>", "<raw>", "\r"});
  std::vector<int32_t> types(pieces.size(), 1);
  std::fill_n(types.begin(), 256, 6);
  types[265] = types[266] = 3;
  types[267] = 4;
  // A newline-only segment can have a vocabulary ID without merge lineage.
  const std::vector<std::string> merges = {"\n\n \n", "a b", u8"▁ a"};
  Fixture f(pieces, "", types, 266, merges, 265, "gemma4");
  f.text.add_bos = false;
  ExpectTokenizerGoldens(
      f,
      {{"a  ab", {259, 261, 261, 263}, "a  ab"},
       {"\n\n", {257}, "\n\n"},
       {"\n\n\n", {258}, "\n\n\n"},
       {"\n\n\n\n", {256, 256, 256, 256}, "\n\n\n\n"},
       {"a\r\n\nb", {259, 268, 257, 260}, "a\r\n\nb"},
       {u8"é𐍈", {264, 240, 144, 141, 136}, u8"é𐍈"},
       {"<bos><raw> a<eos>", {265, 267, 262, 266}, "<bos><raw> a<eos>"},
       {"a .", {259, 261, 46}, "a."},
       {"", {}, ""}},
      265);
  types[255] = 1;
  Fixture malformed(pieces, "", types, 266, merges, 265, "gemma4");
  std::string json = "untouched";
  EXPECT_FALSE(ReconstructTokenizer(malformed.file.get(), malformed.text, &json,
                                    &malformed.error));
  EXPECT_EQ(json, "untouched");
  EXPECT_NE(malformed.error.find("classified byte fallback"),
            std::string::npos);
}

TEST(TokenMaterialization, ReconstructsHybridDnaLikeLlamaCpp) {
  auto pieces = ByteVocabulary();
  pieces.insert(pieces.end(), {"AA", "<eos>", "<dna>", "</dna>", "<oov>"});
  constexpr std::string_view bases = "ACGT";
  for (unsigned index = 0; index < 4096; ++index) {
    std::string piece = "AAAAAA";
    for (unsigned i = 0; i < 6; ++i)
      piece[i] = bases[(index >> (2 * (5 - i))) & 3];
    pieces.push_back(piece + u8"\ue000");
  }
  std::vector<int32_t> types(pieces.size(), 1);
  types[257] = 3;
  Fixture f(pieces, "qwen2", types, 257, {"A A"}, 257, "hybriddna");
  ExpectTokenizerGoldens(
      f,
      {{"AAAAAA", {256, 256, 256}, "AAAAAA"},
       {"A<dna>ACGTACgt</dna>B",
        {'A', 258, 694, 3077, 259, 'B'},
        "A<dna>ACGTACGTAAAA</dna>B"},
       {"<dna></dna>", {258, 259}, "<dna></dna>"},
       {"?<dna>TTTTTANN</dna><dna>a",
        {'?', 258, 4353, 260, 259, 258, 261},
        "?<dna>TTTTTA<oov></dna><dna>AAAAAA"},
       {"ACGTAC</dna>",
        {'A', 'C', 'G', 'T', 'A', 'C', '<', '/', 'd', 'n', 'a', '>'},
        "ACGTAC</dna>"},
       {"<dna> ACGTAC </dna>", {258, 260, 260, 259}, "<dna><oov><oov></dna>"},
       {u8"<dna>αACGTAC</dna>", {258, 260, 517, 259}, "<dna><oov>ACAAAA</dna>"},
       {"<dna>aaa<dna>acgtaa</dna>tail",
        {258, 260, 260, 261, 259, 't', 'a', 'i', 'l'},
        "<dna><oov><oov>AAAAAA</dna>tail"},
       {"<dna>ab</d</dna>", {258, 260, 259}, "<dna><oov></dna>"},
       {"<dna>aaaaaaaaaaaa</dna><eos>",
        {258, 261, 261, 259, 257},
        "<dna>AAAAAAAAAAAA</dna><eos>"}},
      std::nullopt, true);
  pieces.pop_back();
  types.pop_back();
  Fixture malformed(pieces, "qwen2", types, 257, {"A A"}, 257, "hybriddna");
  std::string json = "untouched";
  EXPECT_FALSE(ReconstructTokenizer(malformed.file.get(), malformed.text, &json,
                                    &malformed.error));
  EXPECT_EQ(json, "untouched");
  EXPECT_NE(malformed.error.find("incomplete hybrid DNA"), std::string::npos);
}

TEST(TokenMaterialization, ReconstructsQwen4LikeLlamaCpp) {
  auto pieces = ByteVocabulary();
  const auto byte_piece = [&](std::string_view text) {
    std::string piece;
    for (unsigned char byte : text)
      piece += pieces[byte];
    return piece;
  };
  for (const char *text :
       {u8"a\u0301", "'R", "'RE", "12", " A", "\r\n", "\t\t"})
    pieces.push_back(byte_piece(text));
  pieces.insert(pieces.end(), {"<|im_end|>", "<raw>"});
  for (const char *text : {u8"é", "a ", u8"!\u0301", "\n\n"})
    pieces.push_back(byte_piece(text));
  std::vector<int32_t> types(pieces.size(), 1);
  types[263] = 3;
  types[264] = 4;
  Fixture f(pieces, "qwen4", types, 263, {"1 2", "' R", "'R E"}, 263);
  std::string json;
  ASSERT_TRUE(ReconstructTokenizer(f.file.get(), f.text, &json, &f.error))
      << f.error;
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(), &raw)));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);

  // IDs from CPU llama_tokenize at 74e7f4465, with special-token parsing
  // enabled on the same GGUF. Non-mergeable whole pieces exercise
  // ignore_merges.
  struct Example {
    const char *text;
    std::vector<int32_t> ids;
  };
  const Example cases[] = {
      {u8"a\u0301 é 🙂 中文",
       {256, 32, 195, 169, 32, 240, 159, 153, 130, 32, 228, 184, 173, 230, 150,
        135}},
      {u8"123 ٣𝟠", {49, 50, 51, 32, 217, 163, 240, 157, 159, 160}},
      {"  A\t\t\r\n\n\n", {32, 260, 9, 9, 13, 10, 10, 10}},
      {"we'RE we're I'D it's",
       {119, 101, 258, 32, 119, 101, 39, 114, 101, 32, 73, 39, 68, 32, 105, 116,
        39, 115}},
      {"<raw><|im_end|> A", {264, 263, 260}},
      {u8"!\u0301 a ", {267, 32, 97, 32}},
      {"", {}},
      {"a\n\n", {97, 268}},
      {"a\t\t", {97, 262}},
  };
  for (const auto &example : cases) {
    SCOPED_TRACE(example.text);
    int32_t ids[32];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(example.text),
        IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 32),
        iree_allocator_system(), &count)));
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count), example.ids);
  }
}

TEST(TokenMaterialization, RawReplacementTokenShadowsItsObsoleteByteMerge) {
  auto pieces = ByteVocabulary();
  const auto prefix = pieces[0xef] + pieces[0xbf];
  pieces.insert(pieces.end(), {prefix, u8"�", "<eos>"});
  auto types = std::vector<int32_t>(pieces.size(), 1);
  types[257] = types[258] = 3;
  Fixture f(pieces, "gpt-4o", types, 258,
            {pieces[0xef] + " " + pieces[0xbf], prefix + " " + pieces[0xbd]});
  std::string json;
  ASSERT_TRUE(ReconstructTokenizer(f.file.get(), f.text, &json, &f.error))
      << f.error;
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(json.c_str()), iree_allocator_system(), &raw)));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  int32_t ids[16];
  iree_host_size_t count = 0;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
      raw, IREE_SV("a�b"), 0,
      iree_tokenizer_make_token_output(ids, nullptr, nullptr, 16),
      iree_allocator_system(), &count)));
  // llama.cpp dace2471 matches Phi's raw replacement ID between 'a' and 'b'.
  EXPECT_EQ(std::vector<int32_t>(ids, ids + count),
            (std::vector<int32_t>{'a', 257, 'b'}));
}

TEST(TokenConventions, MessageFramesRemainVisibleAndTerminalStillStops) {
  Fixture f({"a", "<|message_model|>", "<|content_thinking|>",
             "<|content_text|>", "<|end_message|>",
             "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>",
             "unused-control"},
            "", {1, 3, 3, 3, 3, 3, 3, 5}, 6);
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  for (int i = 1; i <= 5; ++i) {
    ASSERT_NE(Repair(c, i), nullptr);
    EXPECT_FALSE(Repair(c, i)->special);
    EXPECT_FALSE(Has(c.stops, i));
  }
  EXPECT_TRUE(Has(c.stops, 6));
  ASSERT_NE(Repair(c, 7), nullptr);
  EXPECT_TRUE(Repair(c, 7)->special);
  for (const bool unused : {false, true}) {
    Fixture conflict(
        {"a", "<|message_model|>", "<|content_model_end_sampling|>"}, "",
        {1, unused ? 5 : 3, 3}, unused ? 2 : 1);
    EXPECT_FALSE(conflict.Resolve(&c));
  }
}

TEST(TokenMaterialization, MessageFrameRepairPreservesIdsAndSkipSpecialDecode) {
  const std::vector<std::string> pieces{"a",
                                        "<|message_model|>",
                                        "<|content_thinking|>",
                                        "<|content_text|>",
                                        "<|end_message|>",
                                        "<|content_model_end_sampling|>",
                                        "unused-control"};
  Fixture f(pieces, "", {1, 3, 3, 3, 3, 3, 5}, 5);
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string original = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (i)
      original += ',';
    original += '"' + pieces[i] + "\":" + std::to_string(i);
  }
  original += R"(},"merges":[]},"added_tokens":[)";
  for (size_t i = 1; i < pieces.size(); ++i) {
    if (i > 1)
      original += ',';
    original +=
        "{\"id\":" + std::to_string(i) + ",\"content\":\"" + pieces[i] +
        R"(","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false})";
  }
  original += "]}";
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(original, c, &derived, &f.error)) << f.error;
  ASSERT_FALSE(derived.empty());
  std::vector<int32_t> expected;
  for (const auto &json : {original, derived}) {
    iree_tokenizer_t *raw = nullptr;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(json.c_str()), iree_allocator_system(), &raw)));
    std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
        raw, iree_tokenizer_free);
    int32_t encoded[64];
    iree_host_size_t count = 0;
    const char *text =
        "a<|message_model|><|content_thinking|>a<|end_message|><|message_model|><|content_text|>a<|end_message|>";
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(text), 0,
        iree_tokenizer_make_token_output(encoded, nullptr, nullptr, 64),
        iree_allocator_system(), &count)));
    const std::vector<int32_t> ids(encoded, encoded + count);
    if (expected.empty())
      expected = ids;
    else
      EXPECT_EQ(ids, expected);
    if (json == derived) {
      for (int32_t frame = 1; frame <= 4; ++frame) {
        const int32_t decode_ids[]{frame, 5, 6};
        char bytes[256];
        iree_host_size_t size = 0;
        ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_decode(
            raw, iree_tokenizer_make_token_id_list(decode_ids, 3),
            IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
            iree_make_mutable_string_view(bytes, sizeof(bytes)),
            iree_allocator_system(), &size)));
        EXPECT_EQ(std::string(bytes, size), pieces[frame]);
      }
    }
  }
}

TEST(TokenConventions, FlintUsesActualIdsAndDoesNotStopAtDeveloperOrThinking) {
  for (const auto &pre : {"flint", "qwen2"}) {
    Fixture f({"a", "<|developer|>", "<|observation|>", "<think>", "<|user|>",
               "<|end_of_text|>"},
              pre, {}, 5);
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_TRUE(Has(c.stops, 5));
    EXPECT_EQ(Has(c.stops, 2), pre == std::string("flint"));
    EXPECT_EQ(Has(c.stops, 4), pre == std::string("flint"));
    EXPECT_FALSE(Has(c.stops, 1));
    EXPECT_FALSE(Has(c.stops, 3));
  }
}
TEST(TokenConventions, AllKnownEndSpellingsAreExactMatches) {
  const std::vector<std::string> names = {"<|eot_id|>",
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
  for (const auto &name : names) {
    Fixture f({"a", name, "prefix" + name});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << name << f.error;
    EXPECT_TRUE(Has(c.stops, 1)) << name;
    EXPECT_FALSE(Has(c.stops, 2)) << name;
  }
}
TEST(TokenConventions, FillInMiddleRolesAreNotAllStops) {
  for (const auto &name :
       {"<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", u8"<｜fim▁begin｜>",
        "<PRE>", u8"▁<PRE>", "<|code_prefix|>", "<|prefix|>",
        "<|plamo:fim_prefix|>"}) {
    Fixture f({"a", name});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_EQ(c.roles.at("tokenizer.ggml.fim_pre_token_id").id, 1);
    EXPECT_FALSE(Has(c.stops, 1));
  }
  Fixture f({"a", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
             "<|fim_repo|>", "<|file_sep|>"});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  EXPECT_FALSE(Has(c.stops, 1));
  EXPECT_FALSE(Has(c.stops, 2));
  for (int id : {3, 4, 5})
    EXPECT_TRUE(Has(c.stops, id));
}
TEST(TokenConventions, RemainingFimAliasesResolveRolesAndStopSemantics) {
  const std::vector<std::pair<std::string, std::vector<std::string>>> groups = {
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
  for (const auto &[role, aliases] : groups)
    for (const auto &alias : aliases) {
      Fixture f({"ordinary", alias});
      TokenConventions c;
      ASSERT_TRUE(f.Resolve(&c)) << alias << f.error;
      EXPECT_EQ(c.roles.at("tokenizer.ggml." + role + "_token_id").id, 1);
      EXPECT_EQ(Has(c.stops, 1),
                role == "fim_pad" || role == "fim_rep" || role == "fim_sep");
    }
}
TEST(TokenConventions, ClassificationVisitorRestoresPositionOnCallbackFailure) {
  Fixture f({"a", "unused"}, "", {1, 3});
  ASSERT_TRUE(f.text.token_types);
  ASSERT_EQ(fseek(f.file.get(), 1, SEEK_SET), 0);
  const auto before = ftell(f.file.get());
  size_t seen = 0;
  EXPECT_TRUE(model::VisitGgufInt32Array(
      f.file.get(), *f.text.token_types,
      [&](uint64_t id, int32_t value, std::string *) {
        EXPECT_EQ(value, id ? 3 : 1);
        ++seen;
        return true;
      },
      &f.error));
  EXPECT_EQ(seen, 2u);
  EXPECT_EQ(ftell(f.file.get()), before);
  EXPECT_FALSE(model::VisitGgufInt32Array(
      f.file.get(), *f.text.token_types,
      [](uint64_t, int32_t, std::string *e) {
        *e = "visitor-error";
        return false;
      },
      &f.error));
  EXPECT_EQ(ftell(f.file.get()), before);
  EXPECT_NE(f.error.find("visitor-error"), std::string::npos);
}
TEST(TokenConventions, ClassificationUnsignedArrayIsNotSilentlyAccepted) {
  Fixture f({"a", "unused"}, "", {1, 3});
  ASSERT_TRUE(f.text.token_types);
  auto position = f.text.token_types->begin() - 12;
  ASSERT_EQ(fseek(f.file.get(), position, SEEK_SET), 0);
  const unsigned char unsigned_type[4] = {4, 0, 0, 0};
  ASSERT_EQ(fwrite(unsigned_type, 1, 4, f.file.get()), 4u);
  fflush(f.file.get());
  rewind(f.file.get());
  model::GgufCatalog catalog;
  model::TextMetadata text;
  ASSERT_TRUE(model::ReadGgufCatalog(f.file.get(), &catalog, &f.error))
      << f.error;
  ASSERT_TRUE(model::ReadTextMetadata(f.file.get(), catalog, &text, &f.error))
      << f.error;
  ASSERT_FALSE(text.token_type_issues.empty());
  TokenConventions c;
  EXPECT_FALSE(ResolveTokenConventions(f.file.get(), text, &c, &f.error));
}
TEST(TokenConventions, AmbiguousMissingRolesFailWithoutChangingOutput) {
  Fixture f({"a", "<PRE>", "<|fim_prefix|>"});
  TokenConventions c;
  c.rules = {"prior"};
  EXPECT_FALSE(f.Resolve(&c));
  EXPECT_NE(f.error.find("ambiguous"), std::string::npos);
  EXPECT_EQ(c.rules, std::vector<std::string>{"prior"});
}
TEST(TokenConventions, UnusedRequiresActualSourceClassification) {
  Fixture f({"unused-text", "unused-control", "reserved", "[UNK]"}, "",
            {1, 3, 5, 2});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  EXPECT_EQ(Repair(c, 0), nullptr);
  ASSERT_NE(Repair(c, 1), nullptr);
  EXPECT_TRUE(Repair(c, 1)->unused);
  ASSERT_NE(Repair(c, 2), nullptr);
  EXPECT_TRUE(Repair(c, 2)->unused);
  EXPECT_FALSE(Has(c.stops, 1));
  Fixture absent({"unused-control"});
  ASSERT_TRUE(absent.Resolve(&c));
  EXPECT_TRUE(c.repairs.empty());
}
TEST(TokenConventions, ClassificationErrorsAreBoundedAndTransactional) {
  for (auto types : {std::vector<int32_t>{1}, std::vector<int32_t>{1, 3, 4},
                     std::vector<int32_t>{1, 99}}) {
    Fixture f({"a", "unused"}, "", types);
    TokenConventions c;
    c.rules = {"prior"};
    auto saved = ftell(f.file.get());
    EXPECT_FALSE(f.Resolve(&c));
    EXPECT_EQ(ftell(f.file.get()), saved);
    EXPECT_EQ(c.rules, std::vector<std::string>{"prior"});
  }
}
TEST(TokenConventions, NegativeRulesRunAfterDeclaredStops) {
  for (const auto &third : {"<|return|>", "<|flush|>"}) {
    Fixture f({"a", "<|end|>", "<|call|>", third}, "", {}, 1);
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_FALSE(Has(c.stops, 1));
    EXPECT_TRUE(Has(c.removed_stops, 1));
    ASSERT_NE(Repair(c, 1), nullptr);
    EXPECT_FALSE(Repair(c, 1)->special);
  }
  Fixture ordinary({"a", "<|end|>"}, "", {}, 1);
  TokenConventions c;
  ASSERT_TRUE(ordinary.Resolve(&c));
  EXPECT_TRUE(Has(c.stops, 1));
}
TEST(TokenConventions, OrdinarySentenceAndVisibleProtocolMarkers) {
  for (const auto &marker :
       {"<|tool_response>", "<|plamo:eos|>", "<rfl:parameter name=\""}) {
    Fixture f({"a", "</s>", marker}, "", {},
              std::string(marker) == "<|plamo:eos|>" ? 2 : 1);
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    EXPECT_FALSE(Has(c.stops, 1));
    ASSERT_NE(Repair(c, 1), nullptr);
    EXPECT_FALSE(Repair(c, 1)->special);
  }
  Fixture ordinary_plamo({"a", "</s>", "<|plamo:eos|>"}, "", {}, 1);
  TokenConventions ordinary;
  ASSERT_TRUE(ordinary_plamo.Resolve(&ordinary));
  EXPECT_TRUE(Has(ordinary.stops, 1));
  for (const auto &marker :
       {"<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"}) {
    Fixture f({"a", marker});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c));
    ASSERT_NE(Repair(c, 1), nullptr);
    EXPECT_FALSE(Repair(c, 1)->special);
    EXPECT_FALSE(Has(c.stops, 1));
  }
}
const char json[] =
    R"({"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"<|message|>":1,"<|user|>":2,"unused-control":3},"merges":[]},"added_tokens":[{"id":1,"content":"<|message|>","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false}]})";
TEST(TokenMaterialization,
     SerializedOrdinaryJsonControlsActualEncodingAndDecode) {
  Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
            {1, 3, 3, 3});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string out;
  ASSERT_TRUE(MaterializeTokenizer(json, c, &out, &f.error)) << f.error;
  ASSERT_FALSE(out.empty());
  std::string twice;
  ASSERT_TRUE(MaterializeTokenizer(out, c, &twice, &f.error)) << f.error;
  EXPECT_TRUE(twice.empty());
  iree_tokenizer_t *raw = nullptr;
  auto status = iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(out.c_str()), iree_allocator_system(), &raw);
  ASSERT_TRUE(iree_status_is_ok(status));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tok(
      raw, iree_tokenizer_free);
  int32_t encoded[4] = {};
  iree_host_size_t count = 0;
  status = iree_tokenizer_encode(
      raw, IREE_SV("<|message|>"), 0,
      iree_tokenizer_make_token_output(encoded, nullptr, nullptr, 4),
      iree_allocator_system(), &count);
  ASSERT_TRUE(iree_status_is_ok(status));
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(encoded[0], 1);
  int32_t ids[] = {1, 2, 3, 0};
  char bytes[128] = {};
  iree_host_size_t size = 0;
  status =
      iree_tokenizer_decode(raw, iree_tokenizer_make_token_id_list(ids, 4),
                            IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
                            iree_make_mutable_string_view(bytes, sizeof(bytes)),
                            iree_allocator_system(), &size);
  ASSERT_TRUE(iree_status_is_ok(status));
  EXPECT_EQ(std::string(bytes, size), "<|message|> a");
}
TEST(TokenMaterialization, XmlAttributeFramingSurvivesSkipSpecialDecode) {
  const std::vector<std::string> pieces = {"a",           "</s>",   "<function",
                                           "</function>", "<param", "</param>"};
  Fixture f(pieces, "", {1, 3, 3, 3, 3, 3}, 1);
  TokenConventions conventions;
  ASSERT_TRUE(f.Resolve(&conventions)) << f.error;
  ASSERT_TRUE(Has(conventions.stops, 1));
  for (int id = 2; id != 6; ++id) {
    ASSERT_NE(Repair(conventions, id), nullptr);
    EXPECT_FALSE(Repair(conventions, id)->special);
    EXPECT_FALSE(Has(conventions.stops, id));
  }
  std::string original = R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
  for (size_t id = 0; id < pieces.size(); ++id) {
    if (id)
      original += ',';
    original += '"' + pieces[id] + "\":" + std::to_string(id);
  }
  original += R"(},"merges":[]},"added_tokens":[)";
  for (size_t id = 1; id < pieces.size(); ++id) {
    if (id != 1)
      original += ',';
    original +=
        "{\"id\":" + std::to_string(id) + ",\"content\":\"" + pieces[id] +
        "\",\"special\":true,\"normalized\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":false}";
  }
  original += "]}";
  std::string derived;
  NativeTokenizer tokenizer;
  ASSERT_TRUE(MaterializeTokenizer(original, conventions, &derived, &f.error,
                                   &tokenizer))
      << f.error;
  ASSERT_FALSE(derived.empty());
  ASSERT_NE(tokenizer, nullptr);
  for (int32_t id = 1; id != 6; ++id) {
    char buffer[128] = {};
    iree_host_size_t length = 0;
    auto status = iree_tokenizer_decode(
        tokenizer.get(), iree_tokenizer_make_token_id_list(&id, 1),
        IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
        iree_make_mutable_string_view(buffer, sizeof(buffer)),
        iree_allocator_system(), &length);
    ASSERT_TRUE(iree_status_is_ok(status));
    EXPECT_EQ(std::string(buffer, length), id == 1 ? "" : pieces[id]);
  }
}
TEST(TokenMaterialization, IdentityNormalizationPreservesAddedTokenMatching) {
  for (const std::string root :
       {"", "\"normalizer\":null,",
        R"("normalizer":{"type":"Sequence","normalizers":[ ]},)"}) {
    SCOPED_TRACE(root);
    Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
              {1, 3, 3, 3});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    ASSERT_NE(Repair(c, 1), nullptr);
    c.repairs = {*Repair(c, 1)};
    std::string original = json;
    original.insert(1, root);
    const auto normalized = original.find("\"normalized\":false");
    ASSERT_NE(normalized, std::string::npos);
    original.replace(normalized, std::string("\"normalized\":false").size(),
                     "\"normalized\":true");
    std::string derived;
    ASSERT_TRUE(MaterializeTokenizer(original, c, &derived, &f.error))
        << f.error;
    std::string expected = original;
    expected.replace(expected.find("\"special\":true"),
                     std::string("\"special\":true").size(),
                     "\"special\":false");
    EXPECT_EQ(derived, expected);
    std::vector<int32_t> baseline;
    for (const auto &source : {original, derived}) {
      iree_tokenizer_t *raw = nullptr;
      auto status = iree_tokenizer_from_huggingface_json(
          iree_make_cstring_view(source.c_str()), iree_allocator_system(),
          &raw);
      ASSERT_TRUE(iree_status_is_ok(status));
      std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tok(
          raw, iree_tokenizer_free);
      int32_t encoded[32] = {};
      iree_host_size_t count = 0;
      status = iree_tokenizer_encode(
          raw, IREE_SV("a<|message|>a<|message|>"), 0,
          iree_tokenizer_make_token_output(encoded, nullptr, nullptr, 32),
          iree_allocator_system(), &count);
      ASSERT_TRUE(iree_status_is_ok(status));
      std::vector<int32_t> ids(encoded, encoded + count);
      EXPECT_EQ(ids, (std::vector<int32_t>{0, 1, 0, 1}));
      if (baseline.empty())
        baseline = ids;
      else
        EXPECT_EQ(ids, baseline);
    }
    std::string twice = "prior";
    ASSERT_TRUE(MaterializeTokenizer(derived, c, &twice, &f.error)) << f.error;
    EXPECT_TRUE(twice.empty());
  }
}
TEST(TokenMaterialization, CompatibilityDecompositionThenComposition) {
  const std::string original =
      R"({"normalizer":{"type":"NFKC"},"model":{"type":"BPE","vocab":{"Å":0,"f":1,"i":2},"merges":[]}})";
  std::string derived, error;
  ASSERT_TRUE(MaterializeTokenizer(original, {}, &derived, &error)) << error;
  ASSERT_FALSE(derived.empty());
  std::string repeated = "prior";
  ASSERT_TRUE(MaterializeTokenizer(derived, {}, &repeated, &error)) << error;
  EXPECT_TRUE(repeated.empty());
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(derived.c_str()), iree_allocator_system(), &raw)));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  for (const char *value : {u8"Ａ\u030Aﬁ", u8"Åfi"}) {
    int32_t ids[16] = {};
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(value), 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 16),
        iree_allocator_system(), &count)));
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count),
              (std::vector<int32_t>{0, 1, 2}));
  }
}

TEST(TokenMaterialization, NormalizedAddedTokensStillRejectRealNormalizers) {
  for (const std::string normalizer :
       {R"({"type":"Lowercase"})",
        R"({"type":"Sequence","normalizers":[{"type":"Lowercase"}]})"}) {
    SCOPED_TRACE(normalizer);
    Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
              {1, 3, 3, 3});
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    std::string original = json;
    original.insert(1, "\"normalizer\":" + normalizer + ",");
    const auto at = original.find("\"normalized\":false");
    original.replace(at, std::string("\"normalized\":false").size(),
                     "\"normalized\":true");
    std::string out = "prior";
    EXPECT_FALSE(MaterializeTokenizer(original, c, &out, &f.error));
    EXPECT_EQ(out, "prior");
    EXPECT_NE(f.error.find("exact unnormalized"), std::string::npos);
  }
}
TEST(TokenMaterialization, IdentityNormalizationDoesNotPermitSingleWord) {
  Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
            {1, 3, 3, 3});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string original = json;
  original.insert(1, "\"normalizer\":null,");
  const std::string field = "\"single_word\":";
  original.replace(original.find(field + "false"), field.size() + 5,
                   field + "true");
  std::string out = "prior";
  EXPECT_FALSE(MaterializeTokenizer(original, c, &out, &f.error));
  EXPECT_EQ(out, "prior");
}

TEST(TokenMaterialization, RawAddedTokenKeepsWhitespaceStrippingDuringRepair) {
  Fixture f({"a", "<|message|>", "<|user|>", "unused-control"}, "flint",
            {1, 3, 3, 3});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  ASSERT_NE(Repair(c, 1), nullptr);
  c.repairs = {*Repair(c, 1)};
  std::string original = json;
  original.insert(original.find(R"("a":0)"), R"(" ":4,)");
  const std::string flag = "\"rstrip\":false";
  original.replace(original.find(flag), flag.size(), "\"rstrip\":true");
  const std::string left = "\"lstrip\":false";
  original.replace(original.find(left), left.size(), "\"lstrip\":true");
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(original, c, &derived, &f.error)) << f.error;
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(derived.c_str()), iree_allocator_system(), &raw)));
  std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)> tokenizer(
      raw, iree_tokenizer_free);
  int32_t ids[16];
  iree_host_size_t count = 0;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
      raw, IREE_SV("a \t<|message|> \n\ta"), 0,
      iree_tokenizer_make_token_output(ids, nullptr, nullptr, 16),
      iree_allocator_system(), &count)));
  EXPECT_NE(derived.find("\"lstrip\":true"), std::string::npos);
  EXPECT_NE(derived.find("\"rstrip\":true"), std::string::npos);
  EXPECT_EQ(std::vector<int32_t>(ids, ids + count),
            (std::vector<int32_t>{0, 1, 0}));
}
TEST(TokenMaterialization, CoalescesOnlyIdenticalAddedRows) {
  const std::string row =
      R"({"id":1,"content":"<raw>","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false})";
  const std::string base =
      R"({"model":{"type":"BPE","vocab":{"a":0,"<raw>":1},"merges":[]},"added_tokens":[)";
  std::string out, error;
  ASSERT_TRUE(
      MaterializeTokenizer(base + row + ',' + row + "]}", {}, &out, &error))
      << error;
  EXPECT_EQ(out, base + row + "]}");
  const auto changed = std::string(row).replace(row.find("true"), 4, "false");
  EXPECT_FALSE(MaterializeTokenizer(base + row + ',' + changed + "]}", {}, &out,
                                    &error));
  EXPECT_NE(error.find("duplicate added-token identity"), std::string::npos);
}

TEST(TokenMaterialization, ExtendsOnlyMatchingUserDefinedSuffix) {
  const std::string base =
      R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
  for (const auto &[prefix, type, extends] :
       std::vector<std::tuple<std::string, int32_t, bool>>{
           {"b", 4, true}, {"c", 4, false}, {"b", 1, false}}) {
    Fixture f({"a", prefix, "<user>", "<|im_end|>"}, "", {1, 1, type, 4}, 3);
    f.text.tokenizer_model = "llama";
    std::string input = base;
    ASSERT_TRUE(ExtendTokenizerFromGguf(f.file.get(), f.text, &input, &f.error))
        << f.error;
    EXPECT_EQ(input != base, extends);
    if (!extends)
      continue;
    TokenConventions c;
    ASSERT_TRUE(f.Resolve(&c)) << f.error;
    NativeTokenizer tokenizer;
    std::string derived;
    ASSERT_TRUE(MaterializeTokenizer(input, c, &derived, &f.error, &tokenizer))
        << f.error;
    int32_t ids[8];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        tokenizer.get(), IREE_SV("a<user>b<|im_end|>"), 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 8),
        iree_allocator_system(), &count)));
    EXPECT_EQ((std::vector<int32_t>{0, 2, 1, 3}),
              std::vector<int32_t>(ids, ids + count));
  }
}

TEST(TokenMaterialization, PreservesLagunaNewlineSplitLookahead) {
  const std::string original =
      R"json({"model":{"type":"BPE","vocab":{"a":0,"b":1,"\r":2,"\n":3,"\r\n":4,"\r\n\r\n":5,"\n\n":6},"merges":[["\r","\n"],["\r\n","\r\n"],["\n","\n"]]},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?:\\r?\\n)+(?!\\r?\\n)"},"behavior":"MergedWithNext","invert":false}]}})json";
  std::string derived, error;
  NativeTokenizer tokenizer;
  ASSERT_TRUE(MaterializeTokenizer(original, {}, &derived, &error, &tokenizer))
      << error;
  EXPECT_TRUE(derived.empty());
  const std::vector<std::pair<const char *, std::vector<int32_t>>> cases = {
      {"a\r\n\nb", {0, 4, 3, 1}},
      {"a\r\n\r\nb", {0, 5, 1}},
      {"a\n\nb", {0, 6, 1}},
      {"a\n\rb", {0, 3, 2, 1}},
  };
  for (const auto &[input, expected] : cases) {
    int32_t ids[8];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        tokenizer.get(), iree_make_cstring_view(input), 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 8),
        iree_allocator_system(), &count)));
    EXPECT_EQ(expected, std::vector<int32_t>(ids, ids + count));
  }
}

TEST(TokenMaterialization, SupportsAddedTokensAcrossManyBytePrefixes) {
  std::vector<std::string> prefixes;
  for (char c = '!'; c <= '~'; ++c)
    prefixes.emplace_back(1, c);
  prefixes.insert(prefixes.end(), {"é", "Ω", "中", "🙂"});
  ASSERT_EQ(prefixes.size(), 98u);

  for (bool normalized : {false, true}) {
    SCOPED_TRACE(normalized);
    std::string original =
        R"({"normalizer":{"type":"NFC"},"model":{"type":"BPE","vocab":{" ":0)";
    std::string added;
    for (size_t i = 0; i < prefixes.size(); ++i) {
      const auto &prefix = prefixes[i];
      const std::string escaped =
          prefix == "\"" || prefix == "\\" ? "\\" + prefix : prefix;
      const std::string piece = "\"" + escaped + "x\"";
      const std::string id = std::to_string(i + 1);
      original += "," + piece + ":" + id;
      if (i)
        added += ',';
      added +=
          R"({"id":)" + id + R"(,"content":)" + piece +
          R"(,"single_word":false,"lstrip":false,"rstrip":false,"normalized":)" +
          (normalized ? "true" : "false") + R"(,"special":)" +
          (i % 2 == 0 ? "true}" : "false}");
    }
    original += R"(},"merges":[]},"added_tokens":[)" + added + "]}";
    std::string derived, error;
    NativeTokenizer tokenizer;
    ASSERT_TRUE(
        MaterializeTokenizer(original, {}, &derived, &error, &tokenizer))
        << error;
    EXPECT_TRUE(derived.empty());
    for (size_t i = 0; i < prefixes.size(); ++i) {
      const std::string prompt = " " + prefixes[i] + "x ";
      SCOPED_TRACE(prompt);
      int32_t ids[4];
      iree_host_size_t count = 0;
      ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
          tokenizer.get(), iree_make_string_view(prompt.data(), prompt.size()),
          0, iree_tokenizer_make_token_output(ids, nullptr, nullptr, 4),
          iree_allocator_system(), &count)));
      EXPECT_EQ((std::vector<int32_t>{0, static_cast<int32_t>(i + 1), 0}),
                std::vector<int32_t>(ids, ids + count));
    }
  }
}

TEST(TokenMaterialization, DanglingByteBpeUnknownRequiresCompleteAlphabet) {
  const auto alphabet = ByteVocabulary();
  for (size_t size : {alphabet.size(), alphabet.size() - 1}) {
    std::string original =
        R"({"model":{"type":"BPE","unk_token":"[UNK]","vocab":{)";
    for (size_t id = 0; id < size; ++id) {
      if (id)
        original += ',';
      original += '"';
      for (char byte : alphabet[id]) {
        if (byte == '"' || byte == '\\')
          original += '\\';
        original += byte;
      }
      original += "\":" + std::to_string(id);
    }
    original +=
        R"json(},"merges":[]},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?:\\r?\\n)+(?!\\r?\\n)"},"behavior":"MergedWithNext","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}})json";
    std::string derived, error;
    if (size == alphabet.size()) {
      ASSERT_TRUE(MaterializeTokenizer(original, {}, &derived, &error))
          << error;
      EXPECT_TRUE(derived.empty());
    } else {
      EXPECT_FALSE(MaterializeTokenizer(original, {}, &derived, &error));
      EXPECT_NE(
          error.find(
              "model vocabulary lacks unk_token '[UNK]' and the ByteLevel spelling"),
          std::string::npos);
    }
  }
}

TEST(TokenMaterialization, AbsentUnusedModelPaddingDoesNotInventVocabulary) {
  Fixture f({"a", "<|message|>", "<|user|>", "unused-control", "unused-tail"},
            "flint", {1, 3, 3, 3, 5});
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string out;
  ASSERT_TRUE(MaterializeTokenizer(json, c, &out, &f.error)) << f.error;
  EXPECT_EQ(out.find("unused-tail"), std::string::npos);
  ASSERT_NE(Repair(c, 4), nullptr);
  EXPECT_TRUE(Repair(c, 4)->unused);
  auto bad = c;
  bad.repairs.back().token = {0, "unused-tail"};
  std::string prior = "prior";
  EXPECT_FALSE(MaterializeTokenizer(json, bad, &prior, &f.error));
  EXPECT_EQ(prior, "prior");
}
TEST(TokenMaterialization, IdentityAndMatchingMismatchLeaveOutputAlone) {
  Fixture f({"a", "<|message|>", "<|user|>"}, "flint");
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c));
  c.repairs[0].token.id = 77;
  std::string out = "prior";
  EXPECT_FALSE(MaterializeTokenizer(json, c, &out, &f.error));
  EXPECT_EQ(out, "prior");
}
TEST(TokenConventions, CanonicalSourceExclusionKeepsRawIdentityAndReplacement) {
  Fixture f({"a", "<|end|>", "<|call|>", "<|return|>"}, "", {}, 1);
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(DerivePublicationTokenFacts(f.file.get(), "mistral3", f.text,
                                          &publication, &f.error))
      << f.error;
  ASSERT_TRUE(publication);
  ASSERT_EQ(publication->raw_stops.size(), 1u);
  EXPECT_EQ(publication->raw_stops.front().id, 1);
  EXPECT_EQ(publication->raw_stops.front().piece, "<|end|>");
  EXPECT_EQ(publication->terminal_index, 0u);
  ASSERT_EQ(publication->effective_stops.size(), 2u);
  EXPECT_EQ(publication->effective_stops[0].id, 2);
  EXPECT_EQ(publication->effective_stops[1].id, 3);
  ASSERT_TRUE(publication->canonical_terminal);
  EXPECT_EQ(publication->canonical_terminal->id, 3);
  EXPECT_TRUE(publication->configuration_source.empty());
  EXPECT_NE(publication->effective_source.find(
                "@loom_port.publication.stop_count = 2 : index"),
            std::string::npos);
  EXPECT_NE(publication->effective_source.find(
                "@loom_port.publication.stop_0 = 2 : i32"),
            std::string::npos);
}
TEST(TokenMaterialization, VisibleSourceClosureDoesNotBecomeRuntimeTerminal) {
  Fixture f({"a", "<|end|>", "<|call|>", "<|return|>", "<|endoftext|>"}, "", {},
            3);
  TokenConventions c;
  ASSERT_TRUE(f.Resolve(&c)) << f.error;
  std::string json =
      R"({"model":{"type":"BPE","vocab":{"a":0,"<|end|>":1,"<|call|>":2,"<|return|>":3,"<|endoftext|>":4},"merges":[]},"added_tokens":[)";
  for (int i = 1; i < 5; ++i) {
    if (i > 1)
      json += ',';
    const std::vector<std::string> pieces = {"a", "<|end|>", "<|call|>",
                                             "<|return|>", "<|endoftext|>"};
    json +=
        "{\"id\":" + std::to_string(i) + ",\"content\":\"" + pieces[i] +
        "\",\"special\":true,\"normalized\":false,\"lstrip\":false,\"rstrip\":false,\"single_word\":false}";
  }
  json += "]}";
  std::string derived;
  ASSERT_TRUE(MaterializeTokenizer(json, c, &derived, &f.error)) << f.error;
  std::optional<PublicationTokenFacts> publication;
  ASSERT_TRUE(DerivePublicationTokenFacts(f.file.get(), "gpt-oss", f.text,
                                          &publication, &f.error))
      << f.error;
  PreparedTokenBindings prepared;
  ASSERT_TRUE(PrepareTokenBindings({}, f.text, derived, &prepared, &f.error,
                                   {{1, "<|end|>"}}))
      << f.error;
  BoundTokenPolicy bound;
  ASSERT_TRUE(FinalizeTokenPolicy(f.file.get(), prepared, f.text, publication,
                                  {"<|end|>"}, {}, &bound, &f.error))
      << f.error;
  EXPECT_EQ(bound.terminal.id, 3);
  EXPECT_FALSE(bound.common_frame_terminal);
  EXPECT_FALSE(Has(publication->effective_stops, 1));
  EXPECT_EQ(publication->raw_stops[publication->terminal_index].id, 3);
  TokenIdentity host_terminal;
  ASSERT_TRUE(ResolveCanonicalTerminal(c.stops, {1, "<|end|>"}, &host_terminal,
                                       &f.error));
  EXPECT_EQ(host_terminal.id, 3);
  PreparedTextControl control;
  ChatTemplateSelection selected;
  selected.source_key = "tokenizer.chat_template";
  selected.source_text =
      "{% for message in messages %}{{ '<|start|>' + message['role'] + '<|message|>' + message['content'] + '<|end|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant<|message|>' }}{% endif %}";
  ASSERT_TRUE(PrepareGeneratedText(
      selected, f.file.get(), f.text, std::nullopt, json,
      {std::string(std::getenv("TEST_SRCDIR")) + "/_main",
       std::filesystem::temp_directory_path().string(), false},
      &control, &f.error))
      << f.error;
  EXPECT_NE(control.publication_source.find("terminal_id = 3 : i32"),
            std::string::npos);
  EXPECT_NE(
      control.token_conventions_json.find("\"canonical_terminal\":{\"id\":3,"),
      std::string::npos);
}
} // namespace
} // namespace hrx::loom_port
