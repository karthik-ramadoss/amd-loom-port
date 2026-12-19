// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/tokenizer.h"
#include "gtest/gtest.h"
#include <memory>
#include <utility>
#include <vector>

namespace {

TEST(RankedBpe, ResolvesTiesByInputPositionRegardlessOfMergeOrder) {
  constexpr char kJson[] = R"({
    "model": {
      "type":"BPE", "vocab":{"a":0,"e":1,"ae":2,"ea":3,"aea":4},
      "ranked_merges":[["e","a",1],["a","e",1],["ae","a",2],["a","ea",2]]
    }
  })";
  const auto allocator = iree_allocator_system();
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kJson), allocator, &raw)));
  const std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)>
      tokenizer(raw, iree_tokenizer_free);

  for (const auto &[text, expected] :
       {std::pair{"eae", std::vector<int32_t>{3, 1}},
        std::pair{"aeae", std::vector<int32_t>{2, 2}},
        std::pair{"aea", std::vector<int32_t>{4}}}) {
    SCOPED_TRACE(text);
    int32_t ids[8];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(text), 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 8), allocator,
        &count)));
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count), expected);
  }
}

TEST(RankedBpe, GroupedUtf8WordsPreserveBoundariesWithWhitespaceLookahead) {
  constexpr char kJson[] = R"({
    "pre_tokenizer": {
      "type":"Split", "pattern":{"Regex":"(?:[^\\r\\n\\p{L}\\p{N}]?[^a-z\\s\\p{N}\\p{P}\\p{S}\\p{Z}\\p{C}]*[^A-Z\\s\\p{N}\\p{P}\\p{S}\\p{Z}\\p{C}]+|[^\\r\\n\\p{L}\\p{N}]?[^a-z\\s\\p{N}\\p{P}\\p{S}\\p{Z}\\p{C}]+[^A-Z\\s\\p{N}\\p{P}\\p{S}\\p{Z}\\p{C}]*)|\\s+(?!\\S)|\\s+"},
      "behavior":"Isolated", "invert":false
    },
    "model": {
      "type":"BPE", "ignore_merges":true,
      "vocab":{"Ã":0,"a":1,"Ãa":2,"ÃO":3," ":4,"  ":5,"O":6}, "merges":[]
    }
  })";
  const auto allocator = iree_allocator_system();
  iree_tokenizer_t *raw = nullptr;
  ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_from_huggingface_json(
      iree_make_cstring_view(kJson), allocator, &raw)));
  const std::unique_ptr<iree_tokenizer_t, decltype(&iree_tokenizer_free)>
      tokenizer(raw, iree_tokenizer_free);

  for (const auto &[text, expected] :
       {std::pair{"Ãa", std::vector<int32_t>{2}},
        std::pair{"ÃO", std::vector<int32_t>{3}},
        std::pair{"  ÃO", std::vector<int32_t>{4, 4, 0, 6}},
        std::pair{"ÃO  ", std::vector<int32_t>{3, 5}}}) {
    SCOPED_TRACE(text);
    int32_t ids[4];
    iree_host_size_t count = 0;
    ASSERT_TRUE(iree_status_is_ok(iree_tokenizer_encode(
        raw, iree_make_cstring_view(text), 0,
        iree_tokenizer_make_token_output(ids, nullptr, nullptr, 4), allocator,
        &count)));
    EXPECT_EQ(std::vector<int32_t>(ids, ids + count), expected);
  }
}

} // namespace
