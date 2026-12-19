// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/expr_lowering_internal.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/encoding.h"
#include "lib/jinja/parser.h"

#include <algorithm>
#include <iterator>

namespace hrx::jinja::internal {

std::optional<ValueTag> ExactTag(KnownKind kind) {
  switch (kind) {
  case KnownKind::String:
    return ValueTag::String;
  case KnownKind::Integer:
  case KnownKind::Floating:
    return ValueTag::Number;
  case KnownKind::Mapping:
    return ValueTag::Mapping;
  case KnownKind::List:
    return ValueTag::List;
  case KnownKind::Tuple:
    return ValueTag::PackedTuple;
  case KnownKind::PackedList:
    return ValueTag::PackedList;
  case KnownKind::PackedMapping:
    return ValueTag::PackedMapping;
  case KnownKind::None:
    return ValueTag::None;
  case KnownKind::Undefined:
    return ValueTag::Undefined;
  case KnownKind::Callable:
    return ValueTag::Callable;
  case KnownKind::Unknown:
  case KnownKind::Boolean:
    return std::nullopt;
  }
  return std::nullopt;
}

namespace {

// Jinja classifies digit-only components before converting them to int.
// Digit characters outside the decimal set are invalid in that conversion.
bool NonDecimalDigit(uint32_t value) {
  static constexpr std::pair<uint32_t, uint32_t> ranges[] = {
      {0xb2, 0xb3},       {0xb9, 0xb9},       {0x1369, 0x1371},
      {0x19da, 0x19da},   {0x2070, 0x2070},   {0x2074, 0x2079},
      {0x2080, 0x2089},   {0x2460, 0x2468},   {0x2474, 0x247c},
      {0x2488, 0x2490},   {0x24ea, 0x24ea},   {0x24f5, 0x24fd},
      {0x24ff, 0x24ff},   {0x2776, 0x277e},   {0x2780, 0x2788},
      {0x278a, 0x2792},   {0x10a40, 0x10a43}, {0x10e60, 0x10e68},
      {0x11052, 0x1105a}, {0x1f100, 0x1f10a}};
  return std::any_of(std::begin(ranges), std::end(ranges), [value](auto range) {
    return range.first <= value && value <= range.second;
  });
}

// Unicode 16 decimal zeroes from UnicodeData. Each starts a run of ten
// digits with consecutive decimal values.
std::optional<std::string> DecimalAttributePart(std::string_view part) {
  static constexpr uint32_t zeroes[] = {
      0x30,    0x660,   0x6f0,   0x7c0,   0x966,   0x9e6,   0xa66,   0xae6,
      0xb66,   0xbe6,   0xc66,   0xce6,   0xd66,   0xde6,   0xe50,   0xed0,
      0xf20,   0x1040,  0x1090,  0x17e0,  0x1810,  0x1946,  0x19d0,  0x1a80,
      0x1a90,  0x1b50,  0x1bb0,  0x1c40,  0x1c50,  0xa620,  0xa8d0,  0xa900,
      0xa9d0,  0xa9f0,  0xaa50,  0xabf0,  0xff10,  0x104a0, 0x10d30, 0x10d40,
      0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
      0x116c0, 0x116d0, 0x116da, 0x11730, 0x118e0, 0x11950, 0x11bf0, 0x11c50,
      0x11d50, 0x11da0, 0x11f50, 0x16130, 0x16a60, 0x16ac0, 0x16b50, 0x16d70,
      0x1ccf0, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0,
      0x1e4f0, 0x1e5f1, 0x1e950, 0x1fbf0,
  };
  if (part.empty())
    return std::nullopt;
  std::string digits;
  bool invalid_digit = false;
  for (size_t first = 0; first < part.size();) {
    uint32_t codepoint = 0;
    const auto width = Utf8CodePoint(part, first, &codepoint);
    if (!width)
      return std::nullopt;
    auto zero =
        std::upper_bound(std::begin(zeroes), std::end(zeroes), codepoint);
    first += width;
    if (zero != std::begin(zeroes)) {
      const auto digit = codepoint - *std::prev(zero);
      if (digit <= 9) {
        digits += static_cast<char>('0' + digit);
        continue;
      }
    }
    if (!NonDecimalDigit(codepoint))
      return std::nullopt;
    invalid_digit = true;
  }
  if (invalid_digit)
    return "null";
  const auto nonzero = digits.find_first_not_of('0');
  return nonzero == std::string::npos ? "0" : digits.substr(nonzero);
}

// A parsed attribute path contains JSON string or integer components. Sort
// additionally accepts multiple paths separated by commas.
std::string EncodeAttributePath(std::string_view path) {
  std::string json = "[";
  for (size_t first = 0;;) {
    const auto dot = path.find('.', first);
    const auto part =
        path.substr(first, dot == std::string_view::npos ? dot : dot - first);
    if (const auto decimal = DecimalAttributePart(part)) {
      if (*decimal == "null")
        return "null";
      json += *decimal;
    } else {
      json += QuoteJsonString(part, /*short_controls=*/true);
    }
    if (dot == std::string_view::npos)
      break;
    json += ',';
    first = dot + 1;
  }
  return json + ']';
}

} // namespace

std::optional<std::string> EncodeAttribute(const Expr &attribute,
                                           bool multiple) {
  using Kind = Expr::Kind;
  if (attribute.kind == Kind::None)
    return "[]";
  std::string json;
  if (attribute.kind == Kind::Integer) {
    json = '[' + attribute.text + ']';
  } else if (attribute.kind == Kind::Unary && attribute.args.size() == 1 &&
             attribute.args[0].kind == Kind::Integer &&
             (attribute.text == "-" || attribute.text == "+")) {
    json = std::string(attribute.text == "-" ? "[-" : "[") +
           attribute.args[0].text + ']';
  } else if (attribute.kind == Kind::String) {
    if (!multiple)
      return EncodeAttributePath(attribute.text);
    json = "[";
    for (size_t first = 0;;) {
      const auto comma = attribute.text.find(',', first);
      const auto path = EncodeAttributePath(
          std::string_view(attribute.text)
              .substr(first,
                      comma == std::string::npos ? comma : comma - first));
      if (path == "null")
        return "null";
      json += path;
      if (comma == std::string::npos)
        break;
      json += ',';
      first = comma + 1;
    }
    return json + ']';
  } else {
    return std::nullopt;
  }
  return multiple ? '[' + json + ']' : json;
}

std::optional<std::vector<size_t>>
FilterArgumentSlots(const Expr &expr,
                    std::initializer_list<std::string_view> names) {
  std::vector<size_t> slots;
  std::vector<bool> bound(names.size());
  bool named = false;
  size_t position = 0;
  for (size_t i = 1; i < expr.args.size(); ++i) {
    const auto keyword = KeywordAt(expr, i);
    size_t slot;
    if (keyword.empty()) {
      slot = named ? names.size() : position++;
    } else {
      named = true;
      slot = std::find(names.begin(), names.end(), keyword) - names.begin();
    }
    if (slot >= names.size() || bound[slot])
      return std::nullopt;
    bound[slot] = true;
    slots.push_back(slot);
  }
  return slots;
}

} // namespace hrx::jinja::internal
