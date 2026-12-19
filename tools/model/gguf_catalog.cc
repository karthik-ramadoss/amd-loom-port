// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "tools/model/gguf_catalog.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace hrx::model {
#ifdef _WIN32
int Seek(FILE *file, int64_t offset, int origin) {
  return _fseeki64(file, offset, origin);
}
#else
int Seek(FILE *file, int64_t offset, int origin) {
  return fseeko(file, offset, origin);
}
#endif
namespace {
constexpr uint64_t kHeaderLimit = 64 * 1024 * 1024;
constexpr uint64_t kTensorLimit = 16384;
constexpr uint64_t kMetadataLimit = 4096;

int64_t Tell(FILE *file) {
#ifdef _WIN32
  return _ftelli64(file);
#else
  return ftello(file);
#endif
}

void Require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
uint64_t Multiply(uint64_t a, uint64_t b) {
  Require(b == 0 || a <= UINT64_MAX / b, "GGUF tensor size overflow");
  return a * b;
}

// Sequential bounded reads never prefetch tensor payload. Skipped tokenizer
// strings are range checked but neither allocated nor read.
struct Reader {
  FILE *file;
  uint64_t limit;
  uint64_t position = 0;
  uint64_t bytes = 0;
  uint64_t retained_elements = 0;

  void Check(uint64_t size) const {
    Require(size <= limit - position,
            "truncated GGUF catalog or header exceeds 64 MiB limit");
  }
  void Read(void *output, size_t size) {
    Check(size);
    Require(std::fread(output, 1, size, file) == size,
            "unreadable GGUF catalog");
    position += size;
    bytes += size;
  }
  uint64_t Number(unsigned width) {
    unsigned char data[8];
    Read(data, width);
    uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i)
      value |= uint64_t(data[i]) << (8 * i);
    return value;
  }
  void Skip(uint64_t size) {
    Check(size);
    Require(Seek(file, static_cast<int64_t>(position + size), SEEK_SET) == 0,
            "unseekable GGUF catalog");
    position += size;
  }
  std::string String(bool retain = true, bool raw = false) {
    const auto size = Number(8);
    Check(size);
    if (!retain) {
      Skip(size);
      return {};
    }
    std::string value(static_cast<size_t>(size), '\0');
    Read(value.data(), value.size());
    Require(raw || value.find('\0') == std::string::npos,
            "embedded NUL in GGUF string");
    return value;
  }
};

unsigned ScalarWidth(uint32_t type) {
  switch (type) {
  case 0:
  case 1:
  case 7:
    return 1;
  case 2:
  case 3:
    return 2;
  case 4:
  case 5:
  case 6:
    return 4;
  case 10:
  case 11:
  case 12:
    return 8;
  case 8:
    return 0; // variable-length string
  default:
    throw std::runtime_error("unsupported GGUF metadata type");
  }
}
MetadataScalar Scalar(Reader &reader, uint32_t type) {
  if (type == 8)
    return reader.String();
  const auto width = ScalarWidth(type);
  const uint64_t bits = reader.Number(width);
  switch (type) {
  case 1:
  case 3:
  case 5:
  case 11: {
    // Sign extension without implementation-defined unsigned-to-signed casts.
    const uint64_t sign = uint64_t{1} << (width * 8 - 1);
    return bits & sign ? -int64_t((~bits) & (sign - 1)) - 1 : int64_t(bits);
  }
  case 6: {
    const uint32_t raw = static_cast<uint32_t>(bits);
    float value;
    std::memcpy(&value, &raw, sizeof(value));
    return double(value);
  }
  case 12: {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  case 7:
    Require(bits <= 1, "invalid GGUF boolean");
    return bool(bits);
  default:
    return bits;
  }
}

struct Encoding {
  uint64_t block;
  uint64_t bytes;
  const char *name;
};
Encoding Storage(uint32_t type, const std::string &tensor_name = {}) {
  // Exact GGML storage layouts recognized by the checkpoint catalog.
  switch (type) {
  case 0:
    return {1, 4, "f32"};
  case 1:
    return {1, 2, "f16"};
  case 27:
    return {1, 8, "i64"};
  case 30:
    return {1, 2, "bf16"};
  case 2:
    return {32, 18, "q4_0"};
  case 3:
    return {32, 20, "q4_1"};
  case 6:
    return {32, 22, "q5_0"};
  case 7:
    return {32, 24, "q5_1"};
  case 8:
    return {32, 34, "q8_0"};
  case 10:
    return {256, 84, "q2_K"};
  case 11:
    return {256, 110, "q3_K"};
  case 12:
    return {256, 144, "q4_K"};
  case 13:
    return {256, 176, "q5_K"};
  case 14:
    return {256, 210, "q6_K"};
  case 16:
    return {256, 66, "iq2_XXS"};
  case 17:
    return {256, 74, "iq2_XS"};
  case 18:
    return {256, 98, "iq3_xxs"};
  case 19:
    return {256, 50, "iq1_S"};
  case 29:
    return {256, 56, "iq1_M"};
  case 20:
    return {32, 18, "iq4_NL"};
  case 21:
    return {256, 110, "iq3_S"};
  case 22:
    return {256, 82, "iq2_S"};
  case 23:
    return {256, 136, "iq4_XS"};
  case 39:
    return {32, 17, "mxfp4"};
  case 40:
    return {64, 36, "nvfp4"};
  case 41:
    return {128, 18, "q1_0"};
  case 42:
    return {64, 18, "q2_0"};
  default:
    throw std::runtime_error(
        "unsupported GGUF tensor encoding: " + tensor_name + " (GGML type " +
        std::to_string(type) + ")");
  }
}
bool HasAgentionTrellisLayout(const GgufCatalog &catalog) {
  const auto matches = [&](const char *key, const MetadataScalar &value) {
    const auto *field = FindMetadata(catalog, key);
    return field && field->source_type != 9 && field->scalar == value;
  };
  return matches("general.quantized_by", std::string("Agention")) &&
         matches("prism.hadamard.version", uint64_t{1}) &&
         matches("prism.hadamard.block_size", uint64_t{128}) &&
         matches("prism.hadamard.transform",
                 std::string("normalized-sylvester-walsh-hadamard")) &&
         matches("prism.hadamard.axis", std::string("input-last-dimension"));
}
uint64_t SplitInteger(const GgufCatalog &catalog, const char *key) {
  const auto *field = FindMetadata(catalog, key);
  Require(field && field->source_type != 9,
          "split metadata must contain nonnegative integer scalars");
  if (const auto *value = std::get_if<uint64_t>(&field->scalar))
    return *value;
  if (const auto *value = std::get_if<int64_t>(&field->scalar)) {
    Require(*value >= 0, "split metadata must be nonnegative");
    return static_cast<uint64_t>(*value);
  }
  throw std::runtime_error("split metadata must contain integer scalars");
}
void StringField(const GgufCatalog &catalog, const char *key, bool required,
                 std::string *value) {
  const auto *field = FindMetadata(catalog, key);
  if (!field) {
    Require(!required, "missing required general.architecture string");
    return;
  }
  Require(field->source_type == 8 &&
              !std::get<std::string>(field->scalar).empty(),
          "expected nonempty GGUF string metadata");
  *value = std::get<std::string>(field->scalar);
}
} // namespace

bool EncodedTensorByteSize(uint32_t storage_type, uint64_t row_elements,
                           uint64_t rows, uint64_t *bytes) {
  if (!bytes || !row_elements || !rows)
    return false;
  try {
    const auto encoding = Storage(storage_type);
    if (row_elements % encoding.block)
      return false;
    const auto value =
        Multiply(Multiply(row_elements / encoding.block, rows), encoding.bytes);
    *bytes = value;
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

bool ReadGgufCatalog(FILE *file, GgufCatalog *info, std::string *error,
                     const GgufCatalog *primary_context) {
  if (!file || !info || !error)
    return false;
  try {
    Require(!primary_context || primary_context != info,
            "primary context and output catalog must differ");
    Require(Seek(file, 0, SEEK_END) == 0, "input must be a seekable GGUF file");
    const int64_t length = Tell(file);
    Require(length >= 24 && Seek(file, 0, SEEK_SET) == 0,
            "truncated or unreadable GGUF header");
    Reader reader{file, std::min<uint64_t>(length, kHeaderLimit)};
    Require(reader.Number(4) == 0x46554747, "invalid GGUF magic");
    GgufCatalog result;
    result.version = reader.Number(4);
    Require(result.version == 2 || result.version == 3,
            "unsupported GGUF version/endian encoding (expected little-endian "
            "v2 or v3)");
    const auto tensor_count = reader.Number(8);
    const auto metadata_count = reader.Number(8);
    Require(tensor_count <= kTensorLimit && metadata_count <= kMetadataLimit,
            "GGUF catalog count exceeds inspection limits");
    result.file_size = static_cast<uint64_t>(length);
    result.alignment = 32;
    std::unordered_set<std::string> keys;
    for (uint64_t i = 0; i < metadata_count; ++i) {
      MetadataRecord field;
      field.key = reader.String();
      Require(!field.key.empty() && keys.insert(field.key).second,
              "empty or duplicate GGUF metadata key");
      field.source_type = reader.Number(4);
      if (field.source_type == 9) {
        field.element_type = reader.Number(4);
        const auto width = ScalarWidth(field.element_type);
        field.element_count = reader.Number(8);
        const uint64_t array_begin = reader.position;
        // A string needs at least its eight-byte length record.
        Require(field.element_count <=
                    (reader.limit - reader.position) / (width ? width : 8),
                "invalid GGUF array count");
        field.elements_omitted =
            field.element_type == 8 || field.key.rfind("tokenizer.", 0) == 0;
        if (field.elements_omitted && width) {
          reader.Skip(field.element_count * width);
        } else {
          if (!field.elements_omitted) {
            Require(field.element_count <=
                        kHeaderLimit / sizeof(MetadataScalar) -
                            reader.retained_elements,
                    "GGUF retained metadata exceeds inspection limit");
            reader.retained_elements += field.element_count;
            field.elements.reserve(field.element_count);
          }
          for (uint64_t j = 0; j < field.element_count; ++j) {
            if (field.elements_omitted)
              reader.String(false);
            else
              field.elements.push_back(Scalar(reader, field.element_type));
          }
        }
        if (field.element_type == 8)
          field.string_array = GgufStringArraySpan(array_begin, reader.position,
                                                   field.element_count, 0);
        if (field.element_type == 5)
          field.int32_array = GgufInt32ArraySpan(array_begin, reader.position,
                                                 field.element_count, 0);
        if (field.element_type == 6 && field.key == "tokenizer.ggml.scores")
          field.float32_array = GgufFloat32ArraySpan(
              array_begin, reader.position, field.element_count, 0);
      } else if (field.key == kEmbeddedTokenizerJson &&
                 field.source_type == 8) {
        // A malformed optional tokenizer is diagnosed by Serve export, where
        // an explicit tokenizer can override it.
        field.scalar = reader.String(true, true);
      } else {
        field.scalar = Scalar(reader, field.source_type);
      }
      if (field.key == "general.alignment") {
        Require(field.source_type == 4, "GGUF alignment must be uint32");
        result.alignment = std::get<uint64_t>(field.scalar);
        Require(result.alignment &&
                    (result.alignment & (result.alignment - 1)) == 0,
                "GGUF alignment must be a nonzero power of two");
      }
      result.metadata.push_back(std::move(field));
    }
    StringField(result, "general.architecture", !primary_context,
                &result.architecture);
    StringField(result, "general.name", false, &result.name);
    std::unordered_set<std::string> names;
    if (primary_context) {
      Require(!primary_context->architecture.empty(),
              "split primary context requires an architecture");
      const auto primary_index = SplitInteger(*primary_context, "split.no");
      const auto parts = SplitInteger(*primary_context, "split.count");
      const auto total = SplitInteger(*primary_context, "split.tensors.count");
      const auto part = SplitInteger(result, "split.no");
      Require(primary_index == 0 && parts >= 2 && part > 0 && part < parts,
              "invalid primary or secondary split index/count");
      Require(SplitInteger(result, "split.count") == parts &&
                  SplitInteger(result, "split.tensors.count") == total,
              "split count or tensor-total metadata differs from primary");
      // Per-file tensor counts already have bounded parser sizes. Subtract
      // before adding so even a maximal declared global total cannot overflow.
      Require(primary_context->tensors.size() <= total &&
                  tensor_count <= total - primary_context->tensors.size(),
              "provided split tensor counts exceed declared total");
      Require(parts != 2 ||
                  primary_context->tensors.size() + tensor_count == total,
              "two-part tensor counts do not equal declared total");
      Require(result.architecture.empty() ||
                  result.architecture == primary_context->architecture,
              "secondary architecture differs from primary");
      for (const auto &tensor : primary_context->tensors)
        names.insert(tensor.name);
    }
    for (uint64_t i = 0; i < tensor_count; ++i) {
      TensorRecord tensor;
      tensor.name = reader.String();
      Require(!tensor.name.empty() && names.insert(tensor.name).second,
              "empty or duplicate GGUF tensor name");
      tensor.rank = reader.Number(4);
      if (tensor.rank < 1 || tensor.rank > tensor.normalized_extents.size())
        throw std::runtime_error("invalid GGUF tensor rank " +
                                 std::to_string(tensor.rank) + ": " +
                                 tensor.name);
      uint64_t elements = 1;
      for (uint32_t d = 0; d < tensor.rank; ++d) {
        const auto extent = reader.Number(8);
        Require(extent > 0 && extent <= INT64_MAX,
                "invalid GGUF tensor extent");
        tensor.normalized_extents[d] = static_cast<int64_t>(extent);
        elements = Multiply(elements, extent);
      }
      tensor.storage_type = reader.Number(4);
      // Agention's pair-trellis tags are scoped to catalog inspection.
      // The generic size API does not advertise a numerical codec for them.
      const auto encoding = [&] {
        if (tensor.storage_type >= 147 && tensor.storage_type <= 149 &&
            HasAgentionTrellisLayout(result)) {
          switch (tensor.storage_type) {
          case 147:
            return Encoding{128, 42, "tqp5"};
          case 148:
            return Encoding{128, 50, "tqp6"};
          case 149:
            return Encoding{128, 58, "tqp7"};
          }
        }
        return Storage(tensor.storage_type, tensor.name);
      }();
      Require(uint64_t(tensor.normalized_extents[0]) % encoding.block == 0,
              "GGUF tensor row is not divisible by encoding block size");
      tensor.storage_name = encoding.name;
      tensor.byte_size = Multiply(elements / encoding.block, encoding.bytes);
      tensor.absolute_offset =
          reader.Number(8); // relative until header is complete
      Require(tensor.absolute_offset % result.alignment == 0,
              "misaligned GGUF tensor offset");
      result.tensors.push_back(std::move(tensor));
    }
    result.header_end = reader.position;
    for (auto &field : result.metadata) {
      if (field.int32_array) {
        const auto span = *field.int32_array;
        field.int32_array = GgufInt32ArraySpan(span.begin(), span.end(),
                                               span.count(), result.header_end);
      }
      if (field.float32_array) {
        const auto span = *field.float32_array;
        field.float32_array = GgufFloat32ArraySpan(
            span.begin(), span.end(), span.count(), result.header_end);
      }
      if (field.string_array) {
        const auto &span = *field.string_array;
        field.string_array = GgufStringArraySpan(
            span.begin(), span.end(), span.count(), result.header_end);
      }
    }
    result.data_offset =
        (reader.position + result.alignment - 1) & ~(result.alignment - 1);
    Require(result.data_offset <= result.file_size,
            "GGUF data offset exceeds file size");
    for (auto &tensor : result.tensors) {
      Require(tensor.absolute_offset <= result.file_size - result.data_offset &&
                  tensor.byte_size <= result.file_size - result.data_offset -
                                          tensor.absolute_offset,
              "GGUF tensor range exceeds file size");
      tensor.absolute_offset += result.data_offset;
    }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(result.tensors.size());
    for (const auto &tensor : result.tensors)
      ranges.emplace_back(tensor.absolute_offset,
                          tensor.absolute_offset + tensor.byte_size);
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      Require(ranges[i - 1].second <= ranges[i].first,
              "overlapping GGUF tensor storage ranges");
    result.bytes_read = reader.bytes;
    *info = std::move(result);
    return true;
  } catch (const std::exception &ex) {
    *error = std::string("unable to read bounded GGUF metadata: ") + ex.what();
    return false;
  }
}

bool ReadGgufCatalogSet(const std::vector<FILE *> &files, GgufCatalogSet *out,
                        std::string *error) {
  std::string ignored;
  if (!error)
    error = &ignored;
  try {
    Require(out && files.size() >= 2 && files.size() <= 1024,
            "split set requires 2..1024 explicit members");
    GgufCatalogSet result;
    result.members.resize(files.size());
    Require(ReadGgufCatalog(files[0], &result.members[0], error),
            "cannot read split primary");
    const auto &primary = result.members[0];
    Require(SplitInteger(primary, "split.no") == 0 &&
                SplitInteger(primary, "split.count") == files.size(),
            "split primary index/count does not match explicit member list");
    const auto total = SplitInteger(primary, "split.tensors.count");
    Require(total && total <= kTensorLimit, "invalid split total tensor count");
    result.merged = primary;
    result.merged.tensors.clear();
    uint64_t headers = 0;
    std::map<std::string, std::pair<size_t, const MetadataRecord *>> facts;
    for (const auto &fact : primary.metadata)
      facts.emplace(fact.key, std::make_pair(0, &fact));
    std::unordered_set<std::string> names;
    for (size_t i = 0; i < files.size(); ++i) {
      auto &member = result.members[i];
      if (i) {
        Require(ReadGgufCatalog(files[i], &member, error, &primary),
                "cannot read split secondary");
        Require(SplitInteger(member, "split.no") == i,
                "split member index does not match explicit order");
        for (const auto &fact : member.metadata) {
          // Type describes the shard's quantization mix. Tensor records carry
          // the actual encoding and the merged catalog retains the primary tag.
          if (fact.key == "split.no" || fact.key == "general.alignment" ||
              fact.key == "general.file_type")
            continue;
          auto [known, inserted] =
              facts.emplace(fact.key, std::make_pair(i, &fact));
          if (inserted)
            continue;
          const auto *expected = known->second.second;
          Require(fact.source_type == expected->source_type &&
                      fact.scalar == expected->scalar &&
                      fact.element_type == expected->element_type &&
                      fact.element_count == expected->element_count &&
                      fact.elements_omitted == expected->elements_omitted &&
                      fact.elements == expected->elements,
                  "conflicting split metadata facts");
          if (fact.string_array || expected->string_array) {
            Require(fact.string_array && expected->string_array,
                    "conflicting split string-array facts");
            std::vector<std::string> values;
            Require(VisitGgufStringArray(
                        files[known->second.first], *expected->string_array,
                        [&](uint64_t, std::string_view value, std::string *) {
                          values.emplace_back(value);
                          return true;
                        },
                        error),
                    "cannot compare primary split string array");
            Require(VisitGgufStringArray(
                        files[i], *fact.string_array,
                        [&](uint64_t n, std::string_view value, std::string *) {
                          return n < values.size() && values[n] == value;
                        },
                        error),
                    "conflicting split string-array values");
          } else {
            Require(!fact.elements_omitted,
                    "cannot compare omitted split metadata values");
          }
        }
      }
      Require(member.header_end <= kHeaderLimit - headers,
              "aggregate split headers exceed 64 MiB limit");
      headers += member.header_end;
      Require(member.tensors.size() <= total - result.merged.tensors.size(),
              "split tensor count exceeds declared total");
      for (auto tensor : member.tensors) {
        Require(names.insert(tensor.name).second,
                "duplicate tensor name across split members");
        Require(tensor.absolute_offset <= member.file_size &&
                    tensor.byte_size <=
                        member.file_size - tensor.absolute_offset,
                "split tensor exceeds its source member");
        tensor.source_member = static_cast<uint32_t>(i);
        result.merged.tensors.push_back(std::move(tensor));
      }
    }
    Require(result.merged.tensors.size() == total,
            "complete split tensor count differs from declared total");
    *out = std::move(result);
    error->clear();
    return true;
  } catch (const std::exception &ex) {
    *error = std::string("unable to admit complete GGUF split set: ") +
             ex.what() + (error->empty() ? "" : "; " + *error);
    return false;
  }
}

namespace {
bool WalkStringArray(FILE *file, const GgufStringArraySpan &span,
                     const std::function<bool(uint64_t)> &selected,
                     const StringArrayVisitor &visit, std::string *error) {
  std::string ignored;
  if (!error)
    error = &ignored;
  if (!file || !visit) {
    *error = "GGUF string-array reader requires file and visitor";
    return false;
  }
  const auto saved = Tell(file);
  if (saved < 0) {
    *error = "GGUF string-array file must be seekable";
    return false;
  }
  bool success = false;
  try {
    Require(Seek(file, 0, SEEK_END) == 0, "unseekable GGUF string array");
    const auto size = Tell(file);
    Require(size >= 0 && span.begin() <= span.end() &&
                span.end() <= span.header_end() &&
                span.header_end() <= kHeaderLimit &&
                span.header_end() <= uint64_t(size),
            "truncated GGUF string array or invalid admitted header bounds");
    Require(span.count() <= (span.end() - span.begin()) / 8,
            "GGUF string-array count exceeds its encoded range");
    Require(Seek(file, int64_t(span.begin()), SEEK_SET) == 0,
            "cannot seek to GGUF string array");
    Reader reader{file, span.end(), span.begin()};
    for (uint64_t i = 0; i < span.count(); ++i) {
      if (selected(i)) {
        const auto piece = reader.String(true, true);
        if (!visit(i, piece, error)) {
          if (error->empty())
            *error = "GGUF string-array visitor failed";
          throw std::runtime_error(*error);
        }
      } else {
        reader.String(false);
      }
    }
    Require(reader.position == span.end(),
            "GGUF string-array encoded end changed");
    error->clear();
    success = true;
  } catch (const std::exception &ex) {
    *error =
        std::string("unable to read bounded GGUF string array: ") + ex.what();
  }
  if (Seek(file, saved, SEEK_SET) != 0) {
    if (!error->empty())
      *error += "; ";
    *error += "cannot restore GGUF file position";
    return false;
  }
  return success;
}
} // namespace
bool VisitGgufStringArray(FILE *file, const GgufStringArraySpan &span,
                          const StringArrayVisitor &visit, std::string *error) {
  return WalkStringArray(
      file, span, [](uint64_t) { return true; }, visit, error);
}
bool ReadGgufTokenPieces(FILE *file, const GgufStringArraySpan &span,
                         const std::vector<uint64_t> &ids,
                         std::vector<std::string> *out, std::string *error) {
  std::string ignored;
  if (!error)
    error = &ignored;
  if (!out) {
    *error = "GGUF selected strings require output";
    return false;
  }
  using Selection = std::pair<uint64_t, size_t>;
  constexpr uint64_t per_entry = sizeof(std::string) + sizeof(Selection);
  if (ids.size() > kHeaderLimit / per_entry) {
    *error = "GGUF selected string output exceeds retained-storage budget";
    return false;
  }
  for (auto id : ids)
    if (id >= span.count()) {
      *error = "GGUF selected token ID exceeds vocabulary";
      return false;
    }
  try {
    std::vector<Selection> order;
    order.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i)
      order.emplace_back(ids[i], i);
    std::sort(order.begin(), order.end());
    std::vector<std::string> pieces(ids.size());
    uint64_t retained = ids.size() * per_entry;
    size_t cursor = 0;
    auto select = [&](uint64_t id) {
      return cursor < order.size() && order[cursor].first == id;
    };
    auto visit = [&](uint64_t id, std::string_view piece, std::string *) {
      while (cursor < order.size() && order[cursor].first == id) {
        Require(piece.size() <= kHeaderLimit - retained,
                "GGUF selected string output exceeds retained-storage budget");
        retained += piece.size();
        pieces[order[cursor++].second].assign(piece.data(), piece.size());
      }
      return true;
    };
    if (!WalkStringArray(file, span, select, visit, error))
      return false;
    *out = std::move(pieces);
    error->clear();
    return true;
  } catch (const std::exception &ex) {
    *error = std::string("unable to read selected GGUF strings: ") + ex.what();
    return false;
  }
}

template <typename T>
static bool
VisitGgufArray32(FILE *file, const GgufArray32Span<T> &span,
                 const std::function<bool(uint64_t, T, std::string *)> &visit,
                 std::string *error) {
  static_assert(sizeof(T) == sizeof(uint32_t));
  std::string ignored;
  if (!error)
    error = &ignored;
  if (!file || !visit) {
    *error = "32-bit array requires file and visitor";
    return false;
  }
  const auto saved = Tell(file);
  if (saved < 0) {
    *error = "32-bit array requires seekable file";
    return false;
  }
  bool ok = false;
  try {
    Require(Seek(file, 0, SEEK_END) == 0, "cannot seek 32-bit array");
    const auto size = Tell(file);
    Require(size >= 0 && span.begin() <= span.end() &&
                span.end() <= span.header_end() &&
                span.header_end() <= kHeaderLimit &&
                span.header_end() <= uint64_t(size) &&
                span.count() == (span.end() - span.begin()) / 4 &&
                (span.end() - span.begin()) % 4 == 0,
            "invalid admitted 32-bit array bounds");
    Require(Seek(file, int64_t(span.begin()), SEEK_SET) == 0,
            "cannot seek 32-bit values");
    Reader reader{file, span.end(), span.begin()};
    for (uint64_t i = 0; i < span.count(); ++i) {
      auto word = static_cast<uint32_t>(reader.Number(4));
      T value;
      std::memcpy(&value, &word, sizeof(value));
      if (!visit(i, value, error))
        throw std::runtime_error(error->empty() ? "32-bit visitor failed"
                                                : *error);
    }
    error->clear();
    ok = true;
  } catch (const std::exception &ex) {
    *error = ex.what();
  }
  if (Seek(file, saved, SEEK_SET) != 0) {
    *error += "; cannot restore 32-bit position";
    return false;
  }
  return ok;
}

bool VisitGgufInt32Array(
    FILE *file, const GgufInt32ArraySpan &span,
    const std::function<bool(uint64_t, int32_t, std::string *)> &visit,
    std::string *error) {
  return VisitGgufArray32(file, span, visit, error);
}

bool VisitGgufFloat32Array(
    FILE *file, const GgufFloat32ArraySpan &span,
    const std::function<bool(uint64_t, float, std::string *)> &visit,
    std::string *error) {
  return VisitGgufArray32(file, span, visit, error);
}

const MetadataRecord *FindMetadata(const GgufCatalog &catalog,
                                   const std::string &key) {
  for (const auto &field : catalog.metadata)
    if (field.key == key)
      return &field;
  return nullptr;
}
const TensorRecord *FindTensor(const GgufCatalog &catalog,
                               const std::string &name) {
  for (const auto &tensor : catalog.tensors)
    if (tensor.name == name)
      return &tensor;
  return nullptr;
}
} // namespace hrx::model
