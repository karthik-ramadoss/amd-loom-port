// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/output_emitter.h"
#include "lib/text/serve/control_module.h"
#include "lib/text/serve/format_dispatch.h"
#include <algorithm>
#include "lib/text/analysis/format_analysis.h"

#include <cstdint>
#include <utility>

namespace hrx::text::serve {
using analysis::TextFormatAnalysis;
using analysis::TextJsonArgumentWire;
using analysis::TextTaggedFormat;
using analysis::TextToolFormat;
using analysis::TextToolKind;
using analysis::TextValueWire;
using hrx::jinja::Diagnostic;
using hrx::jinja::GeneratedTemplate;
using hrx::jinja::internal::LoomText;
using hrx::jinja::internal::SymbolRef;
namespace {
using internal::ControlModule;
bool Fail(std::string_view name, std::string message, size_t offset,
          Diagnostic *diagnostic) {
  if (diagnostic) {
    *diagnostic = Diagnostic{};
    diagnostic->source_name = std::string(name);
    diagnostic->offset = offset;
    diagnostic->message = std::move(message);
  }
  return false;
}

bool Space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
std::string_view TrimLeft(std::string_view value) {
  while (!value.empty() && Space(value.front()))
    value.remove_prefix(1);
  return value;
}
std::string_view TrimRight(std::string_view value) {
  while (!value.empty() && Space(value.back()))
    value.remove_suffix(1);
  return value;
}
std::string_view Trim(std::string_view value) {
  return TrimRight(TrimLeft(value));
}

// Split only source whitespace outside literal markup. Whitespace inside a
// marker remains part of that exact marker; no tag/name vocabulary is guessed.
std::vector<std::string> MarkerPieces(std::string_view literal) {
  std::vector<std::string> result;
  bool tag = false;
  std::string current;
  for (char c : literal) {
    if (Space(c) && !tag) {
      if (!current.empty())
        result.push_back(std::move(current));
      current.clear();
    } else {
      current += c;
      if (c == '<')
        tag = true;
      if (c == '>')
        tag = false;
    }
  }
  if (!current.empty())
    result.push_back(std::move(current));
  return result;
}

// Compare the finalized operations actually consumed below, not the original
// expression trees. Whitespace skipped outside markers is not a wire dialect;
// payload framing and codecs remain exact.
const char *ParserDifference(const TextToolFormat &a, const TextToolFormat &b) {
  if (a.kind != b.kind)
    return "tool grammars";
  if (a.kind == TextToolKind::None)
    return nullptr;
  if (a.kind == TextToolKind::CallNotation) {
    if (a.open != b.open || a.close != b.close ||
        a.repeat_separator != b.repeat_separator ||
        a.argument_separator != b.argument_separator)
      return "call-notation boundaries";
    return nullptr;
  }
  if (a.kind == TextToolKind::JsonEnvelope) {
    if (a.open != b.open || a.close != b.close ||
        a.name_boundary != b.name_boundary)
      return "JSON envelope markers";
    if (a.name_field != b.name_field || a.arguments_field != b.arguments_field)
      return "JSON member names";
    if (a.json_argument_wire != b.json_argument_wire)
      return "JSON argument encodings";
    return nullptr;
  }
  if (a.kind == TextToolKind::NamedArguments) {
    if (a.open != b.open || a.name_boundary != b.name_boundary)
      return "named argument markers";
    return nullptr;
  }
  if (a.kind == TextToolKind::FencedJson) {
    if (a.record_open != b.record_open || a.name_boundary != b.name_boundary ||
        a.close != b.close || a.record_trailer != b.record_trailer)
      return "fenced JSON record boundaries";
    return nullptr;
  }
  const auto &x = a.tagged;
  const auto &y = b.tagged;
  if (x.name_echoes != y.name_echoes || x.restore_header != y.restore_header ||
      x.intermediate_suffix != y.intermediate_suffix ||
      x.final_suffix != y.final_suffix ||
      x.final_is_terminal != y.final_is_terminal)
    return "tagged message framing";
  if (a.kind == TextToolKind::JsonLikeMapping) {
    if (a.open != b.open || a.close != b.close ||
        x.before_name != y.before_name || x.after_name != y.after_name ||
        x.after_arguments != y.after_arguments)
      return "JSON-like boundaries";
    if (x.value_codec.wire != y.value_codec.wire ||
        x.value_codec.trim != y.value_codec.trim ||
        x.value_codec.string_open != y.value_codec.string_open ||
        x.value_codec.string_close != y.value_codec.string_close ||
        x.value_codec.python_none != y.value_codec.python_none)
      return "JSON-like value codec";
    return nullptr;
  }
  if (MarkerPieces(x.before_name) != MarkerPieces(y.before_name) ||
      Trim(x.after_name) != Trim(y.after_name) ||
      MarkerPieces(x.after_arguments) != MarkerPieces(y.after_arguments) ||
      Trim(x.after_arguments) != Trim(y.after_arguments) ||
      MarkerPieces(x.before_key) != MarkerPieces(y.before_key) ||
      Trim(x.before_key) != Trim(y.before_key) ||
      Trim(x.after_key) != Trim(y.after_key) ||
      Trim(x.after_value) != Trim(y.after_value))
    return "tagged boundaries";
  if (std::string_view(x.after_key).substr(TrimRight(x.after_key).size()) !=
          std::string_view(y.after_key).substr(TrimRight(y.after_key).size()) ||
      std::string_view(x.after_value)
              .substr(0,
                      x.after_value.size() - TrimLeft(x.after_value).size()) !=
          std::string_view(y.after_value)
              .substr(0, y.after_value.size() - TrimLeft(y.after_value).size()))
    return "tagged payload framing";
  if (x.value_codec.wire != y.value_codec.wire ||
      x.value_codec.trim != y.value_codec.trim)
    return "tagged value encodings";
  return nullptr;
}

class TaggedEmitter {
public:
  TaggedEmitter(ControlModule &module, size_t id, const TextTaggedFormat &shape,
                bool key_value)
      : module_(module),
        prefix_("generated_output.tagged." + std::to_string(id)), shape_(shape),
        key_value_(key_value) {}
  LoomText Emit() {
    module_.Own(prefix_);
    body_ = "func.def " + SymbolRef{prefix_} +
            "(%schemas: buffer, %response: buffer) -> (buffer) {\n";
    Line("%zero = index.constant 0 : offset");
    Line("%size = buffer.length %response");
    const bool cdata = shape_.value_codec.wire ==
                       TextValueWire::ConditionalCdataStringElseScalar;
    if (cdata) {
      Line("%nonempty = index.cmp ne, %size, %zero : offset");
      Line("scf.if %nonempty {");
      Line((LoomText{"func.call "} + SymbolRef{"output_tagged.cdata_schema"} +
            "(%schemas) : (buffer)"));
      Line("}");
    }
    const auto empty = Buffer("");
    Line("%end, %xml = scf.while(%p = %zero : offset, %prior = " + empty +
         " : buffer) -> (offset, buffer) {");
    const auto at = Skip("%p");
    const auto more = Fresh();
    Line(more + " = index.cmp ult, " + at + ", %size : offset");
    Line("scf.condition " + more + ", " + at + ", %prior : i1, offset, buffer");
    Line("} do(%p: offset, %prior: buffer) {");
    auto cursor = Expect(shape_.before_name, "%p");
    std::string name;
    if (!Trim(shape_.after_name).empty()) {
      const auto captured =
          Capture(cursor, Trim(shape_.name_echoes.empty()
                                   ? shape_.after_name
                                   : shape_.name_echoes.front()));
      name = captured.first;
      cursor = captured.second;
    } else {
      const auto key_marker = Buffer(Trim(shape_.before_key));
      const auto end_marker = Buffer(Trim(shape_.after_arguments));
      const auto key_at = Fresh(), has_key = Fresh(), end_at = Fresh(),
                 has_end = Fresh();
      Line(key_at + ", " + has_key +
           (LoomText{" = func.call "} + SymbolRef{"text.find"} +
            "(%response, ") +
           cursor + ", " + key_marker +
           ") : (buffer, offset, buffer) -> (offset, i1)");
      Line(end_at + ", " + has_end +
           (LoomText{" = func.call "} + SymbolRef{"text.find"} +
            "(%response, ") +
           cursor + ", " + end_marker +
           ") : (buffer, offset, buffer) -> (offset, i1)");
      Line((LoomText{"func.call "} + SymbolRef{"text.output_check"} + "(") +
           has_end + ") : (i1)");
      const auto earlier = Fresh(), args = Fresh(), stop = Fresh();
      Line(earlier + " = index.cmp ult, " + key_at + ", " + end_at +
           " : offset");
      Line(args + " = scalar.andi " + has_key + ", " + earlier + " : i1");
      Line(stop + " = scf.select " + args + ", " + key_at + ", " + end_at +
           " : offset");
      name = Fresh();
      Line(name +
           (LoomText{" = func.call "} + SymbolRef{"text.slice"} +
            "(%response, ") +
           cursor + ", " + stop + ") : (buffer, offset, offset) -> (buffer)");
      cursor = stop;
    }
    for (size_t i = 0; i < shape_.name_echoes.size(); ++i) {
      const auto delimiter = i + 1 == shape_.name_echoes.size()
                                 ? shape_.after_name
                                 : shape_.name_echoes[i + 1];
      const auto echo = Capture(cursor, Trim(delimiter));
      const auto equal = Fresh();
      Line(equal + (LoomText{" = func.call "} + SymbolRef{"text.equal"} + "(") +
           name + ", " + echo.first + ") : (buffer, buffer) -> (i1)");
      Line((LoomText{"func.call "} + SymbolRef{"text.output_check"} + "(") +
           equal + ") : (i1)");
      cursor = echo.second;
    }
    const auto initial = Fresh();
    Line(initial +
         (LoomText{" = func.call "} + SymbolRef{"output_tagged.begin"} + "(") +
         name + ") : (buffer) -> (buffer)");
    const auto args_end = Fresh(), args_xml = Fresh();
    Line(args_end + ", " + args_xml + " = scf.while(%arg_p = " + cursor +
         " : offset, %arg_xml = " + initial +
         " : buffer) -> (offset, buffer) {");
    const auto arg_at = Skip("%arg_p");
    const auto key_marker = Buffer(Trim(shape_.before_key));
    const auto has_arg = Fresh();
    Line(has_arg +
         (LoomText{" = func.call "} + SymbolRef{"text.at"} + "(%response, ") +
         arg_at + ", " + key_marker + ") : (buffer, offset, buffer) -> (i1)");
    Line("scf.condition " + has_arg + ", " + arg_at +
         ", %arg_xml : i1, offset, buffer");
    Line("} do(%arg_p: offset, %arg_xml: buffer) {");
    const auto key_begin = Expect(shape_.before_key, "%arg_p");
    const auto key = Capture(key_begin, Trim(shape_.after_key));
    if (cdata)
      Line((LoomText{"func.call "} + SymbolRef{"output_tagged.cdata_scalar"} +
            "(%schemas, ") +
           name + ", " + key.first + ") : (buffer, buffer, buffer)");
    const auto raw =
        Capture(key.second, Trim(shape_.after_value),
                shape_.value_codec.wire ==
                    TextValueWire::ConditionalCdataStringElseScalar);
    if (cdata) {
      const auto marker = Buffer("<![CDATA[");
      const auto wrapped = Fresh();
      Line(wrapped +
           (LoomText{" = func.call "} + SymbolRef{"text.at"} + "(%response, ") +
           key.second + ", " + marker + ") : (buffer, offset, buffer) -> (i1)");
      Line("scf.if " + wrapped + " {");
      const auto final_call = Expect(shape_.after_arguments, raw.second);
      const auto final_end = Skip(final_call);
      const auto finished = Fresh();
      Line(finished + " = index.cmp eq, " + final_end + ", %size : offset");
      Line((LoomText{"func.call "} + SymbolRef{"text.output_check"} + "(") +
           finished + ") : (i1)");
      Line("}");
    }
    const auto after_key = std::string_view(shape_.after_key);
    const auto after_value = std::string_view(shape_.after_value);
    const auto opening = Buffer(after_key.substr(TrimRight(after_key).size()));
    const auto closing = Buffer(after_value.substr(
        0, after_value.size() - TrimLeft(after_value).size()));
    auto value = Fresh();
    Line(
        value +
        (LoomText{" = func.call "} + SymbolRef{"output_tagged.unframe"} + "(") +
        raw.first + ", " + opening + ", " + closing +
        ") : (buffer, buffer, buffer) -> (buffer)");
    if (shape_.value_codec.wire == TextValueWire::Json) {
      const auto decoded = Fresh();
      Line(decoded +
           (LoomText{" = func.call "} + SymbolRef{"output_tagged.json_value"} +
            "(") +
           value + ") : (buffer) -> (buffer)");
      value = decoded;
    }
    if (shape_.value_codec.trim) {
      const auto trimmed = Fresh();
      Line(trimmed +
           (LoomText{" = func.call "} + SymbolRef{"text.trim"} + "(") + value +
           ") : (buffer) -> (buffer)");
      value = trimmed;
    }
    if (shape_.value_codec.wire == TextValueWire::RawScalar ||
        shape_.value_codec.wire == TextValueWire::JsonContainersElseScalar ||
        shape_.value_codec.wire ==
            TextValueWire::ConditionalCdataStringElseScalar) {
      const auto normalized = Fresh();
      Line(normalized +
           (LoomText{" = func.call "} +
            SymbolRef{"output_tagged.python_scalar"} + "(%schemas, ") +
           name + ", " + key.first + ", " + value +
           ") : (buffer, buffer, buffer, buffer) -> (buffer)");
      value = normalized;
    }
    const auto appended = Fresh();
    Line(appended +
         (LoomText{" = func.call "} + SymbolRef{"output_tagged.parameter"} +
          "(%arg_xml, ") +
         key.first + ", " + value + ") : (buffer, buffer, buffer) -> (buffer)");
    Line("scf.yield " + raw.second + ", " + appended + " : offset, buffer");
    Line("}");
    auto end = Expect(shape_.after_arguments, args_end);
    if (!shape_.restore_header.empty()) {
      const auto terminal = Buffer(shape_.final_suffix);
      const auto middle = Buffer(shape_.intermediate_suffix);
      const auto has_terminal = Fresh(), at_end = Fresh(), next = Fresh();
      Line(has_terminal +
           (LoomText{" = func.call "} + SymbolRef{"text.at"} + "(%response, ") +
           end + ", " + terminal + ") : (buffer, offset, buffer) -> (i1)");
      Line(at_end + " = index.cmp eq, " + end + ", %size : offset");
      const auto final = Fresh();
      Line(final + " = scalar.ori " + has_terminal + ", " + at_end + " : i1");
      Line(next + " = scf.if " + final + " -> (offset) {");
      const auto length = Fresh(), full_end = Fresh(), finish = Fresh(),
                 valid = Fresh();
      Line(length + " = buffer.length " + terminal);
      Line(full_end + " = index.add " + end + ", " + length + " : offset");
      Line(finish + " = scf.select " + has_terminal + ", " + full_end + ", " +
           end + " : offset");
      Line(valid + " = index.cmp eq, " + finish + ", %size : offset");
      Line((LoomText{"func.call "} + SymbolRef{"text.output_check"} + "(") +
           valid + ") : (i1)");
      if (!shape_.final_is_terminal)
        Line((LoomText{"func.call "} + SymbolRef{"text.output_check"} + "(") +
             has_terminal + ") : (i1)");
      Line("scf.yield " + finish + " : offset");
      Line("} else {");
      const auto after_middle = Fresh(), header = Buffer(shape_.before_name),
                 has_next = Fresh();
      Line(after_middle +
           (LoomText{" = func.call "} + SymbolRef{"output_tagged.expect"} +
            "(%response, ") +
           end + ", %size, " + middle +
           ") : (buffer, offset, offset, buffer) -> (offset)");
      Line(has_next +
           (LoomText{" = func.call "} + SymbolRef{"text.at"} + "(%response, ") +
           after_middle + ", " + header +
           ") : (buffer, offset, buffer) -> (i1)");
      Line((LoomText{"func.call "} + SymbolRef{"text.output_check"} + "(") +
           has_next + ") : (i1)");
      Line("scf.yield " + after_middle + " : offset");
      Line("}");
      end = next;
    }
    const auto completed = Fresh(), joined = Fresh();
    Line(completed +
         (LoomText{" = func.call "} + SymbolRef{"output_tagged.end"} + "(") +
         args_xml + ") : (buffer) -> (buffer)");
    Line(
        joined +
        (LoomText{" = func.call "} + SymbolRef{"text.join8"} + "(%prior, ") +
        completed + ", " + empty + ", " + empty + ", " + empty + ", " + empty +
        ", " + empty + ", " + empty +
        ") : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)");
    Line("scf.yield " + end + ", " + joined + " : offset, buffer");
    Line("}");
    const auto checks = Fresh(), calls = Fresh();
    Line(checks + " = scalar.constant " +
         std::string((key_value_ || cdata) ? "true" : "false") + " : i1");
    Line(calls +
         (LoomText{" = func.call "} + SymbolRef{"output_tagged.finish"} +
          "(%schemas, %xml, ") +
         checks + ") : (buffer, buffer, i1) -> (buffer)");
    Line("func.return " + calls + " : buffer");
    body_ += "}\n";
    return body_;
  }

private:
  std::string Fresh() { return "%t" + std::to_string(next_++); }
  void Line(const LoomText &line) { body_ += "  " + line + "\n"; }
  std::string Buffer(std::string_view value) {
    const auto name = prefix_ + ".constant." + std::to_string(next_++);
    module_.Literal(name, value);
    const auto result = Fresh();
    Line(result + " = global.load " + SymbolRef{name} + " : buffer");
    return result;
  }
  std::string Skip(const std::string &at) {
    const auto result = Fresh();
    Line(result +
         (LoomText{" = func.call "} + SymbolRef{"output_schema.skip"} +
          "(%response, ") +
         at + ") : (buffer, offset) -> (offset)");
    return result;
  }
  std::string Expect(std::string_view literal, std::string at) {
    for (const auto &piece : MarkerPieces(literal)) {
      at = Skip(at);
      const auto marker = Buffer(piece), next = Fresh();
      Line(next +
           (LoomText{" = func.call "} + SymbolRef{"output_tagged.expect"} +
            "(%response, ") +
           at + ", %size, " + marker +
           ") : (buffer, offset, offset, buffer) -> (offset)");
      at = next;
    }
    return at;
  }
  std::pair<std::string, std::string> Capture(const std::string &at,
                                              std::string_view delimiter,
                                              bool cdata = false) {
    const auto marker = Buffer(delimiter), value = Fresh(), end = Fresh();
    Line(value + ", " + end + " = func.call " +
         SymbolRef{cdata ? "output_tagged.capture_cdata"
                         : "output_tagged.capture"} +
         "(%response, " + at + ", %size, " + marker +
         ") : (buffer, offset, offset, buffer) -> (buffer, offset)");
    return {value, end};
  }
  ControlModule &module_;
  std::string prefix_;
  LoomText body_;
  const TextTaggedFormat &shape_;
  bool key_value_;
  size_t next_ = 0;
};
} // namespace

bool EmitOutputParser(std::string_view source_name,
                      const TextFormatAnalysis &analysis,
                      GeneratedTemplate *out, Diagnostic *diagnostic) {
  if (!out || analysis.alternatives.empty())
    return Fail(source_name,
                "output emission needs accepted formats and output", 0,
                diagnostic);
  if (analysis.alternatives.size() > (uint64_t{1} << 32))
    return Fail(source_name, "output format identity exceeds its state field",
                0, diagnostic);
  bool has_tagged = false, any_ambiguous = false;
  for (const auto &format : analysis.alternatives) {
    const auto &wire = format.tools.json_argument_wire;
    const size_t offset =
        format.evidence.empty() ? 0 : format.evidence[0].begin;
    switch (format.tools.kind) {
    case TextToolKind::None:
    case TextToolKind::JsonEnvelope:
    case TextToolKind::TaggedNamed:
    case TextToolKind::TaggedKeyValue:
      break;
    case TextToolKind::NamedArguments:
      if (format.tools.open.empty() || format.tools.name_boundary.empty())
        return Fail(source_name, "output emission needs named argument markers",
                    offset, diagnostic);
      break;
    case TextToolKind::FencedJson:
      if (format.tools.open.empty() || format.tools.record_open.empty() ||
          format.tools.name_boundary.empty() || format.tools.close.empty())
        return Fail(source_name,
                    "output emission needs fenced JSON call boundaries", offset,
                    diagnostic);
      break;
    case TextToolKind::CallNotation:
      if (format.tools.open.empty() || format.tools.close.empty() ||
          format.tools.repeat_separator.empty() ||
          format.tools.argument_separator.empty())
        return Fail(source_name,
                    "output emission needs finalized call notation", offset,
                    diagnostic);
      break;
    case TextToolKind::JsonLikeMapping: {
      const auto &shape = format.tools.tagged;
      if (shape.before_name.empty() || shape.after_name != "{" ||
          shape.after_arguments.size() < 2 || shape.after_arguments[0] != '}' ||
          shape.value_codec.wire != TextValueWire::JsonLike ||
          shape.value_codec.trim || shape.value_codec.string_open.empty() ||
          shape.value_codec.string_close.empty())
        return Fail(source_name,
                    "output emission needs finalized JSON-like framing", offset,
                    diagnostic);
      break;
    }
    default:
      return Fail(source_name, "invalid finalized tool grammar", offset,
                  diagnostic);
    }
    if ((format.tools.kind == TextToolKind::JsonEnvelope) != wire.has_value())
      return Fail(source_name,
                  "output emission needs finalized JSON wire facts", offset,
                  diagnostic);
    if (wire) {
      switch (*wire) {
      case TextJsonArgumentWire::RawJson:
      case TextJsonArgumentWire::Json:
        break;
      default:
        return Fail(source_name, "invalid finalized JSON argument wire", offset,
                    diagnostic);
      }
    }
    has_tagged |= format.tools.kind == TextToolKind::TaggedNamed ||
                  format.tools.kind == TextToolKind::TaggedKeyValue;
    any_ambiguous |= format.ambiguous_bare_json_tools;
  }
  // output_next retains each route's own tool marker. With no tool marker
  // it drains the entire response as content/reasoning; the native caller
  // therefore gives the one shared decoder an empty suffix for that route.
  const auto grammar =
      std::find_if(analysis.alternatives.begin(), analysis.alternatives.end(),
                   [](const auto &format) {
                     return format.tools.kind != TextToolKind::None;
                   });
  const auto &tools = grammar == analysis.alternatives.end()
                          ? analysis.alternatives.front().tools
                          : grammar->tools;
  const auto grammar_index =
      grammar == analysis.alternatives.end()
          ? size_t{0}
          : static_cast<size_t>(grammar - analysis.alternatives.begin());
  size_t json_id = analysis.alternatives.size(), tagged_id = json_id;
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    if (analysis.alternatives[i].tools.kind == TextToolKind::JsonEnvelope)
      json_id = i;
    if (analysis.alternatives[i].tools.kind == TextToolKind::TaggedNamed)
      tagged_id = i;
  }
  bool dialect_pair = json_id < analysis.alternatives.size() &&
                      tagged_id < analysis.alternatives.size();
  std::string tagged_prefix;
  if (dialect_pair) {
    const auto &json = analysis.alternatives[json_id].tools;
    const auto &tagged = analysis.alternatives[tagged_id].tools;
    const auto markers = MarkerPieces(tagged.tagged.before_name);
    dialect_pair = json.open == tagged.open && json.close == tagged.close &&
                   markers.size() == 2 && markers[0] == json.open &&
                   !markers[1].empty() && markers[1][0] == '<';
    if (dialect_pair)
      tagged_prefix = markers[1];
    for (const auto &f : analysis.alternatives) {
      if (f.tools.kind == TextToolKind::JsonEnvelope)
        dialect_pair &= !ParserDifference(json, f.tools);
      else if (f.tools.kind == TextToolKind::TaggedNamed)
        dialect_pair &= !ParserDifference(tagged, f.tools);
      else
        dialect_pair = false;
    }
  }
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    const auto &format = analysis.alternatives[i];
    if (format.tools.kind == TextToolKind::None) {
      if (tools.kind != TextToolKind::None &&
          (!format.tools.open.empty() || format.ambiguous_bare_json_tools))
        return Fail(source_name,
                    "tool-free route does not prove suffix exhaustion",
                    format.evidence.empty() ? 0 : format.evidence.front().begin,
                    diagnostic);
      continue;
    }
    if (const char *difference =
            dialect_pair ? nullptr : ParserDifference(tools, format.tools))
      return Fail(
          source_name,
          "fixed a401 parse_tools has no request or state to select different " +
              std::string(difference) + " (source alternatives " +
              std::to_string(grammar_index) + " and " + std::to_string(i) + ")",
          format.evidence.empty() ? 0 : format.evidence.front().begin,
          diagnostic);
  }
  const auto &json_tools =
      dialect_pair ? analysis.alternatives[json_id].tools : tools;
  const auto &tagged_tools =
      dialect_pair ? analysis.alternatives[tagged_id].tools : tools;
  GeneratedTemplate generated;
  generated.entrypoint = "output_next";
  generated.helper_requirements = {"lib/text/common/strings.loom",
                                   "lib/text/common/json.loom",
                                   "lib/text/output/stream.loom"};
  if (tools.kind != TextToolKind::None || any_ambiguous) {
    generated.helper_requirements.push_back("lib/text/output/json_calls.loom");
    generated.helper_requirements.push_back("lib/text/output/schema.loom");
  }
  if (has_tagged) {
    generated.helper_requirements.push_back(
        "lib/text/output/tagged_calls.loom");
  }
  ControlModule module;
  auto &source = module.body;
  {
    module.Declare({"text.output_check"},
                   {{"i1"}, {}, {"condition"}, "", false});
    module.Declare({"text.output_scan_messages"},
                   {{"buffer", "i64", "i64", "i32", "buffer", "buffer",
                     "buffer", "buffer", "buffer"},
                    {"i64", "i64", "i64", "i64"},
                    {"response", "previous", "state", "phase", "header",
                     "content", "reasoning", "close", "terminal"}});
    module.Declare({"text.output_scan"},
                   {{"buffer", "i64", "i64", "i32", "buffer", "buffer",
                     "buffer", "buffer", "buffer"},
                    {"i64", "i64", "i64", "i64"},
                    {"response", "previous", "state", "phase", "open", "close",
                     "tool", "after_open", "after_close"}});
    module.Declare({"text.output_scan_message"},
                   {{"buffer", "i64", "i64", "i32", "buffer", "buffer",
                     "buffer", "buffer", "buffer"},
                    {"i64", "i64", "i64", "i64"},
                    {"response", "previous", "state", "phase", "open", "close",
                     "tool", "header", "content_entry"}});
  }
  if (tools.kind == TextToolKind::JsonEnvelope || dialect_pair) {
    module.Declare(
        {"output_json.parse_named_json_calls"},
        {{"buffer", "buffer", "buffer", "buffer", "buffer", "buffer", "buffer"},
         {"buffer"},
         {"schemas", "response", "open", "boundary", "close", "name",
          "arguments"}});
    module.Declare(
        {"output_json.parse_json_calls"},
        {{"buffer", "buffer", "buffer", "buffer", "buffer", "buffer", "i1"},
         {"buffer"},
         {"schemas", "response", "open", "close", "name", "arguments",
          "json_arguments"}});
  }
  if (tools.kind == TextToolKind::NamedArguments) {
    module.Declare({"output_json.parse_named_arguments"},
                   {{"buffer", "buffer", "buffer", "buffer"},
                    {"buffer"},
                    {"schemas", "response", "prefix", "boundary"}});
    module.Literal("generated_output.parser.name_prefix", tools.open);
    module.Literal("generated_output.parser.name_boundary",
                   tools.name_boundary);
  }
  if (tools.kind == TextToolKind::FencedJson) {
    module.Declare({"output_json.parse_fenced_calls"},
                   {{"buffer", "buffer", "buffer", "buffer", "buffer"},
                    {"buffer"},
                    {"schemas", "response", "prefix", "boundary", "close"}});
    module.Literal("generated_output.parser.prefix", tools.record_open);
    module.Literal("generated_output.parser.boundary", tools.name_boundary);
    module.Literal("generated_output.parser.close", tools.close);
  }
  if (tools.kind == TextToolKind::JsonLikeMapping) {
    module.Declare({"output_json.parse_like_calls"},
                   {{"buffer", "buffer", "buffer", "buffer", "buffer", "buffer",
                     "buffer", "i1"},
                    {"buffer"},
                    {"schemas", "response", "prefix", "boundary", "suffix",
                     "string_open", "string_close", "python_none"}});
  }
  if (tools.kind == TextToolKind::CallNotation) {
    module.Declare(
        {"output_json.parse_call_notation"},
        {{"buffer", "buffer", "buffer", "buffer", "buffer", "buffer"},
         {"buffer"},
         {"schemas", "response", "open", "close", "call_separator",
          "arg_separator"}});
  }
  if (any_ambiguous) {
    module.Declare({"output_json.has_requested_tools"},
                   {{"buffer"}, {"i1"}, {"environment"}});
  }
  if (has_tagged) {
    module.Declare(
        {"text.at"},
        {{"buffer", "offset", "buffer"}, {"i1"}, {"text", "at", "marker"}});
    module.Declare({"text.find"}, {{"buffer", "offset", "buffer"},
                                   {"offset", "i1"},
                                   {"text", "start", "marker"}});
    module.Declare(
        {"text.slice"},
        {{"buffer", "offset", "offset"}, {"buffer"}, {"text", "begin", "end"}});
    module.Declare({"text.trim"}, {{"buffer"}, {"buffer"}, {"text"}});
    module.Declare({"text.equal"}, {{"buffer", "buffer"}, {"i1"}, {"a", "b"}});
    module.Declare({"output_schema.skip"},
                   {{"buffer", "offset"}, {"offset"}, {"text", "start"}});
    module.Declare({"output_tagged.expect"},
                   {{"buffer", "offset", "offset", "buffer"},
                    {"offset"},
                    {"text", "at", "limit", "marker"}});
    module.Declare({"output_tagged.capture"},
                   {{"buffer", "offset", "offset", "buffer"},
                    {"buffer", "offset"},
                    {"text", "at", "limit", "marker"}});
    module.Declare({"output_tagged.cdata_schema"},
                   {{"buffer"}, {}, {"schemas"}, "", false});
    module.Declare({"output_tagged.cdata_scalar"},
                   {{"buffer", "buffer", "buffer"},
                    {},
                    {"schemas", "name", "key"},
                    "",
                    false});
    module.Declare({"output_tagged.capture_cdata"},
                   {{"buffer", "offset", "offset", "buffer"},
                    {"buffer", "offset"},
                    {"text", "at", "limit", "marker"}});
    module.Declare({"output_tagged.unframe"}, {{"buffer", "buffer", "buffer"},
                                               {"buffer"},
                                               {"value", "prefix", "suffix"}});
    module.Declare({"output_tagged.begin"}, {{"buffer"}, {"buffer"}, {"name"}});
    module.Declare({"output_tagged.parameter"}, {{"buffer", "buffer", "buffer"},
                                                 {"buffer"},
                                                 {"prior", "key", "value"}});
    module.Declare({"output_tagged.python_scalar"},
                   {{"buffer", "buffer", "buffer", "buffer"},
                    {"buffer"},
                    {"schemas", "function", "key", "value"}});
    module.Declare({"output_tagged.json_value"},
                   {{"buffer"}, {"buffer"}, {"value"}});
    module.Declare({"output_tagged.end"}, {{"buffer"}, {"buffer"}, {"prior"}});
    module.Declare({"output_tagged.finish"},
                   {{"buffer", "buffer", "i1"},
                    {"buffer"},
                    {"schemas", "xml", "check_calls"}});
    module.Declare(
        {"output_tagged.check_recipients"},
        {{"buffer", "buffer", "buffer", "buffer", "buffer"},
         {},
         {"environment", "prefix", "after_name", "reason", "content"},
         "",
         false});
  }
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    const auto &f = analysis.alternatives[i];
    const auto prefix = "generated_output." + std::to_string(i) + ".";
    module.Literal(prefix + "open", f.reasoning_open);
    module.Literal(prefix + "close", f.reasoning_close);
    module.Literal(prefix + "after_open", f.reasoning_after_open);
    module.Literal(prefix + "after_close", f.reasoning_after_close);
    module.Literal(prefix + "tool", f.tools.open);
    if (f.reasoning_message) {
      module.Literal(prefix + "header", f.assistant_header);
      module.Literal(prefix + "content_entry", f.content_entry);
      if (!f.tools.tagged.restore_header.empty())
        module.Literal(prefix + "first_name_end",
                       f.tools.tagged.name_echoes.front());
    }
    if (f.messages) {
      const auto &m = *f.messages;
      module.Literal(prefix + "message_header", m.header);
      module.Literal(prefix + "message_content", m.header + m.content);
      module.Literal(prefix + "message_reasoning", m.header + m.reasoning);
      module.Literal(prefix + "message_close", m.close);
      module.Literal(prefix + "message_terminal", m.terminal);
    }
  }
  if (tools.kind == TextToolKind::JsonEnvelope || dialect_pair) {
    module.Literal("generated_output.parser.open", json_tools.open);
    module.Literal("generated_output.parser.boundary",
                   json_tools.name_boundary);
    module.Literal("generated_output.parser.close", json_tools.close);
    module.Literal("generated_output.parser.name", json_tools.name_field);
    module.Literal("generated_output.parser.arguments",
                   json_tools.arguments_field);
  } else if (tools.kind == TextToolKind::JsonLikeMapping) {
    for (const auto &[name, value] :
         {std::pair<std::string_view, std::string_view>{
              "prefix", tools.tagged.before_name},
          {"boundary", tools.tagged.after_name},
          {"suffix", std::string_view(tools.tagged.after_arguments).substr(1)},
          {"string_open", tools.tagged.value_codec.string_open},
          {"string_close", tools.tagged.value_codec.string_close}})
      module.Literal("generated_output.parser." + std::string(name), value);
  } else if (tools.kind == TextToolKind::CallNotation) {
    for (const auto &[name, value] :
         {std::pair<std::string_view, std::string_view>{"open", tools.open},
          {"close", tools.close},
          {"call_separator", tools.repeat_separator},
          {"arg_separator", tools.argument_separator}})
      module.Literal("generated_output.parser." + std::string(name), value);
  } else if (has_tagged) {
    module.Literal("generated_output.parser.restore_header",
                   tools.tagged.restore_header);
    source += TaggedEmitter(module, 0, tools.tagged,
                            tools.kind == TextToolKind::TaggedKeyValue)
                  .Emit();
  }
  source += module.Functions({"text.output_check_environment"},
                             LoomText{"\nfunc.def public inline "} +
                                 SymbolRef{"text.output_check_environment"} +
                                 "(%environment: buffer, %format: i64) {\n");
  if (any_ambiguous) {
    source +=
        (LoomText{
             "\n  %false = scalar.constant false : i1\n  %requested = func.call "} +
         SymbolRef{"output_json.has_requested_tools"} +
         "(%environment) : (buffer) -> (i1)\n");
    std::string ambiguous = "%false";
    for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
      if (!analysis.alternatives[i].ambiguous_bare_json_tools)
        continue;
      const auto n = std::to_string(i);
      source += "  %id" + n + " = scalar.constant " + n + " : i64\n";
      source +=
          "  %same" + n + " = scalar.cmpi eq, %format, %id" + n + " : i64\n";
      source += "  %ambiguous" + n + " = scalar.ori " + ambiguous + ", %same" +
                n + " : i1\n";
      ambiguous = "%ambiguous" + n;
    }
    source +=
        "  %unsupported = scalar.andi %requested, " + ambiguous + " : i1\n";
    source +=
        (LoomText{
             "\n  %allowed = scalar.cmpi eq, %unsupported, %false : i1\n  func.call "} +
         SymbolRef{"text.output_check"} + "(%allowed) : (i1)\n");
  }
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    const auto &f = analysis.alternatives[i];
    if (f.tools.tagged.restore_header.empty())
      continue;
    const auto n = std::to_string(i);
    source += "  %recipient_id" + n + " = scalar.constant " + n + " : i64\n";
    source += "  %recipient_selected" + n +
              " = scalar.cmpi eq, %format, %recipient_id" + n + " : i64\n";
    source += "  scf.if %recipient_selected" + n + " {\n";
    for (const auto *key : {"tool", "first_name_end", "open", "content_entry"})
      source += "    %recipient_" + std::string(key) + n + " = global.load " +
                SymbolRef{"generated_output." + n + "." + key} + " : buffer\n";
    source += (LoomText{"    func.call "} +
               SymbolRef{"output_tagged.check_recipients"} +
               "(%environment, %recipient_tool") +
              n + ", %recipient_first_name_end" + n + ", %recipient_open" + n +
              ", %recipient_content_entry" + n +
              ") : (buffer, buffer, buffer, buffer, buffer)\n";
    source += "  }\n";
  }
  source +=
      module.Functions({"generated_output.initial"},
                       LoomText{"\n  func.return\n}\nfunc.def "} +
                           SymbolRef{"generated_output.initial"} +
                           R"LOOM((%format: i64, %startup: i64) -> (i64) {
  %zero = scalar.constant 0 : i64
  %one = scalar.constant 1 : i64
  %two = scalar.constant 2 : i64
  %three = scalar.constant 3 : i64
  %shift = scalar.constant 32 : i64
  %lower = scalar.cmpi sge, %format, %zero : i64
  %limit = scalar.constant )LOOM") +
      std::to_string(analysis.alternatives.size()) + (LoomText{R"LOOM( : i64
  %upper = scalar.cmpi ult, %format, %limit : i64
  %valid_id = scalar.andi %lower, %upper : i1
  func.call )LOOM"} + SymbolRef{"text.output_check"} + R"LOOM((%valid_id) : (i1)
  %mode_lower = scalar.cmpi sge, %startup, %zero : i64
  %mode_upper = scalar.cmpi ule, %startup, %two : i64
  %valid_mode = scalar.andi %mode_lower, %mode_upper : i1
  func.call )LOOM" + SymbolRef{"text.output_check"} + "(%valid_mode) : (i1)\n");
  // The producer records the exact semantic mode at the same terminal that
  // emits the selector result. The initializer owns all private packing.
  source += "  %false = scalar.constant false : i1\n";
  std::string allowed = "%false";
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    const auto n = std::to_string(i);
    source += "  %id" + n + " = scalar.constant " + n + " : i64\n";
    source += "  %mode" + n + " = scalar.constant " +
              std::to_string(
                  static_cast<int>(analysis.alternatives[i].startup_mode)) +
              " : i64\n";
    source +=
        "  %same_id" + n + " = scalar.cmpi eq, %format, %id" + n + " : i64\n";
    source += "  %same_mode" + n + " = scalar.cmpi eq, %startup, %mode" + n +
              " : i64\n";
    source += "  %pair" + n + " = scalar.andi %same_id" + n + ", %same_mode" +
              n + " : i1\n";
    source += "  %allowed" + n + " = scalar.ori " + allowed + ", %pair" + n +
              " : i1\n";
    allowed = "%allowed" + n;
  }
  source += (LoomText{"  func.call "} + SymbolRef{"text.output_check"} + "(") +
            allowed + ") : (i1)\n";
  source += R"(
  %content = scalar.cmpi eq, %startup, %zero : i64
  %optional = scalar.cmpi eq, %startup, %two : i64
  %reason = scf.select %optional, %three, %two : i64
  %base_mode = scf.select %content, %one, %reason : i64
)";
  std::string initial = "%base_mode";
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    const auto &f = analysis.alternatives[i];
    if (!f.reasoning_message)
      continue;
    const auto n = std::to_string(i);
    source += "  %message" + n + " = scalar.constant " +
              std::string(f.generation_prefix.empty() ? "7" : "6") + " : i64\n";
    source += "  %initial" + n + " = scf.select %same_id" + n + ", %message" +
              n + ", " + initial + " : i64\n";
    initial = "%initial" + n;
  }
  source += "  %mode = scalar.ori " + initial + ", %zero : i64\n";
  source += module.Functions(
      {"output_next"},
      LoomText{R"LOOM(
  %identity = scalar.shli %format, %shift : i64
  %state = scalar.ori %identity, %mode : i64
  func.return %state : i64
}
func.def public )LOOM"} +
          SymbolRef{"output_next"} +
          R"LOOM((%response: buffer, %previous: i64, %state: i64, %phase: i32) -> (i64, i64, i64, i64) {
  %shift = scalar.constant 32 : i64
  %format = scalar.shrui %state, %shift : i64
)LOOM");
  internal::AppendFormatDispatch(
      source, analysis.alternatives.size(), "  ", {"k", "b", "e", "s"},
      "i64, i64, i64, i64",
      [&](size_t i, const std::string &indent) {
        const auto n = std::to_string(i);
        const auto &f = analysis.alternatives[i];
        const std::vector<std::string_view> keys =
            f.messages ? std::vector<std::string_view>{"header", "content",
                                                       "reasoning", "close",
                                                       "terminal"}
            : f.reasoning_message
                ? std::vector<std::string_view>{"open", "close", "tool",
                                                "header", "content_entry"}
                : std::vector<std::string_view>{"open", "close", "tool",
                                                "after_open", "after_close"};
        for (const auto key : keys)
          source +=
              indent + "  %" + std::string(key) + n + " = global.load " +
              SymbolRef{"generated_output." + n + "." +
                        (f.messages ? "message_" : "") + std::string(key)} +
              " : buffer\n";
        const auto scanner = f.messages            ? "output_scan_messages"
                             : f.reasoning_message ? "output_scan_message"
                                                   : "output_scan";
        source += indent + "  %k, %b, %e, %s = func.call " +
                  SymbolRef{"text." + std::string(scanner)} +
                  "(%response, %previous, %state, %phase";
        for (const auto key : keys)
          source += ", %" + std::string(key) + n;
        source +=
            ") : (buffer, i64, i64, i32, buffer, buffer, buffer, buffer, buffer) -> (i64, i64, i64, i64)\n";
        source += indent + "  scf.yield %k, %b, %e, %s : i64, i64, i64, i64\n";
      },
      [&](const std::string &indent) {
        source += indent + "%invalid = scalar.constant false : i1\n";
        source +=
            indent + (LoomText{"func.call "} + SymbolRef{"text.output_check"} +
                      "(%invalid) : (i1)\n");
        source += indent + "%zero = scalar.constant 0 : i64\n";
        source +=
            indent +
            "scf.yield %zero, %previous, %previous, %state : i64, i64, i64, i64\n";
      });
  source += "  func.return %k0, %b0, %e0, %s0 : i64, i64, i64, i64\n}\n";
  source += module.Functions(
      {"text.output_initial"},
      LoomText{"\nfunc.def public inline "} + SymbolRef{"text.output_initial"} +
          "(%format: i64, %startup: i64) -> (i64) {\n  %ordinary = func.call " +
          SymbolRef{"generated_output.initial"} +
          R"LOOM((%format, %startup) : (i64, i64) -> (i64)
  %mask = scalar.constant -8 : i64
  %six = scalar.constant 6 : i64
  %upper = scalar.andi %ordinary, %mask : i64
  %framed = scalar.ori %upper, %six : i64
  %false = scalar.constant false : i1
)LOOM");
  std::string framed = "%false";
  for (size_t i = 0; i < analysis.alternatives.size(); ++i) {
    if (!analysis.alternatives[i].messages)
      continue;
    const auto n = std::to_string(i);
    source += "  %id" + n + " = scalar.constant " + n + " : i64\n";
    source += "  %is" + n + " = scalar.cmpi eq, %format, %id" + n + " : i64\n";
    source +=
        "  %framed" + n + " = scalar.ori " + framed + ", %is" + n + " : i1\n";
    framed = "%framed" + n;
  }
  source += "  %result = scf.select " + framed +
            ", %framed, %ordinary : i64\n  func.return %result : i64\n}\n";
  if (dialect_pair) {
    source += TaggedEmitter(module, 0, tagged_tools.tagged, false).Emit();
    module.Literal("generated_output.parser.tagged_prefix", tagged_prefix);
  }
  source += module.Functions(
      {"parse_tools"},
      LoomText{"\nfunc.def public "} + SymbolRef{"parse_tools"} +
          "(%schemas: buffer, %response: buffer, %truncated: i64) -> (buffer) {\n");
  // Incomplete-tail and malformed-record behavior belongs to the shared
  // source-qualified dialect. Neither hook argument permits request routing.
  if (dialect_pair) {
    for (const auto *key :
         {"open", "close", "name", "arguments", "tagged_prefix"})
      source += "  %" + std::string(key) + " = global.load " +
                SymbolRef{std::string("generated_output.parser.") + key} +
                " : buffer\n";
    source +=
        "  %json_arguments = scalar.constant " +
        std::string(json_tools.json_argument_wire == TextJsonArgumentWire::Json
                        ? "true"
                        : "false") +
        " : i1\n";
    source +=
        (LoomText{R"LOOM(
  %zero = index.constant 0 : offset
  %zero64 = scalar.constant 0 : i64
  %limited = scalar.cmpi ne, %truncated, %zero64 : i64
  %empty_calls = buffer.constant utf8("[]") : buffer
  %object = buffer.constant utf8("{") : buffer
  %trimmed = func.call )LOOM"} +
         SymbolRef{"text.trim"} + R"LOOM((%response) : (buffer) -> (buffer)
  %size = buffer.length %trimmed
  %envelope = func.call )LOOM" +
         SymbolRef{"text.at"} +
         R"LOOM((%trimmed, %zero, %open) : (buffer, offset, buffer) -> (i1)
  %calls = scf.if %envelope -> (buffer) {
    %open_size = buffer.length %open
    %body = func.call )LOOM" +
         SymbolRef{"output_schema.skip"} +
         R"LOOM((%trimmed, %open_size) : (buffer, offset) -> (offset)
    %json = func.call )LOOM" +
         SymbolRef{"text.at"} +
         R"LOOM((%trimmed, %body, %object) : (buffer, offset, buffer) -> (i1)
    %tagged = func.call )LOOM" +
         SymbolRef{"text.at"} +
         R"LOOM((%trimmed, %body, %tagged_prefix) : (buffer, offset, buffer) -> (i1)
    %known = scalar.ori %json, %tagged : i1
    %parsed = scf.if %known -> (buffer) {
      %selected = scf.if %json -> (buffer) {
        %result = func.call )LOOM" +
         SymbolRef{"output_json.parse_json_calls"} +
         R"LOOM((%schemas, %response, %open, %close, %name, %arguments, %json_arguments) : (buffer, buffer, buffer, buffer, buffer, buffer, i1) -> (buffer)
        scf.yield %result : buffer
      } else {
        %result = func.call )LOOM" +
         SymbolRef{"generated_output.tagged.0"} +
         R"LOOM((%schemas, %response) : (buffer, buffer) -> (buffer)
        scf.yield %result : buffer
      }
      scf.yield %selected : buffer
    } else {
      %tail = func.call )LOOM" +
         SymbolRef{"text.slice"} +
         R"LOOM((%trimmed, %body, %size) : (buffer, offset, offset) -> (buffer)
      %tag_partial = func.call )LOOM" +
         SymbolRef{"text.at"} +
         R"LOOM((%tagged_prefix, %zero, %tail) : (buffer, offset, buffer) -> (i1)
      %object_partial = func.call )LOOM" +
         SymbolRef{"text.at"} +
         R"LOOM((%object, %zero, %tail) : (buffer, offset, buffer) -> (i1)
      %partial = scalar.ori %tag_partial, %object_partial : i1
      %pending = scalar.andi %limited, %partial : i1
      func.call )LOOM" +
         SymbolRef{"text.output_check"} + R"LOOM((%pending) : (i1)
      scf.yield %empty_calls : buffer
    }
    scf.yield %parsed : buffer
  } else {
    %empty = index.cmp eq, %size, %zero : offset
    %prefix = func.call )LOOM" +
         SymbolRef{"text.at"} +
         R"LOOM((%open, %zero, %trimmed) : (buffer, offset, buffer) -> (i1)
    %partial = scalar.andi %limited, %prefix : i1
    %valid = scalar.ori %empty, %partial : i1
    func.call )LOOM" +
         SymbolRef{"text.output_check"} + R"LOOM((%valid) : (i1)
    scf.yield %empty_calls : buffer
  }
  func.return %calls : buffer
)LOOM");
  } else if (tools.kind == TextToolKind::None) {
    source += "  %empty = buffer.constant utf8(\"[]\") : buffer\n"
              "  func.return %empty : buffer\n";
  } else if (tools.kind == TextToolKind::JsonEnvelope) {
    for (const auto *key : {"open", "close", "name", "arguments"})
      source += "  %" + std::string(key) + " = global.load " +
                SymbolRef{std::string("generated_output.parser.") + key} +
                " : buffer\n";
    source += "  %json_arguments = scalar.constant " +
              std::string(tools.json_argument_wire == TextJsonArgumentWire::Json
                              ? "true"
                              : "false") +
              " : i1\n";
    if (!tools.name_boundary.empty()) {
      source +=
          (LoomText{"\n  %boundary = global.load "} +
           SymbolRef{"generated_output.parser.boundary"} +
           " : buffer\n  %calls = func.call " +
           SymbolRef{"output_json.parse_named_json_calls"} +
           R"LOOM((%schemas, %response, %open, %boundary, %close, %name, %arguments) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  func.return %calls : buffer
)LOOM");
    } else {
      source +=
          (LoomText{"\n  %calls = func.call "} +
           SymbolRef{"output_json.parse_json_calls"} +
           R"LOOM((%schemas, %response, %open, %close, %name, %arguments, %json_arguments) : (buffer, buffer, buffer, buffer, buffer, buffer, i1) -> (buffer)
  func.return %calls : buffer
)LOOM");
    }

  } else if (tools.kind == TextToolKind::NamedArguments) {
    source += LoomText{"  %prefix = global.load "} +
              SymbolRef{"generated_output.parser.name_prefix"} + " : buffer\n" +
              "  %boundary = global.load " +
              SymbolRef{"generated_output.parser.name_boundary"} +
              " : buffer\n" + "  %calls = func.call " +
              SymbolRef{"output_json.parse_named_arguments"} +
              "(%schemas, %response, %prefix, %boundary) : "
              "(buffer, buffer, buffer, buffer) -> (buffer)\n"
              "  func.return %calls : buffer\n";
  } else if (tools.kind == TextToolKind::FencedJson) {
    for (const auto *key : {"prefix", "boundary", "close"})
      source += "  %" + std::string(key) + " = global.load " +
                SymbolRef{std::string("generated_output.parser.") + key} +
                " : buffer\n";
    source += LoomText{"  %calls = func.call "} +
              SymbolRef{"output_json.parse_fenced_calls"} +
              " (%schemas, %response, %prefix, %boundary, %close) : "
              "(buffer, buffer, buffer, buffer, buffer) -> (buffer)\n"
              "  func.return %calls : buffer\n";
  } else if (tools.kind == TextToolKind::JsonLikeMapping) {
    for (const auto *key :
         {"prefix", "boundary", "suffix", "string_open", "string_close"})
      source += "  %" + std::string(key) + " = global.load " +
                SymbolRef{std::string("generated_output.parser.") + key} +
                " : buffer\n";
    source += std::string("  %python_none = scalar.constant ") +
              (tools.tagged.value_codec.python_none ? "true" : "false") +
              " : i1\n";
    source +=
        (LoomText{"  %calls = func.call "} +
         SymbolRef{"output_json.parse_like_calls"} +
         R"LOOM((%schemas, %response, %prefix, %boundary, %suffix, %string_open, %string_close, %python_none) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, i1) -> (buffer)
  func.return %calls : buffer
)LOOM");
  } else if (tools.kind == TextToolKind::CallNotation) {
    for (const auto *key : {"open", "close", "call_separator", "arg_separator"})
      source += "  %" + std::string(key) + " = global.load " +
                SymbolRef{std::string("generated_output.parser.") + key} +
                " : buffer\n";
    source +=
        (LoomText{"\n  %calls = func.call "} +
         SymbolRef{"output_json.parse_call_notation"} +
         R"LOOM((%schemas, %response, %open, %close, %call_separator, %arg_separator) : (buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  func.return %calls : buffer
)LOOM");
  } else {
    if (!tools.tagged.restore_header.empty()) {
      source +=
          (LoomText{"\n  %restore = global.load "} +
           SymbolRef{"generated_output.parser.restore_header"} +
           R"LOOM( : buffer
  %empty = buffer.constant utf8("") : buffer
  %zero = index.constant 0 : offset
  %size = buffer.length %response
  %nonempty = index.cmp ne, %size, %zero : offset
  %prefix = scf.select %nonempty, %restore, %empty : buffer
  %wire = func.call )LOOM" +
           SymbolRef{"text.join8"} +
           R"LOOM((%prefix, %response, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
)LOOM");
    }
    source += (LoomText{"  %calls = func.call "} +
               SymbolRef{"generated_output.tagged.0"} + "(%schemas, ") +
              std::string(tools.tagged.restore_header.empty() ? "%response"
                                                              : "%wire") +
              ") : (buffer, buffer) -> (buffer)\n";
    source += R"(
  func.return %calls : buffer
)";
  }
  source += "}\n";
  if (!module.Publish(generated, diagnostic))
    return false;
  *out = std::move(generated);
  if (diagnostic)
    *diagnostic = Diagnostic{};
  return true;
}
} // namespace hrx::text::serve
