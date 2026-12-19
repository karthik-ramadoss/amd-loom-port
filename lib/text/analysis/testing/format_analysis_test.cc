// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/parser.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/loom_builder.h"
#include "lib/text/analysis/selector.h"
#include "lib/text/analysis/format_analysis.h"
#include "lib/jinja/native/template_runner.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/serve/pattern_lowering.h"
#include "lib/text/serve/template_analysis.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

namespace hrx::text::analysis {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace hrx::text::serve;
namespace {

std::filesystem::path SourceRoot() {
  if (const char *root = std::getenv("LOOM_PORT_FORMAT_SOURCE_ROOT"))
    return root;
  const char *runfiles = std::getenv("TEST_SRCDIR");
  const char *workspace = std::getenv("TEST_WORKSPACE");
  EXPECT_NE(runfiles, nullptr);
  EXPECT_NE(workspace, nullptr);
  return std::filesystem::path(runfiles ? runfiles : "") /
         (workspace ? workspace : "");
}

std::string Quote(std::string_view text) {
  constexpr char hex[] = "0123456789abcdef";
  std::string result = "\"";
  for (unsigned char c : text) {
    if (c == '\\' || c == '"') {
      result += '\\';
      result += static_cast<char>(c);
    } else if (c < 32) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 15];
    } else {
      result += static_cast<char>(c);
    }
  }
  return result + '"';
}

std::string Literal(std::string_view text) {
  return "{{ " + Quote(text) + " }}";
}

std::string Frame(std::string_view body,
                  std::string_view generation = "{{ '<turn>assistant:' }}") {
  return "{% for m in messages %}{% if m.role == 'assistant' %}"
         "{{ '<turn>assistant:' }}" +
         std::string(body) +
         "{{ '</turn>' }}{% endif %}{% endfor %}"
         "{% if add_generation_prompt %}" +
         std::string(generation) + "{% endif %}";
}

std::string JsonCallsEncodedKeys(std::string_view name_key,
                                 std::string_view argument_key,
                                 std::string_view open,
                                 std::string_view close) {
  return "{% if m.tool_calls %}{% for c in m.tool_calls %}" +
         Literal(std::string(open) + "{" + std::string(name_key) + ":") +
         "{{ c.function.name | tojson }}" +
         Literal("," + std::string(argument_key) + ":") +
         "{{ c.function.arguments | tojson }}" +
         Literal("}" + std::string(close)) + "{% endfor %}{% endif %}";
}

std::string JsonCalls(std::string_view name_key = "name",
                      std::string_view argument_key = "arguments",
                      std::string_view open = "<call>",
                      std::string_view close = "</call>") {
  return JsonCallsEncodedKeys(Quote(name_key), Quote(argument_key), open,
                              close);
}

std::string TaggedCalls(bool named, std::string_view value) {
  return "{% if m.tool_calls %}{% for c in m.tool_calls %}" +
         Literal(named ? "<run><action=" : "<run>") + "{{ c.function.name }}" +
         (named ? Literal(">") : "") +
         "{% for k,v in c.function.arguments.items() %}" +
         Literal(named ? "<input=" : "<key>") + "{{ k }}" +
         Literal(named ? ">\n" : "</key><value>") + std::string(value) +
         Literal(named ? "\n</input>" : "</value>") + "{% endfor %}" +
         Literal(named ? "</action></run>" : "</run>") +
         "{% endfor %}{% endif %}";
}

std::unique_ptr<PreparedTemplate>
PrepareProduct(const GeneratedTemplate &generated, bool bytecode) {
  const char *scratch = std::getenv("TEST_TMPDIR");
  EXPECT_NE(scratch, nullptr);
  if (!scratch)
    return nullptr;
  std::unique_ptr<PreparedTemplate> result;
  std::string error;
  if (!PreparedTemplate::Prepare(generated, SourceRoot().string(), scratch,
                                 bytecode, &result, &error))
    ADD_FAILURE() << error;
  return result;
}

// Existing source-analysis fixtures describe workers as JSON fields. This
// test-only entry extracts them before invoking the real six-operand selector.
std::unique_ptr<PreparedTemplate>
PrepareSelection(std::string_view source, const Template &slice, bool bytecode,
                 const TextFormatAnalysis *adaptation = nullptr) {
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  const bool compiled =
      adaptation
          ? CompileAdaptationSelector(source, "analysis-regression.jinja",
                                      *adaptation, &generated, &diagnostic)
          : CompileTemplateSelector(source, "analysis-regression.jinja", slice,
                                    &generated, &diagnostic);
  if (!compiled) {
    ADD_FAILURE() << diagnostic.line << ':' << diagnostic.column << ':'
                  << diagnostic.message;
    return nullptr;
  }
  if (adaptation) {
    const std::array<std::string, 4> names{
        adaptation->adaptation_message_binding,
        adaptation->adaptation_message_index_binding,
        adaptation->adaptation_call_binding,
        adaptation->adaptation_call_index_binding};
    for (size_t i = 0; i < names.size(); ++i)
      generated.source +=
          hrx::jinja::internal::LoomModuleBuilder::LiteralDeclaration(
              {{"fixture.worker." + std::to_string(i)}, names[i]});
    GeneratedTemplate fixture;
    fixture.entrypoint = "test.adaptation_fixture";
    fixture.source = R"(
func.decl @jinja.get(%a0: buffer, %a1: i64, %a2: buffer) -> (buffer, i64)
func.decl @jinja.tointeger(%a0: buffer, %a1: i64) -> (i64)
func.def public @test.adaptation_fixture(%environment: buffer) -> (i64, i64) {
  %mapping = scalar.constant 2 : i64
  %undefined = scalar.constant 7 : i64
  %zero = scalar.constant 0 : i64
  %object = buffer.constant utf8("{}") : buffer
  %mk = global.load @fixture.worker.0 : buffer
  %mik = global.load @fixture.worker.1 : buffer
  %ck = global.load @fixture.worker.2 : buffer
  %cik = global.load @fixture.worker.3 : buffer
  %m, %mt = func.call @jinja.get(%environment, %mapping, %mk) : (buffer, i64, buffer) -> (buffer, i64)
  %mi, %mit = func.call @jinja.get(%environment, %mapping, %mik) : (buffer, i64, buffer) -> (buffer, i64)
  %c, %ct = func.call @jinja.get(%environment, %mapping, %ck) : (buffer, i64, buffer) -> (buffer, i64)
  %ci, %cit = func.call @jinja.get(%environment, %mapping, %cik) : (buffer, i64, buffer) -> (buffer, i64)
  %has_message = scalar.cmpi ne, %mt, %undefined : i64
  %message = scf.select %has_message, %m, %object : buffer
  %has_mi = scalar.cmpi ne, %mit, %undefined : i64
  %message_index = scf.if %has_mi -> (i64) {
    %index = func.call @jinja.tointeger(%mi, %mit) : (buffer, i64) -> (i64)
    scf.yield %index : i64
  } else { scf.yield %zero : i64 }
  %has_call = scalar.cmpi ne, %ct, %undefined : i64
  %has_ci = scalar.cmpi ne, %cit, %undefined : i64
  %call_index = scf.if %has_ci -> (i64) {
    %index = func.call @jinja.tointeger(%ci, %cit) : (buffer, i64) -> (i64)
    scf.yield %index : i64
  } else { scf.yield %zero : i64 }
  %mask, %mode = func.call @jinja.select_adaptation(%environment, %message, %message_index, %c, %call_index, %has_call) : (buffer, buffer, i64, buffer, i64, i1) -> (i64, i64)
  func.return %mask, %mode : i64, i64
}
)";
    GeneratedTemplate combined;
    if (!CombineGeneratedTemplates({generated, fixture}, fixture.entrypoint,
                                   &combined, &diagnostic)) {
      ADD_FAILURE() << diagnostic.message;
      return nullptr;
    }
    generated = std::move(combined);
  }
  return PrepareProduct(generated, bytecode);
}

std::string Environment(std::string_view extra = {}) {
  return "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"}],"
         "\"tools\":[],\"add_generation_prompt\":true" +
         std::string(extra) + "}";
}

bool Select(PreparedTemplate &prepared, std::string_view environment,
            int64_t *id, int64_t *mode) {
  std::string error;
  const bool selected = prepared.SelectFormat(environment, id, mode, &error);
  EXPECT_TRUE(selected) << error;
  return selected;
}

std::string WorkerEnvironment(const TextFormatAnalysis &analysis,
                              std::string_view base, std::string_view message,
                              size_t message_index, std::string_view call,
                              size_t call_index) {
  if (base.empty() || base.back() != '}') {
    ADD_FAILURE() << "worker fixture requires a complete request object";
    return {};
  }
  return std::string(base.substr(0, base.size() - 1)) + "," +
         Quote(analysis.adaptation_message_binding) + ":" +
         std::string(message) + "," +
         Quote(analysis.adaptation_message_index_binding) + ":" +
         std::to_string(message_index) + "," +
         Quote(analysis.adaptation_call_binding) + ":" + std::string(call) +
         "," + Quote(analysis.adaptation_call_index_binding) + ":" +
         std::to_string(call_index) + "}";
}

std::string ConditionalArgumentCalls(std::string_view condition) {
  return "{% set message_index = loop.index0 %}"
         "{% if m.tool_calls %}{% for c in m.tool_calls %}"
         "{{ '<call>{\"name\":' }}{{ c.function.name | tojson }}"
         "{{ ',\"arguments\":' }}{% if " +
         std::string(condition) +
         " %}{% for inspected_key, inspected_value in "
         "c.function.arguments.items() %}{% endfor %}"
         "{{ c.function.arguments | tojson }}{% else %}"
         "{% if c.function.arguments is string %}{{ c.function.arguments }}"
         "{% else %}{{ c.function.arguments | tojson }}{% endif %}"
         "{% endif %}{{ '}</call>' }}{% endfor %}{% endif %}";
}

bool HasLiteral(const std::vector<TextFormatPart> &parts,
                std::string_view fragment) {
  for (const auto &part : parts) {
    if ((part.capture == TextCapture::Literal &&
         part.literal.find(fragment) != std::string::npos) ||
        HasLiteral(part.body, fragment) || HasLiteral(part.otherwise, fragment))
      return true;
  }
  return false;
}

bool HasCapture(const std::vector<TextFormatPart> &parts, TextCapture capture) {
  for (const auto &part : parts)
    if (part.capture == capture || HasCapture(part.body, capture) ||
        HasCapture(part.otherwise, capture))
      return true;
  return false;
}

bool RefersTo(const Expr &expression, TextCapture capture,
              const TextFormatAnalysis &analysis) {
  const auto found = analysis.predicate_bindings.find(expression.text);
  if (expression.kind == Expr::Kind::Name &&
      found != analysis.predicate_bindings.end() && found->second == capture)
    return true;
  return std::any_of(
      expression.args.begin(), expression.args.end(),
      [&](const Expr &child) { return RefersTo(child, capture, analysis); });
}

bool HasChoiceFor(const std::vector<TextFormatPart> &parts, TextCapture capture,
                  const TextFormatAnalysis &analysis) {
  for (const auto &part : parts)
    if ((part.capture == TextCapture::Choice &&
         RefersTo(part.predicate, capture, analysis)) ||
        HasChoiceFor(part.body, capture, analysis) ||
        HasChoiceFor(part.otherwise, capture, analysis))
      return true;
  return false;
}

void ExpectJsonFields(const TextFormatAlternative &format,
                      std::string_view name, std::string_view arguments) {
  EXPECT_EQ(format.tools.kind, TextToolKind::JsonEnvelope);
  EXPECT_EQ(format.tools.name_field, name);
  EXPECT_EQ(format.tools.arguments_field, arguments);
  EXPECT_TRUE(format.tools.json_argument_wire.has_value());
}

std::string ReadSource(const char *path) {
  std::ifstream input(SourceRoot() / path);
  EXPECT_TRUE(input) << path;
  return std::string(std::istreambuf_iterator<char>(input), {});
}

TextFormatBindings Globals() {
  TextFormatBindings bindings;
  bindings.strings["bos_token"] = "<explicit-bos>";
  bindings.strings["eos_token"] = "<explicit-eos>";
  return bindings;
}

TEST(TextFormatAnalysisTest, SelectorLiteralPairHasNoJsonRoundtrip) {
  const std::string source = "{{ [9223372036854775807, 2] }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic)) << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplateSelector(source, "scalar-pair.jinja", ast,
                                      &generated, &diagnostic))
      << diagnostic.message;
  // These operations can be required by prelude expressions, but a literal
  // result needs none of them solely to cross the two-scalar return ABI.
  for (const char *helper :
       {"@jinja.tojson(", "@jinja.index(", "@jinja.length(",
        "@jinja.tointeger(", "@jinja.integer("})
    EXPECT_EQ(generated.source.find(helper), std::string::npos) << helper;
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(Select(*prepared, "{}", &id, &mode));
    EXPECT_EQ(id, INT64_MAX);
    EXPECT_EQ(mode, 2);
  }
}

TEST(TextFormatAnalysisTest, ScalarSelectorKeepsGenerationAndPreludeScopes) {
  const std::string source =
      "{% macro label() %}ok{% endmacro %}"
      "{% set captured %}{{ label() }}{% endset %}"
      "{% set ns = namespace(n=0) %}"
      "{% for value in values if value %}{% if value %}"
      "{% set ns.n = ns.n + 1 %}{% endif %}{% else %}"
      "{% set ns.n = 7 %}{% endfor %}"
      "{% generation %}{% if fail %}{{ raise_exception('selector failure') }}"
      "{% elif captured == 'ok' %}{% if ns.n == 1 %}{{ [19, 2] }}"
      "{% else %}{{ [23, 1] }}{% endif %}"
      "{% else %}{{ [29, 0] }}{% endif %}{% endgeneration %}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic)) << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(source, ast, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const auto &item : std::vector<std::pair<std::string, int64_t>>{
             {R"({"values":[false,true],"fail":false})", 19},
             {R"({"values":[],"fail":false})", 23}}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, item.first, &id, &mode));
      EXPECT_EQ(id, item.second);
      EXPECT_EQ(mode, id == 19 ? 2 : 1);
    }
    int64_t id = -41, mode = -42;
    std::string error;
    EXPECT_FALSE(prepared->SelectFormat(R"({"values":[true],"fail":true})", &id,
                                        &mode, &error));
    EXPECT_NE(error.find("selector failure"), std::string::npos);
    EXPECT_EQ(id, -41);
    EXPECT_EQ(mode, -42);
  }
}

TEST(TextFormatAnalysisTest, NativeSelectorOmitsMainTextControlState) {
  const std::string source =
      "{% for value in values %}{% if value %}"
      "{% set ignored = value %}{% endif %}{% else %}"
      "{% set ignored = 0 %}{% endfor %}"
      "{% if selected %}{{ [7, 1] }}{% else %}{{ [9, 0] }}{% endif %}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplateSelector(source, "native-output.jinja", ast,
                                      &generated, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(generated.source.find("@jinja.buf_append8("), std::string::npos);
  EXPECT_EQ(generated.source.find("@jinja.buf_finish("), std::string::npos);
  EXPECT_EQ(generated.source.find("@jinja.concat_extent("), std::string::npos);
  EXPECT_NE(generated.source.find(") -> () {"), std::string::npos);
  EXPECT_NE(generated.source.find("-> (i64, i64, i64) {"), std::string::npos);
  EXPECT_EQ(generated.source.find("-> (buffer, offset, i64, i64, i64) {"),
            std::string::npos);
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const char *environment :
         {R"({"values":[],"selected":true})",
          R"({"values":[false,true],"selected":false})"}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, environment, &id, &mode));
      EXPECT_EQ(
          id, std::string(environment).find("[]") != std::string::npos ? 7 : 9);
    }
  }
}

TEST(TextFormatAnalysisTest,
     NativeSelectorCaptureGenerationKeepsBytesAndErrors) {
  const std::string source =
      "{% macro label(value='a') %}{{ value }}{% endmacro %}"
      "{% set captured %}{% generation %}{{ label() }}"
      "{% for value in values %}{{ value }}{% else %}z{% endfor %}"
      "{% endgeneration %}{% endset %}"
      "{% if captured == 'az' %}{{ [3, 0] }}"
      "{% elif captured == 'axy' %}{{ [5, 1] }}"
      "{% else %}{{ raise_exception('bad capture bytes') }}{% endif %}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(source, ast, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const auto &item : std::vector<std::pair<std::string, int64_t>>{
             {R"({"values":[]})", 3}, {R"({"values":["x","y"]})", 5}}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, item.first, &id, &mode));
      EXPECT_EQ(id, item.second);
    }
    int64_t id = -1, mode = -1;
    std::string error;
    EXPECT_FALSE(
        prepared->SelectFormat(R"({"values":["wrong"]})", &id, &mode, &error));
    EXPECT_NE(error.find("bad capture bytes"), std::string::npos);
  }
}

TEST(TextFormatAnalysisTest, NativeSelectorLoopElseAliasIsLocallyScoped) {
  const std::string source =
      "{% set state=namespace(v=1) %}"
      "{% for item in items %}{% else %}{% set alias=state %}"
      "{% set alias.v=2 %}{% endfor %}"
      "{% if state.v == 2 %}{{ [2,0] }}{% else %}{{ [1,0] }}{% endif %}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(source, ast, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const auto &item : std::vector<std::pair<std::string, int64_t>>{
             {R"({"items":[]})", 2}, {R"({"items":[1]})", 1}}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, item.first, &id, &mode));
      EXPECT_EQ(id, item.second);
    }
  }
}

TEST(TextFormatAnalysisTest, DirectPairLowererKeepsUnprovenTextEffects) {
  // This public lowerer also accepts ASTs without analyzer shape validation.
  // Rendering discarded text must still validate conversions and extents.
  const std::string source = "{{ missing['key'] }}{{ [1, 0] }}";
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplateIntegerPair(source, "fallback-output.jinja", ast,
                                         "test.select", "test.", &generated,
                                         &diagnostic))
      << diagnostic.message;
  EXPECT_NE(generated.source.find("@jinja.concat_extent("), std::string::npos);
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    int64_t id = -1, mode = -1;
    std::string error;
    EXPECT_FALSE(prepared->SelectFormat("{}", &id, &mode, &error));
    EXPECT_FALSE(error.empty());
  }
}

TEST(TextFormatAnalysisTest, IntegerPairLoweringChecksRuntimeEmissionCount) {
  for (const char *source : {"", "{{ [1, 0] }}{{ [2, 0] }}"}) {
    Template ast;
    Diagnostic diagnostic;
    ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic));
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplateIntegerPair(source, "pair-count.jinja", ast,
                                           "test.select", "test.", &generated,
                                           &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto prepared = PrepareProduct(generated, bytecode);
      ASSERT_NE(prepared, nullptr);
      int64_t id = -41, mode = -42;
      std::string error;
      EXPECT_FALSE(prepared->SelectFormat("{}", &id, &mode, &error));
      EXPECT_NE(error.find("selector must emit exactly one integer pair"),
                std::string::npos);
      EXPECT_EQ(id, -41);
      EXPECT_EQ(mode, -42);
    }
  }
}

TEST(TextFormatAnalysisTest, IntegerPairLoweringRejectsMalformedLiteralAst) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate("{{ [1, 0] }}", &ast, &diagnostic));
  for (const char *literal : {"9223372036854775808", "1bad", ""}) {
    ast.body[0].expression.args[0].text = literal;
    GeneratedTemplate generated;
    generated.source = "preserved";
    EXPECT_FALSE(CompileTemplateIntegerPair("", "invalid-pair.jinja", ast,
                                            "test.select", "test.", &generated,
                                            &diagnostic));
    EXPECT_EQ(generated.source, "preserved");
    EXPECT_NE(diagnostic.message.find("i64 integer literals"),
              std::string::npos);
  }
}

TEST(TextFormatAnalysisTest, ConditionalCdataCodecHasFiniteSourceProof) {
  for (
      const std::string condition :
      {"captured is string and ('<' in captured or '&' in captured or '\\n' in captured)",
       "captured is string and ('<' in captured or '&' in captured)",
       "captured is string and ('<' in other or '&' in captured or '\\n' in captured)"}) {
    SCOPED_TRACE(condition);
    Template ast;
    Diagnostic diagnostic;
    const std::string source = "{% if " + condition +
                               " %}{{ '<![CDATA[' }}{{ captured }}{{ ']]>' }}"
                               "{% else %}{{ captured }}{% endif %}";
    ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic)) << diagnostic.message;
    ASSERT_EQ(ast.body.size(), 1u);
    TextFormatAnalysis analysis;
    analysis.predicate_bindings["captured"] = TextCapture::ArgumentValue;
    auto parts = [](const std::vector<Node> &nodes) {
      std::vector<TextFormatPart> result;
      for (const auto &node : nodes) {
        TextFormatPart part;
        if (node.expression.kind == Expr::Kind::String) {
          part.capture = TextCapture::Literal;
          part.literal = node.expression.text;
        } else {
          part.capture = TextCapture::ArgumentValue;
          part.value_expression = node.expression;
        }
        result.push_back(std::move(part));
      }
      return result;
    };
    TextFormatPart part;
    part.capture = TextCapture::Choice;
    part.predicate = ast.body[0].expression;
    part.body = parts(ast.body[0].body);
    part.otherwise = parts(ast.body[0].otherwise);
    TextValueCodec codec;
    std::string error;
    const bool expected = condition.find("other") == std::string::npos &&
                          condition.find("\\n") != std::string::npos;
    EXPECT_EQ(ClassifyTextValueCodec(part, analysis, &codec, &error), expected)
        << error;
    if (expected)
      EXPECT_EQ(codec.wire, TextValueWire::ConditionalCdataStringElseScalar);
  }
}
TEST(TextFormatAnalysisTest, UnknownCodecBranchesShareWireButRetainCoercion) {
  TextFormatAnalysis analysis;
  analysis.predicate_bindings["captured"] = TextCapture::Arguments;
  for (const char *expression : {"captured if flag else captured|string",
                                 "captured|string if flag else captured"}) {
    SCOPED_TRACE(expression);
    Template ast;
    Diagnostic diagnostic;
    ASSERT_TRUE(ParseTemplate(std::string("{{ ") + expression + " }}", &ast,
                              &diagnostic));
    TextFormatPart part;
    part.capture = TextCapture::Arguments;
    part.value_expression = ast.body[0].expression;
    TextValueCodec codec;
    std::string error;
    ASSERT_TRUE(ClassifyTextValueCodec(part, analysis, &codec, &error))
        << error;
    EXPECT_EQ(codec.wire, TextValueWire::RawScalar);

    TextFormatPart choice;
    choice.capture = TextCapture::Choice;
    choice.predicate = part.value_expression.args[0];
    for (size_t arm = 1; arm != 3; ++arm) {
      TextFormatPart child;
      child.capture = TextCapture::Arguments;
      child.value_expression = part.value_expression.args[arm];
      (arm == 1 ? choice.body : choice.otherwise).push_back(child);
    }
    ASSERT_TRUE(ClassifyTextValueCodec(choice, analysis, &codec, &error))
        << error;
    EXPECT_EQ(codec.wire, TextValueWire::RawScalar);

    ASSERT_TRUE(ParseTemplate(std::string("{{ (") + expression + ")|tojson }}",
                              &ast, &diagnostic));
    part.value_expression = ast.body[0].expression;
    codec = {TextValueWire::RawScalar, true};
    EXPECT_FALSE(ClassifyTextValueCodec(part, analysis, &codec, &error));
    EXPECT_EQ(codec.wire, TextValueWire::RawScalar);
    EXPECT_TRUE(codec.trim);
    EXPECT_NE(error.find("transform chain"), std::string::npos);
  }
}

TEST(TextFormatAnalysisTest, MacroParameterRemovalKeepsSamePrefixExternalRoot) {
  constexpr std::string_view source =
      "{% macro frame(x) %}{% if xy.field %}"
      "{{ '<a>' + x.content + '</a>' }}{% else %}"
      "{{ '<b>' + x.content + '</b>' }}{% endif %}{% endmacro %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ frame(m) }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}"
      "{{ '<a>' if xy.field else '<b>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "macro-prefix.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplateSelector(source, "macro-prefix.jinja",
                                      analysis.selector_template, &generated,
                                      &diagnostic))
      << diagnostic.message;
  EXPECT_NE(std::find(generated.external_bindings.begin(),
                      generated.external_bindings.end(), "xy"),
            generated.external_bindings.end());
  EXPECT_EQ(std::find(generated.external_bindings.begin(),
                      generated.external_bindings.end(), "x"),
            generated.external_bindings.end());
}

TEST(TextFormatAnalysisTest, IncrementalMacroMatchingRetainsCallerSemantics) {
  const std::string definitions =
      "{% set state=namespace(n=0) %}"
      "{% macro bump(value) %}{% set state.n=state.n+1 %}{{ value }}{% endmacro %}"
      "{% macro echo(value,suffix='') %}{{ value }}{{ suffix }}{% endmacro %}";
  size_t valid_index = 0;
  std::vector<std::vector<std::string>> expected_endings;
  for (const char *call :
       {"echo(m.content)", "echo(value=m.content)",
        "echo(suffix='',value=m.content)", "echo(m.content,suffix='')"}) {
    SCOPED_TRACE(call);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(
        definitions + Frame(std::string("{{ ") + call + " }}"),
        "macro-matching.jinja", {}, &result, &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(result.alternatives.empty());
    std::vector<std::vector<std::string>> endings;
    std::string signature = std::to_string(result.alternatives.size());
    for (const auto &alternative : result.alternatives) {
      endings.push_back(alternative.frame_endings);
      for (const auto &ending : alternative.frame_endings)
        signature += ";" + ending;
    }
    if (valid_index == 0)
      expected_endings = endings;
    EXPECT_EQ(endings, expected_endings);
    RecordProperty("valid_" + std::to_string(valid_index++), signature);
  }
  size_t index = 0;
  for (const char *call :
       {"echo(m.content,value='duplicate')", "echo(m.content,absent='unknown')",
        "echo(m.content,'','extra')",
        "echo(bump(m.content),absent='after-effect')"}) {
    SCOPED_TRACE(call);
    TextFormatAnalysis result;
    result.alternatives.resize(1);
    result.alternatives[0].frame_endings = {"preserved"};
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(
        definitions + Frame(std::string("{{ ") + call + " }}"),
        "macro-matching.jinja", {}, &result, &diagnostic));
    EXPECT_EQ(result.alternatives[0].frame_endings,
              std::vector<std::string>{"preserved"});
    EXPECT_FALSE(diagnostic.message.empty());
    RecordProperty("invalid_" + std::to_string(index++),
                   diagnostic.message + ":" +
                       std::to_string(diagnostic.offset));
  }
}

TEST(TextFormatAnalysisTest, JsonCodecRecognizesLiteralFormattingOptions) {
  TextFormatAnalysis analysis;
  analysis.predicate_bindings["captured"] = TextCapture::Arguments;
  for (const char *options :
       {"", "(ensure_ascii=False)", "(indent=2)",
        "(indent=2, ensure_ascii=False)", "(False)", "(False, 2)",
        "(ensure_ascii=False, indent=4)", "(False, None)",
        "(indent=none,separators=none)", "(indent=none,separators=(',',':'))",
        "(indent=2,separators=none)",
        "(separators=(',', ':'), ensure_ascii=False)"}) {
    SCOPED_TRACE(options);
    Template ast;
    Diagnostic diagnostic;
    ASSERT_TRUE(ParseTemplate(
        std::string("{{ captured|tojson") + options + " }}", &ast, &diagnostic))
        << diagnostic.message;
    ASSERT_EQ(ast.body.size(), 1u);
    TextFormatPart part;
    part.capture = TextCapture::Arguments;
    part.value_expression = ast.body[0].expression;
    TextValueCodec codec;
    std::string error;
    ASSERT_TRUE(ClassifyTextValueCodec(part, analysis, &codec, &error))
        << error;
    EXPECT_EQ(codec.wire, TextValueWire::Json);
    EXPECT_FALSE(codec.trim);
  }
  for (const char *options :
       {"(ensure_ascii=True)", "(2)", "(4)", "(indent=width)",
        "(indent=2, separators=(',', ':'))"}) {
    SCOPED_TRACE(options);
    Template ast;
    Diagnostic diagnostic;
    ASSERT_TRUE(ParseTemplate(
        std::string("{{ captured|tojson") + options + " }}", &ast, &diagnostic))
        << diagnostic.message;
    TextFormatPart part;
    part.capture = TextCapture::Arguments;
    part.value_expression = ast.body[0].expression;
    TextValueCodec codec{TextValueWire::RawScalar, true};
    std::string error;
    EXPECT_FALSE(ClassifyTextValueCodec(part, analysis, &codec, &error));
    EXPECT_EQ(codec.wire, TextValueWire::RawScalar);
    EXPECT_TRUE(codec.trim);
    EXPECT_FALSE(error.empty());
  }
}

TEST(TextFormatAnalysisTest, QuotedCodecProvesAllSourceBranchesAndEscapeOrder) {
  const std::string source =
      R"JINJA({{ ("'" + (v|replace("\\", "\\\\")|replace("'", "\\'")|replace("\n", "\\n")|replace("\r", "\\r")) + "'") if v is string else (v|tojson if v is mapping or v is iterable else v|string) }})JINJA";
  TextFormatAnalysis bindings;
  bindings.predicate_bindings["v"] = TextCapture::ArgumentValue;
  auto classify = [&](std::string_view text, TextValueCodec *codec) {
    Template ast;
    Diagnostic diagnostic;
    EXPECT_TRUE(ParseTemplate(text, &ast, &diagnostic)) << diagnostic.message;
    if (ast.body.size() != 1)
      return false;
    TextFormatPart part;
    part.capture = TextCapture::ArgumentValue;
    part.value_expression = ast.body.front().expression;
    std::string error;
    return ClassifyTextValueCodec(part, bindings, codec, &error);
  };
  TextValueCodec codec;
  ASSERT_TRUE(classify(source, &codec));
  EXPECT_EQ(codec.wire, TextValueWire::QuotedStringJsonContainersElseScalar);
  for (const auto &[before, after] :
       std::vector<std::pair<std::string, std::string>>{
           {"v|tojson if", "v|string if"},
           {"else v|string", "else v|tojson"},
           {R"(replace("\n", "\\n")|replace("\r", "\\r"))",
            R"(replace("\r", "\\r")|replace("\n", "\\n"))"}}) {
    auto changed = source;
    const auto at = changed.find(before);
    ASSERT_NE(at, std::string::npos);
    changed.replace(at, before.size(), after);
    EXPECT_FALSE(classify(changed, &codec)) << changed;
  }
}

std::string JoinedCallList() {
  return R"JINJA(
{%- macro value(v) -%}
{%- if v is string -%}
{{- "'" + (v|replace("\\", "\\\\")|replace("'", "\\'")|replace("\n", "\\n")|replace("\r", "\\r")) + "'" -}}
{%- elif v is mapping or v is iterable -%}{{- v|tojson -}}
{%- else -%}{{- v|string -}}{%- endif -%}
{%- endmacro -%}
{%- macro calls(items) -%}
{%- set acc = namespace(parts=[]) -%}
{%- for c in items -%}
{%- set args = namespace(parts=[]) -%}
{%- for k,v in c.function.arguments.items() -%}
{%- set args.parts = args.parts + [k + "=" + value(v)] -%}
{%- endfor -%}
{%- set acc.parts = acc.parts + [c.function.name + "(" + (args.parts|join(", ")) + ")"] -%}
{%- endfor -%}
{{- "<invoke>[" + (acc.parts|join(", ")) + "]</invoke>" -}}
{%- endmacro -%}
)JINJA" +
         Frame(
             "{{m.content}}{% if m.tool_calls %}{{ calls(m.tool_calls) }}{% endif %}");
}

TEST(TextFormatAnalysisTest, JoinedCallsRetainSourceRepetitions) {
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(JoinedCallList(), "joined-calls.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  bool calls = false;
  for (const auto &format : result.alternatives) {
    if (format.tools.kind == TextToolKind::None)
      continue;
    calls = true;
    EXPECT_EQ(format.tools.kind, TextToolKind::CallNotation);
    EXPECT_EQ(format.tools.open, "<invoke>[");
    EXPECT_EQ(format.tools.close, "]</invoke>");
    EXPECT_EQ(format.tools.repeat_separator, ", ");
    EXPECT_EQ(format.tools.argument_separator, ", ");
    EXPECT_EQ(format.frame_suffix, "</turn>");
  }
  EXPECT_TRUE(calls);
}

TEST(TextFormatAnalysisTest,
     JoinedCallRecipeMatchesOriginalForEmptyAndRepeatedValues) {
  const auto source = JoinedCallList();
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "joined-recipe.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate original;
  ASSERT_TRUE(
      CompileTemplate(source, "joined-recipe.jinja", &original, &diagnostic))
      << diagnostic.message;
  auto source_reference = PrepareProduct(original, false);
  auto bytecode_reference = PrepareProduct(original, true);
  ASSERT_NE(source_reference, nullptr);
  ASSERT_NE(bytecode_reference, nullptr);
  for (const auto &format : analysis.alternatives) {
    hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
    Template ast;
    std::string error;
    ASSERT_TRUE(builder.Build(format, &ast, &error)) << error;
    GeneratedTemplate product;
    ASSERT_TRUE(CompileTemplateRenderer(source, "joined-recipe.jinja", ast,
                                        &product, &diagnostic))
        << diagnostic.message;
    auto source_recipe = PrepareProduct(product, false);
    auto bytecode_recipe = PrepareProduct(product, true);
    ASSERT_NE(source_recipe, nullptr);
    ASSERT_NE(bytecode_recipe, nullptr);
    for (
        const char *calls :
        {"[]", R"([{"function":{"name":"f","arguments":{}}}])",
         R"([{"function":{"name":"f","arguments":{"s":"a, b\n\\n","j":[1,true,null]}}},{"function":{"name":"g","arguments":{"n":null}}}])"}) {
      const std::string assistant =
          R"({"role":"assistant","content":"A","tool_calls":)" +
          std::string(calls) + "}";
      const auto env =
          R"({"add_generation_prompt":false,"messages":[)" + assistant + "]";
      const auto reference_environment = env + "}";
      const auto recipe_environment = env + "," +
                                      Quote(builder.assistant_binding()) + ":" +
                                      assistant + "}";
      std::string source_expected, bytecode_expected;
      std::string source_actual, bytecode_actual;
      ASSERT_TRUE(source_reference->Render(reference_environment,
                                           &source_expected, &error))
          << error;
      ASSERT_TRUE(bytecode_reference->Render(reference_environment,
                                             &bytecode_expected, &error))
          << error;
      ASSERT_TRUE(
          source_recipe->Render(recipe_environment, &source_actual, &error))
          << error;
      ASSERT_TRUE(
          bytecode_recipe->Render(recipe_environment, &bytecode_actual, &error))
          << error;
      EXPECT_EQ(source_actual, source_expected);
      EXPECT_EQ(bytecode_actual, bytecode_expected);
      EXPECT_EQ(bytecode_actual, source_actual);
    }
  }
}

TEST(TextFormatAnalysisTest, QuotedCallCodecDoesNotLeakIntoTaggedParsers) {
  const auto fixture = JoinedCallList();
  const auto end = fixture.find("{%- macro calls(items) -%}");
  ASSERT_NE(end, std::string::npos);
  const auto source =
      fixture.substr(0, end) +
      Frame("{{m.content}}" + TaggedCalls(true, "{{value(v)}}"));
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "quoted-tagged.jinja", {}, &result,
                                 &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "quoted string values require the call-notation decoder");
}

TEST(TextFormatAnalysisTest, JoinedCallsRetainTheirEntireLiteralOpening) {
  for (const auto &opening :
       {std::string("Dispatch <invoke>["), std::string("Dispatch["),
        std::string("<turn>assistant:Dispatch[")}) {
    auto source = JoinedCallList();
    const auto at = source.find("<invoke>[");
    ASSERT_NE(at, std::string::npos);
    source.replace(at, std::string("<invoke>[").size(), opening);
    const auto close = source.find("]</invoke>");
    ASSERT_NE(close, std::string::npos);
    const auto ending =
        opening.find('<') == std::string::npos ? "]End" : "]</invoke>";
    source.replace(close, std::string("]</invoke>").size(), ending);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "literal-opening.jinja", {}, &result,
                                  &diagnostic))
        << diagnostic.message;
    bool found = false;
    for (const auto &format : result.alternatives) {
      if (format.tools.kind == TextToolKind::None)
        continue;
      found = true;
      EXPECT_EQ(format.tools.kind, TextToolKind::CallNotation);
      EXPECT_EQ(format.tools.open, opening);
      EXPECT_EQ(format.tools.close, ending);
    }
    EXPECT_TRUE(found);
  }
}

TEST(TextFormatAnalysisTest, JoinedCallElementCannotReplayExternalMacroWrites) {
  for (
      const char *writes :
      {"{% set observed.n=observed.n+1 %}",
       "{% set observed.n=observed.n+1 %}{% set observed=namespace(n=0) %}",
       "{% if v is string %}{% set observed=namespace(n=0) %}{% endif %}{% set observed.n=observed.n+1 %}"}) {
    SCOPED_TRACE(writes);
    auto source = JoinedCallList();
    const auto at = source.find("{%- macro value(v) -%}");
    ASSERT_NE(at, std::string::npos);
    source.insert(at + std::string("{%- macro value(v) -%}").size(), writes);
    source = "{% set observed=namespace(n=0) %}" + source;
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "effectful-element.jinja", {},
                                   &result, &diagnostic));
  }
}

TEST(TextFormatAnalysisTest,
     JoinedCallsRejectEscapingAndConditionalAccumulators) {
  for (
      const auto &[before, after] :
      std::vector<std::pair<std::string, std::string>>{
          {"set args.parts = args.parts + [k + \"=\" + value(v)]",
           "if k %}{% set args.parts = args.parts + [k + \"=\" + value(v)] %}{% endif"},
          {"set args = namespace(parts=[])",
           "set args = namespace(parts=[]) %}{% set alias = args"},
          {"set args.parts = args.parts + [k + \"=\" + value(v)]",
           "set args.parts = args.parts + [k + \"=\" + value(v)] %}{{ 'extra' }}{% set unused=0"}}) {
    std::string source = JoinedCallList();
    const auto at = source.find(before);
    ASSERT_NE(at, std::string::npos);
    source.replace(at, before.size(), after);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    Template ast;
    ASSERT_TRUE(ParseTemplate(source, &ast, &diagnostic)) << diagnostic.message;
    EXPECT_FALSE(AnalyzeTextFormat(source, "nonprivate-list.jinja", {}, &result,
                                   &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest, BareToolTerminalDoesNotReplaceContentClosure) {
  const char *source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' }}{% if 'tool_calls' in m %}"
      "{% set call = m.tool_calls[0].function %}"
      "{{ '{\"name\":' }}{{ call.name|tojson }}"
      "{{ ',\"arguments\":' }}{{ call.arguments|tojson }}"
      "{{ '}<tool-end>' }}{% else %}{{ m.content + '<plain-end>' }}"
      "{% endif %}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "distinct-bare-tool-terminal.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives) {
    EXPECT_EQ(format.frame_suffix, "<plain-end>");
    EXPECT_EQ(format.tools.kind, TextToolKind::None);
    EXPECT_TRUE(format.ambiguous_bare_json_tools);
    EXPECT_TRUE(format.historical_single_call);
    EXPECT_EQ(format.historical_frame_suffix, "-end>");
    EXPECT_TRUE(HasLiteral(format.assistant_pattern, "<plain-end>"));
    EXPECT_TRUE(HasLiteral(format.assistant_pattern, "}<tool-end>"));
  }
}

TEST(TextFormatAnalysisTest, ConflictingContentClosuresAreNotToolAlternatives) {
  const char *source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' }}{% if 'tool_calls' in m %}"
      "{% set call = m.tool_calls[0].function %}"
      "{{ '{\"name\":' }}{{ call.name|tojson }}"
      "{{ ',\"arguments\":' }}{{ call.arguments|tojson }}{{ '}<tool-end>' }}"
      "{% elif m.content %}{{ m.content + '<first-end>' }}"
      "{% else %}{{ m.content + '<other-end>' }}{% endif %}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  TextFormatAnalysis result;
  result.alternatives.push_back({});
  result.alternatives[0].frame_suffix = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "conflicting-content-terminals.jinja",
                                 {}, &result, &diagnostic));
  EXPECT_NE(diagnostic.message.find("different frame suffixes"),
            std::string::npos)
      << diagnostic.message;
  ASSERT_EQ(result.alternatives.size(), 1u);
  EXPECT_EQ(result.alternatives[0].frame_suffix, "preserved");
}

TEST(TextFormatAnalysisTest,
     FailedContentArmDoesNotConflictWithSupportedClosure) {
  const std::string failed =
      "{{ m.content + '<failed-end>' }}{{ raise_exception('unsupported') }}";
  const std::string supported = "{{ m.content + '<plain-end>' }}";
  for (bool failed_body : {false, true}) {
    SCOPED_TRACE(failed_body);
    const auto source =
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{{ '<assistant>' }}{% if 'tool_calls' in m %}"
        "{% set call = m.tool_calls[0].function %}"
        "{{ '{\"name\":' }}{{ call.name|tojson }}"
        "{{ ',\"arguments\":' }}{{ call.arguments|tojson }}{{ '}<tool-end>' }}"
        "{% elif m.content %}" +
        (failed_body ? failed : supported) + "{% else %}" +
        (failed_body ? supported : failed) +
        "{% endif %}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "failed-content-arm.jinja", {},
                                  &result, &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(result.alternatives.empty());
    for (const auto &format : result.alternatives) {
      EXPECT_EQ(format.frame_suffix, "<plain-end>");
      EXPECT_TRUE(format.ambiguous_bare_json_tools);
      EXPECT_EQ(format.tools.kind, TextToolKind::None);
    }
  }
}

TEST(TextFormatAnalysisTest, SilentLocalLoopsDoNotBecomeOutputRepetitions) {
  const auto source =
      Frame("{% set content = m.content %}"
            "{% for i in range(1, m.content|length) %}"
            "{% set buffered %}{{ 'discarded' }}{% endset %}"
            "{% set content = content + buffered %}{% endfor %}{{ content }}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "silent-local-loop.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  EXPECT_EQ(result.alternatives[0].tools.kind, TextToolKind::None);
  EXPECT_EQ(result.alternatives[0].frame_suffix, "</turn>");
}
TEST(TextFormatAnalysisTest, SilentLoopProofDoesNotHideNonlocalEffects) {
  for (const std::string body :
       {"{{ m.content }}", "{% set ns.value = m.content %}",
        "{% set buffered %}{{ ns.values.append(i) }}{% endset %}"}) {
    SCOPED_TRACE(body);
    const auto source =
        Frame("{% set ns = namespace(value='', values=[]) %}"
              "{% for i in range(1, m.content|length) %}" +
              body + "{% endfor %}{{ m.content }}{{ ns.value }}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "nonlocal-loop.jinja", {}, &result,
                                   &diagnostic));
  }
}
TEST(TextFormatAnalysisTest, NameAttributeCanStartTheToolWireDirectly) {
  const auto source =
      Frame("{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}"
            "{{ '<function name=\"' ~ c.function.name ~ '\">' }}"
            "{% for key,value in c.function.arguments.items() %}"
            "{{ '<param name=\"' ~ key ~ '\">' }}{{ value }}{{ '</param>' }}"
            "{% endfor %}{{ '</function>' }}{% endfor %}{% endif %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "attribute-call.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  EXPECT_EQ(result.alternatives[0].tools.kind, TextToolKind::TaggedNamed);
  EXPECT_EQ(result.alternatives[0].tools.open, "<function name=\"");
  EXPECT_EQ(result.alternatives[0].tools.close, "</function>");
}
TEST(TextFormatAnalysisTest, PlainFrameComesFromStructure) {
  const char *source =
      "{% for item in messages %}{{ '<turn>' + item.role + ':' + "
      "item.content + '</turn>' }}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "plain.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  EXPECT_EQ(result.alternatives[0].assistant_header, "<turn>assistant:");
  EXPECT_EQ(result.alternatives[0].frame_suffix, "</turn>");
  EXPECT_EQ(result.alternatives[0].tools.kind, TextToolKind::None);
  EXPECT_FALSE(result.selector_template.body.empty());
}

TEST(TextFormatAnalysisTest, FailurePreservesOwnedResult) {
  TextFormatAnalysis result;
  result.alternatives.push_back({});
  result.alternatives[0].assistant_header = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat("{{ unknown }}", "unsupported.jinja", {},
                                 &result, &diagnostic));
  ASSERT_EQ(result.alternatives.size(), 1);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
  EXPECT_EQ(diagnostic.source_name, "unsupported.jinja");
  EXPECT_FALSE(diagnostic.message.empty());
}

TEST(TextFormatAnalysisTest,
     DirectParseFailuresLocateOriginalBytesAndKeepProducts) {
  // CRLF and the standalone CR retain their original byte positions.
  const std::string source = u8"head\r\né\r{{";
  TextFormatAnalysis formats;
  formats.alternatives.emplace_back().assistant_header = "preserved format";
  TextUserContinuation continuation;
  continuation.text_binding = "preserved input";
  continuation.assistant_closure = "preserved closure";
  for (bool user : {false, true}) {
    SCOPED_TRACE(user ? "USER" : "format");
    Diagnostic diagnostic{"old message", "old source", 999, 99, 99};
    EXPECT_FALSE(user ? AnalyzeUserContinuation(source, "malformed.jinja", {},
                                                formats, &continuation,
                                                &diagnostic)
                      : AnalyzeTextFormat(source, "malformed.jinja", {},
                                          &formats, &diagnostic));
    EXPECT_EQ(diagnostic.message, "unterminated template tag");
    EXPECT_EQ(diagnostic.source_name, "malformed.jinja");
    EXPECT_EQ(diagnostic.offset, 9u);
    EXPECT_EQ(diagnostic.line, 3u);
    EXPECT_EQ(diagnostic.column, 1u);
    ASSERT_EQ(formats.alternatives.size(), 1u);
    EXPECT_EQ(formats.alternatives[0].assistant_header, "preserved format");
    EXPECT_EQ(continuation.text_binding, "preserved input");
    EXPECT_EQ(continuation.assistant_closure, "preserved closure");
  }
  EXPECT_FALSE(
      AnalyzeTextFormat(source, "malformed.jinja", {}, &formats, nullptr));
  EXPECT_FALSE(AnalyzeUserContinuation(source, "malformed.jinja", {}, formats,
                                       &continuation, nullptr));
}

TEST(TextFormatAnalysisTest,
     DirectBoundariesResetStaleErrorsAndClearOnSuccess) {
  const std::string source =
      "{% for m in messages %}"
      "{{ '<turn>' + m.role + ':' + m.content + '</turn>' }}"
      "{% endfor %}{% if add_generation_prompt %}"
      "{{ '<turn>assistant:' }}{% endif %}";
  TextFormatAnalysis formats;
  TextUserContinuation continuation;
  Diagnostic diagnostic{"old message", "old source", 999, 99, 99};
  for (bool user : {false, true}) {
    SCOPED_TRACE(user ? "USER" : "format");
    // Null output wins over the malformed source, with a fresh location.
    diagnostic = {"old message", "old source", 999, 99, 99};
    EXPECT_FALSE(
        user ? AnalyzeUserContinuation("{{", "null.jinja", {}, formats, nullptr,
                                       &diagnostic)
             : AnalyzeTextFormat("{{", "null.jinja", {}, nullptr, &diagnostic));
    EXPECT_EQ(diagnostic.message,
              user ? "continued USER analysis needs an output slot"
                   : "format analysis needs an output slot");
    EXPECT_EQ(diagnostic.source_name, "null.jinja");
    EXPECT_EQ(diagnostic.offset, 0u);
    EXPECT_EQ(diagnostic.line, 1u);
    EXPECT_EQ(diagnostic.column, 1u);
    ASSERT_TRUE(user ? AnalyzeUserContinuation(source, "valid.jinja", {},
                                               formats, &continuation,
                                               &diagnostic)
                     : AnalyzeTextFormat(source, "valid.jinja", {}, &formats,
                                         &diagnostic))
        << diagnostic.message;
    EXPECT_TRUE(diagnostic.message.empty());
    EXPECT_TRUE(diagnostic.source_name.empty());
    EXPECT_EQ(diagnostic.offset, 0u);
    EXPECT_EQ(diagnostic.line, 1u);
    EXPECT_EQ(diagnostic.column, 1u);
  }
}

TEST(TextFormatAnalysisTest, TaggedDescriptionsRetainBoundariesAndCodecs) {
  for (bool named : {false, true}) {
    const auto source = Frame(
        "{{ m.content }}" +
        TaggedCalls(named, named ? "{{ v | tojson }}"
                                 : "{{ v if v is string else v | tojson }}"));
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "tagged-fields.jinja", {}, &result,
                                  &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(result.alternatives.empty());
    for (const auto &format : result.alternatives) {
      EXPECT_EQ(format.tools.kind, named ? TextToolKind::TaggedNamed
                                         : TextToolKind::TaggedKeyValue);
      const auto &tagged = format.tools.tagged;
      EXPECT_EQ(tagged.before_name, named ? "<run><action=" : "<run>");
      EXPECT_EQ(tagged.after_name, named ? ">" : "");
      EXPECT_EQ(tagged.after_arguments, named ? "</action></run>" : "</run>");
      EXPECT_EQ(tagged.before_key, named ? "<input=" : "<key>");
      EXPECT_EQ(tagged.after_key, named ? ">\n" : "</key><value>");
      EXPECT_EQ(tagged.after_value, named ? "\n</input>" : "</value>");
      EXPECT_EQ(tagged.value_codec.wire,
                named ? TextValueWire::Json : TextValueWire::StringElseJson);
      EXPECT_FALSE(tagged.value_codec.trim);
      EXPECT_FALSE(format.tools.call_body.empty());
    }
  }
}

TEST(TextFormatAnalysisTest,
     TaggedDescriptionUsesMergedBodyAndFinalBindingsForEveryGeneration) {
  // FormatChoices visits the second collected body first. Both bodies share
  // the same request route, so Merge must replace its initially absent tools
  // with the first loop's source pattern before finalizing tagged captures.
  const auto source =
      Frame("{{ m.content }}" +
                TaggedCalls(true, "{{ v if v is string else v | tojson }}"),
            "") +
      Frame("{{ m.content }}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "merged-tagged.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(result.alternatives.size(), 2);
  EXPECT_TRUE(std::any_of(result.predicate_bindings.begin(),
                          result.predicate_bindings.end(),
                          [](const auto &entry) {
                            return entry.second == TextCapture::ArgumentValue;
                          }));
  bool generation = false, completed = false;
  for (const auto &format : result.alternatives) {
    generation |= !format.generation_prefix.empty();
    completed |= format.generation_prefix.empty();
    EXPECT_EQ(format.tools.kind, TextToolKind::TaggedNamed);
    EXPECT_TRUE(HasChoiceFor(format.tools.call_body, TextCapture::ArgumentValue,
                             result));
    EXPECT_EQ(format.tools.tagged.before_name, "<run><action=");
    EXPECT_EQ(format.tools.tagged.after_arguments, "</action></run>");
    EXPECT_EQ(format.tools.tagged.after_key, ">\n");
    EXPECT_EQ(format.tools.tagged.value_codec.wire,
              TextValueWire::StringElseJson);
    EXPECT_FALSE(format.tools.tagged.value_codec.trim);
  }
  EXPECT_TRUE(generation);
  EXPECT_TRUE(completed);
}

TEST(TextFormatAnalysisTest,
     JsonDescriptionUsesMergedBodyAndWholeChoiceForEveryGeneration) {
  for (bool choice : {false, true}) {
    std::string calls = JsonCalls();
    if (choice) {
      const std::string original = "c.function.arguments | tojson";
      const auto at = calls.find(original);
      ASSERT_NE(at, std::string::npos);
      calls.replace(at, original.size(),
                    "c.function.arguments if c.function.arguments is string "
                    "else c.function.arguments | tojson");
    }
    const auto source =
        Frame("{{ m.content }}" + calls, "") + Frame("{{ m.content }}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "merged-json.jinja", {}, &result,
                                  &diagnostic))
        << diagnostic.message;
    ASSERT_EQ(result.alternatives.size(), 2u);
    bool generation = false, completed = false;
    for (const auto &format : result.alternatives) {
      generation |= !format.generation_prefix.empty();
      completed |= format.generation_prefix.empty();
      ExpectJsonFields(format, "name", "arguments");
      ASSERT_TRUE(format.tools.json_argument_wire);
      EXPECT_EQ(*format.tools.json_argument_wire,
                choice ? TextJsonArgumentWire::RawJson
                       : TextJsonArgumentWire::Json);
      if (choice)
        EXPECT_TRUE(HasChoiceFor(format.tools.call_body, TextCapture::Arguments,
                                 result));
      EXPECT_FALSE(format.tools.call_body.empty());
    }
    EXPECT_TRUE(generation);
    EXPECT_TRUE(completed);
  }
}

TEST(TextFormatAnalysisTest, JsonCodecRejectionKeepsPartOffsetAndOwnedResult) {
  auto source = "\n" + Frame("{{ m.content }}" + JsonCalls());
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "json-codec.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  auto argument_offset =
      [&](auto &&self, const std::vector<TextFormatPart> &parts) -> size_t {
    for (const auto &part : parts) {
      if (part.capture == TextCapture::Arguments)
        return part.source.begin;
      for (const auto *children : {&part.body, &part.otherwise}) {
        const auto offset = self(self, *children);
        if (offset != std::string::npos)
          return offset;
      }
    }
    return std::string::npos;
  };
  const auto offset =
      argument_offset(argument_offset, result.alternatives[0].tools.call_body);
  ASSERT_NE(offset, std::string::npos);
  const auto count = result.alternatives.size();
  result.alternatives[0].assistant_header = "preserved";
  const std::string original = "c.function.arguments | tojson";
  const auto at = source.find(original);
  ASSERT_NE(at, std::string::npos);
  source.replace(at, original.size(), original + " | trim");
  EXPECT_FALSE(
      AnalyzeTextFormat(source, "json-codec.jinja", {}, &result, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "unsupported value codec filter or transform chain: trim");
  EXPECT_EQ(diagnostic.offset, offset);
  EXPECT_EQ(diagnostic.source_name, "json-codec.jinja");
  EXPECT_EQ(diagnostic.line, 2u);
  EXPECT_EQ(diagnostic.column, offset);
  ASSERT_EQ(result.alternatives.size(), count);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
}

TEST(TextFormatAnalysisTest,
     OutputPrefixRejectionPreservesResultAndSourceEvidence) {
  auto source_for = [](std::string_view opener) {
    return "\n" + Frame("{{ '<reason>' + m.reasoning_content + '</reason>' + "
                        "m.content }}" +
                        JsonCalls("name", "arguments", opener));
  };
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  const auto valid = source_for("<invoke>");
  ASSERT_TRUE(
      AnalyzeTextFormat(valid, "prefix.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  ASSERT_FALSE(result.alternatives[0].evidence.empty());
  const auto offset = result.alternatives[0].evidence[0].begin;
  const auto count = result.alternatives.size();
  result.alternatives[0].assistant_header = "preserved";
  const auto invalid = source_for("<reason>");
  EXPECT_FALSE(
      AnalyzeTextFormat(invalid, "prefix.jinja", {}, &result, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "output marker prefixes require an unambiguous priority");
  EXPECT_EQ(diagnostic.source_name, "prefix.jinja");
  EXPECT_EQ(diagnostic.offset, offset);
  EXPECT_EQ(diagnostic.line, 2u);
  EXPECT_EQ(diagnostic.column, offset);
  ASSERT_EQ(result.alternatives.size(), count);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
}

TEST(TextFormatAnalysisTest, TaggedRejectionPreservesResultAndSourceLocation) {
  const auto valid =
      "\n" + Frame("{{ m.content }}" + TaggedCalls(true, "{{ v }}"));
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(valid, "tagged-name.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  ASSERT_FALSE(result.alternatives[0].evidence.empty());
  const auto offset = result.alternatives[0].evidence[0].begin;
  const auto count = result.alternatives.size();
  const auto bindings = result.predicate_bindings;
  result.alternatives[0].assistant_header = "preserved";
  result.alternatives[0].tools.tagged.before_name = "preserved tagged shape";
  auto source = valid;
  const auto name = source.find("{{ c.function.name }}");
  ASSERT_NE(name, std::string::npos);
  source.replace(name, std::string("{{ c.function.name }}").size(),
                 "{{ c.function.name | tojson }}");
  EXPECT_FALSE(
      AnalyzeTextFormat(source, "tagged-name.jinja", {}, &result, &diagnostic));
  ASSERT_EQ(result.alternatives.size(), count);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
  EXPECT_EQ(result.alternatives[0].tools.tagged.before_name,
            "preserved tagged shape");
  EXPECT_EQ(result.predicate_bindings, bindings);
  EXPECT_EQ(diagnostic.message, "tagged names require a direct source capture");
  EXPECT_EQ(diagnostic.source_name, "tagged-name.jinja");
  EXPECT_EQ(diagnostic.offset, offset);
  EXPECT_EQ(diagnostic.line,
            1u + std::count(source.begin(), source.begin() + offset, '\n'));
  const auto newline = source.rfind('\n', offset ? offset - 1 : 0);
  EXPECT_EQ(diagnostic.column,
            newline == std::string::npos ? offset + 1 : offset - newline);
}

TEST(TextFormatAnalysisTest, FunctionFieldSpellingIsNotAProfile) {
  const char *source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<turn>assistant:' + m.content }}"
      "{% for c in m.tool_calls %}"
      "{{ '<invoke>{\"operation\":\"' + c.function.name + "
      "'\",\"inputs\":' }}{{ c.function.arguments|tojson }}"
      "{{ '}</invoke>' }}{% endfor %}{{ '</turn>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "renamed.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  const auto &tools = result.alternatives[0].tools;
  EXPECT_EQ(tools.kind, TextToolKind::JsonEnvelope);
  EXPECT_EQ(tools.open, "<invoke>");
  EXPECT_EQ(tools.close, "</invoke>");
  EXPECT_EQ(tools.name_field, "operation");
  EXPECT_EQ(tools.arguments_field, "inputs");
}

TEST(TextFormatAnalysisTest, Qwen3NoUserHistoryKeepsSourceStreamStartup) {
  const char *path =
      "lib/text/testing/fixtures/chat_templates/qwen3/5da44855.jinja";
  const auto source = ReadSource(path);
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, path, Globals(), &result, &diagnostic))
      << diagnostic.line << ':' << diagnostic.column << ':'
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, path, &generated, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool disabled : {false, true}) {
      SCOPED_TRACE(disabled ? "thinking explicitly false" : "thinking omitted");
      const auto environment =
          std::string("{\"messages\":[{\"role\":\"system\","
                      "\"content\":\"rules\"}],\"tools\":[],"
                      "\"add_generation_prompt\":true") +
          (disabled ? ",\"enable_thinking\":false}" : "}");
      const std::string expected_prefix =
          disabled ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                   : "<|im_start|>assistant\n";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      const auto &format = result.alternatives[id];
      EXPECT_EQ(format.generation_prefix, expected_prefix);
      EXPECT_EQ(mode, disabled ? 0 : 2);
      EXPECT_EQ(format.reasoning_open, "<think>");
      EXPECT_EQ(format.reasoning_close, "</think>");
      // No user was found, so the selected history-retention branch is plain.
      // Stream capability must not manufacture reasoning in that history.
      EXPECT_FALSE(
          HasCapture(format.assistant_pattern, TextCapture::Reasoning));
      EXPECT_FALSE(HasLiteral(format.assistant_pattern, "<think>"));
      EXPECT_FALSE(HasLiteral(format.assistant_pattern, "</think>"));
      std::string rendered, error;
      ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
      EXPECT_EQ(rendered,
                "<|im_start|>system\nrules<|im_end|>\n" + expected_prefix);
    }
    std::string history, error;
    ASSERT_TRUE(renderer->Render(
        "{\"messages\":[{\"role\":\"system\",\"content\":\"rules\"},"
        "{\"role\":\"assistant\",\"content\":\"payload\","
        "\"reasoning_content\":\"must-not-be-replayed\"}],\"tools\":[],"
        "\"add_generation_prompt\":false}",
        &history, &error))
        << error;
    EXPECT_EQ(history, "<|im_start|>system\nrules<|im_end|>\n"
                       "<|im_start|>assistant\npayload<|im_end|>\n");
  }
}

TEST(TextFormatAnalysisTest, UnusedSetupBranchesDoNotMultiplyFormats) {
  const auto frame = Frame("{{ m.content }}");
  TextFormatAnalysis baseline, result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(frame, "plain-baseline.jinja", {}, &baseline,
                                &diagnostic))
      << diagnostic.message;
  std::string setup = "{% set x = '' %}";
  for (size_t i = 0; i < 12; ++i) {
    const auto suffix = std::to_string(i);
    setup += "{% if unused_option_" + suffix +
             " | default(false) %}"
             "{% set x = x + 'a' %}{% else %}"
             "{% set x = x + 'b' %}{% endif %}";
  }
  const auto source = setup + frame;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "unused-setup.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  // The shared x is never read by the frame. These accumulated branch values
  // affect no emitted byte or projection.
  EXPECT_EQ(result.alternatives.size(), baseline.alternatives.size());
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    auto projection = PrepareSelection(
        source, result.adaptation_selector_template, bytecode, &result);
    ASSERT_NE(prepared, nullptr);
    ASSERT_NE(projection, nullptr);
    for (const char *option :
         {"", ",\"unused_option_0\":true", ",\"unused_option_11\":true"}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, Environment(option), &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].assistant_header, "<turn>assistant:");
      EXPECT_EQ(result.alternatives[id].frame_suffix, "</turn>");
      EXPECT_EQ(mode, 0);
      int64_t mask = -1;
      ASSERT_TRUE(Select(
          *projection,
          WorkerEnvironment(result, Environment(option),
                            "{\"role\":\"user\",\"content\":\"question\"}", 0,
                            "null", 0),
          &mask, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(mask, &facts));
      EXPECT_EQ(mode, 0);
      EXPECT_FALSE(facts.arguments_need_mapping);
      EXPECT_FALSE(facts.arguments_observe_string);
      EXPECT_FALSE(facts.content_observes_representation);
    }
  }
}

TEST(TextFormatAnalysisTest, HistoricalSystemValueDoesNotEnterAssistantFrame) {
  std::string source = "{% set x = '' %}";
  for (size_t i = 0; i < 12; ++i) {
    source += "{% if option_" + std::to_string(i) +
              " | default(false) %}"
              "{% set x = x ~ 'a' %}{% else %}"
              "{% set x = x ~ 'b' %}{% endif %}";
  }
  source += "{% for m in messages %}"
            "{% if m.role == 'system' %}{{ x }}"
            "{% elif m.role == 'assistant' %}{% if x %}"
            "{{ '<H>' + m.content + '<E>' }}{% endif %}{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<H>' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "historical-system-value.jinja", {},
                                &result, &diagnostic))
      << diagnostic.line << ':' << diagnostic.column << ':'
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives) {
    EXPECT_EQ(format.assistant_header, "<H>");
    EXPECT_EQ(format.frame_suffix, "<E>");
    EXPECT_FALSE(format.evidence.empty());
  }
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const char *option :
         {"", ",\"option_0\":true", ",\"option_11\":true"}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, Environment(option), &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].assistant_header, "<H>");
      EXPECT_EQ(result.alternatives[id].frame_suffix, "<E>");
      EXPECT_EQ(mode, 0);
    }
  }
}

TEST(TextFormatAnalysisTest, RequestKwargSpellingIsNotFutureProvenance) {
  for (const char *keyword : {"__text_future_option", "__text_future_content",
                              "add_generation_prompt_extra"}) {
    SCOPED_TRACE(keyword);
    const auto source =
        Frame("{{ m.content }}{% if " + std::string(keyword) +
              " | default(false) %}" + JsonCalls("operation", "inputs") +
              "{% else %}" + JsonCalls() + "{% endif %}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "fresh-request-name.jinja", {},
                                  &result, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      auto prepared =
          PrepareSelection(source, result.selector_template, bytecode);
      ASSERT_NE(prepared, nullptr);
      int64_t plain_id = -1, alternate_id = -1, mode = -1;
      for (const char *value : {"false", "null"}) {
        ASSERT_TRUE(Select(*prepared,
                           Environment("," + Quote(keyword) + ":" + value),
                           &plain_id, &mode));
        ASSERT_GE(plain_id, 0);
        ASSERT_LT(static_cast<size_t>(plain_id), result.alternatives.size());
        ExpectJsonFields(result.alternatives[plain_id], "name", "arguments");
        EXPECT_EQ(mode, 0);
      }
      ASSERT_TRUE(Select(*prepared, Environment("," + Quote(keyword) + ":true"),
                         &alternate_id, &mode));
      ASSERT_GE(alternate_id, 0);
      ASSERT_LT(static_cast<size_t>(alternate_id), result.alternatives.size());
      ExpectJsonFields(result.alternatives[alternate_id], "operation",
                       "inputs");
      EXPECT_NE(plain_id, alternate_id);
      EXPECT_EQ(result.alternatives[plain_id].generation_prefix,
                result.alternatives[alternate_id].generation_prefix);
    }
  }
}

TEST(TextFormatAnalysisTest, HistoricalRoleRemainsActualRequestData) {
  const auto source =
      "{% set original_system = messages[0].role == 'system' %}" +
      Frame("{{ m.content }}{% if original_system %}" + JsonCalls() +
            "{% else %}" + JsonCalls("operation", "inputs") + "{% endif %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "history-role.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    const char *requests[] = {
        "{\"messages\":[{\"role\":\"system\",\"content\":\"rules\"},"
        "{\"role\":\"user\",\"content\":\"q\"}],"
        "\"add_generation_prompt\":true}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],"
        "\"add_generation_prompt\":true}",
    };
    for (size_t i = 0; i < 2; ++i) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, requests[i], &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      ExpectJsonFields(result.alternatives[id], i ? "operation" : "name",
                       i ? "inputs" : "arguments");
      EXPECT_EQ(mode, 0);
    }
  }
}

std::string HistorySearchFrame(std::string_view after_search) {
  return "{% set seek = namespace(pending=true, position=messages|length - 1) %}"
         "{% for event in messages[::-1] %}"
         "{% set ordinal = (messages|length - 1) - loop.index0 %}"
         "{% if seek.pending and event.role == 'user' %}"
         "{% set seek.pending = false %}{% set seek.position = ordinal %}"
         "{% endif %}{% endfor %}" +
         std::string(after_search) +
         Frame("{{ m.content }}{% if loop.index0 > seek.position %}"
               "{{ '[AFTER]' }}{% else %}{{ '[BEFORE]' }}{% endif %}");
}

std::string SearchRequest(bool has_user, bool completed) {
  return "{\"messages\":[{\"role\":" + Quote(has_user ? "user" : "system") +
         ",\"content\":\"question\"}" +
         (completed ? ", {\"role\":\"assistant\",\"content\":\"payload\"}"
                    : "") +
         "],\"add_generation_prompt\":" + (completed ? "false}" : "true}");
}

TEST(TextFormatAnalysisTest,
     HistorySearchAliasOverwriteDoesNotUseStaleSummary) {
  const auto source = HistorySearchFrame(
      "{% set mirror = seek %}{% set mirror.position = 10000 %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "history-alias-overwrite.jinja", {},
                                &result, &diagnostic))
      << diagnostic.line << ':' << diagnostic.column << ':'
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, "history-alias-overwrite.jinja",
                              &generated, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool has_user : {true, false, true}) {
      SCOPED_TRACE(has_user ? "user found" : "no user");
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(
          Select(*selector, SearchRequest(has_user, false), &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].assistant_header, "<turn>assistant:");
      EXPECT_EQ(result.alternatives[id].frame_suffix, "[BEFORE]</turn>");
      EXPECT_EQ(mode, 0);
      std::string rendered, error;
      ASSERT_TRUE(
          renderer->Render(SearchRequest(has_user, true), &rendered, &error))
          << error;
      EXPECT_EQ(rendered, "<turn>assistant:payload[BEFORE]</turn>");
    }
  }
}

TEST(TextFormatAnalysisTest, HistorySearchNoUserBehaviorMatchesSourceGuard) {
  for (bool reject_no_user : {false, true}) {
    SCOPED_TRACE(reject_no_user ? "source rejects no user"
                                : "source permits no user");
    const auto source = HistorySearchFrame(
        reject_no_user
            ? "{% if seek.pending %}"
              "{{ raise_exception('a user message is required') }}{% endif %}"
            : "");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "history-no-user.jinja", {}, &result,
                                  &diagnostic))
        << diagnostic.message;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, "history-no-user.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto selector =
          PrepareSelection(source, result.selector_template, bytecode);
      auto renderer = PrepareProduct(generated, bytecode);
      ASSERT_NE(selector, nullptr);
      ASSERT_NE(renderer, nullptr);
      for (bool has_user : {true, false}) {
        SCOPED_TRACE(has_user ? "user found" : "no user");
        int64_t id = 123, mode = 456;
        std::string rendered = "preserved", error;
        if (!has_user && reject_no_user) {
          EXPECT_FALSE(selector->SelectFormat(SearchRequest(false, false), &id,
                                              &mode, &error));
          EXPECT_EQ(id, 123);
          EXPECT_EQ(mode, 456);
          EXPECT_FALSE(error.empty());
          EXPECT_FALSE(
              renderer->Render(SearchRequest(false, true), &rendered, &error));
          EXPECT_EQ(rendered, "preserved");
          EXPECT_FALSE(error.empty());
          continue;
        }
        ASSERT_TRUE(
            Select(*selector, SearchRequest(has_user, false), &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
        EXPECT_EQ(result.alternatives[id].assistant_header, "<turn>assistant:");
        EXPECT_EQ(result.alternatives[id].frame_suffix,
                  has_user ? "[AFTER]</turn>" : "[BEFORE]</turn>");
        EXPECT_EQ(mode, 0);
        ASSERT_TRUE(
            renderer->Render(SearchRequest(has_user, true), &rendered, &error))
            << error;
        EXPECT_EQ(rendered, has_user
                                ? "<turn>assistant:payload[AFTER]</turn>"
                                : "<turn>assistant:payload[BEFORE]</turn>");
      }
    }
  }
}

TEST(TextFormatAnalysisTest, AppendSensitiveMacroCannotUseLiveHistorySummary) {
  const auto source =
      std::string(
          "{% set aux = namespace(last=false) %}"
          "{% macro side(flag) %}{% set aux.last = flag %}{% endmacro %}"
          "{% set seek = namespace(pending=true, position=messages|length - 1) %}"
          "{% for event in messages %}"
          "{% set ignored = side(loop.last) %}"
          "{% if seek.pending and event.role == 'user' and aux.last %}"
          "{% set seek.pending = false %}"
          "{% set seek.position = loop.index0 %}"
          "{% endif %}{% endfor %}") +
      Frame("{{ m.content }}{% if loop.index0 > seek.position %}"
            "{{ '[AFTER]' }}{% else %}{{ '[BEFORE]' }}{% endif %}");
  const char *source_name = "append-sensitive-macro.jinja";
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, source_name, &generated, &diagnostic))
      << diagnostic.message;
  // The completed source sees user.last=false followed by
  // assistant.last=true. Its macro therefore prevents the user write; the
  // final assistant is BEFORE. Prove that fixture fact with the original
  // renderer before testing analysis.
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(renderer, nullptr);
    std::string rendered, error;
    ASSERT_TRUE(renderer->Render(SearchRequest(true, true), &rendered, &error))
        << error;
    EXPECT_EQ(rendered, "<turn>assistant:payload[BEFORE]</turn>");
  }

  TextFormatAnalysis result;
  if (!AnalyzeTextFormat(source, source_name, {}, &result, &diagnostic)) {
    EXPECT_EQ(diagnostic.source_name, source_name);
    EXPECT_LT(diagnostic.offset, source.size());
    EXPECT_GT(diagnostic.line, 0u);
    const bool causal_diagnostic =
        diagnostic.message.find("effect") != std::string::npos &&
        (diagnostic.message.find("macro") != std::string::npos ||
         diagnostic.message.find("append") != std::string::npos ||
         diagnostic.message.find("history") != std::string::npos);
    EXPECT_TRUE(causal_diagnostic) << diagnostic.message;
    return;
  }

  // Live [user] alone has last=true. Applying its paired-state summary to the
  // appended assistant would incorrectly choose AFTER; no such waiver is
  // valid.
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(Select(*selector, SearchRequest(true, false), &id, &mode));
    ASSERT_GE(id, 0);
    ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
    EXPECT_EQ(result.alternatives[id].assistant_header, "<turn>assistant:");
    EXPECT_EQ(result.alternatives[id].frame_suffix, "[BEFORE]</turn>");
    EXPECT_EQ(mode, 0);
  }
}

TEST(TextFormatAnalysisTest, StrictHistoryRetainsCapturedMacroIndexEffects) {
  const std::string mutate =
      "{% macro mutate(value) %}{% set seek.position = value %}{% endmacro %}";
  for (const auto &effect : std::vector<std::pair<std::string, std::string>>{
           {"", "mutate(10000)"},
           {"{% macro outer() %}{{ mutate(10000) }}{% endmacro %}", "outer()"},
           {"{% macro outer(value=mutate(10000)) %}{% endmacro %}", "outer()"},
           {"{% macro outer(value) %}{% endmacro %}",
            "outer(mutate(10000))"}}) {
    SCOPED_TRACE(effect.second);
    const auto source =
        mutate + effect.first +
        "{% set seek = namespace(position=-1) %}"
        "{% for event in messages %}"
        "{% set ignored = " +
        effect.second +
        " %}"
        "{% if event.role == 'user' %}"
        "{% set seek.position = loop.index0 %}{% endif %}{% endfor %}" +
        Frame("{{ m.content }}{% if loop.index0 > seek.position %}"
              "{{ '[AFTER]' }}{% else %}{{ '[BEFORE]' }}{% endif %}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "strict-macro-effect.jinja", {},
                                   &result, &diagnostic));
    EXPECT_NE(diagnostic.message.find("macro namespace effect"),
              std::string::npos)
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, StrictHistoryIgnoresUncalledMacroEffects) {
  const std::string prelude =
      "{% macro mutate(value) %}{% set seek.position = value %}{% endmacro %}"
      "{% macro outer() %}{{ mutate(10000) }}{% endmacro %}"
      "{% macro defaulted(value=mutate(10000)) %}{% endmacro %}"
      "{% set seek = namespace(position=-1) %}";
  const auto source =
      prelude +
      "{% for event in messages %}{% set ignored = defaulted(0) %}"
      "{% if event.role == 'user' %}"
      "{% set seek.position = loop.index0 %}{% endif %}{% endfor %}" +
      Frame("{{ m.content }}{% if loop.index0 > seek.position %}"
            "{{ '[AFTER]' }}{% else %}{{ '[BEFORE]' }}{% endif %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "uncalled-macro-effect.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
}

TEST(TextFormatAnalysisTest, MacroNamespaceInputsRetainPrebindingReads) {
  for (const std::string body :
       {"{% set prior = seek.pending %}"
        "{% set seek = namespace(pending=false) %}{{ prior }}",
        "{% if value == 'private' %}"
        "{% set seek = namespace(pending=false) %}{% endif %}"
        "{{ seek.pending }}",
        "{% set seek = namespace(pending=seek.pending) %}"
        "{{ seek.pending }}"}) {
    SCOPED_TRACE(body);
    const auto source =
        "{% macro inspect(value) %}" + body +
        "{% endmacro %}"
        "{% set seek = namespace(pending=true, position=messages|length - 1) %}"
        "{% for event in messages[::-1] %}"
        "{% set ordinal = messages|length - 1 - loop.index0 %}"
        "{% if seek.pending and event.role == 'user' and inspect(event.content) %}"
        "{% set seek.pending = false %}{% set seek.position = ordinal %}"
        "{% endif %}{% endfor %}" +
        Frame("{{ m.content }}{% if loop.index0 > seek.position %}"
              "{{ '[AFTER]' }}{% else %}{{ '[BEFORE]' }}{% endif %}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "macro-prebinding.jinja", {},
                                   &result, &diagnostic));
    EXPECT_NE(diagnostic.message.find("history guard dependency"),
              std::string::npos)
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, RejectsAmbiguousMacroDefinitionsBeforeAnalysis) {
  for (const auto *declarations : {
           "{% macro render() %}one{% endmacro %}"
           "{% macro render() %}two{% endmacro %}",
           "{% if flag %}{% macro render() %}nested{% endmacro %}{% endif %}",
       }) {
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(declarations + Frame("{{ m.content }}"),
                                   "ambiguous.jinja", {}, &result,
                                   &diagnostic));
    EXPECT_EQ(diagnostic.message, "macros require unique module-level names");
  }
}

TEST(TextFormatAnalysisTest, SourceDefaultDoesNotOverwriteExplicitFalseOrNull) {
  const auto source =
      "{% if enable_thinking is not defined %}"
      "{% set enable_thinking = true %}{% endif %}" +
      Frame("{% if enable_thinking %}{{ '<think>' }}"
            "{{ m.reasoning_content | default('') }}{{ '</think>' }}"
            "{% endif %}{{ m.content }}",
            "{{ '<turn>assistant:' }}{% if enable_thinking %}"
            "{{ '<think>' }}{% endif %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "thinking-default.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    const char *options[] = {"", ",\"enable_thinking\":false",
                             ",\"enable_thinking\":null",
                             ",\"enable_thinking\":true"};
    const int64_t expected[] = {1, 0, 0, 1};
    for (size_t i = 0; i < 4; ++i) {
      SCOPED_TRACE(options[i]);
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, Environment(options[i]), &id, &mode));
      EXPECT_EQ(mode, expected[i]);
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].generation_prefix,
                i == 0 || i == 3 ? "<turn>assistant:<think>"
                                 : "<turn>assistant:");
    }
  }
}

TEST(TextFormatAnalysisTest, ConditionalModuleFramesKeepTheirGuards) {
  const std::string source =
      "{% if alternate | default(false) %}{% set opening = '[ALT]' %}"
      "{% else %}{% set opening = '[BASE]' %}{% endif %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ opening + m.content + '[END]' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ opening }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "module-frame.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (bool alternate : {false, true, false}) {
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared,
                         Environment(alternate ? ",\"alternate\":true"
                                               : ",\"alternate\":false"),
                         &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      const auto &format = result.alternatives[id];
      EXPECT_EQ(format.assistant_header, alternate ? "[ALT]" : "[BASE]");
      EXPECT_EQ(format.generation_prefix, alternate ? "[ALT]" : "[BASE]");
      EXPECT_EQ(format.frame_suffix, "[END]");
      EXPECT_EQ(mode, 0);
    }
  }
}

TEST(TextFormatAnalysisTest, TargetValidationDoesNotAdmitOrRejectLiveInput) {
  const std::string source =
      "{% for m in messages %}"
      "{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}"
      "{{ raise_exception('roles must alternate') }}{% endif %}"
      "{% if m.role == 'assistant' %}"
      "{% if alternate|default(false) %}{{ '<ALT>' }}{% else %}{{ '<BASE>' }}{% endif %}"
      "{{ first_prefix if loop.first else '' }}{{ m.content + '<E>' }}"
      "{% else %}{{ '<U>' + m.content + '<E>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}"
      "{% if alternate|default(false) %}{{ '<ALT>' }}{% else %}{{ '<BASE>' }}{% endif %}"
      "{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "target-validation.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, "target-validation.jinja", &generated,
                              &diagnostic))
      << diagnostic.message;
  const auto has_validation =
      [&](auto &&self, const std::vector<TextFormatPart> &parts) -> bool {
    for (const auto &part : parts)
      if (part.body_error.kind != Expr::Kind::None ||
          part.otherwise_error.kind != Expr::Kind::None ||
          self(self, part.body) || self(self, part.otherwise))
        return true;
    return false;
  };
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool alternate : {false, true}) {
      const std::string header = alternate ? "<ALT>" : "<BASE>";
      for (bool generation : {false, true}) {
        const std::string options =
            ",\"first_prefix\":\"unavailable first-assistant prefix\",\"alternate\":" +
            std::string(alternate ? "true" : "false") +
            ",\"add_generation_prompt\":" + (generation ? "true" : "false") +
            "}";
        const auto live = "{\"messages\":[]" + options;
        std::string actual, error;
        ASSERT_TRUE(renderer->Render(live, &actual, &error)) << error;
        EXPECT_EQ(actual, generation ? header : "");
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector, live, &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
        EXPECT_EQ(result.alternatives[id].assistant_header, header);
        EXPECT_EQ(result.alternatives[id].generation_prefix,
                  generation ? header : "");
        EXPECT_EQ(mode, 0);
        EXPECT_TRUE(has_validation(has_validation,
                                   result.alternatives[id].assistant_pattern));
        actual = "prior output";
        EXPECT_FALSE(renderer->Render(
            "{\"messages\":[{\"role\":\"assistant\",\"content\":\"payload\"}]" +
                options,
            &actual, &error));
        EXPECT_EQ(actual, "prior output");
        EXPECT_FALSE(error.empty());
        ASSERT_TRUE(renderer->Render(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"},"
            "{\"role\":\"assistant\",\"content\":\"payload\"}]" +
                options,
            &actual, &error))
            << error;
        EXPECT_EQ(actual, "<U>question<E>" + header + "payload<E>" +
                              (generation ? header : ""));
      }
    }
  }
}

TEST(TextFormatAnalysisTest, RedundantValidationKeepsOuterRuntimeFramingGuard) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if alternate %}"
      "{% if alternate %}{% else %}{{ raise_exception('alternate required') }}{% endif %}"
      "{{ '<ALT>' + m.content + '<E>' }}"
      "{% else %}"
      "{% if alternate %}{{ raise_exception('base required') }}{% else %}{% endif %}"
      "{{ '<BASE>' + m.content + '<E>' }}{% endif %}"
      "{% endif %}{% endfor %}{% if add_generation_prompt %}"
      "{% if alternate %}{{ '<ALT>' }}{% else %}{{ '<BASE>' }}{% endif %}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "redundant-validation.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, "redundant-validation.jinja", &generated,
                              &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool alternate : {false, true, false}) {
      const auto environment = Environment(alternate ? ",\"alternate\":true"
                                                     : ",\"alternate\":false");
      const std::string header = alternate ? "<ALT>" : "<BASE>";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].assistant_header, header);
      EXPECT_EQ(result.alternatives[id].generation_prefix, header);
      EXPECT_EQ(result.alternatives[id].frame_suffix, "<E>");
      EXPECT_EQ(mode, 0);
      std::string actual, error;
      ASSERT_TRUE(renderer->Render(environment, &actual, &error)) << error;
      EXPECT_EQ(actual, header);
    }
  }
}

TEST(TextFormatAnalysisTest, ConditionalTargetValidationKeepsPlainFraming) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if m.tool_calls %}{% if alternate %}{% else %}"
      "{{ raise_exception('calls require alternate') }}{% endif %}{% endif %}"
      "{% if alternate %}{{ '<ALT>' }}{% else %}{{ '<BASE>' }}{% endif %}"
      "{{ m.content + '<E>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}"
      "{% if alternate %}{{ '<ALT>' }}{% else %}{{ '<BASE>' }}{% endif %}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "conditional-validation.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, "conditional-validation.jinja",
                              &generated, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool alternate : {false, true, false}) {
      const auto environment = Environment(alternate ? ",\"alternate\":true"
                                                     : ",\"alternate\":false");
      const std::string header = alternate ? "<ALT>" : "<BASE>";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].assistant_header, header);
      EXPECT_EQ(result.alternatives[id].generation_prefix, header);
      EXPECT_EQ(mode, 0);
      const auto completion =
          std::string(
              "{\"messages\":[{\"role\":\"assistant\",\"content\":\"payload\"}],") +
          "\"add_generation_prompt\":false,\"alternate\":" +
          (alternate ? "true" : "false") + "}";
      std::string actual, error;
      ASSERT_TRUE(renderer->Render(completion, &actual, &error)) << error;
      EXPECT_EQ(actual, header + "payload<E>");
    }
    std::string actual = "prior output", error;
    EXPECT_FALSE(renderer->Render(
        "{\"messages\":[{\"role\":\"assistant\",\"content\":\"payload\",\"tool_calls\":[{\"type\":\"function\",\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}],"
        "\"add_generation_prompt\":false,\"alternate\":false}",
        &actual, &error));
    EXPECT_EQ(actual, "prior output");
    EXPECT_FALSE(error.empty());
  }
}

TEST(TextFormatAnalysisTest, UnmatchedRequestRouteRaisesAndPreservesOutputs) {
  const auto source = "{% if mode == 'supported' %}" +
                      Frame("{{ m.content }}") +
                      "{% else %}{{ raise_exception('unsupported mode') }}"
                      "{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "unmatched-route.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(
        Select(*prepared, Environment(",\"mode\":\"supported\""), &id, &mode));
    id = 123;
    mode = 456;
    std::string error;
    EXPECT_FALSE(prepared->SelectFormat(Environment(",\"mode\":\"other\""), &id,
                                        &mode, &error));
    EXPECT_EQ(id, 123);
    EXPECT_EQ(mode, 456);
    EXPECT_FALSE(error.empty());
  }
}

TEST(TextFormatAnalysisTest, MacroActualsResolveBeforeParameterShadowing) {
  const std::string prelude =
      "{% set ending = '[CALLER]' %}"
      "{% macro wrap(ending, value, closing='[DEFAULT]') %}"
      "{{ ending + value + closing }}{% endmacro %}";
  const auto source =
      prelude + Frame("{{ wrap('[OPEN]', m.content, closing=ending) }}",
                      "{{ '<turn>assistant:[OPEN]' }}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "macro-shadow.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives) {
    EXPECT_EQ(format.assistant_header, "<turn>assistant:[OPEN]");
    EXPECT_EQ(format.frame_suffix, "[CALLER]</turn>");
  }
  const auto defaults = prelude + Frame("{{ wrap('[OPEN]', m.content) }}",
                                        "{{ '<turn>assistant:[OPEN]' }}");
  ASSERT_TRUE(AnalyzeTextFormat(defaults, "macro-default.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives)
    EXPECT_EQ(format.frame_suffix, "[DEFAULT]</turn>");
}

TEST(TextFormatAnalysisTest, MacroFreeCaptureUsesModuleScope) {
  const std::string source =
      "{% set ending = '[MODULE]' %}"
      "{% macro emit(value) %}{{ value + ending }}{% endmacro %}" +
      Frame("{% set ending = '[LOCAL]' %}{{ emit(m.content) }}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "macro-module-capture.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives)
    EXPECT_EQ(format.frame_suffix, "[MODULE]</turn>");
  GeneratedTemplate renderer;
  ASSERT_TRUE(CompileTemplate(source, "macro-module-capture.jinja", &renderer,
                              &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(renderer, bytecode);
    ASSERT_NE(prepared, nullptr);
    std::string rendered, error;
    ASSERT_TRUE(prepared->Render(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"},"
        "{\"role\":\"assistant\",\"content\":\"payload\"}],"
        "\"add_generation_prompt\":false}",
        &rendered, &error))
        << error;
    EXPECT_EQ(rendered, "<turn>assistant:payload[MODULE]</turn>");
  }
}

TEST(TextFormatAnalysisTest, ToolOnlyNullAndMissingReasoningRemainChoices) {
  const auto source =
      Frame("{% if m.reasoning_content is defined %}"
            "{{ '<think>' + m.reasoning_content + '</think>' }}{% endif %}"
            "{% if m.content is not none %}{{ m.content }}{% endif %}" +
                JsonCalls(),
            "{{ '<turn>assistant:<think>' }}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "optional-assistant-fields.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  bool content_choice = false, reasoning_choice = false;
  for (const auto &format : result.alternatives) {
    content_choice |=
        HasChoiceFor(format.assistant_pattern, TextCapture::Content, result);
    reasoning_choice |=
        HasChoiceFor(format.assistant_pattern, TextCapture::Reasoning, result);
  }
  EXPECT_TRUE(content_choice);
  EXPECT_TRUE(reasoning_choice);
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(Select(*prepared, Environment(), &id, &mode));
    EXPECT_EQ(mode, 1);
  }
}

TEST(TextFormatAnalysisTest, JsonKeysAreDecodedAndMarkersNeedNotBeAngles) {
  struct Keys {
    std::string encoded_name, encoded_arguments, name, arguments;
  };
  const Keys cases[] = {
      {Quote("na\"me\\key"), Quote("in\"puts"), "na\"me\\key", "in\"puts"},
      {"\"na\\u006de\"", "\"ar\\u0067uments\"", "name", "arguments"},
  };
  for (const auto &keys : cases) {
    const auto source =
        Frame("{{ m.content }}" + JsonCallsEncodedKeys(keys.encoded_name,
                                                       keys.encoded_arguments,
                                                       "[CALL]", "[END]"));
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "escaped-fields.jinja", {}, &result,
                                  &diagnostic))
        << diagnostic.message;
    bool found = false;
    for (const auto &format : result.alternatives) {
      if (format.tools.kind == TextToolKind::None)
        continue;
      found = true;
      ExpectJsonFields(format, keys.name, keys.arguments);
      EXPECT_EQ(format.tools.open, "[CALL]");
      EXPECT_EQ(format.tools.close, "[END]");
    }
    EXPECT_TRUE(found);
  }
}

TEST(TextFormatAnalysisTest,
     ReasoningAliasProjectionReadsOriginalWorkerFields) {
  const auto source = Frame(
      "{{ m.content }}" +
      ConditionalArgumentCalls("m.thinking == 'T' and m.reasoning == 'Q'"));
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "reasoning-projection.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  const std::string call =
      R"({"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}})";
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(
        source, result.adaptation_selector_template, bytecode, &result);
    ASSERT_NE(prepared, nullptr);
    for (bool aliases_match : {true, false, true}) {
      const std::string message =
          "{\"role\":\"assistant\",\"content\":\"A\",\"thinking\":\"" +
          std::string(aliases_match ? "T" : "other") +
          "\",\"reasoning\":\"Q\",\"reasoning_content\":\"canonical\","
          "\"tool_calls\":[" +
          call + "]}";
      const auto base = "{\"messages\":[" + message + "]}";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared,
                         WorkerEnvironment(result, base, message, 0, call, 0),
                         &id, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(id, &facts));
      EXPECT_EQ(mode, 0);
      EXPECT_EQ(facts.arguments_need_mapping, aliases_match);
      EXPECT_EQ(facts.arguments_observe_string, !aliases_match);
    }
  }
}

TEST(TextFormatAnalysisTest, DefaultedReasoningLookupPreservesFailureOutput) {
  for (const char *field : {"thinking", "reasoning", "auxiliary_data"}) {
    const auto source = Frame("{% set r=m.get('" + std::string(field) +
                              "', 'fallback') %}{{ r }}{{ m.content }}");
    TextFormatAnalysis result;
    result.alternatives.emplace_back().assistant_header = "preserved";
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "defaulted-reason.jinja", {},
                                   &result, &diagnostic));
    ASSERT_EQ(result.alternatives.size(), 1u);
    EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
    EXPECT_NE(diagnostic.message.find("defaulted reasoning field lookup"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_GT(diagnostic.offset, 0u);
  }
}

TEST(TextFormatAnalysisTest, MissingHistoricalReasoningGetRemainsDefinedNone) {
  const auto source =
      Frame("{{ m.content }}" +
            ConditionalArgumentCalls(
                "m.get('thinking') is defined and m.get('thinking') is none "
                "and m.thinking is undefined"));
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "missing-reasoning-get.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  const std::string call =
      R"({"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}})";
  const std::string message =
      "{\"role\":\"assistant\",\"content\":\"A\",\"tool_calls\":[" + call +
      "]}";
  const auto base = "{\"messages\":[" + message + "]}";
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(
        source, result.adaptation_selector_template, bytecode, &result);
    ASSERT_NE(prepared, nullptr);
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(Select(*prepared,
                       WorkerEnvironment(result, base, message, 0, call, 0),
                       &id, &mode));
    TextAdaptation facts;
    ASSERT_TRUE(DecodeTextAdaptation(id, &facts));
    EXPECT_EQ(mode, 0);
    EXPECT_TRUE(facts.arguments_need_mapping);
    EXPECT_FALSE(facts.arguments_observe_string);
  }
}

TEST(TextFormatAnalysisTest, FrameEndingsPreserveChoicesAndOpaqueTransforms) {
  const std::vector<std::pair<std::string, std::set<std::string>>> cases = {
      {"{{ m.content }}{% if m.tool_calls %}<wait>{% else %}<end>{% endif %}",
       {"<wait>", "<end>"}},
      {"{{ m.content }}<end>{% if m.tool_calls %}{% else %}{{ '\\n' }}{% endif %}",
       {"<end>", "<end>\n"}},
      {"{{ m.content }}{% if m.tool_calls %}{{ raise_exception('no calls') }}"
       "{% else %}<end>{% endif %}",
       {"<end>"}},
      {"{{ (m.content+' ')|trim }}", {""}},
      {"{% if m.reasoning_content %}<reason>{{ m.reasoning_content }}</reason>{% endif %}"
       "{% if m.content %}{{ m.content }}{% endif %}<end>",
       {"<end>"}},
      {"{% if m.reasoning_content %}<reason>{{ m.reasoning_content }}</reason>"
       "{% else %}<reason></reason>{% endif %}"
       "{% if m.content %}{{ m.content }}{% endif %}<end>",
       {"<end>"}}};
  for (const auto &[body, expected] : cases) {
    const auto source =
        "{% for m in messages %}{% if m.role=='assistant' %}<turn>" + body +
        "{% endif %}{% endfor %}{% if add_generation_prompt %}<turn>{% endif %}";
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "frame-endings.jinja", {}, &analysis,
                                  &diagnostic))
        << body << ": " << diagnostic.message;
    std::set<std::string> actual;
    for (const auto &format : analysis.alternatives)
      actual.insert(format.frame_endings.begin(), format.frame_endings.end());
    EXPECT_EQ(actual, expected) << body;
  }
}

TEST(TextFormatAnalysisTest, OrdinarySuffixExcludesToolBranchWithContent) {
  const std::string source =
      "{% for m in messages %}{% if m.role=='assistant' %}{{ '<assistant>' }}"
      "{% if m.tool_calls %}{{ m.content }}{% set c=m.tool_calls[0].function %}"
      "{{ '<call>{\"name\":' }}{{ c.name|tojson }}"
      "{{ ',\"arguments\":' }}{{ c.arguments|tojson }}{{ '}</call>' }}"
      "{{ '<wait>' }}{% else %}{{ m.content+'</turn>' }}{% endif %}"
      "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "content-handoff.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  for (const auto &format : analysis.alternatives)
    EXPECT_EQ(format.frame_suffix, "</turn>");
}

TEST(TextFormatAnalysisTest, OptionalCallsDoNotHideOrdinaryContentEnding) {
  for (
      const char *call :
      {"{% if 'x' in m.content %}{{ c.name|tojson }}{{ c.arguments|tojson }}{% endif %}",
       "{% if 'x' in m.content %}{{ c.name|tojson }}{% else %}{{ c.arguments|tojson }}{% endif %}"}) {
    const std::string source =
        "{% for m in messages %}{% if m.role=='assistant' %}{{ '<assistant>' }}"
        "{% if m.tool_calls %}{{ m.content }}{% set c=m.tool_calls[0].function %}" +
        std::string(call) +
        "{{ '<wait>' }}{% else %}{{ m.content+'</turn>' }}"
        "{% endif %}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "optional-handoff.jinja", {},
                                   &result, &diagnostic))
        << source;
  }
}

TEST(TextFormatAnalysisTest, RepeatedPresentCallsHaveTheirOwnEnding) {
  const std::string source =
      "{% for m in messages %}{% if m.role=='assistant' %}<assistant>"
      "{% if 'tool_calls' in m %}{% if m.tool_calls|length > 0 %}"
      "<python>{{ m.content }}</python>"
      "{% for c in m.tool_calls %}"
      "{\"name\":{{ c.function.name|tojson }},"
      "\"parameters\":{{ c.function.arguments|tojson }}}"
      "{% endfor %}<tool_end>{% endif %}"
      "{% else %}{{ m.content }}</turn>{% endif %}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}<assistant>{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "present-calls-ending.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &alternative : result.alternatives)
    EXPECT_EQ(alternative.frame_suffix, "</turn>");

  auto optional = source;
  const std::string emit = "{\"name\":{{ c.function.name|tojson }},"
                           "\"parameters\":{{ c.function.arguments|tojson }}}";
  ASSERT_NE(optional.find(emit), std::string::npos);
  optional.replace(optional.find(emit), emit.size(),
                   "{% if 'x' in m.content %}" + emit + "{% endif %}");
  EXPECT_FALSE(AnalyzeTextFormat(optional, "optional-repeat-ending.jinja", {},
                                 &result, &diagnostic));
}

TEST(TextFormatAnalysisTest, NamespaceDefaultsRequireSafeLiteralProof) {
  const auto source = [](std::string_view initializer,
                         std::string_view middle) {
    return Frame("{{ m.content }}{% set local=namespace(value=" +
                 std::string(initializer) + ") %}" + std::string(middle) +
                 "{{ local.value }}");
  };
  const auto can_lower = [](const std::string &source) {
    TextFormatAnalysis analysis;
    TextTurnControls controls;
    Diagnostic diagnostic;
    return AnalyzeTextFormat(source, "inert-local.jinja", {}, &analysis,
                             &diagnostic) &&
           EmitTextTurnControls(source, "inert-local.jinja", analysis, {},
                                &controls, &diagnostic);
  };
  EXPECT_TRUE(can_lower(
      source("'end'", "{% if m.tool_calls %}"
                      "{% for k in range(loop.index0+1,messages|length) %}"
                      "{% set local.value='other' %}{% endfor %}{% endif %}")));
  EXPECT_TRUE(
      can_lower(source("'end'", "{% if m.get('optional_history') %}"
                                "{% set local.value='other' %}{% endif %}")));
  for (
      const char *middle :
      {"{% set alias=local %}",
       "{% if option %}{% set local.value='changed' %}{% endif %}",
       "{% for k in range(loop.index0,messages|length) %}{% set local.value='changed' %}{% endfor %}",
       "{% for k in range(loop.index0+1,messages|length,1) %}{% set local.value='changed' %}{% endfor %}",
       "{% set local=namespace(value='rebound') %}",
       "{% if false %}{% macro mutate() %}{% set local.value='changed' %}{% endmacro %}{% endif %}"}) {
    SCOPED_TRACE(middle);
    EXPECT_FALSE(can_lower(source("'end'", middle)));
  }
  EXPECT_FALSE(can_lower(source("external", "")));
}

TEST(TextFormatAnalysisTest,
     FinalTargetTailSlicesKeepLiteralNamespaceDefaults) {
  for (const char *tail : {"messages[loop.index:]", "messages[loop.index0+1:]",
                           "messages[loop.index::1]"}) {
    const auto source = Frame(
        "{{ m.content }}{% set state=namespace(value='end') %}{% for later in " +
        std::string(tail) +
        " %}{% set state.value='history' %}{% endfor %}{{ state.value }}");
    TextFormatAnalysis analysis;
    TextTurnControls controls;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "tail-slice.jinja", {}, &analysis,
                                  &diagnostic))
        << tail << ": " << diagnostic.message;
    ASSERT_TRUE(EmitTextTurnControls(source, "tail-slice.jinja", analysis, {},
                                     &controls, &diagnostic))
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, TailSliceDeclinesUnownedOrLiveIterators) {
  for (const auto &[prelude, iterator] :
       std::vector<std::pair<std::string, std::string>>{
           {"", "messages[loop.index0:]"},
           {"", "messages[loop.index::-1]"},
           {"", "messages[loop.index::0]"},
           {"", "messages[loop.index::step]"},
           {"", "other[loop.index:]"},
           {"{% set loop=namespace(index=0) %}", "messages[loop.index:]"},
           {"{% set alias=messages[::-1] %}", "alias[loop.index:]"},
           {"", "messages[raise_exception('bound'):]"}}) {
    const auto source =
        Frame("{{ m.content }}{% set state=namespace(value='end') %}" +
              prelude + "{% for later in " + iterator +
              " %}{% set state.value='live' %}{% endfor %}{{ state.value }}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "unowned-tail.jinja", {}, &result,
                                   &diagnostic))
        << source;
  }
}

TEST(TextFormatAnalysisTest, IndexedHistorySearchRequiresTheProtectedOrdinal) {
  const std::string prefix =
      "{% set records=messages %}{% set scan=namespace(position=-1) %}";
  const auto scan = [](std::string_view before, std::string_view role,
                       std::string_view value) {
    return "{% for i in range(records|length) %}" + std::string(before) +
           "{% if records[i].role == '" + std::string(role) +
           "' %}"
           "{% set scan.position=" +
           std::string(value) + " %}{% endif %}{% endfor %}";
  };
  const std::string target =
      "{% for m in records %}{% if m.role == 'assistant' %}{{ '<assistant>' }}"
      "{% if m.reasoning_content and loop.index0 > scan.position %}"
      "{{ '<think>'+m.reasoning_content+'</think>' }}{% endif %}"
      "{{ m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  const auto can_lower = [&](const std::string &source) {
    TextFormatAnalysis analysis;
    TextTurnControls control;
    Diagnostic diagnostic;
    return AnalyzeTextFormat(source, "indexed-history.jinja", {}, &analysis,
                             &diagnostic) &&
           EmitTextTurnControls(source, "indexed-history.jinja", analysis, {},
                                &control, &diagnostic);
  };
  EXPECT_TRUE(can_lower(prefix + scan("", "user", "i") + target));
  EXPECT_TRUE(can_lower(prefix + scan("", "system", "i") + target));
  // A source-ordered prefix rewrite precedes the alias and therefore does not
  // invalidate this scan's protected ordinals.
  EXPECT_TRUE(can_lower(
      "{% if rewrite %}{% set messages=[{'role':'system','content':'S'}]+messages %}{% endif %}" +
      prefix + scan("", "user", "i") + target));
  for (
      const auto &source :
      {prefix + scan("", "assistant", "i") + target,
       prefix + scan("", "user", "i+1") + target,
       prefix + scan("{% set i=0 %}", "user", "loop.index0") + target,
       prefix + scan("", "user", "i") + "{% set scan.position=99 %}" + target,
       prefix + scan("", "user", "i") + "{% set alias=scan %}" + target,
       prefix + scan("", "user", "i") + "{% set records=messages[1:] %}" +
           target,
       prefix + "{% set messages=messages[1:] %}" + scan("", "user", "i") +
           target,
       "{% set range=other %}" + prefix + scan("", "user", "i") + target,
       prefix + scan("", "user", "i") +
           "{% macro mutate(n) %}{% if n %}{{ mutate(n-1) }}{% else %}"
           "{% set scan.position=99 %}{% endif %}{% endmacro %}{{ mutate(1) }}" +
           target}) {
    SCOPED_TRACE(source);
    EXPECT_FALSE(can_lower(source));
  }
}

TEST(TextFormatAnalysisTest, PairedPipeReasoningFramesAreSourceDerived) {
  for (const auto &[open, close] :
       {std::pair<std::string, std::string>{"<|trace>", "<trace|>"},
        {"[|arbitrary-name]", "[arbitrary-name|]"}}) {
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    const auto source = Frame("{% if m.reasoning_content %}{{ '" + open +
                              "public\\n'+m.reasoning_content+'\\n" + close +
                              "' }}{% endif %}{{ m.content }}");
    ASSERT_TRUE(
        AnalyzeTextFormat(source, "pipe-pair.jinja", {}, &result, &diagnostic))
        << diagnostic.message;
    bool found = false;
    for (const auto &alternative : result.alternatives) {
      if (alternative.reasoning_open.empty())
        continue;
      found = true;
      EXPECT_EQ(alternative.reasoning_open, open);
      EXPECT_EQ(alternative.reasoning_close, close);
      EXPECT_EQ(alternative.reasoning_after_open, "public\n");
      EXPECT_EQ(alternative.reasoning_before_close, "\n");
    }
    EXPECT_TRUE(found);
  }
  for (
      const char *body :
      {"{% if m.reasoning_content %}{{ '<|wrong>'+m.reasoning_content+'<trace|>' }}{% endif %}{{ m.content }}",
       "{% if m.reasoning_content %}{{ m.reasoning_content+'<trace|>' }}{% endif %}{{ m.content }}"}) {
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(Frame(body), "bad-pipe.jinja", {}, &result,
                                   &diagnostic));
  }
}

TEST(TextFormatAnalysisTest, AdjacentDistinctPipeReasoningFramesAreLiteral) {
  const std::string open = "<|arbitrary_thought|>", close = "<|arbitrary_end|>";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(Frame("{% if m.reasoning_content %}{{ '" +
                                      open + "'+m.reasoning_content+'" + close +
                                      "' }}{% endif %}{{ m.content }}"),
                                "adjacent-pipes.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &alternative : result.alternatives) {
    EXPECT_EQ(alternative.reasoning_open, open);
    EXPECT_EQ(alternative.reasoning_close, close);
  }
  for (const auto &body :
       {"{% if m.reasoning_content %}{{ '" + open +
            "gap'+m.reasoning_content+'" + close +
            "' }}{% endif %}{{ m.content }}",
        "{% if m.reasoning_content %}{{ '" + open +
            "'+m.reasoning_content+'gap" + close +
            "' }}{% endif %}{{ m.content }}",
        "{% if m.reasoning_content %}{{ '" + open + "'+m.reasoning_content+'" +
            open + "' }}{% endif %}{{ m.content }}"}) {
    TextFormatAnalysis rejected;
    EXPECT_FALSE(AnalyzeTextFormat(Frame(body), "bad-adjacent.jinja", {},
                                   &rejected, &diagnostic));
  }
}

TEST(TextFormatAnalysisTest, ContentMacroShortcutDoesNotCaptureSharedState) {
  const std::string macro =
      "{% macro clean(text) %}{% set state=namespace(value='') %}"
      "{% for piece in text.split('|') %}"
      "{% set state.value=state.value+piece %}{% endfor %}"
      "{{ state.value|trim }}{% endmacro %}";
  for (
      const auto &source :
      {macro + Frame("{{ clean(m.content) }}"),
       "{% set namespace=other %}" + macro +
           Frame(
               "{% if m.content is string %}{{ clean(m.content) }}{% endif %}"),
       std::string("{% set external=namespace(value='') %}") +
           "{% macro clean(text) %}{% for p in text.split('|') %}"
           "{% set external.value=external.value+p %}{% endfor %}"
           "{{ external.value }}{% endmacro %}" +
           Frame(
               "{% if m.content is string %}{{ clean(m.content) }}{% endif %}")}) {
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "nonprivate-content.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest,
     EmptyRangeProofRejectsStepShadowingAndUnequalBounds) {
  for (const char *range :
       {"range(loop.index0, messages|length)",
        "range(loop.index0+1, messages|length, 1)",
        "range(start=loop.index0+1, stop=messages|length)"}) {
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(
        Frame("{{ m.content }}{% for k in " + std::string(range) +
              " %}{{ m.content }}{% endfor %}"),
        "unsupported-range.jinja", {}, &result, &diagnostic));
  }
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(
      "{% set range=other %}" +
          Frame(
              "{{ m.content }}{% for k in range(loop.index0+1, messages|length) %}"
              "{{ m.content }}{% endfor %}"),
      "shadowed-range.jinja", {}, &result, &diagnostic));
}

TEST(TextFormatAnalysisTest, OptionalHistoryFieldsRetainTheirActualValues) {
  const auto source = Frame(
      "{{ m.content }}" +
      ConditionalArgumentCalls(
          "m.get('auxiliary_data') is defined and m.get('auxiliary_data') is none "
          "and m.auxiliary_data is undefined"));
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "optional-history.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  const std::string call =
      R"({"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}})";
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(
        source, result.adaptation_selector_template, bytecode, &result);
    ASSERT_NE(prepared, nullptr);
    for (bool present : {false, true}) {
      const auto message =
          "{\"role\":\"assistant\",\"content\":\"A\",\"tool_calls\":[" + call +
          "]" + (present ? ",\"auxiliary_data\":\"kept\"}" : "}");
      const auto base = "{\"messages\":[" + message + "]}";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared,
                         WorkerEnvironment(result, base, message, 0, call, 0),
                         &id, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(id, &facts));
      EXPECT_EQ(mode, 0);
      EXPECT_EQ(facts.arguments_need_mapping, !present);
      EXPECT_EQ(facts.arguments_observe_string, present);
    }
  }
}

TEST(TextFormatAnalysisTest,
     MissingMemberRejectsEffectfulReceiversAndKeywords) {
  for (
      const char *lookup :
      {"(m if raise_exception('receiver failure') else m).auxiliary_data",
       "(m if raise_exception('receiver failure') else m)['auxiliary_data']",
       "(m if raise_exception('receiver failure') else m).get('auxiliary_data')",
       "m.get(key='auxiliary_data')"}) {
    const auto source = Frame("{% if " + std::string(lookup) +
                              " is undefined %}{{ m.content }}{% endif %}");
    TextFormatAnalysis result;
    result.alternatives.emplace_back().assistant_header = "preserved";
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "missing-member-receiver.jinja", {},
                                   &result, &diagnostic))
        << lookup;
    ASSERT_EQ(result.alternatives.size(), 1u);
    EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest,
     TargetFieldVersionsRejectUnownedOrNonDominatingWrites) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"", "{% if m.tool_calls %}{% set state.kind=none %}{% endif %}"},
      {"{% set alias=state %}", "{% set state.kind=none %}"},
      {"{% macro touch() %}{% set state.kind='changed' %}{% endmacro %}",
       "{% set state.kind=none %}{{ touch() }}"},
      {"", "{% set state.kind=none %}{% for c in m.tool_calls %}"
           "{% set state.kind='changed' %}{% endfor %}"},
      {"", "{% set state.kind=none %}{% if m.tool_calls %}"
           "{% set state.kind=supplied %}{% endif %}"},
      {"", "{% set state.kind=none %}{% set state=namespace(kind=none) %}"},
      {"",
       "{% set state.kind=none %}{% if raise_exception('guard effect') %}"
       "{% set state.kind='changed' %}{% else %}{% set state.kind='changed' %}{% endif %}"},
      {"",
       "{% set state.kind=raise_exception('write effect') %}{% set state.kind=none %}"}};
  for (const auto &[prelude, writes] : cases) {
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(
        "{% set state=namespace(kind=none) %}" + prelude +
            Frame(
                writes +
                "{% if state.kind=='changed' %}{{ '[changed]' }}{% endif %}{{ m.content }}"),
        "target-field-ownership.jinja", {}, &result, &diagnostic))
        << writes << ": " << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, OnlyCanonicalFutureReasoningDefinesCapture) {
  for (const char *lookup :
       {"m.thinking", "m.reasoning", "m.get('thinking')", "m.get('reasoning')",
        "m.auxiliary_data", "m['auxiliary_data']", "m.get('auxiliary_data')"}) {
    const auto source = Frame("{% set r=" + std::string(lookup) +
                              " %}{% if r %}{{ '<think>'+r+'</think>' }}"
                              "{% endif %}{{ m.content }}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "absent-reason-alias.jinja", {},
                                  &result, &diagnostic))
        << lookup << ": " << diagnostic.message;
    ASSERT_FALSE(result.alternatives.empty());
    for (const auto &format : result.alternatives) {
      EXPECT_TRUE(format.reasoning_open.empty());
      EXPECT_TRUE(format.reasoning_close.empty());
      EXPECT_EQ(format.assistant_header, "<turn>assistant:");
    }
  }
}

TEST(TextFormatAnalysisTest,
     GeneratedToolRecordsUseOriginalAbsentFieldFallback) {
  for (const std::string_view field : {"c.function.content_type", "c.id"}) {
    SCOPED_TRACE(field);
    const std::string access(field);
    const std::string source = Frame(
        "{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}"
        "{{ " +
        access + " if " + access +
        " is defined else 'json' }}"
        "{{ '<call>{\"name\":' }}{{ c.function.name|tojson }}"
        "{{ ',\"arguments\":' }}{{ c.function.arguments|tojson }}{{ '}</call>' }}"
        "{% endfor %}{% endif %}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        AnalyzeTextFormat(source, "call-shape.jinja", {}, &result, &diagnostic))
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, GeneratedFunctionShapeNeedsAnExistingCall) {
  const auto source = Frame(
      "{% set f=m.tool_calls[0].function %}"
      "{{ f.content_type if f.content_type is defined else 'json' }}{{ m.content }}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "missing-first-call.jinja", {},
                                 &result, &diagnostic));
}

TEST(TextFormatAnalysisTest,
     FunctionShapeDeclinesConditionalAndEffectfulReceivers) {
  for (const char *receiver :
       {"(c.function if option else supplied)", "(c.function if option else c)",
        "m.tool_calls[raise_exception('index effect')].function"}) {
    const auto source =
        Frame("{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}"
              "{% set f=" +
              std::string(receiver) +
              " %}"
              "{{ f.content_type if f.content_type is defined else 'json' }}"
              "{{ c.function.name|tojson }}{{ c.function.arguments|tojson }}"
              "{% endfor %}{% endif %}");
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "unproved-function.jinja", {},
                                   &result, &diagnostic))
        << source;
  }
}

TEST(TextFormatAnalysisTest, CompactAdaptationKeepsConservativeFallback) {
  for (
      const auto &[path, eligible] : std::vector<std::pair<std::string, bool>>{
          {"lib/text/testing/fixtures/chat_templates/qwen3/5da44855.jinja",
           true},
          {"lib/text/testing/fixtures/chat_templates/compact_chatml/f45005c5.jinja",
           true},
          {"lib/text/testing/fixtures/chat_templates/qwen35/7f0e5290.jinja",
           true},
          {"lib/text/testing/fixtures/chat_templates/qwen35/c3cf9e34.jinja",
           true}}) {
    SCOPED_TRACE(path);
    std::ifstream file(SourceRoot() / path);
    ASSERT_TRUE(file);
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, path, {}, &analysis, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(analysis.compact_adaptation.has_value(), eligible);
    if (analysis.compact_adaptation) {
      EXPECT_EQ(analysis.compact_adaptation->selections,
                (std::array<int64_t, 8>{0, 1, 2, 2, 4, 5, 6, 6}));
      if (path.find("/qwen35/") != std::string::npos) {
        bool calls_render_content = false;
        std::set<std::string> active_snapshots;
        const auto inspect = [&](auto &&self, const Expr &expression) -> void {
          jinja::VisitSyntax(expression, [&](const Expr &item) {
            calls_render_content |= item.kind == Expr::Kind::Call &&
                                    !item.args.empty() &&
                                    item.args[0].kind == Expr::Kind::Name &&
                                    item.args[0].text == "render_content";
            if (item.kind != Expr::Kind::Name ||
                !active_snapshots.insert(item.text).second)
              return;
            const auto snapshot =
                analysis.selector_binding_expressions.find(item.text);
            if (snapshot != analysis.selector_binding_expressions.end())
              self(self, snapshot->second);
            active_snapshots.erase(item.text);
          });
        };
        for (const auto &predicate : analysis.compact_adaptation->predicates)
          inspect(inspect, predicate);
        EXPECT_FALSE(calls_render_content);
      }
      if (path.find("compact_chatml") == std::string::npos) {
        if (path.find("/qwen35/") == std::string::npos)
          EXPECT_TRUE(analysis.compact_adaptation->prelude.body.empty());
      } else {
        EXPECT_FALSE(analysis.compact_adaptation->prelude.body.empty());
        const auto count = [&](auto &&self, const Expr &expr) -> size_t {
          size_t result = 1;
          for (const auto &arg : expr.args)
            result += self(self, arg);
          return result;
        };
        EXPECT_LT(count(count, analysis.compact_adaptation->predicates[2]),
                  256u);
      }
    }
  }
  const auto body =
      Frame("{{ m.content }}" + ConditionalArgumentCalls("choose_mapping"));
  for (
      const auto &[prefix, eligible] :
      std::vector<std::pair<std::string, bool>>{
          {"{% set choose_mapping=flag | default(false) %}", true},
          {"{% set state=namespace(mapping=false) %}"
           "{% if flag %}{% set state.mapping=true %}{% endif %}"
           "{% set choose_mapping=state.mapping %}",
           true},
          {"{% set state=namespace(noise=0) %}"
           "{% macro side() %}{% set state.noise=state.noise+1 %}x{% endmacro %}"
           "{% set ignored=side() %}"
           "{% set choose_mapping=flag | default(false) %}",
           true},
          {"{% set state=namespace(mapping=false) %}"
           "{% macro writer() %}{% set state.mapping=true %}x{% endmacro %}"
           "{% set ignored=writer() %}"
           "{% set choose_mapping=state.mapping %}",
           true},
          {"{% set first=namespace(mapping=false) %}"
           "{% set second=namespace(mapping=false) %}"
           "{% macro decision() %}{{ flag }}{% endmacro %}"
           "{% set second.mapping=decision() %}"
           "{% set first.mapping=second.mapping %}"
           "{% set choose_mapping=first.mapping %}",
           true},
          {"{% set state=namespace(mapping=false) %}"
           "{% macro condition() %}{{ flag }}{% endmacro %}"
           "{% if condition() %}{% set state.mapping=true %}{% endif %}"
           "{% set choose_mapping=state.mapping %}",
           true},
          {"{% set state=namespace(mapping=false) %}"
           "{% macro condition() %}{{ flag }}{% endmacro %}"
           "{% if condition() %}{% set state.mapping=true %}{% endif %}"
           "{% set state.mapping=missing %}"
           "{% set choose_mapping=state.mapping %}",
           false},
          {"{% set state=namespace(mapping=missing) %}"
           "{% macro condition() %}{{ flag }}{% endmacro %}"
           "{% if condition() %}{% set state.mapping=true %}{% endif %}"
           "{% set choose_mapping=state.mapping %}",
           false},
          {"{% set state=namespace(mapping=false) %}"
           "{% macro condition() %}{{ flag }}{% endmacro %}"
           "{% macro overwrite() %}{% set state.mapping=missing %}x{% endmacro %}"
           "{% if condition() %}{% set state.mapping=true %}{% endif %}"
           "{% set ignored=overwrite() %}"
           "{% set choose_mapping=state.mapping %}",
           false},
          {"{% set first=namespace(mapping=false) %}"
           "{% set second=namespace() %}"
           "{% set state=first %}"
           "{% macro condition() %}{{ flag }}{% endmacro %}"
           "{% if condition() %}{% set state.mapping=true %}{% endif %}"
           "{% set state=second %}"
           "{% set choose_mapping=state.mapping %}",
           false},
          {"{% set state=namespace(mapping=false) %}"
           "{% set choose_mapping=state %}",
           false},
          {"{% set state=namespace(mapping=false) %}"
           "{% set alias=state %}"
           "{% set choose_mapping=alias %}",
           false},
          {"{% set state=namespace(mapping=false) %}"
           "{% set state.mapping=state %}"
           "{% set choose_mapping=state.mapping %}",
           false},
          {"{% macro decision() %}{{ flag }}{% endmacro %}"
           "{% set choose_mapping=decision() %}",
           false},
          {"{% macro decision() %}{{ missing.attribute }}{% endmacro %}"
           "{% set choose_mapping=decision() %}",
           false},
          {"{% macro decision() %}{{ flag }}{% endmacro %}"
           "{% if decision() %}{% set choose_mapping=true %}"
           "{% else %}{% set choose_mapping=false %}{% endif %}",
           false},
          {"{% set state=namespace(mapping=false) %}"
           "{% set alias=state %}"
           "{% macro decision() %}{{ flag }}{% endmacro %}"
           "{% set alias.mapping=decision() %}"
           "{% set choose_mapping=state.mapping %}",
           false},
          {"{% macro namespace() %}{{ flag }}{% endmacro %}"
           "{% set choose_mapping=namespace() %}",
           false},
          {"{% set state=namespace(n=0) %}"
           "{% macro side() %}{% set state.n=state.n+1 %}x{% endmacro %}"
           "{% macro transitive() %}{{ side() }}{% endmacro %}"
           "{% set choose_mapping=flag|default(transitive()) %}",
           false}}) {
    SCOPED_TRACE(prefix);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(prefix + body, "dependency.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(analysis.compact_adaptation.has_value(), eligible);
  }
  // All three normalized features are dynamic, and explicit STRING
  // normalization embeds the first mapping root inside the second predicate.
  // The old tree may turn that second predicate into a path-specific fact for
  // the content predicate. Preserve it instead of using a flat global fact.
  const auto conditional_root = Frame(
      "{% if m.content is string %}{{ m.content }}{% else %}"
      "{% for part in m.content %}{{ part.text }}{% endfor %}{% endif %}" +
      ConditionalArgumentCalls("choose_mapping"));
  TextFormatAnalysis conditional;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(conditional_root, "conditional-root.jinja", {},
                                &conditional, &diagnostic))
      << diagnostic.message;
  EXPECT_FALSE(conditional.compact_adaptation);
  GeneratedTemplate fallback;
  ASSERT_TRUE(CompileAdaptationSelector(conditional_root,
                                        "conditional-root.jinja", conditional,
                                        &fallback, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(fallback.source.find("view<8xi64>"), std::string::npos);
}

TEST(TextFormatAnalysisTest,
     OrderedBooleanFactoringPreservesSelectionAndErrors) {
  Diagnostic diagnostic;
  const auto parse = [&](std::string_view expression) {
    Template ast;
    EXPECT_TRUE(ParseTemplate("{{ " + std::string(expression) + " }}", &ast,
                              &diagnostic))
        << diagnostic.message;
    return ast.body.empty() ? Expr{} : std::move(ast.body.front().expression);
  };
  const auto prepare = [&](const Expr &predicate, std::string_view suffix,
                           bool bytecode) {
    DecisionProgram program{{}, {predicate}, {0, 1}};
    GeneratedTemplate generated;
    const auto entrypoint = "test.factor_" + std::string(suffix);
    const auto prefix = entrypoint + ".";
    if (!hrx::jinja::internal::CompileTemplateDecisionTable(
            "{{ predicate }}", "factor.jinja", program, entrypoint, prefix, {},
            &generated, &diagnostic)) {
      ADD_FAILURE() << diagnostic.message;
      return std::unique_ptr<PreparedTemplate>{};
    }
    return PrepareProduct(generated, bytecode);
  };
  const auto compare = [&](PreparedTemplate &old, PreparedTemplate &factored,
                           std::string_view environment) {
    int64_t old_id = -1, old_mode = -1, factored_id = -1, factored_mode = -1;
    std::string old_error, factored_error;
    const bool old_ok =
        old.SelectFormat(environment, &old_id, &old_mode, &old_error);
    const bool factored_ok = factored.SelectFormat(
        environment, &factored_id, &factored_mode, &factored_error);
    EXPECT_EQ(factored_ok, old_ok);
    if (old_ok) {
      EXPECT_EQ(factored_id, old_id);
      EXPECT_EQ(factored_mode, old_mode);
    } else {
      EXPECT_EQ(factored_error, old_error);
    }
  };

  const auto consecutive =
      parse("(guard and broken.get('x')) or (guard and fallback)");
  const auto factored_consecutive =
      internal::FactorBooleanPathsForTesting(consecutive);
  const auto expected = parse("guard and (broken.get('x') or fallback)");
  EXPECT_TRUE(SameExpressionIgnoringLocations(factored_consecutive, expected));
  const auto nonconsecutive =
      parse("(guard and first) or middle or (guard and broken.get('x'))");
  const auto factored_nonconsecutive =
      internal::FactorBooleanPathsForTesting(nonconsecutive);
  EXPECT_TRUE(
      SameExpressionIgnoringLocations(factored_nonconsecutive, nonconsecutive));
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto old_consecutive = prepare(consecutive, "old_consecutive", bytecode);
    auto new_consecutive =
        prepare(factored_consecutive, "new_consecutive", bytecode);
    ASSERT_NE(old_consecutive, nullptr);
    ASSERT_NE(new_consecutive, nullptr);
    compare(*old_consecutive, *new_consecutive,
            R"({"guard":false,"broken":0,"fallback":true})");
    compare(*old_consecutive, *new_consecutive,
            R"({"guard":true,"broken":0,"fallback":true})");
    compare(*old_consecutive, *new_consecutive,
            R"({"guard":true,"broken":{"x":false},"fallback":true})");

    auto old_nonconsecutive =
        prepare(nonconsecutive, "old_nonconsecutive", bytecode);
    auto new_nonconsecutive =
        prepare(factored_nonconsecutive, "new_nonconsecutive", bytecode);
    ASSERT_NE(old_nonconsecutive, nullptr);
    ASSERT_NE(new_nonconsecutive, nullptr);
    compare(*old_nonconsecutive, *new_nonconsecutive,
            R"({"guard":true,"first":false,"middle":true,"broken":0})");
    compare(*old_nonconsecutive, *new_nonconsecutive,
            R"({"guard":true,"first":false,"middle":false,"broken":0})");
  }
}

TEST(TextFormatAnalysisTest, MixedFutureFallbackDoesNotBecomeReasoningCapture) {
  const auto source = Frame("{{ m.content or m.reasoning_content }}");
  TextFormatAnalysis result;
  result.alternatives.emplace_back().assistant_header = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "mixed-fallback.jinja", {}, &result,
                                 &diagnostic));
  ASSERT_EQ(result.alternatives.size(), 1u);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
  EXPECT_NE(diagnostic.message.find("unclassified non-finite"),
            std::string::npos)
      << diagnostic.message;
}

TEST(TextFormatAnalysisTest, OverwrittenMacroMessageDoesNotKeepTargetIdentity) {
  const std::string source =
      "{% macro show(record) %}{% if alternate | default(false) %}"
      "{% set record=external_record %}{% endif %}"
      "{{ record.content }}{% endmacro %}" +
      Frame("{{ show(m) }}");
  TextFormatAnalysis result;
  result.alternatives.emplace_back().assistant_header = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "overwritten-message.jinja", {},
                                 &result, &diagnostic));
  ASSERT_EQ(result.alternatives.size(), 1u);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
  EXPECT_FALSE(diagnostic.message.empty());
}

TEST(TextFormatAnalysisTest, AdaptationFollowsConditionalFunctionAlias) {
  for (const char *alias :
       {"c.function", "c.function if c.function is defined else c",
        "c if c.function is undefined else c.function"}) {
    SCOPED_TRACE(alias);
    for (bool inspect_function : {false, true}) {
      // A nested function record has no further function field. Inspecting it
      // must retain the source STRING branch rather than force argument
      // mapping.
      if (inspect_function && std::string(alias) == "c.function")
        continue;
      auto calls = ConditionalArgumentCalls(
          inspect_function ? "fn.function is defined" : "true");
      for (auto at = calls.find("c.function"); at != std::string::npos;
           at = calls.find("c.function"))
        calls.replace(at, 10, "fn");
      const std::string loop = "{% for c in m.tool_calls %}";
      calls.insert(calls.find(loop) + loop.size(),
                   "{% set fn = " + std::string(alias) + " %}");
      const auto source = Frame("{{ m.content }}" + calls);
      TextFormatAnalysis analysis;
      Diagnostic diagnostic;
      ASSERT_TRUE(AnalyzeTextFormat(source, "function-alias.jinja", {},
                                    &analysis, &diagnostic))
          << diagnostic.message;
      const std::string call =
          R"({"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}})";
      const auto message =
          "{\"role\":\"assistant\",\"content\":\"A\",\"tool_calls\":[" + call +
          "]}";
      {
        constexpr bool bytecode = false;
        auto selector = PrepareSelection(
            source, analysis.adaptation_selector_template, bytecode, &analysis);
        ASSERT_NE(selector, nullptr);
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector,
                           WorkerEnvironment(analysis,
                                             "{\"messages\":[" + message + "]}",
                                             message, 0, call, 0),
                           &id, &mode));
        EXPECT_EQ(id, inspect_function ? kTextAdaptationArgumentStrings
                                       : kTextAdaptationMappingArguments);
        EXPECT_EQ(mode, 0);
      }
    }
  }
}

TEST(TextFormatAnalysisTest, AdaptationSelectionIsPerOriginalMessage) {
  const auto source =
      Frame("{{ m.content }}" + ConditionalArgumentCalls("message_index == 1"));
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "per-message-projection.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  const std::string call =
      R"({"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}})";
  const std::string message =
      "{\"role\":\"assistant\",\"content\":\"answer\",\"tool_calls\":[" + call +
      "]}";
  const std::string base =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"first\"}," + message +
      ",{\"role\":\"user\",\"content\":\"second\"}," + message +
      "],\"add_generation_prompt\":true}";
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(
        source, result.adaptation_selector_template, bytecode, &result);
    ASSERT_NE(prepared, nullptr);
    for (size_t index : {size_t{1}, size_t{3}, size_t{1}}) {
      SCOPED_TRACE(index);
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(
          *prepared, WorkerEnvironment(result, base, message, index, call, 0),
          &id, &mode));
      ASSERT_GE(id, 0);
      TextAdaptation adaptation;
      ASSERT_TRUE(DecodeTextAdaptation(id, &adaptation));
      EXPECT_EQ(mode, 0);
      EXPECT_EQ(adaptation.arguments_need_mapping, index == 1);
      if (index == 3)
        EXPECT_TRUE(adaptation.arguments_observe_string);
    }
  }
}

TEST(TextFormatAnalysisTest, NameDependentJsonWireFailsBeforeEmission) {
  const auto source =
      Frame("{{ m.content }}" +
            ConditionalArgumentCalls("c.function.name == 'structured'"));
  TextFormatAnalysis result;
  result.alternatives.emplace_back().assistant_header = "preserved";
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "name-dependent-wire.jinja", {},
                                 &result, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "value encoding must refer to exactly one semantic capture");
  EXPECT_EQ(diagnostic.source_name, "name-dependent-wire.jinja");
  // Statement source ranges begin just inside the opening tag delimiter.
  EXPECT_EQ(diagnostic.offset,
            source.find("{% if c.function.name == 'structured' %}") + 2);
  EXPECT_EQ(diagnostic.line, 1u);
  EXPECT_EQ(diagnostic.column, diagnostic.offset + 1);
  ASSERT_EQ(result.alternatives.size(), 1u);
  EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
}

TEST(TextFormatAnalysisTest, AdaptationSelectionIsPerOriginalToolCall) {
  // The name-dependent operation selects mapping demand, while the argument
  // wire has one source-type codec independent of the function name.
  const auto source = Frame(
      "{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}"
      "{% if c.function.name == 'structured' %}"
      "{% for inspected_key, inspected_value in c.function.arguments.items() %}"
      "{% endfor %}{% endif %}"
      "{{ '<call>{\"name\":' }}{{ c.function.name | tojson }}"
      "{{ ',\"arguments\":' }}"
      "{{ c.function.arguments if c.function.arguments is string "
      "else c.function.arguments | tojson }}"
      "{{ '}</call>' }}{% endfor %}{% endif %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "per-call-projection.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  const std::string structured =
      R"({"type":"function","function":{"name":"structured","arguments":"{\"x\":1}"}})";
  const std::string raw =
      R"({"type":"function","function":{"name":"raw","arguments":"{\"x\":2}"}})";
  const std::string message =
      "{\"role\":\"assistant\",\"content\":\"answer\",\"tool_calls\":[" +
      structured + "," + raw + "]}";
  const std::string base =
      "{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}," + message +
      "],\"add_generation_prompt\":true}";
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareSelection(
        source, result.adaptation_selector_template, bytecode, &result);
    ASSERT_NE(prepared, nullptr);
    for (size_t index : {size_t{0}, size_t{1}, size_t{0}}) {
      SCOPED_TRACE(index);
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(
          Select(*prepared,
                 WorkerEnvironment(result, base, message, 1,
                                   index == 0 ? structured : raw, index),
                 &id, &mode));
      ASSERT_GE(id, 0);
      TextAdaptation adaptation;
      ASSERT_TRUE(DecodeTextAdaptation(id, &adaptation));
      EXPECT_EQ(mode, 0);
      EXPECT_EQ(adaptation.arguments_need_mapping, index == 0);
      if (index == 1)
        EXPECT_TRUE(adaptation.arguments_observe_string);
    }
  }
}

void ExpectMappingProjection(std::string_view argument_body,
                             const char *source_name, bool raw_string_must_fail,
                             const char *analysis_error = nullptr) {
  const auto source = Frame(
      "{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}"
      "{{ '<call>{\"name\":' }}{{ c.function.name | tojson }}"
      "{{ ',\"arguments\":' }}" +
      std::string(argument_body) + "{{ '}</call>' }}{% endfor %}{% endif %}");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  if (analysis_error) {
    result.alternatives.emplace_back().assistant_header = "preserved";
    EXPECT_FALSE(
        AnalyzeTextFormat(source, source_name, {}, &result, &diagnostic));
    EXPECT_EQ(diagnostic.message, analysis_error);
    EXPECT_EQ(diagnostic.source_name, source_name);
    EXPECT_EQ(diagnostic.offset,
              source.find("{% if c.function.arguments is string %}") + 2);
    EXPECT_EQ(diagnostic.line, 1u);
    EXPECT_EQ(diagnostic.column, diagnostic.offset + 1);
    ASSERT_EQ(result.alternatives.size(), 1u);
    EXPECT_EQ(result.alternatives[0].assistant_header, "preserved");
  } else {
    ASSERT_TRUE(
        AnalyzeTextFormat(source, source_name, {}, &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ':'
        << diagnostic.message;
  }
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, source_name, &generated, &diagnostic))
      << diagnostic.message;
  const std::string raw_call =
      R"({"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}})";
  const std::string mapped_call =
      R"({"type":"function","function":{"name":"f","arguments":{"x":1}}})";
  const auto message = [](const std::string &call) {
    return "{\"role\":\"assistant\",\"content\":\"answer\","
           "\"tool_calls\":[" +
           call + "]}";
  };
  const auto request = [&](const std::string &call, bool generation) {
    return "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"}," +
           message(call) +
           "],\"add_generation_prompt\":" + (generation ? "true}" : "false}");
  };
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    TextAdaptation adaptation;
    if (!analysis_error) {
      auto selector = PrepareSelection(
          source, result.adaptation_selector_template, bytecode, &result);
      ASSERT_NE(selector, nullptr);
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector,
                         WorkerEnvironment(result, request(raw_call, true),
                                           message(raw_call), 1, raw_call, 0),
                         &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_TRUE(DecodeTextAdaptation(id, &adaptation));
      EXPECT_EQ(mode, 0);
      EXPECT_TRUE(adaptation.arguments_need_mapping);
      EXPECT_FALSE(adaptation.arguments_observe_string);
    }

    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(renderer, nullptr);
    std::string rendered = "preserved", error;
    if (raw_string_must_fail) {
      EXPECT_FALSE(
          renderer->Render(request(raw_call, false), &rendered, &error));
      EXPECT_EQ(rendered, "preserved");
      EXPECT_FALSE(error.empty());
    }
    // Supported formats exercise the selected projection on native wire
    // input. For a rejected codec, mapped input proves only original renderer
    // behavior; no adaptation decision is claimed for an unavailable format
    // product.
    const auto &projected_call =
        analysis_error || adaptation.arguments_need_mapping ? mapped_call
                                                            : raw_call;
    ASSERT_TRUE(
        renderer->Render(request(projected_call, false), &rendered, &error))
        << error;
    EXPECT_EQ(rendered, "<turn>assistant:answer<call>{\"name\":\"f\","
                        "\"arguments\":{\"x\": 1}}</call></turn>");
  }
}

TEST(TextFormatAnalysisTest, ExplicitMappingRejectionEstablishesProjection) {
  ExpectMappingProjection(
      "{% if c.function.arguments is not mapping %}"
      "{{ raise_exception('arguments must be a mapping') }}{% endif %}"
      "{{ c.function.arguments | tojson }}",
      "mapping-rejection.jinja", true);
}

TEST(TextFormatAnalysisTest,
     RejectedStringEmissionFailsCodecButRetainsRendererSemantics) {
  ExpectMappingProjection(
      "{% if c.function.arguments is string %}"
      "{{ c.function.arguments }}"
      "{{ raise_exception('parse native STRING arguments first') }}"
      "{% endif %}"
      "{% if c.function.arguments is not mapping %}"
      "{{ raise_exception('arguments must be a mapping') }}{% endif %}"
      "{{ c.function.arguments | tojson }}",
      "rejected-string-emission.jinja", true,
      "source rejects this captured value type");
}

TEST(TextFormatAnalysisTest, EstablishedMappingMakesMemberGuardNoncyclic) {
  ExpectMappingProjection(
      "{% set member = c.function.arguments.x %}"
      "{% if member %}{% for key, value in c.function.arguments.items() %}"
      "{% endfor %}{% endif %}{{ c.function.arguments | tojson }}",
      "redundant-member-guard.jinja", false);
}

TEST(TextFormatAnalysisTest,
     RepeatedConditionalPrefixDropsPreserveNativeSelection) {
  constexpr size_t joins = 20;
  std::string source;
  for (size_t i = 0; i < joins; ++i)
    source +=
        "{% if drop_" + std::to_string(i) +
        " | default(false) %}{% set messages = messages[1:] %}{% endif %}";
  source += "{% for m in messages %}{% if m.role == 'assistant' %}"
            "{{ '<A>' + m.content }}{% if loop.length == 2 %}"
            "{{ '</two>' }}{% else %}{{ '</many>' }}{% endif %}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "conditional-prefixes.jinja", {},
                                &result, &diagnostic))
      << diagnostic.message;
  std::string messages = "[";
  for (size_t i = 0; i < joins + 1; ++i) {
    if (i)
      messages += ',';
    messages += R"({"role":"user","content":"U"})";
  }
  messages += ']';
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (int pattern : {0, 1, 2}) {
      SCOPED_TRACE(pattern);
      std::string environment =
          "{\"messages\":" + messages + ",\"add_generation_prompt\":true";
      size_t dropped = 0;
      for (size_t i = 0; i < joins; ++i) {
        const bool drop = pattern == 1 || (pattern == 2 && i % 2 == 0);
        environment +=
            ",\"drop_" + std::to_string(i) + "\":" + (drop ? "true" : "false");
        dropped += drop;
      }
      environment += '}';
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      // The completed sequence retains one real historical user even when
      // every optional drop executes, so the appended assistant survives.
      EXPECT_EQ(result.alternatives[id].frame_suffix,
                joins + 2 - dropped == 2 ? "</two>" : "</many>");
      EXPECT_EQ(result.alternatives[id].generation_prefix, "<A>");
      EXPECT_EQ(mode, 0);
    }
  }
}

std::string LeadingPrefixSource(std::string_view second_role = "developer",
                                bool varying_suffix = true) {
  return "{% if not messages %}{{ raise_exception('No messages provided.') }}"
         "{% endif %}{% set num_sys = 0 %}"
         "{% if messages[0].role == 'system' or messages[0].role == '" +
         std::string(second_role) +
         "' %}{% if messages | length > 1 and "
         "(messages[1].role == 'system' or messages[1].role == '" +
         std::string(second_role) +
         "') %}{% set num_sys = 2 %}{% else %}{% set num_sys = 1 %}"
         "{% endif %}{% endif %}"
         "{% for m in messages %}{% if m.role == 'user' %}"
         "{{ '<U>' + m.content + '</U>' }}"
         "{% elif m.role == 'assistant' and loop.index0 >= num_sys %}"
         "{{ '<A>' + m.content }}" +
         (varying_suffix ? std::string("{% if num_sys == 2 %}{{ '</two>' }}"
                                       "{% elif num_sys == 1 %}{{ '</one>' }}"
                                       "{% else %}{{ '</zero>' }}{% endif %}")
                         : std::string("{{ '</turn>' }}")) +
         "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<A>' }}"
         "{% endif %}";
}

TEST(TextFormatAnalysisTest, GuardedLeadingRecordAliasesExcludeAssistant) {
  for (auto role : {"developer", "assistant"}) {
    SCOPED_TRACE(role);
    auto source = LeadingPrefixSource(role, false);
    const auto declaration = source.find("{% set num_sys");
    ASSERT_NE(declaration, std::string::npos);
    const std::string aliases =
        "{% set first = messages[0] if messages | length > 0 else none %}"
        "{% set second = messages[1] if messages | length > 1 else none %}";
    source.insert(declaration, aliases);
    for (const auto &[indexed, guarded] :
         {std::pair{"messages[0].role", "first.role"},
          std::pair{"messages[1].role", "second.role"}}) {
      size_t offset = 0;
      while ((offset = source.find(indexed, offset)) != std::string::npos) {
        source.replace(offset, std::string_view(indexed).size(), guarded);
        offset += std::string_view(guarded).size();
      }
    }
    const auto first = source.find("{% if first.role");
    ASSERT_NE(first, std::string::npos);
    source.insert(first + std::string_view("{% if ").size(), "first and (");
    const auto end = source.find(" %}", first);
    ASSERT_NE(end, std::string::npos);
    source.insert(end, ")");
    const auto second = source.find("messages | length > 1 and");
    ASSERT_NE(second, std::string::npos);
    source.replace(second, std::string_view("messages | length > 1").size(),
                   "second");
    Diagnostic diagnostic;
    TextFormatAnalysis result;
    const bool accepted = AnalyzeTextFormat(source, "leading-alias.jinja", {},
                                            &result, &diagnostic);
    EXPECT_EQ(accepted, std::string_view(role) == "developer")
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, ToolResultReorderRequiresAppendPreservation) {
  constexpr auto body =
      "{% set ns = namespace(out=[], pending=[]) %}"
      "{% for m in messages + [none] %}"
      "{% if m is none or m.role != 'tool' %}"
      "{% if ns.pending %}{% set ns.pending = ns.pending | sort(attribute='key') %}{% endif %}"
      "{% for item in ns.pending %}{% set ns.out = ns.out + [item.message] %}{% endfor %}"
      "{% set ns.pending = [] %}"
      "{% if not (m is none) %}{% set ns.out = ns.out + [m] %}{% endif %}"
      "{% else %}{% set ns.pending = ns.pending + [{'key': m.name, 'message': m}] %}"
      "{% endif %}{% endfor %}{% set history = ns.out %}"
      "{% for row in history %}{{ '<' + row.role + '>' + row.content + '</turn>' }}"
      "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  for (bool keep_tail : {false, true}) {
    SCOPED_TRACE(keep_tail);
    const std::string source =
        std::string(keep_tail ? "{% set messages = messages %}"
                              : "{% set messages = messages[:-1] %}") +
        body;
    Diagnostic diagnostic;
    TextFormatAnalysis result;
    EXPECT_EQ(AnalyzeTextFormat(source, "tool-reorder.jinja", {}, &result,
                                &diagnostic),
              keep_tail)
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, EmptyTargetRoutesRemainNonAdmitted) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if emit_target %}{{ '<A>' + m.content + '<|eot_id|>' }}"
      "{% endif %}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "empty-target.jinja", {}, &result, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives) {
    EXPECT_FALSE(format.assistant_pattern.empty());
    EXPECT_EQ(format.assistant_header, "<A>");
    EXPECT_EQ(format.frame_suffix, "<|eot_id|>");
  }
  GeneratedTemplate generated;
  ASSERT_TRUE(
      CompileTemplate(source, "empty-target.jinja", &generated, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto renderer = PrepareProduct(generated, bytecode);
    auto selector =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(renderer, nullptr);
    ASSERT_NE(selector, nullptr);
    for (bool generation : {false, true}) {
      for (bool emits : {false, true}) {
        const auto environment =
            std::string(
                R"({"messages":[{"role":"assistant","content":"payload"}],"emit_target":)") +
            (emits ? "true" : "false") +
            ",\"add_generation_prompt\":" + (generation ? "true}" : "false}");
        SCOPED_TRACE(environment);
        std::string rendered, error;
        ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
        EXPECT_EQ(rendered, std::string(emits ? "<A>payload<|eot_id|>" : "") +
                                (generation ? "<A>" : ""));
        int64_t id = -41, mode = -42;
        if (emits) {
          ASSERT_TRUE(Select(*selector, environment, &id, &mode));
          ASSERT_GE(id, 0);
          ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
          EXPECT_EQ(result.alternatives[id].frame_suffix, "<|eot_id|>");
          EXPECT_EQ(result.alternatives[id].generation_prefix,
                    generation ? "<A>" : "");
        } else {
          EXPECT_FALSE(selector->SelectFormat(environment, &id, &mode, &error));
          EXPECT_NE(error.find("no source-qualified text format"),
                    std::string::npos)
              << error;
          EXPECT_EQ(id, -41);
          EXPECT_EQ(mode, -42);
        }
      }
    }
  }
}

TEST(TextFormatAnalysisTest, LeadingPrefixCountsKeepOriginalBranchAnchors) {
  const auto source = LeadingPrefixSource();
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "leading-prefix.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate generated;
  ASSERT_TRUE(
      CompileTemplate(source, "leading-prefix.jinja", &generated, &diagnostic))
      << diagnostic.message;
  struct Case {
    std::vector<std::string> roles;
    const char *suffix;
  };
  const Case cases[] = {{{"user"}, "</zero>"},
                        {{"system"}, "</one>"},
                        {{"developer"}, "</one>"},
                        {{"system", "developer"}, "</two>"},
                        {{"system", "system"}, "</two>"},
                        {{"user", "system", "developer"}, "</zero>"}};
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto renderer = PrepareProduct(generated, bytecode);
    ASSERT_NE(renderer, nullptr);
    for (bool completed : {false, true}) {
      SCOPED_TRACE(completed ? "completed" : "live");
      auto selection = result.selector_template;
      // The production completion consumer uses the same selector with the
      // conceptual-target increment disabled for an already-present target.
      if (completed && !result.target_missing_binding.empty())
        for (auto &node : selection.body)
          if (node.kind == Node::Kind::Set &&
              node.text == result.target_missing_binding) {
            node.expression.kind = Expr::Kind::Integer;
            node.expression.text = "0";
          }
      auto selector = PrepareSelection(source, selection, bytecode);
      ASSERT_NE(selector, nullptr);
      for (const auto &item : cases) {
        std::string messages;
        for (const auto &role : item.roles) {
          if (!messages.empty())
            messages += ',';
          messages += "{\"role\":" + Quote(role) + ",\"content\":\"H\"}";
        }
        if (completed)
          messages += ",{\"role\":\"assistant\",\"content\":\"payload\"}";
        const auto environment =
            "{\"messages\":[" + messages +
            "],\"add_generation_prompt\":" + (completed ? "false}" : "true}");
        SCOPED_TRACE(environment);
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector, environment, &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
        EXPECT_EQ(result.alternatives[id].frame_suffix, item.suffix);
        std::string rendered, error;
        ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
        const auto tail = completed ? "<A>payload" + std::string(item.suffix)
                                    : std::string("<A>");
        ASSERT_GE(rendered.size(), tail.size());
        EXPECT_EQ(rendered.substr(rendered.size() - tail.size()), tail);
      }
      // The direct source rejection must remain ahead of any indexed read.
      const std::string empty =
          R"({"messages":[],"add_generation_prompt":true})";
      std::string rendered, error;
      EXPECT_FALSE(renderer->Render(empty, &rendered, &error));
      int64_t id = -41, mode = -42;
      EXPECT_FALSE(selector->SelectFormat(empty, &id, &mode, &error));
      EXPECT_EQ(id, -41);
      EXPECT_EQ(mode, -42);
    }
  }
}

TEST(TextFormatAnalysisTest, EmptySlicedBranchKeepsAfterAnchorCountBindings) {
  const std::string source =
      "{% if messages[0].role == 'system' %}{% set work=messages[1:] %}"
      "{% else %}{% set work=messages %}{% endif %}"
      "{% for m in work %}{% if m.role == 'assistant' %}"
      "{{ '<A>' + m.content + '</turn>' }}"
      "{% else %}{{ '<U>' + m.content + '</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "after-branch-count.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selection, original;
  ASSERT_TRUE(CompileTemplateSelector(source, "after-branch-count.jinja",
                                      analysis.selector_template, &selection,
                                      &diagnostic))
      << diagnostic.message;
  for (const auto &binding : selection.external_bindings)
    EXPECT_TRUE(binding == "messages" || binding == "add_generation_prompt")
        << "compiler-owned selector binding leaked: " << binding;
  ASSERT_TRUE(CompileTemplate(source, "after-branch-count.jinja", &original,
                              &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto selector = PrepareProduct(selection, bytecode);
    auto renderer = PrepareProduct(original, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (const bool system : {false, true}) {
      for (const bool generation : {false, true}) {
        const std::string environment =
            std::string("{\"messages\":[") +
            (system ? "{\"role\":\"system\",\"content\":\"S\"}," : "") +
            "{\"role\":\"user\",\"content\":\"Hi\"}],\"add_generation_prompt\":" +
            (generation ? "true}" : "false}");
        SCOPED_TRACE(environment);
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector, environment, &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
        EXPECT_EQ(analysis.alternatives[id].assistant_header, "<A>");
        EXPECT_EQ(analysis.alternatives[id].frame_suffix, "</turn>");
        EXPECT_EQ(analysis.alternatives[id].generation_prefix,
                  generation ? "<A>" : "");
        EXPECT_EQ(mode, 0);
        std::string actual, error;
        ASSERT_TRUE(renderer->Render(environment, &actual, &error)) << error;
        EXPECT_EQ(actual,
                  std::string("<U>Hi</turn>") + (generation ? "<A>" : ""));
      }
    }
  }
}

TEST(TextFormatAnalysisTest, CountedMacroSplitKeepsTypedListBeforeIndexing) {
  const char *source =
      "{% macro normalize(value) %}"
      "{{ ('HEAD|' if messages|length > 1 else 'ONE|') ~ value }}"
      "{% endmacro %}{% for m in messages %}"
      "{% if m.role == 'assistant' %}"
      "{% set text = normalize(m.content) %}"
      "{{ '<A>' + text.split('|')[-1] + '</A>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "counted-split.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  const TextFormatPart *content = nullptr;
  const auto find = [&](auto &&self,
                        const std::vector<TextFormatPart> &parts) -> void {
    for (const auto &part : parts) {
      if (!content && (part.capture == TextCapture::Content ||
                       (part.capture == TextCapture::Expression &&
                        HasCapture(part.body, TextCapture::Content))))
        content = &part;
      self(self, part.body);
      self(self, part.otherwise);
    }
  };
  find(find, analysis.alternatives.front().assistant_pattern);
  ASSERT_NE(content, nullptr);
  Template projection;
  projection.body.assign(analysis.selector_template.body.begin(),
                         analysis.selector_template.body.begin() +
                             analysis.selector_prelude_size);
  Node output;
  output.kind = Node::Kind::Output;
  output.expression = content->value_expression;
  projection.body.push_back(std::move(output));
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplateRenderer(source, "counted-split.jinja", projection,
                                      &generated, &diagnostic))
      << diagnostic.message;
  std::string fields;
  for (const auto &[name, capture] : analysis.predicate_bindings)
    if (capture == TextCapture::Content)
      fields += "," + Quote(name) + ":\"PAYLOAD\"";
  ASSERT_FALSE(fields.empty());
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (
        const char *messages :
        {"[]", R"([{"role":"user","content":"old"}])",
         R"([{"role":"user","content":"old"},{"role":"assistant","content":"prior"}])"}) {
      std::string actual, error;
      ASSERT_TRUE(prepared->Render("{\"messages\":" + std::string(messages) +
                                       ",\"add_generation_prompt\":true" +
                                       fields + "}",
                                   &actual, &error))
          << error;
      EXPECT_EQ(actual, "PAYLOAD");
    }
  }
}

TEST(TextFormatAnalysisTest, LeadingPrefixProofUsesEachTargetMode) {
  TextFormatAnalysis formats;
  Diagnostic diagnostic;
  // USER continuation requires one source-qualified assistant closure. Keep
  // the prefix count observable in assistant headers, while every arm has the
  // same closure. The full count-filter shape is exercised by the prior test;
  // it admits an empty assistant route without an additional range proof.
  const auto user_source = [](std::string_view role) {
    auto source = LeadingPrefixSource(role, false);
    const std::string filter =
        "m.role == 'assistant' and loop.index0 >= num_sys";
    source.replace(source.find(filter), filter.size(), "m.role == 'assistant'");
    const std::string body = "{{ '<A>' + m.content }}";
    source.replace(source.find(body), body.size(),
                   "{% if num_sys == 2 %}{{ '<TWO>' }}{% else %}{{ '<A>' }}"
                   "{% endif %}{{ m.content }}");
    return source;
  };
  const auto safe = user_source("developer");
  ASSERT_TRUE(
      AnalyzeTextFormat(safe, "prefix-modes.jinja", {}, &formats, &diagnostic))
      << diagnostic.message;
  TextUserContinuation continuation;
  ASSERT_TRUE(AnalyzeUserContinuation(safe, "prefix-modes.jinja", {}, formats,
                                      &continuation, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(formats, safe);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
      << error;
  GeneratedTemplate user_generated, original_generated;
  ASSERT_TRUE(CompileTemplateRenderer(safe, "prefix-user.jinja", recipe,
                                      &user_generated, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(CompileTemplate(safe, "prefix-user.jinja", &original_generated,
                              &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto user = PrepareProduct(user_generated, bytecode);
    auto original = PrepareProduct(original_generated, bytecode);
    ASSERT_NE(user, nullptr);
    ASSERT_NE(original, nullptr);
    std::string fragment;
    ASSERT_TRUE(
        user->Render("{" + Quote(continuation.text_binding) + ":\"payload\"}",
                     &fragment, &error))
        << error;
    EXPECT_EQ(fragment, "<U>payload</U><A>");
    for (
        const char *prefix :
        {"", R"({"role":"system","content":"S"},)",
         R"({"role":"system","content":"S"},{"role":"developer","content":"D"},)"}) {
      const auto environment =
          "{\"messages\":[" + std::string(prefix) +
          "{\"role\":\"user\",\"content\":\"payload\"}],\"add_generation_prompt\":true}";
      std::string rendered;
      ASSERT_TRUE(original->Render(environment, &rendered, &error)) << error;
      ASSERT_GE(rendered.size(), fragment.size());
      EXPECT_EQ(rendered.substr(rendered.size() - fragment.size()), fragment);
    }
  }
  // User is not the normal assistant target, but becomes the target for USER
  // continuation. Do not share the first mode's append-invariance conclusion.
  auto user_prefix = user_source("user");
  // Make the count observable in USER framing too: appending the user after a
  // singleton system can change num_sys from1 to2. An assistant-only proof
  // cannot justify a history-free USER fragment for this source.
  const std::string user_body = "{{ '<U>' + m.content + '</U>' }}";
  user_prefix.replace(
      user_prefix.find(user_body), user_body.size(),
      "{% if num_sys == 2 %}{{ '<U2>' + m.content + '</U2>' }}{% else %}"
      "{{ '<U>' + m.content + '</U>' }}{% endif %}");
  ASSERT_TRUE(AnalyzeTextFormat(user_prefix, "user-prefix.jinja", {}, &formats,
                                &diagnostic))
      << diagnostic.message;
  EXPECT_FALSE(AnalyzeUserContinuation(user_prefix, "user-prefix.jinja", {},
                                       formats, &continuation, &diagnostic));
  EXPECT_NE(diagnostic.message.find("mutable count-derived scalar alias"),
            std::string::npos)
      << diagnostic.message;
  const auto assistant_prefix = user_source("assistant");
  EXPECT_FALSE(AnalyzeTextFormat(assistant_prefix, "assistant-prefix.jinja", {},
                                 &formats, &diagnostic));
  EXPECT_NE(diagnostic.message.find("mutable count-derived scalar alias"),
            std::string::npos)
      << diagnostic.message;
}

TEST(TextFormatAnalysisTest, LeadingPrefixProofRejectsUnprovedCountAliases) {
  const char *cases[] = {"mutable count arm", "changed root/index mapping",
                         "absent source nonempty guard",
                         "unguarded second index"};
  for (int variant = 0; variant < 4; ++variant) {
    SCOPED_TRACE(cases[variant]);
    auto source = LeadingPrefixSource();
    if (variant == 0) {
      const auto assignment = source.find("set num_sys = 2");
      ASSERT_NE(assignment, std::string::npos);
      source.replace(assignment, std::string("set num_sys = 2").size(),
                     "set num_sys = messages | length");
    } else if (variant == 1) {
      const auto count = source.find("{% set num_sys");
      ASSERT_NE(count, std::string::npos);
      source.insert(count, "{% set messages = messages[1:] %}");
    } else if (variant == 2) {
      const auto count = source.find("{% set num_sys");
      ASSERT_NE(count, std::string::npos);
      source.erase(0, count);
    } else {
      const std::string bound = "messages | length > 1 and ";
      const auto guard = source.find(bound);
      ASSERT_NE(guard, std::string::npos);
      source.erase(guard, bound.size());
    }
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    if (variant < 2) {
      EXPECT_FALSE(AnalyzeTextFormat(source, "unproved-prefix.jinja", {},
                                     &result, &diagnostic));
      EXPECT_NE(diagnostic.message.find("mutable count-derived scalar alias"),
                std::string::npos)
          << diagnostic.message;
      continue;
    }
    // These invalid requests already have an ordinary source-index error.
    // Declining the new proof need not reject an otherwise supported
    // template, but must not synthesize a target which masks that original
    // source error.
    if (!AnalyzeTextFormat(source, "unsafe-prefix.jinja", {}, &result,
                           &diagnostic)) {
      EXPECT_NE(diagnostic.message.find("mutable count-derived scalar alias"),
                std::string::npos)
          << diagnostic.message;
      continue;
    }
    GeneratedTemplate generated;
    ASSERT_TRUE(
        CompileTemplate(source, "unsafe-prefix.jinja", &generated, &diagnostic))
        << diagnostic.message;
    const std::string invalid =
        variant == 2
            ? R"({"messages":[],"add_generation_prompt":true})"
            : R"({"messages":[{"role":"system","content":"S"}],"add_generation_prompt":true})";
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      auto renderer = PrepareProduct(generated, bytecode);
      auto selector =
          PrepareSelection(source, result.selector_template, bytecode);
      ASSERT_NE(renderer, nullptr);
      ASSERT_NE(selector, nullptr);
      std::string rendered, error;
      EXPECT_FALSE(renderer->Render(invalid, &rendered, &error));
      int64_t id = -41, mode = -42;
      EXPECT_FALSE(selector->SelectFormat(invalid, &id, &mode, &error));
      EXPECT_EQ(id, -41);
      EXPECT_EQ(mode, -42);
    }
  }
}

TEST(TextFormatAnalysisTest, AffineCountOverflowDoesNotProveConstantRoutes) {
  // These are deliberately static-only. The analyzer must not use signed C++
  // overflow as a proof, independently of native integer arithmetic
  // semantics.
  for (const char *condition : {"(total + 9223372036854775807 + 1) > total",
                                "(total - 9223372036854775807 - 2) < total"}) {
    SCOPED_TRACE(condition);
    const std::string branch = "{% if " + std::string(condition) + " %}";
    const std::string source =
        "{% set total = messages | length %}"
        "{% for m in messages %}{% if m.role == 'assistant' %}" +
        branch +
        "{{ '<HIGH>' + m.content + '</turn>' }}{% else %}"
        "{{ '<LOW>' + m.content + '</turn>' }}{% endif %}"
        "{% endif %}{% endfor %}{% if add_generation_prompt %}" +
        branch + "{{ '<HIGH>' }}{% else %}{{ '<LOW>' }}{% endif %}{% endif %}";
    TextFormatAnalysis result;
    result.alternatives.resize(1);
    result.alternatives.front().assistant_header = "preserved";
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "count-overflow.jinja", {}, &result,
                                   &diagnostic));
    EXPECT_NE(diagnostic.message.find("unsupported cross-domain proof"),
              std::string::npos)
        << diagnostic.message;
    ASSERT_EQ(result.alternatives.size(), 1u);
    EXPECT_EQ(result.alternatives.front().assistant_header, "preserved");
  }
}

TEST(TextFormatAnalysisTest, CountPredicatesRemainRequestSelected) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<A>' + m.content }}{% if messages | length > 2 %}"
      "{{ '</many>' }}{% else %}{{ '</few>' }}{% endif %}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "request-count.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (size_t historical = 0; historical < 4; ++historical) {
      SCOPED_TRACE(historical);
      std::string messages = "[";
      for (size_t i = 0; i < historical; ++i) {
        if (i)
          messages += ',';
        messages += R"({"role":"user","content":"U"})";
      }
      messages += ']';
      const auto environment =
          "{\"messages\":" + messages + ",\"add_generation_prompt\":true}";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      // Selection sees the conceptual completed assistant's count, without
      // treating that count predicate as a future response-value choice.
      EXPECT_EQ(result.alternatives[id].frame_suffix,
                historical + 1 > 2 ? "</many>" : "</few>");
      EXPECT_EQ(result.alternatives[id].generation_prefix, "<A>");
      EXPECT_EQ(mode, 0);
    }
  }
}

TEST(TextFormatAnalysisTest, PrefixDropsRequireActualTargetSurvival) {
  for (size_t drops : {size_t{1}, size_t{2}}) {
    SCOPED_TRACE(drops);
    std::string source = "{% set work = messages %}";
    for (size_t i = 0; i < drops; ++i)
      source += "{% set work = work[1:] %}";
    source += "{% for m in work %}{% if m.role == 'assistant' %}"
              "{{ '<A>' + m.content }}"
              "{% if loop.length < 0 or loop.index0 < 0 %}{{ '</negative>' }}"
              "{% else %}{{ '</ok>' }}{% endif %}"
              "{% endif %}{% endfor %}"
              "{% if add_generation_prompt %}{{ '<A>' }}{% endif %}";
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "prefix-survival.jinja", {}, &result,
                                  &diagnostic))
        << diagnostic.message;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, "prefix-survival.jinja", &generated,
                                &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      auto selector =
          PrepareSelection(source, result.selector_template, bytecode);
      auto renderer = PrepareProduct(generated, bytecode);
      ASSERT_NE(selector, nullptr);
      ASSERT_NE(renderer, nullptr);
      for (size_t historical = 0; historical <= drops + 1; ++historical) {
        SCOPED_TRACE(historical);
        std::string history;
        for (size_t i = 0; i < historical; ++i) {
          if (i)
            history += ',';
          history += R"({"role":"user","content":"U"})";
        }
        const auto live =
            "{\"messages\":[" + history + "],\"add_generation_prompt\":true}";
        const auto completed =
            "{\"messages\":[" + history + (historical ? "," : "") +
            "{\"role\":\"assistant\",\"content\":\"payload\"}],"
            "\"add_generation_prompt\":false}";
        const bool survives = historical + 1 > drops;
        std::string rendered, error;
        ASSERT_TRUE(renderer->Render(completed, &rendered, &error)) << error;
        EXPECT_EQ(rendered, survives ? "<A>payload</ok>" : "");
        ASSERT_TRUE(renderer->Render(live, &rendered, &error)) << error;
        EXPECT_EQ(rendered, "<A>");
        int64_t id = -41, mode = -42;
        if (survives) {
          ASSERT_TRUE(Select(*selector, live, &id, &mode));
          ASSERT_GE(id, 0);
          ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
          EXPECT_EQ(result.alternatives[id].frame_suffix, "</ok>");
        } else {
          // A valid live generation prefix does not prove that the completed
          // source would emit a target which a prefix drop has removed.
          EXPECT_FALSE(selector->SelectFormat(live, &id, &mode, &error));
          EXPECT_NE(error.find("no source-qualified text format"),
                    std::string::npos)
              << error;
          EXPECT_EQ(id, -41);
          EXPECT_EQ(mode, -42);
        }
      }
    }
  }
}

TEST(TextFormatAnalysisTest, ReasoningMarkersAreLiteralBuffers) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<A>[R]' + m.reasoning_content + '[/R]' + m.content + '<E>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<A>[R]' }}{% endif %}";
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "bracket-reasoning.jinja", {}, &result,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(result.alternatives.empty());
  for (const auto &format : result.alternatives) {
    EXPECT_EQ(format.assistant_header, "<A>");
    EXPECT_EQ(format.reasoning_open, "[R]");
    EXPECT_EQ(format.reasoning_close, "[/R]");
    EXPECT_EQ(format.frame_suffix, "<E>");
  }
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, result.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (bool generation : {false, true}) {
      const auto environment =
          "{\"messages\":[{\"role\":\"user\",\"content\":\"question\"}],"
          "\"add_generation_prompt\":" +
          std::string(generation ? "true}" : "false}");
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*prepared, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.alternatives.size());
      EXPECT_EQ(result.alternatives[id].generation_prefix,
                generation ? "<A>[R]" : "");
      EXPECT_EQ(mode, generation ? 1 : 0);
    }
  }
}

TEST(TextFormatAnalysisTest,
     RequestLoopCaptureRetainsSelectorAndRecipeEffects) {
  const std::string source =
      "{% set ns=namespace(n=0) %}"
      "{% macro mark(v) %}{% set ns.n=ns.n+1 %}[{{ v }}]{% endmacro %}"
      // fn is private here, then reused for a future value in the message
      // loop.
      "{% set buffered %}{% for v in values %}{% set fn=v %}{{ mark(fn) }}{% endfor %}{% endset %}" +
      Frame(
          "{% set fn=m.content %}"
          "{% if buffered == expected and buffered == expected and ns.n == want %}"
          "{{ fn }}{% else %}{{ raise_exception('capture effect mismatch') }}{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "request-loop-capture.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    for (const auto &values :
         {std::string(), std::string("[]"), std::string("[\"a\",\"b\"]")}) {
      const bool empty = values.empty() || values == "[]";
      const std::string fields =
          (values.empty() ? std::string() : "\"values\":" + values + ',') +
          "\"expected\":" + Quote(empty ? "" : "[a][b]") +
          ",\"want\":" + (empty ? "0" : "2");
      const std::string environment =
          "{" + fields +
          ",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"add_generation_prompt\":true}";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
      hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
      Template recipe;
      std::string error;
      ASSERT_TRUE(builder.Build(analysis.alternatives[id], &recipe, &error))
          << error;
      GeneratedTemplate product;
      ASSERT_TRUE(CompileTemplateRenderer(source, "request-loop-recipe.jinja",
                                          recipe, &product, &diagnostic))
          << diagnostic.message;
      auto prepared = PrepareProduct(product, bytecode);
      ASSERT_NE(prepared, nullptr);
      const auto assistant = R"({"role":"assistant","content":"PAYLOAD"})";
      const std::string completed =
          "{" + fields + ",\"messages\":[" + assistant +
          "],\"add_generation_prompt\":false," +
          Quote(builder.assistant_binding()) + ":" + assistant + "}";
      std::string rendered;
      ASSERT_TRUE(prepared->Render(completed, &rendered, &error)) << error;
      EXPECT_EQ(rendered, "<turn>assistant:PAYLOAD</turn>");
    }
    TextTurnControls turn;
    ASSERT_TRUE(EmitTextTurnControls(source, "request-loop-turn.jinja",
                                     analysis, {}, &turn, &diagnostic))
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, RecursiveRequestCaptureRetainsOriginalExecution) {
  for (bool effectful : {false, true}) {
    const std::string source =
        "{% set ns=namespace(n=0) %}"
        "{% macro nest(n) %}" +
        std::string(effectful ? "{% set ns.n=ns.n+1 %}" : "") +
        "[{% if n %}{{ nest(n-1) }}{% else %}leaf{% endif %}]"
        "{% endmacro %}"
        "{% set buffered %}{{ nest(depth) }}{% endset %}"
        "{{ buffered }}" +
        Frame(
            "{% if buffered == expected and buffered == expected and ns.n == want %}"
            "{{ m.content }}{% else %}{{ raise_exception('recursive prelude repeated or lost') }}{% endif %}");
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "recursive-request-capture.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(analysis.alternatives.empty());
    GeneratedTemplate renderer_product;
    ASSERT_TRUE(CompileTemplate(source, "recursive-request-render.jinja",
                                &renderer_product, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto selector =
          PrepareSelection(source, analysis.selector_template, bytecode);
      auto renderer = PrepareProduct(renderer_product, bytecode);
      ASSERT_NE(selector, nullptr);
      ASSERT_NE(renderer, nullptr);
      for (int depth : {0, 3}) {
        const std::string expected =
            std::string(depth + 1, '[') + "leaf" + std::string(depth + 1, ']');
        const std::string fields =
            "\"depth\":" + std::to_string(depth) +
            ",\"expected\":" + Quote(expected) +
            ",\"want\":" + std::to_string(effectful ? depth + 1 : 0);
        const auto live =
            "{" + fields +
            ",\"messages\":[{\"role\":\"user\",\"content\":\"q\"}],\"add_generation_prompt\":true}";
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector, live, &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
        hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
        Template recipe;
        std::string error;
        ASSERT_TRUE(builder.Build(analysis.alternatives[id], &recipe, &error))
            << error;
        GeneratedTemplate product;
        ASSERT_TRUE(CompileTemplateRenderer(source,
                                            "recursive-request-recipe.jinja",
                                            recipe, &product, &diagnostic))
            << diagnostic.message;
        auto prepared = PrepareProduct(product, bytecode);
        ASSERT_NE(prepared, nullptr);
        const std::string assistant =
            R"({"role":"assistant","content":"PAYLOAD"})";
        const auto completed = "{" + fields + ",\"messages\":[" + assistant +
                               "],\"add_generation_prompt\":false," +
                               Quote(builder.assistant_binding()) + ":" +
                               assistant + "}";
        std::string rendered;
        ASSERT_TRUE(prepared->Render(completed, &rendered, &error)) << error;
        EXPECT_EQ(rendered, "<turn>assistant:PAYLOAD</turn>");
        ASSERT_TRUE(renderer->Render(completed, &rendered, &error)) << error;
        EXPECT_EQ(rendered, expected + "<turn>assistant:PAYLOAD</turn>");
      }
    }
  }
}

TEST(TextFormatAnalysisTest, RecursiveFutureOutputKeepsPreciseDiagnostic) {
  const auto source =
      "{% macro nest(value) %}[{{ value }}{% if value %}{{ nest(value) }}{% endif %}]"
      "{% endmacro %}" +
      Frame("{{ nest(m.content) }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "recursive-future-output.jinja", {},
                                 &analysis, &diagnostic));
  EXPECT_NE(diagnostic.message.find("recursive macro format"),
            std::string::npos)
      << diagnostic.message;
}

TEST(TextFormatAnalysisTest,
     RecursiveRequestCallPreservesLazyDefaultOverrides) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  for (int shape : {0, 1, 2}) {
    SCOPED_TRACE(shape);
    const std::string call = shape == 0 ? "{{ nest(depth,'fixed') }}"
                             : shape == 1
                                 ? "{{ nest(depth,'fixed')|string }}"
                                 : "{{ wrapper(depth,'fixed')|string }}";
    const std::string source =
        "{% set ns=namespace(n=0) %}"
        "{% macro nest(n,value=messages[-1].content) %}"
        "{% set ns.n=ns.n+1 %}[{{ value }}{% if n %}{{ nest(n-1,value) }}{% endif %}]"
        "{% endmacro %}"
        "{% macro wrapper(n,v) %}{% for inner in [0] %}{{ nest(n,v) }}{% endfor %}{% endmacro %}" +
        Frame(
            call +
            "{% if m.content %}{% if not loop.last or ns.n == want %}{{ m.content }}"
            "{% else %}{{ raise_exception('recursive call repeated or lost') }}{% endif %}"
            "{% else %}{{ m.content }}{% endif %}");
    ASSERT_TRUE(AnalyzeTextFormat(source, "recursive-request-default.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(analysis.alternatives.empty());
    ASSERT_FALSE(analysis.target_missing_binding.empty());
    ASSERT_FALSE(analysis.selector_template.body.empty());
    EXPECT_EQ(analysis.selector_template.body.front().kind, Node::Kind::Set);
    EXPECT_EQ(analysis.selector_template.body.front().text,
              analysis.target_missing_binding);
    EXPECT_EQ(analysis.selector_template.body.front().expression.text, "1");
    EXPECT_EQ(analysis.selector_template.body.front().expression.kind,
              Expr::Kind::Integer);
    GeneratedTemplate original;
    ASSERT_TRUE(CompileTemplate(source, "recursive-default-original.jinja",
                                &original, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto selector =
          PrepareSelection(source, analysis.selector_template, bytecode);
      auto renderer = PrepareProduct(original, bytecode);
      ASSERT_NE(selector, nullptr);
      ASSERT_NE(renderer, nullptr);
      for (bool historical : {false, true}) {
        SCOPED_TRACE(historical);
        int64_t id = -1, mode = -1;
        const auto fields =
            std::string("\"depth\":2,\"want\":") + (historical ? "6," : "3,");
        const std::string history =
            historical ? R"({"role":"assistant","content":"HIST"})"
                       : R"({"role":"user","content":"q"})";
        ASSERT_TRUE(Select(*selector,
                           "{" + fields + "\"messages\":[" + history +
                               "],\"add_generation_prompt\":true}",
                           &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
        hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
        Template recipe;
        std::string error;
        ASSERT_TRUE(builder.Build(analysis.alternatives[id], &recipe, &error))
            << error;
        GeneratedTemplate product;
        ASSERT_TRUE(CompileTemplateRenderer(source,
                                            "recursive-direct-recipe.jinja",
                                            recipe, &product, &diagnostic))
            << diagnostic.message;
        auto prepared = PrepareProduct(product, bytecode);
        ASSERT_NE(prepared, nullptr);
        const std::string assistant =
            R"({"role":"assistant","content":"PAYLOAD"})";
        const auto completed =
            "{" + fields + "\"messages\":[" + history + "," + assistant +
            "],\"add_generation_prompt\":false," +
            Quote(builder.assistant_binding()) + ":" + assistant + "}";
        std::string rendered;
        ASSERT_TRUE(prepared->Render(completed, &rendered, &error)) << error;
        EXPECT_EQ(rendered,
                  "<turn>assistant:[fixed[fixed[fixed]]]PAYLOAD</turn>");
        std::string full_render;
        ASSERT_TRUE(renderer->Render(completed, &full_render, &error)) << error;
        EXPECT_EQ((historical
                       ? "<turn>assistant:[fixed[fixed[fixed]]]HIST</turn>"
                       : "") +
                      rendered,
                  full_render);
        const auto rejected =
            "{\"depth\":2,\"want\":4,\"messages\":[" + history + "," +
            assistant + "],\"add_generation_prompt\":false," +
            Quote(builder.assistant_binding()) + ":" + assistant + "}";
        for (auto *consumer : {prepared.get(), renderer.get()}) {
          rendered = "preserved sentinel";
          EXPECT_FALSE(consumer->Render(rejected, &rendered, &error));
          EXPECT_NE(error.find("recursive call repeated or lost"),
                    std::string::npos)
              << error;
          EXPECT_EQ(rendered, "preserved sentinel");
          ASSERT_TRUE(consumer->Render(completed, &rendered, &error)) << error;
        }
        EXPECT_EQ(analysis.selector_template.body.front().expression.text, "1");
      }
    }
  }
  const std::string captured =
      "{% macro nest(n,value=messages[-1].content) %}"
      "{{ value }}{% if n %}{{ nest(n-1,value) }}{% endif %}{% endmacro %}"
      "{% set buffered %}{{ nest(depth,'fixed') }}{% endset %}" +
      Frame(
          "{% if buffered == 'fixedfixedfixed' %}{{ m.content }}"
          "{% else %}{{ raise_exception('wrong buffered value') }}{% endif %}");
  EXPECT_TRUE(AnalyzeTextFormat(captured, "recursive-captured-default.jinja",
                                {}, &analysis, &diagnostic))
      << diagnostic.message;
}

TEST(TextFormatAnalysisTest,
     TargetLocalRecursiveValuesNeedSingleRegionRetention) {
  for (const auto &setup : {
           std::string("{% set buffered %}{{ nest(2,'fixed') }}{% endset %}"),
           std::string("{% set buffered=nest(2,'fixed') %}"),
       }) {
    const std::string source =
        "{% set ns=namespace(n=0) %}"
        "{% macro nest(n,v) %}{% set ns.n=ns.n+1 %}[{{ v }}"
        "{% if n %}{{ nest(n-1,v) }}{% endif %}]{% endmacro %}" +
        Frame(
            setup +
            "{{ buffered }}{{ buffered }}"
            "{% if ns.n == 3 %}{{ m.content }}{% else %}"
            "{{ raise_exception('target capture executed repeatedly') }}{% endif %}");
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "target-recursive-capture.jinja", {},
                                   &analysis, &diagnostic))
        << diagnostic.message;
    EXPECT_NE(diagnostic.message.find("target-local recursive"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_NE(diagnostic.message.find("single-region recipe retention"),
              std::string::npos)
        << diagnostic.message;
    GeneratedTemplate original;
    ASSERT_TRUE(CompileTemplate(source, "target-recursive-capture.jinja",
                                &original, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto renderer = PrepareProduct(original, bytecode);
      ASSERT_NE(renderer, nullptr);
      std::string error;
      const std::string assistant =
          R"({"role":"assistant","content":"PAYLOAD"})";
      const auto completed =
          "{\"messages\":[" + assistant + "],\"add_generation_prompt\":false}";
      std::string original_text;
      ASSERT_TRUE(renderer->Render(completed, &original_text, &error)) << error;
      EXPECT_EQ(
          original_text,
          "<turn>assistant:[fixed[fixed[fixed]]][fixed[fixed[fixed]]]PAYLOAD</turn>");
    }
  }
}

TEST(TextFormatAnalysisTest, MixedTargetStatementsNeedSingleRegionRetention) {
  const std::string common =
      "{% set ns=namespace(n=0,m=0) %}"
      "{% macro nest(n) %}{% set ns.n=ns.n+1 %}[{% if n %}{{ nest(n-1) }}{% endif %}]{% endmacro %}"
      "{% macro touch() %}{% set ns.m=ns.m+1 %}{% endmacro %}"
      "{% macro wrap(content) %}{% set ns.m=ns.m+1 %}{{ nest(2) }}{{ content }}{% endmacro %}";
  for (
      const auto &[body, expected] :
      std::vector<std::pair<std::string, std::string>>{
          {"{{ wrap(m.content) }}{% if ns.n==3 and ns.m==1 %}{{ '' }}{% else %}"
           "{{ raise_exception('mixed wrapper effect lost') }}{% endif %}",
           "<turn>assistant:[[[]]]PAYLOAD</turn>"},
          {"{{ touch()+nest(2)+m.content }}{% if ns.n==3 and ns.m==1 %}{{ '' }}{% else %}"
           "{{ raise_exception('mixed concatenation effect lost') }}{% endif %}",
           "<turn>assistant:[[[]]]PAYLOAD</turn>"},
          {"{{ nest(2) }}{% set ns.m=ns.n %}{{ nest(0) }}{{ m.content }}"
           "{% if ns.n==4 and ns.m==3 %}{{ '' }}{% else %}"
           "{{ raise_exception('mixed statement effect reordered') }}{% endif %}",
           "<turn>assistant:[[[]]][]PAYLOAD</turn>"},
      }) {
    const std::string source = common + Frame(body);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "mixed-future-macro.jinja", {},
                                   &analysis, &diagnostic))
        << diagnostic.message;
    EXPECT_NE(diagnostic.message.find(
                  "target namespace statements mixed with request recursion"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_NE(diagnostic.message.find("single-region recipe retention"),
              std::string::npos)
        << diagnostic.message;
    GeneratedTemplate original;
    ASSERT_TRUE(CompileTemplate(source, "mixed-future-macro.jinja", &original,
                                &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto renderer = PrepareProduct(original, bytecode);
      ASSERT_NE(renderer, nullptr);
      std::string error;
      const std::string assistant =
          R"({"role":"assistant","content":"PAYLOAD"})";
      const auto completed =
          "{\"messages\":[" + assistant + "],\"add_generation_prompt\":false}";
      std::string original_text;
      ASSERT_TRUE(renderer->Render(completed, &original_text, &error)) << error;
      EXPECT_EQ(original_text, expected);
    }
  }
}

TEST(TextFormatAnalysisTest, RecursiveCallIgnoresUnreachedNamespaceStatement) {
  const std::string source =
      "{% set ns=namespace(n=0,m=0) %}"
      "{% macro nest(n) %}{% set ns.n=ns.n+1 %}[{% if n %}{{ nest(n-1) }}{% endif %}]{% endmacro %}" +
      Frame(
          "{% if false %}{% set ns.m=99 %}{% endif %}{{ nest(2) }}{{ m.content }}"
          "{% if ns.n==3 and ns.m==0 %}{{ '' }}{% else %}"
          "{{ raise_exception('dead statement affected call') }}{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "unreached-namespace.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  GeneratedTemplate original;
  ASSERT_TRUE(CompileTemplate(source, "unreached-namespace.jinja", &original,
                              &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto renderer = PrepareProduct(original, bytecode);
    ASSERT_NE(renderer, nullptr);
    hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
    Template recipe;
    std::string error;
    ASSERT_TRUE(builder.Build(analysis.alternatives.front(), &recipe, &error))
        << error;
    GeneratedTemplate product;
    ASSERT_TRUE(CompileTemplateRenderer(source,
                                        "unreached-namespace-recipe.jinja",
                                        recipe, &product, &diagnostic))
        << diagnostic.message;
    auto prepared = PrepareProduct(product, bytecode);
    ASSERT_NE(prepared, nullptr);
    const std::string assistant = R"({"role":"assistant","content":"PAYLOAD"})";
    const auto completed =
        "{\"messages\":[" + assistant + "],\"add_generation_prompt\":false," +
        Quote(builder.assistant_binding()) + ":" + assistant + "}";
    std::string original_text, recipe_text;
    ASSERT_TRUE(renderer->Render(completed, &original_text, &error)) << error;
    ASSERT_TRUE(prepared->Render(completed, &recipe_text, &error)) << error;
    EXPECT_EQ(original_text, "<turn>assistant:[[[]]]PAYLOAD</turn>");
    EXPECT_EQ(recipe_text, original_text);
  }
  auto filtered = source;
  const std::string loop = "{% for m in messages";
  ASSERT_NE(filtered.find(loop), std::string::npos);
  filtered.insert(filtered.find(loop) + loop.size(), " if m.role != 'system'");
  EXPECT_FALSE(AnalyzeTextFormat(filtered, "filtered-recursion.jinja", {},
                                 &analysis, &diagnostic));
  EXPECT_NE(diagnostic.message.find("filtered message iteration"),
            std::string::npos);
}

TEST(TextFormatAnalysisTest, RecursiveRequestCannotHideFutureCaptures) {
  for (
      const auto &source : {
          std::string(
              "{% set ns=namespace(value='') %}"
              "{% macro nest(n) %}{{ ns.value }}{% if n %}{{ nest(n-1) }}{% endif %}{% endmacro %}") +
              Frame("{% set ns.value=m.content %}{{ nest(0) }}"),
          std::string(
              "{% set hidden=messages[-1].content %}"
              "{% macro nest(n) %}{{ hidden }}{% if n %}{{ nest(n-1) }}{% endif %}{% endmacro %}") +
              Frame("{{ nest(2) }}{{ m.content }}"),
          std::string(
              "{% macro nest(n,value=messages[-1].content) %}"
              "{{ value }}{% if n %}{{ nest(n-1,value) }}{% endif %}{% endmacro %}") +
              Frame("{{ nest(2) }}{{ m.content }}"),
      }) {
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "recursive-hidden-future.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest, RecursiveBaseCaseCanExposeFutureContent) {
  const auto source =
      "{% macro nest(n,v) %}{% if n %}{{ nest(n-1,v) }}{% else %}{{ v }}{% endif %}{% endmacro %}" +
      Frame("{{ nest(0,m.content) }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "recursive-base-case.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  GeneratedTemplate renderer;
  ASSERT_TRUE(CompileTemplate(source, "recursive-base-case.jinja", &renderer,
                              &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(renderer, bytecode);
    ASSERT_NE(prepared, nullptr);
    std::string rendered, error;
    ASSERT_TRUE(prepared->Render(
        R"({"messages":[{"role":"assistant","content":"PAYLOAD"}],"add_generation_prompt":false})",
        &rendered, &error))
        << error;
    EXPECT_EQ(rendered, "<turn>assistant:PAYLOAD</turn>");
  }
}

TEST(TextFormatAnalysisTest, UserContinuationInitializesMacroCaptureSummaries) {
  for (
      const auto &prefix : {
          std::string("{% macro fixed(v) %}{{ v }}{% endmacro %}"
                      "{% set buffered %}{{ fixed('x') }}{% endset %}"),
          std::string(
              "{% macro nest(n,v) %}{{ v }}{% if n %}{{ nest(n-1,v) }}{% endif %}{% endmacro %}"
              "{% set buffered %}{{ nest(2,'x') }}{% endset %}"),
      }) {
    const auto source =
        prefix +
        "{% for m in messages %}{% if m.role=='assistant' %}<A>{{ m.content }}</A>"
        "{% else %}<U>{{ m.content }}</U>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<A>{% endif %}";
    TextFormatAnalysis analysis;
    TextUserContinuation continuation;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "macro-continuation.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    EXPECT_TRUE(AnalyzeUserContinuation(source, "macro-continuation.jinja", {},
                                        analysis, &continuation, &diagnostic))
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest, UnusedRequestLoopCaptureKeepsLazySourceErrors) {
  const std::string source =
      "{% if flag %}{% set unused %}{% for v in values %}"
      "{{ raise_exception('eager buffered failure') }}{% endfor %}{% endset %}{% endif %}" +
      Frame("{{ m.content }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "capture-lazy-errors.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    int64_t id = -1, mode = -1;
    std::string error;
    ASSERT_TRUE(selector->SelectFormat(
        Environment(",\"flag\":false,\"values\":[1]"), &id, &mode, &error))
        << error;
    EXPECT_FALSE(selector->SelectFormat(
        Environment(",\"flag\":true,\"values\":[1]"), &id, &mode, &error));
    EXPECT_NE(error.find("eager buffered failure"), std::string::npos) << error;
    hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
    Template recipe;
    ASSERT_TRUE(builder.Build(analysis.alternatives.front(), &recipe, &error))
        << error;
    GeneratedTemplate product;
    ASSERT_TRUE(CompileTemplateRenderer(source, "capture-error-recipe.jinja",
                                        recipe, &product, &diagnostic))
        << diagnostic.message;
    auto prepared = PrepareProduct(product, bytecode);
    ASSERT_NE(prepared, nullptr);
    const auto assistant = R"({"role":"assistant","content":"PAYLOAD"})";
    const auto completed =
        "{\"messages\":[" + std::string(assistant) +
        "],\"add_generation_prompt\":false,\"flag\":true,\"values\":[1]," +
        Quote(builder.assistant_binding()) + ":" + assistant + "}";
    std::string rendered;
    EXPECT_FALSE(prepared->Render(completed, &rendered, &error));
    EXPECT_NE(error.find("eager buffered failure"), std::string::npos) << error;
  }
}

TEST(TextFormatAnalysisTest, RequestCaptureCannotHideFutureDependencies) {
  for (
      const auto &prefix :
      {std::string(
           "{% set buffered %}{% for v in values %}{{ messages[-1].content }}{% endfor %}{% endset %}"),
       std::string(
           "{% macro hidden(v=messages[-1].content) %}{{ v }}{% endmacro %}"
           "{% set buffered %}{% for v in values %}{{ hidden() }}{% endfor %}{% endset %}"),
       std::string(
           "{% set ns=namespace(value='') %}"
           "{% set buffered %}{% for v in values %}{% set ns.value=messages[-1].content %}{% endfor %}{% endset %}"),
       std::string(
           "{% set fn=messages[-1].content %}"
           "{% set buffered %}{% for v in values %}{{ fn }}{% set fn=v %}{% endfor %}{% endset %}"),
       std::string(
           "{% set fn=messages[-1].content %}"
           "{% set buffered %}{% for v in values %}{% if flag %}{% set fn=v %}{% endif %}{{ fn }}{% endfor %}{% endset %}")}) {
    const auto source = prefix + Frame("{{ m.content }}");
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "future-loop-capture.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

std::string ForwardReplaceSource() {
  return "{% macro clean(t) %}{% if t is string %}"
         "{{ t|replace('x','')|replace('\\x00','')|replace('<A>','&lt;A>') }}"
         "{% else %}{{ t }}{% endif %}{% endmacro %}"
         "{% for m in messages %}{% if m.role == 'assistant' %}"
         "<A>{{ m.content }}</A>{% else %}<U>{{ clean(m.content) }}</U>"
         "{% endif %}{% endfor %}{% if add_generation_prompt %}<A>{% endif %}";
}

TEST(TextFormatAnalysisTest, DefaultPreservesForwardProjectionAndUserFacts) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
      "{% else %}<U>{% set value=m.content|d(boolean=true,default_value='EMPTY') %}"
      "{% if value %}{{ value }}{% else %}FALSE{% endif %}</U>{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  TextUserContinuation continuation;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "forward-default.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(AnalyzeUserContinuation(source, "forward-default.jinja", {},
                                      analysis, &continuation, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
      << error;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "forward-default.jinja", recipe,
                                      &product, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto renderer = PrepareProduct(product, bytecode);
    auto adaptation = PrepareSelection(
        source, analysis.adaptation_selector_template, bytecode, &analysis);
    ASSERT_NE(renderer, nullptr);
    ASSERT_NE(adaptation, nullptr);
    for (const auto *text : {"", "kept"}) {
      std::string actual;
      ASSERT_TRUE(renderer->Render("{" + Quote(continuation.text_binding) +
                                       ":" + Quote(text) + "}",
                                   &actual, &error))
          << error;
      EXPECT_EQ(actual,
                std::string("<U>") + (*text ? text : "EMPTY") + "</U><A>");
    }
    for (const auto *role : {"user", "assistant"}) {
      const auto message = "{\"role\":" + Quote(role) + ",\"content\":null}";
      const auto environment = "{\"messages\":[" + message + "]}";
      int64_t bits = -1, mode = -1;
      ASSERT_TRUE(Select(
          *adaptation,
          WorkerEnvironment(analysis, environment, message, 0, "null", 0),
          &bits, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(bits, &facts));
      EXPECT_EQ(facts.content_observes_representation,
                std::string_view(role) == "user");
    }
  }
}

TEST(TextFormatAnalysisTest, DefaultDoesNotInventFutureInverseOrNullError) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(Frame("{{ m.content|default('unused',false) }}"),
                        "identity-default.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  EXPECT_FALSE(AnalyzeTextFormat(Frame("{{ m.content|default('X',true) }}"),
                                 "ambiguous-default.jinja", {}, &analysis,
                                 &diagnostic));
  EXPECT_NE(diagnostic.message.find("unsupported inverse"), std::string::npos);
  ASSERT_TRUE(
      AnalyzeTextFormat(Frame("{% set value=m.content %}{% if value %}"
                              "{{ value|default('X',true) }}{% endif %}"),
                        "guarded-default.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  // Request-owned NULL becomes an empty array, so iteration succeeds and its
  // known-false truth must not invent a WRONG branch in the assistant
  // grammar.
  const std::string source =
      "{% set unused %}{% for piece in none|default([],true) %}"
      "{{ raise_exception('not an empty array') }}{% endfor %}{% endset %}" +
      Frame("{% if none|default([],true) %}WRONG{% else %}"
            "{{ m.content }}{% endif %}");
  ASSERT_TRUE(AnalyzeTextFormat(source, "default-array.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  const auto &format = analysis.alternatives.front();
  EXPECT_FALSE(HasLiteral(format.assistant_pattern, "WRONG"));
  EXPECT_FALSE(HasCapture(format.assistant_pattern, TextCapture::Choice));
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.Build(format, &recipe, &error)) << error;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "default-array.jinja", recipe,
                                      &product, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto renderer = PrepareProduct(product, bytecode);
    ASSERT_NE(renderer, nullptr);
    const std::string assistant = R"({"role":"assistant","content":"PAYLOAD"})";
    const auto environment =
        "{\"messages\":[" + assistant + "],\"add_generation_prompt\":false," +
        Quote(builder.assistant_binding()) + ":" + assistant + "}";
    std::string actual;
    ASSERT_TRUE(renderer->Render(environment, &actual, &error)) << error;
    EXPECT_EQ(actual, "<turn>assistant:PAYLOAD</turn>");
  }
}

TEST(TextFormatAnalysisTest, DefaultFactsCannotEraseEagerEffects) {
  const std::string prelude =
      "{% set ns=namespace(n=0) %}"
      "{% macro fallback() %}{% set ns.n=ns.n+1 %}unused{% endmacro %}";
  const std::string turns =
      "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
      "{% else %}<U>{{ m.content }}</U>{% endif %}{% endfor %}";
  for (const bool snapshot : {false, true}) {
    SCOPED_TRACE(snapshot ? "target snapshot" : "discarded condition");
    const auto source =
        prelude +
        (snapshot
             ? "{% if (messages|length>0) and none|default(fallback(),false) %}" +
                   turns + "{% else %}" + turns + "{% endif %}"
             : std::string(
                   "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
                   "{% else %}<U>{% if none|default(fallback(),false) %}WRONG"
                   "{% else %}{{ m.content }}{% endif %}</U>{% endif %}{% endfor %}")) +
        "{% if add_generation_prompt and ns.n == want %}<A>{% endif %}";
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "default-eager.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    GeneratedTemplate product;
    ASSERT_TRUE(
        CompileTemplate(source, "default-eager.jinja", &product, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto renderer = PrepareProduct(product, bytecode);
      auto selector =
          PrepareSelection(source, analysis.selector_template, bytecode);
      ASSERT_NE(renderer, nullptr);
      ASSERT_NE(selector, nullptr);
      const std::string environment =
          R"({"messages":[{"role":"user","content":"kept"}],"add_generation_prompt":true,"want":1})";
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
      EXPECT_EQ(analysis.alternatives[id].generation_prefix, "<A>");
      std::string actual, error;
      ASSERT_TRUE(renderer->Render(environment, &actual, &error)) << error;
      EXPECT_EQ(actual, "<U>kept</U><A>");
    }
  }
}

TEST(TextFormatAnalysisTest, PairedCountPredicatesPreserveOriginalEffects) {
  struct Case {
    std::string expression;
    int calls;
  };
  for (const auto &example : {
           Case{"none|default(touch())", 1},
           Case{"none|d(default_value=touch(),boolean=false)", 1},
           Case{"(none|default(touch())) is none", 1},
           Case{"('fixed'|default(touch(),touch())) == 'fixed'", 2},
           Case{"false|default(touch(),false)", 1},
           Case{"0|default(touch())", 1},
           Case{"(7|d(touch())) == 7", 1},
           Case{"(none|default(9,true)) == 9", 0},
       }) {
    SCOPED_TRACE(example.expression);
    for (const int threshold : {0, 1}) {
      SCOPED_TRACE(threshold);
      const std::string source =
          "{% set ns=namespace(n=0) %}"
          "{% macro touch() %}{% set ns.n=ns.n+1 %}unused{% endmacro %}"
          "{% if (messages|length>" +
          std::to_string(threshold) + ") and (" + example.expression +
          ") %}"
          "{% for m in messages %}{% if m.role=='assistant' %}<A>{{ m.content }}</A>"
          "{% else %}<U>{{ m.content }}</U>{% endif %}{% endfor %}"
          "{% else %}"
          "{% for m in messages %}{% if m.role=='assistant' %}<A>{{ m.content }}</A>"
          "{% else %}<U>{{ m.content }}</U>{% endif %}{% endfor %}"
          "{% endif %}{% if add_generation_prompt and ns.n==want %}<A>{% endif %}";
      TextFormatAnalysis analysis;
      Diagnostic diagnostic;
      ASSERT_TRUE(AnalyzeTextFormat(source, "paired-effects.jinja", {},
                                    &analysis, &diagnostic))
          << diagnostic.message;
      GeneratedTemplate product;
      ASSERT_TRUE(CompileTemplate(source, "paired-effects.jinja", &product,
                                  &diagnostic))
          << diagnostic.message;
      {
        constexpr bool bytecode = false;
        SCOPED_TRACE(bytecode);
        auto renderer = PrepareProduct(product, bytecode);
        auto selector =
            PrepareSelection(source, analysis.selector_template, bytecode);
        ASSERT_NE(renderer, nullptr);
        ASSERT_NE(selector, nullptr);
        for (const int want : {0, 1, 2}) {
          SCOPED_TRACE(want);
          const std::string environment =
              R"({"messages":[{"role":"user","content":"kept"}],"add_generation_prompt":true,"want":)" +
              std::to_string(want) + "}";
          const std::string expected_prefix =
              want == (threshold == 0 ? example.calls : 0) ? "<A>" : "";
          std::string rendered, error;
          ASSERT_TRUE(renderer->Render(environment, &rendered, &error))
              << error;
          EXPECT_EQ(rendered, "<U>kept</U>" + expected_prefix);
          int64_t id = -1, mode = -1;
          ASSERT_TRUE(Select(*selector, environment, &id, &mode));
          ASSERT_GE(id, 0);
          ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
          EXPECT_EQ(analysis.alternatives[id].generation_prefix,
                    expected_prefix);
        }
      }
    }
  }
}

TEST(TextFormatAnalysisTest, PairedCountPredicatesPreserveOriginalErrors) {
  for (const std::string argument : {"bad()", "missing.value"}) {
    SCOPED_TRACE(argument);
    for (const int threshold : {0, 1}) {
      SCOPED_TRACE(threshold);
      const std::string turns =
          "{% for m in messages %}{% if m.role=='assistant' %}<A>{{ m.content }}</A>"
          "{% else %}<U>{{ m.content }}</U>{% endif %}{% endfor %}";
      const auto source =
          "{% macro bad() %}{{ raise_exception('eager failure') }}{% endmacro %}"
          "{% if (messages|length>" +
          std::to_string(threshold) + ") and (none|default(" + argument +
          ")) %}" + turns + "{% else %}" + turns +
          "{% endif %}"
          "{% if add_generation_prompt %}<A>{% endif %}";
      TextFormatAnalysis analysis;
      Diagnostic diagnostic;
      ASSERT_TRUE(AnalyzeTextFormat(source, "paired-errors.jinja", {},
                                    &analysis, &diagnostic))
          << diagnostic.message;
      GeneratedTemplate product;
      ASSERT_TRUE(
          CompileTemplate(source, "paired-errors.jinja", &product, &diagnostic))
          << diagnostic.message;
      {
        constexpr bool bytecode = false;
        auto renderer = PrepareProduct(product, bytecode);
        auto selector =
            PrepareSelection(source, analysis.selector_template, bytecode);
        ASSERT_NE(renderer, nullptr);
        ASSERT_NE(selector, nullptr);
        std::string rendered, render_error, select_error;
        const bool rendered_ok =
            renderer->Render(Environment(), &rendered, &render_error);
        int64_t id = -1, mode = -1;
        const bool selected_ok =
            selector->SelectFormat(Environment(), &id, &mode, &select_error);
        EXPECT_EQ(rendered_ok, threshold == 1) << render_error;
        EXPECT_EQ(selected_ok, rendered_ok) << select_error;
        if (rendered_ok) {
          EXPECT_EQ(rendered, "<U>question</U><A>");
          ASSERT_GE(id, 0);
          ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
          EXPECT_EQ(analysis.alternatives[id].generation_prefix, "<A>");
        } else {
          EXPECT_FALSE(render_error.empty());
          EXPECT_FALSE(select_error.empty());
        }
      }
    }
  }
}

TEST(TextFormatAnalysisTest, PairedCountOpaqueCallsKeepOriginalAdmission) {
  for (const auto &[expression, calls] : {
           std::pair<std::string, int>{"wrap(none|default(touch()))", 2},
           std::pair<std::string, int>{"given|default(touch())", 1},
       }) {
    SCOPED_TRACE(expression);
    const std::string turns =
        "{% for item in messages %}{% if item.role=='assistant' %}<bot>{{ item.content }}</bot>"
        "{% else %}<user>{{ item.content }}</user>{% endif %}{% endfor %}";
    const auto source =
        "{% set counter=namespace(n=0) %}"
        "{% macro touch() %}{% set counter.n=counter.n+1 %}unused{% endmacro %}"
        "{% macro wrap(value) %}{% set counter.n=counter.n+1 %}{{ value }}{% endmacro %}"
        "{% if (messages|length>0) and (" +
        expression + ") %}" + turns + "{% else %}" + turns +
        "{% endif %}"
        "{% if add_generation_prompt and counter.n==want %}<bot>{% endif %}";
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "opaque-effects.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    GeneratedTemplate product;
    ASSERT_TRUE(
        CompileTemplate(source, "opaque-effects.jinja", &product, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto renderer = PrepareProduct(product, bytecode);
      auto selector =
          PrepareSelection(source, analysis.selector_template, bytecode);
      ASSERT_NE(renderer, nullptr);
      ASSERT_NE(selector, nullptr);
      for (const int want : {0, 1, 2, 3}) {
        const auto environment =
            Environment(",\"given\":true,\"want\":" + std::to_string(want));
        const std::string prefix = want == calls ? "<bot>" : "";
        std::string rendered, error;
        ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
        EXPECT_EQ(rendered, "<user>question</user>" + prefix);
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector, environment, &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
        EXPECT_EQ(analysis.alternatives[id].generation_prefix, prefix);
      }
    }
  }
}

TEST(TextFormatAnalysisTest, ForwardLowerPreservesHistoryAndContinuedUser) {
  for (const bool macro : {false, true}) {
    SCOPED_TRACE(macro ? "macro condition" : "direct condition");
    const std::string source =
        "{% macro render(t) %}{{ t }}{% endmacro %}"
        "{% macro folded(t) %}{{ t|lower }}{% endmacro %}"
        "{% for m in messages %}{% if m.role=='system' %}"
        "{% set text=render(m.content)|replace('EFFORT','STRENGTH') %}"
        "<S>{{ text }}{% if 'strength' not in " +
        std::string(macro ? "folded(text)" : "(text|lower)") +
        " %}!{% endif %}</S>"
        "{% elif m.role=='user' %}<U>{{ m.content|lower }}</U>"
        "{% else %}<A>{{ m.content }}</A>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<A>{% endif %}";
    TextFormatAnalysis analysis;
    TextUserContinuation continuation;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "forward-lower.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(AnalyzeUserContinuation(source, "forward-lower.jinja", {},
                                        analysis, &continuation, &diagnostic))
        << diagnostic.message;
    hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
    Template recipe;
    std::string error;
    ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
        << error;
    GeneratedTemplate full, continued;
    ASSERT_TRUE(
        CompileTemplate(source, "forward-lower.jinja", &full, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileTemplateRenderer(source, "forward-lower.jinja", recipe,
                                        &continued, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto renderer = PrepareProduct(full, bytecode);
      auto user = PrepareProduct(continued, bytecode);
      auto adaptation = PrepareSelection(
          source, analysis.adaptation_selector_template, bytecode, &analysis);
      ASSERT_NE(renderer, nullptr);
      ASSERT_NE(user, nullptr);
      ASSERT_NE(adaptation, nullptr);
      for (const auto &system :
           {std::string("Reasoning EFFORT: HIGH"), std::string(u8"Résumé")}) {
        const auto environment =
            "{\"messages\":[{\"role\":\"system\",\"content\":" + Quote(system) +
            "},{\"role\":\"user\",\"content\":\"É Mixed\"},"
            "{\"role\":\"assistant\",\"content\":\"É RAW\"}],"
            "\"add_generation_prompt\":true}";
        std::string rendered;
        ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
        EXPECT_EQ(rendered,
                  (system == "Reasoning EFFORT: HIGH"
                       ? std::string("<S>Reasoning STRENGTH: HIGH</S>")
                       : std::string(u8"<S>Résumé!</S>")) +
                      u8"<U>é mixed</U><A>É RAW</A><A>");
      }
      std::string rendered;
      ASSERT_TRUE(
          user->Render("{" + Quote(continuation.text_binding) + ":\"É Mixed\"}",
                       &rendered, &error))
          << error;
      EXPECT_EQ(rendered, u8"<U>é mixed</U><A>");
      const std::string record =
          R"({"role":"user","content":[{"type":"text","text":"É Mixed"}]})";
      const auto environment =
          "{\"messages\":[" + record + "],\"add_generation_prompt\":true}";
      int64_t bits = -1, mode = -1;
      ASSERT_TRUE(
          Select(*adaptation,
                 WorkerEnvironment(analysis, environment, record, 0, "null", 0),
                 &bits, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(bits, &facts));
      EXPECT_TRUE(facts.content_observes_representation);
    }
  }
}

TEST(TextFormatAnalysisTest, SeparateReasoningMessageKeepsSourceFrames) {
  const std::string source =
      "{% for m in messages %}{% if m.role=='assistant' %}"
      "{% if m.reasoning_content %}Header{ponder}{{ m.reasoning_content }}{done}{% endif %}"
      "Header{answer}{{ m.content }}{turn}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}Header{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "message-frames.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  // Both original add_generation_prompt routes retain the same canonical
  // frame; their residual stream starts differ.
  ASSERT_EQ(analysis.alternatives.size(), 2u);
  std::set<std::string> prefixes;
  for (const auto &format : analysis.alternatives) {
    EXPECT_TRUE(format.reasoning_message);
    EXPECT_EQ(format.assistant_header, "Header");
    EXPECT_EQ(format.reasoning_open, "{ponder}");
    EXPECT_EQ(format.reasoning_close, "{done}");
    EXPECT_EQ(format.content_entry, "{answer}");
    EXPECT_TRUE(format.reasoning_after_close.empty());
    EXPECT_EQ(format.startup_mode, TextStartupMode::ReasoningMayOpen);
    prefixes.insert(format.generation_prefix);
  }
  EXPECT_EQ(prefixes, (std::set<std::string>{"", "Header"}));
  const auto &format = analysis.alternatives.front();
  auto repeated_header = source;
  for (size_t at = 0;
       (at = repeated_header.find("Header", at)) != std::string::npos;) {
    repeated_header.replace(at, 6, "{ponder}Header{done}");
    at += std::string("{ponder}Header{done}").size();
  }
  TextFormatAnalysis renamed;
  ASSERT_TRUE(AnalyzeTextFormat(repeated_header, "message-header.jinja", {},
                                &renamed, &diagnostic))
      << diagnostic.message;
  for (const auto &item : renamed.alternatives) {
    EXPECT_EQ(item.assistant_header, "{ponder}Header{done}");
    EXPECT_EQ(item.reasoning_open, "{ponder}");
    EXPECT_EQ(item.reasoning_close, "{done}");
  }
  for (const std::string &extra :
       {std::string("{{ m.reasoning_content }}"),
        std::string("{% if m.reasoning_content %}Header{ponder}"
                    "{{ m.reasoning_content }}{done}{% endif %}")}) {
    auto invalid = source;
    const auto at = invalid.find("{% if m.reasoning_content %}");
    invalid.insert(at, extra);
    TextFormatAnalysis rejected;
    EXPECT_FALSE(AnalyzeTextFormat(invalid, "repeated-reason.jinja", {},
                                   &rejected, &diagnostic));
  }
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildTurn(format.assistant_pattern, {}, &recipe, &error))
      << error;
  GeneratedTemplate original, turn;
  ASSERT_TRUE(
      CompileTemplate(source, "message-frames.jinja", &original, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(CompileTemplateRenderer(source, "message-frames.jinja", recipe,
                                      &turn, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bc = false;
    auto renderer = PrepareProduct(original, bc);
    auto completed = PrepareProduct(turn, bc);
    ASSERT_NE(renderer, nullptr);
    ASSERT_NE(completed, nullptr);
    for (const auto &reason : {std::string(), std::string(u8"Réfléchir")}) {
      const auto record = "{\"role\":\"assistant\",\"content\":\"Answer\","
                          "\"reasoning_content\":" +
                          Quote(reason) + "}";
      const auto environment =
          "{\"messages\":[" + record + "],\"add_generation_prompt\":false," +
          Quote(builder.assistant_binding()) + ":" + record + "}";
      std::string expected, actual;
      ASSERT_TRUE(renderer->Render(environment, &expected, &error)) << error;
      ASSERT_TRUE(completed->Render(environment, &actual, &error)) << error;
      EXPECT_EQ(actual, expected);
      EXPECT_EQ(actual,
                (reason.empty() ? std::string()
                                : "Header{ponder}" + reason + "{done}") +
                    "Header{answer}Answer{turn}");
    }
  }
}

TEST(TextFormatAnalysisTest, AssistantLowerStillNeedsAnOutputContract) {
  for (const auto &filter : {"lower", "lower('unused')", "lower(flag=true)"}) {
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(
        AnalyzeTextFormat(Frame("{{ m.content|" + std::string(filter) + " }}"),
                          "assistant-lower.jinja", {}, &analysis, &diagnostic));
    EXPECT_EQ(diagnostic.message,
              "unsupported payload filter in format analysis: lower");
  }
}

TEST(TextFormatAnalysisTest, HistoricalReplaceKeepsProjectionAndAssistantRaw) {
  const auto source = ForwardReplaceSource();
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "historical-replace.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplate(source, "historical-replace.jinja", &product,
                              &diagnostic));
  const auto text = std::string("x<A>") + '\0' + u8"é";
  {
    constexpr bool bytecode = false;
    auto adaptation = PrepareSelection(
        source, analysis.adaptation_selector_template, bytecode, &analysis);
    auto renderer = PrepareProduct(product, bytecode);
    ASSERT_NE(adaptation, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (const auto &role : {std::string("user"), std::string("assistant")}) {
      const auto message =
          "{\"role\":" + Quote(role) + ",\"content\":" + Quote(text) + "}";
      const auto environment =
          "{\"messages\":[" + message + "],\"add_generation_prompt\":true}";
      int64_t bits = -1, mode = -1;
      ASSERT_TRUE(Select(
          *adaptation,
          WorkerEnvironment(analysis, environment, message, 0, "null", 0),
          &bits, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(bits, &facts));
      EXPECT_EQ(facts.content_observes_representation, role == "user");
      std::string rendered, error;
      ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
      EXPECT_EQ(rendered, role == "user" ? std::string(u8"<U>&lt;A>é</U><A>")
                                         : "<A>" + text + "</A><A>");
    }
    std::string rendered, error;
    ASSERT_TRUE(renderer->Render(
        R"({"messages":[{"role":"user","content":7}],"add_generation_prompt":true})",
        &rendered, &error))
        << error;
    EXPECT_EQ(rendered, "<U>7</U><A>");
  }
}

TEST(TextFormatAnalysisTest,
     ContinuedReplaceDoesNotReuseOriginalTruthOrDomain) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
      "{% else %}<U>{% if m.content %}{% set clean=m.content|replace('x','') %}"
      "{% if clean %}NONEMPTY{% else %}EMPTY{% endif %}"
      "{{ (clean|length) is string }}{% else %}ZERO{% endif %}</U>{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  TextUserContinuation continuation;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "continued-replace.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(AnalyzeUserContinuation(source, "continued-replace.jinja", {},
                                      analysis, &continuation, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
      << error;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "continued-replace.jinja", recipe,
                                      &product, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(product, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (const auto &text :
         {std::string(), std::string("x"), std::string("xy")}) {
      std::string rendered;
      ASSERT_TRUE(prepared->Render("{" + Quote(continuation.text_binding) +
                                       ":" + Quote(text) + "}",
                                   &rendered, &error))
          << error;
      EXPECT_EQ(rendered, text.empty()  ? "<U>ZERO</U><A>"
                          : text == "x" ? "<U>EMPTYFalse</U><A>"
                                        : "<U>NONEMPTYFalse</U><A>");
    }
  }
}

TEST(TextFormatAnalysisTest, AssistantReplaceStillNeedsAnOutputContract) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(Frame("{{ m.content|replace('x','') }}"),
                                 "assistant-replace.jinja", {}, &analysis,
                                 &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "unsupported payload filter in format analysis: replace");
}

TEST(TextFormatAnalysisTest, ContinuedReplaceKeepsForwardSourceBytes) {
  const auto source = ForwardReplaceSource();
  TextFormatAnalysis analysis;
  TextUserContinuation continuation;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "forward-user.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(AnalyzeUserContinuation(source, "forward-user.jinja", {},
                                      analysis, &continuation, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
      << error;
  GeneratedTemplate forward, original;
  ASSERT_TRUE(CompileTemplateRenderer(source, "forward-user.jinja", recipe,
                                      &forward, &diagnostic));
  ASSERT_TRUE(
      CompileTemplate(source, "forward-user.jinja", &original, &diagnostic));
  {
    constexpr bool bytecode = false;
    auto user = PrepareProduct(forward, bytecode);
    auto renderer = PrepareProduct(original, bytecode);
    ASSERT_NE(user, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (const auto &text :
         {std::string(), std::string("x<A>") + '\0' + u8"é"}) {
      std::string actual, expected;
      ASSERT_TRUE(user->Render("{" + Quote(continuation.text_binding) + ":" +
                                   Quote(text) + "}",
                               &actual, &error))
          << error;
      ASSERT_TRUE(renderer->Render(
          "{\"messages\":[{\"role\":\"user\",\"content\":" + Quote(text) +
              "}],\"add_generation_prompt\":true}",
          &expected, &error))
          << error;
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST(TextFormatAnalysisTest,
     HistoricalReplacementArgumentsKeepSelectedEffects) {
  const std::string source =
      "{% set ns=namespace(n=0) %}"
      "{% macro replacement() %}{% set ns.n=ns.n+1 %}{% endmacro %}"
      "{% macro clean(t) %}{% if t is string %}"
      "{{ t|replace('x',replacement(),1) }}{% else %}{{ t }}{% endif %}{% endmacro %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
      "{% else %}<U>{{ clean(m.content) }}</U>{% endif %}{% endfor %}"
      "{% if add_generation_prompt and ns.n == want %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "replacement-effects.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplate(source, "replacement-effects.jinja", &product,
                              &diagnostic));
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    auto renderer = PrepareProduct(product, bytecode);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool string : {false, true}) {
      const auto environment =
          std::string("{\"messages\":[{\"role\":\"user\",\"content\":") +
          (string ? "\"xx\"" : "7") +
          "}],\"add_generation_prompt\":true,\"want\":" +
          (string ? "1}" : "0}");
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(Select(*selector, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
      EXPECT_EQ(analysis.alternatives[id].generation_prefix, "<A>");
      std::string rendered, error;
      ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
      EXPECT_EQ(rendered, string ? "<U>x</U><A>" : "<U>7</U><A>");
    }
  }
}

TEST(TextFormatAnalysisTest, ContinuedReplaceRetainsHistoryAvailabilityChecks) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
      "{% else %}<U>{{ m.content|replace(messages[0].content,'') }}</U>{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  TextUserContinuation continuation;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "history-user-replace.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  EXPECT_FALSE(AnalyzeUserContinuation(source, "history-user-replace.jinja", {},
                                       analysis, &continuation, &diagnostic));
  EXPECT_NE(diagnostic.message.find("unavailable history"), std::string::npos)
      << diagnostic.message;
}

std::string
ForwardSortSource(std::string_view filter = "sort(attribute='type')") {
  return "{% for m in messages %}{% if m.role == 'assistant' %}"
         "<A>{{ m.content }}</A>{% else %}<U>{% set blocks=m.content|" +
         std::string(filter) +
         " %}{% for block in blocks %}{{ block.text }}{% endfor %}</U>"
         "{% endif %}{% endfor %}"
         "{% if add_generation_prompt %}<A>{% endif %}";
}

TEST(TextFormatAnalysisTest, HistoricalSortKeepsProjectionAndAssistantRaw) {
  const auto source = ForwardSortSource();
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "historical-sort.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  GeneratedTemplate product;
  ASSERT_TRUE(
      CompileTemplate(source, "historical-sort.jinja", &product, &diagnostic));
  {
    constexpr bool bytecode = false;
    auto adaptation = PrepareSelection(
        source, analysis.adaptation_selector_template, bytecode, &analysis);
    auto renderer = PrepareProduct(product, bytecode);
    ASSERT_NE(adaptation, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (bool user : {true, false}) {
      const auto message =
          user
              ? R"({"role":"user","content":[{"type":"b","text":"B"},{"type":"a","text":"A"}]})"
              : R"({"role":"assistant","content":"plain"})";
      const auto environment = std::string("{\"messages\":[") + message +
                               "],\"add_generation_prompt\":true}";
      int64_t bits = -1, mode = -1;
      ASSERT_TRUE(Select(
          *adaptation,
          WorkerEnvironment(analysis, environment, message, 0, "null", 0),
          &bits, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(bits, &facts));
      EXPECT_EQ(facts.content_observes_representation, user);
      std::string rendered, error;
      ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
      EXPECT_EQ(rendered, user ? "<U>AB</U><A>" : "<A>plain</A><A>");
    }
  }
}

TEST(TextFormatAnalysisTest, ContinuedSortKeepsItsProducedListDomain) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}<A>{{ m.content }}</A>"
      "{% else %}<U>{% set ordered=m.content|sort(attribute='type') %}"
      "{{ ordered is string }}:{{ ordered|length }}:{{ ordered|join('|') }}"
      "</U>{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}<A>{% endif %}";
  TextFormatAnalysis analysis;
  TextUserContinuation continuation;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "continued-sort.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(AnalyzeUserContinuation(source, "continued-sort.jinja", {},
                                      analysis, &continuation, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
      << error;
  GeneratedTemplate forward, original;
  ASSERT_TRUE(CompileTemplateRenderer(source, "continued-sort.jinja", recipe,
                                      &forward, &diagnostic));
  ASSERT_TRUE(
      CompileTemplate(source, "continued-sort.jinja", &original, &diagnostic));
  {
    constexpr bool bytecode = false;
    auto user = PrepareProduct(forward, bytecode);
    auto renderer = PrepareProduct(original, bytecode);
    ASSERT_NE(user, nullptr);
    ASSERT_NE(renderer, nullptr);
    for (const auto &text : {std::string(), std::string("ba")}) {
      std::string actual, expected;
      ASSERT_TRUE(user->Render("{" + Quote(continuation.text_binding) + ":" +
                                   Quote(text) + "}",
                               &actual, &error))
          << error;
      ASSERT_TRUE(renderer->Render(
          "{\"messages\":[{\"role\":\"user\",\"content\":" + Quote(text) +
              "}],\"add_generation_prompt\":true}",
          &expected, &error))
          << error;
      EXPECT_EQ(actual, expected);
      EXPECT_EQ(actual,
                text.empty() ? "<U>False:0:</U><A>" : "<U>False:2:b|a</U><A>");
    }
  }
}

TEST(TextFormatAnalysisTest, ForwardSortKeepsUnsupportedOutputBoundaries) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  EXPECT_FALSE(
      AnalyzeTextFormat(Frame("{{ m.content|sort(attribute='type')|tojson }}"),
                        "assistant-sort.jinja", {}, &analysis, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "unsupported payload filter in format analysis: sort");
  for (const auto filter : {"sort", "sort(attribute='type',reverse=true)",
                            "sort(attribute='other')"}) {
    SCOPED_TRACE(filter);
    EXPECT_FALSE(AnalyzeTextFormat(ForwardSortSource(filter),
                                   "historical-sort-options.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_EQ(diagnostic.message,
              "unsupported payload filter in format analysis: sort");
  }
  auto calls = TaggedCalls(true, "{{ v }}");
  const std::string original = "c.function.arguments.items()";
  const auto at = calls.find(original);
  ASSERT_NE(at, std::string::npos);
  calls.replace(at, original.size(),
                "c.function.arguments|dictsort(reverse=true)");
  EXPECT_FALSE(AnalyzeTextFormat(Frame("{{ m.content }}" + calls),
                                 "assistant-dictsort.jinja", {}, &analysis,
                                 &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "unsupported payload filter in format analysis: dictsort");
}

TEST(TextFormatAnalysisTest, ArgumentIterationRetainsOriginalRecipeOrder) {
  for (const char *iteration : {"args.items()", "args|items", "args|dictsort",
                                "args|dictsort(case_sensitive=true)"}) {
    for (
        const std::string initializer :
        {"c.function.arguments",
         "c.function.arguments if c.function.arguments is defined and c.function.arguments else {}"}) {
      SCOPED_TRACE(initializer);
      SCOPED_TRACE(iteration);
      auto calls = TaggedCalls(true, "{{ v }}");
      const std::string original = "c.function.arguments.items()";
      calls.replace(calls.find(original), original.size(), iteration);
      // Resolve this alias to semantic arguments, rather than retaining a
      // source variable that is unavailable in a generated call/turn recipe.
      const std::string loop = "{% for k,v in ";
      calls.insert(calls.find(loop), "{% set args=" + initializer + " %}");
      const auto source = Frame("{{ m.content }}" + calls);
      TextFormatAnalysis analysis;
      Diagnostic diagnostic;
      ASSERT_TRUE(AnalyzeTextFormat(source, "argument-iteration.jinja", {},
                                    &analysis, &diagnostic))
          << diagnostic.message;
      const auto selected = std::find_if(
          analysis.alternatives.begin(), analysis.alternatives.end(),
          [](const auto &format) { return !format.tools.call_body.empty(); });
      ASSERT_NE(selected, analysis.alternatives.end());
      const auto &format = *selected;
      GeneratedTemplate original_product;
      ASSERT_TRUE(CompileTemplate(source, "original.jinja", &original_product,
                                  &diagnostic))
          << diagnostic.message;
      hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
      Template recipe;
      std::string error;
      ASSERT_TRUE(builder.Build(format, &recipe, &error)) << error;
      GeneratedTemplate recipe_product;
      ASSERT_TRUE(CompileTemplateRenderer(source, "recipe.jinja", recipe,
                                          &recipe_product, &diagnostic))
          << diagnostic.message;
      hrx::text::serve::internal::RecipeBuilder call_builder(analysis, source);
      Template call_recipe;
      ASSERT_TRUE(
          call_builder.BuildCall(format.tools.call_body, &call_recipe, &error))
          << error;
      GeneratedTemplate call_product;
      ASSERT_TRUE(CompileTemplateRenderer(
          source, "call-recipe.jinja", call_recipe, &call_product, &diagnostic))
          << diagnostic.message;
      {
        constexpr bool bytecode = false;
        SCOPED_TRACE(bytecode ? "bytecode" : "source");
        auto reference = PrepareProduct(original_product, bytecode);
        auto prepared = PrepareProduct(recipe_product, bytecode);
        auto call = PrepareProduct(call_product, bytecode);
        ASSERT_NE(reference, nullptr);
        ASSERT_NE(prepared, nullptr);
        ASSERT_NE(call, nullptr);
        for (const char *arguments :
             {R"({"b":1,"a":2,"A":3,"ä":4,"Ä":5,"Z":6})", "{}"}) {
          SCOPED_TRACE(arguments);
          const std::string record =
              R"({"function":{"name":"lookup","arguments":)" +
              std::string(arguments) + "}}";
          const std::string assistant =
              R"({"role":"assistant","content":"","tool_calls":[)" + record +
              "]}";
          const std::string fields =
              R"("add_generation_prompt":false,"messages":[)" + assistant + "]";
          std::string expected, actual, fragment;
          ASSERT_TRUE(reference->Render("{" + fields + "}", &expected, &error))
              << error;
          ASSERT_TRUE(prepared->Render("{" + fields + "," +
                                           Quote(builder.assistant_binding()) +
                                           ":" + assistant + "}",
                                       &actual, &error))
              << error;
          EXPECT_EQ(actual, expected);
          ASSERT_TRUE(call->Render("{" +
                                       Quote(call_builder.assistant_binding()) +
                                       ":" + record + "}",
                                   &fragment, &error))
              << error;
          EXPECT_EQ(expected, "<turn>assistant:" + fragment + "</turn>");
        }
      }
    }
  }
}

TEST(TextFormatAnalysisTest, SortedArgumentsRequireDirectUnconfiguredPairLoop) {
  for (const char *iteration : {"c.function.arguments|dictsort(reverse=true)",
                                "c.function.arguments|dictsort(false)",
                                "c.function.arguments|dictsort|list",
                                "c.function.arguments|items(ignored)",
                                "c.function.arguments.items(ignored)"}) {
    SCOPED_TRACE(iteration);
    auto calls = TaggedCalls(true, "{{ v }}");
    const std::string original = "c.function.arguments.items()";
    calls.replace(calls.find(original), original.size(), iteration);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(Frame("{{ m.content }}" + calls),
                                   "unsupported-iteration.jinja", {}, &analysis,
                                   &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
  for (
      const char *body :
      {"{{ c.function.arguments|dictsort }}",
       "{% set pairs=c.function.arguments|dictsort %}{% for k,v in pairs %}{{ k }}{{ v }}{% endfor %}",
       "{% for pair in c.function.arguments|dictsort %}{{ pair }}{% endfor %}"}) {
    SCOPED_TRACE(body);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(
        Frame("{{ m.content }}{% for c in m.tool_calls %}" + std::string(body) +
              "{% endfor %}"),
        "unsupported-sort-consumer.jinja", {}, &analysis, &diagnostic));
    EXPECT_EQ(diagnostic.message,
              "unsupported payload filter in format analysis: dictsort");
  }
}

TEST(TextFormatAnalysisTest, CapturedAssistantBodyKeepsPayloadAndScope) {
  const auto source =
      Frame("{% set text %}{{ m.content }}{% endset %}{{ text }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "capture-content.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  for (const auto &format : analysis.alternatives) {
    EXPECT_EQ(format.assistant_header, "<turn>assistant:");
    EXPECT_EQ(format.frame_suffix, "</turn>");
  }
}

TEST(TextFormatAnalysisTest, UnsupportedFilteredMessageLoopLocatesPredicate) {
  const std::string source =
      "{% for m in messages if m.role == 'assistant' %}"
      "{{ '<A>' }}{{ m.content }}{{ '<E>' }}{% endfor %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat(source, "filtered-messages.jinja", {},
                                 &analysis, &diagnostic));
  EXPECT_EQ(diagnostic.source_name, "filtered-messages.jinja");
  EXPECT_NE(diagnostic.message.find("filtered message iteration"),
            std::string::npos);
  EXPECT_EQ(diagnostic.offset, source.find("m.role"));
}

TEST(TextFormatAnalysisTest, FilteredSystemHistoryPreservesAssistantFrame) {
  const std::string source =
      "{% for m in messages if m.role != 'system' %}"
      "{% if m.role == 'assistant' and not m.get('metadata', '') %}"
      "<assistant>{{ m.content }}</turn>{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}<assistant>{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "filtered-system.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  for (const auto &alternative : analysis.alternatives) {
    EXPECT_EQ(alternative.assistant_header, "<assistant>");
    EXPECT_EQ(alternative.frame_suffix, "</turn>");
  }

  auto uses_filtered_index = source;
  uses_filtered_index.insert(source.find("{{ m.content }}"),
                             "{{ loop.index }}");
  EXPECT_FALSE(AnalyzeTextFormat(uses_filtered_index, "filtered-index.jinja",
                                 {}, &analysis, &diagnostic));
  EXPECT_NE(diagnostic.message.find("filtered message iteration"),
            std::string::npos);

  auto emits_when_empty = source;
  emits_when_empty.insert(source.find("{% endfor %}"), "{% else %}EMPTY");
  EXPECT_FALSE(AnalyzeTextFormat(emits_when_empty, "filtered-else.jinja", {},
                                 &analysis, &diagnostic));
  EXPECT_NE(diagnostic.message.find("filtered message iteration"),
            std::string::npos);
}

TEST(TextFormatAnalysisTest, OmittedElseEmptyEmissionKeepsContent) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(Frame("{{ 'ignored' if false }}{{ m.content }}"),
                        "omitted-else.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  EXPECT_EQ(analysis.alternatives.front().assistant_header, "<turn>assistant:");
}

TEST(TextFormatAnalysisTest, BufferedPreludeRetainsUnusedTextAndFilterEffects) {
  const std::string source =
      "{% set ns=namespace(n=0) %}"
      "{% macro keep(v) %}{% set ns.n=ns.n+1 %}{{ v }}{% endmacro %}"
      "{% set unused %}{{ keep('unused') }}{% endset %}"
      "{% for item in items if keep(item) %}{% endfor %}" +
      Frame("{{ m.content }}",
            "{% if ns.n == expected %}{{ '<turn>assistant:' }}{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "buffered-effects.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(prepared, nullptr);
    for (int expected : {3, 4}) {
      int64_t id = -1, mode = -1;
      const auto environment =
          R"({"messages":[{"role":"user","content":"q"}],"items":["a","","b"],"add_generation_prompt":true,"expected":)" +
          std::to_string(expected) + "}";
      ASSERT_TRUE(Select(*prepared, environment, &id, &mode));
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
      EXPECT_EQ(analysis.alternatives[id].generation_prefix,
                expected == 4 ? "<turn>assistant:" : "");
    }
  }
}

std::string PromptPrefixSource() {
  return "{% set prefix %}{% if fail %}{{ raise_exception('prefix failure') }}{% endif %}"
         "{% if tools %}<tools>{% for tool in tools %}{{ tool.name }}{% endfor %}</tools>{% endif %}{% endset %}"
         "{% set state=namespace(pending=true) %}"
         "{% for m in messages %}"
         "{% if state.pending and m.role != 'system' %}{{ prefix }}{% set state.pending=false %}{% endif %}"
         "{% if m.role == 'assistant' %}<assistant>{{ m.content }}</turn>{% else %}<other>{{ m.content }}</turn>{% endif %}"
         "{% endfor %}"
         "{% if state.pending %}{{ prefix }}{% endif %}"
         "{% if add_generation_prompt %}<assistant>{% endif %}";
}

TEST(TextFormatAnalysisTest, PromptPrefixNeedsAnOriginalFirstEmissionProof) {
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  const auto source = PromptPrefixSource();
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "prefix.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(analysis.completion_prompt_prefixes.size(), 1u);
  TextTurnControls turn;
  ASSERT_TRUE(EmitTextTurnControls(source, "prefix.jinja", analysis, {}, &turn,
                                   &diagnostic))
      << diagnostic.message;
  for (const auto &binding : turn.renderer.external_bindings) {
    EXPECT_NE(binding, "prefix");
    EXPECT_NE(binding, "state");
  }

  // The combined product also owns request-time _prior_reflow, whose retained
  // original capture legitimately reads tools. Each late turn was separately
  // checked by TurnAvailable before this aggregate dependency union was
  // built.
  EXPECT_NE(std::find(turn.renderer.external_bindings.begin(),
                      turn.renderer.external_bindings.end(), "tools"),
            turn.renderer.external_bindings.end());

  // Each variant breaks the original LIVE/FULL prefix theorem or its lexical
  // proof. Keep the unavailable binding, rather than guessing prefix bytes.
  for (
      const auto &[before, after] :
      std::vector<std::pair<std::string, std::string>>{
          {"{% endfor %}{% if state.pending %}",
           "{% else %}empty-history{% endfor %}{% if state.pending %}"},
          {"m.role != 'system'", "m.content"},
          {"{% if state.pending %}{{ prefix }}{% endif %}", ""},
          {"{% if state.pending %}{{ prefix }}{% endif %}",
           "{% if state.pending %}different{% endif %}"},
          {"{% set state.pending=false %}", "{% set state.pending=true %}"},
          {"{% if m.role == 'assistant' %}",
           "{% set alias=state %}{% if m.role == 'assistant' %}"},
          {"{% if m.role == 'assistant' %}",
           "{% if loop.last %}last{% endif %}{% if m.role == 'assistant' %}"}}) {
    auto variant = source;
    const auto at = variant.find(before);
    ASSERT_NE(at, std::string::npos) << before;
    variant.replace(at, before.size(), after);
    TextFormatAnalysis rejected;
    if (AnalyzeTextFormat(variant, "unsafe-prefix.jinja", {}, &rejected,
                          &diagnostic))
      EXPECT_TRUE(rejected.completion_prompt_prefixes.empty()) << after;
  }
  TextFormatAnalysis conditional;
  if (AnalyzeTextFormat("{% if enabled %}" + source + "{% endif %}",
                        "conditional-prefix.jinja", {}, &conditional,
                        &diagnostic))
    EXPECT_TRUE(conditional.completion_prompt_prefixes.empty());
}

TEST(TextFormatAnalysisTest, PureMacroPrefixRequiresOriginalFlagAndFallback) {
  const auto source = ReadSource(
      "lib/text/testing/fixtures/chat_templates/inkling2/53a9035f.jinja");
  const auto count = [&](const std::string &text) {
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    if (!AnalyzeTextFormat(text, "macro-prefix.jinja", {}, &analysis,
                           &diagnostic)) {
      EXPECT_FALSE(diagnostic.message.empty());
      return size_t(0);
    }
    return size_t(
        std::count_if(analysis.completion_prompt_prefixes.begin(),
                      analysis.completion_prompt_prefixes.end(),
                      [](const auto &prefix) { return prefix.macro_call; }));
  };
  EXPECT_EQ(count(source), 1u);
  const std::string final = "{{- emit_thinking_effort() -}}";
  auto no_fallback = source;
  no_fallback.replace(no_fallback.rfind(final), final.size(),
                      "{{- 'different' -}}");
  EXPECT_EQ(count(no_fallback), 0u);
  for (
      const auto &[from, to] : std::vector<std::pair<std::string, std::string>>{
          {"{%- for message in messages -%}",
           "{% set alias=state %}{%- for message in messages -%}"},
          {"{%- for message in messages -%}",
           "{% set reasoning_effort='high' %}{%- for message in messages -%}"},
          {"{{- emit_thinking_effort() -}}\n        {%- set state.effort_emitted = true -%}",
           "{%- set state.effort_emitted = true -%}{{- emit_thinking_effort() -}}"}}) {
    auto changed = source;
    const auto at = changed.find(from);
    ASSERT_NE(at, std::string::npos);
    changed.replace(at, from.size(), to);
    EXPECT_EQ(count(changed), 0u) << from;
  }
}

TEST(TextFormatAnalysisTest, NamespaceRoleLookupSnapshotsOriginalConstructor) {
  for (const std::string rebind : {"", "{% set roles={'assistant':'wrong'} %}",
                                   "{% set m={'role':'user'} %}"}) {
    const auto source =
        "{% set roles={'assistant':'<reply>'} %}{% for m in messages %}"
        "{% set h=namespace(text=roles[m.role]) %}" +
        rebind + "{{ h.text }}{{ m.content }}</reply>{% endfor %}";
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    if (rebind.find("set m=") != std::string::npos) {
      // Rebinding the completed record must not fabricate its content.
      EXPECT_FALSE(AnalyzeTextFormat(source, "shadow-role.jinja", {}, &analysis,
                                     &diagnostic));
    } else {
      ASSERT_TRUE(AnalyzeTextFormat(source, "role-snapshot.jinja", {},
                                    &analysis, &diagnostic))
          << diagnostic.message;
      ASSERT_FALSE(analysis.alternatives.empty());
      EXPECT_EQ(analysis.alternatives.front().assistant_header, "<reply>");
    }
  }
}

TEST(TextFormatAnalysisTest, CompositeRecordPathProvesMediaLoopUnreachable) {
  for (
      const std::string predicate :
      {"m.content is string and (m.content or not (m.tool_calls or m.reasoning_content))",
       "not (not (m.content is string) or not (m.content or not (m.reasoning_content or m.tool_calls)))"}) {
    SCOPED_TRACE(predicate);
    const auto source =
        Frame("{% if " + predicate +
              " %}{{ m.content }}{% elif m.content %}"
              "{% for piece in m.content %}{{ piece.text }}{% endfor %}"
              "{% endif %}");
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "composite-record.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    EXPECT_FALSE(analysis.alternatives.empty());
  }
}

TEST(TextFormatAnalysisTest, RecordProofCannotHideReachableMediaLoops) {
  const std::string loop =
      "{% for piece in m.content %}{{ piece.text }}{% endfor %}";
  for (const std::string body :
       {"{% if m.content %}" + loop + "{% endif %}",
        "{% if m.content is string and enabled %}{{ m.content }}"
        "{% elif m.content %}" +
            loop + "{% endif %}",
        "{% if m.content %}{{ m.content }}{% else %}empty{% endif %}" + loop,
        "{% set alias=m.content %}{% if alias is string and alias %}"
        "{{ alias }}{% endif %}{% set alias=m.reasoning_content %}"
        "{% if alias %}" +
            loop + "{% endif %}"}) {
    SCOPED_TRACE(body);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(Frame(body), "reachable-record.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest, FutureNullLoopKeepsGuardedNativeFailure) {
  const std::string loop = "{% for piece in value %}{% set media.n=media.n+1 %}"
                           "{{ piece.text }}{% endfor %}";
  const auto direct =
      std::string("{% set media=namespace(n=0) %}") +
      Frame("{% if m.content is string %}{{ m.content }}{% else %}"
            "{% for piece in m.content %}{% set media.n=media.n+1 %}"
            "{{ piece.text }}{% endfor %}{% endif %}");
  const auto private_macro =
      "{% macro collect(value) %}{% if value is string %}{{ value }}"
      "{% else %}{% set media=namespace(n=0) %}" +
      loop + "{% endif %}{% endmacro %}" + Frame("{{ collect(m.content) }}");
  const auto literal_reset =
      std::string("{% set media=namespace(buffer='') %}") +
      Frame("{% if m.content is string %}{{ m.content }}{% else %}"
            "{% set media.buffer='' %}"
            "{% for piece in m.content %}{{ piece.text }}{% endfor %}"
            "{{ media.buffer }}{% endif %}");
  for (const auto &source : {direct, private_macro, literal_reset}) {
    SCOPED_TRACE(source);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "null-content-loop.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(analysis.alternatives.empty());
    const TextFormatPart *choice = nullptr;
    for (const auto &part : analysis.alternatives.front().assistant_pattern)
      if (!part.otherwise_error_statements.body.empty())
        choice = &part;
    ASSERT_NE(choice, nullptr);
    ASSERT_EQ(choice->otherwise_error_statements.body.size(), 1u);
    const auto &header = choice->otherwise_error_statements.body.front();
    EXPECT_EQ(header.kind, Node::Kind::For);
    EXPECT_EQ(header.text, "piece");
    EXPECT_TRUE(header.body.empty());
    EXPECT_TRUE(header.otherwise.empty());
    EXPECT_EQ(header.expression.kind, Expr::Kind::Name);
    EXPECT_EQ(analysis.predicate_bindings.at(header.expression.text),
              TextCapture::Content);
    EXPECT_EQ(header.offset, source.find("{% for piece") + 2);

    hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
    Template recipe;
    std::string error;
    ASSERT_TRUE(builder.BuildTurn(
        analysis.alternatives.front().assistant_pattern, {}, &recipe, &error))
        << error;
    GeneratedTemplate turn, original;
    ASSERT_TRUE(CompileTemplateRenderer(source, "null-content-recipe.jinja",
                                        recipe, &turn, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(std::find(turn.external_bindings.begin(),
                        turn.external_bindings.end(), "media"),
              turn.external_bindings.end());
    ASSERT_TRUE(CompileTemplate(source, "null-content-original.jinja",
                                &original, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      auto native = PrepareProduct(turn, bytecode);
      auto renderer = PrepareProduct(original, bytecode);
      auto adaptation = PrepareSelection(
          source, analysis.adaptation_selector_template, bytecode, &analysis);
      ASSERT_NE(native, nullptr);
      ASSERT_NE(renderer, nullptr);
      ASSERT_NE(adaptation, nullptr);
      std::string actual;
      ASSERT_TRUE(native->Render("{" + Quote(builder.assistant_binding()) +
                                     R"(:{"content":"PAYLOAD"}})",
                                 &actual, &error))
          << error;
      EXPECT_EQ(actual, "<turn>assistant:PAYLOAD</turn>");
      actual = "preserved";
      EXPECT_FALSE(native->Render("{" + Quote(builder.assistant_binding()) +
                                      R"(:{"content":null}})",
                                  &actual, &error));
      EXPECT_EQ(actual, "preserved");
      EXPECT_FALSE(error.empty());

      const std::string message =
          R"({"role":"assistant","content":[{"text":"A"},{"text":"B"}]})";
      const auto environment =
          "{\"messages\":[" + message + "],\"add_generation_prompt\":false}";
      ASSERT_TRUE(renderer->Render(environment, &actual, &error)) << error;
      EXPECT_EQ(actual, "<turn>assistant:AB</turn>");
      int64_t bits = -1, mode = -1;
      ASSERT_TRUE(Select(
          *adaptation,
          WorkerEnvironment(analysis, environment, message, 0, "null", 0),
          &bits, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(bits, &facts));
      EXPECT_TRUE(facts.content_observes_representation);
    }
  }
}

TEST(TextFormatAnalysisTest, FailedContentArmDoesNotExportLocalBinding) {
  const auto source =
      Frame("{% if m.content is string %}{% set body=m.content %}{% else %}"
            "{% set body=namespace(text='') %}"
            "{% for part in m.content %}"
            "{% set body.text=body.text~part.text %}{% endfor %}"
            "{% set body=body.text %}{% endif %}{{ body }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "content-join.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildTurn(analysis.alternatives.front().assistant_pattern,
                                {}, &recipe, &error))
      << error;
  GeneratedTemplate completion, original;
  ASSERT_TRUE(CompileTemplateRenderer(source, "content-join.jinja", recipe,
                                      &completion, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(
      CompileTemplate(source, "content-join.jinja", &original, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(completion.external_bindings,
            std::vector<std::string>{builder.assistant_binding()});
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    auto native = PrepareProduct(completion, bytecode);
    auto renderer = PrepareProduct(original, bytecode);
    ASSERT_NE(native, nullptr);
    ASSERT_NE(renderer, nullptr);
    const std::string prefix = "{" + Quote(builder.assistant_binding()) + ":";
    const std::string rows = R"({"messages":[{"role":"assistant","content":)";
    std::string actual, expected;
    ASSERT_TRUE(renderer->Render(rows + R"("answer"}]})", &expected, &error))
        << error;
    ASSERT_TRUE(
        native->Render(prefix + R"({"content":"answer"}})", &actual, &error))
        << error;
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(actual, "<turn>assistant:answer</turn>");
    ASSERT_TRUE(renderer->Render(rows + R"([{"text":"A"},{"text":"B"}]}]})",
                                 &actual, &error))
        << error;
    EXPECT_EQ(actual, "<turn>assistant:AB</turn>");
    actual = "unchanged";
    EXPECT_FALSE(renderer->Render(rows + "null}]}", &actual, &error));
    EXPECT_EQ(actual, "unchanged");
    EXPECT_FALSE(
        native->Render(prefix + R"({"content":null}})", &actual, &error));
    EXPECT_EQ(actual, "unchanged");
  }
}

TEST(TextFormatAnalysisTest,
     NullLoopFailureKeepsTrailingSourceErrorsUnreachable) {
  const auto source =
      Frame("{% if m.content is string %}{{ m.content }}{% else %}"
            "{% set scratch='' %}"
            "{% for piece in m.content %}{{ piece.text }}{% endfor %}"
            "UNREACHABLE_LITERAL{{ raise_exception('unreachable tail') }}"
            "{% set unused=strftime_now('%Y') %}{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "null-loop-tail.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildTurn(analysis.alternatives.front().assistant_pattern,
                                {}, &recipe, &error))
      << error;
  GeneratedTemplate product, original;
  ASSERT_TRUE(CompileTemplateRenderer(source, "null-loop-tail.jinja", recipe,
                                      &product, &diagnostic))
      << diagnostic.message;
  EXPECT_TRUE(product.protected_bindings.empty());
  ASSERT_TRUE(
      CompileTemplate(source, "null-loop-tail.jinja", &original, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto native = PrepareProduct(product, bytecode);
    auto renderer = PrepareProduct(original, bytecode);
    ASSERT_NE(native, nullptr);
    ASSERT_NE(renderer, nullptr);
    std::string actual;
    ASSERT_TRUE(native->Render("{" + Quote(builder.assistant_binding()) +
                                   R"(:{"content":"PAYLOAD"}})",
                               &actual, &error))
        << error;
    EXPECT_EQ(actual, "<turn>assistant:PAYLOAD</turn>");
    const std::string environment =
        R"({"messages":[{"role":"assistant","content":null}],"add_generation_prompt":false})";
    std::string original_error;
    actual = "preserved";
    EXPECT_FALSE(renderer->Render(environment, &actual, &original_error));
    EXPECT_EQ(actual, "preserved");
    EXPECT_FALSE(original_error.empty());
    EXPECT_EQ(original_error.find("unreachable tail"), std::string::npos);
    EXPECT_EQ(original_error.find("strftime_now"), std::string::npos);
    EXPECT_FALSE(native->Render("{" + Quote(builder.assistant_binding()) +
                                    R"(:{"content":null}})",
                                &actual, &error));
    EXPECT_EQ(actual, "preserved");
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(error.find("unreachable tail"), std::string::npos);
    EXPECT_EQ(error.find("strftime_now"), std::string::npos);
  }
}

TEST(TextFormatAnalysisTest, BothFailingFutureArmsDoNotExtendWireHeader) {
  const auto source =
      Frame("{% if m.content is string %}{{ '<branch>'+m.content }}{% else %}"
            "{% if m.reasoning_content is string %}"
            "{% for piece in m.content %}{% endfor %}{% else %}"
            "{% for piece in m.content %}{% endfor %}{% endif %}"
            "{{ '<branch>' }}{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "both-null-arms.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  // The failed branch's later literal cannot establish a shared header.
  EXPECT_EQ(analysis.alternatives.front().assistant_header, "<turn>assistant:");
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildTurn(analysis.alternatives.front().assistant_pattern,
                                {}, &recipe, &error))
      << error;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "both-null-arms.jinja", recipe,
                                      &product, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto native = PrepareProduct(product, bytecode);
    ASSERT_NE(native, nullptr);
    std::string actual;
    ASSERT_TRUE(native->Render("{" + Quote(builder.assistant_binding()) +
                                   R"(:{"content":"PAYLOAD"}})",
                               &actual, &error))
        << error;
    EXPECT_EQ(actual, "<turn>assistant:<branch>PAYLOAD</turn>");
    for (const auto *reasoning : {"null", "\"thought\""}) {
      actual = "preserved";
      EXPECT_FALSE(native->Render(
          "{" + Quote(builder.assistant_binding()) +
              R"(:{"content":null,"reasoning_content":)" + reasoning + "}}",
          &actual, &error));
      EXPECT_EQ(actual, "preserved");
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(TextFormatAnalysisTest,
     NullLoopAdmissionCannotDropPriorEvaluationOrOwners) {
  const std::string loop =
      "{% for piece in m.content %}{{ piece.text }}{% endfor %}";
  for (const auto &arm :
       {"{% set ignored=strftime_now('%Y') %}" + loop,
        "{{ risky_request_value }}" + loop,
        "{% set unused %}" + loop + "{% endset %}",
        std::string("{{ collect(m.content) }}"),
        std::string("{% for c in m.tool_calls %}") +
            "{% if m.content is string %}{{ m.content }}{% else %}" + loop +
            "{% endif %}{% endfor %}"}) {
    SCOPED_TRACE(arm);
    const auto source =
        "{% macro collect(value) %}{% if value is string %}{{ value }}"
        "{% else %}{% for piece in value %}{{ piece.text }}{% endfor %}"
        "{% endif %}{% endmacro %}" +
        Frame("{% if m.content is string %}{{ m.content }}{% else %}" + arm +
              "{% endif %}");
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "null-loop-owner.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
  for (const auto &body :
       {std::string("{% set unused %}{% if m.content is string %}") +
            "{{ m.content }}{% else %}" + loop +
            "{% endif %}{% endset %}{{ m.content }}",
        std::string("{% for c in m.tool_calls %}") +
            "{% if m.content is string %}{{ m.content }}{% else %}" + loop +
            "{% endif %}{% endfor %}"}) {
    SCOPED_TRACE(body);
    const auto source =
        "{% macro collect(value) %}{% if value is string %}{{ value }}"
        "{% else %}{% for piece in value %}{{ piece.text }}{% endfor %}"
        "{% endif %}{% endmacro %}" +
        Frame(body);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "null-loop-nested-owner.jinja", {},
                                   &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

const std::string kRecursiveArgumentMacro =
    R"JINJA({%- macro format_argument(argument, escape_keys=True) -%}
    {%- if argument is none -%}
        {{- 'null' -}}
    {%- elif argument is string -%}
        {{- '<|"|>' + argument + '<|"|>' -}}
    {%- elif argument is boolean -%}
        {{- 'true' if argument else 'false' -}}
    {%- elif argument is mapping -%}
        {{- '{' -}}
        {%- set ns = namespace(found_first=false) -%}
        {%- for key, value in argument | dictsort -%}
            {%- if ns.found_first %},{% endif -%}
            {%- set ns.found_first = true -%}
            {%- if escape_keys -%}
                {{- '<|"|>' + key + '<|"|>' -}}
            {%- else -%}
                {{- key -}}
            {%- endif -%}
            :{{- format_argument(value, escape_keys=escape_keys) -}}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif argument is sequence -%}
        {{- '[' -}}
        {%- for item in argument -%}
            {{- format_argument(item, escape_keys=escape_keys) -}}
            {%- if not loop.last %},{% endif -%}
        {%- endfor -%}
        {{- ']' -}}
    {%- else -%}
        {{- argument -}}
    {%- endif -%}
{%- endmacro -%})JINJA";

std::string RecursiveArgumentSource(std::string_view macro,
                                    std::string_view invocation) {
  return std::string(macro) +
         Frame(
             "{{ m.content }}{% if m.tool_calls %}{% for c in m.tool_calls %}"
             "{{ '<call>run:' + c.function.name + '{' }}"
             "{% if c.function.arguments is mapping %}"
             "{% set state=namespace(first=true) %}"
             "{% for k,v in c.function.arguments|dictsort %}"
             "{% if not state.first %},{% endif %}{% set state.first=false %}"
             "{{ k }}:{{ " +
             std::string(invocation) +
             " }}{% endfor %}"
             "{% elif c.function.arguments is string %}"
             "{% set serialized=c.function.arguments|trim %}"
             "{% if serialized[:1] == '{' and serialized[-1:] == '}' %}"
             "{{ serialized[1:-1] }}{% else %}{{ c.function.arguments }}{% endif %}"
             "{% elif c.function.arguments is none %}"
             "{% else %}{{ raise_exception('mapping required') }}{% endif %}"
             "{{ '}<call/>' }}{% endfor %}{% endif %}");
}
void ReplaceRecursiveFixture(std::string *text, std::string_view before,
                             std::string_view after) {
  size_t position = 0;
  while ((position = text->find(before, position)) != std::string::npos) {
    text->replace(position, before.size(), after);
    position += after.size();
  }
}
TEST(TextFormatAnalysisTest,
     RecursiveArgumentCodecRetainsOriginalForwardCalls) {
  for (int variant : {0, 1, 2, 3}) {
    SCOPED_TRACE(variant);
    auto macro = kRecursiveArgumentMacro;
    std::string invocation = "format_argument(v, escape_keys=False)";
    std::string frame = "<|\"|>";
    if (variant == 1) {
      ReplaceRecursiveFixture(&macro, "argument", "payload");
      ReplaceRecursiveFixture(&macro, "value", "element");
      ReplaceRecursiveFixture(&macro, "found_first", "seen");
      invocation = "format_payload(escape_keys=False, payload=v)";
    } else if (variant == 2) {
      frame = "<string>";
      ReplaceRecursiveFixture(&macro, "<|\"|>", frame);
    } else if (variant == 3) {
      ReplaceRecursiveFixture(&macro, "escape_keys=True", "escape_keys=False");
      invocation = "format_argument(v)";
    }
    const auto source = RecursiveArgumentSource(macro, invocation);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "recursive-arguments.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    const auto selected = std::find_if(
        analysis.alternatives.begin(), analysis.alternatives.end(),
        [](const auto &format) {
          return format.tools.kind == TextToolKind::JsonLikeMapping;
        });
    ASSERT_NE(selected, analysis.alternatives.end());
    EXPECT_EQ(selected->tools.tagged.value_codec.wire, TextValueWire::JsonLike);
    EXPECT_EQ(selected->tools.tagged.value_codec.string_open, frame);
    EXPECT_EQ(selected->tools.tagged.value_codec.string_close, frame);
    EXPECT_EQ(selected->tools.open, "<call>");
    EXPECT_EQ(selected->tools.close, "<call/>");
    EXPECT_EQ(selected->tools.tagged.before_name, "<call>run:");
    hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
    Template recipe;
    std::string error;
    ASSERT_TRUE(builder.Build(*selected, &recipe, &error)) << error;
    GeneratedTemplate original, retained;
    ASSERT_TRUE(
        CompileTemplate(source, "original.jinja", &original, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileTemplateRenderer(source, "retained.jinja", recipe,
                                        &retained, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      auto reference = PrepareProduct(original, bytecode);
      auto prepared = PrepareProduct(retained, bytecode);
      ASSERT_NE(reference, nullptr);
      ASSERT_NE(prepared, nullptr);
      for (
          const char *arguments :
          {R"({"z":{"b":[null,true,false,3,-2.5,"café\\path\"quote\n"],"a":[]},"a":{}})",
           "{}", R"("{\"raw\":1}")", "null"}) {
        SCOPED_TRACE(arguments);
        const std::string assistant =
            R"({"role":"assistant","content":"answer","tool_calls":[{"function":{"name":"lookup","arguments":)" +
            std::string(arguments) + "}}]}";
        const std::string fields =
            R"("add_generation_prompt":false,"messages":[)" + assistant + "]";
        std::string expected, actual;
        ASSERT_TRUE(reference->Render("{" + fields + "}", &expected, &error))
            << error;
        if (std::string_view(arguments) == "null") {
          // Original history admits NULL. Native generated call recipes admit
          // STRING/mapping, with JSON null still supported inside their
          // values.
          EXPECT_EQ(expected,
                    "<turn>assistant:answer<call>run:lookup{}<call/></turn>");
          continue;
        }
        ASSERT_TRUE(prepared->Render("{" + fields + "," +
                                         Quote(builder.assistant_binding()) +
                                         ":" + assistant + "}",
                                     &actual, &error))
            << error;
        EXPECT_EQ(actual, expected);
      }
    }
  }
}
TEST(TextFormatAnalysisTest, RecursiveArgumentCodecRetainsSourceNullSpelling) {
  for (const auto &[spelling, python_none] :
       std::vector<std::pair<std::string, bool>>{
           {"{{- 'null' -}}", false},
           {"{{- 'None' -}}", true},
           {"{{- argument -}}", true},
       }) {
    SCOPED_TRACE(spelling);
    auto macro = kRecursiveArgumentMacro;
    ReplaceRecursiveFixture(&macro, "{{- 'null' -}}", spelling);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(
        RecursiveArgumentSource(macro, "format_argument(v, escape_keys=False)"),
        "recursive-null-spelling.jinja", {}, &result, &diagnostic))
        << FormatDiagnostic(diagnostic);
    const auto selected = std::find_if(
        result.alternatives.begin(), result.alternatives.end(),
        [](const auto &format) {
          return format.tools.kind == TextToolKind::JsonLikeMapping;
        });
    ASSERT_NE(selected, result.alternatives.end());
    EXPECT_EQ(selected->tools.tagged.value_codec.python_none, python_none);
  }
}
TEST(TextFormatAnalysisTest, RecursiveArgumentCodecRejectsUnprovedSource) {
  for (const auto &[before, after] :
       std::vector<std::pair<std::string, std::string>>{
           {"format_argument(value, escape_keys=escape_keys)",
            "format_argument(argument, escape_keys=escape_keys)"},
           {"format_argument(item, escape_keys=escape_keys)",
            "format_argument(argument, escape_keys=escape_keys)"},
           {"format_argument(value, escape_keys=escape_keys)",
            "format_argument(value, escape_keys=True)"},
           {"format_argument(value, escape_keys=escape_keys)",
            "format_argument(value)"},
           {"'<|\"|>' + key + '<|\"|>'", "'<|\"|>' + external_key + '<|\"|>'"},
           {"{{- 'null' -}}", "{{- 'Unknown' -}}"},
           {"{{- argument -}}", "{{- '' + argument -}}"},
           {":{{- format_argument(value", ";{{- format_argument(value"},
           {"elif argument is mapping", "elif argument is sequence"},
           {"for key, value in argument", "for key, argument in argument"},
           {"for key, value in argument", "for key, key in argument"},
           {"<|\"|>", ":"},
           {"if ns.found_first", "if not ns.found_first"},
           {"namespace(found_first=false)",
            "external_namespace(found_first=false)"}}) {
    SCOPED_TRACE(before);
    SCOPED_TRACE(after);
    auto macro = kRecursiveArgumentMacro;
    ASSERT_NE(macro.find(before), std::string::npos);
    ReplaceRecursiveFixture(&macro, before, after);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(
        RecursiveArgumentSource(macro, "format_argument(v, escape_keys=False)"),
        "bad-recursive-arguments.jinja", {}, &result, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
  for (const char *invocation :
       {"format_argument(v)", "format_argument(v, escape_keys=True)",
        "format_argument(v, escape_keys=option)",
        "format_argument(v, extra=False)",
        "format_argument(v, escape_keys=False, escape_keys=False)"}) {
    SCOPED_TRACE(invocation);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(
        RecursiveArgumentSource(kRecursiveArgumentMacro, invocation),
        "bad-recursive-binding.jinja", {}, &result, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
  const auto source = RecursiveArgumentSource(
      kRecursiveArgumentMacro, "format_argument(v, escape_keys=False)");
  TextFormatAnalysis result;
  Diagnostic diagnostic;
  EXPECT_FALSE(AnalyzeTextFormat("{% set namespace=external %}" + source,
                                 "shadowed-constructor.jinja", {}, &result,
                                 &diagnostic));
}

TEST(TextFormatAnalysisTest, FixedNonassistantPrefixPreservesAssistantLineage) {
  for (
      const char *prelude :
      {"{% set messages = [{'role':'system','content':'instruction'}] + messages %}",
       "{% if rewrite %}{% set messages = [{'role':'developer','content':instruction}] + messages %}{% endif %}",
       "{% if rewrite %}{% if messages and messages[0].role in ['system','developer'] %}"
       "{% set messages = [{'role':messages[0].role,'content':instruction}] + messages[1:] %}"
       "{% else %}{% set messages = [{'role':'system','content':instruction}] + messages %}"
       "{% endif %}{% endif %}"}) {
    SCOPED_TRACE(prelude);
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_TRUE(
        AnalyzeTextFormat(std::string(prelude) + Frame("{{ m.content }}"),
                          "prefix-rewrite.jinja", {}, &result, &diagnostic))
        << diagnostic.message;
  }
}

TEST(TextFormatAnalysisTest,
     PrivateStringCapturePreservesNonIdempotentTransform) {
  const std::string source =
      "{% macro clean(text) %}{% set state=namespace(result='') %}"
      "{% for part in text.split('<channel|>') %}"
      "{% if '<|channel>' in part %}"
      "{% set state.result=state.result+part.split('<|channel>')[0] %}"
      "{% else %}{% set state.result=state.result+part %}{% endif %}"
      "{% endfor %}{{ state.result|trim }}{% endmacro %}" +
      Frame(
          "{% if m.content is string %}{% set buffered %}{{ clean(m.content) }}"
          "{% endset %}{{ buffered }}{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "private-clean.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  GeneratedTemplate original;
  ASSERT_TRUE(
      CompileTemplate(source, "private-clean.jinja", &original, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.Build(analysis.alternatives.front(), &recipe, &error))
      << error;
  GeneratedTemplate product;
  ASSERT_TRUE(CompileTemplateRenderer(source, "private-clean-recipe.jinja",
                                      recipe, &product, &diagnostic))
      << diagnostic.message;
  const std::pair<const char *, const char *> cases[] = {
      {"<|chan<channel|>nel>foo", "<|channel>foo"},
      {"<|channel>foo", ""},
      {"  answer  ", "answer"},
      {"", ""},
      {"a<|channel>thought<channel|>b", "ab"}};
  {
    constexpr bool bytecode = false;
    auto renderer = PrepareProduct(original, bytecode);
    auto prepared = PrepareProduct(product, bytecode);
    ASSERT_NE(renderer, nullptr);
    ASSERT_NE(prepared, nullptr);
    for (const auto &[raw, expected] : cases) {
      SCOPED_TRACE(raw);
      const auto assistant =
          "{\"role\":\"assistant\",\"content\":" + Quote(raw) + "}";
      const auto environment =
          "{\"messages\":[" + assistant + "],\"add_generation_prompt\":false," +
          Quote(builder.assistant_binding()) + ":" + assistant + "}";
      std::string actual, lowered;
      ASSERT_TRUE(renderer->Render(environment, &actual, &error)) << error;
      ASSERT_TRUE(prepared->Render(environment, &lowered, &error)) << error;
      EXPECT_EQ(actual, "<turn>assistant:" + std::string(expected) + "</turn>");
      EXPECT_EQ(lowered, actual);
    }
  }
}

TEST(TextFormatAnalysisTest, GuardedHeadPrefixRetainsPrivateNamespaceWork) {
  const std::string source =
      "{% set instruction='Be concise.' %}"
      "{% if messages and messages[0].role in ['system','developer'] %}"
      "{% set spoken=namespace(text='') %}"
      "{% if messages[0].content is string %}"
      "{% set spoken.text=messages[0].content|trim %}{% else %}"
      "{% for part in messages[0].content %}"
      "{% set spoken.text=spoken.text+(part.text|trim)+' ' %}{% endfor %}"
      "{% set spoken.text=spoken.text|trim %}{% endif %}"
      "{% if spoken.text != instruction %}"
      "{% set spoken.text=(spoken.text+'\\n' if spoken.text else '')+instruction %}"
      "{% endif %}"
      "{% set messages=[{'role':messages[0].role,'content':spoken.text}]+messages[1:] %}"
      "{% endif %}" +
      Frame("{{ m.content }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "private-prefix.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
}

TEST(TextFormatAnalysisTest, MessagePrefixKeepsHistoricalContentProjection) {
  const std::string source =
      "{% if rewrite %}"
      "{% set messages=[{'role':'system','content':'S'}]+messages %}{% endif %}" +
      Frame("{% if m.content is string %}{{ m.content|trim }}{% else %}"
            "{% for part in m.content %}{{ part.text|trim }}{% endfor %}"
            "{% endif %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "prefix-projection.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector = PrepareSelection(
        source, analysis.adaptation_selector_template, bytecode, &analysis);
    ASSERT_NE(selector, nullptr);
    for (bool rewrite : {false, true}) {
      const std::string message =
          R"({"role":"assistant","content":[{"type":"text","text":" a "},{"type":"text","text":" b "}]})";
      const auto base = "{\"messages\":[" + message +
                        "],\"add_generation_prompt\":true,\"rewrite\":" +
                        (rewrite ? "true" : "false") + "}";
      int64_t bits = -1, mode = -1;
      ASSERT_TRUE(Select(
          *selector, WorkerEnvironment(analysis, base, message, 0, "null", 0),
          &bits, &mode));
      TextAdaptation facts;
      ASSERT_TRUE(DecodeTextAdaptation(bits, &facts));
      EXPECT_TRUE(facts.content_observes_representation);
    }
  }
}

TEST(TextFormatAnalysisTest, MessagePrefixRejectsUnprovedConstructors) {
  for (
      const char *prelude :
      {"{% set messages=[{'role':'assistant','content':'extra'}]+messages %}",
       "{% set messages=[{'role':option,'content':'extra'}]+messages %}",
       "{% set messages=[{'role':'system','content':messages[-1].content}]+messages %}",
       "{% set copied=messages[-1].content %}{% set messages=[{'role':'system','content':copied}]+messages %}",
       "{% set state=namespace(text='') %}{% set copied=messages[-1].content %}"
       "{% set state.text=copied %}{% set copied='safe' %}"
       "{% set messages=[{'role':'system','content':state.text}]+messages %}",
       "{% set state=namespace(text='') %}"
       "{% set copied=namespace(text=messages[-1].content) %}"
       "{% set state.text=copied.text %}{% set copied=namespace(text='safe') %}"
       "{% set messages=[{'role':'system','content':state.text}]+messages %}",
       "{% set messages=messages+messages %}",
       "{% set messages=messages[::-1]+messages %}",
       "{% set messages=[{'role':'system','content':'extra'}]+unrelated %}",
       "{% set messages=unrelated %}{% set messages=[{'role':'system','content':'extra'}]+messages %}",
       "{% set state=namespace(n=0) %}{% macro side() %}{% set state.n=state.n+1 %}system{% endmacro %}"
       "{% set messages=[{'role':'system','content':side()}]+messages %}",
       "{% set state=namespace(text='') %}{% set alias=state %}"
       "{% set messages=[{'role':'system','content':state.text}]+messages %}",
       "{% if messages and messages[0].role=='assistant' %}"
       "{% set messages=[{'role':messages[0].role,'content':'replacement'}]+messages[1:] %}{% endif %}"}) {
    SCOPED_TRACE(prelude);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(
        AnalyzeTextFormat(std::string(prelude) + Frame("{{ m.content }}"),
                          "unsafe-prefix.jinja", {}, &analysis, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest,
     MessagePrefixSelectorRetainsCountsAndOneEvaluation) {
  const std::string source =
      "{% set records=messages %}{% set visits=namespace(n=0) %}"
      "{% if rewrite %}{% set visits.n=visits.n+1 %}"
      "{% set records=[{'role':'system','content':instruction}]+records %}{% endif %}"
      "{% for m in records %}{% if m.role=='assistant' %}"
      "{{ '<turn>assistant:' }}"
      "{% if loop.index0 == expected_ordinal and visits.n == expected_visits %}"
      "{{ '<ok>' }}{% else %}{{ '<bad>' }}{% endif %}{{ m.content }}"
      "{{ '</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "prefix-count.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    for (bool history : {false, true}) {
      for (bool rewrite : {false, true}) {
        const auto request =
            std::string("{\"messages\":[") +
            (history ? "{\"role\":\"user\",\"content\":\"Q\"}" : "") +
            "],\"instruction\":\"S\",\"add_generation_prompt\":true,\"rewrite\":" +
            (rewrite ? "true" : "false") + ",\"expected_ordinal\":" +
            std::to_string(static_cast<int>(history) +
                           static_cast<int>(rewrite)) +
            ",\"expected_visits\":" + (rewrite ? "1" : "0") + "}";
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(Select(*selector, request, &id, &mode));
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), analysis.alternatives.size());
        EXPECT_NE(analysis.alternatives[id].assistant_header.find("<ok>"),
                  std::string::npos);
      }
    }
  }
}

std::string AlternatingValidation() {
  return "{% set ns=namespace(n=0) %}"
         "{% for x in messages %}"
         "{% if x.role=='user' or (x.role=='assistant' and (x.tool_calls is undefined or x.tool_calls|length==0)) %}"
         "{% if (x.role=='user') != (ns.n%2==0) %}{{ raise_exception('alternate') }}{% endif %}"
         "{% set ns.n=ns.n+1 %}{% endif %}{% endfor %}";
}

TEST(TextFormatAnalysisTest,
     ValidationOnlyScanRetainsOriginalCounterAndErrors) {
  const auto source = AlternatingValidation() + Frame("{{ m.content }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "validation-scan.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    const std::string valid =
        R"({"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}],"add_generation_prompt":false})";
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(Select(*selector, valid, &id, &mode));
    for (
        const auto history :
        {R"([{"role":"assistant","content":"A"}])",
         R"([{"role":"user","content":"Q"},{"role":"user","content":"Q"},{"role":"assistant","content":"A"}])"}) {
      std::string error;
      id = -123;
      mode = -456;
      EXPECT_FALSE(
          selector->SelectFormat(std::string("{\"messages\":") + history +
                                     ",\"add_generation_prompt\":false}",
                                 &id, &mode, &error));
      EXPECT_EQ(id, -123);
      EXPECT_EQ(mode, -456);
      EXPECT_NE(error.find("alternate"), std::string::npos) << error;
    }
    const auto tools =
        R"({"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"","tool_calls":[{}]},{"role":"tool","content":"result"},{"role":"assistant","content":"A"}],"add_generation_prompt":false})";
    ASSERT_TRUE(Select(*selector, tools, &id, &mode));
    EXPECT_TRUE(Select(*selector, valid, &id, &mode));
  }
}

TEST(TextFormatAnalysisTest, ValidationScansRetainOrderedSourceErrors) {
  const auto source =
      std::string("{% set ns=namespace(n=0) %}{% for x in messages %}") +
      "{% if bad_first %}{{ raise_exception('first validation') }}{% endif %}"
      "{% set ns.n=ns.n+1 %}{% endfor %}"
      "{% for x in messages %}{% if bad_second %}{{ raise_exception('second validation') }}{% endif %}{% endfor %}" +
      Frame("{{ m.content }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "ordered-validations.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    for (bool first : {false, true}) {
      auto request =
          std::string(
              R"({"messages":[{"role":"assistant","content":"A"}],"add_generation_prompt":false,"bad_first":)") +
          (first ? "true" : "false") + ",\"bad_second\":true}";
      int64_t id = -1, mode = -1;
      std::string error;
      EXPECT_FALSE(selector->SelectFormat(request, &id, &mode, &error));
      EXPECT_NE(error.find(first ? "first validation" : "second validation"),
                std::string::npos)
          << error;
    }
  }
}

TEST(TextFormatAnalysisTest, HistoryEffortStartupUsesLatestUserOverride) {
  std::ifstream stream(SourceRoot() /
                       "lib/text/testing/fixtures/chat_templates/"
                       "history_effort/request_override.jinja");
  ASSERT_TRUE(stream);
  const std::string source(std::istreambuf_iterator<char>(stream), {});
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "history-effort.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    for (
        const auto &[history, startup] : {
            std::pair{
                R"([{"role":"user","content":"a {REASON:ilow}"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}])",
                TextStartupMode::Content},
            std::pair{
                R"([{"role":"user","content":"a {REASON:ilow}"},{"role":"assistant","content":"b"},{"role":"user","content":"c {REASON:medium}"}])",
                TextStartupMode::ReasoningOpen},
            std::pair{
                R"([{"role":"user","content":"a"},{"role":"assistant","content":"b {REASON:ilow}"},{"role":"user","content":"c"}])",
                TextStartupMode::ReasoningOpen},
        }) {
      SCOPED_TRACE(history);
      int64_t id = -1, mode = -1;
      std::string error;
      ASSERT_TRUE(selector->SelectFormat(
          "{\"messages\":" + std::string(history) +
              ",\"add_generation_prompt\":true,\"reasoning_effort\":\"xhigh\"}",
          &id, &mode, &error))
          << error;
      EXPECT_EQ(mode, static_cast<int64_t>(startup));
    }
  }
}

TEST(TextFormatAnalysisTest, ValidationScansRetainEnclosingControlProducers) {
  const auto source = std::string("{% set enabled=flag %}{% if enabled %}") +
                      AlternatingValidation() + "{% endif %}" +
                      Frame("{{ m.content }}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "conditional-validation.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto selector =
        PrepareSelection(source, analysis.selector_template, bytecode);
    ASSERT_NE(selector, nullptr);
    for (bool enabled : {false, true}) {
      int64_t id = -1, mode = -1;
      std::string error;
      const auto request =
          std::string(
              R"({"messages":[{"role":"assistant","content":"A"}],"add_generation_prompt":false,"flag":)") +
          (enabled ? "true" : "false") + "}";
      EXPECT_EQ(selector->SelectFormat(request, &id, &mode, &error), !enabled)
          << error;
      if (enabled)
        EXPECT_NE(error.find("alternate"), std::string::npos) << error;
    }
  }
}

TEST(TextFormatAnalysisTest,
     ValidationUserContinuationKeepsExistingHistoryFreeScope) {
  const auto source =
      AlternatingValidation() +
      "{% for m in messages %}{% if m.role=='user' %}{{ '<u>' }}{{ m.content }}{{ '</u>' }}{% elif m.role=='assistant' %}{{ '<a>' }}{{ m.content }}{{ '</a>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<a>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "history-validation.jinja", {},
                                &analysis, &diagnostic))
      << diagnostic.message;
  TextUserContinuation continuation;
  ASSERT_TRUE(AnalyzeUserContinuation(source, "history-validation.jinja", {},
                                      analysis, &continuation, &diagnostic))
      << diagnostic.message;
  hrx::text::serve::internal::RecipeBuilder builder(analysis, source);
  Template recipe;
  std::string error;
  ASSERT_TRUE(builder.BuildContinuation(continuation, &recipe, &error))
      << error;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplateRenderer(source, "continued-validation.jinja",
                                      recipe, &generated, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    auto prepared = PrepareProduct(generated, bytecode);
    ASSERT_NE(prepared, nullptr);
    std::string fragment;
    ASSERT_TRUE(prepared->Render("{" + Quote(continuation.text_binding) +
                                     ":\"payload\"}",
                                 &fragment, &error))
        << error;
    EXPECT_EQ(fragment, "<u>payload</u><a>");
  }
}

TEST(TextFormatAnalysisTest,
     ValidationScanCannotHideFramingEffectsOrShadowedCalls) {
  for (const auto &source : {
           AlternatingValidation() + Frame("{{ ns.n }}{{ m.content }}"),
           std::string("{% set ns=namespace(n=0) %}{% set alias=ns %}") +
               AlternatingValidation().substr(
                   std::string("{% set ns=namespace(n=0) %}").size()) +
               Frame("{{ alias.n }}{{ m.content }}"),
           std::string(
               "{% macro raise_exception(message) %}leaked{% endmacro %}") +
               AlternatingValidation() + Frame("{{ m.content }}"),
           std::string("{% set raise_exception=external %}") +
               AlternatingValidation() + Frame("{{ m.content }}"),
       }) {
    SCOPED_TRACE(source);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    analysis.alternatives.emplace_back().assistant_header = "preserved";
    EXPECT_FALSE(AnalyzeTextFormat(source, "unsafe-validation.jinja", {},
                                   &analysis, &diagnostic));
    ASSERT_EQ(analysis.alternatives.size(), 1u);
    EXPECT_EQ(analysis.alternatives[0].assistant_header, "preserved");
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TextFormatAnalysisTest, RecursiveArgumentSeparatorCannotEscapeAnIf) {
  for (const char *observation :
       {"{{ state.first }}", "{% set escaped=state %}{{ escaped.first }}"}) {
    SCOPED_TRACE(observation);
    auto source = RecursiveArgumentSource(
        kRecursiveArgumentMacro, "format_argument(v, escape_keys=False)");
    const std::string initial = "{% set state=namespace(first=true) %}";
    const auto begin = source.find(initial);
    ASSERT_NE(begin, std::string::npos);
    source.insert(begin, "{% if true %}");
    const auto end =
        source.find("{% elif c.function.arguments is string %}", begin);
    ASSERT_NE(end, std::string::npos);
    source.insert(end, "{% endif %}" + std::string(observation));
    TextFormatAnalysis result;
    Diagnostic diagnostic;
    EXPECT_FALSE(AnalyzeTextFormat(source, "escaped-separator.jinja", {},
                                   &result, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}
TEST(TextFormatAnalysisTest, ClippedValuesRequireAnOmittedUnshadowedLimit) {
  const std::string default_limit =
      "{% set limit = limit if limit is defined else 0 %}";
  const auto source = [](std::string_view limit_definition,
                         std::string_view comparison) {
    return std::string(limit_definition) +
           Frame("{{ m.content }}" +
                 TaggedCalls(true,
                             "{% if limit > 0 and " + std::string(comparison) +
                                 " %}{{ v[:limit] }}{{ ' shortened ' }}"
                                 "{{ v|length }}{% else %}{{ v }}{% endif %}"));
  };

  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source(default_limit, "v|length > limit"),
                                "omitted-limit.jinja", {}, &analysis,
                                &diagnostic))
      << FormatDiagnostic(diagnostic);
  EXPECT_EQ(analysis.lossless_output_omissions, std::set<std::string>{"limit"});

  for (const auto &invalid : {
           source("{% set limit = limit if limit is defined else 1 %}",
                  "v|length > limit"),
           source(default_limit + "{% set limit = 2 %}", "v|length > limit"),
           source(default_limit, "k|length > limit"),
           source(default_limit, "v|length > 1"),
       }) {
    SCOPED_TRACE(invalid);
    EXPECT_FALSE(AnalyzeTextFormat(invalid, "lossy-value.jinja", {}, &analysis,
                                   &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

} // namespace
} // namespace hrx::text::analysis
