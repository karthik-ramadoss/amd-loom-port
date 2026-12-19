// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/testing/tool_dialects_fixture.h"
#include "lib/text/analysis/selector.h"
#include "lib/jinja/native/template_runner.h"
#include "lib/text/serve/template_analysis.h"
#include "lib/text/analysis/format_analysis.h"
#include "lib/text/serve/output_emitter.h"
#include "lib/text/serve/request_emitter.h"
#include "lib/loom_port/token_policy.h"
#include "gtest/gtest.h"
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hrx::text::serve::testing {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace hrx::text::serve;
namespace {
std::string Hex(std::string_view bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  for (unsigned char c : bytes) {
    result += digits[c >> 4];
    result += digits[c & 15];
  }
  return result;
}
// Same byte-preserving JSON quoting motif as output_emitter_test.cc.
std::string JsonQuote(std::string_view value) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result = "\"";
  for (unsigned char c : value) {
    if (c == '\\' || c == '"')
      result += '\\';
    if (c < 32) {
      result += "\\u00";
      result += digits[c >> 4];
      result += digits[c & 15];
    } else
      result += static_cast<char>(c);
  }
  return result + '"';
}
std::string Required(const char *key) {
  const char *value = std::getenv(key);
  EXPECT_TRUE(value && *value) << key;
  return value ? value : "";
}
constexpr std::string_view kPlain =
    "{% for m in messages %}"
    "{% if m.role == 'assistant' %}{{ '<assistant>' + m.content + '</turn>' }}"
    "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
constexpr std::string_view kTools =
    "{% for m in messages %}{% if m.role == 'assistant' %}"
    "{{ '<assistant>' }}{{ m.content }}"
    "{% if m.tool_calls %}{% for c in m.tool_calls %}"
    "{{ '<call>{\"name\":' }}{{ c.function.name | tojson }}"
    "{{ ',\"arguments\":' }}{{ c.function.arguments | tojson }}"
    "{{ '}</call>' }}{% endfor %}{% endif %}{{ '</turn>' }}"
    "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";

constexpr std::string_view kBareHistory =
    "{% for m in messages %}{% if m.role == 'assistant' %}"
    "{{ '<assistant>' }}{% if 'tool_calls' in m %}"
    "{% set call = m.tool_calls[0].function %}"
    "{{ '{\"name\":' }}{{ call.name|tojson }}"
    "{{ ',\"arguments\":' }}{% if call.arguments is mapping %}{{ '{' }}"
    "{% for k, v in call.arguments|items %}"
    "{{ k|tojson }}{{ ':' }}{{ v|tojson }}"
    "{% if not loop.last %}{{ ',' }}{% endif %}{% endfor %}{{ '}' }}"
    "{% else %}{{ call.arguments|tojson }}{% endif %}{{ '}T!' }}"
    "{% else %}{{ m.content + 'P!' }}{% endif %}"
    "{% else %}{{ '<user>' + m.content + 'P!' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";

std::string ContextHistory(std::string_view name) {
  std::string source(kBareHistory);
  const std::string opening = "{{ '{\"name\":' }}";
  const auto offset = source.find(opening);
  source.insert(offset,
                "{% if " + std::string(name) + " is defined and call.name in " +
                    std::string(name) + " %}{{ 'context:' }}{% endif %}");
  const std::string terminal = "{{ '}T!' }}";
  source.replace(source.find(terminal), terminal.size(),
                 "{{ '}' }}{% if " + std::string(name) +
                     " is defined %}{{ 'X!' }}{% else %}{{ 'T!' }}{% endif %}");
  return source;
}

class CompletionTest : public ::testing::Test {
protected:
  bool bytecode_ = false;

  void EnsureControls(std::string_view source) {
    if (!controls_.source.empty() && source_ == source)
      return;
    Diagnostic diagnostic;
    TextFormatAnalysis analysis;
    GeneratedTemplate renderer, selector, adaptation, adapters, output;
    TextTurnControls turn;
    ASSERT_TRUE(
        CompileTemplate(source, "completion.jinja", &renderer, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(AnalyzeTextFormat(source, "completion.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileTemplateSelector(source, "completion.jinja",
                                        analysis.selector_template, &selector,
                                        &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileAdaptationSelector(source, "completion.jinja", analysis,
                                          &adaptation, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(
        EmitOutputParser("completion.jinja", analysis, &output, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(EmitTextTurnControls(source, "completion.jinja", analysis, {},
                                     &turn, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(EmitRequestAdapters("completion.jinja", analysis, adaptation,
                                    {}, turn.omitted_request_bindings,
                                    &adapters, &diagnostic))
        << diagnostic.message;
    GeneratedTemplate controls;
    ASSERT_TRUE(CombineGeneratedTemplates(
        {renderer, selector, adapters, output, turn.renderer},
        renderer.entrypoint, &controls, &diagnostic))
        << diagnostic.message;
    controls_ = std::move(controls);
    omitted_ = std::move(turn.omitted_request_bindings);
    source_ = source;
  }

  // Exercise completion from the normalized environment boundary. This keeps
  // the actual renderer, selector, output parser, and turn controls while
  // excluding request adaptation, which has dedicated coverage elsewhere.
  void PrepareEnvironment(std::string_view source, std::string_view content,
                          std::string_view reasoning = "",
                          std::string_view calls = "", int candidate = 1) {
    prepared_.reset();
    Diagnostic diagnostic;
    TextFormatAnalysis analysis;
    GeneratedTemplate renderer, selector, output;
    TextTurnControls turn;
    ASSERT_TRUE(
        CompileTemplate(source, "completion.jinja", &renderer, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(AnalyzeTextFormat(source, "completion.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileTemplateSelector(source, "completion.jinja",
                                        analysis.selector_template, &selector,
                                        &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(
        EmitOutputParser("completion.jinja", analysis, &output, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(EmitTextTurnControls(source, "completion.jinja", analysis, {},
                                     &turn, &diagnostic))
        << diagnostic.message;

    GeneratedTemplate wrapper;
    wrapper.entrypoint = "test.complete_environment";
    wrapper.source = hrx::loom_port::EmitTerminalMarkerSource("</turn>");
    for (const auto &[key, value] :
         std::vector<std::pair<std::string_view, std::string_view>>{
             {"content", content}, {"reasoning", reasoning}, {"calls", calls}})
      wrapper.source += "global.rodata.def @test." + std::string(key) +
                        " = bytes(\"" + Hex(value) + "\")\n";
    wrapper.source += R"(
func.decl import("input") @require(%condition: i32, %diagnostic: buffer)
func.def public @text.template_globals() -> (buffer) {
  %empty = buffer.constant utf8("{}") : buffer
  func.return %empty : buffer
}
func.def public @test.complete_environment(%environment: buffer) -> (buffer) {
  %prompt = func.call @jinja.evaluate(%environment) : (buffer) -> (buffer)
  %format, %startup = func.call @jinja.select_format(%environment) : (buffer) -> (i64, i64)
  func.call @text.output_check_environment(%environment, %format) : (buffer, i64)
  %output_state = func.call @text.output_initial(%format, %startup) : (i64, i64) -> (i64)
  %initial = func.call @text.completion_initial(%environment, %output_state) : (buffer, i64) -> (i64)
  %content = global.load @test.content : buffer
  %reasoning = global.load @test.reasoning : buffer
  %calls = global.load @test.calls : buffer
  %result, %candidate = func.call @complete_text(%prompt, %content, %content, %reasoning, %calls, %initial, %initial) : (buffer, buffer, buffer, buffer, buffer, i64, i64) -> (buffer, i32)
)";
    wrapper.source += "  %expected = scalar.constant " +
                      std::to_string(candidate) + " : i32\n";
    wrapper.source += R"(
  %same = scalar.cmpi eq, %candidate, %expected : i32
  %flag = scalar.extui %same : i1 to i32
  %error = buffer.constant utf8("unexpected completion reuse candidate") : buffer
  func.call @require(%flag, %error) : (i32, buffer)
  func.return %result : buffer
}
)";
    GeneratedTemplate combined;
    ASSERT_TRUE(CombineGeneratedTemplates(
        {renderer, selector, output, turn.renderer, wrapper},
        wrapper.entrypoint, &combined, &diagnostic))
        << diagnostic.message;
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        combined, root, Required("TEST_TMPDIR"), bytecode_, &prepared_, &error))
        << error;
  }

  // Every hook implementation comes from the actual owned module. The wrapper
  // only supplies invocation arguments and exposes its result through the
  // existing one-buffer PreparedTemplate seam.
  void Prepare(std::string_view source, std::string_view content,
               std::string_view reasoning = "", std::string_view calls = "",
               int candidate = 1, bool inspect_formatter = false,
               std::string_view response = "", bool replay = false,
               int formatter_ordinal = 0, int native_calls = -1) {
    // Release the old native program before constructing a replacement.
    prepared_.reset();
    Diagnostic diagnostic;
    ASSERT_NO_FATAL_FAILURE(EnsureControls(source));
    GeneratedTemplate wrapper;
    wrapper.entrypoint = "test.complete";
    wrapper.helper_requirements = {"lib/text/generated_input/host.loom"};
    wrapper.source = hrx::loom_port::EmitTerminalMarkerSource("</turn>");
    if (!replay)
      for (const auto &[key, value] :
           std::vector<std::pair<std::string_view, std::string_view>>{
               {"content", content},
               {"reasoning", reasoning},
               {"calls", calls},
               {"response", response.empty() ? content : response}})
        wrapper.source += "global.rodata.def @test." + std::string(key) +
                          " = bytes(\"" + Hex(value) + "\")\n";
    wrapper.source += R"(
func.decl @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64)
func.decl import("input") @require(%condition: i32, %diagnostic: buffer)
func.decl @text.string(%json: buffer, %key: buffer) -> (buffer, i1)
func.decl @text.equal(%a: buffer, %b: buffer) -> (i1)
)";
    wrapper.source += "func.def public @test.complete(%" +
                      std::string(replay ? "input" : "request") +
                      ": buffer) -> (buffer) {\n";
    if (replay) {
      for (const char *key : {"request", "content", "reasoning", "calls",
                              "response", "expected_candidate"}) {
        const std::string name(key);
        wrapper.source += "  %key_" + name + " = buffer.constant utf8(\"" +
                          name + "\") : buffer\n";
        wrapper.source += "  %" + name + ", %has_" + name +
                          " = func.call @text.string(%input, %key_" + name +
                          ") : (buffer, buffer) -> (buffer, i1)\n";
        wrapper.source += "  %valid_" + name + " = scalar.extui %has_" + name +
                          " : i1 to i32\n";
        wrapper.source += "  func.call @require(%valid_" + name + ", %key_" +
                          name + ") : (i32, buffer)\n";
      }
      wrapper.source += R"(
  %zero_text = buffer.constant utf8("0") : buffer
  %one_text = buffer.constant utf8("1") : buffer
  %is_zero = func.call @text.equal(%expected_candidate, %zero_text) : (buffer, buffer) -> (i1)
  %is_one = func.call @text.equal(%expected_candidate, %one_text) : (buffer, buffer) -> (i1)
  %valid_candidate = scalar.ori %is_zero, %is_one : i1
  %candidate_flag = scalar.extui %valid_candidate : i1 to i32
  func.call @require(%candidate_flag, %key_expected_candidate) : (i32, buffer)
  %expected = scalar.extui %is_one : i1 to i32
)";
    } else {
      wrapper.source += R"(
  %content = global.load @test.content : buffer
  %reasoning = global.load @test.reasoning : buffer
  %calls = global.load @test.calls : buffer
  %response = global.load @test.response : buffer
)";
    }
    if (native_calls >= 0) {
      wrapper.source +=
          "  %tool_name = buffer.constant utf8(\"lookup\") : buffer\n";
      wrapper.source +=
          "  %empty_tools = buffer.constant utf8(\"\") : buffer\n";
      std::string prior = "%empty_tools";
      for (int i = 0; i < native_calls; ++i) {
        const auto n = std::to_string(i);
        wrapper.source +=
            "  %ordinal" + n + " = scalar.constant " + n + " : i64\n";
        wrapper.source +=
            "  %fragment" + n + ", %length" + n +
            " = func.call @render_tool(%tool_name, %calls, %ordinal" + n +
            ") : (buffer, buffer, i64) -> (buffer, i64)\n";
        wrapper.source +=
            "  %tools" + n + " = func.call @text.join8(" + prior +
            ", %fragment" + n +
            ", %empty_tools, %empty_tools, %empty_tools, %empty_tools, %empty_tools, %empty_tools) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)\n";
        prior = "%tools" + n;
      }
      // The actual native hook outputs, not handwritten neutral fragments,
      // feed completion in the same order as the native caller.
      wrapper.source +=
          "  %native_tools = func.call @text.join8(" + prior +
          ", %empty_tools, %empty_tools, %empty_tools, %empty_tools, %empty_tools, %empty_tools, %empty_tools) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)\n";
    }
    if (inspect_formatter) {
      wrapper.source += "  %ordinal = scalar.constant " +
                        std::to_string(formatter_ordinal) + " : i64\n";
      wrapper.source += R"(
  %name = buffer.constant utf8("lookup") : buffer
  %result, %ignored = func.call @render_tool(%name, %content, %ordinal) : (buffer, buffer, i64) -> (buffer, i64)
  func.return %result : buffer
}
)";
    } else {
      wrapper.source += R"(
  %prompt, %initial = func.call @chat_begin(%request, %calls) : (buffer, buffer) -> (buffer, i64)
  %result, %candidate = func.call @complete_text(%prompt, %response, %content, %reasoning, %calls, %initial, %initial) : (buffer, buffer, buffer, buffer, buffer, i64, i64) -> (buffer, i32)
)";
      if (!replay)
        wrapper.source += "  %expected = scalar.constant " +
                          std::to_string(candidate) + " : i32\n";
      wrapper.source += R"(
  %same = scalar.cmpi eq, %candidate, %expected : i32
  %flag = scalar.extui %same : i1 to i32
  %error = buffer.constant utf8("unexpected completion reuse candidate") : buffer
  func.call @require(%flag, %error) : (i32, buffer)
  func.return %result : buffer
}
)";
    }
    if (native_calls >= 0) {
      const std::string before = "%reasoning, %calls, %initial, %initial";
      const auto at = wrapper.source.find(before);
      ASSERT_NE(at, std::string::npos);
      wrapper.source.replace(at, before.size(),
                             "%reasoning, %native_tools, %initial, %initial");
    }
    GeneratedTemplate combined;
    ASSERT_TRUE(CombineGeneratedTemplates(
        {controls_, wrapper}, wrapper.entrypoint, &combined, &diagnostic))
        << diagnostic.message;
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        combined, root, Required("TEST_TMPDIR"), bytecode_, &prepared_, &error))
        << error;
  }
  void PrepareReplay(std::string_view source) {
    Prepare(source, "", "", "", 1, false, "", true);
  }
  void PrepareLive(std::string_view source) {
    ASSERT_NO_FATAL_FAILURE(EnsureControls(source));
    GeneratedTemplate wrapper;
    wrapper.entrypoint = "test.begin";
    wrapper.helper_requirements = {"lib/text/generated_input/host.loom"};
    wrapper.source = hrx::loom_port::EmitTerminalMarkerSource("</turn>");
    wrapper.source += R"(
func.decl @chat_begin(%request: buffer, %tools: buffer) -> (buffer, i64)
func.def public @test.begin(%request: buffer) -> (buffer) {
  %tools = buffer.constant utf8("") : buffer
  %prompt, %state = func.call @chat_begin(%request, %tools) : (buffer, buffer) -> (buffer, i64)
  func.return %prompt : buffer
}
)";
    GeneratedTemplate combined;
    Diagnostic diagnostic;
    ASSERT_TRUE(CombineGeneratedTemplates(
        {controls_, wrapper}, wrapper.entrypoint, &combined, &diagnostic))
        << diagnostic.message;
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    std::string error;
    prepared_.reset();
    ASSERT_TRUE(PreparedTemplate::Prepare(
        combined, root, Required("TEST_TMPDIR"), bytecode_, &prepared_, &error))
        << error;
  }
  // Invoke the standalone completion callback on the supplied environment;
  // no chat_begin or prompt render runs before its qualification checks.
  void PrepareReflow(std::string_view source) {
    ASSERT_NO_FATAL_FAILURE(EnsureControls(source));
    GeneratedTemplate wrapper;
    wrapper.entrypoint = "test.reflow";
    wrapper.helper_requirements = {"lib/text/generated_input/host.loom"};
    wrapper.source = hrx::loom_port::EmitTerminalMarkerSource("</turn>");
    wrapper.source += R"(
func.decl @jinja.integer(%a0: i64) -> (buffer)
func.def public @test.reflow(%environment: buffer) -> (buffer) {
  %zero = scalar.constant 0 : i64
  %state = func.call @text.completion_initial(%environment, %zero) : (buffer, i64) -> (i64)
  %result = func.call @jinja.integer(%state) : (i64) -> (buffer)
  func.return %result : buffer
}
)";
    GeneratedTemplate combined;
    Diagnostic diagnostic;
    ASSERT_TRUE(CombineGeneratedTemplates(
        {controls_, wrapper}, wrapper.entrypoint, &combined, &diagnostic))
        << diagnostic.message;
    const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                       Required("TEST_WORKSPACE"))
                          .string();
    prepared_.reset();
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(
        combined, root, Required("TEST_TMPDIR"), bytecode_, &prepared_, &error))
        << error;
  }
  bool Replay(std::string_view request, std::string_view content,
              std::string_view reasoning, std::string_view calls, int candidate,
              std::string_view response, std::string *out, std::string *error) {
    const std::string input =
        "{\"request\":" + JsonQuote(request) +
        ",\"content\":" + JsonQuote(content) +
        ",\"reasoning\":" + JsonQuote(reasoning) +
        ",\"calls\":" + JsonQuote(calls) +
        ",\"response\":" + JsonQuote(response.empty() ? content : response) +
        ",\"expected_candidate\":" + JsonQuote(std::to_string(candidate)) + "}";
    EXPECT_NE(prepared_, nullptr);
    return prepared_ && prepared_->Render(input, out, error);
  }
  std::string RenderReplay(std::string_view request, std::string_view content,
                           std::string_view reasoning = "",
                           std::string_view calls = "", int candidate = 1,
                           std::string_view response = "") {
    std::string result, error;
    EXPECT_TRUE(Replay(request, content, reasoning, calls, candidate, response,
                       &result, &error))
        << error;
    return result;
  }
  std::string Render(std::string_view request) {
    std::string result, error;
    EXPECT_NE(prepared_, nullptr);
    if (prepared_)
      EXPECT_TRUE(prepared_->Render(request, &result, &error)) << error;
    return result;
  }
  std::string source_;
  GeneratedTemplate controls_;
  std::unique_ptr<PreparedTemplate> prepared_;
  std::vector<std::string> omitted_;
};

const std::string kLastAssistantCheckpoint =
    "{% set ns = namespace(last=-1) %}"
    "{% for m in messages %}{% if m.role == 'assistant' %}"
    "{% set ns.last = loop.index0 %}{% endif %}{% endfor %}"
    "{% for m in messages %}{{ '<' + m.role + '>' }}"
    "{% set content = m.content %}"
    "{% if m.role == 'assistant' and loop.index0 != ns.last %}"
    "{% if '</think>' in content %}"
    "{% set content = content.split('</think>')[-1] | trim %}"
    "{% endif %}{% endif %}{{ content + '</turn>' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";

TEST_F(CompletionTest, SourceSelectedToolDialectsUseActualNativeFragments) {
  for (bool bytecode : {false, true}) {
    bytecode_ = bytecode;
    for (int count : {0, 1, 2}) {
      if (bytecode && count != 2)
        continue;
      ASSERT_NO_FATAL_FAILURE(Prepare(kToolDialectsFixture, "A", "R",
                                      R"({"x":"世界"})", 0, false, "A", false,
                                      0, count));
      for (const std::string mode : {"", "xml", "json"}) {
        SCOPED_TRACE(::testing::Message() << bytecode << " " << mode << count);
        const std::string options =
            mode.empty()
                ? ""
                : ",\"model_options\":{\"tool_call_format\":\"" + mode + "\"}";
        const std::string request =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]" + options +
            "}";
        std::string expected = "<user>Hi</turn><assistant><think>R</think>A";
        for (int i = 0; i < count; ++i)
          expected +=
              mode == "json"
                  ? "\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"x\":\"世界\"}}</tool_call>"
                  : "\n<tool_call>\n<function=lookup>\n<parameter=x>\n世界\n</parameter>\n</function>\n</tool_call>";
        expected += "</turn>";
        EXPECT_EQ(Render(request), expected);
      }
    }
  }
}

TEST_F(CompletionTest, CompletionCheckpointRetainsNewestAssistantThinking) {
  Prepare(kLastAssistantCheckpoint, "<think>private</think>Answer.");
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
      "<user>Hello</turn><assistant><think>private</think>Answer.</turn>");
}

TEST_F(CompletionTest, CompletionCheckpointScanOverwritesAnyInitializer) {
  for (const std::string initial :
       {"-1", "messages|length - 1", "messages|length"}) {
    SCOPED_TRACE(initial);
    std::string source = kLastAssistantCheckpoint;
    source.replace(source.find("last=-1"), 7, "last=" + initial);
    Prepare(source, "<think>private</think>Answer.");
    ASSERT_NE(prepared_, nullptr);
    EXPECT_EQ(
        Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
        "<user>Hello</turn><assistant><think>private</think>Answer.</turn>");
  }
}

TEST_F(CompletionTest, CompletionCheckpointScanRetainsNamespaceAliasEffects) {
  std::string source = kLastAssistantCheckpoint;
  const auto scan = source.find("{% for m in messages %}");
  source.insert(scan, "{% set alias = ns %}");
  const auto write = source.find("{% set ns.last = loop.index0 %}");
  source.replace(
      write, std::string("{% set ns.last = loop.index0 %}").size(),
      "{% set ordinal = loop.index0 %}{% set alias.last = ordinal %}");
  Prepare(source, "<think>private</think>Answer.");
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
      "<user>Hello</turn><assistant><think>private</think>Answer.</turn>");
}

TEST_F(CompletionTest,
       CompletionCheckpointSilentScanKeepsLocalAssignmentsPrivate) {
  std::string source = "{% set label = 'outside' %}" + kLastAssistantCheckpoint;
  source.insert(source.find("{% set ns.last = loop.index0 %}"),
                "{% set label = 'inside' %}");
  source.insert(source.find("{{ content + '</turn>' }}"), "{{ label }}");
  Prepare(source, "A", "", "", 0);
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
            "<user>outsideHello</turn><assistant>outsideA</turn>");
}

TEST_F(CompletionTest, CompletionCheckpointSilentScanLeavesDeadErrorsLazy) {
  std::string source = kLastAssistantCheckpoint;
  source.insert(
      source.find("{% set ns.last = loop.index0 %}"),
      "{% if false %}{% set unused = raise_exception('dead scan') %}{% endif %}");
  Prepare(source, "<think>private</think>Answer.");
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
      "<user>Hello</turn><assistant><think>private</think>Answer.</turn>");
}

TEST_F(CompletionTest, CompletionCheckpointIgnoresInertSilentScans) {
  for (
      const std::string scan :
      {"{% for m in messages %}{% for x in [1,2] %}{% set unused=x %}{% endfor %}{% endfor %}",
       "{% for m in messages %}{% if m.role == 'assistant' %}{% set unused=m.content %}{% endif %}{% endfor %}",
       "{% set unused = namespace(value=0) %}{% for m in messages %}{% set unused.value=loop.index0 %}{% endfor %}"}) {
    SCOPED_TRACE(scan);
    Prepare(scan + std::string(kPlain), "Answer.");
    ASSERT_NE(prepared_, nullptr);
    EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
              "<user>Hello</turn><assistant>Answer.</turn>");
  }
}

TEST_F(CompletionTest,
       CompletionCheckpointSilentScanKeepsNamespaceShadowPrivate) {
  std::string source = kLastAssistantCheckpoint;
  const auto scan = source.find("{% for m in messages %}");
  source.insert(scan + std::string("{% for m in messages %}").size(),
                "{% set ns = namespace(last=-100) %}");
  Prepare(source, "<think>private</think>Answer.", "", "", 0);
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
            "<user>Hello</turn><assistant>Answer.</turn>");
}

TEST_F(CompletionTest, CompletionCheckpointSilentScanSeparatesAliasAndShadow) {
  std::string source = kLastAssistantCheckpoint;
  const auto scan = source.find("{% for m in messages %}");
  source.insert(scan, "{% set outer = ns %}");
  const auto write = source.find("{% set ns.last = loop.index0 %}");
  source.replace(write, std::string("{% set ns.last = loop.index0 %}").size(),
                 "{% set outer.last = loop.index0 %}{% set ns.last = -20 %}");
  const auto start = source.find("{% for m in messages %}");
  source.insert(start + std::string("{% for m in messages %}").size(),
                "{% set ns = namespace(last=-100) %}");
  Prepare(source, "<think>private</think>Answer.");
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
      "<user>Hello</turn><assistant><think>private</think>Answer.</turn>");
}

TEST_F(CompletionTest, CompletionCheckpointSilentScanRetainsCapturedEffects) {
  std::string source = kLastAssistantCheckpoint;
  const auto write = source.find("{% set ns.last = loop.index0 %}");
  source.replace(
      write, std::string("{% set ns.last = loop.index0 %}").size(),
      "{% set ignored %}{% set ns.last = loop.index0 %}{% endset %}");
  Prepare(source, "<think>private</think>Answer.");
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(R"({"messages":[{"role":"user","content":"Hello"}]})"),
      "<user>Hello</turn><assistant><think>private</think>Answer.</turn>");
}

TEST_F(CompletionTest,
       CompletionCheckpointSilentScanRejectsConditionalNamespaceShadow) {
  std::string source = kLastAssistantCheckpoint;
  const auto write = source.find("{% set ns.last = loop.index0 %}");
  source.insert(
      write,
      "{% if choose_shadow %}{% set ns = namespace(last=-100) %}{% endif %}");
  // Namespace rebinding across an If is already rejected by the source
  // compiler. Analysis must also avoid treating equal Name(ns) spellings as
  // object identity.
  GeneratedTemplate renderer;
  Diagnostic diagnostic;
  EXPECT_FALSE(CompileTemplate(source, "conditional-shadow.jinja", &renderer,
                               &diagnostic));
  EXPECT_NE(diagnostic.message.find("ambiguous identity"), std::string::npos);
  TextFormatAnalysis analysis;
  EXPECT_FALSE(AnalyzeTextFormat(source, "conditional-shadow.jinja", {},
                                 &analysis, &diagnostic));
  EXPECT_NE(diagnostic.message.find("namespace target"), std::string::npos);
}

// The draft is replaced by a later USER, while the scratch text accepts
// either a string or an array of content parts.
constexpr std::string_view kDraftPrompt =
    "{% set instruction = 'Edit:' %}{% set suffix = '\\nRevision:' %}"
    "{% set ns = namespace(draft='', scratch='') %}"
    "{% for row in messages %}{% set ns.scratch = '' %}"
    "{% if row.content is string %}{% set ns.scratch = row.content %}"
    "{% elif row.content is iterable %}{% for part in row.content %}"
    "{% if part is mapping and part.type == 'text' %}"
    "{% set ns.scratch = ns.scratch ~ part.text %}{% endif %}{% endfor %}"
    "{% endif %}{% if row['role'] == 'user' %}"
    "{% set ns.draft = ns.scratch %}{% endif %}{% endfor %}"
    "{{ instruction ~ (ns.draft | trim) }}"
    "{% if add_generation_prompt %}{{ suffix }}{% endif %}";

TEST_F(CompletionTest, PromptOnlyRendererRetainsDraftAndDiscardsResponse) {
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"earlier draft"},)"
      R"({"role":"assistant","content":"previous revision"},)"
      R"({"role":"user","content":[{"type":"text","text":" two "},)"
      R"({"type":"text","text":"parts "}]}]})";
  for (const bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    bytecode_ = bytecode;
    ASSERT_NO_FATAL_FAILURE(PrepareLive(kDraftPrompt));
    EXPECT_EQ(Render(request), "Edit:two parts\nRevision:");
    ASSERT_NO_FATAL_FAILURE(
        Prepare(kDraftPrompt, "generated revision", "", "", 0));
    EXPECT_EQ(Render(request), "Edit:two parts");
    EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":" next "}]})"),
              "Edit:next");
  }
}

TEST(CompletionFactsTest, PromptOnlyProofRequiresAppendInvariance) {
  const std::vector<std::pair<std::string_view, std::string_view>> mutations = {
      {"row['role'] == 'user'", "row['role'] == 'assistant'"},
      {"row['role'] == 'user'", "row['role'] == 'user' and loop.last"},
      {"row.content is iterable", "row.content is not string"},
      {"{{ suffix }}", "{{ ns.draft }}"},
  };
  for (const auto &[from, to] : mutations) {
    SCOPED_TRACE(to);
    std::string source(kDraftPrompt);
    const auto at = source.find(from);
    ASSERT_NE(at, std::string::npos);
    source.replace(at, from.size(), to);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    EXPECT_FALSE(
        AnalyzeTextFormat(source, "draft.jinja", {}, &analysis, &diagnostic));
  }
}

TEST_F(CompletionTest, RendersSameSourceForCompletionAndNextTurn) {
  Prepare(kPlain, "Hello");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"}],"model_options":{"add_generation_prompt":true,"new_option":"kept"}})"),
      "<user>Hi</turn><assistant>Hello</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},{"role":"user","content":"Again"}]})"),
      "<user>Hi</turn><assistant>Hello</turn><user>Again</turn><assistant>Hello</turn>");
}

TEST_F(CompletionTest, MacroPrivateNamespaceKeepsHistoricalOwnership) {
  const std::string source =
      "{% macro clean(value) %}"
      "{% if value is string %}{{ value }}{% else %}"
      "{% set seek = namespace(parts=[]) %}"
      "{% for item in value %}{% set seek.parts = seek.parts + [item] %}"
      "{% endfor %}{{ seek.parts | join('') }}{% endif %}{% endmacro %}"
      "{% set seek = namespace(pending=true, position=messages|length - 1) %}"
      "{% for event in messages[::-1] %}"
      "{% set ordinal = messages|length - 1 - loop.index0 %}"
      "{% if seek.pending and event.role == 'user' %}"
      "{% set text = clean(event.content) %}"
      "{% if text != 'ignore' %}"
      "{% set seek.pending = false %}{% set seek.position = ordinal %}"
      "{% endif %}{% endif %}{% endfor %}"
      "{% if seek.pending %}{{ raise_exception('user required') }}{% endif %}"
      "{% for m in messages %}"
      "{% if m.role == 'assistant' %}{{ '<assistant>' + m.content }}"
      "{% if loop.index0 > seek.position %}{{ '[AFTER]' }}"
      "{% else %}{{ '[BEFORE]' }}{% endif %}{{ '</turn>' }}"
      "{% else %}{{ '<user>' + clean(m.content) + '</turn>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  // The historical suffix changes the emitted bytes after the model response,
  // so the completion is correct but cannot reuse the raw response candidate.
  Prepare(source, "answer", "", "", 0);
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"question"}]})"),
            "<user>question</turn><assistant>answer[AFTER]</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"question"},{"role":"assistant","content":"old"},{"role":"user","content":"again"}]})"),
      "<user>question</turn><assistant>old[BEFORE]</turn>"
      "<user>again</turn><assistant>answer[AFTER]</turn>");
}

TEST_F(CompletionTest, StructuredHistoryKeepsFutureNullLoopErrorLazy) {
  constexpr std::string_view source =
      "{% for m in messages %}{{ '<'+m.role+'>' }}"
      "{% if m.content is string %}{{ m.content }}{% else %}"
      "{% for piece in m.content %}{{ piece.text }}{% endfor %}"
      "{% endif %}{{ '</turn>' }}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "answer");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":[{"text":"question"}]}]})"),
      "<user>question</turn><assistant>answer</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":[{"text":"old"}]},{"role":"user","content":"again"}]})"),
      "<assistant>old</turn><user>again</turn><assistant>answer</turn>");
}

TEST_F(CompletionTest, HistoricalReplacementsLeaveConstructedAssistantRaw) {
  constexpr std::string_view source =
      "{% macro clean(t) %}{% if t is string %}"
      "{{ t|replace('x','')|replace('\\x00','')|replace('<A>','&lt;A>') }}"
      "{% else %}{{ t }}{% endif %}{% endmacro %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>'+m.content+'</turn>' }}{% else %}"
      "{{ '<user>'+clean(m.content)+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  const auto answer = std::string("x<A>") + '\0' + u8"é";
  Prepare(source, answer);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"x<A>\u0000é"}]})"),
            std::string(u8"<user>&lt;A>é</turn><assistant>") + answer +
                "</turn>");
}

TEST_F(CompletionTest, SourceTrimDeterminesCanonicalAndRejectsCandidate) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' + (m.content | trim) + '</turn>' }}"
      "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, " Hello ", "", "", 0);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant>Hello</turn>");
}

TEST_F(CompletionTest, InertLastConditionsPreserveCompletionCandidate) {
  const std::vector<std::string> sources = {
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if loop.last %}{% set unused = 1 %}{% endif %}"
      "{{ '<assistant>' + m.content + '</turn>' }}"
      "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}",
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if loop.last %}{{ '<assistant>' + m.content + '</turn>' }}"
      "{% else %}{{ '<assistant>' + m.content + '</turn>' }}{% endif %}"
      "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}"};
  for (const auto &source : sources) {
    SCOPED_TRACE(source);
    Prepare(source, "Hello");
    EXPECT_EQ(
        Render(R"({"messages":[{"role":"assistant","content":"Prior"}]})"),
        "<assistant>Prior</turn><assistant>Hello</turn>");
  }
}

TEST(CompletionFactsTest, ReflowDropsOnlyBoundedLiteralTreesAndUnusedPureSets) {
  const std::string source = "{% set unused='REFLOW_DEAD_BINDING' %}"
                             "{{ 'REFLOW_LITERAL_' + ('CONCAT' ~ '_ONLY') }}"
                             "{{ checked + 'REFLOW_CHECKED_UNKNOWN' }}" +
                             std::string(kPlain);
  TextFormatAnalysis analysis;
  TextTurnControls turn;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "discarded.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_TRUE(EmitTextTurnControls(source, "discarded.jinja", analysis, {},
                                   &turn, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(turn.renderer.source.find(Hex("REFLOW_DEAD_BINDING")),
            std::string::npos);
  EXPECT_EQ(turn.renderer.source.find(Hex("REFLOW_LITERAL_")),
            std::string::npos);
  EXPECT_NE(turn.renderer.source.find(Hex("REFLOW_CHECKED_UNKNOWN")),
            std::string::npos);
}

TEST_F(CompletionTest,
       ReflowStandaloneRetainsConditionalErrorsAndUnknownExtents) {
  const std::string source =
      "{{ 'safe' + 'discarded' }}{% if fail %}{{ raise_exception('discard-only failure') }}{% endif %}"
      "{{ checked + '!' }}" +
      std::string(kPlain);
  ASSERT_NO_FATAL_FAILURE(PrepareReflow(source));
  ASSERT_NE(prepared_, nullptr);
  const std::string valid =
      R"({"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":false,"checked":"ok","fail":false})";
  EXPECT_EQ(Render(valid), "0");
  for (
      const std::string bad :
      {R"({"messages":[],"add_generation_prompt":false,"checked":"ok","fail":true})",
       R"({"messages":[],"add_generation_prompt":false,"checked":null,"fail":false})",
       R"({"messages":[],"add_generation_prompt":false,"fail":false})", "[]"}) {
    std::string output = "sentinel", error;
    EXPECT_FALSE(prepared_->Render(bad, &output, &error));
    EXPECT_EQ(output, "sentinel");
  }
  EXPECT_EQ(Render(valid), "0");
}

TEST_F(CompletionTest, LoopGenerationAndTerminalWhitespaceKeepExactReflow) {
  constexpr std::string_view source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if not loop.last %}{{ '<assistant>' + m.content + '</turn>' + '\n' }}"
      "{% else %}{{ '<assistant>' + m.content + '</turn>' }}{% endif %}"
      "{% else %}{{ '<user>' + m.content + '</turn>' }}{% endif %}"
      "{% if loop.last and add_generation_prompt %}{{ '<assistant>' }}"
      "{% endif %}{% endfor %}";
  ASSERT_NO_FATAL_FAILURE(PrepareReflow(source));
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true})"),
      "0");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"Prior"}],"add_generation_prompt":false})"),
      "8");
}

TEST_F(CompletionTest, InlineLiteralSuffixKeepsExactReflow) {
  constexpr std::string_view source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' + m.content + ('' if loop.last and continue_final_message else '</turn>') }}"
      "{% else %}{{ '<user>' + m.content + '</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  ASSERT_NO_FATAL_FAILURE(PrepareReflow(source));
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"Prior"}],"add_generation_prompt":false,"continue_final_message":true})"),
      "8");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"Prior"}],"add_generation_prompt":false,"continue_final_message":false})"),
      "0");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Prior"}],"add_generation_prompt":false,"continue_final_message":true})"),
      "0");
}

TEST_F(CompletionTest, LoopGenerationPreservesThePriorMessageTrailingBytes) {
  constexpr std::string_view source =
      "{% for m in messages %}"
      "{{ '<' + m.role + '>' + m.content + '</turn>' }}"
      "{% if loop.last and add_generation_prompt %}{{ '<assistant>' }}"
      "{% endif %} \n{% endfor %}";
  ASSERT_NO_FATAL_FAILURE(Prepare(source, "Hello", "", "", 0));
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn> \n<assistant>Hello</turn> \n");
}

TEST_F(CompletionTest, ReflowBranchOnlyDefinitionsKeepMissingInputFailureLazy) {
  const std::string source =
      "{% if flag %}{% set word='defined' %}{% endif %}{{ word + '!' }}" +
      std::string(kPlain);
  ASSERT_NO_FATAL_FAILURE(PrepareReflow(source));
  EXPECT_EQ(
      Render(R"({"messages":[],"add_generation_prompt":false,"flag":true})"),
      "0");
  std::string output = "sentinel", error;
  EXPECT_FALSE(prepared_->Render(
      R"({"messages":[],"add_generation_prompt":false,"flag":false})", &output,
      &error));
  EXPECT_EQ(output, "sentinel");
  EXPECT_EQ(
      Render(R"({"messages":[],"add_generation_prompt":false,"flag":true})"),
      "0");
}

TEST_F(CompletionTest, ReflowKeepsLoopCarriedStateBranchJoinsAndMacroDefaults) {
  const std::string source =
      "{% set ns=namespace(n=0) %}{% set prefix='ok' %}"
      "{% macro bump() %}{% set ns.n=ns.n+1 %}{{ ns.n }}{% endmacro %}"
      "{% macro leaf(x=bump()) %}{{ x }}{% endmacro %}"
      "{% macro transitive() %}{{ leaf() }}{% endmacro %}"
      "{% for value in [0,1] %}{% if value %}{% set local='second' %}"
      "{% else %}{% set local='first' %}{% endif %}"
      "{{ transitive() }}{% if ns.n==2 and local!='second' %}"
      "{{ raise_exception('branch join lost') }}{% endif %}{% endfor %}"
      "{% if ns.n!=2 %}{{ raise_exception('loop carried macro state lost') }}{% endif %}"
      "{{ prefix }}" +
      std::string(kPlain);
  ASSERT_NO_FATAL_FAILURE(PrepareReflow(source));
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":false})"),
      "0");
}

TEST_F(CompletionTest, ReflowSnapshotPreservesOutputMacroEffects) {
  const std::string source =
      "{% set ns = namespace(ok=false) %}"
      "{% macro ready() %}{% set ns.ok = true %}{% endmacro %}"
      "{{ ready() }}{% if not ns.ok %}{{ raise_exception('lost effect') }}"
      "{% endif %}" +
      std::string(kPlain);
  Prepare(source, "Hello");
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant>Hello</turn>");
}

TEST_F(CompletionTest, AppendRoleValidationDoesNotRejectValidLiveHistory) {
  constexpr std::string_view role_error =
      "Conversation roles must alternate user/assistant/user/assistant/...";
  const std::string source =
      "{% for m in messages %}"
      "{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}"
      "{{ raise_exception('" +
      std::string(role_error) +
      "') }}{% endif %}"
      "{% if m.role == 'assistant' %}"
      "{{ '<assistant>' + m.content + '</turn>' }}"
      "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "Hello");
  ASSERT_NE(prepared_, nullptr);
  GeneratedTemplate original;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, "roles.jinja", &original, &diagnostic))
      << diagnostic.message;
  std::unique_ptr<PreparedTemplate> live;
  std::string error;
  const auto root = (std::filesystem::path(Required("TEST_SRCDIR")) /
                     Required("TEST_WORKSPACE"))
                        .string();
  ASSERT_TRUE(PreparedTemplate::Prepare(original, root, Required("TEST_TMPDIR"),
                                        bytecode_, &live, &error))
      << error;
  const std::vector<std::pair<std::string, std::string>> invalid_appends = {
      {R"({"messages":[],"add_generation_prompt":true})", "<assistant>"},
      {R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Prior"}],"add_generation_prompt":true})",
       "<user>Hi</turn><assistant>Prior</turn><assistant>"}};
  for (const auto &[request, expected_live] : invalid_appends) {
    SCOPED_TRACE(request);
    std::string actual;
    ASSERT_TRUE(live->Render(request, &actual, &error)) << error;
    EXPECT_EQ(actual, expected_live);
    actual = "preserved";
    EXPECT_FALSE(prepared_->Render(request, &actual, &error));
    EXPECT_EQ(actual, "preserved");
    EXPECT_NE(error.find(role_error), std::string::npos) << error;
  }
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant>Hello</turn>");
}

TEST(CompletionFactsTest, UnsupportedLastSensitiveRewritesFailAtTurnExport) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"{% set final = loop.last %}{% if final %}"
       "{{ '<assistant>' + m.content + '</turn>' }}{% else %}"
       "{{ '<assistant>OLD' + m.content + '</turn>' }}{% endif %}",
       "a401 completion cannot qualify this source history rewrite"},
      {"{{ '<assistant>' + ('NEW' if loop.last else 'OLD') + m.content + "
       "'</turn>' }}",
       "a401 completion cannot qualify a last-sensitive emitted expression"},
      {"{{ '<assistant>' }}{% if loop.last %}"
       "{% if enable_thinking | default(false) %}{{ '<think>' }}"
       "{{ m.reasoning_content | default('') }}{{ '</think>' }}{% endif %}"
       "{{ m.content }}{% else %}{{ m.content }}{% endif %}{{ '</turn>' }}",
       "a401 completion cannot qualify this source history rewrite"}};
  for (const auto &[assistant, expected_diagnostic] : cases) {
    const std::string source =
        "{% for m in messages %}{% if m.role == 'assistant' %}" + assistant +
        "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    SCOPED_TRACE(source);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        AnalyzeTextFormat(source, "history.jinja", {}, &analysis, &diagnostic))
        << diagnostic.message;
    TextTurnControls turn;
    turn.renderer.source = "preserved";
    EXPECT_FALSE(EmitTextTurnControls(source, "history.jinja", analysis, {},
                                      &turn, &diagnostic));
    EXPECT_NE(diagnostic.message.find(expected_diagnostic), std::string::npos)
        << diagnostic.message;
    EXPECT_EQ(diagnostic.source_name, "history.jinja");
    EXPECT_EQ(turn.renderer.source, "preserved");
    // With canonical reuse disabled the reflow snapshot has no consumer.
    // Current-turn/source validation remains part of this generated product.
    EXPECT_TRUE(EmitTextTurnControls(source, "history.jinja", analysis, {},
                                     &turn, &diagnostic, false))
        << diagnostic.message;
  }
}

TEST_F(CompletionTest, OriginalKwargsSelectBothLiveAndCompletedBranches) {
  constexpr std::string_view source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if custom_style | default(false) %}"
      "{{ '<assistant>styled:' + m.content + '</turn>' }}"
      "{% else %}{{ '<assistant>' + m.content + '</turn>' }}{% endif %}"
      "{% else %}{{ '<' + m.role + '>' + m.content + '</turn>' }}{% endif %}"
      "{% endfor %}{% if add_generation_prompt %}"
      "{% if custom_style | default(false) %}{{ '<assistant>styled:' }}"
      "{% else %}{{ '<assistant>' }}{% endif %}{% endif %}";
  Prepare(source, "Hello");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"}],"model_options":{"custom_style":true,"add_generation_prompt":true}})"),
      "<user>Hi</turn><assistant>styled:Hello</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"}],"custom_style":false})"),
      "<user>Hi</turn><assistant>Hello</turn>");
}

TEST_F(CompletionTest, RawResponseAndReasoningMustMatchFiniteCandidateRule) {
  ASSERT_NO_FATAL_FAILURE(PrepareReplay(kPlain));
  EXPECT_EQ(RenderReplay(R"({"messages":[]})", "Hello", "", "", 0,
                         "different raw output"),
            "<assistant>Hello</turn>");
  EXPECT_EQ(RenderReplay(R"({"messages":[]})", "Hello", "thought", "", 0),
            "<assistant>Hello</turn>");
}

TEST_F(CompletionTest, CanonicalReasoningFallbackPreservesHistoricalAliases) {
  for (const char *fallback : {
           "m.reasoning_content",
           "m.reasoning or m.reasoning_content",
           "m.thinking or m.reasoning or m.reasoning_content",
       }) {
    SCOPED_TRACE(fallback);
    const std::string source =
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{{ '<assistant>' }}{% set r=" +
        std::string(fallback) +
        " %}{% set r=r if r is string else '' %}"
        "{% if r %}{{ '<think>'+r+'</think>' }}{% endif %}"
        "{{ m.content+'</turn>' }}{% else %}"
        "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    // Prepare invokes actual emitted turn_environment; its reasoning argument
    // creates only reasoning_content, rather than a hand-built all-alias
    // object.
    ASSERT_NO_FATAL_FAILURE(PrepareReplay(source));
    EXPECT_EQ(RenderReplay(R"({"messages":[{"role":"user","content":"Hi"}]})",
                           "A", "R", "", 0),
              "<user>Hi</turn><assistant><think>R</think>A</turn>");
    const std::string old_reason =
        std::string(fallback) == "m.reasoning_content"                  ? "R"
        : std::string(fallback) == "m.reasoning or m.reasoning_content" ? "Q"
                                                                        : "T";
    EXPECT_EQ(
        RenderReplay(
            R"({"messages":[{"role":"assistant","content":"old","thinking":"T","reasoning":"Q","reasoning_content":"R"},{"role":"user","content":"Hi"}]})",
            "A", "R", "", 0),
        "<assistant><think>" + old_reason +
            "</think>old</turn><user>Hi</turn><assistant><think>R</think>A</turn>");
    EXPECT_EQ(
        RenderReplay(R"({"messages":[{"role":"user","content":"Hi"}]})", "A"),
        "<user>Hi</turn><assistant>A</turn>");
  }
}

TEST_F(CompletionTest, CanonicalRecordOmitsNoncanonicalReasoningFields) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% if m.thinking is defined or m.reasoning is defined %}"
      "{{ raise_exception('noncanonical reasoning fields constructed') }}"
      "{% endif %}{{ '<assistant>' }}"
      "{% set r=m.thinking or m.reasoning or m.reasoning_content %}"
      "{% if r %}{{ '<think>'+r+'</think>' }}{% endif %}"
      "{{ m.content+'</turn>' }}{% else %}"
      "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "A", "R", "", 0);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant><think>R</think>A</turn>");
}

TEST_F(CompletionTest, CanonicalReasoningMacroRetainsActualMessageArgument) {
  const std::string source =
      "{% macro show(record) %}"
      "{% set r=record.thinking or record.reasoning or record.reasoning_content %}"
      "{% if r is string and r %}{{ '<think>'+r+'</think>' }}{% endif %}"
      "{{ record.content }}{% endmacro %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>'+show(m)+'</turn>' }}{% else %}"
      "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "A", "R", "", 0);
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"old","thinking":"T","reasoning":"Q","reasoning_content":"R"},{"role":"user","content":"Hi"}]})"),
      "<assistant><think>T</think>old</turn><user>Hi</turn><assistant><think>R</think>A</turn>");
}

TEST_F(CompletionTest, MissingReasoningGetIsDefinedNoneAndDotIsUndefined) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' }}"
      "{% if m.thinking is defined or m.reasoning is defined %}"
      "{{ raise_exception('missing dot was defined') }}{% endif %}"
      "{% if m.get('thinking') is undefined or m.get('reasoning') is undefined %}"
      "{{ raise_exception('missing get was undefined') }}{% endif %}"
      "{% if m.get('thinking') is not none or m.get('reasoning') is not none %}"
      "{{ raise_exception('missing get was not None') }}{% endif %}"
      "{{ m.content+'</turn>' }}{% else %}"
      "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "A", "R", "", 0);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant>A</turn>");
}

TEST_F(CompletionTest, TargetNamespaceKeepsHistoryAndLiteralUpdates) {
  struct Case {
    const char *middle;
    const char *history;
    const char *current;
  };
  for (const auto &test :
       {Case{"{% for k in range(loop.index0+1,messages|length) %}"
             "{% set local.value='follow' %}{% endfor %}",
             "follow", "end"},
        Case{"{% set local.value='changed' %}", "changed", "changed"},
        Case{"{% for k in range(loop.index0+1,messages|length) %}"
             "{% else %}{% set local.value='changed' %}{% endfor %}",
             "end", "changed"}}) {
    const std::string source =
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{{ '<assistant>'+m.content }}{% set local=namespace(value='end',flag=false) %}" +
        std::string(test.middle) +
        "{% if local.flag %}{{ raise_exception('wrong default') }}{% endif %}"
        "{{ '['+local.value+']</turn>' }}{% else %}"
        "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    Prepare(source, "A", "", "", 0);
    ASSERT_NE(prepared_, nullptr);
    EXPECT_EQ(
        Render(
            R"({"messages":[{"role":"assistant","content":"old"},{"role":"user","content":"Hi"}]})"),
        "<assistant>old[" + std::string(test.history) +
            "]</turn><user>Hi</turn><assistant>A[" + test.current + "]</turn>");
  }
}

TEST_F(CompletionTest, TargetTailSliceKeepsHistoryAndLoopElseEffects) {
  for (bool use_else : {false, true}) {
    const std::string middle =
        use_else ? "{% for later in messages[loop.index:] %}{% else %}"
                   "{% set local.value='empty' %}{% endfor %}"
                 : "{% for later in messages[loop.index:] %}"
                   "{% set local.value='history' %}{% endfor %}";
    const std::string source =
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{{ '<assistant>'+m.content }}{% set local=namespace(value='end') %}" +
        middle +
        "{{ '['+local.value+']</turn>' }}{% else %}"
        "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    Prepare(source, "A", "", "", 0);
    ASSERT_NE(prepared_, nullptr);
    EXPECT_EQ(
        Render(
            R"({"messages":[{"role":"assistant","content":"old"},{"role":"user","content":"Hi"}]})"),
        std::string("<assistant>old[") + (use_else ? "end" : "history") +
            "]</turn><user>Hi</turn><assistant>A[" +
            (use_else ? "empty" : "end") + "]</turn>");
  }
}

TEST_F(CompletionTest, IndexedHistoricalRoleScanPreservesOriginalHistory) {
  const std::string source =
      "{% set records=messages %}{% set scan=namespace(position=-1) %}"
      "{% macro pure(n) %}{% if n %}{{ pure(n-1) }}{% endif %}{% endmacro %}"
      "{% set ignored=pure(2) %}"
      "{% for i in range(records|length) %}{% if records[i].role == 'user' %}"
      "{% set scan.position=i %}{% endif %}{% endfor %}"
      "{% for m in records %}{% if m.role == 'assistant' %}{{ '<assistant>' }}"
      "{% if m.reasoning_content and loop.index0 > scan.position %}"
      "{{ '<think>'+m.reasoning_content+'</think>' }}{% endif %}"
      "{{ m.content+'</turn>' }}{% else %}{{ '<'+m.role+'>'+m.content+'</turn>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "A", "R", "", 0);
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"first"},{"role":"assistant","content":"old","reasoning_content":"hidden"},{"role":"user","content":"Hi"}]})"),
      "<user>first</turn><assistant>old</turn><user>Hi</turn><assistant><think>R</think>A</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"old","reasoning_content":"visible"}]})"),
      "<assistant><think>visible</think>old</turn><assistant><think>R</think>A</turn>");
}

TEST_F(CompletionTest, PrivateStringMacroUsesOriginalForwardExecution) {
  const std::string source =
      "{% macro clean(text) %}{% set state=namespace(value='') %}"
      "{% for piece in text.split('|') %}"
      "{% set state.value=state.value+piece %}{% endfor %}"
      "{{ state.value|trim }}{% endmacro %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' }}{% if m.content is string %}"
      "{% set cleaned=clean(m.content) %}{{ cleaned }}"
      "{% else %}{% for piece in m.content %}{{ piece }}{% endfor %}{% endif %}"
      "{{ '</turn>' }}{% else %}{{ '<'+m.role+'>'+m.content+'</turn>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  for (const auto &[raw, canonical] :
       {std::pair<std::string, std::string>{" A|B ", "AB"}, {"||", ""}}) {
    Prepare(source, raw, "", "", 0);
    ASSERT_NE(prepared_, nullptr);
    EXPECT_EQ(
        Render(
            R"({"messages":[{"role":"assistant","content":" o|ld "},{"role":"user","content":"Hi"}]})"),
        "<assistant>old</turn><user>Hi</turn><assistant>" + canonical +
            "</turn>");
  }
}

TEST_F(CompletionTest, GeneratedOptionalFieldsKeepHistoryAndGetSemantics) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>' }}{% if m.auxiliary_data is defined %}"
      "{{ m['auxiliary_data'] }}{% else %}"
      "{% if m.get('auxiliary_data') is undefined or "
      "m.get('auxiliary_data') is not none %}"
      "{{ raise_exception('missing get was not defined None') }}{% endif %}"
      "{% endif %}{{ m.content+'</turn>' }}{% else %}"
      "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "A", "R", "", 0);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant>A</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"old","auxiliary_data":"kept"},{"role":"user","content":"Hi"}]})"),
      "<assistant>keptold</turn><user>Hi</turn><assistant>A</turn>");
}

TEST_F(CompletionTest, GeneratedFunctionFallbackDoesNotEraseHistoricalFields) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}{{ '<assistant>'+m.content }}"
      "{% if m.tool_calls %}{% for c in m.tool_calls %}"
      "{{ c.function.content_type if c.function.content_type is defined else 'json' }}"
      "{{ '<call>{\"name\":' }}{{ c.function.name|tojson }}"
      "{{ ',\"arguments\":' }}{{ c.function.arguments|tojson }}{{ '}</call>' }}"
      "{% endfor %}{% endif %}{{ '</turn>' }}{% else %}"
      "{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  const std::string calls =
      R"(json<call>{"name":"lookup","arguments":"{}"}</call>)";
  Prepare(source, "A", "", calls, 0);
  ASSERT_NE(prepared_, nullptr);
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"old","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{}","content_type":"custom"}}]},{"role":"user","content":"Hi"}]})"),
      "<assistant>oldcustom<call>{\"name\":\"lookup\",\"arguments\":\"{}\"}</call></turn><user>Hi</turn><assistant>A" +
          calls + "</turn>");
}

TEST_F(CompletionTest, LiteralTargetFieldSelectsToolHandoffAfterHistory) {
  const std::string source =
      "{% set phase=namespace(kind=none) %}"
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{% set phase.kind=none %}{{ '<assistant>' }}"
      "{% if m.content is string %}{{ m.content }}{% endif %}"
      "{% if m.tool_calls %}{% for c in m.tool_calls %}"
      "{{ '<call>{\"name\":' }}{{ c.function.name|tojson }}"
      "{{ ',\"arguments\":' }}{{ c.function.arguments|tojson }}{{ '}</call>' }}"
      "{% endfor %}{% set phase.kind='pending' %}{% endif %}"
      "{% if phase.kind=='pending' %}{{ '<wait>' }}"
      "{% else %}{{ '</turn>' }}{% endif %}"
      "{% else %}{{ '<'+m.role+'>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  for (bool tools : {false, true}) {
    const std::string calls =
        tools ? R"(<call>{"name":"lookup","arguments":"{}"}</call>)" : "";
    Prepare(source, "A", "", calls, tools ? 0 : 1);
    ASSERT_NE(prepared_, nullptr);
    EXPECT_EQ(
        Render(
            R"({"messages":[{"role":"assistant","content":"old"},{"role":"user","content":"Hi"}]})"),
        "<assistant>old</turn><user>Hi</turn><assistant>A" + calls +
            (tools ? "<wait>" : "</turn>"));
  }
}

TEST_F(CompletionTest, EmptyFutureRangeKeepsForElseAndHistoricalScans) {
  const std::string source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<assistant>'+m.content }}"
      "{% for k in range(loop.index0 + 1, messages|length) %}"
      "{{ '['+messages[k].role+']' }}{% else %}{{ '[end]' }}{% endfor %}"
      "{{ '</turn>' }}{% else %}{{ '<'+m.role+'>'+m.content+'</turn>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "A", "", "", 0);
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"old"},{"role":"user","content":"Hi"}]})"),
      "<assistant>old[user]</turn><user>Hi</turn><assistant>A[end]</turn>");
}

TEST_F(CompletionTest,
       CompactOriginalUsesCanonicalReasonAndHistoricalPrecedence) {
  const auto path =
      std::filesystem::path(Required("TEST_SRCDIR")) /
      Required("TEST_WORKSPACE") /
      "lib/text/testing/fixtures/chat_templates/compact_chatml/f45005c5.jinja";
  std::ifstream input(path);
  ASSERT_TRUE(input);
  const std::string source(std::istreambuf_iterator<char>(input), {});
  PrepareEnvironment(source, "A", "R", "", 0);
  const auto actual = Render(
      R"({"messages":[{"role":"assistant","content":"old","thinking":"T","reasoning":"Q","reasoning_content":"historical-R"},{"role":"user","content":"Hi"}],"preserve_thinking":true,"add_generation_prompt":true})");
  EXPECT_NE(actual.find("<think>T</think>old"), std::string::npos);
  const std::string tail =
      "<|im_start|>assistant\n<think>R</think>A<|im_end|>\n";
  ASSERT_GE(actual.size(), tail.size());
  EXPECT_EQ(actual.substr(actual.size() - tail.size()), tail);
  EXPECT_EQ(actual.find("<think>Q</think>"), std::string::npos);
  EXPECT_EQ(actual.find("<think>historical-R</think>"), std::string::npos);
}

TEST_F(CompletionTest, ToolCompletionUsesOrdinaryWireStringProjection) {
  // Generated tool-only content is canonical NULL; this source prints it as
  // Jinja's "None". Original history keeps its existing request projection.
  Prepare(kTools, "", "",
          R"(<call>{"name":"lookup","arguments":"{\"n\":1.2500e+02}"}</call>)",
          0);
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})"),
      "<user>Hi</turn><assistant>None<call>{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":1.2500e+02}\"}</call></turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"request-assigned-7","type":"function","function":{"name":"lookup","arguments":"{\"n\":1.2500e+02}"}}]},{"role":"tool","tool_call_id":"request-assigned-7","content":"found"}]})"),
      "<assistant><call>{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":1.2500e+02}\"}</call></turn><tool>found</turn><assistant>None<call>{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":1.2500e+02}\"}</call></turn>");
}

TEST_F(CompletionTest, GuardedCallLengthObservesPresenceNotCardinality) {
  std::string source(kTools);
  const std::string guard = "{% if m.tool_calls %}";
  source.replace(source.find(guard), guard.size(),
                 "{% if m.tool_calls is defined and m.tool_calls is iterable "
                 "and m.tool_calls|length > 0 %}");
  constexpr std::string_view arguments = u8R"({"value":"café"})";
  Prepare(source, arguments, "", "", 0, true);
  const auto first = Render("{}");
  ASSERT_FALSE(first.empty());
  Prepare(source, arguments, "", "", 0, true, "", false, 1);
  const auto second = Render("{}");
  ASSERT_FALSE(second.empty());
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})";
  ASSERT_NO_FATAL_FAILURE(PrepareReplay(source));
  for (const auto &calls : {std::string(), first, first + second}) {
    SCOPED_TRACE(calls);
    for (const auto *content : {"", "answer"}) {
      SCOPED_TRACE(content);
      // Available tool definitions do not prevent reuse of an exact plain
      // reply.
      EXPECT_EQ(
          RenderReplay(request, content, "", calls, calls.empty() ? 1 : 0),
          std::string("<user>Hi</turn><assistant>") +
              (*content || calls.empty() ? content : "None") + calls +
              "</turn>");
    }
  }
}

TEST(CompletionFactsTest, MalformedCallTestsFailBeforeCompletionFolding) {
  for (const char *test : {"iterable", "mapping", "defined"}) {
    SCOPED_TRACE(test);
    GeneratedTemplate generated{"preserved", "preserved", {}};
    Diagnostic diagnostic;
    EXPECT_FALSE(
        CompileTemplate(std::string("{{ calls is ") + test + "(true) }}",
                        "malformed-call-test.jinja", &generated, &diagnostic));
    EXPECT_EQ(generated.source, "preserved");
    EXPECT_NE(diagnostic.message.find("does not accept arguments"),
              std::string::npos);
  }
}

TEST(CompletionFactsTest, PresenceAdmissionDoesNotExposeCallCounts) {
  const std::string guard = "{% if m.tool_calls %}";
  for (const auto *condition :
       {"m.tool_calls|length == 1", "m.tool_calls|length > 1",
        "(m.tool_calls|length) + 1 > 0",
        "m.tool_calls|default([])|length > 0"}) {
    SCOPED_TRACE(condition);
    std::string source(kTools);
    source.replace(source.find(guard), guard.size(),
                   std::string("{% if ") + condition + " %}");
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "count-sensitive.jinja", {},
                                  &analysis, &diagnostic))
        << diagnostic.message;
    TextTurnControls turn;
    turn.renderer.source = "preserved";
    EXPECT_FALSE(EmitTextTurnControls(source, "count-sensitive.jinja", analysis,
                                      {}, &turn, &diagnostic));
    EXPECT_NE(diagnostic.message.find("not call-list count"), std::string::npos)
        << diagnostic.message;
    EXPECT_EQ(turn.renderer.source, "preserved");
  }
}

// Golden bytes from Jinja2 3.1.6 with trim_blocks and lstrip_blocks.
TEST_F(CompletionTest, HistoryCarriedCallFlagMatchesJinja2) {
  constexpr std::string_view source =
      R"JINJA({% set flags = namespace(sent=false) %}{% for m in messages %}
{%- if m.role == 'assistant' and m.content is none %}
{%- for call in m.tool_calls %}
{%- if not flags.sent %}{{ '<assistant><calls><call>' + call.type + ':' + call.function.name + '\n```json\n' + call.function.arguments + '\n```</call>' }}{% set flags.sent = true %}
{%- else %}{{ '\n<call>' + call.type + ':' + call.function.name + '\n```json\n' + call.function.arguments + '\n```</call></calls></turn>' }}{% endif %}
{%- endfor %}
{%- elif m.role == 'assistant' %}{{ '<assistant>' + m.content + '</turn>' }}
{%- else %}{{ '<user>' + m.content + '</turn>' }}{% endif %}
{%- endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %})JINJA";
  struct Golden {
    const char *request;
    const char *prompt;
    std::array<const char *, 3> completion;
  };
  constexpr Golden cases[] = {
      {R"JSON({"messages":[{"role":"user","content":"Next"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})JSON",
       "<user>Next</turn><assistant>",
       {
           "<user>Next</turn><assistant>answer</turn>",
           "<user>Next</turn><assistant><calls><call>function:lookup\n"
           "```json\n"
           "{}\n"
           "```</call>",
           "<user>Next</turn><assistant><calls><call>function:lookup\n"
           "```json\n"
           "{}\n"
           "```</call>\n"
           "<call>function:lookup\n"
           "```json\n"
           "{}\n"
           "```</call></calls></turn>",
       }},
      {R"JSON({"messages":[{"role":"user","content":"First"},{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{\"x\":1}"}}]},{"role":"user","content":"Next"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})JSON",
       "<user>First</turn><assistant><calls><call>function:lookup\n"
       "```json\n"
       "{\"x\":1}\n"
       "```</call><user>Next</turn><assistant>",
       {
           "<user>First</turn><assistant><calls><call>function:lookup\n"
           "```json\n"
           "{\"x\":1}\n"
           "```</call><user>Next</turn><assistant>answer</turn>",
           "<user>First</turn><assistant><calls><call>function:lookup\n"
           "```json\n"
           "{\"x\":1}\n"
           "```</call><user>Next</turn>\n"
           "<call>function:lookup\n"
           "```json\n"
           "{}\n"
           "```</call></calls></turn>",
           "<user>First</turn><assistant><calls><call>function:lookup\n"
           "```json\n"
           "{\"x\":1}\n"
           "```</call><user>Next</turn>\n"
           "<call>function:lookup\n"
           "```json\n"
           "{}\n"
           "```</call></calls></turn>\n"
           "<call>function:lookup\n"
           "```json\n"
           "{}\n"
           "```</call></calls></turn>",
       }},
  };
  for (bool bytecode : {false, true}) {
    bytecode_ = bytecode;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    ASSERT_NO_FATAL_FAILURE(PrepareLive(source));
    for (const auto &golden : cases)
      EXPECT_EQ(Render(golden.request), golden.prompt);
    for (int calls = 0; calls <= 2; ++calls) {
      SCOPED_TRACE(calls);
      ASSERT_NO_FATAL_FAILURE(Prepare(source, calls ? "" : "answer", "", "{}",
                                      0, false, "different response", false, 0,
                                      calls));
      for (const auto &golden : cases)
        EXPECT_EQ(Render(golden.request), golden.completion[calls]);
    }
  }
}

TEST_F(CompletionTest, MiniMaxStockNativeToolFormatterMatchesJinja2) {
  const auto root = std::filesystem::path(Required("TEST_SRCDIR")) /
                    Required("TEST_WORKSPACE");
  std::ifstream stream(
      root / "lib/text/testing/fixtures/chat_templates/minimax/44ec5484.jinja");
  ASSERT_TRUE(stream);
  std::string line;
  for (int i = 0; i < 2; ++i)
    ASSERT_TRUE(std::getline(stream, line));
  const std::string source((std::istreambuf_iterator<char>(stream)), {});
  constexpr std::string_view args =
      R"({"city":"Paris","days":[1,2],"days_only":true})";
  constexpr std::string_view expected =
      "<invoke name=\"lookup\">\n"
      "<parameter name=\"city\">Paris</parameter>\n"
      "<parameter name=\"days\">[1, 2]</parameter>\n"
      "<parameter name=\"days_only\">true</parameter>\n</invoke>\n";
  for (bool bytecode : {false, true}) {
    bytecode_ = bytecode;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    ASSERT_NO_FATAL_FAILURE(Prepare(source, args, "", "", 0, true));
    EXPECT_EQ(Render("{}"), expected);
  }
}

TEST_F(CompletionTest, CanonicalToolOnlyContentReachesSourceNullLoopFailure) {
  std::string source(kTools);
  const auto content = source.find("{{ m.content }}");
  ASSERT_NE(content, std::string::npos);
  source.replace(
      content, std::string("{{ m.content }}").size(),
      "{% if m.content is string %}{{ m.content }}{% else %}"
      "{% for piece in m.content %}{{ piece.text }}{% endfor %}{% endif %}");
  // Obtain actual source-formatted bytes through the existing render_tool
  // wrapper, then pass that same fragment to the real complete_text hook.
  ASSERT_NO_FATAL_FAILURE(Prepare(source, "{}", "", "", 0, true));
  const auto calls = Render("{}");
  ASSERT_FALSE(calls.empty());
  ASSERT_NO_FATAL_FAILURE(PrepareReplay(source));
  constexpr std::string_view request =
      R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})";
  for (const char *reasoning : {"", "thought"}) {
    SCOPED_TRACE(reasoning);
    ASSERT_NE(prepared_, nullptr);
    std::string actual = "preserved", error;
    EXPECT_FALSE(Replay(request, "", reasoning, calls, 0, "", &actual, &error));
    EXPECT_EQ(actual, "preserved");
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(RenderReplay(request, "answer", reasoning, calls, 0),
              "<user>Hi</turn><assistant>answer" + calls + "</turn>");
  }
  // Empty content without generated calls is STRING. An explicit historical
  // empty STRING remains its original representation even while calls follow.
  EXPECT_EQ(RenderReplay(R"({"messages":[{"role":"user","content":"Hi"}]})", "",
                         "", "", 0, "different raw response"),
            "<user>Hi</turn><assistant></turn>");
  EXPECT_EQ(
      RenderReplay(
          R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]})",
          "answer", "", calls, 0),
      "<assistant>" + calls + "</turn><user>Hi</turn><assistant>answer" +
          calls + "</turn>");
}

TEST_F(CompletionTest,
       BareHistoryFormatterKeepsSharedFramingAndContentClosure) {
  const std::string source(kBareHistory);
  // The retained singleton formatter removes the source's shared frame (!),
  // while ordinary assistant completion owns its complete content closure.
  for (const auto &[arguments, expected] :
       std::vector<std::pair<std::string_view, std::string_view>>{
           {"{}", R"({"name":"lookup","arguments":{}}T)"},
           {R"({"a":"x"})", R"({"name":"lookup","arguments":{"a":"x"}}T)"},
           {R"({"a":"x","b":"y"})",
            R"({"name":"lookup","arguments":{"a":"x","b":"y"}}T)"}}) {
    SCOPED_TRACE(arguments);
    Prepare(source, arguments, "", "", 0, true);
    EXPECT_EQ(Render("{}"), expected);
  }
  std::string value_alias(source);
  const std::string last_test = "{% if not loop.last %}";
  const auto alias_at = value_alias.find(last_test);
  ASSERT_NE(alias_at, std::string::npos);
  value_alias.replace(alias_at, last_test.size(),
                      "{% set final_arg = loop.last %}{% if not final_arg %}");
  Prepare(value_alias, R"({"a":"x","b":"y"})", "", "", 0, true);
  EXPECT_EQ(Render("{}"),
            R"({"name":"lookup","arguments":{"a":"x","b":"y"}}T)");
  Prepare(source, "answer", "", "", 0);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>HiP!<assistant>answerP!");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"old","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"user","content":"Hi"}]})"),
      R"(<assistant>{"name":"lookup","arguments":"{}"}T!<user>HiP!<assistant>answerP!)");
}

TEST_F(CompletionTest, SingletonCallKeepsContentPrefixInCompletion) {
  const std::string source =
      "{% for m in messages %}{% if m.role=='assistant' %}{{ '<assistant>' }}"
      "{% if m.tool_calls %}"
      "{% if m.content and m.reasoning_content %}{{ raise_exception('conflicting analysis') }}{% endif %}"
      "{% if m.content %}{{ '[analysis]'+m.content+'[/analysis]' }}{% endif %}"
      "{% set c=m.tool_calls[0].function %}{{ '<call>{\"name\":' }}{{ c.name|tojson }}"
      "{{ ',\"arguments\":' }}{{ c.arguments|tojson }}{{ '}</call><wait>' }}"
      "{% else %}{{ m.content+'</turn>' }}{% endif %}"
      "{% else %}{{ '<user>'+m.content+'</turn>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  Prepare(source, "{}", "", "", 0, true);
  EXPECT_EQ(Render("{}"), R"("lookup","arguments":"{}"}</call><wait>)");
  Prepare(source, "{}", "", "", 0, true, "", false, 1);
  std::string preserved = "prior", error;
  ASSERT_NE(prepared_, nullptr);
  EXPECT_FALSE(prepared_->Render("{}", &preserved, &error));
  EXPECT_EQ(preserved, "prior");
  Prepare(source, "answer", "", "", 1);
  EXPECT_EQ(Render(R"({"messages":[{"role":"user","content":"Hi"}]})"),
            "<user>Hi</turn><assistant>answer</turn>");
  PrepareReplay(source);
  ASSERT_NE(prepared_, nullptr);
  // The fragment begins at the exact source name capture. Completion owns its
  // preceding literal and content-dependent analysis; neither is replayed.
  EXPECT_EQ(RenderReplay(R"({"messages":[{"role":"user","content":"Hi"}]})",
                         "Investigate", "",
                         R"("lookup","arguments":{}}</call><wait>)", 0),
            "<user>Hi</turn><assistant>[analysis]Investigate[/analysis]"
            R"(<call>{"name":"lookup","arguments":{}}</call><wait>)");
  const std::string rejected =
      "{\"request\":" +
      JsonQuote(R"({"messages":[{"role":"user","content":"Hi"}]})") +
      ",\"content\":\"X\",\"reasoning\":\"R\",\"calls\":" +
      JsonQuote(R"("lookup","arguments":{}}</call><wait>)") +
      ",\"response\":\"X\",\"expected_candidate\":\"0\"}";
  preserved = "prior";
  EXPECT_FALSE(prepared_->Render(rejected, &preserved, &error));
  EXPECT_EQ(preserved, "prior");
  EXPECT_NE(error.find("conflicting analysis"), std::string::npos) << error;
}

TEST(CompletionFactsTest, SingletonPrefixDeclinesUnsafeCallRegions) {
  for (
      const char *body :
      {"{{ c.name|tojson }}{{ m.content }}{{ c.arguments|tojson }}",
       "{% if 'x' in m.content %}{{ c.name|tojson }}{{ c.arguments|tojson }}{% endif %}",
       "{{ c.name|tojson }}{{ c.arguments|tojson }}{{ c.name|tojson }}",
       "{{ c.name|tojson }}{% if c.arguments %}{{ raise_exception('call error') }}{% endif %}{{ c.arguments|tojson }}"}) {
    const std::string source =
        "{% for m in messages %}{% if m.role=='assistant' %}{{ '<assistant>' }}"
        "{% if m.tool_calls %}{{ m.content }}{% set c=m.tool_calls[0].function %}" +
        std::string(body) +
        "{{ '<wait>' }}{% else %}{{ m.content+'</turn>' }}"
        "{% endif %}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
    TextFormatAnalysis analysis;
    TextTurnControls controls;
    Diagnostic diagnostic;
    const bool accepted =
        AnalyzeTextFormat(source, "unsafe-singleton.jinja", {}, &analysis,
                          &diagnostic) &&
        EmitTextTurnControls(source, "unsafe-singleton.jinja", analysis, {},
                             &controls, &diagnostic);
    EXPECT_FALSE(accepted) << source;
  }
}

TEST_F(CompletionTest, AbsentHookContextPreservesSourceAndRejectsPresence) {
  for (const auto *name : {"tool_context", "renamed_context"}) {
    SCOPED_TRACE(name);
    const auto source = ContextHistory(name);
    Prepare(source, "{}", "", "", 0, true);
    ASSERT_EQ(omitted_, std::vector<std::string>{name});
    EXPECT_EQ(Render("{}"), R"({"name":"lookup","arguments":{}}T)");

    Prepare(source, "answer", "", "", 0);
    const std::string history =
        R"({"role":"assistant","content":"old","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"user","content":"Hi","tool_context":["lookup"]})";
    const auto request =
        "{\"messages\":[" + history + "],\"unrelated_option\":true}";
    const std::string expected =
        R"(<assistant>{"name":"lookup","arguments":"{}"}T!<user>HiP!<assistant>answerP!)";
    EXPECT_EQ(Render(request), expected);
    for (const char *value :
         {"null", "false", "\"\"", "[]", "{}", "[\"lookup\"]"}) {
      for (int location : {0, 1, 2}) {
        const auto binding = "\"" + std::string(name) + "\":" + value;
        const auto supplied =
            "{\"messages\":[" + history + "]," +
            (location == 0 ? binding
             : location == 1
                 ? "\"model_options\":{" + binding + "}"
                 : binding + ",\"model_options\":{" + binding + "}") +
            "}";
        SCOPED_TRACE(supplied);
        std::string actual = "preserved", error;
        ASSERT_NE(prepared_, nullptr);
        EXPECT_FALSE(prepared_->Render(supplied, &actual, &error));
        EXPECT_EQ(actual, "preserved");
        EXPECT_NE(error.find(name), std::string::npos) << error;
      }
    }
    // A rejected request does not poison a subsequent admitted turn.
    EXPECT_EQ(Render(request), expected);
  }
}

TEST_F(CompletionTest, AbsentHookContextRejectsBeforeLivePromptPublication) {
  const auto source = ContextHistory("tool_context");
  ASSERT_NO_FATAL_FAILURE(PrepareLive(source));
  ASSERT_EQ(omitted_, std::vector<std::string>{"tool_context"});
  const std::string request =
      R"({"messages":[{"role":"user","content":"Hi"}]})";
  EXPECT_EQ(Render(request), "<user>HiP!<assistant>");
  for (
      const auto *supplied : {
          R"({"messages":[],"tool_context":null})",
          R"({"messages":[],"model_options":{"tool_context":false}})",
          R"({"messages":[],"tool_context":[],"model_options":{"tool_context":{}}})",
      }) {
    std::string prompt = "preserved", error;
    EXPECT_FALSE(prepared_->Render(supplied, &prompt, &error));
    EXPECT_EQ(prompt, "preserved");
    EXPECT_NE(error.find("tool_context"), std::string::npos) << error;
  }
  EXPECT_EQ(Render(request), "<user>HiP!<assistant>");
}

TEST_F(CompletionTest, OmittedRequiredInputPreservesOriginalError) {
  const auto source =
      ContextHistory("required_context") +
      "{% if required_context is not defined %}"
      "{{ raise_exception('original required context error') }}{% endif %}";
  ASSERT_NO_FATAL_FAILURE(PrepareLive(source));
  std::string prompt = "preserved", error;
  EXPECT_FALSE(prepared_->Render(R"({"messages":[]})", &prompt, &error));
  EXPECT_EQ(prompt, "preserved");
  EXPECT_NE(error.find("original required context error"), std::string::npos)
      << error;
}

TEST(CompletionFactsTest, MacroFormalIsNotAnOmittedRequestInput) {
  const std::string source =
      std::string(kBareHistory) +
      "{% macro local_context(tool_context) %}{{ tool_context }}{% endmacro %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "local-context.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  TextTurnControls turn;
  ASSERT_TRUE(EmitTextTurnControls(source, "local-context.jinja", analysis, {},
                                   &turn, &diagnostic))
      << diagnostic.message;
  EXPECT_TRUE(turn.omitted_request_bindings.empty());
}

TEST(CompletionFactsTest, EligibleOmissionDoesNotHideLaterNativeDependency) {
  auto source = ContextHistory("a_optional");
  const std::string predicate = "call.name in a_optional";
  source.replace(source.find(predicate), predicate.size(),
                 "(call.name in a_optional or call.name in tools)");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "mixed-context.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  TextTurnControls turn;
  turn.renderer.source = "preserved";
  turn.omitted_request_bindings = {"preserved"};
  EXPECT_FALSE(EmitTextTurnControls(source, "mixed-context.jinja", analysis, {},
                                    &turn, &diagnostic));
  EXPECT_NE(
      diagnostic.message.find("unavailable original-request binding: tools"),
      std::string::npos)
      << diagnostic.message;
  EXPECT_EQ(turn.renderer.source, "preserved");
  EXPECT_EQ(turn.omitted_request_bindings,
            std::vector<std::string>{"preserved"});
}

TEST(CompletionFactsTest, NativeHistoryContextCannotBecomeOmittedKwargs) {
  const auto source = ContextHistory("tools");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(AnalyzeTextFormat(source, "native-context.jinja", {}, &analysis,
                                &diagnostic))
      << diagnostic.message;
  TextTurnControls turn;
  turn.renderer.source = "preserved";
  turn.omitted_request_bindings = {"preserved"};
  EXPECT_FALSE(EmitTextTurnControls(source, "native-context.jinja", analysis,
                                    {}, &turn, &diagnostic));
  EXPECT_NE(
      diagnostic.message.find("unavailable original-request binding: tools"),
      std::string::npos)
      << diagnostic.message;
  EXPECT_EQ(turn.renderer.source, "preserved");
  EXPECT_EQ(turn.omitted_request_bindings,
            std::vector<std::string>{"preserved"});
}

TEST(CompletionFactsTest, OmissionDoesNotWaiveUnknownOrSourceBoundRoutes) {
  const auto base = ContextHistory("optional_context");
  auto unknown = base;
  const std::string predicate = "{% if optional_context is defined %}";
  unknown.replace(unknown.find(predicate), predicate.size(),
                  "{% if other_route %}");
  // Conservatively do not use a spelling-based absence fact once any source
  // frame binds the name, even when that frame is an unused macro.
  const auto shadowed = base + "{% macro local_shadow(optional_context) %}"
                               "{{ optional_context }}{% endmacro %}";
  for (const auto &source : {unknown, shadowed}) {
    SCOPED_TRACE(source);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "unknown-route.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    TextTurnControls turn;
    turn.renderer.source = "preserved";
    turn.omitted_request_bindings = {"preserved"};
    EXPECT_FALSE(EmitTextTurnControls(source, "unknown-route.jinja", analysis,
                                      {}, &turn, &diagnostic));
    EXPECT_NE(diagnostic.message.find(
                  "source routes requiring unavailable request context"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_EQ(turn.renderer.source, "preserved");
    EXPECT_EQ(turn.omitted_request_bindings,
              std::vector<std::string>{"preserved"});
  }
}

TEST(CompletionFactsTest, CallListLastRemainsUnavailableToNativeFormatter) {
  std::string source(kTools);
  const std::string close = "{{ '}</call>' }}{% endfor %}";
  const auto at = source.find(close);
  ASSERT_NE(at, std::string::npos);
  source.replace(at, close.size(),
                 "{{ '}</call>' }}{% if not loop.last %}{{ ',' }}{% endif %}"
                 "{% endfor %}");
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "call-last.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  TextTurnControls generated;
  generated.renderer.source = "preserved";
  EXPECT_FALSE(EmitTextTurnControls(source, "call-last.jinja", analysis, {},
                                    &generated, &diagnostic));
  EXPECT_NE(diagnostic.message.find("render_tool requires unavailable"),
            std::string::npos)
      << diagnostic.message;
  EXPECT_EQ(generated.renderer.source, "preserved");
}

TEST(CompletionFactsTest, ArgumentLastRequiresOneLocalOwner) {
  std::string outer_alias(kBareHistory);
  const std::string singleton = "{% set call = m.tool_calls[0].function %}";
  auto at = outer_alias.find(singleton);
  ASSERT_NE(at, std::string::npos);
  outer_alias.replace(
      at, singleton.size(),
      "{% for tool in m.tool_calls %}{% set outer_loop = loop %}"
      "{% set call = tool.function %}");
  const std::string close = "{{ '}T!' }}{% else %}";
  at = outer_alias.find(close);
  ASSERT_NE(at, std::string::npos);
  outer_alias.replace(at, close.size(), "{{ '}T!' }}{% endfor %}{% else %}");
  const std::string last_test = "{% if not loop.last %}";
  at = outer_alias.find(last_test);
  ASSERT_NE(at, std::string::npos);
  outer_alias.replace(at, last_test.size(), "{% if not outer_loop.last %}");

  std::string nested(kBareHistory);
  const std::string arguments = "{% for k, v in call.arguments|items %}";
  at = nested.find(arguments);
  ASSERT_NE(at, std::string::npos);
  nested.insert(at, "{% for outer_k, outer_v in call.arguments|items %}");
  const std::string end_arguments = "{% endfor %}{{ '}' }}";
  at = nested.find(end_arguments);
  ASSERT_NE(at, std::string::npos);
  nested.insert(at, "{% endfor %}");

  for (const auto &source : {outer_alias, nested}) {
    SCOPED_TRACE(source);
    TextFormatAnalysis analysis;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTextFormat(source, "argument-owner.jinja", {}, &analysis,
                                  &diagnostic))
        << diagnostic.message;
    TextTurnControls generated;
    generated.renderer.source = "preserved";
    EXPECT_FALSE(EmitTextTurnControls(source, "argument-owner.jinja", analysis,
                                      {}, &generated, &diagnostic));
    EXPECT_NE(diagnostic.message.find("render_tool requires unavailable"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_EQ(generated.renderer.source, "preserved");
  }
}

TEST_F(CompletionTest, NativeFormatterPreservesOriginalArgumentStringLexemes) {
  // a401 supplies name/argument STRING/ordinal, not an assigned client ID or
  // a whole request object. Its source codec must preserve the argument bytes.
  Prepare(kTools, R"({"n":1.2500e+02})", "", "", 0, true);
  EXPECT_EQ(
      Render("{}"),
      R"(<call>{"name":"lookup","arguments":"{\"n\":1.2500e+02}"}</call>)");
}

TEST_F(CompletionTest, FailurePreservesOutputAndSuccessfulRenderCanAliasInput) {
  Prepare(kPlain, "Hello");
  ASSERT_NE(prepared_, nullptr);
  std::string output = "preserved", error;
  EXPECT_FALSE(prepared_->Render(R"({"messages":{}})", &output, &error));
  EXPECT_EQ(output, "preserved");
  std::string request = R"({"messages":[{"role":"user","content":"Hi"}]})";
  EXPECT_TRUE(prepared_->Render(request, &request, &error)) << error;
  EXPECT_EQ(request, "<user>Hi</turn><assistant>Hello</turn>");
}

TEST_F(CompletionTest,
       RequestPrefixStaysInPromptAcrossFirstAssistantPlacement) {
  const std::string source =
      "{% set prefix %}{% if fail %}{{ raise_exception('prefix failure') }}{% endif %}"
      "{% if tools %}<tools>{% for tool in tools %}{{ tool.name }}{% endfor %}</tools>{% endif %}{% endset %}"
      "{% set state=namespace(pending=true) %}"
      "{% for m in messages %}"
      "{% if state.pending and m.role != 'system' %}{{ prefix }}{% set state.pending=false %}{% endif %}"
      "{% if m.role == 'assistant' %}<assistant>{{ m.content }}</turn>{% else %}<other>{{ m.content }}</turn>{% endif %}"
      "{% endfor %}"
      "{% if state.pending %}{{ prefix }}{% endif %}"
      "{% if add_generation_prompt %}<assistant>{% endif %}";
  Prepare(source, "Hello");
  for (
      const auto &[history, prior] :
      std::vector<std::pair<std::string, std::string>>{
          {"[]", ""},
          {R"([{"role":"system","content":"s"}])", "<other>s</turn>"},
          {R"([{"role":"system","content":"s"},{"role":"system","content":"t"}])",
           "<other>s</turn><other>t</turn>"}}) {
    for (const auto &[tools, prefix] :
         std::vector<std::pair<std::string, std::string>>{
             {"", ""},
             {",\"tools\":[]", ""},
             {R"(,"tools":[{"name":"x"},{"name":"y"}])", "<tools>xy</tools>"}})
      EXPECT_EQ(Render("{\"messages\":" + history + tools + "}"),
                prior + prefix + "<assistant>Hello</turn>");
  }
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"user","content":"u"}],"tools":[{"name":"x"}]})"),
      "<tools>x</tools><other>u</turn><assistant>Hello</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"assistant","content":"a"}],"tools":[{"name":"x"}]})"),
      "<tools>x</tools><assistant>a</turn><assistant>Hello</turn>");
  EXPECT_EQ(
      Render(
          R"({"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"a"},{"role":"user","content":"v"}],"tools":[{"name":"x"}]})"),
      "<other>s</turn><tools>x</tools><other>u</turn><assistant>a</turn><other>v</turn><assistant>Hello</turn>");
  ASSERT_NE(prepared_, nullptr);
  std::string output = "preserved", error;
  EXPECT_FALSE(
      prepared_->Render(R"({"messages":[],"fail":true})", &output, &error));
  EXPECT_EQ(output, "preserved");
  EXPECT_NE(error.find("prefix failure"), std::string::npos) << error;
}

} // namespace
} // namespace hrx::text::serve::testing
