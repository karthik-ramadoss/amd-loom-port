// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/compiler.h"
#include "lib/jinja/native/template_runner.h"
#include "lib/text/serve/template_analysis.h"

#include "gtest/gtest.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace hrx::loom_port {
namespace {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace hrx::text::serve;

struct StockTemplate {
  const char *fixture;
  const char *prompt;
  const char *history = nullptr;
  const char *history_prompt = nullptr;
};

constexpr std::string_view kRequest =
    R"({"messages":[{"role":"system","content":"Policy"},)"
    R"({"role":"user","content":"Question"}],"tools":[],)"
    R"("bos_token":"<bos>","eos_token":"<eos>","add_generation_prompt":true})";
std::filesystem::path Root() {
  const auto *runfiles = std::getenv("TEST_SRCDIR");
  const auto *workspace = std::getenv("TEST_WORKSPACE");
  EXPECT_NE(runfiles, nullptr);
  EXPECT_NE(workspace, nullptr);
  return std::filesystem::path(runfiles ? runfiles : "") /
         (workspace ? workspace : "");
}

std::string ReadStock(std::string_view name) {
  std::ifstream stream(Root() / "lib/text/testing/fixtures/chat_templates" /
                           name,
                       std::ios::binary);
  EXPECT_TRUE(stream);
  return std::string(std::istreambuf_iterator<char>(stream), {});
}

constexpr auto kGemmaPrompt =
    "<bos><|turn>system\nPolicy<turn|>\n<|turn>user\nQuestion<turn|>\n"
    "<|turn>model\n<|channel>thought\n<channel|>";
constexpr auto kPromptPrefix =
    "<|im_start|>system\nPolicy<|im_end|>\n"
    "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n";
constexpr auto kThinkingPrompt =
    "<|im_start|>system\nPolicy<|im_end|>\n"
    "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n<think>\n";
constexpr auto kLfmPrompt =
    "<bos><|im_start|>system\nPolicy<|im_end|>\n"
    "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n";
constexpr auto kLfmHistory =
    R"({"messages":[{"role":"system","content":"Policy"},)"
    R"({"role":"user","content":"Question"},{"role":"assistant","content":"Earlier"},)"
    R"({"role":"user","content":"Again"}],"tools":[],"bos_token":"<bos>",)"
    R"("add_generation_prompt":true})";
const auto kLfmHistoryPrompt =
    std::string("<bos>") + kPromptPrefix +
    "Earlier<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n"
    "<|im_start|>assistant\n";
TEST(StockChatTemplateTest, CompilesAndRendersWithoutFallback) {
  // Exact GGUF sources. Prompt goldens use Jinja2 with trim_blocks and
  // lstrip_blocks enabled.
  const StockTemplate cases[] = {
      {"gemma4/dc311bb0.jinja", kGemmaPrompt},
      {"gemma4/85a08664.jinja", kGemmaPrompt},
      {
          "bailingmoe3/ef75b06f.jinja",
          "<role>SYSTEM</role>Policy\ndetailed thinking on<|role_end|>"
          "<role>HUMAN</role>Question<|role_end|><role>ASSISTANT</role>\n<think>",
      },
      {"granite4/f0ba43f7.jinja", kThinkingPrompt,
       R"({"messages":[{"role":"system","content":"Policy"},)"
       R"({"role":"user","content":"Question"},{"role":"assistant","content":null,)"
       R"("reasoning_content":"Private","tool_calls":[{"function":{"name":"lookup",)"
       R"("arguments":{"x":"ok"}}}]},{"role":"tool","content":"Found"},)"
       R"({"role":"assistant","content":"Earlier"},{"role":"user","content":"Again"}],)"
       R"("tools":[],"add_generation_prompt":true,"reasoning_effort":"low"})",
       "<|im_start|>system\nPolicy<|im_end|>\n"
       "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n"
       "<think></think>\n<tool_call>\n<function=lookup>\n<parameter=x>\nok\n"
       "</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"
       "<|im_start|>user\n<tool_response>\nFound\n</tool_response>\n<|im_end|>\n"
       "<|im_start|>assistant\n<think></think>Earlier<|im_end|>\n"
       "<|im_start|>user\nAgain\n\n"
       "{reasoning effort: low}<|im_end|>\n<|im_start|>assistant\n<think>\n"},
      {"deepseek_v4_distill/02d01fc2.jinja", kThinkingPrompt,
       R"({"messages":[{"role":"system","content":"Policy"},)"
       R"({"role":"user","content":"Question"},{"role":"assistant","content":"Calling",)"
       R"("tool_calls":[{"function":{"name":"first","arguments":{"x":"ok"}}},)"
       R"({"function":{"name":"other","arguments":"{\"y\": 2}"}}]},)"
       R"({"role":"tool","content":"Result"},{"role":"user","content":"Again"}],)"
       R"("tools":[],"add_generation_prompt":true})",
       "<|im_start|>system\nPolicy<|im_end|>\n"
       "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n"
       "Calling\n\n<tool_call>\n<function=first>\n<parameter=x>\nok\n"
       "</parameter>\n</function>\n</tool_call>\n"
       "<tool_call>\n{\"name\": \"other\", \"arguments\": {\"y\": 2}}\n"
       "</tool_call><|im_end|>\n<|im_start|>user\n"
       "<tool_response>\nResult\n</tool_response><|im_end|>\n"
       "<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n<think>\n"},
      {"lfm25/013eed60.jinja", kLfmPrompt, kLfmHistory,
       kLfmHistoryPrompt.c_str()},
      {"lfm25/309e586e.jinja", kLfmPrompt,
       R"({"messages":[{"role":"system","content":"Policy"},)"
       R"({"role":"user","content":"Question"},{"role":"assistant","content":"Partial"}],)"
       R"("tools":[],"bos_token":"<bos>","add_generation_prompt":false,)"
       R"("continue_final_message":true})",
       "<bos><|im_start|>system\nPolicy<|im_end|>\n"
       "<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\nPartial"},
      {"lfm25/c20dd9d9.jinja", kLfmPrompt, kLfmHistory,
       kLfmHistoryPrompt.c_str()},
  };
  const auto root = Root();
  for (const auto &test : cases) {
    SCOPED_TRACE(test.fixture);
    const auto source = ReadStock(test.fixture);
    ASSERT_FALSE(source.empty());
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, test.fixture, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    for (bool bytecode : {false, true}) {
      SCOPED_TRACE(bytecode);
      AnalyzedTemplate analyzed;
      TextFormatBindings bindings;
      bindings.strings = {{"bos_token", "<bos>"}, {"eos_token", "<eos>"}};
      ASSERT_TRUE(AnalyzeTemplate(source, test.fixture, generated, bindings,
                                  {root.string(), {}, bytecode}, &analyzed,
                                  &diagnostic))
          << FormatDiagnostic(diagnostic);
      TextTurnControls controls;
      ASSERT_TRUE(EmitTextTurnControls(source, test.fixture, analyzed.format,
                                       bindings, &controls, &diagnostic))
          << FormatDiagnostic(diagnostic);
      if (std::string_view(test.fixture) == "bailingmoe3/ef75b06f.jinja") {
        EXPECT_TRUE(analyzed.reasoning.enabled);
        EXPECT_EQ(analyzed.reasoning.effort_mask, 127);
        EXPECT_EQ(analyzed.reasoning.default_effort, 4);
      }
      std::unique_ptr<PreparedTemplate> renderer;
      std::string actual, error;
      ASSERT_TRUE(PreparedTemplate::Prepare(analyzed.renderer, root.string(),
                                            {}, bytecode, &renderer, &error))
          << error;
      ASSERT_TRUE(renderer->Render(kRequest, &actual, &error)) << error;
      EXPECT_EQ(actual, test.prompt);
      if (test.history) {
        ASSERT_TRUE(renderer->Render(test.history, &actual, &error)) << error;
        EXPECT_EQ(actual, test.history_prompt);
      }
      if (std::string_view(test.fixture) == "bailingmoe3/ef75b06f.jinja") {
        auto low = std::string(kRequest.substr(0, kRequest.size() - 1)) +
                   R"(,"reasoning_effort":"low"})";
        ASSERT_TRUE(renderer->Render(low, &actual, &error)) << error;
        EXPECT_EQ(actual,
                  "<role>SYSTEM</role>Policy\ndetailed thinking off<|role_end|>"
                  "<role>HUMAN</role>Question<|role_end|>"
                  "<role>ASSISTANT</role>\n<think></think>");
      }
    }
  }
}

TEST(StockChatTemplateTest, LowersNamespaceRebindingInStockTemplates) {
  for (auto fixture :
       {"nemotron_h_moe/58933db7.jinja", "granite4/f0ba43f7.jinja"}) {
    SCOPED_TRACE(fixture);
    const auto source = ReadStock(fixture);
    ASSERT_FALSE(source.empty());
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    EXPECT_TRUE(CompileTemplate(source, fixture, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    EXPECT_FALSE(generated.source.empty());
  }
}

TEST(StockChatTemplateTest, DirkStripsMarkersAndQualifiesToolValueFraming) {
  constexpr char path[] = "qwen35/dirk-cdff39fb.jinja";
  const auto source = ReadStock(path);
  ASSERT_FALSE(source.empty());
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, path, &input, &diagnostic))
      << FormatDiagnostic(diagnostic);
  TextFormatBindings bindings;
  bindings.strings = {{"bos_token", "<bos>"}, {"eos_token", "<eos>"}};
  const auto root = Root();
  const auto request = [](std::string_view text, std::string_view content) {
    return R"({"messages":[{"role":"system","content":"Policy"},)"
           R"({"role":"user","content":")" +
           std::string(text) +
           R"("},{"role":"assistant","reasoning_content":)"
           R"("Known","content":")" +
           std::string(content) +
           R"("},{"role":"user","content":"Again"}],)"
           R"("tools":[],"bos_token":"<bos>","eos_token":"<eos>",)"
           R"("add_generation_prompt":true,"enable_thinking":false})";
  };
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    std::unique_ptr<PreparedTemplate> renderer;
    std::string error, plain, tagged, legacy;
    ASSERT_TRUE(PreparedTemplate::Prepare(input, root.string(), {}, bytecode,
                                          &renderer, &error))
        << error;
    ASSERT_TRUE(renderer->Render(request("Question", "Answer"), &plain, &error))
        << error;
    ASSERT_TRUE(renderer->Render(
        request("  <|think_off|>Q<|think_extreme|>uestion<|think_low|>   ",
                "Answer"),
        &tagged, &error))
        << error;
    EXPECT_EQ(plain, tagged);
    EXPECT_NE(plain.find("<|im_start|>user\nQuestion<|im_end|>"),
              std::string::npos);

    // An already framed historical content string can have the same encoding
    // as raw visible text. Forward rendering is valid; the capture codec is
    // not qualified to recover the original content.
    ASSERT_TRUE(renderer->Render(
        request("Question", "<think>Discarded</think>\\nAnswer"), &legacy,
        &error))
        << error;
    EXPECT_EQ(plain, legacy);
    const std::string with_tools =
        R"({"messages":[{"role":"user","content":"Question"},)"
        R"({"role":"assistant","content":"Answer","tool_calls":[)"
        R"({"function":{"name":"lookup","arguments":{"x":"long value"}}}]}],)"
        R"("tools":[],"bos_token":"<bos>","eos_token":"<eos>","enable_thinking":false)";
    std::string xml, clipped, json;
    ASSERT_TRUE(renderer->Render(with_tools + "}", &xml, &error)) << error;
    EXPECT_NE(xml.find("<parameter=x>\nlong value\n</parameter>"),
              std::string::npos);
    ASSERT_TRUE(renderer->Render(with_tools + R"(,"max_tool_arg_chars":2})",
                                 &clipped, &error))
        << error;
    EXPECT_NE(clipped.find(
                  "<parameter=x>\nlo\n[TRUNCATED - original length 10 chars]"),
              std::string::npos);
    ASSERT_TRUE(renderer->Render(with_tools + R"(,"tool_call_format":"json"})",
                                 &json, &error))
        << error;
    EXPECT_NE(json.find(R"("arguments": {"x": "long value"})"),
              std::string::npos)
        << json;
    auto empty = with_tools;
    const std::string args = R"({"x":"long value"})";
    const auto arguments = empty.find(args);
    ASSERT_NE(arguments, std::string::npos);
    empty.replace(arguments, args.size(), R"("")");
    ASSERT_TRUE(renderer->Render(empty + R"(,"tool_call_format":"json"})",
                                 &json, &error))
        << error;
    EXPECT_NE(json.find(R"("arguments": {})"), std::string::npos) << json;
    TextFormatAnalysis format;
    ASSERT_TRUE(AnalyzeTextFormat(source, path, bindings, &format, &diagnostic))
        << FormatDiagnostic(diagnostic);
    EXPECT_TRUE(format.lossless_output_omissions.count("max_tool_arg_chars"));
    TextTurnControls turn;
    EXPECT_TRUE(EmitTextTurnControls(source, path, format, bindings, &turn,
                                     &diagnostic))
        << FormatDiagnostic(diagnostic);
  }
}

TEST(StockChatTemplateTest, HistoryCanChangeAdmittedReasoningEfforts) {
  constexpr char path[] = "qwen35/davidau-e5b21666.jinja";
  const auto source = ReadStock(path);
  ASSERT_FALSE(source.empty());
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, path, &input, &diagnostic))
      << FormatDiagnostic(diagnostic);
  TextFormatBindings bindings;
  bindings.strings = {{"bos_token", "<bos>"}, {"eos_token", "<eos>"}};
  const auto root = Root();
  const auto request = [](std::string_view content, std::string_view effort) {
    return R"({"messages":[{"role":"user","content":")" + std::string(content) +
           R"("}],"tools":[],"bos_token":"<bos>","eos_token":"<eos>",)"
           R"("add_generation_prompt":true,"enable_thinking":true,"reasoning_effort":")" +
           std::string(effort) + R"("})";
  };
  // Keep the same stock history scan, but make its override depend on the
  // incoming request. The literal allowlist alone cannot qualify that domain.
  auto request_dependent = source;
  constexpr std::string_view override_guard = "if store.reasoning_effort";
  const auto guard = request_dependent.find(override_guard);
  ASSERT_NE(guard, std::string::npos);
  request_dependent.insert(guard + override_guard.size(),
                           " and reasoning_effort == 'unrecognized'");
  GeneratedTemplate unproved_input;
  ASSERT_TRUE(
      CompileTemplate(request_dependent, path, &unproved_input, &diagnostic))
      << FormatDiagnostic(diagnostic);
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    std::unique_ptr<PreparedTemplate> renderer;
    std::string error, ignored, tagged, explicit_low;
    ASSERT_TRUE(PreparedTemplate::Prepare(input, root.string(), {}, bytecode,
                                          &renderer, &error))
        << error;
    EXPECT_FALSE(renderer->Render(request("Question", "unrecognized"), &ignored,
                                  &error));
    ASSERT_TRUE(renderer->Render(
        request("Question{REASON:low}", "unrecognized"), &tagged, &error))
        << error;
    ASSERT_TRUE(
        renderer->Render(request("Question", "low"), &explicit_low, &error))
        << error;
    EXPECT_EQ(tagged, explicit_low);

    AnalyzedTemplate analyzed;
    ASSERT_TRUE(AnalyzeTemplate(source, path, input, bindings,
                                {root.string(), {}, bytecode}, &analyzed,
                                &diagnostic))
        << FormatDiagnostic(diagnostic);
    EXPECT_TRUE(analyzed.reasoning.enabled);
    EXPECT_EQ(analyzed.reasoning.effort_mask, 44);   // low, medium, xhigh
    EXPECT_EQ(analyzed.reasoning.default_effort, 5); // xhigh

    AnalyzedTemplate rejected;
    EXPECT_FALSE(AnalyzeTemplate(request_dependent, path, unproved_input,
                                 bindings, {root.string(), {}, bytecode},
                                 &rejected, &diagnostic));
    EXPECT_EQ(diagnostic.line, 3120u);
    EXPECT_NE(
        FormatDiagnostic(diagnostic).find("analysis.reasoning-effort-domain"),
        std::string::npos);
    EXPECT_NE(diagnostic.message.find("single request admission domain"),
              std::string::npos);
  }
}
std::string ReadGuardedFixture(std::string_view fixture) {
  std::ifstream input(Root() / "lib/jinja/testing/fixtures" / fixture,
                      std::ios::binary);
  EXPECT_TRUE(input);
  return {std::istreambuf_iterator<char>(input), {}};
}

TEST(StockChatTemplateTest, GuardedHeadSliceKeepsTheAppendedMessage) {
  constexpr auto fixture = "guarded_head_slice.jinja";
  auto source = ReadGuardedFixture(fixture);
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, fixture, &generated, &diagnostic))
      << FormatDiagnostic(diagnostic);
  constexpr auto no_system =
      R"({"messages":[{"role":"user","content":"Question"}],)"
      R"("add_generation_prompt":true})";
  constexpr auto with_tools =
      R"({"messages":[{"role":"user","content":"Question"}],)"
      R"("tools":[{"type":"function","function":{"name":"look"}}],)"
      R"("add_generation_prompt":true})";
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    AnalyzedTemplate analyzed;
    ASSERT_TRUE(AnalyzeTemplate(source, fixture, generated, {},
                                {Root().string(), {}, bytecode}, &analyzed,
                                &diagnostic))
        << FormatDiagnostic(diagnostic);
    TextTurnControls controls;
    ASSERT_TRUE(EmitTextTurnControls(source, fixture, analyzed.format, {},
                                     &controls, &diagnostic))
        << FormatDiagnostic(diagnostic);
    std::unique_ptr<PreparedTemplate> renderer;
    std::string actual, error;
    ASSERT_TRUE(PreparedTemplate::Prepare(analyzed.renderer, Root().string(),
                                          {}, bytecode, &renderer, &error))
        << error;
    ASSERT_TRUE(renderer->Render(kRequest, &actual, &error)) << error;
    EXPECT_EQ(actual,
              "[system]Policy[/system][user]Question[/user][assistant]");
    ASSERT_TRUE(renderer->Render(no_system, &actual, &error)) << error;
    EXPECT_EQ(actual, "[user]Question[/user][assistant]");
    ASSERT_TRUE(renderer->Render(with_tools, &actual, &error)) << error;
    EXPECT_EQ(actual, "[tools][user]Question[/user][assistant]");
  }

  // Neither dropping two records under a one-record proof nor skipping a head
  // with the target role is append-preserving.
  for (const auto &[from, to] : {std::pair{"start = 1", "start = 2"},
                                 std::pair{"== 'system'", "== 'assistant'"}}) {
    SCOPED_TRACE(to);
    auto invalid = source;
    invalid.replace(invalid.find(from), std::string_view(from).size(), to);
    ASSERT_TRUE(CompileTemplate(invalid, fixture, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    AnalyzedTemplate analyzed;
    EXPECT_FALSE(AnalyzeTemplate(invalid, fixture, generated, {},
                                 {Root().string(), {}, false}, &analyzed,
                                 &diagnostic));
    EXPECT_TRUE(diagnostic.unsupported);
  }
}

TEST(StockChatTemplateTest, GuardedContentKeepsHistoryAndNullableErrors) {
  constexpr auto structured =
      R"({"messages":[{"role":"user","content":"Question"},)"
      R"({"role":"assistant","content":[{"text":"Left"},{"text":"Right"}]}],)"
      R"("add_generation_prompt":true})";
  constexpr auto tool_only =
      R"({"messages":[{"role":"user","content":"Question"},)"
      R"({"role":"assistant","content":null,)"
      R"("tool_calls":[{"function":{"name":"look","arguments":{"n":2}}}]}],)"
      R"("add_generation_prompt":true})";
  for (const auto &[fixture, content] :
       {std::pair{"guarded_iterable_codec.jinja", "Answer!"},
        std::pair{"guarded_positive_length.jinja", "Answer"}}) {
    SCOPED_TRACE(fixture);
    const auto source = ReadGuardedFixture(fixture);
    const std::string tool_call =
        R"({"messages":[{"role":"user","content":"Question"},)"
        R"({"role":"assistant","content":")" +
        std::string(content) +
        R"(","tool_calls":[{"function":{"name":"look","arguments":{"n":2}}}]}],)"
        R"("add_generation_prompt":true})";
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, fixture, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    for (bool bytecode : {false, true}) {
      SCOPED_TRACE(bytecode);
      AnalyzedTemplate analyzed;
      ASSERT_TRUE(AnalyzeTemplate(source, fixture, generated, {},
                                  {Root().string(), {}, bytecode}, &analyzed,
                                  &diagnostic))
          << FormatDiagnostic(diagnostic);
      TextTurnControls controls;
      ASSERT_TRUE(EmitTextTurnControls(source, fixture, analyzed.format, {},
                                       &controls, &diagnostic))
          << FormatDiagnostic(diagnostic);
      std::unique_ptr<PreparedTemplate> renderer;
      std::string actual, error;
      ASSERT_TRUE(PreparedTemplate::Prepare(analyzed.renderer, Root().string(),
                                            {}, bytecode, &renderer, &error))
          << error;
      ASSERT_TRUE(renderer->Render(tool_call, &actual, &error)) << error;
      EXPECT_EQ(actual, "[user]Question[/user][assistant]Answer[call]look[args]"
                        "{\"n\": 2}[/call][/assistant][assistant]");
      actual = "unchanged";
      EXPECT_FALSE(renderer->Render(tool_only, &actual, &error));
      EXPECT_NE(error.find("invalid template value or operation"),
                std::string::npos);
      EXPECT_EQ(actual, "unchanged");
      ASSERT_TRUE(renderer->Render(structured, &actual, &error)) << error;
      EXPECT_EQ(actual, "[user]Question[/user][assistant]LeftRight[/assistant]"
                        "[assistant]");
    }
  }
}

TEST(StockChatTemplateTest, AnalyzesWave6cStructuralRegressions) {
  const auto root = Root();
  for (const auto &[fixture, emits_turn_controls] :
       std::vector<std::pair<const char *, bool>>{
           {"wave6c/namespace_demotion.jinja", true},
           {"wave6c/function_json_slice.jinja", false},
           {"wave6c/zero_seeded_history.jinja", false},
           {"wave6c/fenced_call_latch.jinja", true}}) {
    SCOPED_TRACE(fixture);
    const auto source = ReadStock(fixture);
    ASSERT_FALSE(source.empty());
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, fixture, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    for (bool bytecode : {false, true}) {
      SCOPED_TRACE(bytecode);
      AnalyzedTemplate analyzed;
      TextFormatBindings bindings;
      bindings.strings = {{"bos_token", "<bos>"}, {"eos_token", "<eos>"}};
      ASSERT_TRUE(AnalyzeTemplate(source, fixture, generated, bindings,
                                  {root.string(), {}, bytecode}, &analyzed,
                                  &diagnostic))
          << FormatDiagnostic(diagnostic);
      if (emits_turn_controls) {
        TextTurnControls controls;
        ASSERT_TRUE(EmitTextTurnControls(source, fixture, analyzed.format,
                                         bindings, &controls, &diagnostic))
            << FormatDiagnostic(diagnostic);
      }
    }
  }
}

TEST(StockChatTemplateTest, NemoChonkHistoryMatchesStockJinja) {
  constexpr std::string_view text =
      R"({"messages":[{"role":"system","content":"Policy"},{"role":"user","content":"Question"}],)"
      R"("reasoning_effort":"low","bos_token":"<s>","eos_token":"</s>")";
  constexpr std::string_view tool_history =
      R"({"messages":[{"role":"system","content":[{"type":"text","text":"Policy"},)"
      R"({"type":"thinking","thinking":"Consider"}]},)"
      R"({"role":"user","content":[{"type":"text","text":"Question"},{"type":"image_url"}]},)"
      R"({"role":"assistant","content":[{"type":"thinking","thinking":"Trace"},)"
      R"({"type":"text","text":"Answer"}],"tool_calls":[{"id":"call42",)"
      R"("function":{"name":"lookup","arguments":{"city":"Paris"}}}]},)"
      R"({"role":"tool","tool_call_id":"call42","content":"Result"}],)"
      R"("tools":[{"type":"function","function":{"name":"lookup"}}],)"
      R"("reasoning_effort":"max","bos_token":"<s>","eos_token":"</s>")";
  const std::string text_expected =
      "<s>[SYSTEM_PROMPT]Policy[/SYSTEM_PROMPT]"
      "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"
      "[INST]Question[/INST]";
  const std::string tool_prefix =
      "<s>[SYSTEM_PROMPT]Policy[THINK]Consider[/THINK][/SYSTEM_PROMPT]"
      "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"lookup\"}}]"
      "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}"
      "[/MODEL_SETTINGS][INST]Question[IMG][/INST][THINK]Trace[/THINK]"
      "Answer[TOOL_CALLS]lookup";
  const auto root = Root();
  for (const auto [fixture, tools, identifiers] :
       {std::tuple{"mistral5/e3cf896f.jinja", false, false},
        std::tuple{"mistral5/0755a8bb.jinja", true, false},
        std::tuple{"mistral5/c343f261.jinja", true, true}}) {
    SCOPED_TRACE(fixture);
    const auto source = ReadStock(fixture);
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, fixture, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    for (const bool bytecode : {false, true}) {
      SCOPED_TRACE(bytecode);
      AnalyzedTemplate analyzed;
      TextFormatBindings bindings;
      bindings.strings = {{"bos_token", "<s>"}, {"eos_token", "</s>"}};
      ASSERT_TRUE(AnalyzeTemplate(source, fixture, generated, bindings,
                                  {root.string(), {}, bytecode}, &analyzed,
                                  &diagnostic))
          << FormatDiagnostic(diagnostic);
      TextTurnControls controls;
      ASSERT_TRUE(EmitTextTurnControls(source, fixture, analyzed.format,
                                       bindings, &controls, &diagnostic))
          << FormatDiagnostic(diagnostic);
      if (tools) {
        EXPECT_FALSE(analyzed.format.alternatives.empty());
        for (const auto &format : analyzed.format.alternatives) {
          EXPECT_EQ(format.tools.kind, TextToolKind::NamedArguments);
          EXPECT_EQ(format.tools.open, "[TOOL_CALLS]");
          EXPECT_EQ(format.tools.name_boundary, "[ARGS]");
        }
      }
      std::unique_ptr<PreparedTemplate> renderer;
      std::string error, rendered;
      ASSERT_TRUE(PreparedTemplate::Prepare(analyzed.renderer, root.string(),
                                            {}, bytecode, &renderer, &error))
          << error;
      // The original templates end in [/INST] and do not append an explicit
      // assistant header under the generation flag.
      for (const auto *flag : {",\"add_generation_prompt\":false}",
                               ",\"add_generation_prompt\":true}"}) {
        ASSERT_TRUE(
            renderer->Render(std::string(text) + flag, &rendered, &error))
            << error;
        EXPECT_EQ(rendered, text_expected);
        if (tools) {
          ASSERT_TRUE(renderer->Render(std::string(tool_history) + flag,
                                       &rendered, &error))
              << error;
          EXPECT_EQ(rendered,
                    tool_prefix + (identifiers ? "[CALL_ID]call42" : "") +
                        "[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]" +
                        (identifiers ? "[CALL_ID]call42[TOOL_CONTENT]" : "") +
                        "Result[/TOOL_RESULTS]");
        }
      }
    }
  }
}

} // namespace
} // namespace hrx::loom_port
