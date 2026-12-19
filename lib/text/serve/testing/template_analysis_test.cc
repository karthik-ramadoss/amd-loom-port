// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/parser.h"
#include "lib/text/analysis/selector.h"
#include "lib/text/serve/template_analysis.h"
#include "lib/jinja/native/template_runner.h"
#include "lib/text/serve/discovery_support.h"
#include "lib/text/serve/pattern_lowering.h"
#include "lib/jinja/source_template.h"
#include "lib/text/serve/testing/template_qualification.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <tuple>
#include <utility>

#include "gtest/gtest.h"

namespace hrx::text::serve {
using namespace hrx::jinja;
using namespace hrx::text::analysis;
using namespace hrx::text::serve;
namespace {

std::filesystem::path Root() {
  const char *runfiles = std::getenv("TEST_SRCDIR");
  const char *workspace = std::getenv("TEST_WORKSPACE");
  EXPECT_NE(runfiles, nullptr);
  EXPECT_NE(workspace, nullptr);
  return std::filesystem::path(runfiles ? runfiles : "") /
         (workspace ? workspace : "");
}

TemplateAnalysisOptions Options(bool bytecode) {
  const char *scratch = std::getenv("TEST_TMPDIR");
  EXPECT_NE(scratch, nullptr);
  return {Root().string(), scratch ? scratch : "", bytecode};
}

bool CompileAndAnalyze(std::string_view source, std::string_view name,
                       const TextFormatBindings &bindings,
                       const TemplateAnalysisOptions &options,
                       AnalyzedTemplate *out, Diagnostic *diagnostic) {
  GeneratedTemplate input;
  AnalyzedTemplate result;
  if (!CompileTemplate(source, name, &input, diagnostic) ||
      !AnalyzeTemplate(source, name, input, bindings, options, &result,
                       diagnostic))
    return false;
  *out = std::move(result);
  return true;
}

constexpr const char *kPlain =
    "{{ bos_token }}{% for item in messages %}"
    "{{ '<turn>' + item.role + ':' + item.content + '</turn>' }}"
    "{% endfor %}{% if add_generation_prompt %}"
    "{{ '<turn>assistant:' }}{% endif %}";

std::string OriginalSpark() {
  std::ifstream stream(
      Root() / "lib/text/testing/fixtures/chat_templates/spark/93d6aa90.jinja");
  EXPECT_TRUE(stream);
  return std::string(std::istreambuf_iterator<char>(stream), {});
}

template <size_t N>
void ExpectReferencePrompts(
    std::string_view source,
    const std::pair<std::string_view, std::string_view> (&cases)[N],
    bool analyze, bool check_turns = false) {
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    const auto options = Options(bytecode);
    GeneratedTemplate product;
    Diagnostic diagnostic;
    if (analyze) {
      AnalyzedTemplate result;
      ASSERT_TRUE(CompileAndAnalyze(source, "reference.jinja", {}, options,
                                    &result, &diagnostic))
          << diagnostic.line << ':' << diagnostic.column << ' '
          << diagnostic.message;
      product = std::move(result.renderer);
      if (check_turns) {
        TextTurnControls controls;
        ASSERT_TRUE(EmitTextTurnControls(source, "reference.jinja",
                                         result.format, {}, &controls,
                                         &diagnostic))
            << diagnostic.message;
      }
    } else {
      ASSERT_TRUE(
          CompileTemplate(source, "reference.jinja", &product, &diagnostic))
          << diagnostic.message;
    }
    std::unique_ptr<PreparedTemplate> renderer;
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(product, options.helper_root, {},
                                          bytecode, &renderer, &error))
        << error;
    for (const auto &[environment, expected] : cases) {
      std::string output;
      ASSERT_TRUE(renderer->Render(environment, &output, &error)) << error;
      EXPECT_EQ(output, expected);
    }
  }
}

// Golden prompts use Jinja2 3.1.6 with trim_blocks, lstrip_blocks, and the
// Transformers tojson override for chat templates.
// A namespace write on the first row remains conditional on the retained
// history length when describing the appended assistant.
TEST(TemplateAnalysisTest, FirstMessageNamespaceGuardUsesRetainedCount) {
  constexpr std::string_view source = R"jinja(
{%- set state = namespace(has_header=true) -%}
{%- set rows = messages -%}
{%- for row in rows -%}
  {%- set body = row.content -%}
  {%- if loop.index0 == 0 -%}
    {%- if body == '' -%}
      {%- set state.has_header = false -%}
    {%- elif row.role == 'system' -%}
      {%- set body = '[start]' + body + '[system]' -%}
    {%- endif -%}
  {%- endif -%}
  {%- if row.role == 'user' -%}
    {%- if loop.index0 == 1 and state.has_header -%}
      {%- set body = body + '[user]' -%}
    {%- else -%}
      {%- set body = '[start]' + body + '[user]' -%}
    {%- endif -%}
  {%- elif row.role == 'assistant' -%}
    {%- set body = body + '[end]' -%}
  {%- endif -%}
  {{- body -}}
{%- endfor -%}
)jinja";
  const std::pair<std::string_view, std::string_view> cases[]{
      {R"({"messages":[{"role":"assistant","content":""}]})", "[end]"},
      {R"({"messages":[{"role":"system","content":""},{"role":"user","content":"hi"},{"role":"assistant","content":"yes"}]})",
       "[start]hi[user]yes[end]"},
      {R"({"messages":[{"role":"system","content":"rules"},{"role":"user","content":"hi"},{"role":"assistant","content":"yes"}]})",
       "[start]rules[system]hi[user]yes[end]"},
  };
  ExpectReferencePrompts(source, cases, true);
}

TEST(TemplateAnalysisTest, TaggedAssistantMacroPreservesReasoningAndTools) {
  constexpr std::string_view source = R"jinja(
{%- macro assistant(message) -%}
  {%- generation -%}
  {%- set reasoning = message.reasoning_content if message.reasoning_content is string else '' -%}
  {{- '<reply><think>' ~ reasoning ~ '</think>' ~ (message.content or '') -}}
  {%- if message.tool_calls -%}
    {%- for entry in message.tool_calls -%}
      {{- '<tool_call><function=' ~ entry.function.name ~ '>' -}}
      {%- for name, value in entry.function.arguments | items -%}
        {{- '<parameter=' ~ name ~ '>' ~ value | tojson ~ '</parameter>' -}}
      {%- endfor -%}
      {{- '</function></tool_call>' -}}
    {%- endfor -%}
  {%- endif -%}
  {{- '</reply>' -}}
  {%- endgeneration -%}
{%- endmacro -%}
{%- for message in messages -%}
  {%- if message.role == 'assistant' -%}
    {{- assistant(message) -}}
  {%- else -%}
    {{- '<' ~ message.role ~ '>' ~ message.content -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<reply><think>' -}}{%- endif -%}
)jinja";
  const std::pair<std::string_view, std::string_view> cases[]{
      {R"({"messages":[{"role":"system","content":"rules"},{"role":"user","content":"hi"},{"role":"assistant","content":"yes","reasoning_content":"R"}]})",
       "<system>rules<user>hi<reply><think>R</think>yes</reply>"},
      {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"lookup","arguments":{"key":7}}}]}],"add_generation_prompt":true})",
       "<reply><think></think><tool_call><function=lookup><parameter=key>7</parameter></function></tool_call></reply><reply><think>"},
  };
  ExpectReferencePrompts(source, cases, true);
}

TEST(TemplateAnalysisTest, IndependentFramingFlagsHaveARouteBudget) {
  std::string source = "{% for m in messages %}{% if m.role == 'assistant' %}";
  for (int i = 0; i < 10; ++i)
    source += "{% if flag" + std::to_string(i) + " %}A{% else %}B{% endif %}";
  source += "{{ m.content }}</turn>{% endif %}{% endfor %}";
  AnalyzedTemplate result;
  Diagnostic diagnostic;
  EXPECT_FALSE(CompileAndAnalyze(source, "framing.jinja", {}, Options(false),
                                 &result, &diagnostic));
  EXPECT_NE(FormatDiagnostic(diagnostic).find("[analysis.route-budget]"),
            std::string::npos)
      << diagnostic.message;
}

TEST(TemplateAnalysisTest, ReboundNamespacesMatchJinja2) {
  constexpr std::string_view source = R"fixture(
{%- macro banner(text) -%}{{- text -}}{%- endmacro -%}
{%- if thinking -%}
  {%- set mode = 'reason' -%}
  {%- set ns = namespace(value='') -%}
  {%- for word in [mode] -%}{%- set ns.value = word -%}{%- endfor -%}
  {{- banner(ns.value) -}}
{%- else -%}
  {%- set mode = 'answer' -%}
  {%- set ns = namespace(value='') -%}
  {%- for word in [mode] -%}{%- set ns.value = word -%}{%- endfor -%}
  {{- banner(ns.value) -}}
{%- endif -%}
{%- set ns = namespace(ending='!') -%}
{{- ns.ending -}}

{%- for m in messages -%}
  {{- '<|im_start|>' + m.role + '\n' -}}
  {%- if m.role == 'assistant' and m.reasoning_content -%}
    {{- '<think>' + m.reasoning_content + '</think>' -}}
  {%- endif -%}
  {{- m.content -}}
  {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}
)fixture";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true,"thinking":true})fixture",
       R"fixture(reason!<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A<|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true,"thinking":false})fixture",
       R"fixture(answer!<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A<|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
  };
  ExpectReferencePrompts(source, cases, false);
}

TEST(TemplateAnalysisTest, CountDerivedNamespaceJoinMatchesJinja2) {
  constexpr std::string_view source = R"fixture(
{%- set last_index = messages | length - 1 -%}
{%- set ns = namespace(bound=-1) -%}
{%- if limit_thinking -%}
  {%- if last_index > 3 -%}
    {%- set ns.bound = last_index -%}
  {%- else -%}
    {%- set ns.bound = 0 -%}
  {%- endif -%}
{%- endif -%}

{%- for m in messages -%}
  {{- '<|im_start|>' + m.role + '\n' -}}
  {%- if m.role == 'assistant' and loop.index0 > ns.bound and m.reasoning_content -%}
    {{- '<think>' + m.reasoning_content + '</think>' -}}
  {%- endif -%}
  {{- m.content -}}
  {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}
)fixture";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]}],"add_generation_prompt":true,"limit_thinking":true})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A<|im_end|>
<|im_start|>assistant
)fixture"},
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true,"limit_thinking":true})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
A<|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true,"limit_thinking":false})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A<|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
  };
  ExpectReferencePrompts(source, cases, true);
}

TEST(TemplateAnalysisTest, MixedToolBoundariesMatchJinja2) {
  constexpr std::string_view source = R"fixture(
{%- for m in messages -%}
  {{- '<|im_start|>' + m.role + '\n' -}}
  {%- if m.role == 'assistant' and m.reasoning_content -%}
    {{- '<think>' + m.reasoning_content + '</think>' -}}
  {%- endif -%}
  {{- m.content -}}
  {%- if m.role == 'assistant' and m.tool_calls -%}
    {%- for call in m.tool_calls -%}
      {%- set fn = call.function -%}
      {%- if fn.arguments is mapping -%}
        {%- if loop.first -%}
          {%- if m.content | trim -%}{{- '\n\n<tool_call>\n<function=' -}}
          {%- else -%}{{- '<tool_call>\n<function=' -}}{%- endif -%}
        {%- else -%}{{- '\n<tool_call>\n<function=' -}}{%- endif -%}
        {{- fn.name + '>\n' -}}
        {%- for key in fn.arguments -%}
          {{- '<parameter=' + key + '>\n' + fn.arguments[key] + '\n</parameter>\n' -}}
        {%- endfor -%}
        {{- '</function>\n</tool_call>' -}}
      {%- else -%}
        {%- if loop.first -%}
          {%- if m.content | trim -%}{{- '\n\n<tool_call>\n' -}}
          {%- else -%}{{- '<tool_call>\n' -}}{%- endif -%}
        {%- else -%}{{- '\n<tool_call>\n' -}}{%- endif -%}
        {{- '{"name": ' + (fn.name | tojson) + ', "arguments": ' + fn.arguments + '}\n</tool_call>' -}}
      {%- endif -%}
    {%- endfor -%}
  {%- endif -%}
  {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}
)fixture";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A

<tool_call>
<function=find>
<parameter=p>
X
</parameter>
</function>
</tool_call>
<tool_call>
<function=open>
<parameter=q>
Y
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":"{\"p\": \"X\"}"}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think><tool_call>
{"name": "find", "arguments": {"p": "X"}}
</tool_call>
<tool_call>
<function=open>
<parameter=q>
Y
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
  };
  ExpectReferencePrompts(source, cases, true, true);
}

// Golden prompts rendered with Jinja2 3.1.6 and trim_blocks/lstrip_blocks.
TEST(TemplateAnalysisTest, ReasoningClosePrefilledByComplementaryGuard) {
  constexpr std::string_view source =
      R"JINJA({%- set enable_thinking = enable_thinking | default(true) -%}
{%- if enable_thinking -%}
  {%- set frame_style = 'active' -%}
{%- else -%}
  {%- set frame_style = 'closed' -%}
{%- endif -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
  {%- set thought = m.reasoning_content | default('') | trim -%}
  {{- '<assistant><reflect>' -}}
  {%- if frame_style == 'closed' and not thought -%}
    {{- '</reflect>' -}}
    {%- set frame = '' -%}
  {%- else -%}
    {%- set frame = thought + '</reflect>' -%}
  {%- endif -%}
  {{- frame + m.content -}}
  {{- '</turn>' -}}
{%- else -%}
  {{- '<' + m.role + '>' + m.content + '</turn>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<assistant><reflect>' -}}
  {%- if frame_style == 'closed' -%}{{- '</reflect>' -}}{%- endif -%}
{%- endif -%})JINJA";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"JSON({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"First?"},{"role":"assistant","content":"One."},{"role":"user","content":"Then?"},{"role":"assistant","content":"Two.","reasoning_content":"  Count.  "},{"role":"user","content":"Next?"}],"enable_thinking":false,"add_generation_prompt":true})JSON",
       R"TEXT(<system>Be brief.</turn><user>First?</turn><assistant><reflect></reflect>One.</turn><user>Then?</turn><assistant><reflect>Count.</reflect>Two.</turn><user>Next?</turn><assistant><reflect></reflect>)TEXT"},
      {R"JSON({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"First?"},{"role":"assistant","content":"One."},{"role":"user","content":"Then?"},{"role":"assistant","content":"Two.","reasoning_content":"  Count.  "},{"role":"user","content":"Next?"}],"enable_thinking":true,"add_generation_prompt":true})JSON",
       R"TEXT(<system>Be brief.</turn><user>First?</turn><assistant><reflect></reflect>One.</turn><user>Then?</turn><assistant><reflect>Count.</reflect>Two.</turn><user>Next?</turn><assistant><reflect>)TEXT"},
      {R"JSON({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"First?"},{"role":"assistant","content":"One."},{"role":"user","content":"Then?"},{"role":"assistant","content":"Two.","reasoning_content":"  Count.  "},{"role":"user","content":"Next?"}],"enable_thinking":false,"add_generation_prompt":false})JSON",
       R"TEXT(<system>Be brief.</turn><user>First?</turn><assistant><reflect></reflect>One.</turn><user>Then?</turn><assistant><reflect>Count.</reflect>Two.</turn><user>Next?</turn>)TEXT"},
  };
  ExpectReferencePrompts(source, cases, true, true);
}

TEST(TemplateAnalysisTest, PrivateHistoryValidationMatchesJinja2) {
  constexpr std::string_view source = R"fixture(
{%- set ns = namespace(index=0) -%}
{%- for m in messages -%}
  {%- if m.role != 'system' and not (m.role == 'tool' or m.get('tool_calls')) -%}
    {%- if (m.role == 'user') != (ns.index % 2 == 0) -%}
      {{- raise_exception('roles must alternate') -}}
    {%- endif -%}
    {%- set ns.index = ns.index + 1 -%}
  {%- endif -%}
{%- endfor -%}

{%- for m in messages -%}
  {{- '<|im_start|>' + m.role + '\n' -}}
  {%- if m.role == 'assistant' and m.reasoning_content -%}
    {{- '<think>' + m.reasoning_content + '</think>' -}}
  {%- endif -%}
  {{- m.content -}}
  {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}
)fixture";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R","tool_calls":[{"function":{"name":"find","arguments":{"p":"X"}}},{"function":{"name":"open","arguments":{"q":"Y"}}}]},{"role":"tool","content":"T"},{"role":"assistant","content":"DONE"},{"role":"user","content":"NEXT"}],"add_generation_prompt":true})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A<|im_end|>
<|im_start|>tool
T<|im_end|>
<|im_start|>assistant
DONE<|im_end|>
<|im_start|>user
NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
  };
  ExpectReferencePrompts(source, cases, true);
}

TEST(TemplateAnalysisTest, PreviousRoleScanMatchesJinja2) {
  constexpr std::string_view source = R"fixture(
{%- for m in messages -%}
    {%- if m.role != 'tool' -%}
        {%- set previous = namespace(role=none, found=false) -%}
        {%- if loop.index0 > 0 -%}
            {%- for j in range(loop.index0 - 1, -1, -1) -%}
                {%- if not previous.found -%}
                    {%- if messages[j].role != 'tool' -%}
                        {%- set previous.role = messages[j].role -%}
                        {%- set previous.found = true -%}
                    {%- endif -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '<|im_start|>' + m.role + '\n' -}}
        {%- if m.role == 'assistant' and previous.role == 'assistant' -%}
            {{- 'follow-up:' -}}
        {%- endif -%}
        {%- if m.role == 'assistant' and m.reasoning_content -%}
            {{- '<think>' + m.reasoning_content + '</think>' -}}
        {%- endif -%}
        {{- m.content + '<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}
)fixture";
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"fixture({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A","reasoning_content":"R"},{"role":"tool","content":"T"},{"role":"assistant","content":"NEXT"}],"add_generation_prompt":true})fixture",
       R"fixture(<|im_start|>system
S<|im_end|>
<|im_start|>user
U<|im_end|>
<|im_start|>assistant
<think>R</think>A<|im_end|>
<|im_start|>assistant
follow-up:NEXT<|im_end|>
<|im_start|>assistant
)fixture"},
  };
  ExpectReferencePrompts(source, cases, true);
}

TEST(TemplateAnalysisTest, RetainedSplitSegmentsMatchJinja2) {
  constexpr std::string_view source = R"jinja(
{%- set split = namespace(reasoning='', content='') -%}
{%- for part in text.split('</think>') -%}
  {%- if loop.first -%}
    {%- set split.reasoning = (part.split('<think>')|last).strip('\n') -%}
  {%- else -%}
    {%- set split.content = part.strip('\n') -%}
  {%- endif -%}
{%- endfor -%}
{{- split.reasoning ~ '|' ~ split.content -}}
)jinja";
  constexpr auto input =
      R"({"text":"ignored<think>earlier<think>\nfirst\n</think>middle</think>\nlast\n"})";
  GeneratedTemplate product;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "retained-split.jinja", &product, &diagnostic))
      << diagnostic.message;
  for (bool bytecode : {false, true}) {
    std::unique_ptr<PreparedTemplate> renderer;
    std::string error, output;
    ASSERT_TRUE(PreparedTemplate::Prepare(product, Root().string(), {},
                                          bytecode, &renderer, &error))
        << error;
    ASSERT_TRUE(renderer->Render(input, &output, &error)) << error;
    EXPECT_EQ(output, "first|last");
  }
}

TEST(TemplateAnalysisTest, MiniMaxStockTemplateMatchesJinja2) {
  std::ifstream stream(
      Root() /
      "lib/text/testing/fixtures/chat_templates/minimax/44ec5484.jinja");
  ASSERT_TRUE(stream);
  std::string line;
  for (int i = 0; i < 2; ++i)
    ASSERT_TRUE(std::getline(stream, line));
  const std::string source((std::istreambuf_iterator<char>(stream)), {});
  // Jinja2 3.1.6 with trim_blocks, lstrip_blocks and the Transformers
  // tojson filter. Preserve whitespace and stock tool framing byte for byte.
  const struct {
    const char *name;
    const char *environment;
    const char *expected;
    bool succeeds;
  } cases[] = {
      {"generation prompt",
       R"minimax({"messages":[{"role":"user","content":"Now?"}],"add_generation_prompt":true})minimax",
       R"minimax(]~!b[]~b]system
You are a helpful assistant.[e~[
]~b]user
Now?[e~[
]~b]ai
<think>
)minimax",
       true},
      {"last user visibility",
       R"minimax({"messages":[{"role":"system","content":"Be concise.","current_date":"2026-12-10"},{"role":"user","content":"Before?"},{"role":"assistant","content":"Then.","reasoning_content":"hidden"},{"role":"user","content":"Now?"},{"role":"assistant","content":"Now.","reasoning_content":"visible"}]})minimax",
       R"minimax(]~!b[]~b]system
Be concise.
Current date: 2026-12-10[e~[
]~b]user
Before?[e~[
]~b]ai
Then.[e~[
]~b]user
Now?[e~[
]~b]ai
<think>
visible
</think>

Now.[e~[
)minimax",
       true},
      {"loop-local reasoning split",
       R"minimax({"messages":[{"role":"user","content":"Now?"},{"role":"assistant","content":"<think>first</think>middle</think>last"}]})minimax",
       R"minimax(]~!b[]~b]system
You are a helpful assistant.[e~[
]~b]user
Now?[e~[
]~b]ai
<think>first</think>middle</think>last[e~[
)minimax",
       true},
      {"tool calls and grouped results",
       R"minimax({"messages":[{"role":"user","content":"Now?"},{"role":"assistant","content":"Looking.","reasoning_content":"choose tool","tool_calls":[{"function":{"name":"lookup","arguments":{"city":"Paris","days":[1,2],"days_only":true}}}]},{"role":"tool","content":"sunny"},{"role":"tool","content":[{"output":"warm"},{"type":"text","text":"dry"}]}],"add_generation_prompt":true})minimax",
       R"minimax(]~!b[]~b]system
You are a helpful assistant.[e~[
]~b]user
Now?[e~[
]~b]ai
<think>
choose tool
</think>

Looking.
<minimax:tool_call>
<invoke name="lookup">
<parameter name="city">Paris</parameter>
<parameter name="days">[1, 2]</parameter>
<parameter name="days_only">true</parameter>
</invoke>
</minimax:tool_call>
[e~[
]~b]tool
<response>sunny</response>
<response>warm
</response>
<response>dry
</response>[e~[
]~b]ai
<think>
)minimax",
       true},
      {"missing preceding tool call",
       R"minimax({"messages":[{"role":"user","content":"Now?"},{"role":"tool","content":"unexpected"}]})minimax",
       R"minimax(Message has tool role, but there was no previous assistant message with a tool call!)minimax",
       false},
  };

  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    const auto options = Options(bytecode);
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, "tokenizer.chat_template", {},
                                  options, &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ' '
        << diagnostic.message;
    std::unique_ptr<PreparedTemplate> renderer;
    std::string error;
    ASSERT_TRUE(PreparedTemplate::Prepare(result.renderer, options.helper_root,
                                          {}, bytecode, &renderer, &error))
        << error;
    for (const auto &test : cases) {
      SCOPED_TRACE(test.name);
      std::string output;
      if (test.succeeds) {
        ASSERT_TRUE(renderer->Render(test.environment, &output, &error))
            << error;
        EXPECT_EQ(output, test.expected);
      } else {
        EXPECT_FALSE(renderer->Render(test.environment, &output, &error));
        EXPECT_NE(error.find(test.expected), std::string::npos) << error;
      }
    }
    TextTurnControls controls;
    EXPECT_TRUE(EmitTextTurnControls(source, "tokenizer.chat_template",
                                     result.format, {}, &controls, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ' '
        << diagnostic.message;
  }

  // An emitting split loop must still be analyzed as a repeated sequence.
  std::string emitting = source;
  constexpr std::string_view split_loop = "{%- for part in parts %}";
  const auto start = emitting.find(split_loop);
  ASSERT_NE(start, std::string::npos);
  emitting.insert(start + split_loop.size(), "{{- part -}}");
  AnalyzedTemplate rejected;
  Diagnostic diagnostic;
  EXPECT_FALSE(CompileAndAnalyze(emitting, "emitting-split.jinja", {},
                                 Options(false), &rejected, &diagnostic));
  EXPECT_NE(diagnostic.message.find("unsupported repeated semantic sequence"),
            std::string::npos)
      << diagnostic.message;
}

TEST(TemplateAnalysisTest,
     NumericEffortMapKeepsNativeOptionsAndRawInputsDistinct) {
  std::ifstream stream(
      Root() /
      "lib/text/testing/fixtures/chat_templates/inkling2/53a9035f.jinja");
  ASSERT_TRUE(stream);
  const std::string source((std::istreambuf_iterator<char>(stream)), {});
  {
    constexpr bool bytecode = false;
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, "numeric-effort.jinja", {},
                                  Options(bytecode), &result, &diagnostic))
        << diagnostic.message;
    EXPECT_TRUE(result.reasoning.enabled);
    EXPECT_EQ(result.reasoning.effort_mask, 127);
    EXPECT_EQ(result.reasoning.default_effort,
              4); // Unique label for numeric0.9.
  }
  for (
      const auto &[from, to] : std::vector<std::pair<std::string, std::string>>{
          {"else 0.9 -%}", "else 0.99 -%}"},
          {"{%- macro emit_thinking_effort() -%}",
           "{% set effort_map=effort_map %}{%- macro emit_thinking_effort() -%}"}}) {
    auto changed = source;
    const auto at = changed.find(from);
    ASSERT_NE(at, std::string::npos);
    changed.replace(at, from.size(), to);
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileAndAnalyze(changed, "unsafe-effort.jinja", {},
                                   Options(false), &result, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(TemplateAnalysisTest, ToolResultFlushPreservesAssistantFormat) {
  const std::string source = R"jinja(
{%- set order = namespace(messages=[], pending=[]) -%}
{%- for message in messages + [none] -%}
  {%- if message is none or message.get('role') != 'tool' -%}
    {%- if sort_results -%}
      {%- set order.pending = order.pending | sort(attribute='position') -%}
    {%- endif -%}
    {%- for item in order.pending -%}
      {%- set order.messages = order.messages + [item.message] -%}
    {%- endfor -%}
    {%- set order.pending = [] -%}
    {%- if message is not none -%}
      {%- set order.messages = order.messages + [message] -%}
    {%- endif -%}
  {%- else -%}
    {%- set order.pending = order.pending + [{'position': message.position, 'message': message}] -%}
  {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
)jinja" + std::string(kPlain);
  const auto options = Options(false);
  TextFormatBindings bindings;
  bindings.strings["bos_token"] = "";
  AnalyzedTemplate result;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileAndAnalyze(source, "tool-flush.jinja", bindings, options,
                                &result, &diagnostic))
      << diagnostic.message;
  std::unique_ptr<PreparedTemplate> renderer;
  std::string error, prompt;
  ASSERT_TRUE(PreparedTemplate::Prepare(result.renderer, options.helper_root,
                                        {}, options.bytecode, &renderer,
                                        &error))
      << error;
  const std::string history =
      R"("bos_token":"","add_generation_prompt":true,"messages":[{"role":"user","content":"go"},{"role":"tool","position":2,"content":"second"},{"role":"tool","position":1,"content":"first"}])";
  ASSERT_TRUE(renderer->Render("{\"sort_results\":true," + history + "}",
                               &prompt, &error))
      << error;
  EXPECT_LT(prompt.find("<turn>tool:first"), prompt.find("<turn>tool:second"));
  ASSERT_TRUE(renderer->Render("{\"sort_results\":false," + history + "}",
                               &prompt, &error))
      << error;
  EXPECT_LT(prompt.find("<turn>tool:second"), prompt.find("<turn>tool:first"));
  std::string dropping = source;
  const auto drain = dropping.find("order.messages + [item.message]");
  ASSERT_NE(drain, std::string::npos);
  dropping.replace(drain, sizeof("order.messages + [item.message]") - 1,
                   "order.messages");
  EXPECT_FALSE(CompileAndAnalyze(dropping, "dropped-tool-result.jinja",
                                 bindings, options, &result, &diagnostic));
}

TEST(TemplateAnalysisTest, NullableEffortKeepsCombinedConflictChecks) {
  const std::string source = R"jinja(
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('high', 'low', 'off') -%}
  {{- raise_exception('invalid effort') -}}
{%- endif -%}
{%- if enable_thinking and reasoning_effort == 'off' -%}
  {{- raise_exception('enabled with off') -}}
{%- elif enable_thinking is not none and not enable_thinking and reasoning_effort not in (none, 'off') -%}
  {{- raise_exception('disabled with active effort') -}}
{%- endif -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- for item in messages -%}
  {{- '<turn>' + item.role + ':' -}}
  {%- if item.role == 'assistant' -%}
    {{- '<think>' + (item.reasoning_content | default('')) + '</think>' -}}
  {%- endif -%}
  {{- item.content + '</turn>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<turn>assistant:<think>' -}}
  {%- if effort == 'off' -%}
    {{- '</think>' -}}
  {%- endif -%}
{%- endif -%}
)jinja";
  const auto options = Options(false);
  AnalyzedTemplate result;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileAndAnalyze(source, "nullable-effort.jinja", {}, options,
                                &result, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(result.reasoning.effort_mask, 20);
  EXPECT_EQ(result.reasoning.default_effort, 4);
  std::unique_ptr<PreparedTemplate> renderer;
  std::string error, prompt;
  ASSERT_TRUE(PreparedTemplate::Prepare(result.renderer, options.helper_root,
                                        {}, options.bytecode, &renderer,
                                        &error))
      << error;
  for (auto [enable, effort, accepted] :
       {std::tuple{"null", "null", true}, std::tuple{"null", "\"off\"", true},
        std::tuple{"true", "\"off\"", false},
        std::tuple{"false", "\"high\"", false},
        std::tuple{"false", "\"off\"", true}}) {
    SCOPED_TRACE(std::string(enable) + "/" + effort);
    const auto input =
        std::string(
            R"({"messages":[{"role":"user","content":"go"}],"add_generation_prompt":true,"enable_thinking":)") +
        enable + ",\"reasoning_effort\":" + effort + "}";
    EXPECT_EQ(renderer->Render(input, &prompt, &error), accepted) << error;
  }
}

TEST(TemplateAnalysisTest, SharedSourceKeepsModesFreshAndProductsOwned) {
  AnalyzedTemplate owned;
  {
    const std::string source =
        "{% set __text_raw_message = 'source value' %}"
        "{% set __text_raw_call = 'source call' %}"
        "{% set __text_target_missing = 0 %}"
        "{% set __text_continued_user_text = 'source text' %}"
        "{% macro echo(value) %}{{ value }}{% endmacro %}"
        "{% for item in messages %}"
        "{{ '<turn>' + item.role + ':' + echo(item.content) + '</turn>' }}"
        "{% endfor %}{% if add_generation_prompt %}"
        "{{ '<turn>assistant:' }}{% endif %}";
    Diagnostic diagnostic;
    std::unique_ptr<SourceTemplate> unit;
    ASSERT_TRUE(
        SourceTemplate::Parse(source, "shared.jinja", &unit, &diagnostic));
    const auto *macro = unit->analysis_macros().at("echo");
    const auto *call = unit->analysis_macro_calls().at(0);
    const auto names = unit->source_names();
    TextFormatAnalysis first, repeated, standalone;
    TextUserContinuation user;
    ASSERT_TRUE(hrx::text::analysis::internal::AnalyzeTextFormat(
        *unit, {}, &first, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(hrx::text::analysis::internal::AnalyzeUserContinuation(
        *unit, {}, first, &user, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(hrx::text::analysis::internal::AnalyzeTextFormat(
        *unit, {}, &repeated, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(
        AnalyzeTextFormat(source, "shared.jinja", {}, &standalone, &diagnostic))
        << diagnostic.message;
    EXPECT_EQ(first.adaptation_message_binding, "__text_raw_message_");
    EXPECT_EQ(first.adaptation_call_binding, "__text_raw_call_");
    EXPECT_NE(user.text_binding, "__text_continued_user_text");
    EXPECT_EQ(first.predicate_bindings, repeated.predicate_bindings);
    EXPECT_EQ(first.alternatives.size(), repeated.alternatives.size());
    for (bool adaptation : {false, true}) {
      GeneratedTemplate before, after, separate;
      auto compile = [&](const TextFormatAnalysis &analysis,
                         GeneratedTemplate *out) {
        return adaptation
                   ? CompileAdaptationSelector(source, "shared.jinja", analysis,
                                               out, &diagnostic)
                   : CompileTemplateSelector(source, "shared.jinja",
                                             analysis.selector_template, out,
                                             &diagnostic);
      };
      ASSERT_TRUE(compile(first, &before)) << diagnostic.message;
      ASSERT_TRUE(compile(repeated, &after)) << diagnostic.message;
      ASSERT_TRUE(compile(standalone, &separate)) << diagnostic.message;
      EXPECT_EQ(before.source, after.source);
      EXPECT_EQ(before.source, separate.source);
      EXPECT_EQ(before.external_bindings, after.external_bindings);
      EXPECT_EQ(before.protected_bindings, after.protected_bindings);
    }
    GeneratedTemplate renderer, separate_renderer;
    ASSERT_TRUE(
        hrx::jinja::internal::CompileTemplate(*unit, &renderer, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(CompileTemplate(source, "shared.jinja", &separate_renderer,
                                &diagnostic));
    EXPECT_EQ(renderer.source, separate_renderer.source);
    EXPECT_EQ(renderer.external_bindings, separate_renderer.external_bindings);
    EXPECT_EQ(renderer.protected_bindings,
              separate_renderer.protected_bindings);
    // This source must not prepare native programs during construction.
    const TemplateAnalysisOptions unused{"/unavailable", "/unavailable", false};
    ASSERT_TRUE(internal::AnalyzeTemplate(*unit, renderer, {}, unused, &owned,
                                          &diagnostic))
        << diagnostic.message;
    AnalyzedTemplate separate;
    ASSERT_TRUE(AnalyzeTemplate(source, "shared.jinja", separate_renderer, {},
                                unused, &separate, &diagnostic))
        << diagnostic.message;
    ASSERT_TRUE(owned.continuation.has_value())
        << owned.continuation_diagnostic.message;
    ASSERT_TRUE(separate.continuation.has_value())
        << separate.continuation_diagnostic.message;
    EXPECT_EQ(owned.selector.source, separate.selector.source);
    EXPECT_EQ(owned.adaptation_selector.source,
              separate.adaptation_selector.source);
    EXPECT_EQ(owned.continuation->renderer.source,
              separate.continuation->renderer.source);
    EXPECT_EQ(owned.continuation->text_binding, user.text_binding);
    EXPECT_EQ(owned.continuation->assistant_closure, user.assistant_closure);
    EXPECT_EQ(unit->analysis_macros().at("echo"), macro);
    EXPECT_EQ(unit->analysis_macro_calls().at(0), call);
    EXPECT_EQ(unit->source_names(), names);
  }
  // Both the caller's source storage and its indexed AST owner are gone before
  // any native preparation/execution of the retained generated products.
  {
    constexpr bool bytecode = false;
    const auto options = Options(bytecode);
    std::unique_ptr<PreparedTemplate> renderer, selector, adaptation, user;
    std::string error;
    for (const auto &[generated, prepared] :
         std::vector<std::pair<const GeneratedTemplate *,
                               std::unique_ptr<PreparedTemplate> *>>{
             {&owned.renderer, &renderer},
             {&owned.selector, &selector},
             {&owned.adaptation_selector, &adaptation},
             {&owned.continuation->renderer, &user}})
      ASSERT_TRUE(PreparedTemplate::Prepare(*generated, options.helper_root,
                                            options.scratch_parent, bytecode,
                                            prepared, &error))
          << error;
    constexpr std::string_view environment =
        R"({"messages":[{"role":"user","content":"U"}],"add_generation_prompt":true})";
    std::string rendered;
    ASSERT_TRUE(renderer->Render(environment, &rendered, &error)) << error;
    EXPECT_EQ(rendered, "<turn>user:U</turn><turn>assistant:");
    int64_t id = -1, mode = -1;
    ASSERT_TRUE(selector->SelectFormat(environment, &id, &mode, &error))
        << error;
    ASSERT_GE(id, 0);
    ASSERT_LT(static_cast<size_t>(id), owned.format.alternatives.size());
    const auto &format = owned.format.alternatives[id];
    EXPECT_EQ(format.generation_prefix, "<turn>assistant:");
    EXPECT_EQ(format.assistant_header, "<turn>assistant:");
    EXPECT_EQ(format.frame_suffix, "</turn>");
    EXPECT_EQ(mode, 0);
    ASSERT_TRUE(adaptation->SelectAdaptation(
        environment, R"({"role":"user","content":"U"})", 0, "", 0, false, &id,
        &mode, &error))
        << error;
    EXPECT_EQ(id, 0);
    EXPECT_EQ(mode, 0);
    ASSERT_TRUE(
        user->Render("{\"" + owned.continuation->text_binding + "\":\"NEXT\"}",
                     &rendered, &error))
        << error;
    EXPECT_EQ(rendered, "<turn>user:NEXT</turn><turn>assistant:");
  }
}

TEST(TemplateAnalysisTest, NoEffortDiscoveryStillBuildsUserWithoutNativeSetup) {
  std::ifstream stream(
      Root() / "lib/text/testing/fixtures/chat_templates/qwen3/5da44855.jinja");
  ASSERT_TRUE(stream);
  const std::string reasoning_source(std::istreambuf_iterator<char>(stream),
                                     {});
  const auto effort_without_reasoning =
      std::string("{% set effort = reasoning_effort | default('high') %}") +
      kPlain;
  for (const auto &source :
       {std::string(kPlain), reasoning_source, effort_without_reasoning}) {
    GeneratedTemplate input;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate(source, "no-effort.jinja", &input, &diagnostic))
        << diagnostic.message;
    if (source == effort_without_reasoning)
      EXPECT_NE(std::find(input.external_bindings.begin(),
                          input.external_bindings.end(), "reasoning_effort"),
                input.external_bindings.end());
    {
      constexpr bool bytecode = false;
      auto options = Options(bytecode);
      options.helper_root += "/does-not-exist";
      options.scratch_parent += "/does-not-exist";
      AnalyzedTemplate result;
      ASSERT_TRUE(AnalyzeTemplate(source, "no-effort.jinja", input, {}, options,
                                  &result, &diagnostic))
          << diagnostic.message;
      EXPECT_EQ(result.reasoning.enabled, source == reasoning_source);
      EXPECT_EQ(result.reasoning.effort_mask, 0);
      EXPECT_EQ(result.reasoning.default_effort, 0);
      ASSERT_TRUE(result.continuation.has_value())
          << result.continuation_diagnostic.message;
      EXPECT_FALSE(result.continuation->renderer.source.empty());
    }
  }
}

TEST(TemplateAnalysisTest,
     QualificationRejectsInconsistentProductsAndKeepsReport) {
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(kPlain, "qualification.jinja", &input, &diagnostic));
  TextFormatBindings globals;
  globals.strings["bos_token"] = "GGUF-BOS";
  {
    constexpr bool bytecode = false;
    AnalyzedTemplate result;
    ASSERT_TRUE(AnalyzeTemplate(kPlain, "qualification.jinja", input, globals,
                                Options(bytecode), &result, &diagnostic))
        << diagnostic.message;
    for (auto &format : result.format.alternatives)
      format.generation_prefix = "not-the-original-generation-prefix";
    TemplateQualification report;
    report.validated_probe_count = 101;
    EXPECT_FALSE(QualifyTemplate(kPlain, "qualification.jinja", globals, result,
                                 Options(bytecode), &report, &diagnostic));
    EXPECT_NE(diagnostic.message.find("generation prefix/startup disagrees"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_EQ(report.validated_probe_count, 101u);
    EXPECT_EQ(result.renderer.source, input.source);
  }
}

TEST(TemplateAnalysisTest, CompleteCoverageStillChecksRestOfRouteCandidate) {
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(kPlain, "candidate-entry.jinja", &input, &diagnostic));
  TextFormatBindings globals;
  globals.strings["bos_token"] = "GGUF-BOS";
  {
    constexpr bool bytecode = false;
    AnalyzedTemplate result;
    ASSERT_TRUE(AnalyzeTemplate(kPlain, "candidate-entry.jinja", input, globals,
                                Options(bytecode), &result, &diagnostic))
        << diagnostic.message;
    ASSERT_EQ(result.format.alternatives.size(), 2u);
    const size_t completed =
        result.format.alternatives[0].generation_prefix.empty() ? 0 : 1;
    const size_t live = 1 - completed;
    const size_t extra = result.format.alternatives.size();
    // This test-only route is absent from the original source's independent
    // controls. Its first context completes coverage, but its next
    // tools-defined context deliberately returns an invalid route and must
    // still be checked.
    result.format.alternatives.push_back(result.format.alternatives[completed]);
    result.renderer.external_bindings.push_back("extra_route");
    Expr route;
    route.kind = Expr::Kind::Name;
    route.text = "extra_route";
    Expr prompt;
    prompt.kind = Expr::Kind::Name;
    prompt.text = "add_generation_prompt";
    Expr no_prompt;
    no_prompt.kind = Expr::Kind::Unary;
    no_prompt.text = "not";
    no_prompt.args.push_back(std::move(prompt));
    result.format.format_route_guards.push_back({route, no_prompt});
    const std::string selector_source =
        "{% if add_generation_prompt | default(true) %}{{ [" +
        std::to_string(live) +
        ",0] }}{% elif extra_route | default(false) %}"
        "{% if tools is defined %}{{ [" +
        std::to_string(extra + 1) + ",0] }}{% else %}{{ [" +
        std::to_string(extra) + ",0] }}{% endif %}{% else %}{{ [" +
        std::to_string(completed) + ",0] }}{% endif %}";
    Template selector;
    ASSERT_TRUE(ParseTemplate(selector_source, &selector, &diagnostic));
    ASSERT_TRUE(CompileTemplateSelector(selector_source,
                                        "candidate-entry.jinja", selector,
                                        &result.selector, &diagnostic))
        << diagnostic.message;
    TemplateQualification report;
    report.validated_probe_count = 101;
    EXPECT_FALSE(QualifyTemplate(kPlain, "candidate-entry.jinja", globals,
                                 result, Options(bytecode), &report,
                                 &diagnostic));
    EXPECT_NE(diagnostic.message.find("invalid format/startup"),
              std::string::npos)
        << diagnostic.message;
    EXPECT_EQ(report.validated_probe_count, 101u);
  }
}

TEST(TemplateAnalysisTest, OrderedContextDiscoveryStopsWithoutCoverage) {
  GeneratedTemplate input;
  Template original;
  TextFormatAnalysis analysis;
  TextFormatBindings globals;
  globals.strings["bos_token"] = "IMMUTABLE-GGUF-GLOBAL";
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(kPlain, "ordered.jinja", &input, &diagnostic));
  ASSERT_TRUE(ParseTemplate(kPlain, &original, &diagnostic));
  ASSERT_TRUE(AnalyzeTextFormat(kPlain, "ordered.jinja", globals, &analysis,
                                &diagnostic))
      << diagnostic.message;
  std::vector<std::pair<int, int>> observed;
  ASSERT_TRUE(internal::VisitTemplateInputs(
      original, input, analysis, globals,
      [&](const internal::TemplateInput &candidate) {
        EXPECT_EQ(candidate.candidate_index, 0u);
        EXPECT_FALSE(candidate.route_candidate);
        EXPECT_EQ(candidate.environment.at("bos_token"),
                  internal::Quote("IMMUTABLE-GGUF-GLOBAL"));
        observed.emplace_back(candidate.history_kind, candidate.tools_kind);
        return observed.size() == 5 ? internal::InputVisit::Stop
                                    : internal::InputVisit::Continue;
      }));
  EXPECT_EQ(observed, (std::vector<std::pair<int, int>>{
                          {0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 0}}));
}

TEST(TemplateAnalysisTest, FirstActiveEffortContextControlsSuccessOrFailure) {
  const auto original = OriginalSpark();
  ASSERT_FALSE(original.empty());
  for (bool reject_first : {false, true}) {
    // The default context has absent tools. Its full finite effort domain is
    // valid only in the success case; later tool contexts have the inverse
    // behavior, so searching past the first active context changes the result.
    const std::string prefix =
        std::string("{% if tools is ") +
        (reject_first ? "undefined" : "defined") +
        " and reasoning_effort is defined and reasoning_effort == 'low' %}"
        "{{ raise_exception('this context rejects low effort') }}{% endif %}";
    const auto source = prefix + original;
    GeneratedTemplate input;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        CompileTemplate(source, "first-active.jinja", &input, &diagnostic))
        << diagnostic.message;
    {
      constexpr bool bytecode = false;
      AnalyzedTemplate result;
      result.renderer.source = "previous-product";
      const bool analyzed =
          AnalyzeTemplate(source, "first-active.jinja", input, {},
                          Options(bytecode), &result, &diagnostic);
      if (reject_first) {
        EXPECT_FALSE(analyzed);
        EXPECT_EQ(result.renderer.source, "previous-product");
        EXPECT_NE(diagnostic.message.find("effort admission disagrees"),
                  std::string::npos)
            << diagnostic.message;
      } else {
        ASSERT_TRUE(analyzed) << diagnostic.message;
        EXPECT_TRUE(result.reasoning.enabled);
        EXPECT_EQ(result.reasoning.effort_mask, 20);
        EXPECT_EQ(result.reasoning.default_effort, 4);
      }
    }
  }
}

TEST(TemplateAnalysisTest, DeadEffortRewritePreservesEffortGuard) {
  auto source = OriginalSpark();
  const auto guard =
      source.find("{%- if resolved_reasoning_effort not in ('high', 'low') %}");
  ASSERT_NE(guard, std::string::npos);
  source.insert(guard, "{%- if false %}"
                       "{%- set resolved_reasoning_effort = 'rewritten' %}"
                       "{%- endif %}");
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, "dead-effort.jinja", &input, &diagnostic))
      << FormatDiagnostic(diagnostic);
  for (bool bytecode : {false, true}) {
    SCOPED_TRACE(bytecode);
    AnalyzedTemplate result;
    ASSERT_TRUE(AnalyzeTemplate(source, "dead-effort.jinja", input, {},
                                Options(bytecode), &result, &diagnostic))
        << FormatDiagnostic(diagnostic);
    EXPECT_TRUE(result.reasoning.enabled);
    EXPECT_EQ(result.reasoning.effort_mask, 20);
    EXPECT_EQ(result.reasoning.default_effort, 4);
  }
}

TEST(TemplateAnalysisTest, EffortPreparationFailurePreservesProducts) {
  const auto source = OriginalSpark();
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "effort-prepare.jinja", &input, &diagnostic));
  auto options = Options(false);
  options.helper_root += "/does-not-exist";
  AnalyzedTemplate result;
  result.renderer.source = "previous-product";
  EXPECT_FALSE(AnalyzeTemplate(source, "effort-prepare.jinja", input, {},
                               options, &result, &diagnostic));
  EXPECT_EQ(result.renderer.source, "previous-product");
  EXPECT_EQ(diagnostic.source_name, "effort-prepare.jinja");
  EXPECT_NE(diagnostic.message.find("prepare compiled template analysis"),
            std::string::npos)
      << diagnostic.message;
}

TEST(TemplateAnalysisTest, InactiveEffortGuardExhaustionDoesNotPublishFacts) {
  auto source = OriginalSpark();
  const std::string guard =
      "{%- if resolved_reasoning_effort not in ('high', 'low') %}";
  const auto begin = source.find(guard);
  ASSERT_NE(begin, std::string::npos);
  const std::string end_tag = "{%- endif %}";
  const auto end = source.find(end_tag, begin);
  ASSERT_NE(end, std::string::npos);
  source.insert(end + end_tag.size(), end_tag);
  source.insert(begin, "{%- if false %}");
  GeneratedTemplate input;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      CompileTemplate(source, "inactive-effort.jinja", &input, &diagnostic))
      << diagnostic.message;
  {
    constexpr bool bytecode = false;
    AnalyzedTemplate result;
    result.renderer.source = "previous-product";
    EXPECT_FALSE(AnalyzeTemplate(source, "inactive-effort.jinja", input, {},
                                 Options(bytecode), &result, &diagnostic));
    EXPECT_EQ(result.renderer.source, "previous-product");
    EXPECT_NE(diagnostic.message.find("no source-valid reasoning context"),
              std::string::npos)
        << diagnostic.message;
  }
}

TEST(TemplateAnalysisTest, ExecutesOwnedProductsAndCleansPreparedPrograms) {
  TextFormatBindings globals;
  globals.strings["bos_token"] = "EXPLICIT_GGUF_GLOBAL";
  GeneratedTemplate input;
  Diagnostic compile_diagnostic;
  ASSERT_TRUE(
      CompileTemplate(kPlain, "ordinary.jinja", &input, &compile_diagnostic));
  input.source += "\n// caller-owned compiled renderer\n";
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    const auto options = Options(bytecode);
    const auto count_children = [&] {
      return static_cast<size_t>(std::distance(
          std::filesystem::directory_iterator(options.scratch_parent),
          std::filesystem::directory_iterator()));
    };
    const auto before = count_children();
    AnalyzedTemplate result;
    TemplateQualification qualification;
    Diagnostic diagnostic;
    ASSERT_TRUE(AnalyzeTemplate(kPlain, "ordinary.jinja", input, globals,
                                options, &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ':'
        << diagnostic.message;
    ASSERT_FALSE(result.format.alternatives.empty());
    EXPECT_EQ(result.format.alternatives[0].assistant_header,
              "<turn>assistant:");
    EXPECT_EQ(result.format.alternatives[0].frame_suffix, "</turn>");
    EXPECT_EQ(result.format.alternatives[0].tools.kind, TextToolKind::None);
    ASSERT_TRUE(QualifyTemplate(kPlain, "ordinary.jinja", globals, result,
                                options, &qualification, &diagnostic))
        << diagnostic.message;
    EXPECT_GE(qualification.validated_probe_count, 2u);
    EXPECT_FALSE(result.renderer.source.empty());
    EXPECT_EQ(result.renderer.source, input.source);
    EXPECT_FALSE(result.selector.source.empty());
    EXPECT_FALSE(result.adaptation_selector.source.empty());
    EXPECT_EQ(count_children(), before);
  }
}

TEST(TemplateAnalysisTest, RetainedQualificationProgramsOwnAndPreserveState) {
  TextFormatBindings globals;
  globals.strings["bos_token"] = "BORROWED";
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    const auto options = Options(bytecode);
    const auto count_children = [&] {
      return static_cast<size_t>(std::distance(
          std::filesystem::directory_iterator(options.scratch_parent),
          std::filesystem::directory_iterator()));
    };
    const auto before = count_children();
    {
      AnalyzedTemplate result;
      TemplateQualification qualification;
      Diagnostic diagnostic;
      ASSERT_TRUE(CompileAndAnalyze(kPlain, "retained.jinja", globals, options,
                                    &result, &diagnostic))
          << diagnostic.message;
      QualifiedTemplatePrograms programs;
      ASSERT_TRUE(QualifyTemplate(kPlain, "retained.jinja", globals, result,
                                  options, &qualification, &diagnostic,
                                  &programs))
          << diagnostic.message;
      EXPECT_GE(qualification.validated_probe_count, 2u);
      ASSERT_NE(programs.renderer, nullptr);
      ASSERT_NE(programs.selector, nullptr);
      const auto *renderer = programs.renderer.get();
      const auto *selector = programs.selector.get();
      EXPECT_EQ(count_children(), before);
      const auto check_programs = [&] {
        const char *environment = "{\"bos_token\":\"BORROWED\",\"messages\":["
                                  "{\"role\":\"user\",\"content\":\"Hi\"}],"
                                  "\"add_generation_prompt\":true}";
        std::string rendered, error;
        ASSERT_TRUE(programs.renderer->Render(environment, &rendered, &error))
            << error;
        EXPECT_EQ(rendered, "BORROWED<turn>user:Hi</turn><turn>assistant:");
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(
            programs.selector->SelectFormat(environment, &id, &mode, &error))
            << error;
        EXPECT_GE(id, 0);
        EXPECT_EQ(mode, 0);
      };
      check_programs();
      qualification.validated_probe_count = 101;
      auto missing_helpers = options;
      missing_helpers.helper_root += "/missing-helper-root";
      EXPECT_FALSE(QualifyTemplate(kPlain, "retained.jinja", globals, result,
                                   missing_helpers, &qualification, &diagnostic,
                                   &programs));
      EXPECT_NE(diagnostic.message.find("prepare compiled template analysis"),
                std::string::npos);
      EXPECT_EQ(qualification.validated_probe_count, 101u);
      EXPECT_EQ(programs.renderer.get(), renderer);
      EXPECT_EQ(programs.selector.get(), selector);
      check_programs();
      for (auto &format : result.format.alternatives)
        format.generation_prefix = "not-the-original-generation-prefix";
      EXPECT_FALSE(QualifyTemplate(kPlain, "retained.jinja", globals, result,
                                   options, &qualification, &diagnostic,
                                   &programs));
      EXPECT_NE(diagnostic.message.find("generation prefix/startup disagrees"),
                std::string::npos);
      EXPECT_EQ(qualification.validated_probe_count, 101u);
      EXPECT_EQ(programs.renderer.get(), renderer);
      EXPECT_EQ(programs.selector.get(), selector);
      EXPECT_EQ(count_children(), before);
      check_programs();
    }
    EXPECT_EQ(count_children(), before);
  }
}

TEST(TemplateAnalysisTest, PreparationFailurePreservesAllOwnedOutputs) {
  GeneratedTemplate input;
  AnalyzedTemplate result;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(kPlain, "ordinary.jinja", &input, &diagnostic));
  ASSERT_TRUE(AnalyzeTemplate(kPlain, "ordinary.jinja", input, {},
                              Options(false), &result, &diagnostic))
      << diagnostic.message;
  const auto previous_source = result.renderer.source;
  TemplateQualification qualification;
  qualification.validated_probe_count = 101;
  auto options = Options(false);
  options.helper_root += "/missing-helper-root";
  EXPECT_FALSE(QualifyTemplate(kPlain, "ordinary.jinja", {}, result, options,
                               &qualification, &diagnostic));
  EXPECT_EQ(result.renderer.source, previous_source);
  EXPECT_EQ(qualification.validated_probe_count, 101u);
  EXPECT_EQ(diagnostic.source_name, "ordinary.jinja");
  EXPECT_NE(diagnostic.message.find("prepare compiled template analysis"),
            std::string::npos);
}

TEST(TemplateAnalysisTest, CompletionDoesNotReuseLiveGenerationTail) {
  const std::string source =
      "{% for item in messages %}"
      "{{ '<turn>' + item.role + ':' + item.content + '</turn>' }}"
      "{% endfor %}{% if add_generation_prompt %}"
      "{% if messages|length > 1 %}{{ '\\n' }}{% endif %}"
      "{{ '<turn>assistant:' }}{% endif %}";
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, "history-generation.jinja", {},
                                  Options(bytecode), &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ':'
        << diagnostic.message;
    bool short_history = false, long_history = false;
    for (const auto &format : result.format.alternatives) {
      short_history |= format.generation_prefix == "<turn>assistant:";
      long_history |= format.generation_prefix == "\n<turn>assistant:";
    }
    EXPECT_TRUE(short_history);
    EXPECT_TRUE(long_history);
  }
}

TEST(TemplateAnalysisTest, UnsupportedSourceNeverPublishesPartialAnalysis) {
  AnalyzedTemplate result;
  result.renderer.source = "keep previous source";
  Diagnostic diagnostic;
  EXPECT_FALSE(CompileAndAnalyze("{{ unknown }}", "unsupported.jinja", {},
                                 Options(false), &result, &diagnostic));
  EXPECT_EQ(result.renderer.source, "keep previous source");
  EXPECT_FALSE(diagnostic.message.empty());
  EXPECT_EQ(diagnostic.source_name, "unsupported.jinja");
}

std::string HistoryEffortSource() {
  std::ifstream stream(Root() / "lib/text/testing/fixtures/chat_templates/"
                                "history_effort/request_override.jinja");
  EXPECT_TRUE(stream);
  return std::string(std::istreambuf_iterator<char>(stream), {});
}

TEST(TemplateAnalysisTest, HistoryEffortReportsColdDomainAndRendersLiveModes) {
  const auto original = HistoryEffortSource();
  for (int shape = 0; shape < 3; ++shape) {
    SCOPED_TRACE(shape);
    auto source = original;
    const auto replace = [&](std::string_view before, std::string_view after) {
      const auto position = source.find(before);
      ASSERT_NE(position, std::string::npos);
      source.replace(position, before.size(), after);
    };
    if (shape == 1) {
      // A source flag may gate the override and the validation can use a
      // named allowlist or a literal tuple.
      replace("if state.effort",
              "if state.effort and honor_tags | default(true)");
      replace("resolved not in modes",
              "resolved not in ('xhigh', 'medium', 'low', 'extended')");
      replace("resolved not in modes",
              "resolved not in ('xhigh', 'medium', 'low', 'extended')");
    }
    if (shape == 2) {
      replace("{%- set reasoning_effort = state.effort -%}",
              "{%- set cached_effort = state.effort -%}"
              "{%- set reasoning_effort = state.effort -%}");
      replace("{%- set instruction = '' -%}",
              "{%- if cached_effort is defined and cached_effort -%}"
              "{%- set reasoning_effort = cached_effort -%}{%- endif -%}"
              "{%- set instruction = '' -%}");
    }
    const auto options = Options(shape == 2);
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, "history-effort.jinja", {}, options,
                                  &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ": "
        << diagnostic.message;
    EXPECT_TRUE(result.reasoning.enabled);
    EXPECT_EQ(result.reasoning.effort_mask, 44);   // low, medium, xhigh
    EXPECT_EQ(result.reasoning.default_effort, 5); // xhigh
    std::unique_ptr<PreparedTemplate> renderer;
    std::string error, prompt;
    ASSERT_TRUE(PreparedTemplate::Prepare(result.renderer, options.helper_root,
                                          {}, options.bytecode, &renderer,
                                          &error))
        << error;
    const auto render = [&](std::string_view history, std::string_view settings,
                            std::string_view expected) {
      ASSERT_TRUE(renderer->Render(
          "{\"add_generation_prompt\":true,\"messages\":" +
              std::string(history) + std::string(settings) + "}",
          &prompt, &error))
          << error;
      EXPECT_EQ(prompt, expected);
    };
    constexpr auto clean = R"([{"role":"user","content":"question"}])";
    render(clean, "",
           "<options>think:xhigh</options><turn>user:question</turn>"
           "<turn>assistant:<think>");
    render(clean, R"(,"enable_thinking":false)",
           "<options>answer:medium</options><turn>user:question</turn>"
           "<turn>assistant:<think></think>");
    render(clean, R"(,"reasoning_effort":"extended")",
           "<options>think:extended</options><turn>user:question</turn>"
           "<turn>assistant:<think>");
    EXPECT_FALSE(renderer->Render(
        R"({"messages":[{"role":"user","content":"question"}],"reasoning_effort":"unknown"})",
        &prompt, &error));
    constexpr auto tagged =
        R"([{"role":"user","content":"first {REASON:xhigh}"},{"role":"assistant","content":"answer"},{"role":"user","content":"second {REASON:ilow}"}])";
    render(
        tagged, R"(,"reasoning_effort":"unknown")",
        "<options>answer:low</options><turn>user:first</turn>"
        "<turn>assistant:<think></think>answer</turn><turn>user:second</turn>"
        "<turn>assistant:<think></think>");
    constexpr auto resumed =
        R"([{"role":"user","content":"first {REASON:ilow}"},{"role":"assistant","content":"answer"},{"role":"user","content":"second {REASON:medium}"}])";
    render(
        resumed, R"(,"enable_thinking":false,"reasoning_effort":"xhigh")",
        "<options>think:medium</options><turn>user:first</turn>"
        "<turn>assistant:<think></think>answer</turn><turn>user:second</turn>"
        "<turn>assistant:<think>");
    // Reusing the compiled module for an unrelated request starts a fresh
    // history scan and never carries the previous mode forward.
    render(clean, R"(,"reasoning_effort":"low")",
           "<options>think:low</options><turn>user:question</turn>"
           "<turn>assistant:<think>");
    TextTurnControls controls;
    ASSERT_TRUE(EmitTextTurnControls(source, "history-effort.jinja",
                                     result.format, {}, &controls, &diagnostic))
        << diagnostic.message;
    if (shape == 1)
      render(
          tagged, R"(,"honor_tags":false,"reasoning_effort":"medium")",
          "<options>think:medium</options><turn>user:first</turn>"
          "<turn>assistant:<think></think>answer</turn><turn>user:second</turn>"
          "<turn>assistant:<think>");
  }
}

TEST(TemplateAnalysisTest, HistoryEffortRejectsUnprovedRequestDomains) {
  const auto source = HistoryEffortSource();
  for (const auto &[before, after] : {
           std::pair{"resolved not in modes",
                     "resolved not in ('xhigh', 'low')"},
           std::pair{"if state.effort",
                     "if state.effort and reasoning_effort == 'low'"},
           std::pair{
               "set messages = state.rows -%}",
               "set messages = state.rows -%}{%- set modes = ['medium'] -%}"},
       }) {
    SCOPED_TRACE(after);
    auto changed = source;
    const auto position = changed.find(before);
    ASSERT_NE(position, std::string::npos);
    changed.replace(position, std::string_view(before).size(), after);
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    EXPECT_FALSE(CompileAndAnalyze(changed, "unproved-history-effort.jinja", {},
                                   Options(false), &result, &diagnostic));
    EXPECT_TRUE(result.format.alternatives.empty());
    EXPECT_NE(diagnostic.message.find("rewritten from history loop state"),
              std::string::npos)
        << diagnostic.message;
  }
}

TEST(TemplateAnalysisTest, ColdReasoningTracksSourceDefaultsAndLiteralDomains) {
  const char *path =
      "lib/text/testing/fixtures/chat_templates/spark/93d6aa90.jinja";
  std::ifstream stream(Root() / path);
  ASSERT_TRUE(stream);
  const std::string original((std::istreambuf_iterator<char>(stream)), {});
  struct Mutation {
    const char *before;
    const char *after;
    int64_t mask;
    int64_t default_effort;
  };
  const Mutation mutations[] = {
      {"reasoning_effort|default('high')", "reasoning_effort|default('low')",
       20, 2},
      {"('high', 'low')", "('high', 'medium')", 24, 4},
      {"enable_thinking | default(true)", "enable_thinking | default(false)",
       20, 4},
  };
  for (const auto &mutation : mutations) {
    SCOPED_TRACE(mutation.after);
    auto source = original;
    const auto position = source.find(mutation.before);
    ASSERT_NE(position, std::string::npos);
    source.replace(position, std::string(mutation.before).size(),
                   mutation.after);
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      AnalyzedTemplate result;
      Diagnostic diagnostic;
      ASSERT_TRUE(CompileAndAnalyze(source, "changed-source.jinja", {},
                                    Options(bytecode), &result, &diagnostic))
          << diagnostic.line << ':' << diagnostic.column << ':'
          << diagnostic.message;
      EXPECT_TRUE(result.reasoning.enabled);
      EXPECT_EQ(result.reasoning.effort_mask, mutation.mask);
      EXPECT_EQ(result.reasoning.default_effort, mutation.default_effort);
    }
  }
}

TEST(TemplateAnalysisTest, ColdReasoningLiteralNormalizationUsesInputPreimage) {
  const std::string guard =
      "{%- if resolved_reasoning_effort not in ('high', 'low') %}";
  auto original = OriginalSpark();
  const std::string old_default = "reasoning_effort|default('high')";
  const auto position = original.find(old_default);
  ASSERT_NE(position, std::string::npos);
  original.replace(position, old_default.size(),
                   "reasoning_effort|default('xhigh')");
  struct Case {
    const char *setup;
    const char *subject;
    const char *domain;
    int64_t mask;
  };
  for (const auto &test : {
           Case{"{% if resolved_reasoning_effort == 'high' %}"
                "{% set resolved_reasoning_effort='xhigh' %}{% endif %}",
                "resolved_reasoning_effort", "('xhigh','medium','low')", 60},
           Case{"{% set copied=resolved_reasoning_effort %}"
                "{% if resolved_reasoning_effort == 'high' %}"
                "{% set resolved_reasoning_effort='xhigh' %}{% endif %}",
                "copied", "('xhigh','medium','low')", 44},
           Case{"{% if resolved_reasoning_effort == 'high' %}"
                "{% set resolved_reasoning_effort='xhigh' %}{% endif %}"
                "{% set copied=resolved_reasoning_effort %}",
                "copied", "('xhigh','medium','low')", 60},
           Case{"{% if resolved_reasoning_effort == 'high' %}"
                "{% set resolved_reasoning_effort='none' %}{% endif %}",
                "resolved_reasoning_effort", "('xhigh','high','medium','low')",
                44},
           // A different assignment target does not normalize this binding.
           Case{"{% if resolved_reasoning_effort == 'high' %}"
                "{% set other='xhigh' %}{% endif %}",
                "resolved_reasoning_effort", "('xhigh','medium','low')", 44},
       }) {
    SCOPED_TRACE(test.setup);
    auto source = original;
    const auto start = source.find(guard);
    ASSERT_NE(start, std::string::npos);
    source.replace(start, guard.size(),
                   std::string(test.setup) + "{% if " + test.subject +
                       " not in " + test.domain + " %}");
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      AnalyzedTemplate result;
      Diagnostic diagnostic;
      ASSERT_TRUE(CompileAndAnalyze(source, "literal-normalization.jinja", {},
                                    Options(bytecode), &result, &diagnostic))
          << diagnostic.message;
      EXPECT_EQ(result.reasoning.effort_mask, test.mask);
      EXPECT_EQ(result.reasoning.default_effort, 5);
      std::unique_ptr<PreparedTemplate> renderer;
      std::string error;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.renderer, Options(bytecode).helper_root,
          Options(bytecode).scratch_parent, bytecode, &renderer, &error))
          << error;
      for (const char *effort : {"\"low\"", "\"medium\"", "\"high\"",
                                 "\"xhigh\"", "\"unknown\"", "null", "false"}) {
        const std::string context =
            "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
            "\"add_generation_prompt\":true,\"reasoning_effort\":" +
            std::string(effort);
        const bool valid =
            std::string_view(effort) == "\"low\"" ||
            std::string_view(effort) == "\"medium\"" ||
            std::string_view(effort) == "\"xhigh\"" ||
            (std::string_view(effort) == "\"high\"" && test.mask == 60);
        std::string rendered;
        EXPECT_EQ(renderer->Render("{" + context + "}", &rendered, &error),
                  valid)
            << effort << ": " << error;
        EXPECT_TRUE(renderer->Render(
            "{\"enable_thinking\":false," + context + "}", &rendered, &error))
            << error;
      }
    }
  }
}

TEST(TemplateAnalysisTest, ColdReasoningUnprovedRewritesKillOnlyTheirBinding) {
  const std::string guard =
      "{%- if resolved_reasoning_effort not in ('high', 'low') %}";
  for (
      const char *setup : {
          "{% if resolved_reasoning_effort == 'low' %}"
          "{% set resolved_reasoning_effort=other %}{% endif %}",
          "{% if resolved_reasoning_effort == 'low' %}"
          "{% set resolved_reasoning_effort='high' %}{{ 'effect' }}{% endif %}",
          "{% if resolved_reasoning_effort == 'low' %}"
          "{% set resolved_reasoning_effort='high' %}{% else %}"
          "{% set resolved_reasoning_effort='low' %}{% endif %}",
          "{% if resolved_reasoning_effort == 'low' %}"
          "{% set resolved_reasoning_effort='high' %}{% endif %}"
          "{% set resolved_reasoning_effort='high' %}",
          "{% if resolved_reasoning_effort == 'low' %}"
          "{% set resolved_reasoning_effort='high' %}{% endif %}"
          "{% if resolved_reasoning_effort == 'high' %}"
          "{% set resolved_reasoning_effort='low' %}{% endif %}",
      }) {
    SCOPED_TRACE(setup);
    auto source = OriginalSpark();
    const auto start = source.find(guard);
    ASSERT_NE(start, std::string::npos);
    source.insert(start, setup);
    {
      constexpr bool bytecode = false;
      AnalyzedTemplate result;
      result.renderer.source = "preserved";
      Diagnostic diagnostic;
      EXPECT_FALSE(CompileAndAnalyze(source, "unproved-normalization.jinja", {},
                                     Options(bytecode), &result, &diagnostic));
      EXPECT_EQ(result.renderer.source, "preserved");
      EXPECT_NE(diagnostic.message.find("source-qualified finite literal"),
                std::string::npos)
          << diagnostic.message;
    }
  }
}

TEST(TemplateAnalysisTest, EquivalentTurnRecipesKeepEveryFormatRoute) {
  const std::string source =
      "{% for m in messages %}{{ '<' + m.role + '>' + m.content + '</turn>' }}"
      "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}";
  TextFormatAnalysis analysis;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      AnalyzeTextFormat(source, "sharing.jinja", {}, &analysis, &diagnostic))
      << diagnostic.message;
  ASSERT_FALSE(analysis.alternatives.empty());
  const auto original = analysis.alternatives.front();
  analysis.alternatives.assign(3, original);
  analysis.alternatives[1].generation_prefix = "<different-start>";
  analysis.alternatives[1].startup_mode = TextStartupMode::ReasoningOpen;
  analysis.alternatives[2].startup_mode = TextStartupMode::ReasoningMayOpen;
  TextTurnControls controls;
  ASSERT_TRUE(EmitTextTurnControls(source, "sharing.jinja", analysis, {},
                                   &controls, &diagnostic))
      << diagnostic.message;
  const auto &code = controls.renderer.source;
  const std::string call = "func.call @jinja.render_format_recipe_turn_0(";
  size_t calls = 0;
  for (size_t at = 0; (at = code.find(call, at)) != std::string::npos;
       at += call.size())
    ++calls;
  EXPECT_EQ(calls, 3u);
  EXPECT_EQ(code.find("@jinja.render_format_recipe_turn_1("),
            std::string::npos);
  EXPECT_EQ(code.find("@jinja.render_format_recipe_turn_2("),
            std::string::npos);
  for (const auto &format : analysis.alternatives)
    EXPECT_EQ(std::count_if(controls.renderer.literals.begin(),
                            controls.renderer.literals.end(),
                            [&](const auto &literal) {
                              return literal.bytes == format.generation_prefix;
                            }),
              1);

  // Differing literals, free captures, defaults, keywords and source
  // locations must all keep a distinct implementation. Expressions are parsed
  // to retain the actual compiler fields rather than approximating Loom text.
  for (const auto &[first, second] :
       std::vector<std::pair<std::string, std::string>>{
           {"{{ 'one' }}", "{{ 'two' }}"},
           {"{{ first | default('x') }}", "{{ second | default('x') }}"},
           {"{{ first | default('x') }}", "{{ first | default('y') }}"},
           {"{{ first | default(default_value='x') }}",
            "{{ first | default('x') }}"},
           {"{{ 'same' }}", " {{ 'same' }}"}}) {
    SCOPED_TRACE(first + " / " + second);
    analysis.alternatives.assign(2, original);
    for (size_t id = 0; id < 2; ++id) {
      Template parsed;
      ASSERT_TRUE(ParseTemplate(id ? second : first, &parsed, &diagnostic))
          << diagnostic.message;
      TextFormatPart extra;
      extra.capture = TextCapture::Expression;
      extra.value_expression = parsed.body.back().expression;
      analysis.alternatives[id].assistant_pattern.push_back(std::move(extra));
    }
    TextFormatBindings bindings;
    bindings.strings["first"] = "a";
    bindings.strings["second"] = "b";
    ASSERT_TRUE(EmitTextTurnControls(source, "sharing.jinja", analysis,
                                     bindings, &controls, &diagnostic))
        << diagnostic.message;
    EXPECT_NE(controls.renderer.source.find(
                  "func.call @jinja.render_format_recipe_turn_1("),
              std::string::npos);
  }

  // A later format still runs construction validation rather than taking an
  // early hit on its unchanged prefix.
  analysis.alternatives.assign(2, original);
  TextFormatPart invalid;
  invalid.capture = TextCapture::Expression;
  analysis.alternatives.back().assistant_pattern.push_back(invalid);
  EXPECT_FALSE(EmitTextTurnControls(source, "sharing.jinja", analysis, {},
                                    &controls, &diagnostic));
  EXPECT_NE(diagnostic.message.find("no resolved source transform"),
            std::string::npos);
}

TEST(TemplateAnalysisTest, PlainCurrentSourceUsesExactNativeRecipe) {
  const char *path =
      "lib/text/testing/fixtures/chat_templates/plain_chatml/58c1a1f0.jinja";
  std::ifstream stream(Root() / path);
  ASSERT_TRUE(stream);
  const std::string source((std::istreambuf_iterator<char>(stream)), {});
  TextFormatBindings globals;
  globals.strings["bos_token"] = "<probe-bos>";
  globals.strings["eos_token"] = "<probe-eos>";
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    AnalyzedTemplate result;
    TemplateQualification qualification;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, path, globals, Options(bytecode),
                                  &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ':'
        << diagnostic.message;
    ASSERT_TRUE(QualifyTemplate(source, path, globals, result,
                                Options(bytecode), &qualification, &diagnostic))
        << diagnostic.message;
    ASSERT_FALSE(result.format.alternatives.empty());
    for (const auto &format : result.format.alternatives) {
      EXPECT_EQ(format.tools.kind, TextToolKind::None);
      EXPECT_EQ(format.assistant_header, "<|im_start|>assistant\n");
      EXPECT_EQ(format.frame_suffix, "<|im_end|>\n");
    }
    EXPECT_GE(qualification.validated_probe_count, 4u);
  }
}

TEST(TemplateAnalysisTest, ConditionalToolFieldsKeepIdenticalGenerationPrefix) {
  const std::string base_source =
      "{% for m in messages %}{% if m.role == 'assistant' %}"
      "{{ '<turn>assistant:' + m.content }}{% for c in m.tool_calls %}"
      "{% if alternate_fields | default(false) %}"
      "{{ '<invoke>{\"operation\":\"' + c.function.name + '\",\"inputs\":' }}"
      "{% else %}"
      "{{ '<invoke>{\"name\":\"' + c.function.name + '\",\"arguments\":' }}"
      "{% endif %}{{ c.function.arguments | tojson }}{{ '}</invoke>' }}"
      "{% endfor %}{{ '</turn>' }}{% else %}"
      "{{ '<turn>' + m.role + ':' + m.content + '</turn>' }}"
      "{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
  for (const char *guard : {"alternate_fields | default(false)",
                            "((primary_flag | default(false)) or "
                            "(secondary_flag | default(false))) and not "
                            "(primary_flag | default(false))"}) {
    SCOPED_TRACE(guard);
    std::string source = base_source;
    const std::string original_guard = "alternate_fields | default(false)";
    source.replace(source.find(original_guard), original_guard.size(), guard);
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      AnalyzedTemplate result;
      Diagnostic diagnostic;
      ASSERT_TRUE(CompileAndAnalyze(source, "conditional.jinja", {},
                                    Options(bytecode), &result, &diagnostic))
          << diagnostic.line << ':' << diagnostic.column << ':'
          << diagnostic.message;
      std::unique_ptr<PreparedTemplate> selector, renderer;
      std::string error;
      const auto options = Options(bytecode);
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.selector, options.helper_root, options.scratch_parent,
          bytecode, &selector, &error))
          << error;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.renderer, options.helper_root, options.scratch_parent,
          bytecode, &renderer, &error))
          << error;
      std::string first_prompt;
      for (bool alternate : {false, true}) {
        const std::string environment =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
            "\"add_generation_prompt\":true,\"primary_flag\":false,"
            "\"secondary_flag\":" +
            std::string(alternate ? "true" : "false") +
            ",\"alternate_fields\":" +
            std::string(alternate ? "true}" : "false}");
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(selector->SelectFormat(environment, &id, &mode, &error))
            << error;
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), result.format.alternatives.size());
        const auto &format = result.format.alternatives[id];
        EXPECT_EQ(format.tools.kind, TextToolKind::JsonEnvelope);
        EXPECT_EQ(format.tools.name_field, alternate ? "operation" : "name");
        EXPECT_EQ(format.tools.arguments_field,
                  alternate ? "inputs" : "arguments");
        EXPECT_EQ(format.generation_prefix, "<turn>assistant:");
        EXPECT_EQ(mode, 0);
        std::string prompt;
        ASSERT_TRUE(renderer->Render(environment, &prompt, &error)) << error;
        if (alternate)
          EXPECT_EQ(prompt, first_prompt);
        else
          first_prompt = std::move(prompt);
      }
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(selector->SelectFormat(
          "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
          "\"add_generation_prompt\":false}",
          &id, &mode, &error))
          << error;
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.format.alternatives.size());
      EXPECT_TRUE(result.format.alternatives[id].generation_prefix.empty());
      EXPECT_EQ(mode, 0);
    }
  }
}

TEST(TemplateAnalysisTest, TargetMessageCountsPreserveSequenceAndSourcePoint) {
  struct CountCase {
    const char *name;
    const char *setup;
    const char *sequence;
    const char *count;
    const char *expected_suffix;
  };
  const CountCase cases[] = {
      {"direct", "", "messages", "messages | length", "</final>"},
      {"module-alias", "{% set total = messages | length %}", "messages",
       "total", "</final>"},
      {"sliced-count",
       "{% set work = messages[1:] %}"
       "{% set total = work | length %}",
       "work", "total", "</final>"},
      // The root count was cached before slicing. Treating every target as
      // index root_count-1, or re-evaluating the cached count after the slice,
      // would incorrectly choose </final> for this source.
      {"root-count-before-slice",
       "{% set total = messages | length %}"
       "{% set work = messages[1:] %}",
       "work", "total", "</earlier>"},
  };
  for (const auto &fixture : cases) {
    SCOPED_TRACE(fixture.name);
    const auto count = std::string("(") + fixture.count + ')';
    const std::string source =
        std::string(fixture.setup) + "{% for m in " + fixture.sequence +
        " %}{% if m.role == 'assistant' %}"
        "{{ '<turn>assistant:' + m.content }}"
        "{% if loop.index0 == " +
        count + " - 1 and loop.length == " + count +
        " %}{{ '</final>' }}{% else %}{{ '</earlier>' }}{% endif %}"
        "{% else %}{{ '<turn>' + m.role + ':' + m.content + '</user>' }}"
        "{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      AnalyzedTemplate result;
      Diagnostic diagnostic;
      ASSERT_TRUE(CompileAndAnalyze(source, fixture.name, {}, Options(bytecode),
                                    &result, &diagnostic))
          << diagnostic.line << ':' << diagnostic.column << ':'
          << diagnostic.message;
      std::unique_ptr<PreparedTemplate> selector;
      std::string error;
      const auto options = Options(bytecode);
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.selector, options.helper_root, options.scratch_parent,
          bytecode, &selector, &error))
          << error;
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(selector->SelectFormat(
          "{\"messages\":[{\"role\":\"system\",\"content\":\"S\"},"
          "{\"role\":\"user\",\"content\":\"U\"}],"
          "\"add_generation_prompt\":true}",
          &id, &mode, &error))
          << error;
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.format.alternatives.size());
      EXPECT_EQ(result.format.alternatives[id].frame_suffix,
                fixture.expected_suffix);
      EXPECT_EQ(mode, 0);
    }
  }
}

TEST(TemplateAnalysisTest, CompletedCountControlsDerivedDelimiter) {
  const char *source =
      "{% set total = messages | length %}"
      "{% if total > 3 %}{% set close = '</many>' %}"
      "{% else %}{% set close = '</few>' %}{% endif %}"
      "{% for m in messages %}"
      "{{ '<turn>' + m.role + ':' + m.content + close }}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, "count-delimiter.jinja", {},
                                  Options(bytecode), &result, &diagnostic))
        << diagnostic.line << ':' << diagnostic.column << ':'
        << diagnostic.message;
    std::unique_ptr<PreparedTemplate> selector;
    std::string error;
    const auto options = Options(bytecode);
    ASSERT_TRUE(PreparedTemplate::Prepare(result.selector, options.helper_root,
                                          options.scratch_parent, bytecode,
                                          &selector, &error))
        << error;
    for (const auto &[messages, expected] :
         {std::pair<const char *, const char *>{
              "[{\"role\":\"user\",\"content\":\"U\"}]", "</few>"},
          {"[{\"role\":\"user\",\"content\":\"U\"},"
           "{\"role\":\"assistant\",\"content\":\"A\"},"
           "{\"role\":\"user\",\"content\":\"U2\"}]",
           "</many>"}}) {
      // With three original messages, the conceptual completed count is four.
      // Using the raw selector count would choose </few> incorrectly.
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(selector->SelectFormat(std::string("{\"messages\":") +
                                             messages +
                                             ",\"add_generation_prompt\":true}",
                                         &id, &mode, &error))
          << error;
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), result.format.alternatives.size());
      EXPECT_EQ(result.format.alternatives[id].frame_suffix, expected);
    }
  }
}

std::string ClosureSource(std::string_view setup) {
  return std::string(setup) +
         "{% for m in messages %}{% if m.role == 'assistant' %}"
         "{{ '<turn>assistant:' + m.content }}"
         "{% if alternate %}{{ '<alternate_end>' }}"
         "{% else %}{{ '<default_end>' }}{% endif %}"
         "{% else %}{{ '<turn>' + m.role + ':' + m.content + '</user>' }}"
         "{% endif %}{% endfor %}"
         "{% if add_generation_prompt %}{{ '<turn>assistant:' }}{% endif %}";
}

TEST(TemplateAnalysisTest,
     UserClosureUsesSourceDefaultsWithoutRestrictingChat) {
  for (bool alternate_default : {false, true}) {
    const auto source =
        ClosureSource(std::string("{% set alternate = style | default(") +
                      (alternate_default ? "true" : "false") + ") %}");
    {
      constexpr bool bytecode = false;
      SCOPED_TRACE(alternate_default ? "default true" : "default false");
      SCOPED_TRACE(bytecode ? "bytecode" : "source");
      AnalyzedTemplate result;
      Diagnostic diagnostic;
      ASSERT_TRUE(CompileAndAnalyze(source, "closure-default.jinja", {},
                                    Options(bytecode), &result, &diagnostic))
          << diagnostic.message;
      ASSERT_TRUE(result.continuation.has_value())
          << result.continuation_diagnostic.message;
      EXPECT_EQ(result.continuation->assistant_closure,
                alternate_default ? "<alternate_end>" : "<default_end>");
      const auto options = Options(bytecode);
      std::unique_ptr<PreparedTemplate> selector, original, continuation;
      std::string error;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.selector, options.helper_root, options.scratch_parent,
          bytecode, &selector, &error))
          << error;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.renderer, options.helper_root, options.scratch_parent,
          bytecode, &original, &error))
          << error;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          result.continuation->renderer, options.helper_root,
          options.scratch_parent, bytecode, &continuation, &error))
          << error;
      std::string rendered;
      ASSERT_TRUE(continuation->Render(
          "{\"" + result.continuation->text_binding + "\":\"USER\"}", &rendered,
          &error))
          << error;
      EXPECT_EQ(rendered, "<turn>user:USER</user><turn>assistant:");
      for (bool alternate : {false, true}) {
        const std::string option = alternate ? "true" : "false";
        int64_t id = -1, mode = -1;
        ASSERT_TRUE(selector->SelectFormat(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}],"
            "\"add_generation_prompt\":true,\"style\":" +
                option + '}',
            &id, &mode, &error))
            << error;
        ASSERT_GE(id, 0);
        ASSERT_LT(static_cast<size_t>(id), result.format.alternatives.size());
        const std::string expected =
            alternate ? "<alternate_end>" : "<default_end>";
        EXPECT_EQ(result.format.alternatives[id].frame_suffix, expected);
        ASSERT_TRUE(original->Render(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"U\"},"
            "{\"role\":\"assistant\",\"content\":\"A\"}],"
            "\"add_generation_prompt\":false,\"style\":" +
                option + '}',
            &rendered, &error))
            << error;
        ASSERT_GE(rendered.size(), expected.size());
        EXPECT_EQ(rendered.substr(rendered.size() - expected.size()), expected);
      }
    }
  }
}

TEST(TemplateAnalysisTest,
     HistoryDependentClosureKeepsStructuredChatAvailable) {
  const auto source =
      ClosureSource("{% set alternate = messages[0].role == 'system' %}");
  {
    constexpr bool bytecode = false;
    SCOPED_TRACE(bytecode ? "bytecode" : "source");
    AnalyzedTemplate result;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileAndAnalyze(source, "history-closure.jinja", {},
                                  Options(bytecode), &result, &diagnostic))
        << diagnostic.message;
    EXPECT_FALSE(result.continuation.has_value());
    EXPECT_FALSE(result.continuation_diagnostic.message.empty());
    EXPECT_FALSE(result.renderer.source.empty());
    EXPECT_FALSE(result.selector.source.empty());
  }
}

void CheckContinuation(const AnalyzedTemplate &result, std::string_view name,
                       bool bytecode, PreparedTemplate &original) {
  struct Expected {
    const char *name;
    const char *prefix;
    const char *suffix;
    const char *closure;
    bool trim;
  };
  // Independent legacy USER suffix expectations. The generated recipe and
  // original source are both checked against these bytes, not each other.
  const Expected expectations[] = {
      {"Llama", "<|start_header_id|>user<|end_header_id|>\n\n",
       "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
       "<|eot_id|>", true},
      {"Qwen08", "<|im_start|>user\n",
       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
       "<|im_end|>\n", true},
      {"Qwen27", "<|im_start|>user\n",
       "<|im_end|>\n<|im_start|>assistant\n<think>\n", "<|im_end|>\n", true},
      {"Plain", "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n",
       "<|im_end|>\n", false},
      {"Qwen25", "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n",
       "<|im_end|>\n", false},
      {"Qwen3", "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n",
       "<|im_end|>\n", false},
      {"Gemma", "<start_of_turn>user\n",
       "<end_of_turn>\n<start_of_turn>model\n", "<end_of_turn>\n", true},
      {"Compact", "<|im_start|>user\n",
       "<|im_end|>\n<|im_start|>assistant\n<think>", "<|im_end|>\n", false},
      {"Spark", "<｜start▁of▁sentence｜><|User|>",
       "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>",
       "<｜end▁of▁sentence｜>", false},
  };
  const Expected *expected = nullptr;
  for (const auto &candidate : expectations)
    if (candidate.name == name)
      expected = &candidate;
  ASSERT_NE(expected, nullptr);
  ASSERT_TRUE(result.continuation.has_value())
      << result.continuation_diagnostic.line << ':'
      << result.continuation_diagnostic.column << ':'
      << result.continuation_diagnostic.message;
  const auto &product = *result.continuation;
  EXPECT_EQ(product.assistant_closure, expected->closure);
  const auto options = Options(bytecode);
  std::unique_ptr<PreparedTemplate> continuation;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(product.renderer, options.helper_root,
                                        options.scratch_parent, bytecode,
                                        &continuation, &error))
      << error;
  struct Text {
    const char *json;
    const char *raw;
    const char *trimmed;
  };
  const Text texts[] = {
      {"\"  USER_PROBE é\\n \"", "  USER_PROBE é\n ", "USER_PROBE é"},
      {"\"\"", "", ""}};
  for (const auto &text : texts) {
    const std::string globals =
        "\"bos_token\":\"<probe-bos>\",\"eos_token\":\"<probe-eos>\",";
    const auto wanted = std::string(expected->prefix) +
                        (expected->trim ? text.trimmed : text.raw) +
                        expected->suffix;
    std::string actual;
    ASSERT_TRUE(continuation->Render(
        "{" + globals + '"' + product.text_binding + "\":" + text.json + '}',
        &actual, &error))
        << error;
    EXPECT_EQ(actual, wanted);
    EXPECT_EQ(actual.find("<probe-bos>"), std::string::npos);
    EXPECT_EQ(actual.find("PRIOR_SYSTEM"), std::string::npos);
    const auto environment =
        "{" + globals +
        "\"add_generation_prompt\":true,\"messages\":["
        "{\"role\":\"system\",\"content\":\"PRIOR_SYSTEM\"},"
        "{\"role\":\"user\",\"content\":\"old user\"},"
        "{\"role\":\"assistant\",\"content\":\"old assistant\"},"
        "{\"role\":\"user\",\"content\":" +
        text.json + "}]}";
    ASSERT_TRUE(original.Render(environment, &actual, &error)) << error;
    ASSERT_GE(actual.size(), wanted.size());
    EXPECT_EQ(actual.substr(actual.size() - wanted.size()), wanted);
  }
}

struct SourceCase {
  const char *name;
  const char *path;
  TextToolKind tools;
  int64_t default_startup;
  bool reasoning;
  int64_t effort_mask;
  int64_t effort_default;
  const char *header;
  const char *generation_prefix;
  const char *suffix;
  bool bare_json_tools = false;
};

const SourceCase kCurrentSources[] = {
    {"Llama", "lib/text/testing/fixtures/chat_templates/llama/5816fce1.jinja",
     TextToolKind::None, 0, false, 0, 0,
     "<|start_header_id|>assistant<|end_header_id|>\n\n",
     "<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>", true},
    {"Qwen08", "lib/text/testing/fixtures/chat_templates/qwen35/7f0e5290.jinja",
     TextToolKind::TaggedNamed, 0, true, 0, 0, "<|im_start|>assistant\n",
     "<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_end|>\n"},
    {"Qwen27", "lib/text/testing/fixtures/chat_templates/qwen35/c3cf9e34.jinja",
     TextToolKind::TaggedNamed, 1, true, 44, 5, "<|im_start|>assistant\n",
     "<|im_start|>assistant\n<think>\n", "<|im_end|>\n"},
    {"Plain",
     "lib/text/testing/fixtures/chat_templates/plain_chatml/58c1a1f0.jinja",
     TextToolKind::None, 0, false, 0, 0, "<|im_start|>assistant\n",
     "<|im_start|>assistant\n", "<|im_end|>\n"},
    {"Qwen25", "lib/text/testing/fixtures/chat_templates/qwen25/cd8e9439.jinja",
     TextToolKind::JsonEnvelope, 0, false, 0, 0, "<|im_start|>assistant",
     "<|im_start|>assistant\n", "<|im_end|>\n"},
    {"Qwen3", "lib/text/testing/fixtures/chat_templates/qwen3/5da44855.jinja",
     TextToolKind::JsonEnvelope, 2, true, 0, 0, "<|im_start|>assistant\n",
     "<|im_start|>assistant\n", "<|im_end|>\n"},
    {"Gemma", "lib/text/testing/fixtures/chat_templates/gemma/7de1c58e.jinja",
     TextToolKind::None, 0, false, 0, 0, "<start_of_turn>model\n",
     "<start_of_turn>model\n", "<end_of_turn>\n"},
    {"Compact",
     "lib/text/testing/fixtures/chat_templates/compact_chatml/f45005c5.jinja",
     TextToolKind::TaggedNamed, 1, true, 0, 0, "<|im_start|>assistant\n",
     "<|im_start|>assistant\n<think>", "<|im_end|>\n"},
    {"Spark", "lib/text/testing/fixtures/chat_templates/spark/93d6aa90.jinja",
     TextToolKind::TaggedKeyValue, 1, true, 20, 4,
     "<｜start▁of▁sentence｜><|Bot|>", "<｜start▁of▁sentence｜><|Bot|><think>",
     "<｜end▁of▁sentence｜>"},
};

bool HasLiteral(const std::vector<TextFormatPart> &parts,
                std::string_view fragment) {
  for (const auto &part : parts)
    if ((part.capture == TextCapture::Literal &&
         part.literal.find(fragment) != std::string::npos) ||
        HasLiteral(part.body, fragment) || HasLiteral(part.otherwise, fragment))
      return true;
  return false;
}

void CheckTaggedNamedAdaptationDifferential(
    std::string_view source, std::string_view name,
    const AnalyzedTemplate &result, const TemplateAnalysisOptions &options,
    PreparedTemplate &renderer);

using AdditionalSourceCheck = void (*)(std::string_view, std::string_view,
                                       const AnalyzedTemplate &,
                                       const TemplateAnalysisOptions &,
                                       PreparedTemplate &);

class CurrentTemplateAnalysisTest : public testing::TestWithParam<SourceCase> {
};

void CheckAnalyzedSelectedAndContinuedActualSource(
    const SourceCase &fixture, AdditionalSourceCheck additional = nullptr) {
  // These are source fixtures, not production selectors or inferred model IDs.
  // Explicit caller-provided globals demonstrate marker-binding independence.
  TextFormatBindings globals;
  globals.strings["bos_token"] = "<probe-bos>";
  globals.strings["eos_token"] = "<probe-eos>";
  constexpr bool bytecode = false;
  SCOPED_TRACE(fixture.path);
  std::ifstream stream(Root() / fixture.path);
  ASSERT_TRUE(stream);
  const std::string source((std::istreambuf_iterator<char>(stream)), {});
  SCOPED_TRACE(bytecode ? "bytecode" : "source");
  AnalyzedTemplate result;
  Diagnostic diagnostic;
  const bool analyzed = CompileAndAnalyze(
      source, fixture.path, globals, Options(bytecode), &result, &diagnostic);
  EXPECT_TRUE(analyzed) << diagnostic.line << ':' << diagnostic.column << ':'
                        << diagnostic.message;
  if (!analyzed)
    return;
  EXPECT_EQ(result.reasoning.enabled, fixture.reasoning);
  EXPECT_EQ(result.reasoning.effort_mask, fixture.effort_mask);
  EXPECT_EQ(result.reasoning.default_effort, fixture.effort_default);
  bool saw_header = false, saw_reasoning = false, saw_tools = false;
  for (const auto &format : result.format.alternatives) {
    SCOPED_TRACE(format.assistant_header);
    saw_header |= format.assistant_header == fixture.header;
    EXPECT_EQ(format.frame_suffix, fixture.suffix);
    EXPECT_FALSE(format.assistant_pattern.empty());
    EXPECT_FALSE(format.evidence.empty());
    if (!format.reasoning_open.empty() || !format.reasoning_close.empty()) {
      EXPECT_TRUE(fixture.reasoning);
      EXPECT_EQ(format.reasoning_open, "<think>");
      EXPECT_EQ(format.reasoning_close, "</think>");
      saw_reasoning = true;
    }
    if (format.tools.kind == TextToolKind::None)
      continue;
    saw_tools = true;
    EXPECT_EQ(format.tools.kind, fixture.tools);
    EXPECT_EQ(format.tools.open, "<tool_call>");
    EXPECT_EQ(format.tools.close, "</tool_call>");
    if (format.tools.kind == TextToolKind::JsonEnvelope) {
      EXPECT_EQ(format.tools.name_field, "name");
      EXPECT_EQ(format.tools.arguments_field, "arguments");
      EXPECT_TRUE(format.tools.json_argument_wire.has_value());
    } else if (format.tools.kind == TextToolKind::TaggedNamed) {
      EXPECT_TRUE(HasLiteral(format.tools.call_body, "<function="));
      EXPECT_TRUE(HasLiteral(format.tools.call_body, "<parameter="));
    } else {
      EXPECT_TRUE(HasLiteral(format.tools.call_body, "<arg_key>"));
      EXPECT_TRUE(HasLiteral(format.tools.call_body, "<arg_value>"));
    }
  }
  EXPECT_TRUE(saw_header) << fixture.header;
  EXPECT_EQ(saw_reasoning, fixture.reasoning);
  EXPECT_EQ(saw_tools, fixture.tools != TextToolKind::None);
  EXPECT_EQ(std::any_of(result.format.alternatives.begin(),
                        result.format.alternatives.end(),
                        [](const TextFormatAlternative &format) {
                          return format.ambiguous_bare_json_tools;
                        }),
            fixture.bare_json_tools);

  const auto options = Options(bytecode);
  std::unique_ptr<PreparedTemplate> renderer, selector;
  std::string error;
  ASSERT_TRUE(PreparedTemplate::Prepare(result.renderer, options.helper_root,
                                        options.scratch_parent, bytecode,
                                        &renderer, &error))
      << error;
  ASSERT_TRUE(PreparedTemplate::Prepare(result.selector, options.helper_root,
                                        options.scratch_parent, bytecode,
                                        &selector, &error))
      << error;
  CheckContinuation(result, fixture.name, bytecode, *renderer);
  if (additional)
    additional(source, fixture.path, result, options, *renderer);
  if (testing::Test::HasFatalFailure())
    return;
  renderer.reset();
  for (bool generation : {false, true}) {
    SCOPED_TRACE(generation ? "generation" : "no generation");
    int64_t id = -1, mode = -1;
    const auto environment =
        "{\"bos_token\":\"<probe-bos>\",\"eos_token\":\"<probe-eos>\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
        "\"tools\":[],\"add_generation_prompt\":" +
        std::string(generation ? "true}" : "false}");
    ASSERT_TRUE(selector->SelectFormat(environment, &id, &mode, &error))
        << error;
    ASSERT_GE(id, 0);
    ASSERT_LT(static_cast<size_t>(id), result.format.alternatives.size());
    const auto &format = result.format.alternatives[id];
    EXPECT_EQ(mode, generation ? fixture.default_startup : 0);
    EXPECT_EQ(format.generation_prefix,
              generation ? fixture.generation_prefix : "");
    EXPECT_EQ(format.tools.kind, fixture.tools);
  }
}

TEST_P(CurrentTemplateAnalysisTest, AnalyzesSelectsAndContinuesActualSource) {
  CheckAnalyzedSelectedAndContinuedActualSource(GetParam());
}

TEST(TemplateAnalysisTest, Qwen08TaggedNamedRecipeMatchesAdaptedActualSource) {
  CheckAnalyzedSelectedAndContinuedActualSource(
      kCurrentSources[1], CheckTaggedNamedAdaptationDifferential);
}

INSTANTIATE_TEST_SUITE_P(CurrentSources, CurrentTemplateAnalysisTest,
                         testing::Values(kCurrentSources[0], kCurrentSources[2],
                                         kCurrentSources[3], kCurrentSources[4],
                                         kCurrentSources[5], kCurrentSources[6],
                                         kCurrentSources[7],
                                         kCurrentSources[8]),
                         [](const testing::TestParamInfo<SourceCase> &info) {
                           return info.param.name;
                         });

void CheckTaggedNamedAdaptationDifferential(
    std::string_view source, std::string_view name,
    const AnalyzedTemplate &result, const TemplateAnalysisOptions &options,
    PreparedTemplate &renderer) {
  ASSERT_TRUE(result.format.compact_adaptation.has_value());

  const auto format = std::find_if(
      result.format.alternatives.begin(), result.format.alternatives.end(),
      [](const TextFormatAlternative &candidate) {
        return candidate.tools.kind == TextToolKind::TaggedNamed;
      });
  ASSERT_NE(format, result.format.alternatives.end());
  internal::RecipeBuilder builder(result.format, source);
  Template recipe_ast;
  std::string error;
  ASSERT_TRUE(builder.Build(*format, &recipe_ast, &error)) << error;
  GeneratedTemplate recipe;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplateRenderer(source, name, recipe_ast, &recipe,
                                      &diagnostic, "tagged_named_recipe"))
      << diagnostic.message;

  std::unique_ptr<PreparedTemplate> adaptation, prepared_recipe;
  for (const auto &[generated, prepared] :
       std::vector<std::pair<const GeneratedTemplate *,
                             std::unique_ptr<PreparedTemplate> *>>{
           {&result.adaptation_selector, &adaptation},
           {&recipe, &prepared_recipe}})
    ASSERT_TRUE(PreparedTemplate::Prepare(*generated, options.helper_root,
                                          options.scratch_parent,
                                          options.bytecode, prepared, &error))
        << error;

  std::vector<internal::ProbeMessage> history{
      internal::Message("user", "PROBE_USER")};
  auto assistant = internal::Message("assistant", "PROBE_CONTENT");
  assistant.reasoning = internal::Quote("PROBE_REASONING");
  assistant.calls.push_back({"probe_function",
                             "probe_call",
                             {{"probe_key", internal::Quote("PROBE_VALUE")}},
                             false});
  history.push_back(std::move(assistant));
  internal::Object environment{{"bos_token", internal::Quote("<probe-bos>")},
                               {"eos_token", internal::Quote("<probe-eos>")},
                               {"tools", "[]"},
                               {"add_generation_prompt", "false"}};
  environment["messages"] = internal::Messages(history, true);
  std::vector<internal::ProbeMessage> normalized;
  ASSERT_TRUE(internal::Normalize(environment, history, result.format,
                                  *adaptation, &normalized, &error))
      << error;
  ASSERT_EQ(normalized.size(), history.size());
  ASSERT_EQ(normalized.back().calls.size(), 1u);
  EXPECT_TRUE(normalized.back().calls.front().mapped);

  environment["messages"] = internal::Messages(normalized);
  std::string rendered;
  ASSERT_TRUE(renderer.Render(internal::Json(environment), &rendered, &error))
      << error;
  environment[builder.assistant_binding()] = normalized.back().Serialize();
  std::string expected;
  ASSERT_TRUE(
      prepared_recipe->Render(internal::Json(environment), &expected, &error))
      << error;
  EXPECT_NE(expected.find("<function=probe_function>"), std::string::npos);
  EXPECT_NE(expected.find("<parameter=probe_key>"), std::string::npos);
  EXPECT_NE(expected.find("PROBE_VALUE"), std::string::npos);
  ASSERT_GE(rendered.size(), expected.size());
  EXPECT_EQ(rendered.substr(rendered.size() - expected.size()), expected);
}

struct QualificationCase {
  const SourceCase *source;
  bool compact_adaptation;
};

class QualifiedCurrentTemplateAnalysisTest
    : public testing::TestWithParam<QualificationCase> {};

TEST_P(QualifiedCurrentTemplateAnalysisTest,
       QualifiesRepresentativeActualSource) {
  TextFormatBindings globals;
  globals.strings["bos_token"] = "<probe-bos>";
  globals.strings["eos_token"] = "<probe-eos>";
  const auto &fixture = *GetParam().source;
  constexpr bool bytecode = false;
  SCOPED_TRACE(fixture.path);
  std::ifstream stream(Root() / fixture.path);
  ASSERT_TRUE(stream);
  const std::string source((std::istreambuf_iterator<char>(stream)), {});
  AnalyzedTemplate result;
  TemplateQualification qualification;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileAndAnalyze(source, fixture.path, globals,
                                Options(bytecode), &result, &diagnostic))
      << diagnostic.line << ':' << diagnostic.column << ':'
      << diagnostic.message;
  EXPECT_EQ(result.format.compact_adaptation.has_value(),
            GetParam().compact_adaptation);
  ASSERT_TRUE(QualifyTemplate(source, fixture.path, globals, result,
                              Options(bytecode), &qualification, &diagnostic))
      << diagnostic.message;
  EXPECT_GE(qualification.validated_probe_count, 2u);
}

INSTANTIATE_TEST_SUITE_P(
    RepresentativeSources, QualifiedCurrentTemplateAnalysisTest,
    testing::Values(QualificationCase{&kCurrentSources[5], true},
                    QualificationCase{&kCurrentSources[8], true}),
    [](const testing::TestParamInfo<QualificationCase> &info) {
      return info.param.source->name;
    });

TEST(TemplateAnalysisTest, PlainAndSparkRenderAndSelectInBothFormats) {
  TextFormatBindings globals;
  globals.strings["bos_token"] = "<probe-bos>";
  globals.strings["eos_token"] = "<probe-eos>";
  constexpr std::string_view environment =
      R"({"bos_token":"<probe-bos>","eos_token":"<probe-eos>","messages":[{"role":"user","content":"Hello"}],"tools":[],"add_generation_prompt":true})";
  for (const auto *path :
       {"lib/text/testing/fixtures/chat_templates/plain_chatml/58c1a1f0.jinja",
        "lib/text/testing/fixtures/chat_templates/spark/93d6aa90.jinja"}) {
    SCOPED_TRACE(path);
    std::ifstream stream(Root() / path);
    ASSERT_TRUE(stream);
    const std::string source((std::istreambuf_iterator<char>(stream)), {});
    GeneratedTemplate generated;
    Diagnostic diagnostic;
    ASSERT_TRUE(CompileTemplate(source, path, &generated, &diagnostic))
        << diagnostic.message;
    std::string source_prompt;
    std::tuple<int64_t, int64_t, bool, int64_t, int64_t> source_facts{};
    for (bool bytecode : {false, true}) {
      const auto options = Options(bytecode);
      AnalyzedTemplate analyzed;
      ASSERT_TRUE(AnalyzeTemplate(source, path, generated, globals, options,
                                  &analyzed, &diagnostic))
          << diagnostic.message;
      std::unique_ptr<PreparedTemplate> renderer, selector;
      std::string error, prompt;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          analyzed.renderer, options.helper_root, options.scratch_parent,
          bytecode, &renderer, &error))
          << error;
      ASSERT_TRUE(PreparedTemplate::Prepare(
          analyzed.selector, options.helper_root, options.scratch_parent,
          bytecode, &selector, &error))
          << error;
      ASSERT_TRUE(renderer->Render(environment, &prompt, &error)) << error;
      EXPECT_NE(prompt.find("Hello"), std::string::npos);
      int64_t id = -1, mode = -1;
      ASSERT_TRUE(selector->SelectFormat(environment, &id, &mode, &error))
          << error;
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), analyzed.format.alternatives.size());
      const bool spark =
          std::string_view(path).find("/spark/") != std::string_view::npos;
      EXPECT_EQ(analyzed.reasoning.enabled, spark);
      EXPECT_EQ(analyzed.reasoning.effort_mask, spark ? 20 : 0);
      EXPECT_EQ(analyzed.reasoning.default_effort, spark ? 4 : 0);
      const auto facts = std::make_tuple(id, mode, analyzed.reasoning.enabled,
                                         analyzed.reasoning.effort_mask,
                                         analyzed.reasoning.default_effort);
      if (bytecode) {
        EXPECT_EQ(prompt, source_prompt);
        EXPECT_EQ(facts, source_facts);
      } else {
        source_prompt = std::move(prompt);
        source_facts = facts;
      }
    }
  }
}

} // namespace
} // namespace hrx::text::serve
