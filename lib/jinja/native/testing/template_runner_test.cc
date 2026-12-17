// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/native/template_runner.h"
#include "lib/jinja/compiler.h"
#include "lib/jinja/parser.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace hrx::jinja::testing {
namespace {
namespace fs = std::filesystem;

class TemplateProbeRunnerTest : public ::testing::TestWithParam<bool> {
protected:
  void SetUp() override {
    const char *temporary = std::getenv("TEST_TMPDIR");
    const char *runfiles = std::getenv("TEST_SRCDIR");
    const char *workspace = std::getenv("TEST_WORKSPACE");
    ASSERT_NE(temporary, nullptr);
    ASSERT_NE(runfiles, nullptr);
    ASSERT_NE(workspace, nullptr);
    helpers_ = (fs::path(runfiles) / workspace).string();
    std::string pattern = (fs::path(temporary) / "runner-test-XXXXXX").string();
    std::vector<char> writable(pattern.begin(), pattern.end());
    writable.push_back('\0');
    const char *created = ::mkdtemp(writable.data());
    ASSERT_NE(created, nullptr);
    scratch_ = created;
  }
  void TearDown() override {
    std::error_code ignored;
    fs::remove_all(scratch_, ignored);
  }
  bool Prepare(const GeneratedTemplate &generated,
               std::unique_ptr<PreparedTemplate> *out, std::string *error) {
    return PreparedTemplate::Prepare(generated, helpers_, scratch_.string(),
                                     GetParam(), out, error);
  }
  bool Compile(std::string_view source, GeneratedTemplate *out,
               std::string *error) {
    Diagnostic diagnostic;
    if (CompileTemplate(source, "runner-test.jinja", out, &diagnostic))
      return true;
    *error = diagnostic.message;
    return false;
  }
  GeneratedTemplate Echo() {
    return {"func.def public @runner.echo(%value: buffer) -> (buffer) {\n"
            "  func.return %value : buffer\n}\n",
            "runner.echo",
            {}};
  }

  GeneratedTemplate Selector() {
    return {"func.def public @runner.select(%value: buffer) -> (i64, i64) {\n"
            "  %format = scalar.constant 42 : i64\n"
            "  %mode = scalar.constant 2 : i64\n"
            "  func.return %format, %mode : i64, i64\n}\n",
            "runner.select",
            {}};
  }

  GeneratedTemplate CallingHelper() {
    auto generated = Echo();
    generated.source =
        "func.decl @runner.helper(%input: buffer) -> (buffer)\n"
        "func.def public @runner.echo(%input: buffer) -> (buffer) {\n"
        "  %result = func.call @runner.helper(%input) : (buffer) -> (buffer)\n"
        "  func.return %result : buffer\n}\n";
    generated.helper_requirements = {"helper.loom"};
    return generated;
  }

  std::string helpers_;
  fs::path scratch_;
};

TEST_P(TemplateProbeRunnerTest, SingletonTestsAndLiteralFormat) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(
      "{{ '<{1}> {{ {0} }} {1}'.format(label, marker) }}|"
      "{{ '{}:{}'.format(zero is sameas false, missing is sameas none) }}|"
      "{{ value is sameas(other=True) }}|{{ null is sameas none }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(
      R"({"label":"L","marker":"Ω","zero":0,"value":true,"null":null})",
      &rendered, &error))
      << error;
  EXPECT_EQ(rendered, "<Ω> { L } Ω|False:False|True|True");
}

TEST_P(TemplateProbeRunnerTest, BreakPreservesPositionsAndStopsNestedLoop) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(
      "{% set ns = namespace(total=0) %}"
      "{% for x in rows %}"
      "{% for n in range(5) %}"
      "{% if n == x %}{% break %}{% endif %}"
      "{% if n > x %}{{ raise_exception('ran after break') }}{% endif %}"
      "{% if n == 1 %}{% continue %}{% endif %}"
      "{{ loop.index0 }}/{{ loop.length }};"
      "{% set ns.total = ns.total + n %}"
      "{% endfor %}|"
      "{% endfor %}{{ ns.total }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(R"({"rows":[0,2,3]})", &rendered, &error))
      << error;
  EXPECT_EQ(rendered, "|0/5;|0/5;2/5;|2");
  ASSERT_TRUE(prepared->Render(R"({"rows":[]})", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "0");
  ASSERT_TRUE(
      Compile("{% for x in rows %}{% break %}{% else %}empty{% endfor %}",
              &generated, &error))
      << error;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(R"({"rows":[1]})", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "empty");
  ASSERT_TRUE(prepared->Render(R"({"rows":[]})", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "empty");
  ASSERT_TRUE(Compile("{% for x in rows %}{% if x %}{% break %}{% endif %}"
                      "normal{% else %}empty{% endfor %}",
                      &generated, &error))
      << error;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(R"({"rows":[0,1]})", &rendered, &error))
      << error;
  EXPECT_EQ(rendered, "normal");
}

TEST_P(TemplateProbeRunnerTest, RepeatedRenderRecoversAfterTemplateError) {
  GeneratedTemplate generated;
  std::string error;
  ASSERT_TRUE(Compile("{% if fail %}{{ raise_exception('requested failure') }}"
                      "{% else %}{{ value|default('') }}{% endif %}",
                      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  std::string output = "unchanged";
  ASSERT_TRUE(prepared->Render(R"({"value":"first"})", &output, &error))
      << error;
  EXPECT_EQ(output, "first");
  EXPECT_FALSE(prepared->Render(R"({"fail":true})", &output, &error));
  EXPECT_NE(error.find("requested failure"), std::string::npos) << error;
  EXPECT_EQ(output, "first");
  EXPECT_FALSE(prepared->Render("[]", &output, &error));
  EXPECT_EQ(output, "first");
  ASSERT_TRUE(prepared->Render(R"({"value":"last"})", &output, &error))
      << error;
  EXPECT_EQ(output, "last");
  ASSERT_TRUE(prepared->Render("{}", &output, &error)) << error;
  EXPECT_TRUE(output.empty());
}

TEST_P(TemplateProbeRunnerTest, SameAsUsesSingletonIdentity) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(
      "{{ [yes is sameas true, zero is sameas false, "
      "one is sameas(True), no is sameas(False), "
      "empty is sameas(other=none), absent is not sameas none] | tojson }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(
      R"({"yes":true,"no":false,"zero":0,"one":1,"empty":null})", &rendered,
      &error))
      << error;
  EXPECT_EQ(rendered, "[true, false, false, true, true, true]");
  EXPECT_FALSE(Compile("{{ one is sameas 1 }}", &generated, &error));
}

TEST_P(TemplateProbeRunnerTest, DictConsumesOrderedStringPairs) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(
      "{{ dict((base|items|list) + "
      "(override|items|rejectattr('0','equalto','$ref')|list))|tojson }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(
      R"({"base":{"x":1,"y":2},"override":{"$ref":"ignored","x":3,"z":4}})",
      &rendered, &error))
      << error;
  EXPECT_EQ(rendered, R"({"x": 3, "y": 2, "z": 4})");
  ASSERT_TRUE(Compile("{{ dict(pairs) | tojson }}", &generated, &error))
      << error;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  EXPECT_FALSE(prepared->Render(R"({"pairs":[[true,1]]})", &rendered, &error));
  EXPECT_FALSE(
      prepared->Render(R"({"pairs":[["only-key"]]})", &rendered, &error));
  ASSERT_TRUE(prepared->Render(R"({"pairs":[]})", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "{}");
}

TEST_P(TemplateProbeRunnerTest,
       NamespaceAliasKeepsCapturedIdentityAfterRebind) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(
      "{% set cell=namespace(value='old') %}{% set snapshot=cell %}"
      "{% macro get() %}{{ snapshot.value }}{% endmacro %}"
      "{% set cell=namespace(value='new') %}{{ get() }}|{{ cell.value }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render("{}", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "old|new");
  EXPECT_FALSE(Compile("{% set cell=namespace(value='old') %}"
                       "{% macro get() %}{{ cell.value }}{% endmacro %}"
                       "{% set cell=namespace(value='new') %}{{ get() }}",
                       &generated, &error));
  EXPECT_NE(error.find("multiple module namespace identities"),
            std::string::npos);
}

std::string ReadStockTemplate(const std::string &helpers,
                              std::string_view path) {
  std::ifstream input(fs::path(helpers) /
                          "lib/text/testing/fixtures/chat_templates" / path,
                      std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}

TEST_P(TemplateProbeRunnerTest, StockDiplodocusLowersWithoutFallback) {
  constexpr std::string_view path = "diplodocus/70723815.jinja";
  const std::string source = ReadStockTemplate(helpers_, path);
  ASSERT_FALSE(source.empty());
  GeneratedTemplate generated;
  Diagnostic diagnostic;
  ASSERT_TRUE(CompileTemplate(source, path, &generated, &diagnostic))
      << FormatDiagnostic(diagnostic);
}

TEST_P(TemplateProbeRunnerTest, StockGraniteRendersWithoutFallback) {
  // Granite 4.2 3B has the same chat_template bytes as the 8B source.
  const std::string source =
      ReadStockTemplate(helpers_, "granite/40810e10.jinja");
  ASSERT_FALSE(source.empty());
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(source, &generated, &error)) << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(
      R"({"messages":[{"role":"system","content":"Test system"},{"role":"user","content":"First"},{"role":"assistant","content":"Earlier answer","reasoning_content":"Hidden"},{"role":"user","content":"Latest"}],"tools":[],"reasoning_effort":"low","add_generation_prompt":true})",
      &rendered, &error))
      << error;
  EXPECT_EQ(rendered,
            "<|im_start|>system\nTest system<|im_end|>\n"
            "<|im_start|>user\nFirst<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>\nEarlier answer<|im_end|>\n"
            "<|im_start|>user\nLatest\n\n{reasoning effort: low}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n");
}

TEST_P(TemplateProbeRunnerTest, ConstantIntegerTablePreservesNumericKeys) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(Compile(
      "{% set tiers={20:2,4:9,4:1} %}"
      "{% for key,value in tiers|dictsort %}"
      "{{ key }}={{ value }}{% if limit <= key %}!{% endif %};{% endfor %}"
      "{{ tiers[4] }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(R"({"limit":10})", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "4=1;20=2!;1");
  EXPECT_FALSE(Compile("{% set tiers={4:1} %}"
                       "{% for row in tiers|dictsort %}{{ row }}{% endfor %}",
                       &generated, &error));
  EXPECT_FALSE(
      Compile("{% set tiers={4:1} %}{{ tiers[key] }}", &generated, &error));
  EXPECT_FALSE(Compile("{% set tiers={4:1} %}{% set tiers={4:2} %}"
                       "{{ tiers[4] }}",
                       &generated, &error));
}

TEST_P(TemplateProbeRunnerTest, ContinueKeepsOutputAndLoopPositions) {
  GeneratedTemplate generated;
  std::string error, rendered;
  ASSERT_TRUE(
      Compile("{% for i in range(messages|length) %}{% set m=messages[i] %}"
              "{% if i==0 %}{% if m.role=='system' %}S={{ m.content }};"
              "{% continue %}{% endif %}{% endif %}"
              "{{ loop.index }}:{{ m.content }}:{{ loop.last }};{% endfor %}",
              &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  ASSERT_TRUE(prepared->Render(
      R"({"messages":[{"role":"system","content":"x"},{"role":"user","content":"y"}]})",
      &rendered, &error))
      << error;
  EXPECT_EQ(rendered, "S=x;2:y:True;");
  ASSERT_TRUE(prepared->Render(
      R"({"messages":[{"role":"user","content":"y"}]})", &rendered, &error))
      << error;
  EXPECT_EQ(rendered, "1:y:True;");
  EXPECT_FALSE(Compile("{% continue %}", &generated, &error));
  EXPECT_FALSE(Compile("{% for m in messages %}{% continue %}"
                       "{% else %}empty{% endfor %}",
                       &generated, &error));
}

TEST_P(TemplateProbeRunnerTest, CopiesAliasedBufferBeforeArgumentRelease) {
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(Prepare(Echo(), &prepared, &error)) << error;
  std::string output("a\0b", 3);
  ASSERT_TRUE(prepared->Render(output, &output, &error)) << error;
  EXPECT_EQ(output, std::string("a\0b", 3));
  prepared.reset();
  EXPECT_EQ(output, std::string("a\0b", 3));
  EXPECT_TRUE(fs::is_empty(scratch_));
}

TEST_P(TemplateProbeRunnerTest, KeepsScratchEmptyWithLivePrograms) {
  std::unique_ptr<PreparedTemplate> single;
  std::string error;
  ASSERT_TRUE(Prepare(Echo(), &single, &error)) << error;
  EXPECT_TRUE(fs::is_empty(scratch_));
  ASSERT_TRUE(PreparedTemplate::Prepare(Echo(), helpers_,
                                        (scratch_ / "absent").string(),
                                        GetParam(), &single, &error))
      << error;
  EXPECT_TRUE(fs::is_empty(scratch_));

  auto combined = Echo();
  const auto selector = Selector();
  combined.source += selector.source;
  std::vector<std::unique_ptr<PreparedTemplate>> batch;
  ASSERT_TRUE(PreparedTemplate::PrepareBatch(
      combined, {selector.entrypoint, combined.entrypoint}, helpers_,
      GetParam(), &batch, &error))
      << error;
  ASSERT_EQ(batch.size(), 2u);
  EXPECT_TRUE(fs::is_empty(scratch_));

  std::string single_result, batch_result;
  ASSERT_TRUE(single->Render("echo", &single_result, &error)) << error;
  ASSERT_TRUE(batch[1]->Render("echo", &batch_result, &error)) << error;
  EXPECT_EQ(batch_result, single_result);
  ASSERT_TRUE(Prepare(selector, &single, &error)) << error;
  int64_t single_id = -1, single_mode = -1, batch_id = -1, batch_mode = -1;
  ASSERT_TRUE(single->SelectFormat("{}", &single_id, &single_mode, &error))
      << error;
  ASSERT_TRUE(batch[0]->SelectFormat("{}", &batch_id, &batch_mode, &error))
      << error;
  EXPECT_EQ(batch_id, single_id);
  EXPECT_EQ(batch_mode, single_mode);

  const auto *first = batch[0].get();
  EXPECT_FALSE(PreparedTemplate::PrepareBatch(
      combined, {selector.entrypoint, "runner.missing"}, helpers_, GetParam(),
      &batch, &error));
  ASSERT_EQ(batch.size(), 2u);
  EXPECT_EQ(batch[0].get(), first);
  EXPECT_FALSE(PreparedTemplate::PrepareBatch(
      combined, {selector.entrypoint, selector.entrypoint}, helpers_,
      GetParam(), &batch, &error));
  EXPECT_NE(error.find("duplicate template entrypoint"), std::string::npos);
  auto survivor = std::move(batch[1]);
  batch.clear();
  ASSERT_TRUE(survivor->Render("still live", &batch_result, &error)) << error;
  EXPECT_EQ(batch_result, "still live");
}

TEST_P(TemplateProbeRunnerTest, BatchLinksJinjaNumericHelpers) {
  GeneratedTemplate renderer, combined;
  std::string error;
  ASSERT_TRUE(Compile("{{ lhs * rhs }}|{{ lhs / rhs }}", &renderer, &error))
      << error;
  const auto selector = Selector();
  Diagnostic diagnostic;
  ASSERT_TRUE(CombineGeneratedTemplates(
      {renderer, selector}, renderer.entrypoint, &combined, &diagnostic))
      << diagnostic.message;

  std::unique_ptr<PreparedTemplate> single;
  ASSERT_TRUE(Prepare(renderer, &single, &error)) << error;
  std::vector<std::unique_ptr<PreparedTemplate>> batch;
  ASSERT_TRUE(PreparedTemplate::PrepareBatch(
      combined, {renderer.entrypoint, selector.entrypoint}, helpers_,
      GetParam(), &batch, &error))
      << error;
  ASSERT_EQ(batch.size(), 2u);

  const auto input = R"({"lhs":7.5,"rhs":2.5})";
  std::string baseline, output;
  ASSERT_TRUE(single->Render(input, &baseline, &error)) << error;
  ASSERT_TRUE(batch[0]->Render(input, &output, &error)) << error;
  EXPECT_EQ(baseline, "18.75|3.0");
  EXPECT_EQ(output, baseline);
  EXPECT_TRUE(fs::is_empty(scratch_));
}

TEST_P(TemplateProbeRunnerTest, BundledLibraryKeepsProgramInputsIndependent) {
  GeneratedTemplate generated;
  std::string error;
  ASSERT_TRUE(Compile("{{ lhs / rhs }}", &generated, &error)) << error;
  std::unique_ptr<PreparedTemplate> primer, first, second;
  ASSERT_TRUE(Prepare(generated, &primer, &error)) << error;
  primer.reset();
  ASSERT_TRUE(Prepare(generated, &first, &error)) << error;
  ASSERT_TRUE(Prepare(generated, &second, &error)) << error;
  std::string output;
  ASSERT_TRUE(first->Render(R"({"lhs":2,"rhs":4})", &output, &error)) << error;
  EXPECT_EQ(output, "0.5");
  EXPECT_FALSE(second->Render(R"({"lhs":8,"rhs":0})", &output, &error));
  EXPECT_EQ(output, "0.5");
  ASSERT_TRUE(first->Render(R"({"lhs":3,"rhs":4})", &output, &error)) << error;
  EXPECT_EQ(output, "0.75");
  first.reset();
  ASSERT_TRUE(second->Render(R"({"lhs":1,"rhs":4})", &output, &error)) << error;
  EXPECT_EQ(output, "0.25");
  EXPECT_TRUE(fs::is_empty(scratch_));
}

TEST_P(TemplateProbeRunnerTest, StandardNamedCustomHelpersKeepTheirOwnBytes) {
  GeneratedTemplate generated;
  std::string error;
  ASSERT_TRUE(Compile("{{ value|tojson }}", &generated, &error)) << error;
  std::unique_ptr<PreparedTemplate> original;
  ASSERT_TRUE(Prepare(generated, &original, &error)) << error;

  const auto custom = scratch_ / "custom";
  const std::string jinja = "lib/text/common/jinja.loom";
  for (const auto &resource : generated.helper_requirements) {
    const auto target = custom / resource;
    fs::create_directories(target.parent_path());
    if (resource != jinja) {
      fs::copy_file(fs::path(helpers_) / resource, target);
      continue;
    }
    std::ifstream input(fs::path(helpers_) / resource, std::ios::binary);
    ASSERT_TRUE(input);
    std::string text((std::istreambuf_iterator<char>(input)), {});
    const auto begin = text.find("func.def public @jinja.tojson(");
    ASSERT_NE(begin, std::string::npos);
    const auto end = text.find("\n}\n", begin);
    ASSERT_NE(end, std::string::npos);
    text.replace(begin, end + 3 - begin, R"(
func.def public @jinja.tojson(%value: buffer, %kind: i64, %indent: i64) -> (buffer) {
  %result = buffer.constant utf8("custom") : buffer
  func.return %result : buffer
}
)");
    std::ofstream output(target, std::ios::binary);
    output << text;
    ASSERT_TRUE(output);
  }
  std::string output;
  for (int i = 0; i < 2; ++i) {
    std::unique_ptr<PreparedTemplate> custom_program;
    ASSERT_TRUE(PreparedTemplate::Prepare(generated, custom.string(), {},
                                          GetParam(), &custom_program, &error))
        << error;
    ASSERT_TRUE(custom_program->Render(R"({"value":7})", &output, &error))
        << error;
    EXPECT_EQ(output, "custom");
  }
  ASSERT_TRUE(original->Render(R"({"value":7})", &output, &error)) << error;
  EXPECT_EQ(output, "7");
}

TEST_P(TemplateProbeRunnerTest, PartialBundledFilesRemainUsableOnReuse) {
  const std::string source = "{{ [42, 2] }}";
  Template parsed;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(source, &parsed, &diagnostic))
      << diagnostic.message;
  GeneratedTemplate selector;
  ASSERT_TRUE(CompileTemplateIntegerPair(
      source, "runner-test.jinja", parsed, "runner.select_partial",
      "runner.partial.", &selector, &diagnostic))
      << diagnostic.message;
  selector.helper_requirements = {"lib/text/common/jinja_float.loom"};
  for (int i = 0; i < 2; ++i) {
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    ASSERT_TRUE(Prepare(selector, &prepared, &error)) << error;
    int64_t format = -1, mode = -1;
    ASSERT_TRUE(prepared->SelectFormat("{}", &format, &mode, &error)) << error;
    EXPECT_EQ(format, 42);
    EXPECT_EQ(mode, 2);
  }
  EXPECT_TRUE(fs::is_empty(scratch_));
}

TEST_P(TemplateProbeRunnerTest, RawSourceKeepsBundledOwnerConflict) {
  GeneratedTemplate generated;
  std::string error;
  ASSERT_TRUE(Compile("{{ value|tojson }}", &generated, &error)) << error;
  std::unique_ptr<PreparedTemplate> primer, prepared;
  ASSERT_TRUE(Prepare(generated, &primer, &error)) << error;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  const auto *prior = prepared.get();

  generated.source += R"(
func.def public @jinja.tojson(%value: buffer, %kind: i64, %indent: i64) -> (buffer) {
  func.return %value : buffer
}
)";
  EXPECT_FALSE(Prepare(generated, &prepared, &error));
  EXPECT_NE(error.find("already defined"), std::string::npos) << error;
  EXPECT_EQ(prepared.get(), prior);

  GeneratedTemplate composed;
  Diagnostic diagnostic;
  ASSERT_TRUE(CombineGeneratedTemplates({generated}, generated.entrypoint,
                                        &composed, &diagnostic))
      << diagnostic.message;
  EXPECT_FALSE(Prepare(composed, &prepared, &error));
  EXPECT_NE(error.find("already defined"), std::string::npos) << error;
  EXPECT_EQ(prepared.get(), prior);
}

TEST_P(TemplateProbeRunnerTest, ObservesUpdatedHelperFiles) {
  const auto generated = CallingHelper();
  const auto helper = scratch_ / "helper.loom";
  const auto write_helper = [](const fs::path &path, char value) {
    std::ofstream file(path);
    file << "global.rodata.def @runner.text = utf8(\"" << value
         << "\")\n"
            "func.def public @runner.helper(%value: buffer) -> (buffer) {\n"
            "  %text = global.load @runner.text : buffer\n"
            "  func.return %text : buffer\n}\n";
  };
  write_helper(helper, 'a');
  std::unique_ptr<PreparedTemplate> original, updated;
  std::string error, rendered;
  ASSERT_TRUE(PreparedTemplate::Prepare(generated, scratch_.string(), {},
                                        GetParam(), &original, &error))
      << error;
  ASSERT_TRUE(original->Render("{}", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "a");

  const auto replacement = scratch_ / "replacement.loom";
  write_helper(replacement, 'b');
  fs::last_write_time(replacement, fs::last_write_time(helper));
  ASSERT_EQ(fs::file_size(replacement), fs::file_size(helper));
  fs::rename(replacement, helper);
  ASSERT_TRUE(PreparedTemplate::Prepare(generated, scratch_.string(), {},
                                        GetParam(), &updated, &error))
      << error;
  ASSERT_TRUE(updated->Render("{}", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "b");
  ASSERT_TRUE(original->Render("{}", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "a");
}

TEST_P(TemplateProbeRunnerTest, PreservesPrimaryHelperVisibilityAndDuplicates) {
  auto generated = CallingHelper();
  {
    std::ofstream helper(scratch_ / "helper.loom");
    helper << "func.def @runner.helper(%value: buffer) -> (buffer) {\n"
              "  func.return %value : buffer\n}\n";
  }
  std::string error, rendered;
  std::unique_ptr<PreparedTemplate> single;
  ASSERT_TRUE(PreparedTemplate::Prepare(generated, scratch_.string(), {},
                                        GetParam(), &single, &error))
      << error;
  ASSERT_TRUE(single->Render("private helper", &rendered, &error)) << error;
  EXPECT_EQ(rendered, "private helper");

  {
    std::ofstream duplicate(scratch_ / "duplicate.loom");
    duplicate
        << "func.def public @runner.helper(%value: buffer) -> (buffer) {\n"
           "  func.return %value : buffer\n}\n";
  }
  generated.helper_requirements.push_back("duplicate.loom");
  const auto *original = single.get();
  EXPECT_FALSE(PreparedTemplate::Prepare(generated, scratch_.string(), {},
                                         GetParam(), &single, &error));
  EXPECT_NE(error.find("already defined"), std::string::npos) << error;
  EXPECT_EQ(single.get(), original);
}

TEST_P(TemplateProbeRunnerTest, MissingResourcesPreserveExistingProgram) {
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(Prepare(Echo(), &prepared, &error)) << error;
  auto *original = prepared.get();
  auto missing = Echo();
  missing.helper_requirements = {"missing/helper.loom"};
  EXPECT_FALSE(Prepare(missing, &prepared, &error));
  EXPECT_NE(error.find("missing template helper resource"), std::string::npos);
  EXPECT_EQ(prepared.get(), original);
  std::string output;
  ASSERT_TRUE(prepared->Render("still usable", &output, &error)) << error;
  EXPECT_EQ(output, "still usable");
}

TEST_P(TemplateProbeRunnerTest, RejectsHelperTraversalBeforePreparation) {
  for (const char *path : {"../helper.loom", "lib/../helper.loom",
                           "/helper.loom", "./helper.loom", ""}) {
    SCOPED_TRACE(path);
    auto generated = Echo();
    generated.helper_requirements = {path};
    std::unique_ptr<PreparedTemplate> prepared;
    std::string error;
    EXPECT_FALSE(Prepare(generated, &prepared, &error));
    EXPECT_EQ(prepared, nullptr);
    EXPECT_NE(error.find("invalid template helper resource"),
              std::string::npos);
    EXPECT_TRUE(fs::is_empty(scratch_));
  }
}

TEST_P(TemplateProbeRunnerTest, FailedNativeLoadLeavesScratchEmpty) {
  auto generated = Echo();
  generated.entrypoint = "runner.missing";
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  EXPECT_FALSE(Prepare(generated, &prepared, &error));
  EXPECT_EQ(prepared, nullptr);
  EXPECT_FALSE(error.empty());
  EXPECT_TRUE(fs::is_empty(scratch_));
}

TEST_P(TemplateProbeRunnerTest,
       InvokesTwoScalarSelectorAndPreservesOnTypeError) {
  const auto selector = Selector();
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(Prepare(selector, &prepared, &error)) << error;
  int64_t format = -1, mode = -2;
  ASSERT_TRUE(prepared->SelectFormat("{}", &format, &mode, &error)) << error;
  EXPECT_EQ(format, 42);
  EXPECT_EQ(mode, 2);
  GeneratedTemplate wrong_types{
      "func.def public @runner.wrong(%value: buffer) -> (buffer, buffer) {\n"
      "  func.return %value, %value : buffer, buffer\n}\n",
      "runner.wrong",
      {}};
  ASSERT_TRUE(Prepare(wrong_types, &prepared, &error)) << error;
  EXPECT_FALSE(prepared->SelectFormat("{}", &format, &mode, &error));
  EXPECT_EQ(format, 42);
  EXPECT_EQ(mode, 2);
}

TEST_P(TemplateProbeRunnerTest, EmptyAppendKeepsReadOnlyInitialBuffer) {
  GeneratedTemplate generated;
  generated.entrypoint = "runner.empty_append";
  generated.helper_requirements = {"lib/text/common/strings.loom",
                                   "lib/text/common/json.loom",
                                   "lib/text/common/jinja.loom"};
  generated.source = R"loom(
func.decl @jinja.buf_append(%buf: buffer, %used: offset, %chunk: buffer) -> (buffer, offset)
func.decl @jinja.buf_finish(%buf: buffer, %used: offset) -> (buffer)
global.rodata.def @runner.empty = utf8("")
func.def public @runner.empty_append(%input: buffer) -> (buffer) {
  %empty = global.load @runner.empty : buffer
  %zero = index.constant 0 : offset
  %buf, %used = func.call @jinja.buf_append(%empty, %zero, %empty) : (buffer, offset, buffer) -> (buffer, offset)
  %result = func.call @jinja.buf_finish(%buf, %used) : (buffer, offset) -> (buffer)
  func.return %result : buffer
}
)loom";
  std::unique_ptr<PreparedTemplate> prepared;
  std::string error;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  std::string output = "sentinel";
  ASSERT_TRUE(prepared->Render("{}", &output, &error)) << error;
  EXPECT_TRUE(output.empty());
}

TEST_P(TemplateProbeRunnerTest, RenderBuffersDoNotExposeCapacityOrReuse) {
  GeneratedTemplate generated;
  std::string error;
  ASSERT_TRUE(Compile(
      "{% set saved %}{{ payload }}{% endset %}"
      "{% macro repeat() %}{{ payload }}{% endmacro %}"
      "{% for unused in range(count) %}{{ saved }}{% else %}{{ repeat() }}"
      "{% endfor %}{{ repeat() }}{{ saved }}",
      &generated, &error))
      << error;
  std::unique_ptr<PreparedTemplate> prepared;
  ASSERT_TRUE(Prepare(generated, &prepared, &error)) << error;
  for (const size_t size : {0, 255, 256, 257, 512}) {
    for (const size_t count : {0, 25, 100}) {
      SCOPED_TRACE(size);
      SCOPED_TRACE(count);
      const std::string payload(size, 'x');
      const std::string environment = R"({"payload":")" + payload +
                                      R"(","count":)" + std::to_string(count) +
                                      "}";
      std::string output;
      ASSERT_TRUE(prepared->Render(environment, &output, &error)) << error;
      EXPECT_EQ(output, std::string(size * (count ? count + 2 : 3), 'x'));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SerializedForms, TemplateProbeRunnerTest,
                         ::testing::Bool());

} // namespace
} // namespace hrx::jinja::testing
