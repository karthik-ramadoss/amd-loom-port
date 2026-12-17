// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/source_template.h"
#include "lib/jinja/compiler.h"
#include "gtest/gtest.h"
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace hrx::jinja::testing {
namespace {
TEST(JinjaCompilerTest, StockHy4LowersLiteralFormatCalls) {
  constexpr char path[] = "lib/jinja/testing/fixtures/hy4-flash-c50d4dd3.jinja";
  std::ifstream file(path, std::ios::binary);
  ASSERT_TRUE(file);
  const std::string source{std::istreambuf_iterator<char>(file), {}};
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  ASSERT_TRUE(CompileTemplate(source, path, &generated, &diagnostic))
      << FormatDiagnostic(diagnostic);
  EXPECT_FALSE(generated.source.empty());
}

TEST(JinjaCompilerTest, CompilesGuardedHistoryAndIterableFixtures) {
  for (const std::string_view name :
       {"guarded_head_slice", "guarded_iterable_codec",
        "guarded_positive_length"}) {
    SCOPED_TRACE(name);
    const std::string path =
        "lib/jinja/testing/fixtures/" + std::string(name) + ".jinja";
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file);
    const std::string source{std::istreambuf_iterator<char>(file), {}};
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, path, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    EXPECT_FALSE(generated.source.empty());
  }
}

TEST(JinjaCompilerTest, CompilesWave6cBoundedExpressionsAndNamespaceDemotion) {
  for (const char *path :
       {"lib/jinja/testing/fixtures/wave6c_large_literal.jinja",
        "lib/jinja/testing/fixtures/wave6c_namespace_demotion.jinja"}) {
    SCOPED_TRACE(path);
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file);
    const std::string source{std::istreambuf_iterator<char>(file), {}};
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    ASSERT_TRUE(CompileTemplate(source, path, &generated, &diagnostic))
        << FormatDiagnostic(diagnostic);
    EXPECT_FALSE(generated.source.empty());
  }
}

TEST(JinjaCompilerTest, RejectsUnboundedFormatAndUnownedLoopExit) {
  for (std::string_view source :
       {"{{ pattern.format(value) }}", "{{ '{0:10}'.format(value) }}",
        "{{ '{} {0}'.format(value) }}", "{{ '{}'.format() }}",
        "{{ value is sameas 1 }}", "{% break %}",
        "{% for x in rows if x %}{% break %}{% endfor %}"}) {
    SCOPED_TRACE(source);
    Diagnostic diagnostic;
    GeneratedTemplate generated;
    EXPECT_FALSE(
        CompileTemplate(source, "bounded.jinja", &generated, &diagnostic));
    EXPECT_FALSE(diagnostic.message.empty());
  }
}

TEST(JinjaCompilerTest, ReportsIndependentMissingFeaturesAfterPrimaryFailure) {
  const std::string source =
      "{{ name | wordwrap(20) }}\n"
      "{{ 'string | ignored' }}{# {{ name | ignored }} #}\n"
      "{% include 'roles.jinja' %}\n"
      "{% if number is not unimplemented(1) %}yes{% endif %}\n"
      "{{ again | wordwrap(40) }}";
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  ASSERT_FALSE(CompileTemplate(source, "chat.jinja", &generated, &diagnostic));
  EXPECT_TRUE(diagnostic.unsupported);
  EXPECT_EQ(diagnostic.line, 3u);
  EXPECT_EQ(diagnostic.message,
            "unsupported or misplaced template statement: include");
  ASSERT_EQ(diagnostic.missing_features.size(), 3u);
  EXPECT_EQ(diagnostic.missing_features[0].tag, "filter.wordwrap");
  EXPECT_EQ(diagnostic.missing_features[0].line, 1u);
  EXPECT_EQ(diagnostic.missing_features[0].column, 11u);
  EXPECT_EQ(diagnostic.missing_features[0].snippet,
            "{{ name | wordwrap(20) }}");
  EXPECT_EQ(diagnostic.missing_features[1].tag, "statement.include");
  EXPECT_EQ(diagnostic.missing_features[2].tag, "test.unimplemented");
  EXPECT_NE(FormatDiagnostic(diagnostic).find("Missing Jinja features (3)"),
            std::string::npos);

  ASSERT_FALSE(
      CompileTemplate("{{ value | wordwrap(40) }}\n{{ value | batch(2) }}",
                      "chat.jinja", &generated, &diagnostic));
  EXPECT_EQ(diagnostic.line, 1u);
  ASSERT_EQ(diagnostic.missing_features.size(), 2u);
  EXPECT_EQ(diagnostic.missing_features[1].tag, "filter.batch");
}

TEST(JinjaCompilerTest, LimitsMissingFeatureWitnesses) {
  std::string source;
  for (int i = 0; i < 40; ++i)
    source += "{{ value | custom_" + std::to_string(i) + " }}\n";
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  ASSERT_FALSE(CompileTemplate(source, "chat.jinja", &generated, &diagnostic));
  EXPECT_EQ(diagnostic.missing_features.size(), 24u);
  EXPECT_TRUE(diagnostic.missing_features_limited);
  EXPECT_NE(FormatDiagnostic(diagnostic).find("diagnostic limit reached"),
            std::string::npos);
}

TEST(JinjaCompilerTest, NamespaceRebindingAllowsIndependentMacros) {
  constexpr auto source =
      "{% macro label(value) %}{{ value }}{% endmacro %}"
      "{% set ns = namespace(value='first') %}{{ label(ns.value) }}"
      "{% set ns = namespace(value='second') %}{{ label(ns.value) }}";
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  EXPECT_TRUE(CompileTemplate(source, "rebound.jinja", &generated, &diagnostic))
      << diagnostic.message;
}

TEST(JinjaCompilerTest, MacroCaptureRejectsReboundNamespaceAliases) {
  constexpr auto source =
      "{% set ns = namespace(value='first') %}{% set ref = ns %}"
      "{% macro label() %}{{ ref.value }}{% endmacro %}{{ label() }}"
      "{% set ns = namespace(value='second') %}{% set ref = ns %}"
      "{{ label() }}";
  Diagnostic diagnostic;
  GeneratedTemplate generated;
  EXPECT_FALSE(
      CompileTemplate(source, "rebound.jinja", &generated, &diagnostic));
  EXPECT_NE(diagnostic.message.find("multiple module namespace identities"),
            std::string::npos);
}

TEST(JinjaSourceTest, CollapsesConsecutiveGuardedLiteralRemovals) {
  const std::string source =
      "{% set text = payload | trim %}"
      "{% if 'ab' in text %}{% set text = text.split('ab') | join('') | trim "
      "%}{% endif %}"
      "{% if 'cd' in text %}{% set text = text.split('cd') | join('') | trim "
      "%}{% endif %}";
  std::unique_ptr<SourceTemplate> parsed;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      SourceTemplate::Parse(source, "strip.jinja", &parsed, &diagnostic))
      << FormatDiagnostic(diagnostic);
  ASSERT_EQ(parsed->ast().body.size(), 3u);
  for (size_t i = 1; i < parsed->ast().body.size(); ++i) {
    const auto &statement = parsed->ast().body[i];
    ASSERT_EQ(statement.kind, Node::Kind::Set);
    const auto &replace = statement.expression.args.at(0);
    EXPECT_EQ(replace.kind, Expr::Kind::Filter);
    EXPECT_EQ(replace.text, "replace");
    ASSERT_EQ(replace.args.size(), 3u);
    EXPECT_EQ(replace.args[0].text, "text");
    EXPECT_EQ(replace.args[1].text, i == 1 ? "ab" : "cd");
    EXPECT_TRUE(replace.args[2].text.empty());
  }
}

TEST(JinjaSourceTest, PreservesUnprovedGuardedTransforms) {
  for (const auto *source : {
           "{% set text = payload %}{% if 'x' in text %}"
           "{% set text = text.split('x') | join('') | trim %}{% endif %}",
           "{% set text = payload | trim %}{% if 'x' in text %}"
           "{% set text = text.split('x') | join('-') | trim %}{% endif %}",
           "{% set text = payload | trim %}{% if 'x' in text %}"
           "{% set text = text.split('y') | join('') | trim %}{% endif %}",
           "{% set text = payload | trim %}{% if '' in text %}"
           "{% set text = text.split('') | join('') | trim %}{% endif %}",
       }) {
    SCOPED_TRACE(source);
    std::unique_ptr<SourceTemplate> parsed;
    Diagnostic diagnostic;
    ASSERT_TRUE(
        SourceTemplate::Parse(source, "strip.jinja", &parsed, &diagnostic))
        << FormatDiagnostic(diagnostic);
    ASSERT_EQ(parsed->ast().body.size(), 2u);
    EXPECT_EQ(parsed->ast().body.back().kind, Node::Kind::If);
  }
}

TEST(JinjaParserTest, PreservesPinnedJinjaOperatorPrecedence) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      ParseTemplate("{{ 2 ** 3 ** 2 }}{{ -2 ** 2 }}{{ -x | abs }}"
                    "{{ a + b ~ c }}{{ a + b is odd }}{{ a + b is not odd }}",
                    &ast, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(ast.body.size(), 6u);
  const auto expect_child =
      [&](size_t node, Expr::Kind kind, std::string_view op, size_t child,
          Expr::Kind child_kind, std::string_view child_op) {
        SCOPED_TRACE(node);
        const auto &expr = ast.body[node].expression;
        EXPECT_EQ(expr.kind, kind);
        EXPECT_EQ(expr.text, op);
        ASSERT_LT(child, expr.args.size());
        EXPECT_EQ(expr.args[child].kind, child_kind);
        EXPECT_EQ(expr.args[child].text, child_op);
      };
  using Kind = Expr::Kind;
  expect_child(0, Kind::Binary, "**", 0, Kind::Binary, "**");
  expect_child(1, Kind::Binary, "**", 0, Kind::Unary, "-");
  expect_child(2, Kind::Filter, "abs", 0, Kind::Unary, "-");
  expect_child(3, Kind::Binary, "+", 1, Kind::Binary, "~");
  expect_child(4, Kind::Binary, "+", 1, Kind::Test, "odd");
  expect_child(5, Kind::Binary, "+", 1, Kind::Unary, "not");
}

TEST(JinjaParserTest, ChainedComparisonsKeepOperandBoundaries) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate("{{ not a < b <= c }}"
                            "{{ (a < b) < c < d }}{{ a < (b < c < d) }}"
                            "{{ a in next_value() not in c == d }}"
                            "{{ a < b is odd }}{{ a < b is not odd <= c }}",
                            &ast, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(ast.body.size(), 6u);
  using Kind = Expr::Kind;
  const auto &negated = ast.body[0].expression;
  ASSERT_EQ(negated.kind, Kind::Unary);
  ASSERT_EQ(negated.args.size(), 1u);
  EXPECT_EQ(negated.text, "not");
  EXPECT_EQ(negated.args[0].kind, Kind::CompareChain);
  EXPECT_EQ(negated.args[0].comparison_operators,
            (std::vector<std::string>{"<", "<="}));

  const auto &left_parenthesized = ast.body[1].expression;
  ASSERT_EQ(left_parenthesized.kind, Kind::CompareChain);
  ASSERT_EQ(left_parenthesized.args.size(), 3u);
  EXPECT_EQ(left_parenthesized.args[0].kind, Kind::Binary);
  EXPECT_EQ(left_parenthesized.args[0].text, "<");
  const auto &right_parenthesized = ast.body[2].expression;
  ASSERT_EQ(right_parenthesized.kind, Kind::Binary);
  ASSERT_EQ(right_parenthesized.args.size(), 2u);
  EXPECT_EQ(right_parenthesized.args[1].kind, Kind::CompareChain);

  const auto &mixed = ast.body[3].expression;
  ASSERT_EQ(mixed.kind, Kind::CompareChain);
  ASSERT_EQ(mixed.args.size(), 4u);
  EXPECT_EQ(mixed.comparison_operators,
            (std::vector<std::string>{"in", "not in", "=="}));
  EXPECT_EQ(mixed.args[1].kind, Kind::Call);
  ASSERT_EQ(mixed.args[1].args.size(), 1u);
  EXPECT_EQ(mixed.args[1].args[0].text, "next_value");

  const auto &tested = ast.body[4].expression;
  ASSERT_EQ(tested.kind, Kind::Binary);
  ASSERT_EQ(tested.args.size(), 2u);
  EXPECT_EQ(tested.args[1].kind, Kind::Test);
  EXPECT_EQ(tested.args[1].text, "odd");
  const auto &negated_test = ast.body[5].expression;
  ASSERT_EQ(negated_test.kind, Kind::CompareChain);
  ASSERT_EQ(negated_test.args.size(), 3u);
  ASSERT_EQ(negated_test.args[1].kind, Kind::Unary);
  ASSERT_EQ(negated_test.args[1].args.size(), 1u);
  EXPECT_EQ(negated_test.args[1].args[0].kind, Kind::Test);
  EXPECT_FALSE(ParseTemplate("{{ a not 'in' b }}", &ast, &diagnostic));
}

TEST(JinjaParserTest, ReportsBracketAndQuoteOffsets) {
  Template ast;
  Diagnostic diagnostic;
  EXPECT_FALSE(ParseTemplate("{{ (] }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 4u);
  EXPECT_EQ(diagnostic.message, "mismatched closing bracket");
  EXPECT_FALSE(ParseTemplate("{{ 'open }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 3u);
  EXPECT_EQ(diagnostic.message, "unterminated string literal");
  EXPECT_FALSE(ParseTemplate("{{ 'closed'", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 0u);
  EXPECT_EQ(diagnostic.message, "unterminated template tag");
  EXPECT_FALSE(ParseTemplate("prefix{% raw %}{{ x }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.offset, 6u);
  EXPECT_EQ(diagnostic.message, "missing endraw");
}

TEST(JinjaParserTest, BareTestArgumentsLeaveComparisonsOutside) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate("{{ value is equalto target.answer == expected }}",
                            &ast, &diagnostic))
      << diagnostic.message;
  const auto &expression = ast.body.front().expression;
  ASSERT_EQ(expression.kind, Expr::Kind::Binary);
  ASSERT_EQ(expression.args.size(), 2u);
  EXPECT_EQ(expression.text, "==");
  const auto &test = expression.args.front();
  ASSERT_EQ(test.kind, Expr::Kind::Test);
  ASSERT_EQ(test.args.size(), 2u);
  EXPECT_EQ(test.args[1].kind, Expr::Kind::GetAttr);
  EXPECT_EQ(test.args[1].text, "answer");

  EXPECT_FALSE(
      ParseTemplate("{{ value is integer is even }}", &ast, &diagnostic));
  EXPECT_EQ(diagnostic.message, "cannot chain tests with is");
  ASSERT_TRUE(
      ParseTemplate("{{ value is integer() is even }}", &ast, &diagnostic))
      << diagnostic.message;
  const auto &chained = ast.body.front().expression;
  EXPECT_EQ(chained.kind, Expr::Kind::Test);
  EXPECT_EQ(chained.text, "even");
  ASSERT_EQ(chained.args.size(), 1u);
  EXPECT_EQ(chained.args.front().kind, Expr::Kind::Test);
  EXPECT_EQ(chained.args.front().text, "integer");

  ASSERT_TRUE(ParseTemplate("{{ value is integer in [2] }}", &ast, &diagnostic))
      << diagnostic.message;
  const auto &bare = ast.body.front().expression;
  ASSERT_EQ(bare.kind, Expr::Kind::Test);
  ASSERT_EQ(bare.args.size(), 2u);
  const auto &argument = bare.args[1];
  EXPECT_EQ(argument.kind, Expr::Kind::GetItem);
  ASSERT_EQ(argument.args.size(), 2u);
  EXPECT_EQ(argument.args.front().kind, Expr::Kind::Name);
  EXPECT_EQ(argument.args.front().text, "in");
  ASSERT_TRUE(
      ParseTemplate("{{ value is integer() in [2] }}", &ast, &diagnostic))
      << diagnostic.message;
  const auto &membership = ast.body.front().expression;
  EXPECT_EQ(membership.kind, Expr::Kind::Binary);
  EXPECT_EQ(membership.text, "in");
}

TEST(JinjaParserTest, BoundsStructuralDepthOfFlatElifChains) {
  std::string source = "{% if false %}";
  for (int i = 0; i < 300; ++i)
    source += "{% elif false %}";
  source += "{% endif %}";
  Template ast;
  Diagnostic diagnostic;
  EXPECT_FALSE(ParseTemplate(source, &ast, &diagnostic));
  EXPECT_EQ(diagnostic.message,
            "template block nesting exceeds compiler limit");
  EXPECT_GT(diagnostic.offset, 0u);
}

TEST(AstToolsTest, VisitsPredicatesMacroDefaultsAndBothBodiesInSyntaxOrder) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      ParseTemplate("{% for item in items if keep(item) %}"
                    "{% macro chosen(x=default_value) %}{{ x }}{% endmacro %}"
                    "{% if flag %}{{ yes }}{% else %}{{ no }}{% endif %}"
                    "{% else %}{{ empty }}{% endfor %}"
                    "{% generation %}{{ generated }}{% endgeneration %}",
                    &ast, &diagnostic))
      << diagnostic.message;
  std::vector<Node::Kind> nodes;
  std::vector<std::string> names;
  VisitSyntax(
      ast.body, [&](const Node &node) { nodes.push_back(node.kind); },
      [&](const Expr &expression) {
        if (expression.kind == Expr::Kind::Name)
          names.push_back(expression.text);
      });
  EXPECT_EQ(nodes, (std::vector<Node::Kind>{
                       Node::Kind::For, Node::Kind::Macro, Node::Kind::Output,
                       Node::Kind::If, Node::Kind::Output, Node::Kind::Output,
                       Node::Kind::Output, Node::Kind::Generation,
                       Node::Kind::Output}));
  EXPECT_EQ(names, (std::vector<std::string>{
                       "items", "keep", "item", "default_value", "x", "flag",
                       "yes", "no", "empty", "generated"}));
}

TEST(JinjaAnalysisTest, FreeNamesFollowDefinitionsAndLoopFrames) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate(
      "{% if condition %}{% set both = left %}{% set maybe = 1 %}"
      "{% else %}{% set both = right %}{% endif %}{{ both }}{{ maybe }}"
      "{% for key, value in items if key and loop %}"
      "{{ key }}{{ value }}{{ loop.index }}{% endfor %}{{ key }}"
      "{% set ns.value = rhs %}",
      &ast, &diagnostic))
      << diagnostic.message;
  EXPECT_EQ(FreeNames(ast.body),
            (std::set<std::string>{"condition", "left", "right", "maybe",
                                   "items", "loop", "key", "ns", "rhs"}));
  EXPECT_EQ(
      BoundNames(ast.body),
      (std::set<std::string>{"both", "maybe", "key", "value", "loop", "ns"}));
}

TEST(AstToolsTest, EqualityIgnoresLocationsAndOmittedPositionalKeywordSlots) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(ParseTemplate("{{ chosen(value) }}", &ast, &diagnostic))
      << diagnostic.message;
  const auto &parsed = ast.body.front().expression;
  Expr generated;
  generated.kind = Expr::Kind::Call;
  generated.args = {MakeName("chosen"), MakeName("value")};
  EXPECT_TRUE(SameExpressionIgnoringLocations(parsed, generated));
  generated.offset = 81;
  generated.end = 109;
  generated.args[1].offset = 87;
  generated.args[1].end = 98;
  EXPECT_TRUE(SameExpressionIgnoringLocations(parsed, generated));
  generated.keywords = {"", "named"};
  EXPECT_FALSE(SameExpressionIgnoringLocations(parsed, generated));
  generated.keywords.clear();
  generated.args[1].text = "other";
  EXPECT_FALSE(SameExpressionIgnoringLocations(parsed, generated));
}

TEST(AstToolsTest, ComparisonChainEqualityIncludesOperatorOrder) {
  Template ast;
  Diagnostic diagnostic;
  ASSERT_TRUE(
      ParseTemplate("{{ a < b <= c }}{{ a <= b < c }}", &ast, &diagnostic))
      << diagnostic.message;
  ASSERT_EQ(ast.body.size(), 2u);
  const auto &first = ast.body[0].expression;
  EXPECT_TRUE(SameExpressionIgnoringLocations(first, first));
  EXPECT_FALSE(SameExpressionIgnoringLocations(first, ast.body[1].expression));
}
} // namespace
} // namespace hrx::jinja::testing
