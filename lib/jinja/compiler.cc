// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/compiler.h"
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/analysis.h"
#include "lib/jinja/ast_tools.h"
#include "lib/jinja/parser.h"
#include "lib/jinja/source_template.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace hrx::jinja {
namespace {

using internal::Lowering;
using internal::LoweringProduct;

void ReportLoweringFailure(std::string_view source, Diagnostic &error) {
  const std::string_view message = error.message;
  constexpr std::pair<std::string_view, std::string_view> named[]{
      {"unsupported filter or arguments: ", "filter."},
      {"unsupported value test: ", "test."},
      {"unsupported method or arguments: ", "method."},
      {"unsupported call or arguments: ", "call."},
      {"unsupported loop attribute: ", "loop.attribute."},
  };
  for (const auto &[prefix, tag] : named) {
    if (message.substr(0, prefix.size()) == prefix) {
      error.unsupported = true;
      AddMissingFeature(source, error.offset,
                        std::string(tag) +
                            std::string(message.substr(prefix.size())),
                        message, error);
      break;
    }
  }
  if (message.substr(0, 7) == "format " ||
      message == "break in a filtered loop is unsupported") {
    error.unsupported = true;
    AddMissingFeature(source, error.offset,
                      message.substr(0, 7) == "format " ? "method.format"
                                                        : "statement.break",
                      message, error);
  }
  if (!error.unsupported &&
      (message.find("unsupported") != std::string_view::npos ||
       message.find("not supported") != std::string_view::npos ||
       message.find("cannot be captured by macros") !=
           std::string_view::npos)) {
    error.unsupported = true;
    AddMissingFeature(source, error.offset, "lowering.constraint", message,
                      error);
  }
  CollectMissingSyntax(source, error);
}

bool MatchOwnership(const GeneratedTemplate &part, Diagnostic &error) {
  if (!part.module) {
    if (part.literals.empty() && part.macro_fragments.empty())
      return true;
    error.message = "unowned compiler literal or macro fragment metadata";
    return false;
  }
  const auto &literals = part.module->Literals();
  if (part.literals.size() != literals.size()) {
    error.message = "invalid compiler-owned literal records";
    return false;
  }
  for (size_t i = 0; i < literals.size(); ++i) {
    const auto &actual = part.literals[i];
    const auto &owned = literals[i];
    if (actual.symbol != owned.symbol.name || actual.bytes != owned.bytes ||
        actual.declaration !=
            internal::LoomModuleBuilder::LiteralDeclaration(owned)) {
      error.message = "invalid compiler-owned literal declaration";
      return false;
    }
  }
  const auto &macros = part.module->MacroGroups();
  if (part.macro_fragments.size() != macros.size()) {
    error.message = "invalid compiler-owned macro fragment records";
    return false;
  }
  for (size_t i = 0; i < macros.size(); ++i) {
    const auto &actual = part.macro_fragments[i];
    const auto &owned = macros[i];
    if (actual.prefix != owned.prefix ||
        actual.identity != owned.capture_identity ||
        actual.source != owned.canonical_body ||
        actual.symbols != owned.symbols) {
      error.message = "invalid compiler-owned macro fragment source";
      return false;
    }
  }
  return true;
}

bool MergeProduct(const GeneratedTemplate &part,
                  internal::LoomModuleBuilder &result, Diagnostic &error) {
  if (!MatchOwnership(part, error))
    return false;
  if (part.module) {
    const auto suffix = part.module->AppendedSource(part.source);
    if (!suffix) {
      error.message = part.macro_fragments.empty()
                          ? "invalid compiler-owned literal or function source"
                          : "invalid compiler-owned macro fragment source";
      return false;
    }
    if (suffix->empty()) {
      result.Merge(*part.module);
    } else {
      auto extended = *part.module;
      extended.AppendRaw(*suffix);
      result.Merge(extended);
    }
  } else {
    internal::LoomModuleBuilder raw;
    raw.AppendRaw(part.source);
    result.Merge(raw);
  }
  error.message = result.Error();
  return error.message.empty();
}

// Admit only fixed member observations of the exact synthetic binding. Reject
// every rebinding and every whole-object use, including all macro captures and
// defaults, so macro closure identity and calling conventions stay unchanged.
bool ProjectedExpression(const Expr &expr, const NamedInputs &inputs,
                         bool macro) {
  const auto &record = inputs.record->name;
  auto named = [&](const Expr &value) {
    return value.kind == Expr::Kind::Name &&
           (value.text == record ||
            std::any_of(
                inputs.values.begin(), inputs.values.end(),
                [&](const auto &input) { return input.name == value.text; }));
  };
  if (!macro &&
      (expr.kind == Expr::Kind::GetAttr ||
       (expr.kind == Expr::Kind::GetItem && expr.args.size() == 2 &&
        expr.args[1].kind == Expr::Kind::String)) &&
      !expr.args.empty() && expr.args[0].kind == Expr::Kind::Name &&
      expr.args[0].text == record)
    return true;
  if (named(expr))
    return !macro && expr.text != record;
  if (expr.kind == Expr::Kind::Call && !expr.args.empty() &&
      (expr.args[0].kind == Expr::Kind::GetAttr ||
       expr.args[0].kind == Expr::Kind::GetItem) &&
      !expr.args[0].args.empty() && named(expr.args[0].args[0]))
    return false;
  return std::all_of(expr.args.begin(), expr.args.end(), [&](const Expr &arg) {
    return ProjectedExpression(arg, inputs, macro);
  });
}
bool ProjectedNodes(const std::vector<Node> &nodes, const NamedInputs &inputs,
                    bool macro = false) {
  for (const auto &node : nodes) {
    bool rebound = false;
    VisitBindingTargets(node, [&](std::string_view name) {
      rebound |=
          name == inputs.record->name ||
          std::any_of(inputs.values.begin(), inputs.values.end(),
                      [&](const auto &input) { return name == input.name; });
    });
    if (rebound)
      return false;
    const bool nested_macro = macro || node.kind == Node::Kind::Macro;
    if (!ProjectedExpression(node.expression, inputs, nested_macro) ||
        (node.predicate &&
         !ProjectedExpression(*node.predicate, inputs, nested_macro)) ||
        !std::all_of(node.defaults.begin(), node.defaults.end(),
                     [&](const Expr &expr) {
                       return ProjectedExpression(expr, inputs, true);
                     }) ||
        !ProjectedNodes(node.body, inputs, nested_macro) ||
        !ProjectedNodes(node.otherwise, inputs, nested_macro))
      return false;
  }
  return true;
}

// This is a source-declaration query, not a value/dataflow evaluator. A whole
// source shadowing check deliberately keeps its supported external-name shape
// conservative and independent of result-variable names or template identities.
class StringDefaultQuery {
public:
  StringDefaultQuery(std::string_view variable, Diagnostic *diagnostic)
      : variable_(variable), diagnostic_(diagnostic) {}

  bool Run(const Template &ast, std::string *out) {
    CheckShadowing(ast.body);
    if (failed_)
      return false;
    ReadNodes(ast.body);
    if (failed_)
      return false;
    if (!found_) {
      Fail(first_use_.value_or(0),
           "no literal default declaration found for external name '" +
               std::string(variable_) + "'");
      return false;
    }
    *out = std::move(value_);
    return true;
  }

private:
  void Fail(size_t offset, std::string message) {
    if (!failed_ && diagnostic_) {
      diagnostic_->offset = offset;
      diagnostic_->message = std::move(message);
    }
    failed_ = true;
  }
  bool TargetContains(std::string_view target) const {
    size_t begin = 0;
    do {
      const auto end = target.find(',', begin);
      if (target.substr(begin,
                        end == std::string_view::npos ? end : end - begin) ==
          variable_)
        return true;
      if (end == std::string_view::npos)
        break;
      begin = end + 1;
    } while (begin < target.size());
    return false;
  }
  void CheckShadowing(const std::vector<Node> &nodes) {
    for (const auto &node : nodes) {
      bool shadowed =
          ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
           node.text == variable_) ||
          (node.kind == Node::Kind::For && TargetContains(node.text)) ||
          (node.kind == Node::Kind::Macro &&
           (node.text == variable_ ||
            std::find(node.parameters.begin(), node.parameters.end(),
                      variable_) != node.parameters.end()));
      if (shadowed)
        Fail(node.offset, "external name '" + std::string(variable_) +
                              "' is shadowed by a source binding");
      CheckShadowing(node.body);
      CheckShadowing(node.otherwise);
    }
  }
  void RecordFirstUse(const Expr &expr) {
    if (!first_use_ && expr.kind == Expr::Kind::Name && expr.text == variable_)
      first_use_ = expr.offset;
  }
  void ReadExpression(const Expr &expr) {
    RecordFirstUse(expr);
    if (expr.kind == Expr::Kind::Filter &&
        (expr.text == "default" || expr.text == "d") && !expr.args.empty() &&
        expr.args[0].kind == Expr::Kind::Name &&
        expr.args[0].text == variable_) {
      const auto prefix = "default declaration for external name '" +
                          std::string(variable_) + "' ";
      internal::DefaultFilterArguments arguments;
      Diagnostic binding;
      if (!internal::BindDefaultFilter(expr, &arguments, &binding)) {
        Fail(binding.offset, binding.message);
      } else if (!arguments.fallback) {
        Fail(expr.offset,
             prefix + "must have exactly one explicit fallback argument");
      } else if (arguments.fallback->kind != Expr::Kind::String) {
        Fail(arguments.fallback->offset,
             prefix + "requires a STRING literal fallback");
      } else if (found_ && value_ != arguments.fallback->text) {
        Fail(expr.offset, "conflicting literal defaults for external name '" +
                              std::string(variable_) + "'");
      } else {
        found_ = true;
        value_ = arguments.fallback->text;
      }
    }
    for (const auto &arg : expr.args)
      ReadExpression(arg);
  }
  void ReadNodes(const std::vector<Node> &nodes) {
    for (const auto &node : nodes) {
      ReadExpression(node.expression);
      if (node.predicate && !first_use_)
        VisitSyntax(*node.predicate,
                    [&](const Expr &expr) { RecordFirstUse(expr); });
      for (const auto &value : node.defaults)
        ReadExpression(value);
      ReadNodes(node.body);
      ReadNodes(node.otherwise);
    }
  }
  std::string_view variable_;
  Diagnostic *diagnostic_;
  std::string value_;
  std::optional<size_t> first_use_;
  bool found_ = false;
  bool failed_ = false;
};

} // namespace

bool internal::BindDefaultFilter(const Expr &expression,
                                 DefaultFilterArguments *out,
                                 Diagnostic *diagnostic) {
  DefaultFilterArguments result;
  size_t positional = 0;
  bool keyword_seen = false;
  for (size_t i = 1; i < expression.args.size(); ++i) {
    const auto &argument = expression.args[i];
    const auto keyword = KeywordAt(expression, i);
    const Expr **slot = nullptr;
    std::string error;
    if (keyword.empty()) {
      if (keyword_seen)
        error = "default positional argument follows a keyword";
      else if (positional >= 2)
        error = "default accepts at most two arguments";
      else
        slot = positional++ == 0 ? &result.fallback : &result.boolean;
    } else {
      keyword_seen = true;
      if (keyword == "default_value")
        slot = &result.fallback;
      else if (keyword == "boolean")
        slot = &result.boolean;
      else
        error = "default supports only default_value and boolean arguments";
    }
    if (slot && *slot)
      error = "default received multiple values for an argument";
    if (!error.empty()) {
      if (diagnostic) {
        diagnostic->offset = argument.offset;
        diagnostic->message = std::move(error);
      }
      return false;
    }
    *slot = &argument;
  }
  *out = result;
  return true;
}

bool internal::CompileTemplate(const SourceTemplate &unit,
                               GeneratedTemplate *out, Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  Diagnostic error;
  if (!out) {
    error.message = "chat template compilation needs an output slot";
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  GeneratedTemplate generated;
  Lowering lowering(source, &error);
  if (!lowering.Run(unit.ast(), &generated, &unit.macro_analysis())) {
    if (diagnostic)
      ReportLoweringFailure(source, error);
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  *out = std::move(generated);
  if (diagnostic)
    *diagnostic = Diagnostic{};
  return true;
}

bool internal::SetGeneratedModule(LoomModuleBuilder module,
                                  GeneratedTemplate &product,
                                  Diagnostic *diagnostic) {
  if (!module.Error().empty()) {
    if (diagnostic)
      diagnostic->message = module.Error();
    return false;
  }
  PublishModule(std::move(module), product);
  if (diagnostic)
    *diagnostic = {};
  return true;
}

bool internal::SuffixGeneratedTemplate(GeneratedTemplate &product,
                                       std::string_view suffix,
                                       Diagnostic *diagnostic) {
  Diagnostic error;
  if (!product.module || !MatchOwnership(product, error) ||
      product.source != product.module->Source() || suffix.empty() ||
      suffix.find_first_not_of(
          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
          std::string_view::npos) {
    if (diagnostic)
      diagnostic->message =
          "symbol relocation requires an unmodified owned product and identifier suffix";
    return false;
  }
  auto relocated = product.module->WithSymbolSuffix(suffix);
  if (!SetGeneratedModule(std::move(relocated), product, diagnostic))
    return false;
  product.entrypoint += suffix;
  return true;
}

bool internal::CompileTemplateDecisionTable(
    std::string_view original_source, std::string_view source_name,
    const DecisionProgram &program, std::string_view entrypoint,
    std::string_view symbol_prefix, const NamedInputs &inputs,
    GeneratedTemplate *out, Diagnostic *diagnostic) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "decision-table compilation needs an output slot";
  } else if (program.predicates.size() >= std::numeric_limits<size_t>::digits ||
             program.predicates.size() >=
                 std::numeric_limits<int64_t>::digits ||
             program.selections.size() !=
                 (size_t{1} << program.predicates.size())) {
    error.message = "decision table must cover all predicate outcomes";
  } else if (Lowering(original_source, &error, LoweringProduct::CompactDecision,
                      {}, entrypoint, symbol_prefix, &inputs, &program)
                 .Run(program.prelude, &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileTemplateIntegerPair(std::string_view original_source,
                                std::string_view source_name,
                                const Template &slice,
                                std::string_view entrypoint,
                                std::string_view symbol_prefix,
                                GeneratedTemplate *out, Diagnostic *diagnostic,
                                const NamedInputs *inputs) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "template integer-pair compilation needs an output slot";
  } else if (Lowering(original_source, &error, LoweringProduct::IntegerPair, {},
                      entrypoint, symbol_prefix, inputs)
                 .Run(slice, &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileTemplateRenderer(std::string_view original_source,
                             std::string_view source_name,
                             const Template &renderer_slice,
                             GeneratedTemplate *out, Diagnostic *diagnostic,
                             std::string_view symbol_suffix,
                             const NamedInputs *inputs) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out) {
    error.message = "template recipe compilation needs an output slot";
  } else if (
      symbol_suffix.find_first_not_of(
          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
      std::string_view::npos) {
    error.message = "template recipe symbol suffix must be an identifier";
  } else if (Lowering(original_source, &error, LoweringProduct::Recipe,
                      symbol_suffix, {}, {},
                      inputs && inputs->record &&
                              !ProjectedNodes(renderer_slice.body, *inputs)
                          ? nullptr
                          : inputs)
                 .Run(renderer_slice, &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = Diagnostic{};
    return true;
  }
  LocateDiagnostic(original_source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CombineGeneratedTemplates(const std::vector<GeneratedTemplate> &parts,
                               std::string_view entrypoint,
                               GeneratedTemplate *out, Diagnostic *diagnostic) {
  Diagnostic error;
  GeneratedTemplate result;
  if (!out || parts.empty() || entrypoint.empty()) {
    error.message =
        "generated template composition needs products, root and output";
  } else {
    result.entrypoint = std::string(entrypoint);
    internal::LoomModuleBuilder module;
    for (const auto &part : parts) {
      if (part.entrypoint == entrypoint) {
        result.native_input_bindings = part.native_input_bindings;
      }
      if (!MergeProduct(part, module, error))
        break;
      for (const auto &helper : part.helper_requirements)
        if (std::find(result.helper_requirements.begin(),
                      result.helper_requirements.end(),
                      helper) == result.helper_requirements.end())
          result.helper_requirements.push_back(helper);
      for (const auto &name : part.external_bindings)
        if (std::find(result.external_bindings.begin(),
                      result.external_bindings.end(),
                      name) == result.external_bindings.end())
          result.external_bindings.push_back(name);
      for (const auto &name : part.protected_bindings)
        if (std::find(result.protected_bindings.begin(),
                      result.protected_bindings.end(),
                      name) == result.protected_bindings.end())
          result.protected_bindings.push_back(name);
    }
    if (error.message.empty()) {
      internal::PublishModule(std::move(module), result);
      *out = std::move(result);
      if (diagnostic)
        *diagnostic = Diagnostic{};
      return true;
    }
  }
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool internal::ReadTemplateStringDefault(const SourceTemplate &unit,
                                         std::string_view variable_name,
                                         std::string *out,
                                         Diagnostic *diagnostic) {
  const auto source = unit.source(), source_name = unit.source_name();
  Diagnostic error;
  std::string result;
  if (!out) {
    error.message = "source default query needs an output slot";
  } else if (variable_name.empty()) {
    error.message = "source default query needs an external variable name";
  } else if (StringDefaultQuery(variable_name, &error)
                 .Run(unit.ast(), &result)) {
    *out = std::move(result);
    if (diagnostic)
      *diagnostic = Diagnostic{};
    return true;
  }
  LocateDiagnostic(source, source_name, &error);
  if (diagnostic)
    *diagnostic = std::move(error);
  return false;
}

bool CompileTemplate(std::string_view source, std::string_view source_name,
                     GeneratedTemplate *out, Diagnostic *diagnostic) {
  if (!out) {
    Diagnostic error;
    error.message = "chat template compilation needs an output slot";
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  std::unique_ptr<SourceTemplate> unit;
  return SourceTemplate::Parse(source, source_name, &unit, diagnostic) &&
         internal::CompileTemplate(*unit, out, diagnostic);
}

bool ReadTemplateStringDefault(std::string_view source,
                               std::string_view source_name,
                               std::string_view variable_name, std::string *out,
                               Diagnostic *diagnostic) {
  if (!out || variable_name.empty()) {
    Diagnostic error;
    error.message =
        !out ? "source default query needs an output slot"
             : "source default query needs an external variable name";
    LocateDiagnostic(source, source_name, &error);
    if (diagnostic)
      *diagnostic = std::move(error);
    return false;
  }
  std::unique_ptr<SourceTemplate> unit;
  return SourceTemplate::Parse(source, source_name, &unit, diagnostic) &&
         internal::ReadTemplateStringDefault(*unit, variable_name, out,
                                             diagnostic);
}

} // namespace hrx::jinja
