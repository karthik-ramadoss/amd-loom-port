// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/loom_builder.h"
#include "lib/jinja/encoding.h"

#include <algorithm>
#include <utility>

namespace hrx::jinja::internal {
namespace {

const std::string &ResolveSymbol(const std::string &name,
                                 const SymbolAliases &aliases) {
  const auto found = aliases.find(name);
  return found == aliases.end() ? name : found->second;
}

ValueId ResolveValue(ValueId value, const ValueAliases &aliases) {
  for (;;) {
    const auto found = aliases.find(value);
    if (found == aliases.end())
      return value;
    value = found->second;
  }
}

template <typename T, typename Emit>
void Join(const std::vector<T> &items, std::string &out, Emit emit) {
  bool first = true;
  for (const auto &item : items) {
    if (!first)
      out += ", ";
    emit(item);
    first = false;
  }
}

void WriteResultValues(const std::vector<ValueBinding> &results,
                       std::string &out,
                       const std::vector<std::string> &value_names,
                       const ValueAliases &values,
                       const SymbolAliases &symbols) {
  Join(results, out, [&](const ValueBinding &binding) {
    LoomText(binding.value).Write(out, value_names, values, symbols);
  });
  if (!results.empty())
    out += " = ";
}

void WriteResultTypes(const std::vector<ValueBinding> &results,
                      std::string &out,
                      const std::vector<std::string> &value_names,
                      const ValueAliases &values,
                      const SymbolAliases &symbols) {
  Join(results, out, [&](const ValueBinding &binding) {
    binding.type.Write(out, value_names, values, symbols);
  });
}

void RelocateTypes(std::vector<ValueBinding> &bindings,
                   const SymbolAliases &symbols) {
  for (auto &binding : bindings)
    binding.type = binding.type.Relocated(symbols);
}

inline bool IsOwnedSymbolCharacter(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '$' || c >= 128;
}

// Advance over opaque quoted/comment bytes, including unterminated EOF spans.
// Matching declarations or symbols remains the caller's responsibility.
inline bool SkipQuotedOrComment(std::string_view source, size_t *cursor) {
  auto &i = *cursor;
  if (i >= source.size())
    return false;
  if (source[i] == '\"' || source[i] == '\'') {
    const auto quote = source[i++];
    while (i < source.size()) {
      const auto c = source[i++];
      if (c == '\\' && i < source.size())
        ++i;
      else if (c == quote)
        break;
    }
  } else if (source.substr(i, 2) == "//") {
    while (i < source.size() && source[i] != '\n')
      ++i;
  } else if (source.substr(i, 2) == "/*") {
    i += 2;
    while (i < source.size() && source.substr(i, 2) != "*/")
      ++i;
    i = std::min(i + 2, source.size());
  } else {
    return false;
  }
  return true;
}

size_t SymbolEnd(std::string_view source, size_t begin) {
  size_t end = begin;
  while (end < source.size() &&
         IsOwnedSymbolCharacter(static_cast<unsigned char>(source[end])))
    ++end;
  return end;
}

// Only the existing raw wrapper adapter needs to look at text. The compiler's
// own definitions and operands arrive as typed records.
struct SymbolAt {
  SymbolRef symbol;
  size_t end;
};

std::optional<SymbolAt> FirstSymbol(std::string_view line) {
  for (size_t cursor = 0; cursor < line.size();) {
    if (SkipQuotedOrComment(line, &cursor))
      continue;
    if (line[cursor++] != '@')
      continue;
    const size_t end = SymbolEnd(line, cursor);
    if (end != cursor)
      return SymbolAt{{std::string(line.substr(cursor, end - cursor))}, end};
  }
  return std::nullopt;
}

LoomText TokenizeSymbols(std::string_view text) {
  LoomText result;
  size_t start = 0;
  for (size_t cursor = 0; cursor < text.size();) {
    if (SkipQuotedOrComment(text, &cursor))
      continue;
    if (text[cursor++] != '@')
      continue;
    const size_t end = SymbolEnd(text, cursor);
    if (end == cursor)
      continue;
    result += text.substr(start, cursor - 1 - start);
    result += SymbolRef{std::string(text.substr(cursor, end - cursor))};
    start = cursor = end;
  }
  result += text.substr(start);
  return result;
}

} // namespace

LoomText::LoomText(const char *text) : LoomText(std::string_view(text)) {}
LoomText::LoomText(std::string_view text) : LoomText(std::string(text)) {}
LoomText::LoomText(std::string text) {
  if (!text.empty())
    parts_.emplace_back(std::move(text));
}
LoomText::LoomText(ValueId value) { parts_.emplace_back(value); }
LoomText::LoomText(SymbolRef symbol) { parts_.emplace_back(std::move(symbol)); }

LoomText &LoomText::operator+=(LoomText other) {
  for (auto &part : other.parts_)
    parts_.push_back(std::move(part));
  return *this;
}

LoomText operator+(LoomText left, LoomText right) {
  left += std::move(right);
  return left;
}

void LoomText::Write(std::string &out,
                     const std::vector<std::string> &value_names,
                     const ValueAliases &values,
                     const SymbolAliases &symbols) const {
  for (const auto &part : parts_) {
    if (const auto *text = std::get_if<std::string>(&part)) {
      out += *text;
    } else if (const auto *value = std::get_if<ValueId>(&part)) {
      const auto id = ResolveValue(*value, values);
      out += '%';
      out += value_names.at(id.index - 1);
    } else {
      out += '@';
      out += ResolveSymbol(std::get<SymbolRef>(part).name, symbols);
    }
  }
}

LoomText LoomText::Relocated(const SymbolAliases &symbols) const {
  auto result = *this;
  for (auto &part : result.parts_)
    if (auto *symbol = std::get_if<SymbolRef>(&part))
      symbol->name = ResolveSymbol(symbol->name, symbols);
  return result;
}

void LoomBlock::Emit(LoomText instruction) {
  entries_.emplace_back(std::move(instruction));
}

void LoomBlock::Emit(IfRegion region) {
  entries_.emplace_back(std::make_shared<const IfRegion>(std::move(region)));
}

void LoomBlock::Emit(ForRegion region) {
  entries_.emplace_back(std::make_shared<const ForRegion>(std::move(region)));
}

void LoomBlock::Emit(WhileRegion region) {
  entries_.emplace_back(std::make_shared<const WhileRegion>(std::move(region)));
}

void LoomBlock::Append(LoomBlock block) {
  for (auto &entry : block.entries_)
    entries_.push_back(std::move(entry));
}

void LoomBlock::Write(std::string &out, size_t depth,
                      const std::vector<std::string> &value_names,
                      const ValueAliases &values,
                      const SymbolAliases &symbols) const {
  const std::string indent(depth * 2, ' ');
  const auto write = [&](LoomText text) {
    text.Write(out, value_names, values, symbols);
  };
  for (const auto &entry : entries_) {
    out += indent;
    if (const auto *line = std::get_if<LoomText>(&entry)) {
      line->Write(out, value_names, values, symbols);
      out += '\n';
    } else if (const auto *branch =
                   std::get_if<std::shared_ptr<const IfRegion>>(&entry)) {
      const auto &region = **branch;
      WriteResultValues(region.results, out, value_names, values, symbols);
      write("scf.if " + region.condition + " -> (");
      WriteResultTypes(region.results, out, value_names, values, symbols);
      out += ") {\n";
      region.body.Write(out, depth + 1, value_names, values, symbols);
      if (region.otherwise) {
        out += indent + "} else {\n";
        region.otherwise->Write(out, depth + 1, value_names, values, symbols);
      }
      out += indent + "}\n";
    } else if (const auto *loop =
                   std::get_if<std::shared_ptr<const ForRegion>>(&entry)) {
      const auto &region = **loop;
      WriteResultValues(region.results, out, value_names, values, symbols);
      write("scf.for " + region.index + " = [" + region.begin + " to " +
            region.end + " step " + region.step + "](");
      auto local_values = values;
      bool first = true;
      for (const auto &arg : region.arguments) {
        if (!arg.carried) {
          local_values.emplace(arg.value, arg.initial);
          continue;
        }
        if (!first)
          out += ", ";
        write(arg.value + " = " + arg.initial + " : " + arg.type);
        first = false;
      }
      out += ") -> (";
      WriteResultTypes(region.results, out, value_names, values, symbols);
      out += ") {\n";
      region.body.Write(out, depth + 1, value_names, local_values, symbols);
      out += indent + "}\n";
    } else {
      const auto &region = *std::get<std::shared_ptr<const WhileRegion>>(entry);
      WriteResultValues(region.results, out, value_names, values, symbols);
      out += "scf.while(";
      auto local_values = values;
      std::vector<LoopArgument> carried;
      for (const auto &arg : region.arguments) {
        if (arg.carried)
          carried.push_back(arg);
        else
          local_values.emplace(arg.value, arg.initial);
      }
      Join(carried, out, [&](const LoopArgument &arg) {
        write(arg.value + " = " + arg.initial + " : " + arg.type);
      });
      out += ") -> (";
      WriteResultTypes(region.results, out, value_names, values, symbols);
      out += ") {\n";
      region.before.Write(out, depth + 1, value_names, local_values, symbols);
      out += indent + "} do(";
      Join(carried, out, [&](const LoopArgument &arg) {
        write(arg.value + ": " + arg.type);
      });
      out += ") {\n";
      region.after.Write(out, depth + 1, value_names, local_values, symbols);
      out += indent + "}\n";
    }
  }
}

LoomBlock LoomBlock::Relocated(const SymbolAliases &symbols) const {
  if (symbols.empty())
    return *this;
  LoomBlock result;
  for (const auto &entry : entries_) {
    if (const auto *line = std::get_if<LoomText>(&entry)) {
      result.Emit(line->Relocated(symbols));
    } else if (const auto *branch =
                   std::get_if<std::shared_ptr<const IfRegion>>(&entry)) {
      auto region = **branch;
      RelocateTypes(region.results, symbols);
      region.body = region.body.Relocated(symbols);
      if (region.otherwise)
        region.otherwise = region.otherwise->Relocated(symbols);
      result.Emit(std::move(region));
    } else if (const auto *loop =
                   std::get_if<std::shared_ptr<const ForRegion>>(&entry)) {
      auto region = **loop;
      for (auto &arg : region.arguments)
        arg.type = arg.type.Relocated(symbols);
      RelocateTypes(region.results, symbols);
      region.body = region.body.Relocated(symbols);
      result.Emit(std::move(region));
    } else {
      auto region = *std::get<std::shared_ptr<const WhileRegion>>(entry);
      for (auto &arg : region.arguments)
        arg.type = arg.type.Relocated(symbols);
      RelocateTypes(region.results, symbols);
      region.before = region.before.Relocated(symbols);
      region.after = region.after.Relocated(symbols);
      result.Emit(std::move(region));
    }
  }
  return result;
}

FunctionBuilder::FunctionBuilder(SymbolRef name, std::string attributes)
    : name_(std::move(name)), attributes_(std::move(attributes)) {}

ValueId FunctionBuilder::NewValue() {
  value_names_.push_back("j" + std::to_string(next_local_++));
  return {value_names_.size()};
}

ValueId FunctionBuilder::AddArgument(std::string name, LoomText type) {
  value_names_.push_back(std::move(name));
  const ValueId value{value_names_.size()};
  arguments_.push_back({value, std::move(type)});
  return value;
}

ValueId FunctionBuilder::AddArgument(LoomText type) {
  const auto value = NewValue();
  arguments_.push_back({value, std::move(type)});
  return value;
}

void FunctionBuilder::SetResults(std::vector<LoomText> results) {
  results_ = std::move(results);
}

void FunctionBuilder::Write(std::string &out,
                            const SymbolAliases &symbols) const {
  out += "func.def ";
  if (!attributes_.empty())
    out += attributes_ + ' ';
  LoomText(name_).Write(out, value_names_, {}, symbols);
  out += '(';
  Join(arguments_, out, [&](const ValueBinding &argument) {
    (argument.value + ": " + argument.type)
        .Write(out, value_names_, {}, symbols);
  });
  out += ") -> (";
  Join(results_, out, [&](const LoomText &type) {
    type.Write(out, value_names_, {}, symbols);
  });
  out += ") {\n";
  prelude_.Write(out, 1, value_names_, {}, symbols);
  body_.Write(out, 1, value_names_, {}, symbols);
  out += "}\n";
}

FunctionBuilder FunctionBuilder::Relocated(const SymbolAliases &symbols) const {
  if (symbols.empty())
    return *this;
  auto result = *this;
  result.name_.name = ResolveSymbol(name_.name, symbols);
  RelocateTypes(result.arguments_, symbols);
  for (auto &type : result.results_)
    type = type.Relocated(symbols);
  result.prelude_ = result.prelude_.Relocated(symbols);
  result.body_ = result.body_.Relocated(symbols);
  return result;
}

void LoomModuleBuilder::Fail(std::string message) {
  if (error_.empty())
    error_ = std::move(message);
}

bool LoomModuleBuilder::ReserveDefinition(const std::string &name) {
  if (!definitions_.emplace(name).second) {
    Fail("conflicting generated definition: @" + name);
    return false;
  }
  return true;
}

SymbolRef LoomModuleBuilder::InternLiteral(std::string_view bytes,
                                           std::string suggested_name) {
  const auto found = literal_bytes_.find(std::string(bytes));
  if (found != literal_bytes_.end())
    return literals_[found->second].symbol;
  SymbolRef symbol{std::move(suggested_name)};
  AddLiteral({symbol, std::string(bytes)});
  return symbol;
}

std::string_view
LoomModuleBuilder::LiteralBytes(const SymbolRef &symbol) const {
  return literal_symbols_.at(symbol.name);
}

void LoomModuleBuilder::AddLiteral(LoomLiteral literal) {
  if (!ReserveDefinition(literal.symbol.name))
    return;
  literal_symbols_.emplace(literal.symbol.name, literal.bytes);
  literal_bytes_.emplace(literal.bytes, literals_.size());
  entries_.emplace_back(LiteralIndex{literals_.size()});
  literals_.push_back(std::move(literal));
}

void LoomModuleBuilder::Declare(SymbolRef symbol,
                                const FunctionSignature &signature) {
  LoomText spelling = "func.decl ";
  if (!signature.import_module.empty())
    spelling += "import(\"" + signature.import_module + "\") ";
  spelling += symbol + "(";
  for (size_t i = 0; i < signature.inputs.size(); ++i) {
    if (i)
      spelling += ", ";
    const auto name = signature.argument_names.empty()
                          ? "a" + std::to_string(i)
                          : signature.argument_names.at(i);
    spelling += "%" + name + ": " + signature.inputs[i];
  }
  spelling += ")";
  if (signature.explicit_results) {
    spelling += " -> (";
    for (size_t i = 0; i < signature.outputs.size(); ++i) {
      if (i)
        spelling += ", ";
      spelling += signature.outputs[i];
    }
    spelling += ")";
  }
  spelling += "\n";
  AddDeclaration({std::move(symbol), std::move(spelling)});
}

void LoomModuleBuilder::AddDeclaration(Declaration declaration) {
  std::string spelling;
  declaration.spelling.Write(spelling, {}, {}, {});
  const auto [entry, inserted] =
      declarations_.emplace(declaration.symbol.name, spelling);
  if (inserted) {
    entries_.emplace_back(std::move(declaration));
  } else if (entry->second != spelling) {
    Fail("conflicting generated helper declaration: @" +
         declaration.symbol.name);
  }
}

void LoomModuleBuilder::Define(FunctionBuilder function) {
  if (ReserveDefinition(function.Name().name))
    entries_.emplace_back(std::move(function));
}

void LoomModuleBuilder::DefineOpaque(SymbolRef symbol, LoomText definition) {
  AddOpaque({std::move(definition), {std::move(symbol.name)}});
}

void LoomModuleBuilder::DefineOpaque(LoomText definitions,
                                     std::vector<std::string> symbols) {
  AddOpaque({std::move(definitions), std::move(symbols)});
}

void LoomModuleBuilder::AddOpaque(Opaque opaque) {
  for (const auto &name : opaque.definitions)
    if (!ReserveDefinition(name))
      return;
  if (!opaque.source.empty())
    entries_.emplace_back(std::move(opaque));
}

void LoomModuleBuilder::DefineMacros(std::string canonical_prefix,
                                     std::string prefix,
                                     std::string capture_identity,
                                     LoomModuleBuilder body) {
  if (!body.Error().empty()) {
    Fail(body.Error());
    return;
  }
  LoomMacroGroup group;
  group.canonical_prefix = std::move(canonical_prefix);
  group.prefix = std::move(prefix);
  group.capture_identity = std::move(capture_identity);
  for (const auto &name : body.definitions_) {
    if (name.compare(0, group.canonical_prefix.size(),
                     group.canonical_prefix)) {
      Fail("macro group contains an unowned symbol: @" + name);
      return;
    }
    group.symbols.push_back(name.substr(group.canonical_prefix.size()));
  }
  group.canonical_body = body.Source();
  group.body = std::make_shared<const LoomModuleBuilder>(std::move(body));
  AddMacros(std::move(group));
}

void LoomModuleBuilder::AddMacros(LoomMacroGroup macros) {
  for (const auto &suffix : macros.symbols)
    if (!ReserveDefinition(macros.prefix + suffix))
      return;
  macro_keys_.emplace(
      std::make_pair(macros.capture_identity, macros.canonical_body),
      macros_.size());
  entries_.emplace_back(MacroIndex{macros_.size()});
  contains_raw_source_ |= macros.body->ContainsRawSource();
  macros_.push_back(std::move(macros));
}

void LoomModuleBuilder::AppendRaw(std::string_view source) {
  contains_raw_source_ |= !source.empty();
  Opaque opaque;
  size_t start = 0;
  for (size_t cursor = 0; cursor < source.size();) {
    if (cursor == 0 || source[cursor - 1] == '\n') {
      const auto line =
          source.substr(cursor, source.find('\n', cursor) - cursor);
      if (line.substr(0, 10) == "func.decl ") {
        opaque.source += source.substr(start, cursor - start);
        AddOpaque(std::move(opaque));
        opaque = {};
        const auto symbol = FirstSymbol(line);
        if (!symbol || line.find('(', symbol->end) == std::string_view::npos) {
          Fail("invalid compiler-generated helper declaration");
          return;
        }
        AddDeclaration({symbol->symbol, TokenizeSymbols(line) + "\n"});
        cursor += line.size();
        if (cursor < source.size())
          ++cursor;
        start = cursor;
        continue;
      }
      const auto first = line.find_first_not_of(" \t\r");
      const auto definition = first == std::string_view::npos
                                  ? std::string_view()
                                  : line.substr(first);
      if (definition.substr(0, 9) == "func.def " ||
          definition.substr(0, 18) == "global.rodata.def ") {
        if (const auto symbol = FirstSymbol(definition))
          opaque.definitions.push_back(symbol->symbol.name);
      }
    }
    if (SkipQuotedOrComment(source, &cursor))
      continue;
    if (source[cursor++] != '@')
      continue;
    const size_t end = SymbolEnd(source, cursor);
    if (end == cursor)
      continue;
    opaque.source += source.substr(start, cursor - 1 - start);
    opaque.source +=
        SymbolRef{std::string(source.substr(cursor, end - cursor))};
    start = cursor = end;
  }
  opaque.source += source.substr(start);
  if (!source.empty() && source.back() != '\n' && !opaque.source.empty())
    opaque.source += "\n";
  AddOpaque(std::move(opaque));
}

LoomModuleBuilder
LoomModuleBuilder::WithSymbolSuffix(std::string_view suffix) const {
  LoomModuleBuilder result;
  result.contains_raw_source_ = contains_raw_source_;
  if (!error_.empty()) {
    result.Fail(error_);
    return result;
  }
  SymbolAliases aliases;
  for (const auto &name : definitions_)
    aliases[name] = name + std::string(suffix);
  for (const auto &macro : macros_)
    for (const auto &name : macro.symbols)
      aliases[macro.prefix + name] = macro.prefix + std::string(suffix) + name;
  for (const auto &entry : entries_) {
    if (const auto *literal = std::get_if<LiteralIndex>(&entry)) {
      auto copy = literals_[literal->index];
      copy.symbol.name = ResolveSymbol(copy.symbol.name, aliases);
      result.AddLiteral(std::move(copy));
    } else if (const auto *macro = std::get_if<MacroIndex>(&entry)) {
      auto copy = macros_[macro->index];
      copy.prefix += suffix;
      result.AddMacros(std::move(copy));
    } else if (const auto *declaration = std::get_if<Declaration>(&entry)) {
      result.AddDeclaration({{ResolveSymbol(declaration->symbol.name, aliases)},
                             declaration->spelling.Relocated(aliases)});
    } else if (const auto *function = std::get_if<FunctionBuilder>(&entry)) {
      result.Define(function->Relocated(aliases));
    } else {
      auto opaque = std::get<Opaque>(entry);
      opaque.source = opaque.source.Relocated(aliases);
      for (auto &name : opaque.definitions)
        name = ResolveSymbol(name, aliases);
      result.AddOpaque(std::move(opaque));
    }
    if (!result.error_.empty())
      break;
  }
  return result;
}

void LoomModuleBuilder::Merge(const LoomModuleBuilder &other) {
  if (!other.error_.empty()) {
    Fail(other.error_);
    return;
  }
  contains_raw_source_ |= other.contains_raw_source_;
  SymbolAliases aliases;
  for (const auto &literal : other.literals_) {
    const auto &name = literal.symbol.name;
    const auto found = literal_symbols_.find(name);
    if ((found != literal_symbols_.end() && found->second != literal.bytes) ||
        (found == literal_symbols_.end() && definitions_.count(name))) {
      Fail("conflicting compiler-owned literal symbol: @" + name);
      return;
    }
    const auto retained = literal_bytes_.find(literal.bytes);
    if (retained != literal_bytes_.end()) {
      const auto &target = literals_[retained->second].symbol.name;
      if (target != name)
        aliases.emplace(name, target);
    }
    literal_symbols_.emplace(name, literal.bytes);
  }
  std::map<std::pair<std::string, std::string>, size_t> incoming_macros;
  std::set<size_t> retained_incoming;
  for (size_t i = 0; i < other.macros_.size(); ++i) {
    const auto &macro = other.macros_[i];
    const auto key =
        std::make_pair(macro.capture_identity, macro.canonical_body);
    const LoomMacroGroup *retained;
    if (const auto found = macro_keys_.find(key); found != macro_keys_.end()) {
      retained = &macros_[found->second];
    } else {
      const auto [first, inserted] = incoming_macros.emplace(key, i);
      if (inserted) {
        retained_incoming.insert(i);
        continue;
      }
      retained = &other.macros_[first->second];
    }
    if (retained->symbols != macro.symbols) {
      Fail("conflicting compiler-owned macro fragment symbols");
      return;
    }
    for (const auto &suffix : macro.symbols) {
      const auto original = macro.prefix + suffix;
      const auto target = retained->prefix + suffix;
      if (original != target) {
        if (definitions_.count(original) ||
            !aliases.emplace(original, target).second) {
          Fail("conflicting compiler-owned macro symbol: @" + original);
          return;
        }
      }
    }
  }
  for (const auto &entry : other.entries_) {
    if (const auto *literal = std::get_if<LiteralIndex>(&entry)) {
      const auto &owned = other.literals_[literal->index];
      if (!literal_bytes_.count(owned.bytes))
        AddLiteral(owned);
    } else if (const auto *macro = std::get_if<MacroIndex>(&entry)) {
      const auto &owned = other.macros_[macro->index];
      if (retained_incoming.count(macro->index))
        AddMacros(owned);
    } else if (const auto *declaration = std::get_if<Declaration>(&entry)) {
      AddDeclaration({{ResolveSymbol(declaration->symbol.name, aliases)},
                      declaration->spelling.Relocated(aliases)});
    } else if (const auto *function = std::get_if<FunctionBuilder>(&entry)) {
      Define(function->Relocated(aliases));
    } else {
      const auto &opaque = std::get<Opaque>(entry);
      AddOpaque({opaque.source.Relocated(aliases), opaque.definitions});
    }
    if (!error_.empty())
      return;
  }
}

std::string LoomModuleBuilder::LiteralDeclaration(const LoomLiteral &literal) {
  return "global.rodata.def @" + literal.symbol.name + " = bytes(\"" +
         HexBytes(literal.bytes) + "\")\n";
}

void LoomModuleBuilder::CollectLiteralAliases(
    std::map<std::string_view, std::string> &canonical,
    SymbolAliases &duplicates, const SymbolAliases &symbols) const {
  for (const auto &literal : literals_) {
    const auto &name = ResolveSymbol(literal.symbol.name, symbols);
    const auto [existing, added] = canonical.try_emplace(literal.bytes, name);
    if (!added && name != existing->second)
      duplicates.emplace(name, existing->second);
  }
  for (const auto &macro : macros_) {
    SymbolAliases local = symbols;
    for (const auto &suffix : macro.symbols)
      local[macro.canonical_prefix + suffix] =
          ResolveSymbol(macro.prefix + suffix, symbols);
    macro.body->CollectLiteralAliases(canonical, duplicates, local);
  }
}

void LoomModuleBuilder::Write(std::string &out, const SymbolAliases &symbols,
                              const SymbolAliases &duplicates) const {
  SymbolAliases resolved;
  if (!duplicates.empty()) {
    resolved = duplicates;
    for (const auto &[name, local] : symbols)
      resolved[name] = ResolveSymbol(local, duplicates);
  }
  const auto &references = duplicates.empty() ? symbols : resolved;
  for (const auto &entry : entries_) {
    if (const auto *literal = std::get_if<LiteralIndex>(&entry)) {
      const auto &owned = literals_[literal->index];
      const auto &name = ResolveSymbol(owned.symbol.name, symbols);
      if (!duplicates.count(name))
        out += "global.rodata.def @" + name + " = bytes(\"" +
               HexBytes(owned.bytes) + "\")\n";
    } else if (const auto *macro = std::get_if<MacroIndex>(&entry)) {
      const auto &owned = macros_[macro->index];
      SymbolAliases macros = symbols;
      for (const auto &suffix : owned.symbols)
        macros[owned.canonical_prefix + suffix] =
            ResolveSymbol(owned.prefix + suffix, symbols);
      owned.body->Write(out, macros, duplicates);
    } else if (const auto *declaration = std::get_if<Declaration>(&entry)) {
      declaration->spelling.Write(out, {}, {}, references);
    } else if (const auto *function = std::get_if<FunctionBuilder>(&entry)) {
      function->Write(out, references);
    } else {
      std::get<Opaque>(entry).source.Write(out, {}, {}, references);
    }
  }
}

std::string LoomModuleBuilder::Source() const {
  std::string result;
  SymbolAliases duplicates;
  if (!macros_.empty()) {
    std::map<std::string_view, std::string> canonical;
    CollectLiteralAliases(canonical, duplicates, {});
  }
  Write(result, {}, duplicates);
  return result;
}

std::optional<std::string_view>
LoomModuleBuilder::AppendedSource(std::string_view source) const {
  const auto owned = Source();
  if (source.substr(0, owned.size()) != owned)
    return std::nullopt;
  return source.substr(owned.size());
}

} // namespace hrx::jinja::internal
