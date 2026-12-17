// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/lowering_context.h"
#include "lib/jinja/ast_tools.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>

namespace hrx::jinja::internal {

bool Lowering::AnalyzeBindings(const Template &ast,
                               const MacroAnalysis *source_macros) {
  MacroAnalysis local_macros;
  if (!source_macros) {
    local_macros = AnalyzeMacros(ast.body);
    source_macros = &local_macros;
  }
  for (const auto *node : source_macros->declarations) {
    if (node == source_macros->unsupported_macro || Reserved(node->text)) {
      Fail(node->offset, "macros require unique module-level names");
      return false;
    }
    for (const auto &parameter : node->parameters)
      if (Reserved(parameter))
        Fail(node->offset, "reserved macro parameter: " + parameter);
    if (failed_)
      return false;
  }
  macros_ = source_macros->definitions;
  for (const auto &[name, node] : macros_) {
    for (const auto &parameter : node->parameters)
      if (macros_.count(parameter))
        Fail(node->offset,
             "macro parameters cannot shadow statically resolved macros");
    macro_calls_.try_emplace(name);
    macro_call_sites_.try_emplace(name, 0);
  }
  if (failed_)
    return false;
  for (const auto *call : source_macros->root_calls)
    ++macro_call_sites_.at(call->args[0].text);
  for (const auto &site : source_macros->macro_calls) {
    const auto &callee = site.expression->args[0].text;
    macro_calls_.at(site.owner->text).insert(callee);
    ++macro_call_sites_.at(callee);
  }
  GatherNamespaceIds(ast.body);
  SummarizeMacroObservations();
  DiscoverClosedRegions(ast.body);
  for (const auto &[name, node] : macros_)
    DiscoverClosedRegions(node->body, node->parameters);
  GatherModule(ast.body);
  if (failed_)
    return false;
  for (const auto &[name, node] : macros_)
    AnalyzeCaptures(name);
  CloseCaptures();
  GatherNamespaceFields(ast.body);
  return !failed_;
}

bool Lowering::Reserved(const std::string &name) {
  return name == "loop" || name == "namespace" || name == "raise_exception" ||
         name == "strftime_now" || name == "range" || name == "dict";
}

void Lowering::GatherModule(const std::vector<Node> &nodes) {
  for (const auto &node : nodes) {
    if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture) &&
        node.text.find('.') == std::string::npos) {
      module_names_.insert(node.text);
      std::optional<size_t> identity;
      if (Constructor(node) && !closed_region_constructors_.count(&node)) {
        identity = NamespaceId(node);
      } else if (node.expression.kind == Expr::Kind::Name) {
        if (ambiguous_module_namespaces_.count(node.expression.text))
          ambiguous_module_namespaces_.try_emplace(node.text, node.offset);
        const auto alias = module_bindings_.find(node.expression.text);
        if (alias != module_bindings_.end())
          identity = alias->second;
      }
      if (identity) {
        const auto [it, inserted] =
            module_bindings_.emplace(node.text, *identity);
        if (!inserted && it->second != *identity)
          ambiguous_module_namespaces_.try_emplace(node.text, node.offset);
      }
    }
    if (node.kind == Node::Kind::If) {
      GatherModule(node.body);
      GatherModule(node.otherwise);
    }
  }
}

void Lowering::Calls(const Expr &expr, std::set<std::string> *calls) {
  VisitSyntax(expr, [&](const Expr &value) {
    if (value.kind == Expr::Kind::Call && !value.args.empty() &&
        value.args[0].kind == Expr::Kind::Name &&
        macros_.count(value.args[0].text))
      calls->insert(value.args[0].text);
  });
}

void Lowering::ReferencedNames(const Expr &expr, std::set<std::string> *names) {
  if (expr.kind == Expr::Kind::Name)
    names->insert(expr.text);
  const size_t first = expr.kind == Expr::Kind::Call && !expr.args.empty() &&
                               expr.args[0].kind == Expr::Kind::Name &&
                               expr.args[0].text == "range"
                           ? 1
                           : 0;
  for (size_t i = first; i < expr.args.size(); ++i)
    ReferencedNames(expr.args[i], names);
}

// This is a lexical eligibility query, not namespace value analysis. A bare
// root could escape through an alias or JSON value, so only direct fields and
// defined tests can observe a proved local constructor.

bool Lowering::ClosedRootExpression(const Expr &expr, const std::string &root,
                                    bool constructed) {
  switch (expr.kind) {
  case Expr::Kind::Name:
  case Expr::Kind::String:
  case Expr::Kind::Integer:
  case Expr::Kind::Floating:
  case Expr::Kind::Boolean:
  case Expr::Kind::None:
  case Expr::Kind::Undefined:
  case Expr::Kind::Unary:
  case Expr::Kind::Binary:
  case Expr::Kind::CompareChain:
  case Expr::Kind::Conditional:
  case Expr::Kind::GetItem:
  case Expr::Kind::GetAttr:
  case Expr::Kind::Slice:
  case Expr::Kind::Call:
  case Expr::Kind::Filter:
  case Expr::Kind::Test:
  case Expr::Kind::List:
  case Expr::Kind::Tuple:
  case Expr::Kind::Dict:
    break;
  default:
    return false;
  }
  if (expr.kind == Expr::Kind::Name && expr.text == root)
    return false;
  if (((expr.kind == Expr::Kind::GetAttr) ||
       (expr.kind == Expr::Kind::Test &&
        (expr.text == "defined" || expr.text == "undefined"))) &&
      expr.args.size() == 1 && expr.args[0].kind == Expr::Kind::Name &&
      expr.args[0].text == root)
    return constructed;
  for (const auto &arg : expr.args)
    if (!ClosedRootExpression(arg, root, constructed))
      return false;
  return true;
}

bool Lowering::LoopBindsRoot(const Node &node, const std::string &root) {
  if (node.kind != Node::Kind::For)
    return false;
  const auto comma = node.text.find(',');
  return node.text.substr(0, comma) == root ||
         (comma != std::string::npos && node.text.substr(comma + 1) == root);
}

bool Lowering::ClosedRootNodes(const std::vector<Node> &nodes,
                               const std::string &root, const Node *constructor,
                               bool *constructed) {
  for (const auto &node : nodes) {
    if (!ClosedRootExpression(node.expression, root, *constructed))
      return false;
    if (node.predicate &&
        !ClosedRootExpression(*node.predicate, root, *constructed))
      return false;
    switch (node.kind) {
    case Node::Kind::Text:
    case Node::Kind::Output:
      break;
    case Node::Kind::Set: {
      if (node.text == root) {
        if (Constructor(node) && &node == constructor) {
          *constructed = true;
        } else {
          const auto direct_field =
              (node.expression.kind == Expr::Kind::GetAttr ||
               node.expression.kind == Expr::Kind::GetItem) &&
              node.expression.args.size() >= 1 &&
              node.expression.args[0].kind == Expr::Kind::Name &&
              node.expression.args[0].text == root;
          if (!*constructed || !direct_field)
            return false;
          // A final scalar extraction closes this branch-local namespace
          // lifetime. The scalar local may safely continue after the join.
          *constructed = false;
        }
      } else if (node.text.substr(0, node.text.find('.')) == root &&
                 !*constructed) {
        return false;
      }
      break;
    }
    case Node::Kind::If: {
      bool yes = *constructed, no = *constructed;
      if (!ClosedRootNodes(node.body, root, constructor, &yes) ||
          !ClosedRootNodes(node.otherwise, root, constructor, &no))
        return false;
      *constructed = yes && no;
      break;
    }
    case Node::Kind::For:
    case Node::Kind::Generation: {
      if (LoopBindsRoot(node, root))
        return false;
      bool body = *constructed, otherwise = *constructed;
      if (!ClosedRootNodes(node.body, root, constructor, &body) ||
          !ClosedRootNodes(node.otherwise, root, constructor, &otherwise))
        return false;
      // Neither a zero-iteration loop nor a nested lexical frame establishes
      // a constructor in the enclosing frame.
      break;
    }
    default:
      // New executable syntax must compose its real scope here explicitly.
      return false;
    }
  }
  return true;
}

void Lowering::LocalConstructors(
    const std::vector<Node> &nodes,
    std::map<std::string, std::vector<const Node *>> *constructors) {
  for (const auto &node : nodes) {
    if (Constructor(node))
      (*constructors)[node.text].push_back(&node);
    LocalConstructors(node.body, constructors);
    LocalConstructors(node.otherwise, constructors);
  }
}

std::set<std::string> Lowering::ClosedLocalRoots(const Node &macro) {
  std::map<std::string, std::vector<const Node *>> constructors;
  LocalConstructors(macro.body, &constructors);
  std::set<std::string> roots;
  for (const auto &[root, sites] : constructors) {
    if (sites.size() != 1 || root.find('.') != std::string::npos ||
        std::find(macro.parameters.begin(), macro.parameters.end(), root) !=
            macro.parameters.end())
      continue;
    bool constructed = false;
    if (ClosedRootNodes(macro.body, root, sites.front(), &constructed))
      roots.insert(root);
  }
  return roots;
}

void MacroRootObservations::Add(const std::string &name,
                                std::set<std::string> roots) {
  direct_.emplace(name, std::move(roots));
}

bool MacroRootObservations::Observes(
    const std::string &name, const std::string &root,
    const std::map<std::string, std::set<std::string>> &calls) {
  const auto key = std::make_pair(name, root);
  if (const auto found = reachable_.find(key); found != reachable_.end())
    return found->second;

  // Only publish a result for the original question. A callee reached while
  // visiting its own ancestor cannot assume that ancestry is unreachable.
  std::vector<std::string> pending{name};
  std::set<std::string> visited;
  bool observes = false;
  while (!pending.empty()) {
    const auto macro = std::move(pending.back());
    pending.pop_back();
    if (!visited.insert(macro).second)
      continue;
    if (direct_.at(macro).count(root)) {
      observes = true;
      break;
    }
    const auto &callees = calls.at(macro);
    pending.insert(pending.end(), callees.begin(), callees.end());
  }
  reachable_.emplace(key, observes);
  return observes;
}

void Lowering::SummarizeMacroObservations() {
  for (const auto &[name, macro] : macros_) {
    std::set<std::string> names, writes;
    std::set<size_t> constructors;
    // Region closure needs the conservative view before any regions have
    // been classified. Capture lowering separately applies closed regions.
    ReferencedNames(macro->body, &names, &writes, &constructors, {}, false);
    for (const auto &value : macro->defaults)
      ReferencedNames(value, &names);
    names.insert(writes.begin(), writes.end());
    names.insert(macro->parameters.begin(), macro->parameters.end());
    macro_observations_.Add(name, std::move(names));
  }
}

bool Lowering::RegionCallsSafe(const Expr &expr, const std::string &root) {
  std::set<std::string> calls;
  Calls(expr, &calls);
  for (const auto &callee : calls)
    if (macro_observations_.Observes(callee, root, macro_calls_))
      return false;
  return true;
}

bool Lowering::RegionCallsSafe(const std::vector<Node> &nodes,
                               const std::string &root) {
  for (const auto &node : nodes) {
    if (!RegionCallsSafe(node.expression, root) ||
        (node.predicate && !RegionCallsSafe(*node.predicate, root)) ||
        !RegionCallsSafe(node.body, root) ||
        !RegionCallsSafe(node.otherwise, root))
      return false;
  }
  return true;
}

void Lowering::RegionCandidates(
    const std::vector<Node> &nodes,
    std::map<std::string, std::vector<ClosedRegion>> *candidates) {
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue;
    if (node.kind == Node::Kind::If) {
      for (bool yes : {true, false}) {
        const auto &arm = yes ? node.body : node.otherwise;
        for (const auto &statement : arm)
          if (Constructor(statement) &&
              statement.text.find('.') == std::string::npos)
            (*candidates)[statement.text].push_back({&node, &statement, yes});
      }
    }
    // A loop remains in the enclosing lexical frame: each iteration may use
    // and then demote a branch-local namespace before the next statement.
    RegionCandidates(node.body, candidates);
    RegionCandidates(node.otherwise, candidates);
  }
}

bool Lowering::ClosedRegionFrame(const std::vector<Node> &nodes,
                                 const std::string &root,
                                 const std::vector<ClosedRegion> &regions,
                                 bool *crossed, size_t *remaining,
                                 bool module_frame) {
  const bool all_demoted =
      std::all_of(regions.begin(), regions.end(),
                  [](const ClosedRegion &region) { return region.demoted; });
  for (const auto &node : nodes) {
    if (node.kind == Node::Kind::Macro)
      continue;
    const auto region = [&](bool yes) {
      return std::any_of(regions.begin(), regions.end(), [&](const auto &r) {
        return r.owner == &node && r.yes == yes;
      });
    };
    // Check sibling arms/conditions too, even when textually before the arm.
    const bool yes = region(true), no = region(false);
    if (yes || no) {
      *crossed = true;
      *remaining -= static_cast<size_t>(yes) + static_cast<size_t>(no);
    }
    std::set<std::string> reads;
    ReferencedNames(node.expression, &reads);
    if (node.predicate)
      ReferencedNames(*node.predicate, &reads);
    // A subsequent unconditional construction starts a fresh lifetime.
    if (module_frame && *crossed && *remaining == 0 && node.text == root &&
        Constructor(node) && !reads.count(root))
      return true;
    const bool target =
        node.text == root || node.text.rfind(root + ".", 0) == 0;
    const bool scalar_after = all_demoted && *crossed && *remaining == 0;
    if (*crossed &&
        ((!scalar_after &&
          !ClosedRootExpression(node.expression, root, true)) ||
         (!scalar_after && node.predicate &&
          !ClosedRootExpression(*node.predicate, root, true)) ||
         (!scalar_after && reads.count(root)) ||
         (!scalar_after && target &&
          (node.kind == Node::Kind::Set || node.kind == Node::Kind::Capture)) ||
         !RegionCallsSafe(node.expression, root) ||
         (node.predicate && !RegionCallsSafe(*node.predicate, root)) ||
         LoopBindsRoot(node, root)))
      return false;
    switch (node.kind) {
    case Node::Kind::Text:
    case Node::Kind::Output:
    case Node::Kind::Set:
      break;
    case Node::Kind::If:
    case Node::Kind::For:
    case Node::Kind::Capture:
    case Node::Kind::Generation:
      if ((!region(true) && !ClosedRegionFrame(node.body, root, regions,
                                               crossed, remaining, false)) ||
          (!region(false) && !ClosedRegionFrame(node.otherwise, root, regions,
                                                crossed, remaining, false)))
        return false;
      break;
    default:
      return false;
    }
  }
  return true;
}

void Lowering::DiscoverClosedRegions(
    const std::vector<Node> &nodes,
    const std::vector<std::string> &parameters) {
  std::map<std::string, std::vector<ClosedRegion>> candidates;
  RegionCandidates(nodes, &candidates);
  for (auto &[root, regions] : candidates) {
    if (std::find(parameters.begin(), parameters.end(), root) !=
        parameters.end())
      continue;
    bool valid = true, crossed = false;
    size_t remaining = regions.size();
    for (auto &region : regions) {
      bool constructed = false;
      const auto &arm =
          region.yes ? region.owner->body : region.owner->otherwise;
      valid &= ClosedRootNodes(arm, root, region.constructor, &constructed) &&
               RegionCallsSafe(arm, root);
      region.demoted = !constructed;
    }
    if (!valid ||
        !ClosedRegionFrame(nodes, root, regions, &crossed, &remaining, true))
      continue;
    for (const auto &region : regions) {
      closed_region_constructors_.insert(region.constructor);
      const auto gather_demotions = [&](const auto &self,
                                        const std::vector<Node> &body) -> void {
        for (const auto &statement : body) {
          const auto direct_field =
              statement.kind == Node::Kind::Set && statement.text == root &&
              (statement.expression.kind == Expr::Kind::GetAttr ||
               statement.expression.kind == Expr::Kind::GetItem) &&
              !statement.expression.args.empty() &&
              statement.expression.args[0].kind == Expr::Kind::Name &&
              statement.expression.args[0].text == root;
          if (direct_field)
            closed_region_demotions_.insert(&statement);
          self(self, statement.body);
          self(self, statement.otherwise);
        }
      };
      gather_demotions(gather_demotions, region.yes ? region.owner->body
                                                    : region.owner->otherwise);
      auto &arms = closed_region_roots_[region.owner];
      (region.yes ? arms.first : arms.second).insert(root);
    }
  }
}

void Lowering::ReferencedNames(const std::vector<Node> &nodes,
                               std::set<std::string> *names,
                               std::set<std::string> *writes,
                               std::set<size_t> *local_namespaces,
                               const std::set<std::string> &excluded,
                               bool region_exclusions) {
  for (const auto &node : nodes) {
    std::set<std::string> direct;
    ReferencedNames(node.expression, &direct);
    if (node.predicate)
      ReferencedNames(*node.predicate, &direct);
    for (const auto &name : direct)
      if (!excluded.count(name))
        names->insert(name);
    if (node.kind == Node::Kind::Set) {
      const auto dot = node.text.find('.');
      if (dot != std::string::npos) {
        if (!excluded.count(node.text.substr(0, dot))) {
          names->insert(node.text.substr(0, dot));
          writes->insert(node.text.substr(0, dot));
        }
      }
    }
    if (Constructor(node))
      local_namespaces->insert(NamespaceId(node));
    auto yes = excluded, no = excluded;
    if (const auto region = closed_region_roots_.find(&node);
        region_exclusions && region != closed_region_roots_.end()) {
      yes.insert(region->second.first.begin(), region->second.first.end());
      no.insert(region->second.second.begin(), region->second.second.end());
    }
    ReferencedNames(node.body, names, writes, local_namespaces, yes,
                    region_exclusions);
    ReferencedNames(node.otherwise, names, writes, local_namespaces, no,
                    region_exclusions);
  }
}

void Lowering::AnalyzeCaptures(const std::string &name) {
  if (macro_captures_.count(name) || failed_)
    return;
  const auto &macro = *macros_.at(name);
  auto &capture = macro_captures_[name];
  std::set<std::string> names, writes;
  ReferencedNames(macro.body, &names, &writes, &capture.local_namespaces);
  capture.closed_local_roots = ClosedLocalRoots(macro);
  for (const auto &root : capture.closed_local_roots) {
    names.erase(root);
    writes.erase(root);
  }
  for (const auto &value : macro.defaults)
    ReferencedNames(value, &names);
  for (const auto &parameter : macro.parameters)
    names.erase(parameter);
  for (const auto &used : names) {
    if (FindInput(used))
      capture.workers.insert(used);
    if (module_names_.count(used))
      capture.values.insert(used);
    if (const auto ambiguous = ambiguous_module_namespaces_.find(used);
        ambiguous != ambiguous_module_namespaces_.end()) {
      Fail(ambiguous->second,
           "multiple module namespace identities cannot be captured by macros");
      return;
    }
    if (module_bindings_.count(used))
      capture.namespaces.insert(module_bindings_.at(used));
  }
  capture.may_write = !writes.empty();
}

void Lowering::CloseCaptures() {
  // All direct lexical summaries exist before traversing an edge. Monotone
  // union over finite module identities handles cycles without observing a
  // partially discovered signature. Activation-local slots never cross edges.
  bool changed;
  do {
    changed = false;
    for (auto &[name, capture] : macro_captures_) {
      const auto before = capture.values.size() + capture.namespaces.size() +
                          capture.effects.size() + capture.workers.size();
      for (const auto &callee : macro_calls_[name]) {
        const auto &child = macro_captures_.at(callee);
        capture.values.insert(child.values.begin(), child.values.end());
        capture.workers.insert(child.workers.begin(), child.workers.end());
        capture.namespaces.insert(child.namespaces.begin(),
                                  child.namespaces.end());
        capture.effects.insert(child.effects.begin(), child.effects.end());
      }
      // A direct write may use an admitted static alias. Preserve the
      // existing conservative return protocol, including transitively
      // captured slots.
      if (capture.may_write)
        capture.effects.insert(capture.namespaces.begin(),
                               capture.namespaces.end());
      changed |= before != capture.values.size() + capture.namespaces.size() +
                               capture.effects.size() + capture.workers.size();
    }
  } while (changed);
}

void Lowering::EmitMacroFragment() {
  std::set<std::string> reachable;
  const auto prefix = SymbolPrefix();
  ScopedValue canonical(canonical_macros_, true);
  auto pending = emitted_macro_calls_[std::nullopt];
  while (!pending.empty()) {
    const auto name = *pending.begin();
    pending.erase(pending.begin());
    if (!reachable.insert(name).second)
      continue;
    EmitMacro(*macros_.at(name));
    if (failed_)
      return;
    const auto &edges = emitted_macro_calls_[name];
    pending.insert(edges.begin(), edges.end());
  }
  if (!reachable.empty() && !macro_module_.Error().empty()) {
    Fail(0, macro_module_.Error());
    return;
  }
  // Run the same lowering checks on uncalled bodies without publishing their
  // functions, imports, literals or helper requirements.
  {
    ScopedValue definitions(macro_module_);
    ScopedValue declarations(module_);
    ScopedValue dormant(dormant_branch_, true);
    for (const auto &[name, macro] : macros_)
      if (!reachable.count(name)) {
        EmitMacro(*macro);
        if (failed_)
          return;
      }
    if (!macro_module_.Error().empty())
      Fail(0, macro_module_.Error());
    if (!module_.Error().empty())
      Fail(0, module_.Error());
  }
  if (!reachable.empty() && !failed_)
    module_.DefineMacros(std::string(kMacroPrefix), prefix,
                         MacroIdentity(reachable), std::move(macro_module_));
}

std::string
Lowering::MacroIdentity(const std::set<std::string> &reachable) const {
  std::ostringstream identity;
  const auto text = [&](std::string_view value) {
    identity << value.size() << ':' << value;
  };
  const auto names = [&](const char *label, const auto &values) {
    identity << '\n' << label << ':';
    for (const auto &value : values)
      text(value);
  };
  for (const auto &name : reachable) {
    identity << "\nmacro:";
    text(name);
    const auto &capture = macro_captures_.at(name);
    names("values", capture.values);
    names("closed", capture.closed_local_roots);
    names("calls", emitted_macro_calls_.at(name));
    for (const auto &worker : capture.workers) {
      const auto &input = *FindInput(worker);
      identity << "\ninput:" << static_cast<int>(input.kind) << ':'
               << input.present.has_value() << ':';
      text(worker);
    }
    auto ids = capture.namespaces;
    ids.insert(capture.local_namespaces.begin(),
               capture.local_namespaces.end());
    // Runtime argument order is the capture contract. The actual SSA
    // functions and literals distinguish different macro bodies.
    for (const auto id : ids) {
      identity << "\nslot:" << capture.namespaces.count(id) << ':'
               << capture.effects.count(id) << ':'
               << capture.local_namespaces.count(id) << ':';
      text(namespace_nodes_[id]->text);
      names("fields", namespace_fields_.at(id));
    }
  }
  return identity.str();
}

SymbolRef Lowering::MacroSymbol(const std::string &name) {
  return {SymbolPrefix() + "macro." + name};
}

bool Lowering::InlineMacro(const std::string &name) const {
  if (macro_captures_.at(name).effects.empty()) {
    // Keep dynamic layout facts in the caller for leaves. Retaining nested
    // call boundaries and limiting authored copies bounds required inlining.
    constexpr size_t kCollectionInlineCallLimit = 16;
    return entrypoint_dynamic_collections_ && macro_calls_.at(name).empty() &&
           macro_call_sites_.at(name) <= kCollectionInlineCallLimit;
  }
  // Keep mutation-state facts in an acyclic caller instead of propagating
  // wide worker returns. Recursive workers must retain their call boundary.
  std::set<std::string> pending = macro_calls_.at(name), seen;
  while (!pending.empty()) {
    const auto current = *pending.begin();
    pending.erase(pending.begin());
    if (current == name)
      return false;
    if (!seen.insert(current).second)
      continue;
    const auto &calls = macro_calls_.at(current);
    pending.insert(calls.begin(), calls.end());
  }
  return true;
}

Value Lowering::MacroCall(const Expr &expr, State &state) {
  const auto &name = expr.args[0].text;
  if (!frame_.macro)
    called_macros_.insert(name);
  if (!dormant_branch_)
    emitted_macro_calls_[frame_.macro].insert(name);
  const auto &macro = *macros_.at(name);
  const auto &captures = macro_captures_.at(name);
  if (!frame_.macro && !state.defined_macros.count(name)) {
    Fail(expr.offset, "macro call precedes its declaration: " + name);
    return Undefined();
  }
  if (!frame_.macro) {
    std::set<std::string> pending{name}, seen;
    while (!pending.empty()) {
      const auto current = *pending.begin();
      pending.erase(pending.begin());
      if (!seen.insert(current).second)
        continue;
      if (!state.defined_macros.count(current)) {
        Fail(expr.offset,
             "macro dependency is not declared at this call: " + current);
        return Undefined();
      }
      pending.insert(macro_calls_[current].begin(),
                     macro_calls_[current].end());
    }
  }
  std::vector<Value> parameters(macro.parameters.size());
  std::vector<bool> supplied(parameters.size(), false);
  size_t positional = 0;
  for (size_t i = 1; i < expr.args.size(); ++i) {
    size_t parameter = positional++;
    if (const auto keyword = KeywordAt(expr, i); !keyword.empty()) {
      const auto found =
          std::find(macro.parameters.begin(), macro.parameters.end(), keyword);
      parameter = found - macro.parameters.begin();
    }
    if (parameter >= parameters.size() || supplied[parameter]) {
      Fail(expr.offset, "invalid or duplicate macro argument: " + name);
      return Undefined();
    }
    parameters[parameter] = Expression(expr.args[i], state);
    if (parameters[parameter].tuple_data) {
      Fail(
          expr.offset,
          "tuple-derived macro arguments are outside the supported list domain");
      return Undefined();
    }
    supplied[parameter] = true;
  }
  std::vector<ValueId> arguments{Data(frame_.environment)};
  std::vector<std::string> types{"buffer"};
  for (size_t i = 0; i < parameters.size(); ++i) {
    if (!supplied[i])
      parameters[i] = Undefined();
    arguments.insert(arguments.end(), {Data(parameters[i]), parameters[i].kind,
                                       Bool(supplied[i])});
    types.insert(types.end(), {"buffer", "i64", "i1"});
  }
  for (const auto &capture : captures.values) {
    const auto found = state.module_locals.find(capture);
    const auto value = found == state.module_locals.end()
                           ? External(capture, false, expr.offset)
                           : found->second;
    const auto namespace_binding = state.bindings.find(capture);
    if (namespace_binding == state.bindings.end() ||
        state.namespaces.at(namespace_binding->second)
            .may_read_external_fallback)
      UseExternal(value);
    if (value.tuple_data) {
      Fail(
          expr.offset,
          "tuple-derived macro captures are outside the supported list domain");
      return Undefined();
    }
    arguments.insert(arguments.end(), {Data(value), value.kind});
    types.insert(types.end(), {"buffer", "i64"});
  }
  for (const auto &name : captures.workers) {
    const auto &input = *FindInput(name);
    const bool integer = input.kind == InputValueKind::Integer;
    const auto &worker = frame_.workers.at(name);
    arguments.push_back(integer ? worker.native_integer : worker.data);
    types.push_back(integer ? "i64" : "buffer");
    if (input.present) {
      arguments.push_back(
          integer ? worker.native_integer_present
                  : Compare("ne", worker.kind, Tag(ValueTag::Undefined)));
      types.push_back("i1");
    }
  }
  NamespaceValues(NamespaceSubset(state, captures.namespaces), &arguments,
                  &types);
  const auto output = Fresh();
  std::vector<ValueId> results{output};
  std::vector<std::string> result_types{"buffer"};
  auto updated = NamespaceResults(NamespaceSubset(state, captures.effects),
                                  &results, &result_types);
  Line(Join(results) + " = func.call " + MacroSymbol(name) + "(" +
       Join(arguments) + ") : (" + Join(types) + ") -> (" + Join(result_types) +
       ")");
  for (auto &[id, object] : updated.namespaces) {
    // A macro can mutate captured fields, but cannot construct or delete the
    // caller's namespace identity. Its own constructors use distinct slots.
    object.present = state.namespaces.at(id).present;
    object.known_present = state.namespaces.at(id).known_present;
    state.namespaces[id] = std::move(object);
  }
  return {output, Tag(ValueTag::String), KnownKind::String};
}

void Lowering::EmitMacro(const Node &macro) {
  const auto &captures = macro_captures_.at(macro.text);
  State state;
  state.module_frame = false;
  state.bindings = module_bindings_;
  FunctionFrame function;
  function.macro = macro.text;
  ScopedValue frame(frame_, std::move(function));
  FunctionBuilder function_builder(MacroSymbol(macro.text),
                                   InlineMacro(macro.text) ? "inline" : "");
  ScopedValue function_scope(function_, &function_builder);
  // A demanded environment parse may write the function prologue while the
  // macro body is lowered. Pure hoisted operands still precede that call.
  LoomBlock body;
  ScopedValue body_scope(body_, &body);
  const auto environment =
      function_builder.AddArgument("environment", "buffer");
  std::vector<ValueId> provided;
  for (const auto &parameter : macro.parameters) {
    const Value value{function_builder.AddArgument("buffer"),
                      function_builder.AddArgument("i64")};
    state.locals[parameter] = value;
    provided.push_back(function_builder.AddArgument("i1"));
    state.bindings.erase(parameter);
  }
  for (const auto &capture : captures.values) {
    const Value value{function_builder.AddArgument("buffer"),
                      function_builder.AddArgument("i64")};
    state.module_locals[capture] = value;
    if (!state.locals.count(capture))
      state.locals[capture] = value;
  }
  std::vector<std::tuple<const NamedInput *, ValueId, ValueId>>
      worker_parameters;
  for (const auto &name : captures.workers) {
    const auto *input = FindInput(name);
    const auto value = function_builder.AddArgument(
        input->kind == InputValueKind::Integer ? "i64" : "buffer");
    const auto present =
        input->present ? function_builder.AddArgument("i1") : ValueId{};
    worker_parameters.emplace_back(input, value, present);
  }
  std::vector<LoomText> result_types{"buffer"};
  for (const auto id : captures.namespaces) {
    auto &object = state.namespaces[id];
    object.present = function_builder.AddArgument("i1");
    object.known_present = -1;
    const bool effect = captures.effects.count(id);
    if (effect)
      result_types.emplace_back("i1");
    for (const auto &field : namespace_fields_.at(id)) {
      const Value value{function_builder.AddArgument("buffer"),
                        function_builder.AddArgument("i64")};
      object.fields[field] = value;
      if (effect) {
        result_types.emplace_back("buffer");
        result_types.emplace_back("i64");
      }
    }
  }
  function_builder.SetResults(std::move(result_types));
  BeginFunctionOperands();
  frame_.environment = {environment, Tag(ValueTag::Mapping),
                        KnownKind::Mapping};
  for (const auto &[input, value, present] : worker_parameters)
    BindInput(*input, value, present);
  StartOutput(state);
  for (const auto id : captures.local_namespaces)
    if (!state.namespaces.count(id)) {
      auto &object = state.namespaces[id];
      object.present = Bool(false);
      for (const auto &field : namespace_fields_.at(id))
        object.fields[field] = Undefined();
    }
  ResetLoopNamespaces(macro.body, state);
  const size_t first_default = macro.parameters.size() - macro.defaults.size();
  for (size_t i = first_default; i < macro.parameters.size(); ++i) {
    const auto original = state.locals.at(macro.parameters[i]);
    const auto value = SelectValue(
        provided[i], state, [&](State &) { return original; },
        [&](State &branch) {
          return Expression(macro.defaults[i - first_default], branch);
        });
    state.locals[macro.parameters[i]] = value;
  }
  // Defaults use module lookup; only the body shadows these closed roots.
  // Keep module_locals and captured namespace slots for transitive callees.
  for (const auto &root : captures.closed_local_roots) {
    state.bindings.erase(root);
    state.locals.erase(root);
  }
  EmitNodes(macro.body, state);
  FlushOutput(state);
  std::vector<ValueId> values{FinishBuffer(state.output)};
  std::vector<std::string> types{"buffer"};
  NamespaceValues(NamespaceSubset(state, captures.effects), &values, &types);
  Line("func.return " + Join(values) + " : " + Join(types));
  function_builder.Body().Append(std::move(body));
  macro_module_.Define(std::move(function_builder));
}

} // namespace hrx::jinja::internal
