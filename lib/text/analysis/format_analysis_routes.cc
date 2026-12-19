// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"
#include "lib/text/analysis/syntax_queries.h"

#include "lib/jinja/source_template.h"

#include <algorithm>
#include <charconv>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::ContainsName;
using jinja::LocateDiagnostic;
using jinja::MakeBinary;
using jinja::MakeBoolean;
using jinja::MakeInteger;
using jinja::MakeUnary;

Expr Analysis::DefaultGuard(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name) {
    if (const auto known = default_conditions_.find(expression.text);
        known != default_conditions_.end() && known->second)
      return MakeBoolean(*known->second);
  }
  Expr result = expression;
  for (auto &argument : result.args)
    argument = DefaultGuard(argument);
  return result;
}

unsigned Analysis::Domain(Origin origin, const Path &path) const {
  if (const auto found = path.domains.find(origin); found != path.domains.end())
    return found->second;
  switch (origin) {
  // Native completed-assistant construction always includes content as
  // STRING or NULL (tool-only); reasoning is omitted or a nonempty STRING.
  // This is the generated record domain, not original request history.
  case Origin::Content:
    return 2 | 4;
  case Origin::Reasoning:
    return 1 | 4;
  case Origin::FunctionName:
  case Origin::ArgumentKey:
    return 4;
  case Origin::Calls:
    return 1 | 64;
  case Origin::Call:
  case Origin::Function:
    return 32;
  case Origin::Arguments:
    return 4 | 32;
  case Origin::ArgumentValue:
    return 2 | 4 | 8 | 16 | 32 | 64;
  case Origin::RepeatFirst:
  case Origin::RepeatLast:
    return 8;
  case Origin::RepeatIndex:
    return 16;
  default:
    return 127;
  }
}

unsigned Analysis::TestMask(std::string_view test) const {
  if (test == "undefined")
    return 1;
  if (test == "defined")
    return 126;
  if (test == "none")
    return 2;
  if (test == "string")
    return 4;
  if (test == "boolean" || test == "true" || test == "false")
    return 8;
  if (test == "number" || test == "integer" || test == "float")
    return 16;
  if (test == "mapping")
    return 32;
  if (test == "sequence")
    return 4 | 64;
  if (test == "iterable")
    return 4 | 32 | 64;
  return 127;
}

void Analysis::Narrow(const Expr &condition, bool truth, Path *path) {
  if (condition.kind == Expr::Kind::Unary && condition.text == "not" &&
      condition.args.size() == 1) {
    Narrow(condition.args[0], !truth, path);
    return;
  }
  if (condition.kind == Expr::Kind::Name) {
    for (const auto &[origin, name] : semantic_names_)
      if (name == condition.text) {
        path->future_truth[origin] = truth;
        if (origin == Origin::Calls) {
          path->domains[origin] = truth ? 64 : 1;
          if (!truth)
            path->domains[Origin::Content] = 4;
        }
      }
    return;
  }
  if (condition.kind == Expr::Kind::Binary && condition.args.size() == 2 &&
      ((condition.text == "and" && truth) ||
       (condition.text == "or" && !truth))) {
    Narrow(condition.args[0], truth, path);
    Narrow(condition.args[1], truth, path);
    return;
  }
  if (truth && IsBinary(condition, ">") && IntegerIs(condition.args[1], 0)) {
    const auto &length = condition.args[0];
    if (length.kind == Expr::Kind::Filter && length.args.size() == 1 &&
        (length.text == "length" || length.text == "count") &&
        RecordField(length.args[0]) == Origin::Content &&
        Domain(Origin::Content, *path) == 4) {
      // The left side of the short-circuit guard has proved non-null STRING.
      // In this domain a successful positive length entails truthiness.
      path->future_truth[Origin::Content] = true;
      return;
    }
  }
  if (condition.kind != Expr::Kind::Test || condition.args.empty() ||
      condition.args[0].kind != Expr::Kind::Name)
    return;
  for (const auto &[origin, name] : semantic_names_)
    if (name == condition.args[0].text) {
      const unsigned mask = TestMask(condition.text);
      if (!truth && (condition.text == "true" || condition.text == "false"))
        return;
      path->domains[origin] =
          Domain(origin, *path) & (truth ? mask : 127 ^ mask);
    }
}

// Only these three identities belong to the same completed record across
// nested calls/argument loops. In particular, ArgumentValue is rebound for
// each member and must never acquire facts from an earlier iteration.
std::optional<Origin> Analysis::RecordField(const Expr &expression) const {
  if (expression.kind != Expr::Kind::Name)
    return std::nullopt;
  for (const auto origin :
       {Origin::Content, Origin::Reasoning, Origin::Calls}) {
    const auto found = semantic_names_.find(origin);
    if (found != semantic_names_.end() && found->second == expression.text)
      return origin;
  }
  return std::nullopt;
}

std::optional<bool> Analysis::RecordTruth(const Expr &expression,
                                          const Path &path) const {
  if (expression.kind == Expr::Kind::Boolean)
    return expression.text == "true" || expression.text == "True";
  if (const auto origin = RecordField(expression)) {
    if (const auto found = path.future_truth.find(*origin);
        found != path.future_truth.end())
      return found->second;
    if (!(Domain(*origin, path) & ~3u))
      return false; // Only undefined/NULL; strings may also be empty.
  }
  if (expression.kind == Expr::Kind::Test && expression.args.size() == 1) {
    if (const auto origin = RecordField(expression.args[0])) {
      unsigned domain = Domain(*origin, path);
      if (const auto found = path.future_truth.find(*origin);
          found != path.future_truth.end() && found->second)
        domain &= ~3u; // A truthy record field cannot be undefined/NULL.
      const auto selected = domain & TestMask(expression.text);
      if (domain && !selected)
        return false;
      if (domain && selected == domain && TestMask(expression.text) != 127 &&
          expression.text != "true" && expression.text != "false")
        return true;
    }
  }
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "==" || expression.text == "!=")) {
    for (size_t subject : {size_t{0}, size_t{1}}) {
      const auto &empty = expression.args[1 - subject];
      const auto origin = RecordField(expression.args[subject]);
      if (origin && empty.kind == Expr::Kind::String && empty.text.empty() &&
          Domain(*origin, path) == 4)
        if (const auto truth = RecordTruth(expression.args[subject], path))
          return expression.text == "!=" ? *truth : !*truth;
    }
  }
  if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
      expression.args.size() == 1) {
    if (const auto truth = RecordTruth(expression.args[0], path))
      return !*truth;
  }
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "and" || expression.text == "or")) {
    const bool conjunction = expression.text == "and";
    const auto a = RecordTruth(expression.args[0], path);
    const auto b = RecordTruth(expression.args[1], path);
    if ((a && *a != conjunction) || (b && *b != conjunction))
      return !conjunction;
    if (a && b)
      return conjunction;
  }
  return std::nullopt;
}

std::optional<bool> Analysis::RecordCondition(const Expr &expression,
                                              const Path &path) {
  if (const auto truth = RecordTruth(expression, path))
    return truth;
  // Retain composite false-AND/true-OR facts which simple domain narrowing
  // cannot encode. Reject an arm only when a predicate becomes provably
  // contradictory; unknown subexpressions never establish a contradiction.
  for (const bool assumed : {true, false}) {
    Path narrowed = path;
    Narrow(expression, assumed, &narrowed);
    if (std::any_of(narrowed.domains.begin(), narrowed.domains.end(),
                    [](const auto &entry) { return entry.second == 0; }))
      return !assumed;
    for (const auto &[predicate, expected] : path.future_conditions)
      if (const auto truth = RecordTruth(predicate, narrowed);
          truth && *truth != expected)
        return !assumed;
  }
  return std::nullopt;
}

// A successful positive length check of a generated nullable STRING can
// only see a nonempty STRING. Earlier predicates can make that arm
// unreachable. Preserve the original checked operation on NULL, where the
// source errors rather than returning zero.
std::optional<Expr> Analysis::UnreachablePositiveLength(const Expr &test,
                                                        const Path &path) {
  if (test.kind != Expr::Kind::Binary || test.text != ">" ||
      test.args.size() != 2 || !IntegerIs(test.args[1], 0))
    return std::nullopt;
  const auto &length = test.args[0];
  if (length.kind != Expr::Kind::Filter || length.args.size() != 1 ||
      (length.text != "length" && length.text != "count"))
    return std::nullopt;
  const auto origin = RecordField(length.args[0]);
  if (!origin || *origin != Origin::Content || (Domain(*origin, path) & ~6u))
    return std::nullopt;
  Path success;
  success.domains = path.domains;
  success.future_truth = path.future_truth;
  success.domains[*origin] = 4;
  success.future_truth[*origin] = true;
  for (const auto &[predicate, expected] : path.future_conditions)
    if (const auto truth = RecordTruth(predicate, success);
        truth && *truth != expected) {
      Expr null_test;
      null_test.kind = Expr::Kind::Test;
      null_test.text = "none";
      null_test.args = {length.args[0]};
      null_test.offset = test.offset;
      null_test.end = test.end;
      return null_test;
    }
  return std::nullopt;
}

std::optional<int64_t> Analysis::GuardInteger(const Expr &expression) const {
  if (expression.kind != Expr::Kind::Integer)
    return std::nullopt;
  int64_t value = 0;
  const auto result =
      std::from_chars(expression.text.data(),
                      expression.text.data() + expression.text.size(), value);
  if (result.ec != std::errc{} ||
      result.ptr != expression.text.data() + expression.text.size())
    return std::nullopt;
  return value;
}

void Analysis::EmptySequenceFacts(const Expr &guard,
                                  std::vector<Expr> *facts) const {
  if (IsBinary(guard, "and")) {
    EmptySequenceFacts(guard.args[0], facts);
    EmptySequenceFacts(guard.args[1], facts);
  }
  if (!IsBinary(guard, "=="))
    return;
  for (size_t i = 0; i < 2; ++i)
    if (const auto value = GuardInteger(guard.args[i]);
        value && *value == 0 &&
        ((guard.args[1 - i].kind == Expr::Kind::Filter &&
          guard.args[1 - i].text == "length") ||
         CountDependent(guard.args[1 - i])))
      facts->push_back(guard.args[1 - i]);
}

Expr Analysis::WithEmptySequences(const Expr &expression,
                                  const std::vector<Expr> &facts) const {
  for (const auto &fact : facts)
    if (SameExpressionIgnoringLocations(expression, fact))
      return MakeInteger(0);
  Expr result = expression;
  for (auto &child : result.args)
    child = WithEmptySequences(child, facts);
  if (result.kind == Expr::Kind::Binary && result.args.size() == 2) {
    const auto a = GuardInteger(result.args[0]),
               b = GuardInteger(result.args[1]);
    // Only the nonnegative ordinal parity used by source role validation
    // is needed here; no general source expression evaluator is introduced.
    if (a && b && result.text == "%" && *a >= 0 && *b > 0)
      return MakeInteger(*a % *b);
    if (a && b && (result.text == "==" || result.text == "!="))
      return MakeBoolean((*a == *b) == (result.text == "=="));
    if (result.args[0].kind == Expr::Kind::Boolean &&
        result.args[1].kind == Expr::Kind::Boolean &&
        (result.text == "==" || result.text == "!="))
      return MakeBoolean((result.args[0].text == result.args[1].text) ==
                         (result.text == "=="));
  }
  return SimplifyBoolean(std::move(result));
}

bool Analysis::AddGuard(std::vector<Expr> *guards, const Expr &guard) const {
  if (guard.kind == Expr::Kind::Boolean)
    return guard.text == "true" || guard.text == "True";
  for (const auto &prior : *guards) {
    if (SameExpressionIgnoringLocations(prior, guard))
      return true;
    if (IsNegationOf(prior, guard) || IsNegationOf(guard, prior))
      return false;
  }
  std::vector<Expr> empty_sequences;
  EmptySequenceFacts(guard, &empty_sequences);
  for (const auto &prior : *guards)
    EmptySequenceFacts(prior, &empty_sequences);
  if (!empty_sequences.empty()) {
    auto contradicted = [&](const Expr &candidate) {
      const auto value = WithEmptySequences(candidate, empty_sequences);
      return value.kind == Expr::Kind::Boolean && value.text == "false";
    };
    if (contradicted(guard) ||
        std::any_of(guards->begin(), guards->end(), contradicted))
      return false;
  }
  guards->push_back(guard);
  return true;
}

std::vector<Expr> Analysis::RuntimeGuards(const Path &path) const {
  std::vector<Expr> result;
  for (const auto &guard : path.guards)
    if (!ContainsGuard(path.proof_guards, guard))
      result.push_back(guard);
  return result;
}

std::vector<Path> Analysis::FormatChoices(const std::vector<Path> &paths,
                                          bool preserve_validation) {
  constexpr size_t kRouteLimit = 128;
  constexpr size_t kSplitLimit = 512;
  size_t splits = 0;
  std::vector<Path> pending = paths, result;
  while (!pending.empty()) {
    if (pending.size() + result.size() > kRouteLimit || splits == kSplitLimit) {
      Fail(pending.back().parts.empty()
               ? 0
               : pending.back().parts.front().source.begin,
           "request framing choices exceed the bounded analysis budget");
      return {};
    }
    Path current = std::move(pending.back());
    pending.pop_back();
    if (!CheckExpansion(SpendExpansion(current.parts), current_statement_))
      return {};
    Parts yes, no;
    Expr condition;
    bool yes_error = false, no_error = false, validation_only = false;
    size_t choice_offset = 0;
    if (!SplitRequestChoice(current.parts, &yes, &no, &condition, &yes_error,
                            &no_error, &choice_offset, preserve_validation,
                            current.retained_validations, &validation_only,
                            true)) {
      result.push_back(std::move(current));
      continue;
    }
    ++splits;
    Path other = current;
    const Expr negated = MakeUnary("not", condition);
    const auto routing = RuntimeGuards(current);
    const bool yes_possible =
        !yes_error && AddGuard(&current.guards, condition);
    const bool no_possible = !no_error && AddGuard(&other.guards, negated);
    if (validation_only) {
      current.retained_validations.emplace_back(choice_offset, condition);
      other.retained_validations.emplace_back(choice_offset, condition);
      // A redundant inner validation cannot erase a real outer framing
      // decision that already uses the same predicate.
      if (!ContainsGuard(routing, condition))
        current.proof_guards.push_back(condition);
      if (!ContainsGuard(routing, negated))
        other.proof_guards.push_back(negated);
    } else if (preserve_validation && yes_possible != no_possible &&
               !current.proof_guards.empty()) {
      // If the other framing arm is excluded only by completed-target
      // validation, its surviving arm is an inference fact, not input
      // admission. Genuine request/style branches remain runtime guards.
      auto without_validation = routing;
      if (yes_possible && !no_error && AddGuard(&without_validation, negated))
        current.proof_guards.push_back(condition);
      if (no_possible && !yes_error && AddGuard(&without_validation, condition))
        other.proof_guards.push_back(negated);
    }
    if (const auto retention = retention_choices_.find(choice_offset);
        retention != retention_choices_.end()) {
      current.retention[choice_offset] = {retention->second.first, true,
                                          retention->second.second, condition};
      other.retention[choice_offset] = {retention->second.first, false,
                                        !retention->second.second, condition};
    }
    if (yes_possible) {
      current.parts = std::move(yes);
      pending.push_back(std::move(current));
    }
    if (no_possible) {
      other.parts = std::move(no);
      pending.push_back(std::move(other));
    }
  }
  return result;
}

bool Analysis::IntegerIs(const Expr &expression, int value) const {
  if (expression.kind == Expr::Kind::Integer)
    return expression.text == std::to_string(value);
  return value < 0 && expression.kind == Expr::Kind::Unary &&
         expression.text == "-" && expression.args.size() == 1 &&
         IntegerIs(expression.args[0], -value);
}

bool Analysis::BooleanIs(const Expr &expression, bool value) const {
  return expression.kind == Expr::Kind::Boolean &&
         expression.text == (value ? "true" : "false");
}

bool Analysis::MentionsGeneration(const Expr &expression) const {
  return ContainsName(expression, "add_generation_prompt");
}

std::string Analysis::BranchSnapshot(const Node &node, const Expr &condition,
                                     bool invariant) {
  auto found = branch_snapshots_.find(node.offset);
  if (found != branch_snapshots_.end()) {
    if (invariant_snapshots_.count(found->second) != invariant &&
        CountDependent(condition))
      Fail(node.offset, "branch target invariance differs across source paths");
    return found->second;
  }
  std::string name = "__text_branch_" + std::to_string(node.offset);
  while (source_names_.count(name) || snapshot_names_.count(name))
    name += '_';
  snapshot_names_.insert(name);
  selector_binding_expressions_[name] = condition;
  References(condition, &definitions_[name]);
  if (invariant)
    invariant_snapshots_.insert(name);
  if (CountDependent(condition) && !invariant) {
    const auto target =
        FreshCountName("__text_target_branch_" + std::to_string(node.offset));
    count_targets_[name] = target;
    count_target_names_.insert(target);
    auto projected = CounterfactualValue(condition);
    // Do not add an ordinary evaluation while leaving a second opaque call
    // in the target expression. Unknown effects retain their existing path.
    if (!CompactExpression(projected))
      projected = condition;
    const auto expression = TargetCounts(projected);
    selector_binding_expressions_[target] = expression;
    References(expression, &definitions_[target]);
    if (!SameExpressionIgnoringLocations(projected, condition))
      // Keep every original eager input and lazy control dependency at its
      // source position, even when neither branch retains output.
      definitions_[target].insert(name);
    branch_target_snapshots_[node.offset] = {target, expression};
  }
  branch_snapshots_[node.offset] = name;
  return name;
}

void Analysis::SlicePrelude(const std::vector<Node> &nodes,
                            std::vector<Node> *out, bool adaptation) {
  for (const auto &node : nodes) {
    EmitCountDefinitions(node.offset, false, false, out);
    if (tool_result_reorder_initializers_.count(node.offset) ||
        tool_result_reorder_scans_.count(node.offset) ||
        tool_result_reorder_aliases_.count(node.offset)) {
      // Keep the effect atomically. Slicing away a pending-list update
      // would change which history a generated selector sees.
      out->push_back(node);
      continue;
    }
    if (validation_scans_.count(node.offset)) {
      if (!adaptation) {
        Node capture;
        capture.kind = Node::Kind::Capture;
        capture.text = FreshCountName("__text_validation_scan");
        capture.offset = node.offset;
        capture.end = node.end;
        capture.body = {node};
        out->push_back(std::move(capture));
      }
      continue;
    }
    if (node.kind == Node::Kind::Output) {
      if (selector_effect_outputs_.count(node.offset)) {
        auto evaluate = node;
        evaluate.kind = Node::Kind::Set;
        evaluate.text = FreshCountName("__text_discarded_output");
        if (const auto target = recursive_target_outputs_.find(node.offset);
            target != recursive_target_outputs_.end()) {
          Node historical;
          historical.kind = Node::Kind::If;
          historical.expression =
              Name(recursive_history_guards_.at(target->second));
          historical.body.push_back(std::move(evaluate));
          out->push_back(std::move(historical));
        } else {
          out->push_back(std::move(evaluate));
        }
      }
      continue;
    }
    if (node.kind == Node::Kind::Text)
      continue;
    if (node.kind == Node::Kind::For && node.predicate && !adaptation) {
      // Preserve lazy predicate/body effects and errors, while consuming the
      // ordinary source text privately rather than emitting selector pairs.
      Node capture;
      capture.kind = Node::Kind::Capture;
      capture.text = FreshCountName("__text_filtered_output");
      capture.offset = node.offset;
      capture.end = node.end;
      capture.body = {node};
      out->push_back(std::move(capture));
      continue;
    }
    if (node.kind == Node::Kind::Set &&
        !Relevant(node.text, selector_needed_) &&
        !(adaptation && selector_effect_outputs_.count(node.offset)))
      continue;
    if (node.kind == Node::Kind::Macro &&
        !Relevant(node.text, selector_needed_))
      continue;
    Node copy = node;
    bool condition_snapshotted = false;
    if (const auto snapshot = branch_snapshots_.find(node.offset);
        node.kind == Node::Kind::If && snapshot != branch_snapshots_.end() &&
        Relevant(snapshot->second, selector_needed_)) {
      Node retain;
      retain.kind = Node::Kind::Set;
      retain.text = snapshot->second;
      retain.expression = selector_binding_expressions_.at(snapshot->second);
      retain.offset = node.offset;
      retain.end = node.end;
      out->push_back(std::move(retain));
      copy.expression = Name(snapshot->second, {node.offset, node.end});
      condition_snapshotted = true;
    }
    if (const auto target = branch_target_snapshots_.find(node.offset);
        node.kind == Node::Kind::If &&
        target != branch_target_snapshots_.end() &&
        selector_needed_.count(target->second.first)) {
      Node set;
      set.kind = Node::Kind::Set;
      set.text = target->second.first;
      set.expression = target->second.second;
      out->push_back(std::move(set));
      condition_snapshotted = true;
    }
    // Format selection retains complete buffered validation. Before
    // adaptation, an unused capture retains only needed effects, inside its
    // original scope; source formatting executes after wire projection.
    const bool unused_capture = adaptation &&
                                node.kind == Node::Kind::Capture &&
                                !Relevant(node.text, selector_needed_);
    if (node.kind != Node::Kind::Macro &&
        (node.kind != Node::Kind::Capture || unused_capture)) {
      copy.body.clear();
      copy.otherwise.clear();
      if (const auto historical = recursive_history_guards_.find(node.offset);
          node.kind == Node::Kind::For &&
          historical != recursive_history_guards_.end()) {
        Node snapshot;
        snapshot.kind = Node::Kind::Set;
        snapshot.text = historical->second;
        Expr last;
        last.kind = Expr::Kind::GetAttr;
        last.text = "last";
        last.args = {Name("loop")};
        snapshot.expression = MakeBinary("or", Name(target_missing_),
                                         MakeUnary("not", std::move(last)));
        copy.body.push_back(std::move(snapshot));
      }
      SlicePrelude(node.body, &copy.body, adaptation);
      SlicePrelude(node.otherwise, &copy.otherwise, adaptation);
    }
    if ((node.kind == Node::Kind::If || node.kind == Node::Kind::For ||
         node.kind == Node::Kind::Generation) &&
        copy.body.empty() && copy.otherwise.empty()) {
      // An eager default argument may write a needed namespace from an If
      // condition even when all of its output was sliced away. Evaluate the
      // retained condition once, just like a discarded output expression.
      // Existing source/target snapshots already own their evaluations.
      if (node.kind == Node::Kind::If &&
          selector_effect_outputs_.count(node.offset) &&
          !condition_snapshotted) {
        copy.kind = Node::Kind::Set;
        copy.text = FreshCountName("__text_discarded_condition");
        out->push_back(std::move(copy));
      } else if (adaptation && node.kind == Node::Kind::For &&
                 selector_effect_outputs_.count(node.offset)) {
        // An otherwise-unused loop still evaluates its iterable and lazy
        // predicate; either can update a namespace needed by projection.
        out->push_back(std::move(copy));
      }
    } else {
      out->push_back(std::move(copy));
    }
    // Count joins are anchored after the original node even when slicing
    // eliminates that node's now-empty control flow.
    EmitCountDefinitions(node.offset, true, false, out);
  }
}

Analysis::Analysis(const SourceTemplate &source,
                   const TextFormatBindings &globals, Diagnostic *diagnostic)
    : source_(source.source()), source_name_(source.source_name()),
      ast_(source.ast()), globals_(globals), diagnostic_(diagnostic),
      macros_(source.analysis_macros()), source_names_(source.source_names()),
      macro_calls_(source.analysis_macro_calls()),
      unsupported_macro_(source.unsupported_macro()) {
  GatherRecursiveDependencies();
}

bool Analysis::DescribeBodyRoutes(
    std::vector<std::vector<Expr>> *routes,
    std::vector<TextFormatAlternative> *alternatives) {
  std::vector<const Path *> route_sources;
  bool rejected_format = false;
  size_t remaining_witnesses = 24;
  for (const auto &body : bodies_) {
    TextFormatAlternative alternative;
    if (rejected_format) {
      // Each body has its own source route and output. Probe other already
      // discovered routes with the same input facts, without merging any
      // rejected route or rerunning symbolic path discovery.
      if (!diagnostic_ || !remaining_witnesses-- ||
          diagnostic_->missing_features_limited) {
        if (diagnostic_)
          diagnostic_->missing_features_limited = true;
        break;
      }
      failed_ = false;
    }
    if (!Describe(body.parts, &alternative))
      rejected_format = true;
    if (rejected_format)
      continue;
    alternative.completion_guards = body.proof_guards;
    const auto routing = RuntimeGuards(body);
    auto it = std::find_if(routes->begin(), routes->end(), [&](const auto &g) {
      return SameGuards(g, routing);
    });
    if (it == routes->end()) {
      routes->push_back(routing);
      alternatives->push_back(std::move(alternative));
      route_sources.push_back(&body);
    } else {
      const size_t id = static_cast<size_t>(it - routes->begin());
      if (!Merge(alternative, &(*alternatives)[id]))
        return false;
      route_sources[id] = nullptr;
    }
  }
  if (rejected_format)
    return false;
  return QualifyRetentionStreams(alternatives, route_sources);
}

bool Analysis::BuildFormatSelector(const std::vector<std::vector<Expr>> &routes,
                                   const std::vector<Node> &prelude,
                                   TextFormatAnalysis *result) {
  // The generation suffix is a separate source path. Its guards combine with
  // request-qualified body routes, while payload conditions never enter here.
  if (generations_.empty())
    generations_.push_back(Path{});
  const bool counted_body =
      std::any_of(routes.begin(), routes.end(), [&](const auto &guards) {
        return std::any_of(
            guards.begin(), guards.end(),
            [&](const Expr &guard) { return CountDependent(guard); });
      });
  if (counted_body)
    for (const auto &generation : generations_)
      for (const auto &guard : generation.guards)
        if (CountDependent(guard))
          return Fail(
              guard.offset,
              "count-dependent body and generation routes need an unsupported cross-domain proof");
  std::vector<Node> choices;
  auto body_formats = std::move(result->alternatives);
  for (size_t id = 0; id < routes.size(); ++id) {
    for (const auto &generation : generations_) {
      std::string prefix;
      if (!LiteralText(generation.parts, &prefix))
        return Fail(0, "generation prefix has a non-finite source value");
      auto guards = routes[id];
      bool compatible = true;
      for (const auto &guard : generation.guards)
        compatible &= AddGuard(&guards, guard);
      if (!compatible)
        continue;
      auto format = body_formats[id];
      TextStartupMode mode = TextStartupMode::Content;
      if (format.reasoning_message) {
        if (!prefix.empty() && prefix != format.assistant_header)
          return Fail(
              0, "message generation prefix does not match its source header");
        mode = TextStartupMode::ReasoningMayOpen;
      } else if (!prefix.empty() && !format.reasoning_open.empty()) {
        if (prefix.find(format.reasoning_close) != std::string::npos &&
            !format.reasoning_close.empty())
          mode = TextStartupMode::Content;
        else if (prefix.find(format.reasoning_open) != std::string::npos)
          mode = TextStartupMode::ReasoningOpen;
        else
          mode = TextStartupMode::ReasoningMayOpen;
      }
      // Entry literals belong to this source route. A different request's
      // prefix must never overwrite/freeze the first observed prefix.
      format.generation_prefix = prefix;
      if (!prefix.empty())
        format.generation_frame_tail = generation.generation_frame_tail;
      format.startup_mode = mode;
      const size_t selected_id = result->alternatives.size();
      result->alternatives.push_back(std::move(format));
      result->format_route_guards.push_back(guards);
      Node branch;
      branch.kind = Node::Kind::If;
      branch.expression = Conjunction(guards);
      branch.body.push_back(Selection(selected_id, mode));
      choices.push_back(std::move(branch));
    }
  }
  // Nest, rather than emit independent Ifs: exactly one terminal is executed.
  std::vector<Node> tail{UnmatchedSelection()};
  for (auto it = choices.rbegin(); it != choices.rend(); ++it) {
    it->otherwise = std::move(tail);
    std::vector<Node> moved;
    moved.push_back(std::move(*it));
    tail = std::move(moved);
  }
  result->selector_template.body = prelude;
  result->selector_prelude_size = prelude.size();
  if (selector_needed_.count(target_missing_))
    result->target_missing_binding = target_missing_;
  result->selector_template.body.insert(result->selector_template.body.end(),
                                        tail.begin(), tail.end());
  return true;
}

Path Analysis::InitialPath(Value generation) const {
  Path initial;
  auto &messages = initial.bindings["messages"];
  messages = {Origin::Messages, Name("messages")};
  messages.truth = true;
  messages.root_index_identity = true;
  messages.defined = true;
  initial.bindings["add_generation_prompt"] = std::move(generation);
  for (const auto &[name, bytes] : globals_.strings)
    initial.bindings[name] = Constant(bytes, Name(name));
  initial.module_bindings = initial.bindings;
  return initial;
}

bool Analysis::Run(TextFormatAnalysis *out,
                   DefaultOutputLimits default_limits) {
  default_output_limits_ = std::move(default_limits);
  report_format_features_ = true;
  if (!CheckLoopExits())
    return false;
  if (unsupported_macro_)
    return Fail(unsupported_macro_->offset,
                "macros require unique module-level names");
  const auto &ast = ast_;
  validation_raise_builtin_ = !macros_.count("raise_exception") &&
                              !globals_.strings.count("raise_exception");
  jinja::VisitSyntax(
      ast.body,
      [&](const Node &node) {
        const auto comma = node.text.find(',');
        const bool loop_binding =
            node.text.substr(0, comma) == "raise_exception" ||
            (comma != std::string::npos &&
             node.text.substr(comma + 1) == "raise_exception");
        if (((node.kind == Node::Kind::Set ||
              node.kind == Node::Kind::Capture) &&
             node.text == "raise_exception") ||
            (node.kind == Node::Kind::For && loop_binding) ||
            (node.kind == Node::Kind::Macro &&
             std::find(node.parameters.begin(), node.parameters.end(),
                       "raise_exception") != node.parameters.end()))
          validation_raise_builtin_ = false;
      },
      [](const Expr &) {});
  GatherToolResultReorders(ast.body);
  GatherDependencies(ast.body, {});
  CloseNamespaceAliasDependencies(ast.body);
  GatherHistorySearches(ast.body);
  ProveMacroPromptPrefixes();
  if (failed_)
    return false;
  analysis_needed_ = NeededClosure(analysis_roots_);
  literal_needed_ = NeededClosure(literal_roots_, true);
  auto worker_name = [&](std::string name) {
    while (source_names_.count(name))
      name += '_';
    return name;
  };
  worker_message_ = worker_name("__text_raw_message");
  worker_message_index_ = worker_name("__text_message_index");
  worker_call_ = worker_name("__text_raw_call");
  worker_call_index_ = worker_name("__text_call_index");
  target_missing_ = FreshCountName("__text_target_missing");
  selector_binding_expressions_[target_missing_] = MakeInteger(1);
  RegisterSequenceCount(0, 0, 0, Name("messages"), 0, false, true);
  // The shared LIVE/COMPLETED environment always supplies the generation
  // control. Unlike ordinary kwargs, it is not an omitted source option.
  Value generation{Origin::Request, Name("add_generation_prompt")};
  generation.defined = true;
  const Path initial = InitialPath(std::move(generation));
  auto prompt_only = PromptOnlyGeneration();
  if (prompt_only) {
    bodies_.emplace_back();
    generations_ = FormatChoices(Walk({*prompt_only}, {initial}, {}));
    projection_rules_[2].push_back(MakeBoolean(true));
  } else {
    // Discover emitted assistant bodies; historical bookkeeping remains in the
    // selector slice, never contributes marker literals from system prose.
    ScanTop(ast.body, {initial});
    if (failed_)
      return false;
    ProvePromptPrefix();
    bodies_ = FormatChoices(bodies_, true);
    // Splitting a request guard can expose an arm which emits no assistant
    // bytes. It is not a format: preserve its non-admission through the guarded
    // selector's unmatched terminal, rather than assigning it a frame/stop.
    // Nonempty partial frames still undergo normal description/token checks.
    bodies_.erase(
        std::remove_if(bodies_.begin(), bodies_.end(),
                       [](const Path &path) { return path.parts.empty(); }),
        bodies_.end());
    generations_ = FormatChoices(generations_);
    if (failed_)
      return false;
    if (bodies_.empty())
      return Fail(0, "no supported assistant content emission was found");
    projection_mode_ = true;
    ScanTop(ast.body, {initial});
    projection_mode_ = false;
    if (failed_)
      return false;
  }
  std::set<std::string> selector_roots;
  for (const auto &path : bodies_) {
    PartReferences(path.parts, &selector_roots);
    for (const auto &guard : path.guards)
      References(guard, &selector_roots);
  }
  for (const auto &path : generations_)
    for (const auto &guard : path.guards)
      References(guard, &selector_roots);
  std::set<std::string> adaptation_roots;
  for (const auto &rules : projection_rules_)
    for (const auto &guard : rules)
      References(guard, &adaptation_roots);
  for (const auto &guard : projection_raw_mapping_rules_)
    References(guard, &adaptation_roots);
  for (const auto &guard : projection_rejection_rules_)
    References(guard, &adaptation_roots);
  selector_roots.insert(adaptation_roots.begin(), adaptation_roots.end());
  if (!recursive_target_outputs_.empty())
    selector_roots.insert(target_missing_);
  selector_needed_ = SelectorDependencies(std::move(selector_roots));
  std::vector<Node> prelude;
  if (selector_needed_.count(target_missing_)) {
    Node missing;
    missing.kind = Node::Kind::Set;
    missing.text = target_missing_;
    missing.expression = MakeInteger(1);
    prelude.push_back(std::move(missing));
  }
  EmitCountDefinitions(0, false, true, &prelude);
  SlicePrelude(ast.body, &prelude);
  TextFormatAnalysis result;
  for (const auto &limit : default_output_limits_)
    result.lossless_output_omissions.insert(limit.second);
  result.prompt_only = prompt_only.has_value();
  std::vector<std::vector<Expr>> routes;
  if (!DescribeBodyRoutes(&routes, &result.alternatives))
    return false;
  if (!BuildFormatSelector(routes, prelude, &result))
    return false;
  BuildAdaptationSelector(std::move(adaptation_roots), &result);
  result.predicate_bindings = predicate_bindings_;
  result.completion_message_loops = completion_message_loops_;
  result.completion_prompt_prefixes = completion_prompt_prefixes_;
  result.completion_last_conditions = completion_last_conditions_;
  result.completion_reasoning_outputs = completion_reasoning_outputs_;
  result.completion_rewrite_diagnostics = completion_rewrite_diagnostics_;
  result.completion_output_dependencies = analysis_needed_;
  result.selector_binding_expressions = selector_binding_expressions_;
  result.adaptation_message_binding = worker_message_;
  result.adaptation_message_index_binding = worker_message_index_;
  result.adaptation_call_binding = worker_call_;
  result.adaptation_call_index_binding = worker_call_index_;
  if (failed_)
    return false;
  if (!FinalizeOutputDescriptions(&result))
    return false;
  *out = std::move(result);
  if (diagnostic_)
    *diagnostic_ = {};
  return true;
}

bool Analysis::RunContinuation(const TextFormatAnalysis &formats,
                               TextUserContinuation *out) {
  if (!CheckLoopExits())
    return false;
  if (unsupported_macro_)
    return Fail(unsupported_macro_->offset,
                "macros require unique module-level names");
  continuation_mode_ = true;
  const auto &ast = ast_;
  GatherDependencies(ast.body, {});
  CloseNamespaceAliasDependencies(ast.body);
  analysis_needed_ = NeededClosure(analysis_roots_);
  literal_needed_ = NeededClosure(literal_roots_, true);
  target_missing_ = FreshCountName("__text_target_missing");
  user_ordinal_ = FreshCountName("__text_continued_user_ordinal");
  RegisterSequenceCount(0, 0, 0, Name("messages"), 0, false, true);
  auto default_paths = ScanTop(
      ast.body, {InitialPath(Constant(true, Name("add_generation_prompt")))});
  if (failed_)
    return false;
  if (bodies_.size() != 1 || !bodies_.front().guards.empty())
    return Fail(
        0,
        "continued USER output depends on unavailable history or source admission");
  TextUserContinuation result;
  result.pattern = std::move(bodies_.front().parts);
  for (auto &generation : generations_) {
    if (!generation.guards.empty())
      return Fail(
          0,
          "continued USER generation depends on unavailable history or options");
    for (auto &part : generation.parts)
      Append(&result.pattern, std::move(part));
  }
  std::set<std::string> roots;
  PartReferences(result.pattern, &roots, &result.evidence);
  selector_needed_ = SelectorDependencies(std::move(roots));
  for (const auto &name : selector_needed_)
    if (name == "messages" || syntax::IsBindingField(name, "messages") ||
        name == user_ordinal_ || count_target_names_.count(name) ||
        count_targets_.count(name))
      return Fail(0,
                  "continued USER output reads unavailable history: " + name);
  for (const auto &[name, capture] : predicate_bindings_) {
    if (!selector_needed_.count(name))
      continue;
    if (capture != TextCapture::Content)
      return Fail(
          0,
          "continued USER output requires an unavailable assistant or call value");
    result.predicate_bindings[name] = capture;
  }
  SlicePrelude(ast.body, &result.prelude.body);
  result.text_binding = FreshCountName("__text_continued_user_text");
  if (formats.format_route_guards.size() != formats.alternatives.size() ||
      default_paths.size() != 1)
    return Fail(0, "continued USER needs qualified default route facts");
  Path defaults = std::move(default_paths.front());
  for (const auto &[name, expression] : formats.selector_binding_expressions)
    defaults.bindings.emplace(name, Value{Origin::Request, Name(name)});
  for (const auto &[name, capture] : formats.predicate_bindings)
    defaults.bindings.emplace(name, Value{Origin::Request, Name(name)});
  for (size_t id = 0; id < formats.alternatives.size(); ++id) {
    bool inactive = false;
    for (const auto &guard : formats.format_route_guards[id]) {
      const auto expression = DefaultGuard(guard);
      const auto value = Resolve(expression, defaults, {});
      if (const auto known = Truth(value); known && !*known) {
        inactive = true;
        break;
      }
    }
    if (inactive)
      continue;
    const auto &format = formats.alternatives[id];
    if (format.frame_suffix.empty())
      return Fail(0,
                  "continued USER has no source-qualified assistant closure");
    if (result.assistant_closure.empty())
      result.assistant_closure = format.frame_suffix;
    else if (result.assistant_closure != format.frame_suffix)
      return Fail(
          0, "continued USER assistant closure depends on unavailable context");
  }
  if (result.assistant_closure.empty())
    return Fail(0, "continued USER needs qualified assistant frame facts");
  if (failed_)
    return false;
  *out = std::move(result);
  if (diagnostic_)
    *diagnostic_ = {};
  return true;
}

bool Analysis::FinalizeOutputDescriptions(TextFormatAnalysis *result) {
  // Merging may replace a tool body, and value classification needs the
  // final semantic bindings. Publish only completely analyzed descriptions.
  for (auto &format : result->alternatives) {
    if (format.tools.kind != TextToolKind::TaggedNamed &&
        format.tools.kind != TextToolKind::TaggedKeyValue)
      continue;
    std::string error;
    if (!DescribeTagged(format.tools, *result, &format.tools.tagged, &error,
                        format.reasoning_message
                            ? std::string_view(format.assistant_header)
                            : std::string_view()))
      return Fail(format.evidence.empty() ? 0 : format.evidence[0].begin,
                  std::move(error));
  }
  auto prefix_conflict = [](std::string_view a, std::string_view b) {
    return !a.empty() && !b.empty() &&
           (a.substr(0, b.size()) == b || b.substr(0, a.size()) == a);
  };
  for (auto &format : result->alternatives) {
    const size_t offset =
        format.evidence.empty() ? 0 : format.evidence[0].begin;
    auto value_captures = [&](auto &&self, const TextFormatPart &part) -> int {
      int captures = part.capture == TextCapture::FunctionName ? 1
                     : part.capture == TextCapture::Arguments  ? 2
                                                               : 0;
      for (const auto &child : part.body)
        captures |= self(self, child);
      for (const auto &child : part.otherwise)
        captures |= self(self, child);
      return captures;
    };
    auto qualify = [&](auto &&self,
                       const std::vector<TextFormatPart> &parts) -> bool {
      for (const auto &part : parts) {
        const int captures = value_captures(value_captures, part);
        const bool value_choice = part.capture == TextCapture::Choice &&
                                  (captures == 1 || captures == 2);
        if (part.capture == TextCapture::FunctionName ||
            part.capture == TextCapture::Arguments || value_choice) {
          TextValueCodec codec;
          std::string error;
          if (!ClassifyTextValueCodec(part, *result, &codec, &error))
            return Fail(part.source.begin, std::move(error));
          if (captures == 2) {
            const auto wire = codec.wire == TextValueWire::Json
                                  ? TextJsonArgumentWire::Json
                                  : TextJsonArgumentWire::RawJson;
            auto &prior = format.tools.json_argument_wire;
            if (prior && *prior != wire)
              return Fail(
                  part.source.begin,
                  "JSON arguments require one source-qualified wire encoding");
            prior = wire;
          }
          // A choice is one exact value expression; classifying its leaves
          // separately would lose the predicate's wire interpretation.
          continue;
        }
        if (!self(self, part.body) || !self(self, part.otherwise))
          return false;
      }
      return true;
    };
    if (format.tools.kind == TextToolKind::JsonEnvelope &&
        !qualify(qualify, format.tools.call_body))
      return false;
    if (format.tools.kind == TextToolKind::JsonEnvelope &&
        !format.tools.json_argument_wire)
      return Fail(offset, "JSON arguments lack a qualified source capture");
    const auto &tagged = format.tools.tagged;
    if (!tagged.restore_header.empty() &&
        (tagged.name_echoes.empty() ||
         tagged.name_echoes.front().size() + format.tools.open.size() <
             std::max(format.reasoning_open.size(),
                      format.content_entry.size()) ||
         prefix_conflict(tagged.intermediate_suffix, tagged.final_suffix)))
      return Fail(offset,
                  "message call recipients/endings lack bounded distinction");
    if (format.reasoning_open.empty() != format.reasoning_close.empty())
      return Fail(offset,
                  "reasoning output requires both source-qualified markers");
    if (format.tools.kind == TextToolKind::JsonEnvelope &&
        (format.tools.open.empty() || format.tools.close.empty() ||
         format.tools.name_field.empty() ||
         format.tools.arguments_field.empty()))
      return Fail(offset,
                  "JSON calls require nonempty envelope and member names");
    if ((format.reasoning_message &&
         (format.assistant_header.empty() || format.content_entry.empty() ||
          prefix_conflict(format.content_entry, format.reasoning_open))) ||
        prefix_conflict(format.tools.open, format.reasoning_close) ||
        (!format.reasoning_message &&
         prefix_conflict(format.tools.open, format.reasoning_open)) ||
        prefix_conflict(format.reasoning_open, format.reasoning_close))
      return Fail(offset,
                  "output marker prefixes require an unambiguous priority");
    if (format.reasoning_after_open.size() >= (1u << 24) ||
        format.reasoning_after_close.size() >= (1u << 24))
      return Fail(offset, "reasoning framing exceeds bounded stream progress");
  }
  return true;
}

bool Analysis::CheckLoopExits() {
  // The completion analyzer models each semantic repetition through its
  // footer. Early exit is currently available in the source renderer only.
  std::optional<size_t> early_exit;
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (!node.loop_exit.empty() && !early_exit)
          early_exit = node.offset;
      },
      [](const Expr &) {});
  return !early_exit ||
         Fail(*early_exit,
              "unsupported repeated semantic sequence with early loop exit");
}

bool Analysis::Fail(size_t offset, std::string message) {
  if (report_format_features_ && diagnostic_) {
    // Only paths in native format analysis reach this reporting mode.
    diagnostic_->unsupported = true;
    constexpr std::pair<std::string_view, std::string_view> tags[]{
        {"dominating literal reset", "analysis.namespace-reset"},
        {"literal namespace update", "analysis.namespace-guard"},
        {"recursive argument codec", "analysis.argument-codec"},
        {"semantic sequence", "analysis.repetition"},
        {"unsupported payload filter", "analysis.payload-filter"},
        {"append-preserving source sequence", "analysis.history-sequence"},
        {"bounded analysis budget", "analysis.route-budget"},
        {"structural capture", "analysis.capture"},
        {"non-finite", "analysis.framing"},
        {"bounded literal frame", "analysis.reasoning-frame"},
        {"literal closing boundary", "analysis.tool-close"},
        {"namespace", "analysis.namespace"},
        {"macro", "analysis.macro"},
        {"tool", "analysis.tool-envelope"},
        {"reasoning", "analysis.reasoning"},
    };
    std::string_view tag = "analysis.chat-format";
    for (const auto &[part, category] : tags) {
      if (message.find(part) != std::string::npos) {
        tag = category;
        break;
      }
    }
    jinja::AddMissingFeature(source_, offset, tag, message, *diagnostic_);
  }
  if (!failed_ && diagnostic_ && diagnostic_->message.empty()) {
    diagnostic_->offset = offset;
    diagnostic_->message = std::move(message);
    LocateDiagnostic(source_, source_name_, diagnostic_);
  }
  failed_ = true;
  return false;
}

} // namespace hrx::text::analysis::internal
