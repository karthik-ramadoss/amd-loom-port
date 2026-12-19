// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include "lib/jinja/source_template.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::ContainsName;
using jinja::MakeBinary;
using jinja::MakeBoolean;
using jinja::MakeInteger;
using jinja::MakeString;
using jinja::MakeUnary;

Value Analysis::Semantic(Origin origin, const Expr &source) {
  if (projection_mode_) {
    Expr message = Name(worker_message_);
    Expr call = Name(worker_call_);
    auto member = [&](Expr base, const char *key) {
      Expr result;
      result.kind = Expr::Kind::GetAttr;
      result.text = key;
      result.args = {std::move(base)};
      result.offset = source.offset;
      result.end = source.end;
      return result;
    };
    Expr expression;
    switch (origin) {
    case Origin::Content:
      expression = member(message, "content");
      break;
    case Origin::Reasoning:
      expression = member(message, "reasoning_content");
      break;
    case Origin::Calls:
      expression = member(message, "tool_calls");
      break;
    case Origin::Call:
      expression = call;
      break;
    case Origin::Function:
      expression = member(call, "function");
      break;
    case Origin::FunctionName:
      expression = member(member(call, "function"), "name");
      break;
    case Origin::Arguments:
      expression = member(member(call, "function"), "arguments");
      break;
    default:
      expression = Name("__text_raw_argument_value");
      break;
    }
    return {origin, std::move(expression)};
  }
  auto found = semantic_names_.find(origin);
  if (found == semantic_names_.end()) {
    std::string name = SemanticName(origin);
    while (source_names_.count(name) || generated_names_.count(name))
      name += '_';
    generated_names_.insert(name);
    found = semantic_names_.emplace(origin, std::move(name)).first;
    auto capture = Capture(origin);
    if (capture)
      predicate_bindings_[found->second] = *capture;
    else if (origin == Origin::Calls)
      predicate_bindings_[found->second] = TextCapture::CallsValue;
    else if (origin == Origin::Call)
      predicate_bindings_[found->second] = TextCapture::CallRecord;
    else if (origin == Origin::Function)
      predicate_bindings_[found->second] = TextCapture::FunctionRecord;
    else if (origin == Origin::RepeatFirst)
      predicate_bindings_[found->second] = TextCapture::RepeatFirst;
    else if (origin == Origin::RepeatIndex)
      predicate_bindings_[found->second] = TextCapture::RepeatIndex;
    else if (origin == Origin::RepeatLast)
      predicate_bindings_[found->second] = TextCapture::RepeatLast;
    else if (origin == Origin::ArgumentLast)
      predicate_bindings_[found->second] = TextCapture::ArgumentLast;
  }
  Value value;
  value.origin = origin;
  value.expression = Name(found->second, Range(source));
  return value;
}

bool Analysis::DirectSemantic(const Value &value) const {
  const auto name = semantic_names_.find(value.origin);
  return value.expression.kind == Expr::Kind::Name &&
         name != semantic_names_.end() && value.expression.text == name->second;
}

bool Analysis::Future(const Expr &expression) const {
  if (expression.kind == Expr::Kind::Name &&
      predicate_bindings_.count(expression.text))
    return true;
  for (const auto &child : expression.args)
    if (Future(child))
      return true;
  return false;
}

bool Analysis::Future(const Template &statements) const {
  std::set<std::string> names;
  NodeReferences(statements.body, &names);
  for (const auto &name : names)
    if (predicate_bindings_.count(name))
      return true;
  return false;
}

std::optional<Expr> Analysis::PatternExpression(const Parts &parts) {
  Expr result = MakeString("");
  for (const auto &part : parts) {
    Expr value;
    if (part.capture == TextCapture::Literal)
      value = MakeString(part.literal);
    else if (part.capture == TextCapture::Choice) {
      const auto arm = [&](const Parts &body, const Expr &error,
                           const Template &statements) -> std::optional<Expr> {
        if (statements.body.empty())
          return error.kind == Expr::Kind::None ? PatternExpression(body)
                                                : std::optional<Expr>(error);
        // A proved failing loop has no iterations or body effects. Force
        // exactly the same iterable check inside the lazy expression arm.
        const auto &loop = statements.body.front();
        if (statements.body.size() != 1 || loop.kind != Node::Kind::For ||
            !loop.body.empty() || !loop.otherwise.empty() || loop.predicate ||
            !loop.loop_exit.empty())
          return std::nullopt;
        Expr check;
        check.kind = Expr::Kind::Filter;
        check.text = "list";
        check.args = {loop.expression};
        check.offset = loop.offset;
        check.end = loop.end;
        return check;
      };
      auto yes = arm(part.body, part.body_error, part.body_error_statements);
      auto no = arm(part.otherwise, part.otherwise_error,
                    part.otherwise_error_statements);
      if (!yes || !no)
        return std::nullopt;
      value.kind = Expr::Kind::Conditional;
      value.args = {part.predicate, *yes, *no};
    } else if (part.capture == TextCapture::RepeatCalls ||
               part.capture == TextCapture::RepeatArguments) {
      return std::nullopt;
    } else {
      value = part.value_expression;
      if (value.kind == Expr::Kind::None)
        return std::nullopt;
    }
    result = MakeBinary("~", std::move(result), std::move(value));
  }
  return result;
}

Value Analysis::TransformedPayload(Value value, Expr expression,
                                   const Expr &source) {
  value.expression = std::move(expression);
  value.string.reset();
  value.boolean.reset();
  value.defined.reset();
  value.truth.reset();
  value.string_result = false;
  value.append_invariant = false;
  if (!value.expansion.empty()) {
    if (!PatternExpression(value.expansion)) {
      Fail(source.offset, "payload transform over repetition is unsupported");
      return value;
    }
    TextFormatPart transformed;
    transformed.capture = TextCapture::Expression;
    transformed.source = Range(source);
    transformed.value_expression = value.expression;
    transformed.body = std::move(value.expansion);
    value.expansion = {std::move(transformed)};
  }
  return value;
}

Value Analysis::Phi(const Expr &condition, const Value &yes, const Value &no) {
  if (SameExpressionIgnoringLocations(yes.expression, no.expression) &&
      yes.origin == no.origin &&
      yes.namespace_identity == no.namespace_identity &&
      yes.literal_namespace == no.literal_namespace &&
      yes.literal_mapping.has_value() == no.literal_mapping.has_value() &&
      (!yes.literal_mapping ||
       SameExpressionIgnoringLocations(*yes.literal_mapping,
                                       *no.literal_mapping)) &&
      yes.loop_owner == no.loop_owner &&
      yes.generated_record == no.generated_record &&
      yes.joined_list == no.joined_list &&
      (!yes.joined_list || SameErrorPattern(yes.expansion, no.expansion)))
    return yes;
  Value value;
  value.joined_list =
      yes.joined_list && no.joined_list && yes.list_owner == no.list_owner;
  if (value.joined_list)
    value.list_owner = yes.list_owner;
  if (yes.loop_owner == no.loop_owner)
    value.loop_owner = yes.loop_owner;
  if (yes.namespace_identity == no.namespace_identity)
    value.namespace_identity = yes.namespace_identity;
  if (yes.last_expression && no.last_expression &&
      SameExpressionIgnoringLocations(*yes.last_expression,
                                      *no.last_expression))
    value.last_expression = yes.last_expression;
  value.origin = yes.origin == no.origin ? yes.origin
                 : IsFuture(yes.origin)  ? yes.origin
                 : IsFuture(no.origin)   ? no.origin
                                         : Origin::Request;
  value.expression.kind = Expr::Kind::Conditional;
  value.expression.args = {condition, yes.expression, no.expression};
  if (yes.defined && no.defined && *yes.defined == *no.defined)
    value.defined = yes.defined;
  if (yes.string && no.string && *yes.string == *no.string)
    value.string = yes.string;
  if (yes.boolean && no.boolean && *yes.boolean == *no.boolean)
    value.boolean = yes.boolean;
  value.string_result = yes.string_result && no.string_result;
  if (Truth(yes) && Truth(no) && *Truth(yes) == *Truth(no))
    value.truth = Truth(yes);
  auto parts = [&](const Value &arm) {
    if (!arm.expansion.empty())
      return arm.expansion;
    Parts result;
    if (arm.string)
      Append(&result, Literal(*arm.string, Range(arm.expression)));
    else if (auto capture = Capture(arm.origin)) {
      TextFormatPart part;
      part.capture = *capture;
      part.value_expression = arm.expression;
      part.source = Range(arm.expression);
      Append(&result, std::move(part));
    }
    return result;
  };
  if (yes.string || no.string || !yes.expansion.empty() ||
      !no.expansion.empty() || Capture(value.origin)) {
    TextFormatPart part;
    part.capture = TextCapture::Choice;
    part.predicate = condition;
    part.body = parts(yes);
    part.otherwise = parts(no);
    value.expansion.push_back(std::move(part));
  }
  return value;
}

std::optional<Expr> Analysis::CountFieldReference(const std::string &name,
                                                  const Bindings &yes,
                                                  const Bindings &no) const {
  const auto dot = name.find('.');
  if (dot == std::string::npos || name.find('.', dot + 1) != std::string::npos)
    return std::nullopt;
  const auto root = name.substr(0, dot);
  const auto a = yes.find(root), b = no.find(root);
  if (a == yes.end() || b == no.end() || !a->second.namespace_identity ||
      a->second.namespace_identity != b->second.namespace_identity)
    return std::nullopt;
  return jinja::MakeMember(Name(root), name.substr(dot + 1).c_str());
}

bool Analysis::CountFieldValue(const Expr &expr, const Expr &field) const {
  if (PureCountScalar(expr) || SameExpressionIgnoringLocations(expr, field))
    return true;
  return expr.kind == Expr::Kind::Conditional && expr.args.size() == 3 &&
         PureCountScalar(expr.args[0]) &&
         CountFieldValue(expr.args[1], field) &&
         CountFieldValue(expr.args[2], field);
}

void Analysis::JoinBindings(const Expr &condition, const Bindings &yes,
                            const Bindings &no, Bindings *out, bool module,
                            size_t join_offset, bool invariant_condition,
                            bool first_non_target_guard) {
  std::set<std::string> names;
  for (const auto &[name, value] : yes)
    names.insert(name);
  for (const auto &[name, value] : no)
    names.insert(name);
  for (const auto &name : names) {
    const auto a = yes.find(name), b = no.find(name);
    if (a != yes.end() && b != no.end() &&
        (a->second.joined_list || b->second.joined_list)) {
      (*out)[name] = Phi(condition, a->second, b->second);
      continue;
    }
    if (!Relevant(name, analysis_needed_)) {
      // Macro formals are deliberately absent from global dependencies. An
      // unchanged actual target binding must still survive a local branch;
      // a later field read cannot become an external request for the formal.
      if (a != yes.end() && b != no.end() &&
          ((a->second.origin == Origin::Message &&
            b->second.origin == Origin::Message) ||
           (a->second.namespace_identity &&
            a->second.namespace_identity == b->second.namespace_identity)) &&
          SameExpressionIgnoringLocations(a->second.expression,
                                          b->second.expression))
        (*out)[name] = a->second;
      else
        (*out)[name] = {Origin::Request, Name(name)};
      continue;
    }
    const auto *last_a = a != yes.end() && a->second.last_expression
                             ? &*a->second.last_expression
                             : nullptr;
    const auto *last_b = b != no.end() && b->second.last_expression
                             ? &*b->second.last_expression
                             : nullptr;
    if ((last_a || last_b) &&
        (!last_a || !last_b ||
         !SameExpressionIgnoringLocations(*last_a, *last_b)))
      completion_rewrite_diagnostics_[join_offset] =
          "a401 completion cannot qualify divergent last-sensitive local definitions";
    if (a != yes.end() && b != no.end()) {
      if (module && a->second.origin == Origin::Messages &&
          b->second.origin == Origin::Messages &&
          a->second.sequence != b->second.sequence) {
        if (!continuation_mode_ && CountDependent(condition)) {
          Fail(
              join_offset,
              "count-dependent message-sequence mutation has no supported target view");
          continue;
        }
        Value sequence{Origin::Messages, Name(name)};
        const auto key = std::make_pair(join_offset, name);
        if (!message_joins_.count(key))
          message_joins_[key] = ++next_sequence_;
        sequence.sequence = message_joins_.at(key);
        sequence.count_root =
            a->second.count_root == b->second.count_root &&
                    a->second.prefix_drop == b->second.prefix_drop
                ? a->second.count_root
                : sequence.sequence;
        sequence.prefix_drop = sequence.count_root == sequence.sequence
                                   ? 0
                                   : a->second.prefix_drop;
        sequence.append_preserving =
            a->second.append_preserving && b->second.append_preserving;
        auto surviving = [](const Value &value) {
          Expr result = MakeBoolean(true);
          for (const auto &guard : value.target_survival)
            result = MakeBinary("and", std::move(result), guard);
          return result;
        };
        Expr survival;
        survival.kind = Expr::Kind::Conditional;
        survival.args = {TargetCounts(condition), surviving(a->second),
                         surviving(b->second)};
        auto retained_survival = survival_counts_.find(key);
        if (retained_survival == survival_counts_.end()) {
          const auto id =
              RegisterCount(std::move(survival), join_offset, true, false);
          FinishTargetCount(id, Name(count_definitions_[id].ordinary));
          retained_survival = survival_counts_.emplace(key, id).first;
        }
        sequence.target_survival.push_back(
            Name(count_definitions_[retained_survival->second].target));
        sequence.defined = true;
        RegisterSequenceCount(sequence.sequence, sequence.count_root,
                              sequence.prefix_drop, sequence.expression,
                              join_offset, true);
        (*out)[name] = std::move(sequence);
        continue;
      }
      if (module && CountDependent(a->second.expression) &&
          SameExpressionIgnoringLocations(a->second.expression,
                                          b->second.expression)) {
        (*out)[name] = Phi(condition, a->second, b->second);
        continue;
      }
      const bool invariant_join =
          a->second.append_invariant && b->second.append_invariant &&
          (invariant_condition ||
           SameExpressionIgnoringLocations(a->second.expression,
                                           b->second.expression));
      if (module && !projection_mode_ && !invariant_join &&
          !Relevant(name, literal_needed_) &&
          (CountDependent(condition) || CountDependent(a->second.expression) ||
           CountDependent(b->second.expression)) &&
          !SameExpressionIgnoringLocations(a->second.expression,
                                           b->second.expression)) {
        if (const auto field = CountFieldReference(name, yes, no);
            field && PureCountScalar(condition) &&
            CountFieldValue(a->second.expression, *field) &&
            CountFieldValue(b->second.expression, *field) &&
            (!CountDependent(condition) ||
             (!ContainsName(a->second.expression, field->args[0].text) &&
              !ContainsName(b->second.expression, field->args[0].text)))) {
          (*out)[name] = Phi(condition, a->second, b->second);
          continue;
        }
        Fail(
            join_offset,
            "mutable count-derived scalar alias has no supported target definition");
        continue;
      }
      if (module && a->second.origin == Origin::Request &&
          b->second.origin == Origin::Request &&
          !Relevant(name, literal_needed_)) {
        // The original source prelude already owns this runtime phi. Do not
        // recursively substitute its computation into every later read.
        Value reference{Origin::Request, Name(name)};
        reference.append_invariant = invariant_join;
        if (a->second.namespace_identity == b->second.namespace_identity)
          reference.namespace_identity = a->second.namespace_identity;
        if (a->second.boolean && b->second.boolean &&
            *a->second.boolean == *b->second.boolean)
          reference.boolean = a->second.boolean;
        if (a->second.defined && b->second.defined &&
            *a->second.defined == *b->second.defined)
          reference.defined = a->second.defined;
        if (Truth(a->second) && Truth(b->second) &&
            *Truth(a->second) == *Truth(b->second))
          reference.truth = Truth(a->second);
        reference.string_result =
            a->second.string_result && b->second.string_result;
        (*out)[name] = std::move(reference);
      } else {
        (*out)[name] = Phi(condition, a->second, b->second);
        (*out)[name].append_invariant = invariant_join;
        (*out)[name].root_index_identity =
            a->second.root_index_identity && b->second.root_index_identity;
        if (module && (*out)[name].origin == Origin::Request)
          (*out)[name].expression = Name(name);
      }
      // Across unrelated branches, retain only the same source proof. Two
      // different guards can disagree about whether to skip the original
      // head.
      auto &head_skip = (*out)[name].guarded_head_skip;
      head_skip.reset();
      if (first_non_target_guard && IntegerIs(a->second.expression, 1) &&
          IntegerIs(b->second.expression, 0))
        head_skip = join_offset;
      else if (a->second.guarded_head_skip == b->second.guarded_head_skip)
        head_skip = a->second.guarded_head_skip;
      (*out)[name].literal_mapping.reset();
      if (a->second.literal_mapping && b->second.literal_mapping &&
          SameExpressionIgnoringLocations(*a->second.literal_mapping,
                                          *b->second.literal_mapping))
        (*out)[name].literal_mapping = a->second.literal_mapping;
    } else {
      Value missing{Origin::Request, Name(name)};
      const auto field =
          module ? CountFieldReference(name, yes, no) : std::nullopt;
      const auto &assigned = a != yes.end() ? a->second : b->second;
      if (field && !projection_mode_ && CountDependent(assigned.expression)) {
        if (CountDependent(condition) ||
            !CountFieldValue(assigned.expression, *field)) {
          Fail(join_offset,
               "count-dependent field write lacks a stable fallback");
          continue;
        }
        missing.expression = *field;
      }
      (*out)[name] = a != yes.end() ? Phi(condition, assigned, missing)
                                    : Phi(condition, missing, assigned);
    }
  }
}

void Analysis::RetainNamespaceEffects(const Path &from, Path *to) {
  std::set<size_t> visible;
  for (const auto &[name, value] : to->bindings)
    if (value.namespace_identity)
      visible.insert(*value.namespace_identity);
  for (const auto &[key, effect] : from.namespace_effects)
    if (visible.count(key.first))
      to->namespace_effects[key] = effect;
}

void Analysis::JoinNamespaceEffects(const Expr &condition, const Path &yes,
                                    const Path &no, Path *out) {
  auto effects = yes.namespace_effects;
  effects.insert(no.namespace_effects.begin(), no.namespace_effects.end());
  for (const auto &[key, effect] : effects) {
    const auto a = yes.namespace_effects.find(key);
    const auto b = no.namespace_effects.find(key);
    out->namespace_effects[key] = {
        Phi(condition,
            a == yes.namespace_effects.end() ? effect.previous
                                             : a->second.value,
            b == no.namespace_effects.end() ? effect.previous
                                            : b->second.value),
        effect.previous};
    auto &joined = out->namespace_effects[key];
    const auto yes_write =
        a == yes.namespace_effects.end() ? 0 : a->second.target_write;
    const auto no_write =
        b == no.namespace_effects.end() ? 0 : b->second.target_write;
    joined.target_write = std::max(yes_write, no_write);
    if (joined.target_write) {
      const auto total_guard = [&](auto &&self, const Expr &expr) -> bool {
        const auto kind = expr.kind;
        if (const auto member = MemberName(expr);
            member && !expr.args.empty() &&
            expr.args[0].kind == Expr::Kind::Name) {
          const auto root = out->bindings.find(expr.args[0].text);
          return root != out->bindings.end() &&
                 root->second.namespace_identity &&
                 BooleanHistoryField(*root->second.namespace_identity, *member);
        }
        // The synthetic append target's loop ordinal is count - 1.
        // Accept only the compiler-owned count and unit offset here, so
        // replaying a guard never introduces request arithmetic effects.
        if (kind == Expr::Kind::Binary && expr.text == "-" &&
            expr.args.size() == 2 && expr.args[0].kind == Expr::Kind::Name &&
            count_target_names_.count(expr.args[0].text) &&
            IntegerIs(expr.args[1], 1))
          return true;
        const bool simple =
            kind == Expr::Kind::Name || kind == Expr::Kind::None ||
            kind == Expr::Kind::Undefined || kind == Expr::Kind::Boolean ||
            kind == Expr::Kind::String || kind == Expr::Kind::Integer ||
            kind == Expr::Kind::Conditional ||
            (kind == Expr::Kind::Test &&
             (expr.text == "none" || expr.text == "defined" ||
              expr.text == "undefined" ||
              (expr.text == "string" && Future(expr)))) ||
            (kind == Expr::Kind::Unary && expr.text == "not") ||
            (kind == Expr::Kind::Binary &&
             (expr.text == "and" || expr.text == "or" || expr.text == "==" ||
              expr.text == "!="));
        return simple &&
               std::all_of(expr.args.begin(), expr.args.end(),
                           [&](const auto &arg) { return self(self, arg); });
      };
      if (yes_write != no_write && !total_guard(total_guard, condition))
        Fail(condition.offset,
             "literal namespace update has an effectful or unsupported guard");
      const bool history = BooleanHistoryField(key.first, key.second);
      joined.valid = (yes_write ? a->second.valid : history) &&
                     (no_write ? b->second.valid : history);
    }
  }
}

bool Analysis::SpendExpansion(size_t bytes) {
  if (bytes > expansion_budget_) {
    expansion_budget_ = 0;
    return false;
  }
  expansion_budget_ -= bytes;
  return true;
}

bool Analysis::SpendExpansion(const Expr &expr, size_t depth) {
  if (depth > 256 || !SpendExpansion(sizeof(expr) + expr.text.size()))
    return false;
  for (const auto &arg : expr.args)
    if (!SpendExpansion(arg, depth + 1))
      return false;
  return true;
}

bool Analysis::SpendExpansion(const Parts &parts, size_t depth) {
  if (depth > 256)
    return false;
  for (const auto &part : parts)
    if (!SpendExpansion(sizeof(part) + part.literal.size()) ||
        !SpendExpansion(part.predicate) ||
        !SpendExpansion(part.value_expression) ||
        !SpendExpansion(part.body, depth + 1) ||
        !SpendExpansion(part.otherwise, depth + 1))
      return false;
  return true;
}

bool Analysis::CheckExpansion(bool fits, size_t offset) {
  if (fits)
    return true;
  if (!expansion_exhausted_) {
    expansion_exhausted_ = true;
    Fail(offset, "expanded semantic values exceed the bounded analysis budget");
  }
  return false;
}

Value Analysis::Resolve(const Expr &expr, Path &path, const Context &context) {
  if (expansion_exhausted_)
    return {};
  ++resolve_depth_;
  const bool prior_last = resolving_last_;
  resolving_last_ = false;
  auto value = ResolveOrdinary(expr, path, context);
  const bool reads_last = resolving_last_ || value.last_expression.has_value();
  if (reads_last && !projection_mode_ && context.target &&
      !context.continued_user)
    value.last_expression = ExpandLastAliases(expr, path);
  --resolve_depth_;
  resolving_last_ = resolve_depth_ ? prior_last || reads_last : false;
  if (!CheckExpansion(SpendExpansion(value.expression) &&
                          SpendExpansion(value.expansion),
                      expr.offset))
    return {};
  if (!projection_mode_ && !context.continued_user &&
      (context.target || resolving_target_)) {
    value.expression = TargetCounts(value.expression);
    if (CountDependent(value.expansion)) {
      TargetCounts(&value.expansion);
      // A transform wrapper retains its typed value; its body is provenance.
      // Rendering it again would stringify a split list before later
      // indexing.
      const bool typed_wrapper =
          value.expansion.size() == 1 &&
          value.expansion.front().capture == TextCapture::Expression &&
          SameExpressionIgnoringLocations(
              value.expression, value.expansion.front().value_expression);
      if (!typed_wrapper)
        if (const auto expression = PatternExpression(value.expansion))
          value.expression = *expression;
    }
  }
  return value;
}

Expr Analysis::ExpandLastAliases(Expr expr, const Path &path) const {
  if (expr.kind == Expr::Kind::Name) {
    const auto it = path.bindings.find(expr.text);
    if (it != path.bindings.end() && it->second.last_expression)
      return *it->second.last_expression;
  }
  for (auto &arg : expr.args)
    arg = ExpandLastAliases(std::move(arg), path);
  return expr;
}

Value Analysis::ResolveDefault(const Expr &expr, Value subject, Path &path,
                               const Context &context) {
  jinja::internal::DefaultFilterArguments arguments;
  Diagnostic diagnostic;
  if (!jinja::internal::BindDefaultFilter(expr, &arguments, &diagnostic)) {
    Fail(diagnostic.offset, diagnostic.message);
    return {Origin::Unknown, expr};
  }
  Value fallback = Constant(std::string(), expr);
  Value boolean = Constant(false, expr);
  Expr rebuilt = expr;
  rebuilt.args[0] = subject.expression;
  for (size_t i = 1; i < expr.args.size(); ++i) {
    auto argument = Resolve(expr.args[i], path, context);
    rebuilt.args[i] = argument.expression;
    if (&expr.args[i] == arguments.fallback)
      fallback = std::move(argument);
    else
      boolean = std::move(argument);
  }
  const auto truth = [](const Value &value) -> std::optional<bool> {
    if (auto known = Truth(value))
      return known;
    if (value.expression.kind == Expr::Kind::None ||
        value.expression.kind == Expr::Kind::Undefined)
      return false;
    if (value.expression.kind == Expr::Kind::List ||
        value.expression.kind == Expr::Kind::Tuple ||
        value.expression.kind == Expr::Kind::Dict)
      return !value.expression.args.empty();
    return std::nullopt;
  };
  const auto enabled = truth(boolean), subject_truth = truth(subject);
  std::optional<bool> use_fallback;
  if (subject.defined && !*subject.defined)
    use_fallback = true;
  else if (subject_truth && *subject_truth)
    use_fallback = false;
  else if (enabled && !*enabled) {
    if (subject.defined && *subject.defined)
      use_fallback = false;
  } else if (enabled && *enabled && subject_truth && !*subject_truth)
    use_fallback = true;

  // For a proven string, an empty fallback cannot change the value. Only
  // fold literal operands so eager source evaluation has no effects to lose.
  if (subject.string_result && arguments.fallback &&
      arguments.fallback->kind == Expr::Kind::String &&
      arguments.fallback->text.empty() &&
      (!arguments.boolean || arguments.boolean->kind == Expr::Kind::Boolean))
    return subject;

  const bool forward = projection_mode_ || context.continued_user;
  // Only the canonical generated reasoning domain proves that every defined
  // value is nonempty. STRING alone does not prove that for nullable content.
  // In the completed assistant record the only non-string content is NULL.
  // Replacing that with an empty string changes the representation, but
  // cannot erase any generated text (including an already empty string).
  const bool empty_content_default =
      !forward && context.target && subject.origin == Origin::Content &&
      DirectSemantic(subject) && enabled == true && fallback.string &&
      fallback.string->empty();
  const bool absence_only =
      (enabled && !*enabled) ||
      (subject.origin == Origin::Reasoning && DirectSemantic(subject));
  if (!forward && IsFuture(subject.origin) && !absence_only &&
      !empty_content_default && !use_fallback.has_value()) {
    Fail(expr.offset,
         "default may replace a defined falsy future payload; its output "
         "requires an unsupported inverse");
    return {Origin::Unknown, std::move(rebuilt)};
  }
  if (forward && subject.origin == Origin::Content && !absence_only) {
    ObserveProjection(2, path);
    return TransformedPayload(std::move(subject), std::move(rebuilt), expr);
  }

  Value result;
  if (use_fallback)
    result = *use_fallback ? fallback : subject;
  else if (IsFuture(subject.origin) &&
           (absence_only || empty_content_default)) {
    result = subject;
    result.string.reset();
    result.boolean.reset();
    result.truth.reset();
    if (fallback.defined && *fallback.defined)
      result.defined = true;
  } else {
    result.origin = Origin::Request;
    if (fallback.defined && *fallback.defined)
      result.defined = true;
    else if (subject.defined && fallback.defined &&
             *subject.defined == *fallback.defined)
      result.defined = subject.defined;
    if (subject.string == fallback.string)
      result.string = subject.string;
    if (subject.boolean == fallback.boolean)
      result.boolean = subject.boolean;
    if (subject_truth == truth(fallback))
      result.truth = subject_truth;
    result.string_result = subject.string_result && fallback.string_result;
  }
  if (use_fallback) {
    result.truth = truth(result);
    if (result.expression.kind == Expr::Kind::List ||
        result.expression.kind == Expr::Kind::Tuple ||
        result.expression.kind == Expr::Kind::Dict)
      result.defined = true;
  }
  // Facts may fold surrounding control flow only when evaluating all eager
  // inputs is inert. A selected literal must not erase an unselected call or
  // a failing attribute lookup. Source aliases have already been resolved.
  const auto inert = [&](const auto &self, const Expr &value) -> bool {
    if (value.kind == Expr::Kind::Name || value.kind == Expr::Kind::String ||
        value.kind == Expr::Kind::Integer ||
        value.kind == Expr::Kind::Boolean || value.kind == Expr::Kind::None ||
        value.kind == Expr::Kind::Undefined)
      return true;
    if (value.kind != Expr::Kind::List && value.kind != Expr::Kind::Tuple &&
        value.kind != Expr::Kind::Dict)
      return false;
    return std::all_of(value.args.begin(), value.args.end(),
                       [&](const Expr &arg) { return self(self, arg); });
  };
  if (!std::all_of(rebuilt.args.begin(), rebuilt.args.end(),
                   [&](const Expr &arg) { return inert(inert, arg); })) {
    result.string.reset();
    result.boolean.reset();
    result.truth.reset();
    result.defined.reset();
    result.string_result = false;
  }
  if (empty_content_default) {
    result.defined = true;
    result.string_result = true;
  }
  result.expression = std::move(rebuilt);
  if (!result.expansion.empty()) {
    if (!PatternExpression(result.expansion)) {
      Fail(expr.offset,
           "default over repetition requires a supported value codec");
      return result;
    }
    TextFormatPart transformed;
    transformed.capture = TextCapture::Expression;
    transformed.source = Range(expr);
    transformed.value_expression = result.expression;
    transformed.body = std::move(result.expansion);
    result.expansion = {std::move(transformed)};
  }
  return result;
}

// turn_environment constructs only these fields (role is the analysis fact).
// This is the conceptual new assistant, never an existing history record.
bool Analysis::MissingCompletedMember(const Value &parent,
                                      std::string_view member,
                                      const Context &context) {
  if (parent.origin != Origin::Message || !context.target || projection_mode_ ||
      context.continued_user || member == "role" || member == "content" ||
      member == "reasoning_content" || member == "tool_calls")
    return false;
  // Message provenance does not make evaluating a conditional/call inert.
  // Only direct record aliases can discard an absent-member lookup.
  if (parent.expression.kind != Expr::Kind::Name)
    return Fail(parent.expression.offset,
                "absent completed member requires a direct message receiver");
  return true;
}

bool Analysis::MissingGeneratedToolMember(const Value &parent,
                                          std::string_view member,
                                          const Context &context) const {
  if (!context.target || projection_mode_ || context.continued_user ||
      context.namespace_effects || !parent.generated_record ||
      !DirectSemantic(parent))
    return false;
  // output_json.call_record owns this exact shape. Request-history and
  // worker records may have additional fields, including an assigned ID.
  if (parent.origin == Origin::Call)
    return member != "type" && member != "function";
  if (parent.origin == Origin::Function)
    return member != "name" && member != "arguments";
  return false;
}

Value Analysis::ResolveOrdinary(const Expr &expr, Path &path,
                                const Context &context) {
  if (expr.kind == Expr::Kind::Name) {
    if (const auto found = path.bindings.find(expr.text);
        found != path.bindings.end()) {
      Value value = found->second;
      if (const auto truth = path.future_truth.find(value.origin);
          truth != path.future_truth.end() && DirectSemantic(value))
        value.truth = truth->second;
      return value;
    }
    Value request{Origin::Request, expr};
    if (continuation_mode_) {
      request.defined = false;
      request.truth = false;
    }
    return request;
  }
  if (expr.kind == Expr::Kind::String)
    return Constant(expr.text, expr);
  if (expr.kind == Expr::Kind::Boolean)
    return Constant(expr.text == "true", expr);
  if (expr.kind == Expr::Kind::Integer) {
    Value value{Origin::Request, expr};
    value.defined = true;
    value.truth = expr.text != "0";
    return value;
  }
  if (expr.kind == Expr::Kind::None) {
    Value value{Origin::Request, expr};
    value.defined = true;
    return value;
  }
  if (expr.kind == Expr::Kind::Undefined) {
    Value value{Origin::Request, expr};
    value.defined = false;
    value.truth = false;
    return value;
  }
  if (expr.kind == Expr::Kind::GetAttr || expr.kind == Expr::Kind::GetItem) {
    if (expr.args.empty())
      return {Origin::Unknown, expr};
    Value parent = Resolve(expr.args[0], path, context);
    auto member = MemberName(expr);
    if (expr.kind == Expr::Kind::GetItem && parent.origin == Origin::Function &&
        !parent.expansion.empty()) {
      Expr rebuilt = expr;
      rebuilt.args[0] = parent.expression;
      for (size_t i = 1; i < rebuilt.args.size(); ++i)
        rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
      return TransformedPayload(std::move(parent), std::move(rebuilt), expr);
    }
    if (member && parent.namespace_identity) {
      const auto root = Access(expr.args[0]);
      const auto list = root ? path.bindings.find(*root + "." + *member)
                             : path.bindings.end();
      if (list != path.bindings.end() && list->second.joined_list &&
          list->second.list_owner == parent.namespace_identity)
        return list->second;
      if (context.target && !projection_mode_ && !context.continued_user) {
        const auto *initial = NamespaceConstructor(*parent.namespace_identity);
        if (initial)
          for (size_t i = 1; i < initial->expression.args.size(); ++i)
            if (initial->expression.keywords[i] == *member &&
                initial->expression.args[i].kind == Expr::Kind::List &&
                initial->expression.args[i].args.empty()) {
              Fail(expr.offset,
                   "future list accumulation is not private to literal joins");
              return {Origin::Unknown, expr};
            }
      }
    }
    if (member && parent.namespace_identity && context.target &&
        !projection_mode_ && !context.continued_user) {
      const auto root = Access(expr.args[0]);
      if (root) {
        const auto field = path.module_bindings.find(*root + "." + *member);
        if (field != path.module_bindings.end() &&
            CountDependent(field->second.expression)) {
          const auto reference =
              jinja::MakeMember(Name(*root), member->c_str());
          if (CountFieldValue(field->second.expression, reference)) {
            auto target = field->second;
            target.expression = TargetCounts(target.expression);
            target.truth.reset();
            return target;
          }
        }
      }
    }
    if (member && parent.namespace_identity && context.target &&
        !projection_mode_ && !context.continued_user) {
      const auto field =
          path.namespace_effects.find({*parent.namespace_identity, *member});
      if (field != path.namespace_effects.end() && field->second.target_write) {
        if (!DirectTarget(context) || !field->second.valid) {
          Fail(expr.offset,
               "current namespace field has no dominating literal reset");
          return {Origin::Unknown, expr};
        }
        auto value = field->second.value;
        // Later message-shape guards can select an arm of an earlier write.
        // Reduce just the already-proven conditional versions, without
        // recursively re-evaluating their namespace reads.
        while (value.expression.kind == Expr::Kind::Conditional &&
               value.expression.args.size() == 3) {
          const auto selected = RecordCondition(value.expression.args[0], path);
          if (!selected)
            break;
          Expr branch = value.expression.args[*selected ? 1 : 2];
          value = {Origin::Request, std::move(branch)};
          value.truth = RecordTruth(value.expression, path);
        }
        return value;
      }
    }
    if (member && parent.literal_namespace && DirectTarget(context)) {
      if (!NamespaceUnwritten(*parent.literal_namespace, *member, path)) {
        Fail(expr.offset, "namespace field has an unqualified source write");
        return {Origin::Unknown, expr};
      }
      const auto &constructor = parent.literal_namespace->expression;
      for (size_t i = 1; i < constructor.args.size(); ++i)
        if (constructor.keywords[i] == *member) {
          const auto found = path.namespace_literals.find(
              {parent.literal_namespace->offset, *member});
          if (found == path.namespace_literals.end()) {
            Fail(expr.offset,
                 "namespace literal snapshot lost at control-flow join");
            return {Origin::Unknown, expr};
          }
          return found->second;
        }
      Expr missing;
      missing.kind = Expr::Kind::Undefined;
      return Resolve(missing, path, context);
    }
    // A conditional call/function view shares name/arguments, not the
    // containing call's nested function field. Keep that lookup on the
    // actual selected record so definedness guards do not invent it.
    if (projection_mode_ && member && *member == "function" &&
        parent.expression.kind == Expr::Kind::Conditional &&
        (parent.origin == Origin::Call || parent.origin == Origin::Function)) {
      Expr access = expr;
      access.args[0] = std::move(parent.expression);
      return {Origin::Request, std::move(access)};
    }
    if (member && (MissingCompletedMember(parent, *member, context) ||
                   MissingGeneratedToolMember(parent, *member, context))) {
      Expr missing = expr;
      missing.kind = Expr::Kind::Undefined;
      missing.args.clear();
      return Resolve(missing, path, context);
    }
    if (member && parent.origin == Origin::Message) {
      if (*member == "role" && !projection_mode_)
        return Constant(context.continued_user ? "user" : "assistant", expr);
      if (*member == "role") {
        Expr role = expr;
        role.args[0] = Name(worker_message_);
        return {Origin::Request, std::move(role)};
      }
      if (*member == "content") {
        auto content = Semantic(Origin::Content, expr);
        if (context.continued_user)
          content.defined = content.string_result = true;
        return content;
      }
      if (context.continued_user) {
        Value absent{Origin::Request, expr};
        absent.defined = false;
        absent.truth = false;
        return absent;
      }
      if (*member == "reasoning" || *member == "thinking") {
        Expr access = expr;
        access.args[0] = parent.expression;
        return {Origin::Request, std::move(access)};
      }
      if (*member == "reasoning_content")
        return Semantic(Origin::Reasoning, expr);
      if (*member == "tool_calls") {
        Value calls = Semantic(Origin::Calls, expr);
        calls.generated_record = parent.generated_record &&
                                 parent.expression.kind == Expr::Kind::Name;
        if (const auto truth = path.future_truth.find(Origin::Calls);
            truth != path.future_truth.end())
          calls.truth = truth->second;
        return calls;
      }
    }
    if (member &&
        (parent.origin == Origin::Call || parent.origin == Origin::Function)) {
      if (*member == "type" && parent.origin == Origin::Call &&
          parent.generated_record && DirectSemantic(parent) &&
          !projection_mode_)
        return Constant("function", expr);
      if (*member == "function") {
        Value function = Semantic(Origin::Function, expr);
        function.generated_record = parent.origin == Origin::Call &&
                                    parent.generated_record &&
                                    DirectSemantic(parent);
        if (function.generated_record) {
          function.defined = true;
          function.truth = true;
        }
        return function;
      }
      if (*member == "arguments")
        return Semantic(Origin::Arguments, expr);
      if (*member == "name") {
        return Semantic(Origin::FunctionName, expr);
      }
    }
    if (parent.origin == Origin::Calls) {
      Value call = Semantic(Origin::Call, expr);
      call.generated_record =
          parent.generated_record && DirectSemantic(parent) &&
          Domain(Origin::Calls, path) == 64 &&
          expr.kind == Expr::Kind::GetItem && expr.args.size() == 2 &&
          IntegerIs(expr.args[1], 0);
      return call;
    }
    if (parent.origin == Origin::Arguments) {
      ObserveProjection(0, path);
      if (projection_mode_) {
        Expr access = expr;
        access.args[0] = parent.expression;
        for (size_t i = 1; i < access.args.size(); ++i)
          access.args[i] = Resolve(expr.args[i], path, context).expression;
        return {Origin::ArgumentValue, std::move(access)};
      }
      return Semantic(Origin::ArgumentValue, expr);
    }
    if ((parent.origin == Origin::Content ||
         parent.origin == Origin::Reasoning) &&
        expr.kind == Expr::Kind::GetItem) {
      Expr rebuilt = expr;
      rebuilt.args[0] = parent.expression;
      for (size_t i = 1; i < rebuilt.args.size(); ++i)
        rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
      return TransformedPayload(std::move(parent), std::move(rebuilt), expr);
    }
    if (parent.origin == Origin::Loop && member && !context.loops.empty()) {
      const auto &[sequence, expression] = context.loops.back();
      if (context.continued_user && sequence == Origin::Messages) {
        if (*member == "first")
          return Constant(false, expr);
        if (*member == "last")
          return Constant(true, expr);
        if (*member == "index0")
          return {Origin::Request, Name(user_ordinal_, Range(expr))};
        if (*member == "index")
          return {Origin::Request,
                  MakeBinary("+", Name(user_ordinal_), MakeInteger(1))};
        return {Origin::Request, Length(Name("messages"))};
      }
      if (projection_mode_) {
        const Expr index =
            Name(sequence == Origin::Messages ? worker_message_index_
                                              : worker_call_index_);
        if (*member == "index0")
          return {Origin::Request, index};
        if (*member == "index")
          return {Origin::Request, MakeBinary("+", index, MakeInteger(1))};
        if (*member == "first")
          return {Origin::Request, MakeBinary("==", index, MakeInteger(0))};
        if (*member == "last")
          return {
              Origin::Request,
              MakeBinary("==", index,
                         MakeBinary("-", Length(expression), MakeInteger(1)))};
        if (*member == "length")
          return {Origin::Request, Length(expression)};
      }
      if (*member == "last") {
        // A Loop value alias does not retain its producer loop owner.
        // Keep it unavailable rather than rebind an outer call-loop alias
        // to the current local argument loop.
        const bool direct_loop = expr.args[0].kind == Expr::Kind::Name &&
                                 expr.args[0].text == "loop";
        const auto origin = direct_loop && (sequence == Origin::ArgumentKeys ||
                                            sequence == Origin::ArgumentItems)
                                ? Origin::ArgumentLast
                                : Origin::RepeatLast;
        auto value = sequence == Origin::Messages ? Constant(true, expr)
                                                  : Semantic(origin, expr);
        if (sequence == Origin::Messages && !projection_mode_ &&
            context.target && !context.continued_user)
          value.last_expression = expr;
        return value;
      }
      if (sequence == Origin::Messages) {
        const auto count = sequence_counts_.find(context.target_sequence);
        if (count == sequence_counts_.end()) {
          Fail(expr.offset,
               "target message sequence has no source-point count");
          return {Origin::Unknown, expr};
        }
        const Expr length = Name(count_definitions_[count->second].ordinary);
        const Expr index = MakeBinary("-", length, MakeInteger(1));
        if (*member == "length")
          return {Origin::Request, length};
        if (*member == "first")
          return {Origin::Request, MakeBinary("==", index, MakeInteger(0))};
        if (*member == "index0") {
          Value ordinal{Origin::Request, index};
          ordinal.target_ordinal = true;
          return ordinal;
        }
        if (*member == "index")
          return {Origin::Request, length};
      }
      if (*member == "first") {
        if (sequence != Origin::Messages)
          return Semantic(Origin::RepeatFirst, expr);
        return {Origin::Request,
                MakeBinary("==", Length(expression), MakeInteger(0))};
      }
      if (*member == "index0")
        return {Origin::Request,
                sequence == Origin::Messages
                    ? Length(expression)
                    : Semantic(Origin::RepeatIndex, expr).expression};
      if (*member == "index")
        return {Origin::Request,
                MakeBinary("+",
                           sequence == Origin::Messages
                               ? Length(expression)
                               : Semantic(Origin::RepeatIndex, expr).expression,
                           MakeInteger(1))};
    }
    Expr rebuilt = expr;
    rebuilt.args[0] = parent.expression;
    for (size_t i = 1; i < rebuilt.args.size(); ++i)
      rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
    if (!context.target && parent.namespace_identity && member) {
      const auto effect =
          path.namespace_effects.find({*parent.namespace_identity, *member});
      if (effect != path.namespace_effects.end() &&
          effect->second.value.origin == Origin::Messages)
        return effect->second.value;
    }
    if (!projection_mode_ && context.target && parent.namespace_identity &&
        member) {
      const auto effect =
          path.namespace_effects.find({*parent.namespace_identity, *member});
      if (effect != path.namespace_effects.end())
        return effect->second.value;
    }
    // An indexed existing message is request data, not the conceptual final
    // assistant whose role/body this pass is recognizing.
    return {Origin::Request, std::move(rebuilt)};
  }
  if (expr.kind == Expr::Kind::Slice) {
    Value result = Resolve(expr.args[0], path, context);
    result.generated_record = false;
    result.truth.reset();
    result.expression = expr;
    for (size_t i = 0; i < expr.args.size(); ++i)
      result.expression.args[i] =
          Resolve(expr.args[i], path, context).expression;
    if (result.origin == Origin::Messages && !projection_mode_) {
      const bool tail =
          expr.args.size() == 4 && expr.args[2].kind == Expr::Kind::None &&
          (expr.args[3].kind == Expr::Kind::None || IntegerIs(expr.args[3], 1));
      const bool identity = tail && (expr.args[1].kind == Expr::Kind::None ||
                                     IntegerIs(expr.args[1], 0));
      const auto drop = tail ? GuardInteger(expr.args[1]) : std::nullopt;
      const bool prefix = drop && *drop > 0 && *drop <= 2147483647;
      const bool counted =
          tail && !identity && !prefix &&
          BoundedHistoryPrefix(expr.args[1], expr.args[0], path, expr.offset);
      const bool reverse =
          expr.args.size() == 4 && expr.args[1].kind == Expr::Kind::None &&
          expr.args[2].kind == Expr::Kind::None && IntegerIs(expr.args[3], -1);
      if (!identity && !reverse) {
        const auto key = std::make_pair(expr.offset, result.sequence);
        if (!sequence_versions_.count(key))
          sequence_versions_[key] = ++next_sequence_;
        result.sequence = sequence_versions_.at(key);
        if (prefix)
          result.prefix_drop += static_cast<size_t>(*drop);
        else {
          result.count_root = result.sequence;
          result.prefix_drop = 0;
        }
        RegisterSequenceCount(result.sequence, result.count_root,
                              result.prefix_drop, result.expression,
                              context.target ? context.target_loop
                                             : current_statement_);
        if (prefix && sequence_counts_.count(result.count_root))
          result.target_survival.push_back(MakeBinary(
              ">",
              Name(count_definitions_[sequence_counts_.at(result.count_root)]
                       .target),
              MakeInteger(result.prefix_drop)));
      }
      result.append_preserving &= identity || prefix || counted;
    }
    if (!result.expansion.empty()) {
      auto value = PatternExpression(result.expansion);
      if (!value) {
        Fail(expr.offset, "payload slice over repetition is unsupported");
        return result;
      }
      TextFormatPart transformed;
      transformed.capture = TextCapture::Expression;
      transformed.source = Range(expr);
      transformed.value_expression = result.expression;
      transformed.value_expression.args[0] = *value;
      transformed.body = std::move(result.expansion);
      result.expansion = {std::move(transformed)};
    }
    return result;
  }
  if (expr.kind == Expr::Kind::Filter) {
    Value subject = Resolve(expr.args[0], path, context);
    if (subject.joined_list) {
      if (expr.text != "join" || expr.args.size() != 2 ||
          expr.args[1].kind != Expr::Kind::String) {
        Fail(expr.offset, "private accumulated list requires a literal join");
        return {Origin::Unknown, expr};
      }
      const auto separator = expr.args[1].text;
      auto join = [&](auto &&self, Parts *parts) -> bool {
        for (auto &part : *parts) {
          if (part.capture == TextCapture::Choice) {
            if (!self(self, &part.body) || !self(self, &part.otherwise))
              return false;
          } else if (part.capture == TextCapture::RepeatCalls ||
                     part.capture == TextCapture::RepeatArguments) {
            TextFormatPart between;
            between.capture = TextCapture::Choice;
            between.predicate = MakeUnary(
                "not", Semantic(Origin::RepeatFirst, expr).expression);
            between.body = {Literal(separator, Range(expr))};
            between.source = Range(expr);
            part.body.insert(part.body.begin(), std::move(between));
          } else {
            return false;
          }
        }
        return true;
      };
      if (!join(join, &subject.expansion)) {
        Fail(expr.offset, "private accumulated list lost its repetition");
        return {Origin::Unknown, expr};
      }
      subject.joined_list = false;
      subject.list_owner.reset();
      subject.expression = expr;
      subject.string_result = true;
      if (subject.expansion.empty())
        return Constant(std::string(), expr);
      return subject;
    }
    if ((expr.text == "length" || expr.text == "count") &&
        subject.origin == Origin::Messages) {
      if (projection_mode_)
        return {Origin::Request, Length(subject.expression)};
      const auto id = RegisterSequenceCount(
          subject.sequence, subject.count_root, subject.prefix_drop,
          subject.expression,
          context.target ? context.target_loop : current_statement_);
      Value count{Origin::Request, Name(count_definitions_[id].ordinary)};
      count.defined = true;
      return count;
    }
    if (expr.text == "default" || expr.text == "d")
      return ResolveDefault(expr, std::move(subject), path, context);
    if ((expr.text == "items" ||
         (expr.text == "dictsort" && context.argument_iteration == &expr)) &&
        (jinja::internal::DictSortCase(expr) ||
         (expr.text == "items" && expr.args.size() == 1)) &&
        subject.origin == Origin::Arguments) {
      ObserveProjection(0, path);
      Expr iteration = expr;
      iteration.args[0] = subject.expression;
      return {Origin::ArgumentItems, std::move(iteration)};
    }
    // Historical projection and continued USER render forward. This does
    // not define an inverse or a codec for transformed assistant output.
    const bool forward_sort =
        expr.text == "sort" && expr.args.size() == 2 &&
        expr.keywords.size() == 2 && expr.keywords[1] == "attribute" &&
        expr.args[1].kind == Expr::Kind::String && expr.args[1].text == "type";
    const bool forward_lower =
        expr.text == "lower" && expr.args.size() == 1 &&
        std::none_of(expr.keywords.begin(), expr.keywords.end(),
                     [](const auto &keyword) { return !keyword.empty(); });
    const bool forward_transform =
        (expr.text == "replace" || forward_sort || forward_lower) &&
        subject.origin == Origin::Content &&
        (projection_mode_ || context.continued_user);
    if (expr.text != "trim" && expr.text != "lstrip" && expr.text != "rstrip" &&
        expr.text != "tojson" && expr.text != "string" && expr.text != "safe" &&
        expr.text != "default" && expr.text != "d" && expr.text != "length" &&
        expr.text != "first" && expr.text != "last" && expr.text != "list" &&
        expr.text != "join" && !forward_transform &&
        !(expr.text == "replace" && subject.origin == Origin::ArgumentValue)) {
      if (IsFuture(subject.origin))
        Fail(expr.offset,
             "unsupported payload filter in format analysis: " + expr.text);
    }
    Expr rebuilt = expr;
    if (forward_transform)
      rebuilt.args[0] = subject.expression;
    for (size_t i = forward_transform ? 1 : 0; i < rebuilt.args.size(); ++i)
      rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
    if (forward_transform) {
      // Sorting reads the original collection; lower stringifies its
      // original representation. Observe these eager producers before an
      // assignment can lose Content provenance.
      if ((forward_sort || forward_lower) && projection_mode_)
        ObserveProjection(2, path);
      return TransformedPayload(std::move(subject), std::move(rebuilt), expr);
    }
    if (expr.text == "tojson" && subject.origin == Origin::Function) {
      const auto function = subject.expression;
      TextFormatPart name;
      name.capture = TextCapture::FunctionName;
      name.value_expression = jinja::MakeMember(function, "name");
      name.source = Range(expr);
      TextFormatPart arguments;
      arguments.capture = TextCapture::Arguments;
      arguments.value_expression = jinja::MakeMember(function, "arguments");
      arguments.source = Range(expr);
      TextFormatPart transformed;
      transformed.capture = TextCapture::Expression;
      transformed.source = Range(expr);
      transformed.value_expression = rebuilt;
      transformed.value_expression.args[0] =
          MakeBinary("~", name.value_expression, arguments.value_expression);
      transformed.body = {std::move(name), std::move(arguments)};
      subject.expression = std::move(rebuilt);
      subject.expansion = {std::move(transformed)};
      return subject;
    }
    subject.expression = std::move(rebuilt);
    if (expr.text == "string" || expr.text == "trim" || expr.text == "lstrip" ||
        expr.text == "rstrip")
      subject.string_result = true;
    if (!subject.expansion.empty() && expr.text != "safe") {
      auto value = PatternExpression(subject.expansion);
      if (!value) {
        Fail(expr.offset,
             "payload filter over repetition requires a supported value codec");
        return subject;
      }
      TextFormatPart transformed;
      transformed.capture = TextCapture::Expression;
      transformed.source = Range(expr);
      transformed.value_expression = subject.expression;
      transformed.value_expression.args[0] = std::move(*value);
      transformed.body = std::move(subject.expansion);
      subject.expansion = {std::move(transformed)};
    }
    return subject;
  }
  if (expr.kind == Expr::Kind::Call && !expr.args.empty()) {
    const Expr &callee = expr.args[0];
    if (callee.kind == Expr::Kind::Name && macros_.count(callee.text)) {
      bool semantic_actual = false;
      Origin semantic_origin = Origin::Request;
      Expr request_call = expr;
      for (size_t i = 1; i < expr.args.size(); ++i) {
        const Value actual = Resolve(expr.args[i], path, context);
        semantic_actual |= IsFuture(actual.origin) || !actual.expansion.empty();
        if (IsFuture(actual.origin))
          semantic_origin = actual.origin;
        request_call.args[i] = actual.expression;
      }
      if (!semantic_actual && (!recursive_macros_.count(callee.text) ||
                               RequestRecursiveCall(expr, path, context)))
        return {Origin::Request, std::move(request_call)};
      if (projection_mode_) {
        Emit(expr, path, context);
        return {semantic_origin, std::move(request_call)};
      }
      Path expanded = path;
      expanded.parts.clear();
      auto emitted = Emit(expr, std::move(expanded), context);
      if (emitted.size() == 1 && !emitted[0].rejected) {
        Value value;
        value.expression = expr;
        value.expansion = std::move(emitted[0].parts);
        if (auto flattened = PatternExpression(value.expansion))
          value.expression = *flattened;
        path.adaptation.arguments_need_mapping |=
            emitted[0].adaptation.arguments_need_mapping;
        path.adaptation.arguments_observe_string |=
            emitted[0].adaptation.arguments_observe_string;
        path.adaptation.content_observes_representation |=
            emitted[0].adaptation.content_observes_representation;
        if (HasCapture(value.expansion, TextCapture::Content))
          value.origin = Origin::Content;
        else if (HasCapture(value.expansion, TextCapture::Reasoning))
          value.origin = Origin::Reasoning;
        return value;
      }
      Fail(
          expr.offset,
          "macro assignment has request-dependent string alternatives that need an explicit source slice");
      return {Origin::Unknown, expr};
    }
    if (callee.kind == Expr::Kind::GetAttr && !callee.args.empty()) {
      Value parent = Resolve(callee.args[0], path, context);
      if (parent.literal_namespace) {
        // Namespace methods do not acquire dictionary semantics from this
        // attribute-only literal proof. Keep ordinary native qualification.
        Expr original = expr;
        original.args[0].args[0] = parent.expression;
        return {Origin::Request, std::move(original)};
      }
      if (callee.text == "get" && expr.args.size() >= 2 &&
          expr.args[1].kind == Expr::Kind::String) {
        if (parent.origin == Origin::Message &&
            std::any_of(expr.keywords.begin(), expr.keywords.end(),
                        [](const auto &keyword) { return !keyword.empty(); })) {
          Fail(expr.offset, "message get requires positional arguments");
          return {Origin::Unknown, expr};
        }
        const auto &member = expr.args[1].text;
        const bool missing = MissingCompletedMember(parent, member, context);
        const bool historical_alias =
            parent.origin == Origin::Message &&
            (member == "thinking" || member == "reasoning");
        if (missing || historical_alias) {
          if (missing && !historical_alias && expr.args.size() == 3 &&
              expr.args[2].kind == Expr::Kind::String &&
              expr.args[2].text.empty())
            return Constant("", expr);
          if (expr.args.size() != 2) {
            Fail(
                expr.offset,
                "defaulted reasoning field lookup or absent completed member is unsupported in format analysis");
            return {Origin::Unknown, expr};
          }
          if (missing) {
            // No-default dict.get returns defined None, not Undefined.
            Expr absent = expr;
            absent.kind = Expr::Kind::None;
            absent.args.clear();
            Value value{Origin::Request, std::move(absent)};
            value.defined = true;
            value.truth = false;
            return value;
          }
          Expr lookup = expr;
          lookup.args[0].args[0] = parent.expression;
          return {Origin::Request, std::move(lookup)};
        }
        if (parent.origin == Origin::Message && member != "role" &&
            member != "content" && member != "reasoning_content" &&
            member != "tool_calls") {
          Expr lookup = expr;
          lookup.args[0].args[0] = parent.expression;
          return {Origin::Request, std::move(lookup)};
        }
        Expr access;
        access.kind = Expr::Kind::GetAttr;
        access.text = expr.args[1].text;
        access.args = {callee.args[0]};
        access.offset = expr.offset;
        access.end = expr.end;
        return Resolve(access, path, context);
      }
      if (parent.origin == Origin::Arguments && callee.text == "items" &&
          expr.args.size() == 1) {
        ObserveProjection(0, path);
        Expr iteration = expr;
        iteration.args[0].args[0] = parent.expression;
        return {Origin::ArgumentItems, std::move(iteration)};
      }
      if (callee.text == "strip" || callee.text == "lstrip" ||
          callee.text == "rstrip") {
        Expr rebuilt = expr;
        rebuilt.args[0].args[0] = parent.expression;
        for (size_t i = 1; i < rebuilt.args.size(); ++i)
          rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
        parent.expression = std::move(rebuilt);
        if (!parent.expansion.empty()) {
          auto value = PatternExpression(parent.expansion);
          if (!value) {
            Fail(expr.offset, "payload strip over repetition is unsupported");
            return parent;
          }
          TextFormatPart transformed;
          transformed.capture = TextCapture::Expression;
          transformed.source = Range(expr);
          transformed.value_expression = parent.expression;
          transformed.value_expression.args[0].args[0] = *value;
          transformed.body = std::move(parent.expansion);
          parent.expansion = {std::move(transformed)};
        }
        return parent;
      }
      // Newline normalization changes the historical payload's whitespace
      // without introducing framing text. Retain the native method call.
      if (parent.origin == Origin::Content && parent.expansion.empty() &&
          callee.text == "replace" && expr.args.size() == 3 &&
          expr.args[1].kind == Expr::Kind::String &&
          expr.args[2].kind == Expr::Kind::String &&
          (expr.args[1].text == "\r\n" || expr.args[1].text == "\n\n" ||
           expr.args[1].text == "\n") &&
          expr.args[2].text == "\n") {
        Expr rebuilt = expr;
        rebuilt.args[0].args[0] = parent.expression;
        return TransformedPayload(std::move(parent), std::move(rebuilt), expr);
      }
      if (parent.origin == Origin::Content && callee.text == "split") {
        Expr rebuilt = expr;
        rebuilt.args[0].args[0] = parent.expression;
        for (size_t i = 1; i < rebuilt.args.size(); ++i)
          rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
        return TransformedPayload(std::move(parent), std::move(rebuilt), expr);
      }
    }
    Expr rebuilt = expr;
    for (size_t i = 0; i < rebuilt.args.size(); ++i)
      rebuilt.args[i] = Resolve(expr.args[i], path, context).expression;
    return {Origin::Request, std::move(rebuilt)};
  }
  if (expr.kind == Expr::Kind::Test && !expr.args.empty()) {
    if (expr.text == "sameas" && expr.args.size() == 2 &&
        (expr.args[1].kind == Expr::Kind::Boolean ||
         expr.args[1].kind == Expr::Kind::None)) {
      Expr singleton = expr;
      singleton.text =
          expr.args[1].kind == Expr::Kind::None ? "none" : expr.args[1].text;
      singleton.args.resize(1);
      singleton.keywords.clear();
      return Resolve(singleton, path, context);
    }
    Value subject = Resolve(expr.args[0], path, context);
    if (subject.origin == Origin::Content)
      ObserveProjection(2, path);
    std::optional<bool> known;
    if (subject.defined && (expr.text == "defined" || expr.text == "undefined"))
      known = expr.text == "defined" ? *subject.defined : !*subject.defined;
    if (continuation_mode_ && subject.defined && !*subject.defined &&
        expr.text != "defined" && expr.text != "undefined")
      known = false;
    if (subject.boolean) {
      if (expr.text == "true")
        known = *subject.boolean;
      if (expr.text == "false")
        known = !*subject.boolean;
      if (expr.text == "boolean" || expr.text == "defined")
        known = true;
      if (expr.text == "none" || expr.text == "undefined" ||
          expr.text == "string" || expr.text == "mapping" ||
          expr.text == "sequence" || expr.text == "iterable")
        known = false;
    }
    if (subject.string || subject.string_result) {
      if (expr.text == "string" || expr.text == "sequence" ||
          expr.text == "iterable" || expr.text == "defined")
        known = true;
      if (expr.text == "none" || expr.text == "undefined" ||
          expr.text == "mapping" || expr.text == "boolean" ||
          expr.text == "true" || expr.text == "false")
        known = false;
    }
    if (IsFuture(subject.origin) && !projection_mode_ &&
        !subject.string_result && DirectSemantic(subject)) {
      const unsigned domain = Domain(subject.origin, path);
      const unsigned selected = domain & TestMask(expr.text);
      if (!selected)
        known = false;
      else if (selected == domain && TestMask(expr.text) != 127 &&
               expr.text != "true" && expr.text != "false")
        known = true;
    }
    if (known) {
      auto result = Constant(*known, expr);
      result.explicit_argument_string = *known && expr.text == "string" &&
                                        subject.origin == Origin::Arguments &&
                                        DirectSemantic(subject);
      return result;
    }
    Expr rebuilt = expr;
    rebuilt.args[0] = subject.expression;
    return {Origin::Request, std::move(rebuilt)};
  }
  if (expr.kind == Expr::Kind::Unary && !expr.args.empty()) {
    Value value = Resolve(expr.args[0], path, context);
    if (expr.text == "not" && Truth(value)) {
      auto result = Constant(!*Truth(value), expr);
      result.explicit_argument_string = value.explicit_argument_string;
      return result;
    }
    Value result{Origin::Request, MakeUnary(expr.text, value.expression)};
    if (expr.text == "not" && value.retention) {
      result.retention = value.retention;
      result.retention->second = !result.retention->second;
    }
    return result;
  }
  if (expr.kind == Expr::Kind::Binary && expr.args.size() == 2) {
    if (const auto limit = default_output_limits_.find(expr.offset);
        limit != default_output_limits_.end() && expr.text == "and" &&
        IsBinary(expr.args[0], ">") &&
        expr.args[0].args[0].kind == Expr::Kind::Name &&
        expr.args[0].args[0].text == limit->second)
      return Constant(false, expr);
    Value a = Resolve(expr.args[0], path, context);
    if (const auto truth = Truth(a);
        truth &&
        ((expr.text == "and" && !*truth) || (expr.text == "or" && *truth)))
      return a;
    Path rhs = path;
    if (projection_mode_ && (expr.text == "and" || expr.text == "or"))
      rhs.guards.push_back(expr.text == "and" ? a.expression
                                              : MakeUnary("not", a.expression));
    Value b = Resolve(expr.args[1], projection_mode_ ? rhs : path, context);
    if (!projection_mode_ && context.target && a.string && b.literal_mapping &&
        (expr.text == "in" || expr.text == "not in")) {
      const auto &entries = b.literal_mapping->args;
      bool valid = entries.size() % 2 == 0, contains = false;
      for (size_t i = 0; i + 1 < entries.size(); i += 2) {
        valid &= entries[i].kind == Expr::Kind::String;
        contains |= entries[i].text == *a.string;
      }
      if (valid)
        return Constant(expr.text == "in" ? contains : !contains, expr);
    }
    if (context.continued_user && expr.text == "%" &&
        a.expression.kind == Expr::Kind::Name &&
        a.expression.text == user_ordinal_ && IntegerIs(b.expression, 2))
      return {Origin::Request, MakeInteger(0)};
    if (!projection_mode_)
      if (const auto comparison =
              CountComparison(expr.text, a.expression, b.expression))
        return Constant(*comparison, expr);
    if (!projection_mode_ && context.target && !context.loops.empty() &&
        context.loops.back().first == Origin::Messages) {
      for (const auto &search : history_searches_) {
        if (!SameExpressionIgnoringLocations(context.messages,
                                             search.sequence) ||
            !a.target_ordinal)
          continue;
        const auto field = Access(b.expression);
        if (!field || *field != search.root + "." + search.index)
          continue;
        // In the completed source, an unwritten len(S)-1 initializer is
        // exactly the target ordinal. A paired historical write is earlier.
        // Appending an assistant cannot take the proven user-only write.
        Value found =
            (search.flag.empty() || search.requires_match)
                ? Constant(true, expr)
                : Value{Origin::Request, MakeUnary("not", SearchFlag(search))};
        if (!search.requires_match && !search.flag.empty())
          found.retention = std::make_pair(search.index_write->offset, true);
        if (expr.text == ">" || expr.text == "!=")
          return found;
        if (expr.text == "<=" || expr.text == "==") {
          if (found.boolean)
            return Constant(!*found.boolean, expr);
          found.expression = MakeUnary("not", found.expression);
          if (found.retention)
            found.retention->second = false;
          return found;
        }
        if (expr.text == ">=")
          return Constant(true, expr);
        if (expr.text == "<")
          return Constant(false, expr);
      }
    }
    if (expr.text == "+" && b.origin == Origin::Messages &&
        a.expression.kind == Expr::Kind::List) {
      if (!FixedNonassistantPrefix(a.expression, path)) {
        Fail(
            expr.offset,
            "message prefix requires a stable, effect-free nonassistant constructor");
        return {Origin::Unknown, expr};
      }
      Value result = b;
      result.expression = MakeBinary("+", a.expression, b.expression);
      if (projection_mode_)
        return result;
      const auto key = std::make_pair(expr.offset, b.sequence);
      if (!sequence_versions_.count(key))
        sequence_versions_[key] = ++next_sequence_;
      result.sequence = sequence_versions_.at(key);
      // A prefix changes indexing and length. Retain suffix survival, but
      // never pretend the old root/drop counter describes the new list.
      result.count_root = result.sequence;
      result.prefix_drop = 0;
      result.root_index_identity = false;
      result.truth.reset();
      // Count the already-bound suffix, not the constructor's fields:
      // their evaluation/errors/effects belong only to the source Set.
      const auto count =
          RegisterCount(MakeBinary("+", Length(b.expression),
                                   MakeInteger(a.expression.args.size())),
                        current_statement_, false, false);
      sequence_counts_[result.sequence] = count;
      FinishTargetCount(
          count, MakeBinary("+", Name(count_definitions_[count].ordinary),
                            Name(target_missing_)));
      return result;
    }
    if (!projection_mode_ && expr.text == "+" &&
        (a.origin == Origin::Messages || b.origin == Origin::Messages)) {
      Fail(expr.offset, "unsupported message-sequence concatenation");
      return {Origin::Unknown, expr};
    }
    if ((expr.text == "+" || expr.text == "~") && a.string && b.string)
      return Constant(*a.string + *b.string, expr);
    if ((expr.text == "+" || expr.text == "~") && a.string_result &&
        b.string_result && !IsFuture(a.origin) && !IsFuture(b.origin)) {
      Value result{Origin::Request,
                   MakeBinary(expr.text, a.expression, b.expression)};
      result.string_result = true;
      if ((Truth(a) && *Truth(a)) || (Truth(b) && *Truth(b)))
        result.truth = true;
      else if (Truth(a) && Truth(b))
        result.truth = false;
      return result;
    }
    const auto string_parts = [](const Value &value) {
      return value.string_result &&
             (!value.expansion.empty() || Capture(value.origin));
    };
    if ((expr.text == "+" || expr.text == "~") &&
        (((IsFuture(a.origin) || !a.expansion.empty()) && b.string) ||
         (a.string && (IsFuture(b.origin) || !b.expansion.empty())) ||
         (string_parts(a) && string_parts(b)))) {
      Value result;
      result.origin = a.string ? b.origin : a.origin;
      result.string_result =
          expr.text == "~" || (a.string_result && b.string_result);
      result.expression = MakeBinary(expr.text, a.expression, b.expression);
      auto append_value = [&](const Value &value) {
        if (value.string)
          Append(&result.expansion, Literal(*value.string, Range(expr)));
        else if (!value.expansion.empty())
          for (auto part : value.expansion)
            Append(&result.expansion, std::move(part));
        else if (auto capture = Capture(value.origin)) {
          TextFormatPart part;
          part.capture = *capture;
          part.value_expression = value.expression;
          part.source = Range(expr);
          Append(&result.expansion, std::move(part));
        }
      };
      append_value(a);
      append_value(b);
      return result;
    }
    if ((expr.text == "==" || expr.text == "!=") && a.string && b.string)
      return Constant((*a.string == *b.string) == (expr.text == "=="), expr);
    if (expr.text == "and") {
      if (Truth(a))
        return *Truth(a) ? b : a;
      if (Truth(b))
        return *Truth(b) ? a : b;
    }
    if (expr.text == "or") {
      if (Truth(a))
        return *Truth(a) ? a : b;
      if (Truth(b))
        return *Truth(b) ? b : a;
      if (IsFuture(a.origin) && b.string && b.string->empty()) {
        a.expression = MakeBinary("or", a.expression, b.expression);
        return a;
      }
    }
    if ((expr.text == "in" || expr.text == "not in") && a.string) {
      if (*a.string == "function" && b.origin == Origin::Call)
        return Constant(expr.text == "in", expr);
      if (b.origin == Origin::Message && b.generated_record &&
          !projection_mode_ && !context.namespace_effects) {
        if (MissingCompletedMember(b, *a.string, context))
          return Constant(expr.text == "not in", expr);
        if (*a.string == "reasoning_content") {
          Value reason = Semantic(Origin::Reasoning, expr);
          const unsigned domain = Domain(Origin::Reasoning, path);
          if (domain == 1 || !(domain & 1))
            return Constant((domain != 1) == (expr.text == "in"), expr);
          Expr presence = expr;
          presence.kind = Expr::Kind::Test;
          presence.text = "defined";
          presence.args = {reason.expression};
          reason.expression = expr.text == "in" ? std::move(presence)
                                                : MakeUnary("not", presence);
          return reason;
        }
      }
      if (*a.string == "tool_calls" && b.origin == Origin::Message) {
        if (context.continued_user)
          return Constant(expr.text == "not in", expr);
        Value calls = Semantic(Origin::Calls, expr);
        if (const auto truth = path.future_truth.find(Origin::Calls);
            truth != path.future_truth.end())
          calls.boolean = expr.text == "in" ? truth->second : !truth->second;
        if (expr.text == "not in")
          calls.expression = MakeUnary("not", calls.expression);
        return calls;
      }
    }
    return {Origin::Request, MakeBinary(expr.text, a.expression, b.expression)};
  }
  if (expr.kind == Expr::Kind::Conditional && expr.args.size() == 3) {
    Value condition = Resolve(expr.args[0], path, context);
    if (Truth(condition))
      return Resolve(expr.args[*Truth(condition) ? 1 : 2], path, context);
    Path yes = path, no = path;
    if (projection_mode_) {
      yes.guards.push_back(condition.expression);
      no.guards.push_back(MakeUnary("not", condition.expression));
    }
    Value a = Resolve(expr.args[1], projection_mode_ ? yes : path, context);
    Value b = Resolve(expr.args[2], projection_mode_ ? no : path, context);
    // This source idiom changes only absent/falsy arguments into an empty
    // mapping. Keep the lazy conditional itself, including native checks;
    // only its call-argument provenance survives for immediate pair loops.
    if (a.origin == Origin::Arguments &&
        (DirectSemantic(a) ||
         (projection_mode_ && RawArguments(a.expression))) &&
        b.expression.kind == Expr::Kind::Dict && b.expression.args.empty()) {
      const auto self = [&](const Expr &value) {
        return SameExpressionIgnoringLocations(value, a.expression);
      };
      const auto &guard = condition.expression;
      const bool defined_self =
          guard.kind == Expr::Kind::Binary && guard.text == "and" &&
          guard.args.size() == 2 && guard.args[0].kind == Expr::Kind::Test &&
          guard.args[0].text == "defined" && guard.args[0].args.size() == 1 &&
          self(guard.args[0].args[0]) && self(guard.args[1]);
      if (self(guard) || defined_self) {
        Expr rebuilt = expr;
        rebuilt.args = {guard, a.expression, b.expression};
        a.expression = std::move(rebuilt);
        a.defined = true;
        return a;
      }
    }
    if (a.expression.kind == Expr::Kind::Undefined ||
        b.expression.kind == Expr::Kind::Undefined)
      return Phi(condition.expression, a, b);
    // Both views expose the current call's name/arguments. Keep that
    // provenance through a nested-or-flat function alias during projection,
    // while retaining the original conditional and its lazy branches.
    if (projection_mode_ &&
        ((a.origin == Origin::Function && b.origin == Origin::Call) ||
         (a.origin == Origin::Call && b.origin == Origin::Function)))
      return Phi(condition.expression, a, b);
    if (IsFuture(a.origin) && b.string && b.string->empty()) {
      Expr subject = a.expression;
      a.expression = expr;
      a.expression.args = {condition.expression, std::move(subject),
                           b.expression};
      return a;
    }
    if (IsFuture(b.origin) && a.string && a.string->empty()) {
      Expr subject = b.expression;
      b.expression = expr;
      b.expression.args = {condition.expression, a.expression,
                           std::move(subject)};
      return b;
    }
    if (a.origin == b.origin && IsFuture(a.origin)) {
      Expr combined = expr;
      combined.args = {condition.expression, a.expression, b.expression};
      a.expression = std::move(combined);
      return a;
    }
    Expr rebuilt = expr;
    rebuilt.args = {condition.expression, a.expression, b.expression};
    return {a.origin == b.origin ? a.origin : Origin::Request,
            std::move(rebuilt)};
  }
  Value result{Origin::Request, expr};
  if (expr.kind == Expr::Kind::Dict &&
      std::all_of(expr.args.begin(), expr.args.end(), [](const Expr &entry) {
        return entry.kind == Expr::Kind::None ||
               entry.kind == Expr::Kind::Boolean ||
               entry.kind == Expr::Kind::Integer ||
               entry.kind == Expr::Kind::String;
      }))
    result.literal_mapping = expr;
  return result;
}

} // namespace hrx::text::analysis::internal
