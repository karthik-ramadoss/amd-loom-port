// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::ContainsName;
using jinja::MakeBinary;
using jinja::MakeInteger;
using jinja::MakeUnary;

bool Analysis::SoleRaise(const std::vector<Node> &nodes) const {
  bool raised = false;
  for (const auto &n : nodes) {
    if (n.kind == Node::Kind::Text && IsFrameWhitespace(n.text))
      continue;
    if (raised || n.kind != Node::Kind::Output ||
        n.expression.kind != Expr::Kind::Call || n.expression.args.empty() ||
        n.expression.args[0].kind != Expr::Kind::Name ||
        n.expression.args[0].text != "raise_exception")
      return false;
    raised = true;
  }
  return raised;
}

void Analysis::MarkUnreachable(const std::vector<Node> &nodes, Path *path,
                               const Context &context) const {
  if (DirectTarget(context))
    for (const auto &node : nodes)
      path->unreachable.push_back({node.offset, node.end});
}

std::vector<Path> Analysis::Emit(const Expr &expression, Path path,
                                 const Context &context) {
  if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
      (expression.text == "+" || expression.text == "~")) {
    auto paths = Emit(expression.args[0], std::move(path), context);
    std::vector<Path> result;
    for (auto &p : paths) {
      auto next = Emit(expression.args[1], std::move(p), context);
      for (auto &item : next)
        result.push_back(std::move(item));
    }
    return result;
  }
  if (expression.kind == Expr::Kind::Conditional &&
      expression.args.size() == 3) {
    Value condition = Resolve(expression.args[0], path, context);
    if (condition.last_expression && !projection_mode_ && context.target &&
        !context.continued_user) {
      const auto &yes = expression.args[1], &no = expression.args[2];
      if (!context.loops.empty() &&
          context.loops.back().first == Origin::Messages &&
          yes.kind == Expr::Kind::String && no.kind == Expr::Kind::String &&
          (yes.text.empty() || no.text.empty())) {
        RecordLastCondition(expression.offset, *condition.last_expression);
      } else {
        completion_rewrite_diagnostics_[expression.offset] =
            "a401 completion cannot qualify a last-sensitive emitted expression";
      }
    }
    if (Truth(condition))
      return Emit(expression.args[*Truth(condition) ? 1 : 2], std::move(path),
                  context);
    {
      RecordRetentionChoice(expression.offset, condition);
      TextFormatPart choice;
      choice.capture = TextCapture::Choice;
      choice.predicate = condition.expression;
      choice.source = Range(expression);
      Path empty = path;
      empty.parts.clear();
      Path otherwise = empty;
      if (projection_mode_) {
        empty.guards.push_back(condition.expression);
        otherwise.guards.push_back(MakeUnary("not", condition.expression));
      }
      auto yes = Emit(expression.args[1], std::move(empty), context);
      auto no = Emit(expression.args[2], std::move(otherwise), context);
      if (yes.size() != 1 || no.size() != 1)
        Fail(
            expression.offset,
            "nested payload choices require distinct structural discriminators");
      else {
        choice.body = std::move(yes[0].parts);
        choice.otherwise = std::move(no[0].parts);
        if (yes[0].rejection)
          choice.body_error = *yes[0].rejection;
        if (no[0].rejection)
          choice.otherwise_error = *no[0].rejection;
        if (yes[0].rejection_statements)
          choice.body_error_statements = *yes[0].rejection_statements;
        if (no[0].rejection_statements)
          choice.otherwise_error_statements = *no[0].rejection_statements;
        Append(&path.parts, std::move(choice));
      }
      return {std::move(path)};
    }
  }
  if (expression.kind == Expr::Kind::Call && !expression.args.empty() &&
      expression.args[0].kind == Expr::Kind::Name) {
    const auto &name = expression.args[0].text;
    if (context.target && !projection_mode_ && !context.continued_user &&
        std::any_of(completion_prompt_prefixes_.begin(),
                    completion_prompt_prefixes_.end(),
                    [&](const TextPromptPrefix &prefix) {
                      return prefix.macro_call &&
                             prefix.capture_binding == name &&
                             prefix.expression_source.begin ==
                                 expression.offset &&
                             prefix.expression_source.end == expression.end;
                    })) {
      TextFormatPart part;
      part.capture = TextCapture::Expression;
      part.source = Range(expression);
      part.value_expression = expression;
      Append(&path.parts, std::move(part));
      return {std::move(path)};
    }
    if (name == "raise_exception") {
      if (projection_mode_) {
        Expr rejected = RepresentationWorld(Conjunction(path.guards), false);
        projection_rejection_rules_.push_back(rejected);
        if (std::any_of(path.guards.begin(), path.guards.end(),
                        [&](const Expr &guard) {
                          return NegativeMappingGuard(guard);
                        })) {
          // An explicit source mapping invariant supplies the missing
          // positive evidence; rejection of STRING alone does not.
          RecordMappingDemand(rejected, rejected);
        }
      }
      path.rejected = true;
      Expr failure = expression;
      for (size_t i = 1; i < failure.args.size(); ++i)
        failure.args[i] = Resolve(expression.args[i], path, context).expression;
      path.rejection = std::move(failure);
      return {std::move(path)};
    }
    if (const auto macro = macros_.find(name); macro != macros_.end()) {
      bool unresolved_namespace = false;
      if (RequestRecursiveCall(expression, path, context,
                               &unresolved_namespace)) {
        if (!RecordTargetRegion(context, expression.offset, true))
          return {};
        // Preserve original execution rather than expanding a private schema
        // into the future output grammar. The existing recipe/source slicing
        // owns this expression and its lexical declaration dependencies.
        TextFormatPart part;
        part.capture = TextCapture::Expression;
        part.source = Range(expression);
        part.value_expression = expression;
        for (size_t i = 1; i < expression.args.size(); ++i)
          part.value_expression.args[i] =
              Resolve(expression.args[i], path, context).expression;
        if (!projection_mode_)
          Append(&path.parts, std::move(part));
        if (!projection_mode_ && !continuation_mode_ &&
            context.source_output_owner &&
            completion_message_loops_.count(context.target_loop)) {
          recursive_target_outputs_[*context.source_output_owner] =
              context.target_loop;
          if (!recursive_history_guards_.count(context.target_loop))
            recursive_history_guards_[context.target_loop] =
                FreshCountName("__text_recursive_history");
        }
        Node execution;
        execution.kind = Node::Kind::Output;
        execution.expression = expression;
        Node retained;
        retained.body = {std::move(execution)};
        ForgetCaptureWrites(retained, &path);
        return {std::move(path)};
      }
      if (unresolved_namespace) {
        Fail(
            expression.offset,
            "recursive macro namespace capture has future source dependencies");
        return {};
      }
      if (!macro_stack_.insert(name).second) {
        Fail(expression.offset, "recursive macro format cannot be analyzed");
        return {};
      }
      const Node &definition = *macro->second;
      const auto prior_bindings = path.bindings;
      std::vector<std::optional<Value>> actuals(definition.parameters.size());
      Expr invocation = expression;
      size_t positional = 0;
      for (size_t argument = 1; argument < expression.args.size(); ++argument) {
        const auto parameter =
            NextMacroParameter(definition, expression, argument, positional);
        if (parameter >= actuals.size() || actuals[parameter]) {
          Fail(expression.offset,
               "invalid or duplicate macro argument in format analysis");
          macro_stack_.erase(name);
          return {};
        }

        // Every actual is resolved in the unchanged caller frame. Parameter
        // shadowing in this invocation cannot affect another actual.
        actuals[parameter] = Resolve(expression.args[argument], path, context);
        invocation.args[argument] = actuals[parameter]->expression;
      }
      // Free macro captures use the module frame, never a same-spelled
      // message-loop local. Actuals above were evaluated in the caller.
      path.bindings = path.module_bindings;
      for (size_t i = 0; i < definition.parameters.size(); ++i) {
        if (actuals[i])
          path.bindings[definition.parameters[i]] = *actuals[i];
        else {
          const size_t first_default =
              definition.parameters.size() - definition.defaults.size();
          if (i >= first_default)
            path.bindings[definition.parameters[i]] =
                Resolve(definition.defaults[i - first_default], path, context);
        }
      }
      const auto subject = definition.parameters.empty()
                               ? path.bindings.end()
                               : path.bindings.find(definition.parameters[0]);
      if (subject != path.bindings.end() &&
          subject->second.origin == Origin::ArgumentValue &&
          recursive_macros_.count(name) && !prior_bindings.count(name) &&
          !path.module_bindings.count("namespace") &&
          !macros_.count("namespace")) {
        std::map<std::string, bool> controls;
        for (size_t i = 1; i < definition.parameters.size(); ++i) {
          const auto value = path.bindings.find(definition.parameters[i]);
          if (value != path.bindings.end() && value->second.boolean)
            controls.emplace(definition.parameters[i], *value->second.boolean);
        }
        TextValueCodec codec;
        if (controls.size() + 1 == definition.parameters.size() &&
            ProveRecursiveArgumentCodec(definition, std::move(controls),
                                        &codec)) {
          path.bindings = prior_bindings;
          if (!projection_mode_) {
            TextFormatPart part;
            part.capture = TextCapture::ArgumentValue;
            part.source = Range(expression);
            part.value_expression = std::move(invocation);
            part.value_codec = std::move(codec);
            Append(&path.parts, std::move(part));
          }
          macro_stack_.erase(name);
          return {std::move(path)};
        }
      }
      if (!projection_mode_ && context.target && !context.continued_user &&
          expression.args.size() == 2 && subject != path.bindings.end() &&
          DirectSemantic(subject->second) &&
          (subject->second.origin == Origin::Content ||
           subject->second.origin == Origin::Reasoning) &&
          Domain(subject->second.origin, path) == 4 &&
          PrivateStringMacro(definition, prior_bindings,
                             path.module_bindings)) {
        // Native Jinja owns this private STRING transform. Preserve its call,
        // not a second interpretation of its loops or mutable local values.
        TextFormatPart part;
        part.capture = *Capture(subject->second.origin);
        part.source = Range(expression);
        part.value_expression = std::move(invocation);
        path.bindings = prior_bindings;
        Append(&path.parts, std::move(part));
        macro_stack_.erase(name);
        return {std::move(path)};
      }
      Context macro_context = context;
      macro_context.failing_loop.reset();
      macro_context.allow_statement_errors =
          context.allow_statement_errors &&
          PrivateStringMacro(definition, prior_bindings, path.module_bindings);
      auto result = Walk(definition.body, {std::move(path)}, macro_context);
      for (auto &item : result)
        item.bindings = prior_bindings;
      macro_stack_.erase(name);
      return result;
    }
  }
  Value value = Resolve(expression, path, context);
  if (value.expression.kind == Expr::Kind::Undefined)
    return {std::move(path)};
  if (value.last_expression && !projection_mode_ && context.target &&
      !context.continued_user)
    completion_rewrite_diagnostics_[expression.offset] =
        "a401 completion cannot qualify a last-sensitive emitted expression";
  if (projection_mode_) {
    // A type test or rejecting branch is not a STRING implementation. Only
    // an actual output of the arguments under a representation guard proves
    // that the source accepts the wire STRING without projection.
    if (value.origin == Origin::Arguments &&
        std::any_of(
            path.guards.begin(), path.guards.end(),
            [&](const Expr &guard) { return ArgumentTypeGuard(guard); }))
      ObserveProjection(1, path);
    return {std::move(path)};
  }
  if (!value.expansion.empty()) {
    for (auto part : value.expansion)
      Append(&path.parts, std::move(part));
  } else if (value.string) {
    Append(&path.parts, Literal(*value.string, Range(expression)));
  } else if (value.origin == Origin::FunctionName) {
    TextFormatPart part;
    part.capture = TextCapture::FunctionName;
    part.value_expression = value.expression;
    part.source = Range(expression);
    Append(&path.parts, std::move(part));
  } else if (auto capture = Capture(value.origin)) {
    TextFormatPart part;
    part.capture = *capture;
    part.value_expression = value.expression;
    part.source = Range(expression);
    Append(&path.parts, std::move(part));
  } else if (expression.kind == Expr::Kind::Filter &&
             !expression.args.empty()) {
    const auto start = path.parts.size();
    auto result = Emit(expression.args[0], std::move(path), context);
    for (auto &item : result) {
      Parts subject(item.parts.begin() + start, item.parts.end());
      const auto value = PatternExpression(subject);
      if (!value) {
        Fail(expression.offset,
             "filtered macro repetition has no bounded capture encoding");
        continue;
      }
      TextFormatPart transformed;
      transformed.capture = TextCapture::Expression;
      transformed.body = std::move(subject);
      transformed.value_expression = expression;
      transformed.value_expression.args[0] = *value;
      for (size_t i = 1; i < expression.args.size(); ++i)
        transformed.value_expression.args[i] =
            Resolve(expression.args[i], item, context).expression;
      transformed.source = Range(expression);
      item.parts.resize(start);
      Append(&item.parts, std::move(transformed));
    }
    return result;
  } else if (context.continued_user && Future(value.expression)) {
    // USER continuation renders forward, including scalar results derived
    // from its text. Body retains dependency provenance, not extra output.
    TextFormatPart part;
    part.capture = TextCapture::Expression;
    part.value_expression = value.expression;
    part.source = Range(expression);
    for (const auto &[name, capture] : predicate_bindings_)
      if (capture == TextCapture::Content &&
          ContainsName(value.expression, name)) {
        TextFormatPart input;
        input.capture = TextCapture::Content;
        input.value_expression = Name(name);
        input.source = Range(expression);
        part.body.push_back(std::move(input));
      }
    Append(&path.parts, std::move(part));
  } else if (!Future(value.expression)) {
    // Source-observable request text may precede a payload (for example a
    // first-turn system prefix). Keep it as an actual native expression;
    // it is not authorized as a finite stream/parser delimiter.
    TextFormatPart part;
    part.capture = TextCapture::Expression;
    part.value_expression = value.expression;
    part.source = Range(expression);
    Append(&path.parts, std::move(part));
  } else {
    Fail(expression.offset,
         "assistant framing contains an unclassified non-finite value");
  }
  return {std::move(path)};
}

void Analysis::ForgetCaptureWrites(const Node &capture, Path *path) {
  for (const auto &[field, unused] : definitions_) {
    const auto dot = field.find('.');
    if (dot == std::string::npos ||
        !namespace_roots_.count(field.substr(0, dot)))
      continue;
    Path probe = *path;
    if (!MacroBlockMayWrite(capture.body, field, &probe, {}))
      continue;
    Expr access;
    access.kind = Expr::Kind::GetAttr;
    access.text = field.substr(dot + 1);
    access.args = {Name(field.substr(0, dot))};
    Value runtime{Origin::Request, std::move(access)};
    path->bindings[field] = runtime;
    path->module_bindings[field] = std::move(runtime);
  }
}

bool Analysis::RecordTargetRegion(const Context &context, size_t offset,
                                  bool opaque_call) {
  if (projection_mode_ || continuation_mode_ || !context.target ||
      !completion_message_loops_.count(context.target_loop))
    return true;
  auto &own = opaque_call ? recursive_target_call_loops_
                          : recursive_target_namespace_writes_;
  const auto &other = opaque_call ? recursive_target_namespace_writes_
                                  : recursive_target_call_loops_;
  if (other.count(context.target_loop))
    return Fail(
        offset,
        "target namespace statements mixed with request recursion require single-region recipe retention");
  // Whole request-only wrappers execute natively, so their internal writes
  // never enter this symbolic statement walk. Separately expanded statements
  // cannot share their original region with an extracted opaque call yet.
  own.insert(context.target_loop);
  return true;
}

// A private list is useful only through its original literal joins. Prove
// ownership in the declaring lexical frame, including all reads and writes;
// same-spelled namespaces in other macros are unrelated.
bool Analysis::PrivateJoinedList(const Node &initial, std::string *field) {
  const auto &call = initial.expression;
  if (call.kind != Expr::Kind::Call || call.args.size() != 2 ||
      call.args[0].kind != Expr::Kind::Name ||
      call.args[0].text != "namespace" || call.keywords.size() != 2 ||
      call.keywords[1].empty() || call.args[1].kind != Expr::Kind::List ||
      !call.args[1].args.empty() || macros_.count("namespace"))
    return false;
  const std::vector<Node> *scope = &ast_.body;
  for (const auto &[name, macro] : macros_)
    if (macro->offset < initial.offset && initial.end < macro->end &&
        (scope == &ast_.body || macro->end - macro->offset <
                                    scope->back().end - scope->front().offset))
      scope = &macro->body;
  // Reuse the existing source-ordered mutation analysis: a constructor
  // appearing later or on only one branch cannot make an earlier write local.
  // Check callees independently too, so mutating a namespace parameter is
  // never mistaken for a pure element transformation.
  std::vector<std::pair<const std::vector<Node> *, const Node *>> bodies{
      {scope, nullptr}};
  std::set<std::string> seen;
  std::set<std::string> fields;
  for (size_t i = 0; i < bodies.size(); ++i) {
    jinja::VisitSyntax(
        *bodies[i].first,
        [&](const Node &n) {
          if ((n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture) &&
              n.text.find('.') != std::string::npos)
            fields.insert(n.text);
        },
        [&](const Expr &e) {
          if (e.kind == Expr::Kind::Call && !e.args.empty() &&
              e.args[0].kind == Expr::Kind::Name &&
              macros_.count(e.args[0].text) &&
              seen.insert(e.args[0].text).second) {
            const auto *macro = macros_.at(e.args[0].text);
            bodies.push_back({&macro->body, macro});
          }
        });
  }
  for (const auto &[body, macro] : bodies)
    for (const auto &written : fields) {
      Path state;
      if (macro)
        for (const auto &parameter : macro->parameters)
          state.bindings[parameter] = {Origin::Request, Name(parameter)};
      if (MacroBlockMayWrite(*body, written, &state, {}))
        return false;
    }
  *field = initial.text + "." + call.keywords[1];
  const Node *append = nullptr;
  std::set<size_t> allowed_reads;
  bool valid = true;
  size_t joins = 0;
  auto allow = [&](const Expr &e) {
    if (e.args.size() == 1 && e.args[0].kind == Expr::Kind::Name &&
        e.args[0].text == initial.text)
      allowed_reads.insert(e.args[0].offset);
    else
      valid = false;
  };
  jinja::VisitSyntax(
      *scope,
      [&](const Node &node) {
        if ((node.kind == Node::Kind::Set ||
             node.kind == Node::Kind::Capture) &&
            node.text == initial.text && node.offset != initial.offset)
          valid = false;
        if (node.kind == Node::Kind::Set && node.text == *field) {
          const auto &e = node.expression;
          if (append || e.kind != Expr::Kind::Binary || e.text != "+" ||
              e.args.size() != 2 || Access(e.args[0]) != *field ||
              e.args[1].kind != Expr::Kind::List ||
              e.args[1].args.size() != 1) {
            valid = false;
          } else {
            append = &node;
            allow(e.args[0]);
          }
        }
        if (node.kind == Node::Kind::For &&
            (node.text == initial.text ||
             node.text.find(initial.text + ",") == 0 ||
             node.text.find("," + initial.text) != std::string::npos))
          valid = false;
        if (node.kind == Node::Kind::Macro &&
            (node.text == initial.text ||
             std::find(node.parameters.begin(), node.parameters.end(),
                       initial.text) != node.parameters.end()))
          valid = false;
      },
      [&](const Expr &e) {
        if (e.kind == Expr::Kind::Filter && e.text == "join" &&
            e.args.size() == 2 && Access(e.args[0]) == *field &&
            e.args[1].kind == Expr::Kind::String) {
          allow(e.args[0]);
          ++joins;
        }
      });
  bool tail = false;
  jinja::VisitSyntax(
      *scope,
      [&](const Node &node) {
        if (node.kind == Node::Kind::For && node.otherwise.empty() &&
            !node.body.empty() && &node.body.back() == append)
          tail = true;
      },
      [&](const Expr &e) {
        if (e.kind == Expr::Kind::Name && e.text == initial.text &&
            !allowed_reads.count(e.offset))
          valid = false;
      });
  return valid && tail && joins;
}

// Lower just a private, adjacent first-item separator to loop.first. Treating
// its namespace field as request data would discard commas from the recipe.
std::vector<Node> Analysis::ArgumentSeparator(const std::vector<Node> &siblings,
                                              size_t index,
                                              const Path &path) const {
  if (!index || path.bindings.count("namespace") || macros_.count("namespace"))
    return {};
  const auto &initial = siblings[index - 1], &loop = siblings[index];
  const auto &e = initial.expression;
  if (initial.kind != Node::Kind::Set ||
      initial.text.find('.') != std::string::npos ||
      path.module_bindings.count(initial.text) || e.kind != Expr::Kind::Call ||
      e.args.size() != 2 || e.args[0].kind != Expr::Kind::Name ||
      e.args[0].text != "namespace" || e.args[1].kind != Expr::Kind::Boolean ||
      e.keywords.size() != 2 || e.keywords[1].empty() || loop.body.size() < 3 ||
      !loop.otherwise.empty())
    return {};
  const auto field = initial.text + '.' + e.keywords[1];
  const auto &guard = loop.body[0], &update = loop.body[1];
  const Expr *condition = &guard.expression;
  const bool negate = condition->kind == Expr::Kind::Unary &&
                      condition->text == "not" && condition->args.size() == 1;
  if (negate)
    condition = &condition->args[0];
  const bool value = e.args[1].text == "true";
  if (guard.kind != Node::Kind::If || Access(*condition) != field ||
      value != negate || !guard.otherwise.empty() || guard.body.size() != 1 ||
      update.kind != Node::Kind::Set || update.text != field ||
      update.expression.kind != Expr::Kind::Boolean ||
      (update.expression.text == "true") == value)
    return {};
  const auto &comma = guard.body[0];
  if (!((comma.kind == Node::Kind::Text && comma.text == ",") ||
        (comma.kind == Node::Kind::Output &&
         comma.expression.kind == Expr::Kind::String &&
         comma.expression.text == ",")))
    return {};
  const auto split = loop.text.find(',');
  if (loop.text.substr(0, split) == initial.text ||
      (split != std::string::npos &&
       loop.text.substr(split + 1) == initial.text))
    return {};
  // Require a source-unique local, not merely an unused following sibling.
  // In particular, an If does not isolate a namespace from its continuation.
  // Unrelated same-spelled locals conservatively disable this normalization.
  if (condition->args.empty() || condition->args[0].kind != Expr::Kind::Name ||
      condition->args[0].text != initial.text)
    return {};
  bool owned = true;
  const Expr *read = &condition->args[0];
  jinja::VisitSyntax(
      ast_.body,
      [&](const Node &node) {
        if (&node == &initial || &node == &update)
          return;
        if ((node.kind == Node::Kind::Set || node.kind == Node::Kind::Macro) &&
            (node.text == initial.text ||
             node.text.rfind(initial.text + '.', 0) == 0))
          owned = false;
        if (node.kind == Node::Kind::Macro &&
            std::find(node.parameters.begin(), node.parameters.end(),
                      initial.text) != node.parameters.end())
          owned = false;
        if (node.kind == Node::Kind::For) {
          size_t begin = 0;
          do {
            const auto end = node.text.find(',', begin);
            if (node.text.substr(begin, end == std::string::npos
                                            ? end
                                            : end - begin) == initial.text)
              owned = false;
            if (end == std::string::npos)
              break;
            begin = end + 1;
          } while (true);
        }
      },
      [&](const Expr &e) {
        if (e.kind == Expr::Kind::Name && e.text == initial.text && &e != read)
          owned = false;
      });
  if (!owned)
    return {};
  auto body = loop.body;
  body[0].expression =
      MakeUnary("not", jinja::MakeMember(Name("loop"), "first"));
  body.erase(body.begin() + 1);
  return body;
}

// Buffered captures and ordinary For locals cannot add outer bytes or
// escape their lexical scope. The renderer still runs the original loop.
bool Analysis::SilentLocalLoop(const Node &loop, const Path &path) const {
  const auto &iterator = loop.expression;
  const auto positional = [](const Expr &call) {
    return std::none_of(call.keywords.begin(), call.keywords.end(),
                        [](const auto &key) { return !key.empty(); });
  };
  const bool range =
      iterator.kind == Expr::Kind::Call && iterator.args.size() == 3 &&
      iterator.args[0].kind == Expr::Kind::Name &&
      iterator.args[0].text == "range" && !path.bindings.count("range") &&
      !macros_.count("range") && positional(iterator);
  const auto binding = iterator.kind == Expr::Kind::Name
                           ? path.bindings.find(iterator.text)
                           : path.bindings.end();
  const auto &sequence =
      binding == path.bindings.end() ? iterator : binding->second.expression;
  const bool split = !loop.predicate && sequence.kind == Expr::Kind::Call &&
                     sequence.args.size() == 2 && positional(sequence) &&
                     sequence.args[0].kind == Expr::Kind::GetAttr &&
                     sequence.args[0].text == "split" &&
                     sequence.args[1].kind == Expr::Kind::String &&
                     !sequence.args[1].text.empty();
  if (!loop.otherwise.empty() || (!range && !split))
    return false;
  bool local = true, buffered = false;
  jinja::VisitSyntax(
      std::vector<Node>{loop},
      [&](const Node &node) {
        buffered |= node.kind == Node::Kind::Capture;
        if (split && node.offset != loop.offset &&
            node.kind != Node::Kind::If && node.kind != Node::Kind::Set &&
            node.kind != Node::Kind::Text)
          local = false;
        if ((node.kind == Node::Kind::Set &&
             node.text.find('.') != std::string::npos) ||
            node.kind == Node::Kind::Macro)
          local = false;
      },
      [&](const Expr &expression) {
        if (expression.kind != Expr::Kind::Call)
          return;
        if (expression.args.empty()) {
          local = false;
          return;
        }
        const auto &callee = expression.args[0];
        if (callee.kind == Expr::Kind::Name) {
          if ((callee.text != "range" && callee.text != "raise_exception") ||
              macros_.count(callee.text) || path.bindings.count(callee.text))
            local = false;
        } else if (callee.kind != Expr::Kind::GetAttr ||
                   (callee.text != "items" && callee.text != "split" &&
                    callee.text != "strip" && callee.text != "lstrip" &&
                    callee.text != "rstrip")) {
          local = false;
        }
      });
  auto visible = [&](auto &&self, const std::vector<Node> &nodes) -> bool {
    for (const auto &node : nodes) {
      if (node.kind == Node::Kind::Capture)
        continue;
      if (node.kind == Node::Kind::Output ||
          (node.kind == Node::Kind::Text && !node.text.empty()) ||
          self(self, node.body) || self(self, node.otherwise))
        return true;
    }
    return false;
  };
  return local && (split || buffered) && !visible(visible, loop.body);
}

std::vector<Path> Analysis::Walk(const std::vector<Node> &nodes,
                                 std::vector<Path> paths,
                                 const Context &context) {
  for (const auto &node : nodes) {
    current_statement_ = node.offset;
    std::vector<Path> next;
    for (auto &path : paths) {
      if (expansion_exhausted_ ||
          !CheckExpansion(SpendExpansion(path.parts), node.offset))
        return {};
      if (path.rejected) {
        next.push_back(std::move(path));
        continue;
      }
      if (node.kind == Node::Kind::Text) {
        if (!projection_mode_)
          Append(&path.parts, Literal(node.text, {node.offset, node.end}));
        next.push_back(std::move(path));
      } else if (node.kind == Node::Kind::Output) {
        const size_t prior_parts = path.parts.size();
        Context emission = context;
        if (emission.target && !emission.source_output_owner)
          emission.source_output_owner = node.offset;
        auto emitted = Emit(node.expression, std::move(path), emission);
        for (auto &item : emitted) {
          if (!projection_mode_ && context.target && !context.continued_user &&
              !item.rejected && item.parts.size() >= prior_parts) {
            const Parts added(item.parts.begin() + prior_parts,
                              item.parts.end());
            if (HasCapture(added, TextCapture::Reasoning))
              completion_reasoning_outputs_.insert(node.offset);
          }
          next.push_back(std::move(item));
        }
      } else if (node.kind == Node::Kind::Capture) {
        TargetFieldWrite(node, &path, context, true);
        if (!context.namespace_effects && RequestCapture(node, path, context)) {
          opaque_request_captures_.insert(node.offset);
          ForgetCaptureWrites(node, &path);
          Value value{Origin::Request,
                      Name(node.text, {node.offset, node.end})};
          value.defined = true;
          value.string_result = true;
          path.bindings[node.text] = std::move(value);
          next.push_back(std::move(path));
          continue;
        }
        Path captured = path;
        captured.parts.clear();
        Context capture_context = context;
        capture_context.failing_loop.reset();
        capture_context.allow_statement_errors = false;
        auto bodies = Walk(node.body, {std::move(captured)}, capture_context);
        if (bodies.size() != 1) {
          Fail(node.offset, "capture did not form one buffered value");
          continue;
        }
        auto &body = bodies.front();
        std::vector<const Expr *> recursive_effects;
        for (const auto &part : body.parts)
          RecursiveEffects(part, &recursive_effects);
        if (context.target && !recursive_effects.empty()) {
          Fail(
              node.offset,
              "target-local recursive capture requires single-region recipe retention");
          continue;
        }
        if (body.rejected) {
          path.rejected = true;
          path.rejection = body.rejection;
          path.rejection_statements = body.rejection_statements;
        }
        // Ordinary capture locals do not escape. Existing namespace fields
        // remain effects, just as in renderer lowering and retained prelude.
        RetainNamespaceEffects(body, &path);
        for (const auto &[name, value] : body.bindings)
          if (name.find('.') != std::string::npos)
            path.bindings[name] = value;
        Value value{Origin::Request, Name(node.text, {node.offset, node.end})};
        value.expansion = std::move(body.parts);
        value.defined = true;
        value.string_result = true;
        std::string literal;
        if (LiteralText(value.expansion, &literal)) {
          value.string = literal;
          value.truth = !literal.empty();
        }
        path.bindings[node.text] = std::move(value);
        next.push_back(std::move(path));
      } else if (node.kind == Node::Kind::Set) {
        TargetFieldWrite(node, &path, context);
        if (DirectTarget(context) && node.text.find('.') == std::string::npos &&
            std::any_of(path.namespace_effects.begin(),
                        path.namespace_effects.end(), [&](const auto &field) {
                          const auto *constructor =
                              NamespaceConstructor(field.first.first);
                          return field.second.target_write && constructor &&
                                 constructor->text == node.text;
                        })) {
          Fail(node.offset,
               "current namespace binding is rebound after literal reset");
          continue;
        }
        if (node.text.find('.') != std::string::npos &&
            !RecordTargetRegion(context, node.offset, false))
          continue;
        if (context.target && node.text.find('.') == std::string::npos) {
          std::vector<const Expr *> calls;
          GatherCalls(node.expression, &calls);
          if (std::any_of(calls.begin(), calls.end(), [&](const auto *call) {
                return recursive_macros_.count(call->args[0].text);
              })) {
            const auto value = Resolve(node.expression, path, context);
            calls.clear();
            GatherCalls(value.expression, &calls);
            if (std::any_of(calls.begin(), calls.end(), [&](const auto *call) {
                  return recursive_macros_.count(call->args[0].text);
                })) {
              Fail(
                  node.offset,
                  "target-local recursive assignment requires single-region recipe retention");
              continue;
            }
          }
        }
        std::string joined_field;
        const auto &initial = node.expression;
        const bool list_namespace = context.target && !projection_mode_ &&
                                    initial.kind == Expr::Kind::Call &&
                                    initial.args.size() == 2 &&
                                    initial.args[0].kind == Expr::Kind::Name &&
                                    initial.args[0].text == "namespace" &&
                                    initial.args[1].kind == Expr::Kind::List &&
                                    initial.args[1].args.empty();
        const bool private_list = context.target && !projection_mode_ &&
                                  !context.continued_user &&
                                  !context.namespace_effects &&
                                  PrivateJoinedList(node, &joined_field);
        if (!Relevant(node.text, analysis_needed_) && !list_namespace) {
          if (projection_mode_)
            Resolve(node.expression, path, context);
          path.bindings[node.text] = {Origin::Request, Name(node.text)};
          next.push_back(std::move(path));
          continue;
        }
        auto appended = AppendedMessageList(node, path, context);
        Value value = appended ? std::move(*appended)
                               : Resolve(node.expression, path, context);
        if (node.text == "loop")
          value.loop_owner.reset();
        if (value.last_expression && node.text.find('.') != std::string::npos &&
            !projection_mode_ && context.target && !context.continued_user)
          completion_rewrite_diagnostics_[node.offset] =
              "a401 completion cannot qualify a last-sensitive namespace write";
        if (node.expression.kind == Expr::Kind::Call &&
            !node.expression.args.empty() &&
            node.expression.args[0].kind == Expr::Kind::Name &&
            node.expression.args[0].text == "namespace") {
          value.expression = Name(node.text, {node.offset, node.end});
          value.namespace_identity = node.offset;
        }
        if (SnapshotNamespace(node, &path, context))
          value.literal_namespace = &node;
        if (projection_mode_ && node.expression.kind == Expr::Kind::Call &&
            !node.expression.args.empty() &&
            node.expression.args[0].kind == Expr::Kind::Name &&
            macros_.count(node.expression.args[0].text)) {
          auto projections = Emit(node.expression, std::move(path), context);
          for (auto &projection : projections) {
            projection.bindings[node.text] = value;
            next.push_back(std::move(projection));
          }
          continue;
        }
        if (context.namespace_effects &&
            node.text.find('.') != std::string::npos) {
          const auto dot = node.text.find('.');
          auto root = Resolve(Name(node.text.substr(0, dot)), path, context);
          if (!root.namespace_identity) {
            Fail(node.offset,
                 "silent history scan has an unresolved namespace target");
            continue;
          }
          const auto field = node.text.substr(dot + 1);
          const auto key = std::make_pair(*root.namespace_identity, field);
          auto found = path.namespace_effects.find(key);
          if (found == path.namespace_effects.end()) {
            Value previous{Origin::Request,
                           jinja::MakeMember(root.expression, field.c_str())};
            path.namespace_effects[key] = {std::move(value),
                                           std::move(previous)};
          } else
            found->second.value = std::move(value);
        } else if (node.text.find('.') == std::string::npos)
          path.bindings[node.text] = std::move(value);
        if (private_list) {
          Value list{Origin::Unknown, node.expression.args[1]};
          list.joined_list = true;
          list.list_owner = node.offset;
          path.bindings[joined_field] = std::move(list);
        }
        next.push_back(std::move(path));
      } else if (node.kind == Node::Kind::If) {
        const auto &guard = node.expression;
        if (DirectTarget(context) && guard.kind == Expr::Kind::Binary &&
            guard.text == ">" && guard.args.size() == 2 &&
            Access(guard.args[0]) == "loop.index0" &&
            IntegerIs(guard.args[1], 0) && node.body.size() == 1 &&
            node.otherwise.empty() && node.body[0].kind == Node::Kind::For &&
            RetainPreviousRole(node.body[0], &path, context)) {
          next.push_back(std::move(path));
          continue;
        }
        Value condition = Resolve(node.expression, path, context);
        std::optional<Expr> length_failure;
        if (!projection_mode_ && context.target && !context.continued_user) {
          if (const auto null_test =
                  UnreachablePositiveLength(condition.expression, path)) {
            if (Domain(Origin::Content, path) & 2u) {
              length_failure = std::move(condition.expression);
              condition.expression = *null_test;
            } else {
              condition.truth = false;
            }
          }
        }
        const bool record_choice = context.target && !projection_mode_ &&
                                   !context.continued_user &&
                                   Future(condition.expression);
        if (!Truth(condition) && record_choice)
          condition.truth = RecordCondition(condition.expression, path);
        if (condition.last_expression && !projection_mode_ && context.target &&
            !context.continued_user && !context.loops.empty() &&
            context.loops.back().first == Origin::Messages) {
          RecordLastCondition(node.offset, *condition.last_expression);
        }
        if (length_failure && Truth(condition) == true) {
          path.rejected = true;
          path.rejection = std::move(*length_failure);
          next.push_back(std::move(path));
          continue;
        }
        if (Truth(condition)) {
          MarkUnreachable(*Truth(condition) ? node.otherwise : node.body, &path,
                          context);
          const auto prior_parts = path.parts.size();
          auto branch = Walk(*Truth(condition) ? node.body : node.otherwise,
                             {std::move(path)}, context);
          const auto mark_string = [&](auto &&self,
                                       TextFormatPart &part) -> void {
            if (part.capture == TextCapture::Arguments)
              part.explicit_argument_string = true;
            for (auto &child : part.body)
              self(self, child);
            for (auto &child : part.otherwise)
              self(self, child);
          };
          for (auto &item : branch) {
            if (condition.explicit_argument_string)
              for (size_t i = prior_parts; i < item.parts.size(); ++i)
                mark_string(mark_string, item.parts[i]);
            next.push_back(std::move(item));
          }
        } else {
          // Future value predicates are parser choices, not request routes.
          Path yes_path = path, no_path = path;
          MarkUnreachable(node.otherwise, &yes_path, context);
          MarkUnreachable(node.body, &no_path, context);
          yes_path.parts.clear();
          no_path.parts.clear();
          if (Future(condition.expression)) {
            Narrow(condition.expression, true, &yes_path);
            Narrow(condition.expression, false, &no_path);
            if (record_choice) {
              yes_path.future_conditions.emplace_back(condition.expression,
                                                      true);
              no_path.future_conditions.emplace_back(condition.expression,
                                                     false);
            }
          } else if (projection_mode_) {
            yes_path.guards.push_back(condition.expression);
            no_path.guards.push_back(MakeUnary("not", condition.expression));
          }
          const auto arm_context = [&](const std::vector<Node> &arm) {
            Context result = context;
            if (Future(condition.expression))
              result.field_scope = Context::FieldScope::Future;
            else if (result.field_scope == Context::FieldScope::Direct)
              result.field_scope = Context::FieldScope::Request;
            result.failing_loop.reset();
            if (context.allow_statement_errors && !projection_mode_ &&
                Future(condition.expression)) {
              const auto first_effect = std::find_if(
                  arm.begin(), arm.end(), [&](const Node &statement) {
                    if (statement.kind == Node::Kind::Text)
                      return !statement.text.empty();
                    if (statement.kind != Node::Kind::Set)
                      return true;
                    if (statement.text.find('.') == std::string::npos &&
                        LiteralNamespace(statement, path))
                      return false;
                    const auto kind = statement.expression.kind;
                    if (kind != Expr::Kind::String &&
                        kind != Expr::Kind::None &&
                        kind != Expr::Kind::Boolean &&
                        kind != Expr::Kind::Integer)
                      return true;
                    const auto dot = statement.text.find('.');
                    if (dot == std::string::npos)
                      return false;
                    const auto root =
                        path.bindings.find(statement.text.substr(0, dot));
                    return root == path.bindings.end() ||
                           !root->second.namespace_identity ||
                           statement.text.find('.', dot + 1) !=
                               std::string::npos;
                  });
              if (first_effect != arm.end() &&
                  first_effect->kind == Node::Kind::For &&
                  !first_effect->predicate)
                result.failing_loop = first_effect->offset;
            }
            return result;
          };
          std::vector<Path> yes;
          if (length_failure) {
            yes_path.rejected = true;
            yes_path.rejection = std::move(*length_failure);
            yes.push_back(std::move(yes_path));
          } else {
            yes =
                Walk(node.body, {std::move(yes_path)}, arm_context(node.body));
          }
          auto no = Walk(node.otherwise, {std::move(no_path)},
                         arm_context(node.otherwise));
          if (yes.size() == 1 && no.size() == 1) {
            RecordRetentionChoice(node.offset, condition);
            TextFormatPart choice;
            choice.capture = TextCapture::Choice;
            choice.predicate = condition.expression;
            choice.source = {node.offset, node.end};
            choice.body = std::move(yes[0].parts);
            choice.otherwise = std::move(no[0].parts);
            if (yes[0].rejection)
              choice.body_error = *yes[0].rejection;
            if (no[0].rejection)
              choice.otherwise_error = *no[0].rejection;
            if (yes[0].rejection_statements)
              choice.body_error_statements = *yes[0].rejection_statements;
            if (no[0].rejection_statements)
              choice.otherwise_error_statements = *no[0].rejection_statements;
            // A guarded phi preserves definitions without enumerating the
            // product of unrelated request/representation decisions.
            if (yes[0].rejected != no[0].rejected) {
              // The choice retains the source error. Only the arm that can
              // reach the continuation contributes its local definitions.
              const auto &surviving = yes[0].rejected ? no[0] : yes[0];
              path.bindings = surviving.bindings;
              path.namespace_effects = surviving.namespace_effects;
            } else {
              JoinBindings(condition.expression, yes[0].bindings,
                           no[0].bindings, &path.bindings, false, node.offset);
              JoinNamespaceEffects(condition.expression, yes[0], no[0], &path);
            }
            path.unreachable.clear();
            for (const auto &range : yes[0].unreachable)
              for (const auto &other : no[0].unreachable) {
                const auto begin = std::max(range.begin, other.begin);
                const auto end = std::min(range.end, other.end);
                if (begin < end)
                  path.unreachable.push_back({begin, end});
              }
            path.adaptation.arguments_need_mapping |=
                yes[0].adaptation.arguments_need_mapping ||
                no[0].adaptation.arguments_need_mapping;
            path.adaptation.arguments_observe_string |=
                yes[0].adaptation.arguments_observe_string ||
                no[0].adaptation.arguments_observe_string;
            path.adaptation.content_observes_representation |=
                yes[0].adaptation.content_observes_representation ||
                no[0].adaptation.content_observes_representation;
            if (!choice.body.empty() || !choice.otherwise.empty() ||
                choice.HasBodyError() || choice.HasOtherwiseError())
              Append(&path.parts, std::move(choice));
            next.push_back(std::move(path));
          } else {
            Fail(
                node.offset,
                "control-flow branch did not form one guarded definition join");
          }
        }
      } else if (node.kind == Node::Kind::For) {
        if (context.target && !projection_mode_ && !context.continued_user &&
            SilentLocalLoop(node, path)) {
          next.push_back(std::move(path));
          continue;
        }
        if (node.predicate) {
          Fail(node.predicate->offset,
               "filtered repetition is unsupported in output format analysis");
          continue;
        }
        if (EmptyTargetTail(node.expression, path, context)) {
          MarkUnreachable(node.body, &path, context);
          auto empty = Walk(node.otherwise, {std::move(path)}, context);
          for (auto &item : empty)
            next.push_back(std::move(item));
          continue;
        }
        Context iteration_context = context;
        if (node.text.find(',') != std::string::npos)
          iteration_context.argument_iteration = &node.expression;
        Value sequence = Resolve(node.expression, path, iteration_context);
        const auto &range = sequence.expression;
        if (context.target && !projection_mode_ && !context.continued_user &&
            range.kind == Expr::Kind::Call && range.args.size() == 3 &&
            range.args[0].kind == Expr::Kind::Name &&
            range.args[0].text == "range" && !path.bindings.count("range") &&
            !macros_.count("range") &&
            std::none_of(range.keywords.begin(), range.keywords.end(),
                         [](const auto &key) { return !key.empty(); }) &&
            CountComparison("==", range.args[1], range.args[2]) == true) {
          // Equal, source-count-only bounds cannot iterate or have effects.
          // In particular, nothing follows the current final assistant.
          MarkUnreachable(node.body, &path, context);
          auto empty = Walk(node.otherwise, {std::move(path)}, context);
          for (auto &item : empty)
            next.push_back(std::move(item));
          continue;
        }
        if (context.allow_statement_errors && !projection_mode_ &&
            context.failing_loop == node.offset && DirectSemantic(sequence) &&
            Domain(sequence.origin, path) == 2) {
          Node failure = node;
          failure.expression = sequence.expression;
          failure.body.clear();
          failure.otherwise.clear();
          path.rejected = true;
          path.rejection_statements = Template{{std::move(failure)}};
          next.push_back(std::move(path));
          continue;
        }
        if (projection_mode_ && (sequence.origin == Origin::Arguments ||
                                 sequence.origin == Origin::ArgumentItems ||
                                 sequence.origin == Origin::ArgumentKeys)) {
          ObserveProjection(0, path);
          next.push_back(std::move(path));
          continue;
        }
        if (projection_mode_ && (sequence.origin == Origin::Content ||
                                 sequence.origin == Origin::Reasoning)) {
          ObserveProjection(2, path);
          next.push_back(std::move(path));
          continue;
        }
        if (projection_mode_ && sequence.origin != Origin::Calls) {
          // This pass selects projection of the explicit current call. Tool
          // definitions/content-reference serialization is original source
          // history work, not another native call-arguments projection.
          next.push_back(std::move(path));
          continue;
        }
        if (RetainPreviousRole(node, &path, context)) {
          next.push_back(std::move(path));
          continue;
        }
        const auto latch = sequence.origin == Origin::Calls
                               ? FindCallLatch(node, path, context)
                               : std::nullopt;
        InvalidateNestedFields(node.body, &path, context);
        InvalidateNestedFields(node.otherwise, &path, context);
        Context nested = context;
        nested.failing_loop.reset();
        nested.allow_statement_errors = false;
        nested.loops.push_back({sequence.origin, sequence.expression});
        Path repeated = path;
        repeated.parts.clear();
        repeated.bindings["loop"] = {Origin::Loop, Name("loop")};
        repeated.bindings["loop"].loop_owner = node.offset;
        TextCapture repeat = TextCapture::RepeatArguments;
        if (sequence.origin == Origin::Calls) {
          repeated.bindings[node.text] =
              Semantic(Origin::Call, node.expression);
          repeated.bindings[node.text].generated_record =
              sequence.generated_record && DirectSemantic(sequence);
          if (projection_mode_) {
            Expr present;
            present.kind = Expr::Kind::Test;
            present.text = "defined";
            present.args.push_back(Name(worker_call_));
            repeated.guards.push_back(std::move(present));
          }
          repeat = TextCapture::RepeatCalls;
        } else if (sequence.origin == Origin::Arguments ||
                   sequence.origin == Origin::ArgumentKeys) {
          ObserveProjection(0, path);
          repeated.bindings[node.text] =
              Semantic(Origin::ArgumentKey, node.expression);
        } else if (sequence.origin == Origin::ArgumentItems &&
                   node.text.find(',') != std::string::npos) {
          const auto comma = node.text.find(',');
          repeated.bindings[node.text.substr(0, comma)] =
              Semantic(Origin::ArgumentKey, node.expression);
          repeated.bindings[node.text.substr(comma + 1)] =
              Semantic(Origin::ArgumentValue, node.expression);
        } else {
          const bool in_call = std::any_of(
              context.loops.begin(), context.loops.end(),
              [](const auto &loop) { return loop.first == Origin::Calls; });
          Fail(node.offset,
               in_call && sequence.origin == Origin::Request
                   ? "assistant call contains an unsupported repeated semantic "
                     "sequence over request data"
                   : "assistant body contains an unsupported repeated semantic "
                     "sequence");
          continue;
        }
        const auto separated =
            sequence.origin == Origin::ArgumentItems
                ? ArgumentSeparator(nodes, &node - nodes.data(), path)
                : std::vector<Node>{};
        std::vector<Node> accumulated;
        std::string list_field;
        if (!node.body.empty()) {
          const auto &tail = node.body.back();
          const auto found = path.bindings.find(tail.text);
          if (tail.kind == Node::Kind::Set && found != path.bindings.end() &&
              found->second.joined_list &&
              tail.expression.kind == Expr::Kind::Binary &&
              tail.expression.args.size() == 2 &&
              tail.expression.args[1].kind == Expr::Kind::List &&
              tail.expression.args[1].args.size() == 1) {
            bool emits = false;
            for (size_t i = 0; i + 1 < node.body.size(); ++i)
              jinja::VisitSyntax(
                  std::vector<Node>{node.body[i]},
                  [&](const Node &n) {
                    if (n.kind == Node::Kind::Text && !n.text.empty())
                      emits = true;
                    if (n.kind == Node::Kind::Output &&
                        !Raises(std::vector<Node>{n}))
                      emits = true;
                  },
                  [](const Expr &) {});
            if (emits) {
              Fail(node.offset,
                   "private list accumulation has separate loop output");
              continue;
            }
            list_field = tail.text;
            accumulated = node.body;
            accumulated.back().kind = Node::Kind::Output;
            accumulated.back().expression = tail.expression.args[1].args[0];
            accumulated.back().text.clear();
          }
        }
        const auto &body_nodes = !accumulated.empty() ? accumulated
                                 : !separated.empty() ? separated
                                                      : node.body;
        if (latch) {
          auto settled = repeated;
          const auto literal = Constant(latch->settled, node.expression);
          auto &stable = settled.namespace_effects[latch->field];
          stable = {literal, literal};
          auto initial = literal;
          initial.boolean.reset();
          initial.truth.reset();
          initial.expression =
              Semantic(Origin::RepeatFirst, node.expression).expression;
          if (latch->settled)
            initial.expression =
                MakeUnary("not", std::move(initial.expression));
          repeated.namespace_effects[latch->field] = {initial, initial};
          auto first = Walk(body_nodes, {std::move(repeated)}, nested);
          auto later = Walk(body_nodes, {std::move(settled)}, nested);
          if (first.size() != 1 || later.size() != 1 || first[0].rejected ||
              later[0].rejected) {
            Fail(node.offset, "boolean call latch has an unsupported body");
            continue;
          }
          const auto repeat_calls = [&](Parts parts) {
            TextFormatPart part;
            part.capture = TextCapture::RepeatCalls;
            part.direct_call_repetition = DirectSemantic(sequence);
            part.body = std::move(parts);
            part.source = {node.offset, node.end};
            return part;
          };
          TextFormatPart route;
          route.capture = TextCapture::Choice;
          route.predicate = latch->settled ? latch->history
                                           : MakeUnary("not", latch->history);
          route.body = {repeat_calls(std::move(later[0].parts))};
          route.otherwise = {repeat_calls(std::move(first[0].parts))};
          route.source = {node.offset, node.end};
          Append(&path.parts, std::move(route));
          next.push_back(std::move(path));
          continue;
        }
        auto bodies = Walk(body_nodes, {std::move(repeated)}, nested);
        std::optional<Path> rejected_body;
        bool accepted_body = false;
        for (auto &body : bodies) {
          if (body.rejected) {
            if (!rejected_body)
              rejected_body = std::move(body);
            continue;
          }
          accepted_body = true;
          Path result = path;
          // Projection observations inside the simulated current-call body
          // already retain their source guards. Loop-local conditions must
          // not constrain statements following the original loop.
          if (!projection_mode_)
            result.guards = body.guards;
          result.adaptation = body.adaptation;
          TextFormatPart part;
          part.capture = repeat;
          part.direct_call_repetition =
              repeat == TextCapture::RepeatCalls && DirectSemantic(sequence);
          if (sequence.origin == Origin::ArgumentItems)
            part.value_expression = sequence.expression;
          part.body = std::move(body.parts);
          part.source = {node.offset, node.end};
          if (list_field.empty()) {
            Append(&result.parts, std::move(part));
          } else {
            auto &list = result.bindings.at(list_field);
            if (!list.expansion.empty()) {
              Fail(node.offset, "private list is accumulated more than once");
              continue;
            }
            list.expansion = {std::move(part)};
          }
          next.push_back(std::move(result));
        }
        if (!accepted_body && rejected_body) {
          Path rejected = path;
          const bool partial_tool =
              HasCapture(rejected_body->parts, TextCapture::FunctionName) ||
              HasCapture(rejected_body->parts, TextCapture::Arguments);
          if (partial_tool) {
            TextFormatPart part;
            part.capture = repeat;
            part.direct_call_repetition =
                repeat == TextCapture::RepeatCalls && DirectSemantic(sequence);
            if (sequence.origin == Origin::ArgumentItems)
              part.value_expression = sequence.expression;
            part.body = std::move(rejected_body->parts);
            part.source = {node.offset, node.end};
            Append(&rejected.parts, std::move(part));
          }
          rejected.rejected = true;
          rejected.rejection = std::move(rejected_body->rejection);
          rejected.rejection_statements =
              std::move(rejected_body->rejection_statements);
          rejected.guards = std::move(rejected_body->guards);
          rejected.adaptation = std::move(rejected_body->adaptation);
          next.push_back(std::move(rejected));
        }
      } else if (node.kind == Node::Kind::Generation) {
        auto children = Walk(node.body, {std::move(path)}, context);
        for (auto &item : children)
          next.push_back(std::move(item));
      } else {
        next.push_back(std::move(path));
      }
    }
    paths = std::move(next);
    if (failed_)
      return {};
  }
  return paths;
}

std::optional<size_t>
Analysis::LiteralLoopGenerationTail(const std::vector<Node> &body) const {
  // A literal last-iteration prompt opens a new assistant turn. Keep it
  // separate from the preceding message's closing frame during analysis.
  size_t ending = body.size();
  while (ending && body[ending - 1].kind == Node::Kind::Text &&
         IsFrameWhitespace(body[ending - 1].text))
    --ending;
  if (!ending)
    return std::nullopt;
  const auto &node = body[ending - 1];
  const auto &condition = node.expression;
  if (node.kind != Node::Kind::If || !node.otherwise.empty() ||
      !IsBinary(condition, "and") || Access(condition.args[0]) != "loop.last" ||
      condition.args[1].kind != Expr::Kind::Name ||
      condition.args[1].text != "add_generation_prompt" ||
      !std::all_of(node.body.begin(), node.body.end(), [](const Node &n) {
        return n.kind == Node::Kind::Text ||
               (n.kind == Node::Kind::Output &&
                n.expression.kind == Expr::Kind::String);
      }))
    return std::nullopt;
  bool stable = true;
  jinja::VisitSyntax(
      body,
      [&](const Node &n) {
        if ((n.kind == Node::Kind::Set || n.kind == Node::Kind::Capture ||
             n.kind == Node::Kind::For) &&
            n.text == "add_generation_prompt")
          stable = false;
      },
      [](const Expr &) {});
  return stable ? std::optional<size_t>(ending - 1) : std::nullopt;
}

std::vector<Path> Analysis::ScanTop(const std::vector<Node> &nodes,
                                    std::vector<Path> paths) {
  for (const auto &node : nodes) {
    if (expansion_exhausted_)
      return {};
    if (tool_result_reorder_scans_.count(node.offset)) {
      // Recognition proves the reorder's output relative to its input.
      // A preceding source rewrite must separately preserve the append.
      for (const auto &path : paths) {
        const auto input = path.bindings.find("messages");
        if (input == path.bindings.end() ||
            !IsAppendPreservingSequence(input->second)) {
          Fail(
              node.offset,
              "tool result reorder requires an append-preserving source sequence");
          return {};
        }
      }
      continue;
    }
    if (tool_result_reorder_aliases_.count(node.offset)) {
      for (auto &path : paths) {
        auto sequence = path.bindings.at("messages");
        sequence.root_index_identity = false;
        sequence.expression = Name(node.text, {node.offset, node.end});
        path.bindings[node.text] = sequence;
        path.module_bindings[node.text] = std::move(sequence);
      }
      continue;
    }

    current_statement_ = node.offset;
    if (std::all_of(paths.begin(), paths.end(),
                    [](const Path &path) { return path.rejected; }))
      return paths;
    if (node.kind == Node::Kind::Macro)
      continue;
    if (node.kind == Node::Kind::Output &&
        node.expression.kind == Expr::Kind::Call &&
        !node.expression.args.empty() &&
        node.expression.args[0].kind == Expr::Kind::Name &&
        node.expression.args[0].text == "raise_exception") {
      if (!continuation_mode_)
        for (auto &path : paths)
          path = Emit(node.expression, std::move(path), {}).front();
    } else if (node.kind == Node::Kind::Capture) {
      Context capture_context;
      capture_context.request_capture = node.offset;
      paths = Walk({node}, std::move(paths), capture_context);
      for (auto &path : paths)
        path.module_bindings[node.text] = path.bindings[node.text];
    } else if (node.kind == Node::Kind::Set) {
      for (auto &path : paths) {
        if (!Relevant(node.text, analysis_needed_)) {
          path.bindings[node.text] = {Origin::Request, Name(node.text)};
          path.module_bindings[node.text] = path.bindings[node.text];
          continue;
        }
        const bool invariant = AppendInvariant(node.expression, path);
        const bool root_identity = RootMessageSequence(node.expression, path);
        Value value = Resolve(node.expression, path, {});
        value.append_invariant = invariant;
        value.root_index_identity = root_identity;
        if (!projection_mode_ && value.origin != Origin::Messages &&
            CountDependent(value.expression) &&
            PureCountScalar(value.expression)) {
          auto found = scalar_counts_.find(node.offset);
          size_t id;
          if (found == scalar_counts_.end()) {
            const Expr ordinary = value.expression;
            id = RegisterCount(ordinary, node.offset, false, false);
            FinishTargetCount(id, TargetCounts(ordinary));
            count_affine_definitions_[count_definitions_[id].target] =
                TargetCounts(ordinary);
            scalar_counts_[node.offset] = id;
          } else
            id = found->second;
          value.expression = Name(count_definitions_[id].ordinary);
        }
        if (node.expression.kind == Expr::Kind::Call &&
            !node.expression.args.empty() &&
            node.expression.args[0].kind == Expr::Kind::Name &&
            node.expression.args[0].text == "namespace") {
          value.expression = Name(node.text, {node.offset, node.end});
          value.namespace_identity = node.offset;
        }
        if (value.origin == Origin::Messages) {
          value.expression = Name(node.text, {node.offset, node.end});
          if (!projection_mode_ && !sequence_counts_.count(value.sequence)) {
            RegisterSequenceCount(value.sequence, value.count_root,
                                  value.prefix_drop, value.expression,
                                  node.offset, true);
            appended_message_aliases_[node.offset] = value.sequence;
          }
        } else if (projection_mode_ &&
                   appended_message_aliases_.count(node.offset)) {
          value = {Origin::Messages, Name(node.text, {node.offset, node.end})};
          value.sequence = value.count_root =
              appended_message_aliases_.at(node.offset);
        }
        path.bindings[node.text] = std::move(value);
        path.module_bindings[node.text] = path.bindings[node.text];
      }
    } else if (!projection_mode_ && node.kind == Node::Kind::If &&
               MentionsGeneration(node.expression) &&
               (HasOutput(node.body) || HasOutput(node.otherwise))) {
      for (auto path : paths) {
        path.parts.clear();
        auto emitted = Walk({node}, {std::move(path)}, {});
        for (auto &item : emitted)
          if (!item.rejected)
            generations_.push_back(std::move(item));
      }
    } else if (node.kind == Node::Kind::For) {
      if (projection_mode_ && validation_scans_.count(node.offset))
        continue;
      const bool validation = ValidationScan(node);
      if (!projection_mode_ && validation && node.otherwise.empty() &&
          MessageSequence(node.expression) && PrivateValidationFields(node)) {
        validation_scans_.insert(node.offset);
        continue;
      }
      if (!projection_mode_ && (!HasOutput(node.body) || validation)) {
        auto needed_effect = [&](auto &&self,
                                 const std::vector<Node> &body) -> bool {
          for (const auto &statement : body) {
            if (statement.kind == Node::Kind::Macro)
              continue;
            if (statement.kind == Node::Kind::Set &&
                statement.text.find('.') != std::string::npos &&
                Relevant(statement.text, analysis_needed_))
              return true;
            // Calls may write a captured namespace; let the existing walk
            // qualify their effects instead of discarding them as locals.
            std::vector<const Expr *> calls;
            GatherCalls(statement.expression, &calls);
            for (const auto *call : calls)
              if (!call->args.empty() &&
                  call->args[0].kind == Expr::Kind::Name &&
                  macros_.count(call->args[0].text))
                return true;
            if (self(self, statement.body) || self(self, statement.otherwise))
              return true;
          }
          return false;
        };
        if (!needed_effect(needed_effect, node.body) &&
            !needed_effect(needed_effect, node.otherwise)) {
          if (validation)
            validation_scans_.insert(node.offset);
          continue;
        }
        // Existing strict-history searches already prove their writes cannot
        // select the appended assistant. Keep their original source snapshot.
        std::set<std::string> historical_fields;
        for (const auto &search : history_searches_)
          if (search.loop_end == node.end) {
            historical_fields.insert(search.root + "." + search.index);
            if (!search.flag.empty())
              historical_fields.insert(search.root + "." + search.flag);
          }
        auto historical = [&](auto &&self,
                              const std::vector<Node> &body) -> bool {
          for (const auto &statement : body) {
            if (statement.kind == Node::Kind::Set &&
                statement.text.find('.') != std::string::npos &&
                Relevant(statement.text, analysis_needed_) &&
                !historical_fields.count(statement.text))
              return false;
            if (!self(self, statement.body) || !self(self, statement.otherwise))
              return false;
          }
          return true;
        };
        if (!historical_fields.empty() && historical(historical, node.body))
          continue;
        for (auto &path : paths) {
          Value sequence = Resolve(node.expression, path, {});
          // Reversed searches retain their existing history qualification;
          // appending is not a final iteration in their traversal order.
          if (!IsAppendPreservingSequence(sequence))
            continue;
          if (node.predicate) {
            Fail(
                node.offset,
                "silent history scan requires an append-preserving message sequence");
            return {};
          }
          Context effect;
          effect.target = true;
          effect.namespace_effects = true;
          effect.continued_user = continuation_mode_;
          effect.target_sequence = sequence.sequence;
          effect.target_loop = node.offset;
          effect.messages = sequence.expression;
          effect.loops.push_back({Origin::Messages, sequence.expression});
          auto iteration = path;
          iteration.bindings[node.text] = {Origin::Message, Name(node.text)};
          iteration.bindings["loop"] = {Origin::Loop, Name("loop")};
          iteration.bindings["loop"].loop_owner = node.offset;
          // Historical values still belong to the existing source prelude.
          // Only the appended iteration's namespace effects escape its scope.
          auto evaluated = Walk(node.body, {std::move(iteration)}, effect);
          if (evaluated.size() != 1 || evaluated.front().rejected ||
              !evaluated.front().parts.empty()) {
            Fail(node.offset,
                 "silent history scan has unsupported target effects");
            return {};
          }
          RetainNamespaceEffects(evaluated.front(), &path);
        }
        continue;
      }
      for (auto path : paths) {
        Value sequence = Resolve(node.expression, path, {});
        if (sequence.origin != Origin::Messages)
          continue;
        if (node.predicate) {
          // The appended assistant (or continued user) survives an
          // exclusion of system messages. The original renderer still
          // owns the filtering of history. A filtered loop's counters
          // would refer to a different sequence, so keep those unsupported.
          const auto &predicate = *node.predicate;
          bool supported = node.otherwise.empty() && IsBinary(predicate, "!=");
          if (supported) {
            const auto *receiver = RoleReceiver(predicate.args[0]);
            supported = receiver && receiver->kind == Expr::Kind::Name &&
                        receiver->text == node.text &&
                        predicate.args[1].kind == Expr::Kind::String &&
                        predicate.args[1].text == "system";
          }
          jinja::VisitSyntax(
              node.body, [](const Node &) {},
              [&](const Expr &expression) {
                if (expression.kind == Expr::Kind::Name &&
                    expression.text == "loop")
                  supported = false;
              });
          if (!supported) {
            Fail(
                predicate.offset,
                "filtered message iteration is unsupported in output format analysis");
            continue;
          }
        }
        if (!projection_mode_ && !continuation_mode_)
          completion_message_loops_.insert(node.offset);
        if (!projection_mode_ && !continuation_mode_ &&
            !sequence.append_preserving) {
          Fail(
              node.offset,
              "target message iteration is not an append-preserving source sequence");
          continue;
        }
        Context context;
        context.target = true;
        for (auto it = path.namespace_effects.begin();
             it != path.namespace_effects.end();) {
          if (it->second.target_write)
            it = path.namespace_effects.erase(it);
          else
            ++it;
        }
        context.continued_user = continuation_mode_;
        context.target_sequence = sequence.sequence;
        context.target_loop = node.offset;
        context.messages = sequence.expression;
        context.loops.push_back({Origin::Messages, sequence.expression});
        if (!projection_mode_ && !continuation_mode_)
          for (auto &guard : path.guards)
            guard = TargetCounts(guard);
        if (!projection_mode_ && !continuation_mode_)
          for (const auto &guard : sequence.target_survival)
            path.guards.push_back(guard);
        if (continuation_mode_) {
          path.domains[Origin::Content] = 4;
          path.domains[Origin::Reasoning] = 1;
          path.domains[Origin::Calls] = 1;
        }
        path.bindings[node.text] = {
            Origin::Message,
            Name(projection_mode_ ? worker_message_ : node.text)};
        path.bindings[node.text].generated_record =
            !projection_mode_ && !continuation_mode_;
        path.bindings["loop"] = {Origin::Loop, Name("loop")};
        path.bindings["loop"].loop_owner = node.offset;
        path.parts.clear();
        if (projection_mode_ && node.predicate)
          path.guards.push_back(
              Resolve(*node.predicate, path, context).expression);
        const auto generation_tail =
            !projection_mode_ && !continuation_mode_ && !node.predicate &&
                    &nodes == &ast_.body && &node == &nodes.back() &&
                    paths.size() == 1 && generations_.empty() &&
                    sequence.root_index_identity
                ? LiteralLoopGenerationTail(node.body)
                : std::nullopt;
        std::optional<std::vector<Node>> message_body;
        if (generation_tail) {
          auto generation = node.body[*generation_tail];
          auto prompt_flag = generation.expression.args[1];
          auto nonempty =
              MakeBinary(">", Length(Name("messages")), MakeInteger(0));
          generation.expression =
              MakeBinary("and", std::move(nonempty), std::move(prompt_flag));
          std::string frame_tail;
          for (auto it = node.body.begin() + *generation_tail + 1;
               it != node.body.end(); ++it) {
            frame_tail += it->text;
            generation.body.push_back(*it);
          }
          auto emitted = Walk({std::move(generation)}, {path}, {});
          for (auto &item : emitted)
            if (!item.rejected) {
              if (!item.parts.empty())
                item.generation_frame_tail = frame_tail;
              generations_.push_back(std::move(item));
            }
          message_body = node.body;
          message_body->erase(message_body->begin() + *generation_tail);
        }
        auto emitted = Walk(message_body ? *message_body : node.body,
                            {std::move(path)}, context);
        if (node.predicate && recursive_history_guards_.count(node.offset)) {
          Fail(node.predicate->offset,
               "filtered message iteration cannot guard recursive history");
          continue;
        }
        for (auto &item : emitted)
          if (projection_mode_)
            projection_paths_.push_back(std::move(item));
          else if (!item.rejected &&
                   (HasCapture(item.parts, TextCapture::Content) ||
                    HasCapture(item.parts, TextCapture::Reasoning) ||
                    HasCapture(item.parts, TextCapture::RepeatCalls))) {
            item.emission = node.offset;
            bodies_.push_back(std::move(item));
          }
      }
    } else if (node.kind == Node::Kind::If) {
      std::vector<Path> joined;
      for (auto &path : paths) {
        const bool nonempty_source = RejectsEmptyRoot(node, path);
        const bool invariant = AppendInvariant(node.expression, path);
        const bool first_non_target =
            PrefixRoleIndex(node.expression, path) == 0;
        if (nonempty_source && !continuation_mode_)
          selector_effect_outputs_.insert(node.body.front().offset);
        Value condition = Resolve(node.expression, path, {});
        if (continuation_mode_) {
          const auto name =
              BranchSnapshot(node, condition.expression, invariant);
          const auto known = Truth(condition);
          const auto [record, inserted] =
              default_conditions_.emplace(name, known);
          if (!inserted && record->second != known)
            record->second.reset();
        }
        if (Truth(condition)) {
          auto selected =
              ScanTop(*Truth(condition) ? node.body : node.otherwise,
                      {std::move(path)});
          for (auto &item : selected) {
            if (nonempty_source && !item.rejected)
              item.source_nonempty = true;
            joined.push_back(std::move(item));
          }
        } else {
          const auto incoming_guards = path.guards;
          Path otherwise = path;
          // Preserve the value at its original source point: re-evaluating
          // "x is undefined" after its default assignment, or messages[0]
          // after slicing messages, changes the guard's meaning.
          Expr guard =
              Name(BranchSnapshot(node, condition.expression, invariant),
                   {node.offset, node.end});
          path.guards.push_back(guard);
          otherwise.guards.push_back(MakeUnary("not", guard));
          auto yes = ScanTop(node.body, {std::move(path)});
          auto no = ScanTop(node.otherwise, {std::move(otherwise)});
          if (yes.size() == 1 && no.size() == 1 &&
              yes[0].rejected != no[0].rejected) {
            joined.push_back(yes[0].rejected ? std::move(no[0])
                                             : std::move(yes[0]));
          } else if (yes.size() == 1 && no.size() == 1) {
            Path merged = yes[0];
            merged.guards = incoming_guards;
            merged.source_nonempty =
                yes[0].source_nonempty && no[0].source_nonempty;
            JoinBindings(guard, yes[0].bindings, no[0].bindings,
                         &merged.bindings, true, node.offset, invariant,
                         first_non_target);
            JoinBindings(guard, yes[0].module_bindings, no[0].module_bindings,
                         &merged.module_bindings, true, node.offset, invariant,
                         first_non_target);
            JoinNamespaceEffects(guard, yes[0], no[0], &merged);
            joined.push_back(std::move(merged));
          } else if (yes.empty()) {
            for (auto &item : no)
              joined.push_back(std::move(item));
          } else if (no.empty()) {
            for (auto &item : yes)
              joined.push_back(std::move(item));
          } else {
            Fail(
                node.offset,
                "module control flow did not form one guarded definition join");
          }
        }
      }
      paths = std::move(joined);
    }
    if (failed_)
      return {};
  }
  return paths;
}

} // namespace hrx::text::analysis::internal
