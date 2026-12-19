// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include "iree/base/internal/json.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

using jinja::MakeUnary;

void Analysis::RecordRetentionChoice(size_t offset, const Value &condition) {
  if (!condition.retention || projection_mode_ ||
      ambiguous_retention_.count(offset))
    return;
  const auto [entry, inserted] =
      retention_choices_.emplace(offset, *condition.retention);
  if (!inserted && entry->second != *condition.retention) {
    retention_choices_.erase(entry);
    ambiguous_retention_.insert(offset);
  }
}

void Analysis::RecursiveEffects(const TextFormatPart &part,
                                std::vector<const Expr *> *effects) const {
  if (part.capture == TextCapture::Expression) {
    std::vector<const Expr *> calls;
    GatherCalls(part.value_expression, &calls);
    if (std::any_of(calls.begin(), calls.end(), [&](const auto *call) {
          return recursive_macros_.count(call->args[0].text);
        }))
      effects->push_back(&part.value_expression);
  }
  for (const auto &child : part.body)
    RecursiveEffects(child, effects);
  for (const auto &child : part.otherwise)
    RecursiveEffects(child, effects);
}

bool Analysis::PriorRecursiveEffect(const std::vector<const Expr *> &effects,
                                    const Expr &predicate) {
  std::set<std::string> fields;
  References(predicate, &fields);
  for (const auto *expression : effects) {
    for (const auto &field : fields) {
      const auto dot = field.find('.');
      if (dot == std::string::npos ||
          !namespace_roots_.count(field.substr(0, dot)))
        continue;
      Path caller;
      if (MacroExpressionMayWrite(*expression, field, caller, {}))
        return true;
    }
  }
  return false;
}

bool Analysis::SplitRequestChoice(
    const Parts &input, Parts *yes, Parts *no, Expr *condition, bool *yes_error,
    bool *no_error, size_t *choice_offset, bool preserve_validation,
    const std::vector<std::pair<size_t, Expr>> &retained, bool *validation_only,
    bool unconditional, std::vector<const Expr *> prior_effects) {
  for (size_t index = 0; index < input.size(); ++index) {
    const auto &part = input[index];
    // A post-call source validation observes the prospective assistant's
    // effects. Keep it after that call in the recipe; LIVE history has not
    // executed this future statement and cannot supply its predicate value.
    const bool after_effect =
        preserve_validation && part.capture == TextCapture::Choice &&
        ((part.body_error.kind == Expr::Kind::None) !=
         (part.otherwise_error.kind == Expr::Kind::None)) &&
        PriorRecursiveEffect(prior_effects, part.predicate);
    // A pure request flag can guard the presence of the whole call wire.
    // Separate that route from the future call-list truth test instead of
    // treating the flag as a value-dependent decoder choice. Both truth
    // reads are effect/error free; arbitrary request expressions stay put.
    if (part.capture == TextCapture::Choice && !part.HasBodyError() &&
        !part.HasOtherwiseError() && part.otherwise.empty() &&
        part.predicate.kind == Expr::Kind::Binary &&
        part.predicate.text == "and" && part.predicate.args.size() == 2) {
      for (int side = 0; side != 2; ++side) {
        const auto &future = part.predicate.args[side];
        const auto &request = part.predicate.args[1 - side];
        const auto binding = predicate_bindings_.find(future.text);
        const Expr *name = &request;
        if (name->kind == Expr::Kind::Unary && name->text == "not" &&
            name->args.size() == 1)
          name = &name->args[0];
        if (future.kind != Expr::Kind::Name ||
            binding == predicate_bindings_.end() ||
            binding->second != TextCapture::CallsValue ||
            name->kind != Expr::Kind::Name || Future(request))
          continue;
        Parts factored = input;
        auto nested = part;
        nested.predicate = future;
        factored[index].predicate = request;
        factored[index].body = {std::move(nested)};
        return SplitRequestChoice(factored, yes, no, condition, yes_error,
                                  no_error, choice_offset, preserve_validation,
                                  retained, validation_only, unconditional,
                                  prior_effects);
      }
    }
    // A request choice may own one half of a short-circuit reasoning
    // guard. Keep its route even when the generation prompt is absent, so
    // completion can use the selected route without reading the request.
    if (part.capture == TextCapture::Choice && !part.HasBodyError() &&
        !part.HasOtherwiseError() &&
        part.predicate.kind == Expr::Kind::Binary &&
        part.predicate.text == "and" && part.predicate.args.size() == 2) {
      const auto &request = part.predicate.args[0];
      const auto &payload = part.predicate.args[1];
      const auto scalar_test = request.kind == Expr::Kind::Name ||
                               (IsBinary(request, "==") &&
                                request.args[0].kind == Expr::Kind::Name &&
                                request.args[1].kind == Expr::Kind::String);
      const auto reads_reasoning = [&](auto &&self, const Expr &expr) -> bool {
        if (expr.kind == Expr::Kind::Name) {
          const auto binding = predicate_bindings_.find(expr.text);
          return binding != predicate_bindings_.end() &&
                 binding->second == TextCapture::Reasoning;
        }
        return std::any_of(expr.args.begin(), expr.args.end(),
                           [&](const Expr &arg) { return self(self, arg); });
      };
      std::string close;
      const bool prefill = part.otherwise.empty() &&
                           LiteralText(part.body, &close) && !close.empty() &&
                           FirstClose(close) == close;
      if (scalar_test && !Future(request) &&
          reads_reasoning(reads_reasoning, payload) &&
          !PriorRecursiveEffect(prior_effects, request) &&
          (prefill || FindCapture(part.body, TextCapture::Reasoning) ||
           FindCapture(part.otherwise, TextCapture::Reasoning))) {
        auto factored = input;
        auto nested = part;
        nested.predicate = payload;
        factored[index].predicate = request;
        factored[index].body = {std::move(nested)};
        return SplitRequestChoice(factored, yes, no, condition, yes_error,
                                  no_error, choice_offset, preserve_validation,
                                  retained, validation_only, unconditional,
                                  prior_effects);
      }
    }
    if (part.capture == TextCapture::Choice && !Future(part.predicate) &&
        !after_effect) {
      std::string bytes;
      const bool validation =
          preserve_validation &&
          ((!part.HasBodyError()) != (!part.HasOtherwiseError())) &&
          SuccessfulLiteral(part, &bytes) && bytes.empty();
      // Future-controlled branches and zero-trip repeats do not establish
      // unconditional assistant admission. Retain their validation locally.
      if (validation && !unconditional)
        continue;
      if (validation &&
          std::any_of(retained.begin(), retained.end(), [&](const auto &prior) {
            return prior.first == part.source.begin &&
                   SameExpressionIgnoringLocations(prior.second,
                                                   part.predicate);
          }))
        continue;
      *condition = part.predicate;
      *choice_offset = part.source.begin;
      *validation_only = validation;
      *yes_error = part.HasBodyError();
      *no_error = part.HasOtherwiseError();
      if (validation) {
        *yes = input;
        *no = input;
        return true;
      }
      yes->assign(input.begin(), input.begin() + index);
      no->assign(input.begin(), input.begin() + index);
      yes->insert(yes->end(), part.body.begin(), part.body.end());
      no->insert(no->end(), part.otherwise.begin(), part.otherwise.end());
      yes->insert(yes->end(), input.begin() + index + 1, input.end());
      no->insert(no->end(), input.begin() + index + 1, input.end());
      return true;
    }
    Parts body_yes, body_no;
    const bool always =
        unconditional &&
        !(part.capture == TextCapture::Choice && Future(part.predicate)) &&
        part.capture != TextCapture::RepeatCalls &&
        part.capture != TextCapture::RepeatArguments;
    if (SplitRequestChoice(part.body, &body_yes, &body_no, condition, yes_error,
                           no_error, choice_offset, preserve_validation,
                           retained, validation_only, always, prior_effects)) {
      *yes = input;
      *no = input;
      (*yes)[index].body = std::move(body_yes);
      (*no)[index].body = std::move(body_no);
      return true;
    }
    if (SplitRequestChoice(part.otherwise, &body_yes, &body_no, condition,
                           yes_error, no_error, choice_offset,
                           preserve_validation, retained, validation_only,
                           always, prior_effects)) {
      *yes = input;
      *no = input;
      (*yes)[index].otherwise = std::move(body_yes);
      (*no)[index].otherwise = std::move(body_no);
      return true;
    }
    RecursiveEffects(part, &prior_effects);
  }
  return false;
}

void Analysis::JoinReasoningChoices(Parts *parts) const {
  for (size_t i = 1; i < parts->size(); ++i) {
    auto &prefill = (*parts)[i - 1];
    auto &completion = (*parts)[i];
    if (prefill.capture != TextCapture::Choice ||
        completion.capture != TextCapture::Choice || prefill.HasBodyError() ||
        prefill.HasOtherwiseError() || completion.HasBodyError() ||
        completion.HasOtherwiseError() ||
        !SameExpressionIgnoringLocations(prefill.predicate,
                                         completion.predicate))
      continue;
    // Two adjacent evaluations of the same guard surround only the literal
    // close tag. Join the complementary arms before tracing the frame.
    const auto join = [&](const Parts &closed, const Parts &omitted,
                          Parts &empty, const Parts &captured) {
      std::string literal;
      if (!omitted.empty() || !empty.empty() ||
          !FindCapture(captured, TextCapture::Reasoning) ||
          !LiteralText(closed, &literal) || literal.empty() ||
          literal != FirstClose(After(captured, TextCapture::Reasoning)))
        return false;
      empty = closed;
      return true;
    };
    if (join(prefill.body, prefill.otherwise, completion.body,
             completion.otherwise) ||
        join(prefill.otherwise, prefill.body, completion.otherwise,
             completion.body)) {
      completion.source.begin = prefill.source.begin;
      parts->erase(parts->begin() + --i);
    }
  }
}

bool Analysis::LiteralText(const Parts &parts, std::string *out) const {
  for (const auto &part : parts) {
    if (part.capture != TextCapture::Literal)
      return false;
    *out += part.literal;
  }
  return true;
}

std::string Analysis::Before(const Parts &parts, TextCapture capture,
                             TextCapture *previous,
                             bool *crossed_capture) const {
  std::string bytes;
  TextCapture prior = TextCapture::Literal;
  bool crossed = false;
  auto finish = [&](std::string result) {
    if (previous)
      *previous = prior;
    if (crossed_capture)
      *crossed_capture = crossed;
    return result;
  };
  for (const auto &part : parts) {
    if (part.capture == capture)
      return finish(bytes);
    if (part.capture == TextCapture::Literal) {
      bytes += part.literal;
    } else if (FindCapture(part.body, capture) ||
               FindCapture(part.otherwise, capture)) {
      const auto &nested =
          FindCapture(part.body, capture) ? part.body : part.otherwise;
      TextCapture inner_previous = TextCapture::Literal;
      bool inner_crossed = false;
      auto tail = Before(nested, capture, previous ? &inner_previous : nullptr,
                         crossed_capture ? &inner_crossed : nullptr);
      // Existing callers ask for their historical literal concatenation.
      // The call-list boundary additionally needs exact capture provenance:
      // outer frame bytes do not survive a nested semantic capture.
      if (inner_crossed) {
        bytes.clear();
        crossed = true;
        prior = inner_previous;
      }
      return finish(bytes + tail);
    } else {
      std::string literal;
      if ((part.capture == TextCapture::Choice ||
           part.capture == TextCapture::RepeatCalls ||
           part.capture == TextCapture::RepeatArguments) &&
          SuccessfulLiteral(part, &literal)) {
        bytes += literal;
      } else {
        bytes.clear();
        crossed = true;
        prior = part.capture;
      }
    }
  }
  return finish({});
}

std::string Analysis::After(const Parts &parts, TextCapture capture) const {
  bool seen = false;
  std::string bytes;
  for (const auto &part : parts) {
    if (part.capture == capture) {
      seen = true;
      bytes.clear();
    } else if (seen) {
      if (part.capture == TextCapture::Literal)
        bytes += part.literal;
      else {
        std::string literal;
        if ((part.capture == TextCapture::Choice ||
             part.capture == TextCapture::RepeatCalls ||
             part.capture == TextCapture::RepeatArguments) &&
            SuccessfulLiteral(part, &literal))
          bytes += literal;
        else
          break;
      }
    } else if (FindCapture(part.body, capture)) {
      bytes = After(part.body, capture);
      seen = true;
    } else if (FindCapture(part.otherwise, capture)) {
      bytes = After(part.otherwise, capture);
      seen = true;
    }
  }
  return bytes;
}

std::string Analysis::FirstClose(std::string_view after) const {
  size_t begin = after.find("</");
  const size_t square = after.find("[/");
  if (square != std::string_view::npos &&
      (begin == std::string_view::npos || square < begin))
    begin = square;
  // Source literal pairs may put the slash-like pipe after the close name.
  // Require a complete, nonempty single name; the opener must match below.
  for (size_t at = after.find_first_of("<["); at != std::string_view::npos;
       at = after.find_first_of("<[", at + 1)) {
    const auto end = after.find(after[at] == '<' ? '>' : ']', at + 1);
    if (end != std::string_view::npos && end > at + 2 &&
        after[end - 1] == '|' && after[at + 1] != '|' && after[at + 1] != '/' &&
        std::none_of(
            after.begin() + at + 1, after.begin() + end - 1,
            [](char c) { return TaggedSpace(c) || c == '<' || c == '['; }) &&
        (begin == std::string_view::npos || at < begin))
      begin = at;
  }
  if (begin == std::string_view::npos)
    return {};
  const char terminator = after[begin] == '[' ? ']' : '>';
  const size_t end = after.find(terminator, begin);
  return end == std::string_view::npos
             ? std::string()
             : std::string(after.substr(begin, end - begin + 1));
}

std::string Analysis::ReasoningOpen(std::string_view before,
                                    std::string_view close) const {
  if (close.size() < 4)
    return {};
  if (close[1] != '/') {
    if (close[close.size() - 2] != '|')
      return {};
    const auto open = std::string(1, close[0]) + "|" +
                      std::string(close.substr(1, close.size() - 3)) +
                      close.back();
    return before.rfind(open) == std::string_view::npos ? std::string() : open;
  }
  std::string prefix(1, close[0]);
  prefix += close.substr(2, close.size() - 3);
  const auto begin = before.rfind(prefix);
  if (begin == std::string_view::npos)
    return {};
  const char terminator = close.back();
  const auto end = before.find(terminator, begin + prefix.size());
  if (end == std::string_view::npos)
    return {};
  return std::string(before.substr(begin, end - begin + 1));
}

bool Analysis::AdjacentPipeReasoning(std::string_view before,
                                     std::string_view after, std::string *open,
                                     std::string *close) const {
  const auto valid = [](std::string_view marker) {
    return marker.size() > 4 && marker.substr(0, 2) == "<|" &&
           marker.substr(marker.size() - 2) == "|>" &&
           std::none_of(marker.begin() + 2, marker.end() - 2, [](char c) {
             return TaggedSpace(c) || c == '<' || c == '>' || c == '|';
           });
  };
  const auto at = before.rfind("<|");
  const auto end = after.find("|>");
  if (at == std::string_view::npos || end == std::string_view::npos)
    return false;
  const auto a = before.substr(at), b = after.substr(0, end + 2);
  if (!valid(a) || !valid(b) || a == b)
    return false;
  *open = std::string(a);
  *close = std::string(b);
  return true;
}

std::string Analysis::JsonField(std::string_view before) const {
  size_t colon = before.rfind(':');
  if (colon == std::string_view::npos)
    return {};
  size_t end = colon;
  while (end && (before[end - 1] == ' ' || before[end - 1] == '\t' ||
                 before[end - 1] == '\n' || before[end - 1] == '\r'))
    --end;
  if (!end || before[end - 1] != '"')
    return {};
  --end;
  size_t begin = end;
  bool found = false;
  while (begin) {
    --begin;
    if (before[begin] != '"')
      continue;
    size_t escapes = 0;
    for (size_t at = begin; at && before[at - 1] == '\\'; --at)
      ++escapes;
    if (!(escapes & 1)) {
      found = true;
      break;
    }
  }
  if (!found)
    return {};
  const auto escaped = before.substr(begin + 1, end - begin - 1);
  std::string decoded(escaped.size(), '\0');
  iree_host_size_t length = 0;
  const auto status = iree_json_unescape_string(
      iree_make_string_view(escaped.data(), escaped.size()), decoded.size(),
      decoded.data(), &length);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return {};
  }
  decoded.resize(length);
  return decoded;
}

std::string Analysis::Leading(const Parts &parts) const {
  std::string result;
  for (const auto &part : parts) {
    if (part.capture == TextCapture::Literal) {
      result += part.literal;
    } else if (part.capture == TextCapture::Choice) {
      std::string literal;
      if (part.HasBodyError() && part.HasOtherwiseError())
        return result;
      if (SuccessfulLiteral(part, &literal)) {
        result += literal;
        continue;
      }
      if (part.HasBodyError())
        return result + Leading(part.otherwise);
      if (part.HasOtherwiseError())
        return result + Leading(part.body);
      const auto a = Leading(part.body), b = Leading(part.otherwise);
      size_t n = 0;
      while (n < a.size() && n < b.size() && a[n] == b[n])
        ++n;
      return result + a.substr(0, n);
    } else if (part.capture == TextCapture::Expression) {
      return result + Leading(part.body);
    } else {
      return result;
    }
  }
  return result;
}

std::set<Analysis::SuffixState> Analysis::FrameEndings(const Parts &parts) {
  std::set<SuffixState> states{{"", SuffixBoundary::Open}};
  for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
    const auto &part = *it;
    if (std::none_of(states.begin(), states.end(), [](const auto &state) {
          return state.second == SuffixBoundary::Open;
        }))
      break;
    std::set<SuffixState> branches;
    if (part.capture == TextCapture::Choice) {
      for (bool body : {true, false}) {
        if (body ? part.HasBodyError() : part.HasOtherwiseError())
          continue;
        const auto ends = FrameEndings(body ? part.body : part.otherwise);
        branches.insert(ends.begin(), ends.end());
      }
    }
    std::set<SuffixState> next;
    for (const auto &[tail, boundary] : states) {
      if (boundary != SuffixBoundary::Open)
        next.emplace(tail, boundary);
      else if (part.capture == TextCapture::Literal)
        next.emplace(part.literal + tail, SuffixBoundary::Open);
      else if (part.capture == TextCapture::Choice) {
        for (const auto &[prefix, boundary] : branches) {
          next.emplace(prefix + tail, boundary);
          if (next.size() > 1024)
            break;
        }
      } else {
        // An Expression body can precede a transform. Without a byte-identity
        // proof it is opaque, just like any other emitted semantic payload.
        next.emplace(tail, part.capture == TextCapture::Reasoning
                               ? SuffixBoundary::Reasoning
                               : SuffixBoundary::Body);
      }
      if (next.size() > 1024) {
        Fail(part.source.begin, "too many distinct literal assistant endings");
        return {};
      }
    }
    states = std::move(next);
  }
  return states;
}

// Only a direct call loop with a proved nonempty call list must execute.
// Transformed expressions remain opaque.
bool Analysis::GuaranteedCapture(const Parts &parts, TextCapture capture,
                                 bool calls_present) const {
  for (const auto &part : parts) {
    if (part.capture == capture)
      return true;
    if (calls_present && part.direct_call_repetition &&
        GuaranteedCapture(part.body, capture))
      return true;
    if (calls_present && part.capture == TextCapture::Choice) {
      Path known;
      known.future_truth[Origin::Calls] = true;
      known.domains[Origin::Calls] = 64;
      auto choice = RecordTruth(part.predicate, known);
      const auto &condition = part.predicate;
      if (!choice && condition.kind == Expr::Kind::Binary &&
          condition.args.size() == 2 && condition.text == ">" &&
          IntegerIs(condition.args[1], 0)) {
        const auto &length = condition.args[0];
        if (length.kind == Expr::Kind::Filter && length.text == "length" &&
            length.args.size() == 1 &&
            RecordField(length.args[0]) == Origin::Calls)
          choice = true;
      }
      if (choice && GuaranteedCapture(*choice ? part.body : part.otherwise,
                                      capture, true))
        return true;
    }
    if (part.capture == TextCapture::Choice &&
        !(part.HasBodyError() && part.HasOtherwiseError()) &&
        (part.HasBodyError() ||
         GuaranteedCapture(part.body, capture, calls_present)) &&
        (part.HasOtherwiseError() ||
         GuaranteedCapture(part.otherwise, capture, calls_present)))
      return true;
  }
  return false;
}

std::string Analysis::Trailing(const Parts &parts, bool ordinary_content) {
  std::string result;
  for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
    const auto &part = *it;
    if (part.capture == TextCapture::Literal) {
      result = part.literal + result;
    } else if (part.capture == TextCapture::Choice) {
      std::string literal;
      if (part.HasBodyError() && part.HasOtherwiseError())
        return result;
      if (SuccessfulLiteral(part, &literal)) {
        result = literal + result;
        continue;
      }
      if (part.HasBodyError())
        return Trailing(part.otherwise, ordinary_content) + result;
      if (part.HasOtherwiseError())
        return Trailing(part.body, ordinary_content) + result;
      if (ordinary_content) {
        const bool content_body = HasCapture(part.body, TextCapture::Content);
        const bool content_other =
            HasCapture(part.otherwise, TextCapture::Content);
        const auto tool_body = [](const Parts &body) {
          return HasCapture(body, TextCapture::FunctionName) &&
                 HasCapture(body, TextCapture::Arguments);
        };
        const bool calls_body = tool_body(part.body);
        const bool calls_other = tool_body(part.otherwise);
        const auto &tool_arm = calls_body ? part.body : part.otherwise;
        Path call_path;
        Narrow(part.predicate, calls_body, &call_path);
        const auto call_fact = call_path.future_truth.find(Origin::Calls);
        const bool calls_present =
            call_fact != call_path.future_truth.end() && call_fact->second;
        // A tool handoff can carry analysis/content before its call. Its
        // closure is still not the ordinary assistant-content terminal.
        if (calls_body != calls_other &&
            (calls_body ? content_other : content_body) &&
            (!(calls_body ? content_body : content_other) ||
             (GuaranteedCapture(tool_arm, TextCapture::FunctionName,
                                calls_present) &&
              GuaranteedCapture(tool_arm, TextCapture::Arguments,
                                calls_present))))
          return Trailing(calls_body ? part.otherwise : part.body, true) +
                 result;
        if (content_body && content_other) {
          const auto a = Trailing(part.body, true);
          const auto b = Trailing(part.otherwise, true);
          if (a != b) {
            Fail(
                part.source.begin,
                "ordinary assistant content alternatives have different frame suffixes");
            return {};
          }
          return a + result;
        }
      }
      const auto a = Trailing(part.body, ordinary_content);
      const auto b = Trailing(part.otherwise, ordinary_content);
      size_t n = 0;
      while (n < a.size() && n < b.size() &&
             a[a.size() - n - 1] == b[b.size() - n - 1])
        ++n;
      return a.substr(a.size() - n) + result;
    } else if (part.capture == TextCapture::Expression) {
      return Trailing(part.body, ordinary_content) + result;
    } else {
      return result;
    }
  }
  return result;
}

bool Analysis::SuccessfulLiteral(const TextFormatPart &part,
                                 std::string *out) const {
  if (part.HasBodyError() && part.HasOtherwiseError())
    return false;
  auto literal = [&](const Parts &items, std::string *bytes) -> bool {
    for (const auto &item : items) {
      if (item.capture == TextCapture::Literal)
        *bytes += item.literal;
      else if (item.capture == TextCapture::Choice ||
               item.capture == TextCapture::RepeatCalls ||
               item.capture == TextCapture::RepeatArguments) {
        std::string nested;
        if (!SuccessfulLiteral(item, &nested))
          return false;
        *bytes += nested;
      } else {
        return false;
      }
    }
    return true;
  };
  if (part.capture == TextCapture::RepeatCalls ||
      part.capture == TextCapture::RepeatArguments) {
    // A source loop may perform validation without emitting any bytes.
    // Retain it in the recipe; only its proven empty successful emission
    // is transparent to adjacent delimiter/member-name tracing.
    std::string repeated;
    return literal(part.body, &repeated) && repeated.empty();
  }
  if (part.HasBodyError())
    return literal(part.otherwise, out);
  if (part.HasOtherwiseError())
    return literal(part.body, out);
  std::string yes, no;
  if (!literal(part.body, &yes) || !literal(part.otherwise, &no) || yes != no)
    return false;
  *out += yes;
  return true;
}

bool Analysis::DescribeReasoningMessage(const Parts &parts,
                                        TextFormatAlternative *out) {
  // Use the source's own neutral generation header, never a guessed common
  // byte prefix of recipient names. Competing headers are not this shape.
  std::string header;
  for (const auto &generation : generations_) {
    std::string candidate;
    if (!LiteralText(generation.parts, &candidate))
      return false;
    if (candidate.empty())
      continue;
    if (!header.empty() && header != candidate)
      return false;
    header = std::move(candidate);
  }
  if (header.empty())
    return false;
  const TextFormatPart *region = nullptr;
  std::string open, close;
  for (const auto &part : parts) {
    if (part.capture == TextCapture::Reasoning)
      return false;
    if (!HasCapture(part.body, TextCapture::Reasoning) &&
        !HasCapture(part.otherwise, TextCapture::Reasoning))
      continue;
    if (region || part.capture != TextCapture::Choice || part.HasBodyError() ||
        part.HasOtherwiseError())
      return false;
    const Expr *predicate = &part.predicate;
    bool positive = true;
    if (predicate->kind == Expr::Kind::Unary && predicate->text == "not" &&
        predicate->args.size() == 1) {
      positive = false;
      predicate = &predicate->args.front();
    }
    const auto binding = predicate_bindings_.find(predicate->text);
    if (predicate->kind != Expr::Kind::Name ||
        binding == predicate_bindings_.end() ||
        binding->second != TextCapture::Reasoning)
      return false;
    const auto &body = positive ? part.body : part.otherwise;
    const auto &empty = positive ? part.otherwise : part.body;
    if (!empty.empty())
      return false;
    bool captured = false;
    std::string before;
    for (const auto &item : body) {
      if (item.capture == TextCapture::Literal)
        (captured ? close : before) += item.literal;
      else if (item.capture == TextCapture::Reasoning && !captured)
        captured = true;
      else
        return false;
    }
    if (!captured || before.size() <= header.size() || close.empty() ||
        before.compare(0, header.size(), header) != 0)
      return false;
    open = before.substr(header.size());
    region = &part;
  }
  if (!region)
    return false;
  // There is one optional reasoning emission, not a region inside a call
  // repetition or an additional semantic prefix to discard.
  for (const auto &part : parts) {
    if (&part == region)
      break;
    std::string literal;
    if (part.capture == TextCapture::Literal)
      literal = part.literal;
    else if ((part.capture != TextCapture::Choice &&
              part.capture != TextCapture::RepeatCalls &&
              part.capture != TextCapture::RepeatArguments) ||
             !SuccessfulLiteral(part, &literal))
      return false;
    if (!literal.empty())
      return false;
  }
  const auto content = Before(parts, TextCapture::Content);
  if (content.size() <= header.size() ||
      content.compare(0, header.size(), header) != 0)
    return false;
  out->reasoning_message = true;
  out->assistant_header = std::move(header);
  out->content_entry = content.substr(out->assistant_header.size());
  out->reasoning_open = std::move(open);
  out->reasoning_close = std::move(close);
  return true;
}

bool Analysis::Describe(Parts parts, TextFormatAlternative *out) {
  JoinReasoningChoices(&parts);
  out->assistant_pattern = parts;
  auto evidence = [&](auto &&self, const Parts &items) -> void {
    for (const auto &item : items) {
      if (item.source.end > item.source.begin)
        out->evidence.push_back(item.source);
      self(self, item.body);
      self(self, item.otherwise);
    }
  };
  evidence(evidence, parts);
  std::vector<const TextFormatPart *> call_patterns;
  auto gather_calls = [&](auto &&self, const Parts &items) -> void {
    for (const auto &item : items) {
      if (item.capture == TextCapture::RepeatCalls)
        call_patterns.push_back(&item);
      self(self, item.body);
      self(self, item.otherwise);
    }
  };
  gather_calls(gather_calls, parts);
  if (call_patterns.size() > 1) {
    // A future-dependent branch is not a request route. Until its separate
    // call grammars have a structural discriminator in the output emitter,
    // reject it instead of retaining only the first branch's field names.
    return Fail(
        call_patterns[1]->source.begin,
        "future-dependent multiple call bodies require explicit structural alternatives");
  }
  std::optional<std::string> reasoning_header;
  const auto *reason = FindCapture(parts, TextCapture::Reasoning);
  if (reason) {
    const auto after = After(parts, TextCapture::Reasoning);
    out->reasoning_close = FirstClose(after);
    const auto before = Before(parts, TextCapture::Reasoning);
    out->reasoning_open = ReasoningOpen(before, out->reasoning_close);
    if (out->reasoning_open.empty() || out->reasoning_close.empty()) {
      if (DescribeReasoningMessage(parts, out)) {
        reasoning_header = out->assistant_header;
      } else {
        const auto count = [&](auto &&self, const Parts &items) -> size_t {
          size_t n = 0;
          for (const auto &item : items) {
            n += item.capture == TextCapture::Reasoning;
            n += self(self, item.body) + self(self, item.otherwise);
          }
          return n;
        };
        if (count(count, parts) != 1 ||
            !AdjacentPipeReasoning(before, after, &out->reasoning_open,
                                   &out->reasoning_close))
          return Fail(reason->source.begin,
                      "reasoning capture lacks a bounded literal frame");
      }
    }
    if (!out->reasoning_message) {
      const auto open_at = before.rfind(out->reasoning_open);
      reasoning_header = before.substr(0, open_at);
      out->reasoning_after_open =
          before.substr(open_at + out->reasoning_open.size());
      const auto close_at = after.find(out->reasoning_close);
      out->reasoning_before_close = after.substr(0, close_at);
      out->reasoning_after_close =
          after.substr(close_at + out->reasoning_close.size());
    }
  }
  // The header ends at the first semantic body transition. Keep frame bytes
  // separate from markers: the final turn token is not a tool delimiter.
  std::string leading =
      out->reasoning_message ? out->assistant_header : Leading(parts);
  if (reasoning_header) {
    // The source range before the complete reasoning-open delimiter is
    // frame data. A common byte prefix of open/close marker alternatives
    // (for example their first '<') is still body framing, not a header.
    size_t common = 0;
    while (common < leading.size() && common < reasoning_header->size() &&
           leading[common] == (*reasoning_header)[common])
      ++common;
    leading.resize(common);
  }
  if (!out->reasoning_message && !out->reasoning_open.empty()) {
    const auto at = leading.find(out->reasoning_open);
    if (at != std::string::npos)
      leading.resize(at);
  }
  out->assistant_header = std::move(leading);
  out->frame_suffix = Trailing(parts);
  std::set<std::string> endings;
  for (const auto &[bytes, boundary] : FrameEndings(parts)) {
    auto ending = bytes;
    const auto prefix = boundary == SuffixBoundary::Open ? out->assistant_header
                        : boundary == SuffixBoundary::Reasoning
                            ? out->reasoning_before_close + out->reasoning_close
                            : std::string();
    // A wholly literal empty-body route still contains its opening header;
    // a reasoning boundary still owns its explicit body-close delimiter.
    if (!prefix.empty() && ending.compare(0, prefix.size(), prefix) == 0)
      ending.erase(0, prefix.size());
    if (boundary == SuffixBoundary::Open && !out->reasoning_open.empty() &&
        !out->reasoning_close.empty()) {
      const auto empty_reasoning = out->reasoning_open + out->reasoning_close;
      if (ending.compare(0, empty_reasoning.size(), empty_reasoning) == 0)
        ending.erase(0, empty_reasoning.size());
    }
    endings.insert(std::move(ending));
  }
  if (failed_)
    return false;
  out->frame_endings.assign(endings.begin(), endings.end());
  const auto *calls = FindCapture(parts, TextCapture::RepeatCalls);
  if (!calls) {
    out->ambiguous_bare_json_tools =
        HasCapture(parts, TextCapture::FunctionName) &&
        HasCapture(parts, TextCapture::Arguments);
    out->historical_single_call = out->ambiguous_bare_json_tools;
    if (out->historical_single_call)
      out->historical_frame_suffix = out->frame_suffix;
    if (out->ambiguous_bare_json_tools)
      out->frame_suffix = Trailing(parts, true);
    return !failed_;
  }
  out->tools.call_body = calls->body;
  const auto *name = FindCapture(calls->body, TextCapture::FunctionName);
  if (!name)
    return Fail(calls->source.begin,
                "tool call does not expose a bounded function-name capture");
  if (DescribeCallNotation(parts, calls->body, out)) {
    out->evidence.push_back(calls->source);
    return true;
  }
  auto recursive_codec = [&](auto &&self, const Parts &items) -> bool {
    for (const auto &part : items)
      if (part.value_codec || self(self, part.body) ||
          self(self, part.otherwise))
        return true;
    return false;
  };
  if (recursive_codec(recursive_codec, calls->body)) {
    TextFormatAnalysis bindings;
    bindings.predicate_bindings = predicate_bindings_;
    if (!DescribeJsonLike(&out->tools, bindings))
      return Fail(
          calls->source.begin,
          "recursive argument codec lacks a supported JSON-like call envelope");
    out->evidence.push_back(calls->source);
    return true;
  }
  TextFormatAnalysis named_bindings;
  named_bindings.predicate_bindings = predicate_bindings_;
  if (DescribeNamedJson(&out->tools, named_bindings)) {
    const auto content_before = Before(parts, TextCapture::Content);
    const auto content_after = After(parts, TextCapture::Content);
    const auto &header = out->tools.open;
    const auto &close = out->tools.close;
    const auto reasoning_prefix = header + out->reasoning_open;
    const auto reasoning_before = Before(parts, TextCapture::Reasoning);
    if (header.empty() || out->reasoning_open.empty() || close.empty() ||
        reasoning_before.size() < reasoning_prefix.size() ||
        reasoning_before.compare(
            reasoning_before.size() - reasoning_prefix.size(),
            reasoning_prefix.size(), reasoning_prefix) != 0 ||
        content_before.compare(0, header.size(), header) != 0 ||
        content_before.size() == header.size() ||
        content_after.compare(0, close.size(), close) != 0 ||
        out->reasoning_close != close)
      return Fail(calls->source.begin,
                  "named JSON calls lack consistent message framing");
    out->messages =
        TextMessageFormat{header, content_before.substr(header.size()),
                          out->reasoning_open, close, out->frame_suffix};
    out->evidence.push_back(calls->source);
    return true;
  }
  if (DescribeNamedArguments(&out->tools, named_bindings) ||
      DescribeFencedJson(&out->tools, named_bindings, out->assistant_header)) {
    out->evidence.push_back(calls->source);
    return true;
  }
  // A source may serialize historical string arguments differently from
  // generated argument maps. Locate the tagged grammar in the same mapping
  // projection that verifies its body, while retaining the original recipe.
  const auto mapping = MappingArgumentBody(calls->body, named_bindings);
  const bool has_mapping_repeat =
      HasCapture(mapping, TextCapture::RepeatArguments) &&
      !HasCapture(mapping, TextCapture::Arguments);
  const auto &wire = has_mapping_repeat ? mapping : calls->body;
  std::string name_before = Before(wire, TextCapture::FunctionName);
  const auto json_open = name_before.find('{');
  if (json_open != std::string::npos) {
    const auto prefix =
        TrimFrameWhitespace(std::string_view(name_before).substr(0, json_open));
    if (prefix.empty()) {
      out->tools.kind = TextToolKind::None;
      out->ambiguous_bare_json_tools = true;
      out->frame_suffix = Trailing(parts, true);
      return !failed_;
    }
    out->tools.open = prefix;
    std::string after = After(calls->body, TextCapture::Arguments);
    const auto object_end = after.find('}');
    if (object_end == std::string::npos)
      return Fail(name->source.begin,
                  "JSON call lacks its literal object close");
    const auto close =
        TrimFrameWhitespace(std::string_view(after).substr(object_end + 1));
    if (close.empty())
      return Fail(name->source.begin,
                  "JSON call lacks its literal envelope close");
    out->tools.close = close;
    out->tools.kind = TextToolKind::JsonEnvelope;
    out->tools.name_field = JsonField(name_before);
    out->tools.arguments_field =
        JsonField(Before(calls->body, TextCapture::Arguments));
    if (out->tools.name_field.empty() || out->tools.arguments_field.empty())
      return Fail(name->source.begin,
                  "JSON call member name is invalid or unclassified");
    out->evidence.push_back(calls->source);
    return true;
  }
  if (out->reasoning_message) {
    const auto &header = out->assistant_header;
    if (name_before.size() <= header.size() ||
        name_before.compare(0, header.size(), header) != 0 ||
        calls->body.size() < 2 ||
        calls->body.back().capture != TextCapture::Choice ||
        calls->body[calls->body.size() - 2].capture != TextCapture::Literal)
      return Fail(calls->source.begin,
                  "message call lacks its source-owned header/closing frame");
    const auto &tail = calls->body[calls->body.size() - 2].literal;
    const auto close = tail.rfind("</");
    const auto end = tail.find('>', close);
    if (close == std::string::npos || end == std::string::npos)
      return Fail(calls->source.begin,
                  "message call lacks a bounded tagged body close");
    out->tools.open = name_before.substr(header.size());
    out->tools.close = tail.substr(close, end - close + 1);
    out->tools.kind = TextToolKind::TaggedNamed;
    out->evidence.push_back(calls->source);
    return true;
  }
  const auto envelope_at = name_before.find('<');
  if (envelope_at == std::string::npos) {
    // Plain history may contain bare JSON. Its presence does not prove an
    // unambiguous output entry, and does not enable a new bare-JSON mode.
    out->tools.kind = TextToolKind::None;
    out->ambiguous_bare_json_tools = true;
    out->frame_suffix = Trailing(parts, true);
    return !failed_;
  }
  const auto envelope_end = name_before.find('>', envelope_at);
  // Some source wires start directly with the function-name attribute;
  // its bounded literal prefix is the stream marker, not a complete tag.
  out->tools.open =
      envelope_end == std::string::npos
          ? name_before.substr(envelope_at)
          : name_before.substr(envelope_at, envelope_end - envelope_at + 1);
  std::string trailing = Trailing(wire);
  if (trailing.empty())
    trailing = After(wire, TextCapture::RepeatArguments);
  if (trailing.empty())
    trailing = After(wire, TextCapture::Arguments);
  auto tagged_close = [&]() -> std::string {
    if (const auto begin = trailing.rfind("</"); begin != std::string::npos) {
      const auto end = trailing.find('>', begin);
      if (end != std::string::npos)
        return trailing.substr(begin, end - begin + 1);
    }
    size_t end = trailing.size();
    while (end != 0) {
      const auto close = trailing.rfind('>', end - 1);
      if (close == std::string::npos)
        break;
      const auto open = trailing.rfind('<', close);
      if (open == std::string::npos)
        break;
      auto marker = trailing.substr(open, close - open + 1);
      const auto word = marker.rfind("end");
      if (word != std::string::npos) {
        auto matching = marker;
        matching.replace(word, 3, "begin");
        if (name_before.find(matching) != std::string::npos)
          return marker;
      }
      end = open;
    }
    return {};
  }();
  if (tagged_close.empty())
    return Fail(calls->source.begin,
                "tool envelope has no literal closing boundary");
  out->tools.close = tagged_close;
  if (envelope_end != std::string::npos &&
      name_before.find('{', envelope_end) != std::string::npos) {
    out->tools.kind = TextToolKind::JsonEnvelope;
    out->tools.name_field = JsonField(name_before);
    out->tools.arguments_field =
        JsonField(Before(calls->body, TextCapture::Arguments));
    if (out->tools.name_field.empty() || out->tools.arguments_field.empty())
      return Fail(calls->source.begin,
                  "JSON tool envelope lacks literal name/argument field paths");
  } else {
    const auto inner = name_before.rfind('<');
    out->tools.kind = inner != std::string::npos &&
                              name_before.find('=', inner) != std::string::npos
                          ? TextToolKind::TaggedNamed
                          : TextToolKind::TaggedKeyValue;
    if (!FindCapture(wire, TextCapture::RepeatArguments))
      return Fail(calls->source.begin,
                  "tagged tool call lacks a supported argument repetition");
  }
  out->evidence.push_back(calls->source);
  return true;
}

bool Analysis::QualifyRetentionStreams(
    std::vector<TextFormatAlternative> *formats,
    const std::vector<const Path *> &sources) {
  auto ordinary_guards = [&](const Path &path) {
    std::vector<Expr> result;
    for (const auto &guard : path.guards) {
      bool retention = false;
      for (const auto &[offset, decision] : path.retention) {
        const auto retained = decision.selected
                                  ? decision.predicate
                                  : MakeUnary("not", decision.predicate);
        retention |= SameExpressionIgnoringLocations(guard, retained);
      }
      if (!retention)
        result.push_back(guard);
    }
    return result;
  };
  for (size_t receiver = 0; receiver < formats->size(); ++receiver) {
    auto &plain = (*formats)[receiver];
    const auto *source = sources[receiver];
    if (!source || source->retention.size() != 1 ||
        !plain.reasoning_open.empty() ||
        HasCapture(plain.assistant_pattern, TextCapture::Reasoning))
      continue;
    const auto &[choice, retention] = *source->retention.begin();
    if (retention.keeps)
      continue;
    const TextFormatAlternative *frame = nullptr;
    for (size_t donor = 0; donor < formats->size(); ++donor) {
      const auto *other_source = sources[donor];
      const auto &other = (*formats)[donor];
      if (!other_source || other_source->emission != source->emission ||
          other_source->retention.size() != 1 ||
          !other_source->retention.count(choice))
        continue;
      const auto &other_retention = other_source->retention.at(choice);
      if (!other_retention.keeps ||
          other_retention.search != retention.search ||
          other_retention.selected == retention.selected ||
          !SameExpressionIgnoringLocations(other_retention.predicate,
                                           retention.predicate) ||
          !SameGuards(ordinary_guards(*source),
                      ordinary_guards(*other_source)) ||
          other.reasoning_open.empty() || other.reasoning_close.empty() ||
          !HasCapture(other.assistant_pattern, TextCapture::Reasoning) ||
          plain.assistant_header != other.assistant_header ||
          plain.frame_suffix != other.frame_suffix ||
          plain.tools.kind != other.tools.kind ||
          plain.tools.open != other.tools.open ||
          plain.tools.close != other.tools.close ||
          plain.tools.name_field != other.tools.name_field ||
          plain.tools.arguments_field != other.tools.arguments_field)
        continue;
      if (frame && (frame->reasoning_open != other.reasoning_open ||
                    frame->reasoning_close != other.reasoning_close))
        return Fail(
            choice,
            "historical retention siblings have ambiguous stream reasoning frames");
      frame = &other;
    }
    if (frame) {
      plain.reasoning_open = frame->reasoning_open;
      plain.reasoning_close = frame->reasoning_close;
      plain.reasoning_after_open = frame->reasoning_after_open;
      plain.reasoning_before_close = frame->reasoning_before_close;
      plain.reasoning_after_close = frame->reasoning_after_close;
      plain.evidence.insert(plain.evidence.end(), frame->evidence.begin(),
                            frame->evidence.end());
    }
  }
  return true;
}

bool Analysis::Merge(const TextFormatAlternative &from,
                     TextFormatAlternative *to) {
  if ((HasStatementError(from.assistant_pattern) ||
       HasStatementError(to->assistant_pattern)) &&
      !SameErrorPattern(from.assistant_pattern, to->assistant_pattern))
    return Fail(0, "cannot merge distinct guarded source-statement errors");
  to->completion_guards.erase(
      std::remove_if(
          to->completion_guards.begin(), to->completion_guards.end(),
          [&](const Expr &guard) {
            return std::none_of(
                from.completion_guards.begin(), from.completion_guards.end(),
                [&](const Expr &other) {
                  return SameExpressionIgnoringLocations(guard, other);
                });
          }),
      to->completion_guards.end());
  to->ambiguous_bare_json_tools |= from.ambiguous_bare_json_tools;
  if (from.historical_single_call) {
    if (to->historical_single_call &&
        to->historical_frame_suffix != from.historical_frame_suffix)
      return Fail(0,
                  "historical call alternatives have different frame suffixes");
    to->historical_single_call = true;
    to->historical_frame_suffix = from.historical_frame_suffix;
  }
  if (to->reasoning_open.empty()) {
    to->reasoning_open = from.reasoning_open;
    to->reasoning_close = from.reasoning_close;
    to->reasoning_after_open = from.reasoning_after_open;
    to->reasoning_before_close = from.reasoning_before_close;
    to->reasoning_after_close = from.reasoning_after_close;
    to->reasoning_message = from.reasoning_message;
    to->content_entry = from.content_entry;
    if (!from.reasoning_open.empty())
      to->assistant_pattern = from.assistant_pattern;
  } else if (!from.reasoning_open.empty() &&
             (to->reasoning_open != from.reasoning_open ||
              to->reasoning_close != from.reasoning_close ||
              to->reasoning_message != from.reasoning_message ||
              ((to->reasoning_message || from.reasoning_message) &&
               (to->assistant_header != from.assistant_header ||
                to->content_entry != from.content_entry)))) {
    return Fail(
        from.evidence.empty() ? 0 : from.evidence[0].begin,
        "future-dependent reasoning frames are not structurally unique");
  }
  if (to->tools.kind == TextToolKind::None)
    to->tools = from.tools;
  else if (from.tools.kind != TextToolKind::None &&
           (to->tools.kind != from.tools.kind ||
            to->tools.open != from.tools.open ||
            to->tools.close != from.tools.close ||
            to->tools.name_field != from.tools.name_field ||
            to->tools.arguments_field != from.tools.arguments_field))
    return Fail(
        0,
        "future-dependent tool formats require disjoint structural alternatives");
  if (to->assistant_header.empty())
    to->assistant_header = from.assistant_header;
  if (to->frame_suffix.empty())
    to->frame_suffix = from.frame_suffix;
  std::set<std::string> endings(to->frame_endings.begin(),
                                to->frame_endings.end());
  endings.insert(from.frame_endings.begin(), from.frame_endings.end());
  to->frame_endings.assign(endings.begin(), endings.end());
  to->evidence.insert(to->evidence.end(), from.evidence.begin(),
                      from.evidence.end());
  return true;
}

} // namespace hrx::text::analysis::internal
