// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/analysis/format_analysis_internal.h"

#include "lib/jinja/analysis.h"
#include "lib/jinja/source_template.h"

#include <algorithm>
#include <utility>

namespace hrx::text::analysis::internal {

// Temporary analysis work, never part of the emitted parser's interface.
namespace {

struct TaggedStep {
  TextCapture capture;
  std::string literal;
  std::vector<TaggedStep> body;
  TextValueCodec codec;
  const Expr *arguments = nullptr;
};

} // namespace

static void AppendTaggedStep(TaggedStep step, std::vector<TaggedStep> *out) {
  if (step.capture == TextCapture::Literal && step.literal.empty())
    return;
  if (step.capture == TextCapture::Literal && !out->empty() &&
      out->back().capture == TextCapture::Literal)
    out->back().literal += step.literal;
  else
    out->push_back(std::move(step));
}
static bool SameTaggedSteps(const std::vector<TaggedStep> &a,
                            const std::vector<TaggedStep> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].capture != b[i].capture || a[i].literal != b[i].literal ||
        !SameCodec(a[i].codec, b[i].codec) ||
        !SameTaggedSteps(a[i].body, b[i].body))
      return false;
  return true;
}

// Choices may collapse only when their complete wire structure is invariant.
// Value choices retain their exact expressions for the one codec classifier.
static bool TaggedSteps(const Parts &parts, const TextFormatAnalysis &analysis,
                        std::string_view opener, std::vector<TaggedStep> *out,
                        std::string *error) {
  for (const auto &part : parts) {
    const auto contains = [&](TextCapture capture) {
      return part.capture == capture || HasCapture(part.body, capture) ||
             HasCapture(part.otherwise, capture);
    };
    const bool value = contains(TextCapture::ArgumentValue) &&
                       !contains(TextCapture::ArgumentKey) &&
                       !contains(TextCapture::FunctionName) &&
                       !contains(TextCapture::RepeatArguments);
    if (value) {
      TaggedStep step{TextCapture::ArgumentValue, {}, {}};
      if (!ClassifyTextValueCodec(part, analysis, &step.codec, error))
        return false;
      AppendTaggedStep(std::move(step), out);
    } else if (part.capture == TextCapture::Literal ||
               part.capture == TextCapture::FunctionName ||
               part.capture == TextCapture::ArgumentKey) {
      if (part.capture != TextCapture::Literal) {
        TextValueCodec codec;
        if (!ClassifyTextValueCodec(part, analysis, &codec, error))
          return false;
        if (codec.wire != TextValueWire::RawScalar || codec.trim) {
          *error = "tagged names require a direct source capture";
          return false;
        }
      }
      AppendTaggedStep({part.capture, part.literal, {}}, out);
    } else if (part.capture == TextCapture::RepeatArguments) {
      TaggedStep step{part.capture, {}, {}};
      if (!TaggedSteps(part.body, analysis, {}, &step.body, error))
        return false;
      AppendTaggedStep(std::move(step), out);
    } else if (part.capture == TextCapture::Expression) {
      if (!TaggedSteps(part.body, analysis, opener, out, error))
        return false;
    } else if (part.capture == TextCapture::Choice) {
      if (part.HasBodyError() || part.HasOtherwiseError()) {
        if (part.HasBodyError() && part.HasOtherwiseError()) {
          *error = "tagged source has no successful wire arm";
          return false;
        }
        const auto &success = !part.HasBodyError() ? part.body : part.otherwise;
        if (!TaggedSteps(success, analysis, opener, out, error))
          return false;
        continue;
      }
      std::vector<TaggedStep> yes, no;
      if (!TaggedSteps(part.body, analysis, opener, &yes, error) ||
          !TaggedSteps(part.otherwise, analysis, opener, &no, error))
        return false;
      auto outside_whitespace = [&](std::vector<TaggedStep> *steps) {
        if (opener.empty() || steps->empty() ||
            steps->front().capture != TextCapture::Literal)
          return;
        auto &literal = steps->front().literal;
        const auto stripped = TrimTaggedLeft(literal);
        if (stripped.empty() || stripped.substr(0, opener.size()) == opener)
          literal = std::string(stripped);
        if (literal.empty())
          steps->erase(steps->begin());
      };
      outside_whitespace(&yes);
      outside_whitespace(&no);
      // The repetition already includes its zero-argument case.
      if (yes.empty() && no.size() == 1 &&
          no[0].capture == TextCapture::RepeatArguments)
        yes = no;
      if (no.empty() && yes.size() == 1 &&
          yes[0].capture == TextCapture::RepeatArguments)
        no = yes;
      if (!SameTaggedSteps(yes, no)) {
        *error = "tagged response choices require an invariant wire structure";
        return false;
      }
      for (auto &step : yes)
        AppendTaggedStep(std::move(step), out);
    } else {
      *error = "tagged source contains an unsupported structural capture";
      return false;
    }
  }
  return true;
}

// A generated tagged call receives an argument map. Keep the historical
// string/null branches in the render recipe, but use the mapping branch to
// qualify the decoder's wire.
bool DescribeTagged(const TextToolFormat &tools,
                    const TextFormatAnalysis &analysis, TextTaggedFormat *out,
                    std::string *error, std::string_view header) {
  auto body = MappingArgumentBody(tools.call_body, analysis);
  if (!header.empty()) {
    if (body.empty() || body.back().capture != TextCapture::Choice) {
      *error = "message calls require a terminal last-call literal choice";
      return false;
    }
    const auto &ending = body.back();
    auto predicate = ending.predicate;
    bool invert = false;
    if (predicate.kind == Expr::Kind::Unary && predicate.text == "not" &&
        predicate.args.size() == 1) {
      invert = true;
      predicate = predicate.args.front();
    }
    const auto binding = analysis.predicate_bindings.find(predicate.text);
    if (predicate.kind != Expr::Kind::Name ||
        binding == analysis.predicate_bindings.end() ||
        binding->second != TextCapture::RepeatLast || ending.HasBodyError() ||
        ending.HasOtherwiseError()) {
      *error = "message call ending must depend only on its call's last fact";
      return false;
    }
    auto literal = [](const Parts &parts, std::string *bytes) {
      for (const auto &part : parts) {
        if (part.capture != TextCapture::Literal)
          return false;
        *bytes += part.literal;
      }
      return !bytes->empty();
    };
    if (!literal(invert ? ending.body : ending.otherwise,
                 &out->intermediate_suffix) ||
        !literal(invert ? ending.otherwise : ending.body, &out->final_suffix)) {
      *error = "message call endings require nonempty literal arms";
      return false;
    }
    out->restore_header = std::string(header);
    body.pop_back();
  }
  std::vector<TaggedStep> call;
  if (!TaggedSteps(body, analysis, tools.open, &call, error))
    return false;
  const TaggedStep *name = nullptr, *repeat = nullptr;
  int position = 0;
  for (const auto &step : call) {
    if (step.capture == TextCapture::FunctionName && position == 0) {
      name = &step;
      position = 1;
    } else if (step.capture == TextCapture::FunctionName && position == 1 &&
               !header.empty() && !out->after_name.empty()) {
      out->name_echoes.push_back(std::move(out->after_name));
      out->after_name.clear();
    } else if (step.capture == TextCapture::RepeatArguments && position == 1) {
      repeat = &step;
      position = 2;
    } else if (step.capture == TextCapture::Literal) {
      (position == 0   ? out->before_name
       : position == 1 ? out->after_name
                       : out->after_arguments) += step.literal;
    } else {
      *error =
          "tagged call requires one name followed by one argument repetition";
      return false;
    }
  }
  if (!name || !repeat || tools.open.empty() || tools.close.empty()) {
    *error = "tagged call requires bounded call and argument structure";
    return false;
  }
  out->before_name = std::string(TrimTaggedLeft(out->before_name));
  const auto entry = std::string(header) + tools.open;
  if (out->before_name.substr(0, entry.size()) != entry ||
      (!header.empty() &&
       (out->before_name != entry || out->name_echoes.empty() ||
        out->after_name.empty()))) {
    *error = "tagged call does not begin at its selected tool entry";
    return false;
  }
  position = 0;
  const TextValueCodec *value = nullptr;
  for (const auto &step : repeat->body) {
    if (step.capture == TextCapture::ArgumentKey && position == 0) {
      position = 1;
    } else if (step.capture == TextCapture::ArgumentValue && position == 1) {
      value = &step.codec;
      position = 2;
    } else if (step.capture == TextCapture::Literal) {
      (position == 0   ? out->before_key
       : position == 1 ? out->after_key
                       : out->after_value) += step.literal;
    } else {
      *error = "tagged argument requires one key and one bounded value";
      return false;
    }
  }
  if (!value || TrimTagged(out->before_key).empty() ||
      TrimTagged(out->after_key).empty() ||
      TrimTagged(out->after_value).empty() ||
      TrimTagged(out->after_arguments).empty()) {
    *error = "tagged captures require nonempty structural boundaries";
    return false;
  }
  if (value->wire == TextValueWire::QuotedStringJsonContainersElseScalar) {
    *error = "quoted string values require the call-notation decoder";
    return false;
  }
  out->value_codec = *value;
  return true;
}

// A finite source proof, not a renderer: recurrence is accepted only for an
// immediate child with unchanged literal controls. Native Jinja executes it.
namespace {

class JsonLikeProof {
  enum Kind { String, Null, Boolean, Number, List, Map };
  enum AtomKind { Literal, Value, Key, Bool, Items, Entries, Child };
  using Atom = std::pair<AtomKind, std::string>;
  using Atoms = std::vector<Atom>;
  using Flags = std::map<std::string, bool>;

public:
  JsonLikeProof(const Node &macro, Flags controls)
      : macro_(macro), controls_(std::move(controls)) {}
  bool Run(TextValueCodec *out) {
    if (macro_.parameters.empty())
      return false;
    subject_ = macro_.parameters.front();
    std::set<std::string> bound{subject_, macro_.text, "namespace", "loop"};
    for (const auto &control : controls_)
      bound.insert(control.first);
    for (const auto &parameter : macro_.parameters)
      if (parameter == macro_.text || parameter == "namespace" ||
          parameter == "loop")
        return false;
    if (!Syntax(macro_.body, bound, {}))
      return false;
    TextValueCodec codec;
    for (Kind kind : {String, Null, Boolean, Number, List, Map}) {
      kind_ = kind;
      Flags flags = controls_;
      Atoms atoms;
      if (!Nodes(macro_.body, &flags, &atoms, false))
        return false;
      if (kind == String) {
        if (atoms.size() != 3 || atoms[0].first != Literal ||
            atoms[1] != Atom{Value, ""} || atoms[2].first != Literal)
          return false;
        codec.string_open = atoms[0].second;
        codec.string_close = atoms[2].second;
      } else {
        Atoms expected;
        if (kind == Null) {
          // A direct null subject is stringified by the native Jinja renderer
          // as None. Also admit an explicit literal with the same semantics.
          codec.python_none =
              atoms == Atoms{{Value, ""}} || atoms == Atoms{{Literal, "None"}};
          if (codec.python_none)
            continue;
          Add(&expected, Literal, "null");
        }
        if (kind == Boolean)
          Add(&expected, Bool);
        if (kind == Number)
          Add(&expected, Value);
        if (kind == List) {
          Add(&expected, Literal, "[");
          Add(&expected, Items);
          Add(&expected, Literal, "]");
        }
        if (kind == Map) {
          Add(&expected, Literal, "{");
          Add(&expected, Entries);
          Add(&expected, Literal, "}");
        }
        if (atoms != expected)
          return false;
      }
    }
    auto frame = [](const std::string &value) {
      return !value.empty() &&
             std::string("{}[],:-0123456789tfn \t\r\n\"").find(value[0]) ==
                 std::string::npos;
    };
    if (!frame(codec.string_open) || !frame(codec.string_close))
      return false;
    codec.wire = TextValueWire::JsonLike;
    *out = std::move(codec);
    return true;
  }

private:
  static bool Named(const Expr &e, std::string_view name) {
    return e.kind == Expr::Kind::Name && e.text == name;
  }
  static void Add(Atoms *out, AtomKind kind, std::string bytes = {}) {
    if (kind == Literal && bytes.empty())
      return;
    if (kind == Literal && !out->empty() && out->back().first == Literal)
      out->back().second += bytes;
    else
      out->emplace_back(kind, std::move(bytes));
  }
  static void AppendAtoms(Atoms *out, const Atoms &values) {
    for (const auto &value : values)
      Add(out, value.first, value.second);
  }
  // Check all branches, including ones excluded by a literal control. Only
  // parameters and lexically local loop/namespace values may be captured.
  bool Syntax(const std::vector<Node> &nodes, std::set<std::string> bound,
              std::set<std::string> namespaces) const {
    for (const auto &node : nodes) {
      bool local = true;
      jinja::VisitSyntax(node.expression, [&](const Expr &e) {
        if (e.kind == Expr::Kind::Name && !bound.count(e.text))
          local = false;
      });
      if (!local || node.predicate || !node.defaults.empty())
        return false;
      if (node.kind == Node::Kind::Set) {
        const auto dot = node.text.find('.');
        if (dot == std::string::npos) {
          if (bound.count(node.text) ||
              node.expression.kind != Expr::Kind::Call ||
              node.expression.args.empty() ||
              !Named(node.expression.args[0], "namespace"))
            return false;
          bound.insert(node.text);
          namespaces.insert(node.text);
        } else if (!namespaces.count(node.text.substr(0, dot)))
          return false;
      } else if (node.kind == Node::Kind::For) {
        auto inner = bound;
        const auto comma = node.text.find(',');
        for (const auto &name :
             {node.text.substr(0, comma), comma == std::string::npos
                                              ? std::string()
                                              : node.text.substr(comma + 1)}) {
          if (name.empty())
            continue;
          if (bound.count(name) || !inner.insert(name).second)
            return false;
        }
        if (!node.otherwise.empty() ||
            !Syntax(node.body, std::move(inner), namespaces))
          return false;
        continue;
      } else if (node.kind != Node::Kind::If &&
                 node.kind != Node::Kind::Output &&
                 node.kind != Node::Kind::Text)
        return false;
      if (!Syntax(node.body, bound, namespaces) ||
          !Syntax(node.otherwise, bound, namespaces))
        return false;
    }
    return true;
  }
  std::optional<bool> Predicate(const Expr &e, const Flags &flags) const {
    if (e.kind == Expr::Kind::Boolean)
      return e.text == "true";
    if (e.kind == Expr::Kind::Name) {
      const auto it = flags.find(e.text);
      if (it != flags.end())
        return it->second;
    }
    if (e.kind == Expr::Kind::GetAttr && e.args.size() == 1 &&
        e.args[0].kind == Expr::Kind::Name) {
      const auto it = flags.find(e.args[0].text + '.' + e.text);
      if (it != flags.end())
        return it->second;
    }
    if (e.kind == Expr::Kind::Unary && e.text == "not" && e.args.size() == 1) {
      if (const auto value = Predicate(e.args[0], flags))
        return !*value;
    }
    if (e.kind == Expr::Kind::Test && e.args.size() == 1 &&
        Named(e.args[0], subject_)) {
      if (e.text == "string")
        return kind_ == String;
      if (e.text == "none")
        return kind_ == Null;
      if (e.text == "boolean")
        return kind_ == Boolean;
      if (e.text == "number")
        return kind_ == Number || kind_ == Boolean;
      if (e.text == "mapping")
        return kind_ == Map;
      if (e.text == "sequence" || e.text == "iterable")
        return kind_ == String || kind_ == List || kind_ == Map;
    }
    return std::nullopt;
  }
  bool RecursiveChild(const Expr &call) const {
    if (child_.empty() || call.args.empty() ||
        !Named(call.args[0], macro_.text))
      return false;
    std::vector<const Expr *> actual(macro_.parameters.size());
    size_t positional = 0;
    bool keyword_seen = false;
    for (size_t i = 1; i < call.args.size(); ++i) {
      size_t parameter;
      if (i < call.keywords.size() && !call.keywords[i].empty()) {
        keyword_seen = true;
        parameter = std::find(macro_.parameters.begin(),
                              macro_.parameters.end(), call.keywords[i]) -
                    macro_.parameters.begin();
      } else {
        if (keyword_seen)
          return false;
        parameter = positional++;
      }
      if (parameter >= actual.size() || actual[parameter])
        return false;
      actual[parameter] = &call.args[i];
    }
    if (!actual[0] || !Named(*actual[0], child_))
      return false;
    const auto first_default =
        macro_.parameters.size() - macro_.defaults.size();
    for (size_t p = 1; p < actual.size(); ++p) {
      const Expr *value = actual[p];
      if (!value) {
        if (p < first_default)
          return false;
        value = &macro_.defaults[p - first_default];
        if (value->kind != Expr::Kind::Boolean)
          return false;
      }
      const auto boolean = Predicate(*value, controls_);
      if (!boolean || *boolean != controls_.at(macro_.parameters[p]))
        return false;
    }
    return true;
  }
  bool Expression(const Expr &e, const Flags &flags, Atoms *out) {
    if (e.kind == Expr::Kind::String) {
      Add(out, Literal, e.text);
      return true;
    }
    if (Named(e, subject_)) {
      Add(out, Value);
      return true;
    }
    if (!key_.empty() && Named(e, key_)) {
      Add(out, Key);
      return true;
    }
    if (e.kind == Expr::Kind::Binary && (e.text == "+" || e.text == "~") &&
        e.args.size() == 2) {
      // '+' is not a string coercion for a numeric subject, even if one
      // literal operand is empty and would disappear from the atom sequence.
      if (kind_ == Number && e.text == "+")
        return false;
      return Expression(e.args[0], flags, out) &&
             Expression(e.args[1], flags, out);
    }
    if (e.kind == Expr::Kind::Conditional && e.args.size() == 3) {
      if (kind_ == Boolean && Named(e.args[0], subject_) &&
          e.args[1].kind == Expr::Kind::String && e.args[1].text == "true" &&
          e.args[2].kind == Expr::Kind::String && e.args[2].text == "false") {
        Add(out, Bool);
        return true;
      }
      if (const auto choice = Predicate(e.args[0], flags))
        return Expression(e.args[*choice ? 1 : 2], flags, out);
      return false;
    }
    if (e.kind == Expr::Kind::Call && RecursiveChild(e)) {
      Add(out, Child);
      return true;
    }
    return false;
  }
  bool Nodes(const std::vector<Node> &nodes, Flags *flags, Atoms *out,
             bool in_loop) {
    for (const auto &node : nodes) {
      const auto &e = node.expression;
      if (node.kind == Node::Kind::Text)
        Add(out, Literal, node.text);
      else if (node.kind == Node::Kind::Output) {
        if (!Expression(e, *flags, out))
          return false;
      } else if (node.kind == Node::Kind::If) {
        const auto choice = Predicate(e, *flags);
        if (!choice ||
            !Nodes(*choice ? node.body : node.otherwise, flags, out, in_loop))
          return false;
      } else if (node.kind == Node::Kind::Set) {
        if (!in_loop && e.kind == Expr::Kind::Call && !e.args.empty() &&
            Named(e.args[0], "namespace") &&
            node.text.find('.') == std::string::npos) {
          for (size_t i = 1; i < e.args.size(); ++i) {
            if (e.args[i].kind != Expr::Kind::Boolean ||
                i >= e.keywords.size() || e.keywords[i].empty() ||
                !flags
                     ->emplace(node.text + '.' + e.keywords[i],
                               e.args[i].text == "true")
                     .second)
              return false;
          }
        } else if (in_loop && flags->count(node.text) &&
                   !controls_.count(node.text) && e.kind == Expr::Kind::Boolean)
          (*flags)[node.text] = e.text == "true";
        else
          return false;
      } else if (node.kind == Node::Kind::For && !in_loop && !node.predicate &&
                 node.otherwise.empty()) {
        if (!Loop(node, flags, out))
          return false;
      } else
        return false;
    }
    return true;
  }
  bool Loop(const Node &node, Flags *flags, Atoms *out) {
    if (kind_ == Map) {
      const auto &e = node.expression;
      if (e.kind != Expr::Kind::Filter ||
          !(jinja::internal::DictSortCase(e) ||
            (e.text == "items" && e.args.size() == 1)) ||
          (e.text != "dictsort" && e.text != "items") ||
          !Named(e.args[0], subject_))
        return false;
      const auto comma = node.text.find(',');
      if (comma == std::string::npos || comma != node.text.rfind(','))
        return false;
      key_ = node.text.substr(0, comma);
      child_ = node.text.substr(comma + 1);
    } else if (kind_ == List) {
      if (!Named(node.expression, subject_) ||
          node.text.find(',') != std::string::npos)
        return false;
      child_ = node.text;
    } else
      return false;
    // A two-state separator has an initial and stable state. Check singleton,
    // first/middle/last emissions and that another middle step cannot change
    // it.
    auto iteration = [&](Flags *state, bool last, Atoms *atoms) {
      (*state)["loop.last"] = last;
      return Nodes(node.body, state, atoms, true);
    };
    Flags first = *flags, single = *flags;
    Atoms a, b, c, d;
    if (!iteration(&single, true, &d) || !iteration(&first, false, &a))
      return false;
    Flags middle = first;
    if (!iteration(&middle, false, &b) || middle != first)
      return false;
    Flags last = middle;
    if (!iteration(&last, true, &c))
      return false;
    Atoms item;
    if (kind_ == Map) {
      Add(&item, Key);
      Add(&item, Literal, ":");
    }
    Add(&item, Child);
    Atoms two = a;
    AppendAtoms(&two, c);
    Atoms expected = item;
    Add(&expected, Literal, ",");
    AppendAtoms(&expected, item);
    if (d != item || two != expected)
      return false;
    Atoms three = a;
    AppendAtoms(&three, b);
    AppendAtoms(&three, c);
    Add(&expected, Literal, ",");
    AppendAtoms(&expected, item);
    if (three != expected)
      return false;
    // No post-loop value of a flag is assumed for an arbitrary empty/nonempty
    // loop. A later flag read therefore cannot accidentally prove more source.
    *flags = controls_;
    key_.clear();
    child_.clear();
    Add(out, kind_ == Map ? Entries : Items);
    return true;
  }
  const Node &macro_;
  Flags controls_;
  std::string subject_, key_, child_;
  Kind kind_ = String;
};

// Project source type/loop guards only to describe the generated mapping wire.
// The original parts, including STRING/NULL history arms, remain intact.
enum class JsonLikeArguments { Mapping, String, Null };

} // namespace

const Expr *EmptyArgumentFallback(const Expr &expression) {
  if (expression.kind != Expr::Kind::Conditional ||
      expression.args.size() != 3 ||
      expression.args[2].kind != Expr::Kind::Dict ||
      !expression.args[2].args.empty())
    return nullptr;
  const auto &guard = expression.args[0], &subject = expression.args[1];
  const auto self = [&](const Expr &value) {
    return SameExpressionIgnoringLocations(value, subject);
  };
  if (self(guard) ||
      (IsBinary(guard, "and") && guard.args[0].kind == Expr::Kind::Test &&
       guard.args[0].text == "defined" && guard.args[0].args.size() == 1 &&
       self(guard.args[0].args[0]) && self(guard.args[1])))
    return &subject;
  return nullptr;
}
static std::optional<bool> JsonLikePredicate(const Expr &e,
                                             const TextFormatAnalysis &analysis,
                                             JsonLikeArguments arguments,
                                             std::optional<bool> first,
                                             std::optional<bool> last) {
  if (e.kind == Expr::Kind::Boolean)
    return e.text == "true";
  if (e.kind == Expr::Kind::Name) {
    const auto found = analysis.predicate_bindings.find(e.text);
    if (found != analysis.predicate_bindings.end()) {
      if (found->second == TextCapture::RepeatFirst)
        return first;
      if (found->second == TextCapture::RepeatLast ||
          found->second == TextCapture::ArgumentLast)
        return last;
    }
  }
  if (e.kind == Expr::Kind::Unary && e.text == "not" && e.args.size() == 1) {
    if (auto value =
            JsonLikePredicate(e.args[0], analysis, arguments, first, last))
      return !*value;
  }
  if (e.kind == Expr::Kind::Binary && e.args.size() == 2 &&
      (e.text == "and" || e.text == "or")) {
    const auto left =
        JsonLikePredicate(e.args[0], analysis, arguments, first, last);
    if (!left)
      return std::nullopt;
    if (*left == (e.text == "or"))
      return left;
    return JsonLikePredicate(e.args[1], analysis, arguments, first, last);
  }
  if (e.kind == Expr::Kind::Test && e.args.size() == 1) {
    const Expr *subject = &e.args[0];
    if (const auto *fallback = EmptyArgumentFallback(*subject)) {
      // A mapping remains a mapping whether empty or nonempty. A STRING
      // fallback is value-dependent, so that world must stay unknown.
      if (arguments != JsonLikeArguments::Mapping)
        return std::nullopt;
      subject = fallback;
    }
    if (subject->kind != Expr::Kind::Name)
      return std::nullopt;
    const auto found = analysis.predicate_bindings.find(subject->text);
    if (found != analysis.predicate_bindings.end() &&
        found->second == TextCapture::Arguments) {
      if (e.text == "mapping")
        return arguments == JsonLikeArguments::Mapping;
      if (e.text == "string")
        return arguments == JsonLikeArguments::String;
      if (e.text == "iterable" || e.text == "sequence")
        return arguments != JsonLikeArguments::Null;
      if (e.text == "none")
        return arguments == JsonLikeArguments::Null;
      if (e.text == "defined")
        return true;
      if (e.text == "undefined")
        return false;
    }
  }
  return std::nullopt;
}
Parts MappingArgumentBody(const Parts &parts,
                          const TextFormatAnalysis &analysis) {
  Parts body;
  for (auto part : parts) {
    const auto &test = part.predicate;
    if (part.capture == TextCapture::Choice) {
      const auto choice =
          JsonLikePredicate(test, analysis, JsonLikeArguments::Mapping,
                            std::nullopt, std::nullopt);
      if (choice &&
          !(*choice ? part.HasBodyError() : part.HasOtherwiseError())) {
        auto arm =
            MappingArgumentBody(*choice ? part.body : part.otherwise, analysis);
        for (auto &item : arm)
          Append(&body, std::move(item));
        continue;
      }
    }
    part.body = MappingArgumentBody(part.body, analysis);
    part.otherwise = MappingArgumentBody(part.otherwise, analysis);
    Append(&body, std::move(part));
  }
  return body;
}
static bool JsonLikeSteps(const Parts &parts,
                          const TextFormatAnalysis &analysis,
                          JsonLikeArguments arguments, bool first, bool last,
                          std::vector<TaggedStep> *out, bool *rejected) {
  for (const auto &part : parts) {
    if ((HasCapture(part.body, TextCapture::ArgumentValue) ||
         HasCapture(part.otherwise, TextCapture::ArgumentValue)) &&
        !HasCapture(part.body, TextCapture::RepeatArguments) &&
        !HasCapture(part.otherwise, TextCapture::RepeatArguments) &&
        !HasCapture(part.body, TextCapture::ArgumentKey) &&
        !HasCapture(part.otherwise, TextCapture::ArgumentKey)) {
      TaggedStep step{TextCapture::ArgumentValue, {}, {}};
      std::string error;
      if (!ClassifyTextValueCodec(part, analysis, &step.codec, &error))
        return false;
      AppendTaggedStep(std::move(step), out);
      continue;
    }
    if (part.capture == TextCapture::Choice) {
      const auto choice =
          JsonLikePredicate(part.predicate, analysis, arguments, first, last);
      if (!choice) {
        const bool content_body = HasCapture(part.body, TextCapture::Content);
        const bool content_other =
            HasCapture(part.otherwise, TextCapture::Content);
        const auto tool_shape = [](const Parts &arm) {
          return HasCapture(arm, TextCapture::FunctionName) &&
                 HasCapture(arm, TextCapture::Arguments);
        };
        if (content_body != content_other && tool_shape(part.body) &&
            tool_shape(part.otherwise)) {
          const auto &tool_only = content_body ? part.otherwise : part.body;
          if (!JsonLikeSteps(tool_only, analysis, arguments, first, last, out,
                             rejected))
            return false;
          if (*rejected)
            return true;
          continue;
        }
        // STRING history may transform argument bytes without changing the
        // surrounding call shape. Keep both original native forward arms.
        const auto argument_only = [&](auto &&self, const Expr &expr) -> bool {
          if (expr.kind == Expr::Kind::Call)
            return false;
          if (expr.kind == Expr::Kind::Name) {
            const auto binding = analysis.predicate_bindings.find(expr.text);
            return binding != analysis.predicate_bindings.end() &&
                   binding->second == TextCapture::Arguments;
          }
          return std::all_of(
              expr.args.begin(), expr.args.end(),
              [&](const auto &child) { return self(self, child); });
        };
        std::vector<TaggedStep> yes, no;
        bool yes_error = false, no_error = false;
        if (arguments != JsonLikeArguments::String || part.HasBodyError() ||
            part.HasOtherwiseError() ||
            !argument_only(argument_only, part.predicate) ||
            !JsonLikeSteps(part.body, analysis, arguments, first, last, &yes,
                           &yes_error) ||
            !JsonLikeSteps(part.otherwise, analysis, arguments, first, last,
                           &no, &no_error) ||
            yes_error || no_error || !SameTaggedSteps(yes, no)) {
          return false;
        }
        for (auto &step : yes)
          AppendTaggedStep(std::move(step), out);
        continue;
      }
      if (*choice ? part.HasBodyError() : part.HasOtherwiseError()) {
        *rejected = true;
        return true;
      }
      if (!JsonLikeSteps(*choice ? part.body : part.otherwise, analysis,
                         arguments, first, last, out, rejected))
        return false;
      if (*rejected)
        return true;
    } else if (part.capture == TextCapture::RepeatArguments) {
      TaggedStep step{part.capture, {}, {}};
      if (!JsonLikeSteps(part.body, analysis, arguments, first, last,
                         &step.body, rejected))
        return false;
      if (*rejected)
        return true;
      out->push_back(std::move(step));
    } else if (part.capture == TextCapture::Literal ||
               part.capture == TextCapture::FunctionName ||
               part.capture == TextCapture::Arguments ||
               part.capture == TextCapture::ArgumentKey ||
               part.capture == TextCapture::ArgumentValue) {
      TaggedStep step{part.capture, part.literal, {}};
      std::string error;
      if (part.capture == TextCapture::Arguments)
        step.arguments = &part.value_expression;
      if (part.capture != TextCapture::Literal &&
          part.capture != TextCapture::Arguments &&
          !ClassifyTextValueCodec(part, analysis, &step.codec, &error))
        return false;
      AppendTaggedStep(std::move(step), out);
    } else {
      return false;
    }
  }
  return true;
}
static bool SplitJsonLike(const std::vector<TaggedStep> &steps,
                          TextTaggedFormat *shape,
                          const std::vector<TaggedStep> **entries) {
  int position = 0;
  for (const auto &step : steps) {
    if (step.capture == TextCapture::Literal)
      (position == 0   ? shape->before_name
       : position == 1 ? shape->after_name
                       : shape->after_arguments) += step.literal;
    else if (step.capture == TextCapture::FunctionName && position == 0 &&
             step.codec.wire == TextValueWire::RawScalar && !step.codec.trim)
      position = 1;
    else if (step.capture == TextCapture::RepeatArguments && position == 1) {
      *entries = &step.body;
      position = 2;
    } else
      return false;
  }
  return position == 2 && shape->after_name == "{" &&
         shape->after_arguments.size() > 1 && shape->after_arguments[0] == '}';
}
bool DescribeJsonLike(TextToolFormat *tools,
                      const TextFormatAnalysis &analysis) {
  std::vector<TaggedStep> singleton;
  bool rejected = false;
  if (!JsonLikeSteps(tools->call_body, analysis, JsonLikeArguments::Mapping,
                     true, true, &singleton, &rejected) ||
      rejected)
    return false;
  TextTaggedFormat shape;
  const std::vector<TaggedStep> *item = nullptr;
  if (!SplitJsonLike(singleton, &shape, &item) || !item || item->size() != 3 ||
      (*item)[0].capture != TextCapture::ArgumentKey ||
      (*item)[0].codec.wire != TextValueWire::RawScalar ||
      (*item)[0].codec.trim || (*item)[1].capture != TextCapture::Literal ||
      (*item)[1].literal != ":" ||
      (*item)[2].capture != TextCapture::ArgumentValue ||
      (*item)[2].codec.wire != TextValueWire::JsonLike)
    return false;
  shape.value_codec = (*item)[2].codec;
  auto project = [&](bool first, bool last, std::vector<TaggedStep> *entries) {
    std::vector<TaggedStep> steps;
    bool error = false;
    if (!JsonLikeSteps(tools->call_body, analysis, JsonLikeArguments::Mapping,
                       first, last, &steps, &error) ||
        error)
      return false;
    TextTaggedFormat candidate;
    const std::vector<TaggedStep> *body = nullptr;
    if (!SplitJsonLike(steps, &candidate, &body) || !body ||
        candidate.before_name != shape.before_name ||
        candidate.after_name != shape.after_name ||
        candidate.after_arguments != shape.after_arguments)
      return false;
    *entries = *body;
    return true;
  };
  std::vector<TaggedStep> first, middle, last;
  if (!project(true, false, &first) || !project(false, false, &middle) ||
      !project(false, true, &last))
    return false;
  auto append = [](auto *out, const auto &parts) {
    for (const auto &part : parts)
      AppendTaggedStep(part, out);
  };
  auto expected = *item;
  AppendTaggedStep({TextCapture::Literal, ",", {}}, &expected);
  append(&expected, *item);
  auto two = first;
  append(&two, last);
  if (!SameTaggedSteps(two, expected))
    return false;
  AppendTaggedStep({TextCapture::Literal, ",", {}}, &expected);
  append(&expected, *item);
  auto three = first;
  append(&three, middle);
  append(&three, last);
  if (!SameTaggedSteps(three, expected))
    return false;
  // Parts are specialized for native STRING/mapping calls. Original NULL
  // history stays in the source renderer; do not replay these Parts as NULL.
  for (auto domain : {JsonLikeArguments::String}) {
    std::vector<TaggedStep> history;
    bool error = false;
    if (!JsonLikeSteps(tools->call_body, analysis, domain, true, true, &history,
                       &error))
      return false;
    if (error)
      continue;
    std::string before, after;
    int position = 0;
    for (const auto &step : history) {
      if (step.capture == TextCapture::Literal)
        (position ? after : before) += step.literal;
      else if (step.capture == TextCapture::FunctionName && position == 0 &&
               step.codec.wire == TextValueWire::RawScalar && !step.codec.trim)
        position = 1;
      else if ((step.capture == TextCapture::Arguments ||
                step.capture == TextCapture::RepeatArguments) &&
               position == 1 && after == "{")
        position = 2;
      else
        return false;
    }
    if (before != shape.before_name ||
        after != shape.after_name + shape.after_arguments ||
        (domain == JsonLikeArguments::String && position != 2))
      return false;
  }
  const auto end = shape.before_name.find('>');
  if (shape.before_name.empty() || shape.before_name[0] != '<' ||
      end == std::string::npos)
    return false;
  tools->open = shape.before_name.substr(0, end + 1);
  tools->close = shape.after_arguments.substr(1);
  tools->kind = TextToolKind::JsonLikeMapping;
  tools->tagged = std::move(shape);
  return true;
}

// Recognize the complete finite wire, including both encodings of the same
// immutable call name and every JSON key/value/separator in the pair loop.
bool DescribeNamedJson(TextToolFormat *tools,
                       const TextFormatAnalysis &analysis) {
  std::vector<TaggedStep> steps;
  bool rejected = false;
  if (!JsonLikeSteps(tools->call_body, analysis, JsonLikeArguments::Mapping,
                     true, true, &steps, &rejected) ||
      rejected || steps.size() != 7)
    return false;
  const auto scalar = [](const TaggedStep &step, TextCapture capture,
                         TextValueWire wire) {
    return step.capture == capture && step.codec.wire == wire &&
           !step.codec.trim;
  };
  if (steps[0].capture != TextCapture::Literal || steps[0].literal.empty() ||
      !scalar(steps[1], TextCapture::FunctionName, TextValueWire::RawScalar) ||
      steps[2].capture != TextCapture::Literal ||
      !scalar(steps[3], TextCapture::FunctionName, TextValueWire::Json) ||
      steps[4].capture != TextCapture::Literal ||
      steps[5].capture != TextCapture::RepeatArguments ||
      steps[6].capture != TextCapture::Literal)
    return false;
  const auto marker_end = steps[2].literal.find('>');
  if (marker_end == std::string::npos)
    return false;
  const auto boundary = steps[2].literal.substr(0, marker_end + 1);
  const auto name_before = steps[2].literal.substr(marker_end + 1);
  const auto &arguments_before = steps[4].literal;
  const auto &tail = steps[6].literal;
  const auto json_key = [](std::string_view literal, char first,
                           std::string *key) {
    if (literal.size() < 5 || literal[0] != first || literal[1] != '"' ||
        literal.substr(literal.size() - 2) != "\":")
      return false;
    const auto name = literal.substr(2, literal.size() - 4);
    if (name.empty() ||
        name.find_first_of("\\\"\r\n") != std::string_view::npos)
      return false;
    *key = std::string(name);
    return true;
  };
  std::string name_key, arguments_key;
  if (!json_key(name_before, '{', &name_key) || arguments_before.empty() ||
      arguments_before.back() != '{' ||
      !json_key(std::string_view(arguments_before)
                    .substr(0, arguments_before.size() - 1),
                ',', &arguments_key) ||
      name_key == arguments_key || tail.size() <= 2 ||
      tail.substr(0, 2) != "}}")
    return false;
  const auto entry = steps[5].body;
  if (entry.size() != 3 ||
      !scalar(entry[0], TextCapture::ArgumentKey, TextValueWire::Json) ||
      entry[1].capture != TextCapture::Literal || entry[1].literal != ":" ||
      !scalar(entry[2], TextCapture::ArgumentValue, TextValueWire::Json))
    return false;
  // Singleton, first/middle/last projections prove commas and framing without
  // replacing the actual source pair loop or its sort operation.
  for (const auto [first, last] :
       {std::pair{true, false}, {false, false}, {false, true}}) {
    std::vector<TaggedStep> projected;
    bool error = false;
    if (!JsonLikeSteps(tools->call_body, analysis, JsonLikeArguments::Mapping,
                       first, last, &projected, &error) ||
        error || projected.size() != steps.size())
      return false;
    auto expected = steps;
    if (!last)
      AppendTaggedStep({TextCapture::Literal, ",", {}}, &expected[5].body);
    if (!SameTaggedSteps(projected, expected))
      return false;
  }
  tools->kind = TextToolKind::JsonEnvelope;
  tools->open = steps[0].literal;
  tools->name_boundary = boundary;
  tools->close = tail.substr(2);
  tools->name_field = std::move(name_key);
  tools->arguments_field = std::move(arguments_key);
  tools->json_argument_wire = TextJsonArgumentWire::RawJson;
  return true;
}

// The JSON object is self-delimiting. Qualify only invariant, distinct marker
// pairs and one direct name/JSON mapping capture per generated call.
bool DescribeNamedArguments(TextToolFormat *tools,
                            const TextFormatAnalysis &analysis) {
  const auto marker = [](std::string_view text) {
    return text.size() > 2 && text.front() == '[' && text.back() == ']' &&
           std::all_of(text.begin() + 1, text.end() - 1, [](unsigned char c) {
             return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || c == '_';
           });
  };
  const auto projected = [&](auto &&self,
                             const Expr &expression) -> const Expr * {
    if (expression.kind != Expr::Kind::Conditional ||
        expression.args.size() != 3)
      return &expression;
    const auto arm = JsonLikePredicate(expression.args[0], analysis,
                                       JsonLikeArguments::Mapping, {}, {});
    return arm ? self(self, expression.args[*arm ? 1 : 2]) : nullptr;
  };
  const auto serializes_object = [&](const Expr *value) {
    if (!value)
      return false;
    value = projected(projected, *value);
    if (value && value->kind == Expr::Kind::Filter && value->text == "safe" &&
        value->args.size() == 1)
      value = &value->args[0];
    int64_t indent;
    if (!value || value->kind != Expr::Kind::Filter ||
        value->text != "tojson" || value->args.empty() ||
        !jinja::internal::ToJsonIndent(*value, &indent))
      return false;
    const auto &subject = value->args[0];
    const auto found = analysis.predicate_bindings.find(subject.text);
    return subject.kind == Expr::Kind::Name &&
           found != analysis.predicate_bindings.end() &&
           found->second == TextCapture::Arguments;
  };
  std::vector<TaggedStep> steps;
  for (const bool first : {false, true}) {
    for (const bool last : {false, true}) {
      bool rejected = false;
      std::vector<TaggedStep> call;
      if (!JsonLikeSteps(tools->call_body, analysis, JsonLikeArguments::Mapping,
                         first, last, &call, &rejected) ||
          rejected || call.size() != 4 ||
          call[0].capture != TextCapture::Literal || !marker(call[0].literal) ||
          call[1].capture != TextCapture::FunctionName ||
          call[1].codec.wire != TextValueWire::RawScalar ||
          call[1].codec.trim || call[2].capture != TextCapture::Literal ||
          !marker(call[2].literal) || call[0].literal == call[2].literal ||
          call[3].capture != TextCapture::Arguments ||
          !serializes_object(call[3].arguments))
        return false;
      if (steps.empty())
        steps = std::move(call);
      else if (!SameTaggedSteps(steps, call))
        return false;
    }
  }
  tools->kind = TextToolKind::NamedArguments;
  tools->open = steps[0].literal;
  tools->name_boundary = steps[2].literal;
  return true;
}

// Prove a bounded raw-name/JSON-object wire whose Markdown fence encloses
// exactly one direct arguments capture. Outer framing may depend on ordinal.
bool DescribeFencedJson(TextToolFormat *tools,
                        const TextFormatAnalysis &analysis,
                        std::string_view assistant_header) {
  std::vector<TaggedStep> first, rest;
  const auto shape = [&](bool initial, std::vector<TaggedStep> *steps) {
    for (bool last : {true, false}) {
      bool rejected = false;
      std::vector<TaggedStep> candidate;
      if (!JsonLikeSteps(tools->call_body, analysis, JsonLikeArguments::String,
                         initial, last, &candidate, &rejected) ||
          rejected || candidate.size() != 5 ||
          candidate[0].capture != TextCapture::Literal ||
          candidate[1].capture != TextCapture::FunctionName ||
          candidate[1].codec.wire != TextValueWire::RawScalar ||
          candidate[1].codec.trim ||
          candidate[2].capture != TextCapture::Literal ||
          candidate[3].capture != TextCapture::Arguments ||
          candidate[4].capture != TextCapture::Literal)
        return false;
      if (steps->empty())
        *steps = std::move(candidate);
      else if (!SameTaggedSteps(*steps, candidate))
        return false;
    }
    return true;
  };
  if (!shape(true, &first) || !shape(false, &rest) ||
      first[2].literal != rest[2].literal)
    return false;
  constexpr std::string_view fence = "\n```json\n";
  const auto &boundary = first[2].literal;
  if (boundary.size() < fence.size() ||
      boundary.substr(boundary.size() - fence.size()) != fence)
    return false;
  auto opening = TrimFrameWhitespaceLeft(first[0].literal);
  const auto repeated = TrimFrameWhitespaceLeft(rest[0].literal);
  if (!assistant_header.empty() &&
      opening.substr(0, assistant_header.size()) == assistant_header)
    opening.remove_prefix(assistant_header.size());
  if (repeated.empty() || opening.size() < repeated.size() ||
      opening.substr(opening.size() - repeated.size()) != repeated)
    return false;
  const auto record_end = [](std::string_view tail) -> std::string_view {
    constexpr std::string_view fence = "\n```";
    if (tail.substr(0, fence.size()) != fence || tail.size() <= fence.size() ||
        tail[fence.size()] != '<')
      return {};
    const auto mark = tail.find('>', fence.size());
    return mark == std::string_view::npos ? std::string_view{}
                                          : tail.substr(0, mark + 1);
  };
  const auto close = record_end(first[4].literal);
  if (close.empty() || close != record_end(rest[4].literal))
    return false;
  const auto trailer = std::string_view(rest[4].literal).substr(close.size());
  const auto first_trailer =
      std::string_view(first[4].literal).substr(close.size());
  // The decoder searches for each proved record prefix after the prior close,
  // so ordinal-only literal trailers are harmless unless they can imitate a
  // new record opening.
  if (first_trailer.find(repeated) != std::string_view::npos ||
      trailer.find(repeated) != std::string_view::npos)
    return false;
  tools->kind = TextToolKind::FencedJson;
  tools->open = opening;
  tools->record_open = repeated;
  tools->name_boundary = boundary;
  tools->close = close;
  tools->record_trailer = trailer;
  return true;
}

// Only consider a top-level self-default with exactly one binding target in
// the entire source. This keeps the known-zero fact valid in nested loops
// without treating arbitrary mutable state or macro parameters as options.
DefaultOutputLimits FindDefaultOutputLimits(const std::vector<Node> &nodes,
                                            const TextFormatBindings &globals) {
  const auto named = [](const Expr &e, std::string_view name) {
    return e.kind == Expr::Kind::Name && e.text == name;
  };
  const auto zero = [](const Expr &e) {
    return e.kind == Expr::Kind::Integer && e.text == "0";
  };
  std::map<std::string, const Node *> definitions;
  for (const auto &node : nodes) {
    const auto &expr = node.expression;
    if (node.kind != Node::Kind::Set ||
        node.text.find('.') != std::string::npos ||
        globals.strings.count(node.text) || node.text == "messages" ||
        node.text == "tools" || node.text == "model_options" ||
        node.text == "add_generation_prompt" || node.text == "loop" ||
        expr.kind != Expr::Kind::Conditional || expr.args.size() != 3)
      continue;
    const auto &guard = expr.args[0];
    if (guard.kind == Expr::Kind::Test && guard.text == "defined" &&
        guard.args.size() == 1 && named(guard.args[0], node.text) &&
        named(expr.args[1], node.text) && zero(expr.args[2]))
      definitions.emplace(node.text, &node);
  }
  if (definitions.empty())
    return {};
  jinja::VisitSyntax(
      nodes,
      [&](const Node &node) {
        jinja::VisitBindingTargets(node, [&](std::string_view name) {
          const auto it = definitions.find(std::string(name));
          if (it != definitions.end() && it->second != &node)
            definitions.erase(it);
        });
      },
      [](const Expr &) {});
  DefaultOutputLimits result;
  const auto find_guards = [&](auto &&self,
                               const std::vector<Node> &body) -> void {
    for (const auto &node : body) {
      if (node.kind == Node::Kind::Macro)
        continue;
      const auto &guard = node.expression;
      if (node.kind == Node::Kind::If && IsBinary(guard, "and")) {
        const auto &positive = guard.args[0];
        const auto &comparison = guard.args[1];
        // The positive test is first so the source skips the length check
        // when the cap is zero, including any failures in the skipped arm.
        if (IsBinary(positive, ">") &&
            positive.args[0].kind == Expr::Kind::Name &&
            zero(positive.args[1]) && IsBinary(comparison, ">")) {
          const auto &name = positive.args[0].text;
          const auto definition = definitions.find(name);
          const auto &length = comparison.args[0];
          if (definition != definitions.end() &&
              definition->second->end <= node.offset &&
              named(comparison.args[1], name) &&
              length.kind == Expr::Kind::Filter && length.text == "length" &&
              length.args.size() == 1) {
            // Require a prefix slice of the same value in the active arm.
            // The decoration around that slice is never itself inverted.
            bool clips_value = false;
            for (const auto &output : node.body) {
              if (output.kind != Node::Kind::Output)
                continue;
              jinja::VisitSyntax(output.expression, [&](const Expr &e) {
                clips_value |=
                    e.kind == Expr::Kind::Slice && e.args.size() == 4 &&
                    e.args[1].kind == Expr::Kind::None &&
                    named(e.args[2], name) &&
                    e.args[3].kind == Expr::Kind::None &&
                    SameExpressionIgnoringLocations(e.args[0], length.args[0]);
              });
            }
            if (clips_value)
              result.emplace(guard.offset, name);
          }
        }
      }
      self(self, node.body);
      self(self, node.otherwise);
    }
  };
  find_guards(find_guards, nodes);
  return result;
}

namespace {

// This is a finite encoding classifier, not an expression evaluator. Only
// source type tests over the one captured JSON value can select wire forms.
class ValueCodecClassifier {
public:
  explicit ValueCodecClassifier(const TextFormatAnalysis &analysis)
      : analysis_(analysis) {}
  bool Run(const TextFormatPart &part, TextValueCodec *out,
           std::string *error) {
    error_ = error;
    if (!out)
      return Fail("value codec needs an output slot");
    std::set<TextCapture> captures;
    Captures(part, &captures);
    if (captures.size() != 1)
      return Fail("value encoding must refer to exactly one semantic capture");
    if (part.value_codec) {
      const auto &codec = *part.value_codec;
      if (part.capture != TextCapture::ArgumentValue ||
          *captures.begin() != TextCapture::ArgumentValue ||
          part.value_expression.kind != Expr::Kind::Call ||
          codec.wire != TextValueWire::JsonLike || codec.trim ||
          codec.string_open.empty() || codec.string_close.empty())
        return Fail("invalid retained recursive value codec");
      *out = codec;
      if (error_)
        error_->clear();
      return true;
    }
    capture_ = *captures.begin();
    Encoding string_encoding;
    if (!PartEncoding(part, 0, &string_encoding))
      return false;
    if (string_encoding.empty_arguments_fallback) {
      // Generated calls bind whole arguments as serialized text or a mapping.
      // Keep the ordinary six-type proof for all other capture encodings.
      Encoding mapping_encoding;
      if (!PartEncoding(part, 5, &mapping_encoding))
        return false;
      if (string_encoding.json || string_encoding.trim ||
          string_encoding.quoted || string_encoding.cdata ||
          !mapping_encoding.json || mapping_encoding.trim ||
          mapping_encoding.quoted || mapping_encoding.cdata)
        return Fail(
            "empty arguments fallback requires raw STRING and JSON mapping");
      *out = {TextValueWire::StringElseJson};
      if (error_)
        error_->clear();
      return true;
    }
    std::vector<Encoding> encodings{string_encoding};
    for (int type = 1; type != 6; ++type) {
      Encoding encoding;
      if (!PartEncoding(part, type, &encoding))
        return false;
      encodings.push_back(encoding);
    }
    auto matches = [&](auto expected) {
      for (int type = 0; type != 6; ++type)
        if (encodings[type].json != expected(type))
          return false;
      return true;
    };
    TextValueCodec codec;
    const bool any_cdata = std::any_of(encodings.begin(), encodings.end(),
                                       [](const auto &e) { return e.cdata; });
    const bool any_quoted = std::any_of(encodings.begin(), encodings.end(),
                                        [](const auto &e) { return e.quoted; });
    if (any_cdata) {
      if (!encodings[0].cdata ||
          std::any_of(encodings.begin() + 1, encodings.end(),
                      [](const auto &e) { return e.cdata; }) ||
          !matches([](int) { return false; }))
        return Fail(
            "conditional CDATA requires wrapped STRING and raw scalars");
      codec.wire = TextValueWire::ConditionalCdataStringElseScalar;
    } else if (any_quoted) {
      if (!encodings[0].quoted ||
          std::any_of(encodings.begin() + 1, encodings.end(),
                      [](const auto &e) { return e.quoted; }) ||
          !matches([](int type) { return type >= 4; }))
        return Fail(
            "quoted string codec requires JSON containers and raw scalars");
      codec.wire = TextValueWire::QuotedStringJsonContainersElseScalar;
    } else if (matches([](int) { return false; }))
      codec.wire = TextValueWire::RawScalar;
    else if (matches([](int) { return true; }))
      codec.wire = TextValueWire::Json;
    else if (matches([](int type) { return type != 0; }))
      codec.wire = TextValueWire::StringElseJson;
    else if (matches([](int type) { return type >= 4; }))
      codec.wire = TextValueWire::JsonContainersElseScalar;
    else if (matches([](int type) { return type != 0 && type != 3; }))
      codec.wire = TextValueWire::JsonContainersAndLiteralsElseScalar;
    else
      return Fail(
          "type-dependent value encoding has no supported output wire form");
    for (const auto &encoding : encodings)
      codec.trim |= encoding.trim;
    *out = codec;
    if (error_)
      error_->clear();
    return true;
  }

private:
  struct Encoding {
    bool json = false;
    bool trim = false;
    bool coerced = false;
    bool quoted = false;
    bool cdata = false;
    bool empty_arguments_fallback = false;
  };
  bool Fail(std::string message) {
    if (error_)
      *error_ = std::move(message);
    return false;
  }
  bool MergeEncoding(const Encoding &yes, const Encoding &no, Encoding *out) {
    if (yes.json != no.json || yes.trim != no.trim || yes.quoted != no.quoted ||
        yes.cdata != no.cdata)
      return Fail(
          "value codec depends on an unsupported non-type source predicate");
    *out = yes;
    out->coerced |= no.coerced;
    out->empty_arguments_fallback |= no.empty_arguments_fallback;
    return true;
  }
  void Captures(const TextFormatPart &part, std::set<TextCapture> *out) {
    const auto remember = [&](TextCapture capture) {
      switch (capture) {
      case TextCapture::Content:
      case TextCapture::Reasoning:
      case TextCapture::FunctionName:
      case TextCapture::Arguments:
      case TextCapture::ArgumentKey:
      case TextCapture::ArgumentValue:
        out->insert(capture);
        break;
      default:
        break;
      }
    };
    remember(part.capture);
    const auto referenced = [&](const Expr &expression) {
      if (expression.kind == Expr::Kind::Name) {
        const auto found = analysis_.predicate_bindings.find(expression.text);
        if (found != analysis_.predicate_bindings.end())
          remember(found->second);
      }
    };
    jinja::VisitSyntax(part.predicate, referenced);
    jinja::VisitSyntax(part.value_expression, referenced);
    for (const auto &child : part.body)
      Captures(child, out);
    for (const auto &child : part.otherwise)
      Captures(child, out);
  }
  bool Subject(const Expr &expression) const {
    if (expression.kind != Expr::Kind::Name)
      return false;
    const auto found = analysis_.predicate_bindings.find(expression.text);
    return found != analysis_.predicate_bindings.end() &&
           found->second == capture_;
  }
  bool EscapedString(const Expr &expression) const {
    const Expr *at = &expression;
    for (const auto &[from, to] :
         std::vector<std::pair<std::string, std::string>>{
             {"\r", "\\r"}, {"\n", "\\n"}, {"'", "\\'"}, {"\\", "\\\\"}}) {
      if (at->kind != Expr::Kind::Filter || at->text != "replace" ||
          at->args.size() != 3 || at->args[1].kind != Expr::Kind::String ||
          at->args[2].kind != Expr::Kind::String || at->args[1].text != from ||
          at->args[2].text != to)
        return false;
      at = &at->args[0];
    }
    return Subject(*at);
  }
  bool QuotedString(const Expr &expression) const {
    std::vector<const Expr *> pieces;
    auto flatten = [&](auto &&self, const Expr &e) -> void {
      if (e.kind == Expr::Kind::Binary && e.args.size() == 2 &&
          (e.text == "+" || e.text == "~")) {
        self(self, e.args[0]);
        self(self, e.args[1]);
      } else {
        pieces.push_back(&e);
      }
    };
    flatten(flatten, expression);
    return pieces.size() == 3 && pieces[0]->kind == Expr::Kind::String &&
           pieces[0]->text == "'" && pieces[2]->kind == Expr::Kind::String &&
           pieces[2]->text == "'" && EscapedString(*pieces[1]);
  }
  std::optional<bool> TypePredicate(const Expr &expression, int type) const {
    // Types: string, null, boolean, number, array, object.
    if (expression.kind == Expr::Kind::Boolean)
      return expression.text == "true";
    if (expression.kind == Expr::Kind::Test && expression.args.size() == 1 &&
        Subject(expression.args[0])) {
      if (expression.text == "string")
        return type == 0;
      if (expression.text == "none")
        return type == 1;
      if (expression.text == "boolean")
        return type == 2;
      if (expression.text == "number")
        return type == 3;
      if (expression.text == "mapping")
        return type == 5;
      if (expression.text == "sequence")
        return type == 0 || type == 4;
      if (expression.text == "iterable")
        return type == 0 || type >= 4;
      if (expression.text == "defined")
        return true;
      if (expression.text == "undefined")
        return false;
    }
    if (expression.kind == Expr::Kind::Unary && expression.text == "not" &&
        expression.args.size() == 1) {
      if (const auto value = TypePredicate(expression.args[0], type))
        return !*value;
    }
    if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
        (expression.text == "and" || expression.text == "or")) {
      const auto a = TypePredicate(expression.args[0], type);
      const auto b = TypePredicate(expression.args[1], type);
      if (expression.text == "and") {
        if ((a && !*a) || (b && !*b))
          return false;
        if (a && b)
          return *a && *b;
      } else {
        if ((a && *a) || (b && *b))
          return true;
        if (a && b)
          return *a || *b;
      }
    }
    return std::nullopt;
  }
  bool JsonArguments(const Expr &expression) const {
    int64_t indent;
    return jinja::internal::ToJsonIndent(expression, &indent);
  }
  bool LiteralExpression(const Expr &expression, std::string *out) const {
    if (expression.kind == Expr::Kind::String) {
      *out += expression.text;
      return true;
    }
    return expression.kind == Expr::Kind::Binary &&
           expression.args.size() == 2 &&
           (expression.text == "+" || expression.text == "~") &&
           LiteralExpression(expression.args[0], out) &&
           LiteralExpression(expression.args[1], out);
  }
  bool LiteralSequence(const std::vector<TextFormatPart> &parts,
                       std::string *out) const {
    for (const auto &part : parts) {
      if (part.capture == TextCapture::Literal)
        *out += part.literal;
      else if (part.capture != TextCapture::Expression ||
               !LiteralExpression(part.value_expression, out))
        return false;
    }
    return true;
  }
  bool BooleanLiterals(const Expr &predicate, std::string_view yes,
                       std::string_view no) const {
    if (Subject(predicate))
      return yes == "true" && no == "false";
    return predicate.kind == Expr::Kind::Unary && predicate.text == "not" &&
           predicate.args.size() == 1 && Subject(predicate.args[0]) &&
           yes == "false" && no == "true";
  }
  bool PartSequenceEncoding(const std::vector<TextFormatPart> &parts, int type,
                            Encoding *out) {
    if (type == 0 && parts.size() == 3 &&
        parts[0].capture == TextCapture::Literal && parts[0].literal == "'" &&
        parts[2].capture == TextCapture::Literal && parts[2].literal == "'" &&
        EscapedString(parts[1].value_expression)) {
      *out = {};
      out->quoted = true;
      return true;
    }
    std::string literal;
    if (type == 1 && LiteralSequence(parts, &literal) && literal == "null") {
      *out = {true};
      return true;
    }
    const TextFormatPart *value = nullptr;
    for (const auto &part : parts) {
      if (part.capture == TextCapture::Literal && part.literal.empty())
        continue;
      if (value || part.capture == TextCapture::Literal)
        return Fail(kExtraValueFraming);
      value = &part;
    }
    return value ? PartEncoding(*value, type, out)
                 : Fail("source value type has no captured encoding");
  }
  bool CdataPredicate(const Expr &expression,
                      std::set<std::string> *triggers) const {
    if (expression.kind != Expr::Kind::Binary || expression.args.size() != 2)
      return false;
    if (expression.text == "or")
      return CdataPredicate(expression.args[0], triggers) &&
             CdataPredicate(expression.args[1], triggers);
    if (expression.text == "and") {
      for (int side = 0; side != 2; ++side) {
        bool string_guard = TypePredicate(expression.args[side], 0) == true;
        for (int type = 1; type != 6; ++type)
          string_guard &= TypePredicate(expression.args[side], type) == false;
        if (string_guard)
          return CdataPredicate(expression.args[1 - side], triggers);
      }
    }
    if (expression.text != "in" ||
        expression.args[0].kind != Expr::Kind::String ||
        !Subject(expression.args[1]))
      return false;
    triggers->insert(expression.args[0].text);
    return true;
  }
  bool RawValue(const TextFormatPart &part) const {
    return !part.HasBodyError() && !part.HasOtherwiseError() &&
           (part.capture == capture_ ||
            part.capture == TextCapture::Expression) &&
           Subject(part.value_expression);
  }
  bool ConditionalCdata(const TextFormatPart &part) const {
    std::set<std::string> triggers;
    return !part.HasBodyError() && !part.HasOtherwiseError() &&
           CdataPredicate(part.predicate, &triggers) &&
           triggers == std::set<std::string>{"<", "&", "\n"} &&
           part.body.size() == 3 && part.otherwise.size() == 1 &&
           part.body[0].capture == TextCapture::Literal &&
           part.body[0].literal == "<![CDATA[" && RawValue(part.body[1]) &&
           part.body[2].capture == TextCapture::Literal &&
           part.body[2].literal == "]]>" && RawValue(part.otherwise[0]);
  }
  bool PartEncoding(const TextFormatPart &part, int type, Encoding *out) {
    if (part.capture != TextCapture::Choice)
      return EncodingFor(part.value_expression, type, out);
    if (type == 0 && ConditionalCdata(part)) {
      *out = {};
      out->cdata = true;
      return true;
    }
    if (capture_ == TextCapture::Arguments && type == 0 &&
        Subject(part.predicate) && !part.HasBodyError() &&
        !part.HasOtherwiseError() && part.body.size() == 1 &&
        part.body[0].body.empty() && part.body[0].otherwise.empty() &&
        RawValue(part.body[0])) {
      std::string fallback;
      // In the STRING world only the empty string can select this arm.
      // It supplies the canonical empty argument object, never a decoration
      // or substitution for a nonempty serialized value.
      if (LiteralSequence(part.otherwise, &fallback) && fallback == "{}") {
        *out = {};
        out->empty_arguments_fallback = true;
        return true;
      }
    }
    if (type == 2 && !part.HasBodyError() && !part.HasOtherwiseError()) {
      std::string yes, no;
      if (LiteralSequence(part.body, &yes) &&
          LiteralSequence(part.otherwise, &no) &&
          BooleanLiterals(part.predicate, yes, no)) {
        *out = {true};
        return true;
      }
    }
    if (const auto decision = TypePredicate(part.predicate, type)) {
      if (*decision ? part.HasBodyError() : part.HasOtherwiseError())
        return Fail("source rejects this captured value type");
      return PartSequenceEncoding(*decision ? part.body : part.otherwise, type,
                                  out);
    }
    Encoding yes, no;
    if (part.HasBodyError() || part.HasOtherwiseError())
      return Fail("value codec has an unsupported conditional source domain");
    if (!PartSequenceEncoding(part.body, type, &yes) ||
        !PartSequenceEncoding(part.otherwise, type, &no))
      return false;
    return MergeEncoding(yes, no, out);
  }
  bool EncodingFor(const Expr &expression, int type, Encoding *out) {
    if (type == 0 && QuotedString(expression)) {
      *out = {};
      out->quoted = true;
      return true;
    }
    if (type == 1 && expression.kind == Expr::Kind::String &&
        expression.text == "null") {
      *out = {true};
      return true;
    }
    if (Subject(expression)) {
      *out = {};
      return true;
    }
    if (expression.kind == Expr::Kind::Binary && expression.args.size() == 2 &&
        (expression.text == "+" || expression.text == "~")) {
      for (size_t empty = 0; empty != 2; ++empty)
        if (expression.args[empty].kind == Expr::Kind::String &&
            expression.args[empty].text.empty()) {
          if (!EncodingFor(expression.args[1 - empty], type, out))
            return false;
          out->coerced = true;
          return true;
        }
    }
    if (expression.kind == Expr::Kind::Conditional &&
        expression.args.size() == 3) {
      if (type == 2) {
        std::string yes, no;
        if (LiteralExpression(expression.args[1], &yes) &&
            LiteralExpression(expression.args[2], &no) &&
            BooleanLiterals(expression.args[0], yes, no)) {
          *out = {true};
          return true;
        }
      }
      if (const auto decision = TypePredicate(expression.args[0], type))
        return EncodingFor(expression.args[*decision ? 1 : 2], type, out);
      Encoding yes, no;
      if (!EncodingFor(expression.args[1], type, &yes) ||
          !EncodingFor(expression.args[2], type, &no))
        return false;
      return MergeEncoding(yes, no, out);
    }
    if (expression.kind == Expr::Kind::Filter && !expression.args.empty()) {
      if (!EncodingFor(expression.args[0], type, out))
        return false;
      if (expression.text == "safe" && expression.args.size() == 1)
        return true;
      if (expression.text == "string" && expression.args.size() == 1) {
        out->coerced = true;
        return true;
      }
      if (expression.text == "trim" && expression.args.size() == 1 &&
          !out->json) {
        out->trim = true;
        out->coerced = true;
        return true;
      }
      if (expression.text == "tojson" && JsonArguments(expression) &&
          !out->json && !out->trim && !out->coerced) {
        out->json = true;
        return true;
      }
      return Fail("unsupported value codec filter or transform chain: " +
                  expression.text);
    }
    if (expression.kind == Expr::Kind::Call && expression.args.size() == 1 &&
        expression.args[0].kind == Expr::Kind::GetAttr &&
        expression.args[0].text == "strip" &&
        expression.args[0].args.size() == 1) {
      if (!EncodingFor(expression.args[0].args[0], type, out))
        return false;
      if (out->json)
        return Fail("JSON value trimming is not a raw scalar codec");
      out->trim = true;
      out->coerced = true;
      return true;
    }
    return Fail("source value expression has no supported capture encoding");
  }
  const TextFormatAnalysis &analysis_;
  TextCapture capture_ = TextCapture::Literal;
  std::string *error_ = nullptr;
};

} // namespace

bool ProveRecursiveArgumentCodec(const Node &macro,
                                 std::map<std::string, bool> controls,
                                 TextValueCodec *out) {
  return JsonLikeProof(macro, std::move(controls)).Run(out);
}

bool Analysis::DescribeCallNotation(const Parts &parts, const Parts &call_body,
                                    TextFormatAlternative *out) {
  TextFormatAnalysis bindings;
  bindings.predicate_bindings = predicate_bindings_;
  std::vector<TaggedStep> first, rest;
  bool rejected = false;
  if (!JsonLikeSteps(call_body, bindings, JsonLikeArguments::Mapping, true,
                     false, &first, &rejected) ||
      rejected ||
      !JsonLikeSteps(call_body, bindings, JsonLikeArguments::Mapping, false,
                     false, &rest, &rejected) ||
      rejected)
    return false;
  if (first.size() != 4 || rest.size() != 5 ||
      first[0].capture != TextCapture::FunctionName ||
      first[0].codec.wire != TextValueWire::RawScalar || first[0].codec.trim ||
      first[1].literal != "(" ||
      first[2].capture != TextCapture::RepeatArguments ||
      first[3].literal != ")" || rest[0].capture != TextCapture::Literal ||
      rest[0].literal.empty())
    return false;
  const auto &item = first[2].body;
  if (item.size() != 3 || item[0].capture != TextCapture::ArgumentKey ||
      item[0].codec.wire != TextValueWire::RawScalar || item[0].codec.trim ||
      item[1].literal != "=" || item[2].capture != TextCapture::ArgumentValue ||
      item[2].codec.wire !=
          TextValueWire::QuotedStringJsonContainersElseScalar ||
      item[2].codec.trim || rest[3].body.size() != 4 ||
      rest[3].body[0].capture != TextCapture::Literal ||
      rest[3].body[0].literal.empty())
    return false;
  const auto call_separator = rest[0].literal;
  const auto arg_separator = rest[3].body[0].literal;
  // These separators cannot occur in a raw number/Python literal. More
  // general joins need their own inversion proof, not a greedy scanner.
  auto separator = [](const std::string &s) {
    return !s.empty() && (s[0] == ',' || s[0] == ';') &&
           std::all_of(s.begin() + 1, s.end(), TaggedSpace);
  };
  if (!separator(call_separator) || !separator(arg_separator))
    return false;
  rest.erase(rest.begin());
  rest[2].body.erase(rest[2].body.begin());
  if (!SameTaggedSteps(first, rest))
    return false;
  TextCapture previous_capture = TextCapture::Literal;
  bool crossed_capture = false;
  auto prefix = Before(parts, TextCapture::RepeatCalls, &previous_capture,
                       &crossed_capture);
  auto suffix = After(parts, TextCapture::RepeatCalls);
  const auto frame = Trailing(parts, true);
  if (!frame.empty() && suffix.size() >= frame.size() &&
      suffix.substr(suffix.size() - frame.size()) == frame)
    suffix.resize(suffix.size() - frame.size());
  auto strip_prefix = [&](const std::string &framing) {
    if (!framing.empty() && prefix.compare(0, framing.size(), framing) == 0)
      prefix.erase(0, framing.size());
  };
  if (!crossed_capture)
    strip_prefix(out->assistant_header);
  if (previous_capture == TextCapture::Reasoning)
    strip_prefix(out->reasoning_before_close + out->reasoning_close +
                 out->reasoning_after_close);
  if (prefix.size() <= 1 || prefix.back() != '[' || suffix.size() <= 1 ||
      suffix[0] != ']')
    return false;
  out->tools.kind = TextToolKind::CallNotation;
  out->tools.open = prefix;
  out->tools.close = suffix;
  out->tools.repeat_separator = call_separator;
  out->tools.argument_separator = arg_separator;
  out->frame_suffix = frame;
  return true;
}

} // namespace hrx::text::analysis::internal

namespace hrx::text::analysis {

bool ClassifyTextValueCodec(const TextFormatPart &part,
                            const TextFormatAnalysis &analysis,
                            TextValueCodec *out, std::string *error) {
  return internal::ValueCodecClassifier(analysis).Run(part, out, error);
}

} // namespace hrx::text::analysis
