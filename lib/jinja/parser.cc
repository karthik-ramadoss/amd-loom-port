// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/jinja/parser.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <utility>

namespace hrx::jinja {
namespace {

bool Space(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}
bool NameStart(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool NamePart(unsigned char c) {
  return NameStart(c) || (c >= '0' && c <= '9');
}
bool Digit(unsigned char c) { return c >= '0' && c <= '9'; }
bool UnicodeSpace(uint32_t c) {
  return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 ||
         c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
         c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f ||
         c == 0x3000;
}
// Source positions always refer to original UTF-8 bytes, before newline
// cleanup.
size_t CodePoint(std::string_view s, size_t at, uint32_t *cp) {
  if (at >= s.size())
    return 0;
  unsigned char c = s[at];
  if (c < 128) {
    *cp = c;
    return 1;
  }
  size_t n = c >= 0xc2 && c <= 0xdf   ? 2
             : c >= 0xe0 && c <= 0xef ? 3
             : c >= 0xf0 && c <= 0xf4 ? 4
                                      : 0;
  if (!n || at + n > s.size())
    return 0;
  uint32_t value = c & ((1u << (7 - n)) - 1);
  for (size_t i = 1; i < n; ++i) {
    unsigned char next = s[at + i];
    if ((next & 0xc0) != 0x80)
      return 0;
    value = (value << 6) | (next & 0x3f);
  }
  if ((n == 2 && value < 0x80) || (n == 3 && value < 0x800) ||
      (n == 4 && value < 0x10000) || (value >= 0xd800 && value <= 0xdfff) ||
      value > 0x10ffff)
    return 0;
  *cp = value;
  return n;
}
void AppendCodePoint(uint32_t cp, std::string *out) {
  if (cp < 0x80)
    out->push_back(static_cast<char>(cp));
  else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 63)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
    out->push_back(static_cast<char>(0x80 | (cp & 63)));
  } else {
    out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
    out->push_back(static_cast<char>(0x80 | (cp & 63)));
  }
}
std::string Newlines(std::string_view s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '\r') {
      if (i + 1 < s.size() && s[i + 1] == '\n')
        ++i;
      c = '\n';
    }
    out.push_back(c);
  }
  return out;
}
void RStrip(std::string_view *s) {
  while (!s->empty()) {
    size_t begin = s->size() - 1;
    while (begin && (static_cast<unsigned char>((*s)[begin]) & 0xc0) == 0x80)
      --begin;
    uint32_t cp = 0;
    if (!CodePoint(*s, begin, &cp) || !UnicodeSpace(cp))
      break;
    s->remove_suffix(s->size() - begin);
  }
}

struct Token {
  enum Kind { End, Name, Integer, Floating, String, Symbol } kind = End;
  std::string text;
  size_t begin = 0;
  size_t end = 0;
};

// Large literal mappings are common in localization templates. Keep the
// expression parser strictly bounded while allowing those finite dictionaries.
constexpr size_t kExpressionTokenLimit = 8192;

class ExpressionParser {
public:
  ExpressionParser(std::string_view source, size_t begin, size_t end,
                   Diagnostic *diagnostic)
      : source_(source), begin_(begin), end_(end), diagnostic_(diagnostic) {}

  bool Lex() {
    size_t i = begin_;
    while (i < end_) {
      unsigned char c = source_[i];
      if (Space(c)) {
        ++i;
        continue;
      }
      Token t;
      t.begin = i;
      if (NameStart(c)) {
        t.kind = Token::Name;
        while (i < end_ && NamePart(source_[i]))
          t.text += source_[i++];
      } else if (Digit(c)) {
        t.kind = Token::Integer;
        while (i < end_ && Digit(source_[i]))
          t.text += source_[i++];
        if (i < end_ && source_[i] == '.') {
          t.kind = Token::Floating;
          t.text += source_[i++];
          if (i == end_ || !Digit(source_[i]))
            return Error(i, "decimal point requires fractional digits");
          while (i < end_ && Digit(source_[i]))
            t.text += source_[i++];
        }
        if (i < end_ && (source_[i] == 'e' || source_[i] == 'E')) {
          t.kind = Token::Floating;
          t.text += source_[i++];
          if (i < end_ && (source_[i] == '+' || source_[i] == '-'))
            t.text += source_[i++];
          if (i == end_ || !Digit(source_[i]))
            return Error(i, "floating exponent requires digits");
          while (i < end_ && Digit(source_[i]))
            t.text += source_[i++];
        }
        if (i < end_ && (source_[i] == '.' || NameStart(source_[i])))
          return Error(i, "invalid decimal numeric literal");
        if (t.kind == Token::Floating) {
          double value = 0;
          const auto parsed = std::from_chars(
              t.text.data(), t.text.data() + t.text.size(), value);
          if (parsed.ec != std::errc{} ||
              parsed.ptr != t.text.data() + t.text.size() ||
              !std::isfinite(value))
            return Error(t.begin, "floating literal must be finite binary64");
        } else if (t.text.size() > 1 && t.text[0] == '0') {
          if (t.text.find_first_not_of('0') != std::string::npos)
            return Error(t.begin, "leading zeros in decimal integer literal");
          t.text = "0";
        }
      } else if (c == '\'' || c == '"') {
        t.kind = Token::String;
        if (!String(&i, &t.text))
          return false;
        // Jinja joins adjacent string tokens as Python does.
        if (!tokens_.empty() && tokens_.back().kind == Token::String) {
          tokens_.back().text += t.text;
          tokens_.back().end = i;
          continue;
        }
      } else {
        t.kind = Token::Symbol;
        t.text += source_[i++];
        if (i < end_) {
          std::string two = t.text + source_[i];
          if (two == "==" || two == "!=" || two == "<=" || two == ">=" ||
              two == "//" || two == "**") {
            t.text = two;
            ++i;
          }
        }
        if (t.text.find_first_not_of("+-*/%~()[]{}.,:|=<>!") !=
            std::string::npos)
          return Error(t.begin, "unsupported expression character");
      }
      t.end = i;
      tokens_.push_back(std::move(t));
      if (tokens_.size() > kExpressionTokenLimit)
        return Error(i, "expression token count exceeds compiler limit");
    }
    tokens_.push_back({Token::End, "", end_, end_});
    return true;
  }

  void CollectMissingSyntax(Diagnostic &report) {
    Lex();
    constexpr std::string_view filters[]{
        "abs",        "count",   "d",       "default", "dictsort", "first",
        "float",      "int",     "items",   "join",    "last",     "length",
        "list",       "lower",   "map",     "max",     "min",      "reject",
        "rejectattr", "replace", "reverse", "round",   "safe",     "select",
        "selectattr", "sort",    "string",  "title",   "tojson",   "trim",
        "unique",     "upper"};
    constexpr std::string_view tests[]{
        "boolean",  "defined",  "divisibleby", "eq",     "equalto",
        "even",     "false",    "float",       "in",     "integer",
        "iterable", "mapping",  "none",        "number", "odd",
        "sameas",   "sequence", "string",      "true",   "undefined"};
    for (size_t i = 1; i < tokens_.size(); ++i) {
      const auto &previous = tokens_[i - 1];
      const auto &name = tokens_[i];
      if (name.kind != Token::Name)
        continue;
      const bool filter =
          previous.kind == Token::Symbol && previous.text == "|";
      const size_t is = i - (previous.text == "not" && i >= 2 ? 2 : 1);
      const bool test = is > 0 && tokens_[is].kind == Token::Name &&
                        tokens_[is].text == "is" && tokens_[is - 1].text != ".";
      if (filter && std::find(std::begin(filters), std::end(filters),
                              name.text) == std::end(filters))
        AddMissingFeature(source_, name.begin, "filter." + name.text,
                          "unsupported filter: " + name.text, report);
      if (test && name.text != "not" &&
          std::find(std::begin(tests), std::end(tests), name.text) ==
              std::end(tests))
        AddMissingFeature(source_, name.begin, "test." + name.text,
                          "unsupported value test: " + name.text, report);
    }
  }

  bool Parse(Expr *out) {
    if (!Lex() || !Conditional(out))
      return false;
    if (Peek().kind != Token::End)
      return Error(Peek().begin, "unexpected expression token: " + Peek().text);
    return CheckDepth(*out);
  }

  // Statement parsers consume their prefix before parsing the remaining
  // expression.
  bool ParseSet(std::string *name, Expr *out, bool *capture) {
    if (!Lex())
      return false;
    if (Peek().kind != Token::Name)
      return Error(Peek().begin, "expected assignment name");
    if (ConstantTarget(Peek().text))
      return Error(Peek().begin, "cannot assign to a constant");
    *name = Take().text;
    if (Peek().kind == Token::End) {
      *capture = true;
      return true;
    }
    if (At("|"))
      return Error(Peek().begin,
                   "capture assignment filters are not supported");
    if (Accept(".")) {
      if (Peek().kind != Token::Name)
        return Error(Peek().begin, "expected namespace field name");
      *name += "." + Take().text;
      if (Peek().kind == Token::End || At("|"))
        return Error(Peek().begin,
                     "namespace-field captures are not supported");
    }
    if (!Expect("="))
      return false;
    return Finish(out);
  }
  bool ParseFor(std::string *name, Expr *out, std::optional<Expr> *predicate) {
    if (!Lex())
      return false;
    if (Peek().kind != Token::Name)
      return Error(Peek().begin, "expected loop variable");
    if (ConstantTarget(Peek().text))
      return Error(Peek().begin, "cannot assign to a constant");
    *name = Take().text;
    if (Accept(",")) {
      if (Peek().kind != Token::Name || ConstantTarget(Peek().text))
        return Error(Peek().begin, "expected second loop variable");
      *name += "," + Take().text;
    }
    if (!Expect("in"))
      return false;
    // The top-level if starts a loop filter, not a conditional iterable.
    // Parenthesized expressions still parse their own conditionals normally.
    if (!Binary(0, out) || !CheckDepth(*out))
      return false;
    if (Accept("if")) {
      Expr filter;
      if (!Conditional(&filter) || !CheckDepth(filter))
        return false;
      *predicate = std::move(filter);
    }
    return Peek().kind == Token::End ||
           Error(Peek().begin, "unexpected loop expression token");
  }
  bool ParseMacro(std::string *name, std::vector<std::string> *parameters,
                  std::vector<Expr> *defaults) {
    if (!Lex())
      return false;
    if (Peek().kind != Token::Name || ConstantTarget(Peek().text))
      return Error(Peek().begin, "expected macro name");
    *name = Take().text;
    if (!Expect("("))
      return false;
    while (!At(")")) {
      if (Peek().kind != Token::Name || ConstantTarget(Peek().text))
        return Error(Peek().begin, "expected macro parameter");
      const auto parameter = Take();
      if (std::find(parameters->begin(), parameters->end(), parameter.text) !=
          parameters->end())
        return Error(parameter.begin, "duplicate macro parameter");
      parameters->push_back(parameter.text);
      if (Accept("=")) {
        Expr value;
        if (!Conditional(&value) || !CheckDepth(value))
          return false;
        defaults->push_back(std::move(value));
      } else if (!defaults->empty())
        return Error(parameter.begin, "required parameter follows default");
      if (!Accept(","))
        break;
    }
    return Expect(")") &&
           (Peek().kind == Token::End ||
            Error(Peek().begin, "unexpected macro signature token"));
  }

private:
  static bool ConstantTarget(std::string_view text) {
    return text == "true" || text == "false" || text == "True" ||
           text == "False" || text == "none" || text == "None";
  }
  struct Depth {
    explicit Depth(ExpressionParser *p) : p(p), valid(++p->depth_ <= 128) {}
    ~Depth() { --p->depth_; }
    ExpressionParser *p;
    bool valid;
  };
  bool Finish(Expr *out) {
    if (!Conditional(out))
      return false;
    if (Peek().kind != Token::End)
      return Error(Peek().begin, "unexpected statement token: " + Peek().text);
    return CheckDepth(*out);
  }
  bool CheckDepth(const Expr &root) {
    // Left-associative operator/postfix chains need a structural bound as well
    // as the recursive-descent guard above, since parsing them is iterative.
    std::vector<std::pair<const Expr *, size_t>> pending{{&root, 1}};
    while (!pending.empty()) {
      const auto entry = pending.back();
      pending.pop_back();
      if (entry.second > 128)
        return Error(entry.first->offset,
                     "expression AST depth exceeds compiler limit");
      for (const Expr &arg : entry.first->args)
        pending.push_back({&arg, entry.second + 1});
    }
    return true;
  }
  bool Error(size_t offset, std::string message) {
    if (!failed_ && diagnostic_) {
      diagnostic_->offset = offset;
      diagnostic_->message = std::move(message);
    }
    failed_ = true;
    return false;
  }
  const Token &Peek(size_t n = 0) const {
    return tokens_[std::min(position_ + n, tokens_.size() - 1)];
  }
  Token Take() { return tokens_[position_++]; }
  bool At(std::string_view text) const {
    return Peek().text == text && Peek().kind != Token::String;
  }
  bool Accept(std::string_view text) {
    if (!At(text))
      return false;
    ++position_;
    return true;
  }
  bool Expect(std::string_view text) {
    return Accept(text) ||
           Error(Peek().begin, "expected '" + std::string(text) + "'");
  }
  Expr Make(Expr::Kind kind, std::string text, size_t begin, size_t end) {
    Expr e;
    e.kind = kind;
    e.text = std::move(text);
    e.offset = begin;
    e.end = end;
    return e;
  }
  void Child(Expr *parent, Expr child, std::string keyword = {}) {
    parent->args.push_back(std::move(child));
    parent->keywords.push_back(std::move(keyword));
  }
  bool String(size_t *at, std::string *out) {
    const size_t opening = *at;
    char quote = source_[(*at)++];
    while (*at < end_) {
      char c = source_[(*at)++];
      if (c == quote)
        return true;
      if (c != '\\') {
        if (c == '\r') {
          if (*at < end_ && source_[*at] == '\n')
            ++*at;
          c = '\n';
        }
        out->push_back(c);
        continue;
      }
      if (*at == end_)
        return Error(opening, "unterminated string literal");
      char escaped = source_[(*at)++];
      switch (escaped) {
      case '\n':
        break;
      case '\r':
        if (*at < end_ && source_[*at] == '\n')
          ++*at;
        break;
      case 'n':
        out->push_back('\n');
        break;
      case 'r':
        out->push_back('\r');
        break;
      case 't':
        out->push_back('\t');
        break;
      case 'b':
        out->push_back('\b');
        break;
      case 'f':
        out->push_back('\f');
        break;
      case 'v':
        out->push_back('\v');
        break;
      case 'a':
        out->push_back('\a');
        break;
      case '\\':
      case '\'':
      case '"':
        out->push_back(escaped);
        break;
      case 'x':
      case 'u':
      case 'U': {
        size_t n = escaped == 'x' ? 2 : escaped == 'u' ? 4 : 8;
        uint32_t cp = 0;
        for (size_t j = 0; j < n; ++j) {
          if (*at == end_)
            return Error(*at, "incomplete Unicode/string escape");
          char digit = source_[(*at)++];
          unsigned v = digit >= '0' && digit <= '9'   ? digit - '0'
                       : digit >= 'a' && digit <= 'f' ? digit - 'a' + 10
                       : digit >= 'A' && digit <= 'F' ? digit - 'A' + 10
                                                      : 16;
          if (v == 16)
            return Error(*at - 1, "invalid hexadecimal escape");
          cp = (cp << 4) | v;
        }
        if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
          return Error(*at - n, "escape is not a Unicode scalar");
        AppendCodePoint(cp, out);
        break;
      }
      default:
        if (escaped >= '0' && escaped <= '7') {
          uint32_t cp = escaped - '0';
          for (size_t j = 1; j < 3 && *at < end_ && source_[*at] >= '0' &&
                             source_[*at] <= '7';
               ++j)
            cp = (cp << 3) | (source_[(*at)++] - '0');
          AppendCodePoint(cp, out);
        } else {
          out->push_back('\\');
          out->push_back(escaped);
        }
      }
    }
    return Error(opening, "unterminated string literal");
  }

  bool Conditional(Expr *out) {
    Depth depth(this);
    if (!depth.valid)
      return Error(Peek().begin, "expression nesting exceeds compiler limit");
    if (!Binary(0, out))
      return false;
    if (!Accept("if"))
      return true;
    Expr yes = std::move(*out), condition, no;
    if (!Binary(0, &condition))
      return false;
    if (Accept("else")) {
      if (!Conditional(&no))
        return false;
    } else {
      no = Make(Expr::Kind::Undefined, "", condition.end, condition.end);
    }
    *out = Make(Expr::Kind::Conditional, "", yes.offset, no.end);
    Child(out, std::move(condition));
    Child(out, std::move(yes));
    Child(out, std::move(no));
    return true;
  }
  static int Precedence(std::string_view op) {
    if (op == "or")
      return 1;
    if (op == "and")
      return 2;
    if (op == "==" || op == "!=" || op == "<" || op == ">" || op == "<=" ||
        op == ">=" || op == "in" || op == "not in")
      return 4;
    if (op == "+" || op == "-")
      return 5;
    if (op == "~")
      return 6;
    if (op == "*" || op == "/" || op == "//" || op == "%")
      return 7;
    if (op == "**")
      return 8;
    return -1;
  }
  bool Binary(int minimum, Expr *out) {
    Depth depth(this);
    if (!depth.valid)
      return Error(Peek().begin, "expression nesting exceeds compiler limit");
    if (At("not")) {
      Token op = Take();
      Expr child;
      if (!Binary(3, &child))
        return false;
      *out = Make(Expr::Kind::Unary, op.text, op.begin, child.end);
      Child(out, std::move(child));
    } else if (!UnaryValue(out, true))
      return false;
    bool comparison = false;
    while (true) {
      std::string op = Peek().text;
      if (Peek().kind == Token::String || Peek().kind == Token::End)
        break;
      if (op == "not" && Peek(1).kind == Token::Name && Peek(1).text == "in")
        op = "not in";
      int precedence = Precedence(op);
      if (precedence < minimum)
        break;
      Take();
      if (op == "not in")
        Take();
      Expr right;
      if (!Binary(precedence + 1, &right))
        return false;
      const bool infix_comparison = precedence == 4;
      if (infix_comparison && comparison) {
        // Only extend comparisons parsed by this call. A parenthesized
        // comparison in the initial operand keeps its original grouping.
        if (out->kind == Expr::Kind::Binary) {
          out->kind = Expr::Kind::CompareChain;
          out->comparison_operators.push_back(std::move(out->text));
          out->text.clear();
        }
        out->comparison_operators.push_back(std::move(op));
        out->end = right.end;
      } else {
        Expr left = std::move(*out);
        *out = Make(Expr::Kind::Binary, std::move(op), left.offset, right.end);
        Child(out, std::move(left));
      }
      Child(out, std::move(right));
      comparison = infix_comparison;
    }
    return true;
  }

  bool Arguments(Expr *out) {
    if (Accept(")")) {
      out->end = tokens_[position_ - 1].end;
      return true;
    }
    bool named = false;
    do {
      std::string keyword;
      if (Peek().kind == Token::Name && Peek(1).text == "=") {
        keyword = Take().text;
        Take();
        named = true;
      } else if (named)
        return Error(Peek().begin,
                     "positional argument follows keyword argument");
      if (!keyword.empty() &&
          std::find(out->keywords.begin(), out->keywords.end(), keyword) !=
              out->keywords.end())
        return Error(Peek().begin, "duplicate keyword argument: " + keyword);
      Expr value;
      if (!Conditional(&value))
        return false;
      Child(out, std::move(value), std::move(keyword));
    } while (Accept(",") && !At(")"));
    if (!Expect(")"))
      return false;
    out->end = tokens_[position_ - 1].end;
    return true;
  }
  bool UnaryValue(Expr *out, bool with_filters) {
    Depth depth(this);
    if (!depth.valid)
      return Error(Peek().begin, "expression nesting exceeds compiler limit");
    if (At("+") || At("-")) {
      Token op = Take();
      Expr child;
      if (!UnaryValue(&child, false))
        return false;
      *out = Make(Expr::Kind::Unary, op.text, op.begin, child.end);
      Child(out, std::move(child));
    } else if (!Primary(out))
      return false;
    return Postfix(out, with_filters);
  }
  bool Postfix(Expr *out, bool with_filters) {
    while (true) {
      if (Accept(".")) {
        if (Peek().kind != Token::Name)
          return Error(Peek().begin, "expected attribute name");
        Token attr = Take();
        Expr base = std::move(*out);
        *out = Make(Expr::Kind::GetAttr, attr.text, base.offset, attr.end);
        Child(out, std::move(base));
      } else if (Accept("[")) {
        Expr base = std::move(*out), start, end, step;
        start.offset = end.offset = step.offset = Peek().begin;
        if (!At(":")) {
          if (!Conditional(&start))
            return false;
        }
        if (Accept(":")) {
          if (!At("]") && !At(":")) {
            if (!Conditional(&end))
              return false;
          }
          if (Accept(":")) {
            if (!At("]")) {
              if (!Conditional(&step))
                return false;
            }
          }
          if (!Expect("]"))
            return false;
          *out = Make(Expr::Kind::Slice, "", base.offset,
                      tokens_[position_ - 1].end);
          Child(out, std::move(base));
          Child(out, std::move(start));
          Child(out, std::move(end));
          Child(out, std::move(step));
        } else {
          if (!Expect("]"))
            return false;
          *out = Make(Expr::Kind::GetItem, "", base.offset,
                      tokens_[position_ - 1].end);
          Child(out, std::move(base));
          Child(out, std::move(start));
        }
      } else if (Accept("(")) {
        Expr callee = std::move(*out);
        *out = Make(Expr::Kind::Call, "", callee.offset, callee.end);
        Child(out, std::move(callee));
        if (!Arguments(out))
          return false;
      } else if (with_filters && Accept("|")) {
        if (Peek().kind != Token::Name)
          return Error(Peek().begin, "expected filter name");
        Token filter = Take();
        Expr base = std::move(*out);
        *out = Make(Expr::Kind::Filter, filter.text, base.offset, filter.end);
        Child(out, std::move(base));
        if (Accept("(") && !Arguments(out))
          return false;
      } else if (with_filters && Accept("is")) {
        bool negate = Accept("not");
        if (Peek().kind != Token::Name)
          return Error(Peek().begin, "expected test name");
        Token test = Take();
        Expr base = std::move(*out);
        *out = Make(Expr::Kind::Test, test.text, base.offset, test.end);
        Child(out, std::move(base));
        if (Accept("(")) {
          if (!Arguments(out))
            return false;
        } else if (At("is")) {
          return Error(Peek().begin, "cannot chain tests with is");
        } else if (test.text == "eq" || test.text == "equalto" ||
                   test.text == "in" || test.text == "sameas" ||
                   test.text == "divisibleby" || test.text == "integer" ||
                   test.text == "float" || test.text == "even" ||
                   test.text == "odd") {
          const auto kind = Peek().kind;
          const bool name =
              kind == Token::Name && !At("else") && !At("or") && !At("and");
          if (name || kind == Token::String || kind == Token::Integer ||
              kind == Token::Floating || At("[") || At("{")) {
            Expr argument;
            if (!Primary(&argument) || !Postfix(&argument, false))
              return false;
            out->end = argument.end;
            Child(out, std::move(argument));
          }
        }
        if (negate) {
          Expr test_expr = std::move(*out);
          *out =
              Make(Expr::Kind::Unary, "not", test_expr.offset, test_expr.end);
          Child(out, std::move(test_expr));
        }
      } else
        break;
    }
    return true;
  }
  bool Primary(Expr *out) {
    Token t = Take();
    if (t.kind == Token::Name) {
      Expr::Kind kind = t.text == "true" || t.text == "false" ||
                                t.text == "True" || t.text == "False"
                            ? Expr::Kind::Boolean
                        : t.text == "none" || t.text == "None"
                            ? Expr::Kind::None
                            : Expr::Kind::Name;
      *out = Make(kind, t.text, t.begin, t.end);
      if (out->text == "True")
        out->text = "true";
      if (out->text == "False")
        out->text = "false";
      return true;
    }
    if (t.kind == Token::String || t.kind == Token::Integer ||
        t.kind == Token::Floating) {
      *out = Make(t.kind == Token::String     ? Expr::Kind::String
                  : t.kind == Token::Floating ? Expr::Kind::Floating
                                              : Expr::Kind::Integer,
                  t.text, t.begin, t.end);
      return true;
    }
    if (t.text == "(" || t.text == "[") {
      const bool tuple = t.text == "(";
      const char *close = tuple ? ")" : "]";
      *out = Make(tuple ? Expr::Kind::Tuple : Expr::Kind::List, "", t.begin,
                  t.end);
      if (Accept(close)) {
        out->end = tokens_[position_ - 1].end;
        return true;
      }
      Expr first;
      if (!Conditional(&first))
        return false;
      if (tuple && !At(",")) {
        if (!Expect(close))
          return false;
        *out = std::move(first);
        return true;
      }
      Child(out, std::move(first));
      while (Accept(",") && !At(close)) {
        Expr value;
        if (!Conditional(&value))
          return false;
        Child(out, std::move(value));
      }
      if (!Expect(close))
        return false;
      out->end = tokens_[position_ - 1].end;
      return true;
    }
    if (t.text == "{") {
      *out = Make(Expr::Kind::Dict, "", t.begin, t.end);
      if (Accept("}")) {
        out->end = tokens_[position_ - 1].end;
        return true;
      }
      do {
        Expr key, value;
        if (!Conditional(&key) || !Expect(":") || !Conditional(&value))
          return false;
        Child(out, std::move(key));
        Child(out, std::move(value));
      } while (Accept(",") && !At("}"));
      if (!Expect("}"))
        return false;
      out->end = tokens_[position_ - 1].end;
      return true;
    }
    return Error(t.begin, "expected expression");
  }

  std::string_view source_;
  size_t begin_, end_;
  Diagnostic *diagnostic_;
  std::vector<Token> tokens_;
  size_t position_ = 0;
  size_t depth_ = 0;
  bool failed_ = false;
};

struct Segment {
  enum Kind { Text, Output, Statement } kind;
  std::string text;
  size_t begin = 0, end = 0;
};
constexpr std::string_view kUnsupportedStatements[]{
    "autoescape", "block", "call",   "do",      "extends",
    "filter",     "from",  "import", "include", "with"};
constexpr std::pair<std::string_view, std::string_view> kUnsupportedSyntax[]{
    {"explicit plus whitespace control is not supported",
     "syntax.whitespace-plus"},
    {"capture assignment filters are not supported", "syntax.capture-filter"},
    {"namespace-field captures are not supported", "syntax.capture-field"},
    {"continue with loop else is unsupported", "syntax.continue-else"},
};

class TemplateParser {
public:
  TemplateParser(std::string_view source, Diagnostic *diagnostic)
      : source_(source), diagnostic_(diagnostic) {}
  bool Parse(Template *out) {
    const size_t valid = internal::Utf8PrefixLength(source_);
    if (valid != source_.size())
      return Error(valid, "template source is not valid UTF-8");
    if (!Scan())
      return false;
    Template parsed;
    if (!Nodes({}, &parsed.body, 0, 0))
      return false;
    if (position_ != segments_.size())
      return Error(segments_[position_].begin, "unexpected closing block");
    if (lowered_loop_control_ && !CheckLoopControlDepth(parsed.body, 0))
      return false;
    *out = std::move(parsed);
    return true;
  }

  void CollectMissingSyntax(Diagnostic &report) {
    constexpr size_t kSourceBudget = 256 * 1024;
    if (source_.size() > kSourceBudget) {
      report.missing_features_limited = true;
      return;
    }
    inventory_ = &report;
    Scan();
    for (const auto &segment : segments_) {
      if (report.missing_features_limited || segment.kind == Segment::Text)
        continue;
      const auto [keyword, after] = Keyword(segment);
      if (segment.kind == Segment::Statement &&
          std::find(std::begin(kUnsupportedStatements),
                    std::end(kUnsupportedStatements),
                    keyword) != std::end(kUnsupportedStatements))
        AddMissingFeature(
            source_, segment.begin, "statement." + std::string(keyword),
            "unsupported statement: " + std::string(keyword), report);
      Diagnostic token_error;
      ExpressionParser(source_,
                       segment.kind == Segment::Output ? segment.begin : after,
                       segment.end, &token_error)
          .CollectMissingSyntax(report);
      if (token_error.message == "unsupported expression character")
        AddMissingFeature(source_, token_error.offset, "syntax.character",
                          token_error.message, report);
      if (segment.kind == Segment::Statement && keyword == "set") {
        Diagnostic set_error;
        std::string target;
        Expr expression;
        bool capture;
        ExpressionParser(source_, after, segment.end, &set_error)
            .ParseSet(&target, &expression, &capture);
        for (const auto &[message, tag] : kUnsupportedSyntax)
          if (message == set_error.message)
            AddMissingFeature(source_, set_error.offset, tag, message, report);
      }
    }
  }

private:
  bool Error(size_t offset, std::string message) {
    if (diagnostic_) {
      diagnostic_->offset = offset;
      diagnostic_->message = std::move(message);
    }
    return false;
  }
  void Literal(std::string_view source, size_t begin, size_t end) {
    if (source.empty())
      return;
    if (!segments_.empty() && segments_.back().kind == Segment::Text) {
      segments_.back().text += Newlines(source);
      segments_.back().end = end;
    } else
      segments_.push_back({Segment::Text, Newlines(source), begin, end});
  }
  size_t AfterWhitespace(size_t cursor) const {
    while (cursor < source_.size()) {
      uint32_t cp;
      const size_t count = CodePoint(source_, cursor, &cp);
      if (!count || !UnicodeSpace(cp))
        break;
      cursor += count;
    }
    return cursor;
  }
  size_t AfterNewline(size_t cursor) const {
    if (cursor < source_.size() && source_[cursor] == '\r')
      ++cursor;
    if (cursor < source_.size() && source_[cursor] == '\n')
      ++cursor;
    return cursor;
  }
  void LiteralBeforeTag(size_t begin, size_t end, char kind, char control) {
    auto literal = source_.substr(begin, end - begin);
    if (control == '-') {
      RStrip(&literal);
    } else if (control != '+' && kind != '{') {
      size_t line = end;
      while (line > begin && source_[line - 1] != '\r' &&
             source_[line - 1] != '\n')
        --line;
      const bool at_line_start =
          line == 0 || source_[line - 1] == '\r' || source_[line - 1] == '\n';
      if (at_line_start && AfterWhitespace(line) == end)
        literal.remove_suffix(end - line);
    }
    Literal(literal, begin, begin + literal.size());
  }
  struct RawTag {
    size_t end = std::string_view::npos;
    char left = 0;
    char right = 0;
  };
  RawTag FindRawTag(size_t open, std::string_view keyword,
                    bool allow_right_plus) const {
    size_t content = open + 2;
    const char left = content < source_.size() ? source_[content] : 0;
    if (left == '-' || left == '+')
      ++content;
    content = AfterWhitespace(content);
    if (source_.substr(content, keyword.size()) != keyword)
      return {};
    size_t close = AfterWhitespace(content + keyword.size());
    const char right = close < source_.size() ? source_[close] : 0;
    if (right == '-' || (allow_right_plus && right == '+'))
      ++close;
    if (source_.substr(close, 2) != "%}")
      return {};
    return {close + 2, left, right};
  }
  bool ScanRaw(size_t open, const RawTag &raw, size_t *cursor) {
    const size_t begin = raw.right == '-' ? AfterWhitespace(raw.end) : raw.end;
    for (size_t close = source_.find("{%", begin);
         close != std::string_view::npos;
         close = source_.find("{%", close + 2)) {
      const auto tag = FindRawTag(close, "endraw", true);
      if (tag.end == std::string_view::npos)
        continue;
      LiteralBeforeTag(begin, close, '%', tag.left);
      *cursor = tag.right == '-'   ? AfterWhitespace(tag.end)
                : tag.right == '+' ? tag.end
                                   : AfterNewline(tag.end);
      return true;
    }
    return Error(open, "missing endraw");
  }
  bool Scan() {
    // Jinja removes one final source newline before lexing. Doing this after
    // scanning could accidentally strip an earlier literal newline when a
    // trailing comment/block has already consumed the actual final newline.
    if (!source_.empty() && source_.back() == '\n') {
      source_.remove_suffix(1);
      if (!source_.empty() && source_.back() == '\r')
        source_.remove_suffix(1);
    } else if (!source_.empty() && source_.back() == '\r') {
      source_.remove_suffix(1);
    }
    size_t cursor = 0;
    while (cursor < source_.size()) {
      size_t open = source_.find('{', cursor);
      while (open != std::string_view::npos &&
             (open + 1 == source_.size() ||
              (source_[open + 1] != '{' && source_[open + 1] != '%' &&
               source_[open + 1] != '#')))
        open = source_.find('{', open + 1);
      if (open == std::string_view::npos) {
        Literal(source_.substr(cursor), cursor, source_.size());
        break;
      }
      const char kind = source_[open + 1];
      const char control = open + 2 < source_.size() ? source_[open + 2] : 0;
      if (kind == '%') {
        const auto raw = FindRawTag(open, "raw", false);
        if (raw.end != std::string_view::npos) {
          LiteralBeforeTag(cursor, open, kind, raw.left);
          if (!ScanRaw(open, raw, &cursor))
            return false;
          continue;
        }
      }
      if (control == '+') {
        constexpr auto message =
            "explicit plus whitespace control is not supported";
        if (!inventory_)
          return Error(open + 2, message);
        AddMissingFeature(source_, open + 2, "syntax.whitespace-plus", message,
                          *inventory_);
      }
      LiteralBeforeTag(cursor, open, kind, control);
      const size_t content =
          open + 2 + ((control == '-' || control == '+') ? 1 : 0);
      const std::string close = kind == '{' ? "}}" : kind == '%' ? "%}" : "#}";
      size_t at = content;
      char quote = 0;
      size_t quote_begin = 0;
      std::vector<char> brackets;
      for (; at < source_.size(); ++at) {
        char c = source_[at];
        if (kind != '#' && quote) {
          if (c == '\\' && at + 1 < source_.size()) {
            ++at;
            continue;
          }
          if (c == quote)
            quote = 0;
          continue;
        }
        if (kind != '#' && (c == '\'' || c == '"')) {
          quote = c;
          quote_begin = at;
          continue;
        }
        if (brackets.empty() && source_.substr(at, 2) == close)
          break;
        if (kind != '#') {
          if (c == '(' || c == '[' || c == '{')
            brackets.push_back(c);
          else if (c == ')' || c == ']' || c == '}') {
            const char expected = c == ')' ? '(' : c == ']' ? '[' : '{';
            if (brackets.empty() || brackets.back() != expected)
              return Error(at, "mismatched closing bracket");
            brackets.pop_back();
          }
        }
      }
      if (quote)
        return Error(quote_begin, "unterminated string literal");
      if (at + 1 >= source_.size())
        return Error(open, "unterminated template tag");
      bool trim_right = at > content && source_[at - 1] == '-';
      const bool preserve_right = at > content && source_[at - 1] == '+';
      if (preserve_right) {
        constexpr auto message =
            "explicit plus whitespace control is not supported";
        if (!inventory_)
          return Error(at - 1, message);
        AddMissingFeature(source_, at - 1, "syntax.whitespace-plus", message,
                          *inventory_);
      }
      size_t finish = at - (trim_right || preserve_right ? 1 : 0);
      if (kind != '#')
        segments_.push_back({kind == '{' ? Segment::Output : Segment::Statement,
                             "", content, finish});
      cursor = at + 2;
      if (trim_right)
        cursor = AfterWhitespace(cursor);
      else if (kind != '{')
        cursor = AfterNewline(cursor);
    }
    return true;
  }
  std::pair<std::string_view, size_t> Keyword(const Segment &s) const {
    size_t begin = s.begin;
    while (begin < s.end && Space(source_[begin]))
      ++begin;
    size_t end = begin;
    while (end < s.end && NamePart(source_[end]))
      ++end;
    return {source_.substr(begin, end - begin), end};
  }
  bool EmptyTail(const Segment &s, size_t at) {
    while (at < s.end && Space(source_[at]))
      ++at;
    return at == s.end || Error(at, "unexpected block arguments");
  }
  struct LoopControl {
    std::string flag;
    std::string exit;
    bool has_break = false;
    bool has_continue = false;
    size_t count = 0;
  };
  bool CheckLoopControlDepth(const std::vector<Node> &nodes, size_t depth) {
    for (const auto &node : nodes) {
      if (depth > 256)
        return Error(node.offset,
                     "continued loop exceeds compiler nesting limit");
      if (!CheckLoopControlDepth(node.body, depth + 1) ||
          !CheckLoopControlDepth(node.otherwise, depth + 1))
        return false;
    }
    return true;
  }
  static bool GuardLoopTail(std::vector<Node> *nodes,
                            const LoopControl &control) {
    bool continued = false;
    // Process the tail first so every guard has only one physical copy of its
    // source statements and preserves the original evaluation order.
    for (size_t i = nodes->size(); i > 0; --i) {
      auto &node = (*nodes)[i - 1];
      bool skips = node.kind == Node::Kind::Set &&
                   (node.text == control.flag || node.text == control.exit);
      if (node.kind == Node::Kind::If || node.kind == Node::Kind::Generation) {
        skips |= GuardLoopTail(&node.body, control);
        skips |= GuardLoopTail(&node.otherwise, control);
      }
      if (!skips)
        continue;
      continued = true;
      if (i == nodes->size())
        continue;
      Node guard;
      guard.kind = Node::Kind::If;
      guard.offset = node.end;
      guard.end = nodes->back().end;
      guard.expression.kind = Expr::Kind::Unary;
      guard.expression.text = "not";
      Expr condition;
      condition.kind = Expr::Kind::Name;
      condition.text = control.flag;
      if (control.has_break) {
        Expr exited;
        exited.kind = Expr::Kind::Name;
        exited.text = control.exit;
        Expr either;
        either.kind = Expr::Kind::Binary;
        either.text = "or";
        either.args = {std::move(condition), std::move(exited)};
        condition = std::move(either);
      }
      guard.expression.args.push_back(std::move(condition));
      auto tail = nodes->begin() + i;
      guard.body.assign(std::make_move_iterator(tail),
                        std::make_move_iterator(nodes->end()));
      nodes->erase(tail, nodes->end());
      nodes->push_back(std::move(guard));
    }
    return continued;
  }
  bool Nodes(std::initializer_list<std::string_view> stop,
             std::vector<Node> *out, size_t depth, size_t elif_depth,
             LoopControl *continuation = nullptr) {
    if (depth > 64 || depth + elif_depth > 256)
      return Error(position_ < segments_.size() ? segments_[position_].begin
                                                : source_.size(),
                   "template block nesting exceeds compiler limit");
    while (position_ < segments_.size()) {
      const Segment &s = segments_[position_];
      auto keyword = s.kind == Segment::Statement
                         ? Keyword(s)
                         : std::pair<std::string_view, size_t>{"", 0};
      if (s.kind == Segment::Statement &&
          std::find(stop.begin(), stop.end(), keyword.first) != stop.end())
        return true;
      Node node;
      node.offset = s.begin;
      node.end = s.end;
      if (s.kind == Segment::Text) {
        node.kind = Node::Kind::Text;
        node.text = s.text;
        ++position_;
      } else if (s.kind == Segment::Output) {
        node.kind = Node::Kind::Output;
        if (!ExpressionParser(source_, s.begin, s.end, diagnostic_)
                 .Parse(&node.expression))
          return false;
        ++position_;
      } else if (keyword.first == "set") {
        node.kind = Node::Kind::Set;
        bool capture = false;
        if (!ExpressionParser(source_, keyword.second, s.end, diagnostic_)
                 .ParseSet(&node.text, &node.expression, &capture))
          return false;
        ++position_;
        if (capture) {
          node.kind = Node::Kind::Capture;
          if (!Nodes({"endset"}, &node.body, depth + 1, elif_depth))
            return false;
          if (position_ == segments_.size())
            return Error(s.begin, "missing endset");
          const auto closing = Keyword(segments_[position_]);
          if (!EmptyTail(segments_[position_], closing.second))
            return false;
          node.end = segments_[position_++].end;
        }
      } else if (keyword.first == "if") {
        if (!If(&node, depth, elif_depth, continuation))
          return false;
      } else if (keyword.first == "continue" || keyword.first == "break") {
        if (!continuation)
          return Error(s.begin, std::string(keyword.first) +
                                    " is only supported inside a loop body");
        if (!EmptyTail(s, keyword.second))
          return false;
        node.kind = Node::Kind::Set;
        if (++continuation->count > 64)
          return Error(s.begin,
                       "continued loop exceeds compiler nesting limit");
        const bool exits = keyword.first == "break";
        node.text = exits ? continuation->exit : continuation->flag;
        continuation->has_break |= exits;
        continuation->has_continue |= !exits;
        lowered_loop_control_ = true;
        node.expression.kind = Expr::Kind::Boolean;
        node.expression.text = "true";
        ++position_;
      } else if (keyword.first == "generation") {
        node.kind = Node::Kind::Generation;
        if (!EmptyTail(s, keyword.second))
          return false;
        ++position_;
        if (!Nodes({"endgeneration"}, &node.body, depth + 1, elif_depth,
                   continuation))
          return false;
        if (position_ == segments_.size())
          return Error(s.begin, "missing endgeneration");
        const auto closing = Keyword(segments_[position_]);
        if (!EmptyTail(segments_[position_], closing.second))
          return false;
        node.end = segments_[position_++].end;
      } else if (keyword.first == "macro") {
        node.kind = Node::Kind::Macro;
        if (!ExpressionParser(source_, keyword.second, s.end, diagnostic_)
                 .ParseMacro(&node.text, &node.parameters, &node.defaults))
          return false;
        ++position_;
        if (!Nodes({"endmacro"}, &node.body, depth + 1, elif_depth))
          return false;
        if (position_ == segments_.size())
          return Error(s.begin, "missing endmacro");
        const auto closing = Keyword(segments_[position_]);
        if (!EmptyTail(segments_[position_], closing.second))
          return false;
        node.end = segments_[position_++].end;
      } else if (keyword.first == "for") {
        node.kind = Node::Kind::For;
        if (!ExpressionParser(source_, keyword.second, s.end, diagnostic_)
                 .ParseFor(&node.text, &node.expression, &node.predicate))
          return false;
        ++position_;
        // No stock template identifier can collide with this loop-local name.
        const auto id = std::to_string(node.offset);
        LoopControl local{"$continue_" + id, "$break_" + id};
        if (!Nodes({"else", "endfor"}, &node.body, depth + 1, elif_depth,
                   &local))
          return false;
        const bool can_continue = GuardLoopTail(&node.body, local);
        if (local.has_break)
          node.loop_exit = local.exit;
        if (can_continue) {
          Node initialize;
          initialize.kind = Node::Kind::Set;
          initialize.text = local.flag;
          initialize.offset = s.end;
          initialize.end = s.end;
          initialize.expression.kind = Expr::Kind::Boolean;
          initialize.expression.text = "false";
          node.body.insert(node.body.begin(), std::move(initialize));
        }
        if (position_ == segments_.size())
          return Error(s.begin, "missing endfor");
        auto closing = Keyword(segments_[position_]);
        if (!EmptyTail(segments_[position_], closing.second))
          return false;
        if (closing.first == "else") {
          // Loop-else observes whether the body reaches its footer, not just
          // whether the iterator produced a row.
          if (local.has_continue)
            return Error(closing.second,
                         "continue with loop else is unsupported");
          ++position_;
          if (!Nodes({"endfor"}, &node.otherwise, depth + 1, elif_depth))
            return false;
          if (position_ == segments_.size())
            return Error(s.begin, "missing endfor");
          closing = Keyword(segments_[position_]);
          if (!EmptyTail(segments_[position_], closing.second))
            return false;
        }
        node.end = segments_[position_++].end;
      } else
        return Error(s.begin, "unsupported or misplaced template statement: " +
                                  std::string(keyword.first));
      out->push_back(std::move(node));
    }
    return true;
  }
  bool If(Node *node, size_t depth, size_t elif_depth,
          LoopControl *continuation) {
    std::vector<Node *> branches;
    for (;;) {
      const Segment &s = segments_[position_++];
      const auto keyword = Keyword(s);
      node->kind = Node::Kind::If;
      node->offset = s.begin;
      branches.push_back(node);
      if (!ExpressionParser(source_, keyword.second, s.end, diagnostic_)
               .Parse(&node->expression) ||
          !Nodes({"elif", "else", "endif"}, &node->body, depth + 1, elif_depth,
                 continuation))
        return false;
      if (position_ == segments_.size())
        return Error(s.begin, "missing endif");
      auto closing = Keyword(segments_[position_]);
      if (closing.first == "elif") {
        // A flat chain does not consume syntactic block depth. It still adds
        // an If level to the AST traversed by recursive analysis and lowering.
        ++elif_depth;
        node = &node->otherwise.emplace_back();
        continue;
      }
      if (!EmptyTail(segments_[position_], closing.second))
        return false;
      if (closing.first == "else") {
        ++position_;
        if (!Nodes({"endif"}, &node->otherwise, depth + 1, elif_depth,
                   continuation))
          return false;
        if (position_ == segments_.size())
          return Error(s.begin, "missing endif");
        closing = Keyword(segments_[position_]);
        if (!EmptyTail(segments_[position_], closing.second))
          return false;
      }
      const size_t end = segments_[position_++].end;
      for (auto *branch : branches)
        branch->end = end;
      return true;
    }
  }
  std::string_view source_;
  Diagnostic *diagnostic_;
  std::vector<Segment> segments_;
  size_t position_ = 0;
  bool lowered_loop_control_ = false;
  Diagnostic *inventory_ = nullptr;
};
} // namespace

size_t internal::Utf8CodePoint(std::string_view text, size_t position,
                               uint32_t *value) {
  return CodePoint(text, position, value);
}

size_t internal::Utf8PrefixLength(std::string_view text) {
  size_t cursor = 0;
  while (cursor < text.size()) {
    uint32_t code_point;
    const size_t length = CodePoint(text, cursor, &code_point);
    if (!length)
      break;
    cursor += length;
  }
  return cursor;
}

void CollectMissingSyntax(std::string_view source, Diagnostic &diagnostic) {
  TemplateParser(source, nullptr).CollectMissingSyntax(diagnostic);
}

bool ParseTemplate(std::string_view source, Template *out,
                   Diagnostic *diagnostic) {
  if (!out) {
    if (diagnostic) {
      diagnostic->offset = 0;
      diagnostic->message = "parser needs an output slot";
    }
    return false;
  }
  Diagnostic failure;
  if (TemplateParser(source, &failure).Parse(out)) {
    if (diagnostic)
      *diagnostic = {};
    return true;
  }
  if (diagnostic) {
    CollectMissingSyntax(source, failure);
    constexpr std::string_view statement_prefix =
        "unsupported or misplaced template statement: ";
    const std::string_view message = failure.message;
    for (const auto &[reason, tag] : kUnsupportedSyntax) {
      if (message == reason) {
        failure.unsupported = true;
        AddMissingFeature(source, failure.offset, tag, message, failure);
        break;
      }
    }
    if (message.substr(0, statement_prefix.size()) == statement_prefix) {
      const auto tag =
          "statement." + std::string(message.substr(statement_prefix.size()));
      failure.unsupported = std::any_of(
          failure.missing_features.begin(), failure.missing_features.end(),
          [&](const auto &feature) { return feature.tag == tag; });
    }
    *diagnostic = std::move(failure);
  }
  return false;
}
} // namespace hrx::jinja
