// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/text/serve/turn_controls_internal.h"

#include "lib/text/serve/control_module.h"
#include "lib/text/serve/format_dispatch.h"

#include <algorithm>

namespace hrx::text::serve::internal {
using hrx::jinja::internal::LoomText;
using hrx::jinja::internal::SymbolRef;

void EmitAppendValidation(ControlModule &module,
                          const std::vector<std::string> &append_checks) {
  auto &code = module.body;
  {
    module.Declare({"text.json_quote"}, {{"buffer"}, {"buffer"}, {"value"}});
    module.Declare({"text.input_set_member"}, {{"buffer", "buffer", "buffer"},
                                               {"buffer"},
                                               {"object", "key", "value"}});
    module.Declare({"text.equal"}, {{"buffer", "buffer"}, {"i1"}, {"a", "b"}});
    module.Declare({"text.join8"}, {{"buffer", "buffer", "buffer", "buffer",
                                     "buffer", "buffer", "buffer", "buffer"},
                                    {"buffer"},
                                    {"a", "b", "c", "d", "e", "f", "g", "h"}});
    module.Declare(
        {"text.slice"},
        {{"buffer", "offset", "offset"}, {"buffer"}, {"text", "begin", "end"}});
    module.Declare({"jinja.integer"}, {{"i64"}, {"buffer"}, {"a0"}});
    module.Declare(
        {"require"},
        {{"i32", "buffer"}, {}, {"condition", "diagnostic"}, "input", false});
    code += module.Functions(
        {"text.turn_check", "text.turn_set", "text.turn_environment",
         "text.turn_prefix", "text.append_valid"},
        LoomText{"\n\nfunc.def inline "} + SymbolRef{"text.turn_check"} +
            R"LOOM((%valid: i1) {
  %flag = scalar.extui %valid : i1 to i32
  %error = buffer.constant utf8("invalid source-derived turn completion") : buffer
  func.call )LOOM" +
            SymbolRef{"require"} +
            "(%flag, %error) : (i32, buffer)\n  func.return\n}\n\nfunc.def inline " +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%object: buffer, %key: buffer, %value: buffer) -> (buffer) {
  %quoted = func.call )LOOM" +
            SymbolRef{"text.json_quote"} +
            "(%value) : (buffer) -> (buffer)\n  %result = func.call " +
            SymbolRef{"text.input_set_member"} +
            R"LOOM((%object, %key, %quoted) : (buffer, buffer, buffer) -> (buffer)
  func.return %result : buffer
}
func.def inline )LOOM" +
            SymbolRef{"text.turn_environment"} +
            R"LOOM((%content: buffer, %reasoning: buffer, %tools: buffer) -> (buffer) {
  %empty_object = buffer.constant utf8("{}") : buffer
  %content_key = buffer.constant utf8("content") : buffer
  %reason_key = buffer.constant utf8("reasoning_content") : buffer
  %calls_key = buffer.constant utf8("tool_calls") : buffer
  %zero = index.constant 0 : offset
  %content_bytes = buffer.length %content
  %empty_content = index.cmp eq, %content_bytes, %zero : offset
  %tool_bytes = buffer.length %tools
  %has_tools = index.cmp ne, %tool_bytes, %zero : offset
  // Successful generated render_tool fragments are nonempty. Native completion
  // concatenates exactly those fragments, so this preserves its NULL content
  // rule for tool-only assistants without changing original history values.
  %null_content = scalar.andi %empty_content, %has_tools : i1
  %content_object = scf.if %null_content -> (buffer) {
    %null = buffer.constant utf8("null") : buffer
    %updated = func.call )LOOM" +
            SymbolRef{"text.input_set_member"} +
            R"LOOM((%empty_object, %content_key, %null) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  } else {
    %updated = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%empty_object, %content_key, %content) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  }
  %reason_bytes = buffer.length %reasoning
  %has_reason = index.cmp ne, %reason_bytes, %zero : offset
  %with_reason = scf.if %has_reason -> (buffer) {
    %updated = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%content_object, %reason_key, %reasoning) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  } else { scf.yield %content_object : buffer }
  %assistant = scf.if %has_tools -> (buffer) {
    %updated = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%with_reason, %calls_key, %tools) : (buffer, buffer, buffer) -> (buffer)
    scf.yield %updated : buffer
  } else { scf.yield %with_reason : buffer }
  %globals = func.call )LOOM" +
            SymbolRef{"text.template_globals"} +
            "() : () -> (buffer)\n  %assistant_key = global.load " +
            SymbolRef{"turn.assistant_key"} +
            " : buffer\n  %with_assistant = func.call " +
            SymbolRef{"text.input_set_member"} +
            R"LOOM((%globals, %assistant_key, %assistant) : (buffer, buffer, buffer) -> (buffer)
  %tools_key = global.load )LOOM" +
            SymbolRef{"turn.formatted_tools_key"} +
            " : buffer\n  %environment = func.call " +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%with_assistant, %tools_key, %tools) : (buffer, buffer, buffer) -> (buffer)
  func.return %environment : buffer
}
func.def inline )LOOM" +
            SymbolRef{"text.turn_prefix"} +
            R"LOOM((%prompt: buffer, %tail: buffer) -> (buffer) {
  %length = buffer.length %prompt
  %tail_length = buffer.length %tail
  %fits = index.cmp ule, %tail_length, %length : offset
  func.call )LOOM" +
            SymbolRef{"text.turn_check"} + R"LOOM((%fits) : (i1)
  %end = index.sub %length, %tail_length : offset
  %actual = func.call )LOOM" +
            SymbolRef{"text.slice"} +
            R"LOOM((%prompt, %end, %length) : (buffer, offset, offset) -> (buffer)
  %exact = func.call )LOOM" +
            SymbolRef{"text.equal"} +
            "(%actual, %tail) : (buffer, buffer) -> (i1)\n  func.call " +
            SymbolRef{"text.turn_check"} +
            "(%exact) : (i1)\n  %zero = index.constant 0 : offset\n  %prefix = func.call " +
            SymbolRef{"text.slice"} +
            R"LOOM((%prompt, %zero, %end) : (buffer, offset, offset) -> (buffer)
  func.return %prefix : buffer
}
func.def )LOOM" +
            SymbolRef{"text.append_valid"} +
            R"LOOM((%environment: buffer, %state: i64) -> (i1) {
  %shift = scalar.constant 32 : i64
  %format = scalar.shrui %state, %shift : i64
)LOOM");
  }
  AppendFormatDispatch(
      code, append_checks.size(), "  ", {"valid"}, "i1",
      [&](size_t id, const std::string &indent) {
        if (append_checks[id].empty()) {
          code += indent + "  %ok = scalar.constant true : i1\n";
        } else {
          code += indent + "  %checked = func.call " +
                  SymbolRef{append_checks[id]} +
                  "(%environment) : (buffer) -> (buffer)\n";
          code += indent + "  %one = buffer.constant utf8(\"1\") : buffer\n";
          code += indent +
                  (LoomText{"  %ok = func.call "} + SymbolRef{"text.equal"} +
                   "(%checked, %one) : (buffer, buffer) -> (i1)\n");
        }
        code += indent + "  scf.yield %ok : i1\n";
      },
      [&](const std::string &indent) {
        code += indent + "%invalid = scalar.constant false : i1\n";
        code += indent + (LoomText{"func.call "} +
                          SymbolRef{"text.turn_check"} + "(%invalid) : (i1)\n");
        code += indent + "scf.yield %invalid : i1\n";
      });
}

void EmitCompletionHooks(ControlModule &module,
                         const std::vector<std::string> &turns,
                         const std::vector<bool> &direct_turns,
                         const std::vector<std::string> &append_errors,
                         const std::string &reflow_entry,
                         bool deferred_formatter, bool allow_terminal_reuse) {
  auto &code = module.body;
  code += module.Functions(
      {"text.completion_initial"},
      LoomText{"\n  func.return %valid0 : i1\n}\nfunc.def public "} +
          SymbolRef{"text.completion_initial"} +
          "(%environment: buffer, %state: i64) -> (i64) {\n");
  code += "  %reflow = func.call " + SymbolRef{reflow_entry} +
          "(%environment) : (buffer) -> (buffer)\n";
  code += module.Functions(
      {"complete_text"},
      LoomText{
          "\n  %one = buffer.constant utf8(\"1\") : buffer\n  %changed = func.call "} +
          SymbolRef{"text.equal"} +
          R"LOOM((%reflow, %one) : (buffer, buffer) -> (i1)
  %flag = scalar.constant 8 : i64
  %zero = scalar.constant 0 : i64
  %bits = scf.select %changed, %flag, %zero : i64
  %append_valid = func.call )LOOM" +
          SymbolRef{"text.append_valid"} +
          R"LOOM((%environment, %state) : (buffer, i64) -> (i1)
  %invalid_bit = scalar.constant 16 : i64
  %append_bits = scf.select %append_valid, %zero, %invalid_bit : i64
  %metadata = scalar.ori %bits, %append_bits : i64
  %result = scalar.ori %state, %metadata : i64
  func.return %result : i64
}
func.def public )LOOM" +
          SymbolRef{"complete_text"} +
          R"LOOM((%prompt: buffer, %response: buffer, %content: buffer, %reasoning: buffer, %tools: buffer, %initial_state: i64, %final_state: i64) -> (buffer, i32) {
  %shift = scalar.constant 32 : i64
  %format = scalar.shrui %initial_state, %shift : i64
)LOOM");
  const std::string completion_tools =
      deferred_formatter ? "%formatted_tools" : "%tools";
  if (deferred_formatter)
    code += (LoomText{"  %formatted_tools = func.call "} +
             SymbolRef{"text.turn_format_tools"} +
             "(%tools, %format) : (buffer, i64) -> (buffer)\n");
  const bool all_direct = std::all_of(direct_turns.begin(), direct_turns.end(),
                                      [](bool value) { return value; });
  if (all_direct)
    code += (LoomText{"  %environment = func.call "} +
             SymbolRef{"text.template_globals"} + "() : () -> (buffer)\n");
  else
    code += (LoomText{"  %environment = func.call "} +
             SymbolRef{"text.turn_environment"} + "(%content, %reasoning, ") +
            completion_tools + ") : (buffer, buffer, buffer) -> (buffer)\n";
  code += R"(

  %append_mask = scalar.constant 16 : i64
  %append_bits = scalar.andi %initial_state, %append_mask : i64
  %zero64 = scalar.constant 0 : i64
  %append_invalid = scalar.cmpi ne, %append_bits, %zero64 : i64
)";
  AppendFormatDispatch(
      code, turns.size(), "  ", {"canonical"}, "buffer",
      [&](size_t id, const std::string &indent) {
        const auto n = std::to_string(id);
        code += indent + "  %tail = global.load " +
                SymbolRef{"turn.generation." + n} + " : buffer\n";
        code += indent + (LoomText{"  %prefix = func.call "} +
                          SymbolRef{"text.turn_prefix"} +
                          "(%prompt, %tail) : (buffer, buffer) -> (buffer)\n");
        code += indent + "  %turn = scf.if %append_invalid -> (buffer) {\n";
        if (!append_errors[id].empty()) {
          if (all_direct)
            code += indent +
                    (LoomText{"    %error_environment = func.call "} +
                     SymbolRef{"text.turn_environment"} +
                     "(%content, %reasoning, ") +
                    completion_tools +
                    ") : (buffer, buffer, buffer) -> (buffer)\n";
          code += indent + "    %error = func.call " +
                  SymbolRef{append_errors[id]} +
                  (all_direct ? "(%error_environment)" : "(%environment)") +
                  " : (buffer) -> (buffer)\n";
          code += indent + "    scf.yield %error : buffer\n";
        } else {
          code += indent + "    %valid = scalar.constant false : i1\n";
          code += indent + (LoomText{"    func.call "} +
                            SymbolRef{"text.turn_check"} + "(%valid) : (i1)\n");
          code += indent + "    %empty = buffer.constant utf8(\"\") : buffer\n";
          code += indent + "    scf.yield %empty : buffer\n";
        }
        code += indent + "  } else {\n";
        code += indent + "    %rendered = func.call " + SymbolRef{turns[id]} +
                (direct_turns[id] ? "(%environment, %content, %reasoning, " +
                                        completion_tools +
                                        ") : (buffer, buffer, buffer, buffer)"
                                  : "(%environment) : (buffer)") +
                " -> (buffer)\n";
        code += indent + "    scf.yield %rendered : buffer\n";
        code += indent + "  }\n";
        code += indent + "  %empty = buffer.constant utf8(\"\") : buffer\n";
        code += indent + "  %frame_tail = global.load " +
                SymbolRef{"turn.frame_tail." + n} + " : buffer\n";
        code +=
            indent +
            (LoomText{"  %result = func.call "} + SymbolRef{"text.join8"} +
             R"LOOM((%prefix, %frame_tail, %turn, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
)LOOM");
        code += indent + "  scf.yield %result : buffer\n";
      },
      [&](const std::string &indent) {
        code += indent + "%invalid = scalar.constant false : i1\n";
        code += indent + (LoomText{"func.call "} +
                          SymbolRef{"text.turn_check"} + "(%invalid) : (i1)\n");
        code += indent + "%empty = buffer.constant utf8(\"\") : buffer\n";
        code += indent + "scf.yield %empty : buffer\n";
      });
  code +=
      (LoomText{"\n  %terminal = func.call "} +
       SymbolRef{"loom_port.tokens.terminal_marker"} +
       R"LOOM(() : () -> (buffer)
  %empty = buffer.constant utf8("") : buffer
  %expected = func.call )LOOM" +
       SymbolRef{"text.join8"} +
       R"LOOM((%prompt, %response, %terminal, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  %exact = func.call )LOOM" +
       SymbolRef{"text.equal"} +
       "(%canonical0, %expected) : (buffer, buffer) -> (i1)\n  %visible = func.call " +
       SymbolRef{"text.equal"} +
       "(%response, %content) : (buffer, buffer) -> (i1)\n  %no_reason = func.call " +
       SymbolRef{"text.equal"} +
       "(%reasoning, %empty) : (buffer, buffer) -> (i1)\n  %no_tools = func.call " +
       SymbolRef{"text.equal"} +
       "(%tools, %empty) : (buffer, buffer) -> (i1)\n  %empty_terminal = func.call " +
       SymbolRef{"text.equal"} +
       R"LOOM((%terminal, %empty) : (buffer, buffer) -> (i1)
  %true = scalar.constant true : i1
  %has_terminal = scalar.xori %empty_terminal, %true : i1
)LOOM");
  code += std::string("  %reuse_allowed = scalar.constant ") +
          (allow_terminal_reuse ? "true" : "false") + " : i1\n";
  code += R"(
  %usable_terminal = scalar.andi %has_terminal, %reuse_allowed : i1
  %mask = scalar.constant 8 : i64
  %reflow = scalar.andi %initial_state, %mask : i64
  %zero = scalar.constant 0 : i64
  %stable = scalar.cmpi eq, %reflow, %zero : i64
  %same = scalar.andi %exact, %visible : i1
  %plain = scalar.andi %no_reason, %no_tools : i1
  %terminal_ok = scalar.andi %usable_terminal, %stable : i1
  %eligible = scalar.andi %same, %plain : i1
  %candidate = scalar.andi %eligible, %terminal_ok : i1
  %candidate32 = scalar.extui %candidate : i1 to i32
  func.return %canonical0, %candidate32 : buffer, i32
}
)";
}

namespace {
void EmitDeferredToolDispatch(ControlModule &module,
                              const TurnToolRenderers &renderers) {
  auto &code = module.body;
  {
    module.Declare({"members"},
                   {{"buffer"}, {"buffer", "i32", "i64"}, {"value"}, "json"});
    module.Declare({"text.input_member"},
                   {{"buffer", "buffer", "i64", "i64"},
                    {"buffer", "buffer", "i64"},
                    {"source", "members", "count", "ordinal"}});
    module.Declare({"text.string"},
                   {{"buffer", "buffer"}, {"buffer", "i1"}, {"json", "key"}});
    code += module.Functions(
        {"render_tool", "text.turn_format_tools"},
        LoomText{R"LOOM(
// Native concatenates source-owned fragments. They are not public tool JSON.
func.def public )LOOM"} +
            SymbolRef{"render_tool"} +
            R"LOOM((%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %object = buffer.constant utf8("{}") : buffer
  %name_key = buffer.constant utf8("name") : buffer
  %args_key = buffer.constant utf8("arguments") : buffer
  %named = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%object, %name_key, %name) : (buffer, buffer, buffer) -> (buffer)
  %record = func.call )LOOM" +
            SymbolRef{"text.turn_set"} +
            R"LOOM((%named, %args_key, %arguments) : (buffer, buffer, buffer) -> (buffer)
  %zero = scalar.constant 0 : i64
  %valid = scalar.cmpi sge, %ordinal, %zero : i64
  func.call )LOOM" +
            SymbolRef{"text.turn_check"} + R"LOOM((%valid) : (i1)
  %first = scalar.cmpi eq, %ordinal, %zero : i64
  %empty = buffer.constant utf8("") : buffer
  %comma = buffer.constant utf8(",") : buffer
  %separator = scf.select %first, %empty, %comma : buffer
  %result = func.call )LOOM" +
            SymbolRef{"text.join8"} +
            R"LOOM((%separator, %record, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  %length = buffer.length %result
  %wide = index.cast %length : offset to i64
  func.return %result, %wide : buffer, i64
}
func.def )LOOM" +
            SymbolRef{"text.turn_format_tools"} +
            R"LOOM((%fragments: buffer, %format: i64) -> (buffer) {
  %open = buffer.constant utf8("[") : buffer
  %close = buffer.constant utf8("]") : buffer
  %empty = buffer.constant utf8("") : buffer
  %array = func.call )LOOM" +
            SymbolRef{"text.join8"} +
            R"LOOM((%open, %fragments, %close, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
  %records, %kind, %count0 = func.call )LOOM" +
            SymbolRef{"members"} +
            R"LOOM((%array) : (buffer) -> (buffer, i32, i64)
  %array_kind = scalar.constant 3 : i32
  %is_array = scalar.cmpi eq, %kind, %array_kind : i32
  func.call )LOOM" +
            SymbolRef{"text.turn_check"} + R"LOOM((%is_array) : (i1)
  %count64 = scalar.assume %count0 [range(%count0, 0, 2147483647)] : i64
  %count = index.cast %count64 : i64 to index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %name_key = buffer.constant utf8("name") : buffer
  %args_key = buffer.constant utf8("arguments") : buffer
  %result = scf.for %i = [%zero to %count step %one](%prior = %empty : buffer) -> (buffer) {
    %ordinal = index.cast %i : index to i64
    %ignored, %record, %record_kind = func.call )LOOM" +
            SymbolRef{"text.input_member"} +
            R"LOOM((%array, %records, %count64, %ordinal) : (buffer, buffer, i64, i64) -> (buffer, buffer, i64)
    %name, %has_name = func.call )LOOM" +
            SymbolRef{"text.string"} +
            R"LOOM((%record, %name_key) : (buffer, buffer) -> (buffer, i1)
    %args, %has_args = func.call )LOOM" +
            SymbolRef{"text.string"} +
            R"LOOM((%record, %args_key) : (buffer, buffer) -> (buffer, i1)
    %valid = scalar.andi %has_name, %has_args : i1
    func.call )LOOM" +
            SymbolRef{"text.turn_check"} + "(%valid) : (i1)\n");
  }
  AppendFormatDispatch(
      code, renderers.by_format.size(), "    ", {"call"}, "buffer",
      [&](size_t id, const std::string &indent) {
        code +=
            indent + "  %call, %length = func.call " +
            SymbolRef{"text.turn_call_" + std::to_string(id)} +
            "(%name, %args, %ordinal) : (buffer, buffer, i64) -> (buffer, i64)\n";
        code += indent + "  scf.yield %call : buffer\n";
      },
      [&](const std::string &indent) {
        code += indent + "%invalid = scalar.constant false : i1\n";
        code += indent + (LoomText{"func.call "} +
                          SymbolRef{"text.turn_check"} + "(%invalid) : (i1)\n");
        code += indent + "scf.yield %empty : buffer\n";
      });
  code +=
      (LoomText{"\n    %joined = func.call "} + SymbolRef{"text.join8"} +
       R"LOOM((%prior, %call0, %empty, %empty, %empty, %empty, %empty, %empty) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer) -> (buffer)
    scf.yield %joined : buffer
  }
  func.return %result : buffer
}
)LOOM");
}
} // namespace

void EmitToolHooks(ControlModule &module, const TurnToolRenderers &renderers) {
  auto &code = module.body;
  if (!renderers.available) {
    code += module.Functions(
        {"render_tool"},
        LoomText{"\nfunc.def public "} + SymbolRef{"render_tool"} +
            R"LOOM((%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {
  %empty = buffer.constant utf8("") : buffer
  %zero = scalar.constant 0 : i64
  func.return %empty, %zero : buffer, i64
}
)LOOM");
  } else {
    const auto count = renderers.deferred ? renderers.by_format.size() : 1;
    for (size_t id = 0; id < count; ++id) {
      const auto &formatter =
          renderers.deferred ? renderers.by_format[id] : renderers.common;
      const bool mapped_arguments = renderers.deferred
                                        ? renderers.maps_by_format[id]
                                        : renderers.maps_arguments;
      if (renderers.deferred) {
        const auto hook_name = "text.turn_call_" + std::to_string(id);
        module.Own(hook_name);
        code +=
            "func.def " + SymbolRef{hook_name} +
            "(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {\n";
      } else {
        code += module.Functions(
            {"render_tool"},
            LoomText{"func.def public "} + SymbolRef{"render_tool"} +
                "(%name: buffer, %arguments: buffer, %ordinal: i64) -> (buffer, i64) {\n");
      }
      code +=
          (LoomText{R"LOOM(
  %object = buffer.constant utf8("{}") : buffer
  %name_key = buffer.constant utf8("name") : buffer
  %arguments_key = buffer.constant utf8("arguments") : buffer
  %function_key = buffer.constant utf8("function") : buffer
  %with_name = func.call )LOOM"} +
           SymbolRef{"text.turn_set"} +
           "(%object, %name_key, %name) : (buffer, buffer, buffer) -> (buffer)\n");
      code +=
          "  %function = func.call " +
          SymbolRef{mapped_arguments ? "text.input_set_member"
                                     : "text.turn_set"} +
          "(%with_name, %arguments_key, %arguments) : (buffer, buffer, buffer) -> (buffer)\n";
      code +=
          (LoomText{"\n  %call = func.call "} +
           SymbolRef{"text.input_set_member"} +
           R"LOOM((%object, %function_key, %function) : (buffer, buffer, buffer) -> (buffer)
  %globals = func.call )LOOM" +
           SymbolRef{"text.template_globals"} +
           "() : () -> (buffer)\n  %assistant_key = global.load " +
           SymbolRef{"turn.assistant_key"} +
           " : buffer\n  %with_call = func.call " +
           SymbolRef{"text.input_set_member"} +
           R"LOOM((%globals, %assistant_key, %call) : (buffer, buffer, buffer) -> (buffer)
  %ordinal_key = global.load )LOOM" +
           SymbolRef{"turn.ordinal_key"} +
           " : buffer\n  %ordinal_text = func.call " +
           SymbolRef{"jinja.integer"} +
           "(%ordinal) : (i64) -> (buffer)\n  %environment = func.call " +
           SymbolRef{"text.input_set_member"} +
           R"LOOM((%with_call, %ordinal_key, %ordinal_text) : (buffer, buffer, buffer) -> (buffer)
)LOOM");
      code += "  %rendered_call = func.call " +
              SymbolRef{formatter.entrypoint} +
              "(%environment) : (buffer) -> (buffer)\n";
      if (renderers.singleton) {
        code += (LoomText{R"LOOM(
  %zero64 = scalar.constant 0 : i64
  %first = scalar.cmpi eq, %ordinal, %zero64 : i64
  func.call )LOOM"} +
                 SymbolRef{"text.turn_check"} + "(%first) : (i1)\n ");
        if (!renderers.factored) {
          code +=
              (LoomText{"\n  %header = global.load "} +
               SymbolRef{"turn.call_header"} +
               " : buffer\n  %suffix = global.load " +
               SymbolRef{"turn.call_suffix"} +
               " : buffer\n  %without_suffix = func.call " +
               SymbolRef{"text.turn_prefix"} +
               R"LOOM((%rendered_call, %suffix) : (buffer, buffer) -> (buffer)
  %zero = index.constant 0 : offset
  %header_length = buffer.length %header
  %full_length = buffer.length %without_suffix
  %fits = index.cmp ule, %header_length, %full_length : offset
  func.call )LOOM" +
               SymbolRef{"text.turn_check"} +
               "(%fits) : (i1)\n  %actual_header = func.call " +
               SymbolRef{"text.slice"} +
               R"LOOM((%without_suffix, %zero, %header_length) : (buffer, offset, offset) -> (buffer)
  %same_header = func.call )LOOM" +
               SymbolRef{"text.equal"} +
               "(%actual_header, %header) : (buffer, buffer) -> (i1)\n  func.call " +
               SymbolRef{"text.turn_check"} +
               "(%same_header) : (i1)\n  %result = func.call " +
               SymbolRef{"text.slice"} +
               R"LOOM((%without_suffix, %header_length, %full_length) : (buffer, offset, offset) -> (buffer)
)LOOM");
        }
      }
      const std::string result_name = renderers.singleton && !renderers.factored
                                          ? "%result"
                                          : "%rendered_call";
      code += "  %length = buffer.length " + result_name + "\n";
      code += "  %zero_length = index.constant 0 : offset\n";
      code += "  %nonempty = index.cmp ne, %length, %zero_length : offset\n";
      code += (LoomText{"  func.call "} + SymbolRef{"text.turn_check"} +
               "(%nonempty) : (i1)\n");
      code += "  %length64 = index.cast %length : offset to i64\n";
      code += "  func.return " + result_name + ", %length64 : buffer, i64\n}\n";
    }
  }
  if (renderers.deferred)
    EmitDeferredToolDispatch(module, renderers);
}

} // namespace hrx::text::serve::internal
