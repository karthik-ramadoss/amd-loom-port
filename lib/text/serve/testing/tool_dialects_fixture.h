// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_TEXT_TOOL_DIALECTS_FIXTURE_H_
#define LOOM_PORT_TEXT_TOOL_DIALECTS_FIXTURE_H_
#include <string>

namespace hrx::text::serve {
inline constexpr char kToolDialectsFixture[] = R"JINJA(
{%- set wire = tool_call_format if tool_call_format is defined else 'xml' -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{{- '<assistant>' -}}
{%- if m.reasoning_content -%}{{- '<think>'+m.reasoning_content+'</think>' -}}{%- endif -%}
{%- if m.content -%}{{- m.content -}}{%- endif -%}
{%- if m.tool_calls -%}
{%- if wire == 'json' -%}
{%- for c in m.tool_calls -%}
{%- if (loop.first and m.content) or not loop.first -%}{{- '\n' -}}{%- endif -%}
{{- '<tool_call>{"name":"'+c.function.name+'","arguments":' -}}
{%- if c.function.arguments is string -%}{{- c.function.arguments -}}{%- else -%}{{- c.function.arguments|tojson -}}{%- endif -%}
{{- '}</tool_call>' -}}
{%- endfor -%}
{%- else -%}
{%- for c in m.tool_calls -%}
{%- if (loop.first and m.content) or not loop.first -%}{{- '\n' -}}{%- endif -%}
{{- '<tool_call>\n<function='+c.function.name+'>\n' -}}
{%- for key,value in c.function.arguments|items -%}
{{- '<parameter='+key+'>\n' -}}
{%- if value is string -%}{{- value -}}{%- else -%}{{- value|tojson -}}{%- endif -%}
{{- '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{%- endif -%}
{{- '</turn>' -}}
{%- else -%}{{- '<user>'+m.content+'</turn>' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<assistant>' -}}{%- endif -%}
)JINJA";
// The four reported checkpoints share these XML and JSON value branches.
inline std::string FramedToolValuesFixture() {
  std::string source =
      "{% set clip_at = clip_at if clip_at is defined else 0 %}";
  source += kToolDialectsFixture;
  const std::string json = "{{- c.function.arguments -}}";
  source.replace(source.find(json), json.size(),
                 "{%- if c.function.arguments -%}{{- c.function.arguments -}}"
                 "{%- else -%}{{- '{}' -}}{%- endif -%}");
  const auto begin = source.find("{%- if value is string -%}");
  const auto end = source.find("{{- '\\n</parameter>", begin);
  source.replace(begin, end - begin, R"JINJA(
{%- if value is string -%}
{%- if clip_at > 0 and value|length > clip_at -%}
{{- value[:clip_at] -}}{{- ' [shortened]' -}}
{%- else -%}{{- value -}}{%- endif -%}
{%- else -%}{{- value|tojson -}}{%- endif -%}
)JINJA");
  return source;
}
} // namespace hrx::text::serve
#endif
