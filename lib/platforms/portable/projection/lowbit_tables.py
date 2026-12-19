# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Stage the existing GGML codebooks on targets without device rodata."""

from pathlib import Path
import re
import struct
import sys

TABLES = (
    ("iq2_xxs", 16, "ggml_iq2xxs_grid_data", "ggml_ksigns_iq2xs_data"),
    ("iq2_xs", 17, "ggml_iq2xs_grid_data", "ggml_ksigns_iq2xs_data"),
    ("iq3_xxs", 18, "ggml.iq3_xxs.grid", "ggml.iq3_xxs.signs"),
    ("iq1", (19, 29), "ggml_iq1_grid", None),
    ("iq3_s", 21, "ggml_iq3s_grid_data", None),
    ("iq2_s", 22, "ggml_iq2s_grid_data", None),
)

HEADER = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

target.decl @llm.platform.target.wave32
template.decl @llm.portable.lowbit.tables(%tag: index, %unused: buffer) -> (buffer, buffer)
"""

# Each lane writes one aligned 16-byte packet.
PACKET_BYTES = 16


def select_packet(chunks, index, indent):
    lines = [f"{indent}%values = scf.switch {index} -> (vector<4xi32>) {{"]
    for ordinal, words in enumerate(chunks):
        lines.append(f"{indent}  case {ordinal} {{")
        lines.extend(
            f"{indent}    %w{i} = scalar.constant {word} : i32"
            for i, word in enumerate(words)
        )
        lines.extend(
            (
                f"{indent}    %value = vector.from_elements %w0, %w1, %w2, %w3 : vector<4xi32>",
                f"{indent}    scf.yield %value : vector<4xi32>",
                f"{indent}  }}",
            )
        )
    return lines + default_packet(indent)


def default_packet(indent):
    return [
        f"{indent}  default {{",
        f"{indent}    %zeroes = vector.splati 0 : vector<4xi32>",
        f"{indent}    scf.yield %zeroes : vector<4xi32>",
        f"{indent}  }}",
        f"{indent}}}",
    ]


def write_table(label, data):
    chunks = tuple(struct.iter_unpack("<4i", data))
    # Bound the number of structured regions in each switch.
    page_size = 64
    lines = [
        f"  %{label}_packets = index.constant {len(chunks)} : index",
        f"  %{label}_live = index.cmp ult, %packet, %{label}_packets : index",
        f"  scf.if %{label}_live {{",
    ]
    if len(chunks) <= page_size:
        lines.extend(select_packet(chunks, "%packet", "    "))
    else:
        lines.extend(
            (
                f"    %page_size = index.constant {page_size} : index",
                "    %page = index.div %packet, %page_size : index",
                "    %within = index.rem %packet, %page_size : index",
                "    %values = scf.switch %page -> (vector<4xi32>) {",
            )
        )
        for start in range(0, len(chunks), page_size):
            lines.append(f"      case {start // page_size} {{")
            lines.extend(
                select_packet(chunks[start : start + page_size], "%within", "        ")
            )
            lines.extend(("        scf.yield %values : vector<4xi32>", "      }"))
        lines.extend(default_packet("    "))
    words = len(data) // 4
    lines.extend(
        (
            f"    %{label}_view = buffer.view %{label}[%origin] : buffer -> view<{words}xi32>",
            f"    vector.store %values, %{label}_view[%word] : vector<4xi32>, view<{words}xi32>",
            "  }",
        )
    )
    return "\n".join(lines)


def emit(name, tags, grid, signs):
    packets = len(grid) // PACKET_BYTES
    args = "%grid: buffer"
    operands = "%grid"
    types = "buffer"
    stores = write_table("grid", grid)
    sign_setup = ""
    if signs:
        args += ", %signs: buffer"
        operands += ", %signs"
        types += ", buffer"
        stores += "\n" + write_table("signs", signs)
        sign_setup = f"  %sign_bytes = index.constant {len(signs)} : offset\n  %signs = buffer.alloca<global> align(16) %sign_bytes : buffer\n"
    out = [f"""
kernel.def target(@llm.platform.target.wave32) @llm.portable.lowbit.initialize_{name}() {{
  %one = index.constant 1 : index
  %size = target.subgroup.size : index
  %count = index.constant {packets} : index
  %last = index.sub %size, %one : index
  %rounded = index.add %count, %last : index
  %groups = index.div %rounded, %size : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%size, %one, %one) : index
}} launch({args}) {{
  %size = target.subgroup.size : index
  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %packet = index.madd %group, %size, %lane : index
  %words = index.constant 4 : index
  %word = index.mul %packet, %words : index
  %origin = index.constant 0 : offset
{stores}
  kernel.return
}}
"""]
    for tag in tags if isinstance(tags, tuple) else (tags,):
        out.append(
            f"""
template.def<@llm.portable.lowbit.tables> priority(10) @llm_portable_lowbit_tables_{tag}(%tag: index, %unused: buffer) -> (buffer, buffer) where [eq(%tag, {tag})] {{
  %grid_bytes = index.constant {len(grid)} : offset
  %grid = buffer.alloca<global> align(16) %grid_bytes : buffer
{sign_setup}  kernel.launch @llm.portable.lowbit.initialize_{name}({operands}) : ({types})
"""
            + f"  template.return %grid, {'%signs' if signs else '%unused'} : buffer, buffer\n}}\n"
        )
    return "".join(out)


def main():
    output, *inputs = sys.argv[1:]
    blobs = {}
    for path in inputs:
        for name, hex_data in re.findall(
            r'^global.rodata.def @([\w.]+) = (?:align\(\d+\) )?bytes\("([0-9a-f]+)"\)',
            Path(path).read_text(),
            flags=re.MULTILINE,
        ):
            blobs[name] = bytes.fromhex(hex_data)
    Path(output).write_text(
        HEADER
        + "".join(
            emit(name, tags, blobs[grid], blobs[signs] if signs else b"")
            for name, tags, grid, signs in TABLES
        )
    )


if __name__ == "__main__":
    main()
