# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate portable codebook initialization from the shared GGML tables."""

import re
import struct
import sys
from pathlib import Path

GRIDS = {
    16: "ggml_iq2xxs_grid_data",
    17: "ggml_iq2xs_grid_data",
    18: "ggml.iq3_xxs.grid",
    19: "ggml_iq1_grid",
    21: "ggml_iq3s_grid_data",
    22: "ggml_iq2s_grid_data",
    29: "ggml_iq1_grid",
}
SIGNS = {
    16: "ggml_ksigns_iq2xs_data",
    17: "ggml_ksigns_iq2xs_data",
    18: "ggml.iq3_xxs.signs",
}


def switch(signature, selector, cases, fallback):
    return (
        f"{signature} {{\n  %result = scf.switch {selector} -> (vector<32xi32>) {{\n"
        + "\n".join(cases)
        + f"\n    default {{\n{fallback}\n    }}\n  }}\n"
        "  func.return %result : vector<32xi32>\n}\n"
    )


def lookup(name, data):
    cases = []
    for chunk, words in enumerate(struct.iter_unpack("<32i", data)):
        literal = ", ".join(map(str, words))
        cases.append(f"""    case {chunk} {{
      %words = vector.constanti [{literal}] : vector<32xi32>
      scf.yield %words : vector<32xi32>
    }}""")
    return switch(
        f"func.def inline @{name}.device_words(%chunk: index) -> (vector<32xi32>)",
        "%chunk",
        cases,
        ZERO,
    )


def select(name, tables):
    cases = [f"""    case {tag} {{
      %words = func.call @{table}.device_words(%chunk) : (index) -> (vector<32xi32>)
      scf.yield %words : vector<32xi32>
    }}""" for tag, table in tables.items()]
    return switch(
        f"func.def inline @llm.portable.codebook.{name}(%tag: index, %chunk: index) -> (vector<32xi32>)",
        "%tag",
        cases,
        ZERO,
    )


ZERO = """      %zeros = vector.splati 0 : vector<32xi32>
      scf.yield %zeros : vector<32xi32>"""

KERNEL = """
target.decl @llm.platform.target.wave32

// The portable command schedule cannot bind VM rodata. Initialize device
// scratch once per projection, before its cooperating workgroups read it.
kernel.def target(@llm.platform.target.wave32) @llm.portable.codebook.initialize(%chunks: index) {
  %one = index.constant 1 : index
  %wave = target.subgroup.size : index
  %tail = index.sub %wave, %one : index
  %rounded = index.add %chunks, %tail : index
  %groups = index.div %rounded, %wave : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%wave, %one, %one) : index
} launch(%tag: index, %grid_chunks: index, %sign_chunks: index, %grid: buffer, %signs: buffer) {
  %zero = index.constant 0 : offset
  %wave = target.subgroup.size : index
  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %chunk = index.madd %group, %wave, %lane : index
  %in_grid = index.cmp ult, %chunk, %grid_chunks : index
  scf.if %in_grid {
    %view = buffer.view %grid[%zero] : buffer -> view<[%grid_chunks]x32xi32>
    %words = func.call @llm.portable.codebook.grid(%tag, %chunk) : (index, index) -> (vector<32xi32>)
    vector.store %words, %view[%chunk, 0] : vector<32xi32>, view<[%grid_chunks]x32xi32>
  }
  %in_signs = index.cmp ult, %chunk, %sign_chunks : index
  scf.if %in_signs {
    %view = buffer.view %signs[%zero] : buffer -> view<[%sign_chunks]x32xi32>
    %words = func.call @llm.portable.codebook.signs(%tag, %chunk) : (index, index) -> (vector<32xi32>)
    vector.store %words, %view[%chunk, 0] : vector<32xi32>, view<[%sign_chunks]x32xi32>
  }
  kernel.return
}
"""

PROVISION = """
template.decl @llm.portable.projection.codebooks(%tag: index, %unused: buffer) -> (buffer, buffer)

template.def<@llm.portable.projection.codebooks> @llm_portable_codebooks(%tag: index, %unused: buffer) -> (buffer, buffer) {
  %grid, %signs = scf.switch %tag -> (buffer, buffer) {
"""


def provision(tables):
    cases = []
    for tag, name in GRIDS.items():
        grid = len(tables[name])
        signs = len(tables[SIGNS[tag]]) if tag in SIGNS else 0
        sign_buffer = "%signs" if signs else "%unused"
        sign_alloc = (
            f"      %sign_bytes = index.constant {signs} : offset\n"
            "      %signs = buffer.alloca<global> align(64) %sign_bytes : buffer\n"
            if signs
            else ""
        )
        cases.append(f"""    case {tag} {{
      %codec = index.constant {tag} : index
      %ngrid = index.constant {grid // 128} : index
      %nsigns = index.constant {signs // 128} : index
      %grid_bytes = index.constant {grid} : offset
      %grid = buffer.alloca<global> align(64) %grid_bytes : buffer
{sign_alloc}      kernel.launch @llm.portable.codebook.initialize[%ngrid](%codec, %ngrid, %nsigns, %grid, {sign_buffer}) : [index](index, index, index, buffer, buffer)
      scf.yield %grid, {sign_buffer} : buffer, buffer
    }}
""")
    return PROVISION + "".join(cases) + """    default {
      scf.yield %unused, %unused : buffer, buffer
    }
  }
  template.return %grid, %signs : buffer, buffer
}
"""


def main(output, *sources):
    tables = {}
    for source in sources:
        for name, data in re.findall(
            r'global\.rodata\.def @([\w.]+) = (?:align\(64\) )?bytes\("([\da-f]+)"\)',
            Path(source).read_text(),
        ):
            tables[name] = bytes.fromhex(data)
    names = dict.fromkeys([*GRIDS.values(), *SIGNS.values()])
    pieces = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
    pieces.extend(lookup(name, tables[name]) for name in names)
    pieces.extend(
        (select("grid", GRIDS), select("signs", SIGNS), KERNEL, provision(tables))
    )
    Path(output).write_text("".join(pieces))


if __name__ == "__main__":
    main(*sys.argv[1:])
