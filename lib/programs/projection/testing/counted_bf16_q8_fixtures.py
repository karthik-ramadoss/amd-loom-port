# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Scalar goldens for the counted BF16/Q8 projection."""

import struct
import sys
from pathlib import Path

# A 16-block row admits panel16 while the ragged output tests column masking.
cap, width, columns = 8, 512, 1291
weight_bytes = width // 32 * 34 * columns
size = cap * columns
activation_bits = (16256, 16384, -16512, 16128, -16640, 16256, -16384, 16320)


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    result = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return result - 65536 if result > 32767 else result


def exact_activation(bits):
    return struct.unpack("<f", struct.pack("<I", (bits & 65535) << 16))[0]


# A uniform byte pattern gives exact signed Q8 codes and an FP16 scale in
# both row layouts. Distinct signed activation rows expose cross-row mixing.
scale = struct.unpack("<e", bytes([60, 60]))[0]
oracle = tuple(bf16(exact_activation(x) * width * 60 * scale) for x in activation_bits)

header = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.projection.counted_bf16_q8_direct(%rows: index, %columns: index) launch(%panel16: i1, %width: index, %columns: index, %capacity: index, %weight_origin: offset, %count: buffer, %input: buffer, %weight: buffer, %output: buffer)
"""
functions = []
for name, bits, cols in (
    ("input", activation_bits, width),
    ("expected", oracle, columns),
):
    constants = "\n".join(
        f"  %v{i} = scalar.constant {bit} : i16" for i, bit in enumerate(bits)
    )
    writes = "\n".join(
        f"      view.store %v{i}, %view[{i}, %column] : i16, view<{cap}x{cols}xi16>"
        for i in range(cap)
    )
    if name == "expected":
        writes = "\n".join(
            f"      %live{i} = index.cmp ult, %{('zero' if i == 0 else 'r'+str(i))}, %rows : index\n"
            f"      scf.if %live{i} {{\n        view.store %v{i}, %view[{i}, %column] : i16, view<{cap}x{cols}xi16>\n      }}"
            for i in range(cap)
        )
        constants += "\n" + "\n".join(
            f"  %r{i} = index.constant {i} : index" for i in range(1, cap)
        )
    functions.append(f"""
func.def @counted_q8_{name}(%data: buffer{", %rows: index" if name=="expected" else ""}) {{
  %base = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %columns = index.constant {cols} : index
  %view = buffer.view %data[%base] : buffer -> view<{cap}x{cols}xi16>
{constants}
  scf.for %column = [%zero to %columns step %one] {{
{writes}
  }}
  func.return
}}
""")

scenarios = []
for rows, panel in ((0, False), (3, False), (4, False), (7, True)):
    case = f"counted_q8_{rows}_{'panel' if panel else 'raw'}"
    scenarios.append(f"""
command.def @{case}.actual() launch(%count: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %capacity = index.constant {cap} : index
  %width = index.constant {width} : index
  %columns = index.constant {columns} : index
  %origin = index.constant 0 : offset
  %panel = scalar.constant {str(panel).lower()} : i1
  kernel.launch @llm.projection.counted_bf16_q8_direct[%capacity, %columns](%panel, %width, %columns, %capacity, %origin, %count, %input, %weight, %output) : [index, index](i1, index, index, index, offset, buffer, buffer, buffer, buffer)
  command.return
}}

func.def @{case}.expected(%count: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %rows = index.constant {rows} : index
  func.call @counted_q8_expected(%output, %rows) : (buffer, index)
  func.return
}}

check.scenario @{case} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %count = check.generate.fill value({rows}) : tensor<3xi32>
    %input = check.generate.fill value(32704) : tensor<{cap*width}xi16>
    check.generate<@counted_q8_input>(%input) : (tensor<{cap*width}xi16>) -> ()
    %weight = check.generate.fill value(60) : tensor<{weight_bytes}xi8>
    %owner = check.generate.fill value(32704) : tensor<{size+32}xi16>
    %output = check.tensor.view %owner offset(32) : tensor<{size+32}xi16> -> tensor<{size}xi16>
    %head = check.tensor.view %owner offset(0) : tensor<{size+32}xi16> -> tensor<16xi16>
    %tail = check.tensor.view %owner offset({(size+16)*2}) : tensor<{size+32}xi16> -> tensor<16xi16>
    check.compare<@{case}.actual, @{case}.expected>(%count, %input, %weight, %output) : (tensor<3xi32>, tensor<{cap*width}xi16>, tensor<{weight_bytes}xi8>, tensor<{size}xi16>) -> () {{
      check.expect.bitwise actual(%output) expected(%output) : tensor<{size}xi16>
      check.expect.bitwise actual(%head) expected(%head) : tensor<16xi16>
      check.expect.bitwise actual(%tail) expected(%tail) : tensor<16xi16>
    }}
  }}
  check.return
}}
""")
Path(sys.argv[1]).write_text(header + "".join(functions + scenarios))
