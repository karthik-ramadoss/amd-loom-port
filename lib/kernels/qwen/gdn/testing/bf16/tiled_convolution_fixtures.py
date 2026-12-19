# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""F64 oracles for channel-coalesced BF16 convolution across time tiles."""

import argparse
import math
from pathlib import Path
import struct

TAPS = (0.125, 0.25, 0.5, 1.0)
PERIOD = 4
CAPACITY = 515
CHANNELS = 80 * 128
HISTORY_BYTES = CHANNELS * 6
PREFIX = 2 * HISTORY_BYTES
GUARD = 16


def bf16(value):
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def f32_from_bf16(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def words(values):
    return struct.pack(f"<{len(values)}H", *values)


def floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def packet(name, rows, begin, position):
    return {
        name
        + ".epoch": struct.pack(
            "<9i", rows + begin, 1, 1, rows, position, begin, 0, 0, 0
        ),
        name + ".origins": struct.pack("<5q", 0, HISTORY_BYTES, 0, 7, PREFIX),
    }


def activation(row, channel):
    return (row % PERIOD + channel % 4 + 1) / 16


def oracles(name, rows, begin, position):
    reference = {}
    result, inverse = [], []
    for j in range(min(rows, PERIOD + 3)):
        values = []
        for c in range(CHANNELS):
            samples = [
                activation(begin + t, c) if t >= 0 else (0.5 if position else 0.0)
                for t in range(j - 3, j + 1)
            ]
            total = sum(x * w for x, w in zip(samples, TAPS))
            values.append(bf16(total / (1.0 + math.exp(-total))))
        result.extend(values)
        for h in range(32):
            squares = [
                f32_from_bf16(bits) ** 2 for bits in values[h * 128 : (h + 1) * 128]
            ]
            inverse.append(1.0 / math.sqrt(sum(squares) + 1e-6))
    reference[name + ".output"] = words(result)
    reference[name + ".norm"] = floats(inverse)
    reference[name + ".history"] = words(
        [
            bf16(activation(begin + j, c) if j >= 0 else (0.5 if position else 0.0))
            for j in range(rows - 3, rows)
            for c in range(CHANNELS)
        ]
    )
    reference[name + ".prefix"] = words(
        [
            bf16(activation(begin + j, c) if j >= 0 else (0.5 if position else 0.0))
            for j in range(-2, 1)
            for c in range(CHANNELS)
        ]
    )
    return reference


def repeated_rows(arg, symbol, width_bytes, rows, begin, preserve_halo):
    halo_rows = 3 if preserve_halo else 0
    return f"""
  %data_{arg} = global.load @{symbol} : buffer
  %stride_{arg} = index.constant {width_bytes} : offset
  %rows_{arg} = index.constant {rows} : index
  %begin_{arg} = index.constant {begin} : index
  %halo_{arg} = index.constant {halo_rows} : index
  scf.for %i = [%zero to %rows_{arg} step %one] {{
    %halo = index.cmp ult, %i, %halo_{arg} : index
    %sample = scf.if %halo -> (index) {{
      scf.yield %i : index
    }} else {{
      %relative = index.sub %i, %halo_{arg} : index
      %phase = index.rem %relative, %period : index
      %offset = index.add %phase, %halo_{arg} : index
      scf.yield %offset : index
    }}
    %from = index.scale %sample, %stride_{arg} : index, offset -> offset
    %j = index.add %begin_{arg}, %i : index
    %to = index.scale %j, %stride_{arg} : index, offset -> offset
    buffer.copy %data_{arg}[%from], %{arg}[%to], %stride_{arg}
  }}
"""


def fixture(case, rows, begin, position, baseline):
    case = "tiled_conv." + case
    payloads = packet(case, rows, begin, position) | oracles(
        case, rows, begin, position
    )
    definitions = [
        f'global.rodata.def @{name} = bytes("{data.hex()}")'
        for name, data in payloads.items()
    ]
    buffers = {
        "epoch": "tensor<9xi32>",
        "origins": "tensor<5xi64>",
        "input": f"tensor<{CAPACITY * CHANNELS}xbf16>",
        "weight": f"tensor<{CHANNELS * 4}xf32>",
        "history": f"tensor<{(3 * HISTORY_BYTES + 2 * GUARD) // 2}xbf16>",
        "output": f"tensor<{CAPACITY * CHANNELS}xbf16>",
        "norm": f"tensor<{CAPACITY * 32}xf32>",
    }
    args = ", ".join(f"%{arg}: buffer" for arg in buffers)
    values = ", ".join(f"%{arg}" for arg in buffers)
    sig = ", ".join(buffers.values())
    definitions += [f"""
func.def @{case}.init({args}) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %period = index.constant {PERIOD} : index
  %z = index.constant 0 : offset
  %e = global.load @{case}.epoch : buffer
  %o = global.load @{case}.origins : buffer
  %w = global.load @tiled_conv.weights : buffer
  %epoch_bytes = index.constant 36 : offset
  %origin_bytes = index.constant 40 : offset
  %weight_bytes = index.constant {CHANNELS * 16} : offset
  buffer.copy %e[%z], %epoch[%z], %epoch_bytes
  buffer.copy %o[%z], %origins[%z], %origin_bytes
  buffer.copy %w[%z], %weight[%z], %weight_bytes
  {repeated_rows("input", "tiled_conv.input", CHANNELS * 2, CAPACITY, 0, False)}
  func.return
}}

func.def @{case}.expected({args}) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %period = index.constant {PERIOD} : index
  %z = index.constant 0 : offset
  %writer = index.constant {HISTORY_BYTES + GUARD} : offset
  %prefix = index.constant {PREFIX + GUARD} : offset
  %history_bytes = index.constant {HISTORY_BYTES} : offset
  %saved = global.load @{case}.history : buffer
  %captured = global.load @{case}.prefix : buffer
  buffer.copy %saved[%z], %history[%writer], %history_bytes
  buffer.copy %captured[%z], %history[%prefix], %history_bytes
  {repeated_rows("output", case + ".output", CHANNELS * 2, rows, begin, True)}
  {repeated_rows("norm", case + ".norm", 128, rows, begin, True)}
  func.return
}}
"""]
    subjects = [("candidate", "llm.gdn.bf16_convolve")]
    if baseline:
        subjects.append(("baseline", "tiled_conv.baseline"))
    for label, kernel in subjects:
        name = case + "." + label
        definitions.append(f"""
command.def @{name}.actual() launch({args}) {{
  %capacity = index.constant {CAPACITY} : index
  %one = index.constant 1 : index
  %layer = index.constant {GUARD} : offset
  kernel.launch @{kernel}[%one](%capacity, %epoch, %origins, %layer, %input, %weight, %history, %output, %norm) : [index](index, buffer, buffer, offset, buffer, buffer, buffer, buffer, buffer)
  command.return
}}

check.scenario @{name}.check {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %epoch = check.generate.fill value(0) : {buffers["epoch"]}
    %origins = check.generate.fill value(0) : {buffers["origins"]}
    %input = check.generate.fill value(0.0) : {buffers["input"]}
    %weight = check.generate.fill value(0.0) : {buffers["weight"]}
    %history = check.generate.fill value(0.5) : {buffers["history"]}
    %output = check.generate.fill value(-77.0) : {buffers["output"]}
    %norm = check.generate.fill value(-77.0) : {buffers["norm"]}
    check.generate<@{case}.init>({values}) : ({sig}) -> ()
    check.compare<@{name}.actual, @{case}.expected>({values}) : ({sig}) -> () {{
      check.expect.bitwise actual(%history) expected(%history) : {buffers["history"]}
      check.expect.bitwise actual(%output) expected(%output) : {buffers["output"]}
      check.expect.approximate actual(%norm) expected(%norm) atol(2.0000000000000002e-05) rtol(2.0000000000000002e-05) nan(same) : {buffers["norm"]}, {buffers["norm"]}
    }}
  }}
  check.return
}}

check.benchmark<@{name}.check> @{name}.bench
""")
    return definitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    headers = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT",
        "config.def @qwen4exp.model.ssm_value_heads = 48 : index",
        f"config.def @loom_port.model.token_capacity = {CAPACITY} : index",
    ]
    kernels = ["llm.gdn.bf16_convolve"] + (
        ["tiled_conv.baseline"] if args.baseline else []
    )
    for kernel in kernels:
        headers.append(
            f"kernel.decl @{kernel}(%spans: index) launch(%capacity: index, %epoch: buffer, %rows: buffer, %layer: offset, %input: buffer, %weight: buffer, %history: buffer, %output: buffer, %norm: buffer)"
        )
    inputs = words(
        [bf16(activation(r, c)) for r in range(PERIOD) for c in range(CHANNELS)]
    )
    weights = floats(list(TAPS) * CHANNELS)
    definitions = [
        f'global.rodata.def @tiled_conv.input = bytes("{inputs.hex()}")',
        f'global.rodata.def @tiled_conv.weights = bytes("{weights.hex()}")',
    ]
    for case, rows, begin, position in (
        ("fresh_p512", 512, 0, 0),
        ("inplace_p513", 513, 1, 2048),
        ("anchor_p65", 65, 1, 7),
        ("inplace_t1", 1, 0, 2048),
    ):
        definitions.extend(fixture(case, rows, begin, position, args.baseline))
    args.output.write_text("\n\n".join(headers + definitions), encoding="utf-8")


if __name__ == "__main__":
    main()
