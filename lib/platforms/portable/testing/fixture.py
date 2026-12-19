# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate a nonzero Q4_K projection comparison with independent F64 dots."""

import math
import struct
import sys
from pathlib import Path


def pack(fmt, values):
    return struct.pack(f"<{len(values)}{fmt}", *values)


def q4k_row(column):
    # All eight GGML groups use distinct scales/minima, with the upper four
    # requiring both the low and high metadata bits.
    scales = [1 + (11 * group + column) % 63 for group in range(8)]
    minima = [1 + (7 * group + 2 * column) % 63 for group in range(8)]
    metadata = bytearray(12)
    for group in range(4):
        metadata[group] = scales[group] | ((scales[group + 4] >> 4) << 6)
        metadata[group + 4] = minima[group] | ((minima[group + 4] >> 4) << 6)
        metadata[group + 8] = (scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4)
    codes = [(7 * depth + depth // 32 + column) % 16 for depth in range(256)]
    encoded = bytes(
        codes[group * 32 + lane] | (codes[(group + 1) * 32 + lane] << 4)
        for group in range(0, 8, 2)
        for lane in range(32)
    )
    # Power-of-two metadata keeps the staged half operands exactly representable.
    scale, minimum = 1 / 256, 1 / 128
    decoded = [
        scale * scales[depth // 32] * code - minimum * minima[depth // 32]
        for depth, code in enumerate(codes)
    ]
    return pack("e", [scale, minimum]) + metadata + encoded, decoded


def fixture():
    capacity, active, k, n = 17, 3, 256, 35
    weights, decoded = zip(*(q4k_row(column) for column in range(n)))
    weights = b"".join(weights)
    rows = [
        [((3 * row + 5 * depth) % 17 - 8) / 8 for depth in range(k)]
        for row in range(capacity)
    ]
    inputs = pack("f", [value for row in rows for value in row])
    outputs = pack(
        "f",
        [
            math.fsum(a * b for a, b in zip(row, column, strict=True))
            for row in rows[:active]
            for column in decoded
        ],
    )
    assert any(outputs)
    y = capacity * n
    owner = y + 8
    written = active * n
    untouched = y - written
    return f"""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

template.decl @llm.projection.matrix(%rows: index, %k: index, %n: index, %tag: index, %bytes: index, %count: buffer, %input: buffer, %weights: view<[%bytes]xi8>, %output: buffer)

global.rodata.def @portable_test.inputs = bytes("{inputs.hex()}")
global.rodata.def @portable_test.weights = bytes("{weights.hex()}")
global.rodata.def @portable_test.outputs = bytes("{outputs.hex()}")

func.def @portable_test.init(%count: buffer, %input: buffer, %weights: buffer, %output: buffer) {{
  %origin = index.constant 0 : offset
  %input_bytes = index.constant {len(inputs)} : offset
  %weight_bytes = index.constant {len(weights)} : offset
  %input_data = global.load @portable_test.inputs : buffer
  %weight_data = global.load @portable_test.weights : buffer
  buffer.copy %input_data[%origin], %input[%origin], %input_bytes
  buffer.copy %weight_data[%origin], %weights[%origin], %weight_bytes
  func.return
}}

func.def @portable_test.expected(%count: buffer, %input: buffer, %weights: buffer, %output: buffer) {{
  %origin = index.constant 0 : offset
  %size = index.constant {len(outputs)} : offset
  %oracle = global.load @portable_test.outputs : buffer
  buffer.copy %oracle[%origin], %output[%origin], %size
  func.return
}}

command.def public @portable_test.actual() launch(%count: buffer, %input: buffer, %weights: buffer, %output: buffer) {{
  %rows = index.constant {capacity} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %tag = index.constant 12 : index
  %bytes = index.constant {len(weights)} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weights[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(%rows, %k, %n, %tag, %bytes, %count, %input, %w, %output) : (index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)
  command.return
}}

check.scenario @portable_test.q4k_projection {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %count = check.generate.fill value({active}) : tensor<1xi32>
    %input = check.generate.fill value(-99.0) : tensor<{capacity * k}xf32>
    %weights = check.generate.fill value(99) : tensor<{len(weights)}xi8>
    %owner = check.generate.fill value(-99.0) : tensor<{owner}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{owner}xf32> -> tensor<{y}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{owner}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({4 * (y + 4)}) : tensor<{owner}xf32> -> tensor<4xf32>
    %value = check.tensor.view %output offset(0) : tensor<{y}xf32> -> tensor<{written}xf32>
    %inactive = check.tensor.view %output offset({4 * written}) : tensor<{y}xf32> -> tensor<{untouched}xf32>
    check.generate<@portable_test.init>(%count, %input, %weights, %output) : (tensor<1xi32>, tensor<{capacity * k}xf32>, tensor<{len(weights)}xi8>, tensor<{y}xf32>) -> ()
    check.compare<@portable_test.actual, @portable_test.expected>(%count, %input, %weights, %output) : (tensor<1xi32>, tensor<{capacity * k}xf32>, tensor<{len(weights)}xi8>, tensor<{y}xf32>) -> () {{
      check.expect.approximate actual(%value) expected(%value) atol(0.0001) rtol(0.0001) nan(same) : tensor<{written}xf32>, tensor<{written}xf32>
      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{untouched}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
    }}
  }}
  check.return
}}
"""


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(fixture(), encoding="utf-8")
