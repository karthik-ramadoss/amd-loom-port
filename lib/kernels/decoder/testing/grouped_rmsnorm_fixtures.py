#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Grouped RMS reference: independent channel slices, full-width gamma."""

import math
from pathlib import Path
import sys

from qk_rope_store_fixtures import write_reference


def emit_case(case, groups, count, last, begin):
    rows, hidden = 3, 24
    width = hidden // groups
    epsilon = 1e-6
    end = begin + count
    source_rows = [end - 1] if last else list(range(rows))
    live = range(begin, end) if count > 0 and end <= rows else ()
    inputs = []
    for row in range(rows):
        for column in range(hidden):
            group_scale = (2 + column // width) ** 2 * (row + 1)
            value = ((row * 7 + column * 3) % 11 - 5) * group_scale / 64
            inputs.append(value if row in live else math.nan)
    gamma = [0.5 + column / 16 for column in range(hidden)]
    result = []
    for row in source_rows:
        if row not in live:
            result.extend([0.0] * hidden)
            continue
        for first in range(0, hidden, width):
            values = inputs[row * hidden + first : row * hidden + first + width]
            inverse = 1 / math.sqrt(sum(x * x for x in values) / width + epsilon)
            result.extend(
                value * inverse * weight
                for value, weight in zip(values, gamma[first : first + width])
            )

    name = "grouped_rmsnorm." + case
    args = ["control", "input", "gamma"]
    init = write_reference(
        name,
        args,
        [
            ("control", [99, count, -13], "i", 0),
            ("input", inputs, "f", 0),
            ("gamma", gamma, "f", 0),
        ],
    )
    reference = write_reference(
        name, [*args, "output"], [("output", result, "f", 0)], output=True
    )
    output_size = len(result)
    return f"""
{init}
{reference}
command.def @{name}.actual() launch(%control: buffer, %input: buffer, %gamma: buffer, %output: buffer) {{
  %grid = index.constant {len(source_rows)} : index
  %groups = index.constant {groups} : index
  %rows = index.constant {rows} : index
  %hidden = index.constant {hidden} : index
  %begin = index.constant {begin} : index
  %origin = index.constant 4 : offset
  %epsilon = scalar.constant {epsilon} : f32
  %last = scalar.constant {str(last).lower()} : i1
  kernel.launch @llm.normalization.grouped_rmsnorm[%grid, %groups](%rows, %hidden, %groups, %begin, %origin, %epsilon, %last, %control, %input, %gamma, %output) : [index, index](index, index, index, index, offset, f32, i1, buffer, buffer, buffer, buffer)
  command.return
}}
check.scenario @{name} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %control = check.generate.fill value(0) : tensor<3xi32>
    %input = check.generate.fill value(0.0) : tensor<{len(inputs)}xf32>
    %gamma = check.generate.fill value(0.0) : tensor<{hidden}xf32>
    %arena = check.generate.fill value(47.0) : tensor<{output_size + 8}xf32>
    %prefix = check.tensor.view %arena offset(0) : tensor<{output_size + 8}xf32> -> tensor<4xf32>
    %output = check.tensor.view %arena offset(16) : tensor<{output_size + 8}xf32> -> tensor<{output_size}xf32>
    %suffix = check.tensor.view %arena offset({4 * (output_size + 4)}) : tensor<{output_size + 8}xf32> -> tensor<4xf32>
    check.generate<@{name}.init>(%control, %input, %gamma) : (tensor<3xi32>, tensor<{len(inputs)}xf32>, tensor<{hidden}xf32>) -> ()
    check.compare<@{name}.actual, @{name}.reference>(%control, %input, %gamma, %output) : (tensor<3xi32>, tensor<{len(inputs)}xf32>, tensor<{hidden}xf32>, tensor<{output_size}xf32>) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.00001) rtol(0.00001) nan(same) : tensor<{output_size}xf32>, tensor<{output_size}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
    }}
  }}
  check.return
}}
"""


def main():
    declaration = (
        "kernel.decl @llm.normalization.grouped_rmsnorm(%grid_rows: index, "
        "%groups: index) launch(%rows: index, %hidden: index, %groups: index, "
        "%begin: index, %control_origin: offset, %epsilon: f32, %last_only: i1, "
        "%control: buffer, %input: buffer, %gamma: buffer, %output: buffer)\n"
    )
    cases = [
        ("active", 4, 2, False, 0),
        ("last", 4, 2, True, 1),
        ("too_many_active", 3, 4, False, 0),
        ("invalid_last", 3, 2, True, 2),
        ("empty", 1, 0, True, 0),
    ]
    Path(sys.argv[1]).write_text(declaration + "".join(emit_case(*c) for c in cases))


if __name__ == "__main__":
    main()
