#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Decode bandwidth subjects with independent scalar GGML projection witnesses."""

from functools import partial
import math
from pathlib import Path
import runpy
import struct
import sys

import iq2_fixtures
import iq2_s_fixtures
import iq3_s_fixtures
import iq4_nl_fixtures
import iq4_xs_fixtures
import lowbit256_fixtures
import q3k_fixtures
import ultralow_fixtures


def weights(h, tag, width, columns):
    factories = {
        10: partial(lowbit256_fixtures.weights, 10),
        11: q3k_fixtures.weights,
        18: partial(lowbit256_fixtures.weights, 18),
        20: iq4_nl_fixtures.weights,
        21: iq3_s_fixtures.weights,
        22: iq2_s_fixtures.weights,
        23: iq4_xs_fixtures.weights,
    }
    if tag == 41:
        encoded, rows = bytearray(), []
        for column in range(columns):
            row = []
            for block in range(width // 128):
                scale = (1 + (3 * column + block) % 7) / 256
                masks = [(37 * i + 47 * column + 81 * block) % 256 for i in range(16)]
                encoded.extend(struct.pack("<e", scale))
                encoded.extend(masks)
                row.extend(
                    scale if mask & (1 << bit) else -scale
                    for mask in masks
                    for bit in range(8)
                )
            rows.append(row)
        return bytes(encoded), rows
    if tag in (16, 17):
        return iq2_fixtures.weight_rows(tag, width, columns)
    if tag in (19, 29, 42):
        return ultralow_fixtures.weights(tag, width, columns)
    return factories[tag](h, width, columns)


def floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def case(h, tag, width, columns, packed_bytes, seed_rows, suffix):
    assert columns % seed_rows == 0
    name = f"lowbit_decode_q{tag}{suffix}"
    encoded, logical = weights(h, tag, width, seed_rows)
    assert len(encoded) * (columns // seed_rows) == packed_bytes
    inputs = iq3_s_fixtures.inputs(h, 0, width)
    packed = iq3_s_fixtures.canonical(h, inputs)
    dot = [math.fsum(x * y for x, y in zip(packed, w)) for w in logical]
    expected = dot * (columns // seed_rows)
    return (
        h.bank(name + ".input", floats(inputs))
        + h.bank(name + ".weights", encoded)
        + h.bank(name + ".result", floats(expected))
        + f"""func.def @{name}.init(%input:buffer,%weight:buffer) {{
{h.copy_body(name + ".input", "input", width, "f32")}
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %copies = index.constant {columns // seed_rows} : index
  %stride = index.constant {len(encoded)} : offset
  %seed = global.load @{name}.weights : buffer
  scf.for %i = [%zero to %copies step %one] {{
    %offset = index.scale %i, %stride : index, offset -> offset
    buffer.copy %seed[%origin], %weight[%offset], %stride
  }}
  func.return
}}
func.def @{name}.expected(%count:buffer,%input:buffer,%weight:buffer,%output:buffer) {{
{h.copy_body(name + ".result", "output", columns, "f32")}
  func.return
}}
command.def @{name}.actual() launch(%count:buffer,%input:buffer,%weight:buffer,%output:buffer) {{
  %one = index.constant 1 : index
  %k = index.constant {width} : index
  %n = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %bytes = index.constant {packed_bytes} : index
  %origin = index.constant 0 : offset
  %w = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(%one,%k,%n,%tag,%bytes,%count,%input,%w,%output) : (index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)
  command.return
}}
check.scenario @{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %count = check.generate.fill value(1) : tensor<3xi32>
    %input = check.generate.fill value(-777.0) : tensor<{width}xf32>
    %weights = check.generate.fill value(-77) : tensor<{packed_bytes+512}xi8>
    %weight = check.tensor.view %weights offset(256) : tensor<{packed_bytes+512}xi8> -> tensor<{packed_bytes}xi8>
    %output_owner = check.generate.fill value(-99.0) : tensor<{columns+8}xf32>
    %output = check.tensor.view %output_owner offset(16) : tensor<{columns+8}xf32> -> tensor<{columns}xf32>
    %prefix = check.tensor.view %output_owner offset(0) : tensor<{columns+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %output_owner offset({(columns+4)*4}) : tensor<{columns+8}xf32> -> tensor<4xf32>
    check.generate<@{name}.init>(%input,%weight) : (tensor<{width}xf32>,tensor<{packed_bytes}xi8>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%count,%input,%weight,%output) : (tensor<3xi32>,tensor<{width}xf32>,tensor<{packed_bytes}xi8>,tensor<{columns}xf32>) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0005) rtol(0.0001) nan(same) : tensor<{columns}xf32>,tensor<{columns}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%input) expected(%input) : tensor<{width}xf32>
      check.expect.bitwise actual(%weights) expected(%weights) : tensor<{packed_bytes+512}xi8>
    }}
  }}
  check.return
}}
check.benchmark<@{name}> @bench_{name}
"""
    )


def main():
    helper, suite, dest = sys.argv[1:]
    h = iq3_s_fixtures.helpers(helper)
    shapes = runpy.run_path(suite)
    out = [
        "template.decl @llm.projection.matrix(%T:index,%K:index,%N:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)\n",
        h.fixture_config(tokens=1, outputs=shapes["LOWBIT_COLUMNS"]),
    ]
    for tag, _, block, stride in shapes["LOWBIT_FORMATS"]:
        k, n = shapes["lowbit_shape"](tag)
        out.append(case(h, tag, k, n, k // block * stride * n, 8, ""))
        out.append(case(h, tag, 768, 13, 768 // block * stride * 13, 13, "_tail"))
    Path(dest).write_text("".join(out))


if __name__ == "__main__":
    main()
