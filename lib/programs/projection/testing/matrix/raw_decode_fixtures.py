#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent dot products and ordered F32 accumulation for raw projection rows."""

import math
from pathlib import Path
import struct
import sys

from preparation_subjects_fixtures import bytes_of, scenario


def emit_case(
    codec, tag, rows, width, columns, fixed, count, *, baseline=False, ordered=False
):
    active = count if fixed < 0 else fixed
    if not 0 <= active <= rows:
        active = 0
    xs = [
        [((k * 13 + row * 11) % 37 - 18) * 0.0625 for k in range(width)]
        for row in range(rows)
    ]
    weights = [
        [((k * 7 + c * 17) % 41 - 20) * 0.03125 for k in range(width)]
        for c in range(columns)
    ]
    if ordered:
        # The low bit is lost before cancellation across the LDS tile boundary.
        # A reassociated reduction would retain it and change the result to one.
        for vector in xs:
            vector[:] = [0.0] * width
            vector[0], vector[1], vector[1024] = 2.0**24, 1.0, -(2.0**24)
        weights = [[1.0] * width for _ in range(columns)]
        expected = [0.0] * (rows * columns)
    else:
        expected = [
            math.fsum(a * b for a, b in zip(xs[row], weight)) if row < active else 0.0
            for row in range(rows)
            for weight in weights
        ]
    wire = (
        bytes_of([x for row in weights for x in row], "f")
        if codec == "f32"
        else (
            bytes_of([x for row in weights for x in row], "e")
            if codec == "f16"
            else b"".join(struct.pack("<f", x)[2:] for row in weights for x in row)
        )
    )
    # Poison inactive rows. Invalid counts must not read them or publish data.
    input_values = [
        value
        for row, values in enumerate(xs)
        for value in (values if row < active else [math.nan] * width)
    ]
    variant = "base" if baseline else "tiled"
    suffix = f"{rows}_{width}_{columns}_{count}"
    name = f"raw_decode_{codec}_{variant}_{suffix}"
    if baseline:
        launch = f"""  kernel.launch @llm.projection.{codec}_rows_kernel[%rows](%K,%N,%fixed,%origin,%count,%input,%weight,%product) : [index](index,index,i32,offset,buffer,buffer,buffer,buffer)
"""
    else:
        launch = """  kernel.launch @llm.projection.raw_decode_rows[%rows,%N](%tag,%rows,%K,%N,%fixed,%origin,%count,%input,%weight,%product) : [index,index](index,index,index,index,i32,offset,buffer,buffer,buffer,buffer)
"""
    return scenario(
        name,
        [
            ("count", "i32", 3, -77),
            ("input", "f32", rows * width, -113.0),
            ("weight", "i8", len(wire), -99),
            ("product", "f32", rows * columns, -91.0),
        ],
        {
            "count": bytes_of([-11, count, -17], "i"),
            "input": bytes_of(input_values, "f"),
            "weight": wire,
        },
        {"product": bytes_of(expected, "f")},
        f"""  %tag = index.constant {tag} : index
  %rows = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %fixed = scalar.constant {fixed} : i32
  %origin = index.constant 4 : offset
""" + launch,
        benchmark=width == 2304,
    )


def emit():
    payload = "%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%weight:buffer,%output:buffer"
    out = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        f"kernel.decl @llm.projection.raw_decode_rows(%rows:index,%N:index) launch(%tag:index,%rows_arg:index,%K:index,%columns:index,{payload})\n",
    ]
    for codec, tag in (("bf16", 30), ("f16", 1), ("f32", 0)):
        out.append(
            f"kernel.decl @llm.projection.{codec}_rows_kernel(%rows:index) launch(%K:index,%N:index,{payload})\n"
        )
        for shape in ((1, 256, 31, 1, 0), (4, 263, 131, -1, 3), (4, 256, 37, -1, 5)):
            out.append(emit_case(codec, tag, *shape))
        for baseline in (True, False):
            out.append(emit_case(codec, tag, 1, 2304, 24, -1, 1, baseline=baseline))
    out.append(emit_case("bf16", 30, 4, 1032, 33, -1, 3, ordered=True))
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
