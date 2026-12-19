#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Public scaled-F16 projection with exact GGUF rows and guarded outputs."""

import itertools
import math
from pathlib import Path
import struct
import sys

import canonical_fixtures as h
from codec_tile_fixtures import copy_fixture_bytes, weights, write_expected_rows, x


def f32_bytes(values):
    return b"".join(struct.pack("<f", value) for value in values)


def case(
    tag,
    width,
    columns,
    rows,
    *,
    m256=False,
    residual=False,
    canonical_benchmark=False,
    small_batch_counts=(),
):
    name = f"regular_tail_q{tag}_m{rows}_k{width}_n{columns}"
    if m256:
        name = f"q4_m256_tail_m{rows}_k{width}_n{columns}"
    if residual:
        name += "_residual"
    projection = "matrix_add_residual" if residual else "matrix"
    seed = 1.0 if residual else math.nan
    seed_bits = struct.unpack("<i", struct.pack("<f", seed))[0]
    # Cycle independently encoded weight rows to keep even the wide Q4_K case small.
    period = 13
    wire, logical = weights(tag, width, period)
    row_bytes = len(wire) // period
    weight_bytes = columns * row_bytes
    rounded = [[h.f16(value) for value in row] for row in logical]

    def activation(row, k):
        # Q4_K fixture block scales alternate in sign. Exercise the even
        # blocks only, so an omitted residual write cannot match the oracle.
        if canonical_benchmark:
            # Two exact dyadic codes per Q8 block make the retained canonical
            # route lossless while retaining positive and negative products.
            block, within = divmod(k, 32)
            scale = 2.0 ** ((block + row) % 3 - 7)
            if within == row % 16:
                return 127 * scale
            if within == 16 + (row + 7) % 16:
                return -63 * scale
            return 0.0
        return 0.0 if m256 and (k // 256) % 2 else x(row, k)

    def active_columns(row):
        if canonical_benchmark:
            return (
                k
                for block in range(width // 32)
                for k in (block * 32 + row % 16, block * 32 + 16 + (row + 7) % 16)
            )
        return range(row % 16, width, 16)

    input_rows = [
        f32_bytes(activation(row, k) for k in range(width)) for row in range(96)
    ]
    input_data = b"".join(itertools.islice(itertools.cycle(input_rows), rows))
    padded = rows if rows <= 16 else (rows + 63) // 64 * 64
    expected = []
    for row in range(96):
        dots = [
            math.fsum(activation(row, k) * weight[k] for k in active_columns(row))
            for weight in rounded
        ]
        if residual:
            assert all(
                abs(dot) > 0.0001 + 0.0005 * abs(seed + dot) for dot in dots
            ), "every expected residual must differ from its initialized value"
            dots = [seed + dot for dot in dots]
        expected.extend(itertools.islice(itertools.cycle(dots), columns))
    out = [
        h.bank(name + ".input", input_data),
        h.bank(name + ".weight_period", wire),
        h.bank(name + ".golden", f32_bytes(expected)),
    ]
    arguments = "%input:buffer,%weight:buffer,%count:buffer,%output:buffer"
    types = f"tensor<{rows*width}xf32>,tensor<{weight_bytes}xi8>,tensor<3xi32>,tensor<{padded*columns}xf32>"
    args = "%input,%weight,%count,%output"
    out.append(f"""command.def @{name}.actual() launch({arguments}) {{
  %C = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %B = index.constant {weight_bytes} : index
  %origin = index.constant 0 : offset
  %view = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.{projection}>(%C,%K,%N,%tag,%B,%count,%input,%view,%output) : (index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
  command.return
}}
func.def @{name}.initialize({arguments}) {{
{copy_fixture_bytes(name + ".input", "input", rows * width * 4)}
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %period = index.constant {period} : index
  %columns = index.constant {columns} : index
  %stride = index.constant {row_bytes} : offset
  %origin = index.constant 0 : offset
  %output_bytes = index.constant {padded*columns*4} : offset
  %seed = scalar.constant {seed_bits} : i32
  buffer.fill %seed, %output[%origin], %output_bytes : i32
  %source = global.load @{name}.weight_period : buffer
  scf.for %column = [%zero to %columns step %one] {{
    %source_row = index.rem %column, %period : index
    %start = index.scale %source_row, %stride : index, offset -> offset
    %end = index.scale %column, %stride : index, offset -> offset
    buffer.copy %source[%start], %weight[%end], %stride
  }}
  func.return
}}
func.def @{name}.expected({arguments}) {{
{write_expected_rows(name + ".golden", padded, columns, rows)}
  func.return
}}
""")
    if canonical_benchmark:
        out.append(f"""command.def @{name}.fallback() launch({arguments}) {{
  %C = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %B = index.constant {weight_bytes} : index
  %origin = index.constant 0 : offset
  %view = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.matrix_fallback>(%C,%K,%N,%tag,%B,%count,%input,%view,%output) : (index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
  command.return
}}
""")
    active_counts = small_batch_counts or (
        (rows,) if rows == 512 else tuple(dict.fromkeys((0, 17, rows - 1, rows)))
    )
    for active in active_counts:
        elements = padded * columns
        routes = (("actual", ""),)
        if canonical_benchmark and not small_batch_counts and active == rows:
            routes += (("fallback", "_fallback"),)
        for command, suffix in routes:
            scenario = f"{name}{suffix}_a{active}"
            atol, rtol = (0.0005, 0.002) if command == "fallback" else (0.0001, 0.0005)
            inactive = ""
            if small_batch_counts and active < padded:
                inactive_elements = (padded - active) * columns
                inactive_type = f"tensor<{inactive_elements}xf32>"
                inactive = f"""    %inactive = check.tensor.view %output offset({active*columns*4}) : tensor<{elements}xf32> -> {inactive_type}
"""
                exact_zero = f"      check.expect.bitwise actual(%inactive) expected(%inactive) : {inactive_type}\n"
            else:
                exact_zero = ""
            out.append(f"""check.scenario @{scenario} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input = check.generate.fill value(0.0) : tensor<{rows*width}xf32>
    %weight = check.generate.fill value(0) : tensor<{weight_bytes}xi8>
    %count = check.generate.fill value({active}) : tensor<3xi32>
    %owner = check.generate.fill value(-991.0) : tensor<{elements+128}xf32>
    %output = check.tensor.view %owner offset(256) : tensor<{elements+128}xf32> -> tensor<{elements}xf32>
{inactive}    %head = check.tensor.view %owner offset(0) : tensor<{elements+128}xf32> -> tensor<64xf32>
    %tail = check.tensor.view %owner offset({(elements+64)*4}) : tensor<{elements+128}xf32> -> tensor<64xf32>
    check.generate<@{name}.initialize>({args}) : ({types}) -> ()
    check.compare<@{name}.{command},@{name}.expected>({args}) : ({types}) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol({atol}) rtol({rtol}) nan(same) : tensor<{elements}xf32>, tensor<{elements}xf32>
{exact_zero}      check.expect.bitwise actual(%head) expected(%head) : tensor<64xf32>
      check.expect.bitwise actual(%tail) expected(%tail) : tensor<64xf32>
    }}
  }}
  check.return
}}
""")
            if rows == 512:
                out.append(f"check.benchmark<@{scenario}> @bench_{scenario}\n")
    return "".join(out)


def emit(output, m256=False):
    shapes = (
        # Wide rectangular prefill, including zero and partial counts.
        (2, 2048, 2048, 128),
        (8, 2048, 2048, 128),
        (12, 2048, 2048, 128),
        (12, 1024, 2048, 384),
        (8, 288, 288, 64),
        (8, 288, 768, 512),
        (8, 768, 288, 64),
        (8, 288, 2112, 64),
        (6, 288, 272, 64),
        (2, 288, 300, 64),
        (8, 32, 17, 64),
        (8, 64, 17, 64),
        (12, 4096, 2880, 64),
        (14, 768, 129, 64),
        (14, 2048, 129, 64),
        (41, 384, 129, 64),
    )
    scaled_tail_shapes = (
        # Across the four promoted formats, cover the lower/upper row and
        # column bounds plus interior tile boundaries. Q4_0/Q8_0 also cover a
        # legal K extent that is not a multiple of the 64-wide WMMA tile.
        (2, 32, 1, 17, False),
        (2, 384, 511, 512, True),
        (8, 288, 511, 512, True),
        (13, 256, 63, 127, False),
        (13, 768, 511, 512, True),
        (23, 256, 127, 255, False),
        (23, 768, 255, 511, False),
        (23, 768, 511, 512, True),
    )
    short_counts = (2, 4, 7, 8, 15, 16)
    cases = (
        (
            case(
                12,
                4096,
                columns,
                512,
                m256=True,
                residual=residual,
                small_batch_counts=(
                    (511, 512) if columns == 2112 and not residual else ()
                ),
            )
            for columns in (2112, 2880, 4096)
            for residual in (False, True)
        )
        if m256
        else itertools.chain(
            (case(*shape) for shape in shapes),
            (case(14, 2048, 2048, 2, small_batch_counts=(1, 2)),),
            (case(14, 8192, 2048, 512, small_batch_counts=(511, 512)),),
            (
                case(tag, 2048, 2048, 512, small_batch_counts=(0, 511, 512))
                for tag in (1, 30)
            ),
            (
                case(
                    tag,
                    width,
                    1031,
                    capacity,
                    canonical_benchmark=True,
                    small_batch_counts=(
                        short_counts if capacity == 32 else (capacity - 1, capacity)
                    ),
                )
                for tag, width in ((12, 768), (14, 768), (8, 1056))
                for capacity in (*short_counts, 32)
            ),
            (
                case(tag, width, columns, rows, canonical_benchmark=benchmark)
                for tag, width, columns, rows, benchmark in scaled_tail_shapes
            ),
        )
    )
    projections = ("matrix", "matrix_add_residual") if m256 else ("matrix",)
    Path(output).write_text(
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"
        + h.fixture_config(tokens=512)
        + "".join(
            f"template.decl @llm.projection.{projection}(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
            for projection in projections
        )
        + (
            "template.decl @llm.projection.matrix_fallback(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
            if not m256
            else ""
        )
        + "".join(cases)
    )


if __name__ == "__main__":
    emit(sys.argv[1], "--m256" in sys.argv[2:])
