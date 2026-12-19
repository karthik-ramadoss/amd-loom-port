# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Full and partial prefill with guarded F64 results across four codecs."""

import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import bank, encoded_weight, fixture_config, input_row
from preparation_subjects_fixtures import scenario


def float_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def q4_0_weight(width, columns):
    wire, logical = bytearray(), []
    for column in range(columns):
        row = []
        for block in range(width // 32):
            scale = (1 + column % 4) / 1024
            codes = [(i * 7 + column * 5 + block * 3) % 16 for i in range(32)]
            wire.extend(struct.pack("<e", scale))
            wire.extend(codes[i] | (codes[i + 16] << 4) for i in range(16))
            row.extend((code - 8) * scale for code in codes)
        logical.append(row)
    return wire, logical


def repeat_bank(role, symbol, bytes_per_copy, count, limit=None):
    # Grow from the small independent seed with disjoint copies. Limit the
    # last copy for a partial epoch, leaving inactive F64 reference rows zero.
    total = bytes_per_copy * count if limit is None else limit
    copies, tail = divmod(total, bytes_per_copy)
    code = f"""  %{role}_origin = index.constant 0 : offset
  %{role}_seed = index.constant {bytes_per_copy} : offset
  %{role}_bank = global.load @{symbol} : buffer
"""
    filled = 0
    if copies:
        code += f"  buffer.copy %{role}_bank[%{role}_origin], %{role}[%{role}_origin], %{role}_seed\n"
        filled = 1
    while filled < copies:
        chunk = min(filled, copies - filled)
        code += f"""  %{role}_offset_{filled} = index.constant {filled*bytes_per_copy} : offset
  %{role}_length_{filled} = index.constant {chunk*bytes_per_copy} : offset
  buffer.copy %{role}[%{role}_origin], %{role}[%{role}_offset_{filled}], %{role}_length_{filled}
"""
        filled += chunk
    if tail:
        code += f"""  %{role}_tail_start = index.constant {filled*bytes_per_copy} : offset
  %{role}_tail_bytes = index.constant {tail} : offset
  buffer.copy %{role}_bank[%{role}_origin], %{role}[%{role}_tail_start], %{role}_tail_bytes
"""
    return code


def emit():
    width, columns = 2048, 2048
    pattern_rows, pattern_columns = 8, 16
    inputs = [input_row(row, width) for row in range(pattern_rows)]
    input_seed = float_bytes([value for row in inputs for value in row])
    yield """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
template.decl @llm.projection.dense(%policy:index,%m:index,%k:index,%n:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""
    yield fixture_config()
    yield bank("short_f16.input", input_seed)
    for tag in (2, 8, 12, 13):
        encoder = q4_0_weight if tag == 2 else lambda k, n: encoded_weight(tag, k, n)
        weights, logical = encoder(width, pattern_columns)
        expected = float_bytes(
            [
                math.fsum(a * b for a, b in zip(row, column, strict=True))
                for row in inputs
                for column in logical
            ]
        )
        # Repeat every row's reference without rerunning its scalar dots.
        row_bytes = pattern_columns * 4
        expected = b"".join(
            expected[i : i + row_bytes] * (columns // pattern_columns)
            for i in range(0, len(expected), row_bytes)
        )
        weight_symbol = f"short_f16.weight_{tag}"
        expected_symbol = f"short_f16.gold_{tag}"
        yield bank(weight_symbol, weights)
        yield bank(expected_symbol, expected)
        weight_bytes = len(weights) * columns // pattern_columns

        for rows, active in (
            (64, 64),
            (128, 128),
            (128, 97),
            (128, 0),
            (128, -1),
            (256, 256),
            (512, 512),
        ):
            setup = repeat_bank(
                "input", "short_f16.input", len(input_seed), rows // pattern_rows
            )
            setup += repeat_bank(
                "weight", weight_symbol, len(weights), columns // pattern_columns
            )
            output_bytes = rows * columns * 4
            expected_setup = repeat_bank(
                "product",
                expected_symbol,
                len(expected),
                rows // pattern_rows,
                max(0, active) * columns * 4,
            )
            if 0 <= active < rows:
                expected_setup += f"""  %zero = scalar.constant 0.0 : f32
  %inactive = index.constant {active * columns * 4} : offset
  %tail = buffer.view %product[%inactive] : buffer -> view<{(rows - active) * columns}xf32>
  %tail_count = index.constant {(rows - active) * columns} : index
  %tail_first = index.constant 0 : index
  %tail_step = index.constant 1 : index
  scf.for %i = [%tail_first to %tail_count step %tail_step] {{
    view.store %zero, %tail[%i] : f32, view<{(rows - active) * columns}xf32>
  }}
"""
            yield scenario(
                f"short_f16_q{tag}_m{rows}_a{active}",
                [
                    ("count", "i32", 3, active),
                    ("weight", "i8", weight_bytes, -113),
                    ("input", "f32", rows * width, -111.0),
                    ("product", "f32", output_bytes // 4, -987.0),
                ],
                {},
                {},
                f"""  %m = index.constant {rows} : index
  %k = index.constant {width} : index
  %n = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %policy = index.constant 1 : index
  %b = index.constant {weight_bytes} : index
  %origin = index.constant 0 : offset
  %wv = buffer.view %weight[%origin] : buffer -> view<[%b]xi8>
  template.apply<@llm.projection.dense>(%policy,%m,%k,%n,%tag,%b,%count,%input,%wv,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%b]xi8>,buffer)
""",
                approximate=("product",),
                tolerances={"product": (0.003, 0.001)},
                initializers=setup,
                expected_initializers=expected_setup,
                inactive=(rows - active) * columns if active >= 0 else 0,
            )


Path(sys.argv[1]).write_text("".join(emit()))
