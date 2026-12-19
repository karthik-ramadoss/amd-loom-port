# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent F64 references for counted dense MXFP4 projection."""

import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import fixture_config, input_row
from preparation_subjects_fixtures import scenario

DECL = """template.decl @llm.projection.prepare_canonical_prefix(%rows:index,%width:index,%count:buffer,%input:buffer,%packed:buffer)
template.decl @llm.projection.bulk_prepared(%policy:index,%rows:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.project_prepared(%policy:index,%rows:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.dense(%policy:index,%m:index,%k:index,%n:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""
CODES = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def case(
    name,
    rows,
    width,
    columns,
    count_value,
    exponents,
    projection="dense",
    *,
    sweep=False,
):
    active = min(rows, max(0, count_value))
    activations = [input_row(r % 8, width) for r in range(rows)]
    if sweep:
        activations = [[value / 64 for value in row] for row in activations]
    encoded = bytearray()
    weights = []
    for column in range(columns):
        decoded = []
        for block in range(width // 32):
            # Mix large and small scales within a row so factoring out a
            # column-wide exponent would also fail.
            if sweep:
                exponent = exponents[(column * (width // 32) + block) % len(exponents)]
                # Witness extreme scales with alternating signed, finite products.
                codes = [1 + 8 * (block % 2)] + [0] * 31
            else:
                exponent = exponents[block % len(exponents)] + column % 3
                codes = [(i * 7 + column * 5 + block * 3) % 16 for i in range(32)]
            encoded.append(128 + exponent)
            encoded.extend(lo | (hi << 4) for lo, hi in zip(codes[:16], codes[16:]))
            decoded.extend(math.ldexp(CODES[code], exponent) for code in codes)
        weights.append(decoded)
    expected = [
        math.fsum(a * b for a, b in zip(row, weight))
        for row in activations[:active]
        for weight in weights
    ]
    expected.extend([-987.0] * ((rows - active) * columns))
    count = struct.pack("<3i", count_value, 0, 0)
    inputs = {
        "count": count,
        "weights": encoded,
        "input": struct.pack(
            f"<{rows * width}f", *(value for row in activations for value in row)
        ),
    }
    body = f"""
  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  %columns = index.constant {columns} : index
  %tag = index.constant 39 : index
  %bytes = index.constant {len(encoded)} : index
  %policy = index.constant 1 : index
  %zero = index.constant 0 : offset
  %weight = buffer.view %weights[%zero] : buffer -> view<[%bytes]xi8>
"""
    if projection != "dense":
        pack_bytes = rows * ((width + 127) // 128) * 144
        body += f"""
  %pack_bytes = index.constant {pack_bytes} : offset
  %packed = buffer.alloca<global> align(256) %pack_bytes : buffer
  %fixed = scalar.constant -1 : i32
  template.apply<@llm.projection.prepare_canonical_prefix>(%rows,%width,%count,%input,%packed) : (index,index,buffer,buffer,buffer)
  template.apply<@llm.projection.{projection}>(%policy,%rows,%rows,%width,%columns,%tag,%bytes,%fixed,%zero,%count,%input,%packed,%weight,%product) : (index,index,index,index,index,index,index,i32,offset,buffer,buffer,buffer,view<[%bytes]xi8>,buffer)
"""
    else:
        body += """
  template.apply<@llm.projection.dense>(%policy,%rows,%width,%columns,%tag,%bytes,%count,%input,%weight,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)
"""
    return scenario(
        name,
        [
            ("count", "i32", 3, -7),
            ("weights", "i8", len(encoded), -113),
            ("input", "f32", rows * width, -111.0),
            ("product", "f32", rows * columns, -987.0),
        ],
        inputs,
        {"product": struct.pack(f"<{len(expected)}f", *expected)},
        body,
        approximate=("product",),
        tolerances={
            "product": (0.0 if sweep or max(exponents) < -100 else 0.00001, 0.000002)
        },
        inactive=(rows - active) * columns,
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        DECL
        + fixture_config()
        + case(
            "mxfp4_short_exponent_sweep",
            128,
            256,
            64,
            128,
            range(-128, 128),
            sweep=True,
        )
        + case("mxfp4_short_multiple_tiles", 384, 256, 64, 384, (16, -10))
        + case("mxfp4_short_partial", 128, 256, 64, 127, (16, -10))
        + case("mxfp4_short_negative", 128, 256, 64, -1, (16, -10))
        + case("mxfp4_short_over_capacity", 128, 256, 64, 129, (16, -10))
        + case("mxfp4_full_wide", 256, 256, 64, 256, (112, -10))
        + case("mxfp4_full_tiny", 256, 256, 64, 256, (-128,))
        + case("mxfp4_partial_count", 256, 256, 64, 129, (16, -10))
        + case("mxfp4_ragged_wide", 17, 160, 65, 17, (16, -10), "bulk_prepared")
        + case("mxfp4_prepared_tiny", 3, 128, 5, 3, (-128,), "project_prepared")
        + case("mxfp4_zero_count", 17, 160, 65, 0, (-10,))
    )
