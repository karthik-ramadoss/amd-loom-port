#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 references for dense singleton split-Q8 projections."""

import math
from pathlib import Path
import struct
import sys

import codec_tile_fixtures
from canonical_fixtures import f16, f32, fixture_config
from preparation_subjects_fixtures import scenario

TAGS = (2, 6, 8, 12, 13, 14, 20, 23, 39)


def mixed_k_weights(tag, width, columns):
    bank, exact = bytearray(), []
    for col in range(columns):
        logical = []
        for block in range(width // 256):
            seed = col * 7 + block * 11
            d = (1 + seed % 5) / 1024
            if tag in (12, 13):
                dmin = (1 + seed % 3) / 512
                scale = [(7 + seed + 5 * group) % 61 + 1 for group in range(8)]
                minimum = [(3 + 3 * seed + 9 * group) % 59 + 1 for group in range(8)]
                header = bytearray(12)
                for group in range(4):
                    header[group] = scale[group] | ((scale[group + 4] >> 4) << 6)
                    header[group + 4] = minimum[group] | (
                        (minimum[group + 4] >> 4) << 6
                    )
                    header[group + 8] = (scale[group + 4] & 15) | (
                        (minimum[group + 4] & 15) << 4
                    )
                levels = 16 if tag == 12 else 32
                codes = [
                    [(seed + 3 * group + 7 * lane) % levels for lane in range(32)]
                    for group in range(8)
                ]
                bank.extend(struct.pack("<ee", d, dmin))
                bank.extend(header)
                if tag == 13:
                    bank.extend(
                        sum((codes[group][lane] >> 4) << group for group in range(8))
                        for lane in range(32)
                    )
                for pair in range(4):
                    bank.extend(
                        (a & 15) | ((b & 15) << 4)
                        for a, b in zip(
                            codes[2 * pair], codes[2 * pair + 1], strict=True
                        )
                    )
                for s, m, group_codes in zip(scale, minimum, codes, strict=True):
                    logical.extend(d * s * value - dmin * m for value in group_codes)
            else:
                assert tag == 14
                scale = [
                    (1 + (seed + 7 * half) % 23) * (-1 if half % 2 else 1)
                    for half in range(16)
                ]
                codes = [(seed + 13 * i + 7 * (i // 16)) % 64 for i in range(256)]
                low, high = bytearray(128), bytearray(64)
                for half in range(2):
                    at = 128 * half
                    for lane in range(32):
                        q0, q1, q2, q3 = [
                            codes[at + lane + 32 * plane] for plane in range(4)
                        ]
                        low[64 * half + lane] = (q0 & 15) | ((q2 & 15) << 4)
                        low[64 * half + lane + 32] = (q1 & 15) | ((q3 & 15) << 4)
                        high[32 * half + lane] = (
                            (q0 >> 4)
                            | ((q1 >> 4) << 2)
                            | ((q2 >> 4) << 4)
                            | ((q3 >> 4) << 6)
                        )
                bank.extend(low)
                bank.extend(high)
                bank.extend(struct.pack("<16b", *scale))
                bank.extend(struct.pack("<e", d))
                for i, value in enumerate(codes):
                    logical.append(d * scale[i // 16] * (value - 32))
        exact.append(logical)
    return bytes(bank), exact


def weight(tag, width, columns):
    if tag in (12, 13, 14):
        return mixed_k_weights(tag, width, columns)
    if tag != 39:
        return codec_tile_fixtures.weights(tag, width, columns)
    wire, rows = bytearray(), []
    magnitudes = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
    for col in range(columns):
        values = []
        for block in range(width // 32):
            exponent = 119 + (col + 3 * block) % 7
            codes = [
                (lane * 7 + lane // 16 + col * 3 + block) % 16 for lane in range(32)
            ]
            wire.append(exponent)
            wire.extend(codes[i] | (codes[i + 16] << 4) for i in range(16))
            values.extend(
                math.ldexp(
                    (-1 if code & 8 else 1) * magnitudes[code & 7], exponent - 127
                )
                for code in codes
            )
        rows.append(values)
    return wire, rows


def activation(width):
    codes, metadata, logical = [], [], []
    for group in range(width // 32):
        scale = (1 + group % 7) / 512
        values = [((11 * lane + 19 * group) % 255) - 127 for lane in range(32)]
        values[0] = 127
        codes.extend(values)
        metadata.extend((scale, sum(values)))
        logical.extend(q * scale for q in values)
    packet = struct.pack(f"<{width}b{len(metadata)}f", *codes, *metadata)
    return packet, logical


def fixture(tag, width, columns, workers, tile, accumulate, active=1, raw=False):
    packet, x = activation(width)
    wire, rows = weight(tag, width, columns)
    if raw:
        packet = struct.pack(f"<{width}f", *x)
    admitted = active > 0 if raw else active == 1
    residual = [(i * 3 - 7) / 16 for i in range(columns)]
    dot = [math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in rows]
    expected = (
        [
            (old if accumulate else 0) + value
            for old, value in zip(residual, dot, strict=True)
        ]
        if admitted
        else residual
    )
    tolerance = max(
        1e-6,
        6e-6
        * max(
            math.fsum(abs(a * b) for a, b in zip(row, x, strict=True)) for row in rows
        ),
    )
    launch = f"""  %tag = index.constant {tag} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %threads = index.constant {workers} : index
  %tile = index.constant {tile} : index
  %bytes = index.constant {len(wire)} : index
  %zero = index.constant 0 : offset
  %view = buffer.view %weight[%zero] : buffer -> view<{len(wire)}xi8>
  %acc = scalar.constant {accumulate} : i32
  %dynamic = scalar.constant -1 : i32
  %strict = scalar.constant {"false" if raw else "true"} : i1
"""
    if raw:
        launch += f"""  template.apply<@llm.platform.projection.split_q8_project>(%tag, %K, %N, %bytes, %acc, %dynamic, %strict, %count, %packed, %view, %output) : (index, index, index, index, i32, i32, i1, buffer, buffer, view<{len(wire)}xi8>, buffer)
"""
    else:
        launch += f"""  template.apply<@llm.platform.projection.split_q8_launch>(%tag, %K, %N, %threads, %tile, %acc, %dynamic, %strict, %count, %packed, %bytes, %view, %output) : (index, index, index, index, index, i32, i32, i1, buffer, buffer, index, view<{len(wire)}xi8>, buffer)
"""
    suffix = (
        f"{tag}_k{width}_n{columns}_wg{workers}_r{tile}_add{accumulate}_a{active + 1}"
    )
    return scenario(
        f"split_q8_gemv_{'raw' if raw else 'packed'}_{suffix}",
        [
            ("count", "i32", 3, -57),
            (
                ("packed", "f32", width, -29.0)
                if raw
                else ("packed", "i8", len(packet), -29)
            ),
            ("weight", "i8", len(wire), -71),
            ("output", "f32", columns, -113.0),
        ],
        {
            "count": struct.pack("<iii", active, 19, -31),
            "packed": packet,
            "weight": wire,
            "output": struct.pack(f"<{columns}f", *residual),
        },
        {"output": struct.pack(f"<{columns}f", *expected)},
        launch,
        approximate=("output",) if admitted else (),
        tolerances={"output": (tolerance, 0.0)},
    )


def scaled_residual(tag, width, columns, active):
    _, x = activation(width)
    wire, rows = mixed_k_weights(tag, width, columns)
    old = [f32((i % 17 - 8) / 32 - 0.125) for i in range(columns)]
    scale = f32(1.4 / math.sqrt(62))
    dots = [math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in rows]
    if tag == 12:
        # Canonical Q8 rounds the scaled sum to F16 for the Q4 affine term.
        # Every generated Q4 group includes code zero, so its minimum is the
        # decoded additive offset.
        group_starts = range(0, width, 32)
        sums = [math.fsum(x[start : start + 32]) for start in group_starts]
        rounding = [f16(value) - value for value in sums]
        dots = [
            dot
            + math.fsum(
                min(row[start : start + 32]) * delta
                for start, delta in zip(group_starts, rounding, strict=True)
            )
            for row, dot in zip(rows, dots, strict=True)
        ]
    expected = (
        [
            f32(value + f32(scale * f32(dot)))
            for dot, value in zip(dots, old, strict=True)
        ]
        if active
        else old
    )
    return scenario(
        f"canonical_scaled_residual_{tag}_k{width}_n{columns}_a{active}",
        [
            ("count", "i32", 3, -57),
            ("input", "f32", width, -91.0),
            ("weight", "i8", len(wire), -47),
            ("output", "f32", columns, -991.0),
        ],
        {
            "count": struct.pack("<3i", active, 0, 0),
            "input": struct.pack(f"<{width}f", *x),
            "weight": wire,
            "output": struct.pack(f"<{columns}f", *old),
        },
        {"output": struct.pack(f"<{columns}f", *expected)},
        f"""  %rows = index.constant 1 : index
  %k = index.constant {width} : index
  %n = index.constant {columns} : index
  %tag = index.constant {tag} : index
  %bytes = index.constant {len(wire)} : index
  %scale = scalar.constant {scale} : f32
  %origin = index.constant 0 : offset
  %operand = buffer.view %weight[%origin] : buffer -> view<{len(wire)}xi8>
  template.apply<@llm.projection.matrix_scaled_residual>(%rows, %k, %n, %tag, %bytes, %scale, %count, %input, %operand, %output) : (index, index, index, index, index, f32, buffer, buffer, view<{len(wire)}xi8>, buffer)
""",
        approximate=("output",) if active else (),
        tolerances={"output": (0.0001, 0.00001)},
    )


def emit(destination):
    with destination.open("w") as stream:
        stream.write(
            "template.decl @llm.platform.projection.split_q8_launch(%tag: index, %K: index, %N: index, %workers: index, %requested_tile: index, %accumulate: i32, %fixed_count: i32, %strict: i1, %count: buffer, %packed: buffer, %weight_bytes: index, %weight: view<[%weight_bytes]xi8>, %output: buffer)\n"
        )
        stream.write(
            "template.decl @llm.platform.projection.split_q8_project(%tag: index, %k: index, %n: index, %weight_bytes: index, %accumulate: i32, %fixed_count: i32, %strict: i1, %count: buffer, %input: buffer, %weight: view<[%weight_bytes]xi8>, %output: buffer)\n"
        )
        stream.write(
            "template.decl @llm.projection.matrix_scaled_residual(%rows: index, %k: index, %n: index, %tag: index, %bytes: index, %factor: f32, %count: buffer, %input: buffer, %weight: view<[%bytes]xi8>, %output: buffer)\n"
        )
        stream.write(fixture_config(tokens=1))
        for tag in (12, 14):
            for active in (0, 1):
                stream.write(scaled_residual(tag, 512, 36, active))
        for tag in TAGS:
            stream.write(fixture(tag, 256, 8, 64, 1, 0))
            stream.write(fixture(tag, 256, 8, 128, 2, 1))
            stream.write(
                fixture(tag, 2304 if tag in (12, 13, 14, 23) else 288, 9, 256, 4, 1)
            )
            stream.write(fixture(tag, 32768, 8, 512, 8, 0))
        for count in (-1, 0, 2):
            stream.write(fixture(12, 256, 8, 64, 1, 1, count))
        for count in (-1, 0, 1, 2, 3):
            stream.write(fixture(14, 8192, 7, 256, 4, 1, count, raw=True))


if __name__ == "__main__":
    emit(Path(sys.argv[1]))
