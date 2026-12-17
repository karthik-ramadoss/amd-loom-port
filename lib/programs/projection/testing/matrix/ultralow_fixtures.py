#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Scalar GGML IQ1 and Q2_0 wire goldens for canonical packed projections."""

import struct
import sys

from iq3_s_fixtures import emit, helpers

# Upstream signed codebook entries around low/high-index boundaries.
GRID = (
    (0, (-1, -1, -1, -1, -1, -1, -1, -1)),
    (1, (1, -1, -1, -1, -1, -1, -1, -1)),
    (15, (0, 0, 1, 0, -1, -1, -1, -1)),
    (127, (0, -1, 1, 0, 1, 0, -1, -1)),
    (255, (1, 1, 0, 0, 1, -1, 0, -1)),
    (256, (-1, 0, 1, 0, 1, -1, 0, -1)),
    (513, (-1, 0, -1, 0, -1, 0, 1, -1)),
    (1023, (-1, 1, -1, 0, 0, 0, 0, 0)),
    (1024, (0, 1, -1, 0, 0, 0, 0, 0)),
    (1537, (0, 0, 0, 1, 0, 0, -1, 1)),
    (2046, (-1, 1, 1, 1, 1, 1, 1, 1)),
    (2047, (1, 1, 1, 1, 1, 1, 1, 1)),
)


def iq1_block(column, block, medium, scale_multiplier=1):
    delta, qs, qh = [], bytearray(32), bytearray(16)
    # The scale bit patterns exercise the sign, exponent, and mantissa nibbles.
    d = (0.0703125, -0.1015625, 0.23828125)[(column + block) % 3] * scale_multiplier
    bits = int.from_bytes(struct.pack("<e", d), "little")
    scales = [(bits >> (4 * i) & 15) << 12 for i in range(4)]
    for group in range(8):
        low = (3 * group + block + column) % 8
        high = (5 * group + 7 - column) % 8 if medium else low
        if medium:
            scales[group // 2] |= (low | high << 3) << (6 * (group % 2))
        else:
            word = low << 12 | ((column + group) % 2) << 15
        for item in range(4):
            slot = group * 4 + item
            index, values = GRID[(slot + column + block * 3) % len(GRID)]
            qs[slot] = index & 255
            negative = (item + group + column) % 2 if medium else (column + group) % 2
            if medium:
                qh[slot // 2] |= ((index >> 8) | negative << 3) << (4 * (slot % 2))
            else:
                word |= (index >> 8) << (3 * item)
            scale = d * (2 * (low if item < 2 else high) + 1)
            delta.extend(scale * (v + (-0.125 if negative else 0.125)) for v in values)
        if not medium:
            struct.pack_into("<H", qh, group * 2, word)
    if medium:
        return bytes(qs + qh) + struct.pack("<4H", *scales), delta
    return struct.pack("<e", d) + bytes(qs + qh), delta


def q2_block(column, block):
    d = (0.125, -0.3125, 0.171875)[(column + block) % 3]
    codes = [(i + i // 4 + column + block) % 4 for i in range(64)]
    wire = bytearray(struct.pack("<e", d))
    for start in range(0, 64, 4):
        wire.append(
            sum(code << (2 * i) for i, code in enumerate(codes[start : start + 4]))
        )
    return wire, [d * (code - 1) for code in codes]


def weights(tag, width, columns):
    block_width = 64 if tag == 42 else 256
    wire, rows = bytearray(), []
    for column in range(columns):
        row = []
        for block in range(width // block_width):
            if tag == 42:
                payload, values = q2_block(column, block)
            else:
                payload, values = iq1_block(column, block, tag == 29)
            wire.extend(payload)
            row.extend(values)
        rows.append(row)
    return wire, rows


if __name__ == "__main__":
    helper, fmt, dest = sys.argv[1:]
    tag = {"iq1_s": 19, "iq1_m": 29, "q2_0": 42}[fmt]
    minimum = 128 if tag == 42 else 256
    emit(
        helpers(helper),
        "tiny",
        dest,
        format_name=fmt,
        weight_tag=tag,
        weight_factory=lambda h, width, columns: weights(tag, width, columns),
        scaled_f16=lambda rows, width, columns: rows > 16,
        atol=0.0001,
        rtol=0.0005,
        cases_override=[
            (1, 1, minimum, 7, True),
            (8, 3, 2 * minimum, 9),
            (17, 16, minimum, 65),
        ],
    )
