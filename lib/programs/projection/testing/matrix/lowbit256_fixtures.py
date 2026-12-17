#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar fixtures for the GGML 256-value wire blocks."""

from functools import partial
from pathlib import Path
import struct
import sys

# Named grid anchors from upstream ggml-common.h, including unsigned endpoints.
GRID = {
    0: (4, 4, 4, 4),
    1: (20, 4, 4, 4),
    2: (36, 4, 4, 4),
    3: (12, 12, 4, 4),
    4: (28, 12, 4, 4),
    5: (62, 12, 4, 4),
    7: (20, 20, 4, 4),
    15: (20, 12, 12, 4),
    16: (12, 20, 12, 4),
    31: (62, 28, 20, 4),
    63: (28, 20, 4, 12),
    127: (36, 12, 28, 20),
    128: (4, 62, 28, 20),
    191: (44, 20, 44, 36),
    254: (36, 20, 44, 62),
    255: (4, 28, 52, 62),
}
BLOCKS = {10: (256, 84), 18: (256, 98)}


def q2_k(seed):
    scales = bytes(
        ((seed * 3 + i * 7) % 16) * 16 + (seed + i * 5) % 16 for i in range(16)
    )
    quants = bytes((seed * 31 + i * 47) % 256 for i in range(64))
    d = (seed % 3 + 1) / 4096
    dmin = (seed % 5 + 1) / 4096
    wire = scales + quants + struct.pack("<ee", d, dmin)
    # Each group of 128 consumes four successive bit planes of 32 bytes.
    codes = [
        (q >> shift) & 3
        for half in (quants[:32], quants[32:])
        for shift in (0, 2, 4, 6)
        for q in half
    ]
    values = [
        d * (s & 15) * q - dmin * (s >> 4)
        for s, group in zip(scales, range(0, 256, 16))
        for q in codes[group : group + 16]
    ]
    return wire, values


def iq3_xxs(seed):
    d = (seed % 3 + 1) / 16384
    keys = list(GRID)
    quants = bytearray()
    scales = bytearray()
    values = []
    for group in range(8):
        scale = (group * 5 + seed) % 16
        sign_codes = [(group * 17 + j * 37 + seed * 11) % 128 for j in range(4)]
        scales.extend(
            struct.pack(
                "<I",
                (scale << 28)
                | sum(code << (7 * j) for j, code in enumerate(sign_codes)),
            )
        )
        for j, code in enumerate(sign_codes):
            signs = code | ((code.bit_count() % 2) << 7)
            a = keys[(seed + group + 2 * j) % len(keys)]
            b = keys[(seed + 3 * group + 2 * j + 1) % len(keys)]
            quants.extend((a, b))
            gain = d * (2 * scale + 1) / 4
            values.extend(
                gain * (-magnitude if signs & (1 << lane) else magnitude)
                for lane, magnitude in enumerate(GRID[a] + GRID[b])
            )
    return struct.pack("<e", d) + quants + scales, values


def wire_row(tag, expert, channel, width, operand):
    encode = {10: q2_k, 18: iq3_xxs}[tag]
    wire, values = bytearray(), []
    for block in range(width // 256):
        payload, logical = encode(expert * 37 + channel * 13 + block * 7 + operand)
        wire.extend(payload)
        values.extend(logical)
    assert len(wire) == width // 256 * BLOCKS[tag][1]
    return wire, values


def weights(tag, _helpers, width, columns):
    rows = [wire_row(tag, 0, i, width, 0) for i in range(columns)]
    return b"".join(wire for wire, _ in rows), [values for _, values in rows]


if __name__ == "__main__":
    from iq3_s_fixtures import emit, helpers

    helper, destination, tag = sys.argv[1:]
    tag = int(tag)
    emit(
        helpers(helper),
        "tiny",
        Path(destination),
        format_name={10: "q2_k", 18: "iq3_xxs"}[tag],
        weight_tag=tag,
        weight_factory=partial(weights, tag),
        scaled_f16=lambda rows, width, columns: rows > 16,
        atol=0.0001,
        rtol=0.0005,
        cases_override=[(1, 1, 256, 7, True), (8, 3, 512, 11), (17, 1, 256, 5)],
    )
