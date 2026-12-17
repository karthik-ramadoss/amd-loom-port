#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent IQ2_S literal grid/sign/scale anchors and canonical packet math."""

import struct
import sys
from iq3_s_fixtures import helpers, emit

# Explicit primary-source examples, independent of product table/decoder.
GRID = (
    (0, (8, 8, 8, 8, 8, 8, 8, 8)),
    (1, (43, 8, 8, 8, 8, 8, 8, 8)),
    (2, (25, 25, 8, 8, 8, 8, 8, 8)),
    (255, (43, 8, 25, 25, 25, 8, 25, 8)),
    (256, (25, 25, 25, 25, 25, 8, 25, 8)),
    (511, (43, 8, 43, 8, 25, 8, 8, 25)),
    (512, (25, 25, 43, 8, 25, 8, 8, 25)),
    (767, (25, 25, 8, 25, 8, 8, 43, 25)),
    (768, (8, 43, 8, 25, 8, 8, 43, 25)),
    (1023, (43, 43, 43, 43, 43, 43, 43, 43)),
)


def weights(h, width, columns):
    wire, logical = bytearray(), []
    for column in range(columns):
        row = []
        for block in range(width // 256):
            d = (-1 if (column + block) % 2 else 1) * (column % 3 + 1) / 16384
            if column % 7 == 6:
                d = 0.0
            payload = bytearray(82)
            struct.pack_into("<e", payload, 0, d)
            for group in range(8):
                n0 = (group * 5 + column + block * 3) % 16
                n1 = (group * 7 + column * 3 + block) % 16
                payload[74 + group] = n0 | (n1 << 4)
                for word in range(4):
                    index, mag = GRID[(word + 3 * group + block + column) % len(GRID)]
                    payload[2 + 4 * group + word] = index & 255
                    payload[66 + group] |= (index >> 8) << (2 * word)
                    sign_byte = 0
                    scale = h.f32(h.f32(d * (0.5 + (n0 if word < 2 else n1))) * 0.25)
                    for j, magnitude in enumerate(mag):
                        neg = (j + word + group + block + column) % 3 == 0
                        sign_byte |= int(neg) << j
                        row.append(h.f32(h.f32(scale * magnitude) * (-1 if neg else 1)))
                    payload[34 + 4 * group + word] = sign_byte
            wire.extend(payload)
        logical.append(row)
    assert len(wire) == columns * (width // 256) * 82
    return wire, logical


if __name__ == "__main__":
    h = helpers(sys.argv[1])
    cases = [
        (rows, active, width, columns)
        for width, columns in ((256, 13), (2048, 13), (5120, 1))
        for rows, active in (
            (1, 1),
            (8, 0),
            (8, 1),
            (8, 8),
            (16, 16),
            (17, 0),
            (17, 1),
            (17, 17),
            (8, -1),
            (8, 9),
        )
    ]
    cases += [(1, 1, 2048, 13, True), (8, 3, 2048, 13, True)]
    emit(
        h,
        "full",
        sys.argv[3],
        format_name="iq2_s",
        weight_tag=22,
        weight_factory=weights,
        cases_override=cases,
        scaled_f16=lambda rows, width, columns: rows > 16,
        atol=0.0001,
        rtol=0.0005,
    )
