#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Guarded matrix fixtures with independent GGML scalar weights."""

import sys

from iq2_scalar import block, decode
from iq3_s_fixtures import emit, helpers


def weight_rows(tag, width, columns):
    wire, rows = bytearray(), []
    for column in range(columns):
        row = []
        for i in range(width // 256):
            phase = column + 3 * i
            scale = (-1 if phase % 2 else 1) * (1 + column % 3) / 16384
            data = block(tag, phase, scale)
            wire.extend(data)
            for k in range(256):
                code, factor, _ = decode(data, tag, k)
                row.append(code * factor)
        rows.append(row)
    return wire, rows


if __name__ == "__main__":
    helper, output, tag = sys.argv[1:]
    tag = int(tag)
    emit(
        helpers(helper),
        "full",
        output,
        format_name={16: "iq2_xxs", 17: "iq2_xs"}[tag],
        weight_tag=tag,
        weight_factory=lambda h, width, columns: weight_rows(tag, width, columns),
        cases_override=[
            (1, 1, 256, 13),
            (8, 0, 512, 13),
            (8, 3, 512, 13),
            (17, 17, 2048, 13),
            (17, 1, 512, 13),
            (8, 3, 512, 13, True),
        ],
        scaled_f16=lambda rows, width, columns: rows > 16,
        atol=0.0001,
        rtol=0.0005,
    )
