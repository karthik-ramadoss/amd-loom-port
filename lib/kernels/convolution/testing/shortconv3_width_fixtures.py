#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sentinel tests for split and in-place shortconv at different layer strides."""

from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from preparation_subjects_fixtures import scenario


def binary(values):
    return struct.pack(f"<{len(values)}f", *values)


def check(width, rows, active, position):
    # Prefix the active layer with an entire adjacent layer. Keep a second
    # adjacent layer after it to detect a fixed-width history write.
    stride = 2 * width
    state = [(i % 29 - 14) / 8 for i in range(3 * stride)]
    bcx = [(i % 31 - 15) / 16 for i in range(3 * width * rows)]
    weights = [(i % 11 - 5) / 8 for i in range(3 * width)]
    expected_state = state.copy()
    out = [0.0] * (width * rows)
    for channel in range(width):
        history = [state[stride + channel], state[stride + width + channel]]
        if position == 0:
            history = [0.0, 0.0]
        for row in range(active if active <= rows else 0):
            element = row * 3 * width + channel
            bx = bcx[element] * bcx[element + 2 * width]
            taps = (*history, bx)
            out[row * width + channel] = bcx[element + width] * sum(
                sample * weights[3 * channel + tap] for tap, sample in enumerate(taps)
            )
            history = [history[1], bx]
        if 0 < active <= rows:
            expected_state[stride + channel] = history[0]
            expected_state[stride + width + channel] = history[1]
    name = f"shortconv3_width_{width}_rows_{rows}_active_{active}_base_{position}"
    return scenario(
        name,
        [
            ("count", "i32", 3, -777),
            ("epoch", "i32", 5, -777),
            ("bcx", "i8", 4 * len(bcx), 73),
            ("weight", "i8", 4 * len(weights), 73),
            ("state", "f32", len(state), -456.0),
            ("product", "f32", len(out), -987.0),
        ],
        {
            "count": struct.pack("<3i", active, 0, 0),
            "epoch": struct.pack("<5i", active, position, 0, 0, 0),
            "bcx": binary(bcx),
            "weight": binary(weights),
            "state": binary(state),
        },
        {"state": binary(expected_state), "product": binary(out)},
        f"""  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  %history = index.constant {4 * stride} : offset
  %origin = index.constant 0 : offset
  command.launch @llm.convolution.shortconv3[%rows, %width, %history, %origin](%count, %epoch, %bcx, %weight, %state, %product) : [index, index, offset, offset](buffer, buffer, buffer, buffer, buffer, buffer)
""",
    )


declaration = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
command.decl @llm.convolution.shortconv3(%rows: index, %width: index, %history: offset, %origin: offset) launch(%count: buffer, %epoch: buffer, %bcx: buffer, %weight: buffer, %state: buffer, %out: buffer)
"""
Path(sys.argv[2]).write_text(
    declaration
    + "".join(
        check(width, rows, active, base)
        for width in (1024, 2048)
        for rows, active, base in ((1, 1, 13), (8, 5, 0), (8, 9, 2), (64, 3, 9))
    )
)
