#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar goldens spanning shortconv7 prefill panel boundaries."""

from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from preparation_subjects_fixtures import scenario


def binary(values):
    return struct.pack(f"<{len(values)}f", *values)


def check(position):
    rows, width, active = 17, 256, 13
    bcx = [(i % 37 - 18) / 32 for i in range(rows * 3 * width)]
    weights = [(i % 13 - 6) / 16 for i in range(width * 7)]
    state = [-999.0] * 4 + [(i % 29 - 14) / 16 for i in range(6 * width)] + [-999.0] * 4
    expected_state = state.copy()
    output = [0.0] * (rows * width)
    for channel in range(width):
        history = [state[4 + slot * width + channel] for slot in range(6)]
        if position == 0:
            history = [0.0] * 6
        for row in range(active):
            base = row * 3 * width + channel
            current = bcx[base] * bcx[base + 2 * width]
            samples = (*history, current)
            total = sum(
                weights[channel * 7 + tap] * sample
                for tap, sample in enumerate(samples)
            )
            output[row * width + channel] = bcx[base + width] * total
            history = [*history[1:], current]
        for slot, value in enumerate(history):
            expected_state[4 + slot * width + channel] = value
    name = f"shortconv7_panel_rows17_active13_base{position}"
    return scenario(
        name,
        [
            ("count", "i32", 3, -777),
            ("epoch", "i32", 5, -777),
            ("bcx", "i8", 4 * len(bcx), 73),
            ("weight", "i8", 4 * len(weights), 73),
            ("state", "f32", len(state), -456.0),
            ("product", "f32", len(output), -987.0),
        ],
        {
            "count": struct.pack("<3i", active, 0, 0),
            "epoch": struct.pack("<5i", active, position, 0, 0, 0),
            "bcx": binary(bcx),
            "weight": binary(weights),
            "state": binary(state),
        },
        {"state": binary(expected_state), "product": binary(output)},
        f"""  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  %history = index.constant 16 : offset
  %origin = index.constant 0 : offset
  kernel.launch @llm.convolution.shortconv7[%rows, %width](%rows, %width, %history, %origin, %count, %epoch, %bcx, %weight, %state, %product) : [index, index](index, index, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)
""",
        approximate=("state", "product"),
        tolerances={"state": (1.0e-5, 1.0e-5), "product": (1.0e-5, 1.0e-5)},
    )


declaration = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.convolution.shortconv7(%rows0: index, %width0: index) launch(%rows: index, %width: index, %history: offset, %origin: offset, %count: buffer, %epoch: buffer, %bcx: buffer, %weight: buffer, %state: buffer, %product: buffer)
"""

Path(sys.argv[2]).write_text(declaration + check(0) + check(37))
