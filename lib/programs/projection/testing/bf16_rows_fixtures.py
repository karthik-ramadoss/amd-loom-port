#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""BF16 payloads through the existing raw projection fixture and strict oracle."""

from pathlib import Path
import sys
from f16_rows_fixtures import fixture

BITS = (0x3F80, 0xBF80, 0x3F00, 0x0080, 0x8000, 0xC020)
DECL = """template.decl @llm.projection.canonical_rows_prepacked(%rows:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.policy_rows(%profile:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.project_prepared(%policy:index,%rows:index,%capacity:index,%width:index,%columns:index,%tag:index,%bytes:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
"""

if __name__ == "__main__":
    text = DECL
    for rows in (1, 8, 17, 64):
        for active in sorted({-1, 0, 1, rows // 2, rows, rows + 1}):
            text += fixture(rows, 128, 7, active, route="rows", tag=30, bits=BITS)
            if active == rows and rows in (1, 64):
                name = f"bf16_rows_r{rows}_k128_n7_c{active}_p{rows}.witness"
                text += f"check.benchmark<@{name}> @bench_{name}\n"
    text += fixture(3, 7, 257, 2, capacity=8, tag=30, bits=BITS)
    text += fixture(1, 128, 7, 1, route="fixed", tag=30, bits=BITS)
    text += fixture(8, 128, 7, 3, route="offset", tag=30, bits=BITS)
    # Separate mul/add gives 2**-23; a fused second update gives 2**-23+2**-30.
    # Ascending order also distinguishes moving the cancellation after product.
    text += fixture(
        1,
        7,
        1,
        1,
        tag=30,
        bits=(0x3F80, 0x3F81, 0, 0, 0, 0),
        activations=(-1.0078125, 1 + 2**-23, 0, 0, 0, 0),
    )
    # Separate ascending additions give +0; cancellation-first reassociation gives 1.
    text += fixture(
        1,
        8,
        2,
        1,
        tag=30,
        bits=(0x3F80,) * 6,
        activations=(2**24, 1, -(2**24), 0, 0, 0),
    )
    Path(sys.argv[1]).write_text(text)
