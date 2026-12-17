# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""GGML MXFP4 anchors with distinct signed low/high nibbles in each block."""

import math

LEVELS = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def weights(width, rows):
    wire, logical = bytearray(), []
    for row in range(rows):
        values = []
        for block in range(width // 32):
            exponent = 117 + (row * 3 + block * 7) % 14
            low = [(i + 5 * row + block) % 16 for i in range(16)]
            high = [(13 * i + 3 * row + 7 * block + 8) % 16 for i in range(16)]
            wire.append(exponent)
            wire.extend(lo | hi << 4 for lo, hi in zip(low, high))
            values.extend(math.ldexp(LEVELS[i], exponent - 128) for i in low + high)
        logical.append(values)
    return wire, logical
