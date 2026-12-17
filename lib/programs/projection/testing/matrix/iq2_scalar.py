# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar witnesses for the little-endian GGML IQ2 wire layouts."""

import struct

# Literal anchors from the pinned GGML reference. The test includes the first
# and last entries, the XS ninth grid bit, and different nonuniform magnitudes.
GRIDS = {
    16: {
        0: (8, 8, 8, 8, 8, 8, 8, 8),
        1: (43, 8, 8, 8, 8, 8, 8, 8),
        15: (25, 8, 43, 25, 8, 8, 8, 8),
        127: (8, 8, 25, 43, 43, 25, 43, 8),
        128: (8, 43, 8, 8, 8, 43, 43, 8),
        255: (8, 25, 8, 8, 25, 43, 43, 43),
    },
    17: {
        0: (8, 8, 8, 8, 8, 8, 8, 8),
        1: (43, 8, 8, 8, 8, 8, 8, 8),
        127: (25, 43, 8, 43, 25, 43, 8, 8),
        255: (8, 25, 8, 8, 8, 8, 8, 25),
        256: (43, 25, 8, 8, 8, 8, 8, 25),
        383: (25, 43, 43, 43, 8, 8, 43, 25),
        511: (43, 43, 43, 43, 43, 43, 43, 43),
    },
}
BLOCK_BYTES = {16: 66, 17: 74}
SIGN_IDS = (0, 1, 2, 5, 18, 39, 64, 127)


def block(tag, phase, scale):
    data = bytearray(BLOCK_BYTES[tag])
    struct.pack_into("<e", data, 0, scale)
    grids = tuple(GRIDS[tag])
    for group in range(8):
        low = (5 * group + phase) % 16
        high = (7 * group + 3 * phase) % 16
        base = 2 + 8 * group
        sign_scale = low << 28
        for word in range(4):
            grid = grids[(3 * group + word + phase) % len(grids)]
            signs = SIGN_IDS[(group + 3 * word + phase) % len(SIGN_IDS)]
            if tag == 16:
                data[base + word] = grid
                sign_scale |= signs << (7 * word)
            else:
                struct.pack_into("<H", data, base + 2 * word, grid | (signs << 9))
        if tag == 16:
            struct.pack_into("<I", data, base + 4, sign_scale)
        else:
            data[66 + group] = low | (high << 4)
    return bytes(data)


def decode(data, tag, k):
    group, within = divmod(k, 32)
    word, lane = divmod(within, 8)
    base = 2 + 8 * group
    if tag == 16:
        grid = data[base + word]
        fields = int.from_bytes(data[base + 4 : base + 8], "little")
        signs = (fields >> (7 * word)) & 127
        scale_code = fields >> 28
    else:
        fields = int.from_bytes(data[base + 2 * word : base + 2 * word + 2], "little")
        grid, signs = fields & 511, fields >> 9
        scale_code = (data[66 + group] >> (4 * (word // 2))) & 15
    # GGML ksigns_iq2xs makes the total number of negative lanes even.
    signs |= (signs.bit_count() & 1) << 7
    magnitude = GRIDS[tag][grid][lane]
    if signs & (1 << lane):
        magnitude = -magnitude
    d = struct.unpack_from("<e", data)[0]
    return magnitude, d * (scale_code + 0.5) * 0.25, 0.0
