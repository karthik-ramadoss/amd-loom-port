# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent binary64 reference and GGUF control payloads."""

import math
import struct

READ_LOGITS = (-2.953125, 2.140625, -0.439453125)
WRITE_LOGITS = (80.0, -19.375, -3.421875)
KEEP_LOGITS = (-80.0, 80.0, -0.92578125)
EPSILON = 1.0e-5


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def coefficients(encoding):
    read = [sigmoid(value) for value in READ_LOGITS]
    gain = [2.0 * sigmoid(value) for value in WRITE_LOGITS]
    keep = [1.0 - 0.1 * sigmoid(-value) for value in KEEP_LOGITS]
    if not encoding:
        return (
            READ_LOGITS,
            WRITE_LOGITS,
            struct.pack("<3f", *KEEP_LOGITS),
            read,
            gain,
            keep,
        )

    # Baked matrix coefficients are rounded by the exporter before execution.
    read, gain, keep = map(lambda seq: list(map(f32, seq)), (read, gain, keep))
    matrix = [keep[i] if i == j else 0.0 for i in range(3) for j in range(3)]
    wire = struct.pack("<9e" if encoding == 2 else "<9f", *matrix)
    decoded = struct.unpack("<9e" if encoding == 2 else "<9f", wire)
    return read, gain, wire, read, gain, [decoded[i * 4] for i in range(3)]


def model(embedding, delta, state, gamma, count, encoding, modes):
    read, gain, keep = coefficients(encoding)[3:]
    rows, width = len(embedding), len(gamma)
    live = count if 0 <= count <= rows else 0
    output = [[-88.0] * width for _ in range(rows)]
    for mode in modes:
        for row in range(rows):
            if mode == "seed":
                source = embedding[row] if row < live else [0.0] * width
                state[row] = [list(source) for _ in range(3)]
                continue
            if mode in (1, 2, 4):
                for stream in range(3):
                    state[row][stream] = [
                        (
                            keep[stream] * old + gain[stream] * update
                            if row < live
                            else 0.0
                        )
                        for old, update in zip(
                            state[row][stream], delta[row], strict=True
                        )
                    ]
            if mode != 1:
                values = [
                    (
                        math.fsum(
                            coef * state[row][s][column] for s, coef in enumerate(read)
                        )
                        if row < live
                        else 0.0
                    )
                    for column in range(width)
                ]
                if mode in (3, 4) and row < live:
                    inverse = 1.0 / math.sqrt(
                        math.fsum(value * value for value in values) / width + EPSILON
                    )
                    values = [
                        value * inverse * factor
                        for value, factor in zip(values, gamma, strict=True)
                    ]
                output[row] = values
    return state, output
