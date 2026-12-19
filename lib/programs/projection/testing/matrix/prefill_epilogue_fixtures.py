#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Scalar oracles for counted prefill packing and BF16 epilogues."""

import math
from pathlib import Path
import struct
import sys

from preparation_subjects_fixtures import bytes_of, scenario


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f16(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def canonical_packet(values):
    """Four GGML blocks with half scale/sum pairs followed by signed codes."""
    header = bytearray()
    payload = bytearray()
    decoded = []
    for start in range(0, 128, 32):
        block = values[start : start + 32]
        scale = f32(max(map(abs, block)) / 127)
        inverse = f32(1 / scale) if scale else 0.0
        codes = []
        for value in block:
            scaled = f32(value * inverse)
            rounded = math.copysign(math.floor(abs(scaled) + 0.5), scaled)
            codes.append(int(rounded))
        header.extend(struct.pack("<ee", scale, f32(sum(codes) * scale)))
        payload.extend(struct.pack("<32b", *codes))
        decoded.extend(f32(code * f16(scale)) for code in codes)
    return header + payload, decoded


def pack_witness():
    rows, active, width = 3, 2, 768
    values = [
        0.0 if i // 32 == 1 else ((i * 139 + i // 32 * 29) % 511 - 255) / 256
        for i in range(rows * width)
    ]
    first, correction = bytearray(), bytearray()
    for start in range(0, rows * width, 128):
        block = values[start : start + 128] if start < active * width else [0.0] * 128
        packet, decoded = canonical_packet(block)
        residual, _ = canonical_packet([f32(v - q) for v, q in zip(block, decoded)])
        first.extend(packet)
        correction.extend(residual)
    command = f"""  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  kernel.launch @llm.projection.pack_counted_bf16_q8_pair[%rows, %width](%rows, %width, %count, %input, %first, %output) : [index, index](index, index, buffer, buffer, buffer, buffer)
"""
    return scenario(
        "counted_q8_prefill_pair",
        [
            ("count", "i32", 3, active),
            ("input", "f16", rows * width, 0.0),
            ("first", "i8", len(first), 76),
            ("output", "i8", len(correction), 89),
        ],
        {"input": bytes_of([bf16(v) for v in values], "H")},
        {"first": first, "output": correction},
        command,
    ).replace("xf16", "xbf16")


def publish_witness():
    rows, active, width = 3, 2, 520
    source = [((i * 71) % 123 - 61) / 64 for i in range(rows * width)]
    residual = [((i * 27) % 119 - 59) / 1024 for i in range(rows * width)]
    expected = [
        bf16(a + b) if i < active * width else bf16(-13.0)
        for i, (a, b) in enumerate(zip(source, residual))
    ]
    command = f"""  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  kernel.launch @llm.projection.publish_bf16_rows[%rows, %width](%rows, %width, %count, %input, %residual, %output) : [index, index](index, index, buffer, buffer, buffer, buffer)
"""
    return scenario(
        "publish_bf16_prefill_tail",
        [
            ("count", "i32", 3, active),
            ("input", "f32", rows * width, 0.0),
            ("residual", "f32", rows * width, 0.0),
            ("output", "f16", rows * width, -13.0),
        ],
        {"input": bytes_of(source, "f"), "residual": bytes_of(residual, "f")},
        {"output": bytes_of(expected, "H")},
        command,
    ).replace("xf16", "xbf16")


def main():
    declarations = """kernel.decl @llm.projection.pack_counted_bf16_q8_pair(%rows: index, %width: index) launch(%rows_arg: index, %width_arg: index, %count: buffer, %input: buffer, %first_pack: buffer, %output: buffer)
kernel.decl @llm.projection.publish_bf16_rows(%rows: index, %width: index) launch(%rows_arg: index, %width_arg: index, %count: buffer, %input: buffer, %residual: buffer, %output: buffer)

"""
    Path(sys.argv[1]).write_text(declarations + pack_witness() + publish_witness())


if __name__ == "__main__":
    main()
