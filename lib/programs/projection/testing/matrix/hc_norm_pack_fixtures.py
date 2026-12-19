#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Golden and timing witnesses for the BF16-publishing RMSNorm producer."""

from pathlib import Path
import math
import struct
import sys

from preparation_subjects_fixtures import bytes_of, scenario
from prefill_epilogue_fixtures import bf16, canonical_packet, f32

DECLS = """kernel.decl @qwen4exp_hc_normalize_pack_narrow(%rows: index, %streams: index, %width: index) launch(%r: index, %s: index, %w: index, %p: index, %h: i1, %count: buffer, %residual: buffer, %gamma: buffer, %normalized: buffer, %main: buffer, %correction: buffer)
kernel.decl @llm.projection.pack_counted_bf16_q8_pair(%rows: index, %width: index) launch(%rows_arg: index, %width_arg: index, %count: buffer, %input: buffer, %first: buffer, %output: buffer)
"""

BASELINE = """kernel.decl @qwen4exp_hc_normalize(%enabled: i1, %rows: index, %bf16_gamma: i1) launch(%bf16_gamma_arg: i1, %capacity: index, %count: buffer, %residual: buffer, %gamma: buffer, %normalized: buffer)
"""


def expand(bf16_bits):
    return struct.unpack("<f", struct.pack("<I", bf16_bits << 16))[0]


def witness(rows, active, streams, width, pack_rows, half_gamma, mode):
    name = (
        f"norm_{rows}_{streams}_{width}_{active}_{pack_rows}_{int(half_gamma)}_{mode}"
    )
    total = rows * streams * width
    packet_size = total // 128 * 144
    gpu_benchmark = mode.startswith("bench")
    normalized_poison = -13.0
    buffers = [
        ("count", "i32", 3, active),
        ("residual", "f16", total, 0.875),
        ("gamma", "f16" if half_gamma else "f32", streams * width, 0.625),
        ("normalized", "f16", total, normalized_poison),
        ("main", "i8", packet_size, 76),
        ("correction", "i8", packet_size, 89),
    ]
    command = f"""  %rows = index.constant {rows} : index
  %streams = index.constant {streams} : index
  %width = index.constant {width} : index
  %flattened = index.constant {streams * width} : index
  %pack_rows = index.constant {pack_rows} : index
  %zero = index.constant 0 : index
  %half = scalar.constant {str(half_gamma).lower()} : i1
  %enabled = scalar.constant true : i1
"""
    if mode == "bench_old" and streams == 4:
        command += """  kernel.launch @qwen4exp_hc_normalize[%enabled, %rows, %half](%half, %rows, %count, %residual, %gamma, %normalized) : [i1, index, i1](i1, index, buffer, buffer, buffer, buffer)
"""
    else:
        pack = "%zero" if mode == "bench_old" else "%pack_rows"
        command += f"""  kernel.launch @qwen4exp_hc_normalize_pack_narrow[%rows, %streams, %width](%rows, %streams, %width, {pack}, %half, %count, %residual, %gamma, %normalized, %main, %correction) : [index, index, index](index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer)
"""
    if mode == "bench_old":
        command += """  kernel.launch @llm.projection.pack_counted_bf16_q8_pair[%pack_rows, %flattened](%rows, %flattened, %count, %normalized, %main, %correction) : [index, index](index, index, buffer, buffer, buffer, buffer)
"""
    inputs = {}
    outputs = {}
    if not gpu_benchmark:
        # Finite, signed BF16 anchors, an all-zero block, and NaN-poisoned
        # inactive input. Use F64 for the independent RMS reduction.
        data = [
            (
                float("nan")
                if i >= active * streams * width
                else (
                    0.0
                    if i // 32 == 1
                    else ((i * 53 + i // width * 23) % 251 - 125) / 64
                )
            )
            for i in range(total)
        ]
        gamma = [
            ((i * 23 + i // width * 11) % 63 - 31) / 32 for i in range(streams * width)
        ]
        normalized = []
        main = bytearray()
        correction = bytearray()
        for begin in range(0, total, width):
            row = begin // (streams * width)
            stream = begin // width % streams
            if row < active:
                values = data[begin : begin + width]
                inv = 1.0 / math.sqrt(math.fsum(v * v for v in values) / width + 1e-6)
                rounded = [
                    bf16(v * inv * g)
                    for v, g in zip(
                        values, gamma[stream * width : (stream + 1) * width]
                    )
                ]
                normalized.extend(rounded)
                values = [expand(x) for x in rounded]
            else:
                normalized.extend([bf16(normalized_poison)] * width)
                values = [0.0] * width
            for pos in range(0, width, 128):
                if row >= pack_rows:
                    main.extend(bytes([76]) * 144)
                    correction.extend(bytes([89]) * 144)
                    continue
                block = values[pos : pos + 128]
                packet, decoded = canonical_packet(block)
                error, _ = canonical_packet(
                    [f32(v - q) for v, q in zip(block, decoded)]
                )
                main.extend(packet)
                correction.extend(error)
        inputs["residual"] = bytes_of(
            [0x7FC1 if math.isnan(v) else bf16(v) for v in data], "H"
        )
        inputs["gamma"] = (
            bytes_of([bf16(v) for v in gamma], "H")
            if half_gamma
            else bytes_of(gamma, "f")
        )
        outputs.update(
            normalized=bytes_of(normalized, "H"), main=main, correction=correction
        )
    return scenario(
        name, buffers, inputs, outputs, command, benchmark=gpu_benchmark
    ).replace("xf16", "xbf16")


def main():
    output = Path(sys.argv[1])
    if len(sys.argv) > 2:
        _, _, rows, streams, width = sys.argv
        rows, streams, width = map(int, (rows, streams, width))
        # The existing HC baseline reads its stream width from model config.
        config = f"config.def @loom_port.model.hidden_size = {width} : index\n"
        output.write_text(
            config
            + DECLS
            + BASELINE
            + "".join(
                witness(rows, rows, streams, width, rows, False, mode)
                for mode in ("bench_old", "bench_fused")
            )
        )
    else:
        output.write_text(
            DECLS
            + "".join(
                witness(*args, mode="gold")
                for args in (
                    (4, 2, 4, 256, 3, False),
                    (3, 3, 1, 384, 2, True),
                    (2, 2, 4, 512, 1, False),
                    (2, 0, 1, 256, 2, False),
                )
            )
        )


if __name__ == "__main__":
    main()
