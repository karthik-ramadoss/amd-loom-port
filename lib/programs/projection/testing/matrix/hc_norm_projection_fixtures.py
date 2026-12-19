#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Verify the BF16 publisher and its two Q8_1 banks through the M256 consumer."""

import struct
import sys
from pathlib import Path

from hc_norm_pack_fixtures import BASELINE, DECLS
from preparation_subjects_fixtures import scenario

HEADER = """config.def @loom_port.model.hidden_size = 256 : index
command.decl @llm.projection.counted_bf16_q8_products(%rows: index, %active: index, %width: index, %columns: index, %origin: offset) launch(%count: buffer, %normalized: buffer, %weight: buffer, %product: buffer, %error: buffer)
command.decl @llm.projection.counted_q8_packed_products(%panel: i1, %rows: index, %active: index, %width: index, %columns: index, %origin: offset) launch(%main: buffer, %correction: buffer, %weight: buffer, %product: buffer, %error: buffer)
"""


def witness(active, fused, benchmark):
    name = f"hc_norm_projection_{'fused' if fused else 'split'}_{active}"
    rows, streams, width, columns = 512, 4, 256, 256
    flattened = streams * width
    packet_bytes = rows * flattened // 128 * 144
    # The portable check schedule requires pre-resolved launch dimensions.
    tiled_rows = active if active % 256 == 0 else 0
    command = f"""  %rows = index.constant {rows} : index
  %active = index.constant {tiled_rows} : index
  %streams = index.constant {streams} : index
  %width = index.constant {width} : index
  %flattened = index.constant {flattened} : index
  %columns = index.constant {columns} : index
  %origin = index.constant 0 : offset
  %raw = scalar.constant false : i1
"""
    if fused:
        command += f"""  %packet_bytes = index.constant {packet_bytes} : offset
  %main = buffer.alloca<global> align(256) %packet_bytes : buffer
  %correction = buffer.alloca<global> align(256) %packet_bytes : buffer
  kernel.launch @qwen4exp_hc_normalize_pack_narrow[%rows, %streams, %width](%rows, %streams, %width, %active, %raw, %count, %input, %gamma, %normalized, %main, %correction) : [index, index, index](index, index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer)
  command.launch @llm.projection.counted_q8_packed_products[%raw, %rows, %active, %flattened, %columns, %origin](%main, %correction, %weight, %product, %error) : [i1, index, index, index, index, offset](buffer, buffer, buffer, buffer, buffer)
"""
    else:
        command += """  %enabled = scalar.constant true : i1
  kernel.launch @qwen4exp_hc_normalize[%enabled, %rows, %raw](%raw, %rows, %count, %input, %gamma, %normalized) : [i1, index, i1](i1, index, buffer, buffer, buffer, buffer)
  command.launch @llm.projection.counted_bf16_q8_products[%rows, %active, %flattened, %columns, %origin](%count, %normalized, %weight, %product, %error) : [index, index, index, index, offset](buffer, buffer, buffer, buffer, buffer)
"""
    # Unit activations with gamma 127 round to BF16 127 exactly. Their
    # canonical Q8_1 scale is one, and the correction bank is zero.
    # The uniform Q8_0 byte pattern encodes scale 0x0101 and signed code 1.
    scale = struct.unpack("<e", b"\x01\x01")[0]
    expected = ""
    for role, typ, total, live, value in (
        ("normalized", "bf16", rows * flattened, active * flattened, 127.0),
        (
            "product",
            "f32",
            rows * columns,
            tiled_rows * columns,
            scale * 127 * flattened,
        ),
        ("error", "f32", rows * columns, tiled_rows * columns, 0.0),
    ):
        expected += f"""  %{role}_n = index.constant {live} : index
  %{role}_view = buffer.view %{role}[%zero] : buffer -> view<{total}x{typ}>
  %{role}_value = scalar.constant {value} : {typ}
  scf.for %{role}_i = [%start to %{role}_n step %step] {{
    view.store %{role}_value, %{role}_view[%{role}_i] : {typ}, view<{total}x{typ}>
  }}
"""
    return scenario(
        name,
        [
            ("count", "i32", 3, active),
            ("input", "f16", rows * flattened, 1.0),
            ("gamma", "f32", flattened, 127.0),
            ("normalized", "f16", rows * flattened, -13.0),
            ("weight", "i8", columns * flattened // 32 * 34, 1),
            ("product", "f32", rows * columns, -37.0),
            ("error", "f32", rows * columns, -59.0),
        ],
        {},
        {},
        command,
        benchmark=benchmark,
        expected_initializers="""  %zero = index.constant 0 : offset
  %start = index.constant 0 : index
  %step = index.constant 1 : index
""" + expected,
    ).replace("xf16", "xbf16")


def main():
    Path(sys.argv[1]).write_text(
        HEADER
        + DECLS
        + BASELINE
        + "".join(
            witness(active, fused, benchmark=active == 512)
            for active, fused in (
                (512, False),
                (512, True),
                (256, True),
                (511, True),
                (0, True),
            )
        )
    )


if __name__ == "__main__":
    main()
