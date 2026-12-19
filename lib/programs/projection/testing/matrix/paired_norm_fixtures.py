# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Guarded canonical packet goldens for unequal singleton RMSNorm inputs."""

import math
from pathlib import Path
import struct
import sys

from preparation_subjects_fixtures import packet_bytes, q8_row, scenario
from canonical_fixtures import fixture_config

DECLARATIONS = """kernel.decl @llm.rmsnorm.pack_canonical_q8_1_x4_pair() launch(%lw:index,%rw:index,%epsilon:f32,%count:buffer,%lx:buffer,%lg:buffer,%lo:buffer,%rx:buffer,%rg:buffer,%ro:buffer)
kernel.decl @llm.rmsnorm.pack_canonical_q8_1_x4_singleton(%width:index) launch(%width_arg:index,%epsilon:f32,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)
"""


def subject(left, right, count, *, paired):
    buffers = [("count", "i32", 1, count)]
    inputs, outputs = {}, {}
    for i, (side, width) in enumerate((("left", left), ("right", right))):
        data, codes = q8_row(i + 1, width)
        signs = [(-1.0) ** (j + i) for j in range(width)]
        epsilon = 3.0
        inverse = 1.0 / math.sqrt(math.fsum(x * x for x in signs) / width + epsilon)
        gamma = [v / (x * inverse) for x, v in zip(signs, data)]
        buffers += [
            (side + "_input", "f32", width, -13.0),
            (side + "_gamma", "f32", width, -19.0),
        ]
        inputs[side + "_input"] = struct.pack(
            f"<{width}f", *(signs if count > 0 else [math.nan] * width)
        )
        inputs[side + "_gamma"] = struct.pack(f"<{width}f", *gamma)
        expected = (
            packet_bytes(data, codes, False) if count > 0 else bytes(width // 128 * 144)
        )
        buffers.append((side + "_out", "i8", len(expected), -99))
        outputs[side + "_out"] = expected

    name = f"norm_{'pair' if paired else 'separate'}_{left}_{right}_a{count}"
    command = f"""  %L = index.constant {left} : index
  %R = index.constant {right} : index
  %epsilon = scalar.constant 3.0 : f32
"""
    if paired:
        command += """  kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_pair[](%L,%R,%epsilon,%count,%left_input,%left_gamma,%left_out,%right_input,%right_gamma,%right_out) : [](index,index,f32,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
"""
    else:
        for size, side in (("L", "left"), ("R", "right")):
            command += f"""  kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_singleton[%{size}](%{size},%epsilon,%count,%{side}_input,%{side}_gamma,%{side}_out) : [index](index,f32,buffer,buffer,buffer,buffer)
"""
    return scenario(name, buffers, inputs, outputs, command, benchmark=count == 1)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        fixture_config(tokens=1, outputs=768, groups=32)
        + DECLARATIONS
        + "".join(
            subject(l, r, a, paired=True)
            for l, r, a in [(768, 256, 1), (384, 640, 1), (640, 384, 0)]
        )
        + subject(768, 256, 1, paired=False)
    )
