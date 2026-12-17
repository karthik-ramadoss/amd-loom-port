# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent learned-position and affine GELU anchors."""

import math
from pathlib import Path
import sys

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "programs/projection/testing/matrix")
)
from preparation_subjects_fixtures import bytes_of, scenario

KERNELS = """\
kernel.decl @llm.decoder.add_position_embedding(%rows:index,%width:index) launch(%width:index,%table_rows:index,%context:index,%origin:offset,%epoch:buffer,%table:buffer,%residual:buffer)
kernel.decl @llm.normalization.affine_layernorm_f32(%rows:index) launch(%capacity:index,%width:index,%begin:index,%origin:offset,%epsilon:f32,%last_only:i1,%count:buffer,%input:buffer,%gamma:buffer,%bias:buffer,%output:buffer)
kernel.decl @llm.decoder.activate_ffn(%rows:index,%width:index) launch(%width:index,%gelu:i1,%biased:i1,%count:buffer,%bias:buffer,%projection:buffer)
"""


def fixture(name, rows, base, active, affine):
    width, table_rows, context = 259, 7, 6
    token = [(i % 13 - 7) / 8 for i in range(rows * width)]
    table = [
        (i % 7 - 2) * (p + 1) / 64 for p in range(table_rows) for i in range(width)
    ]
    gamma = [0.75 + (i % 5) / 8 for i in range(width)]
    beta = [(i % 9 - 4) / 32 for i in range(width)]
    result = token.copy()
    transformed = [0.0] * len(result)
    for row in range(rows):
        position = base + row
        if 0 <= row < active <= rows and 0 <= base and position < context:
            for col in range(width):
                result[row * width + col] += table[position * width + col]
        if affine and row < active:
            values = result[row * width : (row + 1) * width]
            mean = sum(values) / width
            inv = 1 / math.sqrt(sum((v - mean) ** 2 for v in values) / width + 1e-5)
            for i, v in enumerate(values):
                x = (v - mean) * inv * gamma[i] + 2 * beta[i]
                transformed[row * width + i] = (
                    0.5
                    * x
                    * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
                )
    buffers = [
        ("epoch", "i32", 8, -87),
        ("positions", "f32", len(table), -91.0),
        ("residual", "f32", len(token), -99.0),
    ]
    inputs = {
        "epoch": bytes_of([90, 91, 92, active, base, 0, 0, 0], "i"),
        "positions": bytes_of(table, "f"),
        "residual": bytes_of(token, "f"),
    }
    outputs = {"residual": bytes_of(result, "f")}
    command = f"""\
  %R = index.constant {rows} : index
  %W = index.constant {width} : index
  %P = index.constant {table_rows} : index
  %C = index.constant {context} : index
  %descriptor = index.constant 12 : offset
  kernel.launch @llm.decoder.add_position_embedding[%R,%W](%W,%P,%C,%descriptor,%epoch,%positions,%residual):[index,index](index,index,index,offset,buffer,buffer,buffer)
"""
    if affine:
        buffers += [
            ("count", "i32", 3, active),
            ("gamma", "f32", width, -97.0),
            ("beta", "f32", width, -98.0),
            ("output", "f32", len(token), -96.0),
        ]
        inputs.update(gamma=bytes_of(gamma, "f"), beta=bytes_of(beta, "f"))
        outputs["output"] = bytes_of(transformed, "f")
        command += """\
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %eps = scalar.constant 0.00001 : f32
  %no = scalar.constant false : i1
  %yes = scalar.constant true : i1
  kernel.launch @llm.normalization.affine_layernorm_f32[%R](%R,%W,%zero,%origin,%eps,%no,%count,%residual,%gamma,%beta,%output):[index](index,index,index,offset,f32,i1,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llm.decoder.activate_ffn[%R,%W](%W,%yes,%yes,%count,%beta,%output):[index,index](index,i1,i1,buffer,buffer,buffer)
"""
    return scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        approximate=("output",) if affine else (),
        tolerances={"output": (0.00015, 0.0005)},
    )


Path(sys.argv[1]).write_text(
    KERNELS
    + fixture("position_fresh_affine", 3, 0, 2, True)
    + fixture("position_decode", 1, 5, 1, True)
    + fixture("position_continuation_tail", 3, 5, 3, False)
    + fixture("position_reject_base", 2, -1, 2, False)
    + fixture("position_reject_count", 2, 0, 3, False)
)
