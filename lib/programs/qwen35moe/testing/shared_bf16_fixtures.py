#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse BF16 gate, up, and down with a scalar SwiGLU oracle."""

import importlib.util
import math
from pathlib import Path
import sys

helper, destination = sys.argv[1:]
spec = importlib.util.spec_from_file_location("routed_oracles", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
D, F = 256, 512
B = 2 * D * F
out = h.Emit(hidden=F, experts=1, model_width=D)
out.add(
    "template.decl @llm.ffn.matrix_swiglu_products_prepared(%C:index,%D:index,%F:index,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%output:buffer,%prepared:i1,%packet:buffer,%factors:buffer)"
)
args = ["count", "x", "gate", "up", "down", "out"]

for C in (1, 17):
    name = f"shared_bf16_c{C}_a{C}"
    out.func(name + ".init", args)
    h.count_init(out, C)
    for matrix, row, width, high in (
        ("gate", 0, D, 63),  # 0.5 at gate[0, 0]
        ("up", 0, D, 64),  # 2 at up[0, 0]
        ("down", 3, F, 63),  # 0.5 at down[3, 0]
    ):
        out.view(matrix, B, "i8")
        out.put(matrix, 2 * row * width + 1, high, B, "i8")
    out.view("x", C * D)
    for row in range(C):
        out.put("x", row * D, (row % 5 + 1) / 4, C * D)
    out.end()
    out.command(
        name + ".actual",
        args,
        f"""  %C=index.constant {C} : index
  %D=index.constant {D} : index
  %F=index.constant {F} : index
  %tag=index.constant 30 : index
  %B=index.constant {B} : index
  %zero=index.constant 0 : offset
  %unused=scalar.constant false : i1
  %g=buffer.view %gate[%zero] : buffer -> view<[%B]xi8>
  %u=buffer.view %up[%zero] : buffer -> view<[%B]xi8>
  %d=buffer.view %down[%zero] : buffer -> view<[%B]xi8>
  template.apply<@llm.ffn.matrix_swiglu_products_prepared>(%C,%D,%F,%tag,%tag,%tag,%B,%B,%B,%count,%x,%g,%u,%d,%out,%unused,%x,%x) : (index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,view<[%B]xi8>,buffer,i1,buffer,buffer)""",
    )
    out.func(name + ".expected", args)
    out.zero("out", C * D)
    for row in range(C):
        x = (row % 5 + 1) / 4
        gate = x / 2
        up = x * 2
        out.put("out", row * D + 3, gate * up / (2 * (1 + math.exp(-gate))), C * D)
    out.end()
    out.scenario(
        name,
        [
            ("count", 3, "i32", 0),
            ("x", C * D, "f32", 0.0),
            ("gate", B, "i8", 0),
            ("up", B, "i8", 0),
            ("down", B, "i8", 0),
            ("out", C * D, "f32", 99.0),
        ],
        ["out"],
        approx={"out": (5e-5, 5e-4)},
    )

Path(destination).write_text("".join(out.lines))
