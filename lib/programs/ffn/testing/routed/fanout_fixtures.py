#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar routing and sparse Q8 expert oracles."""

import importlib.util
import math
from pathlib import Path
import sys

helper, destination = sys.argv[1:]
spec = importlib.util.spec_from_file_location("routed_oracles", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
out = h.Emit()
out.add("""
template.decl @llm.ffn.route_softmax(%C:index,%D:index,%F:index,%X:index,%T:index,%count:buffer,%input:buffer,%router:view<[%X]x[%D]xf32>,%ids:buffer,%weights:buffer)
template.decl @llm.routing.sigmoid_bias_top8_scaled(%C:index,%D:index,%X:index,%T:index,%scale:f32,%count:view<3xi32>,%input:view<[%C]x[%D]xf32>,%router:view<[%X]x[%D]xf32>,%bias:view<[%X]xf32>,%ids:view<[%C]x[%T]xi32>,%weights:view<[%C]x[%T]xf32>)
template.decl @llm.ffn.selected_experts(%C:index,%D:index,%F:index,%X:index,%T:index,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%ids:buffer,%weights:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%output:buffer)
""")
args = [
    "count",
    "input",
    "router",
    "bias",
    "gate",
    "up",
    "down",
    "ids",
    "weights",
    "out",
]


def weight_code(expert, operand):
    return 7 + (expert * (operand + 1) + operand) % 13


def state(width, hidden, experts, top, capacity, corrected):
    active = max(1, capacity - 1)
    name = (
        f"routed_{'sigmoid' if corrected else 'softmax'}_k{top}_c{capacity}_a{active}"
    )
    bank = experts * width * hidden * 34 // 32
    out.func(name + ".init", args)
    h.count_init(out, active)
    out.view("input", width * capacity)
    out.view("router", width * experts)
    out.view("bias", experts)
    for row in range(capacity):
        out.put(
            "input",
            row * width + width - 1,
            1.0 if row < active else -99.0,
            width * capacity,
        )
    for expert in range(experts):
        out.put("router", expert * width + width - 1, expert / 32, width * experts)
        out.put("bias", expert, -(expert % 5) / 8, experts)
    for operand, (matrix, k, n) in enumerate(
        (("gate", width, hidden), ("up", width, hidden), ("down", hidden, width))
    ):
        out.view(matrix, bank, "i8")
        stride = k // 32 * 34
        for expert in range(experts):
            # The only live coefficient is at the last column of the last row.
            offset = (expert * n + n - 1) * stride + stride - 34
            out.put(matrix, offset + 1, 44, bank, "i8")  # FP16 scale 1/16
            out.put(matrix, offset + 33, weight_code(expert, operand), bank, "i8")
    out.end()

    out.command(
        name + ".actual",
        args,
        f"""  %C = index.constant {capacity} : index
  %D = index.constant {width} : index
  %F = index.constant {hidden} : index
  %X = index.constant {experts} : index
  %T = index.constant {top} : index
  %B = index.constant {bank} : index
  %q8 = index.constant 8 : index
  %o = index.constant 0 : offset
  %rw = buffer.view %router[%o] : buffer -> view<[%X]x[%D]xf32>
  %gw = buffer.view %gate[%o] : buffer -> view<[%B]xi8>
  %uw = buffer.view %up[%o] : buffer -> view<[%B]xi8>
  %dw = buffer.view %down[%o] : buffer -> view<[%B]xi8>
"""
        + (
            """  %cv = buffer.view %count[%o] : buffer -> view<3xi32>
  %xv = buffer.view %input[%o] : buffer -> view<[%C]x[%D]xf32>
  %bv = buffer.view %bias[%o] : buffer -> view<[%X]xf32>
  %iv = buffer.view %ids[%o] : buffer -> view<[%C]x[%T]xi32>
  %wv = buffer.view %weights[%o] : buffer -> view<[%C]x[%T]xf32>
  %scale = scalar.constant 2.5 : f32
  template.apply<@llm.routing.sigmoid_bias_top8_scaled>(%C,%D,%X,%T,%scale,%cv,%xv,%rw,%bv,%iv,%wv) : (index,index,index,index,f32,view<3xi32>,view<[%C]x[%D]xf32>,view<[%X]x[%D]xf32>,view<[%X]xf32>,view<[%C]x[%T]xi32>,view<[%C]x[%T]xf32>)
"""
            if corrected
            else """  template.apply<@llm.ffn.route_softmax>(%C,%D,%F,%X,%T,%count,%input,%rw,%ids,%weights) : (index,index,index,index,index,buffer,buffer,view<[%X]x[%D]xf32>,buffer,buffer)
"""
        )
        + """  template.apply<@llm.ffn.selected_experts>(%C,%D,%F,%X,%T,%q8,%q8,%q8,%B,%B,%B,%count,%input,%ids,%weights,%gw,%uw,%dw,%out) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,view<[%B]xi8>,buffer)""",
    )
    logits = [expert / 32 for expert in range(experts)]
    probabilities = [
        1 / (1 + math.exp(-v)) if corrected else math.exp(v) for v in logits
    ]
    if not corrected:
        total = math.fsum(probabilities)
        probabilities = [v / total for v in probabilities]
    ranking = [
        value - (expert % 5) / 8 if corrected else value
        for expert, value in enumerate(probabilities)
    ]
    chosen = sorted(range(experts), key=lambda expert: (-ranking[expert], expert))[:top]
    if corrected:
        assert (
            chosen
            != sorted(range(experts), key=lambda expert: -probabilities[expert])[:top]
        )
    selected_sum = max(math.fsum(probabilities[expert] for expert in chosen), 2**-14)
    weights = [
        probabilities[expert] / selected_sum * (2.5 if corrected else 1)
        for expert in chosen
    ]
    value = 0.0
    x = 127 * h.H(1 / 127)
    for weight, expert in zip(weights, chosen):
        gate, up = (x * weight_code(expert, operand) / 16 for operand in (0, 1))
        product = gate * up / (1 + math.exp(-gate))
        packed = h.H(product / 127) * 127
        value += weight * packed * weight_code(expert, 2) / 16
    assert value > 0.05
    out.func(name + ".expected", args)
    out.zero("ids", capacity * top, "i32")
    out.zero("weights", capacity * top)
    out.zero("out", capacity * width)
    for row in range(active):
        for slot, (expert, weight) in enumerate(zip(chosen, weights)):
            out.put("ids", row * top + slot, expert, capacity * top, "i32")
            out.put("weights", row * top + slot, weight, capacity * top)
        out.put("out", row * width + width - 1, value, capacity * width)
    out.end()
    out.scenario(
        name,
        [
            ("count", 3, "i32", 0),
            ("input", capacity * width, "f32", 0.0),
            ("router", experts * width, "f32", 0.0),
            ("bias", experts, "f32", 0.0),
            ("gate", bank, "i8", 0),
            ("up", bank, "i8", 0),
            ("down", bank, "i8", 0),
            ("ids", capacity * top, "i32", -99),
            ("weights", capacity * top, "f32", 99.0),
            ("out", capacity * width, "f32", 99.0),
        ],
        ["ids", "weights", "out"],
        approx={"weights": (1e-6, 1e-5), "out": (2e-4, 3e-3)},
    )


for capacity in (1, 3):
    state(4352, 4224, 8, 2, capacity, False)
    for top in (9, 10, 16):
        state(2048, 512, 32, top, capacity, True)

Path(destination).write_text("".join(out.lines))
