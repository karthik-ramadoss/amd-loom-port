#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent F64 reference for the routed and shared Q8_0 bucket kernels."""

import math
from pathlib import Path
import struct
import sys

helper = next(
    Path(arg)
    for arg in sys.argv[1:-1]
    if Path(arg).name == "preparation_subjects_fixtures.py"
)
sys.path.insert(0, str(helper.parent))
from preparation_subjects_fixtures import bytes_of, scenario

HIDDEN, WIDTH, EXPERTS, TOP = 96, 64, 4, 2

DECLARATION = f"""config.def @llm.experts.bf16.hidden_size = {HIDDEN} : index
config.def @llm.experts.bf16.expert_width = {WIDTH} : index
config.def @llm.experts.bf16.expert_count = {EXPERTS} : index
config.def @llm.experts.bf16.active_experts = {TOP} : index

template.decl @llm.platform.experts.bucket_q8(%capacity: index, %rows: index, %gated: i1, %shared: i1, %occupied: view<1xi32>, %minimum: index, %count: view<3xi32>, %map: buffer, %tiles: buffer, %input: buffer, %gate: buffer, %up: buffer, %output: buffer)
"""


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def bank(k, n, experts, role):
    wire = bytearray()
    columns = []
    for output in range(experts * n):
        coefficients = []
        for block in range(k // 32):
            scale = (0.0, -3 / 1024, 5 / 2048, 1 / 256)[(output + block + role) % 4]
            codes = [
                (37 * i + 13 * output + 19 * block + 31 * role) % 256 - 128
                for i in range(32)
            ]
            wire.extend(struct.pack("<e32b", scale, *codes))
            # The native path rounds each scaled coefficient to F16.
            coefficients.extend(
                struct.unpack("<e", struct.pack("<e", scale * code))[0]
                for code in codes
            )
        columns.append(coefficients)
    return bytes(wire), columns


def witness(gated, shared):
    name = f"q8_bucket_{'gate' if gated else 'down'}_{'shared' if shared else 'routed'}"
    capacity, active = 32, 17 if shared else 31
    k, n = (HIDDEN, WIDTH) if gated else (WIDTH, HIDDEN)
    fanout = 1 if shared else TOP
    assignments = capacity * fanout
    input_rows = capacity if gated else assignments
    experts = 1 if shared else EXPERTS
    source = [
        [((r * 3 + d * 7) % 23 - 11) / 64 for d in range(k)] for r in range(input_rows)
    ]
    gate, gate_values = bank(k, n, experts, 0)
    up, up_values = bank(k, n, experts, 1) if gated else (b"\0", [])
    active_ids = [
        0 if shared or a % TOP == 0 else 1 + (a // TOP) % (EXPERTS - 1)
        for a in range(active * fanout)
    ]
    mapping, tiles = [], []
    if shared:
        rows = capacity
        mapping, tiles = [-1], [-1]
    else:
        for expert in range(experts):
            members = [a for a, e in enumerate(active_ids) if e == expert]
            mapping.extend(members + [-1] * (-len(members) % 16))
            tiles.extend([expert] * ((len(members) + 15) // 16))
        # An invalid tile must leave the destination untouched.
        mapping.extend([-1] * 16)
        tiles.append(-1)
        rows = len(mapping)
    reference = [bf16(-13.0)] * (assignments * n)
    for a, expert in enumerate(active_ids):
        values = source[a // fanout if gated else a]
        for col in range(n):
            g = math.fsum(x * y for x, y in zip(values, gate_values[expert * n + col]))
            if gated:
                u = math.fsum(
                    x * y for x, y in zip(values, up_values[expert * n + col])
                )
                g = g / (1.0 + math.exp(-g)) * u
            reference[a * n + col] = bf16(g)
    buffers = [
        ("count", "i32", 3, active),
        ("used", "i32", 1, rows),
        ("map", "i32", len(mapping), -1),
        ("tiles", "i32", len(tiles), -1),
        ("input", "f16", input_rows * k, 0.0),
        ("gate", "i8", len(gate), 0),
        ("up", "i8", len(up), 0),
        ("output", "f16", assignments * n, -13.0),
    ]
    inputs = {
        "map": bytes_of(mapping, "i"),
        "tiles": bytes_of(tiles, "i"),
        "input": bytes_of([bf16(x) for r in source for x in r], "H"),
        "gate": gate,
        "up": up,
    }
    command = f"""  %c = index.constant {capacity} : index
  %rows = index.constant {rows} : index
  %minimum = index.constant 16 : index
  %origin = index.constant 0 : offset
  %gated = scalar.constant {str(gated).lower()} : i1
  %shared = scalar.constant {str(shared).lower()} : i1
  %cv = buffer.view %count[%origin] : buffer -> view<3xi32>
  %ov = buffer.view %used[%origin] : buffer -> view<1xi32>
  template.apply<@llm.platform.experts.bucket_q8>(%c,%rows,%gated,%shared,%ov,%minimum,%cv,%map,%tiles,%input,%gate,%up,%output) : (index,index,i1,i1,view<1xi32>,index,view<3xi32>,buffer,buffer,buffer,buffer,buffer,buffer)
"""
    return (
        scenario(
            name,
            buffers,
            inputs,
            {"output": bytes_of(reference, "H")},
            command,
            approximate=("output",),
            tolerances={"output": (0.00001, 0.008)},
        )
        .replace("xf16", "xbf16")
        .replace(": f16", ": bf16")
    )


Path(sys.argv[-1]).write_text(
    DECLARATION
    + "".join(
        witness(gated, shared) for gated in (True, False) for shared in (False, True)
    )
)
