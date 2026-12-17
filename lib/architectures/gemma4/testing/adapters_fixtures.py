#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse full-extent independent physical-layout and F32 tail witnesses.

Fixed before device: atol1e-4+rtol5e-4. Scalar logical decode uses the maintained
independent GGML fixture decoder; no production import or device-derived values.
"""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


h = load(sys.argv[1], "gemma4_independent_fixtures")
raw = load(sys.argv[2], "gemma4_blob_helpers")
F = h.F
out = h.Emit(hidden=704, experts=128, model_width=2816, fanout=8)
pack = lambda values: struct.pack("<" + str(len(values)) + "f", *values)
selected = [0, 127, 1, 126, 63, 64, 0, 127]
declared = set()


def declare(source):
    name = source.split("(", 1)[0]
    if name not in declared:
        declared.add(name)
        out.add(source)


def q5_1_packet(expert, channel, block):
    scale = (1 + (expert + channel) % 2) / 64
    minimum = -(1 + block % 3) / 16
    high_bits = 0x91A2B3C4 ^ ((expert & 1) * 0xFFFFFFFF)
    payload = bytes((19 * i + 29 * block + channel) % 256 for i in range(16))
    return struct.pack("<eeI", scale, minimum, high_bits) + payload


def emit(kind, tag, c, active):
    expert = kind != "dense"
    gate = kind == "gate"
    K = 2816 if gate else 704 if expert else 2112
    N = 704 if gate else 2816
    A = c * 8 if expert else c
    experts = 128 if expert else 1
    bv, bb = (32, 24) if tag == 7 else h.BLOCKS[tag]
    rb = K // bv * bb
    stride = rb * N * (2 if gate else 1)
    extent = stride * experts
    ids = (selected * c) if expert else []
    inputs = [
        F((((i * 7 + r * 11) % 31) - 15) / 512)
        for r in range(c if gate else A)
        for i in range(K)
    ]
    patches = []
    expected = [0.0] * (A * N)
    witness_channels = [0, N // 2, N - 1]
    used = set(ids) if expert else {0}
    rows = {}
    for e in sorted(used):
        for ch in witness_channels:
            for up in ([False, True] if gate else [False]):
                wire = b"".join(
                    (
                        q5_1_packet(e, ch, b)
                        if tag == 7
                        else h.packet(tag, e, ch, b, up=up, down=not gate)
                    )
                    for b in range(K // bv)
                )
                offset = e * stride + (ch + (N if up else 0)) * rb
                patches.append((offset, wire))
                values = []
                for i in range(K):
                    block = wire[(i // bv) * bb : (i // bv + 1) * bb]
                    if tag == 7:
                        lane = i % bv
                        d, minimum, high = struct.unpack_from("<eeI", block)
                        payload = block[8 + lane % 16]
                        q = ((payload >> (4 * (lane // 16))) & 15) | (
                            (high >> lane) & 1
                        ) * 16
                        m = -minimum
                    else:
                        q, d, m = h.decode(block, tag, i % bv)
                    values.append(F(F(q * d) - m))
                rows[e, ch, up] = values
    for a in range(A):
        token = a // 8 if expert else a
        if not 0 <= active <= c or token >= active:
            continue
        e = ids[a] if expert else 0
        xr = a // 8 if gate else a
        x = inputs[xr * K : (xr + 1) * K]
        for ch in witness_channels:
            g = F(math.fsum(v * w for v, w in zip(x, rows[e, ch, False])))
            if gate:
                u = F(math.fsum(v * w for v, w in zip(x, rows[e, ch, True])))
                g = F(
                    F(
                        0.5
                        * g
                        * (
                            1
                            + math.tanh(
                                math.sqrt(2 / math.pi) * (g + 0.044715 * g * g * g)
                            )
                        )
                    )
                    * u
                )
            expected[a * N + ch] = g
    suffix = "negative" if active < 0 else str(active)
    name = f"gemma4_{kind}_q{tag}_c{c}_a{suffix}"
    args = ["count", "input", "weight"] + (["ids"] if expert else []) + ["output"]
    raw.blob_initializer(out, name + ".load_weight", patches)
    raw.blob_initializer(out, name + ".load_input", [(0, pack(inputs))])
    raw.blob_initializer(out, name + ".load_expected", [(0, pack(expected))])
    if expert:
        raw.blob_initializer(
            out, name + ".load_ids", [(0, struct.pack("<" + str(A) + "i", *ids))]
        )
    out.func(name + ".init", args)
    h.count_init(out, active)
    for arg in ["weight", "input"] + (["ids"] if expert else []):
        out.add(f"  func.call @{name}.load_{arg}(%{arg}) : (buffer)")
    out.end()
    out.func(name + ".expected", args)
    out.add(f"  func.call @{name}.load_expected(%output) : (buffer)")
    out.end()
    if tag in (7, 13):
        symbol = "gemma4_expert_geglu_small" if gate else "gemma4_expert_down_q5_small"
        extra = "%up:buffer," if gate else ""
        declare(
            f"kernel.decl @{symbol}(%codec:index,%N:index,%A:index,%min:index,%control:view<3xi32>) "
            f"launch(%tag:index,%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%weight:buffer,{extra}%output:buffer)"
        )
        duplicate_weight = "%weight," if gate else ""
        duplicate_type = "buffer," if gate else ""
        call = f"""%tag = index.constant {tag} : index
 %minimum = index.constant 0 : index
 %zero = index.constant 0 : offset
 %control = buffer.view %count[%zero] : buffer -> view<3xi32>
 kernel.launch @{symbol}[%tag,%n,%a,%minimum,%control](%tag,%n,%a,%count,%ids,%input,%weight,{duplicate_weight}%output) : [index,index,index,index,view<3xi32>](index,index,index,buffer,buffer,buffer,buffer,{duplicate_type}buffer)"""
    elif gate:
        symbol = "gemma4_expert_geglu"
        declare(
            f"kernel.decl @{symbol}(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%gate:buffer,%up:buffer,%output:buffer)"
        )
        call = f"kernel.launch @{symbol}[%n,%a](%n,%a,%count,%ids,%input,%weight,%weight,%output):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer)"
    else:
        symbol = (
            "gemma4_"
            + ("expert" if expert else "dense")
            + "_down_"
            + ("q8_0" if tag == 8 else "q5_0")
        )
        declare(
            f"kernel.decl @{symbol}(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,"
            + ("%ids:buffer," if expert else "")
            + "%input:buffer,%weight:buffer,%output:buffer)"
        )
        call = (
            f"kernel.launch @{symbol}[%n,%a](%n,%a,%count,"
            + ("%ids," if expert else "")
            + "%input,%weight,%output):[index,index](index,index,buffer,"
            + ("buffer," if expert else "")
            + "buffer,buffer,buffer)"
        )
    out.command(
        name + ".actual",
        args,
        f" %n=index.constant {N}:index\n %a=index.constant {A}:index\n " + call,
    )
    tensors = (
        [
            ("count", 3, "i32", 0),
            ("input", len(inputs), "f32", 0.0),
            ("weight", extent, "i8", 0),
        ]
        + ([("ids", A, "i32", 0)] if expert else [])
        + [("output", A * N, "f32", -99.0)]
    )
    out.scenario(name, tensors, ["output"], approx={"output": (1e-4, 5e-4)})


for kind, tag in [
    ("gate", 12),
    ("gate", 13),
    ("expert", 8),
    ("expert", 6),
    ("expert", 7),
    ("dense", 8),
    ("dense", 6),
]:
    for active in [0, 1, 2, 3, -1]:
        emit(kind, tag, 2, active)
# Configuration epsilon must reach expert/router normalization as well as
# attention/dense normalization. The second value makes a hardcoded 1e-6 fail.
declare(
    "kernel.decl @gemma4_moe_inputs(%C:index) launch(%C0:index,%epsilon:f32,%count:buffer,%input:buffer,%pre:buffer,%router_scale:buffer,%h2:buffer,%hr:buffer)"
)
for epsilon in [F(1e-6), F(0.25)]:
    for active in [0, 1, 2]:
        c, width = 2, 2816
        x = [
            F(((i * 7 + row * 3) % 31 - 15) / 1024)
            for row in range(c)
            for i in range(width)
        ]
        pre = [F(1 + (i % 7) / 16) for i in range(width)]
        router = [F((1 + i % 5) / 8) for i in range(width)]
        h2, hr = [0.0] * len(x), [0.0] * len(x)
        for row in range(active):
            values = x[row * width : (row + 1) * width]
            mean = F(math.fsum(F(v * v) for v in values) / width)
            inverse = F(1 / math.sqrt(F(mean + epsilon)))
            for i, value in enumerate(values):
                normalized = F(value * inverse)
                h2[row * width + i] = F(normalized * pre[i])
                hr[row * width + i] = F(
                    F(normalized * F(1 / math.sqrt(width))) * router[i]
                )
        name = f"gemma4_input_epsilon_{struct.pack('<f', epsilon).hex()}_active{active}"
        args = ["count", "input", "pre", "router_scale", "h2", "hr"]
        for arg, values in [
            ("input", x),
            ("pre", pre),
            ("router_scale", router),
            ("h2", h2),
            ("hr", hr),
        ]:
            raw.blob_initializer(out, name + ".load_" + arg, [(0, pack(values))])
        out.func(name + ".init", args)
        h.count_init(out, active)
        for arg in ["input", "pre", "router_scale"]:
            out.add(f" func.call @{name}.load_{arg}(%{arg}) : (buffer)")
        out.end()
        out.func(name + ".expected", args)
        for arg in ["h2", "hr"]:
            out.add(f" func.call @{name}.load_{arg}(%{arg}) : (buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f""" %c = index.constant 2 : index
 %epsilon = scalar.constant {epsilon:.17e} : f32
 kernel.launch @gemma4_moe_inputs[%c](%c,%epsilon,%count,%input,%pre,%router_scale,%h2,%hr):[index](index,f32,buffer,buffer,buffer,buffer,buffer,buffer)
""",
        )
        out.scenario(
            name,
            [
                ("count", 3, "i32", 0),
                ("input", len(x), "f32", 0.0),
                ("pre", width, "f32", 0.0),
                ("router_scale", width, "f32", 0.0),
                ("h2", len(x), "f32", -99.0),
                ("hr", len(x), "f32", -99.0),
            ],
            ["h2", "hr"],
            approx={"h2": (1e-4, 5e-4), "hr": (1e-4, 5e-4)},
        )

Path(sys.argv[3]).write_text("".join(out.lines))
