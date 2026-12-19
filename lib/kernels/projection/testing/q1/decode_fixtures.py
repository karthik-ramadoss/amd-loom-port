#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar RMSNorm, Q8_1 quantization and signed Q1_0 dots."""

import math
from pathlib import Path
import struct
import sys

from contraction_fixtures import f32, half

EPSILON = 0.00001


def reference(width, q, kv, active, add):
    residual = [((i * 9 % 41) - 20) / 16 for i in range(width)]
    delta = [((i * 5 % 17) - 8) / 32 for i in range(width)]
    gamma = [0.75 + (i % 11) / 16 + (i % 31) / 4096 for i in range(width)]
    result = [x + d if add and active else x for x, d in zip(residual, delta)]
    inverse = f32(1 / math.sqrt(math.fsum(x * x for x in result) / width + EPSILON))
    normalized = [f32(f32(x * inverse) * g) for x, g in zip(result, gamma)]
    quantized = []
    for start in range(0, width, 32):
        group = normalized[start : start + 32]
        scale = f32(max(map(abs, group)) / 127)
        multiplier = f32(1 / scale)
        for x in group:
            value = f32(x * multiplier)
            code = int(math.copysign(math.floor(abs(value) + 0.5), value))
            quantized.append(half(scale) * code if active else 0.0)

    def floats(values):
        return struct.pack(f"<{len(values)}f", *values)

    wires = {
        "residual": ("f32", floats(residual)),
        "delta": ("f32", floats(delta)),
        "gamma": ("f32", floats(gamma)),
        "after": ("f32", floats(result)),
    }
    for role, columns in enumerate((q, kv, kv)):
        weights = bytearray()
        dots = []
        for row in range(columns):
            products = []
            for start in range(0, width, 128):
                scale = ((start // 128 + row + role) % 5 + 1) / 16
                signs = [
                    1 if (i * 7 + start + row * 3 + role * 11) % 19 < 9 else -1
                    for i in range(128)
                ]
                weights += struct.pack("<e", scale)
                weights += bytes(
                    sum((signs[i + bit] > 0) << bit for bit in range(8))
                    for i in range(0, 128, 8)
                )
                products += [
                    sign * scale * x for sign, x in zip(signs, quantized[start:])
                ]
            dots.append(math.fsum(products))
        wires[f"w{role}"] = ("i8", weights)
        wires[f"y{role}"] = ("f32", floats(dots))
    return wires


def emit(width, q, kv, active, add):
    name = f"q1_decode_k{width}_q{q}_kv{kv}_active{int(active)}_add{int(add)}"
    wires = reference(width, q, kv, active, add)
    args = ["residual", "delta", "gamma", "w0", "w1", "w2", "y0", "y1", "y2"]
    inputs = args[:6]
    launch_args = ",".join(f"%{key}:buffer" for key in args)
    text = []
    types = {}
    for key, (dtype, wire) in wires.items():
        size = len(wire) // (4 if dtype == "f32" else 1)
        types[key] = f"{size}x{dtype}"
        text.append(f'global.rodata.def @{name}.{key} = bytes("{wire.hex()}")')
        text.append(f"""func.def @{name}.copy_{key}(%target:buffer) {{
  %input = global.load @{name}.{key} : buffer
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %size = index.constant {size} : index
  %src = buffer.view %input[%origin] : buffer -> view<{types[key]}>
  %dst = buffer.view %target[%origin] : buffer -> view<{types[key]}>
  scf.for %j = [%zero to %size step %one] {{
    %value = view.load %src[%j] : view<{types[key]}> -> {dtype}
    view.store %value,%dst[%j] : {dtype},view<{types[key]}>
  }}
  func.return
}}""")

    norm = (
        "kernel.launch @llm.rmsnorm.post_add_canonical_q8[%K](%K,%eps,%count,%delta,%residual,%gamma,%packed) : [index](index,f32,buffer,buffer,buffer,buffer,buffer)"
        if add
        else "kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_singleton[%K](%K,%eps,%count,%residual,%gamma,%packed) : [index](index,f32,buffer,buffer,buffer,buffer)"
    )
    text.append(f"""command.def @{name}.actual() launch({launch_args},%count:buffer) {{
  %K = index.constant {width} : index
  %Q = index.constant {q} : index
  %KV = index.constant {kv} : index
  %eps = scalar.constant {EPSILON} : f32
  %packet_bytes = index.constant {width // 128 * 144} : offset
  %packed = buffer.alloca<global> align(256) %packet_bytes : buffer
  {norm}
  kernel.launch @llm.projection.q1_0_qkv_decode[%K,%Q,%KV](%K,%Q,%KV,%packed,%w0,%w1,%w2,%y0,%y1,%y2) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
  command.return
}}
func.def @{name}.expected({launch_args},%count:buffer) {{
  func.call @{name}.copy_after(%residual) : (buffer)
  func.call @{name}.copy_y0(%y0) : (buffer)
  func.call @{name}.copy_y1(%y1) : (buffer)
  func.call @{name}.copy_y2(%y2) : (buffer)
  func.return
}}""")
    text.append(f"""check.scenario @{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{""")
    guards = []
    for key in args:
        size, dtype = types[key].split("x")
        byte_width = 4 if dtype == "f32" else 1
        guard = 16 // byte_width
        owner = f"tensor<{int(size) + 2 * guard}x{dtype}>"
        tensor = f"tensor<{types[key]}>"
        poison = "-999.0" if dtype == "f32" else "83"
        text.append(f"    %{key}_owner = check.generate.fill value({poison}) : {owner}")
        text.append(
            f"    %{key} = check.tensor.view %{key}_owner offset(16) : {owner} -> {tensor}"
        )
        if key in inputs:
            text.append(
                f"    check.generate<@{name}.copy_{key}>(%{key}) : ({tensor}) -> ()"
            )
        if key in inputs[1:]:
            guards.append(
                f"check.expect.bitwise actual(%{key}_owner) expected(%{key}_owner) : {owner}"
            )
        else:
            for label, offset in (
                ("before", 0),
                ("after", 16 + int(size) * byte_width),
            ):
                view = f"%{key}_{label}"
                gt = f"tensor<{guard}x{dtype}>"
                text.append(
                    f"    {view} = check.tensor.view %{key}_owner offset({offset}) : {owner} -> {gt}"
                )
                guards.append(
                    f"check.expect.bitwise actual({view}) expected({view}) : {gt}"
                )
    text.append(
        f"    %count = check.generate.fill value({int(active)}) : tensor<3xi32>"
    )
    names = ",".join(f"%{key}" for key in args) + ",%count"
    tensors = ",".join(f"tensor<{types[key]}>" for key in args) + ",tensor<3xi32>"
    text.append(
        f"    check.compare<@{name}.actual,@{name}.expected>({names}) : ({tensors}) -> () {{"
    )
    text.extend(f"      {guard}" for guard in guards)
    text.append(
        f"      check.expect.bitwise actual(%residual) expected(%residual) : tensor<{width}xf32>"
    )
    for key in args[-3:]:
        t = f"tensor<{types[key]}>"
        expect = (
            f"check.expect.approximate actual(%{key}) expected(%{key}) atol(0.0001) rtol(0.0) nan(same) : {t},{t}"
            if active
            else f"check.expect.bitwise actual(%{key}) expected(%{key}) : {t}"
        )
        text.append(f"      {expect}")
    text += ["    }", "  }", "  check.return", "}"]
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    header = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.rmsnorm.pack_canonical_q8_1_x4_singleton(%width:index) launch(%K:index,%eps:f32,%count:buffer,%residual:buffer,%gamma:buffer,%packed:buffer)
kernel.decl @llm.rmsnorm.post_add_canonical_q8(%width:index) launch(%K:index,%eps:f32,%count:buffer,%delta:buffer,%residual:buffer,%gamma:buffer,%packed:buffer)
kernel.decl @llm.projection.q1_0_qkv_decode(%width:index,%q:index,%kv:index) launch(%K:index,%Q:index,%KV:index,%packed:buffer,%qw:buffer,%kw:buffer,%vw:buffer,%query:buffer,%key:buffer,%value:buffer)
"""
    cases = [
        (384, 1025, 4, True, False),
        (128, 1028, 1027, True, False),
        (1152, 4, 7, True, True),
        (2048, 17, 9, True, False),
        (512, 13, 6, False, True),
        (128, 5, 5, False, False),
    ]
    Path(sys.argv[1]).write_text(header + "".join(emit(*case) for case in cases))
