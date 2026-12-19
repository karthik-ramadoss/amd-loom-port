#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent interleaved-row and staged-F32 partial-factor rotary anchors."""

import math
from pathlib import Path
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


ALTERNATE = len(sys.argv) > 2 and sys.argv[2] == "alternate"
GEOMETRY = (32, 512, 40, 64, 80) if ALTERNATE else (40, 256, 32, 64, 64)


def floats(xs):
    return b"".join(struct.pack("<f", x) for x in xs)


text = ["""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @minicpm3.split_latent(%rows:index) launch(%count:buffer,%input:buffer,%latent:buffer,%positional:buffer)
kernel.decl @minicpm3.pad_value(%rows:index) launch(%count:buffer,%input:buffer,%output:buffer)
kernel.decl @minicpm3.compact_value(%rows:index) launch(%count:buffer,%input:buffer,%output:buffer)
kernel.decl @llm.decoder.scale_rows(%rows:index) launch(%width:index,%count_capacity:index,%factor:f32,%count:buffer,%input:buffer,%output:buffer)
kernel.decl @minicpm3.prepare_decode_qk_kv(%heads:index) launch(%layer:index,%heads0:index,%capacity:index,%pool:index,%step:f32,%cache_base:offset,%origin:offset,%map_origin:offset,%epoch:buffer,%count:buffer,%map:buffer,%q:buffer,%kv:buffer,%positional:buffer,%factors:buffer,%query:buffer,%cache:buffer)
kernel.decl @minicpm3.prepare_query(%rows:index) launch(%capacity:index,%step:f32,%origin:offset,%epoch:buffer,%input:buffer,%positional:buffer,%factors:buffer,%output:buffer)
kernel.decl @minicpm3.prepare_key(%rows:index) launch(%capacity:index,%step:f32,%origin:offset,%epoch:buffer,%input:buffer,%positional:buffer,%factors:buffer,%output:buffer)
kernel.decl @minicpm3.prepare_qk_phases(%rows:index) launch(%capacity:index,%step:f32,%origin:offset,%epoch:buffer,%positional:buffer,%factors:buffer,%phases:buffer,%rotated:buffer)
kernel.decl @minicpm3.prepare_padded_qk(%rows:index) launch(%capacity:index,%origin:offset,%epoch:buffer,%query_input:buffer,%key_input:buffer,%phases:buffer,%rotated:buffer,%query:buffer,%key:buffer)
"""]

for key, value in zip(
    (
        "query_heads",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "qk_nope_head_dim",
        "value_head_size",
    ),
    GEOMETRY,
):
    text.append(f"config.def @loom_port.model.{key} = {value} : index\n")


def copy_blob(label, arg, data):
    text.append(f'global.rodata.def @{label}.data = bytes("{data.hex()}")\n')
    return f""" %{arg}_source = global.load @{label}.data : buffer
 %{arg}_origin = index.constant 0 : offset
 %{arg}_src = buffer.view %{arg}_source[%{arg}_origin] : buffer -> view<{len(data)}xi8>
 %{arg}_dst = buffer.view %{arg}[%{arg}_origin] : buffer -> view<{len(data)}xi8>
 %{arg}_zero = index.constant 0 : index
 %{arg}_one = index.constant 1 : index
 %{arg}_bytes = index.constant {len(data)} : index
 scf.for %{arg}_i = [%{arg}_zero to %{arg}_bytes step %{arg}_one] {{
  %{arg}_v = view.load %{arg}_src[%{arg}_i] : view<{len(data)}xi8> -> i8
  view.store %{arg}_v,%{arg}_dst[%{arg}_i] : i8,view<{len(data)}xi8>
 }}
"""


def case(name, inputs, outputs, body, budget=0, tails=None, half_outputs=()):
    init = "".join(
        copy_blob(name + "." + arg, arg, data) for arg, data in inputs.items()
    )
    expected = "".join(
        copy_blob(
            name + "." + arg,
            arg,
            (
                struct.pack(f"<{len(values)}e", *values)
                if arg in half_outputs
                else floats(values)
            ),
        )
        for arg, values in outputs.items()
    )
    signature = ",".join(f"%{arg}:buffer" for arg in [*inputs, *outputs])
    args = ",".join("%" + arg for arg in [*inputs, *outputs])
    types = ",".join("buffer" for _ in [*inputs, *outputs])
    text.append(
        f"""func.def @{name}.init({','.join('%'+a+':buffer' for a in inputs)}) {{
{init} func.return
}}
func.def @{name}.expected({signature}) {{
{expected} func.return
}}
command.def @{name}.actual() launch({signature}) {{
{body} command.return
}}
check.scenario @{name}.case {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
"""
    )
    tensor_types = []
    for arg, data in inputs.items():
        size = len(data)
        text.append(
            f"""  %{arg}_owner = check.generate.fill value(83) : tensor<{size+32}xi8>
  %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{size+32}xi8> -> tensor<{size}xi8>
"""
        )
        tensor_types.append(f"tensor<{size}xi8>")
    text.append(
        f"  check.generate<@{name}.init>("
        + ",".join("%" + a for a in inputs)
        + ") : ("
        + ",".join(tensor_types)
        + ") -> ()\n"
    )
    for arg, values in outputs.items():
        n = len(values)
        dtype, size = ("f16", 2) if arg in half_outputs else ("f32", 4)
        guard = 16 // size
        text.append(
            f"""  %{arg}_owner = check.generate.fill value(-99.0) : tensor<{n + 2 * guard}x{dtype}>
  %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{n + 2 * guard}x{dtype}> -> tensor<{n}x{dtype}>
  %{arg}_prefix = check.tensor.view %{arg}_owner offset(0) : tensor<{n + 2 * guard}x{dtype}> -> tensor<{guard}x{dtype}>
  %{arg}_suffix = check.tensor.view %{arg}_owner offset({(n + guard) * size}) : tensor<{n + 2 * guard}x{dtype}> -> tensor<{guard}x{dtype}>
"""
        )
        tensor_types.append(f"tensor<{n}x{dtype}>")
    if tails:
        for ident, (arg, at, n) in enumerate(tails):
            text.append(
                f"  %tail{ident} = check.tensor.view %{arg} offset({at*4}) : tensor<{len(outputs[arg])}xf32> -> tensor<{n}xf32>\n"
            )
    text.append(
        f"  check.compare<@{name}.actual,@{name}.expected>({args}) : ("
        + ",".join(tensor_types)
        + ") -> () {\n"
    )
    for arg, data in inputs.items():
        text.append(
            f"   check.expect.bitwise actual(%{arg}_owner) expected(%{arg}_owner) : tensor<{len(data)+32}xi8>\n"
        )
    for arg, values in outputs.items():
        n = len(values)
        dtype, guard = ("f16", 8) if arg in half_outputs else ("f32", 4)
        if budget and arg not in half_outputs:
            text.append(
                f"   check.expect.approximate actual(%{arg}) expected(%{arg}) atol({budget:.17e}) rtol(0.0) nan(same) : tensor<{n}xf32>,tensor<{n}xf32>\n"
            )
        else:
            text.append(
                f"   check.expect.bitwise actual(%{arg}) expected(%{arg}) : tensor<{n}x{dtype}>\n"
            )
        for edge in ["prefix", "suffix"]:
            text.append(
                f"   check.expect.bitwise actual(%{arg}_{edge}) expected(%{arg}_{edge}) : tensor<{guard}x{dtype}>\n"
            )
    if tails:
        for ident, (_, _, n) in enumerate(tails):
            text.append(
                f"   check.expect.bitwise actual(%tail{ident}) expected(%tail{ident}) : tensor<{n}xf32>\n"
            )
    text.append("  }\n }\n check.return\n}\n")


# Curation of the existing Phi3 guarded check fixture builder above; all
# MiniCPM3 inputs and expected indexing/equations below are independent.
for rows, active, alternate in [
    (1, 1, False),
    (3, 2, False),
    (3, 0, False),
    (3, 4, False),
    (3, 2, True),
]:
    if alternate != ALTERNATE:
        continue
    heads, rank, rope, nonrot, value = GEOMETRY
    suffix = "_alternate" if alternate else ""
    latent_stride = rank + rope
    kv_stride = nonrot + value
    kv_width = heads * kv_stride
    padded_width = heads * 128
    live = active if 0 < active <= rows else 0
    raw = [
        f32((row * 300 + i - 149) / 64) if row < live else math.nan
        for row in range(rows)
        for i in range(latent_stride)
    ]
    latent = [
        raw[row * latent_stride + i] if row < live else 0.0
        for row in range(rows)
        for i in range(rank)
    ]
    positional = [
        raw[row * latent_stride + rank + i] if row < live else 0.0
        for row in range(rows)
        for i in range(rope)
    ]
    case(
        f"split_r{rows}_n{active}{suffix}",
        dict(input=floats(raw), count=struct.pack("<3i", active, 0, 0)),
        dict(latent=latent, positional=positional),
        f""" %rows = index.constant {rows} : index
 kernel.launch @minicpm3.split_latent[%rows](%count,%input,%latent,%positional) : [index](buffer,buffer,buffer,buffer)
""",
    )
    kv = [
        f32(((head * 11 + row * 3 + i) % 37 - 18) / 8) if row < live else math.nan
        for row in range(rows)
        for head in range(heads)
        for i in range(kv_stride)
    ]
    padded = [
        (
            kv[row * kv_width + head * kv_stride + nonrot + i]
            if row < live and i < value
            else 0.0
        )
        for row in range(rows)
        for head in range(heads)
        for i in range(128)
    ]
    case(
        f"value_r{rows}_n{active}{suffix}",
        dict(input=floats(kv), count=struct.pack("<3i", active, 0, 0)),
        dict(output=padded),
        f""" %rows = index.constant {rows} : index
 kernel.launch @minicpm3.pad_value[%rows](%count,%input,%output) : [index](buffer,buffer,buffer)
""",
    )
    compact = [
        padded[row * padded_width + head * 128 + i] if row < live else 0.0
        for row in range(rows)
        for head in range(heads)
        for i in range(value)
    ]
    case(
        f"compact_r{rows}_n{active}{suffix}",
        dict(input=floats(padded), count=struct.pack("<3i", active, 0, 0)),
        dict(output=compact),
        f""" %rows = index.constant {rows} : index
 kernel.launch @minicpm3.compact_value[%rows](%count,%input,%output) : [index](buffer,buffer,buffer)
""",
    )
    if alternate:
        continue
    for scale in [12.0, 0.17780017852783203, 0.10000000149011612]:
        scaled = [
            f32(v * scale) if row < live else 0.0
            for row in range(rows)
            for v in latent[row * 256 : (row + 1) * 256]
        ]
        case(
            f"scale_r{rows}_n{active}_s{int(scale*1000)}",
            dict(input=floats(latent), count=struct.pack("<3i", active, 0, 0)),
            dict(output=scaled),
            f""" %rows = index.constant {rows} : index
 %width = index.constant 256 : index
 %factor = scalar.constant {scale:.17e} : f32
 kernel.launch @llm.decoder.scale_rows[%rows](%width,%rows,%factor,%count,%input,%output) : [index](index,index,f32,buffer,buffer,buffer)
""",
        )

for kind in ["query", "key"]:
    for rows, active, base, alternate in [
        (1, 1, 0, False),
        (3, 2, 7, False),
        (1, 1, 4095, False),
        (1, 1, 32767, False),
        (3, 3, 32767, False),
        (3, 0, 0, False),
        (3, 4, 0, False),
        (3, 2, 7, True),
    ]:
        if alternate != ALTERNATE:
            continue
        heads, _, rope, nonrot, value = GEOMETRY
        half = rope // 2
        step = f32(-2 * math.log(10000) / rope)
        factors = [f32(1.0 + i / 8) for i in range(half)]
        stride = nonrot + (rope if kind == "query" else value)
        width = heads * stride
        suffix = "_alternate" if alternate else ""
        live = active if 0 < active <= rows else 0
        raw = [
            f32(((i * 7 + row * 3) % 31 - 15) / 8) if row < live else math.nan
            for row in range(rows)
            for i in range(width)
        ]
        pos = [
            f32(((i * 3 + row * 5) % 19 - 9) / 8) if row < live else math.nan
            for row in range(rows)
            for i in range(rope)
        ]
        out = []
        tails = []
        for row in range(rows):
            for head in range(heads):
                v = [0.0] * 128
                if row < live and base + row < 32768:
                    v[:nonrot] = raw[
                        row * width
                        + head * stride : row * width
                        + head * stride
                        + nonrot
                    ]
                    p = (
                        raw[
                            row * width
                            + head * stride
                            + nonrot : row * width
                            + (head + 1) * stride
                        ]
                        if kind == "query"
                        else pos[row * rope : (row + 1) * rope]
                    )
                    for j in range(half):
                        freq = f32(math.exp(f32(j * step)))
                        angle = f32(f32((base + row) * freq) / factors[j])
                        co, si = math.cos(angle), math.sin(angle)
                        v[nonrot + j] = f32(p[j] * co - p[j + half] * si)
                        v[nonrot + half + j] = f32(p[j + half] * co + p[j] * si)
                tails.append(("output", len(out) + nonrot + rope, 128 - nonrot - rope))
                out += v
        name = f"rope_{kind}_r{rows}_n{active}_p{base}{suffix}"
        inputs = dict(
            input=floats(raw),
            positional=floats(pos),
            factors=floats(factors),
            epoch=bytes([71]) * 20 + struct.pack("<5i", active, base, 0, 0, 0),
        )
        geometry = f""" %rows = index.constant {rows} : index
 %capacity = index.constant 32768 : index
 %origin = index.constant 20 : offset
 %step = scalar.constant {step:.17e} : f32
"""
        case(
            name,
            inputs,
            dict(output=out),
            geometry
            + f""" kernel.launch @minicpm3.prepare_{kind}[%rows](%capacity,%step,%origin,%epoch,%input,%positional,%factors,%output) : [index](index,f32,offset,buffer,buffer,buffer,buffer,buffer)
""",
            budget=2e-5,
            tails=tails,
        )
        other_stride = nonrot + (value if kind == "query" else rope)
        query_input, key_input = (
            ("%input", "%other_input")
            if kind == "query"
            else ("%other_input", "%input")
        )
        query_output, key_output = (
            ("%output", "%other_output")
            if kind == "query"
            else ("%other_output", "%output")
        )
        case(
            "shared_" + name,
            {**inputs, "other_input": bytes(rows * heads * other_stride * 4)},
            dict(output=out),
            geometry + f""" %phase_bytes = index.constant {rows * rope * 4} : offset
 %other_bytes = index.constant {rows * heads * 128 * 4} : offset
 %phases = buffer.alloca<global> align(256) %phase_bytes : buffer
 %rotated = buffer.alloca<global> align(256) %phase_bytes : buffer
 %other_output = buffer.alloca<global> align(256) %other_bytes : buffer
 kernel.launch @minicpm3.prepare_qk_phases[%rows](%capacity,%step,%origin,%epoch,%positional,%factors,%phases,%rotated) : [index](index,f32,offset,buffer,buffer,buffer,buffer,buffer)
 kernel.launch @minicpm3.prepare_padded_qk[%rows](%capacity,%origin,%epoch,{query_input},{key_input},%phases,%rotated,{query_output},{key_output}) : [index](index,offset,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
""",
            budget=2e-5,
            tails=tails,
        )

# Head consumes a one-row normalized result while original count can be >1.
case(
    "head_scale_count",
    dict(input=floats([1.25] * 256), count=struct.pack("<3i", 3, 0, 0)),
    dict(output=[f32(1.25 * f32(0.1))] * 256),
    """ %rows = index.constant 1 : index
 %capacity = index.constant 3 : index
 %width = index.constant 256 : index
 %factor = scalar.constant 0.10000000149011612 : f32
 kernel.launch @llm.decoder.scale_rows[%rows](%width,%capacity,%factor,%count,%input,%output) : [index](index,index,f32,buffer,buffer,buffer)
""",
)
if not ALTERNATE:
    heads, _, rope, nonrot, values = GEOMETRY
    prefix = [i / 64 for i in range(nonrot)]
    # At position zero the exact NeoX result is the input, so cache half words
    # and the untouched context row can be checked bitwise.
    qpos = [-i / 256 for i in range(rope)]
    kpos = [i / 512 for i in range(rope)]
    v = [(i + 3) / 128 for i in range(values)]
    case(
        "decode_fused_qk_cache",
        dict(
            q=floats((prefix + qpos) * heads),
            kv=floats((prefix + v) * heads),
            pos=floats(kpos),
            factors=floats([2] * (rope // 2)),
            count=struct.pack("<3i", 1, 0, 0),
            epoch=struct.pack("<5i", 1, 0, 0, 0, 0),
            mapping=struct.pack("<i", -1),
        ),
        dict(
            query=(prefix + qpos + [0.0] * (128 - nonrot - rope)) * heads,
            cache=(prefix + kpos + [0.0] * (128 - nonrot - rope)) * heads
            + [-99.0] * (heads * 128)
            + (v + [0.0] * (128 - values)) * heads
            + [-99.0] * (heads * 128),
        ),
        f""" %one = index.constant 1 : index
 %two = index.constant 2 : index
 %zero = index.constant 0 : index
 %offset = index.constant 0 : offset
 %heads = index.constant {heads} : index
 %step = scalar.constant -0.2 : f32
 kernel.launch @minicpm3.prepare_decode_qk_kv[%heads](%zero,%heads,%two,%zero,%step,%offset,%offset,%offset,%epoch,%count,%mapping,%q,%kv,%pos,%factors,%query,%cache) : [index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
""",
        budget=1e-6,
        half_outputs=("cache",),
    )
Path(sys.argv[1]).write_text("".join(text))
