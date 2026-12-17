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


def floats(xs):
    return b"".join(struct.pack("<f", x) for x in xs)


text = ["""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @loom_port.phi3.validate_chunk(%rows:index,%capacity:index) launch(%rows:index,%capacity:index,%origin:offset,%count:buffer,%epoch:buffer,%checked_count:buffer,%checked_epoch:buffer)
kernel.decl @llm.projection.split_gate_up(%rows:index,%width:index) launch(%rows:index,%width:index,%count:buffer,%fused:buffer,%gate:buffer,%up:buffer)
kernel.decl @llm.attention.prepare_qk_factored_width(%rows:index,%heads:index) launch(%h:index,%r:index,%factored:i1,%capacity:index,%step:f32,%amplitude:f32,%origin:offset,%epoch:buffer,%projection:buffer,%factors:buffer,%output:buffer)
"""]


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


def case(name, inputs, outputs, body, budget=0, tails=None):
    init = "".join(
        copy_blob(name + "." + arg, arg, data) for arg, data in inputs.items()
    )
    expected = "".join(
        copy_blob(name + "." + arg, arg, floats(values))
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
        text.append(
            f"""  %{arg}_owner = check.generate.fill value(-99.0) : tensor<{n+8}xf32>
  %{arg} = check.tensor.view %{arg}_owner offset(16) : tensor<{n+8}xf32> -> tensor<{n}xf32>
  %{arg}_prefix = check.tensor.view %{arg}_owner offset(0) : tensor<{n+8}xf32> -> tensor<4xf32>
  %{arg}_suffix = check.tensor.view %{arg}_owner offset({(n+4)*4}) : tensor<{n+8}xf32> -> tensor<4xf32>
"""
        )
        tensor_types.append(f"tensor<{n}xf32>")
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
        if budget:
            text.append(
                f"   check.expect.approximate actual(%{arg}) expected(%{arg}) atol({budget:.17e}) rtol(0.0) nan(same) : tensor<{n}xf32>,tensor<{n}xf32>\n"
            )
        else:
            text.append(
                f"   check.expect.bitwise actual(%{arg}) expected(%{arg}) : tensor<{n}xf32>\n"
            )
        for guard in ["prefix", "suffix"]:
            text.append(
                f"   check.expect.bitwise actual(%{arg}_{guard}) expected(%{arg}_{guard}) : tensor<4xf32>\n"
            )
    if tails:
        for ident, (_, _, n) in enumerate(tails):
            text.append(
                f"   check.expect.bitwise actual(%tail{ident}) expected(%tail{ident}) : tensor<{n}xf32>\n"
            )
    text.append("  }\n }\n check.return\n}\n")


for rows, width in [(1, 256), (17, 256), (65, 256), (17, 8192)]:
    for active in sorted({0, rows // 2, rows, -1, rows + 1}):
        live = active if 0 <= active <= rows else 0
        fused = []
        gate = []
        up = []
        for row in range(rows):
            g = [f32((row + 1) / 8 + (j % 17 - 8) / 16) for j in range(width)]
            u = [f32((row % 7 - 3) / 4 - (j % 13) / 32) for j in range(width)]
            fused += g + u if row < live else [math.nan] * (2 * width)
            gate += g if row < live else [0.0] * width
            up += u if row < live else [0.0] * width
        case(
            f"split_r{rows}_w{width}_n{active+1}",
            dict(fused=floats(fused), count=struct.pack("<3i", active, 11, 23)),
            dict(gate=gate, up=up),
            f""" %rows = index.constant {rows} : index
 %width = index.constant {width} : index
 kernel.launch @llm.projection.split_gate_up[%rows,%width](%rows,%width,%count,%fused,%gate,%up) : [index,index](index,index,buffer,buffer,buffer,buffer)
""",
        )

step = f32(-2 * math.log(10000) / 96)
amplitude = f32(1.190238118171692)
# Original Phi4-mini F32[48] long factors; fixture-only numerical anchors.
LONG_FACTORS = [
    1.0,
    1.1183207035064697,
    1.250641107559204,
    1.3986178636550903,
    1.5641032457351685,
    1.7491689920425415,
    1.9561318159103394,
    2.1875827312469482,
    2.4464190006256104,
    2.7358808517456055,
    3.0595920085906982,
    3.421605110168457,
    3.8264517784118652,
    4.279200077056885,
    4.785517692565918,
    5.351743698120117,
    5.9849653244018555,
    6.693110466003418,
    7.485044002532959,
    8.370678901672363,
    9.361104011535645,
    10.46871566772461,
    11.707381248474121,
    13.092606544494629,
    14.641732215881348,
    16.3741512298584,
    18.311552047729492,
    20.478187561035156,
    22.901180267333984,
    25.610864639282227,
    28.641159057617188,
    32.029998779296875,
    32.099998474121094,
    32.130001068115234,
    32.22999954223633,
    32.599998474121094,
    32.61000061035156,
    32.63999938964844,
    32.65999984741211,
    32.70000076293945,
    32.709999084472656,
    32.93000030517578,
    32.970001220703125,
    33.279998779296875,
    33.4900016784668,
    33.5,
    44.15999984741211,
    47.77000045776367,
]
for rows, heads, width in [
    (1, 24, 128),
    (1, 8, 128),
    (17, 2, 128),
    (65, 2, 128),
    (1, 32, 96),
    (17, 2, 96),
]:
    for capacity, base, active, nonuniform, original in dict.fromkeys(
        [
            (4096, 0, rows, False, False),
            (4096, 1, rows, True, False),
            (4096, 1, rows, False, False),
            (4096, 4095, 1, True, False),
            (4096, 4096, rows, True, False),
            (4096, 0, 0, True, False),
            (4096, 0, rows // 2, True, False),
            *[
                (capacity, base, active, True, True)
                for capacity, base, active in [
                    (4097, 1, rows),
                    (4097, 4095, 1),
                    (4097, 4096, 1),
                    (4097, 4097, rows),
                    (8192, 4096, rows),
                    (8192, 4097, rows),
                    (8192, 8191, 1),
                    (131072, 131071, 1),
                    (131072, 131072, rows),
                ]
            ],
        ]
    ):
        factors = [f32(0.5 + j / 32) if nonuniform else 1.0 for j in range(48)]
        if original:
            factors = LONG_FACTORS
        raw = []
        out = []
        tails = []
        for row in range(rows):
            for head in range(heads):
                valid = 0 < active <= rows and row < active and base + row < capacity
                x = [
                    f32(((j * 7 + head * 3 + row) % 29 - 14) / 4) for j in range(width)
                ]
                for j, value in zip(
                    range(96, min(width, 102)),
                    [-0.0, 0.0, 2**-149, math.inf, -math.inf, math.nan],
                ):
                    x[j] = value
                raw += x if valid else [math.nan] * width
                y = [0.0] * width
                if valid:
                    y = x.copy()
                    for j in range(48):
                        frequency = f32(math.exp(f32(j * step)))
                        angle = f32(f32((base + row) * frequency) / factors[j])
                        c, s = math.cos(angle), math.sin(angle)
                        y[j] = f32(amplitude * (x[j] * c - x[j + 48] * s))
                        y[j + 48] = f32(amplitude * (x[j + 48] * c + x[j] * s))
                at = len(out)
                out += y
                if width > 96:
                    tails.append(("output", at + 96, width - 96))
        # Same predeclared local trigonometric budget motif as YaRN fixtures.
        budget = 2e-5 + 2e-5 * 3.5 * amplitude
        case(
            f"rope_w{width}_r{rows}_h{heads}_c{capacity}_p{base}_n{active}_f{int(nonuniform)}",
            dict(
                epoch=bytes([71]) * 20 + struct.pack("<5i", active, base, 7, 9, 0),
                input=floats(raw),
                factors=floats(factors),
            ),
            dict(output=out),
            f""" %rows = index.constant {rows} : index
 %heads = index.constant {heads} : index
 %capacity = index.constant {capacity} : index
 %origin = index.constant 20 : offset
 %step = scalar.constant {step:.17e} : f32
 %amplitude = scalar.constant {amplitude:.17e} : f32
 %H = index.constant {width} : index
 %R = index.constant 96 : index
 %factored = scalar.constant true : i1
 kernel.launch @llm.attention.prepare_qk_factored_width[%rows,%heads](%H,%R,%factored,%capacity,%step,%amplitude,%origin,%epoch,%input,%factors,%output) : [index,index](index,index,i1,index,f32,f32,offset,buffer,buffer,buffer,buffer)
""",
            budget=budget,
            tails=tails,
        )


# Packet admission uses the logical limit, including when the physical pool is
# rounded up. Bitwise float views here compare the exact i32 wire representation.
def integer_bits(values):
    return list(
        struct.unpack(
            "<" + "f" * len(values), struct.pack("<" + "i" * len(values), *values)
        )
    )


for capacity in (4096, 4097, 8192, 131072):
    for count, base in [
        (1, capacity - 1),
        (1, capacity),
        (2, capacity - 1),
        (1, capacity + 1),
    ]:
        admitted = count if base + count <= capacity else 0
        descriptor = [count, base, 0, 0, 0]
        checked = [admitted, base, 0, 0, 0]
        case(
            f"packet_c{capacity}_p{base}_n{count}",
            dict(
                count=struct.pack("<3i", count, 9, 11),
                epoch=struct.pack("<3i", count, 1, 1) + struct.pack("<5i", *descriptor),
            ),
            dict(
                checked_count=integer_bits([admitted, 0, 0]),
                checked_epoch=[-99.0] * 3 + integer_bits(checked),
            ),
            f""" %rows = index.constant 17 : index
 %capacity = index.constant {capacity} : index
 %origin = index.constant 12 : offset
 kernel.launch @loom_port.phi3.validate_chunk[%rows,%capacity](%rows,%capacity,%origin,%count,%epoch,%checked_count,%checked_epoch) : [index,index](index,index,offset,buffer,buffer,buffer,buffer)
""",
        )

# Count disagreement must clear the checked count even for a valid descriptor.
# An omitted output accepts slot -1 only with a zero output count.
for name, input_count, output_count, slot, admitted in (
    ("count_mismatch", 2, 1, 0, 0),
    ("omitted_output", 1, 0, -1, 1),
    ("missing_selected_output", 1, 1, -1, 0),
):
    descriptor = [1, 0, 0, 0, slot]
    case(
        f"packet_{name}",
        dict(
            count=struct.pack("<3i", input_count, 9, 11),
            epoch=struct.pack("<3i", 1, 1, output_count)
            + struct.pack("<5i", *descriptor),
        ),
        dict(
            checked_count=integer_bits([admitted, 0, 0]),
            checked_epoch=[-99.0] * 3 + integer_bits([admitted, *descriptor[1:]]),
        ),
        """ %rows = index.constant 2 : index
 %capacity = index.constant 1 : index
 %origin = index.constant 12 : offset
 kernel.launch @loom_port.phi3.validate_chunk[%rows,%capacity](%rows,%capacity,%origin,%count,%epoch,%checked_count,%checked_epoch) : [index,index](index,index,offset,buffer,buffer,buffer,buffer)
""",
    )

Path(sys.argv[1]).write_text("".join(text))
