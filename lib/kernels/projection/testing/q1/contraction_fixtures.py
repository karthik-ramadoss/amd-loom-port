#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Predeclared independent Q1/canonical-Q8 data and gamma128 error budgets."""

import math
from pathlib import Path
import struct
import sys

f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
half = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]
U = 2**-24
GAMMA128 = 128 * U / (1 - 128 * U)


def ulp32(x):
    word = struct.unpack("<I", struct.pack("<f", abs(x)))[0]
    return 2**-149 if word < 0x800000 else 2 ** (((word >> 23) & 255) - 127 - 23)


def data(rows, width, columns, kind):
    # Logical inputs are authored first; encoding never decodes production data.
    scales = [
        half(x)
        for x in (
            (0.25, -0.5, 1, -2)
            if kind == "exact"
            else (0.333251953125, -1.0009765625, 0.499755859375, -2.001953125)
        )
    ]
    logical_w = []
    encoded_w = bytearray()
    for col in range(columns):
        weights = []
        for block in range(width // 128):
            d = scales[(block + col) % 4]
            signs = [
                1 if ((k + block * 3 + col * 7) % 11) < 5 else -1 for k in range(128)
            ]
            payload = bytes(
                sum((signs[b * 8 + j] > 0) << j for j in range(8)) for b in range(16)
            )
            encoded_w += struct.pack("<e", d) + payload
            weights += [d * s for s in signs]
        logical_w.append(weights)
    packet = bytearray()
    original = []
    reconstructed = []
    for row in range(rows):
        xrow = []
        original_row = []
        for block in range(width // 128):
            metadata, payload = bytearray(), bytearray()
            for quarter in range(4):
                group = block * 4 + quarter
                d = (0, 0.25, 0.5, 1)[(group + row) % 4]
                if kind != "exact":
                    d = (0, half(0.3333), half(0.1251), half(1.001))[(group + row) % 4]
                if kind == "zero":
                    d = 0
                if kind == "rounding":
                    d = 1
                codes = [
                    ((j * 7 + group * 3 + row * 11) % 253) - 126 for j in range(32)
                ]
                codes[0], codes[-1] = 127, -127
                if d == 0:
                    codes = [0] * 32
                if kind == "rounding":
                    codes = [1, -1, 2, -2, 127, -127, 127, -127] + [0] * 24
                # All half*int8 products have <=18 significant bits, exact F32.
                values = [d * c for c in codes]
                xrow += values
                original_row += (
                    ([0.5, -0.5, 1.5, -1.5, 126.5, -126.5, 127.0, -127.0] + [0.0] * 24)
                    if kind == "rounding"
                    else values
                )
                metadata += struct.pack("<2e", d, half(sum(codes) * d))
                payload += bytes(c & 255 for c in codes)
            packet += metadata + payload
        original += original_row
        reconstructed.append(xrow)
    reference, budgets = [], []
    for xs in reconstructed:
        for ws in logical_w:
            products = [w * x for w, x in zip(ws, xs)]  # exact in binary64
            rounded = f32(math.fsum(products))
            reference.append(rounded)
            budgets.append(
                GAMMA128 * math.fsum(abs(p) for p in products) + 0.5 * ulp32(rounded)
            )
    # A common minimum budget is stronger than every output's own required bound.
    budget = min(budgets)
    return (
        bytes(encoded_w),
        bytes(packet),
        struct.pack("<" + "f" * len(original), *original),
        struct.pack("<" + "f" * len(reference), *reference),
        budget,
    )


def emit_case(
    rows,
    width,
    columns,
    kind,
    cohort=None,
    capacity=None,
    rows2=False,
    wave_tile=False,
    half_wave=False,
):
    name = f"q1_contract_r{rows}_k{width}_n{columns}_{kind}"
    capacity = rows if capacity is None else capacity
    assert 0 < rows <= capacity <= 512
    weight, packed, original, expected, budget = data(capacity, width, columns, kind)
    if cohort is not None:
        assert cohort in (2, 4)
        name += f"_c{capacity}_cohort{cohort}"
    if rows2 or wave_tile:
        assert rows == capacity == 1
        name += "_wave_tile" if wave_tile else "_rows2"
    if half_wave:
        assert rows == capacity == 1
        name += "_half_wave"
    if capacity > rows:
        # Undispatched packet rows are deliberately invalid activation data.
        # Outputs outside the launch extent must retain their initialized bits.
        packed = packed[: rows * width // 128 * 144] + bytes([255]) * (
            (capacity - rows) * width // 128 * 144
        )
        expected = expected[: rows * columns * 4] + struct.pack("<f", -999.0) * (
            (capacity - rows) * columns
        )
    n = capacity * columns
    out = []
    for key, wire in [
        ("weight", weight),
        ("packed", packed),
        ("input", original),
        ("expected", expected),
    ]:
        out.append(f'global.rodata.def @{name}.{key}_data = bytes("{wire.hex()}")\n')
    args = "%weight:buffer,%packed:buffer,%output:buffer"
    out.append(f"func.def @{name}.init(%weight:buffer,%packed:buffer) {{\n")
    for key, size in [("weight", len(weight)), ("packed", len(packed))]:
        out.append(f""" %{key}data = global.load @{name}.{key}_data : buffer
 %{key}origin = index.constant 0 : offset
 %{key}src = buffer.view %{key}data[%{key}origin] : buffer -> view<{size}xi8>
 %{key}dst = buffer.view %{key}[%{key}origin] : buffer -> view<{size}xi8>
 %{key}zero = index.constant 0 : index
 %{key}one = index.constant 1 : index
 %{key}n = index.constant {size} : index
 scf.for %i = [%{key}zero to %{key}n step %{key}one] {{
  %v = view.load %{key}src[%i] : view<{size}xi8> -> i8
  view.store %v,%{key}dst[%i] : i8,view<{size}xi8>
 }}
""")
    out.append(" func.return\n}\n")
    if half_wave:
        launch = "kernel.launch @llm.gfx11.projection.q1_0_half_wave[%N](%K,%N,%packed,%weight,%output) : [index](index,index,buffer,buffer,buffer)"
    elif rows2 or wave_tile:
        if wave_tile:
            suffix = "_wide" if wave_tile == 16 else ""
            launch = f"kernel.launch @llm.projection.q1_0_rows2_wave_tile{suffix}[%K,%N](%K,%N,%packed,%weight,%output) : [index,index](index,index,buffer,buffer,buffer)"
        else:
            launch = "kernel.launch @llm.projection.q1_0_rows2[%K,%N](%K,%N,%packed,%weight,%output) : [index,index](index,index,buffer,buffer,buffer)"
    elif cohort is None:
        launch = "kernel.launch @ggml_linear_q1_0_q8_1_x4[%R,%K,%N](%C,%K,%N,%packed,%weight,%output) : [index,index,index](index,index,index,buffer,buffer,buffer)"
    else:
        launch = f"%cohort = index.constant {cohort} : index\n kernel.launch @llm.projection.q1_0_cohort[%cohort,%R,%K,%N](%cohort,%C,%R,%K,%N,%packed,%weight,%output) : [index,index,index,index](index,index,index,index,index,buffer,buffer,buffer)"
    out.append(f"""command.def @{name}.actual() launch({args}) {{
 %R = index.constant {rows} : index
 %C = index.constant {capacity} : index
 %K = index.constant {width} : index
 %N = index.constant {columns} : index
 {launch}
 command.return
}}
func.def @{name}.expected({args}) {{
 %data = global.load @{name}.expected_data : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<{n}xf32>
 %dst = buffer.view %output[%origin] : buffer -> view<{n}xf32>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant {n} : index
 scf.for %i = [%zero to %n step %one] {{
  %v = view.load %src[%i] : view<{n}xf32> -> f32
  view.store %v,%dst[%i] : f32,view<{n}xf32>
 }}
 func.return
}}
check.scenario @{name}.case {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %wowner = check.generate.fill value(83) : tensor<{len(weight)+32}xi8>
  %weight = check.tensor.view %wowner offset(16) : tensor<{len(weight)+32}xi8> -> tensor<{len(weight)}xi8>
  %powner = check.generate.fill value(71) : tensor<{len(packed)+32}xi8>
  %packed = check.tensor.view %powner offset(16) : tensor<{len(packed)+32}xi8> -> tensor<{len(packed)}xi8>
  check.generate<@{name}.init>(%weight,%packed) : (tensor<{len(weight)}xi8>,tensor<{len(packed)}xi8>) -> ()
  %outowner = check.generate.fill value(-999.0) : tensor<{n+8}xf32>
  %output = check.tensor.view %outowner offset(16) : tensor<{n+8}xf32> -> tensor<{n}xf32>
  %prefix = check.tensor.view %outowner offset(0) : tensor<{n+8}xf32> -> tensor<4xf32>
  %suffix = check.tensor.view %outowner offset({(n+4)*4}) : tensor<{n+8}xf32> -> tensor<4xf32>
{f'  %inactive = check.tensor.view %output offset({rows*columns*4}) : tensor<{n}xf32> -> tensor<{(capacity-rows)*columns}xf32>' if capacity > rows else ''}
  check.compare<@{name}.actual,@{name}.expected>(%weight,%packed,%output) : (tensor<{len(weight)}xi8>,tensor<{len(packed)}xi8>,tensor<{n}xf32>) -> () {{
   check.expect.bitwise actual(%wowner) expected(%wowner) : tensor<{len(weight)+32}xi8>
   check.expect.bitwise actual(%powner) expected(%powner) : tensor<{len(packed)+32}xi8>
   check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
   check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
{f'   check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(capacity-rows)*columns}xf32>' if capacity > rows else ''}
""")
    if kind in ("zero", "exact"):
        out.append(
            f"   check.expect.bitwise actual(%output) expected(%output) : tensor<{n}xf32>\n"
        )
    else:
        out.append(
            f"   check.expect.approximate actual(%output) expected(%output) atol({budget!r}) rtol(0.0) nan(same) : tensor<{n}xf32>,tensor<{n}xf32>\n"
        )
    out.append("  }\n }\n check.return\n}\n")
    if cohort is None and kind in ("exact", "zero", "rounding"):
        insize, outsize = len(original), len(packed)
        out.append(f"func.def @{name}.init_input(%input:buffer) {{\n")
        for key, arg, size in [("input", "input", insize)]:
            out.append(f""" %data = global.load @{name}.{key}_data : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<{size}xi8>
 %dst = buffer.view %{arg}[%origin] : buffer -> view<{size}xi8>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant {size} : index
 scf.for %i = [%zero to %n step %one] {{
  %v = view.load %src[%i] : view<{size}xi8> -> i8
  view.store %v,%dst[%i] : i8,view<{size}xi8>
 }}
 func.return
}}
""")
        out.append(
            f"""command.def @{name}.pack() launch(%input:buffer,%output:buffer) {{
 %R = index.constant {rows} : index
 %K = index.constant {width} : index
 kernel.launch @ggml_quantize_q8_1_x4_f32[%R,%K](%R,%K,%input,%output) : [index,index](index,index,buffer,buffer)
 command.return
}}
func.def @{name}.expected_pack(%input:buffer,%output:buffer) {{
 %data = global.load @{name}.packed_data : buffer
 %origin = index.constant 0 : offset
 %src = buffer.view %data[%origin] : buffer -> view<{outsize}xi8>
 %dst = buffer.view %output[%origin] : buffer -> view<{outsize}xi8>
 %zero = index.constant 0 : index
 %one = index.constant 1 : index
 %n = index.constant {outsize} : index
 scf.for %i = [%zero to %n step %one] {{
  %v = view.load %src[%i] : view<{outsize}xi8> -> i8
  view.store %v,%dst[%i] : i8,view<{outsize}xi8>
 }}
 func.return
}}
check.scenario @{name}.pack_case {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %inowner = check.generate.fill value(83) : tensor<{insize+32}xi8>
  %input = check.tensor.view %inowner offset(16) : tensor<{insize+32}xi8> -> tensor<{insize}xi8>
  check.generate<@{name}.init_input>(%input) : (tensor<{insize}xi8>) -> ()
  %outowner = check.generate.fill value(71) : tensor<{outsize+32}xi8>
  %output = check.tensor.view %outowner offset(16) : tensor<{outsize+32}xi8> -> tensor<{outsize}xi8>
  check.compare<@{name}.pack,@{name}.expected_pack>(%input,%output) : (tensor<{insize}xi8>,tensor<{outsize}xi8>) -> () {{
   check.expect.bitwise actual(%inowner) expected(%inowner) : tensor<{insize+32}xi8>
   check.expect.bitwise actual(%outowner) expected(%outowner) : tensor<{outsize+32}xi8>
  }}
 }}
 check.return
}}
"""
        )

    return "".join(out)


if __name__ == "__main__":
    text = """// Copyright 2026 AMD ROCm™ Software
    // SPDX-License-Identifier: MIT
    config.def @ggml.linear_q1_0_q8_1_x4.token_capacity = 512 : index
    config.def @ggml.linear_q1_0_q8_1_x4.output_capacity = 262144 : index
    config.def @ggml.quantize_q8_1_x4.group_capacity = 524288 : index
    kernel.decl @ggml_quantize_q8_1_x4_f32(%R:index,%K:index) launch(%rows:index,%width:index,%input:buffer,%output:buffer)
    kernel.decl @ggml_linear_q1_0_q8_1_x4(%R:index,%K:index,%N:index) launch(%rows:index,%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)
    kernel.decl @llm.projection.q1_0_rows2(%K:index,%N:index) launch(%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)
    kernel.decl @llm.projection.q1_0_rows2_wave_tile(%K:index,%N:index) launch(%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)
    kernel.decl @llm.projection.q1_0_rows2_wave_tile_wide(%K:index,%N:index) launch(%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)
    kernel.decl @llm.projection.q1_0_cohort(%cohort:index,%R:index,%K:index,%N:index) launch(%cohort:index,%capacity:index,%rows:index,%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)
    """
    if len(sys.argv) == 3 and sys.argv[2] == "half-wave":
        text += "kernel.decl @llm.gfx11.projection.q1_0_half_wave(%N:index) launch(%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)\n"
        for width, columns, kind in [(512, 512, "exact"), (640, 515, "general")]:
            text += emit_case(1, width, columns, kind, half_wave=True)
        Path(sys.argv[1]).write_text(text)
        sys.exit(0)
    # Cover subgroup channel tails and the actual K-loop maximum before outputs exist.
    for shape in [
        (1, 128, 1, "exact"),
        (1, 128, 9, "general"),
        (8, 256, 9, "general"),
        (16, 128, 3, "general"),
        (17, 128, 9, "general"),
        (1, 32768, 9, "general"),
        (1, 2560, 9, "general"),
        (1, 9728, 9, "general"),
        (8, 2560, 9, "general"),
        (512, 128, 1, "general"),
        (1, 256, 9, "zero"),
        (1, 128, 3, "rounding"),
    ]:
        text += emit_case(*shape)
    for width, columns in [(128, 1025), (256, 1026)]:
        text += emit_case(1, width, columns, "general", rows2=True)
    # Cover one full wave tile, a lone final pair, and a partial wave tail.
    for width, columns, kind, tile in [
        (2048, 16, "exact", 16),
        (2048, 17, "exact", 16),
        (2560, 31, "general", 8),
    ]:
        text += emit_case(1, width, columns, kind, wave_tile=tile)
    for cohort in (2, 4):
        for rows, width, columns, kind, capacity in [
            (1, 128, 1, "exact", 1),
            (2, 128, 9, "general", 2),
            (3, 128, 9, "general", 8),
            (5, 256, 9, "general", 8),
            (8, 2560, 9, "general", 8),
            (17, 128, 9, "general", 32),
            (1, 32768, 9, "general", 1),
            (4, 9728, 9, "general", 4),
            (256, 128, 1, "general", 256),
            (3, 256, 9, "zero", 8),
        ]:
            text += emit_case(rows, width, columns, kind, cohort, capacity)
    Path(sys.argv[1]).write_text(text)
