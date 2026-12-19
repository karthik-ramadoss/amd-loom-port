# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate guarded MMA witnesses from independent GGML scalar values."""

import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "projection"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "programs/projection/testing/matrix")
)
from codec_fixtures import bank, pack
from codec_tile_fixtures import weights as lowbit_weights

LOWBIT = {
    10: ("q2_k", 256),
    11: ("q3_k", 256),
    16: ("iq2_xxs", 256),
    17: ("iq2_xs", 256),
    18: ("iq3_xxs", 256),
    19: ("iq1_s", 256),
    20: ("iq4_nl", 32),
    21: ("iq3_s", 256),
    22: ("iq2_s", 256),
    23: ("iq4_xs", 256),
    29: ("iq1_m", 256),
    41: ("q1_0", 128),
    42: ("q2_0", 64),
}

CODECS = {
    1: ("f16", 16),
    2: ("q4_0", 32),
    3: ("q4_1", 32),
    6: ("q5_0", 32),
    7: ("q5_1", 32),
    8: ("q8_0", 32),
    12: ("q4_k", 256),
    13: ("q5_k", 256),
    14: ("q6_k", 256),
}


def half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def q4_rows(width, columns):
    wire, rows = bytearray(), []
    for column in range(columns):
        row = []
        for block in range(width // 256):
            scale = (1 if (column + block) % 2 else -1) / 64
            offset = 1 / 128
            codes = [(column + block + i * 3 + i // 32) % 16 for i in range(256)]
            wire += pack("e", (scale, offset)) + bytes([1] * 8 + [17] * 4)
            for pair in range(0, 256, 64):
                wire += bytes(
                    codes[pair + i] | (codes[pair + i + 32] << 4) for i in range(32)
                )
            row.extend(scale * code - offset for code in codes)
        rows.append(row)
    return bytes(wire), rows


def legacy_rows(tag, width, columns):
    five_bits = tag in (6, 7)
    affine = tag in (3, 7)
    modulus = 32 if five_bits else 16
    wire, decoded = bytearray(), []
    for column in range(columns):
        row = []
        for b in range(width // 32):
            scale = (-1 if (column + b) % 2 else 1) * (1 + b % 3) / 128
            bias = ((column * 3 + b) % 7 - 3) / 64 if affine else 0.0
            codes = [(11 * i + 7 * column + 3 * b) % modulus for i in range(32)]
            wire += pack("e", (scale, bias) if affine else (scale,))
            if five_bits:
                high_bits = sum((q >> 4) << i for i, q in enumerate(codes))
                wire += high_bits.to_bytes(4, "little")
            wire += bytes(
                (codes[i] & 15) | ((codes[i + 16] & 15) << 4) for i in range(16)
            )
            zero = 0 if affine else modulus // 2
            row.extend(scale * (q - zero) + bias for q in codes)
        decoded.append(row)
    return bytes(wire), decoded


def packed_inputs(m, k):
    wire, inputs = bytearray(), []
    for row in range(m):
        values = []
        for group in range((k + 127) // 128):
            blocks, codes = [], []
            for block in range(4):
                scale = (1 + (group + block) % 3) / 128
                block_codes = [
                    (row * 7 + group * 5 + block * 3 + i) % 23 - 11 for i in range(32)
                ]
                blocks.extend((scale, scale * sum(block_codes)))
                codes.extend(block_codes)
                values.extend(half(scale * code) for code in block_codes)
            wire += pack("e", blocks) + pack("b", codes)
        inputs.append(values[:k])
    return bytes(wire), inputs


def witness(
    tag,
    m,
    k,
    n,
    active,
    use_half,
    *,
    macro_rows=None,
    vulkan=True,
    use_packed=False,
    staged=False,
):
    codec, block = (LOWBIT if tag in LOWBIT else CODECS)[tag]
    name = f"mma_{codec}_{m}_{k}_{n}"
    if staged:
        name = "packed_" + name
    padded_k = ((k + block - 1) // block) * block
    if tag in LOWBIT:
        weights, values = lowbit_weights(tag, padded_k, n)
    elif tag == 12:
        weights, values = q4_rows(padded_k, n)
    elif tag in (2, 3, 6, 7):
        weights, values = legacy_rows(tag, padded_k, n)
    else:
        weights, values = bank(tag, padded_k, n)
    columns = [[half(v) for v in col[:k]] for col in values]
    inputs = [[((r * 7 + i * 3) % 17 - 8) / 32 for i in range(k)] for r in range(m)]
    if use_packed:
        act, inputs = packed_inputs(m, k)
    else:
        act = pack("e" if use_half else "f", [v for row in inputs for v in row])
    numerical = [
        math.fsum(x * y for x, y in zip(row, col, strict=True)) if r < active else -99.0
        for r, row in enumerate(inputs)
        for col in columns
    ]
    assert not active or any(v not in (-99.0, 0.0) for v in numerical)
    expected = pack("f", numerical)
    owner = m * n + 8
    wt = f"tensor<{len(weights)}xi8>"
    at = f"tensor<{len(act)}xi8>"
    ot = f"tensor<{m*n}xf32>"
    tail_setup = tail_check = ""
    if active < m:
        tail_type = f"tensor<{(m-active)*n}xf32>"
        tail_setup = f"    %inactive = check.tensor.view %out offset({active*n*4}) : {ot} -> {tail_type}\n"
        tail_check = f"      check.expect.bitwise actual(%inactive) expected(%inactive) : {tail_type}\n"
    kernel = f"@llm.portable.mma.{codec}"
    codec_arg = codec_type = codec_setup = ""
    if macro_rows is not None or tag in (2, 3, 6, 7) or tag in LOWBIT:
        kernel = (
            f"@llm.portable.mma.macro{macro_rows}"
            if macro_rows
            else "@llm.portable.mma.block32"
        )
        codec_arg, codec_type = ", %tag", ", index"
        codec_setup = f"  %tag = index.constant {tag} : index\n"
    tables = ", %grid, %signs" if codec_arg else ""
    table_decl = ", %grid: buffer, %signs: buffer" if codec_arg else ""
    table_types = ", buffer, buffer" if codec_arg else ""
    if codec_arg:
        codec_setup += (
            "  %grid, %signs = template.apply<@llm.portable.projection.codebooks>"
            "(%tag, %count) : (index, buffer) -> (buffer, buffer)\n"
        )
    packed_arg = ", %packed" if macro_rows else ""
    packed_decl = ", %packed: i1" if macro_rows else ""
    packed_type = ", i1" if macro_rows else ""
    if macro_rows:
        codec_setup += f"  %packed = scalar.constant {str(use_packed).lower()} : i1\n"
    declaration_arg = f"{codec_arg}: index" if codec_arg else ""
    declaration = f"kernel.decl {kernel}(%M: index, %N: index{declaration_arg}) launch(%m: index, %k: index, %n: index, %stride: offset{declaration_arg}, %half: i1{packed_decl}, %count: buffer, %input: buffer, %weight: buffer, %output: buffer{table_decl})"
    launch = f"""{codec_setup}  kernel.launch {kernel}[%m, %n{codec_arg}](%m, %k, %n, %stride{codec_arg}, %half{packed_arg}, %count, %a, %w, %out{tables}) : [index, index{codec_type}](index, index, index, offset{codec_type}, i1{packed_type}, buffer, buffer, buffer, buffer{table_types})"""
    if staged:
        declaration = "template.decl @llm.portable.mma.macro_launch(%m: index, %k: index, %n: index, %tag: index, %stride: offset, %B: index, %packed: i1, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)"
        launch = f"""  %tag = index.constant {tag} : index
  %bytes = index.constant {len(weights)} : index
  %origin = index.constant 0 : offset
  %packed = scalar.constant true : i1
  %weight = buffer.view %w[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.portable.mma.macro_launch>(%m, %k, %n, %tag, %stride, %bytes, %packed, %count, %a, %weight, %out) : (index, index, index, index, offset, index, i1, buffer, buffer, view<[%bytes]xi8>, buffer)"""
    requirement = (
        '  check.requires<hal.spirv.cooperative_matrix> {row = "khr.cooperative_matrix.f16.16x16x16.f32.subgroup"}\n'
        if vulkan
        else ""
    )
    return f"""
{declaration}
global.rodata.def @{name}.act = bytes("{act.hex()}")
global.rodata.def @{name}.weight = bytes("{weights.hex()}")
global.rodata.def @{name}.gold = bytes("{expected.hex()}")

func.def @{name}.init(%input: buffer, %weight: buffer) {{
  %zero = index.constant 0 : offset
  %ab = index.constant {len(act)} : offset
  %wb = index.constant {len(weights)} : offset
  %a = global.load @{name}.act : buffer
  %w = global.load @{name}.weight : buffer
  buffer.copy %a[%zero], %input[%zero], %ab
  buffer.copy %w[%zero], %weight[%zero], %wb
  func.return
}}

func.def @{name}.reference(%count: buffer, %input: buffer, %weight: buffer, %out: buffer) {{
  %zero = index.constant 0 : offset
  %bytes = index.constant {len(expected)} : offset
  %gold = global.load @{name}.gold : buffer
  buffer.copy %gold[%zero], %out[%zero], %bytes
  func.return
}}

command.def public @{name}.dispatch() launch(%count: buffer, %a: buffer, %w: buffer, %out: buffer) {{
  %m = index.constant {m} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %stride = index.constant {len(weights)//n} : offset
  %half = scalar.constant {str(use_half).lower()} : i1
{launch}
  command.return
}}

check.scenario @{name} {{
{requirement}  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %count = check.generate.fill value({active}) : tensor<1xi32>
    %a = check.generate.fill value(127) : {at}
    %w = check.generate.fill value(127) : {wt}
    %storage = check.generate.fill value(-99.0) : tensor<{owner}xf32>
    %out = check.tensor.view %storage offset(16) : tensor<{owner}xf32> -> {ot}
    %before = check.tensor.view %storage offset(0) : tensor<{owner}xf32> -> tensor<4xf32>
    %after = check.tensor.view %storage offset({(m*n+4)*4}) : tensor<{owner}xf32> -> tensor<4xf32>
{tail_setup}    check.generate<@{name}.init>(%a, %w) : ({at}, {wt}) -> ()
    check.compare<@{name}.dispatch, @{name}.reference>(%count, %a, %w, %out) : (tensor<1xi32>, {at}, {wt}, {ot}) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol(0.00002) rtol(0.000002) nan(same) : {ot}, {ot}
{tail_check}      check.expect.bitwise actual(%before) expected(%before) : tensor<4xf32>
      check.expect.bitwise actual(%after) expected(%after) : tensor<4xf32>
    }}
  }}
  check.return
}}
"""


def main(out_dir):
    for tag, (codec, block) in CODECS.items():
        for m, k, n, active, use_half in (
            (16, block, 16, 16, False),
            (17, block + 3, 19, 17, True),
            (64, block * 2 - 2, 17, 61, False),
            (512, block, 32, 512, False),
        ):
            filename = out_dir / f"{codec}-{m}.loom"
            filename.write_text(witness(tag, m, k, n, active, use_half))


def macro_witnesses(*, vulkan):
    # Exercise both launch geometries, both activation dtypes, and tails in
    # M, N, and K. The aligned witness crosses multiple workgroups and banks.
    cases = (
        (1, 512, 64, 128, 512, False, 64),
        (1, 32, 65, 67, 29, True, 32),
        (8, 129, 101, 65, 110, False, 64),
        (8, 63, 288, 79, 61, False, 32),
        (8, 35, 96, 67, 33, True, 32),
        (8, 65, 128, 69, 63, False, 64),
        (2, 33, 71, 67, 30, False, 32),
        (3, 67, 95, 69, 65, True, 64),
        (6, 65, 67, 81, 63, False, 64),
        (7, 35, 99, 75, 34, True, 32),
        (2, 17, 65, 19, 16, False, None),
        (3, 18, 67, 23, 17, True, None),
        (6, 16, 64, 13, 15, False, None),
        (7, 19, 35, 31, 18, True, None),
        (12, 33, 269, 69, 32, False, 32),
        (13, 65, 519, 96, 64, False, 64),
        (14, 64, 259, 81, 59, True, 64),
        (41, 17, 128, 19, 15, False, None),
    )
    sources = []
    declarations = {
        "template.decl @llm.portable.projection.codebooks(%tag: index, %weight: buffer) -> (buffer, buffer)"
    }
    for tag, m, k, n, active, use_half, tile in cases:
        source = witness(tag, m, k, n, active, use_half, macro_rows=tile, vulkan=vulkan)
        declaration, body = source.strip().split("\n", 1)
        declarations.add(declaration)
        sources.append(body)
    for index, (tag, (_, block)) in enumerate(LOWBIT.items()):
        source = witness(
            tag,
            33 + index % 2 * 32,
            max(128, 2 * block),
            67,
            31 + index % 2 * 32,
            False,
            macro_rows=32 if index % 2 == 0 else 64,
            vulkan=vulkan,
            use_packed=index % 3 == 0,
        )
        declaration, body = source.strip().split("\n", 1)
        declarations.add(declaration)
        sources.append(body)
    for tag in (8, 12, 13, 14):
        source = witness(
            tag,
            65,
            288 if tag == 8 else 512,
            71,
            62,
            False,
            macro_rows=64,
            vulkan=vulkan,
            use_packed=True,
        )
        declaration, body = source.strip().split("\n", 1)
        declarations.add(declaration)
        sources.append(body)
    # All cooperative weight codecs share the one-pass activation producer.
    # Cover K's half-packet tail, both macro sizes, a partial N tile, and an
    # empty active prefix that must preserve the complete poisoned output.
    packed_cases = [
        (tag, 32, 272 if tag == 1 else 256, 257, 18) for tag in (*CODECS, *LOWBIT)
    ]
    packed_cases.extend(((12, 129, 256, 385, 127), (8, 33, 288, 258, 0)))
    for tag, m, k, n, active in packed_cases:
        source = witness(
            tag, m, k, n, active, False, vulkan=vulkan, use_packed=True, staged=True
        )
        declaration, body = source.strip().split("\n", 1)
        declarations.add(declaration)
        sources.append(body)
    return "\n".join([*sorted(declarations), *sources, ""])


def gated_witness(gt, ut, gelu, active, *, vulkan):
    m, k, n = 67, 256, 67
    packed = gt == 6
    tile = 64 if active != 1 else 32
    name = f"gated_mma_{gt}_{ut}_{int(gelu)}_{active}"
    gate, g = (
        q4_rows(k, n)
        if gt == 12
        else (legacy_rows(gt, k, n) if gt in (2, 3, 6, 7) else bank(gt, k, n))
    )
    up, u = q4_rows(k, n) if ut == 12 else bank(ut, k, n)
    # Reverse weights output rows in the second leg to distinguish the operands.
    up_stride = len(up) // n
    up = b"".join(
        up[i : i + up_stride] for i in range(len(up) - up_stride, -1, -up_stride)
    )
    u = u[::-1]
    inputs = [[((r * 11 + i * 5) % 31 - 15) / 64 for i in range(k)] for r in range(m)]
    if packed:
        act, inputs = packed_inputs(m, k)
    else:
        act = pack("f", [v for row in inputs for v in row])
    g = [tuple(map(half, col)) for col in g]
    u = [tuple(map(half, col)) for col in u]
    values = []
    for r, row in enumerate(inputs):
        for gc, uc in zip(g, u, strict=True):
            if r >= active:
                values.append(-99.0)
                continue
            x = math.fsum(a * v for a, v in zip(row, gc, strict=True))
            y = math.fsum(a * v for a, v in zip(row, uc, strict=True))
            if gelu:
                x *= 0.5 * (
                    1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))
                )
            else:
                x /= 1 + math.exp(-x)
            values.append(x * y)
    assert active == 0 or any(value not in (0, -99) for value in values)
    expected = pack("f", values)
    owner = f"tensor<{m*n+8}xf32>"
    out = f"tensor<{m*n}xf32>"
    suffix = f"tensor<{(m-active)*n}xf32>"
    buffers = {"a": act, "g": gate, "u": up}
    init = ""
    globals_ = ""
    inputs_ = ""
    for key, wire in buffers.items():
        globals_ += f'global.rodata.def @{name}.{key} = bytes("{wire.hex()}")\n'
        init += f"  %{key}_bytes = index.constant {len(wire)} : offset\n"
        init += f"  %{key}_src = global.load @{name}.{key} : buffer\n"
        init += f"  buffer.copy %{key}_src[%zero], %{key}[%zero], %{key}_bytes\n"
        inputs_ += (
            f"    %{key} = check.generate.fill value(127) : tensor<{len(wire)}xi8>\n"
        )
    types = ", ".join(f"tensor<{len(wire)}xi8>" for wire in buffers.values())
    requirement = (
        '  check.requires<hal.spirv.cooperative_matrix> {row = "khr.cooperative_matrix.f16.16x16x16.f32.subgroup"}\n'
        if vulkan
        else ""
    )
    tail_view = tail_check = ""
    if active < m:
        tail_view = f"    %suffix = check.tensor.view %out offset({active*n*4}) : {out} -> {suffix}\n"
        tail_check = (
            f"      check.expect.bitwise actual(%suffix) expected(%suffix) : {suffix}\n"
        )
    return f"""
{globals_}global.rodata.def @{name}.gold = bytes("{expected.hex()}")

func.def @{name}.init(%a: buffer, %g: buffer, %u: buffer) {{
  %zero = index.constant 0 : offset
{init}  func.return
}}

func.def @{name}.reference(%count: buffer, %a: buffer, %g: buffer, %u: buffer, %out: buffer) {{
  %zero = index.constant 0 : offset
  %bytes = index.constant {len(expected)} : offset
  %gold = global.load @{name}.gold : buffer
  buffer.copy %gold[%zero], %out[%zero], %bytes
  func.return
}}

command.def public @{name}.dispatch() launch(%count: buffer, %a: buffer, %g: buffer, %u: buffer, %out: buffer) {{
  %m = index.constant {m} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %gt = index.constant {gt} : index
  %ut = index.constant {ut} : index
  %gs = index.constant {len(gate)//n} : offset
  %us = index.constant {up_stride} : offset
  %gelu = scalar.constant {str(gelu).lower()} : i1
  %packed = scalar.constant {str(packed).lower()} : i1
  kernel.launch @llm.portable.mma.gate_up{tile}[%m, %n](%m, %k, %n, %gt, %ut, %gs, %us, %gelu, %packed, %count, %a, %g, %u, %out) : [index, index](index, index, index, index, index, offset, offset, i1, i1, buffer, buffer, buffer, buffer, buffer)
  command.return
}}

check.scenario @{name} {{
{requirement}  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %count = check.generate.fill value({active}) : tensor<1xi32>
{inputs_}    %storage = check.generate.fill value(-99.0) : {owner}
    %out = check.tensor.view %storage offset(16) : {owner} -> {out}
    %before = check.tensor.view %storage offset(0) : {owner} -> tensor<4xf32>
    %after = check.tensor.view %storage offset({(m*n+4)*4}) : {owner} -> tensor<4xf32>
{tail_view}    check.generate<@{name}.init>(%a, %g, %u) : ({types}) -> ()
    check.compare<@{name}.dispatch, @{name}.reference>(%count, %a, %g, %u, %out) : (tensor<1xi32>, {types}, {out}) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol(0.0002) rtol(0.00002) nan(same) : {out}, {out}
{tail_check}      check.expect.bitwise actual(%before) expected(%before) : tensor<4xf32>
      check.expect.bitwise actual(%after) expected(%after) : tensor<4xf32>
    }}
  }}
  check.return
}}
"""


def gated_witnesses(vulkan):
    declaration = "kernel.decl @llm.portable.mma.gate_up{tile}(%M: index, %N: index) launch(%m: index, %k: index, %n: index, %gt: index, %ut: index, %gs: offset, %us: offset, %gelu: i1, %packed: i1, %count: buffer, %a: buffer, %g: buffer, %u: buffer, %out: buffer)"
    cases = [
        (tag, tag, gelu, 65 if gelu else 67)
        for tag in (1, 8, 12, 13, 14)
        for gelu in (False, True)
    ]
    cases.extend(((6, 6, True, 65), (6, 8, True, 1), (8, 12, False, 0)))
    return "\n".join(declaration.format(tile=tile) for tile in (32, 64)) + "\n".join(
        gated_witness(*case, vulkan=vulkan) for case in cases
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        for name, vulkan in zip(sys.argv[1:], (False, True), strict=True):
            Path(name).write_text(
                macro_witnesses(vulkan=vulkan) + gated_witnesses(vulkan)
            )
    else:
        main(Path(sys.argv[1]))
