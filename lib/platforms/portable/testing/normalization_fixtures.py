# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 references for portable normalization publications."""

import math
from pathlib import Path
import struct
import sys

ROWS = 3
WIDTH = 1152
ACTIVE = 2
EPSILON = 0.00001
GAMMA = [1 + ((i % 9) - 4) / 16 for i in range(WIDTH)]
RESIDUAL = [
    [((i * 17 + r * 5) % 29 - 14) / 16 for i in range(WIDTH)] for r in range(ROWS)
]
BRANCH = [
    [((i * 19 + r * 3) % 43 - 21) / 64 for i in range(WIDTH)] for r in range(ROWS)
]


def flat(rows):
    return [x for row in rows for x in row]


def encode(code, values):
    return struct.pack(f"<{len(values)}{code}", *values)


def normalize(row):
    inverse = 1 / math.sqrt(math.fsum(x * x for x in row) / len(row) + EPSILON)
    return [x * inverse * gamma for x, gamma in zip(row, GAMMA, strict=True)]


def add(lhs, rhs):
    return [a + b for a, b in zip(lhs, rhs, strict=True)]


def q8_packet(values):
    output = bytearray()
    for index in range(0, len(values), 128):
        metadata, data = [], []
        for block in range(index, index + 128, 32):
            items = values[block : block + 32]
            scale = max(abs(x) for x in items) / 127
            codes = [
                int(math.copysign(math.floor(abs(x / scale) + 0.5), x)) if scale else 0
                for x in items
            ]
            metadata.extend([scale, scale * sum(codes)])
            data.extend(codes)
        output.extend(encode("e", metadata) + encode("b", data))
    return bytes(output)


def command_fixture():
    # Vary block scales and make quantized codes avoid half-integer frontiers.
    pack_input = [
        [
            ((2 + (i // 32 + r) % 7) / 32) * (1 if i % 4 != 0 else -1) / GAMMA[i]
            for i in range(WIDTH)
        ]
        for r in range(ROWS)
    ]
    summed = [add(a, b) for a, b in zip(RESIDUAL, BRANCH, strict=True)]
    normed = [normalize(x) for x in summed[:ACTIVE]] + [[0.0] * WIDTH]
    post = [
        add(a, normalize(b))
        for a, b in zip(RESIDUAL[:ACTIVE], BRANCH[:ACTIVE], strict=True)
    ]
    post.extend(RESIDUAL[ACTIVE:])
    summed[ACTIVE:] = RESIDUAL[ACTIVE:]
    packed = b"".join(q8_packet(normalize(row)) for row in pack_input[:ACTIVE])
    size = ROWS * WIDTH
    packet_size = ROWS * WIDTH // 128 * 144
    packed += bytes(packet_size - len(packed))
    args = {
        "count": ("i32", encode("i", [ACTIVE, 0, 0])),
        "branch": ("f32", encode("f", flat(BRANCH))),
        "gamma": ("f32", encode("f", GAMMA)),
        "pack_input": ("f32", encode("f", flat(pack_input))),
        "residual": ("f32", encode("f", flat(RESIDUAL))),
        "post": ("f32", encode("f", flat(RESIDUAL))),
        "norm": ("f32", None),
        "packed": ("i8", None),
    }
    expected = {
        "residual": encode("f", flat(summed)),
        "post": encode("f", flat(post)),
        "norm": encode("f", flat(normed)),
        "packed": packed,
    }
    typename = {
        name: f"tensor<{len(data) // (1 if dtype == 'i8' else 4) if data else (packet_size if dtype == 'i8' else size)}x{dtype}>"
        for name, (dtype, data) in args.items()
    }
    formals = ", ".join(f"%{name}: buffer" for name in args)
    operands = ", ".join(f"%{name}" for name in args)
    types = ", ".join(typename.values())
    source = ["""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.portable.norm_then_add(%rows: index, %width: index, %strict: i1) launch(%rows_arg: index, %width_arg: index, %strict_count: i1, %epsilon: f32, %count: buffer, %branch: buffer, %gamma: buffer, %residual: buffer)
kernel.decl @llm.rmsnorm.post_add_vector(%rows: index, %physical: index, %width: index, %policy: index, %scaled: i1) launch(%rows_arg: index, %physical_arg: index, %width_arg: index, %policy_arg: index, %scaled_arg: i1, %epsilon: f32, %count: buffer, %phase: index, %control_origin: offset, %control: buffer, %delta: buffer, %residual: buffer, %gamma: buffer, %output: buffer, %scales: buffer)
kernel.decl @llm.rmsnorm.pack_canonical_q8_1_x4_rows(%rows: index, %width: index) launch(%rows_arg: index, %width_arg: index, %epsilon: f32, %count: buffer, %input: buffer, %gamma: buffer, %output: buffer)
"""]
    for name, (_, data) in args.items():
        if data:
            source.append(
                f'global.rodata.def @portable_norm.input.{name} = bytes("{data.hex()}")'
            )
    for name, data in expected.items():
        source.append(
            f'global.rodata.def @portable_norm.expected.{name} = bytes("{data.hex()}")'
        )
    for label, entries in (
        ("input", {name: data for name, (_, data) in args.items() if data}),
        ("expected", expected),
    ):
        source.append(f"func.def @portable_norm.{label}({formals}) {{")
        source.append("  %origin = index.constant 0 : offset")
        for name, data in entries.items():
            source.append(
                f"  %data_{name} = global.load @portable_norm.{label}.{name} : buffer"
            )
            source.append(f"  %size_{name} = index.constant {len(data)} : offset")
            source.append(
                f"  buffer.copy %data_{name}[%origin], %{name}[%origin], %size_{name}"
            )
        source.append("  func.return\n}")
    source.append(f"""
command.def public @portable_norm.fused() launch({formals}) {{
  %rows = index.constant {ROWS} : index
  %width = index.constant {WIDTH} : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %epsilon = scalar.constant {EPSILON:.8f} : f32
  %no = scalar.constant false : i1
  kernel.launch @llm.portable.norm_then_add[%rows, %width, %no](%rows, %width, %no, %epsilon, %count, %branch, %gamma, %post) : [index, index, i1](index, index, i1, f32, buffer, buffer, buffer, buffer)
  kernel.launch @llm.rmsnorm.post_add_vector[%rows, %rows, %width, %zero, %no](%rows, %rows, %width, %zero, %no, %epsilon, %count, %zero, %origin, %count, %branch, %residual, %gamma, %norm, %norm) : [index, index, index, index, i1](index, index, index, index, i1, f32, buffer, index, offset, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @llm.rmsnorm.pack_canonical_q8_1_x4_rows[%rows, %width](%rows, %width, %epsilon, %count, %pack_input, %gamma, %packed) : [index, index](index, index, f32, buffer, buffer, buffer, buffer)
  command.return
}}

check.scenario @portable_norm.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
""")
    for name, (dtype, data) in args.items():
        typ = typename[name]
        poison = "-99.0" if dtype == "f32" else "-99"
        if name not in expected:
            source.append(f"    %{name} = check.generate.fill value({poison}) : {typ}")
            continue
        elems = packet_size if dtype == "i8" else size
        width = 1 if dtype == "i8" else 4
        owner = f"tensor<{elems + 32}x{dtype}>"
        guard = f"tensor<16x{dtype}>"
        source.extend(
            [
                f"    %owner_{name} = check.generate.fill value({poison}) : {owner}",
                f"    %{name} = check.tensor.view %owner_{name} offset({16 * width}) : {owner} -> {typ}",
                f"    %before_{name} = check.tensor.view %owner_{name} offset(0) : {owner} -> {guard}",
                f"    %after_{name} = check.tensor.view %owner_{name} offset({(elems+16) * width}) : {owner} -> {guard}",
            ]
        )
    source.extend(
        [
            f"    check.generate<@portable_norm.input>({operands}) : ({types}) -> ()",
            f"    check.compare<@portable_norm.fused, @portable_norm.expected>({operands}) : ({types}) -> () {{",
        ]
    )
    for name, typ in typename.items():
        if name in ("residual", "post", "norm"):
            source.append(
                f"      check.expect.approximate actual(%{name}) expected(%{name}) atol(0.00002) rtol(0.00002) nan(same) : {typ}, {typ}"
            )
        else:
            source.append(
                f"      check.expect.bitwise actual(%{name}) expected(%{name}) : {typ}"
            )
        if name in expected:
            guard = f"tensor<16x{args[name][0]}>"
            for side in ("before", "after"):
                source.append(
                    f"      check.expect.bitwise actual(%{side}_{name}) expected(%{side}_{name}) : {guard}"
                )
    source.append("    }\n  }\n  check.return\n}")
    return "\n".join(source) + "\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(command_fixture(), encoding="utf-8")
