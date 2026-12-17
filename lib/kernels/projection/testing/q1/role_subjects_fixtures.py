#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Current canonical Q1 subjects at two actual K/V role shapes.

Logical host data/absolute budgets reuse the independent Q1 fixture. An isolated
last-group case additionally checks the current integer-code/F32-scale policy
exactly. No target arithmetic or production decoder is defined by this fixture.
"""

from pathlib import Path
import struct
import sys

from contraction_fixtures import data, f32, half

HEADER = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
template.decl @llm.projection.project_packed(%policy:index,%tag:index,%rows:index,%capacity:index,%K:index,%N:index,%bytes:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%product:buffer)
template.decl @llm.projection.policy_rows(%profile:index,%rows:index,%K:index,%N:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%product:buffer)
template.decl @llm.projection.prepare_canonical_prefix(%rows:index,%K:index,%count:buffer,%input:buffer,%packed:buffer)
"""


def constants(capacity, width, size, fixed=-1, columns=1024):
    return f"""  %policy = index.constant 1 : index
  %tag = index.constant 41 : index
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {size} : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %fixed = scalar.constant {fixed} : i32
"""


def prepared_command(capacity, width, size, columns):
    # Canonical packed projection does not read the count argument. Bind a
    # statically fixed count and an existing read-only packet buffer explicitly.
    return (
        constants(capacity, width, size, fixed=capacity, columns=columns)
        + """  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.project_packed>(%policy,%tag,%C,%C,%K,%N,%B,%zero,%fixed,%origin,%packed,%packed,%w,%product) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%B]xi8>,buffer)
"""
    )


def role_cases(scenario, capacity, width, columns=1024):
    weight, packet, inputs, gold, budget = data(capacity, width, columns, "general")
    assert len(weight) == width // 128 * 18 * columns
    packet_stride = width // 128 * 144
    text = []
    for active in ((0, 1) if capacity == 1 else (0, 1, 7, 8)):
        expected = gold[: active * columns * 4] + bytes(
            (capacity - active) * columns * 4
        )
        packets = packet[: active * packet_stride] + bytes(
            (capacity - active) * packet_stride
        )
        raw_input = inputs[: active * width * 4] + struct.pack("<I", 0x7FC11223) * (
            (capacity - active) * width
        )
        count = struct.pack("<iii", active, -777, 888)
        name = f"q1_role_c{capacity}_a{active}_k{width}_n{columns}"
        text.append(
            scenario(
                name + "_prepared",
                [
                    ("weight", "i8", len(weight), 83),
                    ("packed", "i8", len(packets), 71),
                    ("product", "f32", capacity * columns, -999.0),
                ],
                {"weight": weight, "packed": packets},
                {"product": expected},
                prepared_command(capacity, width, len(weight), columns),
                benchmark=capacity == active == 1,
                approximate=("product",),
                inactive=(capacity - active) * columns,
                tolerances={"product": (budget, 0.0)},
            )
        )
        body = (
            constants(capacity, width, len(weight), columns=columns)
            + """  %w = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.policy_rows>(%policy,%C,%K,%N,%tag,%B,%count,%input,%w,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
"""
        )
        text.append(
            scenario(
                name + "_complete",
                [
                    ("weight", "i8", len(weight), 83),
                    ("input", "i8", len(raw_input), 71),
                    ("count", "i32", 3, -222),
                    ("product", "f32", capacity * columns, -999.0),
                ],
                {"weight": weight, "input": raw_input, "count": count},
                {"product": expected},
                body,
                benchmark=capacity == active == 1,
                approximate=("product",),
                inactive=(capacity - active) * columns,
                tolerances={"product": (budget, 0.0)},
            )
        )
        # Observe the same complete producer's packet policy in its own untimed
        # companion, without replacing the measured public policy_rows command.
        text.append(
            scenario(
                name + "_packet",
                [
                    ("input", "i8", len(raw_input), 71),
                    ("count", "i32", 3, -222),
                    ("packed", "i8", len(packets), 55),
                ],
                {"input": raw_input, "count": count},
                {"packed": packets},
                constants(capacity, width, len(weight), columns=columns)
                + "  template.apply<@llm.projection.prepare_canonical_prefix>(%C,%K,%count,%input,%packed) : (index,index,buffer,buffer,buffer)\n",
            )
        )
    return "".join(text)


def policy_case(scenario, width):
    """One nonzero final group: exact integer sum and two scalar F32 products."""
    weight, _, _, _, _ = data(1, width, 1024, "general")
    packed = bytearray(width // 128 * 144)
    group = width // 32 - 1
    packet, quarter = divmod(group, 4)
    dx = half(0.3333)
    codes = [((i * 11 + 7) % 253) - 126 for i in range(32)]
    codes[0], codes[-1] = 127, -127
    metadata = packet * 144 + quarter * 4
    payload = packet * 144 + 16 + quarter * 32
    struct.pack_into("<ee", packed, metadata, dx, half(sum(codes) * dx))
    packed[payload : payload + 32] = bytes(q & 255 for q in codes)
    expected, differences = [], [0, 0, 0]
    for column in range(1024):
        at = (column * (width // 128) + group // 4) * 18
        dw = struct.unpack_from("<e", weight, at)[0]
        signs = [
            1 if weight[at + 2 + quarter * 4 + i // 8] >> (i % 8) & 1 else -1
            for i in range(32)
        ]
        z = sum(s * q for s, q in zip(signs, codes))
        value = f32(f32(float(z)) * f32(dw * dx))
        # Accumulation begins at +0.0; additions of zero canonicalize -0 here.
        value = f32(0.0 + value)
        expected.append(value)
        reversed_signs = [
            1 if weight[at + 2 + quarter * 4 + i // 8] >> (7 - i % 8) & 1 else -1
            for i in range(32)
        ]
        wrong = [
            f32(sum(s * q for s, q in zip(reversed_signs, codes)) * f32(dw * dx)),
            f32(z * f32(dw * half(sum(codes) * dx))),
            f32(z * half(dw * dx)),
        ]
        for i, other in enumerate(wrong):
            differences[i] += struct.pack("<f", other) != struct.pack("<f", value)
    assert all(differences), differences
    return scenario(
        f"q1_role_policy_k{width}_n1024",
        [
            ("weight", "i8", len(weight), 83),
            ("packed", "i8", len(packed), 71),
            ("product", "f32", 1024, -999.0),
        ],
        {"weight": weight, "packed": bytes(packed)},
        {"product": struct.pack("<1024f", *expected)},
        prepared_command(1, width, len(weight), 1024),
    )


def main():
    helper, destination = sys.argv[1:]
    sys.path.insert(0, str(Path(helper).parent))
    from preparation_subjects_fixtures import scenario

    text = [HEADER]
    for width in (2048, 2560):
        for capacity in (1, 8):
            text.append(role_cases(scenario, capacity, width))
        text.append(policy_case(scenario, width))
    text.append(role_cases(scenario, 1, 2048, 6144))
    text.append(role_cases(scenario, 1, 2560, 1536))
    Path(destination).write_text("".join(text))


if __name__ == "__main__":
    main()
