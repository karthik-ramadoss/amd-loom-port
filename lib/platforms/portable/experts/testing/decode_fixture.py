# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate routed singleton checks with a scalar F64 reference."""

import math
import struct
from pathlib import Path
import sys

from mma_fixture import weights


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def split_q8(values):
    """Scalar reconstruction of the split Q8 activation packet."""
    unpacked = []
    for offset in range(0, len(values), 32):
        group = values[offset : offset + 32]
        scale = max(map(abs, group)) / 127
        if not scale:
            unpacked.extend(group)
            continue
        half_scale = struct.unpack("<e", struct.pack("<e", scale))[0]
        unpacked.extend(
            math.copysign(math.floor(abs(value / scale) + 0.5), value) * half_scale
            for value in group
        )
    return tuple(unpacked)


def expert_bank(name, role, tag, experts, rows, width, selected, operand):
    # Give each row of a four-row tile different weights. Unselected experts
    # retain their poison fill, including the half scale in each unused block.
    samples, setup, vectors = [], [], {}
    for expert in selected:
        key = f"{role}_{expert}"
        patterns = [weights(tag, expert * 7 + p * 3 + operand, width) for p in range(4)]
        raw = b"".join(pattern[0] for pattern in patterns)
        vectors[expert] = tuple(pattern[1] for pattern in patterns)
        samples.append(
            f'global.rodata.def @{name}.{key} = align(16) bytes("{raw.hex()}")\n'
        )
        setup.append(f"""
  %{key}_data = global.load @{name}.{key} : buffer
  %{key}_origin = index.constant {expert * rows * len(raw) // 4} : offset
  %{key}_step = index.constant {len(raw)} : offset
  %{key}_tiles = index.constant {rows // 4} : index
  scf.for %{key}_i = [%start to %{key}_tiles step %one] {{
    %{key}_local = index.scale %{key}_i, %{key}_step : index, offset -> offset
    %{key}_at = index.add %{key}_origin, %{key}_local : offset
    buffer.copy %{key}_data[%zero], %{role}[%{key}_at], %{key}_step
  }}
""")
    row_bytes = len(weights(tag, 0, width)[0])
    return "".join(samples), "".join(setup), vectors, experts * rows * row_bytes


def case(
    subject,
    scenario,
    pack,
    name,
    experts,
    top,
    width,
    tags,
    *,
    sigmoid=False,
    active=True,
):
    d = 2048
    name = f"portable_decode_{name}"
    s = subject(name, scenario)
    x = tuple(((i * 13 + i // 32 * 7) % 17 - 6) / 256 for i in range(d))
    logits = [((e * 19) % experts) / 16 for e in range(experts)]
    bias = [(4 - e % 9) / 16 for e in range(experts)]
    probabilities = [
        1 / (1 + math.exp(-z)) if sigmoid else math.exp(z - max(logits)) for z in logits
    ]
    selected = sorted(
        range(experts),
        key=lambda e: (-(probabilities[e] + (bias[e] if sigmoid else 0)), e),
    )[:top]
    total = math.fsum(probabilities[e] for e in selected)
    routing = [probabilities[e] / total for e in selected]

    rodata, init, sizes, banks = [], [], {}, {}
    for role, tag, rows, columns, seed in zip(
        ("gate", "up", "down"),
        tags,
        (width, width, d),
        (d, d, width),
        (3, 13, 19),
        strict=True,
    ):
        declarations, code, vectors, size = expert_bank(
            name, role, tag, experts, rows, columns, selected if active else (), seed
        )
        rodata.append(declarations)
        init.append(code)
        sizes[role] = size
        banks[role] = vectors

    residual = [((i * 11) % 23 - 11) / 64 for i in range(d)]
    output = residual.copy()
    if active:
        hidden = {}
        packed_x = split_q8(x)
        for e in selected:
            a = [dot(packed_x, row) for row in banks["gate"][e]]
            b = [dot(packed_x, row) for row in banks["up"][e]]
            hidden[e] = split_q8(
                tuple(g / (1 + math.exp(-g)) * u for g, u in zip(a, b)) * (width // 4)
            )
        reduced = [
            math.fsum(
                w * dot(hidden[e], banks["down"][e][p])
                for e, w in zip(selected, routing)
            )
            for p in range(4)
        ]
        output = [r + reduced[i % 4] for i, r in enumerate(residual)]

    s.constants_of(
        C=1,
        D=d,
        F=width,
        X=experts,
        T=top,
        gt=tags[0],
        ut=tags[1],
        dt=tags[2],
        GB=sizes["gate"],
        UB=sizes["up"],
        DB=sizes["down"],
    )
    s.constants_of("offset", origin=0)
    s.body += "  %no = scalar.constant false : i1\n  %yes = scalar.constant true : i1\n"
    s.views(
        router="view<[%X]x[%D]xf32>",
        gate="view<[%GB]xi8>",
        up="view<[%UB]xi8>",
        down="view<[%DB]xi8>",
    )
    if sigmoid:
        views, types = s.views(
            count="view<3xi32>",
            input="view<[%C]x[%D]xf32>",
            bias="view<[%X]xf32>",
            ids="view<[%C]x[%T]xi32>",
            routing="view<[%C]x[%T]xf32>",
        )
        s.template(
            "llm.routing.sigmoid_bias_top4",
            "C D X T".split(),
            views[:2] + ["router_view"] + views[2:],
            types[:2] + ["view<[%X]x[%D]xf32>"] + types[2:],
        )
    else:
        s.template(
            "llm.ffn.route_softmax",
            "C D F X T".split(),
            "count input router_view ids routing".split(),
            ["buffer", "buffer", "view<[%X]x[%D]xf32>", "buffer", "buffer"],
        )
    s.template(
        "llm.ffn.selected_experts_body",
        "C D F X T gt ut dt GB UB DB".split(),
        "count input ids routing gate_view up_view down_view out no yes out".split(),
        ["buffer"] * 4
        + [
            "view<[%GB]xi8>",
            "view<[%UB]xi8>",
            "view<[%DB]xi8>",
            "buffer",
            "i1",
            "i1",
            "buffer",
        ],
    )
    result = {"out": pack(output)}
    if active:
        result.update(ids=pack(selected, "i"), routing=pack(routing))
    else:
        result.update(ids=pack([0] * top, "i"), routing=pack([0.0] * top))
    # Dyadic scores with one nonzero router coefficient per row make ties and
    # ranking reproducible. Distinct nonzero FFN activations exercise all blocks.
    router = pack(value for z in logits for value in (z / x[0], *([0.0] * (d - 1))))
    setup = "  %start = index.constant 0 : index\n  %one = index.constant 1 : index\n  %zero = index.constant 0 : offset\n"
    return "".join(rodata) + s.emit(
        [
            ("count", "i32", 3, 0),
            ("input", "f32", d, 0.0),
            ("router", "f32", experts * d, 0.0),
            ("bias", "f32", experts, 0.0),
            ("ids", "i32", top, -999),
            ("routing", "f32", top, -999.0),
            *((role, "i8", size, -1) for role, size in sizes.items()),
            ("out", "f32", d, -77.0),
        ],
        {
            "count": pack([int(active), 0, 0], "i"),
            "input": pack(x),
            "router": router,
            "bias": pack(bias),
            "out": pack(residual),
        },
        result,
        (("out", (0.0001, 0.0001)), ("routing", (0.00001, 0.00001))) if active else (),
        initializers=setup + "".join(init),
        unchecked=tuple(sizes),
    )


def main():
    output, root = map(Path, sys.argv[1:])
    sys.path.insert(0, str(root / "tools/bench"))
    from fixture_support import Subject, fixture_scenario, pack

    cases = (
        ("qwen", 128, 8, 768, (12, 12, 14), False, True),
        ("lfm", 32, 4, 1536, (12, 12, 14), True, True),
        ("lfm64", 64, 4, 1536, (12, 12, 14), True, True),
        ("tail", 5, 2, 512, (14, 8, 12), False, True),
        ("q8", 4, 2, 512, (8, 14, 8), False, True),
        ("inactive", 4, 2, 512, (8, 14, 8), False, False),
    )
    scenario = fixture_scenario(root)
    lines = "\n".join(
        case(Subject, scenario, pack, *c[:5], sigmoid=c[5], active=c[6]) for c in cases
    ).splitlines()
    declarations = dict.fromkeys(
        line for line in lines if line.startswith("template.decl ")
    )
    bodies = (line for line in lines if not line.startswith("template.decl "))
    output.write_text("\n".join((*declarations, *bodies, "")))


if __name__ == "__main__":
    main()
