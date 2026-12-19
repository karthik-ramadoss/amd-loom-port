#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Full generic grouped expert checks against decoded scalar weight oracles.

The reference explicitly rounds both activation banks and decoded coefficients
to F16, restores row factors in F32, and uses ordinary SwiGLU. It never invokes a
production projection/grouping kernel to obtain expected values. Tolerances are
fixed before measurement: absolute .002, relative .005 for finite F32 outputs.
"""

import math
from pathlib import Path
import sys

from grouped_half_fixtures import f32, half, load

CODECS = {
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    8: (32, 34),
    6: (32, 22),
    39: (32, 17),
}


def prepare(values):
    maximum = max(map(abs, values))
    exponent = max(0, min(100, math.frexp(maximum)[1] - 1 - 13)) if maximum else 0
    inverse = 2.0**exponent
    return [half(f32(v / inverse)) for v in values], inverse


def dot(values, coefficients, inverse):
    return f32(f32(math.fsum(a * b for a, b in zip(values, coefficients))) * inverse)


def silu(value):
    exponential = math.exp(-abs(value))
    logistic = 1 / (1 + exponential) if value >= 0 else exponential / (1 + exponential)
    return f32(value * f32(logistic))


def emit_case(
    h,
    baseline,
    prep,
    c,
    d,
    f,
    x,
    t,
    tags,
    active,
    distribution,
    *,
    case_name=None,
    quantized=False,
    combine=False,
    benchmark=False,
    selection_minimum=None,
    allow_half_scale_zero=False,
    seeded=False,
    device_setup=True,
):
    # Dedicated benchmark callers keep setup in .init; correctness subjects may
    # include device initialization before the operation being checked.
    # A retained raw benchmark must keep the old producer after public policy
    # adoption; invoke the explicit zero-minimum common path, never the selector.
    if quantized and combine and selection_minimum is None:
        selection_minimum = 0
    if seeded and (not combine or selection_minimum is None):
        raise ValueError("seeded checks require the explicit common composition")
    name = f"grouped_generic_c{c}_d{d}_f{f}_x{x}_t{t}_{'_'.join(map(str,tags))}_{distribution}_a{active}"
    name = case_name or name
    emit = h.Emit()
    emit.lines = []
    ids = [((a * 13 + a // t * 7) % x) for a in range(c * t)]
    if distribution in ("concentrated", "dynamic"):
        ids = [x - 1] * (c * t)
    if benchmark and distribution == "concentrated":
        # Four hot experts keep the benchmark representative while allowing
        # eight physical binding sets to exceed 64 MiB of touched weights.
        choices = (0, x // 2, x - 2, x - 1)
        ids = [choices[a % 4] for a in range(c * t)]
    elif distribution == "invalid":
        ids[:4] = [-1, x, -2147483648, 2147483647]
    effective = [max(0, min(x - 1, e)) for e in ids]
    selected = sorted(set(effective))
    banks, sizes, setups = [], [], []
    for operand, (width, columns, tag) in enumerate(
        ((d, f, tags[0]), (d, f, tags[1]), (f, d, tags[2]))
    ):
        row_size = width // CODECS[tag][0] * CODECS[tag][1]
        stride = columns * row_size
        rows, decoded = {}, {}
        for expert in selected:
            for channel in range(4):
                wire, values = baseline.wire_row(
                    h,
                    "mxfp4" if tag == 39 else "separate",
                    tag,
                    expert,
                    channel,
                    width,
                    operand,
                )
                rows[expert, channel] = wire
                decoded[expert, channel] = (
                    values if quantized else [half(v) for v in values]
                )
        role = ("gate", "up", "down")[operand]
        setups.append(
            baseline.rows_initializer(
                emit,
                name + "." + role,
                rows,
                columns,
                stride,
                destination=role,
                extent=x * stride,
            )
        )
        banks.append(decoded)
        sizes.append(x * stride)
    inputs = [f32(((i * 7 + r * 3) % 23 - 11) / 32) for r in range(c) for i in range(d)]
    # One token loses a genuine F32 residual under half rounding; the other
    # requires power-of-two scale restoration beyond the native half range.
    if distribution == "dynamic":
        inputs = [
            f32((1.0004 if i % 2 else -1.0) * (1.0 if r == 0 else 65536.0))
            for r in range(c)
            for i in range(d)
        ]
    if distribution == "dynamic" and tags[0] == 12:
        # Q4 row coefficients are equal within each alternating pair. F16
        # preparation cancels exactly, while retaining F32 residuals would
        # create a large positive gate in the second token.
        expert = effective[t]
        row = inputs[d : 2 * d]
        narrowed, restore = prepare(row)
        assert dot(narrowed, banks[0][expert, 0], restore) == 0.0
        assert math.fsum(a * b for a, b in zip(row, banks[0][expert, 0])) > 16
    result = []
    live = active if 0 <= active <= c else 0
    for token in range(c):
        original = inputs[token * d : (token + 1) * d]
        prepared, inverse = (original, 1.0) if quantized else prepare(original)
        contraction = (
            (
                lambda values, coefficients, restore: baseline.dot(
                    h,
                    values,
                    coefficients,
                    True,
                    allow_half_scale_zero=allow_half_scale_zero,
                )
            )
            if quantized
            else dot
        )
        for slot in range(t):
            if token >= live:
                result.extend([0.0] * d)
                continue
            expert = effective[token * t + slot]
            hidden = []
            for channel in range(4):
                gate = contraction(prepared, banks[0][expert, channel], inverse)
                up = contraction(prepared, banks[1][expert, channel], inverse)
                hidden.append(f32(silu(gate) * up))
            hidden_row = [hidden[i % 4] for i in range(f)]
            down_input, down_inverse = (
                (hidden_row, 1.0) if quantized else prepare(hidden_row)
            )
            values = [
                contraction(down_input, banks[2][expert, channel], down_inverse)
                for channel in range(4)
            ]
            result.extend(values[i % 4] for i in range(d))
    params = [
        (n, "index")
        for n in (
            "C",
            "D",
            "F",
            "X",
            "T",
            "gate_tag",
            "up_tag",
            "down_tag",
            "GB",
            "UB",
            "DB",
        )
    ] + [
        ("count", "view<3xi32>"),
        ("ids", "view<[%C]x[%T]xi32>"),
        ("input", "view<[%C]x[%D]xf32>"),
        ("gate", "view<[%GB]xi8>"),
        ("up", "view<[%UB]xi8>"),
        ("down", "view<[%DB]xi8>"),
        ("output", "view<[%C]x[%T]x[%D]xf32>"),
    ]
    declaration = (
        "template.decl @llm.ffn.grouped_generic.swiglu("
        + ",".join(f"%{n}:{ty}" for n, ty in params)
        + ")\n"
    )
    constants = (c, d, f, x, t, *tags, *sizes)
    command = "  %origin=index.constant 0:offset\n" + "".join(
        f"  %{n}=index.constant {v}:index\n" for (n, _), v in zip(params, constants)
    )
    shapes = {
        "count": "3xi32",
        "ids": f"{c}x{t}xi32",
        "input": f"{c}x{d}xf32",
        "gate": f"{sizes[0]}xi8",
        "up": f"{sizes[1]}xi8",
        "down": f"{sizes[2]}xi8",
        "product": f"{c}x{t}x{d}xf32",
    }
    command += "".join(
        f"  %{role}_v=buffer.view %{role}[%origin]:buffer -> view<{shape}>\n"
        for role, shape in shapes.items()
    )
    command += (
        "  template.apply<@llm.ffn.grouped_generic.swiglu>("
        + ",".join("%" + n for n, _ in params[:11])
        + ","
        + ",".join("%" + n + "_v" for n in shapes)
        + "):("
        + ",".join(["index"] * 11 + [f"view<{shape}>" for shape in shapes.values()])
        + ")\n"
    )
    buffers = (
        [
            ("count", "i32", 3, -99),
            ("ids", "i32", c * t, -99),
            ("input", "f32", c * d, -777.0),
        ]
        + [(role, "i8", size, 99) for role, size in zip(("gate", "up", "down"), sizes)]
        + [("product", "f32", c * t * d, -991.0)]
    )
    inputs_by_role = {
        "count": prep.bytes_of([active, 0, 0], "i"),
        "ids": prep.bytes_of(ids, "i"),
        "input": prep.bytes_of(inputs, "f"),
    }
    if combine:
        weights = [
            f32(
                (0.5, -0.25, 0.0, 0.375, 0.125, -0.125, 0.0625, 0.25)[slot]
                * (1 + token % 2 / 4)
            )
            for token in range(c)
            for slot in range(t)
        ]
        inputs_by_role["weights"] = prep.bytes_of(weights, "f")
        buffers.insert(3, ("weights", "f32", c * t, -777.0))
        buffers[-1] = ("product", "f32", c * d, -991.0)
        combined = []
        seeds = []
        for token in range(c):
            for channel in range(d):
                value = 0.0
                if seeded:
                    seed = f32(
                        1
                        + math.fsum(
                            abs(
                                weights[token * t + slot]
                                * result[(token * t + slot) * d + channel]
                            )
                            for slot in range(t)
                        )
                    )
                    seeds.append(seed)
                    value = seed if token < live else 0.0
                for slot in range(t):
                    value = h.fmadd(
                        weights[token * t + slot],
                        result[(token * t + slot) * d + channel],
                        value,
                    )
                combined.append(value)
        result = combined
        if seeded:
            inputs_by_role["seed"] = prep.bytes_of(seeds, "f")
            buffers.insert(-1, ("seed", "f32", c * d, -777.0))
        if quantized or selection_minimum is not None:
            # Invoke the existing complete selected expert sequence, including
            # both split-Q8 preparations and the production weighted combine.
            declaration += "template.decl @llm.ffn.selected_experts(%C:index,%D:index,%F:index,%X:index,%T:index,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%count:buffer,%input:buffer,%ids:buffer,%weights:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%output:buffer)\n"
            selected_name = "selected_experts"
            if selection_minimum is not None:
                selected_name = "selected_experts_body_with_minimum"
                declaration = (
                    declaration.replace(
                        "@llm.ffn.selected_experts(", "@llm.ffn." + selected_name + "("
                    )
                    .replace(
                        "%DB:index,%count:buffer",
                        "%DB:index,%minimum:index,%count:buffer",
                    )
                    .replace(
                        "%output:buffer)\n",
                        "%output:buffer,%seeded:i1,%post_add:i1,%seed:buffer)\n",
                    )
                )
            command = "  %origin=index.constant 0:offset\n" + "".join(
                f"  %{n}=index.constant {v}:index\n"
                for (n, _), v in zip(params, constants)
            )
            for role, size in zip(("gate", "up", "down"), sizes):
                command += f"  %{role}_v=buffer.view %{role}[%origin]:buffer -> view<{size}xi8>\n"
            command += (
                (
                    f"  %minimum=index.constant {selection_minimum}:index\n  %no=scalar.constant false:i1\n"
                    if selection_minimum is not None
                    else ""
                )
                + ("  %yes=scalar.constant true:i1\n" if seeded else "")
                + "  template.apply<@llm.ffn."
                + selected_name
                + ">("
                + ",".join("%" + n for n, _ in params[:11])
                + (",%minimum" if selection_minimum is not None else "")
                + ",%count,%input,%ids,%weights,%gate_v,%up_v,%down_v,%product"
                + (
                    (",%yes,%no,%seed" if seeded else ",%no,%no,%product")
                    if selection_minimum is not None
                    else ""
                )
                + "):("
                + ",".join(
                    ["index"] * (12 if selection_minimum is not None else 11)
                    + ["buffer"] * 4
                    + [f"view<{size}xi8>" for size in sizes]
                    + ["buffer"]
                    + (["i1", "i1", "buffer"] if selection_minimum is not None else [])
                )
                + ")\n"
            )
        else:
            declaration += "kernel.decl @llm.routing.weighted_topk(%C:index,%D:index,%T:index) launch(%C:index,%D:index,%T:index,%count:buffer,%slots:buffer,%weights:buffer,%output:buffer)\n"
            command = (
                f"  %slots_bytes=index.constant {c*t*d*4}:offset\n  %slots=buffer.alloca<global> align(16) %slots_bytes:buffer\n"
                + command.replace("%product", "%slots")
            )
            command += "  kernel.launch @llm.routing.weighted_topk[%C,%D,%T](%C,%D,%T,%count,%slots,%weights,%product):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)\n"
    elif quantized:
        raise ValueError("the complete selected baseline includes weighted combine")
    for setup in setups:
        buffers += setup.buffers
        inputs_by_role.update(setup.inputs)
    return (
        declaration
        + "".join(emit.lines)
        + prep.scenario(
            name,
            buffers,
            inputs_by_role,
            {"product": prep.bytes_of(result, "f")},
            ("".join(setup.command for setup in setups) if device_setup else "")
            + command,
            approximate=("product",),
            tolerances={"product": (0.002, 0.005)},
            inactive=(c - live) * (1 if combine else t) * d,
            inactive_numeric_zero=True,
            initializers=(
                "" if device_setup else "".join(setup.expected for setup in setups)
            ),
            expected_initializers=(
                "".join(setup.expected for setup in setups) if device_setup else ""
            ),
            benchmark=benchmark,
        )
    )


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "generic_math")
    baseline = load(paths["baseline_fixtures.py"], "generic_baseline")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    prep = load(paths["preparation_subjects_fixtures.py"], "generic_preparation")
    cases = [
        (1, 512, 512, 32, 6, (12, 13, 14), 1, "spread"),
        (1, 512, 512, 256, 6, (13, 12, 8), 1, "invalid"),
        (2, 512, 512, 64, 8, (8, 6, 39), 2, "dynamic"),
        (8, 1024, 512, 64, 8, (12, 12, 14), 5, "invalid"),
        (2, 512, 512, 32, 6, (12, 13, 14), 2, "dynamic"),
        (1, 3072, 512, 32, 4, (39, 14, 6), 1, "concentrated"),
        # Two adjacent tiles share the final expert, with padding in the
        # second tile and inactive tokens in the input packet.
        (17, 1024, 512, 60, 8, (14, 12, 39), 13, "concentrated"),
        # Seventy-two assignments give the second panel one live wave slice.
        (17, 1024, 512, 64, 8, (39, 39, 39), 9, "concentrated"),
        (17, 2048, 1408, 60, 4, (12, 12, 6), 15, "invalid"),
        (17, 2048, 1408, 60, 4, (12, 12, 8), 15, "spread"),
        (17, 1024, 512, 64, 4, (13, 13, 13), 17, "spread"),
        (17, 1024, 512, 64, 4, (8, 8, 8), 17, "spread"),
        (1, 3584, 2560, 64, 8, (12, 12, 14), 1, "concentrated"),
        (1, 512, 3072, 32, 4, (14, 39, 13), 1, "concentrated"),
        (1, 512, 512, 32, 6, (12, 13, 14), 0, "spread"),
        (2, 512, 512, 64, 6, (6, 8, 12), 1, "concentrated"),
        (1, 512, 512, 32, 6, (12, 13, 14), -1, "spread"),
        (1, 512, 512, 32, 6, (12, 13, 14), 2, "spread"),
    ]
    text = "".join(emit_case(h, baseline, prep, *case) for case in cases)
    declarations = set()
    lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith("template.decl"):
            if line in declarations:
                continue
            declarations.add(line)
        lines.append(line)
    Path(sys.argv[-1]).write_text(baseline.rows_kernel() + "".join(lines))


if __name__ == "__main__":
    main()
