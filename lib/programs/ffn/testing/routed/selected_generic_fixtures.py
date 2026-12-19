#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Explicit-minimum common selection checks, using maintained independent oracles."""

from pathlib import Path
import re
import sys

paths = {Path(p).name: p for p in sys.argv[1:-1]}
sys.path.insert(0, str(Path(paths["grouped_generic_fixtures.py"]).parent))
import grouped_generic_fixtures as generic

h = generic.load(paths["fixtures.py"], "selected_generic_math")
baseline = generic.load(paths["baseline_fixtures.py"], "selected_generic_baseline")
sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
prep = generic.load(paths["preparation_subjects_fixtures.py"], "selected_generic_prep")
chunks = [baseline.rows_kernel()]
for capacity, minimum, active in [(16, 17, 16), (17, 0, 17), (17, 64, 17)] + [
    (17, 17, n) for n in (-1, 0, 1, 16, 17, 18)
]:
    # The oracle chooses the declared numerical policy from immutable count facts,
    # independently of the target's storage-backed dispatch calculation.
    grouped = minimum > 0 and capacity >= minimum and minimum <= active <= capacity
    suffix = str(active) if active >= 0 else "negative"
    chunks.append(
        generic.emit_case(
            h,
            baseline,
            prep,
            capacity,
            2048,
            768,
            128,
            8,
            (12, 12, 14),
            active,
            "spread",
            case_name=f"selected_generic_c{capacity}_m{minimum}_a{suffix}",
            quantized=not grouped,
            combine=True,
            benchmark=True,
            selection_minimum=minimum,
        )
    )
# Exercise the codec-independent occupied-row clipping used by large top-8
# routed prefill without allocating a full model-sized token packet.
chunks.append(
    generic.emit_case(
        h,
        baseline,
        prep,
        17,
        2048,
        512,
        256,
        8,
        (12, 12, 13),
        17,
        "spread",
        case_name="selected_generic_compact_top8_mixed",
        quantized=False,
        combine=True,
        benchmark=True,
        selection_minimum=17,
    )
)
# Mid-sized top-8 buckets mix full waves with a padded last wave. Use
# independent gate/up codecs and an inactive token tail in the public path.
chunks.append(
    generic.emit_case(
        h,
        baseline,
        prep,
        33,
        1024,
        512,
        128,
        8,
        (39, 14, 12),
        23,
        "concentrated",
        case_name="selected_generic_compact_top8_partial_wave",
    )
)
# Every ACTUAL large down-product entry must leave complete dirty scratch
# untouched when unselected. Indirect profile grid metadata alone can be unknown.
program = Path(paths["grouped_generic_experts.loom"]).read_text()
producer = program[
    program.index("template.def<@llm.ffn.grouped_generic.down_products>") :
]
producer = producer[producer.index("  %origin =") : producer.index("  template.return")]
producer = (
    "\n".join(
        line
        for line in producer.splitlines()
        if "template.apply<@llm.ffn.grouped_half.workspace>" not in line
    )
    + "\n"
)
assert (
    producer.count("kernel.launch ")
    + producer.count("template.apply<@llm.ffn.grouped_generic.launch_large>")
    == 7
)
declarations = (
    "\n".join(
        line
        for line in program.splitlines()
        if line.startswith("kernel.decl ")
        and "_large(" in line
        or line.startswith(
            (
                "template.decl @llm.ffn.grouped_generic.launch_large(",
                "template.decl @llm.ffn.grouped_generic.occupied_grid(",
            )
        )
    )
    + "\n"
)
c, d, f, x, t = 17, 2048, 768, 128, 8
assignments = c * t
g = ((assignments + min(assignments, x) * 63 + 63) // 64) * 64
q = g // 64
gb = x * f * (d // 256) * 144
db = x * d * (f // 256) * 210
buffers = [
    ("count", "i32", 3, 99),
    ("ids", "i32", assignments, 99),
    ("input", "f32", c * d, 99.0),
    ("gate", "i8", gb, 99),
    ("up", "i8", gb, 99),
    ("down", "i8", db, 99),
    ("counts", "i32", x, 99),
    ("offsets", "i32", x, 99),
    ("inverse", "i32", g, 99),
    ("forward", "i32", assignments, 99),
    ("tiles", "i32", q, 99),
    ("occupied", "i32", 1, 99),
    ("token_half", "f16", c * d, 99.0),
    ("token_factors", "f32", c * 2, 99.0),
    ("activated", "f32", g * f, 99.0),
    ("down_half", "f16", g * f, 99.0),
    ("down_factors", "f32", g * 2, 99.0),
    ("down_products", "f32", g * d, 99.0),
    ("product", "f32", assignments * d, 99.0),
]
constants = dict(
    C=c,
    D=d,
    F=f,
    X=x,
    T=t,
    GB=gb,
    UB=gb,
    DB=db,
    G=g,
    Q=q,
    gate_tag=12,
    up_tag=12,
    down_tag=14,
    minimum=17,
)
command = "".join(
    f"  %{key}=index.constant {value}:index\n" for key, value in constants.items()
)
command += "  %view_origin=index.constant 0:offset\n"
command += "  %activation_limit=scalar.constant 0.0:f32\n"
for role, shape in (
    ("count", "3xi32"),
    ("ids", "[%C]x[%T]xi32"),
    ("input", "[%C]x[%D]xf32"),
    ("gate", "[%GB]xi8"),
    ("up", "[%UB]xi8"),
    ("down", "[%DB]xi8"),
    ("product", "[%C]x[%T]x[%D]xf32"),
):
    command += (
        f"  %{role}_borrow=buffer.view %{role}[%view_origin]:buffer -> view<{shape}>\n"
    )
for role in ("count", "ids", "input", "gate", "up", "down"):
    producer = re.sub(
        r"%" + role + r"(?![a-zA-Z0-9_])", "%" + role + "_borrow", producer
    )
producer = re.sub(r"%output(?![a-zA-Z0-9_])", "%product_borrow", producer)
for active in (-1, 1, 18):
    suffix = str(active) if active >= 0 else "negative"
    chunks.append(
        declarations
        + prep.scenario(
            f"selected_large_skips_a{suffix}",
            buffers,
            {"count": prep.bytes_of([active, 0, 0], "i")},
            {},
            command + producer,
        )
    )

# Flint's actual top6 seeded-combine boundary uses the same common evaluator.
# Nonzero immutable seeds are sized from independent logical term magnitudes,
# so omitting/aliasing the seed cannot hide inside the numerical tolerance.
for active in (-1, 0, 1, 17, 18):
    suffix = str(active) if active >= 0 else "negative"
    chunks.append(
        generic.emit_case(
            h,
            baseline,
            prep,
            17,
            2048,
            512,
            256,
            6,
            (12, 12, 12),
            active,
            "spread",
            case_name=f"selected_seeded_c17_a{suffix}",
            quantized=active != 17,
            combine=True,
            selection_minimum=17,
            allow_half_scale_zero=True,
            seeded=True,
        )
    )

seen, lines = set(), []
for line in "\n".join(chunks).splitlines(keepends=True):
    if line.startswith(("kernel.decl ", "template.decl ")):
        if line in seen:
            continue
        seen.add(line)
    lines.append(line)
Path(sys.argv[-1]).write_text("".join(lines))
