# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Emit real-shape wide-residual benchmarks without embedding large payloads."""

from pathlib import Path
import sys

CASES = (
    ("prefill", 512, 3072, 0, ("seed", 2, 4)),
    ("decode", 1, 3072, 0, (1, "seed", 4)),
    ("hc_mix_f32", 512, 3072, 1, ("seed", 2, 3)),
    ("hc_mix_f16", 1, 3072, 2, (4, "seed", 4)),
)

ARGS = (
    "count",
    "embedding",
    "update",
    "reads",
    "writes",
    "retention",
    "gamma",
    "state",
    "output",
)


def emit_case(name, rows, width, encoding, modes):
    root = f"wide_residual.benchmark.{name}"
    args = ", ".join(f"%{arg}: buffer" for arg in ARGS)
    body = [
        f"command.def @{root}.actual() launch({args}) {{",
        f"  %rows = index.constant {rows} : index",
        f"  %width = index.constant {width} : index",
        f"  %encoding = index.constant {encoding} : index",
        f"  %baked = scalar.constant {str(bool(encoding)).lower()} : i1",
        "  %epsilon = scalar.constant 0.00001 : f32",
    ]
    for index, mode in enumerate(modes):
        if mode == "seed":
            body.append(
                "  template.apply<@llm.mistral5.wide_residual_seed>(%rows, %width, %count, %embedding, %state) : (index, index, buffer, buffer, buffer)"
            )
        else:
            body.extend(
                (
                    f"  %mode_{index} = index.constant {mode} : index",
                    f"  template.apply<@llm.mistral5.wide_residual>(%rows, %width, %mode_{index}, %encoding, %baked, %epsilon, %count, %update, %reads, %writes, %retention, %gamma, %state, %output) : (index, index, index, index, i1, f32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)",
                )
            )
    body.extend(("  command.return", "}"))

    elements = rows * width
    state_elements = 3 * elements
    retention_type = "tensor<18xi8>" if encoding == 2 else "tensor<36xi8>"
    types = (
        "tensor<3xi32>",
        f"tensor<{elements}xf32>",
        f"tensor<{elements}xf32>",
        "tensor<3xf32>",
        "tensor<3xf32>",
        retention_type,
        f"tensor<{width}xf32>",
        f"tensor<{state_elements}xf32>",
        f"tensor<{elements}xf32>",
    )
    declarations = ", ".join(f"%{arg}: buffer" for arg in ARGS)
    values = ", ".join(f"%{arg}" for arg in ARGS)
    signature = ", ".join(types)
    scenario = [
        f"func.def @{root}.noop({declarations}) {{ func.return }}",
        f"check.scenario @{root} {{",
        '  check.requires<hal.amdgpu.target> {target = "gfx1151"}',
        "  check.trial[1](%trial: index, %entropy: check.entropy) {",
        f"    %count = check.generate.fill value({rows}) : {types[0]}",
        f"    %embedding = check.generate.fill value(0.25) : {types[1]}",
        f"    %update = check.generate.fill value(-0.125) : {types[2]}",
        f"    %reads = check.generate.fill value(0.5) : {types[3]}",
        f"    %writes = check.generate.fill value(0.75) : {types[4]}",
        f"    %retention = check.generate.fill value(1) : {types[5]}",
        f"    %gamma = check.generate.fill value(1.0) : {types[6]}",
        f"    %state = check.generate.fill value(0.125) : {types[7]}",
        f"    %output = check.generate.fill value(-99.0) : {types[8]}",
        f"    check.compare<@{root}.actual, @{root}.noop>({values}) : ({signature}) -> () {{",
        f"      check.expect.bitwise actual(%count) expected(%count) : {types[0]}",
        f"      check.expect.bitwise actual(%embedding) expected(%embedding) : {types[1]}",
        f"      check.expect.bitwise actual(%update) expected(%update) : {types[2]}",
        f"      check.expect.bitwise actual(%reads) expected(%reads) : {types[3]}",
        f"      check.expect.bitwise actual(%writes) expected(%writes) : {types[4]}",
        f"      check.expect.bitwise actual(%retention) expected(%retention) : {types[5]}",
        f"      check.expect.bitwise actual(%gamma) expected(%gamma) : {types[6]}",
        "    }",
        "  }",
        "  check.return",
        "}",
        f"check.benchmark<@{root}> @bench_wide_residual_{name}",
    ]
    return "\n".join((*body, "", *scenario))


def main():
    program, output = sys.argv[1:]
    declarations = [
        line
        for line in Path(program).read_text().splitlines()
        if line.startswith("template.decl ")
    ]
    Path(output).write_text(
        "\n\n".join([*declarations, *(emit_case(*case) for case in CASES)]) + "\n"
    )


if __name__ == "__main__":
    main()
