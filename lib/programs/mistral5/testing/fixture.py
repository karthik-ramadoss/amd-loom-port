# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Emit shared CPU execution and portable offline-materialization scenarios."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import struct
import sys

CASES = (
    ("prefill", 5, 131, 3, 0, ("seed", 2, 4)),
    ("decode", 1, 3072, 1, 0, (1, "seed", 4)),
    ("hc_mix_f32", 4, 20, 2, 1, ("seed", 2, 3)),
    ("hc_mix_f16", 1, 132, 1, 2, (4, "seed", 4)),
    ("shortcut_read", 3, 7, 2, 0, (0,)),
    ("zero_active", 2, 17, 0, 2, (4,)),
    ("invalid_count", 2, 17, 3, 1, ("seed", 4)),
)
GUARD = struct.pack("<4I", 0x7FC12345, 0x80000000, 0x41300000, 0x6E45B2F1)
ARG_NAMES = (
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


def fbytes(values):
    return b"".join(struct.pack("<f", value) for value in values)


def initializer(root, payloads):
    lines = [
        f'global.rodata.def @{root}.{name} = bytes("{data.hex()}")'
        for name, data in payloads.items()
    ]
    args = ", ".join(f"%{name}: buffer" for name in ARG_NAMES)
    lines += [f"func.def @{root}({args}) {{", "  %zero = index.constant 0 : offset"]
    for name, data in payloads.items():
        lines.extend(
            (
                f"  %n_{name} = index.constant {len(data)} : offset",
                f"  %p_{name} = global.load @{root}.{name} : buffer",
                f"  buffer.copy %p_{name}[%zero], %{name}[%zero], %n_{name}",
            )
        )
    return "\n".join(lines + ["  func.return", "}"])


def fixture(oracle, name, rows, width, count, encoding, modes):
    root = f"wide_residual.{name}"
    live = count if 0 <= count <= rows else 0
    embedding = [
        [
            (((c * 7 + r * 19) % 41) - 20) / 8.0 if r < live else float("nan")
            for c in range(width)
        ]
        for r in range(rows)
    ]
    update = [
        [
            (((c * 11 + r * 3) % 29) - 14) / 16.0 if r < live else float("nan")
            for c in range(width)
        ]
        for r in range(rows)
    ]
    state = [
        [
            [
                (((c * 3 + r + s * 9) % 31) - 15) / 8.0 if r < live else float("nan")
                for c in range(width)
            ]
            for s in range(3)
        ]
        for r in range(rows)
    ]
    gamma = [1.0 + (c % 9 - 4) / 32.0 for c in range(width)]
    rw, ww, keep = oracle.coefficients(encoding)[:3]
    payloads = dict(
        count=struct.pack("<3i", count, 0, 0),
        embedding=fbytes(x for row in embedding for x in row),
        update=fbytes(x for row in update for x in row),
        reads=fbytes(rw),
        writes=fbytes(ww),
        retention=keep,
        gamma=fbytes(gamma),
        state=fbytes(x for row in state for stream in row for x in stream) + GUARD,
        output=fbytes([-88.0] * (rows * width)) + GUARD,
    )
    expected_state, expected_output = oracle.model(
        embedding, update, state, gamma, count, encoding, modes
    )
    expected = dict(
        state=fbytes(x for row in expected_state for stream in row for x in stream),
        output=fbytes(x for row in expected_output for x in row),
    )

    args = ", ".join(f"%{name}: buffer" for name in ARG_NAMES)
    launch = [
        f"command.def @{root}.actual() launch({args}) {{",
        f"  %rows = index.constant {rows} : index",
        f"  %width = index.constant {width} : index",
        f"  %encoding = index.constant {encoding} : index",
        f"  %baked = scalar.constant {str(bool(encoding)).lower()} : i1",
        f"  %epsilon = scalar.constant {oracle.EPSILON} : f32",
    ]
    for i, mode in enumerate(modes):
        if mode == "seed":
            launch.append(
                "  template.apply<@llm.mistral5.wide_residual_seed>(%rows, %width, %count, %embedding, %state) : (index, index, buffer, buffer, buffer)"
            )
        else:
            launch += [
                f"  %mode_{i} = index.constant {mode} : index",
                f"  template.apply<@llm.mistral5.wide_residual>(%rows, %width, %mode_{i}, %encoding, %baked, %epsilon, %count, %update, %reads, %writes, %retention, %gamma, %state, %output) : (index, index, index, index, i1, f32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)",
            ]
    launch += ["  command.return", "}"]
    types = {key: f"tensor<{len(value)}xi8>" for key, value in payloads.items()}
    tensors = ", ".join(types.values())
    values = ", ".join("%" + k for k in ARG_NAMES)
    check = [
        f"check.scenario @{root} {{",
        "  check.trial[1](%trial: index, %entropy: check.entropy) {",
        *(
            f"    %{key} = check.generate.fill value(85) : {kind}"
            for key, kind in types.items()
        ),
        f"    check.generate<@{root}.init>({values}) : ({tensors}) -> ()",
    ]
    assertions = []
    for key, lanes in (("state", 3), ("output", 1)):
        elements = rows * width * lanes
        active = live * width * lanes
        kind = types[key]
        for suffix, offset, length, comparison in (
            ("active", 0, active, "approximate"),
            ("inactive", active * 4, elements - active, "bitwise"),
            ("guard", elements * 4, 4, "bitwise"),
        ):
            if not length:
                continue
            sub = f"%{key}_{suffix}"
            view_type = f"tensor<{length}xf32>"
            check.append(
                f"    {sub} = check.tensor.view %{key} offset({offset}) : {kind} -> {view_type}"
            )
            tol = (
                " atol(0.00005) rtol(0.00005) nan(same)"
                if comparison == "approximate"
                else ""
            )
            assertions.append(
                f"      check.expect.{comparison} actual({sub}) expected({sub}){tol} : {view_type}, {view_type}"
                if tol
                else f"      check.expect.bitwise actual({sub}) expected({sub}) : {view_type}"
            )
    check.append(
        f"    check.compare<@{root}.actual, @{root}.expected>({values}) : ({tensors}) -> () {{"
    )
    check.extend(assertions + ["    }", "  }", "  check.return", "}"])
    return "\n\n".join(
        [
            initializer(root + ".init", payloads),
            "\n".join(launch),
            initializer(root + ".expected", expected),
            "\n".join(check),
        ]
    )


def main():
    oracle_path, program, output = sys.argv[1:]
    spec = spec_from_file_location("oracle", oracle_path)
    oracle = module_from_spec(spec)
    spec.loader.exec_module(oracle)
    declarations = [
        line
        for line in Path(program).read_text().splitlines()
        if line.startswith("template.decl ")
    ]
    Path(output).write_text(
        "\n\n".join([*declarations, *(fixture(oracle, *case) for case in CASES)]) + "\n"
    )


if __name__ == "__main__":
    main()
