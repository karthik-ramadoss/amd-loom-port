# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Replay measured expert occupancies with synthetic Q4_K weights and F64 goldens.

Run this script with grouped_generic.loom, mma_qwen3_router_histograms.jsonl,
and an output directory. Link each emitted fixture.loom with the portable
expert providers and the SPIR-V wave32 target. Use the route.*.golden
scenarios for correctness and route.*.bench for timings.

The recorded counts are from layer 0 of Qwen3-30B-A3B-Instruct-2507 Q4_K_M,
using llama.cpp dace2471abb49c118f95e6be09b4b8de2c1118b2. Batch 0 starts at KV
position 0 and batch 4 at position 2048. Both cover 512 tokens with top-8
routing. The stock gate/up width is 768; the other cases replay at width 512.
"""

from array import array
from functools import lru_cache
import json
import math
from pathlib import Path
import struct
import sys

TOKENS, EXPERTS, TOP, K, BUCKET = 512, 128, 8, 2048, 64
ABS_TOLERANCE = 5e-10
ASSIGNMENTS = TOKENS * TOP
ROWS = (ASSIGNMENTS + EXPERTS * (BUCKET - 1) + BUCKET - 1) // BUCKET * BUCKET


def save_npy(path, kind, data):
    count = len(data) // int(kind[-1]) if isinstance(data, bytes) else len(data)
    header = repr({"descr": kind, "fortran_order": False, "shape": (count,)})
    header += " " * (-(len(header) + 11) % 64) + "\n"
    with path.open("wb") as output:
        output.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)))
        output.write(header.encode())
        output.write(data if isinstance(data, bytes) else data.tobytes())


def packed_map(counts):
    if (
        len(counts) != EXPERTS
        or sum(counts) != ASSIGNMENTS
        or any(not 0 <= count <= TOKENS for count in counts)
    ):
        raise ValueError(
            "expected counts for 512 tokens routed to 8 of 128 experts each"
        )
    # Reconstruct a valid distinct top-8 assignment per token from marginal
    # counts. The fixture records only marginal expert counts.
    remaining = list(counts)
    routed = [[] for _ in remaining]
    for token in range(TOKENS):
        chosen = sorted(range(EXPERTS), key=lambda e: (-remaining[e], e))[:TOP]
        for rank, expert in enumerate(chosen):
            remaining[expert] -= 1
            routed[expert].append(token * TOP + rank)
    assert not any(remaining)
    assert list(map(len, routed)) == list(counts)

    tiles, rows = [], []
    for expert, assignments in enumerate(routed):
        rows.extend(assignments)
        tiles.extend([expert] * ((len(assignments) + BUCKET - 1) // BUCKET))
        rows.extend([-1] * (-len(assignments) % BUCKET))
    occupied = len(rows)
    tiles.extend([-1] * (ROWS // BUCKET - len(tiles)))
    rows.extend([-1] * (ROWS - len(rows)))
    return tiles, rows, occupied


def class_id(expert, column, operand):
    return (expert * 3 + column * 5 + operand * 7) % 15


def code(seed, block):
    return (seed + 11 * block) % 15


@lru_cache(None)
def weight_row(seed):
    return b"".join(
        struct.pack("<2e", 1 / 512, 1 / 256)
        + bytes([1] * 8 + [17] * 4)
        + bytes([17 * code(seed, block)]) * 128
        for block in range(K // 256)
    )


def activation(token_phase, feature):
    return ((token_phase * 3 + feature * 5 + feature // 256) % 17 - 8) / 128


@lru_cache(None)
def dot(token_phase, seed):
    # The independent Q4_K scalar decoding has uniform 32-element scales
    # and values in each block. Sum each 256-element activation block once.
    return math.fsum(
        activation_sum(token_phase, block) * (code(seed, block) / 512 - 1 / 256)
        for block in range(K // 256)
    )


@lru_cache(None)
def activation_sum(token_phase, block):
    return math.fsum(activation(token_phase, block * 256 + j) for j in range(256))


def constants(width, weight_bytes):
    fields = dict(
        G=ROWS,
        M=TOKENS,
        K=K,
        N=width,
        X=EXPERTS,
        T=TOP,
        Q=ROWS // BUCKET,
        R=TOKENS,
        GB=weight_bytes,
        UB=weight_bytes,
        tag=12,
        kind=4,
        minimum=16,
    )
    return "\n".join(
        f"  %{key} = index.constant {value} : index" for key, value in fields.items()
    )


def case(directory, label, counts, width, declaration):
    directory.mkdir(parents=True, exist_ok=True)
    tiles, mapping, occupied = packed_map(counts)
    factor = [1 + (i % 3) / 8 for i in range(TOKENS)]
    weights_bytes = EXPERTS * width * len(weight_row(0))
    data = {
        "count": ("<i4", "i32", array("i", [TOKENS, 0, 0])),
        "occupied": ("<i4", "i32", array("i", [occupied])),
        "tiles": ("<i4", "i32", array("i", tiles)),
        "map": ("<i4", "i32", array("i", mapping)),
        "x": (
            "<f2",
            "f16",
            b"".join(
                struct.pack("<e", activation(i % 17, k))
                for i in range(TOKENS)
                for k in range(K)
            ),
        ),
        "factors": ("<f4", "f32", array("f", (q for f in factor for q in (1, f)))),
    }

    bank_files = {}
    for operand, name in enumerate(("gate", "up")):
        path = directory.parent / f"{name}-{width}.npy"
        if not path.exists():
            bank = b"".join(
                weight_row(class_id(e, j, operand))
                for e in range(EXPERTS)
                for j in range(width)
            )
            assert len(bank) == weights_bytes
            save_npy(path, "|i1", bank)
        bank_files[name] = path

    rows = array("f", [-71.0]) * (ROWS * width + 8)
    intervals = []
    max_magnitude = 0.0
    for row, assignment in enumerate(mapping):
        active = assignment >= 0
        if not intervals or intervals[-1][2] != active:
            intervals.append((row, row + 1, active))
        else:
            intervals[-1] = (intervals[-1][0], row + 1, active)
        if not active:
            continue
        token = assignment // TOP
        expert = tiles[row // BUCKET]
        for column in range(width):
            a = dot(token % 17, class_id(expert, column, 0)) * factor[token]
            b = dot(token % 17, class_id(expert, column, 1)) * factor[token]
            value = a * b / (1 + math.exp(-a))
            max_magnitude = max(max_magnitude, abs(value))
            rows[4 + row * width + column] = value
    if max_magnitude <= 100 * ABS_TOLERANCE:
        raise ValueError("the golden must distinguish the result from zero")
    gold_path = directory / "gold.npy"
    save_npy(gold_path, "<f4", rows)

    length = dict(
        count=3,
        occupied=1,
        tiles=len(tiles),
        map=ROWS,
        x=TOKENS * K,
        factors=TOKENS * 2,
        gate=weights_bytes,
        up=weights_bytes,
        result=ROWS * width,
    )
    flat, init = {}, []
    for name, (fmt, kind, contents) in data.items():
        path = directory / f"{name}.npy"
        save_npy(path, fmt, contents)
        flat[name] = f"tensor<{length[name]}x{kind}>"
        init.append(f'    %{name} = check.file.read.npy path("{path}") : {flat[name]}')
    for name, path in bank_files.items():
        flat[name] = f"tensor<{weights_bytes}xi8>"
        init.append(f'    %{name} = check.file.read.npy path("{path}") : {flat[name]}')
    flat["result"] = f"tensor<{ROWS*width}xf32>"
    owner = f"tensor<{len(rows)}xf32>"
    init += [
        f"    %owner = check.generate.fill value(-71.0) : {owner}",
        f"    %result = check.tensor.view %owner offset(16) : {owner} -> {flat['result']}",
        f'    %gold = check.file.read.npy path("{gold_path}") : {owner}',
    ]
    checks = []
    segments = (
        [(0, 4, False)]
        + [(4 + a * width, (b - a) * width, c) for a, b, c in intervals]
        + [(len(rows) - 4, 4, False)]
    )
    for i, (start, count, active) in enumerate(segments):
        ty = f"tensor<{count}xf32>"
        for side in ("owner", "gold"):
            init.append(
                f"    %{side}{i} = check.tensor.view %{side} offset({start*4}) : {owner} -> {ty}"
            )
        if active:
            checks.append(
                f"      check.expect.approximate actual(%owner{i}) expected(%gold{i}) atol({ABS_TOLERANCE:.10f}) rtol(0.00002) nan(same) : {ty}, {ty}"
            )
        else:
            checks.append(
                f"      check.expect.bitwise actual(%owner{i}) expected(%gold{i}) : {ty}"
            )
    args = ", ".join("%" + name for name in flat)
    types = ", ".join(flat.values())
    bindings = ", ".join(f"%{name}: buffer" for name in flat)
    views = dict(
        count="3xi32",
        occupied="1xi32",
        tiles=f"{len(tiles)}xi32",
        map=f"{ROWS}xi32",
        x=f"{TOKENS}x{K}xf16",
        factors=f"{TOKENS}x2xf32",
        gate=f"{weights_bytes}xi8",
        up=f"{weights_bytes}xi8",
        result=f"{ROWS}x{width}xf32",
    )
    view_setup = "\n".join(
        f"  %{name}_view = buffer.view %{name}[%origin] : buffer -> view<{shape}>"
        for name, shape in views.items()
    )
    view_types = ", ".join(f"view<{views[name]}>" for name in list(views)[1:])
    view_args = ", ".join(f"%{name}_view" for name in list(views)[1:])
    return f"""{declaration}
func.def @route.{label}.noop({bindings}) {{ func.return }}
command.def public @route.{label}.mma() launch({bindings}) {{
{constants(width, weights_bytes)}
  %origin = index.constant 0 : offset
  %clip = scalar.constant true : i1
  %limit = scalar.constant 0.0 : f32
{view_setup}
  template.apply<@llm.ffn.grouped_generic.launch_large>(%G, %M, %K, %N, %X, %T, %Q, %R, %GB, %UB, %tag, %tag, %kind, %minimum, %count_view, %clip, {view_args}, %limit) : ({'index, ' * 14}view<3xi32>, i1, {view_types}, f32)
  command.return
}}
check.scenario @route.{label}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{chr(10).join(init)}
    check.compare<@route.{label}.mma, @route.{label}.noop>({args}) : ({types}) -> () {{
{chr(10).join(checks)}
    }}
  }}
  check.return
}}
check.benchmark<@route.{label}.golden> @route.{label}.bench
"""


def main():
    provider, histogram_file, output = map(Path, sys.argv[1:])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    measured = {
        row["batch"]: row["counts"]
        for row in map(json.loads, histogram_file.read_text().splitlines())
        if row["layer"] == 0
    }
    declaration = next(
        line
        for line in provider.read_text().splitlines()
        if line.startswith("template.decl @llm.ffn.grouped_generic.launch_large(")
    )
    for label, counts, width in (
        ("fresh", measured[0], 512),
        ("continuation", measured[4], 512),
        ("dense", [64] * 64 + [0] * 64, 512),
        ("stock_width", measured[4], 768),
    ):
        folder = output / label
        source = case(folder, label, counts, width, declaration)
        (folder / "fixture.loom").write_text(source)


if __name__ == "__main__":
    main()
