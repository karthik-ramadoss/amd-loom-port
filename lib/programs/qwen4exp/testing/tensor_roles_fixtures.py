#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Scalar witnesses for packed coefficients, HC-up and shared router storage."""

import math
from pathlib import Path
import runpy
import struct
import sys

WIDTH = 256
ROWS = 5
HEADS = 4
WORD = 4
SENTINEL = -192.0


def pack(fmt, data):
    return struct.pack(f"<{len(data)}{fmt}", *data)


def values(n, salt):
    return [((i * 7 + i // 11 + salt) % 21 - 10) / 32 for i in range(n)]


def bf16(data):
    result = bytearray()
    for x in data:
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        result.extend(struct.pack("<H", rounded))
    return result


def matrix(rows, tag):
    wire, decoded = bytearray(), []
    for row in range(rows):
        if tag in (0, 1, 30):
            w = values(WIDTH, 3 * row)
            wire.extend(bf16(w) if tag == 30 else pack("e" if tag == 1 else "f", w))
        else:
            assert tag in (12, 13)
            # GGML combines eight six-bit scales and minima with pairs of
            # 32 low and high nibbles. Q5_K inserts the per-lane high bits.
            scale, minimum = (1 + row % 3) / 512, 1 / 64
            scales = [1 + (row + g * 7) % 53 for g in range(8)]
            minima = [2 + (row * 3 + g * 11) % 49 for g in range(8)]
            wire.extend(pack("e", [scale, minimum]))
            wire.extend(
                bytes(scales[g] % 64 | (scales[g + 4] >> 4) << 6 for g in range(4))
            )
            wire.extend(
                bytes(minima[g] % 64 | (minima[g + 4] >> 4) << 6 for g in range(4))
            )
            wire.extend(
                bytes(scales[g] % 16 | (minima[g] % 16) << 4 for g in range(4, 8))
            )
            levels = 32 if tag == 13 else 16
            q = [(j * 13 + j // 17 + row * 3) % levels for j in range(WIDTH)]
            if tag == 13:
                wire.extend(
                    sum((q[g * 32 + j] >> 4) << g for g in range(8)) for j in range(32)
                )
            wire.extend(
                bytes(
                    (q[g + j] & 15) | (q[g + j + 32] & 15) << 4
                    for g in range(0, 256, 64)
                    for j in range(32)
                )
            )
            w = [
                scale * scales[j // 32] * v - minimum * minima[j // 32]
                for j, v in enumerate(q)
            ]
        decoded.append(w)
    return wire, decoded


def dot(xs, ys):
    return math.fsum(x * y for x, y in zip(xs, ys))


def init(out, name, args, data):
    for key, payload in data.items():
        out.add(f'global.rodata.def @{name}.{key} = bytes("{payload.hex()}")')
    out.func(name, args)
    for key, payload in data.items():
        out.add(
            f"  %{key}_src = global.load @{name}.{key} : buffer\n"
            f"  %{key}_bytes = index.constant {len(payload)} : offset\n"
            f"  buffer.copy %{key}_src[%origin], %{key}[%origin], %{key}_bytes"
        )
    out.end()


def scenario(out, name, given, outputs, expected, launch):
    args = list(given)
    init(out, name + ".init", args, {k: v[0] for k, v in given.items()})
    init(out, name + ".expected", args, expected)
    params = ", ".join(f"%{arg}: buffer" for arg in args)
    out.add(f"command.def @{name}.actual() launch({params}) {{")
    out.add(launch)
    out.end("command")
    out.scenario(
        name,
        [
            (arg, len(payload) // WORD, typ, fill)
            for arg, (payload, typ, fill) in given.items()
        ],
        set(outputs),
        approx={arg: (1e-5, 2e-5) for arg in outputs if given[arg][1] == "f32"},
    )


def coefficients(out, tag):
    active = 2
    x = values(ROWS * WIDTH, 5)
    wire, weights = matrix(2 * HEADS, tag)
    expected = [
        dot(x[t * WIDTH : (t + 1) * WIDTH], w) if t < active else SENTINEL
        for t in range(ROWS)
        for w in weights
    ]
    alpha = [
        v
        for t in range(ROWS)
        for v in expected[t * 2 * HEADS + HEADS : (t + 1) * 2 * HEADS]
    ]
    beta = [
        v for t in range(ROWS) for v in expected[t * 2 * HEADS : t * 2 * HEADS + HEADS]
    ]
    scenario(
        out,
        f"packed_coefficients_tag{tag}",
        {
            "count": (pack("i", [active, 0, 0]), "i32", -7),
            "input": (bf16(x), "i32", -7),
            "weight": (wire, "i32", -7),
            "alpha": (pack("f", [SENTINEL] * len(alpha)), "f32", SENTINEL),
            "beta": (pack("f", [SENTINEL] * len(beta)), "f32", SENTINEL),
        },
        ("alpha", "beta"),
        {"alpha": pack("f", alpha), "beta": pack("f", beta)},
        f"""  %rows = index.constant {ROWS} : index
  %tag = index.constant {tag} : index
  %packed = scalar.constant true : i1
  kernel.launch @qwen4exp_gdn_coefficients[%rows, %tag](%tag, %packed, %count, %input, %weight, %weight, %alpha, %beta) : [index, index](index, i1, buffer, buffer, buffer, buffer, buffer, buffer)""",
    )


def hc_up(out, rows, active):
    x = values(rows * WIDTH, 13)
    norm = values(rows * 4 * WIDTH, 19)
    wire, weights = matrix(4 * WIDTH, 12)
    answer = []
    for t in range(rows):
        for column in range(WIDTH):
            if t >= active:
                answer.append(SENTINEL)
                continue
            accum = []
            for stream in range(4):
                j = stream * WIDTH + column
                logit = dot(x[t * WIDTH : (t + 1) * WIDTH], weights[j])
                accum.append(norm[t * 4 * WIDTH + j] / (1 + math.exp(-logit)))
            answer.append(math.fsum(accum) / 4)
    scenario(
        out,
        f"hc_up_q4k_rows{rows}",
        {
            "count": (pack("i", [active, 0, 0]), "i32", -7),
            "normalized": (bf16(norm), "i32", -7),
            "input": (bf16(x), "i32", -7),
            "weight": (wire, "i32", -7),
            "mixed": (bf16([SENTINEL] * len(answer)), "i32", -7),
        },
        ("mixed",),
        {"mixed": bf16(answer)},
        f"""  %rows = index.constant {rows} : index
  %tag = index.constant 12 : index
  %yes = scalar.constant true : i1
  kernel.launch @qwen4exp_hc_up_mix[%yes, %rows, %tag](%rows, %tag, %count, %normalized, %input, %weight, %mixed) : [i1, index, index](index, index, buffer, buffer, buffer, buffer, buffer)""",
    )


def router(out, rows, active, tag):
    x = values(rows * WIDTH, 7)
    wire, weights = matrix(1, tag)
    result = [
        dot(x[t * WIDTH : (t + 1) * WIDTH], weights[0]) if t < active else 0.0
        for t in range(rows)
    ]
    scenario(
        out,
        f"shared_router_tag{tag}_rows{rows}",
        {
            "count": (pack("i", [active, 0, 0]), "i32", -7),
            "input": (pack("f", x), "f32", SENTINEL),
            "weight": (wire, "i32", -7),
            "output": (pack("f", [SENTINEL] * len(result)), "f32", SENTINEL),
        },
        ("output",),
        {"output": pack("f", result)},
        f"""  %rows = index.constant {rows} : index
  %width = index.constant {WIDTH} : index
  %tag = index.constant {tag} : index
  %bytes = index.constant {len(wire)} : index
  template.apply<@llm.ffn.project_shared_router>(%rows, %width, %tag, %bytes, %count, %input, %weight, %output) : (index, index, index, index, buffer, buffer, buffer, buffer)""",
    )


def gdn_output(out, rows, active):
    columns = 4
    head_width = 128
    raw = values(rows * WIDTH, 7)
    z = values(rows * WIDTH, 13)
    gamma = [1.0 + v for v in values(head_width, 17)]
    epsilon = 1e-5
    wire, weights = matrix(columns, 30)
    result = []
    for token in range(rows):
        normalized = []
        for begin in range(token * WIDTH, (token + 1) * WIDTH, head_width):
            head = raw[begin : begin + head_width]
            rms = math.sqrt(dot(head, head) / head_width + epsilon)
            for j, v in enumerate(head):
                gate = z[begin + j]
                normalized.append(v / rms * gamma[j] * gate / (1 + math.exp(-gate)))
        result.extend(dot(normalized, w) if token < active else 0.0 for w in weights)
    scenario(
        out,
        f"gdn_output_bf16_rows{rows}",
        {
            "count": (pack("i", [active, 0, 0]), "i32", -7),
            "raw": (pack("f", raw), "f32", SENTINEL),
            "z": (pack("f", z), "f32", SENTINEL),
            "gamma": (pack("f", gamma), "f32", SENTINEL),
            "weight": (wire, "i32", -7),
            "output": (pack("f", [SENTINEL] * len(result)), "f32", SENTINEL),
        },
        ("output",),
        {"output": pack("f", result)},
        f"""  %rows = index.constant {rows} : index
  %width = index.constant {WIDTH} : index
  %columns = index.constant {columns} : index
  %bytes = index.constant {len(wire)} : index
  %scratch = index.constant {len(raw) * WORD} : offset
  %origin = index.constant 0 : offset
  %tag = index.constant 30 : index
  %canonical = index.constant 1 : index
  %dynamic = scalar.constant -1 : i32
  %epsilon = scalar.constant {epsilon} : f32
  %normalized = buffer.alloca<global> align(256) %scratch : buffer
  %weights = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>
  kernel.launch @qwen38_gdn_norm_gate_prefill[%rows](%rows, %epsilon, %raw, %gamma, %z, %normalized) : [index](index, f32, buffer, buffer, buffer, buffer)
  template.apply<@llm.projection.project_prepared>(%canonical, %rows, %rows, %width, %columns, %tag, %bytes, %dynamic, %origin, %count, %normalized, %normalized, %weights, %output) : (index, index, index, index, index, index, index, i32, offset, buffer, buffer, buffer, view<[%bytes]xi8>, buffer)""",
    )


def iq4_xs_projection(out):
    columns, active = 6, 3
    table = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    inputs = [values(WIDTH, token * 3) for token in range(ROWS)]
    wire, decoded = bytearray(), []
    for row in range(columns):
        scale = 1 / 256
        scales = [33 + (group + row) % 5 if group % 2 else 29 for group in range(8)]
        high = sum((n >> 4) << (2 * group) for group, n in enumerate(scales))
        low = sum((n & 15) << (4 * group) for group, n in enumerate(scales))
        wire.extend(struct.pack("<eHI", scale, high, low))
        weights = []
        for group, n in enumerate(scales):
            lo = [(j + row + group) % 16 for j in range(16)]
            hi = [(j * 3 + row + group + 6) % 16 for j in range(16)]
            wire.extend(a | (b << 4) for a, b in zip(lo, hi))
            weights.extend(table[c] * scale * (n - 32) for c in lo + hi)
        decoded.append(weights)
    result = [
        dot(x, w) if token < active else SENTINEL
        for token, x in enumerate(inputs)
        for w in decoded
    ]
    scenario(
        out,
        "iq4_xs_bf16_projection",
        {
            "count": (pack("i", [active, 0, 0]), "i32", -7),
            "input": (bf16([v for row in inputs for v in row]), "i32", -7),
            "weight": (wire, "i32", -7),
            "output": (bf16([SENTINEL] * (ROWS * columns)), "i32", -7),
        },
        ["output"],
        {"output": bf16(result)},
        f"""  %R = index.constant {ROWS} : index
  %K = index.constant {WIDTH} : index
  %N = index.constant {columns} : index
  %tag = index.constant 23 : index
  %base = index.constant 0 : offset
  kernel.launch @qwen4exp_counted_bf16_mixed[%R,%N,%tag](%tag,%K,%N,%R,%base,%count,%input,%weight,%output) : [index,index,index](index,index,index,index,offset,buffer,buffer,buffer,buffer)""",
    )


def bf16_embedding(out):
    vocabulary, streams, active = 256, 4, 3
    weights = [values(WIDTH, token % 19) for token in range(vocabulary)]
    ids = [vocabulary - 1, -1, 0, 1, 2]
    expected = []
    for token, token_id in enumerate(ids):
        if token >= active:
            row = [SENTINEL] * WIDTH
        elif token_id < 0:
            row = [0.0] * WIDTH
        else:
            row = weights[token_id]
        expected.extend(row * streams)
    scenario(
        out,
        "bf16_raw_embedding",
        {
            "count": (pack("i", [active, 0, 0]), "i32", -7),
            "ids": (pack("i", ids), "i32", -7),
            "weight": (bf16([v for row in weights for v in row]), "i32", -7),
            "output": (bf16([SENTINEL] * len(expected)), "i32", -7),
        },
        ["output"],
        {"output": bf16(expected)},
        "  kernel.launch @qwen4exp_embedding(%count,%ids,%weight,%output) : (buffer,buffer,buffer,buffer)",
    )


def residual_storage(out):
    out.add(f"""config.def @loom_port.model.hidden_size = {WIDTH} : index
config.def @loom_port.model.token_capacity = {ROWS} : index
config.def @qwen4exp.model.ssm_value_heads = {HEADS} : index
config.def @qwen4exp.model.ple_width = 128 : index
config.def @qwen4exp.model.ple_table_rows = 4 : index
config.def @qwen4exp.model.ple_embedding_tag = 2 : index
config.def @qwen4exp.model.ple_block_bytes = 18 : index
target.decl @llm.platform.target.wave32
kernel.decl @qwen4exp_hc_normalize(%enabled: i1, %rows: index, %packed: i1) launch(%packed: i1, %capacity: index, %count: buffer, %input: buffer, %gamma: buffer, %output: buffer)
kernel.decl @qwen4exp_ple_lookup() launch(%epoch: buffer, %ids: buffer, %weight: buffer, %output: buffer)
kernel.decl @qwen4exp_ple_lookup_file() launch(%origin: offset, %rows: index, %epoch: buffer, %ids: buffer, %weight: buffer, %output: buffer)
kernel.decl @qwen4exp_gdn_coefficients(%rows: index, %tag: index) launch(%tag: index, %packed: i1, %count: buffer, %input: buffer, %aw: buffer, %bw: buffer, %alpha: buffer, %beta: buffer)
func.decl pure @llm.experts.row_bytes(%tag: index, %width: index) -> (offset)
func.decl @llm.experts.bf16_partial(%tag: index, %width: index, %input_origin: offset, %weight_origin: offset, %lane: index, %input: buffer, %weight: buffer) -> (f32)
kernel.def target(@llm.platform.target.wave32) @mxfp4_expert_dot() {{
  %one = index.constant 1 : index
  %two = index.constant 2 : index
  %wave = index.constant 32 : index
  kernel.launch.config workgroups(%two, %one, %one) workgroup_size(%wave, %one, %one) : index
}} launch(%input: buffer, %weight: buffer, %output: buffer) {{
  %tag = index.constant 39 : index
  %width = index.constant {WIDTH} : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %row = kernel.workgroup.id<x> : index
  %lane = kernel.subgroup.lane.id : index
  %row_bytes = func.call pure @llm.experts.row_bytes(%tag, %width) : (index, index) -> (offset)
  %at = index.scale %row, %row_bytes : index, offset -> offset
  %partial = func.call @llm.experts.bf16_partial(%tag, %width, %origin, %at, %lane, %input, %weight) : (index, index, offset, offset, index, buffer, buffer) -> (f32)
  %sum = kernel.subgroup.reduce<addf> %partial : f32
  %leader = index.cmp eq, %lane, %zero : index
  scf.if %leader {{
    %result = buffer.view %output[%origin] : buffer -> view<2xf32>
    view.store %sum, %result[%row] : f32, view<2xf32>
  }}
  kernel.return
}}
""")
    coefficients(out, 13)
    x = values(ROWS * 4 * WIDTH, 11)
    gamma = values(4 * WIDTH, 3)
    norm = []
    for t in range(ROWS):
        for stream in range(4):
            base = stream * WIDTH
            start = t * 4 * WIDTH + base
            row = x[start : start + WIDTH]
            inverse = 1 / math.sqrt(dot(row, row) / WIDTH + 1e-6)
            norm.extend(
                val * scale * inverse if t < 2 else SENTINEL
                for val, scale in zip(row, gamma[base : base + WIDTH])
            )
    scenario(
        out,
        "bf16_hc_gamma",
        {
            "count": (pack("i", [2, 0, 0]), "i32", -7),
            "input": (bf16(x), "i32", -7),
            "gamma": (bf16(gamma), "i32", -7),
            "output": (bf16([SENTINEL] * len(norm)), "i32", -7),
        },
        ("output",),
        {"output": bf16(norm)},
        f"""  %rows = index.constant {ROWS} : index
  %yes = scalar.constant true : i1
  kernel.launch @qwen4exp_hc_normalize[%yes, %rows, %yes](%yes, %rows, %count, %input, %gamma, %output) : [i1, index, i1](i1, index, buffer, buffer, buffer, buffer)""",
    )

    table, decoded = bytearray(), []
    for row in range(4):
        channels = []
        for group in range(4):
            d = (1 + (row + group) % 4) / 32
            q = [(i * 7 + i // 5 + row * 3 + group * 11) % 16 for i in range(32)]
            table.extend(pack("e", [d]))
            table.extend(q[i] | q[16 + i] << 4 for i in range(16))
            channels.extend(d * (v - 8) for v in q)
        decoded.append(channels)
    ids = [(i * 7 + i // 5) % 4 for i in range(ROWS * 16)]
    result = [
        value if i < 2 * 16 else SENTINEL
        for i, row in enumerate(ids)
        for value in decoded[row]
    ]
    for resident in (True, False):
        name = "q4_0_ple_resident" if resident else "q4_0_ple_cached"
        launch = (
            "  kernel.launch @qwen4exp_ple_lookup(%count, %ids, %weight, %output) : (buffer, buffer, buffer, buffer)"
            if resident
            else """  %origin = index.constant 0 : offset
  %rows = index.constant 4 : index
  kernel.launch @qwen4exp_ple_lookup_file(%origin, %rows, %count, %ids, %weight, %output) : (offset, index, buffer, buffer, buffer, buffer)"""
        )
        scenario(
            out,
            name,
            {
                "count": (pack("i", [2, 0, 0]), "i32", -7),
                "ids": (pack("i" if resident else "q", ids), "i32", -7),
                "weight": (table, "i32", -7),
                "output": (bf16([SENTINEL] * len(result)), "i32", -7),
            },
            ("output",),
            {"output": bf16(result)},
            launch,
        )

    x = values(WIDTH, 9)
    levels = [0, 1, 2, 3, 4, 6, 8, 12]
    weights, result = bytearray(), []
    for row in range(2):
        decoded = []
        for group in range(WIDTH // 32):
            exponent = 120 + (group + 3 * row) % 5
            q = [(i * 11 + i // 5 + group * 3 + row) % 16 for i in range(32)]
            weights.append(exponent)
            weights.extend(q[i] | q[i + 16] << 4 for i in range(16))
            decoded.extend(
                math.ldexp(levels[v & 7] * (-1 if v >= 8 else 1), exponent - 128)
                for v in q
            )
        result.append(dot(x, decoded))
    scenario(
        out,
        "mxfp4_bf16_expert_rows",
        {
            "input": (bf16(x), "i32", -7),
            "weight": (weights, "i32", -7),
            "output": (pack("f", [SENTINEL] * len(result)), "f32", SENTINEL),
        },
        ("output",),
        {"output": pack("f", result)},
        "  kernel.launch @mxfp4_expert_dot(%input, %weight, %output) : (buffer, buffer, buffer)",
    )


def main():
    out = runpy.run_path(sys.argv[1])["Emit"]()
    if "--residual-storage" in sys.argv:
        residual_storage(out)
        Path(sys.argv[-1]).write_text("".join(out.lines))
        return
    if "--endpoint-codecs" in sys.argv:
        out.add(f"""config.def @loom_port.model.hidden_size = {WIDTH} : index
config.def @loom_port.model.token_capacity = {ROWS} : index
config.def @loom_port.model.vocabulary_size = 256 : index
config.def @qwen4exp.model.embedding_tag = 30 : index
kernel.decl @qwen4exp_embedding() launch(%count: buffer, %ids: buffer, %weight: buffer, %output: buffer)
kernel.decl @qwen4exp_counted_bf16_mixed(%rows: index, %columns: index, %tag: index) launch(%codec: index, %width: index, %column_count: index, %capacity: index, %weight_base: offset, %count: buffer, %input: buffer, %weight: buffer, %output: buffer)
""")
        bf16_embedding(out)
        iq4_xs_projection(out)
        Path(sys.argv[-1]).write_text("".join(out.lines))
        return
    out.add(f"""config.def @loom_port.model.hidden_size = {WIDTH} : index
config.def @loom_port.model.token_capacity = {ROWS} : index
config.def @qwen4exp.model.hyperconnection_rank = {WIDTH} : index
config.def @qwen4exp.model.ssm_value_heads = {HEADS} : index
config.def @qwen.model.gdn_width = {WIDTH} : index
config.def @qwen.model.gdn_head_size = 128 : index
config.def @qwen.model.gdn_divisor = 128.0 : f32
config.def @qwen.model.gdn_key_heads = 2 : index
config.def @qwen.model.gdn_value_heads = 2 : index

kernel.decl @qwen4exp_gdn_coefficients(%rows: index, %layout: index) launch(%tag: index, %packed: i1, %count: buffer, %input: buffer, %aw: buffer, %bw: buffer, %alpha: buffer, %beta: buffer)
kernel.decl @qwen4exp_hc_up_mix(%enabled: i1, %rows: index, %layout: index) launch(%capacity: index, %tag: index, %count: buffer, %normalized: buffer, %lowrank: buffer, %weight: buffer, %mixed: buffer)
kernel.decl @qwen38_gdn_norm_gate_prefill(%rows: index) launch(%capacity: index, %epsilon: f32, %raw: buffer, %gamma: buffer, %z: buffer, %output: buffer)
template.decl @llm.projection.project_prepared(%policy: index, %rows: index, %capacity: index, %width: index, %columns: index, %tag: index, %bytes: index, %fixed: i32, %origin: offset, %count: buffer, %input: buffer, %packed: buffer, %weight: view<[%bytes]xi8>, %output: buffer)
template.decl @llm.ffn.project_shared_router(%rows: index, %hidden: index, %tag: index, %bytes: index, %count: buffer, %input: buffer, %weight: buffer, %output: buffer)
""")
    for tag in (0, 12):
        coefficients(out, tag)
    for rows, active in ((1, 1), (ROWS, 3)):
        hc_up(out, rows, active)
        gdn_output(out, rows, active)
        for tag in (0, 1, 30):
            router(out, rows, active, tag)
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
