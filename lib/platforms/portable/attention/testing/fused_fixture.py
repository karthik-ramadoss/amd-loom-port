# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Guarded F64 references for the fused production attention publishers."""

import math
import sys
from pathlib import Path

from fixture import constants, fixture, offsets, pack

GEOMETRY = {
    "llama": (48, 6, 6, 24),
    "gemma3": (256, 4, 1, 128),
    "qwen35": (256, 8, 2, 32),
}
EPSILON = 1e-5
GEMMA_FACTOR = 2.0
QUERY_SCALE = 0.75

# Narrow test context with a reversed map and an append crossing the page seam.
CONFIG = """config.def @loom_port.attention.cache_capacity = 67 : index
config.def @loom_port.attention.pool_capacity = 128 : index
"""

DECLARATIONS = {
    "llama": """config.def @loom_port.model.rotary_step = 0.75 : f32
kernel.decl @llama32_prepare_attention_fused(%token_capacity0: index) launch(%layer0: index, %cache_base: offset, %control_kind: index, %control_origin: offset, %map_origin: offset, %control: buffer, %map: buffer, %factors: buffer, %q: buffer, %key: buffer, %value: buffer, %query: buffer, %cache: buffer)
""",
    "gemma3": """kernel.decl @llm.attention.qk_rope_store_h256(%rows0: index, %qh0: index, %kh0: index, %mode0: index) launch(%mode: index, %qh0: index, %kh0: index, %capacity0: index, %pool0: index, %pairs: index, %step: f32, %epsilon: f32, %factor: f32, %low: f32, %high: f32, %amplitude: f32, %original: index, %scale: f32, %stride: offset, %key_origin: offset, %value_origin: offset, %control_origin: offset, %map_origin: offset, %count: buffer, %epoch: buffer, %map: buffer, %q: buffer, %k: buffer, %v: buffer, %q_parameter: buffer, %k_parameter: buffer, %v_bias: buffer, %query: buffer, %cache: buffer)
""",
    "qwen35": """config.def @loom_port.model.rope_log_step = -0.125 : f32
kernel.decl @qwen38_attention_prepare_spans(%token_capacity: index, %span_capacity: index) launch(%epoch: buffer, %rows: buffer, %layer_origin: offset, %epsilon: f32, %projection: buffer, %key_projection: buffer, %value_projection: buffer, %q_weight: buffer, %k_weight: buffer, %query: buffer, %gate: buffer, %state: buffer)
""",
}


def rotate(values, gamma, position, rates, interleaved, scale):
    gain = 1 / math.sqrt(math.fsum(x * x for x in values) / len(values) + EPSILON)
    result = (
        [x * gain * g for x, g in zip(values, gamma, strict=True)]
        if gamma is not None
        else list(values)
    )
    for pair, rate in enumerate(rates):
        lo, hi = (2 * pair, 2 * pair + 1) if interleaved else (pair, pair + len(rates))
        a, b = result[lo], result[hi]
        sine, cosine = math.sin(position * rate), math.cos(position * rate)
        result[lo] = a * cosine - b * sine
        result[hi] = b * cosine + a * sine
    return [x * scale for x in result]


def publisher(family, rows, active, base, normalized):
    h, qh, kh, pairs = GEOMETRY[family]
    qw, kv = qh * h, kh * h
    plane = 128 * kv
    gate = family == "qwen35"
    adjacent = family == "llama"
    factors = [1.0 + (i % 5) / 8 for i in range(pairs)]
    rates = [
        (
            0.75**i / factors[i]
            if adjacent
            else math.exp(-0.125 * i) / (GEMMA_FACTOR if family == "gemma3" else 1.0)
        )
        for i in range(pairs)
    ]

    q = [((13 * i + i // h) % 29 - 14) / 16 for i in range(rows * qw)]
    k = [((11 * i) % 31 - 15) / 16 for i in range(rows * kv)]
    v = [((7 * i) % 41 - 20) / 32 for i in range(rows * kv)]
    g = [((3 * i) % 47 - 23) / 16 for i in range(len(q))]
    qg = [0.75 + (i % 7) / 16 for i in range(h)]
    kg = [1.25 - (i % 7) / 16 for i in range(h)]

    def f32(values):
        return len(values), "f32", pack("f", values)

    def i32(values):
        return len(values), "i32", pack("i", values)

    def prepared(values, heads, position, gamma, scale=1.0):
        return [
            scalar
            for start in range(0, heads * h, h)
            for scalar in rotate(
                values[start : start + h], gamma, position, rates, adjacent, scale
            )
        ]

    query = [-71.0] * len(q)
    cache = [-71.0] * (2 * plane)
    written = {}
    query_scale = QUERY_SCALE if family == "gemma3" and not normalized else 1.0
    for row in range(active):
        position = base + row
        physical = (1 - position // 64) * 64 + position % 64
        query[row * qw : (row + 1) * qw] = prepared(
            q[row * qw : (row + 1) * qw],
            qh,
            position,
            qg if normalized else None,
            query_scale,
        )
        start = physical * kv
        stop = start + kv
        cache[start:stop] = prepared(
            k[row * kv : (row + 1) * kv], kh, position, kg if normalized else None
        )
        cache[plane + start : plane + stop] = v[row * kv : (row + 1) * kv]
        written[start] = 0.001
        written[plane + start] = None

    cache_segments = []
    cursor = 0
    for start, tolerance in sorted(written.items()):
        cache_segments += [(cursor, start - cursor, None), (start, kv, tolerance)]
        cursor = start + kv
    cache_segments.append((cursor, len(cache) - cursor, None))
    outputs = {
        "query": (
            "f32",
            query,
            [(0, active * qw, 0.00005), (active * qw, (rows - active) * qw, None)],
        ),
        "cache": ("f16", cache, cache_segments),
    }
    inputs = {"q": f32(q), "k": f32(k), "v": f32(v), "map": i32([1, 0])}

    command = constants(rows=rows) + "\n" + offsets(zero=0)
    control = [active, base, 0, 0, 0]
    if adjacent:
        kind = int(rows == 1)
        inputs["factors"] = f32(factors)
        if kind:
            control = [base, 0, 0]
        command += "\n" + constants(layer=0, kind=kind)
        command += """
  kernel.launch @llama32_prepare_attention_fused[%rows](%layer, %zero, %kind, %zero, %zero, %control, %map, %factors, %q, %k, %v, %query, %cache) : [index](index, offset, index, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"""
    else:
        inputs["qg"] = f32(qg)
        inputs["kg"] = f32(kg)
        command += f"\n  %epsilon = scalar.constant {EPSILON:.9e} : f32"
        if gate:
            inputs.pop("map")
            inputs["row_table"] = i32([0] * 512 + [1, 0])
            control = [active, 1, 0, active, base, 0, 0, -1]
            inputs["q"] = f32(
                [x for i in range(0, len(q), h) for x in q[i : i + h] + g[i : i + h]]
            )
            gates = [1 / (1 + math.exp(-x)) for x in g[: active * qw]]
            outputs["gate"] = (
                "f32",
                gates + [-71.0] * ((rows - active) * qw),
                [(0, active * qw, 0.000005), (active * qw, (rows - active) * qw, None)],
            )
            command += "\n" + constants(spans=2)
            command += """
  kernel.launch @qwen38_attention_prepare_spans[%rows, %spans](%control, %row_table, %zero, %epsilon, %q, %k, %v, %qg, %kg, %query, %gate, %cache) : [index, index](buffer, buffer, offset, f32, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"""
        else:
            command += "\n" + constants(
                qh=qh,
                kh=kh,
                pairs=pairs,
                capacity=67,
                pool=128,
                mode=12 if normalized else 13,
                original=0,
            )
            command += "\n" + offsets(stride=2 * kv, vo=2 * plane)
            command += f"""
  %step = scalar.constant -0.125 : f32
  %factor = scalar.constant {GEMMA_FACTOR} : f32
  %scale = scalar.constant {QUERY_SCALE} : f32
  %unit = scalar.constant 1.0 : f32
  kernel.launch @llm.attention.qk_rope_store_h256[%rows, %qh, %kh, %mode](%mode, %qh, %kh, %capacity, %pool, %pairs, %step, %epsilon, %factor, %unit, %unit, %unit, %original, %scale, %stride, %zero, %vo, %zero, %zero, %control, %control, %map, %q, %k, %v, %qg, %kg, %v, %query, %cache) : [index, index, index, index](index, index, index, index, index, index, f32, f32, f32, f32, f32, f32, index, f32, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"""
    inputs["control"] = i32(control)
    return fixture(
        f"portable.fused_{family}_t{rows}_norm{int(normalized)}",
        inputs,
        outputs,
        command,
    )


def main():
    family, path = sys.argv[1:]
    cases = [
        publisher(family, rows, active, base, norm)
        for rows, active, base in ((1, 1, 64), (3, 2, 63))
        for norm in ((False, True) if family == "gemma3" else (family == "qwen35",))
    ]
    Path(path).write_text(
        CONFIG + DECLARATIONS[family] + "\n".join(cases), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
