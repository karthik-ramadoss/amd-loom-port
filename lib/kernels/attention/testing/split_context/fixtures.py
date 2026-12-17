#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 split/merge anchors, adapted from checkpoint 96fb4fdd.

The added lane0 key bias gives unequal partition maxima. Every input value is
exactly representable in F16 where required; expected math remains independent
of the GPU reduction and page-mapping implementation.
"""

from functools import lru_cache
import math
from pathlib import Path
import struct
import sys

SCALE = struct.unpack("<f", struct.pack("<f", 1 / math.sqrt(128)))[0]
NEGATIVE = -3.4028234663852886e38
# tag, capacity, physical pool (0=dense), position, count, KV heads, dirty reuse,
# optional GQA (existing cases retain2).
CASES = [
    ("small127", 8192, 8192, 126, 1, 8, False),
    ("small128", 8192, 8192, 127, 1, 8, False),
    ("small129", 8192, 8192, 128, 1, 8, False),
    ("small255", 8192, 8192, 254, 1, 8, False),
    ("small256", 8192, 8192, 255, 1, 8, False),
    ("small257", 8192, 8192, 256, 1, 8, False),
    ("dirty_small128", 8192, 8192, 126, 1, 8, True),
    ("dirty_small256", 8192, 8192, 254, 1, 8, True),
    ("small128_pool", 2048, 4096, 127, 1, 8, False),
    ("small256_dense", 2048, 0, 255, 1, 8, False),
    ("parity_gqa3_2k", 4096, 4096, 2047, 1, 8, False, 3),
    ("parity_gqa6_2k", 4096, 4096, 2047, 1, 2, False, 6),
    ("parity_gqa3_zero", 4096, 4096, 0, 0, 8, False, 3),
    ("parity_gqa6_dirty", 4096, 4096, 2046, 1, 2, True, 6),
    ("parity_gqa3_invalid_count", 4096, 4096, 0, 2, 8, False, 3),
    ("parity_gqa6_invalid_base", 4096, 4096, 4096, 1, 2, False, 6),
    ("parity_gqa3_before", 4096, 4096, 2046, 1, 8, False, 3),
    ("parity_gqa3_after", 4096, 4096, 2048, 1, 8, False, 3),
    ("parity_gqa6_before", 4096, 4096, 2046, 1, 2, False, 6),
    ("parity_gqa6_after", 4096, 4096, 2048, 1, 2, False, 6),
    ("parity_gqa3_tail", 4096, 4096, 4095, 1, 8, False, 3),
    ("parity_gqa6_tail", 4096, 4096, 4095, 1, 2, False, 6),
    ("parity_gqa3_dirty", 4096, 4096, 2046, 1, 8, True, 3),
    ("parity_gqa6_dense", 4096, 0, 2047, 1, 2, False, 6),
    ("parity_gqa6_pool", 4096, 8192, 2047, 1, 2, False, 6),
    ("parity_gqa6_short", 4096, 4096, 31, 1, 2, False, 6),
    ("parity_gqa3_legacy_short", 4096, 4096, 1, 1, 8, False, 3),
    ("parity_gqa3_negative_count", 4096, 4096, 0, -1, 8, False, 3),
    ("parity_gqa6_negative_base", 4096, 4096, -1, 1, 2, False, 6),
    ("threshold_before", 8192, 8192, 510, 1, 8, False),
    ("threshold_at", 8192, 8192, 511, 1, 8, False),
    ("threshold_after", 8192, 8192, 512, 1, 8, False),
    ("dirty_threshold", 8192, 8192, 510, 1, 8, True),
    ("route_negative_base", 8192, 8192, -1, 1, 8, False),
    ("route_negative_count", 8192, 8192, 0, -1, 8, False),
    ("route_excess_count", 8192, 8192, 0, 2, 8, False),
    ("route_capacity_tail", 8192, 8192, 8192, 1, 8, False),
    ("route_one", 8192, 8192, 0, 1, 8, False),
    ("route_before", 8192, 8192, 1352, 1, 8, False),
    ("route_at", 8192, 8192, 1353, 1, 8, False),
    ("route_long", 8192, 8192, 8191, 1, 8, False),
    ("route_after", 8192, 8192, 1354, 1, 8, False),
    ("route_pool", 2048, 4096, 1353, 1, 8, False),
    ("route_dense", 2048, 0, 1353, 1, 8, False),
    ("dirty_context", 8192, 8192, 1352, 1, 8, True),
    ("cross32", 8192, 8192, 31, 1, 8, False),
    ("cross128", 8192, 8192, 127, 1, 8, False),
    ("cross512", 8192, 8192, 511, 1, 8, False),
    ("short", 8192, 8192, 1353, 1, 8, False),
    ("long", 8192, 8192, 8191, 1, 8, False),
    *[
        (f"visible{n}", 128, 256, n - 1, 1, 8, False)
        for n in (1, 31, 32, 33, 63, 64, 65)
    ],
    ("dense", 128, 0, 64, 1, 8, False),
    ("kh4", 128, 256, 64, 1, 4, False),
    ("zero", 128, 256, 0, 0, 8, False),
    ("negative_base", 128, 256, -1, 1, 8, False),
    ("negative_count", 128, 256, 0, -1, 8, False),
    ("excess_count", 128, 256, 0, 2, 8, False),
    ("capacity_tail", 128, 256, 128, 1, 8, False),
    ("dirty_append_reset", 128, 256, 63, 1, 8, True),
    # Short allocated contexts exercise the production template's own bounded
    # scratch, separately from the direct adaptive arm's 64-slot test buffer.
    ("adaptive_c127_tail", 127, 0, 126, 1, 8, False),
    ("adaptive_c128_tail", 128, 0, 127, 1, 8, False),
    ("adaptive_c512_short32", 512, 512, 31, 1, 8, False),
    ("adaptive_c512_before", 512, 512, 126, 1, 8, False),
    ("adaptive_c512_at", 512, 512, 127, 1, 8, False),
    ("adaptive_c512_after", 512, 512, 128, 1, 8, False),
    ("adaptive_c512_v256", 512, 512, 255, 1, 8, False),
    ("adaptive_c512_v257", 512, 512, 256, 1, 8, False),
    ("adaptive_c512_tail", 512, 0, 511, 1, 8, False),
    ("adaptive_c512_pool", 512, 1024, 256, 1, 8, False),
    ("adaptive_c2048_v257", 2048, 2048, 256, 1, 8, False),
    ("adaptive_c512_zero", 512, 512, 0, 0, 8, False),
    ("adaptive_c512_negative_count", 512, 512, 127, -1, 8, False),
    ("adaptive_c512_negative_base", 512, 512, -1, 1, 8, False),
    ("adaptive_c512_excess_count", 512, 512, 127, 2, 8, False),
    ("adaptive_c512_invalid_base", 512, 512, 512, 1, 8, False),
    ("adaptive_c512_dirty", 512, 1024, 126, 1, 8, True),
    ("adaptive_one", 128, 0, 0, 1, 4, False),
    ("adaptive_63", 128, 256, 62, 1, 4, False),
    ("adaptive_aligned_2048", 4096, 4096, 2047, 1, 8, False),
    ("adaptive_short32", 4096, 4096, 31, 1, 8, False),
    ("adaptive_control256", 4096, 4096, 255, 1, 8, False),
    ("adaptive_parts9", 4096, 4096, 256, 1, 8, False),
    ("adaptive_parts63", 4096, 4096, 2015, 1, 8, False),
    ("adaptive_parts64", 4096, 4096, 2016, 1, 8, False),
    ("adaptive_empty64", 4096, 4096, 2048, 1, 8, False),
    ("adaptive_target2176", 4096, 4096, 2175, 1, 8, False),
    ("adaptive_tail", 4096, 4096, 4095, 1, 8, False),
    ("adaptive_dense", 4096, 0, 2175, 1, 8, False),
    ("adaptive_pool", 4096, 8192, 2175, 1, 8, False),
    ("adaptive_zero", 4096, 4096, 0, 0, 8, False),
    ("adaptive_negative_count", 4096, 4096, 0, -1, 8, False),
    ("adaptive_negative_base", 4096, 4096, -1, 1, 8, False),
    ("adaptive_excess_count", 4096, 4096, 0, 2, 8, False),
    ("adaptive_invalid_base", 4096, 4096, 4096, 1, 8, False),
    ("adaptive_dirty", 4096, 4096, 255, 1, 8, True),
]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def query(head, lane):
    return (head % 5 - 2) / 32 + (lane % 11 - 5) / 64


def key(token, head, lane):
    return ((token + head * 3 + lane) % 17 - 8) / 64 + (
        (token // 32) / 64 if lane == 0 else 0
    )


def common_value(token, head):
    return (token % 13 - 6) / 8 + (head % 5) / 16


@lru_cache(maxsize=None)
def anchors(
    length,
    kh,
    gqa=2,
    maximum_parts=8,
    storage_slots=None,
    head_size=128,
    window=0,
    sink_mode=0,
    sink_values=None,
    score_scale=None,
    query_scale=1.0,
):
    """F64 full and independent max-rescaled partition anchors."""
    output, workspace, empty = [], [], []
    scale = f32(1 / math.sqrt(head_size) if score_scale is None else score_scale)
    visible = min(length, window) if window else length
    begin = length - visible
    requested = min(maximum_parts, (visible + 31) // 32) if visible else 1
    slots = storage_slots or (8 if maximum_parts == 8 else max(8, requested))
    per = (visible + requested - 1) // requested
    maxima_differ = False
    for head in range(kh * gqa):
        kv = head // gqa
        queries = [f32(query(head, lane) * query_scale) for lane in range(head_size)]
        # Dyadic terms make this period decomposition exact in F64. It avoids
        # regenerating the same 128-column sum for every logical cache token.
        periodic = [
            sum(
                queries[lane] * ((t + kv * 3 + lane) % 17 - 8) / 64
                for lane in range(head_size)
            )
            for t in range(17)
        ]
        scores = [
            (periodic[t % 17] + queries[0] * (t // 32) / 64) * scale
            for t in range(length)
        ]
        if length:
            maximum = max(scores[begin:])
            sink = f32(
                sink_values[head]
                if sink_values is not None
                else sink_mode * 4 + head / 32
            )
            if sink_mode:
                maximum = max(maximum, sink)
            weights = [math.exp(s - maximum) for s in scores[begin:]]
            denom = sum(weights) + (math.exp(sink - maximum) if sink_mode else 0)
            mean = (
                sum(
                    w * common_value(t, kv)
                    for t, w in zip(range(begin, length), weights)
                )
                / denom
            )
            output.extend(
                f32(mean + (sum(weights) / denom) * (lane % 7) / 32)
                for lane in range(head_size)
            )
        else:
            output.extend([0.0] * head_size)
        maxima = []
        for part in range(slots):
            if storage_slots is not None and part >= requested:
                workspace.extend([math.nan] * (head_size + 2))
                continue
            start, end = begin + part * per, min(begin + (part + 1) * per, length)
            if start >= end:
                workspace.extend([NEGATIVE, 0.0] + [0.0] * head_size)
                empty.append((head * slots + part) * (head_size + 2))
                continue
            maximum = max(scores[start:end])
            maxima.append(maximum)
            weights = [math.exp(scores[t] - maximum) for t in range(start, end)]
            denom = sum(weights)
            numerator = sum(
                w * common_value(t, kv) for t, w in zip(range(start, end), weights)
            )
            workspace.extend([f32(maximum), f32(denom)])
            workspace.extend(
                f32(numerator + denom * (lane % 7) / 32) for lane in range(head_size)
            )
        maxima_differ |= bool(maxima and max(maxima) - min(maxima) > 0.0001)
    if maximum_parts > 1 and length in (
        128,
        129,
        256,
        257,
        512,
        513,
        1353,
        1354,
        2048,
        8192,
    ):
        assert maxima_differ, "Data must exercise unequal partition maxima"
    return output, workspace, empty


def bank(name, values):
    return (
        f'global.rodata.def @{name} = bytes("'
        + b"".join(struct.pack("<f", v) for v in values).hex()
        + '")\n'
    )


def cache_tiles(lines, emitted, heads, lanes):
    """Store only the 17 key phases and 13 value phases for each KV geometry."""
    name = f"fixture.kv_h{lanes}_kh{heads}"
    if name not in emitted:
        for plane, period, value in (
            ("keys", 17, key),
            ("values", 13, lambda t, h, d: common_value(t, h) + (d % 7) / 32),
        ):
            data = b"".join(
                struct.pack("<e", value(t, h, d))
                for t in range(period)
                for h in range(heads)
                for d in range(lanes)
            )
            lines.append(f'global.rodata.def @{name}.{plane} = bytes("{data.hex()}")\n')
        emitted.add(name)
    return name


def seed_cache(name, tile, heads, lanes, stride, physical, key_origin, value_origin):
    """Seed cache rows on the host, keeping the original tensor's gaps poisoned."""
    return f"""func.def @{name}.seed_token(%logical:index,%cache:buffer) {{
  %p = func.call @{name}.physical(%logical) : (index) -> (index)
  %row_stride = index.constant {stride * 2} : offset
  %row_bytes = index.constant {heads * lanes * 2} : offset
  %ko = index.constant {key_origin} : offset
  %vo = index.constant {value_origin} : offset
  %row = index.scale %p,%row_stride : index, offset -> offset
  %key_at = index.add %ko,%row : offset
  %value_at = index.add %vo,%row : offset
  %key_period = index.constant 17 : index
  %value_period = index.constant 13 : index
  %key_phase = index.rem %logical,%key_period : index
  %value_phase = index.rem %logical,%value_period : index
  %key_src = index.scale %key_phase,%row_bytes : index, offset -> offset
  %value_src = index.scale %value_phase,%row_bytes : index, offset -> offset
  %kb = global.load @{tile}.keys : buffer
  %vb = global.load @{tile}.values : buffer
  buffer.copy %kb[%key_src],%cache[%key_at],%row_bytes
  buffer.copy %vb[%value_src],%cache[%value_at],%row_bytes
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %heads = index.constant {heads} : index
  %lanes = index.constant {lanes} : index
  %segment_width = index.constant 32 : index
  %segment = index.div %logical,%segment_width : index
  %segment_i = index.cast %segment : index to i32
  %segment_f = scalar.uitofp %segment_i : i32 to f32
  %s64 = scalar.constant 0.015625 : f32
  %bias = scalar.mulf %segment_f,%s64 : f32
  %keys = buffer.view %cache[%ko] : buffer -> view<{physical}x{stride}xf16>
  scf.for %h = [%zero to %heads step %one] {{
    %col = index.mul %h,%lanes : index
    %packed = view.load %keys[%p,%col] : view<{physical}x{stride}xf16> -> f16
    %base = scalar.extf %packed : f16 to f32
    %key = scalar.addf %base,%bias : f32
    %value = scalar.fptrunc %key : f32 to f16
    view.store %value,%keys[%p,%col] : f16,view<{physical}x{stride}xf16>
  }}
  func.return
}}
"""


def half_probability_anchors(length, kh, gqa, head_size):
    """Independent native-short contract: normalized half P and half products."""

    def half(value):
        return struct.unpack("<e", struct.pack("<e", value))[0]

    result = []
    scale = f32(1 / math.sqrt(head_size))
    for head in range(kh * gqa):
        kv = head // gqa
        scores = [
            sum(
                query(head, lane)
                * (((t + kv * 3 + lane) % 17 - 8) / 64 + (t // 32) / 64 * (lane == 0))
                for lane in range(head_size)
            )
            * scale
            for t in range(length)
        ]
        maximum = max(scores)
        weights = [math.exp(v - maximum) for v in scores]
        denominator = sum(weights)
        probabilities = [half(f32(w / denominator)) for w in weights]
        for lane in range(head_size):
            terms = [
                half(p * half(common_value(t, kv) + (lane % 7) / 32))
                for t, p in enumerate(probabilities)
            ]
            acc = 0.0
            for t in range(0, length, 2):
                pair = f32(terms[t] + (terms[t + 1] if t + 1 < length else 0.0))
                acc = f32(acc + pair)
            result.append(acc)
    return result


def fixtures(
    decode_state=False,
    generalized=False,
    region=False,
    adapters=False,
    projection=False,
    partitions=False,
    native_adapters=False,
    shared_native=False,
    model_adapters=False,
    native_windows=False,
    sink_callers=None,
    gate_callers=None,
    llama_adapters=None,
    sink_values=None,
    caller_window=None,
    caller_cases=None,
    caller_capacity=None,
    caller_pool=None,
    gpu_init=False,
    setup_bridge=False,
):
    native_windows = native_windows or bool(sink_callers) or bool(gate_callers)
    region = region or bool(gate_callers)
    if sink_values is not None:
        sink_values = tuple(sink_values)
    partitions = partitions or native_windows
    shared_native = shared_native or native_windows
    projection = projection or partitions
    native_adapters = native_adapters or model_adapters
    adapters = adapters or native_adapters or bool(llama_adapters)
    region = region or adapters
    generalized = generalized or region or projection
    decode_state = decode_state or generalized
    gpu_cases = []
    emitted_cache_tiles = set()
    lines = [
        "// Generated independent F64 anchors.\n",
        f"""config.def @loom_port.model.query_heads = 24 : index
config.def @loom_port.model.kv_heads = 8 : index
config.def @loom_port.model.head_size = 128 : index
config.def @loom_port.model.kv_size = 1024 : index
config.def @loom_port.model.layer_count = 2 : index
config.def @loom_port.model.attention_scale = {SCALE!r} : f32
config.def @loom_port.attention.cache_capacity = 4096 : index
config.def @loom_port.attention.pool_capacity = 4096 : index
""",
        """
template.decl @loom_port.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llama32_attention_rows(%R:index) launch(%layer:index,%cb:offset,%phase:index,%co:offset,%begin:index,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
func.decl readonly @llm.attention.h128_split_counts(%capacity:index,%rows:index,%heads:index,%minimum:index,%origin:offset,%epoch:buffer) -> (index,index)
template.decl @llm.decoder.attend_h128(%rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %pool: index, %scale: f32, %cache_base: offset, %control_origin: offset, %map_origin: offset, %epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer)
func.decl readonly @llm.decoder.h128_context_counts(%capacity:index,%qh:index,%kh:index,%origin:offset,%epoch:buffer) -> (index,index)

kernel.decl @llm.platform.attention.h128_gqa2_rows(%R:index,%K:index) launch(%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.decoder.attention_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
kernel.decl @llm.attention.split_context_h128(%R:index,%QH:index) launch(%R:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer)
kernel.decl @llm.attention.split_context_h128_adaptive(%R:index,%QH:index,%slots:index) launch(%R:index,%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer)
kernel.decl @llm.attention.combine_context_h128_adaptive(%R:index,%QH:index) launch(%C:index,%co:offset,%epoch:buffer,%workspace:buffer,%out:buffer)
func.decl readonly @llm.decoder.h128_adaptive_counts(%capacity:index,%qh:index,%kh:index,%origin:offset,%epoch:buffer) -> (index,index,index)
kernel.decl @llm.attention.combine_context_h128(%R:index,%QH:index) launch(%C:index,%co:offset,%epoch:buffer,%workspace:buffer,%out:buffer)
""",
    ]
    if decode_state:
        lines[2] = ""
        lines.append("""
func.decl readonly @llm.attention.h128_decode_counts(%capacity:index,%heads:index,%slots:index,%origin:offset,%epoch:buffer) -> (index,index)
kernel.decl @llm.attention.decode_state_h128(%heads:index,%parts:index) launch(%kh:index,%layer:index,%layers:index,%capacity:index,%pool:index,%slots:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer,%state:buffer,%output:buffer)
kernel.decl @llm.attention.combine_decode_state_h128(%heads:index) launch(%capacity:index,%slots:index,%co:offset,%so:offset,%oo:offset,%epoch:buffer,%state:buffer,%out:buffer)
""")
    cases = (
        [
            ("state_" + tag, 4096, pool, base, count, kh, dirty, gqa)
            for tag, pool, base, count, kh, dirty, gqa in [
                ("one", 4096, 0, 1, 2, False, 6),
                ("one_slot", 0, 256, 1, 2, False, 6),
                ("short32", 4096, 31, 1, 8, False, 3),
                ("two33", 0, 32, 1, 2, False, 6),
                ("empty_last", 4096, 2048, 1, 8, False, 3),
                ("zero", 4096, 0, 0, 2, False, 6),
                ("negative_count", 4096, 0, -1, 2, False, 6),
                ("excess_count", 4096, 0, 2, 8, False, 3),
                ("negative_base", 4096, -1, 1, 8, False, 3),
                ("outside", 4096, 4096, 1, 2, False, 6),
                ("dirty", 4096, 63, 1, 2, True, 6),
            ]
        ]
        if decode_state
        else CASES
    )
    if generalized:
        cases = [
            (
                f"general_h{H}_g{gqa}_k{kh}",
                length,
                2 * ((length + 63) // 64) * 64 if i % 2 else 0,
                length - 1,
                1,
                kh,
                False,
                gqa,
                H,
                window,
                0,
            )
            for H in (64, 128)
            for i, (gqa, kh, length, window) in enumerate(
                [
                    (2, 8, 1, 0),
                    (6, 2, 31, 0),
                    (3, 8, 32, 0),
                    (4, 8, 33, 0),
                    (8, 4, 63, 0),
                    (7, 4, 64, 0),
                    (7, 2, 65, 0),
                    (1, 40, 127, 0),
                    (16, 1, 128, 0),
                ]
            )
        ] + [
            (f"general_{tag}", C, P, base, count, kh, dirty, gqa, H, window, sink)
            for tag, C, P, base, count, kh, dirty, gqa, H, window, sink in [
                ("one_slot", 128, 256, 64, 1, 2, False, 7, 64, 0, 0),
                ("seven_slots", 512, 1024, 256, 1, 2, False, 7, 128, 0, 0),
                ("long64", 8192, 8192, 4095, 1, 4, False, 8, 64, 0, 0),
                ("long128", 8192, 8192, 8191, 1, 8, False, 3, 128, 0, 0),
                ("window128", 8192, 8192, 4096, 1, 2, False, 7, 64, 128, 0),
                ("window512", 8192, 8192, 8191, 1, 8, False, 3, 128, 512, 0),
                ("sink_high_single", 128, 256, 31, 1, 2, False, 6, 64, 0, 1),
                ("sink_low_multi", 4096, 4096, 2048, 1, 8, False, 3, 128, 0, -1),
                ("sink_high_window", 4096, 8192, 2048, 1, 2, False, 7, 64, 128, 1),
                ("sink_invalid", 128, 256, -1, 1, 2, False, 6, 128, 0, 1),
                ("negative_count", 128, 256, 0, -1, 2, False, 6, 64, 0, 0),
                ("excess_count", 128, 0, 0, 2, 8, False, 3, 128, 0, 0),
                ("outside", 128, 256, 128, 1, 2, False, 7, 64, 0, 0),
                ("dirty", 128, 256, 63, 1, 2, True, 7, 64, 32, 1),
                ("dirty_global", 128, 256, 63, 1, 8, True, 3, 128, 0, 1),
            ]
        ]
        lines[
            3
        ] = """func.decl readonly @llm.attention.decode_counts(%capacity:index,%window:index,%heads:index,%slots:index,%co:offset,%control:buffer) -> (index,index)
kernel.decl @llm.platform.attention.decode_state(%H:index,%QH:index,%KH:index,%parts:index) launch(%H:index,%QH:index,%KH:index,%capacity:index,%window:index,%pool:index,%slots:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%has_sink:i1,%sink_origin:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%state:buffer,%sinks:buffer,%out:buffer)
kernel.decl @llm.platform.attention.combine_decode_state(%heads:index) launch(%H:index,%QH:index,%capacity:index,%window:index,%slots:index,%co:offset,%so:offset,%oo:offset,%has_sink:i1,%sink_origin:offset,%control:buffer,%state:buffer,%sinks:buffer,%out:buffer)
"""
    if region:
        cases = [
            ("region_qwen2", 4096, 4096, 2047, 1, 2, False, 7, 64, 0, 0),
            ("region_llama", 4096, 4096, 2047, 1, 8, False, 3, 128, 0, 0),
        ]
        lines[
            3
        ] += """kernel.decl @llm.decoder.attention_rows_h64(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
template.decl @check.llama.baseline_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)
template.decl @loom_port.llama.attend_rows(%layer:index,%phase:index,%rows:index,%co:offset,%cb:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)
"""
    if adapters:
        cases = [
            (f"adapter_{model}_{tag}", 4096, 4096, base, count, kh, dirty, gqa, h, 0, 0)
            for model, kh, gqa, h in [("qwen2", 2, 7, 64), ("llama", 8, 3, 128)]
            for tag, base, count, dirty in [
                ("short32", 31, 1, False),
                ("page64", 63, 1, False),
                ("p255", 255, 1, False),
                ("p256", 256, 1, False),
                ("before_split", 2046, 1, False),
                ("long2048", 2047, 1, False),
                ("after_split", 2048, 1, False),
                ("zero", 0, 0, False),
                ("negative_count", 0, -1, False),
                ("negative_base", -1, 1, False),
                ("capacity", 4096, 1, False),
                ("too_many", 0, 2, False),
                ("dirty", 255, 1, True),
            ]
        ]
        lines[
            3
        ] += """template.decl @llm.decoder.attend_h64(%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%capacity:index,%pool:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)
"""
    late_layer = llama_adapters == "deep_h128"
    if llama_adapters:
        h, kh, gqa = {
            "h32": (32, 8, 4),
            "h64": (64, 8, 4),
            "h96": (96, 4, 8),
            "deep_h128": (128, 1, 8),
            "h128": (128, 4, 4),
            "h128_gqa4_32": (128, 8, 4),
        }[llama_adapters]
        cases = [
            tuple(list(c[:5]) + [kh, c[6], gqa, h] + list(c[9:]))
            for c in cases
            if c[0].startswith("adapter_llama_")
        ]
        if llama_adapters == "h128_gqa4_32":
            cases = [
                (
                    f"adapter_llama_{tag}",
                    4096,
                    4096,
                    base,
                    count,
                    kh,
                    dirty,
                    gqa,
                    h,
                    0,
                    0,
                )
                for tag, base, count, dirty in (
                    ("below_ordered", 510, 1, False),
                    ("first_ordered", 511, 1, False),
                    ("partial_tile", 512, 1, False),
                    ("last_ordered", 2046, 1, False),
                    ("first_grouped", 2047, 1, False),
                    ("negative_count", 511, -1, False),
                )
            ]
        context = 4096
        if llama_adapters in ("h32", "h96", "deep_h128"):
            context = 2048 if late_layer else 128
            cases = [
                (
                    f"adapter_llama_{position}",
                    context,
                    context,
                    position,
                    1,
                    kh,
                    False,
                    gqa,
                    h,
                    0,
                    0,
                )
                for position in (31, context - 1)
            ]
        lines[1] = f"""config.def @loom_port.model.query_heads = {kh*gqa} : index
config.def @loom_port.model.kv_heads = {kh} : index
config.def @loom_port.model.head_size = {h} : index
config.def @loom_port.model.kv_size = {kh*h} : index
config.def @loom_port.model.layer_count = {80 if late_layer else 2} : index
config.def @loom_port.model.attention_scale = {f32(1/math.sqrt(h))!r} : f32
config.def @loom_port.attention.cache_capacity = {context} : index
config.def @loom_port.attention.pool_capacity = {context} : index
"""
    if llama_adapters == "h32":
        lines[
            1
        ] += """config.decl @llm.platform.attention.compact_h64 : %enabled: index where [range(%enabled, 0, 1)]
"""
    if projection:
        cases = [
            (f"adapter_qwen2_{tag}", 4096, 4096, base, count, 2, dirty, 7, 64, 0, 0)
            for tag, base, count, dirty in [
                ("short32", 31, 1, False),
                ("page64", 63, 1, False),
                ("p255", 255, 1, False),
                ("p256", 256, 1, False),
                ("before_split", 2046, 1, False),
                ("long2048", 2047, 1, False),
                ("after_split", 2048, 1, False),
                ("long4096", 4095, 1, False),
                ("zero", 0, 0, False),
                ("negative_count", 0, -1, False),
                ("negative_base", -1, 1, False),
                ("capacity", 4096, 1, False),
                ("too_many", 0, 2, False),
                ("dirty", 255, 1, True),
            ]
        ]
        lines[
            3
        ] = """kernel.decl @llm.platform.attention.native_state_h64(%QH:index,%KH:index) launch(%KH:index,%C:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%state:buffer,%out:buffer)
"""
    if partitions:
        cases += [
            ("native_parts2", 4096, 4096, 32, 1, 2, False, 7, 64, 0, 0),
            ("native_parts63", 4096, 4096, 1984, 1, 2, False, 7, 64, 0, 0),
            ("native_empty_last", 4096, 4096, 2048, 1, 2, False, 7, 64, 0, 0),
            ("native_seven_slots", 4096, 4096, 256, 1, 2, False, 7, 64, 0, 0),
            ("native_one_slot", 4096, 4096, 4095, 1, 2, False, 7, 64, 0, 0),
        ]
        lines[
            3
        ] = """func.decl readonly @llm.attention.decode_counts(%capacity:index,%window:index,%heads:index,%slots:index,%co:offset,%control:buffer) -> (index,index)
kernel.decl @llm.platform.attention.native_partition_h64(%QH:index,%parts:index) launch(%KH:index,%C:index,%P:index,%S:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%state:buffer,%out:buffer)
kernel.decl @llm.platform.attention.combine_decode_state(%heads:index) launch(%H:index,%QH:index,%capacity:index,%window:index,%slots:index,%co:offset,%so:offset,%oo:offset,%has_sink:i1,%sink_origin:offset,%control:buffer,%state:buffer,%sinks:buffer,%out:buffer)
"""
    if native_adapters:
        cases = [case for case in cases if case[0].startswith("adapter_qwen2_")]
        cases.append(
            ("adapter_qwen2_long4096", 4096, 4096, 4095, 1, 2, False, 7, 64, 0, 0)
        )
        lines[
            3
        ] += """template.decl @llm.attention.decode_native_h64(%H:index,%QH:index,%KH:index,%layer:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%q:buffer,%epoch:buffer,%map:buffer,%cache:buffer,%out:buffer)
"""
    if shared_native:
        # The old native modes stay byte-identical. New coverage reuses their
        # independent raw-state, ownership and complete-operation references.
        old_cases = cases
        cases = [
            tuple(list(case[:8]) + [h] + list(case[9:]))
            for h in (64, 128)
            for case in old_cases
        ]
        cases += [
            (f"shared_ratio_{kh}_{gqa}_{h}", 128, 256, 64, 1, kh, False, gqa, h, 0, 0)
            for h in (64, 128)
            for kh, gqa in [
                (8, 2),
                (2, 6),
                (8, 3),
                (8, 4),
                (4, 8),
                (4, 7),
                (2, 7),
                (40, 1),
                (1, 16),
            ]
        ]
        cases += [
            (f"shared_{tag}_{h}", c, pool, base, count, 2, dirty, 6, h, 0, 0)
            for h in (64, 128)
            for tag, c, pool, base, count, dirty in [
                ("dense", 128, 0, 64, 1, False),
                ("unequal", 4096, 8192, 2048, 1, False),
                ("long", 8192, 8192, 8191, 1, False),
                ("dirty", 128, 256, 63, 1, True),
            ]
        ]
        cases += [
            (f"packed_kv{length}", 4096, 4096, length - 1, 1, 4, False, ratio, h, 0, 0)
            for h in (64, 128)
            for length, ratio in ((1, 2), (63, 3), (512, 4), (2048, 7))
        ]
        # Names distinguish H64 and H128 banks even for the retained cases.
        if partitions:
            lines[
                3
            ] += """kernel.decl @llm.platform.attention.native_partition_h128(%QH:index,%parts:index) launch(%KH:index,%C:index,%P:index,%S:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%state:buffer,%out:buffer)
"""
        if native_adapters:
            lines[
                3
            ] += """kernel.decl @llm.decoder.attention_rows_h128(%R:index,%QH:index,%KH:index) launch(%KH:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
template.decl @llm.attention.decode_native(%H:index,%key_columns:index,%value_columns:index,%QH:index,%KH:index,%layer:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%q:buffer,%epoch:buffer,%map:buffer,%cache:buffer,%out:buffer)
"""
    if native_windows:
        # Finite window/sink extension; every pre-existing generator mode stays exact.
        cases = [
            (tag, c, pool, pos, count, 2, dirty, 6, h, window, sink)
            for h in (64, 128)
            for tag, c, pool, pos, count, dirty, window, sink in [
                ("window_one", 128, 256, 64, 1, False, 1, 1),
                ("sink_low_p1", 128, 0, 30, 1, False, 0, -1),
                ("sink_high_p1", 128, 256, 31, 1, False, 0, 1),
                ("window31", 128, 256, 64, 1, False, 31, 0),
                ("window32", 128, 256, 64, 1, False, 32, 1),
                ("window33", 128, 256, 64, 1, False, 33, -1),
                ("window128", 4096, 8192, 2048, 1, False, 128, 1),
                ("window512", 4096, 8192, 4095, 1, False, 512, -1),
                ("window_gt_capacity", 65, 128, 64, 1, False, 512, 1),
                ("window_global63", 4096, 4096, 1984, 1, False, 0, 1),
                ("window_empty_last", 4096, 8192, 2048, 1, False, 0, -1),
                ("native_one_slot", 4096, 8192, 4095, 1, False, 512, 1),
                ("native_seven_slots", 4096, 8192, 4095, 1, False, 512, -1),
                ("window_dirty", 128, 256, 63, 1, True, 128, 1),
                ("window_inactive", 128, 256, 0, 0, False, 1, 1),
                ("window_negative_count", 128, 256, 0, -1, False, 1, 1),
                ("window_excess_count", 128, 256, 0, 2, False, 1, 1),
                ("window_negative_base", 128, 256, -1, 1, False, 1, 1),
                ("window_past_capacity", 128, 256, 128, 1, False, 1, 1),
            ]
        ]
        for h in (64, 128):
            lines[
                3
            ] += f"kernel.decl @llm.platform.attention.native_window_partition_h{h}(%QH:index,%parts:index) launch(%KH:index,%C:index,%W:index,%P:index,%S:index,%defer:i1,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%so:offset,%oo:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%state:buffer,%out:buffer)\n"
        lines[
            3
        ] += "template.decl @llm.attention.decode_native_window(%H:index,%QH:index,%KH:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%co:offset,%mo:offset,%qo:offset,%oo:offset,%has_sink:i1,%sink_origin:offset,%q:buffer,%control:buffer,%map:buffer,%cache:buffer,%sinks:buffer,%out:buffer)\n"
    if sink_callers:
        h, keys = (64, 8) if sink_callers == "gptoss" else (128, 4)
        cases = [
            tuple(list(c[:5]) + [keys] + [c[6], 8] + list(c[8:]))
            for c in cases
            if c[8] == h and c[10]
        ]
        cases.append(
            ("sink_scalar_large_window", 65, 128, 64, 1, keys, False, 8, h, 262145, 1)
        )
        if caller_cases is not None:
            cases = [c for c in cases if c[0] in caller_cases]
        if caller_capacity is not None:
            cases = [
                tuple(
                    [
                        c[0],
                        caller_capacity,
                        caller_pool if caller_pool is not None else caller_capacity,
                    ]
                    + list(c[3:])
                )
                for c in cases
            ]
        if caller_window is not None:
            cases = [tuple(list(c[:9]) + [caller_window, c[10]]) for c in cases]
        if sink_values is not None:
            assert len(sink_values) == keys * 8
            assert all(math.isfinite(x) for x in sink_values)
        # Attend-only fixtures supply preparation's required pure config seam.
        # Actual model roots separately consume the generated per-layer policy.
        returns = "index" if sink_callers == "gptoss" else "index, index"
        values = "%zero" if sink_callers == "gptoss" else "%zero, %pairs"
        lines[
            3
        ] += f"func.def public pure inline @loom_port.config.layer_window(%layer:index) -> ({returns}) {{\n %zero=index.constant 0:index\n %pairs=index.constant {h // 2}:index\n func.return {values} : {returns}\n}}\n"
        lines[
            3
        ] += "template.decl @llm.decoder.sink_attention.attend(%rows:index,%qh:index,%kh:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%zero:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%sinks:view<[%qh]xf32>,%out:buffer)\n"
        lines[
            3
        ] += f"kernel.decl @llm.attention.attend_sink_h{h}(%rows:index,%qh:index) launch(%rows:index,%qh:index,%kh:index,%C:index,%W:index,%P:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%so:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%sinks:buffer,%out:buffer)\n"
    if gate_callers:
        kind, kh, ratio, local_window = {
            "lfm3": (0, 4, 4, 256),
            "laguna": (1, 8, 6, 512),
            "muse-glimmer": (2, 2, 16, 2048),
            "mellum": (3, 4, 8, 1024),
        }[gate_callers]
        cases = [
            (f"gate_{tag}", C, pool, base, count, kh, dirty, ratio, 128, window, 0)
            for tag, C, pool, base, count, dirty, window in [
                ("one", 128, 0, 0, 1, False, 0),
                ("short32", 128, 256, 31, 1, False, 0),
                ("two33", 128, 256, 32, 1, False, 0),
                ("rollover", 128, 256, 64, 1, False, 0),
                ("global", 4096, 4096, 2048, 1, False, 0),
                ("local", 4096, 8192, 2048, 1, False, local_window),
                ("window_gt_C", 65, 128, 64, 1, False, local_window),
                ("zero", 128, 256, 0, 0, False, 0),
                ("negative_count", 128, 256, 0, -1, False, 0),
                ("excess_count", 128, 256, 0, 2, False, 0),
                ("negative_base", 128, 256, -1, 1, False, 0),
                ("outside", 128, 256, 128, 1, False, 0),
                ("dirty", 128, 256, 63, 1, True, local_window),
            ]
        ]
        if gate_callers == "mellum":
            cases += [
                (
                    f"window_edge{base}",
                    4096,
                    8192,
                    base,
                    1,
                    kh,
                    False,
                    ratio,
                    128,
                    local_window,
                    0,
                )
                for base in (1022, 1023, 1024)
            ]
        if gate_callers == "laguna":
            cases = [
                tuple(list(c[:7]) + [8 if c[9] else 6] + list(c[8:])) for c in cases
            ]
            lines.append(
                f"""func.def public pure inline @loom_port.config.layer_info(%layer:index) -> (index,index,index,index) {{
  %zero = index.constant 0 : index
  %global = index.cmp eq,%layer,%zero : index
  %global_heads = index.constant 48 : index
  %local_heads = index.constant 64 : index
  %qh = scf.select %global,%global_heads,%local_heads : index
  %h = index.constant 128 : index
  %width = index.mul %qh,%h : index
  %local_window = index.constant {local_window} : index
  %window = scf.select %global,%zero,%local_window : index
  func.return %qh,%width,%window,%zero : index,index,index,index
}}
"""
            )
        elif gate_callers in ("muse-glimmer", "mellum"):
            lines.append(
                f"""func.def public pure inline @loom_port.config.layer_window(%layer:index) -> (index,index) {{
  %zero = index.constant 0 : index
  %global = index.cmp eq,%layer,%zero : index
  %local_window = index.constant {local_window} : index
  %window = scf.select %global,%zero,%local_window : index
  func.return %window,%zero : index,index
}}
"""
            )
        signature = "(%kind:index,%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%capacity:index,%window:index,%pool:index,%scale:f32,%cache_base:offset,%co:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%gate:buffer,%cache:buffer,%out:buffer)"
        if gate_callers == "mellum":
            lines.append(
                "template.decl @llm.attention.decode_window_rows(%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%capacity:index,%window:index,%pool:index,%scale:f32,%cache_base:offset,%co:offset,%mo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%out:buffer)\n"
            )
        for family in ("decode_gated_rows", "decode_gated_scalar_rows"):
            lines.append(f"template.decl @llm.attention.{family}{signature}\n")
    if model_adapters:
        cases = [
            ("model_qwen15_short32", 4096, 4096, 31, 1, 2, False, 6, 128, 0, 0),
            ("model_qwen15_long4096", 4096, 4096, 4095, 1, 2, False, 6, 128, 0, 0),
        ]
        lines[
            3
        ] += """template.decl @check.qwen2.baseline_h128(%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
template.decl @llm.decoder.attend_h128(%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%C:index,%P:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer)
"""
    for case in cases:
        tag, C, P, position, count, kh, dirty = case[:7]
        gqa = case[7] if len(case) >= 8 else 2
        head_size, window, sink_mode = case[8:11] if generalized else (128, 0, 0)
        scale = f32(1 / math.sqrt(head_size))
        n = "context_" + tag + (f"_h{head_size}" if shared_native else "")
        adaptive = tag.startswith("adaptive_")
        maximum_parts = (
            (
                1
                if (projection and not partitions)
                or tag in ("state_one_slot", "general_one_slot", "native_one_slot")
                else 7 if tag in ("general_seven_slots", "native_seven_slots") else 64
            )
            if decode_state
            else (64 if adaptive else 8)
        )
        qh = gqa * kh
        width = qh * head_size
        query_size = width + (3 if decode_state and not region else 0)
        output_prefix = 3 if sink_callers else (7 if decode_state and not region else 0)
        gate_elements = width if gate_callers == "muse-glimmer" else qh
        gate_values = [
            (
                f32((i % 9 - 4) / 2)
                if gate_callers != "muse-glimmer"
                else f32((i % 11 + 1) / 16)
            )
            for i in range(gate_elements)
        ]
        output_width = width + output_prefix
        kvwidth = kh * head_size
        physical = P or C
        mo = 2048
        cb = 1288 if tag.startswith(("packed_", "adaptive_aligned_")) else 1284
        cache_layer = 79 if late_layer else (0 if gate_callers and not window else 1)
        row_halves = kvwidth + (8 if generalized and not region else 0)
        cachehalves = (
            cb // 2
            + 2 * (cache_layer + 1 if late_layer else 2) * physical * row_halves
            + 8
        )
        maps = mo // 4 + (C + 63) // 64 + 4
        scratch = qh * maximum_parts * (head_size + 2) + (5 if decode_state else 0)
        stages = (
            (
                {
                    "adapter_llama_dirty": [
                        (255, 1),
                        (256, 1),
                        (2046, 1),
                        (2047, 1),
                        (0, 0),
                        (0, 1),
                        (255, 1),
                        (2047, 1),
                    ],
                    "adapter_qwen2_dirty": [
                        (255, 1),
                        (256, 1),
                        (2046, 1),
                        (2047, 1),
                        (0, 0),
                        (0, 1),
                        (255, 1),
                        (2047, 1),
                    ],
                    "adaptive_dirty": [(255, 1), (256, 1), (0, 0), (2175, 1)],
                    "adaptive_c512_dirty": [(126, 1), (127, 1), (0, 0), (128, 1)],
                    "dirty_context": [(1352, 1), (1353, 1), (0, 0), (1354, 1)],
                    "dirty_threshold": [(510, 1), (511, 1), (0, 0), (512, 1)],
                    "dirty_small128": [(126, 1), (127, 1), (0, 0), (128, 1)],
                    "dirty_small256": [(254, 1), (255, 1), (0, 0), (256, 1)],
                    "parity_gqa3_dirty": [(2046, 1), (2047, 1), (0, 0), (2048, 1)],
                    "parity_gqa6_dirty": [(2046, 1), (2047, 1), (0, 0), (2048, 1)],
                }.get(tag, [(63, 1), (64, 1), (0, 0), (0, 1)])
            )
            if dirty
            else [(position, count)]
        )
        ordered = stages[-1:] + stages[:-1] if dirty else stages
        # This case tests scratch packing across a large descriptor jump. All
        # referenced cache tokens are initialized; existing dirty cases retain
        # their separate one-token publication/reset checks.
        initial_length = (
            max(base + 1 for base, active in stages if active == 1)
            if tag == "adaptive_dirty" or ((adapters or projection) and dirty)
            else position + 1 if count == 1 and 0 <= position < C else 0
        )
        outs, partials, empties = [], [], []
        carried = [math.nan] * scratch
        snapshots = []
        for base, active in stages:
            length = base + 1 if active == 1 and 0 <= base < C else 0
            out, work, empty = anchors(
                length,
                kh,
                gqa,
                maximum_parts,
                maximum_parts if decode_state else None,
                head_size,
                window,
                sink_mode,
                sink_values=sink_values,
            )
            if llama_adapters == "h32":
                # Compact split-KV accumulates F32 probabilities and values.
                # Its oracle keeps the same tolerance as the legacy half-P arm.
                lines.append(bank(n + ".compact_output", out))
            if (
                adapters
                and not shared_native
                and not model_adapters
                and (head_size == 128 or llama_adapters)
                and 0 < length <= 256
            ):
                out = half_probability_anchors(length, kh, gqa, head_size)
            if gate_callers and kind < 3 and length:

                def factor(i):
                    v = gate_values[i if kind == 2 else i // head_size]
                    return (
                        (1 / (1 + math.exp(-v)))
                        if kind == 0
                        else math.log1p(math.exp(v)) if kind == 1 else v
                    )

                out = [f32(v * factor(i)) for i, v in enumerate(out)]
            for i, value in enumerate(work):
                if not math.isnan(value):
                    carried[i + (5 if decode_state else 0)] = value
            snapshots.append(
                (
                    [-991.0] * output_prefix + out,
                    carried.copy(),
                    [i + (5 if decode_state else 0) for i in empty],
                )
            )
        if dirty:
            snapshots = snapshots[-1:] + snapshots[:-1]
        for out, work, empty in snapshots:
            outs.extend(out)
            partials.extend(work)
            empties.append(empty)
        banks = len(stages)
        outsize = banks * output_width
        worksize = banks * scratch
        lines.extend(
            [
                bank(n + ".output", outs),
                bank(n + ".partial", partials),
                bank(
                    n + ".query",
                    [query(h, i) for h in range(qh) for i in range(head_size)],
                ),
            ]
        )
        init_token = "fill_token"
        if not decode_state and initial_length:
            tile = cache_tiles(lines, emitted_cache_tiles, kh, head_size)
            key_origin = cb + 4 * cache_layer * physical * row_halves
            value_origin = key_origin + 2 * physical * row_halves
            lines.append(
                seed_cache(
                    n,
                    tile,
                    kh,
                    head_size,
                    row_halves,
                    physical,
                    key_origin,
                    value_origin,
                )
            )
            init_token = "seed_token"
        lines.append(f"""
func.def @{n}.physical(%logical:index) -> (index) {{
  %P = index.constant {P} : index
  %zero = index.constant 0 : index
  %paged = index.cmp ne,%P,%zero : index
  %answer = scf.if %paged -> (index) {{
    %page = index.constant 64 : index
    %five = index.constant 5 : index
    %seven = index.constant 7 : index
    %blocks = index.div %P,%page : index
    %lp = index.div %logical,%page : index
    %inside = index.rem %logical,%page : index
    %a = index.mul %lp,%five : index
    %b = index.add %a,%seven : index
    %block = index.rem %b,%blocks : index
    %start = index.mul %block,%page : index
    %p = index.add %start,%inside : index
    scf.yield %p : index
  }} else {{ scf.yield %logical : index }}
  func.return %answer : index
}}
func.def @{n}.epoch(%base:index,%count:i32,%epoch:buffer) {{
  %co = index.constant 12 : offset
  %base32 = index.cast %base : index to i32
  %zero = scalar.constant 0 : i32
  %words = buffer.view %epoch[%co] : buffer -> view<5xi32>
  view.store %count,%words[0] : i32,view<5xi32>
  view.store %base32,%words[1] : i32,view<5xi32>
  %unused = scalar.constant {2047 if tag == "parity_gqa3_legacy_short" else 0} : i32
  view.store %unused,%words[2] : i32,view<5xi32>
  view.store %zero,%words[3] : i32,view<5xi32>
  view.store %zero,%words[4] : i32,view<5xi32>
  func.return
}}
func.def @{n}.fill_token(%logical:index,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %H = index.constant {head_size} : index
  %KH = index.constant {kh} : index
  %p = func.call @{n}.physical(%logical) : (index) -> (index)
  %ko = index.constant {cb+4*cache_layer*physical*row_halves} : offset
  %vo = index.constant {cb+(4*cache_layer+2)*physical*row_halves} : offset
  %keys = buffer.view %cache[%ko] : buffer -> view<{physical}x{row_halves}xf16>
  %values = buffer.view %cache[%vo] : buffer -> view<{physical}x{row_halves}xf16>
  %three = index.constant 3 : index
  %seventeen = index.constant 17 : index
  %thirteen = index.constant 13 : index
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %thirtytwo = index.constant 32 : index
  %eight_i = scalar.constant 8 : i32
  %six_i = scalar.constant 6 : i32
  %s64 = scalar.constant 0.015625 : f32
  %s8 = scalar.constant 0.125 : f32
  %s16 = scalar.constant 0.0625 : f32
  %s32 = scalar.constant 0.03125 : f32
  %zf = scalar.constant 0.0 : f32
  %segment = index.div %logical,%thirtytwo : index
  %segment_i = index.cast %segment : index to i32
  %segment_f = scalar.uitofp %segment_i : i32 to f32
  %bias = scalar.mulf %segment_f,%s64 : f32
  scf.for %h = [%zero to %KH step %one] {{
    %h3 = index.mul %h,%three : index
    %lh = index.add %logical,%h3 : index
    %hb = index.mul %h,%H : index
    %hm = index.rem %h,%five : index
    %hi = index.cast %hm : index to i32
    %hf = scalar.uitofp %hi : i32 to f32
    %hp = scalar.mulf %hf,%s16 : f32
    %tm = index.rem %logical,%thirteen : index
    %ti = index.cast %tm : index to i32
    %ts = scalar.subi %ti,%six_i : i32
    %tf = scalar.sitofp %ts : i32 to f32
    %tp = scalar.mulf %tf,%s8 : f32
    %common = scalar.addf %tp,%hp : f32
    scf.for %lane = [%zero to %H step %one] {{
      %code = index.add %lh,%lane : index
      %rem = index.rem %code,%seventeen : index
      %ki = index.cast %rem : index to i32
      %ks = scalar.subi %ki,%eight_i : i32
      %kf = scalar.sitofp %ks : i32 to f32
      %base_key = scalar.mulf %kf,%s64 : f32
      %first = index.cmp eq,%lane,%zero : index
      %extra = scf.select %first,%bias,%zf : f32
      %key = scalar.addf %base_key,%extra : f32
      %lm = index.rem %lane,%seven : index
      %li = index.cast %lm : index to i32
      %lf = scalar.sitofp %li : i32 to f32
      %lp = scalar.mulf %lf,%s32 : f32
      %value = scalar.addf %common,%lp : f32
      %k16 = scalar.fptrunc %key : f32 to f16
      %v16 = scalar.fptrunc %value : f32 to f16
      %col = index.add %hb,%lane : index
      view.store %k16,%keys[%p,%col] : f16,view<{physical}x{row_halves}xf16>
      view.store %v16,%values[%p,%col] : f16,view<{physical}x{row_halves}xf16>
    }}
  }}
  func.return
}}
func.def @{n}.init(%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %base = index.constant {position} : index
  %count = scalar.constant {count} : i32
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  %mo = index.constant {mo} : offset
  %origin = index.constant 0 : offset
  %map_count = index.constant {(C+63)//64 if P else 0} : index
  %pages = buffer.view %map[%mo] : buffer -> view<{(C+63)//64}xi32>
  %five = index.constant 5 : index
  %seven = index.constant 7 : index
  %blocks = index.constant {max(1,physical//64)} : index
  scf.for %page = [%zero to %map_count step %one] {{
    %a = index.mul %page,%five : index
    %b = index.add %a,%seven : index
    %p = index.rem %b,%blocks : index
    %p32 = index.cast %p : index to i32
    view.store %p32,%pages[%page] : i32,view<{(C+63)//64}xi32>
  }}
  %length = index.constant {initial_length} : index
  scf.for %token = [%zero to %length step %one] {{
    func.call @{n}.{init_token}(%token,%cache) : (index,buffer)
  }}
""")
        if count == 1 and 0 <= position < C:
            lines.append(f"""  %query_bytes = index.constant {width * 4} : offset
  %query_origin = index.constant {12 if decode_state and not region else 0} : offset
  %bank = global.load @{n}.query : buffer
  buffer.copy %bank[%origin],%q[%query_origin],%query_bytes
""")
        lines.append("  func.return\n}\n")
        if dirty:
            lines.append(f"""
func.def @{n}.step(%base:index,%count:i32,%append:i1,%epoch:buffer,%cache:buffer) {{
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  scf.if %append {{ func.call @{n}.fill_token(%base,%cache) : (index,buffer) }}
  func.return
}}
kernel.def @{n}.advance() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%base:index,%count:i32,%append:i1,%epoch:buffer,%cache:buffer) {{
  func.call @{n}.step(%base,%count,%append,%epoch,%cache) : (index,i32,i1,buffer,buffer)
  kernel.return
}}
kernel.def @{n}.snapshot() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
}} launch(%bank:index,%out:buffer,%work:buffer) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %O = index.constant {output_width} : index
  %W = index.constant {scratch} : index
  %origin = index.constant 0 : offset
  %output = buffer.view %out[%origin] : buffer -> view<{outsize}xf32>
  %workspace = buffer.view %work[%origin] : buffer -> view<{worksize}xf32>
  %obase = index.mul %bank,%O : index
  %wbase = index.mul %bank,%W : index
  scf.for %i = [%zero to %O step %one] {{
    %v = view.load %output[%i] : view<{outsize}xf32> -> f32
    %dest = index.add %obase,%i : index
    view.store %v,%output[%dest] : f32,view<{outsize}xf32>
  }}
  scf.for %i = [%zero to %W step %one] {{
    %v = view.load %workspace[%i] : view<{worksize}xf32> -> f32
    %dest = index.add %wbase,%i : index
    view.store %v,%workspace[%dest] : f32,view<{worksize}xf32>
  }}
  kernel.return
}}
""")
        if generalized:
            lines.append(f"""func.def @{n}.sink_init(%sink:buffer) {{
  %bytes = index.constant {gate_elements * 4} : offset
  %origin = index.constant 0 : offset
  %at = index.constant {0 if gate_callers else 12} : offset
  %bank = global.load @{n}.sinks : buffer
  buffer.copy %bank[%origin],%sink[%at],%bytes
  func.return
}}
""")
        args = "%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%workspace:buffer,%out:buffer"
        types = f"tensor<10xi32>,tensor<{maps}xi32>,tensor<{query_size}xf32>,tensor<{cachehalves}xf16>,tensor<{worksize}xf32>,tensor<{outsize}xf32>"
        if generalized:
            args += ",%sinks:buffer"
            types += f",tensor<{gate_elements+4}xf32>"
            lines.append(
                bank(
                    n + ".sinks",
                    (
                        gate_values
                        if gate_callers
                        else (
                            sink_values
                            if sink_values is not None
                            else [f32(sink_mode * 4 + h / 32) for h in range(qh)]
                        )
                    ),
                )
            )
        baseline = "wave32" if gqa == 2 else "scalar"
        arms = (
            ["baseline", "grouped"]
            if region
            else ["state"] if decode_state else [baseline, "split", "selected"]
        )
        if native_windows:
            arms.append("complete")
        if sink_callers or gate_callers:
            arms = ["baseline", "selected"]
        if not gate_callers and (
            (native_windows and not sink_callers and not dirty)
            or (
                partitions
                and not sink_callers
                and not dirty
                and count == 1
                and position >= 32
                and maximum_parts > 1
            )
        ):
            arms.append("producer")
        if adaptive:
            arms.append("fixed8")
        if (
            not decode_state
            and gqa == 3
            and C == 4096
            and P == 4096
            and (position >= 256 or count != 1)
        ):
            arms.append("llama")
        if gpu_init:
            gpu_cases.append(
                dict(
                    name=n,
                    C=C,
                    P=P,
                    position=position,
                    count=count,
                    kh=kh,
                    qh=qh,
                    initial_length=initial_length,
                    head_size=head_size,
                    row_padding=row_halves - kvwidth,
                    cache_layer=cache_layer,
                    cache_prefix=cb // 2,
                    epoch_size=(7 if adapters or projection else 12),
                    advanced=generalized,
                    dirty=dirty,
                    sinks=(
                        dict(
                            elements=gate_elements,
                            origin=(0 if gate_callers else 3),
                            seed=bool(
                                (sink_mode or gate_callers)
                                and count == 1
                                and 0 <= position < C
                            ),
                            values=tuple(
                                gate_values
                                if gate_callers
                                else (
                                    sink_values
                                    if sink_values is not None
                                    else [
                                        f32(sink_mode * 4 + h / 32) for h in range(qh)
                                    ]
                                )
                            ),
                        )
                        if generalized
                        else None
                    ),
                    maps=maps,
                    width=width,
                    query_size=query_size,
                    query_offset=(3 if decode_state and not region else 0),
                    worksize=worksize,
                    outsize=outsize,
                    arms=tuple(arms),
                )
            )
        for arm in arms:
            lines.append(f"""command.def @{n}.{arm}() launch({args}) {{
  %R = index.constant 1 : index
  %QH = index.constant {qh} : index
  %KH = index.constant {kh} : index
  %C = index.constant {C} : index
  %P = index.constant {P} : index
  %layer = index.constant {cache_layer} : index
  %layers = index.constant {80 if late_layer else 2} : index
  %cb = index.constant {cb} : offset
  %co = index.constant 12 : offset
  %mo = index.constant {mo} : offset
  %scale = scalar.constant {scale!r} : f32
""")
            if arm == "llama":
                lines.append("  %phase0 = index.constant 0 : index\n")
            for stage in range(banks):
                if stage:
                    base, active = stages[stage]
                    lines.append(
                        f"  %b{stage} = index.constant {base} : index\n  %c{stage} = scalar.constant {active} : i32\n  %a{stage} = scalar.constant {'true' if stage==1 or (tag in ('dirty_context', 'dirty_threshold', 'dirty_small128', 'dirty_small256', 'parity_gqa3_dirty', 'parity_gqa6_dirty', 'adaptive_c512_dirty') and stage==3) else 'false'} : i1\n  kernel.launch @{n}.advance(%b{stage},%c{stage},%a{stage},%epoch,%cache) : (index,i32,i1,buffer,buffer)\n"
                    )
                if gate_callers:
                    family = (
                        "decode_gated_scalar_rows"
                        if arm == "baseline"
                        else "decode_gated_rows"
                    )
                    if gate_callers == "mellum" and arm != "baseline":
                        lines.append(
                            f"  %H{stage} = index.constant {head_size} : index\n"
                            f"  %window{stage} = index.constant {window} : index\n"
                            f"  template.apply<@llm.attention.decode_window_rows>(%H{stage},%R,%QH,%KH,%layer,%layers,%C,%window{stage},%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            f"  %kind{stage} = index.constant {kind} : index\n"
                            f"  %H{stage} = index.constant {head_size} : index\n"
                            f"  %window{stage} = index.constant {window} : index\n"
                            f"  template.apply<@llm.attention.{family}>(%kind{stage},%H{stage},%R,%QH,%KH,%layer,%layers,%C,%window{stage},%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%sinks,%cache,%out) : (index,index,index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                elif native_windows:
                    lines.append(
                        f"  %H{stage} = index.constant {head_size} : index\n"
                        f"  %window{stage} = index.constant {window} : index\n"
                        f"  %S{stage} = index.constant {maximum_parts} : index\n"
                        f"  %stride{stage} = index.constant {row_halves*2} : offset\n"
                        f"  %ko{stage} = index.constant {cb+4*cache_layer*physical*row_halves} : offset\n"
                        f"  %vo{stage} = index.constant {cb+(4*cache_layer+2)*physical*row_halves} : offset\n"
                        f"  %qo{stage} = index.constant 12 : offset\n"
                        f"  %so{stage} = index.constant 20 : offset\n"
                        f"  %oo{stage} = index.constant {12 if sink_callers else 28} : offset\n"
                        f"  %sink_origin{stage} = index.constant {12 if sink_mode else 1048576} : offset\n"
                        f"  %has_sink{stage} = scalar.constant {'true' if sink_mode else 'false'} : i1\n"
                        f"  %defer{stage} = scalar.constant {'true' if sink_mode or arm == 'producer' else 'false'} : i1\n"
                    )
                    if sink_callers:
                        lines.append(
                            f"  %sink_view{stage} = buffer.view %sinks[%sink_origin{stage}] : buffer -> view<[%QH]xf32>\n"
                            f"  %sink_zero{stage} = index.constant 0 : offset\n"
                        )
                        if arm == "selected":
                            lines.append(
                                f"  template.apply<@llm.decoder.sink_attention.attend>(%R,%QH,%KH,%C,%window{stage},%P,%scale,%stride{stage},%ko{stage},%vo{stage},%mo,%co,%qo{stage},%epoch,%map,%q,%cache,%sink_view{stage},%out) : (index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,view<[%QH]xf32>,buffer)\n"
                            )
                        else:
                            lines.append(
                                f"  kernel.launch @llm.attention.attend_sink_h{head_size}[%R,%QH](%R,%QH,%KH,%C,%window{stage},%P,%scale,%stride{stage},%ko{stage},%vo{stage},%mo,%co,%qo{stage},%oo{stage},%sink_zero{stage},%epoch,%map,%q,%cache,%sink_view{stage},%out) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,view<[%QH]xf32>,buffer)\n"
                            )
                    elif arm == "complete":
                        lines.append(
                            f"  template.apply<@llm.attention.decode_native_window>(%H{stage},%QH,%KH,%C,%window{stage},%P,%scale,%stride{stage},%ko{stage},%vo{stage},%co,%mo,%qo{stage},%oo{stage},%has_sink{stage},%sink_origin{stage},%q,%epoch,%map,%cache,%sinks,%out) : (index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,i1,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            f"  %parts{stage},%plain_combine{stage} = func.call readonly @llm.attention.decode_counts(%C,%window{stage},%QH,%S{stage},%co,%epoch) : (index,index,index,index,offset,buffer) -> (index,index)\n"
                            f"  %combine{stage} = scf.select %has_sink{stage},%QH,%plain_combine{stage} : index\n"
                            f"  kernel.launch @llm.platform.attention.native_window_partition_h{head_size}[%QH,%parts{stage}](%KH,%C,%window{stage},%P,%S{stage},%defer{stage},%scale,%stride{stage},%ko{stage},%vo{stage},%co,%mo,%qo{stage},%so{stage},%oo{stage},%epoch,%map,%q,%cache,%workspace,%out) : [index,index](index,index,index,index,index,i1,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                        if arm != "producer":
                            lines.append(
                                f"  kernel.launch @llm.platform.attention.combine_decode_state[%combine{stage}](%H{stage},%QH,%C,%window{stage},%S{stage},%co,%so{stage},%oo{stage},%has_sink{stage},%sink_origin{stage},%epoch,%workspace,%sinks,%out) : [index](index,index,index,index,index,offset,offset,offset,i1,offset,buffer,buffer,buffer,buffer)\n"
                            )
                elif partitions:
                    lines.append(
                        f"  %H{stage} = index.constant {head_size if shared_native else 64} : index\n"
                        f"  %window{stage} = index.constant 0 : index\n"
                        f"  %S{stage} = index.constant {maximum_parts} : index\n"
                        f"  %stride{stage} = index.constant {row_halves*2} : offset\n"
                        f"  %ko{stage} = index.constant {cb+4*cache_layer*physical*row_halves} : offset\n"
                        f"  %vo{stage} = index.constant {cb+(4*cache_layer+2)*physical*row_halves} : offset\n"
                        f"  %qo{stage} = index.constant 12 : offset\n"
                        f"  %so{stage} = index.constant 20 : offset\n"
                        f"  %oo{stage} = index.constant 28 : offset\n"
                        f"  %no{stage} = scalar.constant false : i1\n"
                        f"  %parts{stage},%combine{stage} = func.call readonly @llm.attention.decode_counts(%C,%window{stage},%QH,%S{stage},%co,%epoch) : (index,index,index,index,offset,buffer) -> (index,index)\n"
                        f"  kernel.launch @llm.platform.attention.native_partition_h{head_size if shared_native else 64}[%QH,%parts{stage}](%KH,%C,%P,%S{stage},%scale,%stride{stage},%ko{stage},%vo{stage},%co,%mo,%qo{stage},%so{stage},%oo{stage},%epoch,%map,%q,%cache,%workspace,%out) : [index,index](index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                    if arm != "producer":
                        lines.append(
                            f"  kernel.launch @llm.platform.attention.combine_decode_state[%combine{stage}](%H{stage},%QH,%C,%window{stage},%S{stage},%co,%so{stage},%oo{stage},%no{stage},%qo{stage},%epoch,%workspace,%sinks,%out) : [index](index,index,index,index,index,offset,offset,offset,i1,offset,buffer,buffer,buffer,buffer)\n"
                        )
                elif projection:
                    lines.append(
                        f"  %stride{stage} = index.constant {row_halves*2} : offset\n"
                        f"  %ko{stage} = index.constant {cb+4*cache_layer*physical*row_halves} : offset\n"
                        f"  %vo{stage} = index.constant {cb+(4*cache_layer+2)*physical*row_halves} : offset\n"
                        f"  %qo{stage} = index.constant 12 : offset\n"
                        f"  %so{stage} = index.constant 20 : offset\n"
                        f"  %oo{stage} = index.constant 28 : offset\n"
                        f"  kernel.launch @llm.platform.attention.native_state_h64[%QH,%KH](%KH,%C,%P,%scale,%stride{stage},%ko{stage},%vo{stage},%co,%mo,%qo{stage},%so{stage},%oo{stage},%epoch,%map,%q,%cache,%workspace,%out) : [index,index](index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "baseline" and region:
                    if model_adapters:
                        lines.append(
                            "  template.apply<@check.qwen2.baseline_h128>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    elif (head_size == 64 and not llama_adapters) or shared_native:
                        lines.append(
                            f"  kernel.launch @llm.decoder.attention_rows_h{head_size}[%R,%QH,%KH](%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            f"  %phase0_{stage} = index.constant 0 : index\n"
                            f"  template.apply<@check.llama.baseline_rows>(%layer,%phase0_{stage},%R,%co,%cb,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                elif native_adapters and arm == "grouped":
                    if model_adapters:
                        lines.append(
                            "  template.apply<@llm.decoder.attend_h128>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    elif shared_native:
                        # Both cache planes are full-width in these fixtures.
                        lines.append(
                            f"  %H{stage} = index.constant {head_size} : index\n"
                            f"  template.apply<@llm.attention.decode_native>(%H{stage},%H{stage},%H{stage},%QH,%KH,%layer,%C,%P,%scale,%cb,%co,%mo,%q,%epoch,%map,%cache,%out) : (index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            f"  %H{stage} = index.constant 64 : index\n"
                            f"  template.apply<@llm.attention.decode_native_h64>(%H{stage},%QH,%KH,%layer,%C,%P,%scale,%cb,%co,%mo,%q,%epoch,%map,%cache,%out) : (index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                elif adapters and arm == "grouped":
                    if head_size == 64 and not llama_adapters:
                        lines.append(
                            "  template.apply<@llm.decoder.attend_h64>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            f"  %phase0_{stage} = index.constant 0 : index\n  template.apply<@loom_port.llama.attend_rows>(%layer,%phase0_{stage},%R,%co,%cb,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                        )
                elif arm in ("state", "grouped") and generalized:
                    state_argument = "%workspace"
                    if region and not shared_native:
                        state_argument = f"%private{stage}"
                        lines.append(
                            f"  %scratch_bytes{stage} = index.constant {qh*maximum_parts*(head_size+2)*4} : offset\n"
                            f"  {state_argument} = buffer.alloca<global> align(256) %scratch_bytes{stage} : buffer\n"
                        )
                    lines.append(
                        f"  %H{stage} = index.constant {head_size} : index\n"
                        f"  %window{stage} = index.constant {window} : index\n"
                        f"  %S{stage} = index.constant {maximum_parts} : index\n"
                        f"  %stride{stage} = index.constant {row_halves*2} : offset\n"
                        f"  %ko{stage} = index.constant {cb+4*cache_layer*physical*row_halves} : offset\n"
                        f"  %vo{stage} = index.constant {cb+(4*cache_layer+2)*physical*row_halves} : offset\n"
                        f"  %qo{stage} = index.constant {0 if region else 12} : offset\n  %so{stage} = index.constant {0 if region else 20} : offset\n  %oo{stage} = index.constant {0 if region else 28} : offset\n"
                        f"  %has_sink{stage} = scalar.constant {'true' if sink_mode else 'false'} : i1\n"
                        f"  %sink_origin{stage} = index.constant 12 : offset\n"
                        f"  %parts{stage},%combine{stage} = func.call readonly @llm.attention.decode_counts(%C,%window{stage},%QH,%S{stage},%co,%epoch) : (index,index,index,index,offset,buffer) -> (index,index)\n"
                        f"  kernel.launch @llm.platform.attention.decode_state[%H{stage},%QH,%KH,%parts{stage}](%H{stage},%QH,%KH,%C,%window{stage},%P,%S{stage},%scale,%stride{stage},%ko{stage},%vo{stage},%co,%mo,%qo{stage},%so{stage},%oo{stage},%has_sink{stage},%sink_origin{stage},%epoch,%map,%q,%cache,{state_argument},%sinks,%out) : [index,index,index,index](index,index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,offset,offset,i1,offset,buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                        f"  kernel.launch @llm.platform.attention.combine_decode_state[%combine{stage}](%H{stage},%QH,%C,%window{stage},%S{stage},%co,%so{stage},%oo{stage},%has_sink{stage},%sink_origin{stage},%epoch,{state_argument},%sinks,%out) : [index](index,index,index,index,index,offset,offset,offset,i1,offset,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "state":
                    lines.append(
                        f"  %slots{stage} = index.constant {maximum_parts} : index\n"
                        f"  %parts{stage},%combine{stage} = func.call readonly @llm.attention.h128_decode_counts(%C,%QH,%slots{stage},%co,%epoch) : (index,index,index,offset,buffer) -> (index,index)\n"
                        f"  %qo{stage} = index.constant 12 : offset\n  %so{stage} = index.constant 20 : offset\n  %oo{stage} = index.constant 28 : offset\n"
                        f"  kernel.launch @llm.attention.decode_state_h128[%QH,%parts{stage}](%KH,%layer,%layers,%C,%P,%slots{stage},%scale,%cb,%co,%mo,%qo{stage},%so{stage},%oo{stage},%epoch,%map,%q,%cache,%workspace,%out) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)\n"
                        f"  kernel.launch @llm.attention.combine_decode_state_h128[%combine{stage}](%C,%slots{stage},%co,%so{stage},%oo{stage},%epoch,%workspace,%out) : [index](index,index,offset,offset,offset,buffer,buffer,buffer)\n"
                    )
                elif arm == "scalar":
                    lines.append(
                        "  kernel.launch @llm.decoder.attention_rows_h128[%R,%QH,%KH](%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index,index](index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "wave32":
                    lines.append(
                        "  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%KH](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                elif arm == "split":
                    if adaptive:
                        base, active = stages[stage]
                        used = (
                            max(8, min(64, (base + 32) // 32))
                            if active == 1 and 0 <= base < C
                            else 8
                        )
                        lines.append(
                            f"  %slots{stage} = index.constant {used} : index\n"
                        )
                        lines.append(
                            f"  kernel.launch @llm.attention.split_context_h128_adaptive[%R,%QH,%slots{stage}](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%workspace) : [index,index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128_adaptive[%R,%QH](%C,%co,%epoch,%workspace,%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
                        )
                    else:
                        lines.append(
                            "  kernel.launch @llm.attention.split_context_h128[%R,%QH](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%workspace) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128[%R,%QH](%C,%co,%epoch,%workspace,%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
                        )
                elif arm == "fixed8":
                    # Exact fixed-eight closed schedule, retaining its count,
                    # no-work fallback launches and private scratch allocation.
                    lines.append(
                        f"  %wave{stage},%heads{stage} = func.call readonly @llm.decoder.h128_context_counts(%C,%QH,%KH,%co,%epoch) : (index,index,index,offset,buffer) -> (index,index)\n  %bytes{stage} = index.constant 66560 : offset\n  %fixed{stage} = buffer.alloca<global> align(256) %bytes{stage} : buffer\n  kernel.launch @llm.platform.attention.h128_gqa2_rows[%R,%wave{stage}](%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : [index,index](index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.split_context_h128[%R,%heads{stage}](%R,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%fixed{stage}) : [index,index](index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n  kernel.launch @llm.attention.combine_context_h128[%R,%heads{stage}](%C,%co,%epoch,%fixed{stage},%out) : [index,index](index,offset,buffer,buffer,buffer)\n"
                    )
                elif arm == "llama":
                    lines.append(
                        "  template.apply<@loom_port.llama.attend_rows>(%layer,%phase0,%R,%co,%cb,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                else:
                    lines.append(
                        "  template.apply<@llm.decoder.attend_h128>(%R,%QH,%KH,%layer,%layers,%C,%P,%scale,%cb,%co,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
                    )
                if dirty and stage < banks - 1:
                    lines.append(
                        f"  %bank{stage} = index.constant {stage+1} : index\n  kernel.launch @{n}.snapshot(%bank{stage},%out,%workspace) : (index,buffer,buffer)\n"
                    )
            lines.append("  command.return\n}\n")
            lines.append(f"""func.def @{n}.expected_{arm}({args}) {{
  %origin = index.constant 0 : offset
  %output_bytes = index.constant {outsize * 4} : offset
""")
            if arm == "producer" and (
                native_windows or (count == 1 and 0 <= position < C)
            ):
                poison = int.from_bytes(
                    struct.pack("<f", -991.0), "little", signed=True
                )
                lines.append(f"""  %sentinel = scalar.constant {poison} : i32
  buffer.fill %sentinel,%out[%origin],%output_bytes : i32
""")
            elif llama_adapters == "h32" and arm == "grouped":
                lines.append(
                    f"""  %mode = config.get @llm.platform.attention.compact_h64 : index
  %zero = index.constant 0 : index
  %compact = index.cmp ne,%mode,%zero : index
  scf.if %compact {{
    %compact_bank = global.load @{n}.compact_output : buffer
    buffer.copy %compact_bank[%origin],%out[%origin],%output_bytes
  }} else {{
    %legacy_bank = global.load @{n}.output : buffer
    buffer.copy %legacy_bank[%origin],%out[%origin],%output_bytes
  }}
"""
                )
            else:
                lines.append(f"""  %obank = global.load @{n}.output : buffer
  buffer.copy %obank[%origin],%out[%origin],%output_bytes
""")
            if arm in ("split", "state", "producer"):
                lines.append(f"""  %work_bytes = index.constant {worksize * 4} : offset
  %wbank = global.load @{n}.partial : buffer
  buffer.copy %wbank[%origin],%workspace[%origin],%work_bytes
""")
            if dirty:
                for stage, (base, active) in enumerate(stages[1:], 1):
                    lines.append(
                        f"  %b{stage} = index.constant {base} : index\n  %c{stage} = scalar.constant {active} : i32\n  %a{stage} = scalar.constant {'true' if stage==1 or (tag in ('dirty_context', 'dirty_threshold', 'dirty_small128', 'dirty_small256', 'parity_gqa3_dirty', 'parity_gqa6_dirty', 'adaptive_c512_dirty') and stage==3) else 'false'} : i1\n  func.call @{n}.step(%b{stage},%c{stage},%a{stage},%epoch,%cache) : (index,i32,i1,buffer,buffer)\n"
                    )
            lines.append("  func.return\n}\n")
            lines.append(f"""check.scenario @{n}.{arm}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %mowner = check.generate.fill value(-77) : tensor<{maps+2}xi32>
    %map = check.tensor.view %mowner offset(4) : tensor<{maps+2}xi32> -> tensor<{maps}xi32>
    %qowner = check.generate.fill value(nan) : tensor<{query_size+2}xf32>
    %q = check.tensor.view %qowner offset(4) : tensor<{query_size+2}xf32> -> tensor<{query_size}xf32>
    %cache = check.generate.fill value(nan) : tensor<{cachehalves}xf16>
    %wowner = check.generate.fill value(nan) : tensor<{worksize+2}xf32>
    %workspace = check.tensor.view %wowner offset(4) : tensor<{worksize+2}xf32> -> tensor<{worksize}xf32>
    %wprefix = check.tensor.view %wowner offset(0) : tensor<{worksize+2}xf32> -> tensor<1xf32>
    %wsuffix = check.tensor.view %wowner offset({4*(worksize+1)}) : tensor<{worksize+2}xf32> -> tensor<1xf32>
    %owner = check.generate.fill value(-991.0) : tensor<{outsize+2}xf32>
    %out = check.tensor.view %owner offset(4) : tensor<{outsize+2}xf32> -> tensor<{outsize}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    %suffix = check.tensor.view %owner offset({4*(outsize+1)}) : tensor<{outsize+2}xf32> -> tensor<1xf32>
    check.generate<@{n}.init>(%epoch,%map,%q,%cache) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{query_size}xf32>,tensor<{cachehalves}xf16>) -> ()
""")
            if generalized:
                lines.append(
                    f"    %sinks = check.generate.fill value(nan) : tensor<{gate_elements+4}xf32>\n"
                )
                if (sink_mode or gate_callers) and count == 1 and 0 <= position < C:
                    lines.append(
                        f"    check.generate<@{n}.sink_init>(%sinks) : (tensor<{gate_elements+4}xf32>) -> ()\n"
                    )
            for bank_id, (base, active) in enumerate(ordered):
                if not (active == 1 and 0 <= base < C):
                    lines.append(
                        f"    %inactive{bank_id} = check.tensor.view %out offset({(bank_id*output_width + output_prefix)*4}) : tensor<{outsize}xf32> -> tensor<{width}xf32>\n"
                    )
                if arm in ("split", "state", "producer"):
                    for j, start in enumerate(empties[bank_id]):
                        lines.append(
                            f"    %empty{bank_id}_{j} = check.tensor.view %workspace offset({4*(bank_id*scratch+start)}) : tensor<{worksize}xf32> -> tensor<{head_size+2}xf32>\n"
                        )
            lines.append(
                f"    check.compare<@{n}.{arm},@{n}.expected_{arm}>(%epoch,%map,%q,%cache,%workspace,%out{",%sinks" if generalized else ""}) : ({types}) -> () {{\n      check.expect.approximate actual(%out) expected(%out) atol(0.00001) rtol(0.0) nan(same) : tensor<{outsize}xf32>,tensor<{outsize}xf32>\n"
            )
            if arm in ("split", "state", "producer"):
                lines.append(
                    f"      check.expect.approximate actual(%workspace) expected(%workspace) atol(0.002) rtol(0.002) nan(same) : tensor<{worksize}xf32>,tensor<{worksize}xf32>\n"
                )
            else:
                lines.append(
                    f"      check.expect.bitwise actual(%wowner) expected(%wowner) : tensor<{worksize+2}xf32>\n"
                )
            for v, typ in [
                ("prefix", "1xf32"),
                ("suffix", "1xf32"),
                ("wprefix", "1xf32"),
                ("wsuffix", "1xf32"),
                ("eowner", "12xi32"),
                ("mowner", f"{maps+2}xi32"),
                ("qowner", f"{query_size+2}xf32"),
                ("cache", f"{cachehalves}xf16"),
            ]:
                lines.append(
                    f"      check.expect.bitwise actual(%{v}) expected(%{v}) : tensor<{typ}>\n"
                )
            for bank_id, (base, active) in enumerate(ordered):
                if not (active == 1 and 0 <= base < C):
                    lines.append(
                        f"      check.expect.bitwise actual(%inactive{bank_id}) expected(%inactive{bank_id}) : tensor<{width}xf32>\n"
                    )
                if arm in ("split", "state", "producer"):
                    for j in range(len(empties[bank_id])):
                        lines.append(
                            f"      check.expect.bitwise actual(%empty{bank_id}_{j}) expected(%empty{bank_id}_{j}) : tensor<{head_size+2}xf32>\n"
                        )
            if generalized:
                lines.append(
                    f"      check.expect.bitwise actual(%sinks) expected(%sinks) : tensor<{gate_elements+4}xf32>\n"
                )
            lines.append("    }\n  }\n  check.return\n}\n")
            if region and not shared_native:
                lines.append(
                    f"check.benchmark<@{n}.{arm}.case> @bench_{tag}{f'_h{head_size}' if shared_native else ''}_{arm}\n"
                )
                if arm == "baseline":
                    lines.append(
                        f"check.benchmark<@{n}.{arm}.case> @bench_{tag}{f'_h{head_size}' if shared_native else ''}_baseline_control\n"
                    )
            if (
                (decode_state and tag in ("state_short32", "state_two33", "state_zero"))
                or (tag.startswith("parity_") and tag.endswith("_2k"))
                or tag
                in (
                    "adaptive_c512_short32",
                    "adaptive_c512_at",
                    "adaptive_c512_v257",
                    "adaptive_c512_tail",
                    "adaptive_c2048_v257",
                    "adaptive_short32",
                    "adaptive_control256",
                    "adaptive_target2176",
                    "short",
                    "long",
                    "cross32",
                    "cross128",
                    "cross512",
                    "route_one",
                    "route_before",
                    "route_at",
                    "route_long",
                    "threshold_at",
                    "small128",
                    "small256",
                )
            ):
                lines.append(
                    f"check.benchmark<@{n}.{arm}.case> @bench_{tag}{f'_h{head_size}' if shared_native else ''}_{arm}\n"
                )
                if tag == "adaptive_c512_v257" and arm == "wave32":
                    lines.append(
                        f"check.benchmark<@{n}.{arm}.case> @bench_{tag}{f'_h{head_size}' if shared_native else ''}_{arm}_alias\n"
                    )
    if decode_state:
        result = "".join(lines)
        if adapters or projection:
            result = (
                result.replace("tensor<12xi32>", "tensor<7xi32>")
                .replace("tensor<10xi32>", "tensor<5xi32>")
                .replace("view<5xi32>", "view<2xi32>")
            )
            result = "\n".join(
                line
                for line in result.split("\n")
                if not any(f"%words[{i}]" in line for i in (2, 3, 4))
            )
        if gpu_init:
            from gpu_setup import migrate

            return migrate(result, gpu_cases, key, common_value, bridge=setup_bridge)
        return result
    lines.append("""
kernel.def @context.selector_probe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%capacity:index,%origin:offset,%epoch:buffer,%out:buffer) {
  %qh = index.constant 16 : index
  %kh = index.constant 8 : index
  %zero = index.constant 0 : offset
  %wave,%parts = func.call readonly @llm.decoder.h128_context_counts(%capacity,%qh,%kh,%origin,%epoch) : (index,index,index,offset,buffer) -> (index,index)
  %w32 = index.cast %wave : index to i32
  %s32 = index.cast %parts : index to i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %w32,%v[0] : i32,view<2xi32>
  view.store %s32,%v[1] : i32,view<2xi32>
  kernel.return
}
""")
    for case in CASES:
        # The production count selector below remains the existing GQA2 probe.
        if len(case) != 7:
            continue
        tag, C, P, base, count, kh, dirty = case
        n = "context_" + tag
        selected = count == 1 and 127 <= base < C
        lines.append(f"""
func.def @{n}.probe_init(%epoch:buffer) {{
  %base = index.constant {base} : index
  %count = scalar.constant {count} : i32
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  func.return
}}
command.def @{n}.probe_actual() launch(%epoch:buffer,%out:buffer) {{
  %C = index.constant {C} : index
  %origin = index.constant 12 : offset
  kernel.launch @context.selector_probe(%C,%origin,%epoch,%out) : (index,offset,buffer,buffer)
  command.return
}}
func.def @{n}.probe_expected(%epoch:buffer,%out:buffer) {{
  %zero = index.constant 0 : offset
  %w = scalar.constant {0 if selected else 8} : i32
  %s = scalar.constant {16 if selected else 0} : i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %w,%v[0] : i32,view<2xi32>
  view.store %s,%v[1] : i32,view<2xi32>
  func.return
}}
check.scenario @{n}.counts.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %owner = check.generate.fill value(-99) : tensor<4xi32>
    %out = check.tensor.view %owner offset(4) : tensor<4xi32> -> tensor<2xi32>
    check.generate<@{n}.probe_init>(%epoch) : (tensor<10xi32>) -> ()
    check.compare<@{n}.probe_actual,@{n}.probe_expected>(%epoch,%out) : (tensor<10xi32>,tensor<2xi32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<4xi32>
      check.expect.bitwise actual(%eowner) expected(%eowner) : tensor<12xi32>
    }}
  }}
  check.return
}}
""")
    lines.append(route_controls())
    lines.append(adaptive_counts())
    result = "".join(lines)
    if gpu_init:
        from gpu_setup import migrate

        return migrate(result, gpu_cases, key, common_value, bridge=setup_bridge)
    return result


def route_controls():
    lines = ["""
kernel.def @context.qualified_counts() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%C:index,%QH:index,%epoch:buffer,%out:buffer) {
  %one = index.constant 1 : index
  %minimum = index.constant 2048 : index
  %origin = index.constant 12 : offset
  %zero = index.constant 0 : offset
  %rows,%heads = func.call readonly @llm.attention.h128_split_counts(%C,%one,%QH,%minimum,%origin,%epoch) : (index,index,index,index,offset,buffer) -> (index,index)
  %r = index.cast %rows : index to i32
  %h = index.cast %heads : index to i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %r,%v[0] : i32,view<2xi32>
  view.store %h,%v[1] : i32,view<2xi32>
  kernel.return
}
"""]
    split_cases = {
        "parity_gqa3_2k",
        "parity_gqa6_2k",
        "parity_gqa3_after",
        "parity_gqa6_after",
        "parity_gqa3_tail",
        "parity_gqa6_tail",
        "parity_gqa6_dense",
        "parity_gqa6_pool",
    }
    for case in CASES:
        if len(case) != 8:
            continue
        tag, capacity, _, base, count, kh, _, gqa = case
        heads = kh * gqa
        selected = tag in split_cases
        n = "context_" + tag
        lines.append(f"""
func.def @{n}.counts_init(%epoch:buffer) {{
  %base = index.constant {base} : index
  %count = scalar.constant {count} : i32
  func.call @{n}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  func.return
}}
command.def @{n}.qualified_actual() launch(%epoch:buffer,%out:buffer) {{
  %C = index.constant {capacity} : index
  %QH = index.constant {heads} : index
  kernel.launch @context.qualified_counts(%C,%QH,%epoch,%out) : (index,index,buffer,buffer)
  command.return
}}
func.def @{n}.qualified_expected(%epoch:buffer,%out:buffer) {{
  %zero = index.constant 0 : offset
  %rows = scalar.constant {0 if selected else 1} : i32
  %heads = scalar.constant {heads if selected else 0} : i32
  %v = buffer.view %out[%zero] : buffer -> view<2xi32>
  view.store %rows,%v[0] : i32,view<2xi32>
  view.store %heads,%v[1] : i32,view<2xi32>
  func.return
}}
check.scenario @{n}.qualified_counts.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %owner = check.generate.fill value(-99) : tensor<4xi32>
    %out = check.tensor.view %owner offset(4) : tensor<4xi32> -> tensor<2xi32>
    %prefix = check.tensor.view %owner offset(0) : tensor<4xi32> -> tensor<1xi32>
    %suffix = check.tensor.view %owner offset(12) : tensor<4xi32> -> tensor<1xi32>
    check.generate<@{n}.counts_init>(%epoch) : (tensor<10xi32>) -> ()
    check.compare<@{n}.qualified_actual,@{n}.qualified_expected>(%epoch,%out) : (tensor<10xi32>,tensor<2xi32>) -> () {{
      check.expect.bitwise actual(%out) expected(%out) : tensor<2xi32>
      check.expect.bitwise actual(%eowner) expected(%eowner) : tensor<12xi32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<1xi32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<1xi32>
    }}
  }}
  check.return
}}
""")
    # Supplement independent long-context F64 checks with exact preservation of
    # the existing short-prefix math and legacy phase1 packet (position word0).
    if not any(case[0] == "parity_gqa3_legacy_short" for case in CASES):
        return "".join(lines)
    n = "context_parity_gqa3_legacy_short"
    width = 24 * 128
    maps = 2048 // 4 + 4096 // 64 + 4
    cachehalves = 1284 // 2 + 4 * 4096 * 1024 + 8
    lines.append(f"""
kernel.def @context.llama_route_equal() {{
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%lhs:buffer,%rhs:buffer,%flags:buffer) {{
  %zero = index.constant 0 : offset
  %step = index.constant 256 : index
  %end = index.constant {width} : index
  %lane = kernel.workitem.id<x> : index
  %a = buffer.view %lhs[%zero] : buffer -> view<{width}xi32>
  %b = buffer.view %rhs[%zero] : buffer -> view<{width}xi32>
  %f = buffer.view %flags[%zero] : buffer -> view<{width}xi32>
  scf.for %i = [%lane to %end step %step] {{
    %x = view.load %a[%i] : view<{width}xi32> -> i32
    %y = view.load %b[%i] : view<{width}xi32> -> i32
    %ne = scalar.cmpi ne,%x,%y : i32
    %v = scalar.extui %ne : i1 to i32
    view.store %v,%f[%i] : i32,view<{width}xi32>
  }}
  kernel.return
}}
""")
    for phase in (0, 1):
        co = 12 if phase == 0 else 16
        name = f"context.llama_short_phase{phase}"
        args = "%epoch:buffer,%map:buffer,%q:buffer,%cache:buffer,%out:buffer,%flags:buffer"
        types = f"tensor<10xi32>,tensor<{maps}xi32>,tensor<{width}xf32>,tensor<{cachehalves}xf16>,tensor<{width}xf32>,tensor<{width}xi32>"
        lines.append(f"""
command.def @{name}.actual() launch({args}) {{
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %phase = index.constant {phase} : index
  %co = index.constant {co} : offset
  %cb = index.constant 1284 : offset
  %mo = index.constant 2048 : offset
  %bytes = index.constant {width*4} : offset
  %reference = buffer.alloca<global> align(256) %bytes : buffer
  template.apply<@loom_port.llama.attend_rows>(%one,%phase,%one,%co,%cb,%mo,%epoch,%map,%q,%cache,%out) : (index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @llama32_attention_rows[%one](%one,%cb,%phase,%co,%zero,%mo,%epoch,%map,%q,%cache,%reference) : [index](index,offset,index,offset,index,offset,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @context.llama_route_equal(%out,%reference,%flags) : (buffer,buffer,buffer)
  command.return
}}
func.def @{name}.expected({args}) {{
  %zero = index.constant 0 : offset
  %one = index.constant 1 : index
  %begin = index.constant 0 : index
  %end = index.constant {width} : index
  %value = scalar.constant 0 : i32
  %f = buffer.view %flags[%zero] : buffer -> view<{width}xi32>
  scf.for %i = [%begin to %end step %one] {{
    view.store %value,%f[%i] : i32,view<{width}xi32>
  }}
  func.return
}}
check.scenario @{name}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %epoch = check.generate.fill value(-77) : tensor<10xi32>
    %map = check.generate.fill value(-99) : tensor<{maps}xi32>
    %q = check.generate.fill value(-41.0) : tensor<{width}xf32>
    %cache = check.generate.fill value(-77.0) : tensor<{cachehalves}xf16>
    %owner = check.generate.fill value(-99.0) : tensor<{width+2}xf32>
    %out = check.tensor.view %owner offset(4) : tensor<{width+2}xf32> -> tensor<{width}xf32>
    %flags_owner = check.generate.fill value(-1) : tensor<{width+2}xi32>
    %flags = check.tensor.view %flags_owner offset(4) : tensor<{width+2}xi32> -> tensor<{width}xi32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{width+2}xf32> -> tensor<1xf32>
    %suffix = check.tensor.view %owner offset({(width+1)*4}) : tensor<{width+2}xf32> -> tensor<1xf32>
    %fprefix = check.tensor.view %flags_owner offset(0) : tensor<{width+2}xi32> -> tensor<1xi32>
    %fsuffix = check.tensor.view %flags_owner offset({(width+1)*4}) : tensor<{width+2}xi32> -> tensor<1xi32>
    check.generate<@{n}.init>(%epoch,%map,%q,%cache) : (tensor<10xi32>,tensor<{maps}xi32>,tensor<{width}xf32>,tensor<{cachehalves}xf16>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%epoch,%map,%q,%cache,%out,%flags) : ({types}) -> () {{
      check.expect.bitwise actual(%flags) expected(%flags) : tensor<{width}xi32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<10xi32>
      check.expect.bitwise actual(%map) expected(%map) : tensor<{maps}xi32>
      check.expect.bitwise actual(%q) expected(%q) : tensor<{width}xf32>
      check.expect.bitwise actual(%cache) expected(%cache) : tensor<{cachehalves}xf16>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<1xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<1xf32>
      check.expect.bitwise actual(%fprefix) expected(%fprefix) : tensor<1xi32>
      check.expect.bitwise actual(%fsuffix) expected(%fsuffix) : tensor<1xi32>
    }}
  }}
  check.return
}}
""")
    return "".join(lines)


def adaptive_counts():
    lines = ["""
kernel.def @context.adaptive_probe() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%C:index,%epoch:buffer,%out:buffer) {
  %qh = index.constant 16 : index
  %kh = index.constant 8 : index
  %origin = index.constant 12 : offset
  %zero = index.constant 0 : offset
  %wave,%heads,%parts = func.call readonly @llm.decoder.h128_adaptive_counts(%C,%qh,%kh,%origin,%epoch) : (index,index,index,offset,buffer) -> (index,index,index)
  %w = index.cast %wave : index to i32
  %h = index.cast %heads : index to i32
  %p = index.cast %parts : index to i32
  %v = buffer.view %out[%zero] : buffer -> view<3xi32>
  view.store %w,%v[0] : i32,view<3xi32>
  view.store %h,%v[1] : i32,view<3xi32>
  view.store %p,%v[2] : i32,view<3xi32>
  kernel.return
}
"""]
    for tag, capacity, _, base, count, _, _ in [
        c for c in CASES if c[0].startswith("adaptive_")
    ]:
        name = "context_" + tag
        selected = count == 1 and 127 <= base < capacity
        parts = max(8, min(64, (base + 32) // 32)) if selected else 0
        lines.append(f"""
func.def @{name}.adaptive_init(%epoch:buffer) {{
  %base = index.constant {base} : index
  %count = scalar.constant {count} : i32
  func.call @{name}.epoch(%base,%count,%epoch) : (index,i32,buffer)
  func.return
}}
command.def @{name}.adaptive_actual() launch(%epoch:buffer,%out:buffer) {{
  %C = index.constant {capacity} : index
  kernel.launch @context.adaptive_probe(%C,%epoch,%out) : (index,buffer,buffer)
  command.return
}}
func.def @{name}.adaptive_expected(%epoch:buffer,%out:buffer) {{
  %zero = index.constant 0 : offset
  %w = scalar.constant {0 if selected else 8} : i32
  %h = scalar.constant {16 if selected else 0} : i32
  %p = scalar.constant {parts} : i32
  %v = buffer.view %out[%zero] : buffer -> view<3xi32>
  view.store %w,%v[0] : i32,view<3xi32>
  view.store %h,%v[1] : i32,view<3xi32>
  view.store %p,%v[2] : i32,view<3xi32>
  func.return
}}
check.scenario @{name}.adaptive_counts.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %eowner = check.generate.fill value(-77) : tensor<12xi32>
    %epoch = check.tensor.view %eowner offset(4) : tensor<12xi32> -> tensor<10xi32>
    %owner = check.generate.fill value(-99) : tensor<5xi32>
    %out = check.tensor.view %owner offset(4) : tensor<5xi32> -> tensor<3xi32>
    check.generate<@{name}.adaptive_init>(%epoch) : (tensor<10xi32>) -> ()
    check.compare<@{name}.adaptive_actual,@{name}.adaptive_expected>(%epoch,%out) : (tensor<10xi32>,tensor<3xi32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<5xi32>
      check.expect.bitwise actual(%eowner) expected(%eowner) : tensor<12xi32>
    }}
  }}
  check.return
}}
""")
    return "".join(lines)


def gate_epilogue_fixtures():
    """Gate math/origins independently of attention and its partition schedule."""
    lines = []
    for h in (64, 128):
        lines.append(
            f"kernel.decl @llm.attention.decode_gate_h{h}(%heads:index) launch(%kind:index,%C:index,%co:offset,%go:offset,%oo:offset,%control:buffer,%gate:buffer,%out:buffer)\n"
        )
        for kind in range(3):
            for count, base in ((1, 31), (0, 0), (2, 0), (1, -1), (1, 128)):
                valid = count == 1 and 0 <= base < 128
                n = f"gate_h{h}_k{kind}_n{count}_b{base+1}"
                qh, width = 3, 3 * h
                # Invalid work gets a one-element gate allocation: any policy
                # load at nonzero origin is an access-sanitizer failure.
                gs = (width if kind == 2 else qh) + 6 if valid else 1
                gates = [
                    f32((i % 9 - 4) / 2) if kind != 2 else f32((i % 7 + 1) / 8)
                    for i in range(width if kind == 2 else qh)
                ]
                initial = [f32((i % 13 - 6) / 8) for i in range(width)]
                expected = []
                for i, value in enumerate(initial):
                    gate = gates[i if kind == 2 else i // h]
                    factor = (
                        1 / (1 + math.exp(-gate))
                        if kind == 0
                        else math.log1p(math.exp(gate)) if kind == 1 else gate
                    )
                    expected.append(f32(value * factor) if valid else 0.0)
                lines += [
                    bank(n + ".initial_values", [-991.0] * 5 + initial + [-991.0] * 5),
                    bank(
                        n + ".expected_values", [-991.0] * 5 + expected + [-991.0] * 5
                    ),
                    bank(n + ".gates", [-991.0] * 3 + gates + [-991.0] * 3),
                ]
                args = "%control:buffer,%gate:buffer,%out:buffer"
                types = f"tensor<6xi32>,tensor<{gs}xf32>,tensor<{width+10}xf32>"
                for suffix in ("initial", "expected"):
                    lines.append(f"""func.def @{n}.{suffix}({args}) {{
  %origin = index.constant 0 : offset
  %bytes = index.constant {(width + 10) * 4} : offset
  %bank = global.load @{n}.{suffix}_values : buffer
  buffer.copy %bank[%origin],%out[%origin],%bytes
""")
                    if suffix == "initial":
                        lines.append(f"""  %co = index.constant 4 : offset
  %packet = buffer.view %control[%co] : buffer -> view<2xi32>
  %count = scalar.constant {count} : i32
  %base = scalar.constant {base} : i32
  view.store %count,%packet[0] : i32,view<2xi32>
  view.store %base,%packet[1] : i32,view<2xi32>
""")
                        if valid:
                            lines.append(
                                f"""  %gate_bytes = index.constant {gs * 4} : offset
  %gbank = global.load @{n}.gates : buffer
  buffer.copy %gbank[%origin],%gate[%origin],%gate_bytes
"""
                            )
                    lines.append("  func.return\n}\n")
                lines.append(f"""command.def @{n}.actual() launch({args}) {{
  %qh = index.constant {qh} : index
  %kind = index.constant {kind} : index
  %C = index.constant 128 : index
  %co = index.constant 4 : offset
  %go = index.constant 12 : offset
  %oo = index.constant 20 : offset
  kernel.launch @llm.attention.decode_gate_h{h}[%qh](%kind,%C,%co,%go,%oo,%control,%gate,%out) : [index](index,index,offset,offset,offset,buffer,buffer,buffer)
  command.return
}}
check.scenario @{n}.case {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %control = check.generate.fill value(-77) : tensor<6xi32>
    %gate = check.generate.fill value(nan) : tensor<{gs}xf32>
    %out = check.generate.fill value(nan) : tensor<{width+10}xf32>
    check.generate<@{n}.initial>(%control,%gate,%out) : ({types}) -> ()
    check.compare<@{n}.actual,@{n}.expected>(%control,%gate,%out) : ({types}) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol(0.000001) rtol(0.000001) nan(same) : tensor<{width+10}xf32>,tensor<{width+10}xf32>
      check.expect.bitwise actual(%control) expected(%control) : tensor<6xi32>
      check.expect.bitwise actual(%gate) expected(%gate) : tensor<{gs}xf32>
    }}
  }}
  check.return
}}
""")
    return "".join(lines)


if __name__ == "__main__":
    context_shard = next(
        (
            arg.split("=", 1)[1]
            for arg in sys.argv[2:]
            if arg.startswith("--context-shard=")
        ),
        None,
    )
    if context_shard is not None:
        shard, shard_count = map(int, context_shard.split("/"))
        if not 0 <= shard < shard_count:
            raise ValueError("Invalid context fixture shard")
        CASES = CASES[shard::shard_count]

    Path(sys.argv[1]).write_text(
        gate_epilogue_fixtures()
        if "--gate-epilogues" in sys.argv[2:]
        else fixtures(
            gpu_init="--gpu-init" in sys.argv[2:],
            setup_bridge="--setup-bridge" in sys.argv[2:],
            decode_state="--decode-state" in sys.argv[2:],
            generalized="--generalized-decode" in sys.argv[2:],
            region="--region-benchmarks" in sys.argv[2:],
            adapters="--nongated-adapters" in sys.argv[2:],
            projection="--native-projection" in sys.argv[2:],
            partitions=any(
                x in sys.argv[2:]
                for x in ("--native-partitions", "--shared-native-partitions")
            ),
            native_adapters=any(
                x in sys.argv[2:]
                for x in ("--native-adapters", "--shared-native-adapters")
            ),
            shared_native=any(x.startswith("--shared-native-") for x in sys.argv[2:]),
            model_adapters="--model-adapters" in sys.argv[2:],
            native_windows="--native-windows" in sys.argv[2:],
            llama_adapters=next(
                (
                    x.split("=", 1)[1]
                    for x in sys.argv[2:]
                    if x.startswith("--llama-adapters=")
                ),
                None,
            ),
            gate_callers=next(
                (
                    x.split("=", 1)[1]
                    for x in sys.argv[2:]
                    if x.startswith("--gate-callers=")
                ),
                None,
            ),
            sink_callers=next(
                (
                    x.split("=", 1)[1]
                    for x in sys.argv[2:]
                    if x.startswith("--sink-callers=")
                ),
                None,
            ),
        )
    )
