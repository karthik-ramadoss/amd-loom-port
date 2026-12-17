#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sentinel checks for text Qwen YaRN preparation and raw MRoPE KV publication."""

import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from preparation_subjects_fixtures import scenario


def pack(values, kind="f"):
    return struct.pack(f"<{len(values)}{kind}", *values)


def neox(data, position, rotary, base, factor=1, low=0, high=1, amplitude=1):
    result = data.copy()
    half = rotary // 2
    for pair in range(half):
        ramp = min(1, max(0, (pair - low) / max(0.001, high - low)))
        phase = position * base ** (-2 * pair / rotary) * (1 - ramp * (1 - 1 / factor))
        sine, cosine = math.sin(phase) * amplitude, math.cos(phase) * amplitude
        lo, hi = data[pair], data[pair + half]
        result[pair] = lo * cosine - hi * sine
        result[pair + half] = hi * cosine + lo * sine
    return result


def qwen_check(position):
    size = 256
    data = [(i % 13 - 6) / 16 for i in range(size)]
    gain = [1 + (i % 5) / 8 for i in range(size)]
    gate = [(i % 7 - 3) / 16 for i in range(size)]
    inverse = 1 / math.sqrt(sum(value * value for value in data) / size + 1e-6)
    normalized = [value * weight * inverse for value, weight in zip(data, gain)]
    rotated = neox(normalized, position, 64, 1e7, 4, 14, 22, 1 + 0.1 * math.log(4))
    return scenario(
        f"qwen_text_yarn_{position}",
        [
            ("epoch", "i32", 2, -3),
            ("input", "f32", 2 * size, -13.0),
            ("gain", "f32", size, -17.0),
            ("query", "f32", size, -113.0),
            ("gate", "f32", size, -113.0),
        ],
        {
            "epoch": pack([1, position], "i"),
            "input": pack(data + gate),
            "gain": pack(gain),
        },
        {"query": pack(rotated), "gate": pack([1 / (1 + math.exp(-v)) for v in gate])},
        """  %one = index.constant 1 : index
  %epsilon = scalar.constant 1.0e-6 : f32
  kernel.launch @qwen38_attention_query_prepare_prefill[%one](%epoch,%epsilon,%input,%gain,%query,%gate) : [index](buffer,f32,buffer,buffer,buffer,buffer)
""",
        approximate=("query", "gate"),
        tolerances={"query": (0.002, 0.0), "gate": (0.0002, 0.0)},
    )


def glm_check(position):
    head, capacity = 128, 4
    q = [(i % 11 - 5) / 16 for i in range(2 * head)]
    k = [(i % 13 - 6) / 16 for i in range(head)]
    v = [(i % 9 - 4) / 8 for i in range(head)]
    before = [-41.0] * (capacity * head * 2)
    after = before.copy()
    k_offset = position * head
    v_offset = k_offset + capacity * head
    after[k_offset : k_offset + head] = neox(k, position, head, 10000)
    after[v_offset : v_offset + head] = v
    return scenario(
        f"raw_text_mrope_{position}",
        [
            ("epoch", "i32", 5, -3),
            ("q", "f32", 2 * head, -13.0),
            ("k", "f32", head, -17.0),
            ("v", "f32", head, -29.0),
            ("cache", "f16", len(before), -41.0),
            ("query", "f32", len(q), -113.0),
        ],
        {
            "epoch": pack([1, position, 0, 0, 0], "i"),
            "q": pack(q),
            "k": pack(k),
            "v": pack(v),
        },
        {
            "cache": pack(after, "e"),
            "query": pack(
                neox(q[:head], position, head, 10000)
                + neox(q[head:], position, head, 10000)
            ),
        },
        f"""  %mode = index.constant 11 : index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %two = index.constant 2 : index
  %capacity = index.constant {capacity} : index
  %step = scalar.constant {-2 * math.log(10000) / head} : f32
  %unused = scalar.constant 0.0 : f32
  %base = index.constant 0 : offset
  %stride = index.constant {2 * head} : offset
  %value = index.constant {2 * head * capacity} : offset
  kernel.launch @llm.attention.qk_rope_store_h128[%one,%two,%one,%mode](%mode,%two,%one,%capacity,%zero,%zero,%step,%unused,%unused,%unused,%unused,%unused,%zero,%unused,%stride,%base,%value,%base,%base,%epoch,%epoch,%epoch,%q,%k,%v,%q,%k,%v,%query,%cache) : [index,index,index,index](index,index,index,index,index,index,f32,f32,f32,f32,f32,f32,index,f32,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
""",
        approximate=("query", "cache"),
        tolerances={"query": (0.00003, 0.0), "cache": (0.00025, 0.0)},
    )


HEADER = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @qwen38_attention_query_prepare_prefill(%rows:index) launch(%epoch:buffer,%epsilon:f32,%input:buffer,%gain:buffer,%query:buffer,%gate:buffer)
kernel.decl @llm.attention.qk_rope_store_h128(%C:index,%QH:index,%KH:index,%policy:index) launch(%mode:index,%qh:index,%kh:index,%capacity:index,%pool:index,%pairs:index,%step:f32,%epsilon:f32,%factor:f32,%low:f32,%high:f32,%amplitude:f32,%original:index,%scale:f32,%stride:offset,%key_origin:offset,%value_origin:offset,%control_origin:offset,%map_origin:offset,%count:buffer,%epoch:buffer,%map:buffer,%q:buffer,%k:buffer,%v:buffer,%qparam:buffer,%kparam:buffer,%vbias:buffer,%query:buffer,%cache:buffer)
"""

FACTS = {
    "loom_port.model.head_size": 256,
    "loom_port.model.query_heads": 1,
    "loom_port.model.query_size": 256,
    "qwen.model.query_gate_size": 512,
    "qwen.model.query_gate_row_bytes": 2048,
    "qwen.model.head_gate_size": 512,
    "qwen.model.head_scratch_bytes": 1024,
    "qwen.model.head_divisor": 256.0,
    "qwen.model.rope_half": 32,
    "qwen.model.rope_size": 64,
    "loom_port.model.rope_log_step": -2 * math.log(1e7) / 64,
    "loom_port.model.rope_yarn": 1,
    "loom_port.model.rope_factor": 4.0,
    "loom_port.model.rope_correction_low": 14.0,
    "loom_port.model.rope_correction_high": 22.0,
    "loom_port.model.rope_amplitude": 1 + 0.1 * math.log(4),
}
Path(sys.argv[2]).write_text(
    HEADER
    + "".join(
        f"config.def @{key} = {value} : {'f32' if isinstance(value, float) else 'index'}\n"
        for key, value in FACTS.items()
    )
    + "".join(qwen_check(p) for p in (0, 37, 1025))
    + "".join(glm_check(p) for p in (0, 1, 3))
)
