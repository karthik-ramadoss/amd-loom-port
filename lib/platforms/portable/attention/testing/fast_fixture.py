# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent scalar F64 witnesses for portable tiled attention."""

import functools
import math
import sys
from pathlib import Path

from fixture import constants, fixture, offsets, pack

DECLARATION = """template.decl @llm.portable.attention.evaluate(%H: index, %C: index, %QH: index, %KH: index, %capacity: index, %window: index, %pool: index, %scale: f32, %cap: f32, %stride: offset, %ko: offset, %vo: offset, %mo: offset, %co: offset, %qo: offset, %oo: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %out: buffer, %strict_count: i1, %head_gate: i1, %gate_origin: offset, %gate: buffer)"""
INVOCATION = """  template.apply<@llm.portable.attention.evaluate>(%H, %C, %QH, %KH, %capacity, %window, %pool, %scale, %cap, %stride, %zero, %vo, %zero, %zero, %zero, %zero, %control, %map, %query, %cache, %out, %strict, %no, %zero, %query) : (index, index, index, index, index, index, index, f32, f32, offset, offset, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, i1, i1, offset, buffer)"""

PROVIDERS = """template.decl @llm.attention.decode_window_rows(%H: index, %rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %window: index, %pool: index, %scale: f32, %cache_base: offset, %co: offset, %mo: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %out: buffer)
template.decl @llm.attention.decode_gated_rows(%kind: index, %H: index, %rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %window: index, %pool: index, %scale: f32, %cache_base: offset, %co: offset, %mo: offset, %control: buffer, %map: buffer, %query: buffer, %gate: buffer, %cache: buffer, %out: buffer)
template.decl @llm.attention.decode_sink_rows(%H: index, %rows: index, %qh: index, %kh: index, %capacity: index, %window: index, %pool: index, %scale: f32, %stride: offset, %ko: offset, %vo: offset, %mo: offset, %co: offset, %qo: offset, %oo: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %sinks: view<[%qh]xf32>, %out: buffer)
template.decl @llm.attention.attend_gemma_rows(%h: index, %rows: index, %qh: index, %kh: index, %capacity: index, %window: index, %pool: index, %scale: f32, %cap: f32, %row_stride: offset, %key_origin: offset, %value_origin: offset, %map_origin: offset, %control_origin: offset, %origin: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %attended: buffer)
template.decl @llm.attention.qwen_evaluate(%verify: i1, %C: index, %spans: index, %layer_origin: offset, %epoch: buffer, %rows: buffer, %query: buffer, %gate: buffer, %cache: buffer, %output: buffer)

config.def @loom_port.model.head_size = 128 : index
config.def @loom_port.model.query_heads = 4 : index
config.def @loom_port.model.kv_heads = 2 : index
config.def @loom_port.model.query_size = 512 : index
config.def @loom_port.model.attention_scale = 0.08838834764831845 : f32
config.def @loom_port.attention.cache_capacity = 2048 : index
config.def @loom_port.attention.pool_capacity = 2048 : index
config.def @qwen.model.kv_plane_token_bytes = 512 : index
"""


def vectors(count, heads, seed, period):
    return [
        tuple(
            (
                (seed + row * (3 + channel) + head * 7 + channel * 13) % period
                - period // 2
            )
            / 16
            for channel in range(4)
        )
        for row in range(count)
        for head in range(heads)
    ]


def expanded(vectors, width):
    return [value for vector in vectors for value in vector * (width // 4)]


def attention(
    width,
    rows,
    capacity,
    *,
    active=None,
    window=0,
    cap=0.0,
    paged=False,
    group=0,
    variant=None,
    context=None,
    begin=0,
):
    qh, kh = (group, 1) if group else (4, 2)
    active = rows - begin if active is None else active
    context = capacity if context is None else context
    base = context - rows
    pool = ((capacity + 63) // 64) * 64 if paged else 0
    mapping = list(reversed(range(pool // 64))) if paged else [0]
    storage_rows = pool or capacity
    query = vectors(rows, qh, 3, 17)
    keys = vectors(storage_rows, kh, 7, 19)
    values = vectors(storage_rows, kh, 11, 23)
    scale = 1 / math.sqrt(width)
    sinks = [-2.0, 0.3125, 2.5, 7.0][:qh]
    gate = [
        tuple(1 / (1 + math.exp(-value)) for value in logits)
        for logits in vectors(rows, qh, 17, 31)
    ]
    head_logits = [logits[0] for logits in vectors(rows, qh, 17, 31)]

    @functools.lru_cache(maxsize=19 * 17)
    def score(q, k):
        value = scale * (width // 4) * math.fsum(a * b for a, b in zip(q, k))
        return cap * math.tanh(value / cap) if cap else value

    output = [0.0] * (begin * qh * width)
    for row in range(active):
        position = base + row
        start = max(0, position - window + 1) if window else 0
        physical = [
            mapping[token // 64] * 64 + token % 64 if paged else token
            for token in range(start, position + 1)
        ]
        for head in range(qh):
            kv_head = head // (qh // kh)
            indices = [token * kh + kv_head for token in physical]
            query_index = (begin + row) * qh + head
            logits = [score(query[query_index], keys[at]) for at in indices]
            extra_logit = [sinks[head]] if variant == "sink" else []
            maximum = max(logits + extra_logit)
            weights = [math.exp(logit - maximum) for logit in logits]
            denominator = math.fsum(
                weights + [math.exp(x - maximum) for x in extra_logit]
            )
            channels = [
                math.fsum(w * values[at][d] for w, at in zip(weights, indices))
                / denominator
                * (
                    gate[query_index][d]
                    if variant in ("gate", "prepared_gate")
                    else (
                        math.log1p(math.exp(head_logits[query_index]))
                        if variant == "softplus"
                        else 1.0
                    )
                )
                for d in range(4)
            ]
            output.extend(channels * (width // 4))

    cache = expanded(keys + values, width)
    inputs = {
        "control": (2, "i32", pack("i", [active, base])),
        "map": (len(mapping), "i32", pack("i", mapping)),
        "query": (rows * qh * width, "f32", pack("f", expanded(query, width))),
        "cache": (len(cache), "f16", pack("e", cache)),
    }
    leading_zeros = begin * qh * width
    zeros = (rows - begin - active) * qh * width
    tolerance = 0.0006 if rows >= 16 else 0.00003
    expected = {
        "out": (
            "f32",
            output + [0.0] * zeros,
            [
                (0, leading_zeros, None),
                (leading_zeros, len(output) - leading_zeros, tolerance),
                (len(output), zeros, None),
            ],
        )
    }
    setup = f"""{constants(H=width, C=rows, QH=qh, KH=kh, capacity=capacity, window=window, pool=pool)}
{offsets(zero=0, stride=2 * kh * width, vo=2 * storage_rows * kh * width)}
  %scale = scalar.constant {scale:.17g} : f32
  %cap = scalar.constant {cap} : f32
  %strict = scalar.constant true : i1
  %no = scalar.constant false : i1"""
    name = f"portable.fast.h{width}.p{rows}.kv{capacity}"
    invocation = INVOCATION
    if not variant and context != capacity:
        name += f".context{context}"
    if variant:
        name = f"portable.variant.{variant}.p{rows}.kv{context}"
    if variant == "sink":
        prefixed_sinks = [-17.0, 11.0, -7.0, 3.0] + sinks
        inputs["sinks"] = (len(prefixed_sinks), "f32", pack("f", prefixed_sinks))
        setup += "\n" + offsets(sink_offset=16)
        invocation = """  %sink_view = buffer.view %sinks[%sink_offset] : buffer -> view<[%QH]xf32>
  template.apply<@llm.attention.decode_sink_rows>(%H, %C, %QH, %KH, %capacity, %window, %pool, %scale, %stride, %zero, %vo, %zero, %zero, %zero, %zero, %control, %map, %query, %cache, %sink_view, %out) : (index, index, index, index, index, index, index, f32, offset, offset, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, view<[%QH]xf32>, buffer)"""
    elif variant == "window":
        setup += "\n" + constants(layer=0, layers=1)
        invocation = """  template.apply<@llm.attention.decode_window_rows>(%H, %C, %QH, %KH, %layer, %layers, %capacity, %window, %pool, %scale, %zero, %zero, %zero, %control, %map, %query, %cache, %out) : (index, index, index, index, index, index, index, index, index, f32, offset, offset, offset, buffer, buffer, buffer, buffer, buffer)"""
    elif variant == "softcap":
        invocation = """  template.apply<@llm.attention.attend_gemma_rows>(%H, %C, %QH, %KH, %capacity, %window, %pool, %scale, %cap, %stride, %zero, %vo, %zero, %zero, %zero, %control, %map, %query, %cache, %out) : (index, index, index, index, index, index, index, f32, f32, offset, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer)"""
    elif variant == "prepared_gate":
        cache_prefix = 16
        map_prefix = 4
        inputs["cache"] = (
            len(cache) + cache_prefix,
            "f16",
            pack("e", [9.0] * cache_prefix + cache),
        )
        inputs["map"] = (
            len(mapping) + map_prefix,
            "i32",
            pack("i", [-1] * map_prefix + mapping),
        )
        inputs["control"] = (5, "i32", pack("i", [active, base, 0, 0, 0]))
        inputs["gate"] = (rows * qh * width, "f32", pack("f", expanded(gate, width)))
        setup += "\n" + constants(kind=2, layer=0, layers=1)
        setup += "\n" + offsets(cache_base=2 * cache_prefix, map_origin=4 * map_prefix)
        invocation = """  template.apply<@llm.attention.decode_gated_rows>(%kind, %H, %C, %QH, %KH, %layer, %layers, %capacity, %window, %pool, %scale, %cache_base, %zero, %map_origin, %control, %map, %query, %gate, %cache, %out) : (index, index, index, index, index, index, index, index, index, index, f32, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)"""
    elif variant == "softplus":
        inputs["gate"] = (rows * qh, "f32", pack("f", head_logits))
        setup += "\n" + constants(kind=1, layer=0, layers=1)
        invocation = """  template.apply<@llm.attention.decode_gated_rows>(%kind, %H, %C, %QH, %KH, %layer, %layers, %capacity, %window, %pool, %scale, %zero, %zero, %zero, %control, %map, %query, %gate, %cache, %out) : (index, index, index, index, index, index, index, index, index, index, f32, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)"""
    elif variant == "gate":
        # Put the descriptor in a nonzero resident slot and use a nonzero
        # cache origin to witness both levels of indirection.
        resident = 2
        cache_prefix = 16
        metadata = [0] * (512 + resident * len(mapping))
        metadata[resident * 8 + 4] = 2 * cache_prefix
        metadata.extend(mapping)
        inputs["control"] = (
            8,
            "i32",
            pack("i", [active, 1, 0, active, base, begin, resident, -1]),
        )
        inputs["map"] = (len(metadata), "i32", pack("i", metadata))
        inputs["cache"] = (
            len(cache) + cache_prefix,
            "f16",
            pack("e", [9.0] * cache_prefix + cache),
        )
        inputs["gate"] = (rows * qh * width, "f32", pack("f", expanded(gate, width)))
        setup += "\n" + constants(one=1)
        invocation = """  template.apply<@llm.attention.qwen_evaluate>(%no, %C, %one, %zero, %control, %map, %query, %gate, %cache, %out) : (i1, index, index, offset, buffer, buffer, buffer, buffer, buffer, buffer)"""
    code = fixture(name, inputs, expected, setup + "\n" + invocation)
    return f"{code}\ncheck.benchmark<@{name}.golden> @{name}.bench\n"


if __name__ == "__main__":
    mode, path = sys.argv[1:3]
    if mode in ("scaling", "continuation"):
        width, group = map(int, sys.argv[3:5])
        if mode == "scaling":
            cases = [
                attention(width, 1, length, paged=True, group=group)
                for length in (64, 512, 2048, 8192, 16384)
            ]
        else:
            cases = [attention(width, 512, 2560, paged=True, group=group)]
    elif mode in ("variants", "variants_quick"):
        rows_and_contexts = (
            ((16, 64), (1, 512))
            if mode == "variants_quick"
            else ((16, 64), (17, 512), (512, 2048), (1, 64), (1, 512), (1, 2048))
        )
        cases = [
            attention(
                width,
                rows,
                2048,
                window=(
                    128
                    if variant == "sink" and context == 512 and rows == 1
                    else window
                ),
                cap=cap,
                paged=True,
                variant=variant,
                context=context,
                begin=int(variant == "gate" and rows == 17),
                active=15 if rows == 17 else None,
            )
            for rows, context in rows_and_contexts
            for variant, width, window, cap in (
                ("sink", 64, 129, 0.0),
                ("window", 128, 513, 0.0),
                ("softcap", 256, 271, 0.72),
                ("softplus", 128, 513, 0.0),
                ("gate", 128, 0, 0.0),
            )
        ]
        cases.extend(
            attention(
                128,
                rows,
                2048,
                window=129 if rows == 1 else 37,
                paged=True,
                group=16,
                variant="prepared_gate",
                context=context,
                active=15 if rows == 16 else None,
            )
            for rows, context in ((1, 512), (16, 64))
        )
        if mode == "variants_quick":
            cases.append(attention(64, 1, 2048, window=129, paged=True, variant="sink"))
    elif mode == "quick":
        cases = [
            attention(64, 16, 33),
            attention(48, 16, 33),
            attention(48, 1, 193, paged=True),
        ]
    elif mode == "prefill":
        cases = [
            attention(64, 3, 17),
            attention(64, 16, 33),
            attention(48, 17, 79, active=16, paged=True),
            attention(128, 17, 79, active=16, window=23, cap=0.72, paged=True),
            attention(256, 17, 78, window=19, cap=0.72),
        ]
        cases.extend(attention(h, 512, 512) for h in (64, 128, 256))
    elif mode == "decode":
        cases = [attention(64, 1, 16)]
        cases.extend(
            attention(h, 1, c) for h in (48, 64, 128, 256) for c in (512, 2048)
        )
        cases.extend(
            [
                attention(512, 1, 2048, window=513, cap=0.72, paged=True),
                attention(64, 1, 513, active=0, paged=True),
            ]
        )
    else:
        raise ValueError(mode)
    if mode in ("quick", "decode"):
        cases.extend(
            attention(128, 1, 4096, paged=True, group=4, context=context)
            for context in (513, 2049)
        )
    declarations = PROVIDERS if mode.startswith("variants") else DECLARATION
    Path(path).write_text(declarations + "\n" + "\n".join(cases), encoding="utf-8")
