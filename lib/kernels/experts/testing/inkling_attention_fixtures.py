# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent clipping, causal relative bias, sink and paged F16 attention."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values, kind="f"):
    return struct.pack("<" + kind * len(values), *values)


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "attention_helpers")
    raw = load(paths["real_weight_fixtures.py"], "attention_wire")
    out = h.Emit()
    out.add(
        """kernel.decl @llm.inkling2.prepare_heads(%T:index,%heads:index,%H:index) launch(%T:index,%heads:index,%H:index,%mode:index,%limit:f32,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)
template.decl @llm.inkling2.relative_attention(%T:index,%capacity:index,%pool:index,%window:index,%ko:offset,%vo:offset,%mo:offset,%co:offset,%count:buffer,%epoch:buffer,%map:buffer,%q:buffer,%r:buffer,%table:view<1024x16xf32>,%sink:buffer,%cache:buffer,%output:buffer)"""
    )

    def emit(name, data, expected, command, args, size):
        for key, blob in {**data, "reference": packed(expected)}.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        out.command(name + ".actual", args, command)
        out.scenario(
            name,
            [(key, len(data[key]), "i8", 99) for key in args[:-1]]
            + [("output", size, "f32", -13.0)],
            ["output"],
            approx={"output": (2e-5, 2e-5)},
        )

    for heads, width, mode in [(24, 128, 1), (8, 128, 0), (8, 128, 2), (24, 16, 1)]:
        for active in [0, 1, 2, -1, 3]:
            T = 2
            limit = h.F(8 if width == 16 else math.sqrt(512))
            x = [h.F(((i * 7) % 29 - 14) / 2) for i in range(T * heads * width)]
            gamma = [h.F(((i * 3) % 11 - 5) / 4) for i in range(heads * width)]
            expected = []
            for row in range(T):
                for head in range(heads):
                    values = [
                        (
                            h.F(
                                x[(row * heads + head) * width + c]
                                * gamma[head * width + c]
                            )
                            if mode == 1
                            else x[(row * heads + head) * width + c]
                        )
                        for c in range(width)
                    ]
                    energy = math.fsum(v * v for v in values)
                    factor = (
                        1 / math.sqrt(energy / width + 1e-6)
                        if mode == 2
                        else min(1, limit / (math.sqrt(energy) + 1e-6))
                    )
                    expected.extend(
                        v * factor if 0 <= active <= T and row < active else 0
                        for v in values
                    )
            name = f"head_h{heads}_w{width}_m{mode}_n{'neg' if active < 0 else active}"
            data = {
                "count": packed([active, 0, 0], "i"),
                "input": packed(x),
                "gamma": packed(gamma),
            }
            command = f""" %T=index.constant {T}:index
 %heads=index.constant {heads}:index
 %H=index.constant {width}:index
 %mode=index.constant {mode}:index
 %limit=scalar.constant {limit}:f32
 kernel.launch @llm.inkling2.prepare_heads[%T,%heads,%H](%T,%heads,%H,%mode,%limit,%count,%input,%gamma,%output):[index,index,index](index,index,index,index,f32,buffer,buffer,buffer,buffer)"""
            emit(
                name,
                data,
                expected,
                command,
                ["count", "input", "gamma", "output"],
                len(x),
            )

    # The distant cases distinguish local masking from zero relative bias on
    # older full-attention keys. Every head and value lane has distinct data.
    for T, base, window, active, physical_pool, C in [
        (2, 0, 0, 2, None, 128),
        (2, 63, 0, 2, None, 128),
        (1, 4, 0, 1, None, 64),
        (1, 511, 0, 1, None, 512),
        (1, 2047, 0, 1, 128, 2048),
        (1, 2047, 511, 1, 128, 2048),
        (1, 16383, 0, 1, 128, 16384),
        (1, 1024, 192, 1, None, 1088),
        (1, 1024, 192, 0, None, 1088),
        (2, 1024, 0, 2, None, 1088),
        (2, 1024, 1024, 2, None, 1088),
        (2, 0, 0, 0, None, 128),
        (2, 63, 0, 2, 4160, 128),
        (2, 8191, 0, 2, 128, 32768),
        (2, 32766, 0, 2, 128, 32768),
        (2, 32766, 1024, 2, 128, 32768),
        (4, 1022, 0, 3, 128, 1088),
        (4, 1022, 1024, 3, 128, 1088),
    ]:
        pool = physical_pool or C
        pages = C // 64
        page_map = list(reversed(range(pages)))
        repeated_pages = C > pool
        if repeated_pages:
            # Read-only aliased pages model a 32K address space without bulky
            # literal KV data. Publication is checked with distinct pages below.
            page_map = [1 - (i % 2) for i in range(pages)]
        elif physical_pool:
            # Logical page zero reaches the last physical token (4159), while
            # page one starts at zero. Logical context remains only128.
            page_map = [pool // 64 - 1, 0]
        q = [h.F(((i * 3) % 11 - 5) / 32) for i in range(T * 3072)]
        r = [h.F(((i * 7) % 13 - 6) / 16) for i in range(T * 384)]
        table = [
            h.F(((d + 3 * c) % 17 - 8) / 32) for d in range(1024) for c in range(16)
        ]
        sink = [h.F((head % 5 - 2) * 4) for row in range(T) for head in range(24)]
        source_rows = pool if repeated_pages else C
        key = [
            [
                h.H(((p + head * 3 + c) % 13 - 6) / 16)
                for head in range(8)
                for c in range(128)
            ]
            for p in range(source_rows)
        ]
        value = [
            [
                h.H(((p * 3 + head + c * 2) % 19 - 9) / 8)
                for head in range(8)
                for c in range(128)
            ]
            for p in range(source_rows)
        ]
        cache = bytearray(2 * pool * 1024 * 2)
        for p in range(source_rows):
            physical = page_map[p // 64] * 64 + p % 64
            for plane, values in enumerate((key, value)):
                struct.pack_into(
                    "<1024e", cache, (plane * pool + physical) * 2048, *values[p]
                )
        expected = []
        for row in range(T):
            pos = base + row
            positions = list(range(max(0, pos - window + 1) if window else 0, pos + 1))
            tau = 1 if window else 1 + 0.1 * math.log(max(1, (pos + 1) / 8192))
            for head in range(24):
                q_row = (row * 24 + head) * 128
                kv_head = (head // 3) * 128
                dots = [
                    math.fsum(q[q_row + c] * key[p][kv_head + c] for c in range(128))
                    for p in range(source_rows)
                ]
                scores = []
                for p in positions:
                    dot = dots[p % source_rows]
                    distance = pos - p
                    bias = (
                        math.fsum(
                            r[(row * 24 + head) * 16 + c] * table[distance * 16 + c]
                            for c in range(16)
                        )
                        if distance < 1024
                        else 0
                    )
                    scores.append(
                        tau * (dot / math.sqrt(128) + bias) - sink[row * 24 + head]
                    )
                maximum = max([0] + scores)
                weights = [math.exp(v - maximum) for v in scores]
                denominator = math.exp(-maximum) + math.fsum(weights)
                weight_by_row = [0.0] * source_rows
                for w, p in zip(weights, positions):
                    weight_by_row[p % source_rows] += w
                for c in range(128):
                    expected.append(
                        math.fsum(
                            w * value[p][kv_head + c]
                            for p, w in enumerate(weight_by_row)
                        )
                        / denominator
                        if row < active
                        else 0
                    )
        data = {
            "count": packed([active, 0, 0], "i"),
            "epoch": packed([active, base, 0, 0, 0], "i"),
            "map": packed(page_map, "i"),
            "q": packed(q),
            "r": packed(r),
            "table": packed(table),
            "sink": packed(sink),
            "cache": bytes(cache),
        }
        command = f""" %T=index.constant {T}:index
 %C=index.constant {C}:index
 %P=index.constant {pool}:index
 %window=index.constant {window}:index
 %z=index.constant 0:offset
 %vo=index.constant {pool*2048}:offset
 %table_view=buffer.view %table[%z]:buffer -> view<1024x16xf32>
 template.apply<@llm.inkling2.relative_attention>(%T,%C,%P,%window,%z,%vo,%z,%z,%count,%epoch,%map,%q,%r,%table_view,%sink,%cache,%output):(index,index,index,index,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,view<1024x16xf32>,buffer,buffer,buffer)"""
        emit(
            f"relative_b{base}_w{window}_n{active}_p{pool}",
            data,
            expected,
            command,
            list(data) + ["output"],
            T * 3072,
        )
        if T == 1 and base == 511:
            out.add(
                "check.benchmark<@relative_b511_w0_n1_p512> @inkling_relative_kv512"
            )
    # Publish across a logical page boundary into unequal physical pages. Check
    # both complete planes, untouched holes and owner guards bitwise.
    out.add(
        "kernel.decl @llm.inkling2.publish_kv(%T:index) launch(%T:index,%capacity:index,%pool:index,%ko:offset,%vo:offset,%mo:offset,%co:offset,%count:buffer,%epoch:buffer,%map:buffer,%key:buffer,%value:buffer,%cache:buffer)"
    )
    name, pool = "publish_high_physical_page", 4160
    key = [((i * 3) % 29 - 14) / 8 for i in range(2048)]
    value = [((i * 5) % 31 - 15) / 4 for i in range(2048)]
    data = {
        "count": packed([2, 0, 0], "i"),
        "epoch": packed([2, 32703, 0, 0, 0], "i"),
        "map": packed([0] * 510 + [64, 0], "i"),
        "key": packed(key),
        "value": packed(value),
    }
    args = list(data) + ["cache"]
    for k, blob in data.items():
        raw.blob_initializer(out, name + "." + k, [(0, blob)])
    chunks = []
    for plane, values in enumerate([key, value]):
        for row, physical in enumerate([4159, 0]):
            chunks.append(
                (
                    (plane * pool + physical) * 2048,
                    packed(values[row * 1024 : (row + 1) * 1024], "e"),
                )
            )
    raw.blob_initializer(out, name + ".reference", chunks)
    out.func(name + ".init", args)
    for k in data:
        out.add(f"  func.call @{name}.{k}(%{k}):(buffer)")
    out.end()
    out.func(name + ".expected", args)
    out.add(f"  func.call @{name}.reference(%cache):(buffer)")
    out.end()
    out.command(
        name + ".actual",
        args,
        f""" %T=index.constant 2:index
 %C=index.constant 32768:index
 %P=index.constant {pool}:index
 %z=index.constant 0:offset
 %vo=index.constant {pool*2048}:offset
 kernel.launch @llm.inkling2.publish_kv[%T](%T,%C,%P,%z,%vo,%z,%z,%count,%epoch,%map,%key,%value,%cache):[index](index,index,index,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,buffer)""",
    )
    out.scenario(
        name,
        [(k, len(v), "i8", 99) for k, v in data.items()]
        + [("cache", pool * 1024, "i32", -13)],
        ["cache"],
    )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
