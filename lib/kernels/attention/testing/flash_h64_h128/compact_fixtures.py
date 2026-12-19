#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Guarded Flash2 and split-KV anchors for compact head storage."""

import importlib.util
import math
from pathlib import Path
import sys


def emit_case(
    out,
    width,
    visible,
    decode,
    paged=True,
    valid=True,
    *,
    prefill=17,
    capacity=None,
    heads=(4, 2),
):
    rows = 1 if decode else prefill
    active = min(rows, visible, 17) if valid else 0
    base = visible - active
    qh, kh = heads
    capacity = capacity if capacity is not None else (visible + 63) // 64 * 64
    kv_width = kh * width
    plane = capacity * kv_width
    args = ["control", "map", "query", "cache", "output"]
    mode = "decode" if decode else "prefill"
    layout = "mapped" if paged else "dense"
    name = f"compact_{mode}_h{width}_kv{visible}_{layout}" + ("" if valid else "_empty")
    if prefill != 17:
        name += f"_p{prefill}_c{capacity}"
    size = rows * qh * width
    scale = 1 / math.sqrt(width)

    def mapped(token):
        if paged:
            return (capacity // 64 - 1 - token // 64) * 64 + token % 64
        return token

    out.func(name + ".init", args)
    out.view("control", 2, "i32")
    out.put("control", 0, active, 2, "i32")
    out.put("control", 1, base, 2, "i32")
    if paged:
        out.view("map", capacity // 64, "i32")
        for page in range(capacity // 64):
            out.put("map", page, capacity // 64 - 1 - page, capacity // 64, "i32")
    out.view("cache", 2 * plane, "f16")
    for token in sorted({0, visible - 1}):
        for head in range(kh):
            row = mapped(token) * kv_width + head * width
            out.put("cache", row + width - 1, (head + 1) / 2, 2 * plane, "f16")
            for col in range(width):
                value = (1 + (col % 11) + head * 2) / 16
                out.put("cache", plane + row + col, value, 2 * plane, "f16")
    # Keep the guard bands finite and poison only the destination.
    out.add(f"""  %nan_bits = scalar.constant 2143289344 : i32
  %nan = scalar.bitcast %nan_bits : i32 to f32
  %extent = index.constant {size * 4} : offset
  buffer.fill %nan, %output[%origin], %extent : f32""")
    out.end()
    out.func(name + ".expected", args)
    out.zero("output", size)
    for row in range(active):
        keys = base + row + 1
        for head in range(qh):
            kh_index = head // (qh // kh)
            # Only the first and last key have nonzero K/V. The last
            # logical coordinate of K carries the score, even for odd H.
            weight = math.exp(scale * (kh_index + 1) / 2)
            special = 1 + int(keys == visible and visible > 1)
            numerator = special * weight
            factor = numerator / (keys - special + numerator)
            for col in range(width):
                value = (1 + (col % 11) + kh_index * 2) / 16
                out.put(
                    "output",
                    (row * qh + head) * width + col,
                    value * factor,
                    size,
                    "f32",
                )
    out.end()
    body = (
        "\n".join(
            f"  %{name}=index.constant {val}:{typ}"
            for name, val, typ in [
                ("H", width, "index"),
                ("QH", qh, "index"),
                ("KH", kh, "index"),
                ("rows", rows, "index"),
                ("zero", 0, "index"),
                ("capacity", capacity, "index"),
                ("pool", capacity if paged else 0, "index"),
                ("stride", kv_width * 2, "offset"),
                ("origin", 0, "offset"),
                ("vo", plane * 2, "offset"),
            ]
        )
        + f"\n  %scale=scalar.constant {scale!r}:f32\n"
    )
    if decode:
        body += "  template.apply<@llm.attention.decode_native_h64>(%H,%QH,%KH,%zero,%capacity,%pool,%scale,%origin,%origin,%origin,%query,%control,%map,%cache,%output):(index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
    else:
        body += "  kernel.launch @llm.platform.attention.flash2_compact_h64[%rows,%QH](%H,%QH,%rows,%KH,%capacity,%pool,%scale,%stride,%origin,%vo,%origin,%origin,%control,%map,%query,%cache,%output):[index,index](index,index,index,index,index,index,f32,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)"
    out.command(name + ".actual", args, body)
    out.scenario(
        name,
        [
            ("control", 2, "i32", 0),
            ("map", capacity // 64, "i32", 0),
            ("query", size, "f32", 1.0),
            ("cache", 2 * plane, "f16", 0.0),
            ("output", size, "f32", -17.0),
        ],
        ["output"],
        approx={"output": (3e-7, 4e-4)},
    )


def main():
    spec = importlib.util.spec_from_file_location("fixtures", sys.argv[1])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    out = helper.Emit()
    out.add(
        """template.decl @llm.attention.decode_native_h64(%H:index,%QH:index,%KH:index,%layer:index,%capacity:index,%pool:index,%scale:f32,%cb:offset,%co:offset,%mo:offset,%q:buffer,%control:buffer,%map:buffer,%cache:buffer,%output:buffer)
kernel.decl @llm.platform.attention.flash2_compact_h64(%tokens:index,%heads:index) launch(%H:index,%qh:index,%rows:index,%kh:index,%capacity:index,%pool:index,%scale:f32,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%control:buffer,%map:buffer,%q:buffer,%cache:buffer,%output:buffer)
"""
    )
    for width in (32, 37, 48, 64):
        for visible in (1, 63, 512, 2048):
            for decode in (False, True):
                emit_case(out, width, visible, decode)
    emit_case(out, 37, 63, False, paged=False)
    emit_case(out, 37, 63, False, paged=False, valid=False)
    emit_case(out, 37, 63, True, paged=False, valid=False)
    # Compile the compact H48 path at the short and full prefill capacities.
    # Keep the active rows bounded so the independent oracle stays small.
    for prefill, capacity in ((8, 128), (512, 512), (512, 2048)):
        for decode in (False, True):
            emit_case(
                out,
                48,
                capacity,
                decode,
                prefill=prefill,
                capacity=capacity,
                heads=(6, 6),
            )
    Path(sys.argv[2]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
