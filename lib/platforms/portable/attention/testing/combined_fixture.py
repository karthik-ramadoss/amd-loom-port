# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent combined K/V projection and absorbed attention witnesses."""

import math
import struct
import sys
from pathlib import Path
from runpy import run_path


def witness(out, helpers, rows, capacity, name, heads=5, rank=256):
    consts, pack, seed, series = (
        helpers[key] for key in ("consts", "pack", "seed", "series")
    )
    nonrot, rope, values = 8, 32, 3
    width, qwidth, head_rows = rank + rope, nonrot + rope, nonrot + values
    pool = (capacity + 63) // 64 * 64
    page_map = list(reversed(range(pool // 64)))
    count = rows - 1 if rows > 1 else rows
    base = capacity - rows
    scale = 0.125
    cache_origin = 16
    steps = -0.125

    def rotate(channels, position):
        half = rope // 2
        result = []
        for i, x in enumerate(channels):
            pair = i % half
            theta = math.exp(steps * pair) * position
            y = channels[(i + half) % rope]
            result.append(
                x * math.cos(theta) + (-y if i < half else y) * math.sin(theta)
            )
        return result

    def rounded_half(channels):
        return struct.unpack(f"<{len(channels)}e", pack("e", channels))

    weights, quantized = [], bytearray()
    for row in range(heads * head_rows):
        codes = [(i * 7 + i // 11 + row * 3) % 16 for i in range(rank)]
        for block in range(0, rank, 256):
            quantized.extend(pack("e", [1 / 128, 1 / 256]))
            quantized.extend(bytes([1] * 4 + [2] * 4 + [0x21] * 4))
            for chunk in range(block, block + 256, 64):
                quantized.extend(
                    codes[chunk + i] | (codes[chunk + i + 32] << 4) for i in range(32)
                )
        weights.append([(q - 1) / 128 for q in codes])

    qb = series(rows * heads * qwidth, 13)
    latent = [0.5 if (i * 7 + i // 5) % 7 < 3 else -0.5 for i in range(rows * rank)]
    # A single nonzero pair exercises positional rotation without putting
    # hundreds of exact-byte checks near an FP16 rounding midpoint.
    positional = [0.0] * (rows * rope)
    for row in range(rows):
        positional[row * rope] = 0.125
    gamma = [0.125] * rank
    cache = [91.0] * 8 + [-31.0] * (pool * width) + [91.0] * 8

    def write_cache(pos, channels):
        phys = 64 * page_map[pos // 64] + pos % 64
        at = 8 + phys * width
        cache[at : at + width] = channels

    history = []
    for pos in range(base):
        channels = series(width, pos * 11 + 5)
        history.append(channels)
        write_cache(pos, channels)
    before_cache = cache.copy()
    result = []
    for row in range(rows):
        if row >= count:
            result.extend([0.0] * (heads * values))
            continue
        position = base + row
        normalized = [
            2 * x * g for x, g in zip(latent[row * rank : (row + 1) * rank], gamma)
        ]
        key = rounded_half(
            normalized + rotate(positional[row * rope : (row + 1) * rope], position)
        )
        write_cache(position, key)
        history.append(key)
        for head in range(heads):
            start = (row * heads + head) * qwidth
            query = qb[start : start + qwidth]
            k_rows = weights[head * head_rows : head * head_rows + nonrot]
            q = [
                math.fsum(x * weight[d] for x, weight in zip(query, k_rows))
                for d in range(rank)
            ] + rotate(query[nonrot:], position)
            logits = [math.fsum(x * y for x, y in zip(q, k)) * scale for k in history]
            peak = max(logits)
            exp = [math.exp(x - peak) for x in logits]
            denom = math.fsum(exp)
            for weight in weights[head * head_rows + nonrot : (head + 1) * head_rows]:
                # Direct expanded V oracle, independent of V-after-attention factoring.
                scores = [
                    math.fsum(x * y for x, y in zip(weight, key)) for key in history
                ]
                result.append(math.fsum(p * v for p, v in zip(exp, scores)) / denom)

    before = {
        "epoch": pack("i", [count, base]),
        "count": pack("i", [count]),
        "map": pack("i", page_map),
        "qb": pack("f", qb),
        "latent": pack("f", latent),
        "positional": pack("f", positional),
        "gamma": pack("f", gamma),
        "factors": pack("f", [1.0] * (rope // 2)),
        "weight": bytes(quantized),
        "cache": pack("e", before_cache),
        "compact": pack("f", [math.nan] * len(result)),
    }
    seed(out, name + ".init", before)
    seed(
        out,
        name + ".expected",
        {**before, "cache": pack("e", cache), "compact": pack("f", result)},
    )
    args = ", ".join(f"%{key}_arg: buffer" for key in before)
    out.add(f"command.def @{name}.actual() launch({args}) {{")
    consts(
        out,
        rows=rows,
        heads=heads,
        rank=rank,
        nonrot=nonrot,
        rope=rope,
        factor_count=rope // 2,
        value=values,
        tag=12,
        bytes=len(quantized),
        layer=0,
        layers=1,
        capacity=capacity,
        pool=pool,
        origin=0,
        cache_origin=cache_origin,
    )
    params = {
        "latent": "[%rows]x[%rank]xf32",
        "positional": "[%rows]x[%rope]xf32",
        "gamma": "[%rank]xf32",
        "factors": "[%factor_count]xf32",
        "weight": "[%bytes]xi8",
    }
    for key, ty in params.items():
        out.add(f"  %{key} = buffer.view %{key}_arg[%origin] : buffer -> view<{ty}>")
    out.add(
        f"  %scale = scalar.constant {scale} : f32\n"
        f"  %step = scalar.constant {steps} : f32\n"
        "  %epsilon = scalar.constant 0.0 : f32\n"
        "  %no = scalar.constant false : i1\n"
        "  template.apply<@llm.minicpm3.evaluate_attention>(%no, %count_arg, %rows, %heads, %rank, %nonrot, %rope, %factor_count, %value, %tag, %bytes, %layer, %layers, %capacity, %pool, %epsilon, %step, %scale, %cache_origin, %origin, %origin, %epoch_arg, %count_arg, %map_arg, %qb_arg, %latent, %positional, %gamma, %factors, %weight, %cache_arg, %compact_arg) : (i1, buffer, index, index, index, index, index, index, index, index, index, index, index, index, index, f32, f32, f32, offset, offset, offset, buffer, buffer, buffer, buffer, view<[%rows]x[%rank]xf32>, view<[%rows]x[%rope]xf32>, view<[%rank]xf32>, view<[%factor_count]xf32>, view<[%bytes]xi8>, buffer, buffer)"
    )
    out.end("command")
    out.scenario(
        name,
        [
            (key, len(data) // 4, "i32", -91)
            for key, data in before.items()
            if key != "compact"
        ]
        + [("compact", len(result), "f32", "nan")],
        {"cache", "compact"},
        approx={"compact": (2e-5, 2e-5)},
    )


if __name__ == "__main__":
    helpers = run_path(sys.argv[1])
    out = helpers["load"](sys.argv[2]).Emit()
    out.add(
        "template.decl @llm.minicpm3.evaluate_attention(%kv_prepacked: i1, %kv_packet: buffer, %rows: index, %heads: index, %rank: index, %nonrot: index, %rope: index, %factor_count: index, %value: index, %tag: index, %bytes: index, %layer: index, %layers: index, %capacity: index, %pool: index, %epsilon: f32, %step: f32, %scale: f32, %cache_base: offset, %control_origin: offset, %map_origin: offset, %epoch: buffer, %count: buffer, %map: buffer, %qb: buffer, %latent: view<[%rows]x[%rank]xf32>, %positional: view<[%rows]x[%rope]xf32>, %gamma: view<[%rank]xf32>, %factors: view<[%factor_count]xf32>, %weight: view<[%bytes]xi8>, %cache: buffer, %compact: buffer)"
    )
    witness(out, helpers, 17, 79, "portable_combined_prefill")
    for context in (64, 512, 2048):
        witness(out, helpers, 1, context, f"portable_combined_decode_{context}")
    witness(
        out, helpers, 1, 64, "portable_combined_decode_wider_rank", heads=4, rank=768
    )
    Path(sys.argv[-1]).write_text("".join(out.lines))
