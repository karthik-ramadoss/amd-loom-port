#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent F64 softmax and rank-3 GGUF projection witnesses."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path):
    spec = importlib.util.spec_from_file_location("fixture_helpers", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def pack(code, values):
    return struct.pack(f"<{len(values)}{code}", *values)


def seed(out, name, buffers):
    args = list(buffers)
    for key, data in buffers.items():
        out.add(f'global.rodata.def @{name}.{key} = bytes("{data.hex()}")')
    out.func(name, args)
    for key, data in buffers.items():
        out.add(
            f"  %{key}_source = global.load @{name}.{key} : buffer\n"
            f"  %{key}_size = index.constant {len(data)} : offset\n"
            f"  buffer.copy %{key}_source[%origin], %{key}[%origin], %{key}_size"
        )
    out.end()


def consts(out, **values):
    for key, value in values.items():
        kind = "offset" if key in ("origin", "cache_origin") else "index"
        out.add(f"  %{key} = index.constant {value} : {kind}")


def series(count, salt):
    return [((i * 7 + i // 5 * 11 + salt) % 37 - 18) / 64 for i in range(count)]


def attention(
    out, name, width, prefix, rows, count, base, paged, gated=False, capacity=None
):
    heads = 2
    if capacity is None:
        capacity = 70 if paged else 8
    pages = (capacity + 63) // 64
    physical_capacity = pages * 64 if paged else capacity
    blocks = list(reversed(range(pages))) if paged else [0]

    def physical(position):
        return blocks[position // 64] * 64 + position % 64 if paged else position

    cache = [-31.0] * (physical_capacity * width)
    valid = 0 < count <= rows and base >= 0
    for token in range(base if valid else 0):
        start = physical(token) * width
        cache[start : start + width] = series(width, token * 13 + 2)
    query = series(rows * heads * width, 7)
    key = series(rows * width, 17)
    prior = cache.copy()
    for row in range(rows):
        if valid and row < count and base + row < capacity:
            start = physical(base + row) * width
            cache[start : start + width] = key[row * width : (row + 1) * width]

    result = []
    for row in range(rows):
        for head in range(heads):
            if not valid or row >= count or base + row >= capacity:
                result.extend([0.0] * prefix)
                continue
            start = (row * heads + head) * width
            q = query[start : start + width]
            keys = [
                cache[physical(i) * width : (physical(i) + 1) * width]
                for i in range(base + row + 1)
            ]
            scores = [math.fsum(a * b for a, b in zip(q, k)) / 16 for k in keys]
            peak = max(scores)
            weights = [math.exp(x - peak) for x in scores]
            denominator = math.fsum(weights)
            result.extend(
                math.fsum(w * k[d] for w, k in zip(weights, keys)) / denominator
                for d in range(prefix)
            )

    args = ["count", "map", "query", "key", "cache", "output"]
    before = {
        "count": pack("i", [count, base]),
        "map": pack("i", blocks),
        "query": pack("f", query),
        "key": pack("f", key),
        "cache": pack("e", [91.0] * 8 + prior + [91.0] * 8),
        "output": pack("f", [-91.0] * len(result)),
    }
    if gated:
        output_width = 9
        gates = [x * 8 for x in series(rows * heads, 23)]
        weights = series(heads * output_width * prefix, 33)
        projected = []
        for i in range(rows * heads):
            value = result[i * prefix : (i + 1) * prefix]
            gate = 1 / (1 + math.exp(-gates[i]))
            for channel in range(output_width):
                start = ((i % heads) * output_width + channel) * prefix
                weight = weights[start : start + prefix]
                projected.append(gate * math.fsum(a * b for a, b in zip(value, weight)))
        result = projected
        args.extend(["gate", "weight"])
        before.update(
            count=pack("i", [-91, -91, count, base]),
            gate=pack("f", gates),
            weight=pack("f", weights),
            output=pack("f", [math.nan] * len(result)),
        )
    seed(out, name + ".init", before)
    seed(
        out,
        name + ".expected",
        {
            **before,
            "cache": pack("e", [91.0] * 8 + cache + [91.0] * 8),
            "output": pack("f", result),
        },
    )
    out.add(
        f"command.def @{name}.actual() launch("
        + ", ".join(f"%{a}: buffer" for a in args)
        + ") {"
    )
    consts(
        out,
        rows=rows,
        heads=heads,
        width=width,
        prefix=prefix,
        capacity=capacity,
        pool=physical_capacity if paged else 0,
        origin=0,
        cache_origin=16,
    )
    out.add("  %scale = scalar.constant 0.0625 : f32")
    if gated:
        consts(
            out, output_width=output_width, tag=0, weight_bytes=len(before["weight"])
        )
        out.add(
            "  %control_origin = index.constant 8 : offset\n"
            "  %weights = buffer.view %weight[%origin] : buffer -> view<[%weight_bytes]xi8>\n"
            "  template.apply<@llm.attention.gated_latent_prefix>(%rows, %heads, %width, %prefix, %output_width, %tag, %weight_bytes, %capacity, %pool, %cache_origin, %control_origin, %origin, %scale, %count, %map, %query, %key, %cache, %gate, %weights, %output) : (index, index, index, index, index, index, index, index, index, offset, offset, offset, f32, buffer, buffer, buffer, buffer, buffer, buffer, view<[%weight_bytes]xi8>, buffer)"
        )
    else:
        out.add(
            "  template.apply<@llm.attention.latent_prefix>(%rows, %heads, %width, %prefix, %capacity, %pool, %cache_origin, %origin, %origin, %scale, %count, %map, %query, %key, %cache, %output) : (index, index, index, index, index, index, offset, offset, offset, f32, buffer, buffer, buffer, buffer, buffer, buffer)"
        )
    out.end("command")
    out.scenario(
        name,
        [
            ("count", len(before["count"]) // 4, "i32", -7),
            ("map", len(blocks), "i32", -7),
            ("query", len(query), "f32", "nan"),
            ("key", len(key), "f32", "nan"),
            ("cache", (len(prior) + 16) // 2, "i32", -91),
            ("output", len(result), "f32", "nan"),
        ]
        + (
            [("gate", len(gates), "f32", -7.0), ("weight", len(weights), "f32", -7.0)]
            if gated
            else []
        ),
        {"cache", "output"},
        approx={"output": (2e-5, 2e-5)},
    )


def projection(out, name, width, outputs, tag, count, rows=2):
    heads = 2
    input_stride = width + 16
    output_stride = outputs + 3
    decoded = []
    raw = bytearray()
    for h in range(heads):
        head = []
        for o in range(outputs):
            weights = []
            if tag == 12:
                for block in range(width // 256):
                    d = (1 + (h + o + block) % 3) / 128
                    minimum = 1 / 256
                    q = [(k * 7 + o * 3 + h + block) % 16 for k in range(256)]
                    # Eight groups with d multiplier 1 and minimum multiplier
                    # 2, including the four groups with packed high bits.
                    raw.extend(pack("e", [d, minimum]))
                    raw.extend(bytes([1] * 4 + [2] * 4 + [0x21] * 4))
                    for begin in range(0, 256, 64):
                        raw.extend(
                            q[begin + i] | (q[begin + i + 32] << 4) for i in range(32)
                        )
                    weights.extend(v * d - 2 * minimum for v in q)
                head.append(weights)
                continue
            if tag == 17:
                # First two wire grids and even-parity sign entries.
                grids = ((8,) * 8, (43,) + (8,) * 7)
                signs = (0, 0x81)
                for block in range(width // 256):
                    d = (1 + (h + o + block) % 3) / 128
                    words, scales = [], []
                    for group in range(8):
                        lo = (group + o + block) % 16
                        hi = (lo + 7) % 16
                        scales.append(lo | (hi << 4))
                        for part in range(4):
                            grid = (group + part + h) % 2
                            sign = (part + o + block) % 2
                            words.append(grid | (sign << 9))
                            step = d * ((lo if part < 2 else hi) + 0.5) / 4
                            weights.extend(
                                (-code if signs[sign] & (1 << lane) else code) * step
                                for lane, code in enumerate(grids[grid])
                            )
                    raw.extend(pack("e", [d]))
                    raw.extend(pack("H", words))
                    raw.extend(scales)
                head.append(weights)
                continue
            if tag == 20:
                codebook = (
                    -127,
                    -104,
                    -83,
                    -65,
                    -49,
                    -35,
                    -22,
                    -10,
                    1,
                    13,
                    25,
                    38,
                    53,
                    69,
                    89,
                    113,
                )
                for block in range(width // 32):
                    d = (1 + (h + o + block) % 3) / 128
                    codes = [(k * 5 + o * 3 + h + block) % 16 for k in range(32)]
                    raw.extend(pack("e", [d]))
                    raw.extend(codes[k] | (codes[k + 16] << 4) for k in range(16))
                    weights.extend(codebook[q] * d for q in codes)
                head.append(weights)
                continue
            for block in range(width // 32):
                d = (1 + (h + o + block) % 3) / 128
                q = [
                    (k * 5 + (o + 1) * (block + 3) + h * 2) % 29 - 14 for k in range(32)
                ]
                if tag == 8:
                    raw.extend(pack("e", [d]))
                    raw.extend(pack("b", q))
                    weights.extend(v * d for v in q)
                else:
                    raw.extend(pack("f", [v * d for v in q]))
                    weights.extend(v * d for v in q)
            head.append(weights)
        decoded.append(head)
    source = series(rows * heads * input_stride, 3)
    result = []
    for row in range(rows):
        for head in range(heads):
            values = source[
                (row * heads + head)
                * input_stride : (row * heads + head)
                * input_stride
                + width
            ]
            result.extend(
                math.fsum(a * b for a, b in zip(values, w)) if row < count else 0.0
                for w in decoded[head]
            )
            result.extend([-91.0] * (output_stride - outputs))
    before = {
        "count": pack("i", [count, -1, -1]),
        "input": pack("f", source),
        "weight": raw,
        "output": pack("f", [-91.0] * len(result)),
    }
    seed(out, name + ".init", before)
    seed(out, name + ".expected", {**before, "output": pack("f", result)})
    out.add(
        f"command.def @{name}.actual() launch(%count: buffer, %input: buffer, %weight: buffer, %output: buffer) {{"
    )
    consts(
        out,
        rows=rows,
        heads=heads,
        width=width,
        outputs=outputs,
        input_stride=input_stride,
        output_stride=output_stride,
        tag=tag,
        bytes=len(raw),
        origin=0,
    )
    out.add(
        "  %weights = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>\n"
        "  template.apply<@llm.projection.per_head>(%rows, %heads, %width, %outputs, %input_stride, %output_stride, %tag, %bytes, %count, %input, %weights, %output) : (index, index, index, index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)\n"
        "  command.return\n}"
    )
    out.scenario(
        name,
        [
            ("count", 3, "i32", -7),
            ("input", len(source), "f32", "nan"),
            ("weight", len(raw), "i8", -7),
            ("output", len(result), "f32", "nan"),
        ],
        {"output"},
        approx={"output": (2e-5, 2e-5)},
    )


def prepare_rope(out, name, adjacent):
    rows, heads, rank, nope, rope = 3, 2, 32, 32, 32
    count, start, epsilon, base = 2, 17, 1e-6, 10000.0
    width = rank + rope
    q_source = series(rows * heads * (nope + rope), 17)
    k_source = series(rows * width, 5)
    gamma = [1 + x for x in series(rank, 9)]
    query = [-71.0] * (rows * heads * width)
    key = [-73.0] * (rows * width)
    before = {
        "epoch": pack("i", [-7, -9, count, start]),
        "q_source": pack("f", q_source),
        "k_source": pack("f", k_source),
        "gamma": pack("f", gamma),
        "query": pack("f", query),
        "key": pack("f", key),
    }

    def rotate(values, position):
        result = [0.0] * rope
        for pair in range(rope // 2):
            a = 2 * pair if adjacent else pair
            b = a + 1 if adjacent else pair + rope // 2
            angle = position * base ** (-2 * pair / rope)
            c, si = math.cos(angle), math.sin(angle)
            result[a] = values[a] * c - values[b] * si
            result[b] = values[b] * c + values[a] * si
        return result

    for row in range(count):
        offset = row * width
        latent = k_source[offset : offset + rank]
        rms = math.sqrt(math.fsum(x * x for x in latent) / rank + epsilon)
        key[offset : offset + rank] = [x * g / rms for x, g in zip(latent, gamma)]
        key[offset + rank : offset + width] = rotate(
            k_source[offset + rank : offset + width], start + row
        )
        for head in range(heads):
            src = (row * heads + head) * (nope + rope) + nope
            dst = (row * heads + head) * width + rank
            query[dst : dst + rope] = rotate(q_source[src : src + rope], start + row)
    seed(out, name + ".init", before)
    seed(
        out,
        name + ".expected",
        {**before, "query": pack("f", query), "key": pack("f", key)},
    )
    launch = ", ".join(f"%{key}: buffer" for key in before)
    out.add(f"command.def @{name}.actual() launch({launch}) {{")
    consts(
        out,
        rows=rows,
        heads=heads,
        planes=heads + 1,
        rank=rank,
        nope=nope,
        rope=rope,
        capacity=64,
    )
    mode = "true" if adjacent else "false"
    out.add(
        f"  %adjacent = scalar.constant {mode} : i1\n"
        "  %yarn = scalar.constant false : i1\n"
        "  %control_origin = index.constant 8 : offset\n"
        "  %zero = scalar.constant 0.0 : f32\n"
        "  %one = scalar.constant 1.0 : f32\n"
        f"  %eps = scalar.constant {epsilon} : f32\n"
        f"  %step = scalar.constant {-2 * math.log(base) / rope} : f32\n"
        "  kernel.launch @llm.attention.prepare_latent_qk[%rows, %planes](%rows, %heads, %rank, %nope, %rope, %capacity, %control_origin, %eps, %step, %one, %yarn, %adjacent, %zero, %zero, %one, %epoch, %q_source, %k_source, %gamma, %query, %key) : [index, index](index, index, index, index, index, index, offset, f32, f32, f32, i1, i1, f32, f32, f32, buffer, buffer, buffer, buffer, buffer, buffer)\n"
        "  command.return\n}"
    )
    out.scenario(
        name,
        [
            (
                key,
                len(value) // 4,
                "i32" if key == "epoch" else "f32",
                -977 if key == "epoch" else -977.0,
            )
            for key, value in before.items()
        ],
        {"query", "key"},
        approx={"query": (2e-6, 2e-5), "key": (2e-6, 2e-5)},
    )


def grouped_routing(out, name, experts, floor_case):
    rows, width, top, groups, used = 2, 512, 8, 8, 4
    group_width = experts // groups
    # Exactly representable inputs. Correction bias ranks different groups,
    # while the selected weights use the original sigmoid probabilities.
    router, bias, probabilities = [], [], []
    for e in range(experts):
        logit = ((11 * e + e // 7) % 31 - 15) / 8
        if floor_case:
            logit -= 18
        correction = ((17 * e + e // 9) % 97 - 48) / 128
        router.extend([logit, 0.25] + [0.0] * (width - 2))
        bias.append(correction)
        probabilities.append(1 / (1 + math.exp(-(logit + 0.125))))

    # Ranking and group sums round to F32 before the stable ID tie-break.
    # The floor witness includes a true F32 tie with unequal raw probabilities.
    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    probabilities = [f32(value) for value in probabilities]
    scores = [f32(p + b) for p, b in zip(probabilities, bias)]
    group_scores = [
        f32(
            sum(
                sorted(scores[g * group_width : (g + 1) * group_width], reverse=True)[
                    :2
                ]
            )
        )
        for g in range(groups)
    ]
    winning_groups = sorted(range(groups), key=lambda g: (-group_scores[g], g))[:used]
    eligible = [e for e in range(experts) if e // group_width in winning_groups]
    selected = sorted(eligible, key=lambda e: (-scores[e], e))[:top]
    denominator = max(sum(probabilities[e] for e in selected), 2**-14)
    weights = [2.5 * probabilities[e] / denominator for e in selected]
    before = {
        "input": pack("f", ([1.0, 0.5] + [0.0] * (width - 2)) * rows),
        "router": pack("f", router),
        "count": pack("i", [1, -37, -39]),
        "bias": pack("f", bias),
        "ids": pack("i", [-91] * (top * rows)),
        "weights": pack("f", [math.nan] * (top * rows)),
    }
    seed(out, name + ".init", before)
    seed(
        out,
        name + ".expected",
        {
            **before,
            "ids": pack("i", selected + [0] * top),
            "weights": pack("f", weights + [0.0] * top),
        },
    )
    launch = ", ".join(f"%{key}: buffer" for key in before)
    out.add(f"command.def @{name}.actual() launch({launch}) {{")
    consts(
        out,
        rows=rows,
        experts=experts,
        width=width,
        top=top,
        groups=groups,
        used=used,
        normalization=0,
    )
    kernel = "probability_topk_wide" if experts > 256 else "probability_topk_policy"
    out.add(
        "  %scale = scalar.constant 2.5 : f32\n"
        "  %biased = scalar.constant true : i1\n"
        "  %softmax = scalar.constant false : i1\n"
        f"  kernel.launch @llm.routing.{kernel}[%rows](%rows, %experts, %width, %top, %scale, %biased, %softmax, %normalization, %groups, %used, %input, %router, %count, %bias, %ids, %weights) : [index](index, index, index, index, f32, i1, i1, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n"
        "  command.return\n}"
    )
    out.scenario(
        name,
        [
            (
                key,
                len(value) // 4,
                "i32" if key in {"ids", "count"} else "f32",
                -997 if key in {"ids", "count"} else -997.0,
            )
            for key, value in before.items()
        ],
        {"ids", "weights"},
        approx={"weights": (5e-7, 2e-5)},
    )


def main():
    out = load(sys.argv[1]).Emit()
    out.add(
        "template.decl @llm.attention.latent_prefix(%rows:index,%heads:index,%width:index,%prefix:index,%capacity:index,%pool:index,%ko:offset,%co:offset,%mo:offset,%scale:f32,%control:buffer,%map:buffer,%query:buffer,%key:buffer,%cache:buffer,%output:buffer)"
    )
    if len(sys.argv) == 5:
        if sys.argv[-2] == "prefill":
            for width, prefix in ((64, 32), (128, 64), (576, 512)):
                attention(
                    out,
                    f"portable_mla_prefill_{width}",
                    width,
                    prefix,
                    17,
                    16,
                    61,
                    True,
                    capacity=79,
                )
        elif sys.argv[-2] == "decode":
            for visible in (64, 512, 2048, 8192):
                attention(
                    out,
                    f"portable_mla_decode_{visible}",
                    576,
                    512,
                    1,
                    1,
                    visible - 1,
                    True,
                    capacity=visible,
                )
        else:
            raise ValueError(sys.argv[-2])
        Path(sys.argv[-1]).write_text("".join(out.lines))
        return
    out.add(
        "template.decl @llm.projection.per_head(%rows:index,%heads:index,%k:index,%n:index,%istride:index,%ostride:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)"
    )
    out.add(
        "template.decl @llm.attention.gated_latent_prefix(%rows:index,%heads:index,%width:index,%prefix:index,%value:index,%tag:index,%bytes:index,%capacity:index,%pool:index,%ko:offset,%co:offset,%mo:offset,%scale:f32,%control:buffer,%map:buffer,%query:buffer,%key:buffer,%cache:buffer,%gate:buffer,%weight:view<[%bytes]xi8>,%output:buffer)"
    )
    attention(out, "mla_gated_prefill", 96, 48, 3, 2, 0, False, gated=True)
    attention(out, "mla_gated_decode", 576, 512, 1, 1, 64, True, gated=True)
    attention(out, "mla_gated_continuation", 96, 48, 4, 4, 68, True, gated=True)
    attention(out, "mla_gated_invalid", 96, 48, 2, 2, -1, False, gated=True)
    attention(out, "mla_prefill", 576, 512, 3, 2, 0, False)
    attention(out, "mla_decode", 576, 512, 1, 1, 64, True)
    attention(out, "mla_continuation", 96, 47, 3, 3, 63, True)
    attention(out, "mla_invalid_descriptor", 96, 48, 2, 3, -1, False)
    projection(out, "mla_kb_q8", 192, 512, 8, 1)
    projection(out, "mla_vb_q8", 512, 256, 8, 2)
    projection(out, "mla_q8_row_tile_tail", 128, 19, 8, 5, rows=7)
    projection(out, "mla_per_head_q4k", 256, 19, 12, 2)
    projection(out, "mla_per_head_f32", 64, 13, 0, 0)
    projection(out, "mla_per_head_f32_active", 64, 13, 0, 2)
    projection(out, "mla_per_head_iq2_xs", 512, 13, 17, 1)
    projection(out, "mla_per_head_iq4_nl", 128, 13, 20, 2)
    for kernel in ("probability_topk_policy", "probability_topk_wide"):
        out.add(
            f"kernel.decl @llm.routing.{kernel}(%tokens: index) launch("
            "%tokens_arg: index, %experts: index, %width: index, %top: index, %scale: f32, "
            "%biased: i1, %softmax: i1, %normalization: index, %groups: index, %selected: index, "
            "%input: buffer, %router: buffer, %count: buffer, %bias: buffer, %ids: buffer, %weights: buffer)"
        )
    out.add(
        "kernel.decl @llm.attention.prepare_latent_qk(%rows: index, %planes: index) "
        "launch(%rows_arg: index, %heads: index, %rank: index, %nope: index, %rope: index, "
        "%capacity: index, %control_origin: offset, %epsilon: f32, %step: f32, %factor: f32, "
        "%yarn: i1, %adjacent: i1, %low: f32, %high: f32, %amplitude: f32, "
        "%epoch: buffer, %query_input: buffer, %key_input: buffer, %gamma: buffer, %query: buffer, %key: buffer)"
    )
    prepare_rope(out, "mla_prepare_adjacent", True)
    prepare_rope(out, "mla_prepare_split_half", False)
    grouped_routing(out, "grouped_sigmoid_128", 128, False)
    grouped_routing(out, "grouped_sigmoid_512_floor", 512, True)
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
