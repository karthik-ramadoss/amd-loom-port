#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent reference for full-head rotary preparation and mapped F16 stores."""

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys


@dataclass(frozen=True)
class Case:
    name: str
    head: int
    mode: int
    rows: int
    epoch_count: int
    count: int
    base: int
    tied_values: bool = False
    paged: bool = True
    paired: bool = False
    frequency_factor: float = 32.0


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def rms(row):
    inverse = 1 / math.sqrt(sum(value * value for value in row) / len(row) + 1e-5)
    return [f32(value * inverse) for value in row]


def rotate(row, position, mode, step, query, factor):
    h = len(row)
    half = h // 2
    rotated_pairs = half // 2 if mode == 4 else half
    output = []
    for lane, value in enumerate(row):
        pair = lane // 2 if mode == 3 else lane % half
        upper = lane % 2 != 0 if mode == 3 else lane >= half
        if pair >= rotated_pairs:
            output.append(value)
            continue
        other = row[lane ^ 1] if mode == 3 else row[(lane + half) % h]
        frequency = math.exp(pair * step)
        amplitude = 1.0
        if mode in (2, 3):
            ramp = max(0, min(1, (pair - 8) / 10))
            frequency *= 1 - ramp * (1 - 1 / 32)
            amplitude = 1.125
        phase = position * frequency
        if mode == 12:
            phase /= factor
        result = value * math.cos(phase) + (1 if upper else -1) * other * math.sin(
            phase
        )
        if mode == 3 and query:
            amplitude *= 1 + math.log(position // 32 + 1) * 0.25
        output.append(f32(amplitude * result))
    return output


def projection(size, width, active, salt):
    return [
        (
            f32(((i * (3 + salt) + (i // width) * 17) % 71 - 35) / 32 + salt / 16)
            if i < width * active
            else math.nan
        )
        for i in range(size)
    ]


def parameter(width, mode, salt):
    return [
        f32(((i * (3 + salt)) % 19 - 9) / 32 + (1 if mode else 0)) for i in range(width)
    ]


def normalized(raw, weights, mode, head, h):
    if mode == 0:
        return [f32(value + weights[head * h + lane]) for lane, value in enumerate(raw)]
    if mode == 3:
        return raw
    return [f32(value * weight) for value, weight in zip(rms(raw), weights)]


def prepare(raw, weights, mode, head, position, step, query, factor):
    if mode == 9:
        rotated = rotate(raw, position, mode, step, query, factor)
        return normalized(rotated, weights, mode, head, len(raw))
    return rotate(
        normalized(raw, weights, mode, head, len(raw)),
        position,
        mode,
        step,
        query,
        factor,
    )


def write_reference(name, args, contents, output=False):
    op = "reference" if output else "init"
    lines = [
        f"func.def @{name}.{op}("
        + ", ".join(f"%{arg}: buffer" for arg in args)
        + ") {",
        "  %origin = index.constant 0 : offset",
        "  %zero = index.constant 0 : index",
        "  %one = index.constant 1 : index",
    ]
    constants = []
    for arg, values, fmt, start in contents:
        width = struct.calcsize(fmt)
        kind = {"f": "f32", "e": "f16", "i": "i32"}[fmt]
        blob = b"".join(struct.pack("<" + fmt, v) for v in values).hex()
        label = f"{arg}_{start}"
        tensor = f"view<{len(values)}x{kind}>"
        constants.append(f'global.rodata.def @{name}.{op}.{label} = bytes("{blob}")')
        lines.extend(
            [
                f"  %{label}_offset = index.constant {start * width} : offset",
                f"  %{label}_n = index.constant {len(values)} : index",
                f"  %{label}_bank = global.load @{name}.{op}.{label} : buffer",
                f"  %{label}_src = buffer.view %{label}_bank[%origin] : buffer -> {tensor}",
                f"  %{label}_dst = buffer.view %{arg}[%{label}_offset] : buffer -> {tensor}",
                f"  scf.for %i = [%zero to %{label}_n step %one] {{",
                f"    %value = view.load %{label}_src[%i] : {tensor} -> {kind}",
                f"    view.store %value, %{label}_dst[%i] : {kind}, {tensor}",
                "  }",
            ]
        )
    return "\n".join([*constants, *lines, "  func.return", "}"])


def emit_case(case):
    h, rows, mode = case.head, case.rows, case.mode
    qh, kh, capacity = 3, 2, 128
    pool = 128 if case.paged else 0
    physical_capacity = pool or capacity
    qw, kw = qh * h, kh * h
    # The second physical page precedes the first. The two planes have guard
    # bytes and each physical row has trailing padding beyond its live heads.
    stride = kw + (16 if mode == 4 else 0)
    key_origin = 16
    value_origin = key_origin + physical_capacity * stride + 16
    arena = value_origin + physical_capacity * stride + 16
    step = f32(-2 * math.log(10000.0) / h)
    active = (
        min(rows, case.epoch_count, capacity - case.base)
        if 0 < case.epoch_count
        and (mode == 12 or case.epoch_count <= rows)
        and 0 <= case.base < capacity
        else 0
    )
    q = projection(rows * qw, qw, active, 1)
    k = projection(rows * kw, kw, active, 2)
    v = k if case.tied_values else projection(rows * kw, kw, active, 3)
    qp = parameter(qw if mode == 0 else h, mode, 1)
    kp = parameter(kw if mode == 0 else h, mode, 2)
    vp = parameter(kw, 0, 3)
    inputs = [
        ("count", [case.count, -99, 777], "i", 0),
        ("epoch", [17, -17, 31, case.epoch_count, case.base, 0, 0, 0, -33], "i", 0),
        ("map", [64, -1, 1, 0, 77] if case.paged else [-1] * 5, "i", 0),
        ("q", q, "f", 0),
        ("k", k, "f", 0),
        ("v", v, "f", 0),
        ("qp", qp, "f", 0),
        ("kp", kp, "f", 0),
        ("vp", vp, "f", 0),
    ]
    q_expected = [47.0 if mode == 12 else 0.0] * (rows * qw)
    stores = []
    for row in range(active):
        position = case.base + row
        physical = (1 - position // 64) * 64 + position % 64 if case.paged else position
        key, value = [], []
        for head in range(qh):
            start = row * qw + head * h
            q_expected[start : start + h] = prepare(
                q[start : start + h],
                qp,
                mode,
                head,
                position,
                step,
                True,
                case.frequency_factor,
            )
        for head in range(kh):
            start = row * kw + head * h
            key += prepare(
                k[start : start + h],
                kp,
                mode,
                head,
                position,
                step,
                False,
                case.frequency_factor,
            )
            values = v[start : start + h]
            if mode == 0 and 0 < case.count <= rows and row < case.count:
                values = normalized(values, vp, mode, head, h)
            elif mode == 4:
                values = rms(values)
            value += values
        stores.extend(
            [
                ("cache", key, "e", key_origin + physical * stride),
                ("cache", value, "e", value_origin + physical * stride),
            ]
        )
    name = f"qk_rope_store.{case.name}"
    args = [key for key, _, _, _ in inputs]
    sig = ", ".join(f"%{arg}: buffer" for arg in [*args, "query", "cache"])
    lines = [
        write_reference(name, args, inputs),
        write_reference(
            name,
            [*args, "query", "cache"],
            [("query", q_expected, "f", 0), *stores],
            output=True,
        ),
        f"command.def @{name}.actual() launch({sig}) {{",
    ]
    for key, value in (
        ("rows", rows),
        ("qh", qh),
        ("kh", kh),
        ("mode", mode),
        ("capacity", capacity),
        ("pool", pool),
        ("pairs", h // 4),
        ("original", 32),
    ):
        lines.append(f"  %{key} = index.constant {value} : index")
    for key, value in (
        ("stride", stride * 2),
        ("ko", key_origin * 2),
        ("vo", value_origin * 2),
        ("co", 12),
        ("mo", 8),
    ):
        lines.append(f"  %{key} = index.constant {value} : offset")
    for key, value in (
        ("step", step),
        ("epsilon", 1e-5),
        ("factor", case.frequency_factor),
        ("low", 8.0),
        ("high", 18.0),
        ("amplitude", 1.125),
        ("scale", 0.25),
    ):
        lines.append(f"  %{key} = scalar.constant {value!r} : f32")
    v_arg = "%k" if case.tied_values else "%v"
    if case.paired:
        launch = (
            "  kernel.launch @llm.attention.qk_rope_store_plain_pair_h128[%rows, %qh, %kh]"
            "(%qh, %kh, %capacity, %pool, %step, %epsilon, %stride, %ko, %vo, %co, %mo, "
            "%epoch, %map, %q, %k, %v, %qp, %kp, %query, %cache) : "
            "[index, index, index](index, index, index, index, f32, f32, offset, offset, "
            "offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
        )
    else:
        launch = f"  kernel.launch @llm.attention.qk_rope_store_h{h}[%rows, %qh, %kh, %mode](%mode, %qh, %kh, %capacity, %pool, %pairs, %step, %epsilon, %factor, %low, %high, %amplitude, %original, %scale, %stride, %ko, %vo, %co, %mo, %count, %epoch, %map, %q, %k, {v_arg}, %qp, %kp, %vp, %query, %cache) : [index, index, index, index](index, index, index, index, index, index, f32, f32, f32, f32, f32, f32, index, f32, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
    lines.extend(
        [
            launch,
            "  command.return",
            "}",
            f"check.scenario @{name} {{",
            "  check.trial[1](%trial: index, %entropy: check.entropy) {",
        ]
    )
    types = {
        key: f"tensor<{len(values)}x{'i32' if fmt == 'i' else 'f32'}>"
        for key, values, fmt, _ in inputs
    }
    types.update(query=f"tensor<{rows * qw}xf32>", cache=f"tensor<{arena}xf16>")
    for key, ty in types.items():
        poison = (
            47.0 if key in ("query", "cache") else (0 if ty.endswith("i32>") else 0.0)
        )
        lines.append(f"    %{key} = check.generate.fill value({poison}) : {ty}")
    lines.append(
        f"    check.generate<@{name}.init>("
        + ", ".join("%" + k for k in args)
        + ") : ("
        + ", ".join(types[k] for k in args)
        + ") -> ()"
    )
    guard_views = []
    end = 0
    for start in sorted([start for _, _, _, start in stores] + [arena]):
        if end < start:
            guard_views.append(("cache", end * 2, f"tensor<{start - end}xf16>"))
        end = start + kw
    if active < rows:
        guard_views.append(
            ("query", active * qw * 4, f"tensor<{(rows - active) * qw}xf32>")
        )
    for i, (owner, offset, ty) in enumerate(guard_views):
        lines.append(
            f"    %guard{i} = check.tensor.view %{owner} offset({offset}) : {types[owner]} -> {ty}"
        )
    lines.append(
        f"    check.compare<@{name}.actual, @{name}.reference>("
        + ", ".join("%" + key for key in types)
        + ") : ("
        + ", ".join(types.values())
        + ") -> () {"
    )
    for i, (_, _, ty) in enumerate(guard_views):
        lines.append(
            f"      check.expect.bitwise actual(%guard{i}) expected(%guard{i}) : {ty}"
        )
    for key, ty in types.items():
        if key in ("query", "cache"):
            atol = 0.0001 if key == "query" else 0.002
            lines.append(
                f"      check.expect.approximate actual(%{key}) expected(%{key}) atol({atol}) rtol(0.0001) nan(same) : {ty}, {ty}"
            )
        else:
            lines.append(
                f"      check.expect.bitwise actual(%{key}) expected(%{key}) : {ty}"
            )
    return "\n".join([*lines, "    }", "  }", "  check.return", "}"])


def main():
    output = Path(sys.argv[1])
    launch = (
        "%mode: index, %qh: index, %kh: index, %capacity: index, %pool: index, "
        "%pairs: index, %step: f32, %epsilon: f32, %factor: f32, %low: f32, "
        "%high: f32, %amplitude: f32, %original: index, %scale: f32, "
        "%stride: offset, %ko: offset, %vo: offset, %co: offset, %mo: offset, "
        "%count: buffer, %epoch: buffer, %map: buffer, %q: buffer, %k: buffer, "
        "%v: buffer, %qp: buffer, %kp: buffer, %vp: buffer, %query: buffer, %cache: buffer"
    )
    declarations = [
        f"kernel.decl @llm.attention.qk_rope_store_h{h}(%C: index, %QH: index, "
        f"%KH: index, %policy: index) launch({launch})"
        for h in (64, 128, 256, 512)
    ]
    declarations.append(
        "kernel.decl @llm.attention.qk_rope_store_plain_pair_h128(%rows: index, "
        "%qh: index, %kh: index) launch(%query_heads: index, %key_heads: index, "
        "%capacity: index, %pool: index, %step: f32, %epsilon: f32, %stride: offset, "
        "%ko: offset, %vo: offset, %co: offset, %mo: offset, %epoch: buffer, "
        "%map: buffer, %q: buffer, %k: buffer, %v: buffer, %qp: buffer, %kp: buffer, "
        "%query: buffer, %cache: buffer)"
    )
    cases = [
        Case("bias_h64_single", 64, 0, 1, 1, 1, 0),
        Case("bias_h64_identity", 64, 0, 1, 1, 1, 65, paged=False),
        Case("bias_h64_page_and_count", 64, 0, 3, 2, 1, 63),
        Case("bias_h128_invalid_count", 128, 0, 3, 2, 4, 63),
        Case("bias_h128_invalid_epoch", 128, 0, 3, -1, 2, 63),
        Case("bias_h128_truncated_epoch", 128, 0, 3, 2, 2, 127),
        Case("plain_h128_distinct", 128, 1, 3, 2, 2, 63),
        Case("plain_h128_paired", 128, 1, 3, 2, 2, 63, paired=True),
        Case("neox_post_norm_h128", 128, 9, 3, 2, 2, 63),
        Case("yarn_h128", 128, 2, 3, 2, 2, 63),
        Case("adjacent_h128", 128, 3, 3, 2, 2, 63),
        Case("factored_h256_global", 256, 12, 1, 1, 1, 65),
        Case("factored_h256_local_clamped", 256, 12, 1, 3, 3, 63, frequency_factor=1.0),
        Case("factored_h256_empty", 256, 12, 1, 0, 0, 65),
        Case("padded_h256_partial", 256, 4, 3, 2, 2, 63),
        Case("padded_h512_partial_tied", 512, 4, 3, 2, 2, 63, tied_values=True),
    ]
    output.write_text(
        "\n\n".join(declarations + [emit_case(case) for case in cases]) + "\n"
    )


if __name__ == "__main__":
    main()
