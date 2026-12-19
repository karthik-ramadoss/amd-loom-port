# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Emit portable attention and RoPE cases with independent F64 references."""

import math
import struct
import sys
from pathlib import Path


def pack(kind, values):
    return struct.pack(f"<{len(values)}{kind}", *values)


def constants(**values):
    return "\n".join(
        f"  %{key} = index.constant {value} : index" for key, value in values.items()
    )


def offsets(**values):
    return "\n".join(
        f"  %{key} = index.constant {value} : offset" for key, value in values.items()
    )


def fixture(name, inputs, outputs, command, *, checks=True):
    # Each output has an owned payload and padding. A comparison entry
    # specifies a contiguous written/untouched region of the payload.
    sizes = {"i32": 4, "f32": 4, "f16": 2}
    shapes = {
        key: f"tensor<{count}x{kind}>" for key, (count, kind, _) in inputs.items()
    }
    shapes.update(
        {
            key: f"tensor<{len(values)}x{kind}>"
            for key, (kind, values, _) in outputs.items()
        }
    )
    args = ", ".join(f"%{key}: buffer" for key in shapes)
    operands = ", ".join(f"%{key}" for key in shapes)
    types = ", ".join(shapes.values())
    launch = f"command.def public @{name}() launch({args}) {{\n{command}\n  command.return\n}}"
    if not checks:
        return launch + "\n"

    def copy(suffix, blobs):
        declarations, code = [], ["  %zero = index.constant 0 : offset"]
        for key, data in blobs.items():
            symbol = f"{name}.{suffix}.{key}"
            declarations.append(
                f'global.rodata.def @{symbol} = align(16) bytes("{data.hex()}")'
            )
            code.extend(
                [
                    f"  %{key}_data = global.load @{symbol} : buffer",
                    f"  %{key}_bytes = index.constant {len(data)} : offset",
                    f"  buffer.copy %{key}_data[%zero], %{key}[%zero], %{key}_bytes",
                ]
            )
        return (
            "\n".join(declarations)
            + f"\nfunc.def @{name}.{suffix}({args}) {{\n"
            + "\n".join(code)
            + "\n  func.return\n}"
        )

    init = copy("init", {key: entry[2] for key, entry in inputs.items()})
    expected = copy(
        "expected",
        {
            key: pack({"f16": "e", "f32": "f"}[kind], values)
            for key, (kind, values, _) in outputs.items()
        },
    )
    generate = [
        f'    %{key} = check.generate.fill value({0 if kind in ("i8", "i32") else 0.0}) : {shapes[key]}'
        for key, (_, kind, _) in inputs.items()
    ]
    checks = []
    for key, (kind, values, segments) in outputs.items():
        size = sizes[kind]
        guard = 16 // size
        owner = f"tensor<{len(values) + 2 * guard}x{kind}>"
        generate.append(
            f"    %{key}_owner = check.generate.fill value(-71.0) : {owner}"
        )
        generate.append(
            f"    %{key} = check.tensor.view %{key}_owner offset(16) : {owner} -> {shapes[key]}"
        )
        for index, (begin, count, tolerance) in enumerate(
            [(-guard, guard, None), *segments, (len(values), guard, None)]
        ):
            if not count:
                continue
            view = f"{key}_part{index}"
            typ = f"tensor<{count}x{kind}>"
            generate.append(
                f"    %{view} = check.tensor.view %{key}_owner offset({16 + begin * size}) : {owner} -> {typ}"
            )
            expectation = "bitwise"
            options = ""
            if tolerance is not None:
                expectation = "approximate"
                typ = f"{typ}, {typ}"
                options = f" atol({tolerance:.8f}) rtol({tolerance:.8f}) nan(same)"
            checks.append(
                f"      check.expect.{expectation} actual(%{view}) expected(%{view}){options} : {typ}"
            )

    return f"""{init}
{expected}
{launch}
check.scenario @{name}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{chr(10).join(generate)}
    check.generate<@{name}.init>({operands}) : ({types}) -> ()
    check.compare<@{name}, @{name}.expected>({operands}) : ({types}) -> () {{
{chr(10).join(checks)}
    }}
  }}
  check.return
}}
"""


def attention(h, decode, qwen=False, reference=None, split=False, gate_kind=None):
    rows, active = (1, 1) if decode else (3, 2)
    qh, kh = (8, 2) if qwen else (4, 2) if h < 256 else (2, 1)
    if reference:
        qh, kh = {"llama": (6, 6), "gemma": (4, 1), "qwen3": (32, 8)}[reference]
    pool, capacity, base = (128, 67, 64) if decode else (0, 7, 2)
    physical = pool or capacity
    mapping = [1, 0] if pool else [0]
    if split:
        capacity, pool, base = 145, 192, 128
        physical, mapping = pool, [2, 1, 0]
    window, cap = (3, 0.65) if decode else (0, 0.0)
    if not decode and h >= 256:
        window, cap = 2, 0.65 if h == 512 else 0.0
    elif decode and h == 48:
        window, cap = 0, 0.0
    if gate_kind:
        cap = 0.0
    if qwen:
        # Match the configured Qwen span ABI. The resident table has its page
        # map after 64 32-byte records. The kernel sees one active span.
        capacity, pool = 67, 128
        base, mapping = 64, [1, 0]
        physical = pool
        window, cap = 0, 0.0
    qw, kv = qh * h, kh * h
    query = [((i * 13 + i // h * 7) % 29 - 14) / 16 for i in range(rows * qw)]
    keys = [((i * 17 + i // kv * 11) % 37 - 18) / 16 for i in range(physical * kv)]
    values = [((i * 7 + i // kv * 3) % 41 - 20) / 32 for i in range(physical * kv)]
    scale = 1 / math.sqrt(h)
    gate = [(1 + (i * 11) % 13) / 16 for i in range(len(query))]
    if gate_kind == 1:
        gate = [(i - 3) / 4 for i in range(rows * qh)]
    output = []
    for row in range(active):
        position = base + row
        begin = max(0, position + 1 - window) if window else 0
        physical_rows = [
            mapping[t // 64] * 64 + t % 64 if pool else t
            for t in range(begin, position + 1)
        ]
        for head in range(qh):
            q_at = row * qw + head * h
            start = head // (qh // kh) * h
            logits = [
                scale
                * math.fsum(
                    query[q_at + j] * keys[t * kv + start + j] for j in range(h)
                )
                for t in physical_rows
            ]
            if cap:
                logits = [cap * math.tanh(score / cap) for score in logits]
            maximum = max(logits)
            probabilities = [math.exp(score - maximum) for score in logits]
            denominator = math.fsum(probabilities)
            output.extend(
                math.fsum(
                    p * values[t * kv + start + j]
                    for p, t in zip(probabilities, physical_rows, strict=True)
                )
                / denominator
                * (
                    math.log1p(math.exp(gate[row * qh + head]))
                    if gate_kind == 1
                    else gate[q_at + j] if qwen or gate_kind == 2 else 1.0
                )
                for j in range(h)
            )
    phase = "decode" if decode else "prefill"
    name = f"portable.{phase}_h{h}" + ("_split" if split else "")
    inputs = {
        "control": (2, "i32", pack("i", [active, base])),
        "map": (len(mapping), "i32", pack("i", mapping)),
        "query": (len(query), "f32", pack("f", query)),
        "cache": (len(keys) + len(values), "f16", pack("e", keys + values)),
    }
    expected = {
        "out": (
            "f32",
            output + [0.0] * ((rows - active) * qw),
            [
                (0, len(output), 0.00005),
                (len(output), (rows - active) * qw, None),
            ],
        ),
    }
    setup = f"""{constants(H=h, C=rows, QH=qh, KH=kh, capacity=capacity, window=window, pool=pool, layer=0, layers=1)}
{offsets(zero=0, stride=2 * kv, vo=2 * len(keys))}
  %scale = scalar.constant {scale:.17g} : f32
  %cap = scalar.constant {cap} : f32
  %strict = scalar.constant true : i1
  %no = scalar.constant false : i1"""
    if qwen:
        name = f"portable.qwen_{phase}"
        metadata = [0] * 512 + mapping
        inputs["control"] = (
            8,
            "i32",
            pack("i", [active, 1, 0, active, base, 0, 0, -1]),
        )
        del inputs["map"]
        inputs["metadata"] = (len(metadata), "i32", pack("i", metadata))
        inputs["gate"] = (len(gate), "f32", pack("f", gate))
        invocation = """  template.apply<@llm.attention.qwen_evaluate>(%no, %C, %layers, %zero, %control, %metadata, %query, %gate, %cache, %out) : (i1, index, index, offset, buffer, buffer, buffer, buffer, buffer, buffer)"""
    elif gate_kind:
        name += f"_gate{gate_kind}"
        inputs["gate"] = (len(gate), "f32", pack("f", gate))
        setup += "\n" + constants(kind=gate_kind)
        invocation = """  template.apply<@llm.attention.decode_gated_rows>(%kind, %H, %C, %QH, %KH, %layer, %layers, %capacity, %window, %pool, %scale, %zero, %zero, %zero, %control, %map, %query, %gate, %cache, %out) : (index, index, index, index, index, index, index, index, index, index, f32, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)"""
    elif reference == "llama":
        invocation = """  template.apply<@loom_port.llama.attend_legacy_rows>(%layer, %layer, %C, %zero, %zero, %zero, %control, %map, %query, %cache, %out) : (index, index, index, offset, offset, offset, buffer, buffer, buffer, buffer, buffer)"""
    elif h == 48 or reference == "qwen3" or not decode and h in (64, 128):
        invocation = """  template.apply<@llm.attention.decode_native_or_scalar>(%H, %C, %QH, %KH, %layer, %layers, %capacity, %pool, %scale, %zero, %zero, %zero, %control, %map, %query, %cache, %out) : (index, index, index, index, index, index, index, index, f32, offset, offset, offset, buffer, buffer, buffer, buffer, buffer)"""
    elif reference == "gemma" or not decode and h == 256:
        invocation = """  template.apply<@llm.attention.attend_h256>(%C, %QH, %KH, %capacity, %window, %scale, %pool, %stride, %zero, %vo, %zero, %zero, %zero, %zero, %control, %map, %query, %cache, %out, %strict, %no, %zero, %query) : (index, index, index, index, index, f32, index, offset, offset, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, i1, i1, offset, buffer)"""
    else:
        invocation = """  template.apply<@llm.portable.attention.evaluate>(%H, %C, %QH, %KH, %capacity, %window, %pool, %scale, %cap, %stride, %zero, %vo, %zero, %zero, %zero, %zero, %control, %map, %query, %cache, %out, %strict, %no, %zero, %query) : (index, index, index, index, index, index, index, f32, f32, offset, offset, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, i1, i1, offset, buffer)"""
    if reference:
        name = f"portable.reference_{reference}_{phase}"
    return fixture(
        name, inputs, expected, setup + "\n" + invocation, checks=reference is None
    )


def rope(interleaved, reference=None):
    h, rows, qh, kh, pool = 128, 2, 2, 1, 128
    base, capacity = 64, 67
    pairs = 24 if interleaved else h // 2
    if reference:
        h, qh, kh, pairs = {
            "llama": (48, 6, 6, 24),
            "gemma": (256, 4, 1, 128),
            "qwen35": (256, 8, 2, 32),
        }[reference]
    mapping = [1, 0]
    qw, kv = qh * h, kh * h
    epsilon = 1e-5
    step = -0.125
    frequency = (
        [math.exp(pair * step) for pair in range(pairs)]
        if interleaved
        else [2 ** (-pair / 16) if pair % 9 else 0.0 for pair in range(pairs)]
    )
    frequency = struct.unpack(f"<{pairs}f", pack("f", frequency))
    q = [((i * 13 + i // h * 3) % 29 - 14) / 16 for i in range(rows * qw)]
    k = [((i * 11) % 31 - 15) / 16 for i in range(rows * kv)]
    v = [((i * 7) % 41 - 20) / 32 for i in range(rows * kv)]
    qg = [0.75 + (i % 7) / 16 for i in range(h)]
    kg = [1.25 - (i % 7) / 16 for i in range(h)]

    def rotated(values, gamma):
        gain = 1 / math.sqrt(math.fsum(x * x for x in values) / h + epsilon)
        result = [x * gain * g for x, g in zip(values, gamma, strict=True)]
        for pair, rate in enumerate(frequency):
            low, high = (
                (2 * pair, 2 * pair + 1) if interleaved else (pair, pair + pairs)
            )
            sine, cosine = math.sin(base * rate), math.cos(base * rate)
            a, b = result[low], result[high]
            result[low] = a * cosine - b * sine
            result[high] = b * cosine + a * sine
        return result

    q_out = [x for head in range(qh) for x in rotated(q[head * h : (head + 1) * h], qg)]
    k_out = rotated(k[:h], kg)
    # The reversed table maps logical token 64 to physical row zero.
    plane = pool * kv
    untouched = [-71.0] * (plane - kv)
    sample_name = (
        f"portable.reference_{reference}_rope"
        if reference
        else "portable.rope_adjacent" if interleaved else "portable.rope_neox"
    )
    inputs = {
        "control": (2, "i32", pack("i", [1, base])),
        "map": (2, "i32", pack("i", mapping)),
    }
    for key, values in {
        "q": q,
        "k": k,
        "v": v,
        "qg": qg,
        "kg": kg,
        "frequency": frequency,
    }.items():
        inputs[key] = (len(values), "f32", pack("f", values))
    return fixture(
        sample_name,
        inputs,
        {
            "query": ("f32", q_out + [0.0] * qw, [(0, qw, 0.00004), (qw, qw, None)]),
            "cache": (
                "f16",
                k_out + untouched + v[:kv] + untouched,
                [
                    (0, kv, 0.001),
                    (kv, plane - kv, None),
                    (plane, kv, None),
                    (plane + kv, plane - kv, None),
                ],
            ),
        },
        f"""{constants(H=h, C=rows, QH=qh, KH=kh, capacity=capacity, pool=pool, pairs=pairs)}
{offsets(zero=0, stride=2 * kv, vo=2 * plane)}
  %interleaved = scalar.constant {str(interleaved).lower()} : i1
  %normalize = scalar.constant true : i1
  %use_table = scalar.constant {str(not interleaved).lower()} : i1
  %step = scalar.constant {step} : f32
  %epsilon = scalar.constant {epsilon:.9e} : f32
  kernel.launch @llm.portable.rope.publish[%C, %QH, %KH](%H, %C, %QH, %KH, %capacity, %pool, %pairs, %interleaved, %normalize, %epsilon, %use_table, %step, %stride, %zero, %vo, %zero, %zero, %zero, %control, %map, %q, %k, %v, %qg, %kg, %frequency, %query, %cache) : [index, index, index](index, index, index, index, index, index, index, i1, i1, f32, i1, f32, offset, offset, offset, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)""",
        checks=reference is None,
    )


if __name__ == "__main__":
    declarations = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

config.def @loom_port.model.head_size = 256 : index
config.def @loom_port.model.query_heads = 8 : index
config.def @loom_port.model.kv_heads = 2 : index
config.def @loom_port.model.query_size = 2048 : index
config.def @loom_port.model.attention_scale = 0.0625 : f32
config.def @loom_port.attention.cache_capacity = 67 : index
config.def @loom_port.attention.pool_capacity = 128 : index
config.def @qwen.model.kv_plane_token_bytes = 1024 : index

template.decl @loom_port.llama.attend_legacy_rows(%layer: index, %phase: index, %rows: index, %control_origin: offset, %cache_base: offset, %map_origin: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %attended: buffer)
template.decl @llm.attention.decode_native_or_scalar(%H: index, %rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %pool: index, %scale: f32, %cache_base: offset, %control_origin: offset, %map_origin: offset, %epoch: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer)
template.decl @llm.attention.attend_h256(%C: index, %heads: index, %kh: index, %capacity: index, %window: index, %scale: f32, %pool: index, %stride: offset, %ko: offset, %vo: offset, %mo: offset, %co: offset, %qo: offset, %oo: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %output: buffer, %strict_count: i1, %head_gate: i1, %gate_origin: offset, %gate: buffer)
template.decl @llm.attention.decode_gated_rows(%kind: index, %H: index, %rows: index, %qh: index, %kh: index, %layer: index, %layers: index, %capacity: index, %window: index, %pool: index, %scale: f32, %cache_base: offset, %co: offset, %mo: offset, %control: buffer, %map: buffer, %query: buffer, %gate: buffer, %cache: buffer, %out: buffer)
template.decl @llm.attention.qwen_evaluate(%verify: i1, %C: index, %spans: index, %layer_origin: offset, %epoch: buffer, %rows: buffer, %query: buffer, %gate: buffer, %cache: buffer, %output: buffer)
template.decl @llm.portable.attention.evaluate(%H: index, %C: index, %QH: index, %KH: index, %capacity: index, %window: index, %pool: index, %scale: f32, %cap: f32, %stride: offset, %ko: offset, %vo: offset, %mo: offset, %co: offset, %qo: offset, %oo: offset, %control: buffer, %map: buffer, %query: buffer, %cache: buffer, %out: buffer, %strict_count: i1, %head_gate: i1, %gate_origin: offset, %gate: buffer)
kernel.decl @llm.portable.rope.publish(%rows: index, %QH: index, %KH: index) launch(%H: index, %C: index, %QH: index, %KH: index, %capacity: index, %pool: index, %pairs: index, %interleaved: i1, %normalize: i1, %epsilon: f32, %use_table: i1, %step: f32, %stride: offset, %ko: offset, %vo: offset, %mo: offset, %co: offset, %fo: offset, %control: buffer, %map: buffer, %q: buffer, %k: buffer, %v: buffer, %q_gamma: buffer, %k_gamma: buffer, %frequencies: buffer, %query: buffer, %cache: buffer)
"""
    cases = [
        attention(h, decode)
        for h in (48, 64, 128, 256, 512)
        for decode in (False, True)
    ]
    cases.append(attention(512, True, split=True))
    cases.extend(
        attention(width, decode, gate_kind=kind)
        for width, decode, kind in (
            (96, False, 1),
            (128, False, 1),
            (192, True, 1),
            (96, True, 2),
            (192, False, 2),
        )
    )
    cases.extend(attention(256, decode, qwen=True) for decode in (False, True))
    cases.extend(rope(layout) for layout in (False, True))
    cases.extend(
        rope(reference == "llama", reference=reference)
        for reference in ("llama", "gemma", "qwen35")
    )
    cases.extend(
        attention(h, decode, reference=reference)
        for reference, h in (("llama", 48), ("gemma", 256), ("qwen3", 128))
        for decode in (False, True)
    )
    Path(sys.argv[1]).write_text(declarations + "\n".join(cases), encoding="utf-8")
