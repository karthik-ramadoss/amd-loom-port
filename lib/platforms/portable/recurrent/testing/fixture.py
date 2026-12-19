# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Guarded recurrent fixtures with independent Python F64 scalar references."""

import math
import struct
import sys
from pathlib import Path

FORMATS = {"i16": "h", "i32": "i", "i64": "q", "f32": "f"}
SIZES = {kind: struct.calcsize(code) for kind, code in FORMATS.items()}
POISON = {"i16": 23130, "i32": -71, "i64": -71, "f32": -71.0}


def pack(kind, values):
    return struct.pack(f"<{len(values)}{FORMATS[kind]}", *values)


def to_bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    high = ((bits + 32767 + ((bits >> 16) & 1)) & 0xFFFFFFFF) >> 16
    return high if high < 32768 else high - 65536


def from_bf16(word):
    return struct.unpack("<f", struct.pack("<Hh", 0, word))[0]


def constants(kind, **values):
    return "\n".join(
        f"  %{key} = index.constant {value} : {kind}" for key, value in values.items()
    )


def emit(name, inputs, outputs, launch):
    # Output tuples contain kind, payload size, initialization patches, and
    # expected patches. Each patch describes a byte offset and typed values.
    sizes = {key: (kind, len(values)) for key, (kind, values) in inputs.items()}
    sizes.update({key: (kind, size) for key, (kind, size, _, _) in outputs.items()})
    args = ", ".join(f"%{key}: buffer" for key in sizes)
    args_values = ", ".join(f"%{key}" for key in sizes)
    types = ", ".join(f"tensor<{size}x{kind}>" for kind, size in sizes.values())

    def initializer(suffix, blobs):
        lines = ["  %zero = index.constant 0 : offset"]
        data = []
        index = 0
        for key, offset, blob in blobs:
            for start in range(0, len(blob), 16384):
                chunk = blob[start : start + 16384]
                symbol = f"{name}.{suffix}.data{index}"
                data.append(
                    f'global.rodata.def @{symbol} = align(16) bytes("{chunk.hex()}")'
                )
                lines.extend(
                    [
                        f"  %data{index} = global.load @{symbol} : buffer",
                        f"  %offset{index} = index.constant {offset + start} : offset",
                        f"  %size{index} = index.constant {len(chunk)} : offset",
                        f"  buffer.copy %data{index}[%zero], %{key}[%offset{index}], %size{index}",
                    ]
                )
                index += 1
        return "\n".join(
            [
                *data,
                f"func.def @{name}.{suffix}({args}) {{",
                *lines,
                "  func.return",
                "}",
            ]
        )

    init = [(key, 0, pack(kind, values)) for key, (kind, values) in inputs.items()]
    expected = []
    checks = []
    bindings = [
        f"    %{key} = check.generate.fill value({POISON[kind]}) : tensor<{size}x{kind}>"
        for key, (kind, size) in sizes.items()
        if key in inputs
    ]
    for key, (kind, size, init_patches, expected_patches) in outputs.items():
        guard = 16 // SIZES[kind]
        owner = f"tensor<{size + 2 * guard}x{kind}>"
        bindings.extend(
            [
                f"    %{key}_owner = check.generate.fill value({POISON[kind]}) : {owner}",
                f"    %{key} = check.tensor.view %{key}_owner offset(16) : {owner} -> tensor<{size}x{kind}>",
            ]
        )
        initialization = [
            (key, offset, pack(patch_kind, values))
            for offset, patch_kind, values in init_patches
        ]
        init.extend(initialization)
        expected.extend(initialization)
        expected.extend(
            (key, offset, pack(patch_kind, values))
            for offset, patch_kind, values, _ in expected_patches
            if not isinstance(values, int)
        )
        checks_for_output = [
            (-16, kind, guard, None),
            *(
                (
                    offset,
                    patch_kind,
                    len(values) if not isinstance(values, int) else values,
                    tolerance,
                )
                for offset, patch_kind, values, tolerance in expected_patches
            ),
            (size * SIZES[kind], kind, guard, None),
        ]
        for i, (offset, check_kind, length, tolerance) in enumerate(checks_for_output):
            part = f"{key}_part{i}"
            tensor = f"tensor<{length}x{check_kind}>"
            bindings.append(
                f"    %{part} = check.tensor.view %{key}_owner offset({16 + offset}) : {owner} -> {tensor}"
            )
            if tolerance is None:
                checks.append(
                    f"      check.expect.bitwise actual(%{part}) expected(%{part}) : {tensor}"
                )
            else:
                checks.append(
                    f"      check.expect.approximate actual(%{part}) expected(%{part})"
                    f" atol({tolerance}) rtol({tolerance}) nan(same) : {tensor}, {tensor}"
                )
    return f"""{initializer("init", init)}
{initializer("expected", expected)}
command.def public @{name}() launch({args}) {{
{launch}
  command.return
}}
check.scenario @{name}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{chr(10).join(bindings)}
    check.generate<@{name}.init>({args_values}) : ({types}) -> ()
    check.compare<@{name}, @{name}.expected>({args_values}) : ({types}) -> () {{
{chr(10).join(checks)}
    }}
  }}
  check.return
}}
"""


def shortconv(taps, position, active, epoch_count, *, rows=4, suffix=None):
    width = 256
    history_rows = taps - 1
    bcx = [((i * 29 + i // 11) % 17 - 8) / 16 for i in range(rows * 3 * width)]
    weights = [((i * 7 + i // 3) % 11 - 5) / 16 for i in range(width * taps)]
    # Keep a poison prefix before the nonzero history origin, plus the external guards.
    history = [
        POISON["f32"] if position == 0 else ((i * 5) % 13 - 6) / 8
        for i in range(history_rows * width)
    ]
    output = [0.0] * (rows * width)
    final = history.copy()
    if active > 0 and (taps != 3 or active == epoch_count):
        for ch in range(width):
            past = [
                0.0 if position == 0 else history[r * width + ch]
                for r in range(history_rows)
            ]
            for row in range(active):
                b, c, x = (
                    bcx[(row * 3 + operand) * width + ch] for operand in range(3)
                )
                past.append(b * x)
                output[row * width + ch] = c * math.fsum(
                    value * weight
                    for value, weight in zip(
                        past, weights[ch * taps : (ch + 1) * taps], strict=True
                    )
                )
                past.pop(0)
            for row, value in enumerate(past):
                final[row * width + ch] = value
    mode = "bad" if active != epoch_count else ("fresh" if position == 0 else "append")
    launch = (
        constants("index", rows=rows, width=width, weight_elements=len(weights))
        + "\n"
        + constants("offset", history_origin=32, control_origin=16, weight_origin=0)
        + f"""
  %weight_view = buffer.view %weight[%weight_origin] : buffer -> view<[%weight_elements]xf32>
  template.apply<@llm.platform.recurrent.shortconv{taps}>(%rows, %width, %weight_elements, %history_origin, %control_origin, %count, %epoch, %bcx, %weight_view, %state, %output) : (index, index, index, offset, offset, buffer, buffer, buffer, view<[%weight_elements]xf32>, buffer, buffer)"""
    )
    return emit(
        f"portable.shortconv{taps}_{suffix or mode}",
        {
            "count": ("i32", [active, 0, 0]),
            "epoch": ("i32", [-71] * 4 + [epoch_count, position, 0, 0, 0]),
            "bcx": ("f32", bcx),
            "weight": ("f32", weights),
        },
        {
            "state": (
                "f32",
                len(history) + 8,
                [(32, "f32", history)],
                [(0, "f32", 8, None), (32, "f32", final, None)],
            ),
            "output": ("f32", len(output), [], [(0, "f32", output, None)]),
        },
        launch,
    )


def shortconv_decode_reset(taps):
    width = 256
    history_rows = taps - 1
    positions = (0, 1, 2, 0, 1)
    bcx = [((i * 29 + i // 11) % 17 - 8) / 16 for i in range(3 * width)]
    weights = [((i * 7 + i // 3) % 11 - 5) / 16 for i in range(width * taps)]
    history = [-7.5] * (history_rows * width)
    state = history.copy()
    output = [0.0] * width
    launch = [
        constants("index", rows=1, width=width, weight_elements=len(weights)),
        constants("offset", history_origin=32, weight_origin=0),
        "  %weights = buffer.view %weight[%weight_origin] : buffer -> view<[%weight_elements]xf32>",
    ]
    for i, position in enumerate(positions):
        for channel in range(width):
            past = [
                state[slot * width + channel] if position else 0.0
                for slot in range(history_rows)
            ]
            past.append(bcx[channel] * bcx[2 * width + channel])
            output[channel] = bcx[width + channel] * math.fsum(
                a * b
                for a, b in zip(
                    past, weights[channel * taps : (channel + 1) * taps], strict=True
                )
            )
            for slot, sample in enumerate(past[1:]):
                state[slot * width + channel] = sample
        launch += [
            constants("offset", **{f"descriptor{i}": i * 20}),
            f"  template.apply<@llm.platform.recurrent.shortconv{taps}>(%rows, %width, %weight_elements, %history_origin, %descriptor{i}, %count, %epoch, %bcx, %weights, %state, %output) : (index, index, index, offset, offset, buffer, buffer, buffer, view<[%weight_elements]xf32>, buffer, buffer)",
        ]
    return emit(
        f"portable.shortconv{taps}_decode_reset",
        {
            "count": ("i32", [1, 0, 0]),
            "epoch": ("i32", [word for p in positions for word in (1, p, 0, 0, 0)]),
            "bcx": ("f32", bcx),
            "weight": ("f32", weights),
        },
        {
            "state": (
                "f32",
                len(history) + 8,
                [(32, "f32", history)],
                [(0, "f32", 8, None), (32, "f32", state, None)],
            ),
            "output": ("f32", len(output), [], [(0, "f32", output, None)]),
        },
        "\n".join(launch),
    )


def sigmoid(value):
    return 1 / (1 + math.exp(-value))


def gdn():
    rows, heads, head_size = 4, 4, 128
    width = (32 + heads) * head_size
    inner = heads * head_size
    matrix = heads * head_size * head_size
    history = 3 * width
    conv_offset = matrix * 4
    bank = conv_offset + history * 2
    state_elements = 4 * bank // SIZES["f32"]
    writers = (0, 3)
    capture = 1
    anchor = 2
    spans = [(0, 2, True), (2, 3, False)]
    amplitudes = [8, -5, 3, -7]
    qkv = []
    for token in range(rows):
        for channel in range(width):
            head, lane = divmod(channel, head_size)
            if head < 32:
                value = (
                    (1 + (head % 3)) * amplitudes[token] / 64 if lane in (0, 7) else 0.0
                )
                if (lane == 7) != (head % 2 == 0):
                    value = -value
            else:
                value = ((token + 2 * (head - 32) + lane) % 13 - 6) / 32
            qkv.append(value)
    weights = [
        factor / 16
        for channel in range(width)
        for factor in (1, -2, 3, 7 + channel % 3)
    ]
    anchor_history = [
        qkv[(r % rows) * width + ch] / 2 for r in range(3) for ch in range(width)
    ]
    anchor_state = [((i % 11) - 5) / 128 for i in range(matrix)]
    alpha = [(i % 5 - 2) / 8 for i in range(rows * heads)]
    beta = [(i % 7 - 3) / 4 for i in range(rows * heads)]
    a = [-0.03125, -0.25, -0.015625, -0.5]
    bias = [0.0, 0.125, -0.125, 0.25]
    convolved = [POISON["i16"]] * (rows * width)
    norms = [POISON["f32"]] * (rows * 32)
    result = [POISON["i16"]] * (rows * inner)
    state = []
    init = [
        (anchor * bank, "f32", anchor_state),
        (anchor * bank + conv_offset, "i16", [to_bf16(x) for x in anchor_history]),
    ]
    for slot, (begin, end, fresh) in enumerate(spans):
        history_rows = (
            [[0.0] * width for _ in range(3)]
            if fresh
            else [anchor_history[i * width : (i + 1) * width] for i in range(3)]
        )
        previous = [0.0] * matrix if fresh else anchor_state.copy()
        for token in range(begin, end):
            current = qkv[token * width : (token + 1) * width]
            for ch in range(width):
                window = [r[ch] for r in history_rows] + [current[ch]]
                conv = math.fsum(
                    x * w
                    for x, w in zip(window, weights[ch * 4 : ch * 4 + 4], strict=True)
                )
                convolved[token * width + ch] = to_bf16(conv * sigmoid(conv))
            history_rows = history_rows[1:] + [current]
            row = [from_bf16(v) for v in convolved[token * width : (token + 1) * width]]
            for head in range(32):
                q = row[head * head_size : (head + 1) * head_size]
                norms[token * 32 + head] = 1 / math.sqrt(
                    math.fsum(x * x for x in q) + 1e-6
                )
            for head in range(heads):
                k_head = head % 16
                q_offset = k_head * head_size
                k_offset = (k_head + 16) * head_size
                v_offset = (head + 32) * head_size
                query_scale = norms[token * 32 + k_head] / math.sqrt(head_size)
                key_scale = norms[token * 32 + k_head + 16]
                query = [x * query_scale for x in row[q_offset : q_offset + head_size]]
                key = [x * key_scale for x in row[k_offset : k_offset + head_size]]
                decay = math.exp(
                    a[head]
                    * math.log1p(math.exp(alpha[token * heads + head] + bias[head]))
                )
                gate = sigmoid(beta[token * heads + head])
                for column in range(head_size):
                    offset = (head * head_size + column) * head_size
                    decayed = [x * decay for x in previous[offset : offset + head_size]]
                    delta = (
                        row[v_offset + column]
                        - math.fsum(x * k for x, k in zip(decayed, key, strict=True))
                    ) * gate
                    updated = [x + k * delta for x, k in zip(decayed, key, strict=True)]
                    previous[offset : offset + head_size] = updated
                    result[token * inner + head * head_size + column] = to_bf16(
                        math.fsum(x * q for x, q in zip(updated, query, strict=True))
                    )
            if fresh and token == begin:
                state.extend(
                    [
                        (capture * bank, "f32", previous.copy(), 0.00002),
                        (
                            capture * bank + conv_offset,
                            "i16",
                            [to_bf16(x) for r in history_rows for x in r],
                            None,
                        ),
                    ]
                )
        state.extend(
            [
                (writers[slot] * bank, "f32", previous, 0.00002),
                (
                    writers[slot] * bank + conv_offset,
                    "i16",
                    [to_bf16(x) for r in history_rows for x in r],
                    None,
                ),
            ]
        )
    # The distinct anchor is immutable. The two destinations and the first-token
    # prefix are compared independently, including stored BF16 history.
    state.extend(
        [
            (anchor * bank, "f32", matrix, None),
            (anchor * bank + conv_offset, "i16", history, None),
        ]
    )
    launch = (
        constants("index", rows=rows, spans=2)
        + "\n"
        + constants("offset", convolution_origin=conv_offset, state_origin=0)
        + """
  template.apply<@llm.platform.recurrent.gdn_bf16>(%rows, %spans, %epoch, %origins, %convolution_origin, %state_origin, %input, %weight, %state, %convolved, %norm, %alpha, %beta, %a, %bias, %raw) : (index, index, buffer, buffer, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"""
    )
    return emit(
        "portable.gdn_bf16",
        {
            "epoch": ("i32", [3, 2, 0, 2, 0, 0, 0, 0, 0, 1, 5, 2, 1, 0, 0]),
            "origins": ("i64", [0, 0, 0, 0, bank, 2 * bank, 3 * bank, 0, 5, 0]),
            "input": ("i16", [to_bf16(x) for x in qkv]),
            "weight": ("f32", weights),
            "alpha": ("f32", alpha),
            "beta": ("f32", beta),
            "a": ("f32", a),
            "bias": ("f32", bias),
        },
        {
            "state": ("f32", state_elements, init, state),
            "convolved": ("i16", len(convolved), [], [(0, "i16", convolved, None)]),
            "norm": (
                "f32",
                len(norms),
                [],
                [(0, "f32", norms[:96], 0.00002), (384, "f32", 32, None)],
            ),
            "raw": ("i16", len(result), [], [(0, "i16", result, None)]),
        },
        launch,
    )


def gdn_f32(name, lengths, *, continuation=False, fused=False):
    """F64 oracle with nonorthogonal, time-varying keys and queries."""
    rows, h, kh, vh = sum(lengths), 128, 1, 2
    width, value_width = (2 * kh + vh) * h, vh * h
    active_keys = (0, 3, 80, 127)
    state_count = value_width * h
    a, bias = [-0.02, -0.17], [-0.25, 0.125]
    qkv, norms, alpha, beta, raw = [], [], [], [], []
    bank = [
        [
            ((column * 7 + d * 5) % 29 - 14) / 256 if continuation else 0.0
            for d in active_keys
        ]
        for column in range(value_width)
    ]
    initial = [0.0 if continuation else float("nan")] * state_count
    if continuation:
        for column, vector in enumerate(bank):
            for d, value in zip(active_keys, vector, strict=True):
                initial[column * h + d] = value
    for t in range(rows):
        qa = [((t * (2 * i + 3) + 7 * i) % 19 - 9) / 16 for i in range(4)]
        ka = [((t * (3 * i + 5) + 8 * i) % 23 - 11) / 16 for i in range(4)]
        row = [0.0] * width
        for i, d in enumerate(active_keys):
            row[d], row[h + d] = qa[i], ka[i]
        row[2 * h :] = [
            ((t * 3 + column * 7) % 31 - 15) / 32 for column in range(value_width)
        ]
        qkv.extend(row)
        if fused:
            row = [value * sigmoid(value) for value in row]
        qa = [row[d] for d in active_keys]
        ka = [row[h + d] for d in active_keys]
        qn = 1 / max(1e-6, math.sqrt(math.fsum(x * x for x in qa)))
        kn = 1 / max(1e-6, math.sqrt(math.fsum(x * x for x in ka)))
        q = [x * qn / math.sqrt(h) for x in qa]
        k = [x * kn for x in ka]
        norms.extend([float("nan"), float("nan")] if fused else [qn, kn])
        for head in range(vh):
            alpha_v = ((3 * t + head) % 11 - 5) / 8
            beta_v = ((t + 4 * head) % 7 - 3) / 4
            alpha.append(alpha_v)
            beta.append(beta_v)
            decay = math.exp(a[head] * math.log1p(math.exp(alpha_v + bias[head])))
            gate = sigmoid(beta_v)
            for column in range(head * h, (head + 1) * h):
                decayed = [decay * x for x in bank[column]]
                prediction = math.fsum(x * w for x, w in zip(decayed, k, strict=True))
                delta = (row[2 * h + column] - prediction) * gate
                updated = [x + w * delta for x, w in zip(decayed, k, strict=True)]
                raw.append(math.fsum(x * w for x, w in zip(updated, q, strict=True)))
                bank[column] = updated
    final = [0.0] * state_count
    for column, vector in enumerate(bank):
        for d, value in zip(active_keys, vector, strict=True):
            final[column * h + d] = value

    start = 0
    frontier = 15 if continuation else 0
    state_bytes = 4 * state_count
    inputs = {
        "origins": ("i64", [0, state_bytes, 0, frontier]),
        "qkv": ("f32", qkv),
        "norm": ("f32", norms),
        "alpha": ("f32", alpha),
        "beta": ("f32", beta),
        "a": ("f32", a),
        "bias": ("f32", bias),
    }
    launch = (
        constants("index", rows=rows, spans=1, heads=vh)
        + "\n"
        + constants("offset", zero=0)
        + "\n"
        + "  %eps = scalar.constant 0.000001 : f32\n"
    )
    outputs = {
        "state": (
            "f32",
            2 * state_count,
            [(0, "f32", initial)],
            [(0, "f32", state_count, None), (state_bytes, "f32", final, 0.00003)],
        ),
        "raw": ("f32", len(raw), [], [(0, "f32", raw, 0.00003)]),
    }
    if not fused:
        launch += """  %av = buffer.view %a[%zero] : buffer -> view<[%heads]xf32>
  %bv = buffer.view %bias[%zero] : buffer -> view<[%heads]xf32>
"""
    if fused:
        # Identity-tap convolution followed by SiLU. The inverse-norm buffer is
        # poisoned and must remain bitwise unchanged across both dispatches.
        assert lengths == (1,) and not continuation
        history_bytes = 3 * width * 4
        inputs["conv_origins"] = ("i64", [0, history_bytes, 0, 0])
        inputs["weights"] = ("f32", [0.0, 0.0, 0.0, 1.0] * width)
        del inputs["norm"]
        outputs["norm"] = (
            "f32",
            len(norms),
            [(0, "f32", norms)],
            [(0, "f32", len(norms), None)],
        )
        outputs["convolved"] = ("f32", width, [], [(0, "f32", row, 0.00002)])
        tail = [value for v in qkv for value in (0.0, 0.0, v)]
        outputs["history"] = (
            "f32",
            6 * width,
            [(0, "f32", [0.0] * (3 * width))],
            [(0, "f32", 3 * width, None), (history_bytes, "f32", tail, None)],
        )
        launch += """  kernel.launch @llm.portable.gdn_convolve_f32_fused[%spans](%rows, %packet0, %conv_origins, %zero, %eps, %qkv, %weights, %history, %convolved, %norm) : [index](index, buffer, buffer, offset, f32, buffer, buffer, buffer, buffer, buffer)
"""
        launch += "  %fused = scalar.constant true : i1\n"
    for i, length in enumerate(lengths):
        key = f"packet{i}"
        inputs[key] = ("i32", [length, 1, 0, length, frontier + start, start, 0, 0])
        if fused:
            launch += f"""  kernel.launch @llm.portable.gdn_recur_f32[%spans](%rows, %eps, %fused, %{key}, %origins, %zero, %convolved, %norm, %alpha, %beta, %a, %bias, %state, %raw) : [index](index, f32, i1, buffer, buffer, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
"""
        else:
            launch += f"""  template.apply<@llm.gdn.recurrence>(%rows, %spans, %eps, %heads, %{key}, %origins, %zero, %qkv, %norm, %alpha, %beta, %av, %bv, %state, %raw) : (index, index, f32, index, buffer, buffer, offset, buffer, buffer, buffer, buffer, view<[%heads]xf32>, view<[%heads]xf32>, buffer, buffer)
"""
        start += length
    return emit(f"portable.{name}", inputs, outputs, launch)


def gdn_f32_config():
    return (
        "config.def @qwen.model.gdn_head_size = 128 : index\n"
        "config.def @qwen.model.gdn_key_heads = 1 : index\n"
        "config.def @qwen.model.gdn_value_heads = 2 : index\n"
        "config.def @qwen.model.gdn_gate_row_bytes = 8 : index\n"
        "config.def @qwen.model.projection_row_bytes = 1024 : index\n"
        "config.def @qwen.model.gdn_width = 256 : index\n"
        "config.def @qwen.model.gdn_state_elements = 32768 : index\n"
        "config.def @qwen.model.gdn_column_tiles = 32 : index\n"
        "config.def @qwen.model.gdn_qk_norm_elements = 2 : index\n"
        "config.def @qwen.model.gdn_inverse_row_bytes = 8 : index\n"
        "config.def @qwen.model.gdn_qkv_size = 512 : index\n"
        "config.def @qwen.model.gdn_capture_qkv_elements = 2048 : index\n"
        "config.def @qwen.model.gdn_conv_elements = 2048 : index\n"
        "config.def @qwen.model.gdn_history_elements = 1536 : index\n"
        "config.def @qwen.model.gdn_history_values = 3 : index\n"
        "config.def @qwen.model.gdn_convolution_taps = 4 : index\n"
        "config.def @qwen.model.gdn_q_channels = 128 : index\n"
        "config.def @qwen.model.gdn_v_base = 256 : index\n"
        "config.def @qwen.model.gdn_value_channels_per_key_head = 256 : index\n"
    )


def tiled_convolution(capacity, active):
    width, head = 512, 128
    bank = 3 * width
    # Differing channel classes, signed nonzero taps and initial history make
    # both the first tile and tiles seeded from raw QKV observable.
    classes = 7
    samples = [
        [((row * (c + 3) + c * 7) % 43 - 21) / 32 for c in range(classes)]
        for row in range(-3, capacity)
    ]
    taps = [(c - 3) / 32 for c in range(classes)]
    weights = [(0.125, -0.25, taps[c], 0.5) for c in range(classes)]
    inp = [
        samples[row + 3][c % classes] for row in range(capacity) for c in range(width)
    ]
    initial = [samples[i][c % classes] for c in range(width) for i in range(3)]
    tail = [samples[active + i][c % classes] for c in range(width) for i in range(3)]
    result, norms = [], []
    for t in range(active):
        value = []
        for c in range(classes):
            x = math.fsum(samples[t + i][c] * w for i, w in enumerate(weights[c]))
            value.append(x * sigmoid(x))
        row = [value[c % classes] for c in range(width)]
        result.extend(row)
        for begin in (0, head):
            norms.append(
                1
                / max(
                    1e-6, math.sqrt(math.fsum(x * x for x in row[begin : begin + head]))
                )
            )
    # The gfx11 chunked recurrence computes its own norms for full C<=512.
    # Partial and larger spans have an explicit inverse-norm consumer.
    norm_checks = (
        [(0, "f32", 2 * capacity, None)]
        if active == capacity and capacity <= 512
        else [(0, "f32", norms, 0.00002)]
    )
    output_checks = [(0, "f32", result, 0.00002)]
    if active < capacity:
        norm_checks.append((active * 8, "f32", 2 * (capacity - active), None))
        output_checks.append(
            (active * width * 4, "f32", (capacity - active) * width, None)
        )
    launch = (
        constants("index", capacity=capacity, spans=1, taps=4, elements=4 * width)
        + "\n"
        + constants("offset", origin=0)
        + """
  %eps = scalar.constant 0.000001 : f32
  %w = buffer.view %weights[%origin] : buffer -> view<[%elements]xf32>
  template.apply<@llm.gdn.convolution>(%capacity, %spans, %taps, %elements, %epoch, %origins, %origin, %eps, %input, %w, %history, %output, %norm) : (index, index, index, index, buffer, buffer, offset, f32, buffer, view<[%elements]xf32>, buffer, buffer, buffer)
"""
    )
    return emit(
        f"gfx11.gdn_convolution_c{capacity}_n{active}",
        {
            "epoch": ("i32", [active, 1, 0, active, 9, 0, 0, 0]),
            "origins": ("i64", [0, 4 * bank, 0, 9]),
            "input": ("f32", inp),
            "weights": (
                "f32",
                [value for c in range(width) for value in weights[c % classes]],
            ),
        },
        {
            "history": (
                "f32",
                2 * bank,
                [(0, "f32", initial)],
                [(0, "f32", bank, None), (4 * bank, "f32", tail, None)],
            ),
            "norm": ("f32", 2 * capacity, [], norm_checks),
            "output": ("f32", capacity * width, [], output_checks),
        },
        launch,
    )


def main():
    dispatch = Path(sys.argv[1]).read_text(encoding="utf-8")
    if "--gfx11-convolution" in sys.argv[3:]:
        interface = next(
            line
            for line in dispatch.splitlines()
            if line.startswith("template.decl @llm.gdn.convolution(")
        )
        fixture = interface + "\n" + gdn_f32_config()
        for capacity, active in ((128, 128), (512, 512), (256, 129), (2051, 2051)):
            fixture += tiled_convolution(capacity, active)
        Path(sys.argv[2]).write_text(fixture, encoding="utf-8")
        return
    interfaces = "\n".join(
        line
        for line in dispatch.splitlines()
        if line.startswith(
            (
                "template.decl @llm.platform.recurrent.",
                "template.decl @llm.gdn.recurrence(",
                "kernel.decl @llm.portable.gdn_recur_f32",
                "kernel.decl @llm.portable.gdn_convolve_f32_fused",
            )
        )
    )
    fixture = "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"
    fixture += "\nconfig.def @loom_port.model.token_capacity = 4 : index\n"
    fixture += (
        "config.def @qwen4exp.model.ssm_value_heads = 4 : index\n" + interfaces + "\n"
    )
    fixture += shortconv(3, 9, 3, 3)
    fixture += shortconv(3, 9, 3, 2)
    fixture += shortconv(7, 0, 3, 3)
    fixture += shortconv(7, 9, 1, 1)
    fixture += shortconv(3, 7, 17, 17, rows=19, suffix="tile_append")
    fixture += shortconv(7, 0, 21, 21, rows=21, suffix="tile_fresh")
    fixture += shortconv_decode_reset(3) + shortconv_decode_reset(7)
    fixture += gdn()
    fixture += gdn_f32_config()
    for tokens in (16, 64, 512):
        fixture += gdn_f32(f"gdn_f32_t{tokens}", (tokens,), continuation=tokens == 64)
    fixture += gdn_f32("gdn_f32_decode", (1, 1, 1))
    fixture += gdn_f32("gdn_f32_fused", (1,), fused=True)

    Path(sys.argv[2]).write_text(fixture, encoding="utf-8")


if __name__ == "__main__":
    main()
