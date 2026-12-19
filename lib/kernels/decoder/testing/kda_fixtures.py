#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar KDA oracle for chunked and singleton state updates."""

import importlib.util
import math
from pathlib import Path
import struct
import sys

EPS = 1e-5
LOWER = -4.0
ACTIVATIONS = ("q", "k", "v", "decay", "beta", "gate")
BUFFERS = (
    "control",
    *ACTIVATIONS,
    "weights",
    "a",
    "bias",
    "norm",
    "history",
    "state",
    "output",
)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def dot(xs, ys):
    return math.fsum(x * y for x, y in zip(xs, ys))


def series(count, salt):
    return [((i * 13 + i // 7 + salt) % 41 - 20) / 64 for i in range(count)]


def inputs(rows, heads, width):
    data = {
        key: series(rows * heads * width, 5 + salt * 7)
        for salt, key in enumerate(ACTIVATIONS)
        if key != "beta"
    }
    data["beta"] = series(rows * heads, 17)
    return data


def golden(
    control, rows, heads, width, taps, data, weights, a, bias, norm, history, state
):
    history, state = history.copy(), state.copy()
    count, position = control
    result = [0.0] * (rows * heads * width)
    if not 0 < count <= rows or position < 0:
        return result, history, state
    if position == 0:
        history = [0.0] * len(history)
        state = [0.0] * len(state)
    for row in range(count):
        for head in range(heads):
            start = (row * heads + head) * width
            conv = []
            for plane, key in enumerate(("q", "k", "v")):
                values = []
                for channel in range(width):
                    channel_index = (plane * heads + head) * width + channel
                    h = channel_index * (taps - 1)
                    w = channel_index * taps
                    samples = history[h : h + taps - 1] + [data[key][start + channel]]
                    value = dot(samples, weights[w : w + taps])
                    values.append(value * sigmoid(value))
                    history[h : h + taps - 1] = samples[1:]
                conv.append(values)
            q, k, v = conv
            q_norm = math.sqrt(dot(q, q) + EPS)
            k_norm = math.sqrt(dot(k, k) + EPS)
            q = [value / q_norm for value in q]
            k = [value / k_norm for value in k]
            decays = [
                math.exp(
                    LOWER
                    * sigmoid(
                        a[head] * (data["decay"][start + j] + bias[head * width + j])
                    )
                )
                for j in range(width)
            ]
            beta = sigmoid(data["beta"][row * heads + head])
            projected = []
            for channel in range(width):
                offset = (head * width + channel) * width
                decayed = [
                    old * d for old, d in zip(state[offset : offset + width], decays)
                ]
                delta = beta * (v[channel] - dot(decayed, k))
                updated = [old + delta * key for old, key in zip(decayed, k)]
                state[offset : offset + width] = updated
                projected.append(dot(updated, q) / math.sqrt(width))
            rms = math.sqrt(dot(projected, projected) / width + EPS)
            for channel, value in enumerate(projected):
                result[start + channel] = (
                    value / rms * norm[channel] * sigmoid(data["gate"][start + channel])
                )
    return result, history, state


def emit(
    out,
    helper,
    name,
    rows,
    heads,
    width,
    taps,
    count,
    position,
    separate=False,
    benchmark=False,
    positions=(),
):
    pack, seed, consts = helper.pack, helper.seed, helper.consts
    weights = series(3 * heads * width * taps, 1)
    a = [(-1) ** h * (2 + h) for h in range(heads)]
    bias = series(heads * width, 11)
    norm = [1.0 + x for x in series(width, 19)]
    history = series(3 * heads * width * (taps - 1), 2)
    state = series(heads * width * width, 10)
    # Continuation benchmarks take an already-populated synthetic state as
    # input. The position-independent recurrence never rereads prior tokens.
    if position > 0 and not benchmark:
        _, history, state = golden(
            (position, 0),
            position,
            heads,
            width,
            taps,
            inputs(position, heads, width),
            weights,
            a,
            bias,
            norm,
            history,
            state,
        )
        # Cross the same F32 storage boundary as a prior dispatch.
        history = list(struct.unpack(f"<{len(history)}f", pack("f", history)))
        state = list(struct.unpack(f"<{len(state)}f", pack("f", state)))
    data = inputs(rows, heads, width)
    descriptors = [(count, value) for value in (positions or (position,))]
    next_history, next_state = history, state
    for descriptor in descriptors:
        result, next_history, next_state = golden(
            descriptor,
            rows,
            heads,
            width,
            taps,
            data,
            weights,
            a,
            bias,
            norm,
            next_history,
            next_state,
        )
        next_history = list(
            struct.unpack(f"<{len(next_history)}f", pack("f", next_history))
        )
        next_state = list(struct.unpack(f"<{len(next_state)}f", pack("f", next_state)))
    initial = {
        "control": pack("i", [word for desc in descriptors for word in desc]),
        **{key: pack("f", values) for key, values in data.items()},
        "weights": pack("f", weights),
        "a": pack("f", a),
        "bias": pack("f", bias),
        "norm": pack("f", norm),
        "history": pack("f", history),
        "state": pack("f", state),
        "output": pack("f", [math.nan] * len(result)),
    }
    initial = {key: initial[key] for key in BUFFERS}
    expected = {
        "output": pack("f", result),
        "history": pack("f", next_history),
        "state": pack("f", next_state),
    }
    if separate:
        plane_bytes = heads * width * taps * 4
        raw = initial.pop("weights")
        for i, key in enumerate(("conv_q", "conv_k", "conv_v")):
            initial[key] = raw[i * plane_bytes : (i + 1) * plane_bytes]
        guard = pack("f", [271.0] * 5)
        initial["control"] = pack("i", [-451] * 5) + initial["control"]
        initial["arena"] = (
            guard + initial.pop("history") + guard + initial.pop("state") + guard
        )
        expected["arena"] = (
            guard + expected.pop("history") + guard + expected.pop("state") + guard
        )
    seed(out, name + ".init", initial)
    seed(out, name + ".expected", {**initial, **expected})
    signature = ", ".join(f"%{key}: buffer" for key in initial)
    out.add(f"command.def public @{name}.actual() launch({signature}) {{")
    consts(out, rows=rows, heads=heads, width=width, taps=taps)
    out.add(
        f"  %epsilon = scalar.constant {EPS} : f32\n"
        f"  %lower = scalar.constant {LOWER} : f32"
    )
    if separate:
        channels = heads * width
        conv_channels = channels * taps
        consts(out, channels=channels, conv_channels=conv_channels)
        state_origin = 40 + len(history) * 4
        out.add(
            "  %zero = index.constant 0 : offset\n"
            "  %history_origin = index.constant 20 : offset\n"
            f"  %state_origin = index.constant {state_origin} : offset"
        )
        views = {
            "conv_q": "%conv_channels",
            "conv_k": "%conv_channels",
            "conv_v": "%conv_channels",
            "a": "%heads",
            "bias": "%channels",
            "norm": "%width",
        }
        for key, extent in views.items():
            out.add(
                f"  %{key}_view = buffer.view %{key}[%zero] : buffer -> view<[{extent}]xf32>"
            )
        types = (
            ["index"] * 6
            + ["f32"] * 2
            + ["buffer"] * 7
            + ["view<[%conv_channels]xf32>"] * 3
            + ["offset"] * 3
            + [f"view<[{views[key]}]xf32>" for key in ("a", "bias", "norm")]
            + ["buffer"] * 3
        )
        for step in range(len(descriptors)):
            out.add(f"  %control{step} = index.constant {20 + 8 * step} : offset")
            out.add(
                "  template.apply<@llm.decoder.kda_separate>(%rows, %heads, %width, %taps, "
                "%channels, %conv_channels, %epsilon, %lower, %control, %q, %k, %v, "
                "%decay, %beta, %gate, %conv_q_view, %conv_k_view, %conv_v_view, "
                f"%control{step}, %history_origin, %state_origin, %a_view, %bias_view, "
                f"%norm_view, %arena, %arena, %output) : ({', '.join(types)})"
            )
    else:
        args = ", ".join("%" + arg for arg in BUFFERS)
        types = ", ".join(["index"] * 4 + ["f32"] * 2 + ["buffer"] * len(BUFFERS))
        out.add(
            f"  template.apply<@llm.decoder.kda>(%rows, %heads, %width, %taps, %epsilon, %lower, {args}) : ({types})"
        )
    out.end("command")
    out.scenario(
        name,
        [
            (
                key,
                len(initial[key]) // 4,
                "i32" if key == "control" else "f32",
                -937 if key == "control" else -937.0,
            )
            for key in initial
        ],
        set(expected),
        approx={"arena" if separate else "state": (2e-6, 3e-5), "output": (3e-5, 4e-5)},
    )
    if benchmark:
        out.add(f"check.benchmark<@{name}> @bench_{name}")


def main():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("attention_fixtures", sys.argv[1])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    out = helper.load(sys.argv[2]).Emit()
    launch = ", ".join(f"%{arg}: buffer" for arg in BUFFERS)
    out.add(
        "template.decl @llm.decoder.kda(%rows: index, %heads: index, %width: index, "
        f"%taps: index, %epsilon: f32, %lower: f32, {launch})"
    )
    out.add(
        "template.decl @llm.decoder.kda_separate(%rows: index, %heads: index, %width: index, "
        "%taps: index, %channels: index, %conv_channels: index, %epsilon: f32, %lower: f32, "
        "%control: buffer, %q: buffer, %k: buffer, %v: buffer, %decay: buffer, %beta: buffer, %gate: buffer, "
        "%conv_q: view<[%conv_channels]xf32>, %conv_k: view<[%conv_channels]xf32>, %conv_v: view<[%conv_channels]xf32>, "
        "%control_origin: offset, %history_origin: offset, %state_origin: offset, "
        "%a: view<[%heads]xf32>, %bias: view<[%channels]xf32>, %norm: view<[%width]xf32>, "
        "%history: buffer, %state: buffer, %output: buffer)"
    )
    emit(out, helper, "kda_split_reset", 4, 2, 7, 4, 3, 0, separate=True)
    emit(out, helper, "kda_split_continuation", 3, 2, 65, 3, 2, 2, separate=True)
    emit(out, helper, "kda_prefill", 4, 2, 7, 4, 3, 0)
    emit(out, helper, "kda_decode", 1, 2, 7, 4, 1, 3)
    emit(out, helper, "kda_continuation", 3, 2, 65, 3, 2, 2)
    emit(out, helper, "kda_vector_prefill", 4, 2, 64, 3, 4, 0, separate=True)
    emit(out, helper, "kda_full_wave_decode", 1, 1, 128, 4, 1, 2)
    emit(
        out,
        helper,
        "kda_decode_reset_replay",
        1,
        2,
        64,
        3,
        1,
        0,
        separate=True,
        positions=(0, 1, 2, 0, 1),
    )
    emit(out, helper, "kda_empty", 2, 1, 5, 2, 0, 0)
    emit(out, helper, "kda_invalid_count", 2, 1, 5, 2, 3, 0)
    emit(out, helper, "kda_invalid_position", 2, 1, 5, 2, 1, -1)
    for rows, position in ((512, 0), (1, 512), (1, 2048)):
        emit(
            out,
            helper,
            f"kda_split_h4_d64_r{rows}_kv{position}",
            rows,
            4,
            64,
            3,
            rows,
            position,
            separate=True,
            benchmark=True,
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
