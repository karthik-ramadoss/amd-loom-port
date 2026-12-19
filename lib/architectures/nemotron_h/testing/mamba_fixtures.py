#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar anchors for Nemotron H Mamba2 state transitions."""

import math
import struct
import sys

INNER = 1024
STATE_WIDTH = 16
GROUPS = 2
HEADS = 16
HEAD_WIDTH = INNER // HEADS
TAPS = 4
CONV_WIDTH = INNER + 2 * GROUPS * STATE_WIDTH
INPUT_WIDTH = INNER + CONV_WIDTH + HEADS
HISTORY_ELEMENTS = CONV_WIDTH * (TAPS - 1)
STATE_ELEMENTS = INNER * STATE_WIDTH
STATE_TOTAL = HISTORY_ELEMENTS + STATE_ELEMENTS


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def add(a, b):
    return a + b


def mul(a, b):
    return a * b


def silu(value):
    return value / (1.0 + math.exp(-value))


def softplus(value):
    return math.log1p(math.exp(value))


def blob(values):
    return b"".join(struct.pack("<f", f32(value)) for value in values)


def projected(rows, phase):
    return [
        f32((((phase + row * 17 + column * 7) % 41) - 20) * 0.00625)
        for row in range(rows)
        for column in range(INPUT_WIDTH)
    ]


CONV_WEIGHT = [
    f32((((channel * 3 + tap * 5) % 13) - 6) * 0.0125)
    for channel in range(CONV_WIDTH)
    for tap in range(TAPS)
]
CONV_BIAS = [f32(((channel % 17) - 8) * 0.002) for channel in range(CONV_WIDTH)]
DECAY = [f32(-0.12 - head * 0.007) for head in range(HEADS)]
SKIP = [f32(0.08 + (head % 5) * 0.015) for head in range(HEADS)]
DT_BIAS = [f32(-0.7 + (head % 7) * 0.04) for head in range(HEADS)]
INITIAL_HISTORY = [
    f32((((channel + slot * 11) % 29) - 14) * 0.003)
    for channel in range(CONV_WIDTH)
    for slot in range(TAPS - 1)
]
INITIAL_SCAN_STATE = [
    f32((((channel * 5 + element * 3) % 31) - 15) * 0.0015)
    for channel in range(INNER)
    for element in range(STATE_WIDTH)
]


def convolution(rows, values, history):
    output = [0.0] * (rows * CONV_WIDTH)
    old_history = list(history)
    for channel in range(CONV_WIDTH):
        for row in range(rows):
            total = CONV_BIAS[channel]
            for tap in range(TAPS):
                position = row + tap
                if position < TAPS - 1:
                    value = old_history[channel * (TAPS - 1) + position]
                else:
                    source_row = position - (TAPS - 1)
                    value = values[source_row * INPUT_WIDTH + INNER + channel]
                total = add(total, mul(value, CONV_WEIGHT[channel * TAPS + tap]))
            output[row * CONV_WIDTH + channel] = silu(total)
        for slot in range(TAPS - 1):
            position = rows + slot
            if position < TAPS - 1:
                value = old_history[channel * (TAPS - 1) + position]
            else:
                source_row = position - (TAPS - 1)
                value = values[source_row * INPUT_WIDTH + INNER + channel]
            history[channel * (TAPS - 1) + slot] = value
    return output


def scan(rows, values, convolved, state):
    output = [0.0] * (rows * INNER)
    heads_per_group = HEADS // GROUPS
    c_base = INNER + GROUPS * STATE_WIDTH
    dt_base = INNER + CONV_WIDTH
    for channel in range(INNER):
        head = channel // HEAD_WIDTH
        group = head // heads_per_group
        b_base = INNER + group * STATE_WIDTH
        c_group_base = c_base + group * STATE_WIDTH
        for row in range(rows):
            dt = softplus(
                add(values[row * INPUT_WIDTH + dt_base + head], DT_BIAS[head])
            )
            decay = math.exp(mul(dt, DECAY[head]))
            x = convolved[row * CONV_WIDTH + channel]
            reduction = 0.0
            for element in range(STATE_WIDTH):
                offset = channel * STATE_WIDTH + element
                b_value = convolved[row * CONV_WIDTH + b_base + element]
                next_state = add(mul(state[offset], decay), mul(mul(dt, b_value), x))
                state[offset] = next_state
                c_value = convolved[row * CONV_WIDTH + c_group_base + element]
                reduction = add(reduction, mul(c_value, next_state))
            with_skip = add(reduction, mul(SKIP[head], x))
            gate = silu(values[row * INPUT_WIDTH + channel])
            output[row * INNER + channel] = mul(with_skip, gate)
    return output


def copy_function(name, entries, signature_names=None):
    signature = ",".join(f"%{key}:buffer" for key in (signature_names or entries))
    lines = [f"func.def @{name}({signature}) {{"]
    for key, data in entries.items():
        label = f"{name}.{key}"
        raw = data if isinstance(data, bytes) else blob(data)
        GLOBALS.append(f'global.rodata.def @{label}.data = bytes("{raw.hex()}")')
        lines.extend(
            [
                f" %{key}_source = global.load @{label}.data : buffer",
                f" %{key}_origin = index.constant 0 : offset",
                f" %{key}_src = buffer.view %{key}_source[%{key}_origin] : buffer -> view<{len(raw)}xi8>",
                f" %{key}_dst = buffer.view %{key}[%{key}_origin] : buffer -> view<{len(raw)}xi8>",
                f" %{key}_zero = index.constant 0 : index",
                f" %{key}_one = index.constant 1 : index",
                f" %{key}_bytes = index.constant {len(raw)} : index",
                f" scf.for %{key}_i = [%{key}_zero to %{key}_bytes step %{key}_one] {{",
                f"  %{key}_v = view.load %{key}_src[%{key}_i] : view<{len(raw)}xi8> -> i8",
                f"  view.store %{key}_v, %{key}_dst[%{key}_i] : i8, view<{len(raw)}xi8>",
                " }",
            ]
        )
    lines.extend([" func.return", "}"])
    return "\n".join(lines)


def case(name, chunks, reset_at=None):
    history = list(INITIAL_HISTORY)
    scan_state = list(INITIAL_SCAN_STATE)
    state_initial = history + scan_state
    entries = {
        "state": state_initial,
        "conv_weight": CONV_WEIGHT,
        "conv_bias": CONV_BIAS,
        "decay": DECAY,
        "skip": SKIP,
        "dt_bias": DT_BIAS,
    }
    expected = {}
    bodies = []
    for index, (rows, phase) in enumerate(chunks):
        if index == reset_at:
            history = [0.0] * HISTORY_ELEMENTS
            scan_state = [0.0] * STATE_ELEMENTS
            bodies.append("  kernel.launch @test.mamba_clear(%state) : (buffer)\n")
        values = projected(rows, phase)
        convolved = convolution(rows, values, history)
        scanned = scan(rows, values, convolved, scan_state)
        entries[f"count{index}"] = struct.pack("<3i", rows, 0, 0)
        entries[f"projected{index}"] = values
        expected[f"convolved{index}"] = convolved
        expected[f"scanned{index}"] = scanned
        bodies.append(f""" %capacity{index} = index.constant {rows} : index
 %width{index} = index.constant {CONV_WIDTH} : index
 %taps{index} = index.constant {TAPS} : index
 %history_origin{index} = index.constant 0 : offset
 %conv_elements{index} = index.constant {len(CONV_WEIGHT)} : index
 %weights{index} = buffer.view %conv_weight[%history_origin{index}] : buffer -> view<[%conv_elements{index}]xf32>
 %conv_bias{index} = buffer.view %conv_bias[%history_origin{index}] : buffer -> view<[%width{index}]xf32>
 template.apply<@llm.platform.recurrent.mamba_convolution>(%capacity{index},%width{index},%taps{index},%conv_elements{index},%history_origin{index},%count{index},%projected{index},%weights{index},%conv_bias{index},%state,%convolved{index}) : (index,index,index,index,offset,buffer,buffer,view<[%conv_elements{index}]xf32>,view<[%width{index}]xf32>,buffer,buffer)
 %inner{index} = index.constant {INNER} : index
 %state_width{index} = index.constant {STATE_WIDTH} : index
 %heads{index} = index.constant {HEADS} : index
 %decay_v{index} = buffer.view %decay[%history_origin{index}] : buffer -> view<[%heads{index}]xf32>
 %skip_v{index} = buffer.view %skip[%history_origin{index}] : buffer -> view<[%heads{index}]xf32>
 %bias_v{index} = buffer.view %dt_bias[%history_origin{index}] : buffer -> view<[%heads{index}]xf32>
 %state_origin{index} = index.constant {HISTORY_ELEMENTS * 4} : offset
 template.apply<@llm.platform.recurrent.mamba_scan>(%capacity{index},%inner{index},%state_width{index},%heads{index},%state_origin{index},%count{index},%projected{index},%convolved{index},%decay_v{index},%skip_v{index},%bias_v{index},%state,%scanned{index}) : (index,index,index,index,offset,buffer,buffer,buffer,view<[%heads{index}]xf32>,view<[%heads{index}]xf32>,view<[%heads{index}]xf32>,buffer,buffer)
""")
    expected["state"] = history + scan_state
    all_names = list(entries) + [key for key in expected if key != "state"]
    signature = ",".join(f"%{key}:buffer" for key in all_names)
    TEXT.append(copy_function(name + ".init", entries))
    TEXT.append(copy_function(name + ".expected", expected, all_names))
    TEXT.append(
        f"command.def public @{name}.actual() launch({signature}) {{\n{''.join(bodies)} command.return\n}}"
    )
    lines = [
        f"check.scenario @{name}.case {{",
        " check.trial[1](%trial:index,%entropy:check.entropy) {",
    ]
    tensor_types = []
    arguments = []
    guards = []
    for key in all_names:
        if key.startswith("count"):
            lines.append(f"  %{key} = check.generate.fill value(0) : tensor<12xi8>")
            tensor_types.append("tensor<12xi8>")
        else:
            if key == "state":
                length = STATE_TOTAL
            elif key == "conv_weight":
                length = len(CONV_WEIGHT)
            elif key == "conv_bias":
                length = len(CONV_BIAS)
            elif key in ("decay", "skip", "dt_bias"):
                length = HEADS
            elif key.startswith("projected"):
                chunk_index = int(key.removeprefix("projected"))
                length = chunks[chunk_index][0] * INPUT_WIDTH
            elif key.startswith("convolved"):
                chunk_index = int(key.removeprefix("convolved"))
                length = chunks[chunk_index][0] * CONV_WIDTH
            else:
                chunk_index = int(key.removeprefix("scanned"))
                length = chunks[chunk_index][0] * INNER
            mutable = (
                key == "state"
                or key.startswith("convolved")
                or key.startswith("scanned")
            )
            if mutable:
                lines.extend(
                    [
                        f"  %{key}_owner = check.generate.fill value(-91.0) : tensor<{length + 8}xf32>",
                        f"  %{key} = check.tensor.view %{key}_owner offset(16) : tensor<{length + 8}xf32> -> tensor<{length}xf32>",
                        f"  %{key}_prefix = check.tensor.view %{key}_owner offset(0) : tensor<{length + 8}xf32> -> tensor<4xf32>",
                        f"  %{key}_suffix = check.tensor.view %{key}_owner offset({(length + 4) * 4}) : tensor<{length + 8}xf32> -> tensor<4xf32>",
                    ]
                )
                guards.append((key, length))
            else:
                lines.append(
                    f"  %{key} = check.generate.fill value(0.0) : tensor<{length}xf32>"
                )
            tensor_types.append(f"tensor<{length}xf32>")
        arguments.append("%" + key)
    lines.append(
        f"  check.generate<@{name}.init>({','.join('%'+key for key in entries)}) : ({','.join(tensor_types[:len(entries)])}) -> ()"
    )
    lines.append(
        f"  check.compare<@{name}.actual,@{name}.expected>({','.join(arguments)}) : ({','.join(tensor_types)}) -> () {{"
    )
    for key, length in guards:
        lines.append(
            f"   check.expect.approximate actual(%{key}) expected(%{key}) atol(2.0e-3) rtol(2.0e-3) nan(same) : tensor<{length}xf32>, tensor<{length}xf32>"
        )
        lines.append(
            f"   check.expect.bitwise actual(%{key}_prefix) expected(%{key}_prefix) : tensor<4xf32>"
        )
        lines.append(
            f"   check.expect.bitwise actual(%{key}_suffix) expected(%{key}_suffix) : tensor<4xf32>"
        )
    lines.extend(["  }", " }", " check.return", "}"])
    TEXT.append("\n".join(lines))


GLOBALS = []
TEXT = [f"""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
config.def @nemotron.model.mamba_inner = {INNER} : index
config.def @nemotron.model.mamba_groups = {GROUPS} : index
config.def @nemotron.model.mamba_heads = {HEADS} : index
config.def @nemotron.model.mamba_head_width = {HEAD_WIDTH} : index
config.def @nemotron.model.mamba_conv_width = {CONV_WIDTH} : index
config.def @nemotron.model.mamba_input_width = {INPUT_WIDTH} : index
template.decl @llm.platform.recurrent.mamba_convolution(%rows:index,%width:index,%taps:index,%weight_elements:index,%history_origin:offset,%count:buffer,%projected:buffer,%weight:view<[%weight_elements]xf32>,%bias:view<[%width]xf32>,%state:buffer,%output:buffer)
template.decl @llm.platform.recurrent.mamba_scan(%capacity:index,%inner:index,%state_width:index,%heads:index,%state_origin:offset,%count:buffer,%projected:buffer,%convolved:buffer,%decay_weight:view<[%heads]xf32>,%skip_weight:view<[%heads]xf32>,%dt_bias:view<[%heads]xf32>,%state:buffer,%output:buffer)
"""]

TEXT.append(f"""
kernel.def @test.mamba_clear() {{
 %one = index.constant 1 : index
 %width = index.constant 64 : index
 kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%width, %one, %one) : index
}} launch(%state: buffer) {{
 %zero = index.constant 0 : offset
 %n = index.constant {STATE_TOTAL} : index
 %step = index.constant 64 : index
 %value = scalar.constant 0.0 : f32
 %lane = kernel.workitem.id<x> : index
 %view = buffer.view %state[%zero] : buffer -> view<[%n]xf32>
 scf.for %i = [%lane to %n step %step] {{
   view.store %value, %view[%i] : f32, view<[%n]xf32>
 }}
 kernel.return
}}
""")

if "--gfx11" in sys.argv[2:]:
    case("mamba_tiled_continuation", [(33, 5), (1, 29), (35, 81)], reset_at=2)
else:
    case("mamba_prefill", [(3, 5)])
    case("mamba_decode", [(1, 29)])
    case("mamba_continuation", [(2, 47), (1, 81)])
    case("mamba_reset_replay", [(2, 47), (1, 81), (1, 29)], reset_at=2)


with open(sys.argv[1], "w", encoding="utf-8") as output:
    output.write("\n".join([*GLOBALS, *TEXT]))
