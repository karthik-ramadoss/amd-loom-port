# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate GDP reference results with Python float (F64) scalar arithmetic."""

import itertools
import math
from pathlib import Path
import struct
import sys

HEADS, KEY, VALUE, UPDATES = 2, 4, 3, 3
Q = HEADS * KEY
K = Q * UPDATES
V = HEADS * VALUE * UPDATES
OUT = HEADS * VALUE
HISTORY = (256, 512, 768)
WRITER = 1024
EPSILON = 1e-5


def floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def bf16_bits(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def bf16(x):
    return struct.unpack("<f", struct.pack("<I", bf16_bits(x) << 16))[0]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def norm(x):
    d = math.sqrt(math.fsum(t * t for t in x) + 1e-6)
    return [t / d for t in x]


def data(size, seed):
    return [(((i * 53 + seed * 17) % 103) - 51) / 64 for i in range(size)]


def inputs(row):
    return [
        data(width, 6 * row + index)
        for index, width in enumerate((Q, K, V, HEADS, HEADS * UPDATES, OUT))
    ]


WEIGHTS = [[data(4, ch + width) for ch in range(width)] for width in (Q, K, V)]
DECAY_BASE = [-0.5, 0.25]
BIAS = [0.125, -0.25]
GAMMA = [1 + x / 4 for x in data(OUT, 77)]


def convolution_sample(x, taps, channel):
    samples = [*channel, bf16(x)]
    result = bf16(silu(math.fsum(a * b for a, b in zip(samples, taps))))
    channel[:] = samples[1:]
    return result


def advance(state, history, activations):
    query, key, value, decay, beta, gate = activations
    qkv = []
    for projected, weights, window in zip((query, key, value), WEIGHTS, history):
        channels = []
        for x, taps, channel in zip(projected, weights, window):
            channels.append(convolution_sample(x, taps, channel))
        qkv.append(channels)
    q, k, v = qkv
    outputs = []
    for h in range(HEADS):
        factor = math.exp(
            -math.exp(DECAY_BASE[h]) * math.log1p(math.exp(decay[h] + BIAS[h]))
        )
        q_head = norm(q[h * KEY : (h + 1) * KEY])
        for column in state[h]:
            column[:] = [factor * x for x in column]
        for j in range(UPDATES):
            slot = h * UPDATES + j
            k_update = norm(k[slot * KEY : (slot + 1) * KEY])
            for c, column in enumerate(state[h]):
                residual = v[slot * VALUE + c] - math.fsum(
                    a * b for a, b in zip(column, k_update)
                )
                delta = sigmoid(beta[slot]) * residual
                column[:] = [x + delta * y for x, y in zip(column, k_update)]
        raw = [
            math.fsum(a * b for a, b in zip(column, q_head)) / math.sqrt(KEY)
            for column in state[h]
        ]
        rms = math.sqrt(math.fsum(x * x for x in raw) / VALUE + EPSILON)
        outputs.extend(
            x / rms * GAMMA[h * VALUE + i] * silu(gate[h * VALUE + i])
            for i, x in enumerate(raw)
        )
    return outputs


def serialize(state, history):
    contents = bytearray(WRITER)
    matrix = floats(
        list(itertools.chain.from_iterable(itertools.chain.from_iterable(state)))
    )
    contents[: len(matrix)] = matrix
    for origin, channels in zip(HISTORY, history):
        values = [bf16_bits(x) for channel in channels for x in channel]
        contents[origin : origin + 2 * len(values)] = struct.pack(
            f"<{len(values)}H", *values
        )
    return bytes(contents)


def initializer(name, args, payloads):
    lines = [
        f'global.rodata.def @{name}.{arg} = bytes("{data.hex()}")'
        for arg, data in payloads.items()
    ]
    lines += [f"func.def @{name}({args}) {{", "  %zero = index.constant 0 : offset"]
    for arg, data in payloads.items():
        lines += [
            f"  %size_{arg} = index.constant {len(data)} : offset",
            f"  %data_{arg} = global.load @{name}.{arg} : buffer",
            f"  buffer.copy %data_{arg}[%zero], %{arg}[%zero], %size_{arg}",
        ]
    return "\n".join([*lines, "  func.return", "}"])


def fixture(name, capacity, count, position, fork, *, handoff=False, baked=False):
    state = [[[0.0 for _ in range(KEY)] for _ in range(VALUE)] for _ in range(HEADS)]
    history = [[[0.0] * 3 for _ in range(width)] for width in (Q, K, V)]
    for i in range(position):
        advance(state, history, inputs(i))
    anchor = serialize(state, history)
    poison = b"\xff" * WRITER
    if position == 0:
        # A recycled backing slot can contain non-finite state from a prior row.
        anchor = poison
    if not fork:
        initial_state = poison + anchor
    else:
        initial_state = anchor + poison
    stages = [
        (
            inputs(position + i)
            if i < count
            else [[float("nan")] * len(v) for v in inputs(0)]
        )
        for i in range(capacity)
    ]
    expected = [
        advance(state, history, stage) if i < count else [0.0] * OUT
        for i, stage in enumerate(stages)
    ]
    if handoff:
        # Reuse the writer at the next position without clearing it. The same
        # activation must now see the history saved by the preceding launch.
        expected[0] = advance(state, history, stages[0])
    final = serialize(state, history)
    tensors = {
        "epoch": struct.pack("<8i", count, 1, 0, count, position, 0, 0, -1),
        "rows": struct.pack("<4q", 0, WRITER, 0, position if fork else position - 1),
    }
    for i, name_input in enumerate(
        ("query", "key", "value", "decays", "betas", "gate")
    ):
        tensors[name_input] = floats([x for row in stages for x in row[i]])
    for arg, weight in zip(("qw", "kw", "vw"), WEIGHTS):
        tensors[arg] = floats(list(itertools.chain.from_iterable(weight)))
    tensors.update(
        a=floats([-math.exp(x) for x in DECAY_BASE] if baked else DECAY_BASE),
        bias=floats(BIAS),
        norm=floats(GAMMA),
        state=initial_state,
        output=b"\xff" * (capacity * OUT * 4),
    )
    # Exact anchor preservation includes padding and NaN sentinels. Compare the
    # writer's F32 state separately from its bit-exact convolution windows.
    result_state = initial_state[:WRITER] + final if count else initial_state
    launch_args = tuple(tensors)
    if handoff:
        tensors["decode_epoch"] = struct.pack(
            "<8i", 1, 1, 0, 1, position + count, 0, 0, -1
        )
    types = {arg: f"tensor<{len(data)}xi8>" for arg, data in tensors.items()}
    args = ", ".join(f"%{arg}: buffer" for arg in tensors)
    vals = ", ".join(f"%{arg}" for arg in tensors)
    signature = ", ".join(types.values())
    root = f"mistral5.gdp.{name}"
    lines = [
        initializer(root + ".init", args, tensors),
        initializer(
            root + ".expected",
            args,
            dict(
                state=result_state,
                output=floats(list(itertools.chain.from_iterable(expected))),
            ),
        ),
        f"command.def @{root}.actual() launch({args}) {{",
    ]
    parameters = dict(
        tokens=capacity, spans=1, heads=HEADS, kd=KEY, vd=VALUE, updates=UPDATES
    )
    lines.extend(
        f"  %{arg} = index.constant {n} : index" for arg, n in parameters.items()
    )
    lines.extend(
        [
            "  %zero = index.constant 0 : offset",
            f"  %eps = scalar.constant {EPSILON} : f32",
            f"  %baked = scalar.constant {str(baked).lower()} : i1",
        ]
    )
    controls = ("epoch", "decode_epoch") if handoff else ("epoch",)
    for control in controls:
        operands = ", ".join(
            f"%{control if arg == 'epoch' else arg}" for arg in launch_args
        )
        lines.append(
            f"  command.launch @mistral5.gdp[%tokens, %spans, %heads, %kd, %vd, %updates, %zero, %zero, %zero, %zero, %eps, %baked]({operands}) : [index, index, index, index, index, index, offset, offset, offset, offset, f32, i1]("
            + ", ".join(["buffer"] * len(launch_args))
            + ")"
        )
    lines.extend(
        [
            "  command.return",
            "}",
            f"check.scenario @{root} {{",
            "  check.trial[1](%trial: index, %entropy: check.entropy) {",
        ]
    )
    lines.extend(
        f"    %{arg} = check.generate.fill value(85) : {kind}"
        for arg, kind in types.items()
    )
    lines.append(f"    check.generate<@{root}.init>({vals}) : ({signature}) -> ()")
    compares = [
        ("output", 0, capacity * OUT, "f32", True),
        ("state", 0, WRITER if count else 2 * WRITER, "i8", False),
    ]
    if count:
        compares.append(("state", WRITER, HEADS * KEY * VALUE, "f32", True))
        compares.extend(
            ("state", WRITER + origin, width * 3 * 2, "i8", False)
            for origin, width in zip(HISTORY, (Q, K, V))
        )
    for i, (arg, offset, length, dtype, _) in enumerate(compares):
        lines.append(
            f"    %check{i} = check.tensor.view %{arg} offset({offset}) : {types[arg]} -> tensor<{length}x{dtype}>"
        )
    lines.append(
        f"    check.compare<@{root}.actual, @{root}.expected>({vals}) : ({signature}) -> () {{"
    )
    for i, (_, _, length, dtype, approximate) in enumerate(compares):
        mode = "approximate" if approximate else "bitwise"
        tolerance = " atol(0.0002) rtol(0.0002) nan(same)" if approximate else ""
        result_type = f"tensor<{length}x{dtype}>"
        types = f"{result_type}, {result_type}" if approximate else result_type
        lines.append(
            f"      check.expect.{mode} actual(%check{i}) expected(%check{i}){tolerance} : {types}"
        )
    return "\n".join([*lines, "    }", "  }", "  check.return", "}"])


def production_root(name, key_width):
    """Materialize the checkpoint geometry without allocating an input fixture."""
    names = "epoch rows query key value decays betas gate qw kw vw a bias norm state output".split()
    args = ", ".join(f"%{name}: buffer" for name in names)
    arguments = ", ".join(f"%{name}" for name in names)
    types = ", ".join("buffer" for _ in names)
    return f"""command.def @mistral5.gdp.{name}.actual() launch({args}) {{
  %tokens = index.constant 512 : index
  %spans = index.constant 1 : index
  %heads = index.constant 24 : index
  %kd = index.constant {key_width} : index
  %vd = index.constant 64 : index
  %updates = index.constant 3 : index
  %origin = index.constant 0 : offset
  %eps = scalar.constant {EPSILON} : f32
  %baked = scalar.constant true : i1
  command.launch @mistral5.gdp[%tokens, %spans, %heads, %kd, %vd, %updates, %origin, %origin, %origin, %origin, %eps, %baked]({arguments}) : [index, index, index, index, index, index, offset, offset, offset, offset, f32, i1]({types})
  command.return
}}"""


def main():
    program, output = map(Path, sys.argv[1:])
    declaration = next(
        line
        for line in program.read_text().splitlines()
        if line.startswith("command.def @mistral5.gdp(")
    )
    declaration = declaration.removesuffix(" {").replace(
        "command.def ", "command.decl ", 1
    )
    cases = (
        ("prefill", 5, 4, 0, True),
        ("fresh_in_place", 1, 1, 0, False),
        ("decode", 1, 1, 4, True),
        ("continuation", 4, 3, 2, False),
        ("idle", 2, 0, 0, True),
    )
    output.write_text(
        "\n\n".join(
            [
                declaration,
                fixture("handoff", 1, 1, 0, False, handoff=True, baked=True),
                production_root("production", 128),
                production_root("partial_wave", 96),
                *(fixture(*case) for case in cases),
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
