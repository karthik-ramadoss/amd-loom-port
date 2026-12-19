# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Portable projection witnesses with stock GGML layouts and F64 references."""

import math
import struct
import sys
from pathlib import Path

ROWS = 3
PREFIX = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
config.def @ggml.quantize_q8_1_x4.group_capacity = 524288 : index

template.decl @llm.portable.projection.launch_mixed(%budget: index, %launch_rows: index, %rows: index, %K: index, %N: index, %tag: index, %B: index, %packed: i1, %row_origin: index, %fixed_count: i32, %count_origin: offset, %count: buffer, %input: buffer, %weight: view<[%B]xi8>, %output: buffer)
template.decl @llm.projection.matrix(%rows: index, %k: index, %n: index, %tag: index, %bytes: index, %count: buffer, %input: buffer, %weights: view<[%bytes]xi8>, %output: buffer)
template.decl @llm.projection.project_packed(%policy: index, %tag: index, %launch_rows: index, %rows: index, %k: index, %n: index, %bytes: index, %row_origin: index, %fixed_count: i32, %count_origin: offset, %count: buffer, %packed: buffer, %weight: view<[%bytes]xi8>, %output: buffer)
template.decl @llm.projection.matrix_qkv_input(%prepacked: i1, %rows: index, %k: index, %q_width: index, %kv_width: index, %qt: index, %kt: index, %vt: index, %qb: index, %kb: index, %vb: index, %count: buffer, %input: buffer, %qw: view<[%qb]xi8>, %kw: view<[%kb]xi8>, %vw: view<[%vb]xi8>, %q: buffer, %k_out: buffer, %v: buffer)
kernel.decl @llm.platform.q8_integer_m256(%rows: index, %k: index, %n: index) launch(%rows_arg: index, %k_arg: index, %n_arg: index, %packed: buffer, %weight: buffer, %output: buffer)
kernel.decl @llm.decoder.add_bias_active(%rows: index, %width: index) launch(%width_arg: index, %count: buffer, %bias: buffer, %values: buffer)
template.decl @llm.portable.gated_ffn(%rows: index, %k: index, %hidden: index, %gt: index, %ut: index, %dt: index, %gb: index, %ub: index, %db: index, %count: buffer, %input: buffer, %gate: view<[%gb]xi8>, %up: view<[%ub]xi8>, %down: view<[%db]xi8>, %output: buffer)
template.decl @llm.platform.projection.try_gated_decode(%rows: index, %K: index, %N: index, %gt: index, %ut: index, %GB: index, %UB: index, %activation: index, %cap: f32, %strict: i1, %count: buffer, %input: buffer, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: buffer) -> (i1)
"""


def pack(fmt, values):
    return struct.pack(f"<{len(values)}{fmt}", *values)


def flatten(rows):
    return [value for row in rows for value in row]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def q4_block(seed):
    scale = (1 + seed % 5) / 128
    codes = [(11 * i + 7 * (i // 16) + 13 * seed) % 16 for i in range(32)]
    packed = bytes(lo | (hi << 4) for lo, hi in zip(codes[:16], codes[16:]))
    return pack("e", [scale]) + packed, [(q - 8) * scale for q in codes]


def q5_0_block(seed):
    d = math.ldexp(1 + seed % 3, -6)
    codes = [(seed * 7 + lane * 13) % 32 for lane in range(32)]
    high = sum((code >> 4) << lane for lane, code in enumerate(codes))
    low = bytes((codes[i] & 15) | ((codes[i + 16] & 15) << 4) for i in range(16))
    return pack("e", [d]) + pack("I", [high]) + low, [d * (code - 16) for code in codes]


def q8_block(seed):
    scale = (1 + seed % 5) / 128
    codes = [(11 * i + 13 * seed) % 127 - 63 for i in range(32)]
    return pack("e", [scale]) + pack("b", codes), [q * scale for q in codes]


def unsigned_qk_block(seed, bits):
    scale, minimum = 1 / 128, 1 / 256
    scales = [1 + (17 * group + seed) % 63 for group in range(8)]
    minima = [1 + (11 * group + 3 * seed) % 63 for group in range(8)]
    metadata = bytearray(12)
    for group in range(4):
        metadata[group] = scales[group] | ((scales[group + 4] >> 4) << 6)
        metadata[group + 4] = minima[group] | ((minima[group + 4] >> 4) << 6)
        metadata[group + 8] = (scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4)
    codes = [(13 * i + 7 * (i // 32) + seed) % (1 << bits) for i in range(256)]
    high = bytes(
        sum((codes[group * 32 + lane] >> 4) << group for group in range(8))
        for lane in range(32)
    )
    low = bytes(
        (codes[g * 32 + lane] & 15) | ((codes[(g + 1) * 32 + lane] & 15) << 4)
        for g in range(0, 8, 2)
        for lane in range(32)
    )
    values = [
        q * scale * scales[i // 32] - minimum * minima[i // 32]
        for i, q in enumerate(codes)
    ]
    return (
        pack("e", [scale, minimum]) + metadata + (high if bits == 5 else b"") + low,
        values,
    )


def q6_block(seed):
    scale = 1 / 128
    scales = [(19 * group + seed * 11) % 31 - 15 for group in range(16)]
    codes = [(13 * i + 7 * (i // 16) + seed) % 64 for i in range(256)]
    low = bytearray(128)
    high = bytearray(64)
    for i, code in enumerate(codes):
        half, local = divmod(i, 128)
        group, lane = divmod(local, 32)
        low[half * 64 + (group & 1) * 32 + lane] |= (code & 15) << (4 * (group // 2))
        high[half * 32 + lane] |= (code >> 4) << (2 * group)
    values = [(code - 32) * scales[i // 16] * scale for i, code in enumerate(codes)]
    return low + high + pack("b", scales) + pack("e", [scale]), values


def bank(tag, k, n, seed=0, exponent=-5):
    codecs = {
        2: (32, q4_block),
        6: (32, q5_0_block),
        8: (32, q8_block),
        14: (256, q6_block),
    }
    blobs, decoded = [], []
    for j in range(n):
        if tag in (12, 13):
            pieces = [
                unsigned_qk_block(j * 11 + b * 19 + seed, tag - 8)
                for b in range(k // 256)
            ]
        elif tag in codecs:
            block_size, encode = codecs[tag]
            pieces = [encode(j * 11 + b * 19 + seed) for b in range(k // block_size)]
        else:
            pieces = []
        if pieces:
            blobs.append(b"".join(raw for raw, _ in pieces))
            decoded.append(flatten(values for _, values in pieces))
            continue
        row = [math.ldexp((i * 3 + j * 5 + seed) % 19 - 9, exponent) for i in range(k)]
        if tag == 1:
            blobs.append(pack("e", row))
        else:
            bits = struct.unpack(f"<{k}I", pack("f", row))
            assert all((value & 0xFFFF) == 0 for value in bits)
            blobs.append(pack("H", [value >> 16 for value in bits]))
        decoded.append(row)
    return b"".join(blobs), decoded


def activations(k, packed, row_count=ROWS):
    if not packed:
        rows = [
            [((17 * i + 5 * r) % 23 - 11) / 16 for i in range(k)]
            for r in range(row_count)
        ]
        return pack("f", flatten(rows)), rows
    blobs, rows = [], []
    for r in range(row_count):
        row = []
        for group in range((k + 127) // 128):
            meta, payload = [], []
            for block in range(4):
                scale = (1 + (r + group * 3 + block * 5) % 7) / 128
                active = group * 128 + block * 32 < k
                q = [
                    ((7 * i + 11 * block + 13 * r + group) % 63 - 31) if active else 0
                    for i in range(32)
                ]
                payload.extend(q)
                meta.extend((scale, scale * sum(q)))
                if active:
                    row.extend(value * scale for value in q)
            blobs.append(pack("e", meta) + pack("b", payload))
        assert len(row) == k
        rows.append(row)
    return b"".join(blobs), rows


def fixture(
    name,
    inputs,
    weights,
    expected,
    n,
    launch,
    start=0,
    active=2,
    approximate=False,
    packet=False,
    row_count=ROWS,
):
    size = row_count * n
    extent = size + 8
    input_size = len(inputs)
    weight_size = len(weights)
    count = pack("i", [99, active, 0] if packet else [active, 0, 0])
    offset = 4 * start * n
    selected = active * n
    accuracy = (
        f"    %computed = check.tensor.view %out offset({offset}) : tensor<{size}xf32> -> tensor<{selected}xf32>\n"
        if approximate
        else ""
    )
    if approximate:
        if selected < size:
            accuracy += f"    %tail = check.tensor.view %out offset({4 * (start + active) * n}) : tensor<{size}xf32> -> tensor<{size - selected}xf32>\n"
        accuracy += f"""    check.compare<@portable_codecs.{name}, @portable_codecs.{name}.expected>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{input_size}xi8>, tensor<{weight_size}xi8>, tensor<{size}xf32>) -> () {{
      check.expect.approximate actual(%computed) expected(%computed) atol(0.00001) rtol(0.00001) nan(same) : tensor<{selected}xf32>, tensor<{selected}xf32>"""
        if selected < size:
            accuracy += f"\n      check.expect.bitwise actual(%tail) expected(%tail) : tensor<{size - selected}xf32>"
    else:
        accuracy = f"""    check.compare<@portable_codecs.{name}, @portable_codecs.{name}.expected>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{input_size}xi8>, tensor<{weight_size}xi8>, tensor<{size}xf32>) -> () {{
      check.expect.bitwise actual(%out) expected(%out) : tensor<{size}xf32>"""
    assert len(expected) == size
    return f"""
global.rodata.def @portable_codecs.{name}.control = bytes("{count.hex()}")
global.rodata.def @portable_codecs.{name}.input = bytes("{inputs.hex()}")
global.rodata.def @portable_codecs.{name}.weights = bytes("{weights.hex()}")
global.rodata.def @portable_codecs.{name}.gold = bytes("{pack('f', expected).hex()}")

func.def @portable_codecs.{name}.init(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %control_bytes = index.constant 12 : offset
  %input_bytes = index.constant {input_size} : offset
  %weight_bytes = index.constant {weight_size} : offset
  %c = global.load @portable_codecs.{name}.control : buffer
  %i = global.load @portable_codecs.{name}.input : buffer
  %w = global.load @portable_codecs.{name}.weights : buffer
  buffer.copy %c[%o], %control[%o], %control_bytes
  buffer.copy %i[%o], %input[%o], %input_bytes
  buffer.copy %w[%o], %weight[%o], %weight_bytes
  func.return
}}

func.def @portable_codecs.{name}.expected(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %bytes = index.constant {size * 4} : offset
  %gold = global.load @portable_codecs.{name}.gold : buffer
  buffer.copy %gold[%o], %output[%o], %bytes
  func.return
}}

command.def public @portable_codecs.{name}() launch(%control: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %o = index.constant 0 : offset
  %rows = index.constant {row_count} : index
{launch}
  command.return
}}

check.scenario @portable_codecs.{name}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %control = check.generate.fill value(-99) : tensor<3xi32>
    %input = check.generate.fill value(99) : tensor<{input_size}xi8>
    %weight = check.generate.fill value(99) : tensor<{weight_size}xi8>
    %owner = check.generate.fill value(-99.0) : tensor<{extent}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{extent}xf32> -> tensor<{size}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{extent}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(size + 4) * 4}) : tensor<{extent}xf32> -> tensor<4xf32>
    check.generate<@portable_codecs.{name}.init>(%control, %input, %weight, %out) : (tensor<3xi32>, tensor<{input_size}xi8>, tensor<{weight_size}xi8>, tensor<{size}xf32>) -> ()
{accuracy}
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
    }}
  }}
  check.return
}}
"""


def integer_q8(name, live):
    rows, k, n = 257, 288, 65
    inputs, activ = activations(k, packed=True, row_count=rows)
    weights, matrix = bank(8, k, n)
    expected = [dot(row, weight) for row in activ[:live] for weight in matrix]
    expected.extend([-99.0] * ((rows - live) * n))
    launch = f"""  %live = index.constant {live} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  kernel.launch @llm.platform.q8_integer_m256[%live, %k, %n](%rows, %k, %n, %input, %weight, %output) : [index, index, index](index, index, index, buffer, buffer, buffer)"""
    witness = fixture(
        name, inputs, weights, expected, n, launch, active=live, row_count=rows
    )
    if live:
        witness += f"check.benchmark<@portable_codecs.{name}.golden> @bench_{name}\n"
    return witness


def projection(
    name,
    tag,
    k,
    packed=False,
    policy=1,
    active=2,
    n=35,
    row_count=ROWS,
    launch_rows=None,
    approximate=False,
    budget=None,
):
    a, inputs = activations(k, packed, row_count)
    weight, decoded = bank(
        tag, k, n, exponent=-31 if tag == 30 and not approximate else -5
    )
    start = int(packed and launch_rows is None)
    expected = [
        dot(row, col) if start <= i < start + active else -99.0
        for i, row in enumerate(inputs)
        for col in decoded
    ]
    assert not active or any(v not in (-99.0, 0) for v in expected)
    call = f"""  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %tag = index.constant {tag} : index
  %bytes = index.constant {len(weight)} : index
  %w = buffer.view %weight[%o] : buffer -> view<[%bytes]xi8>"""
    if budget is not None:
        call += f"""
  %budget = index.constant {budget} : index
  %packed = scalar.constant {str(packed).lower()} : i1
  %start = index.constant {start} : index
  %dynamic = scalar.constant -1 : i32
  %count_origin = index.constant {4 if packed else 0} : offset
  template.apply<@llm.portable.projection.launch_mixed>(%budget, %rows, %rows, %k, %n, %tag, %bytes, %packed, %start, %dynamic, %count_origin, %control, %input, %w, %output) : (index, index, index, index, index, index, index, i1, index, i32, offset, buffer, buffer, view<[%bytes]xi8>, buffer)"""
    elif packed:
        call += f"""
  %policy = index.constant {policy} : index
  %launch_rows = index.constant {launch_rows or row_count} : index
  %start = index.constant {start} : index
  %dynamic = scalar.constant -1 : i32
  %count_origin = index.constant 4 : offset
  template.apply<@llm.projection.project_packed>(%policy, %tag, %launch_rows, %rows, %k, %n, %bytes, %start, %dynamic, %count_origin, %control, %input, %w, %output) : (index, index, index, index, index, index, index, index, i32, offset, buffer, buffer, view<[%bytes]xi8>, buffer)"""
    else:
        call += """
  template.apply<@llm.projection.matrix>(%rows, %k, %n, %tag, %bytes, %control, %input, %w, %output) : (index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)"""
    return fixture(
        name,
        a,
        weight,
        expected,
        n,
        call,
        start,
        active,
        packet=packed,
        row_count=row_count,
        approximate=approximate,
    )


def qkv(name, tags, k, q_width, kv_width, active=1, bias=False, split=False):
    from preparation_subjects_fixtures import scenario

    activation, (row,) = activations(k, False, 1)
    widths = (q_width, kv_width, kv_width)
    buffers = [("control", "i32", 3, -99), ("input", "i8", len(activation), 99)]
    inputs = {"control": pack("i", [active, 0, 0]), "input": activation}
    outputs = {}
    call = [
        "  %raw = scalar.constant false : i1",
        "  %o = index.constant 0 : offset",
        "  %rows = index.constant 1 : index",
        f"  %width = index.constant {k} : index",
        f"  %Q = index.constant {q_width} : index",
        f"  %KV = index.constant {kv_width} : index",
    ]
    for ordinal, (role, tag, width) in enumerate(zip("qkv", tags, widths, strict=True)):
        wire, weights = bank(tag, k, width, seed=19 * ordinal)
        buffers.extend(
            [(f"{role}_wire", "i8", len(wire), 99), (role, "f32", width, -99.0)]
        )
        inputs[f"{role}_wire"] = wire
        result = [dot(row, col) if active else -99.0 for col in weights]
        if bias:
            offsets = [(ordinal + (col % 7) - 3) / 64 for col in range(width)]
            buffers.append((f"{role}_bias", "f32", width, -99.0))
            inputs[f"{role}_bias"] = pack("f", offsets)
            result = [
                value + offset for value, offset in zip(result, offsets, strict=True)
            ]
        outputs[role] = pack("f", result)
        call.extend(
            [
                f"  %{role}t = index.constant {tag} : index",
                f"  %{role}b = index.constant {len(wire)} : index",
                f"  %{role}w = buffer.view %{role}_wire[%o] : buffer -> view<[%{role}b]xi8>",
            ]
        )
    if split:
        for role, width_symbol in zip("qkv", ("Q", "KV", "KV"), strict=True):
            call.append(
                f"  template.apply<@llm.projection.matrix>(%rows, %width, %{width_symbol}, "
                f"%{role}t, %{role}b, %control, %input, %{role}w, %{role}) "
                f": (index, index, index, index, index, buffer, buffer, view<[%{role}b]xi8>, buffer)"
            )
    else:
        call.append(
            "  template.apply<@llm.projection.matrix_qkv_input>"
            "(%raw, %rows, %width, %Q, %KV, %qt, %kt, %vt, %qb, %kb, %vb, %control, %input, %qw, %kw, %vw, %q, %k, %v)"
            " : (i1, index, index, index, index, index, index, index, index, index, index,"
            " buffer, buffer, view<[%qb]xi8>, view<[%kb]xi8>, view<[%vb]xi8>, buffer, buffer, buffer)"
        )
    if bias:
        for role, width_symbol in zip("qkv", ("Q", "KV", "KV"), strict=True):
            call.append(
                f"  kernel.launch @llm.decoder.add_bias_active[%rows, %{width_symbol}]"
                f"(%{width_symbol}, %control, %{role}_bias, %{role}) : [index, index](index, buffer, buffer, buffer)"
            )
    return scenario(
        f"portable_codecs.{name}",
        buffers,
        inputs,
        outputs,
        "\n".join(call) + "\n",
        approximate=tuple("qkv") if active else (),
        tolerances={role: (0.00001, 0.00001) for role in "qkv"},
    )


def gated():
    k, h = 48, 32
    a, x = activations(k, False)
    gate, g = bank(1, k, h, seed=1)
    up, u = bank(30, k, h, seed=4)
    down, d = bank(8, h, k, seed=9)
    result = []
    for row in x[:2]:
        gate_row = [dot(row, col) for col in g]
        up_row = [dot(row, col) for col in u]
        hidden = [g / (1.0 + math.exp(-g)) * u for g, u in zip(gate_row, up_row)]
        result.extend(dot(hidden, col) for col in d)
    result.extend([-99.0] * k)
    call = f"""  %k = index.constant {k} : index
  %hidden = index.constant {h} : index
  %gt = index.constant 1 : index
  %ut = index.constant 30 : index
  %dt = index.constant 8 : index
  %gb = index.constant {len(gate)} : index
  %ub = index.constant {len(up)} : index
  %db = index.constant {len(down)} : index
  %u0 = index.constant {len(gate)} : offset
  %d0 = index.constant {len(gate) + len(up)} : offset
  %g = buffer.view %weight[%o] : buffer -> view<[%gb]xi8>
  %u = buffer.view %weight[%u0] : buffer -> view<[%ub]xi8>
  %d = buffer.view %weight[%d0] : buffer -> view<[%db]xi8>
  template.apply<@llm.portable.gated_ffn>(%rows, %k, %hidden, %gt, %ut, %dt, %gb, %ub, %db, %control, %input, %g, %u, %d, %output) : (index, index, index, index, index, index, index, index, index, buffer, buffer, view<[%gb]xi8>, view<[%ub]xi8>, view<[%db]xi8>, buffer)"""
    return fixture("swiglu", a, gate + up + down, result, k, call, approximate=True)


def gated_decode(name, gt, ut, k, activation, *, cap=0.0, active=1, strict=False):
    # Thirty-five outputs exercise the partially populated last workgroup.
    n = 35
    a, (x,) = activations(k, False, row_count=1)
    gate, g = bank(gt, k, n, seed=2)
    up, u = bank(ut, k, n, seed=7)

    def activate(value):
        if activation == 0:
            return value / (1 + math.exp(-value))
        if cap:
            value = max(-cap, min(cap, value))
        if activation == 1:
            return (
                0.5
                * value
                * (
                    1
                    + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value**3))
                )
            )
        return 0.5 * value * (1 + math.erf(value / math.sqrt(2)))

    live = active > 0 and (not strict or active == 1)
    expected = (
        [
            activate(dot(x, gate_row)) * dot(x, up_row)
            for gate_row, up_row in zip(g, u, strict=True)
        ]
        if live
        else [0.0 if activation else -99.0] * n
    )
    launch = f"""  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %gt = index.constant {gt} : index
  %ut = index.constant {ut} : index
  %gb = index.constant {len(gate)} : index
  %ub = index.constant {len(up)} : index
  %u0 = index.constant {len(gate)} : offset
  %g = buffer.view %weight[%o] : buffer -> view<[%gb]xi8>
  %u = buffer.view %weight[%u0] : buffer -> view<[%ub]xi8>
  %activation = index.constant {activation} : index
  %cap = scalar.constant {cap} : f32
  %strict = scalar.constant {str(strict).lower()} : i1
  %fused = template.apply<@llm.platform.projection.try_gated_decode>(%rows, %k, %n, %gt, %ut, %gb, %ub, %activation, %cap, %strict, %control, %input, %g, %u, %output) : (index, index, index, index, index, index, index, index, f32, i1, buffer, buffer, view<[%gb]xi8>, view<[%ub]xi8>, buffer) -> (i1)"""
    return fixture(
        f"gated_{name}",
        a,
        gate + up,
        expected,
        n,
        launch,
        active=active,
        approximate=live,
        row_count=1,
    )


if __name__ == "__main__":
    sys.path.extend(str(Path(path).parent) for path in sys.argv[2:])
    pieces = [
        integer_q8("q8_integer", 256),
        integer_q8("q8_integer_empty", 0),
        projection("q8_0", 8, 160),
        projection("q4_0_decode", 2, 1056, active=1, row_count=1),
        projection("q8_0_decode", 8, 1056, active=1, row_count=1),
        projection("f16_decode", 1, 1040, active=1, row_count=1),
        projection("bf16_decode", 30, 1040, active=1, row_count=1),
        projection("q4_0_empty", 2, 32, active=0, row_count=1),
        projection("q8_1", 8, 160, packed=True, active=1),
        projection("q4_k_decode", 12, 768, active=1, row_count=1),
        projection("q5_k_decode", 13, 768, active=1, row_count=1),
        projection("q6_k_decode", 14, 768, active=1, row_count=1),
        projection("q4_k_many", 12, 768, active=15, n=5, row_count=16),
        projection(
            "q4_k_row_tail", 12, 512, active=4, n=35, row_count=5, budget=35 * 512 * 2
        ),
        projection("q4_k_column_tail", 12, 512, packed=True, budget=23 * 512),
        projection("q4_k_bounded_empty", 12, 512, active=0, budget=23 * 512),
        projection("q5_k", 13, 512),
        projection("q6_k", 14, 768),
        *(
            projection(
                f"q{bits}_k_packed_singleton",
                tag,
                768,
                packed=True,
                active=1,
                launch_rows=1,
            )
            for bits, tag in ((4, 12), (5, 13), (6, 14))
        ),
        projection(
            "q6_k_packed_singleton_empty",
            14,
            512,
            packed=True,
            active=0,
            launch_rows=1,
        ),
        projection(
            "q5_0_packed_singleton", 6, 352, packed=True, active=1, launch_rows=1
        ),
        projection(
            "q5_0_packed_singleton_tail",
            6,
            1120,
            packed=True,
            active=1,
            launch_rows=1,
        ),
        projection(
            "q8_0_packed_singleton", 8, 288, packed=True, active=1, launch_rows=1
        ),
        projection(
            "q8_0_packed_singleton_tail",
            8,
            1056,
            packed=True,
            active=1,
            launch_rows=1,
        ),
        projection("q5_k_packed", 13, 256, packed=True),
        projection("q6_k_compat", 14, 256, packed=True, policy=0),
        projection("f16", 1, 48),
        projection("bf16", 30, 48),
        projection("q8_empty", 8, 32, active=0),
        *(
            projection(
                f"batch_{tag}_t{rows}",
                tag,
                768,
                n=7,
                active=rows,
                row_count=rows,
                approximate=True,
            )
            for tag in (1, 8, 12, 13, 14, 30)
            for rows in (2, 3, 4, 7, 8, 15, 16)
        ),
        projection(
            "batch_partial", 14, 768, n=7, active=7, row_count=16, approximate=True
        ),
        projection("batch_empty", 30, 768, n=7, active=0, row_count=16),
        gated(),
        gated_decode("f16", 1, 1, 1040, 0),
        gated_decode("bf16", 30, 30, 1040, 0),
        gated_decode("q8", 8, 8, 1056, 0),
        gated_decode("q4k", 12, 12, 768, 0),
        gated_decode("q5k", 13, 13, 768, 0),
        gated_decode("q6k", 14, 14, 768, 0),
        gated_decode("gemma", 6, 6, 1056, 1),
        gated_decode("mixed_capped", 12, 30, 768, 1, cap=0.25),
        gated_decode("erf", 8, 14, 768, 2),
        gated_decode("inactive_silu", 1, 1, 48, 0, active=0),
        gated_decode("inactive_gelu", 30, 30, 48, 1, active=2, strict=True),
        *(
            qkv(
                f"qkv_{name}" + ("_split" if split else ""),
                (tag, tag, tag),
                width,
                35,
                kv_width,
                split=split,
            )
            for name, tag, width, kv_width in (
                ("f16", 1, 1040, 35),
                ("bf16", 30, 1040, 7),
                ("q8", 8, 1056, 9),
                ("q4k", 12, 768, 11),
                ("q5k", 13, 768, 35),
                ("q6k", 14, 768, 7),
            )
            for split in (False, True)
        ),
        qkv("qkv_inactive", (12, 12, 12), 768, 35, 9, active=0),
        qkv("qkv_mixed", (12, 13, 14), 768, 35, 9),
        qkv("qkv_bias", (1, 1, 1), 256, 64, 16, bias=True),
    ]
    Path(sys.argv[1]).write_text(PREFIX + "".join(pieces), encoding="utf-8")
