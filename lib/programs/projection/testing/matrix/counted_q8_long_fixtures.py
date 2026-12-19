#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent Q8 WMMA witnesses and matched long-prefill benchmark cuts."""

from pathlib import Path
from struct import pack
import sys

from canonical_fixtures import bank, fixture_config
from preparation_subjects_fixtures import scenario

HEADER = """kernel.decl @llm.platform.q8_integer_m256(%rows: index, %K: index, %N: index) launch(%rows_arg: index, %K_arg: index, %N_arg: index, %packed: buffer, %weight: buffer, %output: buffer)
kernel.decl @llm.platform.q8_integer_m256_banded(%rows: index, %K: index, %N: index) launch(%rows_arg: index, %K_arg: index, %N_arg: index, %packed: buffer, %weight: buffer, %output: buffer)
command.decl @llm.projection.counted_bf16_q8(%rows: index, %K: index, %N: index, %weight_base: offset) launch(%count: buffer, %input: buffer, %weight: buffer, %output: buffer)
template.decl @llm.platform.projection.launch_counted_q8_m256(%layout: index, %active: index, %rows: index, %K: index, %N: index, %bytes: index, %packed: buffer, %weight: view<[%bytes]xi8>, %output: buffer)
"""


def bench(k, n, label, *, packed=False, repeated=False, rows=2048):
    step = 512 if repeated else rows
    input_size = step * k * 9 // 8 if packed else step * k
    output_size = step * n
    inputs = "i8" if packed else "bf16"
    outputs = "f32" if packed else "bf16"
    weight_size = k * n // 32 * 34
    command = f"""  %origin = index.constant 0 : offset
  %rows = index.constant {step} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
"""
    for i in range(rows // step):
        command += f"""  %in_{i} = index.constant {input_size*i*(1 if packed else 2)} : offset
  %out_{i} = index.constant {output_size*i*(4 if packed else 2)} : offset
  %x_{i} = buffer.view %input[%in_{i}] : buffer -> view<{input_size}x{inputs}>
  %y_{i} = buffer.view %output[%out_{i}] : buffer -> view<{output_size}x{outputs}>
"""
        if packed:
            kernel = "q8_integer_m256_banded" if step >= 1024 else "q8_integer_m256"
            command += f"""  kernel.launch @llm.platform.{kernel}[%rows, %k, %n](%rows, %k, %n, %x_{i}, %weight, %y_{i}) : [index, index, index](index, index, index, view<{input_size}xi8>, buffer, view<{output_size}xf32>)
"""
        else:
            count = "half" if repeated or rows == 512 else "count"
            command += f"""  command.launch @llm.projection.counted_bf16_q8[%rows, %k, %n, %origin](%{count}, %x_{i}, %weight, %y_{i}) : [index, index, index, offset](buffer, view<{input_size}xbf16>, buffer, view<{output_size}xbf16>)
"""
    data = [
        (
            "input",
            "i8" if packed else "f16",
            input_size * rows // step,
            40 if packed else 0.75,
        ),
        ("weight", "i8", weight_size, 40),
        ("output", "f32" if packed else "f16", rows * n, -9.0),
    ]
    if not packed:
        data += [("count", "i32", 3, 2048), ("half", "i32", 3, 512)]
    return scenario(
        f"{label}_k{k}_n{n}",
        data,
        {},
        {},
        command,
        benchmark=True,
        unchecked=("output",),
    ).replace("xf16", "xbf16")


def activation_packet(row, groups):
    return b"".join(
        b"".join(pack("<ee", 1 / 32, sum(block) / 32) for block in row[j : j + 4])
        + b"".join(pack("<32b", *block) for block in row[j : j + 4])
        for j in range(0, groups, 4)
    )


def golden(rows, active):
    # Dyadic scales keep every K32 product and the F32 running sum exact.
    k, n = 256, 128
    a = [
        [[(7 * r + 3 * b + j) % 31 - 15 for j in range(32)] for b in range(k // 32)]
        for r in range(17)
    ]
    w = [
        [
            [(11 * c + 7 * b + 5 * j) % 37 - 18 for j in range(32)]
            for b in range(k // 32)
        ]
        for c in range(n)
    ]
    packets = [activation_packet(row, k // 32) for row in a]
    weights = b"".join(
        pack("<e32b", (1 + b % 3) / 64, *block)
        for column in w
        for b, block in enumerate(column)
    )
    answer = [
        b"".join(
            pack(
                "<f",
                sum(
                    (1 + b % 3) * sum(x * y for x, y in zip(ab, wb))
                    for b, (ab, wb) in enumerate(zip(row, column))
                )
                / 2048,
            )
            for column in w
        )
        for row in a
    ]
    inputs = {
        "input": b"".join(packets[r % 17] for r in range(rows)),
        "weight": weights,
    }
    outputs = {
        "output": b"".join(answer[r % 17] for r in range(active))
        + pack("<f", -9.0) * ((rows - active) * n)
    }
    command = f"""  %active = index.constant {active} : index
  %rows = index.constant {rows} : index
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %layout = index.constant 0 : index
  %origin = index.constant 0 : offset
  %bytes = index.constant {len(weights)} : index
  %matrix = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.platform.projection.launch_counted_q8_m256>(%layout, %active, %rows, %k, %n, %bytes, %input, %matrix, %output) : (index, index, index, index, index, index, buffer, view<[%bytes]xi8>, buffer)
"""
    return scenario(
        f"q8_counted_m{rows}_a{active}",
        [
            ("input", "i8", rows * k // 128 * 144, 40),
            ("weight", "i8", len(weights), 40),
            ("output", "f32", rows * n, -9.0),
        ],
        inputs,
        outputs,
        command,
    )


QKV_HEADER = """template.decl @llm.projection.matrix_qkv_input(%packed: i1, %C: index, %K: index, %N: index, %V: index, %qt: index, %kt: index, %vt: index, %qb: index, %kb: index, %vb: index, %count: buffer, %input: buffer, %qw: view<[%qb]xi8>, %kw: view<[%kb]xi8>, %vw: view<[%vb]xi8>, %q: buffer, %k: buffer, %v: buffer)
template.decl @llm.platform.projection.m256_enabled() -> (i1)
template.def<@llm.platform.projection.m256_enabled> priority(50) @q8_qkv_fixture_enable_m256() -> (i1) {
  %enabled = scalar.constant true : i1
  template.return %enabled : i1
}
"""


def qkv_golden(rows):
    width, columns = 2048, 512
    buffers = [("count", "i32", 3, rows), ("input", "f32", rows * width, -9.0)]
    activations = (127 / 128, -127 / 128)
    inputs = {
        "input": b"".join(pack("<f", activations[r % 2]) * width for r in range(rows)),
    }
    outputs = {}
    weight_size = width * columns // 32 * 34
    launch = f"""  %C = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %bytes = index.constant {weight_size} : index
  %origin = index.constant 0 : offset
  %tag = index.constant 8 : index
  %raw = scalar.constant false : i1
"""
    for i, role in enumerate(("query", "key", "value")):
        code = [(c + i) % 7 - 3 for c in range(columns)]
        weights = b"".join(
            (pack("<e", 1 / 32) + pack("<b", v) * 32) * (width // 32) for v in code
        )
        inputs[f"{role}_weight"] = weights
        products = [
            b"".join(pack("<f", x * width * v / 32) for v in code) for x in activations
        ]
        outputs[role] = b"".join(products[r % 2] for r in range(rows))
        buffers.extend(
            [
                (f"{role}_weight", "i8", weight_size, -12),
                (role, "f32", rows * columns, -91.0),
            ]
        )
        launch += f"  %{role}_view = buffer.view %{role}_weight[%origin] : buffer -> view<[%bytes]xi8>\n"
    launch += """  template.apply<@llm.projection.matrix_qkv_input>(%raw,%C,%K,%N,%N,%tag,%tag,%tag,%bytes,%bytes,%bytes,%count,%input,%query_view,%key_view,%value_view,%query,%key,%value) : (i1,index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,view<[%bytes]xi8>,view<[%bytes]xi8>,buffer,buffer,buffer)
"""
    return scenario(
        f"q8_shared_qkv_m{rows}",
        buffers,
        inputs,
        outputs,
        launch,
        benchmark=True,
        approximate=("query", "key", "value"),
    )


Q6_HEADER = """template.decl @llm.projection.matrix(%C: index, %K: index, %N: index, %tag: index, %bytes: index, %count: buffer, %input: buffer, %weight: view<[%bytes]xi8>, %output: buffer)
"""


def q6_decode_golden(width):
    rows, columns = 16, 2560
    blocks = columns * width // 256
    weight_size = blocks * 210
    const_block = (
        bytes([0x11]) * 128 + bytes([0xAA]) * 64 + bytes([1]) * 16 + pack("<e", 1 / 32)
    )
    values = (127 / 128, -127 / 128)
    name = f"q6_split_decode_k{width}"
    init = f"""  %origin = index.constant 0 : offset
  %step = index.constant 1 : index
  %begin = index.constant 0 : index
  %blocks = index.constant {blocks} : index
  %size = index.constant 210 : offset
  %data = global.load @{name}.weight_block : buffer
  scf.for %i = [%begin to %blocks step %step] {{
    %dst = index.scale %i, %size : index, offset -> offset
    buffer.copy %data[%origin], %weight[%dst], %size
  }}
"""
    command = f"""  %C = index.constant {rows} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %bytes = index.constant {weight_size} : index
  %origin = index.constant 0 : offset
  %tag = index.constant 14 : index
  %matrix = buffer.view %weight[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.projection.matrix>(%C, %K, %N, %tag, %bytes, %count, %input, %matrix, %output) : (index,index,index,index,index,buffer,buffer,view<[%bytes]xi8>,buffer)
"""
    return bank(f"{name}.weight_block", const_block) + scenario(
        name,
        [
            ("count", "i32", 3, rows),
            ("input", "f32", rows * width, -9.0),
            ("weight", "i8", weight_size, -23),
            ("output", "f32", rows * columns, -91.0),
        ],
        {"input": b"".join(pack("<f", values[r % 2]) * width for r in range(rows))},
        {
            "output": b"".join(
                pack("<f", values[r % 2] * width / 32) * columns for r in range(rows)
            )
        },
        command,
        benchmark=True,
        initializers=init,
        approximate=("output",),
    )


def main(checks, benchmarks):
    text = [HEADER, fixture_config(groups=8192)]
    for rows, active in (
        (512, 512),
        (1024, 1024),
        (1792, 1536),
        (2048, 512),
        (2048, 1280),
        (2048, 1536),
        (2048, 2048),
    ):
        text.append(golden(rows, active))
    text.extend([QKV_HEADER, qkv_golden(256), qkv_golden(512), Q6_HEADER])
    for width in (256, 4096, 7680, 8192, 10240, 10752):
        text.append(q6_decode_golden(width))
    Path(checks).write_text("".join(text))
    text = [HEADER]
    # Qwen4 QKV, recurrent output, and narrow K/V projections. The raw
    # benchmark isolates one WMMA product; the counted route includes both
    # products, activation packing, and BF16 publication.
    for k, n in ((2048, 12288), (4096, 2048), (2048, 512)):
        for mode in (False, True):
            prefix = "wmma" if mode else "counted"
            text.append(bench(k, n, f"{prefix}_m2048", packed=mode))
            text.append(bench(k, n, f"{prefix}_4xm512", packed=mode, repeated=True))
            text.append(bench(k, n, f"{prefix}_m512", packed=mode, rows=512))
    Path(benchmarks).write_text("".join(text))


if __name__ == "__main__":
    main(*sys.argv[1:])
