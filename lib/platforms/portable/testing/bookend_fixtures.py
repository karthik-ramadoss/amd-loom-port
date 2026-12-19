#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Generate independent embedding/RMSNorm and greedy-reduction fixtures."""

import math
from pathlib import Path
import struct
import sys

ROWS = 2
HIDDEN = 256
EPSILON = 1.0e-5
IDS = (1, 0)
GAMMA = [1.0 + ((column % 11) - 5) / 32.0 for column in range(HIDDEN)]


def half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def q4k_row(seed):
    scales = [1 + (11 * group + seed) % 63 for group in range(8)]
    minima = [1 + (7 * group + 2 * seed) % 63 for group in range(8)]
    metadata = bytearray(12)
    for group in range(4):
        metadata[group] = scales[group] | ((scales[group + 4] >> 4) << 6)
        metadata[group + 4] = minima[group] | ((minima[group + 4] >> 4) << 6)
        metadata[group + 8] = (scales[group + 4] & 15) | ((minima[group + 4] & 15) << 4)
    codes = [(7 * depth + depth // 32 + seed) % 16 for depth in range(256)]
    encoded = bytes(
        codes[group * 32 + lane] | (codes[(group + 1) * 32 + lane] << 4)
        for group in range(0, 8, 2)
        for lane in range(32)
    )
    scale, minimum = half((seed + 1) / 256), half((seed + 2) / 128)
    decoded = [
        scale * scales[depth // 32] * code - minimum * minima[depth // 32]
        for depth, code in enumerate(codes)
    ]
    return struct.pack("<ee", scale, minimum) + metadata + encoded, decoded


def format_rows(name):
    decoded = []
    wire = bytearray()
    if name == "f16":
        for row in range(2):
            values = [
                half(((column * 13 + row * 7) % 41 - 20) / 16)
                for column in range(HIDDEN)
            ]
            wire.extend(struct.pack("<256e", *values))
            decoded.append(values)
        return 1, bytes(wire), decoded
    if name == "q8_0":
        for row in range(2):
            values = []
            for block in range(8):
                scale = half((row + 1) * (block + 1) / 128)
                codes = [
                    ((column * 17 + block * 5 + row * 3) % 255) - 127
                    for column in range(32)
                ]
                wire.extend(struct.pack("<e32b", scale, *codes))
                values.extend(scale * code for code in codes)
            decoded.append(values)
        return 8, bytes(wire), decoded
    if name == "q4_k":
        rows = [q4k_row(seed) for seed in range(2)]
        return 12, b"".join(row[0] for row in rows), [row[1] for row in rows]
    if name == "q6_k":
        for row in range(2):
            scales = [((index * 5 + row * 3) % 15) + 1 for index in range(16)]
            delta = half((row + 1) / 64)
            wire.extend(bytes(128 + 64))
            wire.extend(struct.pack("<16b", *scales))
            wire.extend(struct.pack("<e", delta))
            values = []
            for group in range(8):
                for packet in range(8):
                    coefficient = scales[2 * group + packet // 4] * delta
                    values.extend([-32.0 * coefficient] * 4)
            decoded.append(values)
        return 14, bytes(wire), decoded
    raise ValueError(name)


def blob(name, data):
    return f'global.rodata.def @{name} = bytes("{data.hex()}")'


def embedding_case(name, scale):
    tag, weights, decoded = format_rows(name)
    residual = [[value * scale for value in decoded[token]] for token in IDS]
    normalized = []
    for row in residual:
        inverse = 1.0 / math.sqrt(
            math.fsum(value * value for value in row) / HIDDEN + EPSILON
        )
        normalized.append(
            [value * inverse * gamma for value, gamma in zip(row, GAMMA, strict=True)]
        )
    residual_bytes = struct.pack("<512f", *(value for row in residual for value in row))
    normalized_bytes = struct.pack(
        "<512f", *(value for row in normalized for value in row)
    )
    gamma_bytes = struct.pack("<256f", *GAMMA)
    ids_bytes = struct.pack("<2i", *IDS)
    prefix = f"portable_bookends.{name}"
    return f"""
{blob(prefix + '.weights', weights)}
{blob(prefix + '.gamma', gamma_bytes)}
{blob(prefix + '.ids', ids_bytes)}
{blob(prefix + '.residual', residual_bytes)}
{blob(prefix + '.normalized', normalized_bytes)}

func.def @{prefix}.init(%ids: buffer, %weight: buffer, %gamma: buffer) {{
  %zero = index.constant 0 : offset
  %ids_bytes = index.constant {len(ids_bytes)} : offset
  %weight_bytes = index.constant {len(weights)} : offset
  %gamma_bytes = index.constant {len(gamma_bytes)} : offset
  %ids_data = global.load @{prefix}.ids : buffer
  %weight_data = global.load @{prefix}.weights : buffer
  %gamma_data = global.load @{prefix}.gamma : buffer
  buffer.copy %ids_data[%zero], %ids[%zero], %ids_bytes
  buffer.copy %weight_data[%zero], %weight[%zero], %weight_bytes
  buffer.copy %gamma_data[%zero], %gamma[%zero], %gamma_bytes
  func.return
}}

command.def @{prefix}.actual() launch(%epoch: buffer, %count: buffer, %ids: buffer, %weight: buffer, %gamma: buffer, %residual: buffer, %normalized: buffer) {{
  %rows = index.constant {ROWS} : index
  %hidden = index.constant {HIDDEN} : index
  %vocab = index.constant 2 : index
  %tag = index.constant {tag} : index
  %origin = index.constant 12 : offset
  %scale = scalar.constant {scale!r} : f32
  %epsilon = scalar.constant {EPSILON!r} : f32
  kernel.launch @llm.portable.embedding_first_rmsnorm[%rows](%hidden, %vocab, %tag, %origin, %scale, %epsilon, %epoch, %count, %ids, %weight, %gamma, %residual, %normalized) : [index](index, index, index, offset, f32, f32, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}}

func.def @{prefix}.expected(%epoch: buffer, %count: buffer, %ids: buffer, %weight: buffer, %gamma: buffer, %residual: buffer, %normalized: buffer) {{
  %zero = index.constant 0 : offset
  %bytes = index.constant {len(residual_bytes)} : offset
  %residual_data = global.load @{prefix}.residual : buffer
  %normalized_data = global.load @{prefix}.normalized : buffer
  buffer.copy %residual_data[%zero], %residual[%zero], %bytes
  buffer.copy %normalized_data[%zero], %normalized[%zero], %bytes
  func.return
}}

check.scenario @{prefix} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %epoch = check.generate.fill value(0) : tensor<8xi32>
    %count = check.generate.fill value(2) : tensor<3xi32>
    %ids = check.generate.fill value(-1) : tensor<2xi32>
    %weight = check.generate.fill value(-23) : tensor<{len(weights)}xi8>
    %gamma = check.generate.fill value(-99.0) : tensor<256xf32>
    %residual = check.generate.fill value(-777.0) : tensor<520xf32>
    %normalized = check.generate.fill value(-888.0) : tensor<520xf32>
    check.generate<@{prefix}.init>(%ids, %weight, %gamma) : (tensor<2xi32>, tensor<{len(weights)}xi8>, tensor<256xf32>) -> ()
    %residual_value = check.tensor.view %residual offset(0) : tensor<520xf32> -> tensor<512xf32>
    %residual_guard = check.tensor.view %residual offset(2048) : tensor<520xf32> -> tensor<8xf32>
    %normalized_value = check.tensor.view %normalized offset(0) : tensor<520xf32> -> tensor<512xf32>
    %normalized_guard = check.tensor.view %normalized offset(2048) : tensor<520xf32> -> tensor<8xf32>
    check.compare<@{prefix}.actual, @{prefix}.expected>(%epoch, %count, %ids, %weight, %gamma, %residual, %normalized) : (tensor<8xi32>, tensor<3xi32>, tensor<2xi32>, tensor<{len(weights)}xi8>, tensor<256xf32>, tensor<520xf32>, tensor<520xf32>) -> () {{
      check.expect.approximate actual(%residual_value) expected(%residual_value) atol(0.00001) rtol(0.00001) nan(same) : tensor<512xf32>, tensor<512xf32>
      check.expect.approximate actual(%normalized_value) expected(%normalized_value) atol(0.0005) rtol(0.0005) nan(same) : tensor<512xf32>, tensor<512xf32>
      check.expect.bitwise actual(%residual_guard) expected(%residual_guard) : tensor<8xf32>
      check.expect.bitwise actual(%normalized_guard) expected(%normalized_guard) : tensor<8xf32>
      check.expect.bitwise actual(%weight) expected(%weight) : tensor<{len(weights)}xi8>
      check.expect.bitwise actual(%gamma) expected(%gamma) : tensor<256xf32>
    }}
  }}
  check.return
}}

check.benchmark<@{prefix}> @bench_{prefix}
"""


def argmax_case(vocab, *, late_winner=False):
    partials = (vocab + 4095) // 4096
    winner = vocab - 7 if late_winner else 17
    first_score = 98.0 if late_winner else 99.0
    suffix = "_late" if late_winner else ""
    prefix = f"portable_bookends.argmax_v{vocab}{suffix}"
    return f"""
func.def @{prefix}.init(%logits: buffer) {{
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %one = index.constant 1 : index
  %vocab = index.constant {vocab} : index
  %view = buffer.view %logits[%origin] : buffer -> view<{vocab}xf32>
  scf.for %i = [%zero to %vocab step %one] {{
    %word = index.rem %i, %vocab : index
    %i32 = index.cast %word : index to i32
    %value = scalar.sitofp %i32 : i32 to f32
    %scale = scalar.constant 0.000001 : f32
    %small = scalar.mulf %value, %scale : f32
    view.store %small, %view[%i] : f32, view<{vocab}xf32>
  }}
  %maximum = scalar.constant 99.0 : f32
  %first_score = scalar.constant {first_score} : f32
  view.store %first_score, %view[17] : f32, view<{vocab}xf32>
  view.store %maximum, %view[{vocab - 7}] : f32, view<{vocab}xf32>
  func.return
}}

command.def @{prefix}.actual() launch(%logits: buffer, %token: buffer) {{
  %one = index.constant 1 : index
  %vocab = index.constant {vocab} : index
  %partial_bytes = index.constant {partials * 4} : offset
  %partial_logits = buffer.alloca<global> align(256) %partial_bytes : buffer
  %partial_ids = buffer.alloca<global> align(256) %partial_bytes : buffer
  kernel.launch @qwen38_greedy_argmax_partial_rows_f32[%one, %vocab](%one, %vocab, %logits, %partial_logits, %partial_ids) : [index, index](index, index, buffer, buffer, buffer)
  kernel.launch @qwen38_greedy_argmax_reduce_rows_f32[%one, %vocab](%one, %vocab, %partial_logits, %partial_ids, %token) : [index, index](index, index, buffer, buffer, buffer)
  command.return
}}

func.def @{prefix}.expected(%logits: buffer, %token: buffer) {{
  %origin = index.constant 0 : offset
  %out = buffer.view %token[%origin] : buffer -> view<4xi32>
  %id = scalar.constant {winner} : i32
  view.store %id, %out[0] : i32, view<4xi32>
  func.return
}}

check.scenario @{prefix} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %logits = check.generate.fill value(-99.0) : tensor<{vocab}xf32>
    %token = check.generate.fill value(-1) : tensor<4xi32>
    check.generate<@{prefix}.init>(%logits) : (tensor<{vocab}xf32>) -> ()
    check.compare<@{prefix}.actual, @{prefix}.expected>(%logits, %token) : (tensor<{vocab}xf32>, tensor<4xi32>) -> () {{
      check.expect.bitwise actual(%logits) expected(%logits) : tensor<{vocab}xf32>
      check.expect.bitwise actual(%token) expected(%token) : tensor<4xi32>
    }}
  }}
  check.return
}}

check.benchmark<@{prefix}> @bench_{prefix}
"""


def main(output):
    header = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.portable.embedding_first_rmsnorm(%rows: index) launch(%hidden: index, %vocabulary: index, %tag: index, %control_origin: offset, %scale: f32, %epsilon: f32, %epoch: buffer, %count: buffer, %ids: buffer, %weight: buffer, %gamma: buffer, %residual: buffer, %normalized: buffer)
kernel.decl @qwen38_greedy_argmax_partial_rows_f32(%rows: index, %vocab: index) launch(%rows_arg: index, %vocab_arg: index, %logits: buffer, %partial_logits: buffer, %partial_ids: buffer)
kernel.decl @qwen38_greedy_argmax_reduce_rows_f32(%rows: index, %vocab: index) launch(%rows_arg: index, %vocab_arg: index, %partial_logits: buffer, %partial_ids: buffer, %token: buffer)
config.def @qwen38.greedy_argmax.output_capacity = 262208 : index
"""
    sections = [header]
    sections.extend(
        embedding_case(name, 16.0 if name == "q4_k" else 1.0)
        for name in ("f16", "q8_0", "q4_k", "q6_k")
    )
    sections.extend(argmax_case(vocab) for vocab in (32003, 128257, 262144))
    sections.append(argmax_case(262208, late_winner=True))
    Path(output).write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
