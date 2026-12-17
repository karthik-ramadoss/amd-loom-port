#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent adjacent-pair anchors for compact heads and deep KV planes."""

import math
from pathlib import Path
import struct
import sys


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def rodata(name, values, kind="f"):
    return (
        f'global.rodata.def @{name} = bytes("'
        + b"".join(struct.pack("<" + kind, v) for v in values).hex()
        + '")'
    )


def emit(head, layer):
    qh, kh = (32, 8) if head == 64 else (8, 2)
    query_width, kv_width = qh * head, kh * head
    pairs = head // 2
    layer_count = layer + 1
    cache_halves = layer_count * 2 * 128 * kv_width + 32
    last_plane_guard = (cache_halves - 16) * 2
    untouched = 32 + (2 * layer * 128 + 32) * kv_width * 2
    step = f32(500000.0 ** (-2.0 / head))
    factors = [f32(1 + (i % 5) / 4) for i in range(pairs)]
    lines = [
        f"""config.def @loom_port.model.query_heads = {qh} : index
config.def @loom_port.model.kv_heads = {kh} : index
config.def @loom_port.model.head_size = {head} : index
config.def @loom_port.model.kv_size = {kv_width} : index
config.def @loom_port.model.layer_count = {layer_count} : index
config.def @loom_port.model.rotary_step = {step!r} : f32
config.def @loom_port.attention.cache_capacity = 128 : index
config.def @loom_port.attention.pool_capacity = 128 : index
kernel.decl @llama32_rotary_query(%rows: index) launch(%kind: index, %origin: offset, %begin: index, %control: buffer, %factors: buffer, %input: buffer, %output: buffer)
kernel.decl @llama32_publish_kv(%rows: index) launch(%layer: index, %base: offset, %kind: index, %origin: offset, %begin: index, %map_origin: offset, %control: buffer, %map: buffer, %factors: buffer, %key: buffer, %value: buffer, %cache: buffer)
""",
        rodata("h64.factors", factors),
    ]
    for rows in ([1, 8, 17] if head == 64 else [1, 17]):
        for position in ([0, 7, 63] if head == 64 else [63]):
            active = min(rows, 2)
            name = f"h{head}_l{layer}_r{rows}_p{position}"
            q = [f32(((i * 7) % 97 - 48) / 32) for i in range(rows * query_width)]
            k = [f32(((i * 11) % 83 - 41) / 32) for i in range(rows * kv_width)]
            v = [f32(((i * 13) % 71 - 35) / 16) for i in range(rows * kv_width)]
            expected_q = [-77.0] * (rows * query_width)
            expected_k = []
            expected_v = []
            for row in range(active):
                for source, heads, dest in [(q, qh, expected_q), (k, kh, expected_k)]:
                    for h in range(heads):
                        for pair in range(pairs):
                            theta = f32(position + row)
                            for _ in range(pair):
                                theta = f32(theta * step)
                            angle = f32(theta / factors[pair])
                            offset = row * heads * head + h * head + pair * 2
                            even, odd = source[offset : offset + 2]
                            a = f32(
                                f32(even * math.cos(angle)) - f32(odd * math.sin(angle))
                            )
                            b = f32(
                                f32(even * math.sin(angle)) + f32(odd * math.cos(angle))
                            )
                            if dest is expected_q:
                                dest[offset : offset + 2] = [a, b]
                            else:
                                dest.extend([a, b])
                expected_v.extend(v[row * kv_width : (row + 1) * kv_width])
            for key, values in [
                ("q", q),
                ("k", k),
                ("v", v),
                ("expected_q", expected_q),
                ("expected_k", expected_k),
                ("expected_v", expected_v),
            ]:
                kind = "e" if key in ("expected_k", "expected_v") else "f"
                lines.append(rodata(f"{name}.{key}", values, kind))
            lines.append(
                f"""func.def @{name}.init(%control: buffer, %map: buffer, %factors: buffer, %q: buffer, %k: buffer, %v: buffer) {{
  %origin = index.constant 0 : offset
  %control_origin = index.constant 4 : offset
  %map_origin = index.constant 8 : offset
  %ctl = buffer.view %control[%control_origin] : buffer -> view<3xi32>
  %mapping = buffer.view %map[%map_origin] : buffer -> view<2xi32>
  %active = scalar.constant {active} : i32
  %position = scalar.constant {position} : i32
  %zero32 = scalar.constant 0 : i32
  %one32 = scalar.constant 1 : i32
  view.store %active, %ctl[0] : i32, view<3xi32>
  view.store %position, %ctl[1] : i32, view<3xi32>
  view.store %one32, %mapping[0] : i32, view<2xi32>
  view.store %zero32, %mapping[1] : i32, view<2xi32>
"""
            )
            for key, count in [
                ("factors", pairs),
                ("q", rows * query_width),
                ("k", rows * kv_width),
                ("v", rows * kv_width),
            ]:
                bank = "h64.factors" if key == "factors" else f"{name}.{key}"
                lines.append(f"""  %{key}_bank = global.load @{bank} : buffer
  %{key}_bytes = index.constant {count * 4} : offset
  buffer.copy %{key}_bank[%origin], %{key}[%origin], %{key}_bytes""")
            lines.append(f"""  func.return
}}
command.def @{name}.actual() launch(%control: buffer, %map: buffer, %factors: buffer, %q: buffer, %k: buffer, %v: buffer, %output: buffer, %cache: buffer) {{
  %rows = index.constant {rows} : index
  %zero = index.constant 0 : index
  %origin = index.constant 4 : offset
  %map_origin = index.constant 8 : offset
  %layer = index.constant {layer} : index
  %base = index.constant 32 : offset
  kernel.launch @llama32_rotary_query[%rows](%zero, %origin, %zero, %control, %factors, %q, %output) : [index](index, offset, index, buffer, buffer, buffer, buffer)
  kernel.launch @llama32_publish_kv[%rows](%layer, %base, %zero, %origin, %zero, %map_origin, %control, %map, %factors, %k, %v, %cache) : [index](index, offset, index, offset, index, offset, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}}
func.def @{name}.expected(%control: buffer, %map: buffer, %factors: buffer, %q: buffer, %k: buffer, %v: buffer, %output: buffer, %cache: buffer) {{
  %origin = index.constant 0 : offset
  %query_bytes = index.constant {rows * query_width * 4} : offset
  %row_bytes = index.constant {kv_width * 2} : offset
  %qbank = global.load @{name}.expected_q : buffer
  buffer.copy %qbank[%origin], %output[%origin], %query_bytes
""")
            for plane, key in [(0, "expected_k"), (1, "expected_v")]:
                lines.append(f"  %{key}_bank = global.load @{name}.{key} : buffer")
                for row in range(active):
                    logical = position + row
                    physical = (1 - logical // 64) * 64 + logical % 64
                    cache_at = (
                        32 + ((2 * layer + plane) * 128 + physical) * kv_width * 2
                    )
                    lines.append(
                        f"""  %{key}_src_{row} = index.constant {row * kv_width * 2} : offset
  %{key}_dst_{row} = index.constant {cache_at} : offset
  buffer.copy %{key}_bank[%{key}_src_{row}], %cache[%{key}_dst_{row}], %row_bytes"""
                    )
            lines.append(f"""  func.return
}}
check.scenario @{name} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %control = check.generate.fill value(91) : tensor<8xi32>
    %map = check.generate.fill value(91) : tensor<8xi32>
    %factor_owner = check.generate.fill value(-99.0) : tensor<{pairs + 8}xf32>
    %factors = check.tensor.view %factor_owner offset(16) : tensor<{pairs + 8}xf32> -> tensor<{pairs}xf32>
    %q = check.generate.fill value(0.0) : tensor<{rows * query_width}xf32>
    %k = check.generate.fill value(0.0) : tensor<{rows * kv_width}xf32>
    %v = check.generate.fill value(0.0) : tensor<{rows * kv_width}xf32>
    %output_owner = check.generate.fill value(-77.0) : tensor<{rows * query_width + 8}xf32>
    %output = check.tensor.view %output_owner offset(16) : tensor<{rows * query_width + 8}xf32> -> tensor<{rows * query_width}xf32>
    %cache = check.generate.fill value(-77.0) : tensor<{cache_halves}xf16>
    %cache_prefix = check.tensor.view %cache offset(0) : tensor<{cache_halves}xf16> -> tensor<16xf16>
    %cache_suffix = check.tensor.view %cache offset({last_plane_guard}) : tensor<{cache_halves}xf16> -> tensor<16xf16>
    %cache_untouched = check.tensor.view %cache offset({untouched}) : tensor<{cache_halves}xf16> -> tensor<{kv_width}xf16>
    %output_prefix = check.tensor.view %output_owner offset(0) : tensor<{rows * query_width + 8}xf32> -> tensor<4xf32>
    %output_suffix = check.tensor.view %output_owner offset({4 * (rows * query_width + 4)}) : tensor<{rows * query_width + 8}xf32> -> tensor<4xf32>
    check.generate<@{name}.init>(%control, %map, %factors, %q, %k, %v) : (tensor<8xi32>, tensor<8xi32>, tensor<{pairs}xf32>, tensor<{rows * query_width}xf32>, tensor<{rows * kv_width}xf32>, tensor<{rows * kv_width}xf32>) -> ()
    check.compare<@{name}.actual, @{name}.expected>(%control, %map, %factors, %q, %k, %v, %output, %cache) : (tensor<8xi32>, tensor<8xi32>, tensor<{pairs}xf32>, tensor<{rows * query_width}xf32>, tensor<{rows * kv_width}xf32>, tensor<{rows * kv_width}xf32>, tensor<{rows * query_width}xf32>, tensor<{cache_halves}xf16>) -> () {{
      check.expect.approximate actual(%output_owner) expected(%output_owner) atol(0.00001) rtol(0.0001) nan(same) : tensor<{rows * query_width + 8}xf32>, tensor<{rows * query_width + 8}xf32>
      check.expect.approximate actual(%cache) expected(%cache) atol(0.002) rtol(0.002) nan(same) : tensor<{cache_halves}xf16>, tensor<{cache_halves}xf16>
      check.expect.bitwise actual(%cache_prefix) expected(%cache_prefix) : tensor<16xf16>
      check.expect.bitwise actual(%cache_suffix) expected(%cache_suffix) : tensor<16xf16>
      check.expect.bitwise actual(%cache_untouched) expected(%cache_untouched) : tensor<{kv_width}xf16>
      check.expect.bitwise actual(%output_prefix) expected(%output_prefix) : tensor<4xf32>
      check.expect.bitwise actual(%output_suffix) expected(%output_suffix) : tensor<4xf32>
      check.expect.bitwise actual(%factor_owner) expected(%factor_owner) : tensor<{pairs + 8}xf32>
      check.expect.bitwise actual(%control) expected(%control) : tensor<8xi32>
      check.expect.bitwise actual(%map) expected(%map) : tensor<8xi32>
      check.expect.bitwise actual(%q) expected(%q) : tensor<{rows * query_width}xf32>
      check.expect.bitwise actual(%k) expected(%k) : tensor<{rows * kv_width}xf32>
      check.expect.bitwise actual(%v) expected(%v) : tensor<{rows * kv_width}xf32>
    }}
  }}
  check.return
}}""")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    head, layer = (
        (int(value) for value in sys.argv[2:]) if len(sys.argv) > 2 else (64, 0)
    )
    Path(sys.argv[1]).write_text(emit(head, layer))
