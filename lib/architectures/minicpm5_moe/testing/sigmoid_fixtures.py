#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar anchors for MiniCPM5 per-channel attention gating."""

import math
from pathlib import Path
import struct
import sys


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bank(name, values):
    data = b"".join(struct.pack("<f", value) for value in values).hex()
    return f'global.rodata.def @minicpm5.test.{name} = bytes("{data}")\n'


def copy(name, argument, count):
    return f"""  %{argument}_bank = global.load @minicpm5.test.{name} : buffer
  %{argument}_source = buffer.view %{argument}_bank[%origin] : buffer -> view<{count}xf32>
  %{argument}_target = buffer.view %{argument}[%origin] : buffer -> view<{count}xf32>
  %{argument}_size = index.constant {count} : index
  scf.for %i = [%zero to %{argument}_size step %one] {{
    %value = view.load %{argument}_source[%i] : view<{count}xf32> -> f32
    view.store %value, %{argument}_target[%i] : f32, view<{count}xf32>
  }}
"""


rows = 3
width = 128
size = rows * width
anchors = [-10.0, -2.0, -0.125, 0.0, 0.125, 2.0, 10.0]
lines = [
    "kernel.decl @minicpm5_moe.sigmoid(%rows:index,%width:index) launch(%rows:index,%width:index,%count:buffer,%input:buffer,%output:buffer)"
]
for requested in [0, 2, 4]:
    active = requested if 0 < requested <= rows else 0
    values = [
        f32(anchors[i % len(anchors)]) if i < active * width else math.nan
        for i in range(size)
    ]
    expected = [0.0] * size
    for i in range(active * width):
        expected[i] = f32(1.0 / (1.0 + math.exp(-values[i])))
    name = f"sigmoid_{requested}"
    lines += [bank(name + "_input", values), bank(name + "_expected", expected)]
    common = """  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %origin = index.constant 0 : offset
"""
    lines.append(
        f"func.def @minicpm5.test.{name}.init(%count:buffer,%input:buffer,%output:buffer) {{\n"
        + common
        + copy(name + "_input", "input", size)
        + "  func.return\n}\n"
    )
    lines.append(
        f"func.def @minicpm5.test.{name}.expected(%count:buffer,%input:buffer,%output:buffer) {{\n"
        + common
        + copy(name + "_expected", "output", size)
        + "  func.return\n}\n"
    )
    lines.append(
        f"""command.def @minicpm5.test.{name}.actual() launch(%count:buffer,%input:buffer,%output:buffer) {{
  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  kernel.launch @minicpm5_moe.sigmoid[%rows,%width](%rows,%width,%count,%input,%output) : [index,index](index,index,buffer,buffer,buffer)
  command.return
}}
check.scenario @minicpm5.{name} {{
 check.trial[1](%trial:index,%entropy:check.entropy) {{
  %count = check.generate.fill value({requested}) : tensor<3xi32>
  %input = check.generate.fill value(99.0) : tensor<{size}xf32>
  %storage = check.generate.fill value(-77.0) : tensor<{size + 8}xf32>
  %output = check.tensor.view %storage offset(16) : tensor<{size + 8}xf32> -> tensor<{size}xf32>
  %prefix = check.tensor.view %storage offset(0) : tensor<{size + 8}xf32> -> tensor<4xf32>
  %suffix = check.tensor.view %storage offset({4 * (size + 4)}) : tensor<{size + 8}xf32> -> tensor<4xf32>
  check.generate<@minicpm5.test.{name}.init>(%count,%input,%output) : (tensor<3xi32>,tensor<{size}xf32>,tensor<{size}xf32>) -> ()
  check.compare<@minicpm5.test.{name}.actual,@minicpm5.test.{name}.expected>(%count,%input,%output) : (tensor<3xi32>,tensor<{size}xf32>,tensor<{size}xf32>) -> () {{
   check.expect.approximate actual(%output) expected(%output) atol(0.00002) rtol(0.00002) nan(same) : tensor<{size}xf32>,tensor<{size}xf32>
   check.expect.bitwise actual(%input) expected(%input) : tensor<{size}xf32>
   check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
   check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
   check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
  }}
 }}
 check.return
}}"""
    )

Path(sys.argv[1]).write_text("\n".join(lines) + "\n")
