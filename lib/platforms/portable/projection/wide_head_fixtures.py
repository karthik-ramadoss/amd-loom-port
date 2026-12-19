# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse wide heads with independent F64 references and guarded outputs."""

import sys
from pathlib import Path

from codec_fixtures import bank, dot, pack

SHAPES = (
    (14, 2560, 151936),
    (8, 1152, 262144),
    (14, 1024, 248320),
    (12, 256, 131073),
    (1, 288, 131073),
    (30, 288, 131073),
)

HEADER = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
config.def @qwen38.greedy_argmax.output_capacity = 262208 : index
config.def @ggml.quantize_q8_1_x4.group_capacity = 64 : index
template.decl @llm.platform.output.wide_head(%K: index, %N: index, %tag: index, %B: index, %greedy: i1, %input: buffer, %weight: view<[%B]xi8>, %output: buffer) -> (i1)
template.decl @llm.output.greedy_f32(%hidden: index, %vocab: index, %weight_bytes: index, %policy: index, %weight_tag: index, %control: buffer, %normalized: buffer, %weight: view<[%weight_bytes]xi8>, %token: buffer)
"""


def case(tag, k, n):
    name = f"head_q{tag}_k{k}_v{n}"
    rows = [bank(tag, k, 1, seed) for seed in range(24)]
    # Equal-magnitude signed activations give a matched comparison with the
    # incumbent's packed activation while producing nonzero signed logits.
    for period in (8, 10, 14, 18, 22):
        x = [0.5 if i % period < period // 2 else -0.5 for i in range(k)]
        scored = [(raw, dot(x, decoded[0])) for raw, decoded in rows]
        positive, high = max(scored, key=lambda row: row[1])
        negative, low = min(scored, key=lambda row: row[1])
        if low < 0 < high:
            break
    else:
        raise ValueError(f"fixture lacks signed logits for codec {tag}")
    stride = len(positive)
    weight_bytes = n * stride
    args = f"(tensor<{k}xf32>, tensor<{weight_bytes}xi8>, tensor<3xi32>"
    generate = f"""
    %x = check.generate.fill value(99.0) : tensor<{k}xf32>
    %weights = check.generate.fill value(0) : tensor<{weight_bytes}xi8>
    %count = check.generate.fill value(1) : tensor<3xi32>
    check.generate<@{name}.init>(%x, %weights) : (tensor<{k}xf32>, tensor<{weight_bytes}xi8>) -> ()
"""
    operands = f"""  %zero = index.constant 0 : offset
  %k = index.constant {k} : index
  %n = index.constant {n} : index
  %tag = index.constant {tag} : index
  %policy = index.constant {2 if tag in (1, 30) else 1} : index
  %bytes = index.constant {weight_bytes} : index
  %weight = buffer.view %weights[%zero] : buffer -> view<[%bytes]xi8>"""
    return f"""
global.rodata.def @{name}.x = bytes("{pack("f", x).hex()}")
global.rodata.def @{name}.high = bytes("{positive.hex()}")
global.rodata.def @{name}.low = bytes("{negative.hex()}")

func.def @{name}.init(%x: buffer, %weights: buffer) {{
  %zero = index.constant 0 : offset
  %xb = index.constant {k * 4} : offset
  %rb = index.constant {stride} : offset
  %early = index.constant {17 * stride} : offset
  %last = index.constant {(n - 1) * stride} : offset
  %negative = index.constant {49 * stride} : offset
  %a = global.load @{name}.x : buffer
  %high = global.load @{name}.high : buffer
  %low = global.load @{name}.low : buffer
  buffer.copy %a[%zero], %x[%zero], %xb
  buffer.copy %high[%zero], %weights[%early], %rb
  buffer.copy %high[%zero], %weights[%last], %rb
  buffer.copy %low[%zero], %weights[%negative], %rb
  func.return
}}

command.def public @{name}.greedy() launch(%x: buffer, %weights: buffer, %count: buffer, %output: buffer) {{
{operands}
  template.apply<@llm.output.greedy_f32>(%k, %n, %bytes, %policy, %tag, %count, %x, %weight, %output) : (index, index, index, index, index, buffer, buffer, view<[%bytes]xi8>, buffer)
  command.return
}}

command.def public @{name}.logits() launch(%x: buffer, %weights: buffer, %count: buffer, %output: buffer) {{
{operands}
  %full_logits = scalar.constant false : i1
  %selected = template.apply<@llm.platform.output.wide_head>(%k, %n, %tag, %bytes, %full_logits, %x, %weight, %output) : (index, index, index, index, i1, buffer, view<[%bytes]xi8>, buffer) -> (i1)
  command.return
}}

func.def @{name}.expected_id(%x: buffer, %weights: buffer, %count: buffer, %output: buffer) {{
  %base = index.constant 0 : offset
  %id = buffer.view %output[%base] : buffer -> view<1xi32>
  %winner = scalar.constant 17 : i32
  view.store %winner, %id[0] : i32, view<1xi32>
  func.return
}}

func.def @{name}.expected_logits(%x: buffer, %weights: buffer, %count: buffer, %output: buffer) {{
  %base = index.constant 0 : offset
  %logits = buffer.view %output[%base] : buffer -> view<{n}xf32>
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {n} : index
  %z = scalar.constant 0.0 : f32
  scf.for %i = [%zero to %end step %one] {{
    view.store %z, %logits[%i] : f32, view<{n}xf32>
  }}
  %high = scalar.constant {high:.9e} : f32
  %low = scalar.constant {low:.9e} : f32
  view.store %high, %logits[17] : f32, view<{n}xf32>
  view.store %low, %logits[49] : f32, view<{n}xf32>
  view.store %high, %logits[{n-1}] : f32, view<{n}xf32>
  func.return
}}

check.scenario @{name}.greedy_check {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{generate}
    %owner = check.generate.fill value(-99) : tensor<9xi32>
    %out = check.tensor.view %owner offset(16) : tensor<9xi32> -> tensor<1xi32>
    check.compare<@{name}.greedy, @{name}.expected_id>(%x, %weights, %count, %out) : {args}, tensor<1xi32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<9xi32>
    }}
  }}
  check.return
}}

check.scenario @{name}.logits_check {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{generate}
    %owner = check.generate.fill value(-99.0) : tensor<{n+8}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{n+8}xf32> -> tensor<{n}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{n+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(n+4)*4}) : tensor<{n+8}xf32> -> tensor<4xf32>
    check.compare<@{name}.logits, @{name}.expected_logits>(%x, %weights, %count, %out) : {args}, tensor<{n}xf32>) -> () {{
      check.expect.approximate actual(%out) expected(%out) atol(0.0001) rtol(0.0001) nan(same) : tensor<{n}xf32>, tensor<{n}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
    }}
  }}
  check.return
}}

check.benchmark<@{name}.greedy_check> @bench_{name}.greedy_check
"""


def main(output):
    configs = "".join(
        f"config.def @ggml.linear_{codec}_q8_1_x4.{dimension}_capacity = {size} : index\n"
        for codec in (
            "q4k",
            "q5k",
            "q6k",
            "q8_0",
            "q5_0",
            "q4_0",
            "q4_1",
            "iq4_xs",
            "iq4_nl",
            "q1_0",
            "iq3_s",
            "q3k",
            "q5_1",
            "iq2_s",
        )
        for dimension, size in (("token", 1), ("output", 262144))
    )
    Path(output).write_text(
        HEADER + configs + "".join(case(*shape) for shape in SHAPES)
    )


if __name__ == "__main__":
    main(sys.argv[1])
