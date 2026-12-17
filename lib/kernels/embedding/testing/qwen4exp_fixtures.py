# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Signed scalar witnesses for the Qwen4Exp embedding publication path."""

from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[2]).parent))
from iq2_s_fixtures import weights as iq2_weights
from iq3_s_fixtures import helpers, weights as iq3_weights
from mxfp4_fixtures import weights as mx_weights

WIDTH = 512
VOCABULARY = 256
ROWS = 5
STREAMS = 4
GUARD = 16
IDS = (0, VOCABULARY - 1, -1, VOCABULARY, -99)
ACTIVE = 4

HEADER = f"""// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
config.def @loom_port.model.hidden_size = {WIDTH} : index
config.def @loom_port.model.vocabulary_size = {VOCABULARY} : index
config.def @loom_port.model.token_capacity = {ROWS} : index

template.decl @qwen4exp.embedding_rows(%streams: index, %tag: index, %epoch: buffer, %ids: buffer, %weight: buffer, %output: buffer)

kernel.def @qwen4exp_embedding_fixture(%tag: index) {{
  %rows = index.constant {ROWS} : index
  %threads = index.constant 128 : index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%threads, %one, %one) : index
}} launch(%tag: index, %epoch: buffer, %ids: buffer, %weight: buffer, %output: buffer) {{
  %streams = index.constant {STREAMS} : index
  template.apply<@qwen4exp.embedding_rows>(%streams, %tag, %epoch, %ids, %weight, %output) : (index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""


def f16_weights():
    wire, logical = bytearray(), []
    for row in range(2):
        values = [
            (-1 if (row + column) % 2 else 1)
            * (257 + (column * 7 + row * 19) % 514)
            / 512
            for column in range(WIDTH)
        ]
        encoded = struct.pack(f"<{WIDTH}e", *values)
        wire.extend(encoded)
        logical.append(struct.unpack(f"<{WIDTH}e", encoded))
    return wire, logical


def bf16(values):
    result = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        result.extend(struct.pack("<H", rounded))
    return bytes(result)


def fixture(h, tag, weights, rows):
    name = f"qwen4exp_embedding_codec{tag}"
    stride = len(weights) // 2
    weight_size = VOCABULARY * stride
    row_size = 2 * WIDTH * STREAMS
    output_size = ROWS * row_size
    expected = bf16(list(rows[0]) * STREAMS + list(rows[1]) * STREAMS)
    expected += bytes((ACTIVE - 2) * row_size)
    ids = struct.pack(f"<{ROWS}i", *IDS)
    count = struct.pack("<3i", ACTIVE, 0, 0)
    parts = [
        h.bank(name + ".first", weights[:stride]),
        h.bank(name + ".last", weights[stride:]),
        h.bank(name + ".ids", ids),
        h.bank(name + ".epoch", count),
        h.bank(name + ".gold", expected),
        f"func.def @{name}.init(%weight:buffer,%ids:buffer,%epoch:buffer) {{\n",
        f"""  %zero = index.constant 0 : offset
  %stride = index.constant {stride} : offset
  %last_offset = index.constant {weight_size - stride} : offset
  %first = global.load @{name}.first : buffer
  %last = global.load @{name}.last : buffer
  buffer.copy %first[%zero], %weight[%zero], %stride
  buffer.copy %last[%zero], %weight[%last_offset], %stride
""",
        h.copy_body(name + ".ids", "ids", len(ids), "i8"),
        h.copy_body(name + ".epoch", "epoch", len(count), "i8"),
        "  func.return\n}\n",
        f"func.def @{name}.expected(%weight:buffer,%ids:buffer,%epoch:buffer,%out:buffer) {{\n",
        h.copy_body(name + ".gold", "out", len(expected), "i8"),
        "  func.return\n}\n",
    ]
    parts.append(
        f"""command.def @{name}.actual() launch(%weight:buffer,%ids:buffer,%epoch:buffer,%out:buffer) {{
  %tag = index.constant {tag} : index
  kernel.launch @qwen4exp_embedding_fixture[%tag](%tag,%epoch,%ids,%weight,%out) : [index](index,buffer,buffer,buffer,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %bank = check.generate.fill value(-31) : tensor<{weight_size + GUARD * 2}xi8>
    %weight = check.tensor.view %bank offset({GUARD}) : tensor<{weight_size + GUARD * 2}xi8> -> tensor<{weight_size}xi8>
    %ids = check.generate.fill value(91) : tensor<{ROWS}xi32>
    %epoch = check.generate.fill value(91) : tensor<3xi32>
    check.generate<@{name}.init>(%weight,%ids,%epoch) : (tensor<{weight_size}xi8>,tensor<{ROWS}xi32>,tensor<3xi32>) -> ()
    %owner = check.generate.fill value(99) : tensor<{output_size + GUARD * 2}xi8>
    %out = check.tensor.view %owner offset({GUARD}) : tensor<{output_size + GUARD * 2}xi8> -> tensor<{output_size}xi8>
    check.compare<@{name}.actual,@{name}.expected>(%weight,%ids,%epoch,%out) : (tensor<{weight_size}xi8>,tensor<{ROWS}xi32>,tensor<3xi32>,tensor<{output_size}xi8>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<{output_size + GUARD * 2}xi8>
      check.expect.bitwise actual(%bank) expected(%bank) : tensor<{weight_size + GUARD * 2}xi8>
      check.expect.bitwise actual(%ids) expected(%ids) : tensor<{ROWS}xi32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<3xi32>
    }}
  }}
  check.return
}}
"""
    )
    return "".join(parts)


def main():
    h = helpers(sys.argv[1])
    payloads = (
        (1, f16_weights()),
        (21, iq3_weights(h, WIDTH, 2)),
        (22, iq2_weights(h, WIDTH, 2)),
        (39, mx_weights(WIDTH, 2)),
    )
    Path(sys.argv[3]).write_text(
        HEADER + "".join(fixture(h, tag, wire, rows) for tag, (wire, rows) in payloads)
    )


if __name__ == "__main__":
    main()
