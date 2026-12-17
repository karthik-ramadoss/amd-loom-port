#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Quantized first/middle/final-row gathers from independent physical/value anchors."""

from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[2]).parent))
from classic_fixtures import weights as classic_weights
from q3k_fixtures import weights as q3_weights
from q5_1_fixtures import weights
from iq3_s_fixtures import helpers, weights as iq3_s_weights
from iq2_s_fixtures import weights as iq2_s_weights
from mxfp4_fixtures import weights as mxfp4_weights
from ultralow_fixtures import weights as ultralow_weights

h = helpers(sys.argv[1])
text = [
    "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
    "template.decl @llm.embedding.ordinary_f32(%R:index,%H:index,%V:index,%tag:index,%B:index,%co:offset,%epoch:buffer,%count:buffer,%ids:buffer,%weight:view<[%B]xi8>,%out:view<[%R]x[%H]xf32>)\n",
    "template.decl @llm.embedding.gather_f32(%R:index,%H:index,%V:index,%tag:index,%B:index,%ids:buffer,%weight:view<[%B]xi8>,%out:view<[%R]x[%H]xf32>)\n",
]
cases = (
    (7, 32, 3),
    (7, 640, 262144),
    (7, 32768, 3),
    (6, 32, 3),
    (6, 2880, 17),
    (6, 32768, 3),
    (2, 96, 5),
    (11, 8960, 5),
    (21, 512, 5),
    (22, 512, 5),
    (39, 96, 5),
    (39, 8224, 5),
)
if sys.argv[4:] == ["q2_0"]:
    cases = ((42, 64, 3), (42, 192, 5))
for tag, hidden, vocabulary in cases:
    block_width, block_bytes = {
        2: (32, 18),
        6: (32, 22),
        7: (32, 24),
        11: (256, 110),
        21: (256, 110),
        22: (256, 82),
        39: (32, 17),
        42: (64, 18),
    }[tag]
    name = f"codec{tag}_gather_h{hidden}_v{vocabulary}"
    row_bytes = (hidden // block_width) * block_bytes
    total = row_bytes * vocabulary
    ids = (0, vocabulary // 2, vocabulary - 1)
    if tag == 2:
        wire, logical = classic_weights(tag, hidden, 3)
    elif tag == 6:
        wire, logical = h.encoded_weight(tag, hidden, 3)
    elif tag == 7:
        wire, logical = weights(h, hidden, 3)
    elif tag == 21:
        wire, logical = iq3_s_weights(h, hidden, 3)
    elif tag == 22:
        wire, logical = iq2_s_weights(h, hidden, 3)
    elif tag == 39:
        wire, logical = mxfp4_weights(hidden, 3)
    elif tag == 42:
        wire, logical = ultralow_weights(tag, hidden, 3)
    else:
        wire, logical = q3_weights(h, hidden, 3)
    if tag == 6:
        # Positive/negative zero scale verifies multiply-only decoder semantics.
        wire = bytearray(wire)
        for row, scale in ((0, 0.0), (1, -0.0)):
            old = struct.unpack_from("<e", wire, row * row_bytes)[0]
            struct.pack_into("<e", wire, row * row_bytes, scale)
            for lane in range(32):
                code = logical[row][lane] / old
                logical[row][lane] = scale * code
    for ordinal, token in enumerate(ids):
        bank = f"{name}.weight{ordinal}"
        text.append(h.bank(bank, wire[ordinal * row_bytes : (ordinal + 1) * row_bytes]))
        copy = h.copy_body(
            bank, "weight", row_bytes, "i8", destination_offset=token * row_bytes
        )
        text.append(
            f"func.def @{name}.row{ordinal}(%weight:buffer) {{\n"
            + copy
            + "  func.return\n}\n"
        )
    text.append(
        h.bank(
            name + ".expected_data",
            b"".join(struct.pack("<f", v) for row in logical for v in row),
        )
    )
    text.append(f"func.def @{name}.init(%weight:buffer,%ids:buffer) {{\n")
    for ordinal in range(3):
        text.append(f"  func.call @{name}.row{ordinal}(%weight) : (buffer) -> ()\n")
    text.append(
        "  %zero = index.constant 0 : offset\n  %v = buffer.view %ids[%zero] : buffer -> view<3xi32>\n"
    )
    for n, token in enumerate(ids):
        text.append(
            f"  %id{n} = scalar.constant {token} : i32\n  view.store %id{n},%v[{n}] : i32,view<3xi32>\n"
        )
    text.append("  func.return\n}\n")
    text.append(
        f"func.def @{name}.expected(%weight:buffer,%ids:buffer,%out:buffer) {{\n"
        + h.copy_body(name + ".expected_data", "out", 3 * hidden, "f32")
        + "  func.return\n}\n"
    )
    text.append(
        f"""command.def @{name}.actual() launch(%weight:buffer,%ids:buffer,%out:buffer) {{
  %R = index.constant 3 : index
  %H = index.constant {hidden} : index
  %V = index.constant {vocabulary} : index
  %tag = index.constant {tag} : index
  %B = index.constant {total} : index
  %zero = index.constant 0 : offset
  %w = buffer.view %weight[%zero] : buffer -> view<[%B]xi8>
  %o = buffer.view %out[%zero] : buffer -> view<[%R]x[%H]xf32>
  template.apply<@llm.embedding.gather_f32>(%R,%H,%V,%tag,%B,%ids,%w,%o) : (index,index,index,index,index,buffer,view<[%B]xi8>,view<[%R]x[%H]xf32>)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %weight_owner = check.generate.fill value(0) : tensor<{total+512}xi8>
    %weight = check.tensor.view %weight_owner offset(256) : tensor<{total+512}xi8> -> tensor<{total}xi8>
    %ids = check.generate.fill value(0) : tensor<3xi32>
    check.generate<@{name}.init>(%weight,%ids) : (tensor<{total}xi8>,tensor<3xi32>) -> ()
    %owner = check.generate.fill value(-99.0) : tensor<{3*hidden+8}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{3*hidden+8}xf32> -> tensor<{3*hidden}xf32>
    check.compare<@{name}.actual,@{name}.expected>(%weight,%ids,%out) : (tensor<{total}xi8>,tensor<3xi32>,tensor<{3*hidden}xf32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<{3*hidden+8}xf32>
      check.expect.bitwise actual(%weight_owner) expected(%weight_owner) : tensor<{total+512}xi8>
      check.expect.bitwise actual(%ids) expected(%ids) : tensor<3xi32>
    }}
  }}
  check.return
}}
"""
    )
    if (tag == 6 and hidden == 2880) or tag in (2, 11, 21, 22, 39, 42):
        counts = (-1, 0, 1, 3, 4) if tag == 6 else (2, 3)
        for active in counts:
            case = name + f".active{active if active>=0 else 'negative'}"
            expected = [
                v
                for row in range(3)
                for v in (
                    logical[row]
                    if 0 <= active <= 3 and row < active
                    else [0.0] * hidden
                )
            ]
            text.append(
                h.bank(
                    case + ".expected_data",
                    b"".join(struct.pack("<f", v) for v in expected),
                )
            )
            text.append(
                f"""func.def @{case}.init(%weight:buffer,%ids:buffer,%epoch:buffer,%count:buffer) {{
  func.call @{name}.init(%weight,%ids) : (buffer,buffer) -> ()
  %zero = index.constant 0 : offset
  %e = buffer.view %epoch[%zero] : buffer -> view<12xi32>
  %c = buffer.view %count[%zero] : buffer -> view<3xi32>
  %begin = scalar.constant 0 : i32
  %active = scalar.constant {active} : i32
  view.store %begin,%e[5] : i32,view<12xi32>
  view.store %active,%c[0] : i32,view<3xi32>
  func.return
}}
command.def @{case}.actual() launch(%weight:buffer,%ids:buffer,%epoch:buffer,%count:buffer,%out:buffer) {{
  %R = index.constant 3 : index
  %H = index.constant {hidden} : index
  %V = index.constant {vocabulary} : index
  %tag = index.constant {tag} : index
  %B = index.constant {total} : index
  %co = index.constant 12 : offset
  %zero = index.constant 0 : offset
  %w = buffer.view %weight[%zero] : buffer -> view<[%B]xi8>
  %o = buffer.view %out[%zero] : buffer -> view<[%R]x[%H]xf32>
  template.apply<@llm.embedding.ordinary_f32>(%R,%H,%V,%tag,%B,%co,%epoch,%count,%ids,%w,%o) : (index,index,index,index,index,offset,buffer,buffer,buffer,view<[%B]xi8>,view<[%R]x[%H]xf32>)
  command.return
}}
func.def @{case}.expected(%weight:buffer,%ids:buffer,%epoch:buffer,%count:buffer,%out:buffer) {{
"""
                + h.copy_body(case + ".expected_data", "out", 3 * hidden, "f32")
                + "  func.return\n}\n"
            )
            text.append(f"""check.scenario @{case}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %weight = check.generate.fill value(0) : tensor<{total}xi8>
    %ids = check.generate.fill value(0) : tensor<3xi32>
    %epoch = check.generate.fill value(99) : tensor<12xi32>
    %count = check.generate.fill value(99) : tensor<3xi32>
    check.generate<@{case}.init>(%weight,%ids,%epoch,%count) : (tensor<{total}xi8>,tensor<3xi32>,tensor<12xi32>,tensor<3xi32>) -> ()
    %owner = check.generate.fill value(-99.0) : tensor<{3*hidden+8}xf32>
    %out = check.tensor.view %owner offset(16) : tensor<{3*hidden+8}xf32> -> tensor<{3*hidden}xf32>
    check.compare<@{case}.actual,@{case}.expected>(%weight,%ids,%epoch,%count,%out) : (tensor<{total}xi8>,tensor<3xi32>,tensor<12xi32>,tensor<3xi32>,tensor<{3*hidden}xf32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<{3*hidden+8}xf32>
      check.expect.bitwise actual(%weight) expected(%weight) : tensor<{total}xi8>
      check.expect.bitwise actual(%ids) expected(%ids) : tensor<3xi32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<12xi32>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
    }}
  }}
  check.return
}}
""")
Path(sys.argv[3]).write_text("".join(text))
