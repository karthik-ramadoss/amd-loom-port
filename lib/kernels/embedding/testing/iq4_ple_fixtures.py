#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exercise PLE and dense ID gathers with signed IQ4 scales."""

from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from fixtures import Emit
from real_weight_fixtures import blob_initializer

CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
out = Emit()
out.add("// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n")
out.add(
    "template.decl @llm.embedding.ordinary_f32(%r:index,%h:index,%v:index,%tag:index,%b:index,%origin:offset,%epoch:buffer,%count:buffer,%ids:buffer,%weight:view<[%b]xi8>,%out:view<[%r]x[%h]xf32>)"
)
out.add(
    "template.decl @llm.embedding.gather_f32(%r:index,%h:index,%v:index,%tag:index,%b:index,%ids:buffer,%weight:view<[%b]xi8>,%out:view<[%r]x[%h]xf32>)"
)
for tag, hidden in ((20, 320), (23, 512)):
    name = f"iq4_ple_{tag}"
    wire = bytearray()
    rows = []
    for r in range(3):
        row = []
        groups = 1 if tag == 20 else 8
        for b in range(hidden // (groups * 32)):
            base_scale = (1 + r + b) / 128
            wire.extend(struct.pack("<e", base_scale))
            scales = [1] if tag == 20 else [-32, -16, -1, 1, 7, 15, 24, 31]
            if tag == 23:
                biased = [s + 32 for s in scales]
                high = sum((s >> 4) << (2 * i) for i, s in enumerate(biased))
                low = bytes(
                    (biased[i] & 15) | ((biased[i + 1] & 15) << 4)
                    for i in range(0, 8, 2)
                )
                wire.extend(struct.pack("<H", high) + low)
            for g, scale in enumerate(scales):
                lows = [(r + b + 3 * g + lane) % 16 for lane in range(16)]
                highs = [(r + 2 * b + g + 3 * lane) % 16 for lane in range(16)]
                wire.extend(lo | (hi << 4) for lo, hi in zip(lows, highs))
                row.extend(base_scale * scale * CODEBOOK[i] for i in lows + highs)
        rows.append(row)
    # The first physical ID is skipped by the epoch origin. The inactive
    # third output row has to be overwritten with zeros.
    golden = rows[2] + rows[0] + [0.0] * hidden
    pack = struct.pack
    for suffix, payload in (
        ("weights", wire),
        ("ids", pack("<3i", 1, 2, 0)),
        ("epoch", pack("<5i", 0, 0, 1, 0, 0)),
        ("count", pack("<3i", 2, 0, 0)),
        ("golden", pack(f"<{len(golden)}f", *golden)),
    ):
        blob_initializer(out, name + "." + suffix, [(0, payload)])
    args = ["epoch", "count", "ids", "weights", "out"]
    out.func(name + ".init", args)
    for arg in args[:-1]:
        out.add(f"  func.call @{name}.{arg}(%{arg}) : (buffer)")
    out.end()
    out.func(name + ".expected", args)
    out.add(f"  func.call @{name}.golden(%out) : (buffer)")
    out.end()
    out.command(
        name + ".actual",
        args,
        f"""  %R = index.constant 3 : index
  %V = index.constant 3 : index
  %H = index.constant {hidden} : index
  %B = index.constant {len(wire)} : index
  %T = index.constant {tag} : index
  %zero = index.constant 0 : offset
  %weight = buffer.view %weights[%zero] : buffer -> view<[%B]xi8>
  %output = buffer.view %out[%zero] : buffer -> view<[%R]x[%H]xf32>
  template.apply<@llm.embedding.ordinary_f32>(%R,%H,%V,%T,%B,%zero,%epoch,%count,%ids,%weight,%output) : (index,index,index,index,index,offset,buffer,buffer,buffer,view<[%B]xi8>,view<[%R]x[%H]xf32>)""",
    )
    out.scenario(
        name,
        [
            ("epoch", 5, "i32", 0),
            ("count", 3, "i32", 0),
            ("ids", 3, "i32", 0),
            ("weights", len(wire), "i8", 0),
            ("out", 3 * hidden, "f32", -99.0),
        ],
        ["out"],
    )
    if tag == 23:
        dense = "iq4_xs_dense_ids"
        tables = rows[1] + rows[2] + rows[0]
        blob_initializer(
            out, dense + ".golden", [(0, pack(f"<{len(tables)}f", *tables))]
        )
        out.func(dense + ".init", args)
        for arg in args[:-1]:
            out.add(f"  func.call @{name}.{arg}(%{arg}) : (buffer)")
        out.end()
        out.func(dense + ".expected", args)
        out.add(f"  func.call @{dense}.golden(%out) : (buffer)")
        out.end()
        out.command(
            dense + ".actual",
            args,
            f"""  %R = index.constant 3 : index
  %V = index.constant 3 : index
  %H = index.constant {hidden} : index
  %B = index.constant {len(wire)} : index
  %T = index.constant 23 : index
  %zero = index.constant 0 : offset
  %weight = buffer.view %weights[%zero] : buffer -> view<[%B]xi8>
  %output = buffer.view %out[%zero] : buffer -> view<[%R]x[%H]xf32>
  template.apply<@llm.embedding.gather_f32>(%R,%H,%V,%T,%B,%ids,%weight,%output) : (index,index,index,index,index,buffer,view<[%B]xi8>,view<[%R]x[%H]xf32>)""",
        )
        out.scenario(
            dense,
            [
                ("epoch", 5, "i32", 0),
                ("count", 3, "i32", 0),
                ("ids", 3, "i32", 0),
                ("weights", len(wire), "i8", 0),
                ("out", 3 * hidden, "f32", -99.0),
            ],
            ["out"],
        )
Path(sys.argv[2]).write_text("".join(out.lines))
