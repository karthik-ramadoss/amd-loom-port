#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Verify dense KV strides and GQA attention against independent host math."""

import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from preparation_subjects_fixtures import scenario


def floats(x):
    return struct.pack(f"<{len(x)}f", *x)


def halfs(x):
    return struct.pack(f"<{len(x)}e", *x)


HEADER = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
kernel.decl @llm.decoder.publish_kv_width(%C:index,%KH:index) launch(%H0:index,%layer:index,%layers:index,%capacity:index,%pool:index,%cache_base:offset,%control_origin:offset,%map_origin:offset,%epoch:buffer,%map:buffer,%key:buffer,%value:buffer,%cache:buffer)
template.decl @llm.attention.decode_native_or_scalar(%H:index,%rows:index,%qh:index,%kh:index,%layer:index,%layers:index,%capacity:index,%pool:index,%scale:f32,%cache_base:offset,%control_origin:offset,%map_origin:offset,%epoch:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)
"""


def check(width, qh, kh):
    elems = width * kh
    a = [(i % 7 - 3) / 16 for i in range(elems)]
    b = [(i % 11 - 5) / 16 for i in range(elems)]
    va = [(i % 13 - 6) / 8 for i in range(elems)]
    vb = [(i % 19 - 9) / 8 for i in range(elems)]
    q = [(i % 17 - 8) / 16 for i in range(width * qh)]
    empty = [-39.0] * (3 * elems)
    after = halfs(a + b + empty[elems:] + va + vb + empty[elems:])
    output = []
    for head in range(qh):
        kv = head // (qh // kh)
        off = kv * width
        qa = q[head * width : head * width + width]
        la = sum(qa[i] * a[off + i] for i in range(width)) * 0.125
        lb = sum(qa[i] * b[off + i] for i in range(width)) * 0.125
        wa = 1 / (1 + math.exp(lb - la))
        output.extend(wa * va[off + i] + (1 - wa) * vb[off + i] for i in range(width))
    body = f"""  %H = index.constant {width} : index
  %QH = index.constant {qh} : index
  %KH = index.constant {kh} : index
  %one = index.constant 1 : index
  %zero = index.constant 0 : index
  %capacity = index.constant 4 : index
  %base = index.constant 0 : offset
  %scale = scalar.constant 0.125 : f32
  kernel.launch @llm.decoder.publish_kv_width[%one,%KH](%H,%zero,%one,%capacity,%zero,%base,%base,%base,%epoch,%epoch,%key,%value,%cache) : [index,index](index,index,index,index,index,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)
  template.apply<@llm.attention.decode_native_or_scalar>(%H,%one,%QH,%KH,%zero,%one,%capacity,%zero,%scale,%base,%base,%base,%epoch,%epoch,%query,%cache,%product) : (index,index,index,index,index,index,index,index,f32,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)
"""
    return scenario(
        f"head_abi_{width}_q{qh}_k{kh}",
        [
            ("epoch", "i32", 5, -101),
            ("key", "i8", 4 * elems, 39),
            ("value", "i8", 4 * elems, 39),
            ("query", "i8", len(q) * 4, 41),
            ("cache", "i8", len(after), 79),
            ("product", "f32", len(output), -903.0),
        ],
        {
            "epoch": struct.pack("<5i", 1, 1, 0, 0, 0),
            "key": floats(b),
            "value": floats(vb),
            "query": floats(q),
            "cache": halfs(a + empty + va + empty),
        },
        {"cache": after, "product": floats(output)},
        body,
        approximate=("product",),
        tolerances={"product": (0.0003, 0.0)},
    )


Path(sys.argv[2]).write_text(
    HEADER
    + "".join(
        check(width, qh, kh)
        for width, qh, kh in (
            (80, 4, 2),
            (96, 4, 2),
            (112, 4, 2),
            (64, 9, 3),
            (64, 40, 8),
        )
    )
)
