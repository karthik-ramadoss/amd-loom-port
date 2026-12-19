#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar FP4 wire anchors and SITU edge inputs for owned kernels."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decoded(scale, code):
    # Mathematical E2M1 values, not the production doubled table/bit recipe.
    exponent, mantissa = (scale >> 3) & 15, scale & 7
    factor = (
        0.0
        if scale in (0, 127)
        else (
            math.ldexp(mantissa, -9)
            if exponent == 0
            else math.ldexp(1 + mantissa / 8, exponent - 7)
        )
    )
    magnitude = (0, 0.5, 1, 1.5, 2, 3, 4, 6)[code & 7]
    if code > 8:
        magnitude = -magnitude
    return struct.unpack("<I", struct.pack("<f", magnitude * factor))[0]


def main():
    paths = {Path(p).name: p for p in sys.argv[1:3]}
    h = load(paths["fixtures.py"], "nvfp4_helpers")
    raw = load(paths["real_weight_fixtures.py"], "nvfp4_rodata")
    out = h.Emit()
    cpu = sys.argv[4:] == ["--cpu"]
    wire, expected = bytearray([99] * 19), []
    for block in range(4096):
        scales = [(block // 16 + 73 * s) & 255 for s in range(4)]
        wire.extend(scales)
        for s in range(4):
            phase = block % 16
            low = [(j + phase) % 16 for j in range(8)]
            high = [(15 - j + phase) % 16 for j in range(8)]
            wire.extend(a | (b << 4) for a, b in zip(low, high))
            expected.extend(decoded(scales[s], j) for j in low)
            expected.extend(decoded(scales[s], j) for j in high)
    wire.extend([99] * 13)
    raw.blob_initializer(out, "nvcodec.wire", [(0, bytes(wire))])
    raw.blob_initializer(
        out,
        "nvcodec.reference",
        [(0, struct.pack("<" + "I" * len(expected), *expected))],
    )
    out.add(
        "func.decl @llm.experts.nvfp4_row_values32(%wire:buffer,%origin:offset,%group:index) -> (vector<32xf32>)"
    )
    if cpu:
        out.add("""func.def @nvcodec.actual(%wire:buffer,%output:buffer) {
  %zero=index.constant 0:index
  %groups=index.constant 8192:index
  %one=index.constant 1:index
  %base=index.constant 19:offset
  %output_offset=index.constant 0:offset
  %view=buffer.view %output[%output_offset]:buffer -> view<8192x32xi32>
  scf.for %group = [%zero to %groups step %one] {
    %values=func.call @llm.experts.nvfp4_row_values32(%wire,%base,%group):(buffer,offset,index) -> (vector<32xf32>)
    %bits=vector.bitcast %values:vector<32xf32> to vector<32xi32>
    vector.store %bits,%view[%group,0]:vector<32xi32>,view<8192x32xi32>
    scf.yield
  }
  func.return
}""")
    else:
        out.add("""kernel.def @nvcodec.decode() {
  %blocks=index.constant 4096:index
  %halves=index.constant 2:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%blocks,%halves,%one) workgroup_size(%one,%one,%one):index
} launch(%wire:buffer,%output:buffer) {
  %block0=kernel.workgroup.id<x>:index
  %block=index.assume %block0 [range(%block0,0,4095)]:index
  %half0=kernel.workgroup.id<y>:index
  %half=index.assume %half0 [range(%half0,0,1)]:index
  %two=index.constant 2:index
  %group_base=index.mul %block,%two:index
  %group=index.add %group_base,%half:index
  %base=index.constant 19:offset
  %values=func.call @llm.experts.nvfp4_row_values32(%wire,%base,%group):(buffer,offset,index) -> (vector<32xf32>)
  %bits=vector.bitcast %values:vector<32xf32> to vector<32xi32>
  %zero=index.constant 0:offset
  %view=buffer.view %output[%zero]:buffer -> view<4096x2x32xi32>
  vector.store %bits,%view[%block,%half,0]:vector<32xi32>,view<4096x2x32xi32>
  kernel.return
}""")
    args = ["wire", "output"]
    out.func("nvcodec.init", args)
    out.add("  func.call @nvcodec.wire(%wire):(buffer)")
    out.end()
    out.func("nvcodec.expected", args)
    out.add("  func.call @nvcodec.reference(%output):(buffer)")
    out.end()
    if not cpu:
        out.command(
            "nvcodec.actual",
            args,
            "  kernel.launch @nvcodec.decode[](%wire,%output):[](buffer,buffer)",
        )
    out.scenario(
        "nvcodec",
        [("wire", len(wire), "i8", 99), ("output", len(expected), "i32", 173)],
        ["output"],
    )
    if cpu:
        Path(sys.argv[3]).write_text("".join(out.lines))
        return

    pairs = [
        (-1000, 1000),
        (-80, -80),
        (-16, 25),
        (-4, -25),
        (-1, 1),
        (0, 25),
        (1, -1),
        (4, 25),
        (8, 100),
        (16, -100),
        (80, 80),
        (1000, 1000),
        (0.001, -0.001),
        (-0.001, 0.001),
        (3.99, 24.99),
        (4.01, 25.01),
    ]
    pairs = [(h.F(g), h.F(u)) for g, u in pairs]
    values = []
    for g, u in pairs:
        e = math.exp(-abs(g))
        sigmoid = 1 / (1 + e) if g >= 0 else e / (1 + e)
        values.append(h.F(4 * math.tanh(g / 4) * sigmoid * 25 * math.tanh(u / 25)))
    for key, data in (
        ("gate", [g for g, _ in pairs]),
        ("up", [u for _, u in pairs]),
        ("reference", values),
    ):
        raw.blob_initializer(out, "situ." + key, [(0, struct.pack("<16f", *data))])
    out.add("""func.decl @llm.experts.situ(%gate:f32,%up:f32) -> (f32)
kernel.def @situ.activate() {
  %one=index.constant 1:index
  %lanes=index.constant 16:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%lanes,%one,%one):index
} launch(%gate:buffer,%up:buffer,%output:buffer) {
  %lane0=kernel.workitem.id<x>:index
  %lane=index.assume %lane0 [range(%lane0,0,15)]:index
  %zero=index.constant 0:offset
  %gv=buffer.view %gate[%zero]:buffer -> view<16xf32>
  %uv=buffer.view %up[%zero]:buffer -> view<16xf32>
  %ov=buffer.view %output[%zero]:buffer -> view<16xf32>
  %g=view.load %gv[%lane]:view<16xf32> -> f32
  %u=view.load %uv[%lane]:view<16xf32> -> f32
  %value=func.call @llm.experts.situ(%g,%u):(f32,f32) -> (f32)
  view.store %value,%ov[%lane]:f32,view<16xf32>
  kernel.return
}""")
    args = ["gate", "up", "output"]
    out.func("situ.init", args)
    out.add(
        "  func.call @situ.gate(%gate):(buffer)\n  func.call @situ.up(%up):(buffer)"
    )
    out.end()
    out.func("situ.expected", args)
    out.add("  func.call @situ.reference(%output):(buffer)")
    out.end()
    out.command(
        "situ.actual",
        args,
        "  kernel.launch @situ.activate[](%gate,%up,%output):[](buffer,buffer,buffer)",
    )
    out.scenario(
        "situ",
        [("gate", 16, "f32", 0.0), ("up", 16, "f32", 0.0), ("output", 16, "f32", 99.0)],
        ["output"],
        approx={"output": (1e-5, 2e-4)},
    )
    Path(sys.argv[3]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
