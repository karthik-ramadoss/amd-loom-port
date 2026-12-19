#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar anchors for PLE slice normalization and tanh-GELU.

The new reductions use the existing normalization check's 1e-5 absolute and
1e-4 relative component tolerance. Input checks remain bitwise.
"""

import importlib.util
import math
import struct
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location("helpers", sys.argv[1])
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
spec = importlib.util.spec_from_file_location("blob_helpers", sys.argv[2])
raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)
out = h.Emit()


def bank(symbol, values):
    raw.blob_initializer(
        out, symbol, [(0, struct.pack("<" + "f" * len(values), *values))]
    )


out.add(
    "kernel.decl @gemma4_ple_combine(%C:index,%L:index) launch(%C0:index,%L0:index,%eps:f32,%ps:f32,%es:f32,%cs:f32,%count:buffer,%projected:buffer,%embedded:buffer,%gamma:buffer,%output:buffer)"
)
out.add(
    "kernel.decl @gemma4_ple_geglu(%C:index,%L:index,%P:index) launch(%C0:index,%L0:index,%P0:index,%layer0:index,%count:buffer,%gate:buffer,%ple:buffer,%output:buffer)"
)
out.add(
    "kernel.decl @gemma4_geglu(%C:index,%P:index) launch(%C0:index,%P0:index,%count:buffer,%gate:buffer,%up:buffer,%output:buffer)"
)
for C in (1, 17):
    for active in sorted(set((-1, 0, 1, C - 1, C, C + 1))):
        n = f"ple_c{C}_a{'negative' if active < 0 else active}"
        tensors = [
            ("count", 3, "i32", 0),
            ("projected", (C * 512), "f32", 0.0),
            ("embedded", (C * 512), "f32", 0.0),
            ("gamma", 256, "f32", 0.0),
            ("combined", (C * 512), "f32", 123.5),
            ("activated", C * 256, "f32", 123.5),
        ]
        args = [t[0] for t in tensors]
        p = [h.F(((i * 7) % 43 - 21) / 64) for i in range(C * 512)]
        e = [h.F(((i * 11) % 37 - 18) / 32) for i in range(C * 512)]
        g = [h.F(0.5 + i / 512) for i in range(256)]
        for key, values in (("projected", p), ("embedded", e), ("gamma", g)):
            bank(n + ".init_" + key, values)
        out.func(n + ".init", args)
        h.count_init(out, active)
        for key in ("projected", "embedded", "gamma"):
            out.add(f"  func.call @{n}.init_{key}(%{key}) : (buffer)")
        out.end()
        combined = [0.0] * (C * 512)
        if 0 <= active <= C:
            for r in range(active):
                for layer in range(2):
                    start = r * 512 + layer * 256
                    xs = [h.F(v * 0.5) for v in p[start : start + 256]]
                    inv = 1 / math.sqrt(sum(v * v for v in xs) / 256 + h.F(1e-6))
                    for j, x in enumerate(xs):
                        combined[start + j] = h.F(
                            (x * inv * g[j] + 2 * e[start + j]) * h.F(1 / math.sqrt(2))
                        )
        sliced = sum((combined[r * 512 + 256 : r * 512 + 512] for r in range(C)), [])
        activated = [
            h.F(
                0.5
                * x
                * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))
                * u
            )
            for x, u in zip(p[: (C * 256)], sliced)
        ]
        # Inactive lanes follow the operation's explicit +0 write, not GELU(-x)*0.
        valid_rows = active if 0 <= active <= C else 0
        activated[valid_rows * 256 :] = [0.0] * ((C - valid_rows) * 256)
        for key, values in (
            ("combined", combined),
            ("activated", activated),
        ):
            bank(n + ".oracle_" + key, values)
        out.func(n + ".expected", args)
        for key in ("combined", "activated"):
            out.add(f"  func.call @{n}.oracle_{key}(%{key}) : (buffer)")
        out.end()
        out.command(
            n + ".actual",
            args,
            f"""  %C = index.constant {C} : index
  %L = index.constant 2 : index
  %layer = index.constant 1 : index
  %P = index.constant 256 : index
  %eps = scalar.constant 1e-6 : f32
  %ps = scalar.constant 0.5 : f32
  %es = scalar.constant 2.0 : f32
  %cs = scalar.constant 0.7071067811865476 : f32
  kernel.launch @gemma4_ple_combine[%C,%L](%C,%L,%eps,%ps,%es,%cs,%count,%projected,%embedded,%gamma,%combined) : [index,index](index,index,f32,f32,f32,f32,buffer,buffer,buffer,buffer,buffer)
  kernel.launch @gemma4_ple_geglu[%C,%L,%P](%C,%L,%P,%layer,%count,%projected,%combined,%activated) : [index,index,index](index,index,index,index,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            n,
            tensors,
            {"combined", "activated"},
            approx={k: (1e-5, 1e-4) for k in ("combined", "activated")},
        )
# The dense FFN's 2112-wide tail is outside the shared row wrapper's multiple256
# domain. The PLE variant also exercises a partial column tile and strided bank.
for F, layers, layer in ((2112, 1, 0), (320, 3, 2)):
    C = 3
    for active in (-1, 0, 1, C, C + 1):
        name = f"geglu_f{F}_c{C}_a{'negative' if active < 0 else active}"
        tensors = [
            ("count", 3, "i32", 0),
            ("gate", C * F, "f32", 0.0),
            ("up", C * layers * F, "f32", 0.0),
            ("output", C * F, "f32", 123.5),
        ]
        args = [t[0] for t in tensors]
        gate = [h.F(((i * 13) % 127 - 63) / 8) for i in range(C * F)]
        up = [h.F(((i * 17) % 71 - 35) / 16) for i in range(C * layers * F)]
        expected = [0.0] * (C * F)
        if 0 <= active <= C:
            for i in range(active * F):
                x = gate[i]
                row, column = divmod(i, F)
                u = up[(row * layers + layer) * F + column]
                expected[i] = h.F(
                    0.5
                    * x
                    * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
                    * u
                )
        for key, values in (("gate", gate), ("up", up), ("output", expected)):
            bank(name + ".bank_" + key, values)
        out.func(name + ".init", args)
        h.count_init(out, active)
        for key in ("gate", "up"):
            out.add(f"  func.call @{name}.bank_{key}(%{key}) : (buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.bank_output(%output) : (buffer)")
        out.end()
        launch = (
            "  kernel.launch @gemma4_geglu[%C,%F](%C,%F,%count,%gate,%up,%output) : [index,index](index,index,buffer,buffer,buffer,buffer)"
            if layers == 1
            else f"""  %L = index.constant {layers} : index
  %layer = index.constant {layer} : index
  kernel.launch @gemma4_ple_geglu[%C,%L,%F](%C,%L,%F,%layer,%count,%gate,%up,%output) : [index,index,index](index,index,index,index,buffer,buffer,buffer,buffer)"""
        )
        out.command(
            name + ".actual",
            args,
            f"""  %C = index.constant {C} : index
  %F = index.constant {F} : index
{launch}""",
        )
        out.scenario(name, tensors, {"output"}, approx={"output": (1e-5, 1e-4)})


# Query-only shared-cache consumers must leave the complete producer bank,
# including padded lanes and reserved rows, bitwise unchanged.
for H, window in ((256, 512), (512, 0)):
    name = f"shared_read_h{H}_c3_a2"
    Q = 8 * H
    tensors = [
        ("control", 5, "i32", 0),
        ("map", 1, "i32", 0),
        ("q", 3 * Q, "f32", 0.0),
        ("gamma", H, "f32", 1.0),
        ("prepared", 3 * Q, "f32", 123.5),
        ("cache", 98304, "f16", 9.0),
        ("output", 3 * Q, "f32", 123.5),
    ]
    args = [t[0] for t in tensors]
    out.func(name + ".init", args)
    out.view("control", 5, "i32")
    for i, v in enumerate((2, 1, 0, 0, 0)):
        out.put("control", i, v, 5, "i32")
    out.add(f"""  %values_origin = index.constant 65536 : offset
  %vv = buffer.view %cache[%values_origin] : buffer -> view<32x1024xf16>
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %three = index.constant 3 : index
  %width = index.constant 1024 : index
  %H = index.constant {H} : index
  scf.for %row = [%zero to %three step %one] {{
    %token = index.add %row, %one : index
    %tf = index.cast %token : index to i32
    %tokenf = scalar.sitofp %tf : i32 to f32
    scf.for %col = [%zero to %width step %one] {{
      %head = index.div %col, %H : index
      %hi = index.cast %head : index to i32
      %hf = scalar.sitofp %hi : i32 to f32
      %ten = scalar.constant 10.0 : f32
      %term = scalar.mulf %hf, %ten : f32
      %value = scalar.addf %tokenf, %term : f32
      %half = scalar.fptrunc %value : f32 to f16
      view.store %half, %vv[%row,%col] : f16, view<32x1024xf16>
    }}
  }}""")
    out.end()
    # Host loops keep the VM oracle bounded; these are scalar constants,
    # not a copy of the device attention traversal.
    out.func(name + ".expected", args)
    out.add(f"""  %limit = index.constant {3 * Q} : index
  %active_end = index.constant {2 * Q} : index
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %zf = scalar.constant 0.0 : f32
  %Q = index.constant {Q} : index
  %H = index.constant {H} : index
  %group = index.constant 4 : index
  %first = scalar.constant 1.5 : f32
  %second = scalar.constant 2.0 : f32
  %ten = scalar.constant 10.0 : f32
  %pv = buffer.view %prepared[%origin] : buffer -> view<{3 * Q}xf32>
  %ov = buffer.view %output[%origin] : buffer -> view<{3 * Q}xf32>
  scf.for %i = [%zero to %limit step %one] {{
    %active = index.cmp ult, %i, %active_end : index
    %row = index.div %i, %Q : index
    %column = index.rem %i, %Q : index
    %head = index.div %column, %H : index
    %kv_head = index.div %head, %group : index
    %hi = index.cast %kv_head : index to i32
    %hf = scalar.sitofp %hi : i32 to f32
    %term = scalar.mulf %hf, %ten : f32
    %is_first = index.cmp eq, %row, %zero : index
    %base = scf.select %is_first, %first, %second : f32
    %mean = scalar.addf %base, %term : f32
    %value = scf.select %active, %mean, %zf : f32
    view.store %zf, %pv[%i] : f32, view<{3 * Q}xf32>
    view.store %value, %ov[%i] : f32, view<{3 * Q}xf32>
  }}""")
    out.end()
    out.add(
        "template.decl @llm.attention.padded_read(%C:index,%H:index,%QH:index,%KH:index,%M:index,%capacity:index,%pool:index,%window:index,%pairs:index,%maps:index,%bytes:index,%ko:index,%vo:index,%step:f32,%eps:f32,%control:view<5xi32>,%map:view<[%maps]xi32>,%q:view<[%C]x[%QH]x[%H]xf32>,%gamma:view<[%H]xf32>,%prepared:view<[%C]x[%QH]x[%H]xf32>,%cache:view<[%bytes]xi8>,%out:view<[%C]x[%QH]x[%H]xf32>)"
        if H == 256
        else ""
    )
    out.command(
        name + ".actual",
        args,
        f"""  %C = index.constant 3 : index
  %H = index.constant {H} : index
  %QH = index.constant 8 : index
  %KH = index.constant 2 : index
  %M = index.constant 1024 : index
  %capacity = index.constant 32 : index
  %pool = index.constant 0 : index
  %window = index.constant {window} : index
  %pairs = index.constant {H // 2 if H == 256 else 64} : index
  %maps = index.constant 1 : index
  %bytes = index.constant 196608 : index
  %ko = index.constant 0 : index
  %vo = index.constant 65536 : index
  %step = scalar.constant -0.05 : f32
  %eps = scalar.constant 1e-6 : f32
  %origin = index.constant 0 : offset
  %cv = buffer.view %control[%origin] : buffer -> view<5xi32>
  %mv = buffer.view %map[%origin] : buffer -> view<[%maps]xi32>
  %qv = buffer.view %q[%origin] : buffer -> view<[%C]x[%QH]x[%H]xf32>
  %gv = buffer.view %gamma[%origin] : buffer -> view<[%H]xf32>
  %pv = buffer.view %prepared[%origin] : buffer -> view<[%C]x[%QH]x[%H]xf32>
  %kv = buffer.view %cache[%origin] : buffer -> view<[%bytes]xi8>
  %ov = buffer.view %output[%origin] : buffer -> view<[%C]x[%QH]x[%H]xf32>
  template.apply<@llm.attention.padded_read>(%C,%H,%QH,%KH,%M,%capacity,%pool,%window,%pairs,%maps,%bytes,%ko,%vo,%step,%eps,%cv,%mv,%qv,%gv,%pv,%kv,%ov) : (index,index,index,index,index,index,index,index,index,index,index,index,index,f32,f32,view<5xi32>,view<[%maps]xi32>,view<[%C]x[%QH]x[%H]xf32>,view<[%H]xf32>,view<[%C]x[%QH]x[%H]xf32>,view<[%bytes]xi8>,view<[%C]x[%QH]x[%H]xf32>)""",
    )
    out.scenario(
        name,
        tensors,
        {"prepared", "output"},
        approx={"prepared": (0.0, 0.0), "output": (2e-5, 2e-5)},
    )
Path(sys.argv[3]).write_text("\n".join(out.lines))
