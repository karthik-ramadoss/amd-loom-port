#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent separate RMS, rank64 projections and gain/forget order."""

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


def packed(values, fmt="f"):
    return struct.pack("<" + fmt * len(values), *values)


def encoded_matrix(values, tag, width):
    if tag == 0:
        return packed(values), values
    wire = bytearray()
    decoded = []
    step = 1 / 256
    for pos in range(0, len(values), 32):
        # Use both nibbles of Q5_0 and independently vary scale by block.
        row = pos // width
        block = pos % width // 32
        scale = step * (1 + (row + block) % 3)
        limit = 15 if tag == 6 else 127
        q = [max(-limit, min(limit, round(v / scale))) for v in values[pos : pos + 32]]
        wire += struct.pack("<e", scale)
        if tag == 6:
            q_unsigned = [v + 16 for v in q]
            wire += struct.pack(
                "<I", sum((v >> 4) << i for i, v in enumerate(q_unsigned))
            )
            wire += bytes(
                (a & 15) | (b & 15) << 4
                for a, b in zip(q_unsigned[:16], q_unsigned[16:])
            )
        else:
            wire += packed(q, "b")
        decoded.extend(v * scale for v in q)
    return bytes(wire), decoded


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "controller_helpers")
    raw = load(paths["real_weight_fixtures.py"], "controller_raw")
    out = h.Emit()
    out.add(
        """kernel.decl @llm.inkling2.controller_prepare(%T:index) launch(%T:index,%count:buffer,%input:buffer,%message:buffer,%output:buffer)
kernel.decl @llm.inkling2.controller_project(%T:index,%K:index,%N:index) launch(%T:index,%K:index,%N:index,%tag:index,%count:buffer,%input:buffer,%weight:buffer,%output:buffer)
kernel.decl @llm.inkling2.controller_finish(%T:index) launch(%T:index,%count:buffer,%input:buffer,%message:buffer,%gain:buffer,%forget:buffer,%output:buffer)"""
    )
    T, E, R = 4, 2304, 64
    source_down = [
        h.F(((k + 3 * r) % 17 - 8) / 1024) for r in range(R) for k in range(2 * E)
    ]
    source_gain = [h.F(((k * 3 + r) % 11 - 5) / 64) for r in range(E) for k in range(R)]
    source_forget = [
        h.F(((k * 7 + r * 2) % 13 - 6) / 128) for r in range(E) for k in range(R)
    ]
    for active, down_tag, short_tag in (
        (3, 0, 0),
        (0, 0, 0),
        (3, 8, 8),
        (3, 8, 6),
        (0, 8, 6),
    ):
        name = f"controller_c{T}_a{active}_d{down_tag}_s{short_tag}"
        down_wire, down = encoded_matrix(source_down, down_tag, 2 * E)
        gain_wire, gain = encoded_matrix(source_gain, short_tag, R)
        forget_wire, forget = encoded_matrix(source_forget, short_tag, R)
        factors = [0.125, 2**-20, 65536.0, 1]
        x = [
            h.F((c % 11 - 5) * factors[r]) if r < active else math.nan
            for r in range(T)
            for c in range(E)
        ]
        m = [
            h.F((c % 7 - 3) * factors[r] * 16) if r < active else math.nan
            for r in range(T)
            for c in range(E)
        ]
        expected = []
        for row in range(T):
            if row >= active:
                expected.extend([0.0] * E)
                continue
            concatenated = []
            for values in (x[row * E : (row + 1) * E], m[row * E : (row + 1) * E]):
                energy = h.F(math.fsum(v * v for v in values))
                inverse = h.F(1 / math.sqrt(h.F(h.F(energy / E) + h.F(1e-6))))
                concatenated.extend(h.F(v * inverse) for v in values)
            z = [
                h.F(
                    math.fsum(
                        concatenated[k] * down[r * 2 * E + k] for k in range(2 * E)
                    )
                )
                for r in range(R)
            ]
            for c in range(E):
                g0 = h.F(math.fsum(z[k] * gain[c * R + k] for k in range(R)))
                f0 = h.F(math.fsum(z[k] * forget[c * R + k] for k in range(R)))
                g, f = h.F(math.tanh(g0)), h.F(math.tanh(f0))
                retained = h.F(x[row * E + c] - h.F(f * x[row * E + c]))
                expected.append(h.F(retained + h.F(g * m[row * E + c])))
        data = {
            "count": packed([active, 0, 0], "i"),
            "input": packed(x),
            "message": packed(m),
            "down": down_wire,
            "gain": gain_wire,
            "forget": forget_wire,
            "reference": packed(expected),
        }
        for key, blob in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        args = ["count", "input", "message", "down", "gain", "forget", "output"]
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %T=index.constant {T}:index
  %E=index.constant {E}:index
  %K=index.constant {2*E}:index
  %R=index.constant {R}:index
  %prepared_bytes=index.constant {T*2*E*4}:offset
  %rank_bytes=index.constant {T*R*4}:offset
  %hidden_bytes=index.constant {T*E*4}:offset
  %prepared=buffer.alloca<global> align(256) %prepared_bytes:buffer
  %z=buffer.alloca<global> align(256) %rank_bytes:buffer
  %g=buffer.alloca<global> align(256) %hidden_bytes:buffer
  %f=buffer.alloca<global> align(256) %hidden_bytes:buffer
  %down_tag = index.constant {down_tag} : index
  %short_tag = index.constant {short_tag} : index
  kernel.launch @llm.inkling2.controller_prepare[%T](%T,%count,%input,%message,%prepared):[index](index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_project[%T,%K,%R](%T,%K,%R,%down_tag,%count,%prepared,%down,%z):[index,index,index](index,index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_project[%T,%R,%E](%T,%R,%E,%short_tag,%count,%z,%gain,%g):[index,index,index](index,index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_project[%T,%R,%E](%T,%R,%E,%short_tag,%count,%z,%forget,%f):[index,index,index](index,index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.inkling2.controller_finish[%T](%T,%count,%input,%message,%g,%f,%output):[index](index,buffer,buffer,buffer,buffer,buffer,buffer)""",
        )
        out.scenario(
            name,
            [(key, len(data[key]), "i8", 99) for key in args[:-1]]
            + [("output", T * E, "f32", -13.0)],
            ["output"],
            approx={"output": (1e-5, 1e-4)},
        )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
