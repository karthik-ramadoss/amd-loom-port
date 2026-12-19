#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent four-tap static/dynamic math and raw-history publication."""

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


def main():
    paths = {Path(p).name: p for p in sys.argv[1:-1]}
    h = load(paths["fixtures.py"], "conv_helpers")
    raw = load(paths["real_weight_fixtures.py"], "conv_raw")
    out = h.Emit()
    out.add(
        """template.decl @llm.inkling2.convolve(%T:index,%C:index,%dynamic:i1,%history:offset,%origin:offset,%count:buffer,%epoch:buffer,%input:buffer,%weight:view<[%C]x4xf32>,%taps:buffer,%state:buffer,%output:buffer)"""
    )
    for width, dynamic in [(1024, False), (1024, True), (2304, False)]:
        for capacity, n, base, epoch_n in [
            (4, 1, 0, 1),
            (4, 1, 7, 1),
            (4, 2, 3, 2),
            (4, 4, 0, 4),
            (4, 4, 7, 4),
            (4, 0, 7, 0),
            (4, -1, 0, -1),
            (4, 5, 0, 5),
            (4, 1, 7, 2),
            (1, 1, 0, 1),
            (1, 1, 7, 1),
            (1, 0, 7, 0),
            (1, 1, 7, 2),
        ]:
            name = f"conv_t{capacity}_w{width}_d{int(dynamic)}_n{'negative' if n < 0 else n}_b{base}_en{'negative' if epoch_n < 0 else epoch_n}"
            heads = width // 128
            valid = 0 < n <= capacity and epoch_n == n
            active = n if valid else 0
            inputs = [
                h.F((r * 3 + c % 11 - 4) / 16) if r < active else math.nan
                for r in range(capacity)
                for c in range(width)
            ]
            history = [
                h.F((c % 13 + 2 * i + 1) / 8) for c in range(width) for i in range(3)
            ]
            state = [-991.0] * 9 + history + [-991.0] * 9
            weights = [
                h.F((-0.125, 0.0625, 0.25, -0.5)[i] * (1 + c % 3))
                for c in range(width)
                for i in range(4)
            ]
            taps = [
                h.F(((r + head + lag) % 7 - 3) / 32)
                for r in range(capacity)
                for head in range(heads)
                for lag in range(4)
            ]

            def x(r, c):
                if r >= 0:
                    return inputs[r * width + c]
                return 0.0 if base == 0 else history[c * 3 + 3 + r]

            expected = []
            for r in range(capacity):
                for c in range(width):
                    value = 0.0
                    if r < active:
                        static = 0.0
                        for i in range(4):
                            static = h.fmadd(
                                weights[c * 4 + i], x(r - 3 + i, c), static
                            )
                        value = h.F(x(r, c) + static)
                        if dynamic:
                            extra = 0.0
                            for lag in range(4):
                                extra = h.fmadd(
                                    taps[(r * heads + c // 128) * 4 + lag],
                                    x(r - lag, c),
                                    extra,
                                )
                            value = h.F(h.F(value + extra) / 3)
                        else:
                            value = h.F(value / h.F(math.sqrt(5)))
                    expected.append(value)
            expected_state = state[:]
            if valid:
                expected_state[9:-9] = [
                    x(n - 3 + i, c) for c in range(width) for i in range(3)
                ]
            data = {
                "count": packed([n, 0, 0], "i"),
                "epoch": packed([99, 98, 97, epoch_n, base, 0, 1, 0], "i"),
                "input": packed(inputs),
                "weight": packed(weights),
                "taps": packed(taps),
                "state": packed(state),
                "reference": packed(expected),
                "history": packed(expected_state),
            }
            for key, blob in data.items():
                raw.blob_initializer(out, name + "." + key, [(0, blob)])
            args = ["count", "epoch", "input", "weight", "taps", "state", "output"]
            out.func(name + ".init", args)
            for key in args[:-1]:
                out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
            out.end()
            out.func(name + ".expected", args)
            out.add(
                f"  func.call @{name}.reference(%output):(buffer)\n  func.call @{name}.history(%state):(buffer)"
            )
            out.end()
            out.command(
                name + ".actual",
                args,
                f"""  %T=index.constant {capacity}:index
  %C=index.constant {width}:index
  %d=scalar.constant {str(dynamic).lower()}:i1
  %history=index.constant 36:offset
  %origin=index.constant 12:offset
  %zero=index.constant 0:offset
  %weights=buffer.view %weight[%zero]:buffer -> view<[%C]x4xf32>
  template.apply<@llm.inkling2.convolve>(%T,%C,%d,%history,%origin,%count,%epoch,%input,%weights,%taps,%state,%output):(index,index,i1,offset,offset,buffer,buffer,buffer,view<[%C]x4xf32>,buffer,buffer,buffer)""",
            )
            tensors = [
                (
                    (key, len(data[key]), "i8", 99)
                    if key != "state"
                    else (key, len(state), "f32", -991.0)
                )
                for key in args[:-1]
            ]
            tensors.append(("output", capacity * width, "f32", -13.0))
            out.scenario(
                name, tensors, ["state", "output"], approx={"output": (1e-6, 1e-5)}
            )
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
