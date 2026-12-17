#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Full-shape grouped gate/up, SITU, down and slot-ordered mixture anchors."""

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
    h = load(paths["fixtures.py"], "situ_helpers")
    raw = load(paths["real_weight_fixtures.py"], "situ_raw")
    nv = load(paths["nvfp4_fixtures.py"], "situ_nv")
    baseline = load(paths["baseline_fixtures.py"], "situ_setup")
    lowbit = load(paths["lowbit256_fixtures.py"], "situ_lowbit")
    sys.path.insert(0, str(Path(paths["ultralow_fixtures.py"]).parent))
    ultralow = load(paths["ultralow_fixtures.py"], "situ_lowbit")
    iq2_s = load(paths["iq2_s_fixtures.py"], "situ_iq2_s")
    iq3_s = load(paths["iq3_s_fixtures.py"], "situ_iq3_s")
    anchors = iq3_s.helpers(paths["canonical_fixtures.py"])
    out = h.Emit(model_width=2304)
    out.add(baseline.rows_kernel())
    out.add(
        "template.decl @llm.ffn.scaled_situ_experts(%T:index,%nv:i1,%G:index,%D:index,%count:buffer,%input:buffer,%ids:buffer,%weights:buffer,%gate_up:view<[%G]xi8>,%down:view<[%D]xi8>,%gate_up_scale:buffer,%down_scale:buffer,%output:buffer)"
    )
    out.add(
        "template.decl @llm.ffn.mixed_situ_experts(%T:index,%gt:index,%dt:index,%G:index,%D:index,%count:buffer,%input:buffer,%ids:buffer,%weights:buffer,%gate_up:view<[%G]xi8>,%down:view<[%D]xi8>,%output:buffer)"
    )
    layouts = {
        40: (64, 36),
        8: (32, 34),
        12: (256, 144),
        6: (32, 22),
        7: (32, 24),
        19: (256, 50),
        20: (32, 18),
        21: (256, 110),
        22: (256, 82),
        29: (256, 56),
        42: (64, 18),
        **lowbit.BLOCKS,
    }
    for gt, dt, capacity, invalid in (
        (40, 40, 17, False),
        (8, 8, 17, False),
        (40, 40, 17, True),
        (12, 6, 1, False),
        (12, 8, 1, False),
        (12, 6, 17, True),
        (12, 8, 17, False),
        (20, 7, 17, False),
        (10, 6, 1, False),
        (18, 8, 17, False),
        (19, 42, 1, False),
        (29, 42, 17, False),
        (21, 20, 1, False),
        (22, 20, 17, False),
    ):
        active, E, F = min(capacity, 2), 2304, 1152
        name = (
            f"scaled_situ_tag{gt}_c{capacity}_a{active}"
            if gt == dt
            else f"scaled_situ_g{gt}_d{dt}_c{capacity}_a{active}"
        )
        if invalid:
            name += "_invalid_ids"
        g_block, g_stride = layouts[gt]
        d_block, d_stride = layouts[dt]
        gate_up_bytes = 128 * E * E // g_block * g_stride
        down_bytes = 128 * E * F // d_block * d_stride
        selected = [127, 17, 0, 17, 127, 0, 17, 0]
        if invalid:
            selected[:2] = [-1, 128]
        outer_g = {0: 0.75, 17: 1.5, 127: 0.5}
        outer_d = {0: 0.25, 17: 2.0, 127: 0.75}
        logical, setups = {}, []
        for stage, width, tag in (("gate_up", E, gt), ("down", F, dt)):
            block, stride = layouts[tag]
            encoded = {}
            for expert in (0, 17, 127):
                for pattern in range(8 if stage == "gate_up" else 4):
                    code = 1 + (pattern + expert % 3) % 6
                    if tag == 40:
                        scales = [8, 9, 10, 11] if stage == "gate_up" else [1, 2, 3, 4]
                        low, high = code, (code + 9) % 16
                        wire = bytes(scales) + bytes([low | (high << 4)]) * 32
                        values = []
                        for scale in scales:
                            values.extend(
                                struct.unpack(
                                    "<f", packed([nv.decoded(scale, c)], "I")
                                )[0]
                                for c in [low] * 8 + [high] * 8
                            )
                    elif tag in lowbit.BLOCKS:
                        wire, values = {10: lowbit.q2_k, 18: lowbit.iq3_xxs}[tag](
                            expert + pattern * 11
                        )
                        values = list(map(h.H, values))
                    elif tag == 12:
                        scale, minimum = 2**-10, 2**-12
                        low, high = code, code + 6
                        # One nonzero scale/minimum pair for each of the
                        # eight 32-value groups, including packed groups 4–7.
                        metadata = bytes([1] * 8 + [0x11] * 4)
                        wire = packed([scale, minimum], "e") + metadata
                        wire += bytes([low | (high << 4)]) * 128
                        values = [
                            h.H(c * scale - minimum)
                            for c in ([low] * 32 + [high] * 32) * 4
                        ]
                    elif tag == 6:
                        scale = 2**-9
                        codes = [code + 16] * 16 + [15 - code] * 16
                        high = sum((c >> 4) << j for j, c in enumerate(codes))
                        nibbles = bytes(
                            (lo & 15) | ((hi & 15) << 4)
                            for lo, hi in zip(codes[:16], codes[16:])
                        )
                        wire = packed([scale], "e") + packed([high], "I") + nibbles
                        values = [h.H((c - 16) * scale) for c in codes]
                    elif tag == 7:
                        scale = 2**-9
                        minimum = -(1 + (expert + pattern) % 3) * 2**-10
                        codes = [code] * 16 + [code + 9] * 16
                        high = sum((c >> 4) << j for j, c in enumerate(codes))
                        nibbles = bytes(
                            (lo & 15) | ((hi & 15) << 4)
                            for lo, hi in zip(codes[:16], codes[16:])
                        )
                        wire = (
                            packed([scale, minimum], "e")
                            + packed([high], "I")
                            + nibbles
                        )
                        values = [h.H(c * scale + minimum) for c in codes]
                    elif tag in (19, 29):
                        wire, decoded = ultralow.iq1_block(
                            expert + pattern, 0, tag == 29, 1 / 64
                        )
                        values = [h.H(value) for value in decoded]
                    elif tag == 20:
                        scale = 1 / 512
                        low, high = code, code + 8
                        codebook = (
                            -127,
                            -104,
                            -83,
                            -65,
                            -49,
                            -35,
                            -22,
                            -10,
                            1,
                            13,
                            25,
                            38,
                            53,
                            69,
                            89,
                            113,
                        )
                        wire = packed([scale], "e") + bytes([low | (high << 4)]) * 16
                        values = [codebook[low] * scale] * 16 + [
                            codebook[high] * scale
                        ] * 16
                    elif tag in (21, 22):
                        encoder = iq3_s.weights if tag == 21 else iq2_s.weights
                        row = (expert + pattern) % 5
                        all_wire, all_values = encoder(anchors, 256, row + 1)
                        wire, values = all_wire[row * stride :], list(
                            map(h.H, all_values[row])
                        )
                    elif tag == 42:
                        wire, decoded = ultralow.q2_block(expert + pattern, 0)
                        values = [h.H(value) for value in decoded]
                    else:
                        scale = h.H(0.00137 if stage == "gate_up" else 0.00219)
                        codes = [code if j < 16 else -code - 1 for j in range(32)]
                        wire = packed([scale], "e") + bytes(c % 256 for c in codes)
                        values = [h.H(c * scale) for c in codes]
                    logical[stage, expert, pattern] = values * (width // block)
                    encoded[expert, pattern] = wire * (width // block)
            row_bytes = width // block * stride
            for part in range(2 if stage == "gate_up" else 1):
                rows = {
                    (expert, channel): encoded[expert, channel + part * 4]
                    for expert in (0, 17, 127)
                    for channel in range(4)
                }
                setups.append(
                    baseline.rows_initializer(
                        out,
                        f"{name}.{stage}{part}",
                        rows,
                        F if stage == "gate_up" else E,
                        E * row_bytes,
                        part * F * row_bytes,
                        destination=stage,
                        extent=gate_up_bytes if stage == "gate_up" else down_bytes,
                    )
                )
        inputs = [
            h.F((c % 7 - 2 + row) / 32) if row < active else math.nan
            for row in range(capacity)
            for c in range(E)
        ]
        weights = [h.F((slot + 1) / 36) for row in range(capacity) for slot in range(8)]
        ids = selected * active + [-13] * ((capacity - active) * 8)
        expected = []
        for row in range(active):
            per_expert = {}
            for expert in (0, 17, 127):
                projections = [
                    h.F(
                        math.fsum(
                            inputs[row * E + c] * logical["gate_up", expert, p][c]
                            for c in range(E)
                        )
                        * (outer_g[expert] if gt == 40 else 1)
                    )
                    for p in range(8)
                ]
                situ = []
                for c in range(F):
                    g, u = projections[c % 4], projections[4 + c % 4]
                    sigmoid = 1 / (1 + math.exp(-g))
                    # Reference the separate F32 activation then per-row F16
                    # staging. These small values use scale/inverse exactly1.
                    v = h.F(4 * math.tanh(g / 4) * sigmoid * 25 * math.tanh(u / 25))
                    situ.append(h.H(v))
                per_expert[expert] = [
                    h.F(
                        math.fsum(
                            situ[c] * logical["down", expert, p][c] for c in range(F)
                        )
                        * (outer_d[expert] if dt == 40 else 1)
                    )
                    for p in range(4)
                ]
            for c in range(E):
                value = 0.0
                for slot, expert in enumerate(selected):
                    if not 0 <= expert < 128:
                        continue
                    value = h.fmadd(
                        weights[row * 8 + slot], per_expert[expert][c % 4], value
                    )
                expected.append(value)
        expected.extend([0.0] * ((capacity - active) * E))
        data = {
            "count": packed([active, 0, 0], "i"),
            "input": packed(inputs),
            "ids": packed(ids, "i"),
            "weights": packed(weights),
            "gate_up_scale": packed([outer_g.get(e, math.nan) for e in range(128)]),
            "down_scale": packed([outer_d.get(e, math.nan) for e in range(128)]),
            "reference": packed(expected),
        }
        for setup in setups:
            data.update(setup.inputs)
        for key, blob in data.items():
            raw.blob_initializer(out, name + "." + key, [(0, blob)])
        args = [
            "count",
            "input",
            "ids",
            "weights",
            "gate_up",
            "down",
            "gate_up_scale",
            "down_scale",
            "output",
        ]
        args[-1:-1] = [key for setup in setups for key in setup.inputs]
        out.func(name + ".init", args)
        for key in args[:-1]:
            if key not in ("gate_up", "down"):
                out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.add(f"""  %bits = scalar.constant 2143289344 : i32
  %nan = scalar.bitcast %bits : i32 to f32
  %length = index.constant {capacity * E * 4} : offset
  buffer.fill %nan, %output[%origin], %length : f32""")
        out.end()
        out.func(name + ".expected", args)
        for setup in setups:
            out.add(setup.expected)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        launch = (
            "  template.apply<@llm.ffn.mixed_situ_experts>(%T,%gt,%dt,%G,%D,%count,%input,%ids,%weights,%g,%d,%output):(index,index,index,index,index,buffer,buffer,buffer,buffer,view<[%G]xi8>,view<[%D]xi8>,buffer)"
            if gt != dt
            else "  template.apply<@llm.ffn.scaled_situ_experts>(%T,%nv,%G,%D,%count,%input,%ids,%weights,%g,%d,%gate_up_scale,%down_scale,%output):(index,i1,index,index,buffer,buffer,buffer,buffer,view<[%G]xi8>,view<[%D]xi8>,buffer,buffer,buffer)"
        )
        out.command(
            name + ".actual",
            args,
            "".join(setup.command for setup in setups)
            + f"""  %T=index.constant {capacity}:index
  %G=index.constant {gate_up_bytes}:index
  %D=index.constant {down_bytes}:index
  %nv=scalar.constant {str(gt == 40).lower()}:i1
  %gt=index.constant {gt}:index
  %dt=index.constant {dt}:index
  %origin=index.constant 0:offset
  %g=buffer.view %gate_up[%origin]:buffer -> view<[%G]xi8>
  %d=buffer.view %down[%origin]:buffer -> view<[%D]xi8>
"""
            + launch,
        )
        tensors = [
            (
                key,
                (
                    gate_up_bytes
                    if key == "gate_up"
                    else down_bytes if key == "down" else len(data[key])
                ),
                "i8",
                99,
            )
            for key in args[:-1]
        ] + [("output", capacity * E, "f32", -13.0)]
        out.scenario(name, tensors, ["output"], approx={"output": (1e-4, 5e-4)})
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
