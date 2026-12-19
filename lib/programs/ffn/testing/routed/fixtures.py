#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Frozen independent finite-domain E1 oracles; never reads GPU output.

Wire decode uses scalar GGML byte indexes; activation packing uses F32 division,
round-away and half-RNE. Sparse rows make exact full-shape operation checks bounded.
The observed providers expose actual intermediate arithmetic, not oracle code.
"""

from collections import Counter
import ctypes
import hashlib
import math
import re
import struct
import sys
from pathlib import Path

F = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
H = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]
libm = ctypes.CDLL("libm.so.6")
libm.fmaf.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
libm.fmaf.restype = ctypes.c_float
fmadd = lambda a, b, c: float(libm.fmaf(a, b, c))
GATE_TAGS = (12, 13, 14, 8, 6, 7, 16, 17)
DOWN_TAGS = GATE_TAGS
IQ2_ORACLE = None
BLOCKS = {
    16: (256, 66),
    17: (256, 74),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    8: (32, 34),
    6: (32, 22),
    7: (32, 24),
}


def weight_bytes(tag, hidden=768, experts=128, model_width=2048):
    values, size = BLOCKS[tag]
    return experts * model_width * hidden // values * size


def quantize(values, enforce_fixture_domain=True, allow_half_scale_zero=False):
    codes, meta = [], []
    for start in range(0, len(values), 32):
        xs = values[start : start + 32]
        maximum = max(map(abs, xs))
        if enforce_fixture_domain:
            assert maximum == 0 or 2**-6 <= maximum <= 8, maximum
        else:
            assert all(math.isfinite(value) for value in xs), xs
        d = F(maximum / 127)
        if not enforce_fixture_domain and maximum:
            # The real split packet stores an F16-rounded scale in its F32
            # metadata slot. Explicit extended cases may exercise a valid zero
            # after that rounding; keep the original fixture domain by default.
            rounded = H(d)
            assert math.isfinite(d) and d > 0 and math.isfinite(rounded), d
            assert rounded > 0 or (allow_half_scale_zero and rounded == 0), d
        qs = []
        for x in xs:
            q = F(x / d) if maximum else 0
            qs.append(math.floor(q + 0.5) if q >= 0 else math.ceil(q - 0.5))
        codes += qs
        meta.append((H(d), sum(qs)))
    return codes, meta


def packet(tag, expert, channel, block, up=False, down=False, amplitude=1):
    if tag in (16, 17):
        assert IQ2_ORACLE is not None
        phase = (expert + channel + block + (2 if up else 0)) % 5
        scale = (1 + (expert % 2) / 2) * (1 / 64 if down or up else 1 / 32)
        return IQ2_ORACLE.block(tag, phase, scale)
    if tag == 12:
        data = bytearray(144)
        # Exactly representable positive scales, independent gate and up storage.
        d = (1 / 32 if down else 1 / 16 if up else 1 / 8) * (1 + (expert % 2) / 2)
        struct.pack_into("<ee", data, 0, d, d / 4)
        data[4:12] = bytes([1]) * 8
        data[12:16] = bytes([0x11]) * 4
        nibble = 5 + (expert + channel + block + (2 if up else 0)) % 5
        data[16:] = bytes([nibble * 17]) * 128
    elif tag == 14:
        data = bytearray(210)
        data[:128] = bytes([0xA6 + channel % 2]) * 128
        data[128:192] = bytes([0x59]) * 64
        data[192:208] = bytes(
            ((-1 if j % 2 else 1) * (1 + expert % 2)) % 256 for j in range(16)
        )
        struct.pack_into("<e", data, 208, amplitude / 32)
    elif tag == 13:
        data = bytearray(176)
        d = (1 / 64 if down or up else 1 / 32) * (1 + (expert % 2) / 2)
        struct.pack_into("<ee", data, 0, d, d / 4)
        data[4:12] = bytes([1]) * 8
        data[12:16] = bytes([0x11]) * 4
        data[16:48] = bytes([0x55]) * 32
        nibble = 5 + (expert + channel + block + (2 if up else 0)) % 5
        data[48:] = bytes([nibble * 17]) * 128
    elif tag in (8, 6, 7):
        data = bytearray(BLOCKS[tag][1])
        d = (1 / 64 if down or up else 1 / 32) * (1 + (expert % 2) / 2)
        struct.pack_into("<e", data, 0, d)
        if tag == 7:
            minimum = (-3 + (expert + channel + block) % 5) / 128
            struct.pack_into("<e", data, 2, minimum)
            code = 5 + (expert + channel + block + (2 if up else 0)) % 12
            codes = [code] * 32
            codes[1], codes[31] = 31 - code, code + 1
        else:
            code = 5 + (expert + channel + block + (2 if up else 0)) % 5
            codes = [code] * 32
            codes[1], codes[31] = -code, code - 1
        if tag == 8:
            data[2:] = bytes(q % 256 for q in codes)
        else:
            values = [q + 16 for q in codes]
            if tag == 7:
                values = codes
                high = sum((v >> 4) << i for i, v in enumerate(values))
                struct.pack_into("<I", data, 4, high)
                data[8:] = bytes(
                    (values[i] & 15) | ((values[i + 16] & 15) << 4) for i in range(16)
                )
            else:
                high = sum((v >> 4) << i for i, v in enumerate(values))
                struct.pack_into("<I", data, 2, high)
                data[6:] = bytes(
                    (values[i] & 15) | ((values[i + 16] & 15) << 4) for i in range(16)
                )
    else:
        raise ValueError(tag)
    return bytes(data)


def decode(data, tag, k):
    if tag in (16, 17):
        assert IQ2_ORACLE is not None
        return IQ2_ORACLE.decode(data, tag, k)
    if tag in (12, 13):
        d, m = struct.unpack_from("<ee", data)
        sc = data[4:16]
        g = k // 32
        if g < 4:
            scale, minimum = sc[g] & 63, sc[g + 4] & 63
        else:
            scale = (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4)
            minimum = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4)
        q = (data[(16 if tag == 12 else 48) + g // 2 * 32 + k % 32] >> (g % 2 * 4)) & 15
        if tag == 13:
            q |= ((data[16 + k % 32] >> g) & 1) << 4
        return q, F(d * scale), F(m * minimum)
    if tag in (8, 6, 7):
        d = struct.unpack_from("<e", data)[0]
        if tag == 8:
            code = struct.unpack_from("<b", data, 2 + k)[0]
        else:
            high_offset, payload = (4, 8) if tag == 7 else (2, 6)
            high = struct.unpack_from("<I", data, high_offset)[0]
            code = (data[payload + k % 16] >> (4 * (k // 16))) & 15
            code += ((high >> k) & 1) << 4
            if tag == 6:
                code -= 16
        minimum = -struct.unpack_from("<e", data, 2)[0] if tag == 7 else 0.0
        return code, F(d), F(minimum)
    assert tag == 14
    half, rem = divmod(k, 128)
    quarter, lane = divmod(rem, 32)
    low = (data[half * 64 + quarter % 2 * 32 + lane] >> (quarter // 2 * 4)) & 15
    high = (data[128 + half * 32 + lane] >> (2 * quarter)) & 3
    code = low + 16 * high - 32
    scale = struct.unpack_from("<b", data, 192 + half * 8 + quarter * 2 + lane // 16)[0]
    return code, F(struct.unpack_from("<e", data, 208)[0] * scale), 0.0


def dot(
    tag,
    expert,
    channel,
    values,
    up=False,
    amplitude=1,
    model_width=2048,
    scaled_f16=False,
):
    if scaled_f16:
        # Independent scalar reference for the selected precision: normalize by
        # an exact power of two, round both operands to F16, restore in F32.
        maximum = max(map(abs, values))
        exponent = max(0, min(100, math.frexp(maximum)[1] - 1 - 13)) if maximum else 0
        inverse = 2.0**exponent
        products = []
        block_values = BLOCKS[tag][0]
        for start in range(0, len(values), block_values):
            data = packet(
                tag,
                expert,
                channel,
                start // block_values,
                up,
                down=len(values) != model_width,
                amplitude=amplitude,
            )
            for i, value in enumerate(values[start : start + block_values]):
                code, scale, minimum = decode(data, tag, i)
                products.append(H(F(value / inverse)) * H(F(code * scale - minimum)))
        return F(F(math.fsum(products)) * inverse)
    qs, metadata = quantize(values)
    parts = []
    for start in range(0, len(values), 32):
        group = start // 32
        block_values = BLOCKS[tag][0]
        data = packet(
            tag,
            expert,
            channel,
            start // block_values,
            up,
            down=len(values) != model_width,
            amplitude=amplitude,
        )
        dx, raw_sum = metadata[group]
        products = []
        for i in range(32):
            code, scale, minimum = decode(data, tag, start % block_values + i)
            products.append(qs[start + i] * (scale * code - minimum))
        # Independent mathematical sum of exactly decoded quantized values.
        parts.append(float(dx) * math.fsum(products))
    return F(math.fsum(parts))


def xrow(row, width=2048):
    xs = [0.0] * width
    factor = (1, 1.125, 1.25)[row % 3]
    for i, v in ((0, 1), (1, -0.5), (2, 0.25), (width - 1, 0.75)):
        xs[i] = F(v * factor)
    return xs


def route(row, mode, experts=128, fanout=8):
    if mode == 0:
        logits = [0.0] * experts
    elif mode == 1:
        logits = [
            F(
                (
                    1 + 0.25 * (e - (experts - 8))
                    if e >= experts - 8
                    else -3 + e / experts
                )
                * (1, 1.125, 1.25)[row % 3]
            )
            for e in range(experts)
        ]
    else:
        logits = [F((1, 1.125, 1.25)[row % 3])] * experts
    exps = [math.exp(v - max(logits)) for v in logits]
    probabilities = [F(v / math.fsum(exps)) for v in exps]
    ids = sorted(range(experts), key=lambda e: (-probabilities[e], e))[:fanout]
    den = max(sum(probabilities[e] for e in ids), 2**-14)
    weights = [F(probabilities[e] / den) for e in ids]
    if mode == 1:
        assert min(logits) >= -4 and max(logits) <= 4, logits
        assert all(
            logits[ids[i]] - logits[ids[i + 1]] >= 0.25 for i in range(fanout - 1)
        )
        assert all(
            probabilities[ids[i]] - probabilities[ids[i + 1]] >= 1e-4
            for i in range(fanout - 1)
        )
    return logits, probabilities, ids, weights


class Emit:
    def __init__(self, hidden=768, experts=128, model_width=2048, fanout=8):
        self.hidden, self.experts, self.model_width = hidden, experts, model_width
        self.fanout = fanout
        self.lines = [
            "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n// Frozen independent finite-domain anchors generated by fixtures.py.\n"
        ]
        self.serial = 0

    def add(self, text):
        self.lines.append(text + "\n")

    def store(self, view, index, value, typ="f32", shape=None):
        n = self.serial
        self.serial += 1
        if typ == "i8":
            value = value if value < 128 else value - 256
        literal = repr(float(value)) if typ.startswith("f") else str(int(value))
        self.add(
            f"  %v{n} = scalar.constant {literal} : {typ}\n  view.store %v{n}, %{view}[{index}] : {typ}, view<{shape or typ}>"
        )

    def func(self, name, args):
        self.add(
            f"func.def @{name}("
            + ", ".join(f"%{a}: buffer" for a in args)
            + ") {\n  %origin = index.constant 0 : offset"
        )

    def end(self, kind="func"):
        self.add(f"  {kind}.return\n}}")

    def zero(self, name, size, typ="f32"):
        uid = self.serial
        self.serial += 1
        body = f"""  %{name}_view = buffer.view %{name}[%origin] : buffer -> view<{size}x{typ}>
  %zero{uid} = index.constant 0 : index
  %one{uid} = index.constant 1 : index
  %limit{uid} = index.constant {size} : index
  %value{uid} = scalar.constant {0.0 if typ.startswith('f') else 0} : {typ}
"""
        widths = {"i8": 1, "i32": 4, "f16": 2, "f32": 4}
        if type(size) is int and size > 0 and typ in widths:
            body += f"""  %bytes{uid} = index.constant {size * widths[typ]} : offset
  buffer.fill %value{uid}, %{name}[%origin], %bytes{uid} : {typ}"""
        else:
            body += f"""  scf.for %i{uid} = [%zero{uid} to %limit{uid} step %one{uid}] {{
    view.store %value{uid}, %{name}_view[%i{uid}] : {typ}, view<{size}x{typ}>
  }}"""
        self.add(body)

    def view(self, name, size, typ="f32"):
        self.add(
            f"  %{name}_view = buffer.view %{name}[%origin] : buffer -> view<{size}x{typ}>"
        )

    def put(self, name, index, value, size, typ="f32"):
        self.store(name + "_view", index, value, typ, f"{size}x{typ}")

    def command(self, name, args, body):
        self.add(
            f"command.def @{name}() launch("
            + ", ".join(f"%{a}: buffer" for a in args)
            + f") {{\n  %profile_D = index.constant {self.model_width} : index\n  %profile_F = index.constant {self.hidden} : index\n  %profile_X = index.constant {self.experts} : index\n  %profile_T = index.constant {self.fanout} : index\n"
            + body
            + "\n  command.return\n}"
        )

    def scenario(self, name, tensors, outputs, init=True, approx=None, repeat=1):
        # tensors: name,size,type,fill; output views always have 16-byte guards.
        self.add(
            f"check.scenario @{name} {{\n  check.trial[{repeat}](%trial: index, %entropy: check.entropy) {{"
        )
        for key, size, typ, fill in tensors:
            if key in outputs:
                self.add(
                    f"""    %{key}_owner = check.generate.fill value({fill}) : tensor<{size + 8}x{typ}>
    %{key} = check.tensor.view %{key}_owner offset(16) : tensor<{size + 8}x{typ}> -> tensor<{size}x{typ}>
    %{key}_prefix = check.tensor.view %{key}_owner offset(0) : tensor<{size + 8}x{typ}> -> tensor<4x{typ}>
    %{key}_suffix = check.tensor.view %{key}_owner offset({4 * (size + 4)}) : tensor<{size + 8}x{typ}> -> tensor<4x{typ}>"""
                )
            else:
                self.add(
                    f"    %{key} = check.generate.fill value({fill}) : tensor<{size}x{typ}>"
                )
        inactive = {}
        match = re.search(r"_c(\d+)_a(negative|\d+)", name)
        if match:
            c = int(match.group(1))
            a = -1 if match.group(2) == "negative" else int(match.group(2))
            active = a if 0 <= a <= c else 0
            for key, size, typ, _ in tensors:
                if key in outputs and key in (approx or {}) and active < c:
                    remaining = (c - active) * (size // c)
                    inactive[key] = (remaining, typ)
                    self.add(
                        f"    %{key}_inactive = check.tensor.view %{key} offset({4 * active * (size // c)}) : tensor<{size}x{typ}> -> tensor<{remaining}x{typ}>"
                    )
        if name == "activation":
            self.add(
                "    %activation_zero = check.tensor.view %out offset(24) : tensor<14xf32> -> tensor<2xf32>"
            )
        vals = ", ".join("%" + t[0] for t in tensors)
        types = ", ".join(f"tensor<{sz}x{typ}>" for _, sz, typ, _ in tensors)
        if init:
            self.add(f"    check.generate<@{name}.init>({vals}) : ({types}) -> ()")
        self.add(
            f"    check.compare<@{name}.actual, @{name}.expected>({vals}) : ({types}) -> () {{"
        )
        for key, size, typ, _ in tensors:
            tolerance = (approx or {}).get(key)
            if tolerance:
                self.add(
                    f"      check.expect.approximate actual(%{key}) expected(%{key}) atol({float(tolerance[0])}) rtol({float(tolerance[1])}) nan(same) : tensor<{size}x{typ}>, tensor<{size}x{typ}>"
                )
            else:
                self.add(
                    f"      check.expect.bitwise actual(%{key}) expected(%{key}) : tensor<{size}x{typ}>"
                )
            if key in outputs:
                for guard in ["prefix", "suffix"]:
                    self.add(
                        f"      check.expect.bitwise actual(%{key}_{guard}) expected(%{key}_{guard}) : tensor<4x{typ}>"
                    )
        if name == "activation":
            self.add(
                "      check.expect.bitwise actual(%activation_zero) expected(%activation_zero) : tensor<2xf32>"
            )
        for key, (remaining, typ) in inactive.items():
            self.add(
                f"      check.expect.bitwise actual(%{key}_inactive) expected(%{key}_inactive) : tensor<{remaining}x{typ}>"
            )
        self.add("    }\n  }\n  check.return\n}")


def count_init(out, active):
    out.view("count", 3, "i32")
    out.put("count", 0, active, 3, "i32")


def emit_router(out, experts=128, subject=False):
    model_width, fanout = out.model_width, out.fanout
    if not subject:
        out.add(
            "kernel.decl @routed.route_sums(%C: index, %X: index) launch(%C0: index, %X0: index, %probabilities: buffer, %weights: buffer, %sums: buffer, %flags: buffer)"
        )
        out.add(
            "kernel.decl @routed.observe_route(%C: index, %X: index, %D: index, %T: index) launch(%C0: index, %X0: index, %D0: index, %T0: index, %x: buffer, %w: buffer, %count: buffer, %ids: buffer, %weights: buffer, %logits: buffer, %probabilities: buffer)"
        )
    elif fanout == 8:
        out.add(
            "kernel.decl @llm.routing.softmax_topk(%C:index,%X:index,%D:index, %T: index) launch(%C:index,%X:index,%D:index,%T0: index, %x:buffer,%router:buffer,%count:buffer,%ids:buffer,%weights:buffer)"
        )
    for c in CAPACITIES:
        counts = sorted(set((0, 1, c // 2, c, -1, c + 1))) if fanout == 8 else (2,)
        modes = (0, 1, 2) if fanout == 8 else (0, 1)
        for a in counts:
            for mode in modes:
                name = f'route_c{c}_a{a if a >= 0 else "negative"}_m{mode}'
                if fanout != 8:
                    name += f"_x{experts}_t{fanout}"
                args = [
                    "x",
                    "router",
                    "count",
                    "ids",
                    "weights",
                    "logits",
                    "probabilities",
                    "sums",
                    "flags",
                ]
                if subject:
                    args = args[:5]
                out.func(name + ".init", args)
                count_init(out, a)
                out.zero("x", c * model_width)
                out.view("router", experts * model_width)
                for t in range(c):
                    out.put(
                        "x",
                        t * model_width,
                        0 if mode == 0 else (1, 1.125, 1.25)[t % 3],
                        c * model_width,
                    )
                for e in range(experts):
                    w = (
                        0
                        if mode == 0
                        else (
                            (
                                1 + 0.25 * (e - (experts - 8))
                                if e >= experts - 8
                                else -3 + e / experts
                            )
                            if mode == 1
                            else 1
                        )
                    )
                    out.put("router", e * model_width, w, experts * model_width)
                out.end()
                out.command(
                    name + ".actual",
                    args,
                    (
                        f"""  %C = index.constant {c} : index
  kernel.launch @llm.routing.softmax_topk[%C,%profile_X,%profile_D,%profile_T](%C,%profile_X,%profile_D,%profile_T,%x,%router,%count,%ids,%weights) : [index,index,index,index](index,index,index,index,buffer,buffer,buffer,buffer,buffer)"""
                        if subject
                        else f"""  %C = index.constant {c} : index
  kernel.launch @routed.observe_route[%C, %profile_X, %profile_D,%profile_T](%C, %profile_X, %profile_D,%profile_T, %x, %router, %count, %ids, %weights, %logits, %probabilities) : [index,index,index,index](index,index,index,index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @routed.route_sums[%C, %profile_X](%C, %profile_X, %probabilities, %weights, %sums, %flags) : [index, index](index, index, buffer, buffer, buffer, buffer)"""
                    ),
                )
                out.func(name + ".expected", args)
                if not subject:
                    out.view("sums", c * 2)
                    out.view("flags", c, "i32")
                    for t in range(c):
                        out.put("flags", t, 1, c, "i32")
                        for k in range(2):
                            out.put(
                                "sums", t * 2 + k, 1 if 0 <= t < a <= c else 0, c * 2
                            )
                for key, sz, typ in [
                    ("ids", c * fanout, "i32"),
                    ("weights", c * fanout, "f32"),
                    ("logits", c * experts, "f32"),
                    ("probabilities", c * experts, "f32"),
                ]:
                    if key in args:
                        out.zero(key, sz, typ)
                for t in range(max(0, a) if 0 <= a <= c else 0):
                    logits, probs, ids, weights = route(t, mode, experts, fanout)
                    for k, (eid, weight) in enumerate(zip(ids, weights)):
                        out.put("ids", t * fanout + k, eid, c * fanout, "i32")
                        out.put("weights", t * fanout + k, weight, c * fanout)
                    if not subject:
                        for e in range(experts):
                            out.put("logits", t * experts + e, logits[e], c * experts)
                            out.put(
                                "probabilities", t * experts + e, probs[e], c * experts
                            )
                out.end()
                out.scenario(
                    name,
                    [
                        ("x", c * model_width, "f32", "0.0"),
                        ("router", experts * model_width, "f32", "0.0"),
                        ("count", 3, "i32", 99),
                        ("ids", c * fanout, "i32", 123),
                        ("weights", c * fanout, "f32", "99.0"),
                        ("logits", c * experts, "f32", "99.0"),
                        ("probabilities", c * experts, "f32", "99.0"),
                        ("sums", c * 2, "f32", "99.0"),
                        ("flags", c, "i32", 99),
                    ][: 5 if subject else 9],
                    (
                        ["ids", "weights"]
                        if subject
                        else [
                            "ids",
                            "weights",
                            "logits",
                            "probabilities",
                            "sums",
                            "flags",
                        ]
                    ),
                    approx={
                        "weights": (2e-5, 1e-4),
                        "probabilities": (2e-5, 1e-4),
                        "sums": (2e-5, 0),
                    },
                    repeat=3 if c > 1 and a == c and mode == 1 else 1,
                )
                if subject and fanout == 8 and a == c and mode == 1:
                    benchmark_aliases(
                        out, name, f"router_softmax8_c{c}_d{model_width}_x{experts}"
                    )


def emit_pack(out, hidden=768, selected=False):
    model_width = out.model_width
    if selected:
        out.add(
            "template.decl @llm.experts.pack_small(%R:index,%K:index,%M:index,%minimum:index,%count:buffer,%x:buffer,%packed:buffer)"
        )
        geometry = ((1, model_width),)
    else:
        out.add(
            "kernel.decl @llm.experts.pack_split_q8(%R: index, %K: index, %M: index) launch(%R0: index, %K0: index, %M0: index, %count: buffer, %x: buffer, %packed: buffer)"
        )
        geometry = ((1, model_width), (out.fanout, hidden))
    for c in CAPACITIES:
        for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
            for mult, width in geometry:
                rows = c * mult
                total = rows * width * 5 // 4
                name = f'pack_c{c}_a{a if a >= 0 else "negative"}_m{mult}'
                if selected:
                    name += "_selected"
                args = ["x", "count", "packed"]
                out.func(name + ".init", args)
                count_init(out, a)
                out.zero("x", rows * width)
                for row in range(rows):
                    xs = xrow(row, width)
                    # Halfway anchors with exactly represented F32 divide: max=127,
                    # d=1 violates fixture pack range, so use max=127/32 and d=1/32.
                    xs[0:4] = [127 / 32, 0.5 / 32, -0.5 / 32, -1.5 / 32]
                    for i, x in enumerate(xs):
                        if x:
                            out.put(
                                "x",
                                row * width + i,
                                x if 0 <= row // mult < a <= c else -777.0,
                                rows * width,
                            )
                out.end()
                # Inactive poison must not be read. Use a finite poison since text
                # literal NaN syntax is intentionally not assumed by the generator.
                launch = f"""  %R = index.constant {rows} : index
  %K = index.constant {width} : index
  %M = index.constant {mult} : index
"""
                if selected:
                    launch += """  %minimum = index.constant 0 : index
  template.apply<@llm.experts.pack_small>(%R, %K, %M, %minimum, %count, %x, %packed) : (index, index, index, index, buffer, buffer, buffer)"""
                else:
                    launch += "  kernel.launch @llm.experts.pack_split_q8[%R, %K, %M](%R, %K, %M, %count, %x, %packed) : [index, index, index](index, index, index, buffer, buffer, buffer)"
                out.command(name + ".actual", args, launch)
                out.func(name + ".expected", args)
                out.zero("packed", total, "i8")
                out.add(
                    f"  %metadata_origin = index.constant {rows * width} : offset\n  %metadata = buffer.view %packed[%metadata_origin] : buffer -> view<{rows * width // 16}xf32>"
                )
                for row in range(
                    rows if a == c else max(0, a) * mult if 0 <= a <= c else 0
                ):
                    xs = xrow(row, width)
                    xs[0:4] = [127 / 32, 0.5 / 32, -0.5 / 32, -1.5 / 32]
                    qs, meta = quantize(xs)
                    assert qs[:4] == [127, 1, -1, -2]
                    for i, q in enumerate(qs):
                        if q:
                            out.put("packed", row * width + i, q % 256, total, "i8")
                    for g, (scale, raw_sum) in enumerate(meta):
                        if scale or raw_sum:
                            out.store(
                                "metadata",
                                (row * (width // 32) + g) * 2,
                                scale,
                                shape=f"{rows * width // 16}xf32",
                            )
                            out.store(
                                "metadata",
                                (row * (width // 32) + g) * 2 + 1,
                                raw_sum,
                                shape=f"{rows * width // 16}xf32",
                            )
                out.end()
                # Guard representation i32 checks exact packed bytes and scale bits.
                out.scenario(
                    name,
                    [
                        ("x", rows * width, "f32", "-777.0"),
                        ("count", 3, "i32", 99),
                        ("packed", total // 4, "i32", 999),
                    ],
                    ["packed"],
                )


def selected_slot_weight(slot, fanout):
    return (
        F((slot + 1) / 36)
        if fanout == 8
        else F((0.5, -0.25, 0.0, 0.375, 0.125, -0.125)[slot])
    )


def benchmark_aliases(out, scenario, label):
    """Expose a checked scenario and an identical diagnostic A/A control."""
    for suffix in ("", "_control"):
        out.add(f"check.benchmark<@{scenario}> @bench_{label}{suffix}")


def emit_residual_comparison(out, original, capacity):
    """Compare the original composition and fusion with identical in-score reset."""
    width, top = out.model_width, out.fanout
    for arm in ("baseline", "fused"):
        name = original + "_" + arm + "_reset"
        args = ["ys", "weights", "count", "out", "seed"]
        types = "buffer,buffer,buffer,buffer"
        out.func(name + ".init", args)
        out.add(f"  func.call @{original}.init(%ys,%weights,%count,%out) : ({types})")
        out.view("out", capacity * width)
        out.view("seed", capacity * width)
        out.add(f"""  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {capacity * width} : index
  scf.for %i = [%zero to %end step %one] {{
    %value = view.load %out_view[%i] : view<{capacity * width}xf32> -> f32
    view.store %value, %seed_view[%i] : f32, view<{capacity * width}xf32>
  }}""")
        out.end()
        reset = f"""  %C = index.constant {capacity} : index
  %bytes = index.constant {4 * capacity * width} : index
  %origin = index.constant 0 : offset
  kernel.launch @loom_port.benchmark.reset_bytes[%bytes](%bytes,%origin,%origin,%seed,%out) : [index](index,offset,offset,buffer,buffer)
"""
        if arm == "fused":
            body = "  kernel.launch @llm.routing.weighted_topk_residual[%C,%profile_D,%profile_T](%C,%profile_D,%profile_T,%count,%ys,%weights,%out) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer)"
        else:
            body = f"""  %storage = index.constant {4 * capacity * width} : offset
  %merged = buffer.alloca<global> align(256) %storage : buffer
  kernel.launch @llm.routing.weighted_topk[%C,%profile_D,%profile_T](%C,%profile_D,%profile_T,%count,%ys,%weights,%merged) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @llm.decoder.residual[%C,%profile_D](%profile_D,%count,%merged,%out) : [index,index](index,buffer,buffer,buffer)"""
        out.command(name + ".actual", args, reset + body)
        out.func(name + ".expected", args)
        out.add(
            f"  func.call @{original}.expected(%ys,%weights,%count,%out) : ({types})"
        )
        out.end()
        out.scenario(
            name,
            [
                ("ys", capacity * top * width, "f32", "0.0"),
                ("weights", capacity * top, "f32", "0.0"),
                ("count", 3, "i32", 99),
                ("out", capacity * width, "f32", "77.0"),
                ("seed", capacity * width, "f32", "77.0"),
            ],
            ["out"],
        )
        benchmark_aliases(
            out, name, f"merge_residual_c{capacity}_d{width}_t{top}_{arm}"
        )


def emit_combine(out, seeded=False, residual=False):
    assert not (seeded and residual)
    if residual:
        out.add(
            "kernel.decl @llm.decoder.residual(%C:index,%D:index) launch(%D0:index,%count:buffer,%source:buffer,%residual:buffer)"
        )
        out.add(
            "kernel.decl @loom_port.benchmark.reset_bytes(%bytes:index) launch(%bytes0:index,%from:offset,%to:offset,%seed:buffer,%live:buffer)"
        )
    model_width = out.model_width
    fanout = out.fanout
    symbol = (
        "weighted_topk_residual"
        if residual
        else "weighted_topk_seeded" if seeded else "weighted_topk"
    )

    def weight(k, row):
        return 1.0 if residual and row == 0 else selected_slot_weight(k, fanout)

    def expert_value(k, row, channel):
        if residual and row == 0 and channel == 0:
            return float([16777216, 1, -16777216, 0, 0, 0, 0, 0][k])
        return F(
            [16, 1 / 17, -16, -1 / 31, 0.5, -0.25, 0.125, -0.0625][k]
            * (1 + channel % 3)
            * (1 + row % 2)
        )

    seed_decl = ", %seed: buffer" if seeded else ""
    seed_operand = ", %seed" if seeded else ""
    seed_type = ", buffer" if seeded else ""
    out.add(
        f"kernel.decl @llm.routing.{symbol}(%C: index, %D: index, %T: index) launch(%C0: index, %D0: index, %T0: index, %count: buffer, %ys: buffer, %weights: buffer, %out: buffer{seed_decl})"
    )
    for c in CAPACITIES:
        for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
            name = f'combine{"_residual" if residual else ""}_c{c}_a{a if a >= 0 else "negative"}'
            args = ["ys", "weights", "count", "out"] + (["seed"] if seeded else [])
            out.func(name + ".init", args)
            count_init(out, a)
            if seeded:
                out.zero("seed", c * model_width)
                for t in range(c):
                    for ch, value in [
                        (0, 1048576.0),
                        (1, -1048576.0),
                        (model_width - 1, 1 / 17),
                    ]:
                        out.put("seed", t * model_width + ch, value, c * model_width)
            if residual:
                out.view("out", c * model_width)
                out.add(
                    f"  %out_bits = buffer.view %out[%origin] : buffer -> view<{c * model_width}xi32>"
                )
                for row in range(c):
                    for channel, seed in [
                        (0, 1.0),
                        (1, -1.0),
                        (model_width - 1, F(1 / 17)),
                    ]:
                        out.put(
                            "out", row * model_width + channel, seed, c * model_width
                        )
                    if not (0 <= a <= c and row < a):
                        out.store(
                            "out_bits",
                            row * model_width + 3,
                            2143289345,
                            "i32",
                            f"{c * model_width}xi32",
                        )
            out.view("ys", c * fanout * model_width)
            out.view("weights", c * fanout)
            for t in range(c):
                for k in range(fanout):
                    wt = weight(k, t)
                    out.put("weights", t * fanout + k, wt, c * fanout)
                    for ch in (0, 1, (model_width - 1)):
                        y = expert_value(k, t, ch)
                        out.put(
                            "ys",
                            (t * fanout + k) * model_width + ch,
                            y,
                            c * fanout * model_width,
                        )
            out.end()
            out.command(
                name + ".actual",
                args,
                f"""  %C = index.constant {c} : index
  kernel.launch @llm.routing.{symbol}[%C, %profile_D, %profile_T](%C, %profile_D, %profile_T, %count, %ys, %weights, %out{seed_operand}) : [index,index,index](index,index,index, buffer, buffer, buffer, buffer{seed_type})""",
            )
            out.func(name + ".expected", args)
            if not residual:
                out.zero("out", c * model_width)
            else:
                out.view("out", c * model_width)
            for t in range(a if 0 <= a <= c else 0):
                for ch in (0, 1, (model_width - 1)):
                    initial = (
                        (1048576.0 if ch == 0 else -1048576.0 if ch == 1 else F(1 / 17))
                        if seeded
                        else 0.0
                    )
                    expected = initial
                    for k in range(fanout):
                        y = expert_value(k, t, ch)
                        expected = fmadd(weight(k, t), y, expected)
                    if seeded and fanout == 6 and t == 0 and ch == 0:
                        separate = 0.0
                        for k in range(fanout):
                            y = F([16, 1 / 17, -16, -1 / 31, 0.5, -0.25][k])
                            separate = fmadd(
                                selected_slot_weight(k, fanout), y, separate
                            )
                        assert expected != F(
                            initial + separate
                        ), "seed order witness collapsed"
                    if residual:
                        residual_value = (
                            1.0 if ch == 0 else -1.0 if ch == 1 else F(1 / 17)
                        )
                        expected = F(residual_value + expected)
                        if t == 0 and ch == 0:
                            before = 1.0
                            for k in range(fanout):
                                before = fmadd(
                                    weight(k, t), expert_value(k, t, ch), before
                                )
                            assert (
                                expected == 1.0 and before == 0.0
                            ), "post-add order witness collapsed"
                    else:
                        ideal = initial + math.fsum(
                            weight(k, t) * expert_value(k, t, ch) for k in range(fanout)
                        )
                        assert abs(expected - ideal) <= 1e-4 + 5e-4 * abs(ideal)
                    out.put("out", t * model_width + ch, expected, c * model_width)
            out.end()
            out.scenario(
                name,
                [
                    ("ys", c * fanout * model_width, "f32", "0.0"),
                    ("weights", c * fanout, "f32", "0.0"),
                    ("count", 3, "i32", 99),
                    ("out", c * model_width, "f32", "77.0"),
                    *([("seed", c * model_width, "f32", "99.0")] if seeded else []),
                ],
                ["out"],
            )
            if residual and c in (1, 17) and a == c:
                emit_residual_comparison(out, name, c)
            if (
                not residual
                and c in (1, 17)
                and a == c
                and (model_width, fanout, seeded)
                in (
                    (2880, 4, False),
                    (2048, 6, False),
                    (2048, 8, False),
                    (2048, 4, True),
                    (2048, 6, True),
                    (2048, 8, True),
                )
            ):
                benchmark_aliases(
                    out,
                    name,
                    f"ordered_combine_c{c}_d{model_width}_t{fanout}_{'postadd' if residual else 'seeded' if seeded else 'zero'}",
                )


def emit_activation(out):
    name = "activation"
    args = ["gate", "up", "out"]
    out.add(
        "kernel.decl @routed.activation() launch(%gate: buffer, %up: buffer, %out: buffer)"
    )
    out.func(name + ".init", args)
    for key in ("gate", "up"):
        out.view(key, 14)
    vals = [(g, u) for g in (-8, -4, -1, 0, 1, 4, 8) for u in (-0.75, 1.25)]
    for i, (g, u) in enumerate(vals):
        out.put("gate", i, g, 14)
        out.put("up", i, u, 14)
    out.end()
    out.command(
        name + ".actual",
        args,
        "  kernel.launch @routed.activation[](%gate, %up, %out) : [](buffer, buffer, buffer)",
    )
    out.func(name + ".expected", args)
    out.view("out", 14)
    for i, (g, u) in enumerate(vals):
        out.put("out", i, F(g / (1 + math.exp(-g)) * u), 14)
    out.end()
    out.scenario(
        name,
        [
            ("gate", 14, "f32", "0.0"),
            ("up", 14, "f32", "0.0"),
            ("out", 14, "f32", "77.0"),
        ],
        ["out"],
        approx={"out": (5e-4, 2e-3)},
    )


def emit_weight_initializer(
    out, name, tag, width, columns, up=False, middle=False, amplitude=1, experts=128
):
    block_values, block_bytes = BLOCKS[tag]
    blocks = width // block_values
    row_bytes = blocks * block_bytes
    expert_bytes = columns * row_bytes
    # Row patterns depend only on expert parity and the five-code phase.
    # Q6_K instead varies with channel parity. All other weight bytes retain
    # their scenario fill, including unselected experts and columns.
    phases = 2 if tag == 14 else 5
    patterns = b"".join(
        packet(
            tag,
            parity,
            phase if tag == 14 else (phase - parity) % phases,
            block,
            up=up,
            down=width != out.model_width,
            amplitude=amplitude,
        )
        for parity in range(2)
        for phase in range(phases)
        for block in range(blocks)
    )
    out.add(f'global.rodata.def @{name}.rows = bytes("{patterns.hex()}")')
    out.func(name, ["weight"])
    experts_to_init = [0] if experts == 1 else list(range(8))
    if experts != 1:
        if middle:
            experts_to_init.extend((experts // 2 - 1, experts // 2))
        experts_to_init.extend(range(experts - 8, experts))
    out.add(f"""  %rows = global.load @{name}.rows : buffer
  %row_bytes = index.constant {row_bytes} : offset""")
    for expert in dict.fromkeys(experts_to_init):
        for column in dict.fromkeys((0, 1, columns - 1)):
            phase = column % 2 if tag == 14 else (expert + column) % phases
            pattern_at = ((expert % 2) * phases + phase) * row_bytes
            target_at = expert * expert_bytes + column * row_bytes
            suffix = f"{expert}_{column}"
            out.add(f"""  %src_{suffix} = index.constant {pattern_at} : offset
  %dst_{suffix} = index.constant {target_at} : offset
  buffer.copy %rows[%src_{suffix}], %weight[%dst_{suffix}], %row_bytes""")
    out.end()


def put_packed(out, buffer, values, rows, width):
    total = rows * width * 5 // 4
    out.view(buffer, total, "i8")
    out.add(
        f"  %{buffer}_metadata_origin = index.constant {rows * width} : offset\n  %{buffer}_metadata = buffer.view %{buffer}[%{buffer}_metadata_origin] : buffer -> view<{rows * width // 16}xf32>"
    )
    for row, xs in enumerate(values):
        qs, metadata = quantize(xs)
        for i, q in enumerate(qs):
            if q:
                out.put(buffer, row * width + i, q % 256, total, "i8")
        for g, (scale, raw_sum) in enumerate(metadata):
            if scale or raw_sum:
                out.store(
                    buffer + "_metadata",
                    2 * (row * width // 32 + g),
                    scale,
                    shape=f"{rows * width // 16}xf32",
                )
                out.store(
                    buffer + "_metadata",
                    2 * (row * width // 32 + g) + 1,
                    raw_sum,
                    shape=f"{rows * width // 16}xf32",
                )


def expert_hidden(
    row,
    expert,
    xs=None,
    gate_tag=12,
    up_tag=12,
    gate_amplitude=1,
    up_amplitude=1,
    hidden=768,
    model_width=2048,
    scaled_f16=False,
):
    xs = xrow(row, model_width) if xs is None else xs
    dots = [
        (
            ch,
            dot(
                gate_tag,
                expert,
                ch,
                xs,
                amplitude=gate_amplitude,
                model_width=model_width,
                scaled_f16=scaled_f16,
            ),
            dot(
                up_tag,
                expert,
                ch,
                xs,
                True,
                amplitude=up_amplitude,
                model_width=model_width,
                scaled_f16=scaled_f16,
            ),
        )
        for ch in (0, 1, hidden - 1)
    ]
    values = [0.0] * hidden
    for ch, gate, up in dots:
        assert abs(gate) <= 8 and abs(up) <= 8, (gate, up)
        values[ch] = F(gate / (1 + math.exp(-gate)) * up)
    if not scaled_f16:
        quantize(values)  # The split-Q8 branch retains its frozen pack domain.
    return dots, values


def emit_indexed(out):
    emit_weight_initializer(out, "weight_gate", 12, 2048, 768)
    emit_weight_initializer(out, "weight_up", 12, 2048, 768, True)
    emit_weight_initializer(out, "weight_down4", 12, 768, 2048)
    emit_weight_initializer(out, "weight_down6", 14, 768, 2048)
    out.add(
        "kernel.decl @routed.observe_gate_up(%N: index, %R: index, %K: index, %X: index, %T: index) launch(%N0: index, %R0: index, %K0: index, %X0: index, %T0: index, %count: buffer, %ids: buffer, %packed: buffer, %gate: buffer, %up: buffer, %hidden: buffer, %gate_out: buffer, %up_out: buffer)"
    )
    down = single_symbol()
    leaf_declaration(out, down)
    for c in CAPACITIES:
        for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
            rows = 8 * c
            valid_rows = a * 8 if 0 <= a <= c else 0
            ids = [route(t, 1 if c in (8, 17) else 0)[2] for t in range(c)]
            if c == 1 and a == 1:
                # Leaf-only clamp defense and duplicates; public composition
                # still accepts only the IDs its router produces.
                ids = [[-3, 128, 127, 0, 127, 0, 120, 121]]
            for kind in ("gate", "down4", "down6"):
                name = f'indexed_{kind}_c{c}_a{a if a >= 0 else "negative"}'
                gate = kind == "gate"
                tag = 14 if kind == "down6" else 12
                width = 2048 if gate else 768
                columns = 768 if gate else 2048
                prows = c if gate else rows
                packed_bytes = prows * width * 5 // 4
                wb = 113246208 if tag == 12 else 165150720
                outputs = ["hidden", "gate_out", "up_out"] if gate else ["out"]
                args = (
                    ["packed", "ids", "count", "gate", "up"] + outputs
                    if gate
                    else ["packed", "ids", "count", "down", "out"]
                )
                out.func(name + ".init", args)
                count_init(out, a)
                out.view("ids", rows, "i32")
                for t in range(c):
                    for k, eid in enumerate(ids[t]):
                        out.put("ids", t * 8 + k, eid, rows, "i32")
                exact_dots = c == 1 and a == 1
                fixed_values = [xrow(t, width) for t in range(prows)]
                if exact_dots:
                    for xs in fixed_values:
                        xs[0], xs[1], xs[2], xs[-1] = 127 / 128, -0.5, 0.25, 127 / 128
                put_packed(out, "packed", fixed_values, prows, width)
                if gate:
                    out.add(
                        "  func.call @weight_gate(%gate) : (buffer)\n  func.call @weight_up(%up) : (buffer)"
                    )
                else:
                    out.add(f"  func.call @weight_{kind}(%down) : (buffer)")
                out.end()
                body = f"  %R = index.constant {rows} : index\n  %N = index.constant {columns} : index\n"
                if gate:
                    body += "  kernel.launch @routed.observe_gate_up[%N, %R, %profile_D, %profile_X, %profile_T](%N, %R, %profile_D, %profile_X, %profile_T, %count, %ids, %packed, %gate, %up, %hidden, %gate_out, %up_out) : [index, index, index, index, index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
                else:
                    body += leaf_launch(down, ["down"], "out", codecs=(tag,))
                out.command(name + ".actual", args, body)
                out.func(name + ".expected", args)
                for key in outputs:
                    out.zero(key, rows * columns)
                for row in range(valid_rows):
                    expert = max(0, min(127, ids[row // 8][row % 8]))
                    if gate:
                        dots, hidden = expert_hidden(
                            row // 8, expert, fixed_values[row // 8]
                        )
                        for ch, gd, ud in dots:
                            out.put("gate_out", row * 768 + ch, gd, rows * 768)
                            out.put("up_out", row * 768 + ch, ud, rows * 768)
                            out.put("hidden", row * 768 + ch, hidden[ch], rows * 768)
                    else:
                        for ch in (0, 1, 2047):
                            value = dot(tag, expert, ch, fixed_values[row])
                            assert abs(value) <= 16, value
                            out.put("out", row * 2048 + ch, value, rows * 2048)
                out.end()
                tensors = [
                    ("packed", packed_bytes // 4, "i32", 0),
                    ("ids", rows, "i32", -999),
                    ("count", 3, "i32", 99),
                ]
                tensors += (
                    [("gate", wb, "i8", 0), ("up", wb, "i8", 0)]
                    if gate
                    else [("down", wb, "i8", 0)]
                )
                tensors += [(key, rows * columns, "f32", "99.0") for key in outputs]
                budgets = {
                    key: ((5e-4, 2e-3) if key == "hidden" else (1e-4, 5e-4))
                    for key in outputs
                }
                if exact_dots:
                    budgets = {"hidden": (5e-4, 2e-3)} if gate else {}
                out.scenario(name, tensors, outputs, approx=budgets)


def emit_composition(out):
    out.add(
        "template.decl @llm.ffn.direct_routed(%C: index,%D:index,%F:index,%X:index,%T:index, %GT: index, %UT: index, %tag: index, %GB: index, %UB: index, %DB: index, %count: buffer, %input: buffer, %router: view<[%X]x[%D]xf32>, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %down: view<[%DB]xi8>, %out: buffer)"
    )
    for c in CAPACITIES:
        for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
            for tag in (12, 14):
                name = f'composition_q{tag}_c{c}_a{a if a >= 0 else "negative"}'
                db = 113246208 if tag == 12 else 165150720
                args = ["x", "router", "gate", "up", "down", "count", "out"]
                out.func(name + ".init", args)
                count_init(out, a)
                out.zero("x", c * 2048)
                out.view("router", 128 * 2048)
                for t in range(c):
                    for ch, v in enumerate(xrow(t)):
                        if v:
                            out.put(
                                "x",
                                t * 2048 + ch,
                                v if 0 <= t < a <= c else -777.0,
                                c * 2048,
                            )
                for e in range(128):
                    w = 1 + 0.25 * (e - 120) if e >= 120 else -3 + e / 128
                    out.put("router", e * 2048, w, 128 * 2048)
                out.add(
                    f"  func.call @weight_gate(%gate) : (buffer)\n  func.call @weight_up(%up) : (buffer)\n  func.call @weight_down{4 if tag == 12 else 6}(%down) : (buffer)"
                )
                out.end()
                body = f"""  %C = index.constant {c} : index
  %tag = index.constant {tag} : index
  %q4 = index.constant 12 : index
  %GB = index.constant 113246208 : index
  %DB = index.constant {db} : index
  %origin = index.constant 0 : offset
  %rv = buffer.view %router[%origin] : buffer -> view<128x2048xf32>
  %gv = buffer.view %gate[%origin] : buffer -> view<[%GB]xi8>
  %uv = buffer.view %up[%origin] : buffer -> view<[%GB]xi8>
  %dv = buffer.view %down[%origin] : buffer -> view<[%DB]xi8>
  template.apply<@llm.ffn.direct_routed>(%C,%profile_D,%profile_F,%profile_X,%profile_T, %q4, %q4, %tag, %GB, %GB, %DB, %count, %x, %rv, %gv, %uv, %dv, %out) : (index, index, index, index, index, index, index, index, index, index, index, buffer, buffer, view<128x2048xf32>, view<[%GB]xi8>, view<[%GB]xi8>, view<[%DB]xi8>, buffer)"""
                out.command(name + ".actual", args, body)
                out.func(name + ".expected", args)
                out.zero("out", c * 2048)
                for t in range(a if 0 <= a <= c else 0):
                    _, _, ids, weights = route(t, 1)
                    hidden = [expert_hidden(t, e)[1] for e in ids]
                    for ch in (0, 1, 2047):
                        result = 0.0
                        for k, e in enumerate(ids):
                            y = dot(tag, e, ch, hidden[k])
                            assert abs(y) <= 16, y
                            result = fmadd(weights[k], y, result)
                        out.put("out", t * 2048 + ch, result, c * 2048)
                out.end()
                tensors = [
                    ("x", c * 2048, "f32", "0.0"),
                    ("router", 128 * 2048, "f32", "0.0"),
                    ("gate", 113246208, "i8", 0),
                    ("up", 113246208, "i8", 0),
                    ("down", db, "i8", 0),
                    ("count", 3, "i32", 99),
                    ("out", c * 2048, "f32", "99.0"),
                ]
                out.scenario(name, tensors, ["out"], approx={"out": (1e-3, 3e-3)})


def emit_raw_codes(out):
    out.add(
        "kernel.decl @routed.raw_codes(%tag: index) launch(%tag0: index, %weight: buffer, %codes: buffer, %metadata: buffer)"
    )
    for tag in (12, 14):
        size = {12: 144, 14: 210}[tag]
        data = bytearray((i * 73 + 29) % 256 for i in range(size))
        if tag == 12:
            struct.pack_into("<ee", data, 0, 0.125, -0.0625)
        else:
            struct.pack_into("<e", data, 208, -0.125)
        name = f"wire_q{tag}"
        args = ["weight", "codes", "metadata"]
        out.func(name + ".init", args)
        out.view("weight", size, "i8")
        for i, b in enumerate(data):
            out.put("weight", i, b, size, "i8")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"  %tag = index.constant {tag} : index\n  kernel.launch @routed.raw_codes[%tag](%tag, %weight, %codes, %metadata) : [index](index, buffer, buffer, buffer)",
        )
        out.func(name + ".expected", args)
        out.view("codes", 256)
        out.view("metadata", 16)
        for k in range(256):
            code, scale, minimum = decode(data, tag, k)
            out.put("codes", k, code, 256)
        for g in range(8):
            _, scale, minimum = decode(data, tag, g * 32)
            if tag == 14:
                _, minimum, _ = decode(data, tag, g * 32 + 16)
            out.put("metadata", g * 2, scale, 16)
            out.put("metadata", g * 2 + 1, minimum, 16)
        out.end()
        out.scenario(
            name,
            [
                ("weight", size, "i8", 0),
                ("codes", 256, "f32", "999.0"),
                ("metadata", 16, "f32", "99.0"),
            ],
            ["codes", "metadata"],
        )


def emit_extreme_router(out):
    # Separate finite-logit safety regression, outside the bounded accuracy domain.
    # Sparse F32 dot is exactly -15*2^124 and cannot be dominated by padded lanes.
    name = "route_extreme_finite_tie"
    value = F(-15 * 2**124)
    args = ["x", "router", "count", "ids", "weights", "logits", "probabilities"]
    out.add(
        "kernel.decl @routed.observe_route(%C: index, %X: index, %D: index, %T: index) launch(%C0: index, %X0: index, %D0: index, %T0: index, %x: buffer, %w: buffer, %count: buffer, %ids: buffer, %weights: buffer, %logits: buffer, %probabilities: buffer)"
    )
    out.func(name + ".init", args)
    count_init(out, 1)
    out.view("x", 2048)
    out.put("x", 0, 1.0, 2048)
    out.view("router", 128 * 2048)
    for e in range(128):
        out.put("router", e * 2048, value, 128 * 2048)
    out.end()
    out.command(
        name + ".actual",
        args,
        "  %C = index.constant 1 : index\n  kernel.launch @routed.observe_route[%C, %profile_X, %profile_D,%profile_T](%C, %profile_X, %profile_D,%profile_T, %x, %router, %count, %ids, %weights, %logits, %probabilities) : [index,index,index,index](index,index,index,index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)",
    )
    out.func(name + ".expected", args)
    for key, size, typ in [
        ("ids", 8, "i32"),
        ("weights", 8, "f32"),
        ("logits", 128, "f32"),
        ("probabilities", 128, "f32"),
    ]:
        out.view(key, size, typ)
    for k in range(8):
        out.put("ids", k, k, 8, "i32")
        out.put("weights", k, 0.125, 8)
    for e in range(128):
        out.put("logits", e, value, 128)
        out.put("probabilities", e, 1 / 128, 128)
    out.end()
    out.scenario(
        name,
        [
            ("x", 2048, "f32", "0.0"),
            ("router", 128 * 2048, "f32", "0.0"),
            ("count", 3, "i32", 99),
            ("ids", 8, "i32", 999),
            ("weights", 8, "f32", "99.0"),
            ("logits", 128, "f32", "99.0"),
            ("probabilities", 128, "f32", "99.0"),
        ],
        ["ids", "weights", "logits", "probabilities"],
    )


def emit_denominator(out):
    name = "denominator_clamp"
    args = ["probabilities", "out"]
    out.add(
        "kernel.decl @routed.denominator() launch(%probabilities: buffer, %out: buffer)"
    )
    values = [
        [0.0] * 8,
        [F((k + 1) * 2**-24) for k in range(8)],
        [F((k + 1) / 31) for k in range(8)],
    ]
    out.func(name + ".init", args)
    out.view("probabilities", 24)
    for row, xs in enumerate(values):
        for k, v in enumerate(xs):
            out.put("probabilities", row * 8 + k, v, 24)
    out.end()
    out.command(
        name + ".actual",
        args,
        "  kernel.launch @routed.denominator[](%probabilities, %out) : [](buffer, buffer)",
    )
    out.func(name + ".expected", args)
    out.view("out", 24)
    for row, xs in enumerate(values):
        total = 0.0
        for v in xs:
            total = F(total + v)
        for k, v in enumerate(xs):
            out.put("out", row * 8 + k, F(v / max(total, 2**-14)), 24)
    out.end()
    out.scenario(
        name, [("probabilities", 24, "f32", "0.0"), ("out", 24, "f32", "77.0")], ["out"]
    )


def single_symbol(gate=False, model_width=2048, reduction_width=768):
    if gate:
        waves = 3 if model_width > 2048 else 2
        return f"llm.experts.indexed_gate_w{waves}_small"
    waves = 2 if reduction_width > 1024 else 1
    return f"llm.experts.indexed_down_w{waves}_small"


def paired_symbol(model_width=2048):
    waves = 3 if model_width > 2048 else 2
    return f"llm.experts.indexed_swiglu_w{waves}_small"


def observed_pair_symbol(gate, up, model_width):
    symbol = "routed.observe_gate_up"
    if gate != 12 or up != 12:
        symbol += f"_g{gate}_u{up}"
    return symbol + ("_three_wave" if model_width > 2048 else "")


def leaf_declaration(out, symbol, paired=False, observed=False):
    arguments = "%N0:index,%R0:index,%K0:index,%X0:index,%T0:index,%count:buffer,%ids:buffer,%packed:buffer,%w:buffer,"
    if paired:
        arguments += "%u:buffer,"
    arguments += "%out:buffer"
    if observed:
        arguments += ",%gate_out:buffer,%up_out:buffer"
    grid = "%N:index,%R:index,%K:index,%X:index,%T:index"
    if not observed:
        codecs = "%tag:index,%up_tag:index," if paired else "%tag:index,"
        grid = codecs + grid + ",%minimum:index,%control:view<3xi32>"
        arguments = codecs + arguments
    out.add(f"kernel.decl @{symbol}({grid}) launch({arguments})")


def leaf_launch(symbol, weights, output, observed=(), minimum=0, *, codecs=()):
    old = symbol.startswith("routed.reference.")
    width = "%profile_D" if "gate_" in symbol or "swiglu" in symbol else "%profile_F"
    indices = ["%N", "%R"] + ([] if old else [width, "%profile_X", "%profile_T"])
    codec_names = [f"%codec_{output}_{i}" for i in range(len(codecs))]
    indices = codec_names + indices
    names = indices + ["%count", "%ids", "%packed"]
    names += ["%" + key for key in weights + [output] + list(observed)]
    workloads = list(indices)
    workload_types = ["index"] * len(indices)
    preparation = "".join(
        f"  {name} = index.constant {tag} : index\n"
        for name, tag in zip(codec_names, codecs, strict=True)
    )
    if symbol.startswith("llm.experts.indexed_"):
        assert len(codecs) == len(weights)
        origin, threshold, control = (
            f"%small_{field}_{output}" for field in ("origin", "minimum", "control")
        )
        preparation += (
            f"  {origin} = index.constant 0 : offset\n"
            f"  {threshold} = index.constant {minimum} : index\n"
            f"  {control} = buffer.view %count[{origin}] : buffer -> view<3xi32>\n"
        )
        workloads += [threshold, control]
        workload_types += ["index", "view<3xi32>"]
    argument_types = ["index"] * len(indices) + ["buffer"] * (len(names) - len(indices))
    return (
        preparation
        + f"  kernel.launch @{symbol}["
        + ",".join(workloads)
        + "]("
        + ",".join(names)
        + ") : ["
        + ",".join(workload_types)
        + "]("
        + ",".join(argument_types)
        + ")"
    )


def compare_rows(out, left, right, flags, exact=False, atol=5e-4, rtol=2e-3):
    out.add(
        f"""  %exact_{flags} = scalar.constant {int(exact)} : i32
  %atol_{flags} = scalar.constant {atol} : f32
  %rtol_{flags} = scalar.constant {rtol} : f32
  kernel.launch @routed.compare_rows[%R,%N](%R,%N,%exact_{flags},%atol_{flags},%rtol_{flags},%{left},%{right},%{flags}) : [index,index](index,index,i32,f32,f32,buffer,buffer,buffer)"""
    )


def comparison_declarations(out):
    out.add(
        "kernel.decl @routed.compare_rows(%R:index,%N:index) launch(%R0:index,%N0:index,%exact:i32,%atol:f32,%rtol:f32,%left:buffer,%right:buffer,%flags:buffer)"
    )
    out.add(
        "kernel.decl @routed.swiglu_rows(%R:index,%N:index) launch(%R0:index,%N0:index,%gate:buffer,%up:buffer,%out:buffer)"
    )


def selected_ids(c, experts=128, fanout=8):
    order = (
        0,
        experts // 2 - 1,
        experts - 1,
        experts // 2,
        experts - 1,
        0,
        experts // 2 - 1,
        1,
    )
    return [[order[(t + k) % 8] for k in range(fanout)] for t in range(c)]


def init_indexed_inputs(
    out,
    name,
    args,
    c,
    active,
    width,
    gate,
    initializers,
    exact=False,
    experts=128,
    invalid_ids=False,
):
    fanout = out.fanout
    rows = fanout * c
    prows = c if gate else rows
    values = [xrow(t, width) for t in range(prows)]
    if exact:
        for xs in values:
            xs[0], xs[1], xs[2], xs[-1] = 127 / 128, -0.5, 0.25, 127 / 128
    ids = selected_ids(c, experts, fanout)
    if invalid_ids:
        for row in ids:
            row[0], row[1] = -1, experts + 17
    out.func(name + ".init", args)
    count_init(out, active)
    out.view("ids", rows, "i32")
    for t in range(c):
        for k, expert in enumerate(ids[t]):
            out.put("ids", fanout * t + k, expert, rows, "i32")
    put_packed(out, "packed", values, prows, width)
    for initializer, buffer in initializers:
        out.add(f"  func.call @{initializer}(%{buffer}) : (buffer)")
    out.end()
    tensors = [
        ("packed", prows * width * 5 // 16, "i32", 0),
        ("ids", rows, "i32", -999),
        ("count", 3, "i32", 99),
    ]
    return (
        [[max(0, min(experts - 1, expert)) for expert in row] for row in ids],
        values,
        tensors,
    )


def emit_formats_wire(out):
    for tag, suffix in ((13, "q5"), (8, "q8"), (6, "q5_0")):
        out.add(
            f"kernel.decl @routed.format_codes_{suffix}() launch(%weight:buffer,%codes:buffer,%metadata:buffer)"
        )
        size = BLOCKS[tag][1]
        data = bytearray((73 * i + 29) % 256 for i in range(size))
        if tag == 13:
            struct.pack_into("<ee", data, 0, -0.125, 0.0625)
        else:
            struct.pack_into("<e", data, 0, -0.125)
        name = f"format_wire_q{tag}"
        args = ["weight", "codes", "metadata"]
        out.func(name + ".init", args)
        out.view("weight", size, "i8")
        for i, byte in enumerate(data):
            out.put("weight", i, byte, size, "i8")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"  kernel.launch @routed.format_codes_{suffix}[](%weight,%codes,%metadata) : [](buffer,buffer,buffer)",
        )
        out.func(name + ".expected", args)
        out.view("codes", 256)
        out.view("metadata", 16)
        for k in range(BLOCKS[tag][0]):
            code, _, _ = decode(data, tag, k)
            out.put("codes", k, code, 256)
        for group in range(BLOCKS[tag][0] // 32):
            _, scale, minimum = decode(data, tag, group * 32)
            out.put("metadata", 2 * group, scale, 16)
            out.put("metadata", 2 * group + 1, minimum, 16)
        out.end()
        out.scenario(
            name,
            [
                ("weight", size, "i8", 0),
                ("codes", 256, "f32", "999.0"),
                ("metadata", 16, "f32", "99.0"),
            ],
            ["codes", "metadata"],
        )


def format_projection_amplitude(tag):
    # The signed Q6 witness has cancellation between its positive/negative
    # subgroups. A power-of-two header scale gives its new mixed-pair corpus
    # comparable preactivation magnitude to the unsigned K-format witnesses,
    # keeping nonzero hidden pack groups inside the unchanged finite domain.
    # Existing E1 and old/new parity calls retain their default amplitude one.
    return 16 if tag == 14 else 1


def emit_formats_pair(
    out, gate_tag, up_tag, c=1, expert_width=768, experts=128, *, codec_sweep=False
):
    fanout = out.fanout
    model_width = out.model_width
    assert gate_tag in GATE_TAGS and up_tag in GATE_TAGS
    ga, ua = map(format_projection_amplitude, (gate_tag, up_tag))
    emit_weight_initializer(
        out,
        "format_gate",
        gate_tag,
        model_width,
        expert_width,
        middle=True,
        amplitude=ga,
        experts=experts,
    )
    emit_weight_initializer(
        out,
        "format_up",
        up_tag,
        model_width,
        expert_width,
        up=True,
        middle=True,
        amplitude=ua,
        experts=experts,
    )
    pair = paired_symbol(model_width)
    observer = observed_pair_symbol(gate_tag, up_tag, model_width)
    single = single_symbol(gate=True, model_width=model_width)
    leaf_declaration(out, pair, paired=True)
    leaf_declaration(out, observer, paired=True, observed=True)
    leaf_declaration(out, single)
    comparison_declarations(out)
    rows, columns = fanout * c, expert_width
    float_outputs = [
        "hidden",
        "observed_hidden",
        "gate_out",
        "up_out",
        "gate_single",
        "up_single",
        "separate_hidden",
    ]
    flag_outputs = ["pair_flags", "gate_flags", "up_flags"]
    outputs = float_outputs + flag_outputs
    args = ["packed", "ids", "count", "gate", "up"] + outputs
    counts = sorted({-1, 0, 1, c // 2, c, c + 1})
    if codec_sweep and c == 1 and (gate_tag, up_tag) != (12, 8):
        # Keep count-boundary checks on one mixed pair per wave width.
        counts = (1,)
    for a in counts:
        name = f'format_pair_g{gate_tag}_u{up_tag}_c{c}_a{a if a >= 0 else "negative"}'
        exact = c == a == 1
        ids, values, tensors = init_indexed_inputs(
            out,
            name,
            args,
            c,
            a,
            model_width,
            True,
            [("format_gate", "gate"), ("format_up", "up")],
            exact,
            experts=experts,
        )
        body = f"  %N = index.constant {columns} : index\n  %R = index.constant {rows} : index\n"
        body += (
            leaf_launch(pair, ["gate", "up"], "hidden", codecs=(gate_tag, up_tag))
            + "\n"
        )
        body += (
            leaf_launch(
                observer, ["gate", "up"], "observed_hidden", ("gate_out", "up_out")
            )
            + "\n"
        )
        body += leaf_launch(single, ["gate"], "gate_single", codecs=(gate_tag,)) + "\n"
        body += leaf_launch(single, ["up"], "up_single", codecs=(up_tag,)) + "\n"
        body += "  kernel.launch @routed.swiglu_rows[%R,%N](%R,%N,%gate_single,%up_single,%separate_hidden) : [index,index](index,index,buffer,buffer,buffer)\n"
        # Comparisons execute on the two real operation outputs. Expected flags
        # remain independently fixed zero; scalar goldens also check each output.
        compare = Emit()
        compare.lines = []
        compare_rows(compare, "hidden", "separate_hidden", "pair_flags")
        compare_rows(
            compare, "gate_out", "gate_single", "gate_flags", exact, 1e-4, 5e-4
        )
        compare_rows(compare, "up_out", "up_single", "up_flags", exact, 1e-4, 5e-4)
        out.command(name + ".actual", args, body + "\n".join(compare.lines))
        out.func(name + ".expected", args)
        for key in float_outputs:
            out.zero(key, rows * columns)
        for key in flag_outputs:
            out.zero(key, rows * columns, "i32")
        for row in range(fanout * a if 0 <= a <= c else 0):
            expert = ids[row // fanout][row % fanout]
            dots, hidden = expert_hidden(
                row // fanout,
                expert,
                values[row // fanout],
                gate_tag,
                up_tag,
                ga,
                ua,
                expert_width,
                model_width=model_width,
            )
            for ch, gd, ud in dots:
                for key, value in (
                    ("gate_out", gd),
                    ("gate_single", gd),
                    ("up_out", ud),
                    ("up_single", ud),
                    ("hidden", hidden[ch]),
                    ("observed_hidden", hidden[ch]),
                    ("separate_hidden", hidden[ch]),
                ):
                    out.put(key, row * columns + ch, value, rows * columns)
        out.end()
        tensors += [
            (
                "gate",
                weight_bytes(gate_tag, expert_width, experts, model_width=model_width),
                "i8",
                0,
            ),
            (
                "up",
                weight_bytes(up_tag, expert_width, experts, model_width=model_width),
                "i8",
                0,
            ),
        ]
        tensors += [(key, rows * columns, "f32", "99.0") for key in float_outputs]
        tensors += [(key, rows * columns, "i32", 77) for key in flag_outputs]
        approx = {
            key: ((5e-4, 2e-3) if "hidden" in key else (1e-4, 5e-4))
            for key in float_outputs
            if not exact or "hidden" in key
        }
        out.scenario(name, tensors, outputs, approx=approx)


def emit_formats_down(out, tag, c=1, hidden=768, experts=128, invalid_ids=False):
    fanout = out.fanout
    model_width = out.model_width
    assert tag in DOWN_TAGS
    emit_weight_initializer(
        out, "format_down", tag, hidden, model_width, middle=True, experts=experts
    )
    symbol = single_symbol(reduction_width=hidden)
    leaf_declaration(out, symbol)
    rows = fanout * c
    args = ["packed", "ids", "count", "down", "out"]
    for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
        name = f'format_down_q{tag}_c{c}_a{a if a >= 0 else "negative"}'
        exact = c == a == 1
        ids, values, tensors = init_indexed_inputs(
            out,
            name,
            args,
            c,
            a,
            hidden,
            False,
            [("format_down", "down")],
            exact,
            experts=experts,
            invalid_ids=invalid_ids,
        )
        out.command(
            name + ".actual",
            args,
            f"  %N = index.constant {model_width} : index\n  %R = index.constant {rows} : index\n"
            + leaf_launch(symbol, ["down"], "out", codecs=(tag,)),
        )
        out.func(name + ".expected", args)
        out.zero("out", rows * model_width)
        for row in range(fanout * a if 0 <= a <= c else 0):
            expert = ids[row // fanout][row % fanout]
            for ch in (0, 1, (model_width - 1)):
                value = dot(tag, expert, ch, values[row])
                assert abs(value) <= 16, value
                out.put("out", row * model_width + ch, value, rows * model_width)
        out.end()
        tensors += [
            (
                "down",
                weight_bytes(tag, hidden, experts, model_width=model_width),
                "i8",
                0,
            ),
            ("out", rows * model_width, "f32", "99.0"),
        ]
        out.scenario(
            name, tensors, ["out"], approx={} if exact else {"out": (1e-4, 5e-4)}
        )


def emit_formats_composition(
    out,
    gate_tag,
    up_tag,
    down_tag,
    c=1,
    expert_width=768,
    experts=128,
    selected=False,
    seeded=False,
    residual=False,
):
    model_width = out.model_width
    fanout = out.fanout
    assert selected or fanout == 8
    assert not (seeded and residual)
    assert not (seeded or residual) or selected
    suffix = "_seeded" if seeded else ""
    seed_formal = ",%seed:buffer" if seeded else ""
    seed_operand = ",%seed" if seeded else ""
    seed_type = ",buffer" if seeded else ""
    destination_fill = 0.25 if residual else 99.0
    packets = selected_ids(c, experts, fanout)
    slot_weights = [
        F(v) for v in (0.5, -0.25, 0.0, 0.375, 0.125, -0.125, 0.0625, 0.25)[:fanout]
    ]
    assert gate_tag in GATE_TAGS and up_tag in GATE_TAGS and down_tag in DOWN_TAGS
    ga, ua = map(format_projection_amplitude, (gate_tag, up_tag))
    # xrow repeats every three tokens. Cache deterministic projections by the
    # complete input recipe; weights and the ordered mix remain token-specific.
    hidden_cache, down_cache = {}, {}
    emit_weight_initializer(
        out,
        "format_gate",
        gate_tag,
        model_width,
        expert_width,
        amplitude=ga,
        middle=selected,
        experts=experts,
    )
    emit_weight_initializer(
        out,
        "format_up",
        up_tag,
        model_width,
        expert_width,
        up=True,
        amplitude=ua,
        middle=selected,
        experts=experts,
    )
    emit_weight_initializer(
        out,
        "format_down",
        down_tag,
        expert_width,
        model_width,
        experts=experts,
        middle=selected,
    )
    definition = f"template.decl @llm.ffn.selected_experts{suffix}(%C:index,%D:index,%F:index,%X:index,%T:index,%GT:index,%UT:index,%DT:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%ids:buffer,%weights:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%out:buffer{seed_formal})"
    if residual:
        definition = definition.replace(
            "selected_experts(", "selected_experts_body("
        ).removesuffix(")")
        definition += ",%seeded:i1,%post_add:i1,%seed:buffer)"
    out.add(
        definition
        if selected
        else "template.decl @llm.ffn.direct_routed(%C:index,%D:index,%F:index,%X:index,%T:index,%GT:index,%UT:index,%DT:index,%GB:index,%UB:index,%DB:index,%count:buffer,%x:buffer,%router:view<[%X]x[%D]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>,%out:buffer)"
    )
    gb, ub, db = [
        weight_bytes(tag, expert_width, experts, model_width=model_width)
        for tag in (gate_tag, up_tag, down_tag)
    ]
    args = (
        ["x"]
        + (["ids", "weights"] if selected else ["router"])
        + ["gate", "up", "down", "count", "out"]
        + (["seed"] if seeded else [])
    )
    for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
        name = f'format_composition_{gate_tag}_{up_tag}_{down_tag}_c{c}_a{a if a >= 0 else "negative"}'
        out.func(name + ".init", args)
        count_init(out, a)
        if seeded:
            out.zero("seed", c * model_width)
            for t in range(c):
                for ch, value in [(0, 0.125), (1, -0.25), (model_width - 1, 0.5)]:
                    out.put("seed", t * model_width + ch, value, c * model_width)
        out.zero("x", c * model_width)
        if selected:
            out.view("ids", c * fanout, "i32")
            out.view("weights", c * fanout)
            for t in range(c):
                for k in range(fanout):
                    out.put("ids", t * fanout + k, packets[t][k], c * fanout, "i32")
                    out.put(
                        "weights",
                        t * fanout + k,
                        slot_weights[(k + t) % fanout],
                        c * fanout,
                    )
        else:
            out.view("router", experts * model_width)
        for t in range(c):
            for ch, v in enumerate(xrow(t, model_width)):
                if v:
                    out.put(
                        "x",
                        t * model_width + ch,
                        v if 0 <= t < a <= c else -777.0,
                        c * model_width,
                    )
        if not selected:
            for expert in range(experts):
                value = (
                    1 + 0.25 * (expert - (experts - 8))
                    if expert >= experts - 8
                    else -3 + expert / experts
                )
                out.put("router", expert * model_width, value, experts * model_width)
        out.add(
            "  func.call @format_gate(%gate) : (buffer)\n"
            "  func.call @format_up(%up) : (buffer)\n"
            "  func.call @format_down(%down) : (buffer)"
        )
        out.end()
        body = f"""  %C = index.constant {c} : index
  %GT = index.constant {gate_tag} : index
  %UT = index.constant {up_tag} : index
  %DT = index.constant {down_tag} : index
  %GB = index.constant {gb} : index
  %UB = index.constant {ub} : index
  %DB = index.constant {db} : index
  %origin = index.constant 0 : offset
  %gv = buffer.view %gate[%origin] : buffer -> view<[%GB]xi8>
  %uv = buffer.view %up[%origin] : buffer -> view<[%UB]xi8>
  %dv = buffer.view %down[%origin] : buffer -> view<[%DB]xi8>
"""
        if residual:
            body += """  %seeded = scalar.constant false : i1
  %post_add = scalar.constant true : i1
  template.apply<@llm.ffn.selected_experts_body>(%C,%profile_D,%profile_F,%profile_X,%profile_T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%ids,%weights,%gv,%uv,%dv,%out,%seeded,%post_add,%out) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,view<[%GB]xi8>,view<[%UB]xi8>,view<[%DB]xi8>,buffer,i1,i1,buffer)"""
        elif selected:
            body += f"  template.apply<@llm.ffn.selected_experts{suffix}>(%C,%profile_D,%profile_F,%profile_X,%profile_T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%ids,%weights,%gv,%uv,%dv,%out{seed_operand}) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,view<[%GB]xi8>,view<[%UB]xi8>,view<[%DB]xi8>,buffer{seed_type})"
        else:
            body += f"  %rv = buffer.view %router[%origin] : buffer -> view<{experts}x{model_width}xf32>\n  template.apply<@llm.ffn.direct_routed>(%C,%profile_D,%profile_F,%profile_X,%profile_T,%GT,%UT,%DT,%GB,%UB,%DB,%count,%x,%rv,%gv,%uv,%dv,%out) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<{experts}x{model_width}xf32>,view<[%GB]xi8>,view<[%UB]xi8>,view<[%DB]xi8>,buffer)"
        out.command(name + ".actual", args, body)
        out.func(name + ".expected", args)
        if residual:
            out.view("out", c * model_width)
        else:
            out.zero("out", c * model_width)
        for t in range(a if 0 <= a <= c else 0):
            if selected:
                ids, weights = packets[t], [
                    slot_weights[(k + t) % fanout] for k in range(fanout)
                ]
            else:
                _, _, ids, weights = route(t, 1, experts)
            # The selector's declared precision is an input to the oracle;
            # small/unselected/invalid counts retain split-Q8 expectations.
            grouped = (
                256 <= a <= c
                and experts in (64, 128, 256)
                and 256 * fanout >= 6 * experts
            )
            hidden = []
            for expert in ids:
                key = (t % 3, expert, grouped)
                if key not in hidden_cache:
                    hidden_cache[key] = expert_hidden(
                        t,
                        expert,
                        gate_tag=gate_tag,
                        up_tag=up_tag,
                        gate_amplitude=ga,
                        up_amplitude=ua,
                        hidden=expert_width,
                        model_width=model_width,
                        scaled_f16=grouped,
                    )[1]
                hidden.append(hidden_cache[key])
            for ch in (0, 1, (model_width - 1)):
                result = (
                    (0.125 if ch == 0 else -0.25 if ch == 1 else 0.5) if seeded else 0.0
                )
                for k, expert in enumerate(ids):
                    key = (t % 3, expert, grouped, ch)
                    if key not in down_cache:
                        down_cache[key] = dot(
                            down_tag,
                            expert,
                            ch,
                            hidden[k],
                            model_width=model_width,
                            scaled_f16=grouped,
                        )
                    value = down_cache[key]
                    assert abs(value) <= 16, value
                    result = fmadd(weights[k], value, result)
                if residual:
                    result = F(F(destination_fill) + result)
                out.put("out", t * model_width + ch, result, c * model_width)
        out.end()
        out.scenario(
            name,
            [
                ("x", c * model_width, "f32", "0.0"),
                *(
                    [
                        ("ids", c * fanout, "i32", -999),
                        ("weights", c * fanout, "f32", "0.0"),
                    ]
                    if selected
                    else [("router", experts * model_width, "f32", "0.0")]
                ),
                ("gate", gb, "i8", 0),
                ("up", ub, "i8", 0),
                ("down", db, "i8", 0),
                ("count", 3, "i32", 99),
                ("out", c * model_width, "f32", str(destination_fill)),
                *([("seed", c * model_width, "f32", "99.0")] if seeded else []),
            ],
            ["out"],
            approx={"out": (1e-3, 3e-3)},
        )


def emit_parity(out, baseline_path, expected_sha256, kind, c):
    """Temporary external old/new check; never saves observed GPU expectations.

    CENTRAL supplies the immutable accepted indexed.loom blob and its recorded
    SHA256. This mode embeds that old body only into a disposable test overlay;
    no copied old production kernels are checked into this repository.
    """
    baseline = Path(baseline_path).read_bytes()
    assert hashlib.sha256(baseline).hexdigest() == expected_sha256
    reference = baseline.decode().replace(
        "@llm.experts.indexed_", "@routed.reference.indexed_"
    )
    out.add("// Exact accepted reference indexed.loom SHA256 " + expected_sha256)
    out.add(reference)
    assert kind in ("gate", "down4", "down6") and c in (1, 17)
    gate = kind == "gate"
    tag = 14 if kind == "down6" else 12
    width, columns = (2048, 768) if gate else (768, 2048)
    emit_weight_initializer(out, "parity_weight", tag, width, columns, middle=True)
    if gate:
        emit_weight_initializer(
            out, "parity_up", 12, width, columns, up=True, middle=True
        )
    symbol = paired_symbol() if gate else single_symbol()
    codecs = (12, 12) if gate else (tag,)
    leaf_declaration(out, symbol, paired=gate)
    comparison_declarations(out)
    rows = 8 * c
    weights = ["weight", "up"] if gate else ["weight"]
    args = ["packed", "ids", "count"] + weights + ["new", "old", "flags"]
    initializers = [("parity_weight", "weight")]
    if gate:
        initializers.append(("parity_up", "up"))
    for a in sorted(set((0, 1, c // 2, c, -1, c + 1))):
        name = f'parity_{kind}_c{c}_a{a if a >= 0 else "negative"}'
        exact = c == a == 1
        ids, values, tensors = init_indexed_inputs(
            out, name, args, c, a, width, gate, initializers, exact
        )
        command = Emit()
        command.lines = []
        command.add(
            f"  %N = index.constant {columns} : index\n  %R = index.constant {rows} : index"
        )
        command.add(leaf_launch(symbol, weights, "new", codecs=codecs))
        old_symbol = (
            "routed.reference.indexed_"
            + {
                "gate": "swiglu_q4",
                "down4": "down_q4",
                "down6": "down_q6",
            }[kind]
        )
        command.add(leaf_launch(old_symbol, weights, "old"))
        compare_rows(command, "new", "old", "flags", exact=True, atol=0.0, rtol=0.0)
        out.command(name + ".actual", args, "".join(command.lines))
        out.func(name + ".expected", args)
        out.zero("new", rows * columns)
        out.zero("old", rows * columns)
        out.zero("flags", rows * columns, "i32")
        for row in range(8 * a if 0 <= a <= c else 0):
            expert = ids[row // 8][row % 8]
            if gate:
                dots, hidden = expert_hidden(row // 8, expert, values[row // 8])
                expected = [(ch, hidden[ch]) for ch, _, _ in dots]
            else:
                expected = [
                    (ch, dot(tag, expert, ch, values[row]))
                    for ch in (0, 1, columns - 1)
                ]
            for ch, value in expected:
                for key in ("new", "old"):
                    out.put(key, row * columns + ch, value, rows * columns)
        out.end()
        tensors += [
            (key, weight_bytes(tag if key == "weight" else 12), "i8", 0)
            for key in weights
        ]
        tensors += [
            ("new", rows * columns, "f32", "99.0"),
            ("old", rows * columns, "f32", "99.0"),
            ("flags", rows * columns, "i32", 77),
        ]
        budget = (5e-4, 2e-3) if gate else (1e-4, 5e-4)
        approx = {"new": budget, "old": budget} if gate or not exact else {}
        out.scenario(name, tensors, ["new", "old", "flags"], approx=approx)


def emit_small_grid(out):
    """Exercise the actual guarded pack/pair/single with dirty skipped storage."""
    c, d, f, experts, top = 17, 2048, 768, 128, 8
    rows = c * top
    cases = [(3, active) for active in (-1, 0, 1, 2, 3, c, c + 1)] + [(0, 3)]
    ga, ua = format_projection_amplitude(12), format_projection_amplitude(12)
    emit_weight_initializer(out, "small_gate", 12, d, f, middle=True, amplitude=ga)
    emit_weight_initializer(
        out, "small_up", 12, d, f, up=True, middle=True, amplitude=ua
    )
    emit_weight_initializer(out, "small_down", 6, f, d, middle=True)
    out.add(
        "template.decl @llm.experts.indexed_swiglu_small(%A:index,%K:index,%N:index,%X:index,%T:index,%I:index,%GT:index,%UT:index,%GB:index,%UB:index,%minimum:index,%count:buffer,%ids:buffer,%packed:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%out:buffer)"
    )
    out.add(
        "template.decl @llm.experts.indexed_matmul_small(%A:index,%K:index,%N:index,%X:index,%T:index,%I:index,%tag:index,%B:index,%minimum:index,%count:buffer,%ids:buffer,%packed:buffer,%weight:view<[%B]xi8>,%out:buffer)"
    )
    out.add(
        "template.decl @llm.experts.pack_small(%R:index,%K:index,%repeat:index,%minimum:index,%count:buffer,%input:buffer,%packed:buffer)"
    )
    for kind in ("pair", "single", "pack"):
        for minimum, active in cases:
            valid = 0 <= active <= c
            selected = minimum == 0 or not (valid and active >= minimum)
            name = (
                f'small_{kind}_m{minimum}_c{c}_a{active if active >= 0 else "negative"}'
            )
            if kind == "pack":
                width = f
                words = rows * width * 5 // 16
                args = ["count", "input", "out"]
                values = [xrow(row, width) for row in range(rows)]
                live = top * active if valid else 0
                out.func(name + ".init", args)
                count_init(out, active)
                if live:
                    out.zero("input", live * width)
                    for row in range(live):
                        for ch, value in enumerate(values[row]):
                            if value:
                                out.put("input", row * width + ch, value, live * width)
                out.end()
                body = f"  %R = index.constant {rows} : index\n  %K = index.constant {width} : index\n  %minimum = index.constant {minimum} : index\n"
                body += "  template.apply<@llm.experts.pack_small>(%R,%K,%profile_T,%minimum,%count,%input,%out) : (index,index,index,index,buffer,buffer,buffer)"
                out.command(name + ".actual", args, body)
                out.func(name + ".expected", args)
                if selected:
                    out.add(
                        f"  %clear = buffer.view %out[%origin] : buffer -> view<{words}xi32>\n  %begin = index.constant 0 : index\n  %step = index.constant 1 : index\n  %end = index.constant {words} : index\n  %zero = scalar.constant 0 : i32\n  scf.for %i = [%begin to %end step %step] {{\n    view.store %zero, %clear[%i] : i32, view<{words}xi32>\n  }}"
                    )
                    put_packed(
                        out,
                        "out",
                        [
                            v if row < live else [0.0] * width
                            for row, v in enumerate(values)
                        ],
                        rows,
                        width,
                    )
                out.end()
                out.scenario(
                    name,
                    [
                        ("count", 3, "i32", 99),
                        ("input", rows * width, "f32", "-777.0"),
                        ("out", words, "i32", 99),
                    ],
                    ["out"],
                )
                continue
            paired = kind == "pair"
            width, columns = (d, f) if paired else (f, d)
            weights = ["gate", "up"] if paired else ["down"]
            args = ["packed", "ids", "count"] + weights + ["out"]
            initializers = [("small_" + key, key) for key in weights]
            ids, values, tensors = init_indexed_inputs(
                out, name, args, c, active, width, paired, initializers, experts=experts
            )
            tag = 12 if paired else 6
            wire = weight_bytes(tag, f, experts, model_width=d)
            body = f"  %A = index.constant {rows} : index\n  %K = index.constant {width} : index\n  %N = index.constant {columns} : index\n  %tag = index.constant {tag} : index\n  %B = index.constant {wire} : index\n  %minimum = index.constant {minimum} : index\n  %origin = index.constant 0 : offset\n"
            if paired:
                body += "  %gatev = buffer.view %gate[%origin] : buffer -> view<[%B]xi8>\n  %upv = buffer.view %up[%origin] : buffer -> view<[%B]xi8>\n  template.apply<@llm.experts.indexed_swiglu_small>(%A,%K,%N,%profile_X,%profile_T,%profile_T,%tag,%tag,%B,%B,%minimum,%count,%ids,%packed,%gatev,%upv,%out) : (index,index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,view<[%B]xi8>,buffer)"
            else:
                body += "  %repeat = index.constant 1 : index\n  %downv = buffer.view %down[%origin] : buffer -> view<[%B]xi8>\n  template.apply<@llm.experts.indexed_matmul_small>(%A,%K,%N,%profile_X,%profile_T,%repeat,%tag,%B,%minimum,%count,%ids,%packed,%downv,%out) : (index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%B]xi8>,buffer)"
            out.command(name + ".actual", args, body)
            out.func(name + ".expected", args)
            if selected:
                out.zero("out", rows * columns)
                for row in range(top * active if valid else 0):
                    expert = ids[row // top][row % top]
                    if paired:
                        dots, hidden = expert_hidden(
                            row // top,
                            expert,
                            values[row // top],
                            12,
                            12,
                            ga,
                            ua,
                            f,
                            model_width=d,
                        )
                        for ch, _, _ in dots:
                            out.put(
                                "out", row * columns + ch, hidden[ch], rows * columns
                            )
                    else:
                        for ch in (0, 1, d - 1):
                            out.put(
                                "out",
                                row * columns + ch,
                                dot(6, expert, ch, values[row]),
                                rows * columns,
                            )
            out.end()
            tensors += [(key, wire, "i8", 0) for key in weights] + [
                ("out", rows * columns, "f32", "99.0")
            ]
            approx = (
                {"out": (5e-4, 2e-3) if paired else (1e-4, 5e-4)}
                if selected and valid and active
                else {}
            )
            out.scenario(name, tensors, ["out"], approx=approx)


def batch_fixtures(destination, sources):
    # Each generated module owns its definitions. Keep external declarations and
    # kernel launch symbols intact while resolving collisions among local cases.
    symbol = r"@[a-zA-Z0-9_.]+"
    definitions = re.compile(
        r"^(?:(?:\w+\.)+def(?: public)?|check\.scenario"
        r"|check\.benchmark<" + symbol + r">) (" + symbol + r")",
        re.MULTILINE,
    )
    cases = [(Path(path).stem, Path(path).read_text()) for path in sources]
    duplicates = Counter(
        name for _, text in cases for name in set(definitions.findall(text))
    )
    declarations = set()
    with Path(destination).open("w") as output:
        for case, text in cases:
            renamed = {
                name: f"@{case}.{name[1:]}"
                for name in definitions.findall(text)
                if duplicates[name] > 1
            }
            text = re.sub(symbol, lambda match: renamed.get(match[0], match[0]), text)
            output.write(f"\n// {case}\n")
            for line in text.splitlines(keepends=True):
                if re.match(r"^(?:\w+\.)+decl ", line):
                    if line in declarations:
                        continue
                    declarations.add(line)
                output.write(line)


def main():
    global CAPACITIES
    stage = sys.argv[2] if len(sys.argv) > 2 else "all"
    if stage == "batch":
        batch_fixtures(sys.argv[1], sys.argv[3:])
        return
    formats = stage.startswith("formats_") or stage == "parity"
    CAPACITIES = (
        (1,)
        if formats
        else (int(sys.argv[3]),) if len(sys.argv) > 3 else (1, 8, 16, 17)
    )
    out = Emit(model_width=2880, fanout=4) if stage == "combine_gptoss" else Emit()
    if stage == "small_grid":
        emit_small_grid(out)
    if stage in ("router", "all"):
        emit_router(out)
    if stage in ("pack", "all"):
        emit_pack(out)
    if stage in ("combine", "combine_gptoss", "all"):
        emit_combine(out)
        emit_combine(out, residual=True)
    if stage in ("activation", "all"):
        emit_activation(out)
        emit_denominator(out)
        emit_raw_codes(out)
        emit_extreme_router(out)
    if stage in ("indexed", "all"):
        emit_indexed(out)
    if stage in ("composition", "all"):
        if stage != "all":
            emit_weight_initializer(out, "weight_gate", 12, 2048, 768)
            emit_weight_initializer(out, "weight_up", 12, 2048, 768, True)
            emit_weight_initializer(out, "weight_down4", 12, 768, 2048)
            emit_weight_initializer(out, "weight_down6", 14, 768, 2048)
        emit_composition(out)
    if stage == "formats_wire":
        emit_formats_wire(out)
    if stage == "formats_pair":
        emit_formats_pair(
            out,
            int(sys.argv[3]),
            int(sys.argv[4]),
            int(sys.argv[5]) if len(sys.argv) > 5 else 1,
            codec_sweep=len(sys.argv) == 5,
        )
    if stage == "formats_down":
        emit_formats_down(
            out, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1
        )
    if stage == "formats_composition":
        emit_formats_composition(
            out,
            *(int(x) for x in sys.argv[3:6]),
            int(sys.argv[6]) if len(sys.argv) > 6 else 1,
        )
    if stage == "parity":
        emit_parity(out, sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))
    assert stage in (
        "all",
        "router",
        "pack",
        "combine",
        "combine_gptoss",
        "activation",
        "indexed",
        "composition",
        "small_grid",
        "formats_wire",
        "formats_pair",
        "formats_down",
        "formats_composition",
        "parity",
    ), stage
    Path(sys.argv[1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
