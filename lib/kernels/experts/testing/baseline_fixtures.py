#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Dense, periodic independent expert subjects; no production math is copied.

Every selected expert row and consumed output channel carries nonuniform data.
Four channel classes keep deterministic setup and scalar expectations compact.
Fixed IDs/weights exclude routing; preparation and ordered mix remain explicit.
"""

import importlib.util
from types import SimpleNamespace
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def floats(values):
    return struct.pack("<" + "f" * len(values), *values)


def rows_kernel(symbol="fixture.copy_rows"):
    """Test setup only: expand compact encoded rows before the subject dispatch."""
    return """kernel.def @fixture.copy_rows(%P:index,%R:index,%D:index,%first:index,%count:index) {
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%count,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%P:index,%R:index,%D:index,%first:index,%patterns:buffer,%recipes:buffer,%destination:buffer) {
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %four = index.constant 4 : index
  %step = index.constant 256 : index
  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %record = index.add %group, %first : index
  %valid_record = index.cmp ult, %record, %R : index
  scf.if %valid_record {
  %table = buffer.view %recipes[%origin] : buffer -> view<[%R]x4xi32>
  %src32 = view.load %table[%record,0] : view<[%R]x4xi32> -> i32
  %dst32 = view.load %table[%record,1] : view<[%R]x4xi32> -> i32
  %size32 = view.load %table[%record,2] : view<[%R]x4xi32> -> i32
  %rows32 = view.load %table[%record,3] : view<[%R]x4xi32> -> i32
  %source = index.cast %src32 : i32 to index
  %base = index.cast %dst32 : i32 to index
  %size = index.cast %size32 : i32 to index
  %rows = index.cast %rows32 : i32 to index
  %one = index.constant 1 : index
  %stride = index.mul %four, %size : index
  %input = buffer.view %patterns[%origin] : buffer -> view<[%P]xi8>
  %output = buffer.view %destination[%origin] : buffer -> view<[%D]xi8>
  scf.for %row = [%zero to %rows step %one] {
  scf.for %within = [%lane to %size step %step] {
    %src = index.add %source, %within : index
    %relative = index.mul %row, %stride : index
    %at = index.add %base, %relative : index
    %dst = index.add %at, %within : index
    %source_valid = index.cmp ult, %src, %P : index
    %dest_valid = index.cmp ult, %dst, %D : index
    %src_nonnegative = index.cmp sge, %src, %zero : index
    %dst_nonnegative = index.cmp sge, %dst, %zero : index
    %upper_valid = scalar.andi %source_valid, %dest_valid : i1
    %lower_valid = scalar.andi %src_nonnegative, %dst_nonnegative : i1
    %valid = scalar.andi %upper_valid, %lower_valid : i1
    scf.if %valid {
      %src_index = index.assume %src [range(%src,0,2147483647),lt(%src,%P)] : index
      %dst_index = index.assume %dst [range(%dst,0,2147483647),lt(%dst,%D)] : index
      %value = view.load %input[%src_index] : view<[%P]xi8> -> i8
      view.store %value, %output[%dst_index] : i8, view<[%D]xi8>
    }
  }
  }
  }
  kernel.return
}
""".replace(
        "@fixture.copy_rows", "@" + symbol
    )


class RowSetup:
    """Small host inputs, device setup, and a bulk-copy CPU byte reference."""

    def __init__(self, name, destination, extent, patterns, recipes, disjoint, kernel):
        prefix = name.replace(".", "_")
        source, table = prefix + "_patterns", prefix + "_recipes"
        # Empty recipes still expose nonempty, guarded inputs, but never dispatch.
        payload = patterns or b"\0"
        records = recipes or [(0, 0, 0, 0)]
        self.buffers = [
            (source, "i8", len(payload), 99),
            (table, "i32", len(records) * 4, -991),
        ]
        self.inputs = {
            source: payload,
            table: struct.pack(
                "<" + "i" * (len(records) * 4), *(v for row in records for v in row)
            ),
        }
        self.command = ""
        self.expected = ""
        if not recipes:
            return
        count = len(recipes)
        # Use the table on CPU too, but copy whole rows in recipe order rather
        # than sharing the GPU's flattened byte indexing implementation.
        self.reference = f"""func.def @{name}.reference(%patterns:buffer,%recipes:buffer,%destination:buffer) {{
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {count} : index
  %four = index.constant 4 : index
  %table = buffer.view %recipes[%origin] : buffer -> view<{count}x4xi32>
  scf.for %record = [%zero to %end step %one] {{
    %src32 = view.load %table[%record,0] : view<{count}x4xi32> -> i32
    %dst32 = view.load %table[%record,1] : view<{count}x4xi32> -> i32
    %size32 = view.load %table[%record,2] : view<{count}x4xi32> -> i32
    %rows32 = view.load %table[%record,3] : view<{count}x4xi32> -> i32
    %source = index.cast %src32 : i32 to offset
    %base = index.cast %dst32 : i32 to offset
    %size = index.cast %size32 : i32 to offset
    %rows = index.cast %rows32 : i32 to index
    %stride = index.scale %four, %size : index, offset -> offset
    scf.for %row = [%zero to %rows step %one] {{
      %relative = index.scale %row, %stride : index, offset -> offset
      %at = index.add %base, %relative : offset
      buffer.copy %patterns[%source], %destination[%at], %size
    }}
  }}
  func.return
}}
"""
        self.expected = f"  func.call @{name}.reference(%{source},%{table},%{destination}):(buffer,buffer,buffer)\n"
        ranges = [(0, count)] if disjoint else [(i, 1) for i in range(count)]
        for serial, (first, length) in enumerate(ranges):
            values = (len(payload), count, extent, first, length)
            args = [f"{prefix}_{serial}_{i}" for i in range(5)]
            self.command += "".join(
                f"  %{arg}=index.constant {value}:index\n"
                for arg, value in zip(args, values)
            )
            self.command += (
                "  kernel.launch @"
                + kernel
                + "["
                + ",".join("%" + a for a in args)
                + "]("
                + ",".join("%" + a for a in args[:4])
                + f",%{source},%{table},%{destination}):[index,index,index,index,index](index,index,index,index,buffer,buffer,buffer)\n"
            )


def rows_initializer(
    out,
    name,
    rows,
    columns,
    stride,
    up_offset=0,
    *,
    destination,
    extent,
    kernel="fixture.copy_rows",
):
    """Preserve sparse recipes and write order; batch only disjoint byte ranges."""
    patterns, recipes, intervals = bytearray(), [], []
    for (expert, channel), wire in rows.items():
        count = max(0, (columns - channel + 3) // 4)
        size = len(wire)
        if not count or not size:
            continue
        base = expert * stride + up_offset + channel * size
        end = base + (count - 1) * 4 * size + size
        if (
            min(base, channel) < 0
            or end > extent
            or max(end, len(patterns) + size, count) >= 2**31
        ):
            raise ValueError("row recipe exceeds its destination or descriptor bounds")
        recipes.append((len(patterns), base, size, count))
        patterns.extend(wire)
        intervals.extend(
            (base + i * 4 * size, base + i * 4 * size + size) for i in range(count)
        )
    intervals.sort()
    disjoint = all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
    setup = RowSetup(
        name, destination, extent, bytes(patterns), recipes, disjoint, kernel
    )
    if recipes:
        out.add(setup.reference)
    return setup


def wire_row(h, family, tag, expert, channel, width, operand):
    if family == "mxfp4":
        data = bytearray()
        table = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        values = []
        for block in range(width // 32):
            exponent = 116 + (block + operand) % 3
            codes = [
                (i * 3 + block + expert + channel * 5 + operand) % 16 for i in range(32)
            ]
            data.append(exponent)
            data.extend(codes[i] | codes[i + 16] << 4 for i in range(16))
            values.extend(table[q] * 2.0 ** (exponent - 128) for q in codes)
        return bytes(data), values
    if 21 <= tag <= 23:
        from iq2_s_fixtures import weights as iq2_weights
        from iq3_s_fixtures import weights as iq3_weights
        from iq4_xs_fixtures import weights as iq4_weights

        fixture = {21: iq3_weights, 22: iq2_weights, 23: iq4_weights}[tag]
        f16 = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]
        offset = (expert + channel + operand) % 5
        wire, logical = fixture(SimpleNamespace(f32=h.F, f16=f16), width, offset + 1)
        return bytes(wire[len(wire) // (offset + 1) * offset :]), logical[-1]
    if tag == 2:
        wire, logical = bytearray(), []
        for block in range(width // 32):
            scale = 2 ** (-11 if operand < 2 else -13)
            codes = [
                (j * 3 + expert + channel * 5 + block + operand) % 16 for j in range(32)
            ]
            wire.extend(struct.pack("<e", scale))
            wire.extend(codes[j] | codes[j + 16] << 4 for j in range(16))
            logical.extend((code - 8) * scale for code in codes)
        return bytes(wire), logical
    bv, bb = h.BLOCKS[tag]
    data = bytearray()
    values = []
    for block in range(width // bv):
        packet = bytearray(
            h.packet(tag, expert, channel, block, up=operand == 1, down=operand == 2)
        )
        # Exact half scale factors keep the oracle within a bounded fast-math
        # domain while exercising minimum correction, signs and cancellation.
        factor = 1 / 16 if operand < 2 else 1 / 64
        for offset in ([0, 2] if tag == 12 else [0]):
            scale = struct.unpack_from("<e", packet, offset)[0]
            struct.pack_into("<e", packet, offset, scale * factor)
        data.extend(packet)
        for i in range(bv):
            code, scale, minimum = h.decode(packet, tag, i)
            values.append(h.F(h.F(code * scale) - minimum))
    return bytes(data), values


def dot(h, values, weights, quantized, allow_half_scale_zero=False):
    if quantized:
        codes, metadata = h.quantize(
            values,
            enforce_fixture_domain=False,
            allow_half_scale_zero=allow_half_scale_zero,
        )
        return h.F(
            math.fsum(
                codes[i] * metadata[i // 32][0] * w for i, w in enumerate(weights)
            )
        )
    return h.F(math.fsum(x * w for x, w in zip(values, weights)))


def generate(h, raw, destination, family, capacity, down_tag=8, lowbit=None):
    indexed = family == "indexed"
    gemma = family in ("gemma4", "gemma4_q8_gate")
    mxfp4 = family == "mxfp4"
    biased = mxfp4 or family == "biased_q8"
    D, F, X, T = (
        (2048, 768, 128, 8)
        if indexed
        else (2880, 2880, 32, 4) if biased else (2816, 704, 128, 8)
    )
    if lowbit:
        D, F, X, T = 2048, 512, 64, 8
    gate_tag = (
        down_tag if indexed or biased or lowbit or down_tag in (2, 21, 22, 23) else 12
    )
    if family == "gemma4_q8_gate":
        gate_tag = 8
    C, A = capacity, capacity * T
    suffix = f".q{down_tag}" if lowbit else ""
    load_prefix = f"load.c{C}{suffix}."
    copy_kernel = f"fixture.copy_rows.c{C}{suffix}"
    out = h.Emit(hidden=F, experts=X, model_width=D, fanout=T)
    ids = [h.selected_ids(C, X, T)[r][s] for r in range(C) for s in range(T)]
    selected = sorted(set(ids))
    wires, decoded, sizes, setups = [], [], [], []
    for operand, (K, N) in enumerate(((D, F), (D, F), (F, D))):
        tag = gate_tag if operand < 2 else down_tag
        block_values, block_bytes = {
            2: (32, 18),
            21: (256, 110),
            22: (256, 82),
            23: (256, 136),
            **(lowbit.BLOCKS if lowbit else h.BLOCKS),
        }[tag]
        if mxfp4:
            block_values, block_bytes = 32, 17
        row_bytes = K // block_values * block_bytes
        stride = row_bytes * N * (2 if gemma and operand < 2 else 1)
        rows, values = {}, {}
        for expert in selected:
            for channel in range(4):
                rows[expert, channel], values[expert, channel] = (
                    lowbit.wire_row(tag, expert, channel, K, operand)
                    if lowbit
                    else wire_row(h, family, tag, expert, channel, K, operand)
                )
        name = ("gate", "up", "down")[operand]
        setup = rows_initializer(
            out,
            load_prefix + name,
            rows,
            N,
            stride,
            row_bytes * N if gemma and operand == 1 else 0,
            destination="gate" if gemma and name == "up" else name,
            extent=stride * X,
            kernel=copy_kernel,
        )
        setups.append(setup)
        wires.append(rows)
        decoded.append(values)
        sizes.append(stride * X)
    inputs = [
        [h.F(((i * 7 + (r % 2) * 3) % 31 - 12) / 128) for i in range(D)]
        for r in range(C)
    ]
    weights = [
        h.F(
            (0.5, -0.25, 0.0, 0.375, 0.125, -0.125, 0.0625, 0.25)[s] * (1 + (r % 2) / 4)
        )
        for r in range(C)
        for s in range(T)
    ]
    scales = [h.F(0.75 + (e % 5) / 8) for e in range(X)]
    biases = (
        [
            [
                h.F(
                    (
                        (-8, -7, -1, 7)[ch % 4]
                        if op == 0
                        else (-8, -1, 7, 8)[ch % 4] if op == 1 else (ch % 4 - 2) / 16
                    )
                    + e / 256
                )
                for e in range(X)
                for ch in range(F if op < 2 else D)
            ]
            for op in range(3)
        ]
        if biased
        else []
    )
    hidden, products = [], []
    # Cache repeated token/channel recipes; all stored logical channels are checked.
    hidden_cache, down_cache = {}, {}
    for assignment, expert in enumerate(ids):
        token = assignment // T
        key = token % 2, expert
        if key not in hidden_cache:
            row = []
            for ch in range(4):
                g = dot(h, inputs[token], decoded[0][expert, ch], indexed)
                u = dot(h, inputs[token], decoded[1][expert, ch], indexed)
                if biased:
                    g = h.F(g + biases[0][expert * F + ch])
                    u = h.F(u + biases[1][expert * F + ch])
                    g, u = min(g, 7), min(7, max(-7, u))
                    z = h.F(h.F(1.702) * g)
                    exponential = math.exp(-abs(z))
                    logistic = h.F(
                        1 / (1 + exponential)
                        if z >= 0
                        else exponential / (1 + exponential)
                    )
                    value = h.F(h.F(g * logistic) * h.F(u + 1))
                elif indexed:
                    value = h.F(g / (1 + math.exp(-g)) * u)
                else:
                    value = h.F(
                        h.F(
                            0.5
                            * g
                            * (
                                1
                                + math.tanh(
                                    math.sqrt(2 / math.pi) * (g + 0.044715 * g**3)
                                )
                            )
                        )
                        * u
                    )
                row.append(value)
            hidden_cache[key] = [row[ch % 4] for ch in range(F)]
            down_cache[key] = [
                h.F(
                    dot(h, hidden_cache[key], decoded[2][expert, ch], indexed)
                    + (biases[2][expert * D + ch] if biased else 0)
                )
                for ch in range(4)
            ]
        hidden.append(hidden_cache[key])
        products.append([down_cache[key][ch % 4] for ch in range(D)])
    args = (
        ["count", "ids", "input", "gate"]
        + ([] if gemma else ["up"])
        + ["down", "weights"]
        + (["gate_bias", "up_bias", "down_bias"] if biased else [])
        + (["scales"] if gemma else [])
        + (["packed_input", "packed_hidden"] if indexed else [])
        + ["hidden", "products", "output"]
    )
    tensors = (
        [("count", 3, "i32", 0), ("ids", A, "i32", -999), ("input", C * D, "f32", 0.0)]
        + [
            (name, size, "i8", 0)
            for name, size in zip(("gate", "up", "down"), sizes)
            if name != "up" or not gemma
        ]
        + [("weights", A, "f32", 0.0)]
        + (
            [
                (name, X * (F if op < 2 else D), "f32", 0.0)
                for op, name in enumerate(("gate_bias", "up_bias", "down_bias"))
            ]
            if biased
            else []
        )
        + ([("scales", X, "f32", 0.0)] if gemma else [])
        + [
            ("hidden", A * F, "f32", 99.0),
            ("products", A * D, "f32", 99.0),
            ("output", C * D, "f32", 99.0),
        ]
    )
    if indexed:
        for key, rows, width in (
            ("packed_input", inputs, D),
            ("packed_hidden", hidden, F),
        ):
            codes, metadata = [], []
            for row in rows:
                q, m = h.quantize(row, enforce_fixture_domain=False)
                codes.extend(v % 256 for v in q)
                metadata.extend(v for pair in m for v in pair)
            payload = bytes(codes) + floats(metadata)
            tensors.append((key, len(payload) // 4, "i32", 0))
            raw.blob_initializer(out, load_prefix + key, [(0, payload)])
    raw.blob_initializer(
        out, load_prefix + "input", [(0, floats([v for row in inputs for v in row]))]
    )
    raw.blob_initializer(
        out, load_prefix + "ids", [(0, struct.pack("<" + "i" * A, *ids))]
    )
    raw.blob_initializer(out, load_prefix + "weights", [(0, floats(weights))])
    for name, values in zip(("gate_bias", "up_bias", "down_bias"), biases):
        raw.blob_initializer(out, load_prefix + name, [(0, floats(values))])
    if gemma:
        raw.blob_initializer(out, load_prefix + "scales", [(0, floats(scales))])
    for setup in setups:
        for key, kind, size, fill in setup.buffers:
            args.append(key)
            tensors.append((key, size, kind, fill))
            raw.blob_initializer(out, load_prefix + key, [(0, setup.inputs[key])])
    tensors.sort(key=lambda tensor: args.index(tensor[0]))
    assert [tensor[0] for tensor in tensors] == args
    format_suffix = "" if mxfp4 else f"_q{down_tag}"
    # Actual commands are thin calls to maintained providers, shared with the
    # model operation. No fixture defines a target arithmetic kernel.
    declarations, cuts = commands(h, family, C, D, F, X, T, sizes, down_tag, gate_tag)
    out.add(declarations)
    for active in sorted(set((0, 1, max(0, C - 1), C))):
        valid = active
        scaled = [
            h.F(weights[a] * scales[e]) if gemma else weights[a]
            for a, e in enumerate(ids)
        ]
        expected_hidden = [
            v if a // T < valid else 0.0 for a, row in enumerate(hidden) for v in row
        ]
        expected_products = [
            v if a // T < valid else 0.0 for a, row in enumerate(products) for v in row
        ]
        expected_output = []
        for token in range(C):
            for ch in range(D):
                acc = 0.0
                if token < valid:
                    for s in range(T):
                        a = token * T + s
                        acc = h.fmadd(scaled[a], products[a][ch], acc)
                expected_output.append(acc)
        for cut, body in cuts.items():
            outputs = (
                ["hidden"]
                if cut == "gate_up_prepared"
                else (
                    ["hidden", "products", "output"]
                    if cut == "selected"
                    else ["products", "output"]
                )
            )
            name = f"dense_{family}{format_suffix}_{cut}_c{C}_a{active}"
            for key, values in (
                ("hidden", expected_hidden),
                ("products", expected_products),
                ("output", expected_output),
            ):
                raw.blob_initializer(out, name + ".gold." + key, [(0, floats(values))])
            out.func(name + ".init", args)
            h.count_init(out, active)
            for key in (
                ["ids", "input", "weights"]
                + (["gate_bias", "up_bias", "down_bias"] if biased else [])
                + (["scales"] if gemma else [])
                + (["packed_input", "packed_hidden"] if indexed else [])
                + [key for setup in setups for key in setup.inputs]
            ):
                target = "gate" if gemma and key == "up" else key
                out.add(f"  func.call @{load_prefix}{key}(%{target}) : (buffer)")
            if biased:
                # The encoded rows are immutable inputs to the selected operation.
                # Expand them once in check.generate before device timing.
                for setup in setups:
                    out.add(setup.expected)
            # Prepared cut measures down contraction with immutable independently
            # prepared hidden rows; no activation cost is silently claimed.
            if cut.startswith("down_"):
                out.add(f"  func.call @{name}.gold.hidden(%hidden) : (buffer)")
            out.end()
            out.command(
                name + ".actual",
                args,
                body if biased else "".join(setup.command for setup in setups) + body,
            )
            out.func(name + ".expected", args)
            if not biased:
                for setup in setups:
                    out.add(setup.expected)
            for key in outputs:
                out.add(f"  func.call @{name}.gold.{key}(%{key}) : (buffer)")
            out.end()
            out.scenario(
                name,
                tensors,
                outputs,
                approx={
                    key: (
                        (1e-3, 3e-3)
                        if key == "output"
                        else (
                            (5e-4, 2e-3)
                            if key == "hidden" and not gemma
                            else (1e-4, 5e-4)
                        )
                    )
                    for key in outputs
                },
            )
            if active == C:
                out.add(
                    f"check.benchmark<@{name}> @bench_{family}{format_suffix}_{cut}_c{C}"
                )
    Path(destination).write_text(
        ("" if biased else rows_kernel(copy_kernel)) + "".join(out.lines)
    )


def commands(h, family, C, D, F, X, T, sizes, tag, gate_tag=12):
    A = C * T
    constants = f"  %C = index.constant {C} : index\n  %D = index.constant {D} : index\n  %F = index.constant {F} : index\n  %A = index.constant {A} : index\n  %T = index.constant {T} : index\n"
    mixdecl = "kernel.decl @llm.routing.weighted_topk(%C:index,%D:index,%T:index) launch(%C0:index,%D0:index,%T0:index,%count:buffer,%products:buffer,%weights:buffer,%out:buffer)\n"
    mix = "  kernel.launch @llm.routing.weighted_topk[%C,%D,%T](%C,%D,%T,%count,%products,%weights,%output):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)\n"
    if family == "indexed":
        gu = h.paired_symbol()
        down = h.single_symbol(reduction_width=F)
        decl = h.Emit()
        decl.lines = []
        h.leaf_declaration(decl, gu, paired=True)
        h.leaf_declaration(decl, down)
        decl.add(
            "kernel.decl @llm.experts.pack_split_q8(%R:index,%K:index,%M:index) launch(%R0:index,%K0:index,%M0:index,%count:buffer,%input:buffer,%packed:buffer)"
        )
        packx = f"  %xb = index.constant {C * D * 5 // 4} : offset\n  %packed = buffer.alloca<global> align(256) %xb : buffer\n  %one = index.constant 1 : index\n  kernel.launch @llm.experts.pack_split_q8[%C,%D,%one](%C,%D,%one,%count,%input,%packed):[index,index,index](index,index,index,buffer,buffer,buffer)\n"
        packh = f"  %hb = index.constant {A * F * 5 // 4} : offset\n  %packed_h = buffer.alloca<global> align(256) %hb : buffer\n  kernel.launch @llm.experts.pack_split_q8[%A,%F,%T](%A,%F,%T,%count,%hidden,%packed_h):[index,index,index](index,index,index,buffer,buffer,buffer)\n"
        # Prepared down includes its required pack companion, labeled explicitly.
        downbody = (
            f"  %N = index.constant {D} : index\n  %R = index.constant {A} : index\n"
            + h.leaf_launch(down, ["down"], "products", codecs=(tag,)).replace(
                "%packed", "%packed_h"
            )
            + "\n"
            + mix
        )
        gatebody = (
            f"  %N = index.constant {F} : index\n  %R = index.constant {A} : index\n"
            + h.leaf_launch(gu, ["gate", "up"], "hidden", codecs=(gate_tag, gate_tag))
            + "\n"
        )
        # Avoid duplicate SSA names between gate and down launches.
        downbody = downbody.replace("%N", "%DN").replace("%R", "%DR")
        return (
            "".join(decl.lines) + mixdecl,
            {
                "gate_up_prepared": constants
                + gatebody.replace("%packed", "%packed_input"),
                "down_prepared_mix": constants
                + downbody.replace("%packed_h", "%packed_hidden"),
                "down_pack_mix": constants + packh + downbody,
                "selected": constants + packx + gatebody + packh + downbody,
            },
        )
    if family in ("mxfp4", "biased_q8"):
        decl = "kernel.decl @llm.experts.mxfp4_gate_up(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%gate:buffer,%up:buffer,%gb:buffer,%ub:buffer,%out:buffer)\nkernel.decl @llm.experts.mxfp4_down(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%down:buffer,%bias:buffer,%out:buffer)\n"
        gate = "  kernel.launch @llm.experts.mxfp4_gate_up[%F,%A](%F,%A,%count,%ids,%input,%gate,%up,%gate_bias,%up_bias,%hidden):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n"
        down = "  kernel.launch @llm.experts.mxfp4_down[%D,%A](%D,%A,%count,%ids,%hidden,%down,%down_bias,%products):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer)\n"
        if family == "biased_q8":
            decl = decl.replace("mxfp4_", "biased_q8_")
            gate = gate.replace("mxfp4_", "biased_q8_")
            down = down.replace("mxfp4_", "biased_q8_")
        return decl + mixdecl, {
            "gate_up_prepared": constants + gate,
            "down_prepared_mix": constants + down + mix,
            "selected": constants + gate + down + mix,
        }
    gu, dn = "gemma4_expert_geglu", "gemma4_expert_down_" + (
        "q8_0" if tag == 8 else "q5_0"
    )
    decl = f"kernel.decl @{gu}(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%gate:buffer,%up:buffer,%out:buffer)\nkernel.decl @{dn}(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%down:buffer,%out:buffer)\nkernel.decl @gemma4_moe_wscale(%C:index) launch(%C0:index,%count:buffer,%ids:buffer,%weights:buffer,%scales:buffer)\n"
    if tag == 2 or family == "gemma4_q8_gate":
        decl = (
            "kernel.decl @gemma4_expert_geglu_small(%tag:index,%N:index,%A:index,%minimum:index,%control:view<3xi32>) launch(%t:index,%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%gate:buffer,%up:buffer,%out:buffer)\n"
            "kernel.decl @gemma4_expert_down_q5_small(%tag:index,%N:index,%A:index,%minimum:index,%control:view<3xi32>) launch(%t:index,%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%down:buffer,%out:buffer)\n"
            "kernel.decl @gemma4_expert_down_q8_0(%N:index,%A:index) launch(%N0:index,%A0:index,%count:buffer,%ids:buffer,%input:buffer,%down:buffer,%out:buffer)\n"
            "kernel.decl @gemma4_moe_wscale(%C:index) launch(%C0:index,%count:buffer,%ids:buffer,%weights:buffer,%scales:buffer)\n"
        )
    decl += f"""target.decl @llm.platform.target.wave32
kernel.def target(@llm.platform.target.wave32) @expert_subject.copy_weights_c{C}() {{
  %one = index.constant 1 : index
  %threads = index.constant 32 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%source:buffer,%destination:buffer) {{
  %zero = index.constant 0 : offset
  %lane = kernel.workitem.id<x> : index
  %step = index.constant 32 : index
  %limit = index.constant {A} : index
  %src = buffer.view %source[%zero] : buffer -> view<{A}xf32>
  %dst = buffer.view %destination[%zero] : buffer -> view<{A}xf32>
  scf.for %i = [%lane to %limit step %step] {{
    %v = view.load %src[%i] : view<{A}xf32> -> f32
    view.store %v,%dst[%i] : f32,view<{A}xf32>
  }}
  kernel.return
}}
"""
    # Scale mutates weights: copy the immutable slot weights inside every replay.
    scale = f"  %wb = index.constant {A * 4} : offset\n  %scaled = buffer.alloca<global> align(256) %wb : buffer\n  kernel.launch @expert_subject.copy_weights_c{C}(%weights,%scaled):(buffer,buffer)\n  kernel.launch @gemma4_moe_wscale[%C](%C,%count,%ids,%scaled,%scales):[index](index,buffer,buffer,buffer,buffer)\n"
    gate = f"  kernel.launch @{gu}[%F,%A](%F,%A,%count,%ids,%input,%gate,%gate,%hidden):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer)\n"
    down = f"  kernel.launch @{dn}[%D,%A](%D,%A,%count,%ids,%hidden,%down,%products):[index,index](index,index,buffer,buffer,buffer,buffer,buffer)\n"
    if tag == 2 or family == "gemma4_q8_gate":
        gate_tag = 2 if tag == 2 else 8
        constants += f"""  %tag = index.constant {gate_tag} : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %control = buffer.view %count[%origin] : buffer -> view<3xi32>
"""
        gate = "  kernel.launch @gemma4_expert_geglu_small[%tag,%F,%A,%zero,%control](%tag,%F,%A,%count,%ids,%input,%gate,%gate,%hidden):[index,index,index,index,view<3xi32>](index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)\n"
        if tag == 2:
            down = "  kernel.launch @gemma4_expert_down_q5_small[%tag,%D,%A,%zero,%control](%tag,%D,%A,%count,%ids,%hidden,%down,%products):[index,index,index,index,view<3xi32>](index,index,index,buffer,buffer,buffer,buffer,buffer)\n"
        else:
            down = down.replace("gemma4_expert_down_q5_0", "gemma4_expert_down_q8_0")
    mix = mix.replace("%weights", "%scaled")
    # Both read-only gate/up operands intentionally alias the fused tensor.
    return decl + mixdecl, {
        "gate_up_prepared": constants + gate,
        "down_prepared_mix": constants + scale + down + mix,
        "selected": constants + scale + gate + down + mix,
    }


if __name__ == "__main__":
    helper, raw_helper, destination, family, capacity, *extra = sys.argv[1:]
    generate(
        load(helper, "expert_baseline_math"),
        load(raw_helper, "expert_baseline_rodata"),
        destination,
        family,
        int(capacity),
        int(extra[0]) if extra else 8,
        load(extra[1], "expert_lowbit_wire") if len(extra) > 1 else None,
    )
