#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse logical anchors exercise full K2112 traversal and physical row strides."""

from functools import cache
import math
from pathlib import Path
import struct
import sys

from canonical_fixtures import bank, f16, f32, fixture_config
from preparation_subjects_fixtures import bytes_of, scenario

K, N = 2112, 2816
POSITIONS = (0, 31, 32, 63, 64, 1023, 2047, 2111)
BLOCK_BYTES = {2: 18, 6: 22, 8: 34}


@cache
def weights(tag):
    wire, logical = bytearray(), []
    for channel in range(3):
        row = []
        for block in range(K // 32):
            bits = (0x2555, 0xA492, 0x2801)[(channel + block) % 3]
            scale_wire = struct.pack("<H", bits)
            scale = struct.unpack("<e", scale_wire)[0]
            width, center = {2: (16, 8), 6: (32, 16), 8: (256, 128)}[tag]
            codes = [
                ((j * 7 + block * 5 + channel * 11) % width) - center for j in range(32)
            ]
            wire.extend(scale_wire)
            if tag == 6:
                unsigned = [code + 16 for code in codes]
                wire.extend(
                    struct.pack(
                        "<I", sum((code >> 4) << j for j, code in enumerate(unsigned))
                    )
                )
                wire.extend(
                    (unsigned[j] & 15) | ((unsigned[j + 16] & 15) << 4)
                    for j in range(16)
                )
            elif tag == 2:
                wire.extend(
                    (codes[j] + 8) | ((codes[j + 16] + 8) << 4) for j in range(16)
                )
            else:
                wire.extend(code & 255 for code in codes)
            row.extend(code * scale for code in codes)
        logical.append(row)
    return bytes(wire), logical


def weight_initializer(tag):
    stride = K // 32 * BLOCK_BYTES[tag]
    rows_per_chunk = 96  # A multiple of the three distinct seed rows.
    chunks, tail = divmod(N, rows_per_chunk)
    return f"""  %woffset = index.constant 0 : offset
  %wzero = index.constant 0 : index
  %wstep = index.constant 1 : index
  %wchunks = index.constant {chunks} : index
  %wchunk_bytes = index.constant {rows_per_chunk * stride} : offset
  %wtail_offset = index.constant {chunks * rows_per_chunk * stride} : offset
  %wtail_bytes = index.constant {tail * stride} : offset
  %wbank = global.load @block32_down_q{tag}.weight_seed : buffer
  scf.for %chunk = [%wzero to %wchunks step %wstep] {{
    %destination = index.scale %chunk, %wchunk_bytes : index, offset -> offset
    buffer.copy %wbank[%woffset], %weight[%destination], %wchunk_bytes
  }}
  buffer.copy %wbank[%woffset], %weight[%wtail_offset], %wtail_bytes
"""


def fixture(
    tag,
    capacity,
    active,
    complete,
    requested=None,
    routed=False,
    baseline=False,
    common=False,
):
    requested = capacity if requested is None else requested
    selected = requested == capacity
    live = active if 0 <= active <= capacity else 0
    cut = "routed" if routed else ("complete" if complete else "prepared")
    if common:
        cut = "routed_common"
    if baseline:
        cut = "baseline"
    matrix = (
        tag != 2
        and not baseline
        and (not routed or (capacity % 64 == 0 and 64 <= active <= capacity))
    )
    name = f"block32_down_q{tag}_{cut}_c{capacity}_a{active}".replace("-", "m")
    if requested != capacity:
        name += f"_requested{requested}"
    _, logical = weights(tag)
    weight_size = K // 32 * BLOCK_BYTES[tag] * N
    x, halves, factors, gold = [], [], [], []
    witness = False
    for row in range(capacity):
        initial_inverse = (1.0, 4.0, 8.0)[row % 3]
        nonzero = [
            initial_inverse * v
            for v in (
                8192.0,
                -1.00048828125,
                1.00146484375,
                0.3333,
                -0.25,
                0.125,
                -0.0625,
                0.03125,
            )
        ]
        if routed:
            # Moderate, exactly representable inputs qualify selection and raw
            # fallback separately from the unchanged high-amplitude MMA stress.
            nonzero = [
                initial_inverse * 2.0 ** (-i) * (-1 if i % 2 else 1) for i in range(8)
            ]
        sparse = dict(zip(POSITIONS, map(f32, nonzero)))
        if row % 3 == 0 and not routed:
            # Cancellation with a residual lost by half staging is a negative
            # witness beyond the unchanged matrix error budget for BOTH tags.
            a, b = logical[0][0], logical[0][31]
            sparse = {0: f32(b * 2.0**20), 31: f32(-a * 2.0**20 + 1.0)}
        maximum = max(map(abs, sparse.values()))
        inverse = 2.0 ** max(0, math.frexp(maximum)[1] - 1 - 13)
        x.extend(sparse.get(k, 0.0) if row < live else math.nan for k in range(K))
        halves.extend(
            f16(sparse.get(k, 0.0) / inverse) if row < live else 0.0 for k in range(K)
        )
        factors.extend((1.0 / inverse, inverse) if row < live else (0.0, 0.0))
        typed = [
            (
                f32(
                    math.fsum(f16(sparse[k] / inverse) * f16(w[k]) for k in sparse)
                    * inverse
                )
                if row < live
                else 0.0
            )
            for w in logical
        ]
        if row < live:
            mathematical = [
                math.fsum(sparse[k] * w[k] for k in sparse) for w in logical
            ]
            witness |= any(
                abs(t - m) > 0.0001 + 0.0005 * abs(t)
                for t, m in zip(typed, mathematical)
            )
        expected = typed if matrix or row >= live else list(map(f32, mathematical))
        gold.extend(expected[channel % 3] for channel in range(N))
    assert routed or not live or witness  # This is deliberately not the old F32 policy.
    buffers = [
        ("count", "i32", 3, -19),
        ("input", "f32", capacity * K, -777.0),
        ("weight", "i8", weight_size, -37),
        ("product", "f32", capacity * N, -991.0),
    ]
    inputs = {"count": bytes_of([active, 0, 0], "i"), "input": bytes_of(x, "f")}
    outputs = {"product": bytes_of(gold, "f")} if selected else {}
    command = f"""  %tag = index.constant {tag} : index
  %C = index.constant {capacity} : index
  %tiles = index.constant {capacity//64} : index
  %requested = index.constant {requested} : index
  %bytes = index.constant {weight_size} : index
  %origin = index.constant 0 : offset
"""
    if baseline:
        command += f"  %N = index.constant {N} : index\n  kernel.launch @gemma4_dense_down_q{5 if tag == 6 else 8}_0[%N,%C](%N,%C,%count,%input,%weight,%product) : [index,index](index,index,buffer,buffer,buffer,buffer)\n"
    elif common:
        command += f"  %wv = buffer.view %weight[%origin] : buffer -> view<{weight_size}xi8>\n  %dense_K = index.constant {K} : index\n  %dense_N = index.constant {N} : index\n  %dense_A = index.constant 2 : index\n  template.apply<@llm.projection.dense>(%dense_A,%C,%dense_K,%dense_N,%tag,%bytes,%count,%input,%wv,%product) : (index,index,index,index,index,index,buffer,buffer,view<{weight_size}xi8>,buffer)\n"
    elif routed:
        command += f"  %wv = buffer.view %weight[%origin] : buffer -> view<{weight_size}xi8>\n  template.apply<@llm.ffn.block32_down>(%tag,%C,%bytes,%count,%input,%wv,%product) : (index,index,index,buffer,buffer,view<{weight_size}xi8>,buffer)\n"
    elif complete:
        command += f"  %wv = buffer.view %weight[%origin] : buffer -> view<{weight_size}xi8>\n  template.apply<@llm.ffn.block32_down_matrix>(%tag,%C,%bytes,%requested,%count,%input,%wv,%product) : (index,index,index,index,buffer,buffer,view<{weight_size}xi8>,buffer)\n"
    else:
        buffers += [
            ("prepared", "f16", capacity * K, -991.0),
            ("scales", "f32", capacity * 2, -991.0),
        ]
        inputs.update(
            {"prepared": bytes_of(halves, "e"), "scales": bytes_of(factors, "f")}
        )
        command += f"  %wv = buffer.view %weight[%origin] : buffer -> view<{weight_size}xi8>\n  %block_width = index.constant {K} : index\n  %block_columns = index.constant {N} : index\n  template.apply<@llm.platform.block32_scaled_f16_store>(%tag,%C,%tiles,%block_width,%block_columns,%bytes,%count,%prepared,%scales,%wv,%product) : (index,index,index,index,index,index,buffer,buffer,buffer,view<{weight_size}xi8>,buffer)\n"
    initialize = weight_initializer(tag)
    text = scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        approximate=("product",) if selected else (),
        inactive=(capacity - live) * N if selected else 0,
        benchmark=routed,
    )
    signature = (
        f"func.def @{name}.init("
        + ",".join(f"%{role}:buffer" for role, _, _, _ in buffers)
        + ") {\n"
    )
    assert signature in text
    text = text.replace(signature, signature + initialize, 1)
    if routed and not matrix and not baseline:
        # VM oracles cannot execute command roots. Run both GPU subjects and
        # compare their bit patterns with the same flag pattern as gated FFN.
        parity_name = name + "_raw_parity"
        parity_buffers = buffers + [
            ("reference", "f32", capacity * N, -991.0),
            ("flags", "i32", capacity * N, -1),
        ]
        parity_command = command + f"""  %N = index.constant {N} : index
  %size = index.constant {capacity * N} : index
  kernel.launch @gemma4_dense_down_q{5 if tag == 6 else 8}_0[%N,%C](%N,%C,%count,%input,%weight,%reference) : [index,index](index,index,buffer,buffer,buffer,buffer)
  kernel.launch @block32_down_compare[%size](%size,%product,%reference,%flags) : [index](index,buffer,buffer,buffer)
"""
        parity = scenario(
            parity_name,
            parity_buffers,
            inputs,
            {"flags": bytes_of([0] * (capacity * N), "i")},
            parity_command,
            approximate=("product", "reference"),
        )
        import re

        # Gold is checked in the independent scenario. This supplement checks
        # raw parity and both output owners' guards, without a GPU VM oracle.
        parity = re.sub(
            r"      check.expect.approximate actual\(%(?:product|reference)\).*?\n",
            "",
            parity,
        )
        parity_signature = (
            f"func.def @{parity_name}.init("
            + ",".join(f"%{role}:buffer" for role, _, _, _ in parity_buffers)
            + ") {\n"
        )
        parity = parity.replace(parity_signature, parity_signature + initialize, 1)
        text += parity

    return text


def emit(output):
    text = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        fixture_config(tokens=512),
        """kernel.def @block32_down_compare(%elements:index) {
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  %groups = index.div %elements,%threads : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%elements_arg:index,%left:buffer,%right:buffer,%flags:buffer) {
  %elements = index.assume %elements_arg [range(%elements_arg,2816,1441792),multiple_of(%elements_arg,256)] : index
  %group = kernel.workgroup.id<x> : index
  %thread = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %group,%threads : index
  %raw = index.add %base,%thread : index
  %i = index.assume %raw [lt(%raw,%elements)] : index
  %origin = index.constant 0 : offset
  %a = buffer.view %left[%origin] : buffer -> view<[%elements]xi32>
  %b = buffer.view %right[%origin] : buffer -> view<[%elements]xi32>
  %f = buffer.view %flags[%origin] : buffer -> view<[%elements]xi32>
  %av = view.load %a[%i] : view<[%elements]xi32> -> i32
  %bv = view.load %b[%i] : view<[%elements]xi32> -> i32
  %ne = scalar.cmpi ne,%av,%bv : i32
  %flag = scalar.extui %ne : i1 to i32
  view.store %flag,%f[%i] : i32,view<[%elements]xi32>
  kernel.return
}
""",
        """template.decl @llm.platform.block32_scaled_f16_store(%tag:index,%rows:index,%row_tiles:index,%width:index,%columns:index,%bytes:index,%count:buffer,%input:buffer,%scales:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
kernel.decl @gemma4_dense_down_q5_0(%n:index,%capacity:index) launch(%n_arg:index,%capacity_arg:index,%count:buffer,%input:buffer,%weight:buffer,%output:buffer)
kernel.decl @gemma4_dense_down_q8_0(%n:index,%capacity:index) launch(%n_arg:index,%capacity_arg:index,%count:buffer,%input:buffer,%weight:buffer,%output:buffer)
template.decl @llm.projection.dense(%A:index,%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)
template.decl @llm.ffn.block32_down(%tag:index,%capacity:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.ffn.block32_down_matrix(%tag:index,%capacity:index,%bytes:index,%requested_rows:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
""",
    ]
    wire, _ = weights(2)
    text.append(bank("block32_down_q2.weight_seed", wire * 32))
    for capacity, active in ((1, 1), (17, 16), (64, 64)):
        text.append(
            fixture(2, capacity, active, complete=True, routed=True, common=True)
        )
    for tag in (6, 8):
        wire, _ = weights(tag)
        text.append(bank(f"block32_down_q{tag}.weight_seed", wire * 32))
        for capacity, active in (
            (64, 0),
            (64, 1),
            (64, 63),
            (64, 64),
            (64, -1),
            (64, 65),
            (128, 65),
            (128, 128),
            (128, 129),
        ):
            text.append(fixture(tag, capacity, active, complete=True))
        for capacity, active in (
            (1, 1),
            (16, 16),
            (64, -1),
            (64, 0),
            (64, 1),
            (64, 63),
            (64, 64),
            (64, 65),
            (65, 65),
            (128, 65),
            (128, 128),
            (128, 129),
        ):
            # The common entrypoint covers the full sweep. Retain both routes
            # for the native ABI cases and the scalar/GPU raw parity witnesses.
            if (capacity, active) in {
                (1, 1),
                (16, 16),
                (64, 1),
                (64, 64),
                (65, 65),
                (128, 65),
            }:
                text.append(fixture(tag, capacity, active, complete=True, routed=True))
            text.append(
                fixture(tag, capacity, active, complete=True, routed=True, common=True)
            )
        for capacity in (64, 128):
            text.append(
                fixture(
                    tag, capacity, capacity, complete=True, routed=True, baseline=True
                )
            )
        text.append(fixture(tag, 64, 64, complete=False))
        for requested in (0, 1, 128):
            text.append(fixture(tag, 64, 64, complete=True, requested=requested))
    for tag in (6, 8):
        text.append(
            f"check.benchmark<@block32_down_q{tag}_baseline_c128_a128> @bench_block32_down_q{tag}_baseline_c128_a128_control\n"
        )
    Path(output).write_text("".join(text))


if __name__ == "__main__":
    emit(sys.argv[1])
