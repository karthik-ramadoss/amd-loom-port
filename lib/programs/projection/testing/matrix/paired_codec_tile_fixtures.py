#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent codec-role/tile coverage for the common fused product binding."""

import math
from pathlib import Path
import struct
import sys

import codec_tile_fixtures as c

h = c.h
TILES = ((64, 64), (64, 128), (128, 64), (128, 128))


def emit(
    destination,
    capacity=0,
    public_route=False,
    entrypoint="prepared",
    local_256=False,
    ordinary_tile=False,
    group_trials=False,
    dimensions=None,
    codec_pairs=None,
):
    assert entrypoint in ("prepared", "matrix", "dense")
    assert not ordinary_tile or (
        local_256 and not public_route and entrypoint == "prepared"
    )
    tiles = ((256, 64),) if local_256 else TILES
    K, N = dimensions or (256, 128)
    pairs = list(
        dict.fromkeys(
            [(t, 12) for t in c.TAGS]
            + [(12, t) for t in c.TAGS]
            + [(14, 14)]
            + ([(13, 8), (8, 13)] if public_route else [])
        )
    )
    if capacity and (not public_route or capacity != 17):
        pairs = [(8, 12), (12, 8)]
    if entrypoint == "dense":
        pairs = [(12, 14), (14, 12), (14, 14), (13, 13), (8, 8), (13, 8), (8, 13)]
    if codec_pairs is not None:
        pairs = codec_pairs
    out = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        h.fixture_config(tokens=512),
        "kernel.decl @llm.projection.prepare_scaled_f16(%C:index,%P:index,%K:index) launch(%C:index,%P:index,%K:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)\n",
        "kernel.decl @llm.platform.paired_matmul(%gt:index,%ut:index,%M:index,%TN:index,%logical_capacity: index,%rows:index,%K:index,%N:index,%depth:index,%factor:index) launch(%gt:index,%ut:index,%M:index,%TN:index,%logical_capacity: index,%rows:index,%K:index,%N:index,%depth:index,%factor:index,%count:buffer,%input:buffer,%scales:buffer,%gate:buffer,%up:buffer,%output:buffer)\n",
    ]
    if ordinary_tile:
        out.append(
            "kernel.decl @llm.platform.paired_projection_tile(%gt:index,%ut:index,%M:index,%TN:index,%C:index,%P:index,%K:index,%N:index) launch(%gt:index,%ut:index,%M:index,%TN:index,%C:index,%P:index,%K:index,%N:index,%count:buffer,%input:buffer,%scales:buffer,%gate:buffer,%up:buffer,%output:buffer)\n"
        )
    if public_route:
        out.append(
            "template.decl @llm.projection.regular_pair_store(%C:index,%P:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%scales:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n"
        )
    if entrypoint != "prepared":
        out.append(
            "template.decl @llm.projection.gated_matrix(%C:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n"
            "template.decl @llm.projection.gated_dense(%arithmetic:index,%C:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n"
        )
    geometry_pairs = {(12, 12), (8, 12), (14, 14)}
    factor_geometry = not capacity and not local_256 and not public_route
    if local_256 and not capacity:
        pairs = [pair for pair in pairs if pair in geometry_pairs]

    input_stem = f"pairinputs_k{K}_c" if dimensions else "pairinputs"
    data = {}
    for tag in sorted({tag for pair in pairs for tag in pair}):
        wire, logical = c.weights(tag, K, N)
        row_bytes = len(wire) // N
        up_wire = wire[row_bytes:] + wire[:row_bytes]
        rounded = [[h.f16(v) for v in row] for row in logical]
        # Rotate output channels for the up operand so swapping product planes
        # cannot accidentally pass when both codecs happen to match.
        up_rounded = rounded[1:] + rounded[:1]
        data[tag] = (wire, up_wire, rounded, up_rounded)
        out += [
            h.bank(f"paircodec{tag}.gate", wire),
            h.bank(f"paircodec{tag}.up", up_wire),
        ]
    for rows in (
        ((capacity + 63) // 64 * 64,)
        if capacity
        else tuple(dict.fromkeys(2 * m for m, _ in tiles))
    ):
        input_rows = capacity if public_route else rows
        inputs = [c.x(r, k) for r in range(input_rows) for k in range(K)]
        out.append(
            h.bank(
                f"{input_stem}{rows}", b"".join(struct.pack("<f", v) for v in inputs)
            )
        )
    for gt, ut in pairs:
        gw, _, gl, _ = data[gt]
        _, uw, _, ul = data[ut]
        prefix = f"paircodec_g{gt}_u{ut}"
        golden = []
        for r in range(96):
            live_k = range(r % 16, K, 16)
            for col in range(N):
                gate = h.f32(math.fsum(c.x(r, k) * gl[col][k] for k in live_k))
                up = h.f32(math.fsum(c.x(r, k) * ul[col][k] for k in live_k))
                activation = h.f32(gate / (1.0 + math.exp(-gate)))
                golden.append(h.f32(activation * up))
        out.append(
            h.bank(prefix + ".golden", b"".join(struct.pack("<f", v) for v in golden))
        )
        pair_tiles = tiles if local_256 or not capacity else ((64, 64),)
        if factor_geometry and (gt, ut) not in geometry_pairs:
            pair_tiles = pair_tiles[:1]
        for M, TN in pair_tiles:
            rows = (capacity + 63) // 64 * 64 if capacity else 2 * M
            name = f"{prefix}_m{M}_n{TN}"
            args = "%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer"
            input_rows = capacity if public_route else rows
            types = f"tensor<{input_rows*K}xf32>,tensor<{len(gw)}xi8>,tensor<{len(uw)}xi8>,tensor<3xi32>,tensor<{rows*N}xf32>"
            product = """  kernel.launch @llm.platform.paired_matmul[%gt,%ut,%M,%TN,%C,%rows,%K,%N,%one,%factor](%gt,%ut,%M,%TN,%C,%rows,%K,%N,%one,%factor,%count,%half,%scales,%gate,%up,%output):[index,index,index,index,index,index,index,index,index,index](index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)"""
            if ordinary_tile:
                product = "  kernel.launch @llm.platform.paired_projection_tile[%gt,%ut,%M,%TN,%C,%rows,%K,%N](%gt,%ut,%M,%TN,%C,%rows,%K,%N,%count,%half,%scales,%gate,%up,%output):[index,index,index,index,index,index,index,index](index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer,buffer)"
            poison = ""
            if public_route:
                product = f"""  %GB=index.constant {len(gw)}:index
  %UB=index.constant {len(uw)}:index
  %gw=buffer.view %gate[%origin]:buffer -> view<[%GB]xi8>
  %uw=buffer.view %up[%origin]:buffer -> view<[%UB]xi8>
  template.apply<@llm.projection.regular_pair_store>(%C,%rows,%K,%N,%gt,%ut,%GB,%UB,%count,%half,%scales,%gw,%uw,%output):(index,index,index,index,index,index,index,index,buffer,buffer,buffer,view<[%GB]xi8>,view<[%UB]xi8>,buffer)"""
                if entrypoint != "prepared":
                    operation = (
                        "gated_dense>(%one,"
                        if entrypoint == "dense"
                        else "gated_matrix>("
                    )
                    product = f"""  %GB=index.constant {len(gw)}:index
  %UB=index.constant {len(uw)}:index
  %gw=buffer.view %gate[%origin]:buffer -> view<[%GB]xi8>
  %uw=buffer.view %up[%origin]:buffer -> view<[%UB]xi8>
  template.apply<@llm.projection.{operation}%C,%K,%N,%gt,%ut,%GB,%UB,%count,%input,%gw,%uw,%output):({"index," if entrypoint == "dense" else ""}index,index,index,index,index,index,index,buffer,buffer,view<[%GB]xi8>,view<[%UB]xi8>,buffer)"""
                poison = f"""  %origin=index.constant 0:offset
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %two=index.constant 2:index
  %C=index.constant {capacity}:index
  %K=index.constant {K}:index
  %control=buffer.view %count[%origin]:buffer -> view<3xi32>
  %active32=view.load %control[%zero]:view<3xi32> -> i32
  %lo=scalar.constant 0:i32
  %hi=scalar.constant {capacity}:i32
  %a=scalar.cmpi sge,%active32,%lo:i32
  %b=scalar.cmpi sle,%active32,%hi:i32
  %valid=scalar.andi %a,%b:i1
  %safe=scf.select %valid,%active32,%lo:i32
  %active=index.cast %safe:i32 to index
  %sentinel1=scalar.constant 713:i32
  %sentinel2=scalar.constant -941:i32
  view.store %sentinel1,%control[%one]:i32,view<3xi32>
  view.store %sentinel2,%control[%two]:i32,view<3xi32>
  %bits=scalar.constant 2143289344:i32
  %poison=scalar.bitcast %bits:i32 to f32
  %source=buffer.view %input[%origin]:buffer -> view<{capacity}x{K}xf32>
  scf.for %r=[%active to %C step %one] {{
    scf.for %k=[%zero to %K step %one] {{
      view.store %poison,%source[%r,%k]:f32,view<{capacity}x{K}xf32>
    }}
  }}
"""
            preparation = (
                """  %half=buffer.alloca<global> align(256) %hb:buffer
  %scales=buffer.alloca<global> align(256) %sb:buffer
  kernel.launch @llm.projection.prepare_scaled_f16[%C,%rows,%K](%C,%rows,%K,%origin,%count,%input,%scales,%half):[index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)"""
                if entrypoint == "prepared"
                else ""
            )
            out.append(f"""command.def @{name}.actual() launch({args}) {{
  %gt=index.constant {gt}:index
  %ut=index.constant {ut}:index
  %M=index.constant {M}:index
  %TN=index.constant {TN}:index
  %rows=index.constant {rows}:index
  %C=index.constant {capacity or rows}:index
  %K=index.constant {K}:index
  %N=index.constant {N}:index
  %one=index.constant 1:index
  %factor=index.constant 4:index
  %origin=index.constant 0:offset
  %hb=index.constant {rows*K*2}:offset
  %sb=index.constant {rows*8}:offset
{preparation}
{product}
  command.return
}}
func.def @{name}.initialize({args}) {{
{c.copy_fixture_bytes(f"{input_stem}{rows}", "input", input_rows * K * 4)}{c.copy_fixture_bytes(f"paircodec{gt}.gate", "gate", len(gw))}{c.copy_fixture_bytes(f"paircodec{ut}.up", "up", len(uw))}{poison}  func.return
}}
func.def @{name}.expected({args}) {{
{c.write_expected_rows(prefix + ".golden", rows, N, capacity or rows)}  func.return
}}
""")
            actives = (
                (0, 1, capacity - 1, capacity, capacity + 1, rows, rows + 1, -1)
                if public_route
                else (
                    (0, capacity - 1, capacity, capacity + 1, rows, rows + 1, -1)
                    if capacity
                    else (0, 1, M - 1, M, M + 1, rows)
                )
            )
            if factor_geometry and (gt, ut) not in geometry_pairs:
                actives = (0, rows)
            if local_256 and (gt, ut) == (12, 12):
                actives += (-1, rows + 1)
            if dimensions:
                actives = (0, 1, capacity - 1, capacity, capacity + 1)
            if group_trials:
                out.append(f"check.scenario @{name}_counts {{\n")
            for active in actives:
                scenario = f"{name}_a{active}"
                if not group_trials:
                    out.append(f"check.scenario @{scenario} {{\n")
                out.append(f"""  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input=check.generate.fill value(-777.0):tensor<{input_rows*K}xf32>
    %gate=check.generate.fill value(0):tensor<{len(gw)}xi8>
    %up=check.generate.fill value(0):tensor<{len(uw)}xi8>
    %count=check.generate.fill value({active}):tensor<3xi32>
    %owner=check.generate.fill value(-991.0):tensor<{rows*N+8}xf32>
    %output=check.tensor.view %owner offset(16):tensor<{rows*N+8}xf32> -> tensor<{rows*N}xf32>
    %head=check.tensor.view %owner offset(0):tensor<{rows*N+8}xf32> -> tensor<4xf32>
    %tail=check.tensor.view %owner offset({16+rows*N*4}):tensor<{rows*N+8}xf32> -> tensor<4xf32>
{f'    %inactive=check.tensor.view %output offset({active*N*4}):tensor<{rows*N}xf32> -> tensor<{(rows-active)*N}xf32>' if 0 <= active < rows else ''}
    check.generate<@{name}.initialize>(%input,%gate,%up,%count,%output):({types}) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%input,%gate,%up,%count,%output):({types}) -> () {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0001) rtol(0.0005) nan(same):tensor<{rows*N}xf32>,tensor<{rows*N}xf32>
{f'      check.expect.bitwise actual(%output) expected(%output):tensor<{rows*N}xf32>' if public_route and not 0 <= active <= capacity else ''}
      check.expect.bitwise actual(%head) expected(%head):tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail):tensor<4xf32>
{f'      check.expect.bitwise actual(%inactive) expected(%inactive):tensor<{(rows-active)*N}xf32>' if 0 <= active < rows else ''}
      check.expect.bitwise actual(%input) expected(%input):tensor<{input_rows*K}xf32>
      check.expect.bitwise actual(%gate) expected(%gate):tensor<{len(gw)}xi8>
      check.expect.bitwise actual(%up) expected(%up):tensor<{len(uw)}xi8>
      check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>
    }}
  }}
""")
                if not group_trials:
                    out.append(f"""  check.return
}}
check.benchmark<@{scenario}> @bench_{scenario}
""")
            if group_trials:
                out.append("  check.return\n}\n")
    Path(destination).write_text("".join(out))


if __name__ == "__main__":
    group_trials = "--group-trials" in sys.argv
    if group_trials:
        sys.argv.remove("--group-trials")
    if len(sys.argv) == 4 and sys.argv[2] == "--gated-tails":
        # K-block encodings require whole blocks. Q8_0 also exercises the
        # partial K tile, while every pair exercises an odd N tile.
        shape = sys.argv[3]
        K, N, pairs = {
            "k_block": (
                256,
                65,
                [
                    (13, 13),
                    (14, 14),
                    (23, 23),
                    (12, 14),
                    (23, 12),
                    (23, 14),
                    (13, 8),
                    (8, 23),
                ],
            ),
            "block32": (96, 67, [(8, 8)]),
            "p512": (1024, 769, [(14, 23)]),
        }[shape]
        emit(
            sys.argv[1],
            512 if shape == "p512" else 17,
            True,
            "matrix",
            group_trials=shape != "p512",
            dimensions=(K, N),
            codec_pairs=pairs,
        )
    elif len(sys.argv) > 2 and sys.argv[2] in ("--local-256", "--ordinary-local-256"):
        emit(
            sys.argv[1],
            int(sys.argv[3]) if len(sys.argv) > 3 else 0,
            local_256=True,
            ordinary_tile=sys.argv[2] == "--ordinary-local-256",
            group_trials=group_trials,
        )
    else:
        emit(
            sys.argv[1],
            int(sys.argv[2]) if len(sys.argv) > 2 else 0,
            len(sys.argv) > 3 and sys.argv[3] == "public",
            sys.argv[4] if len(sys.argv) > 4 else "prepared",
            group_trials=group_trials,
        )
