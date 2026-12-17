#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""One regular contraction interface over every storage codec and output tile.

Wire encodings and logical values come from existing independent format fixtures.
Sparse dyadic inputs exercise every K16 position across rows. Product checks use
the existing WMMA numerical policy; independent codec staging, inactive rows,
full guards and immutable operands retain exact bitwise checks.
"""

import math
from pathlib import Path
import struct
import sys
import canonical_fixtures as h
import classic_fixtures
import q5_1_fixtures
import q3k_fixtures
import iq2_s_fixtures
import iq3_s_fixtures
import iq4_nl_fixtures
import iq4_xs_fixtures
import goldens

TAGS = (0, 1, 2, 3, 6, 7, 8, 11, 12, 13, 14, 20, 21, 22, 23, 30, 41)
TILES = ((64, 64), (128, 128), (256, 128))


def weights(tag, width, columns):
    if tag in (10, 18):
        from lowbit256_fixtures import weights as lowbit_weights

        return lowbit_weights(tag, h, width, columns)
    if tag in (16, 17):
        from iq2_fixtures import weight_rows

        return weight_rows(tag, width, columns)
    if tag in (19, 29, 42):
        from ultralow_fixtures import weights as ultralow_weights

        return ultralow_weights(tag, width, columns)
    if tag in (6, 8, 12, 13, 14):
        return h.encoded_weight(tag, width, columns)
    if tag in (2, 3):
        return classic_fixtures.weights(tag, width, columns)
    factories = {
        7: q5_1_fixtures.weights,
        11: q3k_fixtures.weights,
        20: iq4_nl_fixtures.weights,
        21: iq3_s_fixtures.weights,
        22: iq2_s_fixtures.weights,
        23: iq4_xs_fixtures.weights,
    }
    if tag in factories:
        return factories[tag](h, width, columns)
    wire, logical = bytearray(), []
    for c in range(columns):
        row = []
        if tag == 41:
            for b in range(width // 128):
                d = (c % 3 + 1) / 256
                signs = [(i * 7 + c + b * 3) % 5 < 2 for i in range(128)]
                bits = sum(int(v) << i for i, v in enumerate(signs))
                wire.extend(struct.pack("<e", d))
                wire.extend(bits.to_bytes(16, "little"))
                row.extend(d if bit else -d for bit in signs)
        else:
            for k in range(width):
                value = ((k * 7 + c * 3) % 31 - 15) / 64
                if tag == 30:
                    raw = struct.pack("<f", value)
                    wire.extend(raw[2:])
                else:
                    wire.extend(struct.pack("<" + ("f" if tag == 0 else "e"), value))
                row.append(value)
        logical.append(row)
    return wire, logical


def x(row, k):
    return ((-1 if row % 2 else 1) * (row % 3 + 1) / 8) if k % 16 == row % 16 else 0.0


def codec_check(tag, encoded, rounded, width, columns):
    name = f"codec{tag}_staging"
    size = width * columns
    weight_bytes = len(encoded)
    data = b"".join(struct.pack("<e", v) for row in rounded for v in row)
    return (
        h.bank(name + ".half", data)
        + f"""kernel.def target(@llm.platform.target.wave32) @{name}.kernel(%K:index,%N:index) {{
  %one=index.constant 1:index
  %groups=index.constant {(size+4095)//4096}:index
  %threads=index.constant 256:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
}} launch(%weight:buffer,%output:buffer) {{
  %tag=index.constant {tag}:index
  %K=index.constant {width}:index
  %sixteen=index.constant 16:index
  %threads=index.constant 256:index
  %limit=index.constant {size//16}:index
  %zero=index.constant 0:offset
  %tid=kernel.workitem.id<x>:index
  %group=kernel.workgroup.id<x>:index
  %packet=index.madd %group,%threads,%tid:index
  %live=index.cmp ult,%packet,%limit:index
  scf.if %live {{
    %bound=index.assume %packet [lt(%packet,%limit)]:index
    %element=index.mul %bound,%sixteen:index
    %channel=index.div %element,%K:index
    %column=index.rem %element,%K:index
    %rowbytes=index.constant {weight_bytes//columns}:offset
    %row=index.scale %channel,%rowbytes:index,offset -> offset
    %values=template.apply<@ggml.qk.f16_fma16>(%tag,%weight,%row,%column):(index,buffer,offset,index) -> (vector<16xf16>)
    %out=buffer.view %output[%zero]:buffer -> view<{size}xf16>
    vector.store %values,%out[%element]:vector<16xf16>,view<{size}xf16>
  }}
  kernel.return
}}
command.def @{name}.actual() launch(%weight:buffer,%output:buffer) {{
  %K=index.constant {width}:index
  %N=index.constant {columns}:index
  kernel.launch @{name}.kernel[%K,%N](%weight,%output):[index,index](buffer,buffer)
  command.return
}}
func.def @{name}.expected(%weight:buffer,%output:buffer) {{
"""
        + h.copy_body(name + ".half", "output", size, "f16")
        + f"""  func.return
}}
func.def @{name}.initialize(%weight:buffer) {{
"""
        + h.copy_body(f"codec{tag}.weights", "weight", weight_bytes, "i8")
        + f"""  func.return
}}
check.scenario @{name} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %weight=check.generate.fill value(0):tensor<{weight_bytes}xi8>
    %owner=check.generate.fill value(-991.0):tensor<{size+16}xf16>
    %output=check.tensor.view %owner offset(16):tensor<{size+16}xf16> -> tensor<{size}xf16>
    check.generate<@{name}.initialize>(%weight):(tensor<{weight_bytes}xi8>) -> ()
    check.compare<@{name}.actual,@{name}.expected>(%weight,%output):(tensor<{weight_bytes}xi8>,tensor<{size}xf16>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner):tensor<{size+16}xf16>
      check.expect.bitwise actual(%weight) expected(%weight):tensor<{weight_bytes}xi8>
    }}
  }}
  check.return
}}
"""
    )


def copy_fixture_bytes(symbol, destination, length):
    return f"""  %{destination}_origin = index.constant 0 : offset
  %{destination}_bytes = index.constant {length} : offset
  %{destination}_data = global.load @{symbol} : buffer
  buffer.copy %{destination}_data[%{destination}_origin], %{destination}[%{destination}_origin], %{destination}_bytes
"""


def write_expected_rows(symbol, rows, columns, limit):
    return f"""  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %rows = index.constant {rows} : index
  %period = index.constant 96 : index
  %stride = index.constant {columns * 4} : offset
  %period_bytes = index.constant {96 * columns * 4} : offset
  %control = buffer.view %count[%origin] : buffer -> view<3xi32>
  %a32 = view.load %control[%zero] : view<3xi32> -> i32
  %zero32 = scalar.constant 0 : i32
  %limit32 = scalar.constant {limit} : i32
  %nonnegative = scalar.cmpi sge,%a32,%zero32 : i32
  %bounded = scalar.cmpi sle,%a32,%limit32 : i32
  %valid = scalar.andi %nonnegative,%bounded : i1
  %values = global.load @{symbol} : buffer
  scf.if %valid {{
    %active = index.cast %a32 : i32 to index
    %chunks = index.div %active, %period : index
    scf.for %chunk = [%zero to %chunks step %one] {{
      %destination = index.scale %chunk, %period_bytes : index, offset -> offset
      buffer.copy %values[%origin], %output[%destination], %period_bytes
    }}
    %tail = index.rem %active, %period : index
    %tail_offset = index.scale %chunks, %period_bytes : index, offset -> offset
    %tail_bytes = index.scale %tail, %stride : index, offset -> offset
    buffer.copy %values[%origin], %output[%tail_offset], %tail_bytes
    %inactive = index.sub %rows, %active : index
    %inactive_offset = index.scale %active, %stride : index, offset -> offset
    %inactive_bytes = index.scale %inactive, %stride : index, offset -> offset
    buffer.fill %zero32, %output[%inactive_offset], %inactive_bytes : i32
  }}
"""


def emit(destination, width=256, logical_capacity=0, public_route=False):
    out = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        h.fixture_config(tokens=512),
        "target.decl @llm.platform.target.wave32\n",
        "template.decl @ggml.qk.f16_fma16(%tag:index,%weight:buffer,%row:offset,%column:index) -> (vector<16xf16>)\n",
        "kernel.decl @llm.projection.prepare_scaled_f16(%C:index,%P:index,%K:index) launch(%C:index,%P:index,%K:index,%origin:offset,%count:buffer,%input:buffer,%scales:buffer,%output:buffer)\n",
        "kernel.decl @llm.platform.regular_matmul(%tag:index,%M:index,%N:index,%logical_capacity: index,%rows:index,%K:index,%columns:index,%depth:index,%factor:index,%arithmetic:index) launch(%tag:index,%M:index,%N:index,%logical_capacity: index,%rows:index,%K:index,%columns:index,%depth:index,%factor:index,%arithmetic:index,%count:buffer,%input:buffer,%scales:buffer,%weight:buffer,%output:buffer)\n",
    ]
    out.append(
        "template.decl @llm.projection.matrix(%C:index,%K:index,%N:index,%tag:index,%B:index,%count:buffer,%input:buffer,%weight:view<[%B]xi8>,%output:buffer)\n"
    )
    K, N = width, 128
    input_rows = max(m for m, _ in TILES)
    inputs = (x(r, column) for r in range(input_rows) for column in range(K))
    out.append(h.bank("codec.inputs", b"".join(struct.pack("<f", v) for v in inputs)))
    geometry_tag = 6 if width < 256 else 12
    for tag in ((8, 12) if logical_capacity else TAGS):
        block = 256 if tag in (11, 12, 13, 14, 21, 22, 23) else 128 if tag == 41 else 32
        if K % block:
            continue
        encoded, logical = weights(tag, K, N)
        rounded = [[h.f16(v) for v in row] for row in logical]
        if tag in (2, 3):
            # Validate the independent actual-GGUF scalar oracle against this
            # existing logical encoder, including non-K256 row strides.
            decoded = goldens.decode_staged(encoded, tag, K, N)
            assert b"".join(
                struct.pack("<e", v) for row in decoded for v in row
            ) == b"".join(struct.pack("<e", v) for row in rounded for v in row)
            # Non-dyadic-half metadata keeps raw and staged policies distinct.
            anchor = b"\x66\x2e" + b"\xff" * 16
            assert (
                goldens.decode_q4_0(anchor, 32, 1, staged=False)[0]
                == [0.6998291015625] * 32
            )
            assert goldens.decode_q4_0(anchor, 32, 1)[0] == [0.69970703125] * 32
        out.append(h.bank(f"codec{tag}.weights", encoded))
        out.append(codec_check(tag, encoded, rounded, K, N))
        # Sixteen row locations and three signed dyadic amplitudes exercise both
        # halves of every decoded32 packet, codebooks, scales and affine offsets.
        reference = [
            [
                h.f32(math.fsum(x(r, k) * rounded[c][k] for k in range(K)))
                for c in range(N)
            ]
            for r in range(96)
        ]
        out.append(
            h.bank(
                f"codec{tag}.golden",
                b"".join(struct.pack("<f", v) for row in reference for v in row),
            )
        )
        tiles = TILES if tag in (geometry_tag, 6) else TILES[:1]
        if logical_capacity:
            tiles = ((64 if logical_capacity == 17 else 192, 64),)
        elif public_route:
            tiles = TILES[:1]
        for M, TN in tiles:
            name = f"codec{tag}_m{M}_n{TN}"
            wb = len(encoded)
            args = "%input:buffer,%weight:buffer,%count:buffer,%output:buffer"
            if public_route:
                launch = f"""  %B=index.constant {wb}:index
  %w=buffer.view %weight[%origin]:buffer -> view<[%B]xi8>
  template.apply<@llm.projection.matrix>(%C,%K,%N,%tag,%B,%count,%input,%w,%output):(index,index,index,index,index,buffer,buffer,view<[%B]xi8>,buffer)
"""
            else:
                launch = """  kernel.launch @llm.projection.prepare_scaled_f16[%C,%M,%K](%C,%M,%K,%origin,%count,%input,%scales,%half):[index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)
  kernel.launch @llm.platform.regular_matmul[%tag,%tile,%TN,%C,%M,%K,%N,%one,%factor,%mode](%tag,%tile,%TN,%C,%M,%K,%N,%one,%factor,%mode,%count,%half,%scales,%weight,%output):[index,index,index,index,index,index,index,index,index,index](index,index,index,index,index,index,index,index,index,index,buffer,buffer,buffer,buffer,buffer)
"""
            out.append(f"""command.def @{name}.actual() launch({args}) {{
  %tag=index.constant {tag}:index
  %M=index.constant {M}:index
  %C=index.constant {logical_capacity or M}:index
  %tile=index.constant {64 if logical_capacity else M}:index
  %TN=index.constant {TN}:index
  %K=index.constant {K}:index
  %N=index.constant {N}:index
  %one=index.constant 1:index
  %factor=index.constant 4:index
  %mode=index.constant {1 if tag==6 else 0}:index
  %origin=index.constant 0:offset
  %hb=index.constant {M*K*2}:offset
  %sb=index.constant {M*8}:offset
  %half=buffer.alloca<global> align(256) %hb:buffer
  %scales=buffer.alloca<global> align(256) %sb:buffer
{launch}  command.return
}}
func.def @{name}.initialize({args}) {{
{copy_fixture_bytes("codec.inputs", "input", M * K * 4)}{copy_fixture_bytes(f"codec{tag}.weights", "weight", wb)}  func.return
}}
func.def @{name}.expected({args}) {{
{write_expected_rows(f"codec{tag}.golden", M, N, logical_capacity or M)}  func.return
}}
""")
            for active in (
                (
                    0,
                    logical_capacity - 1,
                    logical_capacity,
                    logical_capacity + 1,
                    M,
                    M + 1,
                    -1,
                )
                if logical_capacity
                else (0, 1, M - 1, M) if width == 256 or tag == geometry_tag else (0, M)
            ):
                scenario = f"{name}_a{active}"
                out.append(f"""check.scenario @{scenario} {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %input=check.generate.fill value(-777.0):tensor<{M*K}xf32>
    %weight=check.generate.fill value(0):tensor<{wb}xi8>
    %count=check.generate.fill value({active}):tensor<3xi32>
    %owner=check.generate.fill value(-991.0):tensor<{M*N+8}xf32>
    %output=check.tensor.view %owner offset(16):tensor<{M*N+8}xf32>->tensor<{M*N}xf32>
    %head=check.tensor.view %owner offset(0):tensor<{M*N+8}xf32>->tensor<4xf32>
    %tail=check.tensor.view %owner offset({16+M*N*4}):tensor<{M*N+8}xf32>->tensor<4xf32>
{f'    %inactive=check.tensor.view %output offset({active*N*4}):tensor<{M*N}xf32>->tensor<{(M-active)*N}xf32>' if 0<=active<M else ''}
    check.generate<@{name}.initialize>(%input,%weight,%count,%output):(tensor<{M*K}xf32>,tensor<{wb}xi8>,tensor<3xi32>,tensor<{M*N}xf32>)->()
    check.compare<@{name}.actual,@{name}.expected>(%input,%weight,%count,%output):(tensor<{M*K}xf32>,tensor<{wb}xi8>,tensor<3xi32>,tensor<{M*N}xf32>)->() {{
      check.expect.approximate actual(%output) expected(%output) atol(0.0001) rtol(0.0005) nan(same):tensor<{M*N}xf32>,tensor<{M*N}xf32>
      check.expect.bitwise actual(%head) expected(%head):tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail):tensor<4xf32>
{f'      check.expect.bitwise actual(%inactive) expected(%inactive):tensor<{(M-active)*N}xf32>' if 0<=active<M else ''}
      check.expect.bitwise actual(%input) expected(%input):tensor<{M*K}xf32>
      check.expect.bitwise actual(%weight) expected(%weight):tensor<{wb}xi8>
      check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>
    }}
  }}
  check.return
}}
check.benchmark<@{scenario}> @bench_{scenario}
""")
    Path(destination).write_text("".join(out).replace("->", " -> "))


if __name__ == "__main__":
    emit(
        sys.argv[1],
        int(sys.argv[2]) if len(sys.argv) > 2 else 256,
        int(sys.argv[3]) if len(sys.argv) > 3 else 0,
        len(sys.argv) > 4 and sys.argv[4] == "public",
    )
