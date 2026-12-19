# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""F64 Q6_K anchors for the cooperative native prefill path."""

from pathlib import Path
import math
import struct
import sys

from preparation_subjects_fixtures import bitwise_equal_kernel, scenario

M, K, N = 512, 4352, 256
blocks = K // 256


def codec_block(column, block):
    low = bytes((i * 29 + i // 5 + column * 17 + block * 3) & 255 for i in range(128))
    high = bytes((i * 17 + i // 7 + column * 3 + block * 11) & 255 for i in range(64))
    scales = tuple(((i * 5 + column * 7 + block) % 19) - 9 for i in range(16))
    power = ((column + block) % 3) + 8
    return low, high, scales, power


def dequant(data, offset):
    low, high, scales, power = data
    half, within_half = divmod(offset, 128)
    quarter, i = divmod(within_half, 32)
    lo = (low[64 * half + 32 * (quarter % 2) + i] >> (4 * (quarter // 2))) & 15
    hi = (high[32 * half + i] >> (2 * quarter)) & 3
    scale = scales[offset // 16]
    return math.ldexp((lo + 16 * hi - 32) * scale, -power)


def inputs(phase):
    coordinates = (
        0,
        1,
        15,
        16,
        17,
        31,
        32,
        39,
        47,
        48,
        63,
        64,
        95,
        127,
        128,
        159,
        160,
        191,
        223,
        255,
    )
    return [
        (256 * block + i, math.ldexp(((i * 3 + block + phase) % 17) - 8, -3))
        for block in range(blocks)
        for i in coordinates
    ]


all_weights = [
    [codec_block(column, block) for block in range(blocks)] for column in range(N)
]
weight_bytes = b"".join(
    low
    + high
    + struct.pack("<16b", *scale)
    + struct.pack("<e", math.ldexp(1.0, -power))
    for column in all_weights
    for low, high, scale, power in column
)
phases = [inputs(i) for i in range(4)]
dense_rows = []
for terms in phases:
    dense = [0.0] * K
    for offset, value in terms:
        dense[offset] = value
    dense_rows.append(struct.pack(f"<{K}e", *dense))
expected_rows = [
    [
        math.fsum(
            activation * dequant(column[i // 256], i % 256) for i, activation in terms
        )
        for column in all_weights
    ]
    for terms in phases
]


# The first M256 tile has a dead half and a live half. The second is
# entirely dead and must preserve poisoned output, just like the donor.
def live(row):
    return 128 <= row < 256


src = b"".join(dense_rows[r % 4] if live(r) else bytes(2 * K) for r in range(M))
factors = [0.5, 1.0, 2.0, 4.0]
scales = b"".join(
    struct.pack("<2f", 1.0 / factors[r % 4], factors[r % 4]) if live(r) else bytes(8)
    for r in range(M)
)
expected_rows = [
    (
        [value * factors[r % 4] for value in expected_rows[r % 4]]
        if live(r)
        else [0.0 if r < 256 else -991.0] * N
    )
    for r in range(M)
]
expected = struct.pack(f"<{M*N}f", *(value for row in expected_rows for value in row))


cooperative = "llm.platform.q6k_cooperative_m128"
donor = "llm.platform.q6k_donor_m256"
equal = "q6k_cooperative_panel.equal"
name = "q6k_cooperative_panel"

# WMMA can round differently than an F64 sum. Check all output bytes
# against the legacy donor as a separate witness, in addition to the F64
# anchor and the guarded output allocations.
contents = scenario(
    name,
    [
        ("input", "f16", M * K, -33.0),
        ("scales", "f32", 2 * M, -77.0),
        ("weight", "i8", len(weight_bytes), 97),
        ("product", "f32", M * N, -991.0),
        ("legacy", "f32", M * N, -991.0),
        ("flags", "i32", 256, -1),
    ],
    {"input": src, "scales": scales, "weight": weight_bytes},
    {"product": expected, "flags": struct.pack("<256i", *([1] * 256))},
    f"""  %rows = index.constant {M} : index
  %k = index.constant {K} : index
  %n = index.constant {N} : index
  %bytes = index.constant {4 * M * N} : index
  kernel.launch @{cooperative}[%rows,%n](%rows,%k,%n,%input,%scales,%weight,%product) : [index,index](index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @{donor}[%rows,%n](%rows,%k,%n,%input,%scales,%weight,%legacy) : [index,index](index,index,index,buffer,buffer,buffer,buffer)
  kernel.launch @{equal}[%bytes](%bytes,%product,%legacy,%flags) : [index](index,buffer,buffer,buffer)
""",
    approximate=("product",),
    unchecked=("legacy",),
    tolerances={"product": (2e-6, 2e-6)},
)
declarations = "".join(
    f"kernel.decl @{kernel}(%rows:index,%n:index) launch(%rows_arg:index,%k_arg:index,%n_arg:index,%x:buffer,%scales:buffer,%w:buffer,%y:buffer)\n"
    for kernel in (cooperative, donor)
)
Path(sys.argv[1]).write_text(declarations + bitwise_equal_kernel(equal) + contents)
