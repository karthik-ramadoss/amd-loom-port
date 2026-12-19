# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Build attention-only NPY inputs and F64 goldens in a caller-owned directory.

Run with the output directory as the sole argument. Link fixture.loom with the
QSA provider configured for 96 tokens, 4096 context positions and 16 Q heads.
"""

from array import array
from functools import lru_cache
from math import exp, gcd
from pathlib import Path
from struct import Struct, pack
import sys

root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
T, C, H, D = 96, 4096, 16, 256


@lru_cache(None)
def bf16(value):
    (bits,) = Struct("<I").unpack(pack("<f", value))
    bits += 0x7FFF + ((bits >> 16) & 1)
    return bits >> 16


def npy(path, desc, data):
    header = repr({"descr": desc, "fortran_order": False, "shape": (len(data),)}) + "\n"
    header = header[:-1] + " " * ((64 - (10 + len(header)) % 64) % 64) + "\n"
    path.write_bytes(
        b"\x93NUMPY\x01\x00"
        + pack("<H", len(header))
        + header.encode()
        + data.tobytes()
    )


def key(row, head, pos):
    return ((pos * 13 + head * 3 + row) % 29 - 14) / 16


def value(row, head, pos):
    return 1 + ((pos * 17 + head * 5 + row * 2) % 31) / 32


scenarios = [
    ("short", [(0, 2051, 8)]),
    ("long", [(0, 2045, 96)]),
    ("staggered", [(0, 3585, 96)]),
    ("stream_aligned", [(0, 3585, 96)]),
    ("mixed", [(0, 3019, 35), (1, 2102, 33), (2, 126, 25)]),
]
decl = """kernel.decl @qwen4exp_qsa_attention_partial(%count: index) launch(%ko: offset, %vo: offset, %epoch: buffer, %mapping: buffer, %rows: buffer, %query: buffer, %gate: buffer, %state: buffer, %selected: buffer, %partial: buffer)
kernel.decl @qwen4exp_qsa_attention_merge(%count: index) launch(%epoch: buffer, %gate: buffer, %partial: buffer, %output: buffer)
func.def @cohort.noop(%epoch: buffer, %mapping: buffer, %rows: buffer, %queries: buffer, %gate: buffer, %arena: buffer, %selected: buffer, %partial: buffer, %output: buffer) { func.return }
command.def public @cohort.attention() launch(%epoch: buffer, %mapping: buffer, %rows: buffer, %queries: buffer, %gate: buffer, %arena: buffer, %selected: buffer, %partial: buffer, %output: buffer) {
  %T = index.constant 96 : index
  %ko = index.constant 0 : offset
  %vo = index.constant 2048 : offset
  kernel.launch @qwen4exp_qsa_attention_partial[%T](%ko, %vo, %epoch, %mapping, %rows, %queries, %gate, %arena, %selected, %partial) : [index](offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @qwen4exp_qsa_attention_merge[%T](%epoch, %gate, %partial, %output) : [index](buffer, buffer, buffer, buffer)
  command.return
}
"""
for name, spans in scenarios:
    out = root / name
    out.mkdir(exist_ok=True)
    inputs = {}
    arena = array("H", [0]) * (len(spans) * C * 1024)
    mapping = array("i", [-1, 0, 0, 0]) + array("i", [0]) * (4 * T)
    rows = array("q", [0]) * (len(spans) * 5)
    queries = array("H", [0]) * (T * H * D)
    selected = array("i", [-1]) * (T * 512)
    golden = array("H", [0x7FC0]) * (T * H * D)
    token = 0
    for row, base, count in spans:
        rows[row * 5 + 2] = row * C * 2048
        begin = token
        for pos in range(C):
            for kh in range(2):
                o = row * C * 1024 + pos // 4 * 4096 + kh * 2048
                arena[o + (pos % 4) * 16] = bf16(key(row, kh, pos))
                for d in range(D):
                    # Powers of two preserve the per-channel value pattern in BF16.
                    arena[o + 1024 + d * 4 + pos % 4] = bf16(
                        value(row, kh, pos) * (2 ** (-(d % 3)))
                    )
        for pos in range(base, base + count):
            mapping[4 + 4 * token : 8 + 4 * token] = array("i", [pos, row, begin, 0])
            complete, tail = divmod(pos + 1, 4)
            ids = list(range(complete))
            if name in ("staggered", "stream_aligned"):
                # One rank of shift crosses the wave stream boundary. Both
                # fixtures overlap physically, but only the aligned fixture
                # can share loads across different ranks in the same wave.
                stride = 128 if name == "stream_aligned" else 127
                first = (token % 4) * stride
                ids = list(range(first, first + 512))
                assert ids[-1] < complete
            elif complete > 512:
                # Dense-ish with shifting exclusions across neighbors, so
                # matching at the same selected rank alone cannot cover all overlap.
                step = next(n for n in (7, 11, 13, 17, 1) if gcd(n, complete) == 1)
                excluded = {
                    (3 + j * step + (token % 4) * 3) % complete
                    for j in range(complete - 512)
                }
                ids = [i for i in ids if i not in excluded]
            assert len(ids) == min(512, complete)
            selected[token * 512 : token * 512 + len(ids)] = array("i", ids)
            visible = [4 * i + j for i in ids for j in range(4)] + list(
                range(complete * 4, complete * 4 + tail)
            )
            for head in range(H):
                q = 4 * (1 + (token + head) % 4)
                kh = head // (H // 2)
                o = (token * H + head) * D
                queries[o] = bf16(q)
                weights = [exp(q * key(row, kh, p) / 16) for p in visible]
                average = sum(
                    w * value(row, kh, p) for w, p in zip(weights, visible)
                ) / sum(weights)
                for d in range(D):
                    golden[o + d] = bf16(average * 2 ** (-(d % 3) - 1))
            token += 1
    if name in ("staggered", "stream_aligned"):
        # The union loop can share a panel only within a rank residue modulo
        # 64. Compare against a physical-only union to distinguish the paths.
        for start in range(0, token, 4):
            cohort = [
                selected[row * 512 : (row + 1) * 512] for row in range(start, start + 4)
            ]
            physical = {panel for member in cohort for panel in member}
            streams = {
                (rank % 64, panel)
                for member in cohort
                for rank, panel in enumerate(member)
            }
            expected = 896 if name == "stream_aligned" else 2048
            assert len(physical) < sum(map(len, cohort))
            assert all(len(set(panels)) == len(cohort) for panels in zip(*cohort))
            assert len(streams) == expected
    for sym, desc, dtype, data in [
        ("epoch", "<i4", "i32", array("i", [token, len(spans), 0])),
        ("mapping", "<i4", "i32", mapping),
        ("rows", "<i8", "i64", rows),
        ("queries", "<i2", "i16", queries),
        ("arena", "<i2", "i16", arena),
        ("selected", "<i4", "i32", selected),
        ("gold", "<i2", "i16", golden),
    ]:
        path = out / (sym + ".npy")
        npy(path, desc, data)
        inputs[sym] = (
            f"tensor<{len(data)}x{dtype}>",
            f'check.file.read.npy path("{path}")',
        )
    inputs["gate"] = (f"tensor<{T*H*512}xi16>", "check.generate.fill value(0)")
    inputs["partial"] = (f"tensor<{T*H*8*258}xf32>", "check.generate.fill value(-99.0)")
    inputs["output"] = (f"tensor<{T*H*D}xi16>", "check.generate.fill value(32704)")
    syms = "epoch mapping rows queries gate arena selected partial output".split()
    init = "".join(
        f"    %{sym} = {create} : {ty}\n" for sym, (ty, create) in inputs.items()
    )
    args = ", ".join(f"%{sym}" for sym in syms)
    types = ", ".join(inputs[sym][0] for sym in syms)
    decl += f"""
check.scenario @cohort.{name} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{init}    check.compare<@cohort.attention, @cohort.noop>({args}) : ({types}) -> () {{
      check.expect.bitwise actual(%output) expected(%gold) : {inputs["output"][0]}
    }}
  }}
  check.return
}}
check.benchmark<@cohort.{name}> @cohort.bench_{name}
"""
(root / "fixture.loom").write_text(decl)
