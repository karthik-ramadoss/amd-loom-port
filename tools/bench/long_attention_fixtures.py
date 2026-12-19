# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Bounded fixtures for production-routed paged attention at long contexts."""

import math
from pathlib import Path
import struct
import sys

from core_suite import LONG_ATTENTION_SHAPES, LONG_ATTENTION_CONTEXTS
from fixture_support import (
    Subject,
    fixture_scenario,
    pack,
    paged_buffers,
    paged_geometry,
    paged_inputs,
)


def fill(role, byte_offset, size, value, kind, *, name=None):
    # buffer.fill accepts dword patterns. Pack the half payload twice.
    pattern = struct.unpack(
        "<i",
        struct.pack("<ee", value, value) if kind == "f16" else struct.pack("<f", value),
    )[0]
    stem = name or f"{role}_{byte_offset}"
    return f"""  %{stem}_origin = index.constant {byte_offset} : offset
  %{stem}_bytes = index.constant {size} : offset
  %{stem}_fill = scalar.constant {pattern} : i32
  buffer.fill %{stem}_fill,%{role}[%{stem}_origin],%{stem}_bytes : i32
"""


def attention_fixture(scenario, name, rows, base, head, qh, kh, rank, ragged):
    end = base + rows
    capacity = end + (23 if ragged else 0)
    pool, pages = paged_geometry(capacity)
    pitch = head * kh
    plane = 2 * pool * pitch
    scale = 1 / math.sqrt(head)
    s = Subject(name, scenario)
    s.constants_of(
        C=rows,
        H=head,
        QH=qh,
        KH=kh,
        M=pitch,
        capacity=capacity,
        pool=pool,
        pages=pages,
        window=0,
        layer=0,
        layers=1,
        cache_bytes=2 * plane,
        key_origin=0,
        value_origin=plane,
        rank=rank,
    )
    s.constants_of("offset", origin=0)
    s.constants_of("f32", scale=scale)
    # Reverse whole pages. The last partial page still addresses its exact tail.
    inputs = paged_inputs(rows, base, range(pages - 1, -1, -1))
    buffers = [*paged_buffers(pages), ("query", "f32", rows * qh * head, 0.0625)]
    # Ragged fixtures use distinct scores and values in each half of the cache.
    # The final published MLA rows form a third group for the scalar oracle.
    cut = (pages // 2) * 64 if ragged else pool
    first_physical = pool - cut
    split_bytes = 2 * first_physical * pitch
    init = ""
    if rank:
        s.template(
            "llm.attention.latent_prefix",
            "C QH H rank capacity pool".split(),
            "origin origin origin scale epoch map query key cache product".split(),
            ["offset"] * 3 + ["f32"] + ["buffer"] * 6,
        )
        buffers += [
            ("key", "f32", rows * head, -0.25),
            ("cache", "f16", pool * head, -0.25),
        ]
        if ragged:
            init += fill("cache", 0, split_bytes, 0.25, "f16")
            init += fill("cache", split_bytes, plane - split_bytes, 0.125, "f16")
    else:
        if head == 256 and rows > 1:
            s.constants_of("offset", stride=2 * pitch, value_plane=plane)
            s.constants.extend(
                (
                    "  %strict = scalar.constant true : i1\n",
                    "  %ungated = scalar.constant false : i1\n",
                )
            )
            s.template(
                "llm.attention.attend_h256",
                "C QH KH capacity window".split(),
                "scale pool stride origin value_plane origin origin origin origin epoch map query cache product strict ungated origin query".split(),
                [
                    "f32",
                    "index",
                    *["offset"] * 7,
                    *["buffer"] * 5,
                    "i1",
                    "i1",
                    "offset",
                    "buffer",
                ],
            )
        elif head == 256:
            s.padded_attention()
            # The padded production caller passes already-scaled Q.
            scale = 1.0
        else:
            s.decoder_attention(head, decode=rows == 1)
        buffers.append(("cache", "i8", 2 * plane, -113))
        if ragged:
            init += fill("cache", 0, split_bytes, 0.25, "f16")
            init += fill("cache", plane, split_bytes, 0.5, "f16")
        init += fill("cache", split_bytes, plane - split_bytes, 0.125, "f16")
        init += fill("cache", plane + split_bytes, plane - split_bytes, -0.25, "f16")
    row_elements = qh * (rank or head)
    size = rows * row_elements
    buffers.append(("product", "f32", size, -123.0))
    expected = {}
    expected_init = init
    if rank and ragged:
        queries = [
            [((column + 3 * head_id) % 17 - 8) / 128 for column in range(head)]
            for head_id in range(qh)
        ]
        fresh = [
            (-0.25, 0.375, -0.125, 0.5)[column // 64 % 4] for column in range(head)
        ]
        inputs["query"] = pack([value for query in queries for value in query] * rows)
        inputs["key"] = pack(fresh * rows)
        first = min(base, cut)
        second = base - first
        scores = [
            (
                math.fsum(query) * scale,
                math.fsum(q * k for q, k in zip(query, fresh)) * scale,
            )
            for query in queries
        ]
        values = []
        for appended in range(1, rows + 1):
            for constant, published in scores:
                a = first * math.exp(0.125 * constant)
                b = second * math.exp(0.25 * constant)
                c = appended * math.exp(published)
                numerator = a * 0.125 + b * 0.25
                values.extend((numerator + c * v) / (a + b + c) for v in fresh[:rank])
        expected["product"] = pack(values)
        # Independent physical page reconstruction of the newly published rows.
        for logical in range(base, end):
            page, offset = divmod(logical, 64)
            physical = (pages - 1 - page) * 64 + offset
            for column in range(0, head, 64):
                expected_init += fill(
                    "cache",
                    (physical * head + column) * 2,
                    min(64, head - column) * 2,
                    fresh[column],
                    "f16",
                    name=f"publish_{logical}_{column}",
                )
    elif ragged:
        factor = head * 0.0625 * scale
        values = []
        for visible in range(base + 1, end + 1):
            first = min(visible, cut)
            second = visible - first
            a = first * math.exp(0.125 * factor)
            b = second * math.exp(0.25 * factor)
            value = (-0.25 * a + 0.5 * b) / (a + b)
            values.extend([value] * row_elements)
        expected["product"] = pack(values)
    else:
        expected_init += fill("product", 0, size * 4, -0.25, "f32")
    return s.emit(
        buffers,
        inputs,
        expected,
        (("product", (0.0007, 0.002)),),
        initializers=init,
        expected_initializers=expected_init,
        unchecked=() if ragged else ("cache",),
    )


def main():
    mode, destination = sys.argv[1:]
    output = Path(destination)
    scenario = fixture_scenario(Path.cwd())

    checks = []
    for family, head, qh, kh, rank in LONG_ATTENTION_SHAPES:
        if mode == "bench":
            for rows in (1, 512):
                for kv in LONG_ATTENTION_CONTEXTS:
                    base = kv - 1 if rows == 1 else kv
                    name = f"{family}_t{rows}_kv{kv}"
                    checks.append(
                        attention_fixture(
                            scenario, name, rows, base, head, qh, kh, rank, False
                        )
                    )
        else:
            for visible in (8191, 16387):
                for rows in (1, 17):
                    name = f"{family}_t{rows}_ragged{visible}"
                    checks.append(
                        attention_fixture(
                            scenario,
                            name,
                            rows,
                            visible - rows,
                            head,
                            qh,
                            kh,
                            rank,
                            True,
                        )
                    )
    if mode == "check":
        # Three query tiles exercise the direct GQA route and its final tile
        # after an unaligned prefix, with page-reversed nonuniform K and V.
        for head in (64, 128):
            checks.append(
                attention_fixture(
                    scenario,
                    f"h{head}g4_t48_ragged8191",
                    48,
                    8143,
                    head,
                    16,
                    4,
                    0,
                    True,
                )
            )
        checks.append(
            attention_fixture(
                scenario, "mla_t17_ragged8191_rank256", 17, 8174, 288, 16, 1, 256, True
            )
        )
        checks.append(
            attention_fixture(
                scenario, "mla_t17_ragged2047_rank192", 17, 2030, 320, 16, 1, 192, True
            )
        )
        checks.append(
            attention_fixture(
                scenario, "mla_t1_ragged_rank257", 1, 8194, 352, 4, 1, 257, True
            )
        )
    declarations = {}
    bodies = []
    for check in checks:
        declaration, body = check.split("\n", 1)
        declarations.setdefault(declaration, None)
        bodies.append(body)
    output.write_text("\n".join(declarations) + "\n" + "".join(bodies))


if __name__ == "__main__":
    main()
