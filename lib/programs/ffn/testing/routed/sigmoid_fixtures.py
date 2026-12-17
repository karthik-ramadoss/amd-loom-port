#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent sigmoid scalar/projection references, frozen before execution.

Uses the maintained scenario/rodata emitter and public production helper seams.
Usage: sigmoid_fixtures.py HELPERS REAL_HELPERS OUTPUT POLICY MODE CAPACITY
"""

import importlib.util
import math
import struct
import sys
from pathlib import Path

PROFILES = {
    "lfm": (64, 4, True, 1.0),
    "lfm32": (32, 4, True, 1.0),
    "flint": (256, 6, False, 1.0),
    "laguna": (256, 8, True, 2.5),
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def packed(values, typ="f"):
    return struct.pack("<" + typ * len(values), *values)


def reference(h, logits, bias, topk, scale):
    assert all(-4 <= z <= 4 for z in logits)
    assert all(-1 <= b <= 1 for b in bias)
    probabilities = [h.F(1 / (1 + math.exp(-z))) for z in logits]
    scores = [h.F(p + b) for p, b in zip(probabilities, bias)]
    ordered = sorted(range(len(logits)), key=lambda e: (-scores[e], e))
    ids = ordered[:topk]
    total = 0.0
    for e in ids:
        total = h.F(total + probabilities[e])
    weights = [h.F(h.F(probabilities[e] / max(total, 2**-14)) * scale) for e in ids]
    return probabilities, scores, ordered, weights


def outward(h, value, high):
    result = h.F(value)
    if (high and result < value) or (not high and result > value):
        bits = struct.unpack("<I", packed([result]))[0]
        bits += 1 if (result >= 0) == high else -1
        result = struct.unpack("<f", struct.pack("<I", bits))[0]
    return result


def intervals(h, logits, probabilities, ids, scale):
    delta = [((1e-4 + 5e-4 * abs(z)) / 4 + 1.2e-4 + 2**-22) for z in logits]
    low = [max(0, p - b) for p, b in zip(probabilities, delta)]
    high = [min(1, p + b) for p, b in zip(probabilities, delta)]
    slo = math.fsum(low[e] for e in ids)
    shi = math.fsum(high[e] for e in ids)
    pb = [
        v
        for p, b in zip(probabilities, delta)
        for v in (outward(h, p - b, False), outward(h, p + b, True))
    ]
    wb = [
        v
        for e in ids
        for v in (
            outward(h, scale * low[e] / max(shi, 2**-14) - scale * 2**-20, False),
            outward(h, scale * high[e] / max(slo, 2**-14) + scale * 2**-20, True),
        )
    ]
    return pb, wb


def emit(h, raw, destination, policy, mode, capacity, actual=None, encoded_bf16=False):
    X, T, biased, scale = PROFILES[policy]
    assert not encoded_bf16 or (policy == "flint" and mode == "projected")
    C = capacity
    assert 1 <= C <= 512 and mode in ("fixed", "projected")

    class Emit(h.Emit):
        def add(self, text):
            # Composed probabilities/weights have independent per-element
            # propagated intervals. Preserve guards and exact inactive rows.
            if (
                mode == "projected"
                and "check.expect.approximate" in text
                and any(
                    "actual(%" + key + ")" in text
                    for key in ("probabilities", "weights", "scores")
                )
            ):
                return
            super().add(text)

    out = Emit(experts=X)
    out.add(
        "kernel.decl @routed.fixed_sigmoid(%C:index,%X:index,%T:index,%B:index) launch(%C:index,%X:index,%T:index,%B:index,%scale:f32,%count:buffer,%logits:buffer,%bias:buffer,%ids:buffer,%weights:buffer,%probabilities:buffer,%scores:buffer)"
    )
    out.add(
        "kernel.decl @routed.projected_scores(%C:index,%X:index,%B:index) launch(%C:index,%X:index,%B:index,%count:buffer,%input:buffer,%router:buffer,%bias:buffer,%logits:buffer,%probabilities:buffer,%scores:buffer)"
    )
    out.add(
        "kernel.decl @routed.within_intervals(%N:index) launch(%N:index,%actual:buffer,%bounds:buffer,%flags:buffer)"
    )
    entry = {
        "lfm": "sigmoid_bias_top4",
        "lfm32": "sigmoid_bias_top4",
        "flint": "sigmoid_top6",
        "laguna": "sigmoid_bias_top8",
    }[policy]
    biasdecl = ",%bias:view<[%X]xf32>" if biased else ""
    out.add(
        f"template.decl @llm.routing.{entry}(%C:index,%D:index,%X:index,%T:index,%count:view<3xi32>,%input:view<[%C]x[%D]xf32>,%router:view<[%X]x[%D]xf32>{biasdecl},%ids:view<[%C]x[%T]xi32>,%weights:view<[%C]x[%T]xf32>)"
    )
    if encoded_bf16:
        out.add(
            "template.decl @llm.routing.sigmoid_top6_encoded(%C:index,%D:index,%X:index,%T:index,%tag:index,%bytes:index,%count:view<3xi32>,%input:view<[%C]x[%D]xf32>,%router:view<[%bytes]xi8>,%ids:view<[%C]x[%T]xi32>,%weights:view<[%C]x[%T]xf32>)"
        )
        out.add(
            "kernel.decl @llm.projection.bf16_rows_kernel(%rows:index) launch(%K:index,%N:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%weight:buffer,%output:buffer)"
        )
    args = [
        "x",
        "router",
        "bias",
        "count",
        "ids",
        "weights",
        "logits",
        "probabilities",
        "scores",
    ]
    if encoded_bf16:
        args += ["encoded_router", "encoded_logits"]
    if mode == "projected":
        args += [
            "probability_bounds",
            "weight_bounds",
            "probability_flags",
            "weight_flags",
        ]
    counts = (
        (C,) if C == 512 else tuple(dict.fromkeys((-1, 0, max(1, C // 2), C, C + 1)))
    )
    for A in counts:
        for pattern in ((1,) if C == 512 or actual else (0, 1, 2)):
            name = f"sigmoid_{policy}_{mode}_c{C}_a{A if A >= 0 else 'negative'}_p{pattern}"
            b = [0.0] * X
            if biased and pattern == 2:
                b[-1], b[-2] = h.F(0.99), h.F(-0.75)
            if actual:
                b = actual["bias"]
            logits, probabilities, scores, ids, weights = [], [], [], [], []
            pb, wb, router_chunks, input_chunks = [], [], [], []
            matrix = [[0.0] * 3 for _ in range(X)]
            if mode == "projected":
                for group in range(3):
                    for e in range(X):
                        rank = (e - group * (T + 3)) % X
                        matrix[e][group] = h.F(3.5 - 0.4 * rank) if rank <= T else -3.5
                if encoded_bf16:
                    matrix = [
                        [
                            struct.unpack(
                                "<f",
                                struct.pack(
                                    "<I",
                                    struct.unpack("<I", packed([v]))[0] & 0xFFFF0000,
                                ),
                            )[0]
                            for v in row
                        ]
                        for row in matrix
                    ]
                router_chunks = [
                    (4 * 2048 * e, packed(row)) for e, row in enumerate(matrix)
                ]
            if actual:
                router_chunks = [(0, actual["router_bytes"])]
            for row in range(C):
                shift = row % 3 * (T + 3)
                if mode == "fixed":
                    z = [
                        (
                            0.0
                            if pattern == 0
                            else (
                                h.F(2.5 - 0.3 * ((e - shift) % X))
                                if (e - shift) % X <= T
                                else -3.5
                            )
                        )
                        for e in range(X)
                    ]
                else:
                    factor = (1.0, 0.875, 1.125)[row % 3]
                    # Keep the exact independent structured domain [-4,4].
                    z = [
                        0.0 if pattern == 0 else h.F(matrix[e][row % 3] * factor)
                        for e in range(X)
                    ]
                    input_chunks.append(
                        (
                            4 * (row * 2048 + row % 3),
                            packed([0.0 if pattern == 0 else factor]),
                        )
                    )
                if actual:
                    z = actual["logits"][row]
                    input_chunks[-1] = (row * 2048 * 4, packed(actual["input"][row]))
                p, s, ordered, w = reference(h, z, b, T, scale)
                if mode == "projected" and pattern:
                    assert all(
                        s[ordered[i]] - s[ordered[i + 1]] >= 0.002 for i in range(T)
                    ), (policy, row, s, ordered)
                active = 0 <= row < A <= C
                logits += z if mode == "fixed" or active else [0.0] * X
                probabilities += p if active else [0.0] * X
                scores += s if active else [0.0] * X
                ids += ordered[:T] if active else [0] * T
                weights += w if active else [0.0] * T
                if mode == "projected":
                    pbi, wbi = intervals(h, z, p, ordered[:T], scale)
                    pb += pbi if active else [0.0] * (2 * X)
                    wb += wbi if active else [0.0] * (2 * T)
            # All initialization and expectations are independently authored
            # rodata. No GPU result feeds a reference or interval.
            init = {"bias": [(0, packed(b))]}
            if mode == "fixed":
                init["x"] = [(0, packed(logits))]
            else:
                init.update(
                    x=input_chunks,
                    router=router_chunks,
                    probability_bounds=[(0, packed(pb))],
                    weight_bounds=[(0, packed(wb))],
                )
            if encoded_bf16:
                # Exact BF16 truncation is admitted only for already-representable
                # logical coefficients; actual callers supply widened BF16 rows.
                encoded_chunks = []
                for offset, data in router_chunks:
                    words = struct.unpack("<" + "I" * (len(data) // 4), data)
                    assert all(word & 0xFFFF == 0 for word in words)
                    encoded_chunks.append(
                        (
                            offset // 2,
                            struct.pack(
                                "<" + "H" * len(words), *(word >> 16 for word in words)
                            ),
                        )
                    )
                init["encoded_router"] = encoded_chunks
            expected = {
                "ids": packed(ids, "i"),
                "weights": packed(weights),
                "logits": packed(logits if mode == "projected" else [0.0] * (C * X)),
                "probabilities": packed(probabilities),
                "scores": packed(scores),
            }
            if encoded_bf16:
                expected["encoded_logits"] = packed(logits)
            if mode == "fixed":
                expected.pop("logits")
            else:
                expected.update(
                    probability_flags=packed([1] * (C * X), "i"),
                    weight_flags=packed([1] * (C * T), "i"),
                )
            for key, chunks in init.items():
                raw.blob_initializer(out, name + ".init_" + key, chunks)
            for key, data in expected.items():
                raw.blob_initializer(out, name + ".expected_" + key, [(0, data)])
            out.func(name + ".init", args)
            for key in init:
                out.add(f"  func.call @{name}.init_{key}(%{key}) : (buffer)")
            h.count_init(out, A)
            out.end()
            out.func(name + ".expected", args)
            for key in expected:
                out.add(f"  func.call @{name}.expected_{key}(%{key}) : (buffer)")
            out.end()
            prefix = f"  %C = index.constant {C} : index\n  %X = index.constant {X} : index\n  %T = index.constant {T} : index\n  %B = index.constant {int(biased)} : index\n  %scale = scalar.constant {scale} : f32\n"
            if mode == "fixed":
                body = (
                    prefix
                    + "  kernel.launch @routed.fixed_sigmoid[%C,%X,%T,%B](%C,%X,%T,%B,%scale,%count,%x,%bias,%ids,%weights,%probabilities,%scores) : [index,index,index,index](index,index,index,index,f32,buffer,buffer,buffer,buffer,buffer,buffer,buffer)"
                )
            else:
                entry = {
                    "lfm": "sigmoid_bias_top4",
                    "lfm32": "sigmoid_bias_top4",
                    "flint": "sigmoid_top6",
                    "laguna": "sigmoid_bias_top8",
                }[policy]
                biasargs = ",%bv" if biased else ""
                biastype = ",view<[%X]xf32>" if biased else ""
                body = (
                    prefix
                    + f"""  %D = index.constant 2048 : index
  %origin = index.constant 0 : offset
  %cv = buffer.view %count[%origin] : buffer -> view<3xi32>
  %xv = buffer.view %x[%origin] : buffer -> view<[%C]x[%D]xf32>
  %rv = buffer.view %router[%origin] : buffer -> view<[%X]x[%D]xf32>
  %bv = buffer.view %bias[%origin] : buffer -> view<[%X]xf32>
  %iv = buffer.view %ids[%origin] : buffer -> view<[%C]x[%T]xi32>
  %wv = buffer.view %weights[%origin] : buffer -> view<[%C]x[%T]xf32>
  template.apply<@llm.routing.{entry}>(%C,%D,%X,%T,%cv,%xv,%rv{biasargs},%iv,%wv) : (index,index,index,index,view<3xi32>,view<[%C]x[%D]xf32>,view<[%X]x[%D]xf32>{biastype},view<[%C]x[%T]xi32>,view<[%C]x[%T]xf32>)
  kernel.launch @routed.projected_scores[%C,%X,%B](%C,%X,%B,%count,%x,%router,%bias,%logits,%probabilities,%scores) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer,buffer,buffer,buffer)
  %NP = index.constant {C*X} : index
  %NW = index.constant {C*T} : index
  kernel.launch @routed.within_intervals[%NP](%NP,%probabilities,%probability_bounds,%probability_flags) : [index](index,buffer,buffer,buffer)
  kernel.launch @routed.within_intervals[%NW](%NW,%weights,%weight_bounds,%weight_flags) : [index](index,buffer,buffer,buffer)"""
                )
            if encoded_bf16:
                old = f"  template.apply<@llm.routing.{entry}>(%C,%D,%X,%T,%cv,%xv,%rv{biasargs},%iv,%wv) : (index,index,index,index,view<3xi32>,view<[%C]x[%D]xf32>,view<[%X]x[%D]xf32>{biastype},view<[%C]x[%T]xi32>,view<[%C]x[%T]xf32>)"
                new = """  %tag = index.constant 30 : index
  %bytes = index.constant 1048576 : index
  %erv = buffer.view %encoded_router[%origin] : buffer -> view<[%bytes]xi8>
  template.apply<@llm.routing.sigmoid_top6_encoded>(%C,%D,%X,%T,%tag,%bytes,%cv,%xv,%erv,%iv,%wv) : (index,index,index,index,index,index,view<3xi32>,view<[%C]x[%D]xf32>,view<[%bytes]xi8>,view<[%C]x[%T]xi32>,view<[%C]x[%T]xf32>)
  %dynamic = scalar.constant -1 : i32
  kernel.launch @llm.projection.bf16_rows_kernel[%C](%D,%X,%dynamic,%origin,%count,%x,%encoded_router,%encoded_logits) : [index](index,index,i32,offset,buffer,buffer,buffer,buffer)"""
                assert old in body
                body = body.replace(old, new)
            out.command(name + ".actual", args, body)
            tensors = [
                ("x", C * (X if mode == "fixed" else 2048), "f32", "0.0"),
                ("router", X * 2048, "f32", "0.0"),
                ("bias", X, "f32", "0.0"),
                ("count", 3, "i32", 99),
                ("ids", C * T, "i32", 123),
                ("weights", C * T, "f32", "99.0"),
                ("logits", C * X, "f32", "0.0"),
                ("probabilities", C * X, "f32", "99.0"),
                ("scores", C * X, "f32", "99.0"),
            ]
            if encoded_bf16:
                tensors += [
                    ("encoded_router", X * 2048 // 2, "f32", "0.0"),
                    ("encoded_logits", C * X, "f32", "0.0"),
                ]
            outputs = ["ids", "weights", "probabilities", "scores"]
            if mode == "projected":
                tensors += [
                    ("probability_bounds", 2 * C * X, "f32", "0.0"),
                    ("weight_bounds", 2 * C * T, "f32", "0.0"),
                    ("probability_flags", C * X, "i32", 99),
                    ("weight_flags", C * T, "i32", 99),
                ]
                outputs += ["logits", "probability_flags", "weight_flags"]
            out.scenario(
                name,
                tensors,
                [key for key, _, _, _ in tensors],
                approx=(
                    {
                        "weights": (2e-5, 1e-4),
                        "probabilities": (2e-5, 1e-4),
                        "scores": (2e-5, 1e-4),
                        "logits": (1e-4, 5e-4),
                        **({"encoded_logits": (1e-4, 5e-4)} if encoded_bf16 else {}),
                    }
                    if mode == "projected"
                    else {
                        "weights": (2e-5, 1e-4),
                        "probabilities": (2e-5, 1e-4),
                        "scores": (2e-5, 1e-4),
                    }
                ),
                repeat=3 if C == 17 else 1,
            )
            if mode == "fixed" and C in (1, 17) and A == C and pattern == 1:
                h.benchmark_aliases(out, name, f"sigmoid_observed_{policy}_c{C}")
    if policy == "laguna" and mode == "fixed" and C == 17:
        out.lines.extend(extreme_padded_router(h).lines[1:])
    Path(destination).write_text("".join(out.lines))


def extreme_padded_router(h):
    experts, topk, rows, active, width = 64, 6, 3, 2, 2048
    out = h.Emit(experts=experts, model_width=width, fanout=topk)
    name = "laguna_lowest_finite_correction_padding"
    args = ["x", "router", "count", "bias", "ids", "weights"]
    out.func(name + ".init", args)
    h.count_init(out, active)
    out.view("bias", experts)
    for e in range(experts):
        out.put("bias", e, -3.4028234663852886e38, experts)
    out.end()
    out.command(
        name + ".actual",
        args,
        f"""  %C = index.constant {rows} : index
  %origin = index.constant 0 : offset
  %cv = buffer.view %count[%origin] : buffer -> view<3xi32>
  %xv = buffer.view %x[%origin] : buffer -> view<[%C]x[%profile_D]xf32>
  %rv = buffer.view %router[%origin] : buffer -> view<[%profile_X]x[%profile_D]xf32>
  %bv = buffer.view %bias[%origin] : buffer -> view<[%profile_X]xf32>
  %iv = buffer.view %ids[%origin] : buffer -> view<[%C]x[%profile_T]xi32>
  %wv = buffer.view %weights[%origin] : buffer -> view<[%C]x[%profile_T]xf32>
  template.apply<@llm.routing.sigmoid_bias_top8>(%C,%profile_D,%profile_X,%profile_T,%cv,%xv,%rv,%bv,%iv,%wv) : (index,index,index,index,view<3xi32>,view<[%C]x[%profile_D]xf32>,view<[%profile_X]x[%profile_D]xf32>,view<[%profile_X]xf32>,view<[%C]x[%profile_T]xi32>,view<[%C]x[%profile_T]xf32>)""",
    )
    out.func(name + ".expected", args)
    out.zero("ids", rows * topk, "i32")
    out.zero("weights", rows * topk, "f32")
    for row in range(active):
        for slot in range(topk):
            i = row * topk + slot
            out.put("ids", i, slot, rows * topk, "i32")
            out.put("weights", i, 2.5 / topk, rows * topk)
    out.end()
    out.scenario(
        name,
        [
            ("x", rows * width, "f32", "0.0"),
            ("router", experts * width, "f32", "0.0"),
            ("count", 3, "i32", 99),
            ("bias", experts, "f32", "0.0"),
            ("ids", rows * topk, "i32", 123),
            ("weights", rows * topk, "f32", "99.0"),
        ],
        ["ids", "weights"],
        approx={"weights": (2e-5, 1e-4)},
    )
    return out


def emit_clamp(h, destination):
    out = h.Emit()
    name = "sigmoid_clamp"
    args = ["values", "weights"]
    out.add(
        "kernel.decl @routed.selected_clamp() launch(%values:buffer,%weights:buffer)"
    )
    rows = [(0.0, 0.0), (2**-16, 2**-15), (2**-15, 2**-14), (2**-14, 2**-13)]
    out.func(name + ".init", args)
    out.view("values", 24)
    for si, scale in enumerate((1.0, 2.5)):
        for i, (p, total) in enumerate(rows):
            for j, value in enumerate((p, total, scale)):
                out.put("values", (si * 4 + i) * 3 + j, value, 24)
    out.end()
    out.command(
        name + ".actual",
        args,
        "  kernel.launch @routed.selected_clamp[](%values,%weights) : [](buffer,buffer)",
    )
    out.func(name + ".expected", args)
    out.view("weights", 8)
    for si, scale in enumerate((1.0, 2.5)):
        for i, (p, total) in enumerate(rows):
            out.put("weights", si * 4 + i, h.F(h.F(p / max(total, 2**-14)) * scale), 8)
    out.end()
    out.scenario(
        name, [("values", 24, "f32", "99.0"), ("weights", 8, "f32", "99.0")], args
    )
    Path(destination).write_text("".join(out.lines))


def main():
    helper, real, destination, policy, mode, capacity = sys.argv[1:]
    h = load(helper, "routing_helpers")
    if mode == "clamp":
        emit_clamp(h, destination)
    else:
        emit(
            h,
            load(real, "routing_rodata"),
            destination,
            policy,
            "projected" if mode == "projected_bf16" else mode,
            int(capacity),
            encoded_bf16=mode == "projected_bf16",
        )


if __name__ == "__main__":
    main()
