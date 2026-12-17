#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Windowed H256 anchors from logical cache rows, never device observations."""

import json
import math
from pathlib import Path
import struct
import sys

import reference as ref


def pack(values, kind="f"):
    return struct.pack("<" + kind * len(values), *values)


def fixture(
    scenario,
    bank,
    profile,
    C,
    count,
    base,
    kind,
    paged,
    route="selected",
    *,
    scale=1.0,
    window_override=None,
    strict_count=True,
    head_gate=False,
    geometry=None,
    capacity_override=None,
):
    scaled = route.startswith("scaled")
    H, capacity = 256, 2112 if capacity_override is None else capacity_override
    QH, KH, M, window = (
        (16, 8, 2048, 1024) if profile == "primary" else (8, 2, 1024, 512)
    )
    if geometry is not None:
        QH, KH, M, window = geometry
    if window_override is not None:
        window = window_override
    physical = capacity + 128 if paged else capacity
    live = (
        min(count, C, capacity - base)
        if 0 <= count and (count <= C or not strict_count) and 0 <= base < capacity
        else 0
    )
    cutoff = max(0, base + 1 - window) if live and window else 0
    end = base + live - 1
    pages = capacity // 64
    mapping = [(p * 3 + 1) % (physical // 64) if paged else p for p in range(pages)]
    if paged and live:
        mapping = [
            v if p * 64 <= end and (p + 1) * 64 > cutoff else -1
            for p, v in enumerate(mapping)
        ]
    name = f"{route}_h256_{profile}_c{C}_n{count}_b{base}_{kind}_p{int(paged)}".replace(
        "-", "m"
    )
    ko, vo = 64, 64 + physical * M * 2
    cache_bytes = vo + physical * M * 2 + 64
    tiled = route in ("tiled", "scaled") or (
        route in ("selected", "scaled_selected") and C > 16 and count > 16
    )
    keys = [
        [ref.f16(((i % 128 * 3 + p) % 9 - 4) / 64) for i in range(H)] for p in range(9)
    ]
    values = [
        [ref.f16(((d % 11 * 7 + p) % 17 - 8) / 16) for d in range(H)] for p in range(17)
    ]
    if kind == "edge":
        values = [[0.0] * H, [ref.f16(((d % 11 * 7) % 17 - 8) / 8) for d in range(H)]]
    if kind == "tail":
        keys = [[0.0] * H for _ in range(2)]
        # Preserve a final scaled logit of -32, including nonunit scale.
        tail_width = round(2 / scale)
        assert 0 < tail_width <= H and tail_width % 2 == 0
        tail_dims = [
            i + part * 128 for part in range(2) for i in range(tail_width // 2)
        ]
        for d in tail_dims:
            keys[1][d] = -2.0
        values = [[0.0] * H, [1.0] * H]

    def key_phase(t, h):
        return int(t == 0) if kind == "tail" else (t * 5 + h) % 9

    def value_phase(t, h):
        if kind == "tail":
            return int(t == 0)
        if kind == "edge":
            return int(cutoff <= t < cutoff + 31)
        return (t * 3 + h) % 17

    query, gold, budgets, logits_cache = [], [], [], {}
    mask_witness = aligned_witness = False
    policy_drift_checks = []
    for row in range(C):
        for head in range(QH):
            phase = (row + head) % 7
            q = [ref.f32(((i * 7 + phase) % 9 - 4) * 0.1) for i in range(H)]
            if kind == "cancel":
                q = [
                    ref.f32(
                        ((i % 128 * 7 + phase) % 9 - 4) * 0.125 * (1 if i < 128 else -1)
                    )
                    for i in range(H)
                ]
            if kind == "tail":
                q = [0.0] * H
                for d in tail_dims:
                    q[d] = 8.0
            query.extend(q if row < live else [math.nan] * H)
            if row >= live:
                gold.extend([0.0] * H)
                continue
            kh = head // (QH // KH)
            first, last = (
                max(0, base + row + 1 - window) if window else 0
            ), base + row + 1
            key_ids = [key_phase(t, kh) for t in range(first, last)]
            value_ids = [value_phase(t, kh) for t in range(first, last)]
            cache_key = (tuple(q), tiled)
            if cache_key not in logits_cache:
                operands = list(map(ref.f16, q)) if tiled else q
                logits_cache[cache_key] = [ref.dot(operands, k) for k in keys]
            scores = [ref.f32(logits_cache[cache_key][p] * scale) for p in key_ids]
            vs = [values[p] for p in value_ids]
            result = ref.online_values(
                scores, vs, tiled=tiled, key_origin=first, columns=range(11)
            )
            gate_logit = ((row + head) % 7 - 3) * 0.5
            gate_factor = (
                ref.f32(1.0 / ref.f32(1.0 + ref.f32(math.exp(-gate_logit))))
                if head_gate
                else 1.0
            )
            gold.extend(ref.f32(result[d % 11] * gate_factor) for d in range(H))
            budgets.append(
                ref.bounds(
                    q,
                    [keys[p] for p in sorted(set(key_ids))],
                    [values[p] for p in sorted(set(value_ids))],
                    key_count=last - first,
                    key_origin=first,
                    scale=scale,
                )
            )
            if (
                tiled
                and kind in ("mixed", "edge", "cancel")
                and head == 0
                and row in (0, min(15, live - 1), live - 1)
            ):
                raw_scores_by_seed = [ref.dot(q, k) for k in keys]
                raw_scores = [ref.f32(raw_scores_by_seed[p] * scale) for p in key_ids]
                scalar = ref.online_values(
                    raw_scores, vs, tiled=False, columns=range(11)
                )
                math_scores_by_seed = [
                    math.fsum(a * b for a, b in zip(q, k)) for k in keys
                ]
                math_scores = [math_scores_by_seed[p] * scale for p in key_ids]
                maximum = max(math_scores)
                probabilities = [math.exp(s - maximum) for s in math_scores]
                denominator = math.fsum(probabilities)
                mathematical = [
                    math.fsum(p * v[d] for p, v in zip(probabilities, vs)) / denominator
                    for d in range(11)
                ]
                scalar_drift = max(abs(a - b) for a, b in zip(result, scalar))
                mathematical_drift = max(
                    abs(a - b) for a, b in zip(result, mathematical)
                )
                bound = budgets[-1]["scalar_drift_absolute"]
                assert scalar_drift <= bound and mathematical_drift <= bound
                policy_drift_checks.append(
                    dict(
                        row=row,
                        visible_keys=last - first,
                        key_origin=first,
                        scalar_drift=scalar_drift,
                        mathematical_drift=mathematical_drift,
                        bound=bound,
                    )
                )
            if kind == "edge" and tiled and head == 0 and row in (0, 15, 16, live - 1):
                tile_begin = max(0, base + row // 16 * 16 + 1 - window)
                rounded_begin = max(first, (tile_begin + 15) // 16 * 16)
                for wrong_begin, rounded in (
                    (tile_begin, False),
                    (rounded_begin, True),
                ):
                    wrong_scores = [
                        logits_cache[cache_key][key_phase(t, kh)]
                        for t in range(wrong_begin, last)
                    ]
                    wrong_values = [
                        values[value_phase(t, kh)] for t in range(wrong_begin, last)
                    ]
                    wrong = ref.online_values(
                        wrong_scores,
                        wrong_values,
                        tiled=True,
                        key_origin=wrong_begin,
                        columns=range(11),
                    )
                    distinguished = (
                        max(abs(a - b) for a, b in zip(result, wrong))
                        > budgets[-1]["conformance_absolute"]
                    )
                    if rounded:
                        aligned_witness |= distinguished
                    else:
                        mask_witness |= distinguished
    if kind == "edge" and tiled and live >= 17:
        assert (
            mask_witness and aligned_witness
        ), "window counterfactual must exceed unchanged input-derived budget"
    exact = kind == "tail" and tiled
    if exact and live:
        assert set(gold) == {0.0}
        # A full-F32 probability remains positive; half probability rounds to0.
        assert ref.f32(math.exp(-32) / (base + live)) > 0
    tolerance = (
        max((b["conformance_absolute"] for b in budgets), default=0.0)
        if tiled
        else 2e-5
    )
    if exact:
        tolerance = 0.0
    buffers = [
        ("control", "i32", 13, 99),
        ("map", "i32", pages + 8, 99),
        ("query", "f32", C * QH * H + 8, 77.0),
        ("cache", "i32", cache_bytes // 4, 99),
        ("product", "f32", C * QH * H + 12, 99.0),
    ]
    inputs = {
        "control": pack([99] * 4 + [count, base, 31, 37, 41] + [99] * 4, "i"),
        "map": pack([99] * 4 + mapping + [99] * 4, "i"),
        "query": pack([77.0] * 3 + query + [77.0] * 5),
    }
    if scaled:
        buffers.append(("gate", "f32", C * QH + 8, 88.0))
        logits = [
            ((row + head) % 7 - 3) * 0.5 if row < live else math.nan
            for row in range(C)
            for head in range(QH)
        ]
        inputs["gate"] = pack([88.0] * 2 + logits + [88.0] * 6)
    outputs = {"product": pack([99.0] * 5 + gold + [99.0] * 7)}
    constants = [
        ("C", C, "index"),
        ("QH", QH, "index"),
        ("KH", KH, "index"),
        ("capacity", capacity, "index"),
        ("window", window, "index"),
        ("pool", physical if paged else 0, "index"),
        ("stride", M * 2, "offset"),
        ("ko", ko, "offset"),
        ("vo", vo, "offset"),
        ("mo", 16, "offset"),
        ("co", 16, "offset"),
        ("qo", 12, "offset"),
        ("oo", 20, "offset"),
    ]
    command = (
        "\n".join(f"  %{k} = index.constant {v} : {typ}" for k, v, typ in constants)
        + "\n"
    )
    command += f"  %scale = scalar.constant {scale} : f32\n"
    if scaled:
        command += f"  %strict = scalar.constant {str(strict_count).lower()} : i1\n"
        command += f"  %head_gate = scalar.constant {str(head_gate).lower()} : i1\n"
        command += "  %go = index.constant 8 : offset\n"
    args = "%C,%QH,%KH,%capacity,%window,%scale,%pool,%stride,%ko,%vo,%mo,%co,%qo,%oo,%control,%map,%query,%cache,%product,%strict,%head_gate,%go,%gate"
    types = "index,index,index,index,index,f32,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer,i1,i1,offset,buffer"
    if scaled:
        if route == "scaled_selected":
            command += (
                f"  template.apply<@llm.attention.attend_h256>({args}) : ({types})\n"
            )
        else:
            symbol = (
                "attend_h256_scaled_rows"
                if route == "scaled_raw"
                else "attend_padded_h256_scaled_tiled"
            )
            command += f"  kernel.launch @llm.attention.{symbol}[%C,%QH]({args}) : [index,index]({types})\n"
    elif route == "selected":
        command += f"""  %H = index.constant 256 : index
  %M = index.constant {M} : index
  %pages = index.constant {pages} : index
  %bytes = index.constant {cache_bytes} : index
  %ki = index.constant {ko} : index
  %vi = index.constant {vo} : index
  %origin = index.constant 0 : offset
  %cv = buffer.view %control[%co] : buffer -> view<5xi32>
  %mv = buffer.view %map[%mo] : buffer -> view<{pages}xi32>
  %qv = buffer.view %query[%qo] : buffer -> view<{C}x{QH}x256xf32>
  %kv = buffer.view %cache[%origin] : buffer -> view<{cache_bytes}xi8>
  %ov = buffer.view %product[%oo] : buffer -> view<{C}x{QH}x256xf32>
  template.apply<@llm.attention.padded_evaluate>(%C,%H,%QH,%KH,%M,%capacity,%pool,%window,%pages,%bytes,%ki,%vi,%cv,%mv,%qv,%kv,%ov) : (index,index,index,index,index,index,index,index,index,index,index,index,view<5xi32>,view<{pages}xi32>,view<{C}x{QH}x256xf32>,view<{cache_bytes}xi8>,view<{C}x{QH}x256xf32>)
"""
    else:
        suffix = "_tiled" if route == "tiled" else ""
        command += f"  kernel.launch @llm.attention.attend_padded_h256{suffix}[%C,%QH](%C,%QH,%KH,%capacity,%window,%pool,%stride,%ko,%vo,%mo,%co,%qo,%oo,%control,%map,%query,%cache,%product) : [index,index](index,index,index,index,index,index,offset,offset,offset,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer)\n"
    text = scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        approximate=() if exact else ("product",),
        tolerances={"product": (tolerance, 0.0)},
        benchmark=count == C and C in (64, 128) and kind == "mixed" and paged,
    )
    # Explicit origins are unequal; check inner prefix/suffix and inactive rows
    # bitwise in addition to the helper's outer owner guards.
    size = C * QH * H + 12
    views = f"    %prefix = check.tensor.view %product offset(0) : tensor<{size}xf32> -> tensor<5xf32>\n    %suffix = check.tensor.view %product offset({4*(size-7)}) : tensor<{size}xf32> -> tensor<7xf32>\n"
    expects = "      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<5xf32>\n      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<7xf32>\n"
    if live < C:
        inactive = (C - live) * QH * H
        views += f"    %inactive = check.tensor.view %product offset({20+4*live*QH*H}) : tensor<{size}xf32> -> tensor<{inactive}xf32>\n"
        expects += f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{inactive}xf32>\n"
    text = text.replace(
        f"    check.generate<@{name}.init>",
        views + f"    check.generate<@{name}.init>",
        1,
    )
    marker = f"    check.compare<@{name}.actual,@{name}.expected>"
    begin = text.index(marker)
    end = text.index(" {\n", begin) + 3
    text = text[:end] + expects + text[end:]
    seed = bank(name + ".keys", pack([v for k in keys for v in k], "e")) + bank(
        name + ".values", pack([v for row in values for v in row], "e")
    )
    initializer = cache_initializer(
        name,
        KH,
        M,
        capacity,
        physical,
        ko,
        vo,
        len(keys),
        len(values),
        cutoff,
        end,
        kind,
    )
    signature = (
        f"func.def @{name}.init("
        + ",".join(f"%{role}:buffer" for role, _, _, _ in buffers)
        + ") {\n"
    )
    assert signature in text
    # Cache setup consumes the declared page map. Run it after the common
    # helper has copied control/map/query inputs, never on fill-value storage.
    start = text.index(signature) + len(signature)
    finish = text.index("  func.return\n}", start)
    text = text[:finish] + initializer + text[finish:]
    return seed + text, dict(
        name=name,
        C=C,
        capacity=capacity,
        physical_capacity=physical,
        count=count,
        base=base,
        window=window,
        scale=scale,
        strict_count=strict_count,
        head_gate=head_gate,
        profile=profile,
        route=route,
        paged=paged,
        kind=kind,
        live=live,
        tiled=tiled,
        absolute_conformance=tolerance,
        policy_drift_checks=policy_drift_checks,
        exact_half_probability_zero=exact,
        missing_row_window_negative_witness=mask_witness,
        rounded_up_tile_negative_witness=aligned_witness,
    )


def cache_initializer(
    name, KH, M, capacity, physical, ko, vo, key_count, value_count, cutoff, end, kind
):
    phase_code = (
        """      %hot = index.cmp eq, %t, %zero : index
      %kp = scf.select %hot, %one, %zero : index
      %vp = scf.select %hot, %one, %zero : index
"""
        if kind == "tail"
        else """      %kphase0 = index.mul %t, %five : index
      %kphase1 = index.add %kphase0, %h : index
      %kp = index.rem %kphase1, %nine : index
"""
    )
    if kind == "edge":
        phase_code += """      %edge_end = index.add %cutoff, %thirty_one : index
      %after = index.cmp uge, %t, %cutoff : index
      %before = index.cmp ult, %t, %edge_end : index
      %hot = scalar.andi %after, %before : i1
      %vp = scf.select %hot, %one, %zero : index
"""
    elif kind != "tail":
        phase_code += """      %vphase0 = index.mul %t, %three : index
      %vphase1 = index.add %vphase0, %h : index
      %vp = index.rem %vphase1, %seventeen : index
"""
    return f"""  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %three = index.constant 3 : index
  %five = index.constant 5 : index
  %nine = index.constant 9 : index
  %seventeen = index.constant 17 : index
  %thirty_one = index.constant 31 : index
  %sixty_four = index.constant 64 : index
  %heads = index.constant {KH} : index
  %limit = index.constant {capacity} : index
  %M = index.constant {M} : index
  %H = index.constant 256 : index
  %cutoff = index.constant {cutoff} : index
  %end = index.constant {max(end,0)} : index
  %words = index.constant 128 : index
  %four = index.constant 4 : index
  %half_bytes = index.constant 2 : offset
  %origin = index.constant 0 : offset
  %map_origin = index.constant 16 : offset
  %key_origin = index.constant {ko} : offset
  %value_origin = index.constant {vo} : offset
  %ks = global.load @{name}.keys : buffer
  %vs = global.load @{name}.values : buffer
  %keys = buffer.view %ks[%origin] : buffer -> view<{key_count}x128xi32>
  %values = buffer.view %vs[%origin] : buffer -> view<{value_count}x128xi32>
  %mapping = buffer.view %map[%map_origin] : buffer -> view<{capacity//64}xi32>
  %z32 = scalar.constant 0 : i32
  %nan = vector.splati 2113961472 : vector<4xi32>
  scf.for %t = [%zero to %limit step %one] {{
    %page = index.div %t, %sixty_four : index
    %within = index.rem %t, %sixty_four : index
    %mp = view.load %mapping[%page] : view<{capacity//64}xi32> -> i32
    %mapped = scalar.cmpi sge, %mp, %z32 : i32
    scf.if %mapped {{
      %p = index.cast %mp : i32 to index
      %pb = index.mul %p, %sixty_four : index
      %physical = index.add %pb, %within : index
      %rb = index.mul %physical, %M : index
      %old = index.cmp ult, %t, %cutoff : index
      %future = index.cmp ugt, %t, %end : index
      %poison = scalar.ori %old, %future : i1
      scf.for %h = [%zero to %heads step %one] {{
{phase_code}      %head = index.mul %h, %H : index
        %row = index.add %rb, %head : index
        %bytes = index.scale %row, %half_bytes : index, offset -> offset
        %ka = index.add %key_origin, %bytes : offset
        %va = index.add %value_origin, %bytes : offset
        %krow = buffer.view %cache[%ka] : buffer -> view<128xi32>
        %vrow = buffer.view %cache[%va] : buffer -> view<128xi32>
        scf.for %word = [%zero to %words step %four] {{
          %k, %v = scf.if %poison -> (vector<4xi32>,vector<4xi32>) {{
            scf.yield %nan, %nan : vector<4xi32>,vector<4xi32>
          }} else {{
            %k = vector.load %keys[%kp,%word] : view<{key_count}x128xi32> -> vector<4xi32>
            %v = vector.load %values[%vp,%word] : view<{value_count}x128xi32> -> vector<4xi32>
            scf.yield %k, %v : vector<4xi32>,vector<4xi32>
          }}
          vector.store %k,%krow[%word] : vector<4xi32>,view<128xi32>
          vector.store %v,%vrow[%word] : vector<4xi32>,view<128xi32>
        }}
      }}
    }}
  }}
"""


def emit(output, profile, mode="checks"):
    from canonical_fixtures import bank
    from preparation_subjects_fixtures import scenario

    text = ["// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"]
    text.append(
        "template.decl @llm.attention.padded_evaluate(%C:index,%H:index,%QH:index,%KH:index,%M:index,%capacity:index,%pool:index,%window:index,%map_count:index,%cache_bytes:index,%key_origin:index,%value_origin:index,%control:view<5xi32>,%map:view<[%map_count]xi32>,%query:view<[%C]x[%QH]x[%H]xf32>,%cache:view<[%cache_bytes]xi8>,%output:view<[%C]x[%QH]x[%H]xf32>)\n"
    )
    for suffix in ("", "_tiled"):
        text.append(
            f"kernel.decl @llm.attention.attend_padded_h256{suffix}(%C:index,%heads:index) launch(%C:index,%heads:index,%KH:index,%capacity:index,%window:index,%pool:index,%stride:offset,%ko:offset,%vo:offset,%mo:offset,%co:offset,%qo:offset,%oo:offset,%control:buffer,%map:buffer,%query:buffer,%cache:buffer,%output:buffer)\n"
        )
    long_base = 1088 if profile == "primary" else 576
    cases = [
        (17, 17, 63, "mixed"),
        (31, 31, long_base, "edge"),
        (64, 64, long_base, "mixed"),
        (128, 128, long_base, "mixed"),
        (128, 17, long_base, "edge"),
        (128, 16, long_base, "mixed"),
        (128, 1, long_base, "mixed"),
        (17, 0, 63, "mixed"),
        (17, -1, 63, "mixed"),
        (17, 18, 63, "mixed"),
        (17, 17, -1, "mixed"),
        (17, 17, 2112, "mixed"),
        (17, 17, 2110, "mixed"),
        (17, 17, 0, "cancel"),
        (17, 17, 63, "tail"),
        (1, 1, long_base, "mixed"),
        (16, 16, long_base, "mixed"),
    ]
    summaries = []
    if mode == "benchmarks":
        for C in (64, 128):
            for route in ("raw", "selected"):
                body, summary = fixture(
                    scenario, bank, profile, C, C, long_base, "mixed", True, route
                )
                text.append(body)
                # Same scenario and command for the native identical-code A/A.
                text.append(
                    f"check.benchmark<@{summary['name']}> @bench_{summary['name']}_control\n"
                )
                summaries.append(summary)
        Path(output).write_text("".join(text))
        Path(output + ".bounds.json").write_text(json.dumps(summaries, indent=2) + "\n")
        return
    if mode != "checks":
        raise ValueError(f"Unknown fixture mode: {mode}")
    for C, count, base, kind in cases:
        for paged in (False, True):
            body, summary = fixture(
                scenario, bank, profile, C, count, base, kind, paged
            )
            text.append(body)
            summaries.append(summary)
    # Direct tiled entry also covers a ragged query tile independently of pairing.
    body, summary = fixture(
        scenario, bank, profile, 17, 17, long_base, "edge", True, route="tiled"
    )
    text.append(body)
    summaries.append(summary)
    Path(output).write_text("".join(text))
    Path(output + ".bounds.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).parent))
    emit(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "checks")
