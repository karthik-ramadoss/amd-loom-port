#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Whole grouped expert operations with independent original-slot expectations."""

import math
from pathlib import Path
import sys


def sparse_expected(prep, text, case, role, kind, size, default, rows):
    """Compact independent full-bank gold, with exact zero/neutral holes."""
    step = 16
    result = f"  %{role}_o=index.constant 0:offset\n  %{role}_z=index.constant 0:index\n  %{role}_n=index.constant {size}:index\n  %{role}_step=index.constant {step}:index\n  %{role}_scalar=scalar.constant {default}: {kind}\n  %{role}_fill=vector.splat %{role}_scalar:vector<{step}x{kind}>\n  %{role}_view=buffer.view %{role}[%{role}_o]:buffer -> view<{size}x{kind}>\n  scf.for %{role}_i=[%{role}_z to %{role}_n step %{role}_step] {{\n    vector.store %{role}_fill,%{role}_view[%{role}_i]:vector<{step}x{kind}>,view<{size}x{kind}>\n  }}\n"
    for row, values in rows.items():
        width, periodic = values
        name = f"{case}.gold.{role}.row{row}"
        text.append(
            prep.bank(name, prep.bytes_of(periodic, "e" if kind == "f16" else "f"))
        )
        item = 2 if kind == "f16" else 4
        result += f"  %{role}_b{row}=global.load @{name}:buffer\n  %{role}_src{row}=buffer.view %{role}_b{row}[%{role}_o]:buffer -> view<4x{kind}>\n  %{role}_v{row}=vector.load %{role}_src{row}[%{role}_z]:view<4x{kind}> -> vector<4x{kind}>\n  %{role}_at{row}=index.constant {row*width*item}:offset\n  %{role}_dst{row}=buffer.view %{role}[%{role}_at{row}]:buffer -> view<{width}x{kind}>\n  %{role}_limit{row}=index.constant {width}:index\n  %{role}_four{row}=index.constant 4:index\n  scf.for %{role}_j{row}=[%{role}_z to %{role}_limit{row} step %{role}_four{row}] {{\n    vector.store %{role}_v{row},%{role}_dst{row}[%{role}_j{row}]:vector<4x{kind}>,view<{width}x{kind}>\n  }}\n"
    return result


def connected(
    prep, mx, m, k, n, x, t, ids, inputs, hidden, down_half, products, shape, down_tag
):
    """Compose production suboperations; host partition/math own the oracle."""
    g = 64 * ((m * t + min(m * t, x) * 63 + 63) // 64)
    q = g // 64
    a = m * t
    members = [
        [a for a, e in enumerate(ids) if max(0, min(x - 1, e)) == expert]
        for expert in range(x)
    ]
    counts = list(map(len, members))
    offsets = []
    inverse = []
    forward = [-1] * a
    tiles = []
    for expert, group in enumerate(members):
        offsets.append(len(inverse))
        for assignment in group:
            forward[assignment] = len(inverse)
            inverse.append(assignment)
        padding = 64 * ((len(group) + 63) // 64) - len(group)
        inverse += [-1] * padding
        tiles += [expert] * ((len(group) + 63) // 64)
    occupied = len(inverse)
    inverse += [-1] * (g - len(inverse))
    tiles += [-1] * (q - len(tiles))
    data = {
        "counts": counts,
        "offsets": offsets,
        "inverse": inverse,
        "forward": forward,
        "tiles": tiles,
        "occupied": [occupied],
    }
    extra = [("st_" + role, "i32", len(values), -991) for role, values in data.items()]
    gold = {"st_" + role: prep.bytes_of(values, "i") for role, values in data.items()}
    # Host-authored prepared input, factors and grouped intermediates. Power-of-
    # two scales are neutral for this bounded domain; hole factors are also1.
    extra += [
        ("st_token_half", "f16", m * k, -777.0),
        ("st_token_factors", "f32", m * 2, -777.0),
        ("st_down_factors", "f32", g * 2, -777.0),
    ]
    import grouped_half_fixtures as shared

    gold["st_token_half"] = prep.bytes_of([shared.half(v) for v in inputs], "e")
    gold["st_token_factors"] = prep.bytes_of([1.0] * (m * 2), "f")
    gold["st_down_factors"] = prep.bytes_of([1.0] * (g * 2), "f")
    sparse = []
    for role, kind, width, source in (
        ("st_activated", "f32", n, hidden),
        ("st_down_half", "f16", n, down_half),
        (
            "st_down_products",
            "f32",
            k,
            {i: products[i * k : i * k + 4] for i in range(a)},
        ),
    ):
        rows = {
            forward[assignment]: (width, values)
            for assignment, values in source.items()
        }
        sparse.append((role, kind, g * width, -777.0, 0.0, rows))
        extra.append((role, kind, g * width, -777.0))
    extra.append(("st_slots", "f32", a * k, -991.0))
    gold["st_slots"] = prep.bytes_of(products, "f")
    profile = "x32_t4" if mx else "x128_t8"
    decl = f"kernel.decl @llm.experts.group_counts_g64_{profile}(%M:index) launch(%m:index,%count:buffer,%ids:buffer,%counts:buffer)\n"
    decl += f"kernel.decl @llm.experts.group_offsets_g64_{profile}(%M:index,%G:index) launch(%m:index,%g:index,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer,%occupied:buffer)\n"
    decl += f"kernel.decl @llm.experts.group_pack_g64_{profile}(%M:index,%G:index) launch(%m:index,%g:index,%count:buffer,%ids:buffer,%counts:buffer,%offsets:buffer,%inverse:buffer,%forward:buffer,%tiles:buffer)\n"
    decl += f"kernel.decl @llm.experts.prepare_half_tokens_{k}(%M:index) launch(%m:index,%count:buffer,%input:buffer,%factors:buffer,%half:buffer)\n"
    decl += f"kernel.decl @llm.experts.prepare_half_down_{n}(%M:index,%G:index) launch(%m:index,%g:index,%count:buffer,%map:buffer,%input:buffer,%factors:buffer,%half:buffer)\n"
    if mx:
        decl += "kernel.decl @llm.experts.group64_scatter(%M:index,%G:index,%K:index,%T:index) launch(%m:index,%g:index,%k:index,%t:index,%count:buffer,%map:buffer,%input:buffer,%output:buffer)\n"
    cmd = f"  %G=index.constant {g}:index\n  %Q=index.constant {q}:index\n  kernel.launch @llm.experts.group_counts_g64_{profile}[%M](%M,%count,%ids,%st_counts):[index](index,buffer,buffer,buffer)\n"
    cmd += f"  kernel.launch @llm.experts.group_offsets_g64_{profile}[%M,%G](%M,%G,%st_counts,%st_offsets,%st_inverse,%st_forward,%st_tiles,%st_occupied):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer)\n"
    cmd += f"  kernel.launch @llm.experts.group_pack_g64_{profile}[%M,%G](%M,%G,%count,%ids,%st_counts,%st_offsets,%st_inverse,%st_forward,%st_tiles):[index,index](index,index,buffer,buffer,buffer,buffer,buffer,buffer,buffer)\n"
    cmd += f"  kernel.launch @llm.experts.prepare_half_tokens_{k}[%M](%M,%count,%input,%st_token_factors,%st_token_half):[index](index,buffer,buffer,buffer,buffer)\n"
    fields = {
        "st_tiles": f"{q}xi32",
        "st_inverse": f"{g}xi32",
        "st_token_half": f"{m}x{k}xf16",
        "st_token_factors": f"{m}x2xf32",
        "st_activated": f"{g}x{n}xf32",
        "st_down_half": f"{g}x{n}xf16",
        "st_down_factors": f"{g}x2xf32",
        "st_down_products": f"{g}x{k}xf32",
    }
    for role, typ in fields.items():
        cmd += f"  %{role}_v=buffer.view %{role}[%origin]:buffer -> view<{typ}>\n"
    for paired in (True, False):
        symbol = (
            ("mxfp4_gate_up" if mx else "q4_geglu")
            if paired
            else ("mxfp4_down" if mx else "q5_down" if down_tag == 6 else "q8_down")
        )
        roles = [
            "st_tiles",
            "st_inverse",
            "st_token_half" if paired else "st_down_half",
            "st_token_factors" if paired else "st_down_factors",
            "gate" if paired else "down",
        ]
        if mx and paired:
            roles.append("up")
        if mx:
            roles.append("bg" if paired else "bd")
        if mx and paired:
            roles.append("bu")
        roles.append("st_activated" if paired else "st_down_products")
        types = [fields[r] if r in fields else shape[r] for r in roles]
        declared = []
        for role, typ in zip(roles, types):
            if role == "st_tiles":
                typ = "[%Q]xi32"
            elif role == "st_inverse":
                typ = "[%G]xi32"
            elif role == "st_token_half":
                typ = f"[%M]x{k}xf16"
            elif role == "st_token_factors":
                typ = "[%M]x2xf32"
            elif role.startswith("st_"):
                typ = typ.replace(str(g) + "x", "[%G]x", 1)
            declared.append(typ)
        decl += (
            f"template.decl @llm.ffn.grouped_half.{symbol}(%G:index,%M:index,%Q:index,"
            + ",".join(f"%p{i}:view<{typ}>" for i, typ in enumerate(declared))
            + ")\n"
        )
        cmd += (
            f"  template.apply<@llm.ffn.grouped_half.{symbol}>(%G,%M,%Q,"
            + ",".join("%" + r + "_v" for r in roles)
            + "):(index,index,index,"
            + ",".join("view<" + typ + ">" for typ in types)
            + ")\n"
        )
        if paired:
            cmd += f"  kernel.launch @llm.experts.prepare_half_down_{n}[%M,%G](%M,%G,%count,%st_inverse,%st_activated,%st_down_factors,%st_down_half):[index,index](index,index,buffer,buffer,buffer,buffer,buffer)\n"
    cmd += "  kernel.launch @llm.experts.group64_scatter[%M,%G,%K,%T](%M,%G,%K,%T,%count,%st_forward,%st_down_products,%st_slots):[index,index,index,index](index,index,index,index,buffer,buffer,buffer,buffer)\n"
    return extra, gold, sparse, cmd, decl


def raw_adapter(symbol, arguments, shape, mx, down_tag):
    """Thin control over the existing raw kernels; no arithmetic implementation."""
    signature = ",".join(f"%{r}:view<{shape[r]}>" for r in arguments)
    hidden = 2880 if mx else 704
    width = 2880 if mx else 2816
    fanout = 4 if mx else 8
    gu = "llm.experts.mxfp4_gate_up" if mx else "gemma4_expert_geglu"
    dn = (
        "llm.experts.mxfp4_down"
        if mx
        else "gemma4_expert_down_q5_0" if down_tag == 6 else "gemma4_expert_down_q8_0"
    )
    extra = ",%bg:buffer,%bu:buffer" if mx else ""
    bias = ",%bd:buffer" if mx else ""
    text = f"kernel.decl @{gu}(%N:index,%A:index) launch(%n:index,%a:index,%count:buffer,%ids:buffer,%input:buffer,%gate:buffer,%up:buffer{extra},%output:buffer)\n"
    text += f"kernel.decl @{dn}(%N:index,%A:index) launch(%n:index,%a:index,%count:buffer,%ids:buffer,%input:buffer,%down:buffer{bias},%output:buffer)\n"
    text += f"template.def<@llm.ffn.grouped_half.{symbol}> @{symbol}_body(%M:index,{signature}) where [range(%M,1,512)] {{\n"
    text += f"  %F=index.constant {hidden}:index\n  %K=index.constant {width}:index\n  %T=index.constant {fanout}:index\n  %A=index.mul %M,%T:index\n  %n=index.mul %A,%F:index\n  %word=index.constant 4:offset\n  %bytes=index.scale %n,%word:index,offset -> offset\n  %activation=buffer.alloca<global> align(256) %bytes:buffer\n"
    roles = ["count", "ids", "input", "gate", "up" if mx else "gate"] + (
        ["bg", "bu"] if mx else []
    )
    text += (
        f"  kernel.launch @{gu}[%F,%A](%F,%A,"
        + ",".join("%" + r for r in roles)
        + ",%activation):[index,index](index,index,"
        + ",".join("view<" + shape[r] + ">" for r in roles)
        + ",buffer)\n"
    )
    text += (
        f"  kernel.launch @{dn}[%K,%A](%K,%A,%count,%ids,%activation,%down"
        + (",%bd" if mx else "")
        + ",%product):[index,index](index,index,view<3xi32>,view<[%M]x"
        + str(fanout)
        + "xi32>,buffer,view<"
        + shape["down"]
        + ">"
        + (",view<32x2880xf32>" if mx else "")
        + ",view<[%M]x"
        + str(fanout)
        + "x"
        + str(width)
        + "xf32>)\n  template.return\n}\n"
    )
    return text


def generate(
    paths,
    destination,
    tokens=2,
    selected=False,
    active_cases=None,
    raw_control=False,
    families=None,
    minimum=64,
    mxfp4_minimum=None,
    balanced_ids=False,
    device_setup=True,
):
    sys.path.insert(0, str(Path(paths["grouped_half_fixtures.py"]).parent))
    import grouped_half_fixtures as shared

    h = shared.load(paths["fixtures.py"], "composition_helpers")
    baseline = shared.load(paths["baseline_fixtures.py"], "composition_wire")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    prep = shared.load(paths["preparation_subjects_fixtures.py"], "composition_prep")
    F, H = shared.f32, shared.half
    rows_kernel = f"fixture.copy_rows.c{tokens}"
    text = [
        "kernel.decl @llm.routing.weighted_topk(%M:index,%K:index,%T:index) launch(%m:index,%k:index,%t:index,%count:buffer,%products:buffer,%weights:buffer,%output:buffer)\n"
    ]
    for family, width, hidden, experts, fanout in (
        ("mxfp4", 2880, 2880, 32, 4),
        ("gemma4", 2816, 704, 128, 8),
        ("gemma4_q5", 2816, 704, 128, 8),
    ):
        if families is not None and family not in families:
            continue
        down_tag = 6 if family == "gemma4_q5" else 8
        symbol = (
            "mxfp4_experts"
            if family == "mxfp4"
            else "q4_q5_experts" if down_tag == 6 else "q4_q8_experts"
        )
        if selected:
            symbol += "_selected"
        if raw_control:
            symbol += "_raw_control"
        mx = family == "mxfp4"
        sizes = (
            [141004800] * 3
            if mx
            else [285474816, 285474816, 174456832 if down_tag == 6 else 269615104]
        )
        roles = ["gate", "up", "down"] if mx else ["gate", "down"]
        shape = {
            "count": "3xi32",
            "ids": f"[%M]x{fanout}xi32",
            "input": f"[%M]x{width}xf32",
            "gate": f"{sizes[0]}xi8",
            "down": f"{sizes[2]}xi8",
            "product": f"[%M]x{fanout}x{width}xf32",
        }
        if mx:
            shape.update(
                up=f"{sizes[1]}xi8",
                bg="32x2880xf32",
                bu="32x2880xf32",
                bd="32x2880xf32",
            )
        arguments = (
            ["count", "ids", "input", "gate"]
            + (["up"] if mx else [])
            + ["down"]
            + (["bg", "bu", "bd"] if mx else [])
            + ["product"]
        )
        text.append(
            f"template.decl @llm.ffn.grouped_half.{symbol}(%M:index,"
            + ",".join(f"%{r}:view<{shape[r]}>" for r in arguments)
            + ")\n"
        )
        if raw_control:
            text.append(raw_adapter(symbol, arguments, shape, mx, down_tag))
        for active in active_cases or (tokens, tokens - 1, 0, -1, tokens + 1):
            prefix = (
                f"grouped_half_selected_{family}_m{tokens}"
                if selected
                else f"grouped_half_complete_{family}"
            )
            case = f"{prefix}_active{active}".replace("-", "minus")
            ids = [
                (-2147483648, experts - 1, 1, experts, 1, 0, experts - 1, 2)[
                    (s + r) % 8
                ]
                for r in range(tokens)
                for s in range(fanout)
            ]
            if balanced_ids:
                ids = [
                    (r * fanout + s) % experts
                    for r in range(tokens)
                    for s in range(fanout)
                ]
            selected_experts = sorted({max(0, min(experts - 1, e)) for e in ids})
            emission = h.Emit()
            emission.lines = []
            setups = []
            threshold = mxfp4_minimum if mx and mxfp4_minimum is not None else minimum
            use_half = not raw_control and (
                not selected or threshold <= active <= tokens
            )
            if use_half and mx and mxfp4_minimum is not None:
                live_experts = {
                    max(0, min(experts - 1, e)) for e in ids[: active * fanout]
                }
                use_half = len(live_experts) <= 8
            convert = H if use_half else F
            logical = []
            for op, (k, n) in enumerate(
                ((width, hidden), (width, hidden), (hidden, width))
            ):
                row_bytes = (
                    k
                    // (32 if mx else 256 if op < 2 else 32)
                    * (17 if mx else 144 if op < 2 else 22 if down_tag == 6 else 34)
                )
                stride = row_bytes * n * (2 if not mx and op < 2 else 1)
                rows, values = {}, {}
                for e in selected_experts:
                    for c in range(4):
                        wire, anchor = baseline.wire_row(
                            h, family, 12 if op < 2 else down_tag, e, c, k, op
                        )
                        rows[e, c] = wire
                        values[e, c] = [convert(v) for v in anchor]
                name = case + ".initialize_" + str(op)
                setup = baseline.rows_initializer(
                    emission,
                    name,
                    rows,
                    n,
                    stride,
                    row_bytes * n if not mx and op == 1 else 0,
                    destination=(
                        ("gate", "up", "down")[op]
                        if mx
                        else "gate" if op < 2 else "down"
                    ),
                    extent=stride * experts,
                    kernel=rows_kernel,
                )
                setups.append(setup)
                logical.append(values)
            # The connected GeGLU-to-half oracle uses positive dyadic inputs
            # away from half midpoints. Cancellation/subnormal and negative
            # nonlinear inputs remain in the independent prepared-stage checks.
            x = [
                (
                    F(((i * 7 + r * 3) % 23 - 11) / 32)
                    if mx
                    else F((i % 4 + 1) * (1 + r / 4) / 256)
                )
                for r in range(tokens)
                for i in range(width)
            ]
            # Inactive storage is deliberately invalid; selected guards must keep
            # it out of both the partition and numerical work.
            live = active if 0 <= active <= tokens else 0
            for row in range(live, tokens):
                x[row * width : (row + 1) * width] = [float("nan")] * width
                ids[row * fanout : (row + 1) * fanout] = [2147483647] * fanout
            bias = (
                [
                    [
                        F((c % 4 - 2) / 16 + (e % 3) / 64 + op / 32)
                        for e in range(experts)
                        for c in range(hidden if op < 2 else width)
                    ]
                    for op in range(3)
                ]
                if mx
                else []
            )
            hidden_rows, down_half_rows = {}, {}
            products = [0.0] * (tokens * fanout * width)
            for a, e0 in enumerate(ids):
                r = a // fanout
                if not (0 <= active <= tokens and r < active):
                    continue
                e = max(0, min(experts - 1, e0))
                token = [convert(v) for v in x[r * width : (r + 1) * width]]
                activation = []
                for c in range(4):
                    g = F(math.fsum(v * w for v, w in zip(token, logical[0][e, c])))
                    u = F(math.fsum(v * w for v, w in zip(token, logical[1][e, c])))
                    activation.append(
                        shared.epilogue(
                            h,
                            "mxfp4_gate_up" if mx else "q4_geglu",
                            g,
                            u,
                            bias[0][e * hidden + c] if mx else 0,
                            bias[1][e * hidden + c] if mx else 0,
                        )
                    )
                # These bounded anchors use the neutral power-of-two scale; half
                # conversion remains explicit at both matrix boundaries.
                assert max(abs(v) for v in activation) < 8192
                hidden_rows[a] = activation
                down_half_rows[a] = [convert(v) for v in activation]
                stage = [convert(activation[c % 4]) for c in range(hidden)]
                out = [
                    F(
                        F(math.fsum(v * w for v, w in zip(stage, logical[2][e, c])))
                        + (bias[2][e * width + c] if mx else 0)
                    )
                    for c in range(4)
                ]
                products[a * width : (a + 1) * width] = [
                    out[c % 4] for c in range(width)
                ]
            # Nonuniform signed weights distinguish order, repeated IDs and slots.
            weights = [
                F((0.5, -0.25, 0, 0.375, 0.125, -0.125, 0.0625, 0.25)[s])
                for r in range(tokens)
                for s in range(fanout)
            ]
            output = [0.0] * (tokens * width)
            for r in range(tokens):
                for c in range(width):
                    acc = 0.0
                    if 0 <= active <= tokens and r < active:
                        for s in range(fanout):
                            acc = h.fmadd(
                                products[(r * fanout + s) * width + c],
                                weights[r * fanout + s],
                                acc,
                            )
                    output[r * width + c] = acc
            buffers = [
                ("count", "i32", 3, -991),
                ("ids", "i32", tokens * fanout, -991),
                ("input", "f32", tokens * width, -777.0),
            ]
            buffers += [
                (r, "i8", sizes[0 if r == "gate" else 1 if r == "up" else 2], 99)
                for r in roles
            ]
            if mx:
                buffers += [
                    (r, "f32", experts * (hidden if i < 2 else width), -777.0)
                    for i, r in enumerate(("bg", "bu", "bd"))
                ]
            buffers += [
                ("product", "f32", tokens * fanout * width, -991.0),
                ("weights", "f32", tokens * fanout, -777.0),
                ("output", "f32", tokens * width, -991.0),
            ]
            inputs = {
                "count": prep.bytes_of([active, 0, 0], "i"),
                "ids": prep.bytes_of(ids, "i"),
                "input": prep.bytes_of(x, "f"),
                "weights": prep.bytes_of(weights, "f"),
            }
            if mx:
                inputs.update(
                    {
                        r: prep.bytes_of(bias[i], "f")
                        for i, r in enumerate(("bg", "bu", "bd"))
                    }
                )
            command = f"  %M=index.constant {tokens}:index\n  %K=index.constant {width}:index\n  %T=index.constant {fanout}:index\n  %origin=index.constant 0:offset\n"
            concrete = {r: s.replace("[%M]", str(tokens)) for r, s in shape.items()}
            for r in arguments:
                command += f"  %{r}_v=buffer.view %{r}[%origin]:buffer -> view<{concrete[r]}>\n"
            command += (
                f"  template.apply<@llm.ffn.grouped_half.{symbol}>(%M,"
                + ",".join("%" + r + "_v" for r in arguments)
                + "):(index,"
                + ",".join("view<" + concrete[r] + ">" for r in arguments)
                + ")\n"
            )
            command += "  kernel.launch @llm.routing.weighted_topk[%M,%K,%T](%M,%K,%T,%count,%product,%weights,%output):[index,index,index](index,index,index,buffer,buffer,buffer,buffer)\n"
            expected = {
                "product": prep.bytes_of(products, "f"),
                "output": prep.bytes_of(output, "f"),
            }
            approximate = ["product", "output"]
            if not selected and not raw_control and active == tokens:
                approximate.append("st_slots")
            compact = ""
            if not selected and not raw_control and active == tokens:
                # Expose the connected pipeline's actual intermediate buffers,
                # alongside the opaque public wrapper's independent final check.
                extra, gold, sparse, wiring, declarations = connected(
                    prep,
                    mx,
                    tokens,
                    width,
                    hidden,
                    experts,
                    fanout,
                    ids,
                    x,
                    hidden_rows,
                    down_half_rows,
                    products,
                    shape,
                    down_tag,
                )
                buffers += extra
                expected.update(gold)
                command += wiring
                text.append(declarations)
                for role, kind, size, _, default, rows in sparse:
                    compact += sparse_expected(
                        prep, text, case, role, kind, size, default, rows
                    )
                    if kind == "f32" and role not in (
                        "st_token_factors",
                        "st_down_factors",
                    ):
                        approximate.append(role)
            text.extend(emission.lines)
            for setup in setups:
                buffers += setup.buffers
                inputs.update(setup.inputs)
            if device_setup:
                command = "".join(setup.command for setup in setups) + command
            scenario = prep.scenario(
                case,
                buffers,
                inputs,
                expected,
                command,
                benchmark=active == tokens,
                approximate=approximate,
                initializers=(
                    "" if device_setup else "".join(setup.expected for setup in setups)
                ),
                expected_initializers=(
                    "".join(setup.expected for setup in setups) if device_setup else ""
                ),
            )
            if compact:
                marker = (
                    f"func.def @{case}.expected("
                    + ",".join(f"%{r}:buffer" for r, _, _, _ in buffers)
                    + ") {\n"
                )
                assert scenario.count(marker) == 1
                scenario = scenario.replace(marker, marker + compact)
            # A numerical tolerance must never weaken exact inactive +zero.
            live = active if 0 <= active <= tokens else 0
            additions, assertions = "", ""
            if live < tokens:
                for role, stride in (("product", fanout * width), ("output", width)):
                    size = tokens * stride
                    count = (tokens - live) * stride
                    additions += f"    %{role}_inactive = check.tensor.view %{role} offset({live*stride*4}) : tensor<{size}xf32> -> tensor<{count}xf32>\n"
                    assertions += f"      check.expect.bitwise actual(%{role}_inactive) expected(%{role}_inactive) : tensor<{count}xf32>\n"
            if not selected and not raw_control and active == tokens:
                inverse = list(
                    shared.struct.unpack(
                        "<" + "i" * (len(gold["st_inverse"]) // 4), gold["st_inverse"]
                    )
                )
                spans = []
                start = None
                for row, assignment in enumerate(inverse + [0]):
                    if assignment < 0 and start is None:
                        start = row
                    if assignment >= 0 and start is not None:
                        spans.append((start, row - start))
                        start = None
                for role, columns in (
                    ("st_activated", hidden),
                    ("st_down_products", width),
                ):
                    for i, (start, length) in enumerate(spans):
                        size = len(inverse) * columns
                        count = length * columns
                        additions += f"    %{role}_hole{i}=check.tensor.view %{role} offset({start*columns*4}):tensor<{size}xf32> -> tensor<{count}xf32>\n"
                        assertions += f"      check.expect.bitwise actual(%{role}_hole{i}) expected(%{role}_hole{i}):tensor<{count}xf32>\n"
            if additions:
                scenario = scenario.replace(
                    "    check.compare<", additions + "    check.compare<", 1
                )
                scenario = scenario.replace(
                    "    }\n  }\n  check.return",
                    assertions + "    }\n  }\n  check.return",
                    1,
                )
            text.append(scenario)
    declarations = set()
    lines = []
    for line in "\n".join(text).splitlines():
        if line.startswith(("kernel.decl ", "template.decl ")):
            if line in declarations:
                continue
            declarations.add(line)
        lines.append(line)
    Path(destination).write_text(
        (baseline.rows_kernel(rows_kernel) if device_setup else "")
        + "\n".join(lines)
        + "\n"
    )


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
