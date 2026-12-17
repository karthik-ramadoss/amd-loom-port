#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent operand/policy FFN and live Qwen gate/up numerical witnesses."""

import importlib.util
import json
import math
import struct
from pathlib import Path
import sys

helper, mode, destination, *case_paths = sys.argv[1:]
pilot_case = (
    json.loads(Path(case_paths[0]).read_text())["cases"][0]
    if mode in ("projection_pilot", "exact_ffn")
    else None
)
spec = importlib.util.spec_from_file_location("fixture_helpers", helper)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
h.out.clear()
h.emit("// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n")
capacity_spec = importlib.util.spec_from_file_location(
    "projection_fixture_config",
    Path(__file__).resolve().parents[2] / "projection/testing/fixture_config.py",
)
capacity_defaults = importlib.util.module_from_spec(capacity_spec)
capacity_spec.loader.exec_module(capacity_defaults)
h.emit(capacity_defaults.fixture_config(tokens=512, outputs=262144, groups=524288))


def extent(tag, width, columns):
    if tag == 41:
        return width // 128 * columns * 18
    if tag == 1:
        return width * columns * 2
    return (
        width
        * columns
        // (32 if tag in (2, 3, 6, 8) else 256)
        * {2: 18, 3: 20, 6: 22, 8: 34, 12: 144, 13: 176, 14: 210}[tag]
    )


def weight_body(tag, width, role, buffer, label, up_divisor=8187):
    # Reuse the maintained independent K-quant encoders. Change only fixture
    # scales to expose compatible MMQ half-folding vs canonical F32 scales.
    divisor = up_divisor if role == "up" else 4093
    if tag == 1:
        factor = "%inverse_channel" if role == "up" else "%channel_factor"
        scale = 3 / (8192 if role == "up" else 4096)
        return f"""  %rowbytes_{label} = index.constant {width*2} : offset
  %row_{label} = index.scale %channel,%rowbytes_{label} : index,offset -> offset
  %w_{label} = buffer.view %{buffer}[%row_{label}] : buffer -> view<{width}xf16>
  %factor32_{label} = index.cast {factor} : index to i32
  %factor_{label} = scalar.uitofp %factor32_{label} : i32 to f32
  %scale_{label} = scalar.constant {scale} : f32
  %value_{label} = scalar.mulf %factor_{label},%scale_{label} : f32
  %half_{label} = scalar.fptrunc %value_{label} : f32 to f16
  %width_{label} = index.constant {width} : index
  buffer.fill %half_{label}, %{buffer}[%row_{label}], %rowbytes_{label} : f16
"""
    if tag == 41:
        factor = "%inverse_channel" if role == "up" else "%channel_factor"
        return f"""  %blocks_{label} = index.constant {width//128} : index
  %stride_{label} = index.constant 18 : offset
  %rowbytes_{label} = index.constant {width//128*18} : offset
  %row_{label} = index.scale %channel,%rowbytes_{label} : index,offset -> offset
  %factor32_{label} = index.cast {factor} : index to i32
  %factor_{label} = scalar.uitofp %factor32_{label} : i32 to f32
  %divisor_{label} = scalar.constant {divisor}.0 : f32
  %d32_{label} = scalar.divf %factor_{label},%divisor_{label} : f32
  %d16_{label} = scalar.fptrunc %d32_{label} : f32 to f16
  %base32_{label} = scalar.extf %d16_{label} : f16 to f32
  %three_{label} = scalar.constant 3.0 : f32
  %scaled_{label} = scalar.mulf %base32_{label},%three_{label} : f32
  %scale_{label} = scalar.fptrunc %scaled_{label} : f32 to f16
  %two_{label} = index.constant 2 : index
  %eighteen_{label} = index.constant 18 : index
  %ones_{label} = scalar.constant -1 : i8
  scf.for %b_{label} = [%zero to %blocks_{label} step %one] {{
    %add_{label} = index.scale %b_{label},%stride_{label} : index,offset -> offset
    %at_{label} = index.add %row_{label},%add_{label} : offset
    %scaleview_{label} = buffer.view %{buffer}[%at_{label}] : buffer -> view<1xf16>
    view.store %scale_{label},%scaleview_{label}[0] : f16,view<1xf16>
    %bytes_{label} = buffer.view %{buffer}[%at_{label}] : buffer -> view<18xi8>
    %fill_begin_{label} = index.constant 2 : offset
    %fill_count_{label} = index.constant 16 : offset
    %fill_at_{label} = index.add %at_{label}, %fill_begin_{label} : offset
    buffer.fill %ones_{label}, %{buffer}[%fill_at_{label}], %fill_count_{label} : i8
  }}
"""
    if tag in (12, 13, 14):
        body = h.weight_body(tag, width, role, buffer, label)
        body = body.replace(
            f"scalar.constant {8192 if role == 'up' else 4096}.0",
            f"scalar.constant {divisor}.0",
        )
        body = body.replace("scalar.constant 1 : i8", "scalar.constant 3 : i8")
        return body
    size = {2: 18, 3: 20, 6: 22, 8: 34}[tag]
    factor = "%inverse_channel" if role == "up" else "%channel_factor"
    body = f"""  %blocks_{label} = index.constant {width//32} : index
  %stride_{label} = index.constant {size} : offset
  %rowbytes_{label} = index.constant {width//32*size} : offset
  %row_{label} = index.scale %channel, %rowbytes_{label} : index, offset -> offset
  %factor32_{label} = index.cast {factor} : index to i32
  %factor_{label} = scalar.uitofp %factor32_{label} : i32 to f32
  %divisor_{label} = scalar.constant {divisor}.0 : f32
  %d32_{label} = scalar.divf %factor_{label}, %divisor_{label} : f32
  %d16_{label} = scalar.fptrunc %d32_{label} : f32 to f16
  scf.for %b_{label} = [%zero to %blocks_{label} step %one] {{
    %add_{label} = index.scale %b_{label}, %stride_{label} : index, offset -> offset
    %base_{label} = index.add %row_{label}, %add_{label} : offset
    %ds_{label} = buffer.view %{buffer}[%base_{label}] : buffer -> view<1xf16>
    view.store %d16_{label}, %ds_{label}[0] : f16, view<1xf16>
    %bytes_{label} = buffer.view %{buffer}[%base_{label}] : buffer -> view<{size}xi8>
"""
    if tag == 3:
        # q=2, m=d produces the independently assumed logical coefficient3*d.
        # Keep nonzero affine data through the entire normalize/gate/up/down path.
        body += f"""    %madd_{label} = index.constant 2 : offset
    %morigin_{label} = index.add %base_{label}, %madd_{label} : offset
    %mview_{label} = buffer.view %{buffer}[%morigin_{label}] : buffer -> view<1xf16>
    view.store %d16_{label}, %mview_{label}[0] : f16, view<1xf16>
"""
    payloads = {
        2: ((2, 18, -69),),
        3: ((4, 20, 34),),
        6: ((2, 6, -1), (6, 22, 51)),
        8: ((2, 34, 3),),
    }
    for number, (begin, end, code) in enumerate(payloads[tag]):
        body += f"""    %lo_{label}{number} = index.constant {begin} : index
    %hi_{label}{number} = index.constant {end} : index
    %code_{label}{number} = scalar.constant {code} : i8
    %fill_begin_{label}{number} = index.constant {begin} : offset
    %fill_count_{label}{number} = index.constant {end-begin} : offset
    %fill_at_{label}{number} = index.add %base_{label}, %fill_begin_{label}{number} : offset
    buffer.fill %code_{label}{number}, %{buffer}[%fill_at_{label}{number}], %fill_count_{label}{number} : i8
"""
    return body + "  }\n"


def policy(profile, tag):
    if tag == 1:
        return 2
    return 0 if profile == 0 and tag in (12, 14) else 1


def coefficient(tag, role, channel, selected_policy, active, up_divisor=8187):
    factor = 4 - channel if role == "up" else channel + 1
    if tag == 1:
        return h.f16(factor * 3 / (8192 if role == "up" else 4096))
    d = h.f16(h.f32(factor / (up_divisor if role == "up" else 4093)))
    combined = h.f32(3 * d)
    if tag == 41:
        return h.f16(combined)
    # Only retained Q4 MMQ rounds the combined weight scale to half.
    return (
        h.f16(combined)
        if tag == 12 and selected_policy == 0 and active > 8
        else combined
    )


def quantized(values, selected_policy, active):
    maximum = max(map(abs, values), default=0.0)
    if not maximum:
        return [0] * len(values), 0.0
    if selected_policy == 0 and active > 8:
        inverse = h.f32(127 / maximum)
        d = h.f32(1 / inverse)
    else:
        d = (
            h.f32(maximum * h.f32(1 / 127))
            if selected_policy == 0
            else h.f32(maximum / 127)
        )
        inverse = h.f32(1 / d)
    scaled = [h.f32(v * inverse) for v in values]
    # Keep activation-code choices robust to retained native reciprocal/exp
    # estimates. The independent oracle never reads actual packed bytes.
    assert min(abs(abs(v - round(v)) - 0.5) for v in scaled) > 0.001
    codes = [math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5) for v in scaled]
    assert min(codes) >= -127 and max(codes) <= 127
    return codes, h.f16(d)


def silu(value):
    if value >= 0:
        return value / (1 + math.exp(-value))
    e = math.exp(value)
    return value * e / (1 + e)


def raw_dot(values, coefficient):
    total = 0.0
    for value in values:
        total = h.f32(total + h.f32(value * coefficient))
    return total


def gate_up(row, hidden, gt, ut, profile, active, normalized=False, epsilon=1e-6):
    # Each direction needs its own discriminating data: the subsequent Q8
    # pack can erase a gate difference for some otherwise valid up scales.
    up_divisor = 8191 if (gt, ut) == (12, 8) else 8187
    initial = (-1 if row % 2 else 1) * (row + 1)
    x = 0.9921875 * (row + 1)
    if normalized:
        value = h.f32(initial / math.sqrt(initial * initial + epsilon) * (127 / 32))
        if gt == 1:
            xg = value
        else:
            codes, d = quantized([value] * 4, policy(profile, gt), active)
            xg = codes[0] * d
        if ut == 1:
            xu = value
        else:
            codes, d = quantized([value] * 4, policy(profile, ut), active)
            xu = codes[0] * d
    else:
        xg = xu = x
    gates = [
        (
            raw_dot([xg] * hidden, coefficient(gt, "gate", c, 2, active))
            if gt == 1
            else h.f32(
                xg * hidden * coefficient(gt, "gate", c, policy(profile, gt), active)
            )
        )
        for c in range(4)
    ]
    ups = [
        (
            raw_dot([xu] * hidden, coefficient(ut, "up", c, 2, active))
            if ut == 1
            else h.f32(
                xu
                * hidden
                * coefficient(ut, "up", c, policy(profile, ut), active, up_divisor)
            )
        )
        for c in range(4)
    ]
    return [h.f32(h.f32(silu(g)) * u) for g, u in zip(gates, ups)]


def final_values(
    row,
    hidden,
    ffn,
    tags,
    profile,
    active,
    epsilon=1e-6,
    *,
    split_q8_gate=False,
    ordinary_pair=False,
):
    gt, ut, dt = tags
    # With these uniform activation codes, the split-Q8 gate/up matches the
    # full F32 coefficient used by the canonical oracle. The compatible down
    # projection still quantizes under its original policy.
    gate_profile = 1 if split_q8_gate else profile
    if ordinary_pair:
        activated = ordinary_gate_up(row, hidden, gt, ut, True, epsilon)
    else:
        activated = gate_up(row, hidden, gt, ut, gate_profile, active, True, epsilon)
    if dt == 1:
        initial = (-1 if row % 2 else 1) * (row + 1)
        return [
            h.f32(
                initial
                + raw_dot(activated * (ffn // 4), coefficient(dt, "down", c, 2, active))
            )
            for c in range(4)
        ]
    codes, d = quantized(activated, policy(profile, dt), active)
    total = ffn // 4 * sum(codes)
    initial = (-1 if row % 2 else 1) * (row + 1)
    return [
        h.f32(
            initial
            + total * d * coefficient(dt, "down", c, policy(profile, dt), active)
        )
        for c in range(4)
    ]


def matrix_final_values(row, hidden, ffn, tags, profile, active, epsilon=1e-6):
    """Independent original typed-matrix math; not a classic-Q8 oracle."""
    assert tags == (12, 12, 14) and profile == 0
    activated = gate_up(row, hidden, 12, 12, profile, active, True, epsilon)
    maximum = max(map(abs, activated), default=0.0)
    exponent = math.frexp(maximum)[1] - 1 if maximum else 0
    shift = min(max(exponent - 13, 0), 100)
    scale, inverse = 2.0**-shift, 2.0**shift
    prepared = [h.f16(h.f32(value * scale)) for value in activated]
    initial = (-1 if row % 2 else 1) * (row + 1)
    results = []
    for channel in range(4):
        # Authored Q6 logical code1, subscale3 and encoded F16 d; original
        # donor half FMA on biased code33 with independently narrowed scale/bias.
        d = h.f16(h.f32((channel + 1) / 4093))
        combined = h.f32(3 * d)
        weight = h.f16(33 * h.f16(combined) + h.f16(-32 * combined))
        product = h.f32(math.fsum(prepared) * (ffn // 4) * weight)
        results.append(h.f32(initial + h.f32(product * inverse)))
    return results


def staged_coefficient(tag, role, channel):
    """Scalar decoded coefficient for the independent constant-code encoder."""
    factor = 4 - channel if role == "up" else channel + 1
    if tag == 1:
        return h.f16(factor * 3 / (8192 if role == "up" else 4096))
    d = h.f16(h.f32(factor / (8187 if role == "up" else 4093)))
    combined = h.f32(3 * d)
    if tag == 14:
        # Q6 code33, scale3 and bias-32: round both metadata operands
        # first, then one half FMA; this is not half(logical coefficient).
        return h.f16(33 * h.f16(combined) + h.f16(-32 * combined))
    return h.f16(combined)


def ordinary_gate_up(row, hidden, gt, ut, normalized=False, epsilon=1e-6):
    initial = (-1 if row % 2 else 1) * (row + 1)
    value = (
        h.f32(initial / math.sqrt(initial * initial + epsilon) * (127 / 32))
        if normalized
        else 0.9921875 * (row + 1)
    )
    x = h.f16(value)
    result = []
    for c in range(4):
        gate = h.f32(x * hidden * staged_coefficient(gt, "gate", c))
        up = h.f32(x * hidden * staged_coefficient(ut, "up", c))
        result.append(h.f32(h.f32(silu(gate)) * up))
    return result


def paired_ffn_values(row, hidden, ffn, tags, ordinary=True, epsilon=1e-6):
    """Independent ordinary half-packet/weight/SiLU/down/residual anchors."""
    gt, ut, dt = tags
    initial = (-1 if row % 2 else 1) * (row + 1)
    gated = (
        ordinary_gate_up(row, hidden, gt, ut, True, epsilon)
        if ordinary
        else gate_up(row, hidden, gt, ut, 1, 128, True, epsilon)
    )
    maximum = max(map(abs, gated), default=0.0)
    exponent = math.frexp(maximum)[1] - 1 if maximum else 0
    shift = min(max(exponent - 13, 0), 100)
    scale, inverse = 2.0**-shift, 2.0**shift
    prepared = [h.f16(h.f32(value * scale)) for value in gated]
    return [
        h.f32(
            initial
            + h.f32(
                h.f32(
                    math.fsum(prepared) * (ffn // 4) * staged_coefficient(dt, "down", c)
                )
                * inverse
            )
        )
        for c in range(4)
    ]


def readonly_checks(buffers):
    return "".join(
        f"      check.expect.bitwise actual(%{name}_owner) expected(%{name}_owner) : tensor<{size+guards}x{kind}>\n"
        for name, size, kind, guards in buffers
    )


def classic():
    hidden, ffn = (
        (
            pilot_case.get("hidden", pilot_case.get("output_width")),
            pilot_case.get("ffn", pilot_case.get("input_width")),
        )
        if pilot_case
        else (1024, 384 if mode == "block32_tail" else 256)
    )
    h.emit(
        f"config.def @loom_port.model.hidden_size = {hidden} : index\nconfig.def @loom_port.model.rms_epsilon = 0.000001 : f32\n"
    )
    # The reused normalization adapter also exports an unused public layer
    # wrapper. Satisfy that wrapper's strict-link facts without replacing it.
    h.emit(
        "config.def @loom_port.ffn.profile = 0 : index\n"
        "func.def public pure inline @loom_port.config.layer_ffn(%layer:index) -> (index,index,index,index,index,index,index) {\n"
        f"  %F = index.constant {ffn} : index\n"
        f"  %q4 = index.constant 12 : index\n  %down = index.constant {8 if mode == 'block32_tail' else 14} : index\n"
        f"  %gb = index.constant {extent(12, hidden, ffn)} : index\n"
        f"  %db = index.constant {extent(8 if mode == 'block32_tail' else 14, ffn, hidden)} : index\n"
        "  func.return %F,%q4,%q4,%down,%gb,%gb,%db : index,index,index,index,index,index,index\n}\n"
    )
    h.emit(
        "template.decl @loom_port.ffn(%E:index,%F:index,%T:index,%phase:index,%profile:index,%epsilon:f32,%gt:index,%ut:index,%dt:index,%gb:index,%ub:index,%db:index,%residual:buffer,%count:buffer,%gamma:view<[%E]xf32>,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%down:view<[%db]xi8>)\n"
    )
    tuples = [
        (0, (12, 12, 14)),
        (0, (12, 14, 14)),
        (0, (8, 8, 8)),
        (0, (8, 12, 14)),
        (0, (12, 8, 8)),
        (1, (12, 13, 14)),
        (1, (13, 12, 14)),
        (1, (14, 12, 8)),
        (0, (1, 1, 1)),
        (1, (1, 8, 1)),
    ]
    if mode == "q1":
        tuples = [
            (0, (41, 12, 14)),
            (1, (12, 41, 14)),
            (1, (12, 13, 41)),
            (1, (41, 41, 41)),
        ]
    if mode == "block32_tail":
        tuples = [(0, (12, 12, 8))]
    if mode == "classic_q4":
        tuples = [(0, (2, 2, 2)), (0, (2, 2, 3)), (1, (3, 2, 3))]
    if pilot_case:
        tuples = [
            (
                pilot_case.get("profile", 0),
                tuple(pilot_case.get("tags", (12, 12, 14))),
            )
        ]
    if mode in ("paired_ffn", "exact_ffn"):
        tuples = [
            (0, tags)
            for tags in ((2, 2, 3), (13, 13, 14), (14, 12, 14), (8, 8, 8), (1, 1, 1))
        ]
        if pilot_case:
            tuples = [
                (
                    pilot_case.get("profile", 0),
                    tuple(pilot_case.get("tags", (12, 12, 14))),
                )
            ]
        h.emit(
            "template.decl @llm.ffn.matrix_swiglu(%T:index,%E:index,%F:index,%epsilon:f32,%gt:index,%ut:index,%dt:index,%gb:index,%ub:index,%db:index,%residual:buffer,%count:buffer,%gamma:view<[%E]xf32>,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%down:view<[%db]xi8>)\n"
        )
    weight_banks = {}
    for profile, tags in tuples:
        gt, ut, dt = tags
        cases = [(1, 1), (17, 0), (17, 1), (17, 17)]
        if (profile, tags) in ((0, (12, 12, 14)), (0, (8, 12, 14)), (1, (12, 13, 14))):
            cases += [(rows, active) for rows in (8, 16, 64) for active in (0, 1, rows)]
        if 1 in tags:
            cases += [(rows, active) for rows in (8, 64) for active in (0, 1, rows)]
        if pilot_case:
            rows = pilot_case["rows"]
            cases = (
                [(rows, rows)]
                if mode == "exact_ffn"
                else [(rows, 0), (rows, 1), (rows, rows)]
            )
        if mode == "paired_ffn":
            cases = (
                [(17, a) for a in (0, 1, 16, 17, 18, 64, 65, -1)]
                + [(129, a) for a in (128, 129, 130)]
                + [(64, 64)]
            )
        phased_cases = [(rows, active, 1 if rows == 1 else 0) for rows, active in cases]
        if 1 in tags and mode != "paired_ffn":
            phased_cases.append((1, 1, 0))
        for rows, active, phase in phased_cases:
            split_q8_gate = (
                phase == 0
                and rows <= 16
                and profile == 0
                and gt == ut == 12
                and dt in (12, 14)
            )
            safe_active = active if 0 <= active <= rows else 0
            # The legacy decode route has an existing nonempty precondition.
            name = f"independent_p{profile}_{gt}_{ut}_{dt}_t{rows}_a{active}"
            if rows == 1 and phase == 0:
                name += "_prefill"
            gb, ub, db = (
                extent(gt, hidden, ffn),
                extent(ut, hidden, ffn),
                extent(dt, ffn, hidden),
            )
            init = (
                h.prefix()
                + f"  %F = index.constant {ffn} : index\n  %gate_row = index.cmp ult, %channel, %F : index\n  scf.if %gate_row {{\n"
            )
            up_divisor = 8191 if (gt, ut) == (12, 8) else 8187
            init += (
                weight_body(gt, hidden, "gate", "gate", "g")
                + weight_body(ut, hidden, "up", "up", "u", up_divisor)
                + "  }\n"
            )
            state_guard = f"  %H = index.constant {hidden} : index\n  %state_row = index.cmp ult, %channel, %H : index\n  scf.if %state_row {{\n"
            init += state_guard
            init += weight_body(dt, ffn, "down", "down", "d")
            weights = init + "  }\n"
            state = f"  %gamma_v = buffer.view %gamma[%origin] : buffer -> view<{hidden}xf32>\n  %gamma_f = scalar.constant 3.96875 : f32\n  view.store %gamma_f,%gamma_v[%channel] : f32,view<{hidden}xf32>\n"
            if mode == "exact_ffn" and safe_active == rows:
                state += (
                    h.input_body(rows, hidden, True)
                    .replace("%input", "%residual")
                    .replace("scalar.constant 0.9921875", "scalar.constant 1.0")
                )
            else:
                state += f"  %residual_v = buffer.view %residual[%origin] : buffer -> view<{rows}x{hidden}xf32>\n  %nanbits = scalar.constant 2143289344 : i32\n  %nan = scalar.bitcast %nanbits : i32 to f32\n"
                for row in range(rows):
                    value = (-1 if row % 2 else 1) * (row + 1)
                    state += f"  %r{row} = scalar.constant {float(value)} : f32\n  view.store {'%r'+str(row) if row<safe_active else '%nan'},%residual_v[{row},%channel] : f32,view<{rows}x{hidden}xf32>\n"
            state += "  }\n"
            init += state
            h.kernel(
                name + ".init",
                max(hidden, ffn),
                "%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer",
                init,
            )
            if mode == "classic":
                # Each case owns distinct weight and state buffers. Construct
                # weights once per trial without copying their large bodies
                # into every case's CPU initializer or adding per-channel calls.
                channel_id = "  %channel = kernel.workgroup.id<x> : index\n"
                channels = max(hidden, ffn)
                if weights not in weight_banks:
                    bank = f"fixture.classic.weight_bank.{len(weight_banks)}"
                    weight_banks[weights] = bank
                    body = weights.replace(channel_id, "")
                    h.emit(f"""func.def @{bank}(%gate:buffer,%up:buffer,%down:buffer) {{
  %first_channel = index.constant 0 : index
  %channel_step = index.constant 1 : index
  %channel_limit = index.constant {channels} : index
  scf.for %channel0 = [%first_channel to %channel_limit step %channel_step] {{
    %channel = index.assume %channel0 [range(%channel0, 0, {channels-1})] : index
{body}  }}
  func.return
}}
""")
                bank = weight_banks[weights]
                body = (h.prefix() + state_guard + state).replace(channel_id, "")
                h.emit(
                    f"""func.def @{name}.state.body(%channel0:index,%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer) {{
  %channel = index.assume %channel0 [range(%channel0, 0, {channels-1})] : index
{body}  func.return
}}
func.def @reference.{name}.init(%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer) {{
  func.call @{bank}(%gate,%up,%down) : (buffer,buffer,buffer) -> ()
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {channels} : index
  scf.for %channel = [%zero to %end step %one] {{
    func.call @{name}.state.body(%channel,%gate,%up,%down,%gamma,%residual) : (index,buffer,buffer,buffer,buffer,buffer) -> ()
  }}
  func.return
}}
"""
                )
            else:
                h.reference(
                    name + ".init",
                    max(hidden, ffn),
                    "%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer",
                    f"    func.call @{name}.init.body(%channel,%gate,%up,%down,%gamma,%residual) : (index,buffer,buffer,buffer,buffer,buffer) -> ()",
                )
            (
                h.kernel(
                    "test.expected." + name,
                    hidden,
                    "%residual:buffer",
                    h.prefix()
                    + (
                        oracle_table(
                            name,
                            safe_active,
                            hidden,
                            "residual",
                            [
                                final_values(
                                    r,
                                    hidden,
                                    ffn,
                                    tags,
                                    profile,
                                    safe_active,
                                )
                                for r in range(safe_active)
                            ],
                        )
                        if mode == "exact_ffn"
                        else h.store_pattern(
                            safe_active,
                            hidden,
                            "residual",
                            [
                                (
                                    matrix_final_values(
                                        r, hidden, ffn, tags, profile, active
                                    )
                                    if mode == "projection_pilot"
                                    else (
                                        paired_ffn_values(r, hidden, ffn, tags)
                                        if mode == "paired_ffn"
                                        else final_values(
                                            r,
                                            hidden,
                                            ffn,
                                            tags,
                                            profile,
                                            active,
                                            split_q8_gate=split_q8_gate,
                                            # The paired F16 staging is chosen by
                                            # capacity, even for one live row.
                                            ordinary_pair=(
                                                mode == "block32_tail" and rows > 16
                                            ),
                                        )
                                    )
                                )
                                for r in range(safe_active)
                            ],
                            "expected",
                        )
                    ),
                )
                if safe_active
                else None
            )
            if safe_active:
                h.reference(
                    name,
                    hidden,
                    "%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer,%count:buffer",
                    f"    func.call @test.expected.{name}.body(%channel,%residual) : (index,buffer) -> ()",
                )
            else:
                h.emit(
                    f"func.def @reference.{name}(%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer,%count:buffer) {{ func.return }}\n"
                )
            ffn_call = "  template.apply<@loom_port.ffn>(%E,%F,%T,%phase,%profile,%epsilon,%gt,%ut,%dt,%gb,%ub,%db,%residual,%count,%gamma_view,%g,%u,%d) : (index,index,index,index,index,f32,index,index,index,index,index,index,buffer,buffer,view<[%E]xf32>,view<[%gb]xi8>,view<[%ub]xi8>,view<[%db]xi8>)"
            if mode == "paired_ffn":
                ffn_call = "  template.apply<@llm.ffn.matrix_swiglu>(%T,%E,%F,%epsilon,%gt,%ut,%dt,%gb,%ub,%db,%residual,%count,%gamma_view,%g,%u,%d) : (index,index,index,f32,index,index,index,index,index,index,buffer,buffer,view<[%E]xf32>,view<[%gb]xi8>,view<[%ub]xi8>,view<[%db]xi8>)"
            h.emit(
                f"""command.def @{name}.actual() launch(%gate:buffer,%up:buffer,%down:buffer,%gamma:buffer,%residual:buffer,%count:buffer) {{
  %E = index.constant {hidden} : index
  %F = index.constant {ffn} : index
  %T = index.constant {rows} : index
  %phase = index.constant {phase} : index
  %profile = index.constant {profile} : index
  %gt = index.constant {gt} : index
  %ut = index.constant {ut} : index
  %dt = index.constant {dt} : index
  %gb = index.constant {gb} : index
  %ub = index.constant {ub} : index
  %db = index.constant {db} : index
  %origin = index.constant 0 : offset
  %epsilon = scalar.constant 0.000001 : f32
  %g = buffer.view %gate[%origin] : buffer -> view<[%gb]xi8>
  %u = buffer.view %up[%origin] : buffer -> view<[%ub]xi8>
  %d = buffer.view %down[%origin] : buffer -> view<[%db]xi8>
  %gamma_view = buffer.view %gamma[%origin] : buffer -> view<[%E]xf32>
{ffn_call}
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
"""
            )
            readonly = [
                ("gate", gb, "i8", 512),
                ("up", ub, "i8", 512),
                ("down", db, "i8", 512),
                ("gamma", hidden, "f32", 8),
            ]
            for buffer, size, kind, guards in readonly + [
                ("residual", rows * hidden, "f32", 8)
            ]:
                offset = 256 if kind == "i8" else 16
                fill = -23 if kind == "i8" else -99.0
                h.emit(
                    f"    %{buffer}_owner = check.generate.fill value({fill}) : tensor<{size+guards}x{kind}>\n    %{buffer} = check.tensor.view %{buffer}_owner offset({offset}) : tensor<{size+guards}x{kind}> -> tensor<{size}x{kind}>\n"
                )
            h.emit(
                f"    %prefix = check.tensor.view %residual_owner offset(0) : tensor<{rows*hidden+8}xf32> -> tensor<4xf32>\n    %suffix = check.tensor.view %residual_owner offset({(rows*hidden+4)*4}) : tensor<{rows*hidden+8}xf32> -> tensor<4xf32>\n    %count = check.generate.fill value({active}) : tensor<3xi32>\n    check.generate<@reference.{name}.init>(%gate,%up,%down,%gamma,%residual) : (tensor<{gb}xi8>,tensor<{ub}xi8>,tensor<{db}xi8>,tensor<{hidden}xf32>,tensor<{rows*hidden}xf32>) -> ()\n"
            )
            if 0 <= active < rows:
                h.emit(
                    f"    %inactive = check.tensor.view %residual offset({active*hidden*4}) : tensor<{rows*hidden}xf32> -> tensor<{(rows-active)*hidden}xf32>\n"
                )
            types = f"tensor<{gb}xi8>,tensor<{ub}xi8>,tensor<{db}xi8>,tensor<{hidden}xf32>,tensor<{rows*hidden}xf32>,tensor<3xi32>"
            relative_tolerance = 0.0005 if mode == "exact_ffn" else 0.0001
            h.emit(
                f"    check.compare<@{name}.actual,@reference.{name}>(%gate,%up,%down,%gamma,%residual,%count) : ({types}) -> () {{\n      check.expect.approximate actual(%residual_owner) expected(%residual_owner) atol(0.0001) rtol({relative_tolerance}) nan(same) : tensor<{rows*hidden+8}xf32>,tensor<{rows*hidden+8}xf32>\n      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>\n      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>\n      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>\n"
                + readonly_checks(readonly)
            )
            if mode == "paired_ffn" and not 0 <= active <= rows:
                h.emit(
                    f"      check.expect.bitwise actual(%residual_owner) expected(%residual_owner) : tensor<{rows*hidden+8}xf32>\n"
                )
            if 0 <= active < rows:
                h.emit(
                    f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(rows-active)*hidden}xf32>\n"
                )
            h.emit("    }\n  }\n  check.return\n}\n")
            if mode == "exact_ffn":
                h.emit(f"check.benchmark<@{name}.witness> @bench_{name}\n")


def live_qwen(matrix=False, q5_pair=False):
    hidden, ffn, bank = (1024, 3584, 16777216) if matrix else (1024, 256, 2097152)
    words, groups = bank // 4, bank // 4 // 256
    pairs = (
        ((13, 13),)
        if q5_pair
        else (((12, 12),) if matrix else ((6, 6), (8, 8), (6, 13)))
    )
    for key, value in (
        ("hidden_size", hidden),
        ("ffn_size", ffn),
        ("projection_implementation", 1),
        ("ffn_row_bytes", ffn * 4),
        ("ffn_capacity_bytes", 512 * ffn * 4),
        ("hidden_capacity_bytes", 512 * hidden * 4),
        ("hidden_q8_capacity_bytes", 512 * hidden // 128 * 144),
        ("hidden_q8_depth4_bytes", 4 * hidden // 128 * 144),
    ):
        name = (
            "loom_port.model.hidden_size"
            if key == "hidden_size"
            else "qwen.model." + key
        )
        h.emit(f"config.def @{name} = {value} : index\n")
    h.emit(
        "command.decl @qwen38_ffn_gate_up_prefill(%T:index,%S:index,%layer:index,%depth:index,%spans:index) launch(%root:buffer,%input:buffer,%count:buffer,%output:buffer)\n"
    )
    h.emit(
        "func.def public pure inline @loom_port.config.layer_ffn(%layer:index) -> (index,index,index,index,index,index,index) {\n  %zero = index.constant 0 : index\n  %one = index.constant 1 : index\n  %first = index.cmp eq,%layer,%zero : index\n  %second = index.cmp eq,%layer,%one : index\n"
    )
    fields = [
        (ffn, ffn, ffn),
        (pairs[0][0],) * 3 if matrix else (6, 8, 6),
        (pairs[0][1],) * 3 if matrix else (6, 8, 13),
        (14, 12, 13) if matrix else (14, 14, 14),
        tuple(extent(gt, hidden, ffn) for gt, _ in (pairs * 3 if matrix else pairs)),
        tuple(extent(ut, hidden, ffn) for _, ut in (pairs * 3 if matrix else pairs)),
        (
            tuple(extent(tag, ffn, hidden) for tag in (14, 12, 13))
            if matrix
            else (extent(14, ffn, hidden),) * 3
        ),
    ]
    for i, values in enumerate(fields):
        for j, value in enumerate(values):
            h.emit(f"  %f{i}_{j} = index.constant {value} : index\n")
        h.emit(
            f"  %later{i} = scf.select %second,%f{i}_1,%f{i}_2 : index\n  %field{i} = scf.select %first,%f{i}_0,%later{i} : index\n"
        )
    h.emit(
        "  func.return "
        + ",".join(f"%field{i}" for i in range(7))
        + " : "
        + ",".join(["index"] * 7)
        + "\n}\n"
    )
    # Integer-only before/after comparison proves public-command parameter
    # reads without relying on the test harness's opaque parameter placement.
    for action in ("snapshot", "unchanged"):
        args = "%root:buffer,%before:buffer" + (
            ",%flags:buffer" if action == "unchanged" else ""
        )
        h.emit(f"""kernel.def @live_qwen.{action}() {{
  %groups = index.constant {groups} : index
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch({args}) {{
  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %threads = index.constant 256 : index
  %base = index.mul %group,%threads : index
  %i = index.add %base,%lane : index
  %origin = index.constant 0 : offset
  %root_v = buffer.view %root[%origin] : buffer -> view<{words}xi32>
  %before_v = buffer.view %before[%origin] : buffer -> view<{words}xi32>
  %actual = view.load %root_v[%i] : view<{words}xi32> -> i32
""")
        if action == "snapshot":
            h.emit(f"  view.store %actual,%before_v[%i] : i32,view<{words}xi32>\n")
        else:
            h.emit(f"""  %expected = view.load %before_v[%i] : view<{words}xi32> -> i32
  %different = scalar.cmpi ne,%actual,%expected : i32
  %flag = scalar.extui %different : i1 to i32
  %sum = kernel.workgroup.reduce<addi> %flag : i32
  %zero = index.constant 0 : index
  %first = index.cmp eq,%lane,%zero : index
  scf.if %first {{
    %flags_v = buffer.view %flags[%origin] : buffer -> view<{groups}xi32>
    view.store %sum,%flags_v[%group] : i32,view<{groups}xi32>
  }}
""")
        h.emit("  kernel.return\n}\n")
    for layer, (gt, ut) in enumerate(pairs):
        gb, ub = extent(gt, hidden, ffn), extent(ut, hidden, ffn)
        h.kernel(
            f"live_qwen.weights{layer}",
            ffn,
            "%gate:buffer,%up:buffer",
            h.prefix()
            + (
                h.weight_body(gt, hidden, "gate", "gate", "g")
                if matrix
                else weight_body(gt, hidden, "gate", "gate", "g")
            )
            + (
                h.weight_body(ut, hidden, "up", "up", "u")
                if matrix
                else weight_body(ut, hidden, "up", "up", "u")
            ),
        )
        for rows in ((16, 17, 64, 128) if matrix else (1, 3, 16, 17, 64)):
            for active in (
                sorted({1, rows - 1, rows})
                if matrix and rows > 16
                else (sorted({rows}) if matrix else sorted({0, 1, rows}))
            ):
                name = f"live_qwen_{gt}_{ut}_t{rows}_a{active}"

                def expected_gate(row):
                    if not matrix:
                        # This fixture passes spans0, outside the public
                        # contiguous-input route even when ordinary math fits.
                        return gate_up(row, hidden, gt, ut, 1, active)
                    x = 0.9921875 * (row + 1)
                    if rows > 16:
                        x = h.f16(x)
                    return [
                        h.f32(
                            h.f32(silu(h.f32(x * hidden * (c + 1) / 4096)))
                            * h.f32(x * hidden * (4 - c) / 8192)
                        )
                        for c in range(4)
                    ]

                inactive_view = (
                    f"    %inactive = check.tensor.view %output offset({active*ffn*4}) : tensor<{512*ffn}xf32> -> tensor<{(rows-active)*ffn}xf32>\n"
                    if active < rows
                    else ""
                )
                inactive_check = (
                    f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(rows-active)*ffn}xf32>\n"
                    if active < rows
                    else ""
                )
                init = (
                    h.prefix()
                    + f"  %x = buffer.view %input[%origin] : buffer -> view<{rows}x{hidden}xf32>\n  %bits = scalar.constant 2143289344 : i32\n  %nan = scalar.bitcast %bits : i32 to f32\n"
                )
                for row in range(rows):
                    init += f"  %v{row} = scalar.constant {h.fp(0.9921875*(row+1))} : f32\n  view.store {'%v'+str(row) if row<active else '%nan'},%x[{row},%channel] : f32,view<{rows}x{hidden}xf32>\n"
                h.kernel(name + ".input", hidden, "%input:buffer", init)
                h.reference(
                    name + ".input",
                    hidden,
                    "%input:buffer",
                    f"    func.call @{name}.input.body(%channel,%input) : (index,buffer) -> ()",
                )
                expected = h.prefix() + h.store_pattern(
                    rows,
                    ffn,
                    "output",
                    [
                        (expected_gate(r) if r < active else [0.0] * 4)
                        for r in range(rows)
                    ],
                    "answer",
                )
                h.kernel("test.expected." + name, ffn, "%output:buffer", expected)
                h.reference(
                    name,
                    ffn,
                    "%root:buffer,%input:buffer,%count:buffer,%output:buffer,%flags:buffer",
                    f"    func.call @test.expected.{name}.body(%channel,%output) : (index,buffer) -> ()",
                )
                # Separate flags oracle: expected command leaves root opaque,
                # but requires zero mismatches in every 256-word block.
                h.emit(
                    f"""func.def @{name}.expected(%root:buffer,%input:buffer,%count:buffer,%output:buffer,%flags:buffer) {{
  func.call @reference.{name}(%root,%input,%count,%output,%flags) : (buffer,buffer,buffer,buffer,buffer) -> ()
  %origin = index.constant 0 : offset
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %end = index.constant {groups} : index
  %z = scalar.constant 0 : i32
  %f = buffer.view %flags[%origin] : buffer -> view<{groups}xi32>
  scf.for %i = [%zero to %end step %one] {{ view.store %z,%f[%i] : i32,view<{groups}xi32> }}
  func.return
}}
command.def @{name}.actual() launch(%root:buffer,%input:buffer,%count:buffer,%output:buffer,%flags:buffer) {{
  %layer = index.constant {layer} : index
  %T = index.constant {rows} : index
  %zero = index.constant 0 : index
  %gb = index.constant {gb} : index
  %ub = index.constant {ub} : index
  %gate = command.parameter %root,"blk.{{}}.ffn_gate.weight"[%layer] : view<[%gb]xi8>
  %up = command.parameter %root,"blk.{{}}.ffn_up.weight"[%layer] : view<[%ub]xi8>
  kernel.launch @live_qwen.weights{layer}[](%gate,%up) : [](view<[%gb]xi8>,view<[%ub]xi8>)
  %bytes = index.constant {bank} : offset
  %before = buffer.alloca<global> align(256) %bytes : buffer
  kernel.launch @live_qwen.snapshot[](%root,%before) : [](buffer,buffer)
  %spans = index.constant {1 if matrix else 0} : index
  command.launch @qwen38_ffn_gate_up_prefill[%T,%T,%layer,%zero,%spans](%root,%input,%count,%output) : [index,index,index,index,index](buffer,buffer,buffer,buffer)
  kernel.launch @live_qwen.unchanged[](%root,%before,%flags) : [](buffer,buffer,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %root_owner = check.generate.fill value(77) : tensor<{bank+512}xi8>
    %root = check.tensor.view %root_owner offset(256) : tensor<{bank+512}xi8> -> tensor<{bank}xi8>
    %root_prefix = check.tensor.view %root_owner offset(0) : tensor<{bank+512}xi8> -> tensor<256xi8>
    %root_suffix = check.tensor.view %root_owner offset({bank+256}) : tensor<{bank+512}xi8> -> tensor<256xi8>
    %input_owner = check.generate.fill value(-777.0) : tensor<{rows*hidden+8}xf32>
    %input = check.tensor.view %input_owner offset(16) : tensor<{rows*hidden+8}xf32> -> tensor<{rows*hidden}xf32>
    check.generate<@reference.{name}.input>(%input) : (tensor<{rows*hidden}xf32>) -> ()
    %count = check.generate.fill value({active}) : tensor<3xi32>
    %owner = check.generate.fill value(-99.0) : tensor<{512*ffn+8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{512*ffn+8}xf32> -> tensor<{512*ffn}xf32>
    %prefix = check.tensor.view %owner offset(0) : tensor<{512*ffn+8}xf32> -> tensor<4xf32>
    %suffix = check.tensor.view %owner offset({(512*ffn+4)*4}) : tensor<{512*ffn+8}xf32> -> tensor<4xf32>
    %tail = check.tensor.view %output offset({rows*ffn*4}) : tensor<{512*ffn}xf32> -> tensor<{(512-rows)*ffn}xf32>
    %flags = check.generate.fill value(-1) : tensor<{groups}xi32>
{inactive_view}
    check.compare<@{name}.actual,@{name}.expected>(%root,%input,%count,%output,%flags) : (tensor<{bank}xi8>,tensor<{rows*hidden}xf32>,tensor<3xi32>,tensor<{512*ffn}xf32>,tensor<{groups}xi32>) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{512*ffn+8}xf32>,tensor<{512*ffn+8}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail) : tensor<{(512-rows)*ffn}xf32>
      check.expect.bitwise actual(%root_prefix) expected(%root_prefix) : tensor<256xi8>
      check.expect.bitwise actual(%root_suffix) expected(%root_suffix) : tensor<256xi8>
      check.expect.bitwise actual(%flags) expected(%flags) : tensor<{groups}xi32>
      check.expect.bitwise actual(%input_owner) expected(%input_owner) : tensor<{rows*hidden+8}xf32>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
{inactive_check}
    }}
  }}
  check.return
}}
"""
                )


def live_qwen_down():
    hidden, ffn, bank = 1024, 3584, 16777216
    groups = bank // 1024
    h.emit(
        "command.decl @qwen38_ffn_down_prefill(%T:index,%S:index,%layer:index,%depth:index,%spans:index) launch(%root:buffer,%count:buffer,%input:buffer,%output:buffer)\n"
    )
    for layer, tag in enumerate((14, 12, 13)):
        wb = extent(tag, ffn, hidden)
        h.kernel(
            f"qwen_down.weights{layer}",
            hidden,
            "%weight:buffer",
            h.prefix() + h.weight_body(tag, ffn, "down", "weight", "d"),
        )
        for rows, active, depth, spans in [
            (16, 16, 0, 1),
            (17, 1, 0, 1),
            (17, 16, 0, 1),
            (17, 17, 0, 1),
            (64, 1, 0, 1),
            (64, 63, 0, 1),
            (64, 64, 0, 1),
            (128, 1, 0, 1),
            (128, 127, 0, 1),
            (128, 128, 0, 1),
            (17, 1, 1, 1),
            (17, 1, 0, 0),
        ]:
            matrix = tag in (12, 14) and rows > 16 and depth == 0 and spans == 1
            name = f"qwen_down_q{tag}_t{rows}_a{active}_d{depth}_s{spans}"
            h.kernel(
                name + ".input",
                ffn,
                "%input:buffer",
                h.prefix() + h.input_body(rows, ffn, True),
            )
            h.reference(
                name + ".input",
                ffn,
                "%input:buffer",
                f"    func.call @{name}.input.body(%channel,%input) : (index,buffer) -> ()",
            )
            answers = []
            for r in range(rows):
                x = (-1 if r % 2 else 1) * 0.9921875 * (r + 1)
                product_x = h.f16(x) if matrix else x
                answers.append(
                    [
                        h.f32(
                            -99.0
                            + (
                                product_x * ffn * (c + 1) / 4096
                                if not matrix or r < active
                                else 0.0
                            )
                        )
                        for c in range(4)
                    ]
                )
            h.kernel(
                "test.expected." + name,
                hidden,
                "%output:buffer",
                h.prefix() + h.store_pattern(rows, hidden, "output", answers, "answer"),
            )
            h.reference(
                name,
                hidden,
                "%root:buffer,%input:buffer,%count:buffer,%output:buffer,%flags:buffer",
                f"    func.call @test.expected.{name}.body(%channel,%output) : (index,buffer) -> ()",
            )
            inactive_view = (
                f"    %inactive=check.tensor.view %output offset({active*hidden*4}) : tensor<{512*hidden}xf32> -> tensor<{(rows-active)*hidden}xf32>\n"
                if matrix and active < rows
                else ""
            )
            inactive_check = (
                f"      check.expect.bitwise actual(%inactive) expected(%inactive) : tensor<{(rows-active)*hidden}xf32>\n"
                if matrix and active < rows
                else ""
            )
            h.emit(
                f"""func.def @{name}.expected(%root:buffer,%input:buffer,%count:buffer,%output:buffer,%flags:buffer) {{
  func.call @reference.{name}(%root,%input,%count,%output,%flags) : (buffer,buffer,buffer,buffer,buffer) -> ()
  %origin=index.constant 0:offset
  %zero=index.constant 0:index
  %one=index.constant 1:index
  %end=index.constant {groups}:index
  %z=scalar.constant 0:i32
  %f=buffer.view %flags[%origin] : buffer -> view<{groups}xi32>
  scf.for %i=[%zero to %end step %one] {{ view.store %z,%f[%i] : i32,view<{groups}xi32> }}
  func.return
}}
command.def @{name}.actual() launch(%root:buffer,%input:buffer,%count:buffer,%output:buffer,%flags:buffer) {{
  %layer=index.constant {layer}:index
  %T=index.constant {rows}:index
  %schedule=index.constant 512:index
  %depth=index.constant {depth}:index
  %spans=index.constant {spans}:index
  %wb=index.constant {wb}:index
  %weight=command.parameter %root,"blk.{{}}.ffn_down.weight"[%layer] : view<[%wb]xi8>
  kernel.launch @qwen_down.weights{layer}[](%weight) : [](view<[%wb]xi8>)
  %bytes=index.constant {bank}:offset
  %before=buffer.alloca<global> align(256) %bytes:buffer
  kernel.launch @live_qwen.snapshot[](%root,%before) : [](buffer,buffer)
  command.launch @qwen38_ffn_down_prefill[%T,%schedule,%layer,%depth,%spans](%root,%count,%input,%output) : [index,index,index,index,index](buffer,buffer,buffer,buffer)
  kernel.launch @live_qwen.unchanged[](%root,%before,%flags) : [](buffer,buffer,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
    %root_owner=check.generate.fill value(77) : tensor<{bank+512}xi8>
    %root=check.tensor.view %root_owner offset(256) : tensor<{bank+512}xi8> -> tensor<{bank}xi8>
    %root_prefix=check.tensor.view %root_owner offset(0) : tensor<{bank+512}xi8> -> tensor<256xi8>
    %root_suffix=check.tensor.view %root_owner offset({bank+256}) : tensor<{bank+512}xi8> -> tensor<256xi8>
    %input=check.generate.fill value(-777.0) : tensor<{rows*ffn}xf32>
    check.generate<@reference.{name}.input>(%input) : (tensor<{rows*ffn}xf32>) -> ()
    %count=check.generate.fill value({active}) : tensor<3xi32>
    %owner=check.generate.fill value(-99.0) : tensor<{512*hidden+8}xf32>
    %output=check.tensor.view %owner offset(16) : tensor<{512*hidden+8}xf32> -> tensor<{512*hidden}xf32>
    %prefix=check.tensor.view %owner offset(0) : tensor<{512*hidden+8}xf32> -> tensor<4xf32>
    %suffix=check.tensor.view %owner offset({(512*hidden+4)*4}) : tensor<{512*hidden+8}xf32> -> tensor<4xf32>
    %tail=check.tensor.view %output offset({rows*hidden*4}) : tensor<{512*hidden}xf32> -> tensor<{(512-rows)*hidden}xf32>
    %flags=check.generate.fill value(-1) : tensor<{groups}xi32>
{inactive_view}    check.compare<@{name}.actual,@{name}.expected>(%root,%input,%count,%output,%flags) : (tensor<{bank}xi8>,tensor<{rows*ffn}xf32>,tensor<3xi32>,tensor<{512*hidden}xf32>,tensor<{groups}xi32>) -> () {{
      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0005) nan(same) : tensor<{512*hidden+8}xf32>,tensor<{512*hidden+8}xf32>
      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>
      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>
      check.expect.bitwise actual(%tail) expected(%tail) : tensor<{(512-rows)*hidden}xf32>
      check.expect.bitwise actual(%root_prefix) expected(%root_prefix) : tensor<256xi8>
      check.expect.bitwise actual(%root_suffix) expected(%root_suffix) : tensor<256xi8>
      check.expect.bitwise actual(%flags) expected(%flags) : tensor<{groups}xi32>
      check.expect.bitwise actual(%input) expected(%input) : tensor<{rows*ffn}xf32>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
{inactive_check}    }}
  }}
  check.return
}}
"""
            )


def mixed_matrix(tiny=False):
    hidden, ffn = 1024, 256
    h.emit(
        "template.decl @llm.projection.gated_matrix(%T:index,%E:index,%F:index,%gt:index,%ut:index,%gb:index,%ub:index,%count:buffer,%input:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)\n"
    )
    pairs = ((12, 14),) if tiny else ((12, 14), (13, 12))
    cases = (
        ((1, 1),)
        if tiny
        else ((1, 1), (17, 0), (17, 1), (17, 17), (64, 0), (64, 1), (64, 64))
    )
    for gt, ut in pairs:
        gb, ub = extent(gt, hidden, ffn), extent(ut, hidden, ffn)
        for rows, active in cases:
            padded = rows if rows <= 16 else (rows + 63) // 64 * 64
            name = f"mixed_matrix_{gt}_{ut}_t{rows}_a{active}"
            init = (
                h.prefix()
                + f"  %F = index.constant {ffn} : index\n  %weight_row = index.cmp ult,%channel,%F : index\n  scf.if %weight_row {{\n"
            )
            # Weights stage exactly in F16. Input values are dyadic but rows
            # beyond16 can require an extra mantissa bit, so each operand's
            # independent oracle must retain its selected preparation route.
            init += weight_body(gt, hidden, "gate", "gate", "g").replace(
                "scalar.constant 4093.0", "scalar.constant 4096.0"
            )
            init += weight_body(ut, hidden, "up", "up", "u", 8192) + "  }\n"
            init += f"  %x = buffer.view %input[%origin] : buffer -> view<{rows}x{hidden}xf32>\n  %bits = scalar.constant 2143289344 : i32\n  %nan = scalar.bitcast %bits : i32 to f32\n"
            for row in range(rows):
                init += f"  %v{row} = scalar.constant {h.fp(0.9921875*(row+1))} : f32\n  view.store {'%v'+str(row) if row<active else '%nan'},%x[{row},%channel] : f32,view<{rows}x{hidden}xf32>\n"
            h.kernel(
                name + ".init", hidden, "%input:buffer,%gate:buffer,%up:buffer", init
            )
            h.reference(
                name + ".init",
                hidden,
                "%input:buffer,%gate:buffer,%up:buffer",
                f"    func.call @{name}.init.body(%channel,%input,%gate,%up) : (index,buffer,buffer,buffer) -> ()",
            )
            anchors = []
            # Promoted typed publication defines every valid inactive row
            # through physical P; short rows retain their original C extent.
            for row in range(padded):
                x = 0.9921875 * (row + 1)
                gx = h.f16(x) if rows > 16 else x
                ux = h.f16(x) if rows > 16 else x
                anchors.append(
                    [
                        h.f32(
                            h.f32(silu(h.f32(gx * hidden * 3 * (c + 1) / 4096)))
                            * h.f32(ux * hidden * 3 * (4 - c) / 8192)
                        )
                        for c in range(4)
                    ]
                    if row < active
                    else [0.0] * 4
                )
            h.kernel(
                "test.expected." + name,
                ffn,
                "%output:buffer",
                h.prefix() + h.store_pattern(padded, ffn, "output", anchors, "answer"),
            )
            h.reference(
                name,
                ffn,
                "%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer",
                f"    func.call @test.expected.{name}.body(%channel,%output) : (index,buffer) -> ()",
            )
            h.emit(
                f"""command.def @{name}.actual() launch(%input:buffer,%gate:buffer,%up:buffer,%count:buffer,%output:buffer) {{
  %T = index.constant {rows} : index
  %E = index.constant {hidden} : index
  %F = index.constant {ffn} : index
  %gt = index.constant {gt} : index
  %ut = index.constant {ut} : index
  %gb = index.constant {gb} : index
  %ub = index.constant {ub} : index
  %origin = index.constant 0 : offset
  %g = buffer.view %gate[%origin] : buffer -> view<[%gb]xi8>
  %u = buffer.view %up[%origin] : buffer -> view<[%ub]xi8>
  template.apply<@llm.projection.gated_matrix>(%T,%E,%F,%gt,%ut,%gb,%ub,%count,%input,%g,%u,%output) : (index,index,index,index,index,index,index,buffer,buffer,view<[%gb]xi8>,view<[%ub]xi8>,buffer)
  command.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial:index,%entropy:check.entropy) {{
"""
            )
            readonly = [
                ("input", rows * hidden, "f32", 8),
                ("gate", gb, "i8", 512),
                ("up", ub, "i8", 512),
            ]
            for buffer, size, kind, guards in readonly:
                offset = 256 if kind == "i8" else 16
                fill = -23 if kind == "i8" else -777.0
                h.emit(
                    f"    %{buffer}_owner = check.generate.fill value({fill}) : tensor<{size+guards}x{kind}>\n    %{buffer} = check.tensor.view %{buffer}_owner offset({offset}) : tensor<{size+guards}x{kind}> -> tensor<{size}x{kind}>\n"
                )
            h.emit(
                f"    check.generate<@reference.{name}.init>(%input,%gate,%up) : (tensor<{rows*hidden}xf32>,tensor<{gb}xi8>,tensor<{ub}xi8>) -> ()\n    %count = check.generate.fill value({active}) : tensor<3xi32>\n    %owner = check.generate.fill value(-99.0) : tensor<{padded*ffn+8}xf32>\n    %output = check.tensor.view %owner offset(16) : tensor<{padded*ffn+8}xf32> -> tensor<{padded*ffn}xf32>\n    %prefix = check.tensor.view %owner offset(0) : tensor<{padded*ffn+8}xf32> -> tensor<4xf32>\n    %suffix = check.tensor.view %owner offset({(padded*ffn+4)*4}) : tensor<{padded*ffn+8}xf32> -> tensor<4xf32>\n"
            )
            tails = [
                (tail, start, size)
                for tail, start, size in (
                    ("inactive", active * ffn, (rows - active) * ffn),
                    ("padding", rows * ffn, (padded - rows) * ffn),
                )
                if size
            ]
            for tail, start, size in tails:
                h.emit(
                    f"    %{tail} = check.tensor.view %output offset({start*4}) : tensor<{padded*ffn}xf32> -> tensor<{size}xf32>\n"
                )
            h.emit(
                f"    check.compare<@{name}.actual,@reference.{name}>(%input,%gate,%up,%count,%output) : (tensor<{rows*hidden}xf32>,tensor<{gb}xi8>,tensor<{ub}xi8>,tensor<3xi32>,tensor<{padded*ffn}xf32>) -> () {{\n      check.expect.approximate actual(%owner) expected(%owner) atol(0.0001) rtol(0.0001) nan(same) : tensor<{padded*ffn+8}xf32>,tensor<{padded*ffn+8}xf32>\n      check.expect.bitwise actual(%prefix) expected(%prefix) : tensor<4xf32>\n      check.expect.bitwise actual(%suffix) expected(%suffix) : tensor<4xf32>\n      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>\n"
                + readonly_checks(readonly)
            )
            for tail, _, size in tails:
                h.emit(
                    f"      check.expect.bitwise actual(%{tail}) expected(%{tail}) : tensor<{size}xf32>\n"
                )
            h.emit("    }\n  }\n  check.return\n}\n")


def oracle_table(name, rows, width, buffer, answers):
    """Same independent F32 anchors, bounded VM frame for long row lists."""
    payload = b"".join(struct.pack("<f", value) for row in answers for value in row)
    h.emit(f'global.rodata.def @{name}.anchors = bytes("{payload.hex()}")\n')
    return f"""  %anchors = global.load @{name}.anchors : buffer
  %source = buffer.view %anchors[%origin] : buffer -> view<{rows}x4xf32>
  %destination = buffer.view %{buffer}[%origin] : buffer -> view<{rows}x{width}xf32>
  %rows = index.constant {rows} : index
  %width = index.constant {width} : index
  %valid = index.cmp ult, %channel, %width : index
  scf.if %valid {{
    scf.for %row = [%zero to %rows step %one] {{
      %value = view.load %source[%row, %mod] : view<{rows}x4xf32> -> f32
      view.store %value, %destination[%row, %channel] : f32, view<{rows}x{width}xf32>
    }}
  }}
"""


def prefill_configuration(case):
    """Complete the reused Llama adapter's strict-link configuration facts."""
    hidden, ffn = case["hidden"], case["ffn"]
    gt, ut, dt = (case[k] for k in ("gate_tag", "up_tag", "down_tag"))
    h.emit(
        f"config.def @loom_port.model.hidden_size = {hidden}:index\n"
        f"config.def @loom_port.model.rms_epsilon = {case['epsilon']}:f32\n"
        "func.def public pure inline @loom_port.config.layer_ffn(%layer:index) -> (index,index,index,index,index,index,index) {\n"
    )
    for name, value in (
        ("F", ffn),
        ("gt", gt),
        ("ut", ut),
        ("dt", dt),
        ("gb", extent(gt, hidden, ffn)),
        ("ub", extent(ut, hidden, ffn)),
        ("db", extent(dt, ffn, hidden)),
    ):
        h.emit(f"  %{name} = index.constant {value} : index\n")
    h.emit(
        "  func.return %F,%gt,%ut,%dt,%gb,%ub,%db : index,index,index,index,index,index,index\n}\n"
    )


def paired_pilot():
    """Maintained model-shaped subjects import complete production operations."""
    descriptor, case_id, boundary, arm = case_paths
    assert boundary in ("gate_up", "full_ffn") and arm in ("baseline", "candidate")
    selected = [
        c
        for c in json.loads(Path(descriptor).read_text())["cases"]
        if c["id"] == case_id
    ]
    assert len(selected) == 1
    case = selected[0]
    rows, hidden, ffn = (case[k] for k in ("rows", "hidden", "ffn"))
    gt, ut, dt = (case[k] for k in ("gate_tag", "up_tag", "down_tag"))
    whole = boundary == "full_ffn"
    legacy = arm == "baseline" and case.get("baseline_policy") == "llama_profile0"
    epsilon = case.get("epsilon", 1e-6)
    if case.get("baseline_policy") == "llama_profile0":
        prefill_configuration(case)
    assert not legacy or (whole and (gt, ut, dt) == (12, 12, 14))
    if legacy:
        assert case["baseline_down_policy"] in ("scaled_f16", "compatible_q8")
    width = hidden if whole else ffn
    gb, ub, db = (
        extent(gt, hidden, ffn),
        extent(ut, hidden, ffn),
        extent(dt, ffn, hidden),
    )
    name = f"paired_{case_id}_{boundary}_{arm}"
    readonly = [
        ("input", rows * hidden, "f32", 8),
        ("gate", gb, "i8", 512),
        ("up", ub, "i8", 512),
    ]
    if whole:
        readonly += [("gamma", hidden, "f32", 8), ("down", db, "i8", 512)]
    buffers = readonly + [("count", 3, "i32", 0), ("output", rows * width, "f32", 8)]
    names = [r[0] for r in buffers]
    args = ",".join(f"%{n}:buffer" for n in names)
    values = ",".join(f"%{n}" for n in names)
    signatures = ",".join("buffer" for _ in names)
    types = ",".join(f"tensor<{size}x{kind}>" for _, size, kind, _ in buffers)
    h.emit(
        "template.decl @loom_port.ffn(%H:index,%F:index,%C:index,%phase:index,%profile:index,%epsilon:f32,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%residual:buffer,%count:buffer,%gamma:view<[%H]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>)\n"
    )
    h.emit(
        "template.decl @llm.projection.gated_matrix(%C:index,%K:index,%N:index,%gt:index,%ut:index,%GB:index,%UB:index,%count:buffer,%input:buffer,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%output:buffer)\n"
        "template.decl @llm.ffn.matrix_swiglu(%C:index,%K:index,%N:index,%epsilon:f32,%gt:index,%ut:index,%dt:index,%GB:index,%UB:index,%DB:index,%residual:buffer,%count:buffer,%gamma:view<[%K]xf32>,%gate:view<[%GB]xi8>,%up:view<[%UB]xi8>,%down:view<[%DB]xi8>)\n"
        "kernel.decl @llm.projection.prepare_f32_prefix(%C:index,%K:index) launch(%C:index,%K:index,%count:buffer,%input:buffer,%output:buffer)\n"
    )
    init = (
        h.prefix()
        + f"  %F=index.constant {ffn}:index\n  %channel_gate=index.cmp ult,%channel,%F:index\n  scf.if %channel_gate {{\n"
    )
    init += (
        weight_body(gt, hidden, "gate", "gate", "g")
        + weight_body(ut, hidden, "up", "up", "u")
        + "  }\n"
    )
    init += f"  %H=index.constant {hidden}:index\n  %channel_input=index.cmp ult,%channel,%H:index\n  scf.if %channel_input {{\n"
    if whole:
        init += weight_body(dt, ffn, "down", "down", "d")
        init += f"  %gamma_v=buffer.view %gamma[%origin]:buffer -> view<{hidden}xf32>\n  %gamma_value=scalar.constant 3.96875:f32\n  view.store %gamma_value,%gamma_v[%channel]:f32,view<{hidden}xf32>\n"
    init += (
        f"  %input_v=buffer.view %input[%origin]:buffer -> view<{rows}x{hidden}xf32>\n"
    )
    for row in range(rows):
        value = (-1 if row % 2 else 1) * (row + 1) if whole else 0.9921875 * (row + 1)
        init += f"  %value{row}=scalar.constant {h.fp(value)}:f32\n  view.store %value{row},%input_v[{row},%channel]:f32,view<{rows}x{hidden}xf32>\n"
    init += "  }\n"
    h.kernel(name + ".init", max(hidden, ffn), args, init)
    h.reference(
        name + ".init",
        max(hidden, ffn),
        args,
        f"    func.call @{name}.init.body(%channel,{values}):(index,{signatures}) -> ()",
    )
    # The retained Q4/Q4 path was already fused scaled-half before P2.
    assert (gt, ut) in ((2, 2), (13, 13), (12, 12))
    ordinary = arm == "candidate" or (gt, ut) == (12, 12)
    answers = [
        (
            (
                matrix_final_values(r, hidden, ffn, (gt, ut, dt), 0, rows, epsilon)
                if case["baseline_down_policy"] == "scaled_f16"
                else final_values(r, hidden, ffn, (gt, ut, dt), 0, rows, epsilon)
            )
            if legacy
            else (
                paired_ffn_values(r, hidden, ffn, (gt, ut, dt), ordinary, epsilon)
                if whole
                else (
                    ordinary_gate_up(r, hidden, gt, ut)
                    if ordinary
                    else gate_up(r, hidden, gt, ut, 1, rows)
                )
            )
        )
        for r in range(rows)
    ]
    h.kernel(
        "test.expected." + name,
        width,
        "%output:buffer",
        h.prefix()
        + (
            oracle_table(name, rows, width, "output", answers)
            if case.get("baseline_policy") == "llama_profile0"
            else h.store_pattern(rows, width, "output", answers, "answer")
        ),
    )
    h.reference(
        name,
        width,
        args,
        f"    func.call @test.expected.{name}.body(%channel,%output):(index,buffer) -> ()",
    )
    actual = f"""command.def @{name}.actual() launch({args}) {{
  %C=index.constant {rows}:index
  %H=index.constant {hidden}:index
  %F=index.constant {ffn}:index
  %gt=index.constant {gt}:index
  %ut=index.constant {ut}:index
  %dt=index.constant {dt}:index
  %GB=index.constant {gb}:index
  %UB=index.constant {ub}:index
  %DB=index.constant {db}:index
  %origin=index.constant 0:offset
  %gate_v=buffer.view %gate[%origin]:buffer -> view<[%GB]xi8>
  %up_v=buffer.view %up[%origin]:buffer -> view<[%UB]xi8>
"""
    if whole:
        actual += f"""  %epsilon=scalar.constant {epsilon}:f32
  %gamma_v=buffer.view %gamma[%origin]:buffer -> view<[%H]xf32>
  %down_v=buffer.view %down[%origin]:buffer -> view<[%DB]xi8>
  kernel.launch @llm.projection.prepare_f32_prefix[%C,%H](%C,%H,%count,%input,%output):[index,index](index,index,buffer,buffer,buffer)
  template.apply<@llm.ffn.matrix_swiglu>(%C,%H,%F,%epsilon,%gt,%ut,%dt,%GB,%UB,%DB,%output,%count,%gamma_v,%gate_v,%up_v,%down_v):(index,index,index,f32,index,index,index,index,index,index,buffer,buffer,view<[%H]xf32>,view<[%GB]xi8>,view<[%UB]xi8>,view<[%DB]xi8>)
"""
    else:
        actual += "  template.apply<@llm.projection.gated_matrix>(%C,%H,%F,%gt,%ut,%GB,%UB,%count,%input,%gate_v,%up_v,%output):(index,index,index,index,index,index,index,buffer,buffer,view<[%GB]xi8>,view<[%UB]xi8>,buffer)\n"
    if legacy:
        actual = (
            actual.replace(
                "template.apply<@llm.ffn.matrix_swiglu>(%C,%H,%F,%epsilon",
                "template.apply<@loom_port.ffn>(%H,%F,%C,%zero,%zero,%epsilon",
            )
            .replace(
                ":(index,index,index,f32,index,index,index,index,index,index,buffer,buffer,view<[%H]xf32>",
                ":(index,index,index,index,index,f32,index,index,index,index,index,index,buffer,buffer,view<[%H]xf32>",
            )
            .replace(
                "  %origin=index.constant 0:offset",
                "  %zero=index.constant 0:index\n  %origin=index.constant 0:offset",
            )
        )
    h.emit(actual + "  command.return\n}\n")
    h.emit(
        f"check.scenario @{name}.witness {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    )
    for n, size, kind, guards in buffers:
        if guards:
            offset = 256 if kind == "i8" else 16
            fill = -23 if kind == "i8" else -99.0
            h.emit(
                f"    %{n}_owner=check.generate.fill value({fill}):tensor<{size+guards}x{kind}>\n    %{n}=check.tensor.view %{n}_owner offset({offset}):tensor<{size+guards}x{kind}> -> tensor<{size}x{kind}>\n"
            )
        else:
            h.emit(
                f"    %{n}=check.generate.fill value({rows}):tensor<{size}x{kind}>\n"
            )
    h.emit(
        f"    %prefix=check.tensor.view %output_owner offset(0):tensor<{rows*width+8}xf32> -> tensor<4xf32>\n    %suffix=check.tensor.view %output_owner offset({(rows*width+4)*4}):tensor<{rows*width+8}xf32> -> tensor<4xf32>\n"
        f"    check.generate<@reference.{name}.init>({values}):({types}) -> ()\n"
        f"    check.compare<@{name}.actual,@reference.{name}>({values}):({types}) -> () {{\n"
        f"      check.expect.approximate actual(%output_owner) expected(%output_owner) atol(0.0001) rtol(0.0001) nan(same):tensor<{rows*width+8}xf32>,tensor<{rows*width+8}xf32>\n"
        "      check.expect.bitwise actual(%prefix) expected(%prefix):tensor<4xf32>\n"
        "      check.expect.bitwise actual(%suffix) expected(%suffix):tensor<4xf32>\n"
        "      check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>\n"
        + readonly_checks(readonly)
        + "    }\n  }\n  check.return\n}\n"
        + f"check.benchmark<@{name}.witness> @bench_{name}\n"
    )


def prefill_qkv():
    """Complete model-shaped norm/QKV, with independent old and new policies."""
    descriptor, case_id, arm = case_paths
    case = next(
        c
        for c in json.loads(Path(descriptor).read_text())["cases"]
        if c["id"] == case_id
    )
    assert arm in ("baseline", "candidate", "policy")
    rows, hidden, query, kv = (case[k] for k in ("rows", "hidden", "query", "kv"))
    profile = case.get("profile", 0)
    tags = case["qkv_tags"]
    epsilon = case["epsilon"]
    assert rows in (1, 128, 512)
    assert len(tags) == 3 and all(tag in (1, 2, 3, 6, 8, 12, 13, 14) for tag in tags)
    name = f"prefill_{case_id}_norm_qkv_{arm}"
    prefill_configuration(case)
    h.emit(
        "kernel.decl @llama32_rmsnorm_active_f32(%C:index) launch(%C:index,%begin:index,%origin:offset,%count:buffer,%input:buffer,%gamma:buffer,%output:buffer)\n"
    )
    h.emit(
        "template.decl @llm.projection.matrix_qkv(%C:index,%H:index,%Q:index,%KV:index,%qt:index,%kt:index,%vt:index,%QB:index,%KB:index,%VB:index,%count:buffer,%input:buffer,%qw:view<[%QB]xi8>,%kw:view<[%KB]xi8>,%vw:view<[%VB]xi8>,%q:buffer,%k:buffer,%v:buffer)\n"
    )
    h.emit(
        "template.decl @llm.projection.policy_qkv(%profile:index,%C:index,%H:index,%Q:index,%KV:index,%qt:index,%kt:index,%vt:index,%QB:index,%KB:index,%VB:index,%count:buffer,%input:buffer,%qw:view<[%QB]xi8>,%kw:view<[%KB]xi8>,%vw:view<[%VB]xi8>,%q:buffer,%k:buffer,%v:buffer)\n"
    )
    roles = list(zip(("q", "k", "v"), tags, (query, kv, kv)))
    readonly = [("input", rows * hidden, "f32", 8), ("gamma", hidden, "f32", 8)]
    readonly += [
        (role + "w", extent(tag, hidden, columns), "i8", 512)
        for role, tag, columns in roles
    ]
    buffers = (
        readonly
        + [("count", 3, "i32", 0)]
        + [(role, rows * columns, "f32", 8) for role, _, columns in roles]
    )
    args = ",".join(f"%{n}:buffer" for n, _, _, _ in buffers)
    values = ",".join(f"%{n}" for n, _, _, _ in buffers)
    signatures = ",".join("buffer" for _ in buffers)
    types = ",".join(f"tensor<{size}x{kind}>" for _, size, kind, _ in buffers)
    init = h.prefix()
    for role, tag, columns in roles:
        init += f"  %{role}N=index.constant {columns}:index\n  %{role}active=index.cmp ult,%channel,%{role}N:index\n  scf.if %{role}active {{\n"
        init += weight_body(tag, hidden, "gate", role + "w", role) + "  }\n"
    init += f"  %H=index.constant {hidden}:index\n  %active=index.cmp ult,%channel,%H:index\n  scf.if %active {{\n  %gamma_v=buffer.view %gamma[%origin]:buffer -> view<{hidden}xf32>\n  %gamma_value=scalar.constant 3.96875:f32\n  view.store %gamma_value,%gamma_v[%channel]:f32,view<{hidden}xf32>\n"
    if rows >= 128:
        init += h.input_body(rows, hidden, True).replace(
            "scalar.constant 0.9921875", "scalar.constant 1.0"
        )
    else:
        init += f"  %input_v=buffer.view %input[%origin]:buffer -> view<{rows}x{hidden}xf32>\n"
        for row in range(rows):
            initial = (-1 if row % 2 else 1) * (row + 1)
            init += f"  %value{row}=scalar.constant {h.fp(initial)}:f32\n  view.store %value{row},%input_v[{row},%channel]:f32,view<{rows}x{hidden}xf32>\n"
    init += "  }\n"
    h.kernel(name + ".init", max(hidden, query), args, init)
    h.reference(
        name + ".init",
        max(hidden, query),
        args,
        f"    func.call @{name}.init.body(%channel,{values}):(index,{signatures}) -> ()",
    )
    expected = h.prefix()
    for role, tag, columns in roles:
        answers = []
        for row in range(rows):
            initial = (-1 if row % 2 else 1) * (row + 1)
            normalized = h.f32(
                initial / math.sqrt(initial * initial + epsilon) * (127 / 32)
            )
            full_count_f16 = (
                arm == "policy"
                and profile == 1
                and rows >= 256
                and rows % 64 == 0
                and hidden % 128 == 0
                and query % 64 == 0
                and kv % 64 == 0
                and set(tags) <= {6, 8}
            )
            if arm == "candidate" or full_count_f16:
                activation = h.f16(normalized)
                weights = [staged_coefficient(tag, "gate", c) for c in range(4)]
            else:
                codes, scale = quantized([normalized] * 4, 0, rows)
                activation = codes[0] * scale
                weights = [coefficient(tag, "gate", c, 0, rows) for c in range(4)]
            answers.append([h.f32(activation * hidden * w) for w in weights])
        expected += (
            f"  %{role}N=index.constant {columns}:index\n  %{role}active=index.cmp ult,%channel,%{role}N:index\n  scf.if %{role}active {{\n"
            + (
                oracle_table(name + "." + role, rows, columns, role, answers)
                if rows >= 128
                else h.store_pattern(rows, columns, role, answers, role)
            )
            + "  }\n"
        )
    h.kernel("test.expected." + name, query, args, expected)
    h.reference(
        name,
        query,
        args,
        f"    func.call @test.expected.{name}.body(%channel,{values}):(index,{signatures}) -> ()",
    )
    actual = f"command.def @{name}.actual() launch({args}) {{\n  %C=index.constant {rows}:index\n  %H=index.constant {hidden}:index\n  %Q=index.constant {query}:index\n  %KV=index.constant {kv}:index\n  %profile=index.constant {profile}:index\n  %zero=index.constant 0:index\n  %origin=index.constant 0:offset\n  %bytes=index.constant {rows*hidden*4}:offset\n  %normalized=buffer.alloca<global> align(256) %bytes:buffer\n"
    for role, tag, columns in roles:
        actual += f"  %{role}t=index.constant {tag}:index\n  %{role}B=index.constant {extent(tag,hidden,columns)}:index\n  %{role}weight=buffer.view %{role}w[%origin]:buffer -> view<[%{role}B]xi8>\n"
    actual += f"  kernel.launch @llama32_rmsnorm_active_f32[%C](%C,%zero,%origin,%count,%input,%gamma,%normalized):[index](index,index,offset,buffer,buffer,buffer,buffer)\n"
    target, prefix, prefix_types = (
        ("policy_qkv", "%profile,", "index,")
        if arm in ("baseline", "policy")
        else ("matrix_qkv", "", "")
    )
    actual += f"  template.apply<@llm.projection.{target}>({prefix}%C,%H,%Q,%KV,%qt,%kt,%vt,%qB,%kB,%vB,%count,%normalized,%qweight,%kweight,%vweight,%q,%k,%v):({prefix_types}index,index,index,index,index,index,index,index,index,index,buffer,buffer,view<[%qB]xi8>,view<[%kB]xi8>,view<[%vB]xi8>,buffer,buffer,buffer)\n  command.return\n}}\n"
    h.emit(actual)
    h.emit(
        f"check.scenario @{name}.witness {{\n  check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    )
    for n, size, kind, guards in buffers:
        if guards:
            offset = 256 if kind == "i8" else 16
            fill = -23 if kind == "i8" else -99.0
            h.emit(
                f"    %{n}_owner=check.generate.fill value({fill}):tensor<{size+guards}x{kind}>\n    %{n}=check.tensor.view %{n}_owner offset({offset}):tensor<{size+guards}x{kind}> -> tensor<{size}x{kind}>\n"
            )
        else:
            h.emit(
                f"    %{n}=check.generate.fill value({rows}):tensor<{size}x{kind}>\n"
            )
    for role, _, columns in roles:
        h.emit(
            f"    %{role}_prefix=check.tensor.view %{role}_owner offset(0):tensor<{rows*columns+8}xf32> -> tensor<4xf32>\n    %{role}_suffix=check.tensor.view %{role}_owner offset({(rows*columns+4)*4}):tensor<{rows*columns+8}xf32> -> tensor<4xf32>\n"
        )
    h.emit(
        f"    check.generate<@reference.{name}.init>({values}):({types}) -> ()\n    check.compare<@{name}.actual,@reference.{name}>({values}):({types}) -> () {{\n"
    )
    for role, _, columns in roles:
        h.emit(
            f"      check.expect.approximate actual(%{role}_owner) expected(%{role}_owner) atol(0.0001) rtol(0.0005) nan(same):tensor<{rows*columns+8}xf32>,tensor<{rows*columns+8}xf32>\n"
        )
    for role, _, _ in roles:
        h.emit(
            f"      check.expect.bitwise actual(%{role}_prefix) expected(%{role}_prefix):tensor<4xf32>\n      check.expect.bitwise actual(%{role}_suffix) expected(%{role}_suffix):tensor<4xf32>\n"
        )
    h.emit(
        "      check.expect.bitwise actual(%count) expected(%count):tensor<3xi32>\n"
        + readonly_checks(readonly)
        + "    }\n  }\n  check.return\n}\n"
        + f"check.benchmark<@{name}.witness> @bench_{name}\n"
    )


if mode in (
    "classic",
    "classic_q4",
    "block32_tail",
    "paired_ffn",
    "q1",
    "projection_pilot",
    "exact_ffn",
):
    classic()
elif mode in ("live_qwen", "qwen_matrix", "qwen_pair"):
    live_qwen(mode != "live_qwen", mode == "qwen_pair")
    if mode == "qwen_matrix":
        live_qwen_down()
elif mode in ("gated_tiny", "gated_matrix"):
    mixed_matrix(mode == "gated_tiny")
elif mode == "prefill_qkv":
    prefill_qkv()
elif mode == "paired_pilot":
    paired_pilot()
else:
    raise ValueError(mode)
Path(destination).write_text("".join(h.out))
