#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Current dense Q8 regimes and F16 counterparts, with independent wire oracles.

These subjects exercise maintained public providers. C1/4/8/16 are actual launch
capacities, not invented r1/t4/t8/t16 specializations. Ordinary, packed gate/up,
and public matrix callers keep their different selection/rounding contracts.
"""

import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import preparation_subjects_fixtures as prep
import wide_q6_fixtures

HEADER = prep.HEADER + """
template.decl @llm.ffn.swiglu_packed(%policy:index,%rows:index,%capacity:index,%width:index,%columns:index,%gt:index,%ut:index,%gb:index,%ub:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)
template.decl @llm.projection.scaled_f16_swiglu(%rows:index,%width:index,%columns:index,%gb:index,%ub:index,%count:buffer,%input:buffer,%scales:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)
template.decl @llm.projection.matrix(%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
template.decl @llm.projection.gated_matrix(%rows:index,%width:index,%columns:index,%gt:index,%ut:index,%gb:index,%ub:index,%count:buffer,%input:buffer,%gate:view<[%gb]xi8>,%up:view<[%ub]xi8>,%output:buffer)
template.decl @llm.projection.policy_rows(%profile:index,%rows:index,%width:index,%columns:index,%tag:index,%bytes:index,%count:buffer,%input:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
kernel.decl @llm.projection.q6k_q8_quad(%rows:index,%width:index,%columns:index) launch(%rows:index,%width:index,%columns:index,%packed:buffer,%weight:buffer,%output:buffer)
"""


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def input_row(row, width):
    values, codes = prep.q8_row(row, width)
    # Below a Q8 rounding boundary, but visible to half narrowing and MMQ sum.
    step = (-1 if row % 2 else 1) * 2.0 ** (row % 3) / 32768
    for k in range(width):
        if (k // 32) % 4 == 1 and k % 4 == 1:
            values[k] += step
    return values, codes


def weights(tag, width, columns, role=0):
    wire, logical = bytearray(), []
    for column in range(columns):
        sign = -1 if (column + role) % 2 else 1
        d = (column % 4 + role + 1) / 4096
        code = 1 + (column + role) % 7
        if tag == 8:
            d *= sign
            block = struct.pack("<e", d) + bytes([code] * 32)
            block *= 8
            coefficient, minimum = d * code, 0.0
        elif tag == 12:
            d *= sign
            minimum = d * (role + 1) / 2
            if column == 0 and role == 0:
                # Exact zero logical Q4 weights isolate MMQ's original sum
                # correction from canonical/F16, beyond the existing budget.
                d = minimum = 1 / 16
            block = (
                struct.pack("<ee", d, minimum)
                + bytes([1] * 8 + [17] * 4)
                + bytes([code * 17] * 128)
            )
            coefficient = d * code
        elif tag == 13:
            d *= sign
            minimum = d * (role + 1) / 2
            # Constant logical code, independent physical fifth-bit packing.
            code += 16 if column % 2 else 0
            block = (
                struct.pack("<ee", d, minimum)
                + bytes([1] * 8 + [17] * 4)
                + bytes([255 if code >= 16 else 0] * 32)
                + bytes([(code & 15) * 17] * 128)
            )
            coefficient = d * code
        else:
            assert tag == 14
            unsigned = code + 32
            block = (
                bytes([(unsigned & 15) * 17] * 128)
                + bytes([(unsigned >> 4) * 85] * 64)
                + bytes([sign & 255] * 16)
                + struct.pack("<e", d)
            )
            coefficient, minimum = sign * d * code, 0.0
        wire.extend(block * (width // 256))
        # Both staged half coefficients are exact for these chosen dyadics.
        assert half(coefficient - minimum) == coefficient - minimum
        logical.append((coefficient, minimum))
    return bytes(wire), logical


def q8_dot(values, codes, coefficient, minimum, mmq):
    total = 0.0
    for begin in range(0, len(values), 32):
        v, q = values[begin : begin + 32], codes[begin : begin + 32]
        # Recover a known exact dyadic extremum scale, not native reciprocal bits.
        scale = max(map(abs, v)) / 127
        assert scale == 0 or math.frexp(scale)[0] == 0.5
        s = half(math.fsum(v) if mmq else sum(q) * scale)
        total += coefficient * sum(q) * half(scale) - minimum * s
    return prep.f32(total)


def silu_product(gate, up):
    return prep.f32(prep.f32(gate / (1 + math.exp(-gate))) * up)


def case(
    policy,
    capacity,
    active,
    tags,
    width=256,
    columns=256,
    cut="complete",
    caller="explicit",
):
    gated = len(tags) == 2
    kind = "gate" if gated else "ordinary"
    name = f"dense_{kind}_p{policy}_q{'_'.join(map(str,tags))}_c{capacity}_a{active}_k{width}_n{columns}_{cut}_{caller}"
    padded = (capacity + 63) // 64 * 64 if policy == 2 else capacity
    public = caller not in ("explicit", "quad")
    buffers = [("input", "f32", capacity * width, -777.0), ("count", "i32", 3, -19)]
    inputs = {"count": prep.bytes_of([active, 7, 11], "i")}
    outputs = {}
    source, defined, packet = [], [], bytearray()
    halves = []
    for row in range(capacity):
        values, codes = input_row(row, width)
        live = row < active
        source.extend(values if live else [math.nan] * width)
        defined.extend(values if live else [0.0] * width)
        if policy == 0 and not live:
            packet.extend(bytes([91]) * (width // 128 * 144))
        else:
            packet.extend(
                prep.packet_bytes(
                    values if live else [0.0] * width,
                    codes if live else [0] * width,
                    policy == 0 and active > 8,
                )
            )
        halves.extend([half(x) for x in values] if live else [0.0] * width)
    halves += [0.0] * ((padded - capacity) * width)
    factors = [
        v for row in range(padded) for v in ((1.0, 1.0) if row < active else (0.0, 0.0))
    ]
    inputs["input"] = prep.bytes_of(source, "f")
    command = f"""  %C = index.constant {capacity} : index
  %P = index.constant {padded} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %policy = index.constant {min(policy,1)} : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %fixed = scalar.constant -1 : i32
"""
    logical = []
    for role, tag in zip(("weight", "up"), tags):
        wire, coefficients = weights(tag, width, columns, int(role == "up"))
        buffers.append((role, "i8", len(wire), 19))
        inputs[role] = wire
        logical.append(coefficients)
        command += f"  %{role}_tag = index.constant {tag} : index\n  %{role}_bytes = index.constant {len(wire)} : index\n  %{role}_view = buffer.view %{role}[%origin] : buffer -> view<[%{role}_bytes]xi8>\n"
    if not public:
        if policy == 2:
            buffers += [
                ("prepared", "f16", padded * width, -991.0),
                ("scales", "f32", padded * 2, -991.0),
            ]
            target = inputs if cut == "prepared" else outputs
            target["prepared"] = prep.bytes_of(halves, "e")
            target["scales"] = prep.bytes_of(factors, "f")
            if cut == "complete":
                command += "  kernel.launch @llm.projection.prepare_scaled_f16[%C,%P,%K](%C,%P,%K,%origin,%count,%input,%scales,%prepared) : [index,index,index](index,index,index,offset,buffer,buffer,buffer,buffer)\n"
        else:
            buffers.append(("packed", "i8", len(packet), 91))
            (inputs if cut == "prepared" else outputs)["packed"] = bytes(packet)
            if cut == "complete":
                original = "%input"
                if policy == 1:
                    buffers.append(("prefix", "f32", capacity * width, -991.0))
                    outputs["prefix"] = prep.bytes_of(defined, "f")
                    command += "  kernel.launch @llm.projection.prepare_f32_prefix[%C,%K](%C,%K,%count,%input,%prefix) : [index,index](index,index,buffer,buffer,buffer)\n"
                    original = "%prefix"
                command += f"  template.apply<@llm.projection.pack_input>(%policy,%C,%C,%K,%zero,%fixed,%origin,%count,{original},%packed) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
    buffers.append(("product", "f32", padded * columns, -991.0))
    products = []
    for row in range(padded):
        if row >= active:
            # Promoted matrix publication owns P, including zero-filled C..P.
            # The small public Q8 path keeps its original untouched tail.
            untouched = (policy == 0) or (gated and caller == "matrix" and policy == 1)
            products.extend([-991.0 if untouched else 0.0] * columns)
            continue
        values, codes = input_row(row, width)
        for column in range(columns):
            dots = []
            for weight in logical:
                coefficient, minimum = weight[column]
                dot = (
                    prep.f32(
                        math.fsum(half(x) * (coefficient - minimum) for x in values)
                    )
                    if policy == 2
                    else q8_dot(
                        values, codes, coefficient, minimum, policy == 0 and active > 8
                    )
                )
                dots.append(dot)
            products.append(silu_product(*dots) if gated else dots[0])
    outputs["product"] = prep.bytes_of(products, "f")
    if public:
        if gated:
            command += "  template.apply<@llm.projection.gated_matrix>(%C,%K,%N,%weight_tag,%up_tag,%weight_bytes,%up_bytes,%count,%input,%weight_view,%up_view,%product) : (index,index,index,index,index,index,index,buffer,buffer,view<[%weight_bytes]xi8>,view<[%up_bytes]xi8>,buffer)\n"
        elif caller == "matrix":
            command += "  template.apply<@llm.projection.matrix>(%C,%K,%N,%weight_tag,%weight_bytes,%count,%input,%weight_view,%product) : (index,index,index,index,index,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
        else:
            command += "  template.apply<@llm.projection.policy_rows>(%zero,%C,%K,%N,%weight_tag,%weight_bytes,%count,%input,%weight_view,%product) : (index,index,index,index,index,index,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
    elif gated:
        if policy == 2:
            command += "  template.apply<@llm.projection.scaled_f16_swiglu>(%P,%K,%N,%weight_bytes,%up_bytes,%count,%prepared,%scales,%weight_view,%up_view,%product) : (index,index,index,index,index,buffer,buffer,buffer,view<[%weight_bytes]xi8>,view<[%up_bytes]xi8>,buffer)\n"
        else:
            command += "  template.apply<@llm.ffn.swiglu_packed>(%policy,%C,%C,%K,%N,%weight_tag,%up_tag,%weight_bytes,%up_bytes,%zero,%fixed,%origin,%count,%packed,%weight_view,%up_view,%product) : (index,index,index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%weight_bytes]xi8>,view<[%up_bytes]xi8>,buffer)\n"
    elif caller == "quad":
        command += "  kernel.launch @llm.projection.q6k_q8_quad[%C,%K,%N](%C,%K,%N,%packed,%weight,%product) : [index,index,index](index,index,index,buffer,buffer,buffer)\n"
    elif policy == 2:
        command += "  template.apply<@llm.projection.scaled_f16_store>(%weight_tag,%P,%K,%N,%weight_bytes,%count,%prepared,%scales,%weight_view,%product) : (index,index,index,index,index,buffer,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
    else:
        command += "  template.apply<@llm.projection.project_packed>(%policy,%weight_tag,%C,%C,%K,%N,%weight_bytes,%zero,%fixed,%origin,%count,%packed,%weight_view,%product) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%weight_bytes]xi8>,buffer)\n"
    return prep.scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        benchmark=True,
        approximate=("product",),
        inactive=(padded - active) * columns,
        inactive_numeric_zero=(policy == 1 and 14 in tags),
    )


def catalog():
    cases = []

    def add(policy, c, a, tags, **kw):
        cases.append(dict(policy=policy, capacity=c, active=a, tags=tags, **kw))

    for p in (0, 1):
        for tag in (12, 14):
            for c, counts in (
                (1, (0, 1)),
                (4, (0, 1, 3, 4)),
                (8, (1, 7, 8)),
                (16, (1, 9, 15, 16)),
            ):
                for a in counts:
                    add(p, c, a, (tag,))
            add(p, 4, 3, (tag,), columns=13)
            add(p, 1, 1, (tag,), width=768)
            if p == 1:
                add(p, 1, 1, (tag,), width=2048)
    for c, a in ((1, 1), (4, 0), (4, 3), (8, 7), (16, 16), (17, 9)):
        add(1, c, a, (13,), columns=13)
    # Medium-width singleton production matrices own their raw F32 input and
    # may therefore select the split-Q8 packet without exposing it to a
    # canonical Q8_1 consumer. Odd N and non-dyadic inputs cover the tails and
    # metadata precision at that boundary.
    for tag in (8, 12, 13):
        add(1, 1, 1, (tag,), width=4096, columns=511, caller="matrix")
        add(1, 1, 1, (tag,), width=4096, columns=4096, caller="matrix")
    # Exercise every wave in the packet at the minimum split width and
    # check the displaced-bandwidth geometry through the public matrix route.
    add(1, 1, 1, (12,), width=3584, columns=4096, caller="matrix")
    add(1, 1, 1, (12,), width=4096, columns=8192, caller="matrix")
    add(1, 8, 8, (13,), width=1024, columns=3584)
    add(1, 8, 8, (13,), width=3584, columns=1024, cut="prepared")
    for tags in ((12, 12), (12, 14), (14, 12), (14, 14)):
        for c, a in ((1, 1), (4, 1), (4, 3), (4, 4)):
            add(1, c, a, tags)
        add(2, 17, 17, tags, caller="matrix" if tags != (12, 12) else "explicit")
    add(1, 16, 9, (12, 12))
    add(1, 1, 1, (12, 12), width=1280)
    for tag in (12, 14):
        for a in (1, 16, 17):
            add(2, 17, a, (tag,))
        for c in (1, 4, 16, 17):
            add(2 if c == 17 else 1, c, 1, (tag,), caller="matrix")
            add(0, c, 1, (tag,), caller="policy")
    # The actual public gated_matrix small-row path stays separate, including C1.
    add(1, 1, 1, (12, 12), caller="matrix")
    add(1, 4, 3, (12, 12), caller="matrix")
    for p, c, a, tags in (
        (0, 1, 1, (12,)),
        (0, 16, 9, (14,)),
        (1, 1, 1, (12, 12)),
        (2, 17, 17, (12,)),
        (2, 17, 17, (12, 12)),
    ):
        add(p, c, a, tags, cut="prepared")
    for capacity in (4, 5, 8, 15, 16):
        add(1, capacity, capacity - 1, (14,), width=768, columns=13, caller="quad")
    for width, columns in ((8960, 1536), (1536, 256)):
        add(1, 8, 8, (14,), width=width, columns=columns, caller="quad", cut="prepared")
    assert len(cases) == len(
        {tuple(sorted((k, str(v)) for k, v in row.items())) for row in cases}
    )
    return cases


def rich_q6_case(
    capacity,
    width,
    columns,
    public_count=None,
    *,
    physical_capacity=None,
    complete=False,
):
    """Independent signed/high-bit wire anchors, not the production decoder."""
    name = f"q6_quad_rich_c{capacity}_k{width}_n{columns}"
    if public_count is not None:
        name += "_public_count_" + str(public_count).replace("-", "neg")
    physical = capacity if physical_capacity is None else physical_capacity
    assert physical >= capacity
    if physical_capacity is not None:
        assert public_count is not None
        name += f"_storage_{physical}"
    if complete:
        assert public_count == capacity
        name += "_complete"
    wire, logical = wide_q6_fixtures.weights(
        SimpleNamespace(f16=half, f32=prep.f32), width, columns
    )
    packed, products = bytearray(), []
    for row in range(capacity):
        values, codes = input_row(row, width)
        packed.extend(prep.packet_bytes(values, codes, False))
        rounded = []
        for begin in range(0, width, 32):
            scale = half(max(map(abs, values[begin : begin + 32])) / 127)
            rounded.extend(code * scale for code in codes[begin : begin + 32])
        products.extend(
            prep.f32(math.fsum(a * b for a, b in zip(weight, rounded)))
            for weight in logical
        )
    packed.extend(bytes([91]) * ((physical - capacity) * (width // 128) * 144))
    products.extend([-991.0] * ((physical - capacity) * columns))
    command = f"""  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  kernel.launch @llm.projection.q6k_q8_quad[%C,%K,%N](%C,%K,%N,%packed,%weight,%product) : [index,index,index](index,index,index,buffer,buffer,buffer)
"""
    buffers = [
        ("packed", "i8", len(packed), 91),
        ("weight", "i8", len(wire), 83),
        ("product", "f32", physical * columns, -991.0),
    ]
    inputs = {"packed": bytes(packed), "weight": bytes(wire)}
    if public_count is not None:
        buffers.append(("count", "i32", 3, -19))
        inputs["count"] = prep.bytes_of([public_count, 7, 11], "i")
        command = f"""  %C = index.constant {capacity} : index
  %physical = index.constant {physical} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {len(wire)} : index
  %policy = index.constant 1 : index
  %tag = index.constant 14 : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %fixed = scalar.constant -1 : i32
  %view = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.project_packed>(%policy,%tag,%C,%physical,%K,%N,%B,%zero,%fixed,%origin,%count,%packed,%view,%product) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%B]xi8>,buffer)
"""
    outputs = {"product": prep.bytes_of(products, "f")}
    if complete:
        raw = [x for row in range(capacity) for x in input_row(row, width)[0]]
        raw.extend([math.nan] * ((physical - capacity) * width))
        prefix = raw[: capacity * width] + [-991.0] * ((physical - capacity) * width)
        buffers += [
            ("input", "f32", physical * width, -777.0),
            ("prefix", "f32", physical * width, -991.0),
        ]
        inputs["input"] = prep.bytes_of(raw, "f")
        del inputs["packed"]
        outputs["prefix"] = prep.bytes_of(prefix, "f")
        outputs["packed"] = bytes(packed)
        split = command.index("  template.apply<@llm.projection.project_packed>")
        command = (
            command[:split]
            + """  kernel.launch @llm.projection.prepare_f32_prefix[%C,%K](%C,%K,%count,%input,%prefix) : [index,index](index,index,buffer,buffer,buffer)
  template.apply<@llm.projection.pack_input>(%policy,%C,%physical,%K,%zero,%fixed,%origin,%count,%prefix,%packed) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)
"""
            + command[split:]
        )
    return prep.scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        benchmark=True,
        approximate=("product",),
        inactive=(physical - capacity) * columns,
    )


def rich_q5_weights(width, columns):
    """Author wire bytes from logical group codes/scales, never decode a subject."""
    wire, logical = bytearray(), []
    for column in range(columns):
        groups = []
        for block in range(width // 256):
            d = half((-1 if (column + block) % 2 else 1) / 1024)
            dm = half((1 + column % 3) / 2048)
            scales = [(g * 13 + column * 7 + block * 3) % 64 for g in range(8)]
            minima = [(63 - g * 9 + column * 5 + block * 11) % 64 for g in range(8)]
            header = bytearray(12)
            for g in range(4):
                header[g] = (scales[g] & 63) | ((scales[g + 4] >> 4) << 6)
                header[g + 4] = (minima[g] & 63) | ((minima[g + 4] >> 4) << 6)
                header[g + 8] = (scales[g + 4] & 15) | ((minima[g + 4] & 15) << 4)
            high, low = bytearray(32), bytearray(128)
            for g in range(8):
                codes = [(j * 7 + g * 3 + column + block * 5) % 32 for j in range(32)]
                for j, code in enumerate(codes):
                    high[j] |= (code >> 4) << g
                    low[(g // 2) * 32 + j] |= (code & 15) << ((g % 2) * 4)
                groups.append((d * scales[g], dm * minima[g], codes))
            wire.extend(struct.pack("<ee", d, dm) + header + high + low)
        logical.append(groups)
    return bytes(wire), logical


def rich_q5_case(rows, capacity, width, columns, count, complete=False):
    """Launch only the logical prefix; retained packet/output tails stay private."""
    name = f"q5_quad_rich_r{rows}_c{capacity}_k{width}_n{columns}_count{count}".replace(
        "-", "neg"
    )
    if complete:
        assert count == rows
        name += "_complete"
    wire, logical = rich_q5_weights(width, columns)
    packed, products = bytearray(), []
    for row in range(rows):
        values, codes = input_row(row, width)
        packed.extend(prep.packet_bytes(values, codes, False))
        for groups in logical:
            terms = []
            for g, (d, minimum, weight_codes) in enumerate(groups):
                q = codes[g * 32 : (g + 1) * 32]
                values_g = values[g * 32 : (g + 1) * 32]
                scale = max(map(abs, values_g)) / 127
                terms.append(
                    d * half(scale) * sum(a * b for a, b in zip(weight_codes, q))
                    - minimum * half(sum(q) * scale)
                )
            products.append(prep.f32(math.fsum(terms)))
    packed.extend(bytes([91]) * ((capacity - rows) * (width // 128) * 144))
    products.extend([-991.0] * ((capacity - rows) * columns))
    command = f"""  %R = index.constant {rows} : index
  %C = index.constant {capacity} : index
  %K = index.constant {width} : index
  %N = index.constant {columns} : index
  %B = index.constant {len(wire)} : index
  %policy = index.constant 1 : index
  %tag = index.constant 13 : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %fixed = scalar.constant -1 : i32
  %view = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
  template.apply<@llm.projection.project_packed>(%policy,%tag,%R,%C,%K,%N,%B,%zero,%fixed,%origin,%count,%packed,%view,%product) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%B]xi8>,buffer)
"""
    buffers = [
        ("packed", "i8", len(packed), 91),
        ("weight", "i8", len(wire), 83),
        ("count", "i32", 3, -19),
        ("product", "f32", capacity * columns, -991.0),
    ]
    inputs = {"weight": wire, "count": prep.bytes_of([count, 7, 11], "i")}
    outputs = {"product": prep.bytes_of(products, "f")}
    if complete:
        raw = [x for row in range(rows) for x in input_row(row, width)[0]]
        raw.extend([math.nan] * ((capacity - rows) * width))
        prefix = raw[: rows * width] + [-991.0] * ((capacity - rows) * width)
        buffers += [
            ("input", "f32", capacity * width, -777.0),
            ("prefix", "f32", capacity * width, -991.0),
        ]
        inputs["input"] = prep.bytes_of(raw, "f")
        outputs["prefix"] = prep.bytes_of(prefix, "f")
        outputs["packed"] = bytes(packed)
        split = command.index("  template.apply<@llm.projection.project_packed>")
        command = (
            command[:split]
            + """  kernel.launch @llm.projection.prepare_f32_prefix[%R,%K](%R,%K,%count,%input,%prefix) : [index,index](index,index,buffer,buffer,buffer)
  template.apply<@llm.projection.pack_input>(%policy,%R,%C,%K,%zero,%fixed,%origin,%count,%prefix,%packed) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)
"""
            + command[split:]
        )
    else:
        inputs["packed"] = bytes(packed)
    return prep.scenario(
        name,
        buffers,
        inputs,
        outputs,
        command,
        benchmark=True,
        approximate=("product",),
        inactive=(capacity - rows) * columns,
    )


def emit():
    return (
        HEADER
        + prep.fixture_config(
            tokens=512,
            groups=4096,
            overrides={"q5k": (2048, 262144), "q6k": (2048, 262144)},
        )
        + "".join(case(**row) for row in catalog())
        + "".join(rich_q6_case(c, 512 if c % 2 else 768, 13) for c in (4, 5, 8, 15, 16))
        + "".join(rich_q6_case(5, 512, 13, count) for count in (0, 1, 4, 5, -1, 6))
        + "".join(
            rich_q6_case(r, 512 if r % 2 else 768, 13, r - 1, physical_capacity=c)
            for r, c in ((4, 64), (5, 64), (8, 512), (15, 512), (16, 2048))
        )
        + "".join(
            rich_q6_case(8, 512, 13, count, physical_capacity=512)
            for count in (0, 1, 8, -1, 9)
        )
        + rich_q6_case(8, 1024, 13, 8, physical_capacity=512, complete=True)
        + "".join(
            rich_q5_case(r, c, 512 if r % 2 else 768, 13, r - 1)
            for r, c in ((4, 4), (5, 64), (8, 512), (15, 512), (16, 2048))
        )
        + "".join(rich_q5_case(8, 512, 512, 13, count) for count in (0, 1, 8, -1, 9))
        + rich_q5_case(8, 512, 1024, 13, 8, complete=True)
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
