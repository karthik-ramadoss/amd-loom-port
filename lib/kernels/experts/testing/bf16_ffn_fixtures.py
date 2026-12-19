#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sparse complete-profile FFN witnesses, preserving full physical expert strides."""

import importlib.util
import math
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rounded(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    result = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    return result, struct.unpack("<f", struct.pack("<I", result << 16))[0]


# Independent GGUF IQ4_XS anchor. Use both signs of the per-group scale and
# non-neighboring nibbles to expose an incorrect group stride or code table.
def iq4_block(expert, feature, up):
    table = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    scales = [34 if group % 2 == 0 else 29 for group in range(8)]
    code = 10 + (expert + feature + int(up)) % 5
    high = sum((scale >> 4) << (2 * group) for group, scale in enumerate(scales))
    low = sum((scale & 15) << (4 * group) for group, scale in enumerate(scales))
    d = 1 / 256
    return struct.pack("<eHI", d, high, low) + bytes([code | 0x60]) * 128, table[
        code
    ] * d * (scales[0] - 32)


def q4_0_block(expert, channel, block, up=False):
    scale = (1 + expert % 2) / 32
    phase = expert + channel + block + 3 * int(up)
    codes = [(i * 5 + phase) % 16 - 8 for i in range(32)]
    payload = bytes((codes[i] + 8) | ((codes[i + 16] + 8) << 4) for i in range(16))
    return struct.pack("<e", scale) + payload, [scale * code for code in codes]


def short_q8_plan_checks(out, raw, fanout):
    out.add(
        "kernel.decl @llm.experts.short_q8_plan(%C: index, %count: view<3xi32>) "
        "launch(%capacity: index, %header: buffer, %ids: buffer, %plan: buffer, %size: buffer)"
    )
    capacity = 5
    disjoint = list(range(4 * fanout))
    partial = disjoint.copy()
    # Three occurrences make one pair and one leftover, in different slots.
    partial[fanout + 2] = partial[3]
    partial[3 * fanout + 1] = partial[3]
    partial[fanout - 1] = -1
    for mode, active, ids in (
        ("disjoint", 4, disjoint),
        ("partial", 4, partial),
        ("singleton", 1, partial),
    ):
        name = "short_q8_plan_" + mode
        ids = [*ids, *([0] * fanout)]
        args = ["count", "ids", "plan", "size"]
        raw.blob_initializer(
            out, name + ".ids", [(0, struct.pack(f"<{len(ids)}i", *ids))]
        )
        out.func(name + ".init", args)
        out.view("count", 3, "i32")
        out.put("count", 0, active, 3, "i32")
        out.add(f"  func.call @{name}.ids(%ids) : (buffer)")
        out.end()

        # Independent grouping in grid order, then restore original slots.
        groups = {}
        if active > 1:
            for slot in range(fanout):
                for token in range(active):
                    assignment = token * fanout + slot
                    if ids[assignment] >= 0:
                        groups.setdefault(ids[assignment], []).append(assignment)
        entries = sorted(
            (
                (expert, members[i], members[i + 1] if i + 1 < len(members) else -1)
                for expert, members in groups.items()
                for i in range(0, len(members), 2)
            ),
            key=lambda record: (record[1] % fanout, record[1] // fanout),
        )
        out.func(name + ".expected", args)
        if entries:
            out.view("plan", 384, "i32")
            out.view("size", 1, "i32")
            out.put("size", 0, len(entries), 1, "i32")
            for item, entry in enumerate(entries):
                for field, value in enumerate(entry):
                    out.put("plan", item * 3 + field, value, 384, "i32")
        out.end()
        out.command(
            name + ".actual",
            args,
            f"""  %C = index.constant {capacity} : index
  %origin = index.constant 0 : offset
  %header = buffer.view %count[%origin] : buffer -> view<3xi32>
  kernel.launch @llm.experts.short_q8_plan[%C, %header](%C, %count, %ids, %plan, %size) : [index, view<3xi32>](index, buffer, buffer, buffer, buffer)""",
        )
        out.scenario(
            name,
            [
                ("count", 3, "i32", 0),
                ("ids", len(ids), "i32", 0),
                ("plan", 384, "i32", -77),
                ("size", 1, "i32", -77),
            ],
            ["plan", "size"],
        )


def main():
    qwen4 = "--qwen4" in sys.argv
    paths = {Path(p).name: p for p in sys.argv[1:-1] if p != "--qwen4"}
    h = load(paths["fixtures.py"], "ffn_helpers")
    raw = load(paths["real_weight_fixtures.py"], "ffn_raw")
    primitive = load(paths["bf16_fixtures.py"], "ffn_bf16")
    lowbit = load(paths["lowbit256_fixtures.py"], "ffn_lowbit") if qwen4 else None
    if qwen4:
        sys.path.insert(0, str(Path(paths["ultralow_fixtures.py"]).parent))
    ultralow = load(paths["ultralow_fixtures.py"], "ffn_lowbit") if qwen4 else None

    if qwen4:
        iq2_s = load(paths["iq2_s_fixtures.py"], "ffn_iq2_s")
        iq3_s = load(paths["iq3_s_fixtures.py"], "ffn_iq3_s")
        anchors = iq3_s.helpers(paths["canonical_fixtures.py"])

    def lowbit_block(tag, expert, row, block):
        if tag in (21, 22):
            encoder = iq3_s.weights if tag == 21 else iq2_s.weights
            selection = (expert + row + block) % 5
            wire, values = encoder(anchors, 256, selection + 1)
            stride = 110 if tag == 21 else 82
            return wire[selection * stride :], values[selection]
        if tag == 42:
            return ultralow.q2_block(expert + row, block)
        return ultralow.iq1_block(expert + row, block, tag == 29)

    E, F, N, fanout = (2048, 512, 256, 8) if qwen4 else (2560, 640, 512, 10)
    EB, FB = E // 32, F // 32
    last = N - 1
    out = h.Emit(model_width=E, hidden=F, experts=N, fanout=fanout)
    out.add(
        "template.decl @llm.ffn.bf16_routed(%allow_grouped:i1,%C:index,%E:index,%F:index,%N:index,%EB:index,%FB:index,%GT:index,%UT:index,%DT:index,%G:index,%U:index,%D:index,%count:view<3xi32>,%input:view<[%C]x[%E]xbf16>,%router:view<[%N]x[%E]xf32>,%shared_gate:view<[%E]xf32>,%gate:view<[%G]xi8>,%up:view<[%U]xi8>,%down:view<[%D]xi8>,%sg:buffer,%su:buffer,%sd:buffer,%output:view<[%C]x[%E]xbf16>)"
    )
    out.add(
        "template.decl @llm.ffn.bf16_routed_mixed(%allow_grouped:i1,%C:index,%E:index,%F:index,%N:index,%EB:index,%FB:index,%GT:index,%UT:index,%DT:index,%G:index,%U:index,%D:index,%SG:index,%SU:index,%SD:index,%count:view<3xi32>,%input:view<[%C]x[%E]xbf16>,%router:view<[%N]x[%E]xf32>,%shared_gate:view<[%E]xf32>,%gate:view<[%G]xi8>,%up:view<[%U]xi8>,%down:view<[%D]xi8>,%sg:buffer,%su:buffer,%sd:buffer,%output:view<[%C]x[%E]xbf16>)"
    )
    cases = (
        (1, 1, 12, 13, 7),
        (1, 1, 13, 12, 8),
        (17, 1, 12, 12, 7),
        (17, 17, 13, 13, 8),
        (1, 0, 12, 13, 7),
        (1, -1, 12, 13, 7),
        (1, 2, 12, 13, 7),
    )
    if qwen4:
        cases = tuple(
            (capacity, capacity, gate, up, down)
            for capacity in (1, 17)
            for gate, up, down in (
                (23, 12, 12),
                (13, 23, 13),
                (23, 23, 14),
                (10, 18, 10),
                (18, 10, 18),
                (19, 29, 42),
                (21, 22, 21),
                (22, 21, 22),
                (42, 42, 42),
                (12, 14, 12),
                (14, 14, 12),
                (2, 2, 2),
            )
        )
        cases += ((5, 3, 8, 8, 8), (5, 4, 8, 8, 8))
    for capacity, active, gt, ut, dt in cases:
        name = f"ffn_bf16_c{capacity}_a{'negative' if active < 0 else active}_g{gt}_u{ut}_d{dt}"
        shared_tags = (2, 2, 2) if gt == 2 else (12, 13, 14) if qwen4 else (8, 8, 8)
        sg, su, sd = shared_tags
        block_bytes = {
            2: 18,
            7: 24,
            8: 34,
            12: 144,
            13: 176,
            14: 210,
            19: 50,
            21: 110,
            22: 82,
            23: 136,
            29: 56,
            42: 18,
        }
        if lowbit:
            block_bytes.update(
                {tag: stride for tag, (_, stride) in lowbit.BLOCKS.items()}
            )
        gate_row = (
            E // (32 if gt in (2, 8) else 64 if gt == 42 else 256) * block_bytes[gt]
        )
        up_row = (
            E // (32 if ut in (2, 8) else 64 if ut == 42 else 256) * block_bytes[ut]
        )
        down_block = 32 if dt in (2, 7, 8) else 64 if dt == 42 else 256
        down_row = F // down_block * block_bytes[dt]
        shared_gate_row = E // (32 if sg in (2, 8) else 256) * block_bytes[sg]
        shared_up_row = E // (32 if su in (2, 8) else 256) * block_bytes[su]
        shared_down_block = 32 if sd in (2, 8) else 256
        shared_down_row = F // shared_down_block * block_bytes[sd]
        sizes = {
            "gate": N * F * gate_row,
            "up": N * F * up_row,
            "down": N * E * down_row,
            "sg": F * shared_gate_row,
            "su": F * shared_up_row,
            "sd": E * shared_down_row,
            "router": N * E * 4,
            "shared_gate": E * 4,
            "input": capacity * E * 2,
            "count": 12,
        }
        chunks = {key: [] for key in sizes}
        chunks["count"] = [(0, struct.pack("<iii", active, 0, 0))]
        chunks["router"] = [
            (0, struct.pack("<f", 0.25)),
            (last * E * 4, struct.pack("<f", 0.5)),
        ]
        chunks["shared_gate"] = [(0, struct.pack("<f", -0.5))]
        for row in range(capacity):
            chunks["input"].append((row * E * 2, struct.pack("<H", rounded(4.0)[0])))
        hidden = {}
        down_values = {}
        down_without_tail = {}
        for expert in (0, last, fanout - 2):
            for feature in (0, F - 1):
                projections = []
                for key, tag, stride in (("gate", gt, gate_row), ("up", ut, up_row)):
                    if tag == 2:
                        wire, values = q4_0_block(expert, feature, 0, key == "up")
                        weight = values[0]
                    elif tag == 23:
                        wire, weight = iq4_block(expert, feature, key == "up")
                    elif lowbit and tag in lowbit.BLOCKS:
                        encoder = {10: lowbit.q2_k, 18: lowbit.iq3_xxs}[tag]
                        wire, decoded = encoder(expert + feature * 7 + int(key == "up"))
                        weight = decoded[0]
                    elif tag in (19, 21, 22, 29, 42):
                        wire, values = lowbit_block(tag, expert, feature, 0)
                        weight = values[0]
                    else:
                        wire = h.packet(tag, expert, feature, 0, up=key == "up")
                        code, scale, minimum = h.decode(wire, tag, 0)
                        weight = code * scale - minimum
                    projections.append(h.F(4.0 * weight))
                    chunks[key].append(((expert * F + feature) * stride, wire))
                gate, up = projections
                exponential = h.F(math.exp(h.F(-gate)))
                silu = h.F(gate / h.F(1.0 + exponential))
                hidden[expert, feature] = rounded(h.F(silu * up))[1]
            for channel in (0, E - 1):
                partials = []
                for block, k, feature in (
                    (0, 0, 0),
                    (F // down_block - 1, down_block - 1, F - 1),
                ):
                    if dt == 2:
                        wire, values = q4_0_block(expert, channel, block)
                        weight = values[k]
                    elif dt == 7:
                        wire, decoded = primitive.q51(
                            7 + expert % 2 + channel % 2 + block, 0
                        )
                        weight = decoded[k]
                    elif lowbit and dt in lowbit.BLOCKS:
                        encoder = {10: lowbit.q2_k, 18: lowbit.iq3_xxs}[dt]
                        wire, decoded = encoder(expert + channel * 5 + block * 13)
                        weight = decoded[k]
                    elif dt in (19, 21, 22, 29, 42):
                        wire, values = lowbit_block(dt, expert, channel, block)
                        weight = values[k]
                    else:
                        wire = h.packet(dt, expert, channel, block, down=True)
                        code, scale, minimum = h.decode(wire, dt, k)
                        weight = code * scale - minimum
                    chunks["down"].append(
                        (
                            (expert * E + channel) * down_row + block * block_bytes[dt],
                            wire,
                        )
                    )
                    partials.append(h.F(hidden[expert, feature] * weight))
                down_without_tail[expert, channel] = rounded(partials[0])[1]
                down_values[expert, channel] = rounded(h.F(partials[0] + partials[1]))[
                    1
                ]
        shared_hidden = {}
        for feature in (0, F - 1):
            projections = []
            for key, tag, row_bytes, up in (
                ("sg", sg, shared_gate_row, False),
                ("su", su, shared_up_row, True),
            ):
                if tag == 2:
                    wire, values = q4_0_block(0, feature, 0, up)
                    weight = values[0]
                else:
                    wire = bytearray(h.packet(tag, 0, feature, 0, up=up))
                    # Keep the shared contribution observable after BF16 rounding.
                    for offset in (0, 2) if tag != 8 else (0,):
                        scale = struct.unpack_from("<e", wire, offset)[0]
                        struct.pack_into("<e", wire, offset, scale * 8)
                    code, scale, minimum = h.decode(wire, tag, 0)
                    weight = code * scale - minimum
                chunks[key].append((feature * row_bytes, bytes(wire)))
                projections.append(h.F(4.0 * weight))
            shared_hidden[feature] = rounded(
                h.F(
                    h.F(projections[0] / h.F(1.0 + h.F(math.exp(-projections[0]))))
                    * projections[1]
                )
            )[1]
        shared_down = {}
        shared_without_tail = {}
        for channel in (0, E - 1):
            partials = []
            for block, k, feature in (
                (0, 0, 0),
                (F // shared_down_block - 1, shared_down_block - 1, F - 1),
            ):
                if sd == 2:
                    wire, values = q4_0_block(0, channel, block)
                    weight = values[k]
                else:
                    wire = h.packet(sd, 0, channel, block, down=True)
                    code, scale, minimum = h.decode(wire, sd, k)
                    weight = code * scale - minimum
                chunks["sd"].append(
                    (channel * shared_down_row + block * block_bytes[sd], wire)
                )
                partials.append(h.F(shared_hidden[feature] * weight))
            shared_without_tail[channel] = rounded(partials[0])[1]
            shared_down[channel] = rounded(h.F(partials[0] + partials[1]))[1]
        selected = [last, 0] + list(range(1, fanout - 1))
        terms = [
            h.F(math.exp(score - 2.0)) for score in (2.0, 1.0, *([0.0] * (fanout - 2)))
        ]
        denominator = 0.0
        for term in terms:
            denominator = h.F(denominator + term)
        probabilities = [h.F(t / denominator) for t in terms]
        shared_probability = h.F(1.0 / h.F(1.0 + h.F(math.exp(2.0))))
        reference = bytearray(
            max(0, min(active, capacity)) * E * 2 if 0 <= active <= capacity else 0
        )
        for row in range(active if 0 <= active <= capacity else 0):
            for channel in (0, E - 1):
                value = 0.0
                for expert, probability in zip(selected, probabilities):
                    value = h.fmadd(
                        down_values.get((expert, channel), 0.0), probability, value
                    )
                routed_only = value
                value = h.fmadd(shared_down[channel], shared_probability, value)
                if channel == 0 and not qwen4:
                    assert (
                        rounded(routed_only)[0] != rounded(value)[0]
                    ), "shared branch is not observable"
                    assert (
                        rounded(h.fmadd(shared_down[channel], 1.0, routed_only))[0]
                        != rounded(value)[0]
                    ), "shared sigmoid is not observable"
                    no_tail = 0.0
                    for expert, probability in zip(selected, probabilities):
                        no_tail = h.fmadd(
                            down_without_tail.get((expert, channel), 0.0),
                            probability,
                            no_tail,
                        )
                    no_tail = h.fmadd(shared_down[channel], shared_probability, no_tail)
                    assert (
                        rounded(no_tail)[0] != rounded(value)[0]
                    ), "routed hidden channel639 is not observable"
                    no_shared_tail = h.fmadd(
                        shared_without_tail[channel], shared_probability, routed_only
                    )
                    assert (
                        rounded(no_shared_tail)[0] != rounded(value)[0]
                    ), "shared hidden channel639 is not observable"
                    # Slot9 must survive the whole FFN; a top8-only consumer
                    # cannot pass merely because routing published ten IDs.
                    truncated = 0.0
                    for expert, probability in zip(selected[:8], probabilities[:8]):
                        truncated = h.fmadd(
                            down_values.get((expert, channel), 0.0),
                            probability,
                            truncated,
                        )
                    truncated = h.fmadd(
                        shared_down[channel], shared_probability, truncated
                    )
                    assert (
                        rounded(truncated)[0] != rounded(value)[0]
                    ), "slot9 is not observable"
                struct.pack_into(
                    "<H", reference, (row * E + channel) * 2, rounded(value)[0]
                )
        for key in sizes:
            raw.blob_initializer(out, name + "." + key, chunks[key])
        raw.blob_initializer(
            out, name + ".reference", [(0, bytes(reference))] if reference else []
        )
        args = [
            "count",
            "input",
            "router",
            "shared_gate",
            "gate",
            "up",
            "down",
            "sg",
            "su",
            "sd",
            "output",
        ]
        out.func(name + ".init", args)
        for key in args[:-1]:
            out.add(f"  func.call @{name}.{key}(%{key}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        body = f"""  %C=index.constant {capacity}:index
  %GT=index.constant {gt}:index
  %UT=index.constant {ut}:index
  %DT=index.constant {dt}:index
  %G=index.constant {sizes['gate']}:index
  %U=index.constant {sizes['up']}:index
  %D=index.constant {sizes['down']}:index
  %SG=index.constant {sg}:index
  %SU=index.constant {su}:index
  %SD=index.constant {sd}:index
  %E=index.constant {E}:index
  %F=index.constant {F}:index
  %N=index.constant {N}:index
  %EB=index.constant {EB}:index
  %FB=index.constant {FB}:index
  %origin=index.constant 0:offset
"""
        types = {
            "count": "3xi32",
            "input": f"{capacity}x{E}xbf16",
            "router": f"{N}x{E}xf32",
            "shared_gate": f"{E}xf32",
            "gate": f'{sizes["gate"]}xi8',
            "up": f'{sizes["up"]}xi8',
            "down": f'{sizes["down"]}xi8',
            "sg": f"{F}x{EB}x34xi8",
            "su": f"{F}x{EB}x34xi8",
            "sd": f"{E}x{FB}x34xi8",
            "output": f"{capacity}x{E}xbf16",
        }
        for key in args:
            if key in {"sg", "su", "sd"}:
                continue
            body += (
                f"  %v_{key}=buffer.view %{key}[%origin]:buffer -> view<{types[key]}>\n"
            )
        target = "bf16_routed_mixed" if qwen4 else "bf16_routed"
        shared_args = "%SG,%SU,%SD," if qwen4 else ""
        shared_types = "index,index,index," if qwen4 else ""
        body += (
            f"  %allow_grouped = scalar.constant {'false' if qwen4 and capacity == 1 else 'true'} : i1\n"
            f"  template.apply<@llm.ffn.{target}>(%allow_grouped,%C,%E,%F,%N,%EB,%FB,%GT,%UT,%DT,%G,%U,%D,{shared_args}"
            + ",".join(
                "%" + key if key in {"sg", "su", "sd"} else "%v_" + key for key in args
            )
            + f"):(i1,index,index,index,index,index,index,index,index,index,index,index,index,{shared_types}"
            + ",".join(
                "buffer" if key in {"sg", "su", "sd"} else "view<" + types[key] + ">"
                for key in args
            )
            + ")"
        )
        out.command(name + ".actual", args, body)
        check_start = len(out.lines)
        out.scenario(
            name,
            [(key, sizes[key], "i8", 0) for key in args[:-1]]
            + [("output", capacity * E // 2, "i32", -13)],
            ["output"],
        )
        if gt == 2:
            # Independent scalar routing and SiLU can round the final sum
            # differently. Allow one BF16 epsilon, with bitwise guards.
            size = capacity * E
            for i in range(check_start, len(out.lines)):
                line = out.lines[i]
                if line.startswith("    check.compare<"):
                    out.lines[i] = (
                        f"    %output_bf16 = check.tensor.view %output offset(0) : "
                        f"tensor<{size // 2}xi32> -> tensor<{size}xbf16>\n" + line
                    )
                elif "check.expect.bitwise actual(%output)" in line:
                    out.lines[i] = (
                        "      check.expect.approximate actual(%output_bf16) "
                        "expected(%output_bf16) atol(0.0) rtol(0.0078125) nan(same) : "
                        f"tensor<{size}xbf16>, tensor<{size}xbf16>\n"
                    )
    if qwen4:
        short_q8_plan_checks(out, raw, fanout)
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
