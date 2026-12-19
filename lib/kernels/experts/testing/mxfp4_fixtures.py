#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent complete MXFP4 wire-code anchors; no device-derived reference."""

import importlib.util
import math
import json
import hashlib
from pathlib import Path
import struct
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode_bits(exponent, code):
    # Independent mathematical E2M1*2^(e-127), including GGML's e=0/255
    # conventions. This does not copy the production exponent-bit recipe.
    magnitude = (0, 0.5, 1, 1.5, 2, 3, 4, 6)[code & 7]
    value = math.ldexp(magnitude, exponent - 127)
    if code > 8:
        value = -value
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def codec(h, raw, destination):
    out = h.Emit()
    wire = bytearray([99] * 19)
    expected = []
    for exponent in range(256):
        wire.append(exponent)
        wire.extend(j | ((15 - j) << 4) for j in range(16))
        expected.extend(decode_bits(exponent, j) for j in range(16))
        expected.extend(decode_bits(exponent, 15 - j) for j in range(16))
    wire.extend([99] * 13)
    raw.blob_initializer(out, "codec.wire", [(0, bytes(wire))])
    raw.blob_initializer(
        out, "codec.reference", [(0, struct.pack("<" + "I" * len(expected), *expected))]
    )
    out.add(
        """func.decl @llm.experts.mxfp4_values(%wire:buffer,%origin:offset) -> (vector<32xf32>)
kernel.def @codec.decode() {
  %blocks=index.constant 256:index
  %one=index.constant 1:index
  kernel.launch.config workgroups(%blocks,%one,%one) workgroup_size(%one,%one,%one):index
} launch(%wire:buffer,%output:buffer) {
  %block0=kernel.workgroup.id<x>:index
  %block=index.assume %block0 [range(%block0,0,255)]:index
  %stride=index.constant 17:offset
  %base=index.constant 19:offset
  %relative=index.scale %block,%stride:index,offset -> offset
  %origin=index.add %base,%relative:offset
  %values=func.call @llm.experts.mxfp4_values(%wire,%origin):(buffer,offset) -> (vector<32xf32>)
  %bits=vector.bitcast %values:vector<32xf32> to vector<32xi32>
  %zero=index.constant 0:offset
  %view=buffer.view %output[%zero]:buffer -> view<256x32xi32>
  vector.store %bits,%view[%block,0]:vector<32xi32>,view<256x32xi32>
  kernel.return
}"""
    )
    args = ["wire", "output"]
    out.func("codec.init", args)
    out.add("  func.call @codec.wire(%wire):(buffer)")
    out.end()
    out.func("codec.expected", args)
    out.add("  func.call @codec.reference(%output):(buffer)")
    out.end()
    out.command(
        "codec.actual",
        args,
        "  kernel.launch @codec.decode[](%wire,%output):[](buffer,buffer)",
    )
    out.scenario(
        "codec",
        [("wire", len(wire), "i8", 99), ("output", len(expected), "i32", 173)],
        ["output"],
    )
    Path(destination).write_text("".join(out.lines))


def oai(h, gate, up):
    g = min(gate, 7.0)
    u = max(-7.0, min(up, 7.0))
    z = h.F(h.F(1.702) * g)
    exponential = math.exp(-abs(z))
    logistic = h.F(1 / (1 + exponential) if z >= 0 else exponential / (1 + exponential))
    return h.F(h.F(g * logistic) * h.F(u + 1))


def activation(h, raw, out):
    pairs = [
        (-8.0, 7.0),
        (-7.01, 7.0),
        (-20.0, 7.0),
        (-7.0, 7.0),
        (-1.0, 0.0),
        (0.0, 7.0),
        (1.0, 0.0),
        (7.0, 7.0),
        (7.125, 7.0),
        (8.0, 7.0),
        (1.0, -8.0),
        (1.0, -7.0),
        (1.0, 7.0),
        (1.0, 8.0),
        (1.0, -1.0),
        (1.0, 1.0),
    ]
    pairs = [(h.F(g), h.F(u)) for g, u in pairs]
    expected = [oai(h, g, u) for g, u in pairs]
    for index in (0, 1, 2):
        bad = oai(h, max(-7, pairs[index][0]), pairs[index][1])
        assert abs(expected[index] - bad) > 1e-7 + 2e-5 * abs(expected[index])
    for key, values in [
        ("gate", [p[0] for p in pairs]),
        ("up", [p[1] for p in pairs]),
        ("reference", expected),
    ]:
        raw.blob_initializer(
            out, "oai." + key, [(0, struct.pack("<" + "f" * 16, *values))]
        )
    out.add("""func.decl @llm.experts.oai_swiglu(%gate:f32,%up:f32) -> (f32)
kernel.def @oai.activate() {
  %one=index.constant 1:index
  %lanes=index.constant 16:index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%lanes,%one,%one):index
} launch(%gate:buffer,%up:buffer,%output:buffer) {
  %lane0=kernel.workitem.id<x>:index
  %lane=index.assume %lane0 [range(%lane0,0,15)]:index
  %zero=index.constant 0:offset
  %gv=buffer.view %gate[%zero]:buffer -> view<16xf32>
  %uv=buffer.view %up[%zero]:buffer -> view<16xf32>
  %ov=buffer.view %output[%zero]:buffer -> view<16xf32>
  %g=view.load %gv[%lane]:view<16xf32> -> f32
  %u=view.load %uv[%lane]:view<16xf32> -> f32
  %value=func.call @llm.experts.oai_swiglu(%g,%u):(f32,f32) -> (f32)
  view.store %value,%ov[%lane]:f32,view<16xf32>
  kernel.return
}""")
    args = ["gate", "up", "output"]
    out.func("oai.init", args)
    out.add("  func.call @oai.gate(%gate):(buffer)\n  func.call @oai.up(%up):(buffer)")
    out.end()
    out.func("oai.expected", args)
    out.add("  func.call @oai.reference(%output):(buffer)")
    out.end()
    out.command(
        "oai.actual",
        args,
        "  kernel.launch @oai.activate[](%gate,%up,%output):[](buffer,buffer,buffer)",
    )
    out.scenario(
        "oai",
        [("gate", 16, "f32", 0.0), ("up", 16, "f32", 0.0), ("output", 16, "f32", 99.0)],
        ["output"],
        approx={"output": (1e-7, 2e-5)},
    )


def actual_rows(gguf, facts_path, layer, kind):
    facts = json.loads(Path(facts_path).read_text())
    assert Path(gguf).stat().st_size == facts["file_size"] == 11624759488
    selected = [0, 7, 15, 1023, 1439, 2001, 2878, 2879]
    weights, wires, biases, records = [], [], [], []
    roles = ["gate", "up"] if kind == "gate_up" else ["down"]
    with open(gguf, "rb") as source:
        for role in roles:
            name = f"blk.{layer}.ffn_{role}_exps"
            record = facts["tensors"][name + ".weight"]
            bias = facts["tensors"][name + ".bias"]
            assert (
                record["tag"] == 39
                and record["rank"] == 3
                and record["dims"] == [2880, 2880, 32, 1]
            )
            assert (
                record["bytes"] == 141004800
                and record["offset"] + record["bytes"] <= facts["file_size"]
            )
            assert (
                bias["tag"] == 0
                and bias["rank"] == 2
                and bias["dims"] == [2880, 32, 1, 1]
                and bias["bytes"] == 368640
            )
            wire = bytearray()
            values = []
            bs = []
            reads = []
            for expert in range(32):
                for column in selected:
                    offset = record["offset"] + (expert * 2880 + column) * 1530
                    source.seek(offset)
                    row = source.read(1530)
                    assert len(row) == 1530
                    wire.extend(row)
                    decoded = []
                    for begin in range(0, 1530, 17):
                        block = row[begin : begin + 17]
                        exponent = block[0]
                        codes = [v & 15 for v in block[1:]] + [
                            v >> 4 for v in block[1:]
                        ]
                        decoded.extend(
                            struct.unpack(
                                "<f", struct.pack("<I", decode_bits(exponent, c))
                            )[0]
                            for c in codes
                        )
                    assert all(map(math.isfinite, decoded))
                    values.append(decoded)
                    source.seek(bias["offset"] + (expert * 2880 + column) * 4)
                    b = struct.unpack("<f", source.read(4))[0]
                    assert math.isfinite(b)
                    bs.append(b)
                    reads.append(
                        {
                            "expert": expert,
                            "row": column,
                            "offset": offset,
                            "bytes": 1530,
                            "sha256": hashlib.sha256(row).hexdigest(),
                        }
                    )
            wires.append(bytes(wire))
            weights.append(values)
            biases.append(bs)
            records.append(
                {
                    "weight": record,
                    "bias": bias,
                    "reads": reads,
                    "repacked_sha256": hashlib.sha256(wire).hexdigest(),
                }
            )
    bound = max(math.fsum(abs(v) for v in row) for bank in weights for row in bank) * (
        8 / 83
    )
    scale = min(1.0, 2.0 ** math.floor(math.log2(2.0 / bound))) if bound else 1.0
    assert math.isfinite(scale) and scale > 0
    return (
        weights,
        wires,
        biases,
        scale,
        {
            "layer": layer,
            "kind": kind,
            "source_asset": str(gguf),
            "selected_rows": selected,
            "records": records,
            "unconditioned_l1_bound": bound,
            "input_binary_scale": scale,
            "conditioned_l1_bound": bound * scale,
        },
    )


def stage(h, raw, destination, kind, capacity, actual=None):
    # N=8 selected-row leaf uses the production kernel's parameterized encoded
    # expert stride. Public complete-operation admission remains F=D=2880.
    width, columns, experts, fanout = 2880, 8, 32, 4
    assignments = capacity * fanout
    out = h.Emit(hidden=width, experts=experts, model_width=width, fanout=fanout)
    weights, wires = [], []
    table = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
    for operand in range(2 if kind == "gate_up" else 1):
        rows, wire = [], bytearray()
        for expert in range(experts):
            for column in range(columns):
                values = []
                for block in range(width // 32):
                    exponent = 115 + (block + operand) % 3
                    codes = [
                        (k + block * 3 + expert * 7 + column * 5 + operand * 11) % 16
                        for k in range(32)
                    ]
                    wire.append(exponent)
                    wire.extend(codes[j] | (codes[j + 16] << 4) for j in range(16))
                    values.extend(
                        table[code] * 2.0 ** (exponent - 128) for code in codes
                    )
                rows.append(values)
        wires.append(bytes(wire))
        weights.append(rows)
    biases = [
        [
            h.F(
                (
                    (-8, -7, -1, 0, 1, 7, 8, 9)[(column + operand) % 8]
                    if kind == "gate_up"
                    else (column - 3) / 4
                )
                + expert / 64
            )
            for expert in range(experts)
            for column in range(columns)
        ]
        for operand in range(len(weights))
    ]
    input_scale = 1.0
    receipt = None
    if actual:
        weights, wires, biases, input_scale, receipt = actual_rows(*actual, kind)
    for operand, wire in enumerate(wires):
        raw.blob_initializer(out, f"stage.c{capacity}.weight{operand}", [(0, wire)])
    for operand, bias in enumerate(biases):
        raw.blob_initializer(
            out,
            f"stage.c{capacity}.bias{operand}",
            [(0, struct.pack("<" + "f" * len(bias), *bias))],
        )
    counts = (
        (-1, 0, 1, capacity + 1)
        if capacity == 1
        else (-1, 0, 1, capacity - 1, capacity, capacity + 1)
    )
    gu = kind == "gate_up"
    args = (
        ["count", "ids", "input", "weight", "bias"]
        + (["up", "up_bias"] if gu else [])
        + ["output"]
    )
    out.add(
        "kernel.decl @llm.experts.mxfp4_"
        + kind
        + "(%n:index,%tokens:index) launch(%n:index,%tokens:index,%count:buffer,%ids:buffer,%input:buffer,%weight:buffer,"
        + ("%up:buffer,%bias:buffer,%up_bias:buffer," if gu else "%bias:buffer,")
        + "%output:buffer)"
    )
    for active in counts:
        valid = active if 0 <= active <= capacity else 0
        name = f"mxfp4_{kind}_c{capacity}_a{active if active>=0 else 'negative'}"
        ids = [
            ((0, 31, 15, 1) if row % 2 == 0 else (-1, 32, 17, 17))[slot]
            for row in range(capacity)
            for slot in range(fanout)
        ]
        input_rows = capacity if gu else assignments
        inputs = [
            [
                h.F(h.F(((k * 11 + row * 3) % 17 - 8) / 83) * input_scale)
                for k in range(width)
            ]
            for row in range(input_rows)
        ]
        expected = []
        max_l1 = 0.0
        for assignment, eid0 in enumerate(ids):
            eid = min(31, max(0, eid0))
            values = inputs[assignment // 4 if gu else assignment]
            for column in range(columns):
                if assignment // 4 >= valid:
                    expected.append(0.0)
                    continue
                projected = []
                for operand in range(len(weights)):
                    row = weights[operand][eid * columns + column]
                    max_l1 = max(
                        max_l1, math.fsum(abs(x * y) for x, y in zip(row, values))
                    )
                    projected.append(
                        h.F(
                            h.F(math.fsum(x * y for x, y in zip(row, values)))
                            + biases[operand][eid * columns + column]
                        )
                    )
                if gu:
                    expected.append(oai(h, *projected))
                else:
                    expected.append(projected[0])
        assert max_l1 <= 2.0, max_l1
        # Inactive inputs carry NaNs; skipped rows must neither read nor leak
        # these values into any logical output. The count guard also precedes IDs.
        for row in range(input_rows):
            if (row if gu else row // 4) >= valid:
                inputs[row] = [float("nan")] * width
        flat = [value for row in inputs for value in row]
        raw.blob_initializer(
            out, name + ".count", [(0, struct.pack("<iii", active, 0, 0))]
        )
        raw.blob_initializer(
            out, name + ".ids", [(0, struct.pack("<" + "i" * len(ids), *ids))]
        )
        raw.blob_initializer(
            out, name + ".input", [(0, struct.pack("<" + "f" * len(flat), *flat))]
        )
        raw.blob_initializer(
            out,
            name + ".reference",
            [(0, struct.pack("<" + "f" * len(expected), *expected))],
        )
        out.func(name + ".init", args)
        for symbol, arg in [
            (name + ".count", "count"),
            (name + ".ids", "ids"),
            (name + ".input", "input"),
            (f"stage.c{capacity}.weight0", "weight"),
            (f"stage.c{capacity}.bias0", "bias"),
        ] + (
            [
                (f"stage.c{capacity}.weight1", "up"),
                (f"stage.c{capacity}.bias1", "up_bias"),
            ]
            if gu
            else []
        ):
            out.add(f"  func.call @{symbol}(%{arg}):(buffer)")
        out.end()
        out.func(name + ".expected", args)
        out.add(f"  func.call @{name}.reference(%output):(buffer)")
        out.end()
        launch = (
            ["count", "ids", "input", "weight"]
            + (["up", "bias", "up_bias"] if gu else ["bias"])
            + ["output"]
        )
        out.command(
            name + ".actual",
            args,
            f"  %N = index.constant {columns} : index\n  %T = index.constant {assignments} : index\n  kernel.launch @llm.experts.mxfp4_{kind}[%N,%T](%N,%T,"
            + ",".join("%" + a for a in launch)
            + ") : [index,index](index,index,"
            + ",".join("buffer" for _ in launch)
            + ")",
        )
        tensors = (
            [
                ("count", 3, "i32", 0),
                ("ids", assignments, "i32", 0),
                ("input", input_rows * width, "f32", 0.0),
                ("weight", len(wires[0]), "i8", 0),
                ("bias", experts * columns, "f32", 0.0),
            ]
            + (
                [
                    ("up", len(wires[1]), "i8", 0),
                    ("up_bias", experts * columns, "f32", 0.0),
                ]
                if gu
                else []
            )
            + [("output", assignments * columns, "f32", 99.0)]
        )
        out.scenario(
            name,
            tensors,
            ["output"],
            approx={"output": (5e-4, 2e-3) if gu else (1e-4, 5e-4)},
            repeat=3 if capacity == 17 else 1,
        )
    if gu and capacity == 1:
        activation(h, raw, out)
    if receipt:
        receipt.update(
            {
                "capacity": capacity,
                "gate_atol": 5e-4,
                "gate_rtol": 2e-3,
                "down_atol": 1e-4,
                "down_rtol": 5e-4,
            }
        )
        Path(str(destination) + ".receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
    Path(destination).write_text("".join(out.lines))


def decode_residual(h, raw, destination, E=128, F=96, X=4, packed=False):
    out = h.Emit(model_width=E, hidden=F, experts=X, fanout=4)
    out.add(
        "template.decl @llm.ffn.mxfp4_decode_residual(%C: index, %D: index, %F: index, %X: index, %GU: index, %DB: index, %count: view<3xi32>, %ids: view<[%C]x4xi32>, %weights: view<[%C]x4xf32>, %input: view<[%C]x[%D]xf32>, %gate: view<[%GU]xi8>, %up: view<[%GU]xi8>, %down: view<[%DB]xi8>, %bg: view<[%X]x[%F]xf32>, %bu: view<[%X]x[%F]xf32>, %bd: view<[%X]x[%D]xf32>, %residual: view<[%C]x[%D]xf32>)"
    )
    inputs = [((i % 11) - 5) / 32 for i in range(E)]
    projected_inputs = inputs
    if packed:
        codes, metadata = h.quantize(inputs)
        projected_inputs = [code * metadata[i // 32][0] for i, code in enumerate(codes)]
    ids, weights = (X - 1, 0, 2, 1), (0.375, 0.125, 0.25, 0.25)
    seed = -13.0

    def fp32_bytes(values):
        return struct.pack(f"<{len(values)}f", *values)

    def matrix(rows, width, salt):
        data, decoded = bytearray(), []
        for r in range(rows):
            row = []
            for i in range(width // 32):
                exponent = 119 + (r + i + salt) % 4
                nibble = [(r * 3 + i + j * 5 + salt) % 16 for j in range(32)]
                data.append(exponent)
                data.extend(nibble[j] | (nibble[j + 16] << 4) for j in range(16))
                row.extend(
                    struct.unpack("<f", struct.pack("<I", decode_bits(exponent, n)))[0]
                    for n in nibble
                )
            decoded.append(row)
        return bytes(data), decoded

    gate, dgate = matrix(X * F, E, 0)
    up, dup = matrix(X * F, E, 3)
    down, ddown = matrix(X * E, F, 5)
    bg = [((i % 7) - 2) / 64 for i in range(X * F)]
    bu = [((i % 11) - 3) / 64 for i in range(X * F)]
    bd = [((i % 13) - 1) / 32 for i in range(X * E)]
    reference = [0.0] * E
    for expert, probability in zip(ids, weights):
        hidden = []
        for i in range(F):
            r = expert * F + i
            g = h.F(
                math.fsum(a * b for a, b in zip(projected_inputs, dgate[r])) + bg[r]
            )
            u = h.F(math.fsum(a * b for a, b in zip(projected_inputs, dup[r])) + bu[r])
            hidden.append(oai(h, g, u))
        if packed:
            codes, metadata = h.quantize(hidden, enforce_fixture_domain=False)
            hidden = [code * metadata[i // 32][0] for i, code in enumerate(codes)]
        for i in range(E):
            r = expert * E + i
            value = h.F(math.fsum(a * b for a, b in zip(hidden, ddown[r])) + bd[r])
            reference[i] = h.fmadd(probability, value, reference[i])
    reference = [h.F(seed + v) for v in reference]
    assert len(set(reference)) > 8
    tensors = {
        "count": ("3xi32", None),
        "ids": ("1x4xi32", struct.pack("<4i", *ids)),
        "weights": ("1x4xf32", fp32_bytes(weights)),
        "input": (f"1x{E}xf32", fp32_bytes(inputs)),
        "gate": (f"{len(gate)}xi8", gate),
        "up": (f"{len(up)}xi8", up),
        "down": (f"{len(down)}xi8", down),
        "bg": (f"{X}x{F}xf32", fp32_bytes(bg)),
        "bu": (f"{X}x{F}xf32", fp32_bytes(bu)),
        "bd": (f"{X}x{E}xf32", fp32_bytes(bd)),
        "residual": (f"1x{E}xf32", None),
    }
    for key, (_, data) in tensors.items():
        if data:
            raw.blob_initializer(out, "mxfp4_decode." + key, [(0, data)])
    args = list(tensors)
    for active in (0, 1, 2):
        name = f"mxfp4_residual_d{E}_f{F}_c1_a{active}"
        out.func(name + ".init", args)
        for key, (_, data) in tensors.items():
            if data:
                out.add(f"  func.call @mxfp4_decode.{key}(%{key}) : (buffer)")
        out.end()
        if active == 1:
            raw.blob_initializer(out, name + ".gold", [(0, fp32_bytes(reference))])
        out.func(name + ".expected", args)
        if active == 1:
            out.add(f"  func.call @{name}.gold(%residual) : (buffer)")
        out.end()
        body = "".join(
            f"  %{key} = index.constant {value} : index\n"
            for key, value in zip(
                ("C", "D", "F", "X", "GU", "DB"), (1, E, F, X, len(gate), len(down))
            )
        )
        body += "  %zero = index.constant 0 : offset\n"
        for key, (shape, _) in tensors.items():
            body += (
                f"  %v_{key} = buffer.view %{key}[%zero] : buffer -> view<{shape}>\n"
            )
        body += (
            "  template.apply<@llm.ffn.mxfp4_decode_residual>(%C, %D, %F, %X, %GU, %DB, "
            + ", ".join("%v_" + key for key in args)
            + ") : (index, index, index, index, index, index, "
            + ", ".join(f"view<{shape}>" for shape, _ in tensors.values())
            + ")"
        )
        out.command(name + ".actual", args, body)
        flat = [("count", 3, "i32", active)]
        for key, data in ((k, d) for k, (_, d) in tensors.items() if d):
            flat.append((key, len(data), "i8", 0))
        flat.append(("residual", E, "f32", seed))
        out.scenario(
            name,
            flat,
            ["residual"],
            approx={"residual": (2e-5, 2e-6)} if active == 1 else {},
        )
    Path(destination).write_text("".join(out.lines))


def main():
    paths = {Path(p).name: p for p in sys.argv[1:3]}
    h = load(paths["fixtures.py"], "mxfp4_helpers")
    raw = load(paths["real_weight_fixtures.py"], "mxfp4_rodata")
    if len(sys.argv) == 4:
        codec(h, raw, sys.argv[3])
    elif sys.argv[4] in ("decode_residual", "decode_residual_packed"):
        decode_residual(
            h, raw, sys.argv[3], packed=sys.argv[4] == "decode_residual_packed"
        )
    else:
        actual = (
            (sys.argv[6], sys.argv[7], int(sys.argv[8])) if len(sys.argv) == 9 else None
        )
        stage(h, raw, sys.argv[3], sys.argv[4], int(sys.argv[5]), actual)


if __name__ == "__main__":
    main()
