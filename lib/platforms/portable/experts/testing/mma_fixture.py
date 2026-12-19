# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Sparse grouped-expert fixtures with an independent scalar F64 oracle."""

from functools import lru_cache
import math
import struct
import sys
import importlib.util
from pathlib import Path


def load_fixture_helpers(path):
    spec = importlib.util.spec_from_file_location("portable_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(None)
def weights(tag, seed, width):
    length = 32 if tag in (8, 39) else 256
    raw, expected = bytearray(), []
    for block in range(width // length):
        if tag == 12:
            code = (seed * 5 + block * 3) % 15
            raw.extend(struct.pack("<2e", 1 / 512, 1 / 256))
            raw.extend(bytes([1] * 8 + [17] * 4))
            raw.extend(bytes([17 * code]) * 128)
            value = code / 512 - 1 / 256
        elif tag == 14:
            code = (seed * 5 + block * 11) % 64
            raw.extend(bytes([(code & 15) * 17]) * 128)
            raw.extend(bytes([(code >> 4) * 85]) * 64)
            scale = -2 if (seed + block) % 2 else 3
            raw.extend(struct.pack("<16b", *([scale] * 16)))
            raw.extend(struct.pack("<e", 1 / 1024))
            value = (code - 32) * scale / 1024
        elif tag == 39:
            exponent = 118 + (seed + 3 * block) % 6
            if block == 0 and seed % 17 == 0:
                exponent = 141
            elif block == 1 and seed % 11 == 0:
                exponent = 103
            low = [(seed * 5 + 3 * lane + block) % 16 for lane in range(16)]
            high = [(seed * 3 + 5 * lane + block + 1) % 16 for lane in range(16)]
            raw.append(exponent)
            raw.extend(lo | (hi << 4) for lo, hi in zip(low, high))
            table = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
            expected.extend(
                math.ldexp(table[code], exponent - 128) for code in low + high
            )
            continue
        else:
            code = (seed * 7 + block * 13) % 127 - 63
            raw.extend(struct.pack("<e", 1 / 512))
            raw.extend(struct.pack("<32b", *([code] * 32)))
            value = code / 512
        expected.extend([value] * length)
    return bytes(raw), tuple(expected)


def one(tag, kind, biased=False, clipped_rows=None, second_slice_only=False, k=256):
    m, n, x, top = 512 if tag == 39 else 128, 19, 4, 1
    g = 256
    r = m if kind else g
    mapping = [0] + [-1] * 63 + list(range(1, 66)) + [-1] * 63 + [-1] * 64
    expert = [0, 2, 2, -1]
    occupied = 192 if clipped_rows is None else clipped_rows
    if clipped_rows is not None:
        # The second slice has data even when the occupied prefix excludes it.
        mapping[16] = 66
    if second_slice_only:
        mapping[0] = -1
        mapping[16] = 0

    def activations(row):
        return [((j * 3 + row * 11) % 29 - 14) / 128 for j in range(k)]

    values = [activations(i) for i in range(r)]
    factors = [1 + row % 3 / 8 for row in range(r)]
    gt = tag
    ut = {12: 14, 14: 8, 8: 12, 39: 39}[tag] if kind and k >= 256 else tag

    def bank(codec, operand):
        return b"".join(
            weights(codec, e * 7 + col * 3 + operand, k)[0]
            for e in range(x)
            for col in range(n)
        )

    gate, up = bank(gt, 3), bank(ut, 13)
    gate_bias = [[(e + col % 5 - 2) / 8 for col in range(n)] for e in range(x)]
    up_bias = [[(e * 2 - col % 7) / 4 for col in range(n)] for e in range(x)]
    segments = []
    output = []
    for row, entry in enumerate(mapping):
        start = len(output)
        if entry < 0 or row >= occupied:
            output.extend([-71.0] * n)
            tol = None
        else:
            src = entry if kind else row
            e = expert[row // 64]
            for j in range(n):
                left = (
                    math.fsum(
                        a * w
                        for a, w in zip(
                            values[src], weights(gt, e * 7 + j * 3 + 3, k)[1]
                        )
                    )
                    * factors[src]
                )
                right = (
                    math.fsum(
                        a * w
                        for a, w in zip(
                            values[src], weights(ut, e * 7 + j * 3 + 13, k)[1]
                        )
                    )
                    * factors[src]
                )
                if biased:
                    left += gate_bias[e][j]
                    right += up_bias[e][j]
                    if kind:
                        left = min(left, 7)
                        right = 1 + max(-7, min(right, 7))
                if kind:
                    scaled = left * (1.702 if biased else 1)
                    sigmoid = (
                        1 / (1 + math.exp(-scaled))
                        if scaled >= 0
                        else (math.exp(scaled) / (1 + math.exp(scaled)))
                    )
                    output.append(left * sigmoid * right)
                else:
                    output.append(left)
            tol = 2e-5
        if segments and segments[-1][2] == tol:
            begin, length, old_tol = segments.pop()
            segments.append((begin, length + n, old_tol))
        else:
            segments.append((start, n, tol))
    inputs = {
        "tiles": (g // 64, "i32", pack("i", expert)),
        "ids": (g, "i32", pack("i", mapping)),
        "x": (r * k, "f16", pack("e", [v for row in values for v in row])),
        "scales": (
            r * 2,
            "f32",
            pack("f", [v for factor in factors for v in (1, factor)]),
        ),
        "gate": (len(gate), "i8", gate),
        "up": (len(up), "i8", up),
        "count": (3, "i32", pack("i", [m, 0, 0])),
        "occupied": (1, "i32", pack("i", [occupied])),
    }
    # The grouped primitive uses rank-two views. The check record flattens the same storage.
    views = {
        "tiles": f"{g//64}xi32",
        "ids": f"{g}xi32",
        "x": f"{r}x{k}xf16",
        "scales": f"{r}x2xf32",
        "gate": f"{len(gate)}xi8",
        "up": f"{len(up)}xi8",
        "count": "3xi32",
        "occupied": "1xi32",
        "out": f"{g}x{n}xf32",
    }
    setup = constants(
        G=g,
        M=m,
        K=k,
        N=n,
        X=x,
        T=top,
        Q=g // 64,
        R=r,
        GB=len(gate),
        UB=len(up),
        gt=gt,
        ut=ut,
        kind=kind,
        minimum=16,
    )
    setup += "\n  %origin = index.constant 0 : offset\n  %clip = scalar.constant true : i1\n  %limit = scalar.constant 0.0 : f32\n"
    for name, shape in views.items():
        setup += (
            f"  %{name}_view = buffer.view %{name}[%origin] : buffer -> view<{shape}>\n"
        )
    args = ("count", "occupied", "tiles", "ids", "x", "scales", "gate", "up", "out")
    name = f"portable.moe.tag{tag}.kind{kind}" + (".biased" if biased else "")
    if clipped_rows is not None:
        name += f".clip{clipped_rows}"
    if second_slice_only:
        name += ".second_slice_only"
    if k != 256:
        name += f".k{k}"
    body = (
        setup
        + f"  template.apply<@llm.ffn.grouped_generic.launch_large>(%G, %M, %K, %N, %X, %T, %Q, %R, %GB, %UB, %gt, %ut, %kind, %minimum, %count_view, %clip, %occupied_view, %tiles_view, %ids_view, %x_view, %scales_view, %gate_view, %up_view, %out_view, %limit) : ({'index, ' * 14}view<3xi32>, i1, "
        + ", ".join(f"view<{views[a]}>" for a in args[1:])
        + ", f32)\n"
    )
    if biased:
        for name_, values_ in (("bg", gate_bias), ("bu", up_bias)):
            inputs[name_] = (
                x * n,
                "f32",
                pack("f", [v for row in values_ for v in row]),
            )
        types = ", ".join(f"view<{views[a]}>" for a in args)
        body = (
            setup
            + "  %biased = scalar.constant true : i1\n"
            + "  kernel.launch @llm.portable.experts.grouped_mxfp4_mma[%G, %N]"
            + "(%gt, %ut, %kind, %G, %M, %K, %N, %X, %T, %minimum, %clip, "
            + ", ".join(f"%{a}_view" for a in args)
            + ", %limit, %biased, %bg, %bu)"
            + f" : [index, index]({'index, ' * 10}i1, {types}, f32, i1, buffer, buffer)\n"
        )
    return (
        fixture(name, inputs, {"out": ("f32", output, segments)}, body)
        + f"\ncheck.benchmark<@{name}.golden> @{name}.bench\n"
    )


def precision_witness(indexed):
    """The first expert SwiGLU stage differs before down projection or routing-weight reduction."""
    m, k, n, g = 16, 2048, 512, 64
    # In each block Q8 keeps the maximum and quantizes the smaller nonzero
    # activations to zero. All inputs and decoded weights are exact in F16.
    row = (1.0,) + (1 / 512,) * 31
    source = row * (k // len(row))
    q8_scale = struct.unpack("<e", struct.pack("<e", 1 / 127))[0]
    quantized = ((127 * q8_scale,) + (0.0,) * 31) * (k // len(row))
    gate = [weights(12, col * 3 + 3, k) for col in range(n)]
    up = [weights(12, col * 3 + 13, k) for col in range(n)]
    gate_bytes = b"".join(wire for wire, _ in gate)
    up_bytes = b"".join(wire for wire, _ in up)

    def products(activation):
        result = []
        for column in range(n):
            gate_dot = math.fsum(a * b for a, b in zip(activation, gate[column][1]))
            up_dot = math.fsum(a * b for a, b in zip(activation, up[column][1]))
            result.append(gate_dot * up_dot / (1 + math.exp(-gate_dot)))
        return result

    half = products(source)
    split_q8 = products(quantized)
    assert max(abs(a - b) for a, b in zip(half, split_q8)) > 0.01
    inputs = {
        "count": (3, "i32", pack("i", (m, 0, 0))),
        "gate": (len(gate_bytes), "i8", gate_bytes),
        "up": (len(up_bytes), "i8", up_bytes),
    }
    body = constants(G=g, M=m, K=k, N=n, X=1, one=1, B=len(gate_bytes), kind=4, min=0)
    body += "\n  %origin = index.constant 0 : offset\n"
    body += "  %control = buffer.view %count[%origin] : buffer -> view<3xi32>\n"
    if indexed:
        inputs.update(
            ids=(m, "i32", pack("i", (0,) * m)),
            x=(m * k, "f32", pack("f", source * m)),
        )
        body += f"  %bytes = index.constant {m * k * 5 // 4} : offset\n"
        body += "  %packet = buffer.alloca<global> align(256) %bytes : buffer\n"
        body += "  %tag = index.constant 12 : index\n"
        body += """  kernel.launch @llm.experts.pack_split_q8_small[%M, %K, %one, %min, %control](%M, %K, %one, %count, %x, %packet) : [index, index, index, index, view<3xi32>](index, index, index, buffer, buffer, buffer)
  kernel.launch @llm.experts.indexed_swiglu_w2_small[%tag, %tag, %N, %M, %K, %X, %one, %min, %control](%tag, %tag, %N, %M, %K, %X, %one, %count, %ids, %packet, %gate, %up, %out) : [index, index, index, index, index, index, index, index, view<3xi32>](index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
"""
        expected = split_q8 * m
        segments = [(0, m * n, 2e-5)]
    else:
        inputs.update(
            ids=(g, "i32", pack("i", (*range(m), *([-1] * (g - m))))),
            x=(m * k, "f16", pack("e", source * m)),
            scales=(m * 2, "f32", pack("f", (1.0,) * (m * 2))),
            tiles=(1, "i32", pack("i", (0,))),
            occupied=(1, "i32", pack("i", (g,))),
        )
        shapes = {
            "ids": "[%G]xi32",
            "x": "[%M]x[%K]xf16",
            "scales": "[%M]x2xf32",
            "gate": "[%B]xi8",
            "up": "[%B]xi8",
            "tiles": "1xi32",
            "occupied": "1xi32",
            "out": "[%G]x[%N]xf32",
        }
        for arg, shape in shapes.items():
            body += f"  %{arg}_view = buffer.view %{arg}[%origin] : buffer -> view<{shape}>\n"
        body += """  %tag = index.constant 12 : index
  %clip = scalar.constant true : i1
  %limit = scalar.constant 0.0 : f32
  template.apply<@llm.ffn.grouped_generic.launch_large>(%G, %M, %K, %N, %X, %one, %one, %M, %B, %B, %tag, %tag, %kind, %min, %control, %clip, %occupied_view, %tiles_view, %ids_view, %x_view, %scales_view, %gate_view, %up_view, %out_view, %limit) : (index, index, index, index, index, index, index, index, index, index, index, index, index, index, view<3xi32>, i1, view<1xi32>, view<1xi32>, view<[%G]xi32>, view<[%M]x[%K]xf16>, view<[%M]x2xf32>, view<[%B]xi8>, view<[%B]xi8>, view<[%G]x[%N]xf32>, f32)
"""
        expected = half * m + [-71.0] * ((g - m) * n)
        segments = [(0, m * n, 2e-5), (m * n, (g - m) * n, None)]

    name = "portable.moe.q4k_precision." + ("indexed" if indexed else "grouped")
    return fixture(name, inputs, {"out": ("f32", expected, segments)}, body)


if __name__ == "__main__":
    helper_path, provider_path, output = sys.argv[1:]
    helper = load_fixture_helpers(helper_path)
    fixture, pack, constants = helper.fixture, helper.pack, helper.constants
    declaration = next(
        line
        for line in Path(provider_path).read_text().splitlines()
        if line.startswith("template.decl @llm.ffn.grouped_generic.launch_large(")
    )
    kernel = next(
        line
        for line in Path(provider_path).read_text().splitlines()
        if " @llm.portable.experts.grouped_mxfp4_mma(" in line
    )
    launch = (
        Path(provider_path)
        .read_text()
        .split(kernel, 1)[1]
        .split("} launch(", 1)[1]
        .split(") {", 1)[0]
    )
    kernel_decl = (
        "kernel.decl "
        + kernel.split(" @", 1)[1].removesuffix(" {")
        + f" launch({launch})"
    )
    Path(output).write_text(
        "kernel.decl @"
        + kernel_decl.removeprefix("kernel.decl ")
        + "\n"
        + declaration
        + "\n"
        + "\n".join(one(tag, kind) for tag in (12, 14, 8, 39) for kind in (0, 4))
        + "\n"
        + "\n".join(one(39, kind, biased=True) for kind in (0, 4))
        + "\n"
        + "\n".join(one(12, 4, clipped_rows=rows) for rows in (16, 17))
        + "\n"
        + one(12, 4, second_slice_only=True)
        + "\n"
        + one(8, 4, k=32)
        + "\n"
        + "kernel.decl @llm.experts.pack_split_q8_small(%rows:index,%width:index,%active_rows:index,%minimum:index,%control:view<3xi32>) launch(%rows_arg:index,%width_arg:index,%active_rows:index,%count:buffer,%x:buffer,%xq:buffer)\n"
        + "kernel.decl @llm.experts.indexed_swiglu_w2_small(%gate_tag:index,%up_tag:index,%n:index,%tokens:index,%width:index,%experts:index,%fanout:index,%minimum:index,%control:view<3xi32>) launch(%gate_tag:index,%up_tag:index,%n_arg:index,%tokens_arg:index,%width_arg:index,%experts_arg:index,%fanout_arg:index,%count:buffer,%ids:buffer,%x:buffer,%w:buffer,%w2:buffer,%y:buffer)\n"
        + precision_witness(indexed=False)
        + precision_witness(indexed=True)
    )
