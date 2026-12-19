# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Small generated subjects for the hardware bring-up ladder."""

import math
import struct
import subprocess

from tools.bench.fixture_support import Subject, fixture_scenario, pack

MATRIX = "//lib/programs/projection/testing/matrix:matrix_provider_text"


def weight_sample(root, tag, width):
    # The matrix suite owns the independently computed wire and scalar goldens.
    fixture_scenario(root)
    if tag == 39:
        # E8M0 bias 127, E2M1 nibbles 2 (+1) and 10 (-1).
        return bytes((127,)) + bytes((0xA2,)) * 16, [1.0] * 16 + [-1.0] * 16
    from codec_tile_fixtures import weights

    wire, values = weights(tag, width, 1)
    return bytes(wire), values[0]


def scalar_silu(root, name):
    s = Subject(name, fixture_scenario(root))
    s.call("kernel", "bringup.silu", (), ["input", "output"], ["buffer"] * 2)
    s.declaration = """kernel.def @bringup.silu() {
  %one = index.constant 1 : index
  %width = index.constant 64 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%width,%one,%one) : index
} launch(%input:buffer,%output:buffer) {
  %origin = index.constant 0 : offset
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 63)] : index
  %x = buffer.view %input[%origin] : buffer -> view<64xf32>
  %y = buffer.view %output[%origin] : buffer -> view<64xf32>
  %a = view.load %x[%lane] : view<64xf32> -> f32
  %one = scalar.constant 1.0 : f32
  %zero = scalar.constant 0.0 : f32
  %negative = scalar.subf %zero, %a : f32
  %exp = scalar.expf<afn> %negative : f32
  %denominator = scalar.addf %one, %exp : f32
  %result = scalar.divf %a, %denominator : f32
  view.store %result, %y[%lane] : f32, view<64xf32>
  kernel.return
}
"""
    values = [(i - 32) / 8 for i in range(64)]
    expected = [x / (1 + math.exp(-x)) for x in values]
    return s.emit(
        [("input", "f32", 64, -111.0), ("output", "f32", 64, -113.0)],
        {"input": pack(values)},
        {"output": pack(expected)},
        (("output", (0.00001, 0.00001)),),
    )


def repeat_banks(name, banks):
    copies = []
    for name_, count, stride in banks:
        copies.append(f"""  %{name_}_zero = index.constant 0 : offset
  %{name_}_start = index.constant 0 : index
  %{name_}_one = index.constant 1 : index
  %{name_}_count = index.constant {count} : index
  %{name_}_stride = index.constant {stride} : offset
  %{name_}_sample = global.load @{name}.sample_{name_} : buffer
  scf.for %{name_}_i = [%{name_}_start to %{name_}_count step %{name_}_one] {{
    %{name_}_offset = index.scale %{name_}_i, %{name_}_stride : index,offset -> offset
    buffer.copy %{name_}_sample[%{name_}_zero], %{name_}[%{name_}_offset], %{name_}_stride
  }}
""")
    return "".join(copies)


def matrix(root, name, rows, width, columns, tag):
    s = Subject(name, fixture_scenario(root))
    from canonical_fixtures import bank, fixture_config

    wire, values = weight_sample(root, tag, width)
    size = len(wire) * columns
    padded_rows = rows if rows <= 16 else (rows + 63) // 64 * 64
    if size + (rows * width + padded_rows * columns) * 4 >= 2**30:
        raise ValueError("Matrix fixture exceeds the 1 GiB input/output budget")
    # 127 is exactly representable in Q8 and a power-of-two denominator is
    # exact in F16. Both staging policies see the same nonzero activation.
    activation = 127 / 128
    # Use multiple nonzero positions while keeping the source compact.
    vector = [activation if k % 32 in (0, 17) else 0 for k in range(width)]
    expected = math.fsum(a * w for a, w in zip(vector, values, strict=True))
    s.constants_of(T=rows, K=width, N=columns, tag=tag, B=size)
    s.constants_of("offset", origin=0)
    if tag == 0:
        s.types["dynamic"] = "i32"
        s.constants.append("  %dynamic = scalar.constant -1 : i32\n")
        s.call(
            "kernel",
            "llm.projection.f32_rows_kernel",
            ["T"],
            "K N dynamic origin count input weight output".split(),
            ["index", "index", "i32", "offset", *["buffer"] * 4],
        )
    else:
        views, types = s.views(weight="view<[%B]xi8>")
        s.template(
            "llm.projection.matrix",
            "T K N tag B".split(),
            ["count", "input", *views, "output"],
            ["buffer", "buffer", *types, "buffer"],
        )
    bits = struct.unpack("<i", struct.pack("<f", expected))[0]
    expected_init = f"""  %offset = index.constant 0 : offset
  %length = index.constant {rows * columns * 4} : offset
  %expected = scalar.constant {bits} : i32
  buffer.fill %expected,%output[%offset],%length : i32
"""
    return (
        fixture_config(
            tokens=rows, outputs=columns, groups=max(4096, rows * width // 16)
        )
        + bank(name + ".sample_input", pack(vector))
        + bank(name + ".sample_weight", wire)
        + s.emit(
            [
                ("count", "i32", 3, rows),
                ("input", "f32", rows * width, 0.0),
                ("weight", "i8", size, 0),
                ("output", "f32", padded_rows * columns, -999.0),
            ],
            {},
            {},
            (("output", (0.001, 0.003)),),
            initializers=repeat_banks(
                name, (("input", rows, width * 4), ("weight", columns, len(wire)))
            ),
            expected_initializers=expected_init,
        )
    )


def projection_group(root, name, rows, width, columns, tags):
    """Exercise the shared split-bank QKV or gate/up entry point."""
    subject = Subject(name, fixture_scenario(root))
    from canonical_fixtures import bank, fixture_config

    qkv = len(tags) == 3
    legs = ("query", "key", "value") if qkv else ("gate", "up")
    activation = [127 / 128 if k % 32 in (0, 17) else 0 for k in range(width)]
    sources = [bank(name + ".sample_input", pack(activation))]
    repeats = [("input", rows, width * 4)]
    buffers = [("input", "f32", rows * width, 0.0), ("count", "i32", 3, rows)]
    expected = []
    sizes = {}
    for leg, tag, count in zip(legs, tags, columns, strict=True):
        wire, weights = weight_sample(root, tag, width)
        weight = leg + "_weight"
        sizes[leg + "_bytes"] = len(wire) * count
        buffers.append((weight, "i8", len(wire) * count, 0))
        sources.append(bank(name + ".sample_" + weight, wire))
        repeats.append((weight, count, len(wire)))
        expected.append(
            math.fsum(a * w for a, w in zip(activation, weights, strict=True))
        )

    subject.constants_of(T=rows, K=width, Q=columns[0], KV=columns[1], **sizes)
    subject.constants_of(
        **{leg + "_tag": tag for leg, tag in zip(legs, tags, strict=True)}
    )
    subject.constants_of("offset", origin=0)
    subject.constants_of("i1", prepared=0)
    weight_views, weight_types = subject.views(
        **{leg + "_weight": f"view<[%{leg}_bytes]xi8>" for leg in legs}
    )
    tag_names = [leg + "_tag" for leg in legs]
    size_names = [leg + "_bytes" for leg in legs]
    if qkv:
        symbol = "llm.projection.matrix_qkv_input"
        args = ["prepared", "T", "K", "Q", "KV", *tag_names, *size_names]
        outputs = legs
    else:
        symbol = "llm.projection.gated_dense_input"
        subject.constants_of(arithmetic=0)
        args = ["prepared", "arithmetic", "T", "K", "Q", *tag_names, *size_names]
        outputs = ("activation",)
        gate, up = expected
        expected = [gate / (1 + math.exp(-gate)) * up]
    subject.call(
        "template",
        symbol,
        (),
        [*args, "count", "input", *weight_views, *outputs],
        [
            "i1",
            *["index"] * (len(args) - 1),
            "buffer",
            "buffer",
            *weight_types,
            *["buffer"] * len(outputs),
        ],
    )
    padded = rows if rows <= 16 else (rows + 63) // 64 * 64
    expected_init = []
    for result, count, value in zip(
        outputs, columns[: len(outputs)], expected, strict=True
    ):
        buffers.append((result, "f32", padded * count, -999.0))
        bits = struct.unpack("<i", struct.pack("<f", value))[0]
        expected_init.append(f"""  %{result}_origin = index.constant 0 : offset
  %{result}_length = index.constant {rows * count * 4} : offset
  %{result}_fill = scalar.constant {bits} : i32
  buffer.fill %{result}_fill,%{result}[%{result}_origin],%{result}_length : i32
""")
    return (
        fixture_config(
            tokens=rows, outputs=max(columns), groups=max(4096, rows * width // 16)
        )
        + "".join(sources)
        + subject.emit(
            buffers,
            {},
            {},
            tuple((output, (0.003, 0.005)) for output in outputs),
            initializers=repeat_banks(name, repeats),
            expected_initializers="".join(expected_init),
        )
    )


def merge_fixture(linker, source, directory, providers=(), *, bytecode=False):
    directory.mkdir(parents=True, exist_ok=True)
    fixture = directory / "fixture.loom"
    fixture.write_text(source, encoding="utf-8")
    results = []
    for encoding in ("text", "bc") if bytecode else ("text",):
        output = directory / ("module.loombc" if encoding == "bc" else "module.loom")
        if encoding == "text" and not providers:
            results.append(fixture)
            continue
        subprocess.run(
            [
                str(linker),
                "--mode=merge",
                "--to=" + encoding,
                "--output=" + str(output),
                str(fixture),
                *map(str, providers),
            ],
            check=True,
        )
        results.append(output)
    return results


def codec(root, tag):
    fixture_scenario(root)
    from canonical_fixtures import bank, f16
    from codec_tile_fixtures import codec_check, weights

    width, columns = 256, 2
    wire, values = weights(tag, width, columns)
    scenario = f"codec{tag}_staging"
    declaration = """template.decl @ggml.qk.f16_fma16(%tag:index,%weight:buffer,%row_origin:offset,%column:index) -> (vector<16xf16>)
"""
    return (
        declaration
        + bank(f"codec{tag}.weights", wire)
        + codec_check(
            tag, wire, [[f16(v) for v in row] for row in values], width, columns
        ).replace("kernel.def target(@llm.platform.target.wave32)", "kernel.def")
        + f"check.benchmark<@{scenario}> @bench_{scenario}\n"
    )


def packing(root):
    fixture_scenario(root)
    from preparation_subjects_fixtures import HEADER, q8_case

    return HEADER + q8_case(1, 17, 17, 256)


def mxfp4(root, name):
    s = Subject(name, fixture_scenario(root))
    s.declaration = """func.decl @llm.experts.mxfp4_values(%w:buffer,%origin:offset) -> (vector<32xf32>)
kernel.def @bringup.mxfp4() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%weight:buffer,%output:buffer) {
  %origin = index.constant 0 : offset
  %values = func.call @llm.experts.mxfp4_values(%weight,%origin) : (buffer,offset) -> (vector<32xf32>)
  %dest = buffer.view %output[%origin] : buffer -> view<32xf32>
  vector.store %values,%dest[0] : vector<32xf32>,view<32xf32>
  kernel.return
}
"""
    s.body = "  kernel.launch @bringup.mxfp4[](%weight,%output) : [](buffer,buffer)\n"
    wire, expected = weight_sample(root, 39, 32)
    return s.emit(
        [("weight", "i8", len(wire), 0), ("output", "f32", 32, -999.0)],
        {"weight": wire},
        {"output": pack(expected)},
        (("output", (0.00001, 0.00001)),),
    )


def rmsnorm(root):
    s = Subject("rmsnorm", fixture_scenario(root))
    s.declaration = """template.decl @llm.rmsnorm.row(%hidden:index,%divisor:f32,%rows:index,%row:index,%out_origin:offset,%half:i1,%epsilon:f32,%input:buffer,%gamma:buffer,%output:buffer)
kernel.def @bringup.rmsnorm() {
  %one = index.constant 1 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
} launch(%input:buffer,%gamma:buffer,%output:buffer) {
  %width = index.constant 256 : index
  %one = index.constant 1 : index
  %zero = index.constant 0 : index
  %origin = index.constant 0 : offset
  %divisor = scalar.constant 256.0 : f32
  %epsilon = scalar.constant 0.00001 : f32
  %half = scalar.constant false : i1
  template.apply<@llm.rmsnorm.row>(%width,%divisor,%one,%zero,%origin,%half,%epsilon,%input,%gamma,%output) : (index,f32,index,index,offset,i1,f32,buffer,buffer,buffer)
  kernel.return
}
"""
    s.body = "  kernel.launch @bringup.rmsnorm[](%input,%gamma,%output) : [](buffer,buffer,buffer)\n"
    values = [(k % 19 - 9) / 16 for k in range(256)]
    gamma = [0.75 + (k % 5) / 16 for k in range(256)]
    rms = math.sqrt(math.fsum(v * v for v in values) / 256 + 1e-5)
    return s.emit(
        [
            ("input", "f32", 256, 0.0),
            ("gamma", "f32", 256, 1.0),
            ("output", "f32", 256, -100.0),
        ],
        {"input": pack(values), "gamma": pack(gamma)},
        {"output": pack(v * g / rms for v, g in zip(values, gamma, strict=True))},
        (("output", (0.00002, 0.00002)),),
    )


def rope(root):
    s = Subject("rope", fixture_scenario(root))
    step = -math.log(10000) / 32
    s.declaration = f"""template.decl @llm.attention.rope_neox_value(%head:index,%half:index,%rotary:index,%step:f32,%position:i32,%lane:index,%head_data:buffer) -> (f32)
kernel.def @bringup.rope() {{
  %one = index.constant 1 : index
  %threads = index.constant 64 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%threads,%one,%one) : index
}} launch(%input:buffer,%output:buffer) {{
  %origin = index.constant 0 : offset
  %head = index.constant 64 : index
  %half = index.constant 32 : index
  %step = scalar.constant {step} : f32
  %position = scalar.constant 23 : i32
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 63)] : index
  %rotated = template.apply<@llm.attention.rope_neox_value>(%head,%half,%head,%step,%position,%lane,%input) : (index,index,index,f32,i32,index,buffer) -> (f32)
  %dest = buffer.view %output[%origin] : buffer -> view<64xf32>
  view.store %rotated,%dest[%lane] : f32,view<64xf32>
  kernel.return
}}
"""
    s.body = "  kernel.launch @bringup.rope[](%input,%output) : [](buffer,buffer)\n"
    values = [(k % 17 - 8) / 16 for k in range(64)]
    output = []
    for lane in range(64):
        angle = 23 * math.exp((lane % 32) * step)
        partner = values[(lane + 32) % 64]
        output.append(
            values[lane] * math.cos(angle)
            + (-1 if lane < 32 else 1) * partner * math.sin(angle)
        )
    return s.emit(
        [("input", "f32", 64, 0.0), ("output", "f32", 64, -100.0)],
        {"input": pack(values)},
        {"output": pack(output)},
        (("output", (0.00002, 0.00002)),),
    )
