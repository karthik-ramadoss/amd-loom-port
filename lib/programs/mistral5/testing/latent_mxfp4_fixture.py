# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate routed-expert microbenchmarks and independent guarded goldens.

Pass latent_relu2_experts.loom and a disk-backed output directory. Link each
fixture with the native grouped experts and use its bench or golden symbol.
The benchmark cases use Nano's exact expert bank, widths, and fanout.
"""

from array import array
import math
from pathlib import Path
import struct
import sys

EXPERTS = 512
TOP = 10
CODEBOOK = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
SENTINEL = -71.0


def npy_header(output, descriptor, shape):
    header = repr({"descr": descriptor, "fortran_order": False, "shape": shape})
    header += " " * (-(len(header) + 11) % 64) + "\n"
    output.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)))
    output.write(header.encode())


def write_array(path, descriptor, shape, values):
    with path.open("wb") as output:
        npy_header(output, descriptor, shape)
        if sys.byteorder != "little":
            values.byteswap()
        values.tofile(output)


def codes(expert, row, down, block=0):
    if down:
        return (expert + row + block) % 7 + 1, (
            9 if (row + block) % 4 >= 2 else 1
        ) + expert % 4
    return (expert + block) % 7 + 1, (9 if (row + block) % 4 == 3 else 1) + expert % 5


def exponent(down, block=0):
    return (119 if down else 120) + block % 3


def write_bank(path, rows, width, down, varied):
    with path.open("wb") as output:
        npy_header(output, "|i1", (EXPERTS * rows * (width // 32) * 17,))
        for expert in range(EXPERTS):
            tile = bytearray()
            for row in range(4):
                for block in range(width // 32):
                    phase = block if varied else 0
                    low, high = codes(expert, row, down, phase)
                    tile.extend(bytes((exponent(down, phase),)))
                    tile.extend(bytes((low | high << 4,)) * 16)
            output.write(tile * (rows // 4))


def act_bf16(value):
    bounded = 16.0 * math.tanh(value / 16.0)
    (bits,) = struct.unpack("<I", struct.pack("<f", bounded))
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    (value,) = struct.unpack("<f", struct.pack("<I", rounded))
    return max(value, 0.0) ** 2


def block_coefficient(expert, row, down, block):
    lo, hi = codes(expert, row, down, block)
    return math.ldexp(CODEBOOK[lo] + CODEBOOK[hi], exponent(down, block) - 128)


def expert_sum(expert, column, token, latent, hidden, grouped, varied):
    inputs = (1 + token % 3) / 32
    activated = []
    up_blocks, down_blocks = latent // 32, hidden // 32

    def sum_blocks(row, down, blocks):
        if varied:
            return math.fsum(
                block_coefficient(expert, row, down, block) for block in range(blocks)
            )
        return blocks * block_coefficient(expert, row, down, 0)

    for row in range(4):
        dot = 16 * inputs * sum_blocks(row, False, up_blocks)
        value = act_bf16(dot)
        if grouped:
            # This fixture needs no scaled-F16 shift before the down projection.
            assert value < 8192
            value = struct.unpack("<e", struct.pack("<e", value))[0]
        activated.append(value)
    # Each nibble half covers all four hidden-row phases evenly.
    return 4 * math.fsum(activated) * sum_blocks(column, True, down_blocks)


def case(output, declaration, name, tokens, latent, hidden, active, varied=False):
    up_bytes = EXPERTS * hidden * (latent // 32) * 17
    down_bytes = EXPERTS * latent * (hidden // 32) * 17
    data = output / name
    data.mkdir(exist_ok=True)
    suffix = "-varied" if varied else ""
    up_path = output / f"up-{latent}-{hidden}{suffix}.npy"
    down_path = output / f"down-{latent}-{hidden}{suffix}.npy"
    for path, rows, width, down in (
        (up_path, hidden, latent, False),
        (down_path, latent, hidden, True),
    ):
        if not path.exists():
            write_bank(path, rows, width, down, varied)

    # Prefill distributes the assignments across all experts. Each decode
    # iteration reads the first and last banks as well as interior experts.
    ids = [
        [(token * 19 + rank * 113) % EXPERTS for rank in range(TOP)]
        for token in range(tokens)
    ]
    ids[0][-1] = EXPERTS - 1
    weights = [(rank + 1) / 32 for rank in range(TOP)]
    expected = array("f")
    for token, selected in enumerate(ids):
        row = [
            (
                math.fsum(
                    w * expert_sum(e, col, token, latent, hidden, tokens > 1, varied)
                    for e, w in zip(selected, weights)
                )
                if token < active
                else 0.0
            )
            for col in range(4)
        ]
        expected.extend(row * (latent // 4))
    assert not active or max(map(abs, expected)) > 0.1

    write_array(data / "expected.npy", "<f4", (tokens, latent), expected)
    write_array(data / "count.npy", "<i4", (3,), array("i", [active, 0, 0]))
    write_array(
        data / "ids.npy",
        "<i4",
        (tokens, TOP),
        array("i", (e for row in ids for e in row)),
    )
    write_array(
        data / "weights.npy", "<f4", (tokens, TOP), array("f", weights * tokens)
    )
    write_array(
        data / "input.npy",
        "<f4",
        (tokens, latent),
        array("f", ((1 + i % 3) / 32 for i in range(tokens) for _ in range(latent))),
    )

    types = dict(
        count="3xi32",
        x=f"{tokens}x{latent}xf32",
        ids=f"{tokens}x{TOP}xi32",
        weights=f"{tokens}x{TOP}xf32",
        up=f"{up_bytes}xi8",
        down=f"{down_bytes}xi8",
        out=f"{tokens}x{latent}xf32",
    )
    names = tuple(types)
    inputs = dict(
        count=data / "count.npy",
        x=data / "input.npy",
        ids=data / "ids.npy",
        weights=data / "weights.npy",
        up=up_path,
        down=down_path,
    )
    binding_names = ", ".join("%" + n for n in names)
    bindings = ", ".join(f"%{n}: buffer" for n in names)
    view_args = ", ".join(f"%{n}_view" for n in names)
    view_types = ", ".join(f"view<{t}>" for t in types.values())
    tensor_types = ", ".join(f"tensor<{t}>" for t in types.values())
    view_ops = "\n".join(
        f"  %{n}_view = buffer.view %{n}[%origin] : buffer -> view<{t}>"
        for n, t in types.items()
    )
    init = "\n".join(
        f'    %{n} = check.file.read.npy path("{p}") : tensor<{types[n]}>'
        for n, p in inputs.items()
    )
    params = dict(
        C=tokens,
        D=latent,
        F=hidden,
        X=EXPERTS,
        T=TOP,
        tag=39,
        UB=up_bytes,
        DB=down_bytes,
    )
    constants = "\n".join(
        f"  %{key} = index.constant {value} : index" for key, value in params.items()
    )
    y = types["out"]
    owner = f"tensor<{tokens * latent + 8}xf32>"
    finish = 4 * (4 + tokens * latent)
    expectation = (
        f"approximate actual(%out) expected(%gold) atol(0.00015) rtol(0.0025) nan(same) : tensor<{y}>, tensor<{y}>"
        if active
        else f"bitwise actual(%out) expected(%gold) : tensor<{y}>"
    )
    source = f"""{declaration}
func.def @nano.{name}.noop({bindings}) {{ func.return }}
command.def public @nano.{name}.actual() launch({bindings}) {{
  %origin = index.constant 0 : offset
{constants}
{view_ops}
  template.apply<@llm.ffn.latent_relu2_selected>(%C, %D, %F, %X, %T, %tag, %tag, %UB, %DB, {view_args}) : ({'index, ' * 9}{view_types})
  command.return
}}
check.scenario @nano.{name}.golden {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
{init}
    %owner = check.generate.fill value({SENTINEL}) : {owner}
    %guard = check.generate.fill value({SENTINEL}) : tensor<4xf32>
    %lower = check.tensor.view %owner offset(0) : {owner} -> tensor<4xf32>
    %upper = check.tensor.view %owner offset({finish}) : {owner} -> tensor<4xf32>
    %out = check.tensor.view %owner offset(16) : {owner} -> tensor<{y}>
    %gold = check.file.read.npy path("{data / 'expected.npy'}") : tensor<{y}>
    check.compare<@nano.{name}.actual, @nano.{name}.noop>({binding_names}) : ({tensor_types}) -> () {{
      check.expect.{expectation}
      check.expect.bitwise actual(%lower) expected(%guard) : tensor<4xf32>
      check.expect.bitwise actual(%upper) expected(%guard) : tensor<4xf32>
    }}
  }}
  check.return
}}
check.benchmark<@nano.{name}.golden> @nano.{name}.bench
"""
    (output / f"{name}.loom").write_text(source)


def main():
    program, output = map(Path, sys.argv[1:])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    declaration = next(
        line
        for line in program.read_text().splitlines()
        if line.startswith("template.decl @llm.ffn.latent_relu2_selected(")
    )
    for name, tokens, latent, hidden, active in (
        ("decode", 1, 768, 4096, 1),
        ("prefill", 512, 768, 4096, 512),
        ("prefill_partial", 17, 576, 320, 13),
        ("edge", 1, 576, 320, 1),
        ("inactive", 1, 576, 320, 0),
    ):
        case(
            output,
            declaration,
            name,
            tokens,
            latent,
            hidden,
            active,
            varied=name in ("prefill_partial", "edge", "inactive"),
        )


if __name__ == "__main__":
    main()
