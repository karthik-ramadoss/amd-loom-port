# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Exercise the three production GDP convolution streams without a checkpoint."""

from pathlib import Path
import struct
import sys

from goldens import bf16, bf16_bits, convolution_sample, data, floats, initializer

WIDTHS = {"q": 24 * 128, "k": 24 * 128 * 3, "v": 24 * 64 * 3}
PERIOD = 4
TAPS = 4
HISTORY = TAPS - 1
KERNEL = "llm.mistral5.gdp.convolution_tiled"
BASELINE = "llm.mistral5.gdp.convolution_baseline"


def history_bytes(history):
    values = [bf16_bits(x) for channel in history for x in channel]
    return struct.pack(f"<{len(values)}H", *values)


def stream(width, rows, position):
    weights = [data(TAPS, channel + width) for channel in range(width)]
    if position:
        prior = [data(width, position - HISTORY + i) for i in range(HISTORY)]
        history = [list(map(bf16, channel)) for channel in zip(*prior)]
    else:
        history = [[0.0] * HISTORY for _ in range(width)]
    anchor = history_bytes(history)
    inputs = [data(width, position + i) for i in range(min(rows, PERIOD))]
    # After HISTORY rows the output repeats with the input period.
    outputs = []
    for row in range(min(rows, HISTORY + PERIOD)):
        outputs.append(
            [
                convolution_sample(x, taps, channel)
                for x, taps, channel in zip(inputs[row % PERIOD], weights, history)
            ]
        )
    if rows > len(outputs):
        history = [
            [bf16(inputs[i % PERIOD][channel]) for i in range(rows - HISTORY, rows)]
            for channel in range(width)
        ]
    return (
        floats([x for taps in weights for x in taps]),
        anchor,
        history_bytes(history),
        floats([x for row in inputs for x in row]),
        floats([x for row in outputs for x in row]),
    )


def repeat_rows(symbol, arg, row_bytes, rows, prefix):
    return f"""
  %bank_{arg} = global.load @{symbol} : buffer
  %step_{arg} = index.constant {row_bytes} : offset
  %prefix_{arg} = index.constant {prefix} : index
  %rows_{arg} = index.constant {rows} : index
  scf.for %row_{arg} = [%first to %rows_{arg} step %one] {{
    %initial_{arg} = index.cmp ult, %row_{arg}, %prefix_{arg} : index
    %source_{arg} = scf.if %initial_{arg} -> (index) {{
      scf.yield %row_{arg} : index
    }} else {{
      %after_{arg} = index.sub %row_{arg}, %prefix_{arg} : index
      %periodic_{arg} = index.rem %after_{arg}, %period : index
      %at_{arg} = index.add %prefix_{arg}, %periodic_{arg} : index
      scf.yield %at_{arg} : index
    }}
    %from_{arg} = index.scale %source_{arg}, %step_{arg} : index, offset -> offset
    %to_{arg} = index.scale %row_{arg}, %step_{arg} : index, offset -> offset
    buffer.copy %bank_{arg}[%from_{arg}], %{arg}[%to_{arg}], %step_{arg}
  }}
"""


def repeated_initializer(name, args, fixed, rows, streams, widths, input_side):
    prelude = initializer(name + ".fixed", args, fixed)
    declarations = []
    repeat = []
    for leg, width in widths.items():
        arg = ("input_" if input_side else "output_") + leg
        symbol = name + "." + arg
        payload = streams[leg][3 if input_side else 4]
        declarations.append(f'global.rodata.def @{symbol} = bytes("{payload.hex()}")')
        repeat.append(
            repeat_rows(symbol, arg, width * 4, rows, 0 if input_side else HISTORY)
        )
    values = ", ".join(arg.split(":")[0] for arg in args.split(", "))
    types = ", ".join("buffer" for _ in args.split(", "))
    return "\n".join(
        [
            prelude,
            *declarations,
            f"func.def @{name}({args}) {{",
            f"  func.call @{name}.fixed({values}) : ({types})",
            "  %first = index.constant 0 : index",
            "  %one = index.constant 1 : index",
            f"  %period = index.constant {PERIOD} : index",
            *repeat,
            "  func.return",
            "}",
        ]
    )


def fixture(name, rows, position, widths, baseline):
    name = f"gdp_conv.{name}"
    streams = {leg: stream(width, rows, position) for leg, width in widths.items()}
    starts = {}
    anchor, saved = bytearray(), bytearray()
    for leg, (_, old, new, _, _) in streams.items():
        starts[leg] = len(anchor)
        padding = bytes([0xA5]) * (-len(old) % 256)
        anchor.extend((old if position else b"\xff" * len(old)) + padding)
        saved.extend(new + padding)
    writer = len(anchor)
    state = bytes(anchor) + b"\xa5" * writer
    assert not position or any(anchor)
    epoch = struct.pack("<8i", rows, 1, 0, rows, position, 0, 0, -1)
    row_binding = struct.pack("<4q", 0, writer, 0, position)
    fixed = dict(epoch=epoch, rows=row_binding, state=state)
    buffers = {key: f"tensor<{len(value)}xi8>" for key, value in fixed.items()}
    for leg, width in widths.items():
        weight = "weights_" + leg
        fixed[weight] = streams[leg][0]
        buffers[weight] = f"tensor<{len(fixed[weight])}xi8>"
        buffers["input_" + leg] = f"tensor<{rows * width}xf32>"
        buffers["output_" + leg] = f"tensor<{rows * width}xf32>"
    args = ", ".join(f"%{arg}: buffer" for arg in buffers)
    values = ", ".join(f"%{arg}" for arg in buffers)
    sig = ", ".join(buffers.values())
    defs = [
        repeated_initializer(name + ".init", args, fixed, rows, streams, widths, True),
        repeated_initializer(
            name + ".expected",
            args,
            {"state": bytes(anchor + saved)},
            rows,
            streams,
            widths,
            False,
        ),
    ]

    def command(suffix, kernel):
        lines = [
            f"command.def @{name}.{suffix}() launch({args}) {{",
            f"  %tokens = index.constant {rows} : index",
            "  %one = index.constant 1 : index",
            "  %zero = index.constant 0 : offset",
        ]
        for leg, width in widths.items():
            lines.extend(
                [
                    f"  %width_{leg} = index.constant {width} : index",
                    f"  %origin_{leg} = index.constant {starts[leg]} : offset",
                    f"  kernel.launch @{kernel}[%width_{leg}, %one](%tokens, %width_{leg}, %origin_{leg}, %zero, %epoch, %rows, %input_{leg}, %weights_{leg}, %state, %output_{leg}) : [index, index](index, index, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)",
                ]
            )
        return "\n".join([*lines, "  command.return", "}"])

    def scenario(suffix, actual, expected):
        lines = [
            f"check.scenario @{name}.{suffix} {{",
            "  check.trial[1](%trial: index, %entropy: check.entropy) {",
        ]
        for arg, kind in buffers.items():
            fill = (
                "nan"
                if arg.startswith("output_")
                else ("0.0" if arg.startswith("input_") else "0")
            )
            lines.append(f"    %{arg} = check.generate.fill value({fill}) : {kind}")
        lines += [
            f"    check.generate<@{name}.init>({values}) : ({sig}) -> ()",
            f"    check.compare<@{name}.{actual}, @{name}.{expected}>({values}) : ({sig}) -> () {{",
        ]
        for arg in ("state", *(f"output_{leg}" for leg in widths)):
            lines.append(
                f"      check.expect.bitwise actual(%{arg}) expected(%{arg}) : {buffers[arg]}"
            )
        return "\n".join([*lines, "    }", "  }", "  check.return", "}"])

    defs += [
        command("optimized", KERNEL),
        scenario("optimized_check", "optimized", "expected"),
        f"check.benchmark<@{name}.optimized_check> @{name}.bench_optimized",
    ]
    if baseline:
        defs += [
            command("baseline", BASELINE),
            scenario("baseline_check", "baseline", "expected"),
            f"check.benchmark<@{name}.baseline_check> @{name}.bench_baseline",
        ]
    return "\n".join(defs)


def main():
    output = Path(sys.argv[1])
    baseline = "--baseline" in sys.argv[2:]
    kernels = [KERNEL, BASELINE] if baseline else [KERNEL]
    lines = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT",
        *(
            f"kernel.decl @{kernel}(%channels: index, %spans: index) launch(%tokens: index, %columns: index, %layer: offset, %weight_origin: offset, %epoch: buffer, %rows: buffer, %input: buffer, %weights: buffer, %state: buffer, %output: buffer)"
            for kernel in kernels
        ),
        *(
            fixture(f"t{rows}_{mode}", rows, position, WIDTHS, baseline)
            for rows in (1, 512)
            for mode, position in (("fresh", 0), ("continuation", 2048))
        ),
        fixture("partial_tile", 1, 2048, {"q": 65, "k": 129, "v": 67}, baseline),
    ]
    output.write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
