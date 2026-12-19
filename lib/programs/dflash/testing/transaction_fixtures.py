# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent packed verifier transaction fixtures."""

from pathlib import Path
import struct
import sys

CAPACITY = 16
HEADER = 3
SELECTION = HEADER + 6 * CAPACITY
OPTIONS = HEADER + 7 * CAPACITY
EOS = HEADER + 9 * CAPACITY
IDENTITIES = 8 + 25 * CAPACITY
STOPS = 10 + 28 * CAPACITY
PACKET_WORDS = 10 + 34 * CAPACITY
POISON = -907


def put(words, offset, values):
    words[offset : offset + len(values)] = values


def transaction(*, anchor_only=False):
    packet = [POISON] * PACKET_WORDS
    put(packet, 0, [10, 3, 9])
    put(packet, HEADER, [4, 30, 0, 3, 30, 0, 2, 9, 4, 8, 9, 4, 4, 80, 6, 9, 80, 5])
    put(packet, SELECTION, [0, 1, 2, 3, 5, 6, 7, 8, 9])
    put(packet, OPTIONS, [2, 4, 0, 0, 2, 4])
    packet[EOS] = 503
    for slot, position in enumerate([31, 32, 33, 34, 11, 81, 82, 83, 84]):
        put(packet, IDENTITIES + slot * 2, [42 + slot, position])
    for span in range(3):
        put(packet, STOPS + span * 6, [span, 0, POISON, POISON, POISON, POISON])
    tokens = [100, 0, 0, 0, 200, 201, 300, 0, 0, 0, *([POISON] * 6)]
    compact = packet.copy()
    put(compact, 0, [6, 3, 5])
    put(compact, HEADER, [3, 30, 0, 3, 30, 0, 2, 9, 3, 8, 9, 3, 1, 80, 5, 9, 80, 4])
    put(compact, SELECTION, [0, 1, 2, 4, 5])
    for retained, original in enumerate([0, 1, 2, 4, 5]):
        start = IDENTITIES + original * 2
        put(compact, IDENTITIES + retained * 2, packet[start : start + 2])
    compact_tokens = tokens.copy()
    put(compact_tokens, 0, [100, 11, 12, 200, 201, 300])
    # Equal shortlist scores yield .5, .25, .125 cumulatively. The
    # second span's chosen token has probability < .25 in its first row.
    scores = [0.0] * 6 + [0.0, -2.0, 0.0, 0.0, 0.0, 0.0]
    ids = [11, 21, 12, 22, 13, 23, 42, 32, 33, 43, 34, 44]
    proposals = [11, 12, 13, 32, 33, 34]
    predictions = [11, 12, 99, 222, 77] + [POISON] * 11
    committed = [POISON] * (HEADER + 6 * CAPACITY)
    put(committed, 0, [6, 3, 0])
    put(
        committed, HEADER, [3, 30, 0, 3, 30, -1, 2, 9, 3, 8, 9, -1, 1, 80, 5, 9, 80, -1]
    )
    replay = [POISON] * (HEADER + 6 * CAPACITY)
    put(replay, 0, [6, 2, 0])
    put(replay, HEADER, [3, 30, 0, 3, 30, -1, 1, 80, 5, 9, 80, -1])
    results = [POISON] * (CAPACITY * 18)
    for span, consumed, outputs in ((0, 3, [11, 12, 99]), (1, 2, [222]), (2, 1, [77])):
        put(
            results,
            span * 18,
            [consumed, len(outputs), *outputs, *([0] * (16 - len(outputs)))],
        )
    if anchor_only:
        # The preferred unary token in each first row is not the selected
        # transition token. Both generated spans must retain only their anchor.
        scores[:2] = [0.0, -2.0]
        ids[:2] = [21, 11]
        predictions = [11, 222, 77] + [POISON] * 13
        compact = packet.copy()
        put(compact, 0, [4, 3, 3])
        put(compact, HEADER, [1, 30, 0, 3, 30, 0, 2, 9, 1, 8, 9, 1, 1, 80, 3, 9, 80, 2])
        put(compact, SELECTION, [0, 2, 3])
        for retained, original in enumerate((0, 4, 5)):
            start = IDENTITIES + original * 2
            put(compact, IDENTITIES + retained * 2, packet[start : start + 2])
        compact_tokens = tokens.copy()
        put(compact_tokens, 0, [100, 200, 201, 300])
        committed = [POISON] * (HEADER + 6 * CAPACITY)
        put(committed, 0, [4, 3, 0])
        put(
            committed,
            HEADER,
            [1, 30, 0, 3, 30, -1, 2, 9, 1, 8, 9, -1, 1, 80, 3, 9, 80, -1],
        )
        replay = [POISON] * (HEADER + 6 * CAPACITY)
        put(replay, 0, [4, 2, 0])
        put(replay, HEADER, [1, 30, 0, 3, 30, -1, 1, 80, 3, 9, 80, -1])
        results = [POISON] * (CAPACITY * 18)
        for span, consumed, output in ((0, 1, 11), (1, 2, 222), (2, 1, 77)):
            put(results, span * 18, [consumed, 1, output, *([0] * 15)])
    return {
        "epoch": packet,
        "tokens": tokens,
        "scores": scores,
        "ids": ids,
        "proposals": proposals,
        "predictions": predictions,
        "epoch_golden": compact,
        "tokens_golden": compact_tokens,
        "committed_golden": committed,
        "replay_golden": replay,
        "results_golden": results,
    }


def emit():
    data = transaction()
    kinds = {name: "f32" if name == "scores" else "i32" for name in data}
    anchor = {
        name: values
        for name, values in transaction(anchor_only=True).items()
        if values != data[name]
    }

    def bank(name, values, suffix=""):
        fmt = "f" if kinds[name] == "f32" else "i"
        return f'global.rodata.def @{name}{suffix} = bytes("{struct.pack(f"<{len(values)}{fmt}", *values).hex()}")'

    def body(names, suffix=""):
        op = ["  %origin = index.constant 0 : offset"]
        if any(name + suffix in anchor for name in names):
            if suffix:
                op.extend(
                    [
                        "  %score_data = buffer.view %scores[%origin] : buffer -> view<12xf32>",
                        "  %first_alternative = view.load %score_data[1] : view<12xf32> -> f32",
                        "  %zero_score = scalar.constant 0.0 : f32",
                        "  %anchor_only = scalar.cmpf olt, %first_alternative, %zero_score : f32",
                    ]
                )
            else:
                op.extend(
                    [
                        "  %zero_trial = index.constant 0 : index",
                        "  %anchor_only = index.cmp ne, %trial, %zero_trial : index",
                    ]
                )
        for name in names:
            key = name + suffix
            if key in anchor:
                op.extend(
                    [
                        f"  %{name}_mixed = global.load @{key} : buffer",
                        f"  %{name}_anchor = global.load @{key}_anchor : buffer",
                        f"  %{name}_source = scf.select %anchor_only, %{name}_anchor, %{name}_mixed : buffer",
                    ]
                )
            else:
                op.append(f"  %{name}_source = global.load @{key} : buffer")
            op.extend(
                [
                    f"  %{name}_bytes = index.constant {len(data[key]) * 4} : offset",
                    f"  buffer.copy %{name}_source[%origin], %{name}[%origin], %{name}_bytes",
                ]
            )
        return "\n".join(op)

    def arguments(names):
        return ", ".join(f"%{name}: buffer" for name in names)

    def values(names):
        return ", ".join(f"%{name}" for name in names)

    def types(names):
        return ", ".join("buffer" for _ in names)

    def tensor(name):
        key = name if name in data else name + "_golden"
        return f"tensor<{len(data[key])}x{kinds[key]}>"

    def scenario(name, args, initialize, actual, expected, checked):
        dtype = ", ".join(map(tensor, args))
        buffers = "\n".join(
            f"    %{v} = check.generate.fill value({0.0 if kinds.get(v) == 'f32' else POISON}) : {tensor(v)}"
            for v in args
        )
        assertions = "\n".join(
            f"      check.expect.bitwise actual(%{v}) expected(%{v}) : {tensor(v)}"
            for v in checked
        )
        selected = [v for v in args if v in initialize]
        init_args = ", ".join(map(tensor, selected))
        return f"""
check.scenario @{name} {{
  check.trial[2](%trial: index, %entropy: check.entropy) {{
{buffers}
    check.generate<@{name}_initialize>(%trial, {values(selected)}) : (index, {init_args}) -> ()
    check.compare<@{actual}, @{expected}>({values(args)}) : ({dtype}) -> () {{
{assertions}
    }}
  }}
  check.return
}}
"""

    inputs = ["epoch", "tokens", "scores", "ids", "proposals"]
    outputs = ["committed", "replay", "results"]
    gpu = [*inputs, "predictions", *outputs]
    constants = """  %capacity = index.constant 16 : index
  %slots = index.constant 2 : index
  %drafts = index.constant 3 : index
  %top = index.constant 2 : index
  %floor = scalar.constant 0.25 : f32
"""
    params = "%capacity, %slots, %drafts, %top, %floor, " + values(inputs)
    signature = "index, index, index, index, f32, " + types(inputs)
    declarations = """
func.decl @loom_port.dflash.compact_verifier(%capacity: index, %slots: index, %drafts: index, %top: index, %floor: f32, %epoch: buffer, %tokens: buffer, %scores: buffer, %ids: buffer, %proposals: buffer)
kernel.decl @loom_port.dflash.publish_compacted() launch(%capacity: index, %slots: index, %drafts: index, %top: index, %floor: f32, %epoch: buffer, %tokens: buffer, %scores: buffer, %ids: buffer, %proposals: buffer)
kernel.decl @qwen38_accept_spans() launch(%mixed_inputs: index, %width: index, %token_capacity: index, %packet_capacity: index, %epoch: buffer, %inputs: buffer, %predictions: buffer, %committed: buffer, %replay: buffer, %results: buffer)
"""
    return (
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n"
        + "\n".join(bank(name, values_) for name, values_ in data.items())
        + "\n"
        + "\n".join(bank(name, values_, "_anchor") for name, values_ in anchor.items())
        + declarations
        + f"""
func.def @dflash_compact_cpu_initialize(%trial: index, {arguments(inputs)}) {{
{body(inputs)}
  func.return
}}

func.def @dflash_compact_gpu_initialize(%trial: index, {arguments([*inputs, "predictions"])}) {{
{body([*inputs, "predictions"])}
  func.return
}}

func.def @compact_expected({arguments(inputs)}) {{
{body(inputs[:2], "_golden")}
  func.return
}}

func.def @compact_cpu({arguments(inputs)}) {{
{constants}  func.call @loom_port.dflash.compact_verifier({params}) : ({signature})
  func.return
}}

func.def @verify_expected({arguments(gpu)}) {{
{body([*inputs[:2], *outputs], "_golden")}
  func.return
}}

command.def @compact_gpu() launch({arguments(gpu)}) {{
{constants}  kernel.launch @loom_port.dflash.publish_compacted({params}) : ({signature})
  %plain = index.constant 0 : index
  %width = index.constant 4 : index
  kernel.launch @qwen38_accept_spans(%plain, %width, %capacity, %capacity, %epoch, %tokens, %predictions, %committed, %replay, %results) : (index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  command.return
}}
"""
        + scenario(
            "dflash_compact_cpu",
            inputs,
            inputs,
            "compact_cpu",
            "compact_expected",
            inputs[:2],
        )
        + scenario(
            "dflash_compact_gpu",
            gpu,
            [*inputs, "predictions"],
            "compact_gpu",
            "verify_expected",
            [*inputs[:2], *outputs],
        )
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit(), encoding="utf-8")
