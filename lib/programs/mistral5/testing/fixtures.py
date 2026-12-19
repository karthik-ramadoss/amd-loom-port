#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import importlib.util
import math
import struct
from pathlib import Path
import sys

DECLARATIONS = """command.decl @mistral5.sparse_attention(%rows: index, %capacity: index, %pool: index, %stride: index, %co: offset, %mo: offset, %io: offset, %ko: offset, %vo: offset) launch(%control: buffer, %map: buffer, %index_q: buffer, %index_k: buffer, %index_weights: buffer, %index_gamma: buffer, %index_bias: buffer, %query: buffer, %key: buffer, %value: buffer, %arena: buffer, %selected: buffer, %output: buffer)
command.decl @mistral5.index_query_input(%rows: index, %hidden: index, %co: offset) launch(%control: buffer, %input: buffer, %gamma: buffer, %bias: buffer, %output: buffer)
"""


def launch(rows, capacity, pool, origins, names, suffix=""):
    constants = (*origins.values(), rows, capacity, pool, 128)
    keys = (*origins.keys(), "rows", "capacity", "pool", "stride")
    lines = [
        f"  %{name}{suffix} = index.constant {value} : {'offset' if name in origins else 'index'}"
        for name, value in zip(keys, constants)
    ]
    lines.append(
        f"  command.launch @mistral5.sparse_attention[%rows{suffix}, %capacity{suffix}, %pool{suffix}, %stride{suffix}, "
        + ", ".join("%" + key + suffix for key in origins)
        + "]("
        + ", ".join("%" + name for name in names)
        + ") : [index, index, index, index, offset, offset, offset, offset, offset]("
        + ", ".join("buffer" for _ in names)
        + ")"
    )
    return "\n".join(lines)


CAPACITY = 2112
POOL = 2176
PAGE_MAP = [(5 * page + 7) % (POOL // 64) for page in range(CAPACITY // 64)]
ORIGINS = dict(co=12, mo=16, io=256, ko=512 + POOL * 256, vo=768 + POOL * 768)
ARENA_BYTES = ORIGINS["vo"] + POOL * 512 + 256
CACHE_POISON = 0x7FC07FC0
BASE_NAMES = (
    "control",
    "map",
    "index_q",
    "index_k",
    "index_weights",
    "index_gamma",
    "index_bias",
    "query",
    "key",
    "value",
    "arena",
    "selected",
    "output",
)
INDEX_Q = tuple(
    tuple(((head * 7 + channel * 3) % 23 - 11) / 16 for channel in range(128))
    for head in range(4)
)
INDEX_WEIGHTS = (0.5, -0.75, 1.25, -0.25)
GAMMA = tuple(0.75 + (c % 5) / 8 for c in range(128))
BIAS = tuple((c % 7 - 3) / 32 for c in range(128))
MAIN_DOT_COLUMNS = (0, 9, 17, 255)


def attention_row(components):
    row = [0.0] * 256
    for column, value in zip(MAIN_DOT_COLUMNS, components):
        row[column] = value
    return row


Q_COMPONENTS = tuple(
    ((head - 8) / 2 + 1 / 4096, (11 - head) / 4, (head % 5 - 2) / 4, (head % 7 - 3) / 8)
    for head in range(16)
)
Q = tuple(attention_row(components) for components in Q_COMPONENTS)
CHANNEL_BIAS = tuple((c % 11 - 5) / 128 for c in range(256))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16_bits(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return (bits + 32767 + ((bits >> 16) & 1)) >> 16


def bf16(value):
    return struct.unpack("<f", struct.pack("<I", bf16_bits(value) << 16))[0]


def pack(kind, entries):
    entries = tuple(entries)
    return struct.pack(f"<{len(entries)}{kind}", *entries)


def layernorm(row, gamma, bias):
    mean = math.fsum(row) / len(row)
    variance = math.fsum((x - mean) ** 2 for x in row) / len(row)
    scale = 1 / math.sqrt(variance + 1e-6)
    return tuple((x - mean) * scale * g + b for x, g, b in zip(row, gamma, bias))


def index_key(token):
    return tuple(
        ((token % 19 * (c % 5 + 1) + c * 3) % 31 - 15) / 16 + (token % 3)
        for c in range(128)
    )


def main_key(token):
    return (
        (token % 17 - 8) / 8,
        ((token * 3) % 23 - 11) / 8,
        ((token * 5) % 11 - 5) / 8,
        ((token * 7) % 19 - 9) / 8,
    )


def value_base(token):
    return ((token * 7) % 37 - 18) / 64


def main_value(token):
    return tuple(value_base(token) + b for b in CHANNEL_BIAS)


def stored_index_key(token):
    return tuple(bf16_bits(f32(x)) for x in layernorm(index_key(token), GAMMA, BIAS))


def index_score(token):
    decoded = [
        struct.unpack("<f", struct.pack("<I", x << 16))[0]
        for x in stored_index_key(token)
    ]
    return math.fsum(
        weight * math.fsum(x * y for x, y in zip(query, decoded))
        for weight, query in zip(INDEX_WEIGHTS, INDEX_Q)
    ) / math.sqrt(512)


def top_ids(last):
    prefix = range(last + 1)
    if last < 2048:
        return list(prefix)
    # Stable independent full sort. The production selector uses radix ranks.
    return sorted(sorted(prefix, key=lambda t: (-index_score(t), t))[:2048])


def averages(ids):
    keys = [main_key(t) for t in ids]
    values = [value_base(t) for t in ids]
    for head in Q_COMPONENTS:
        scores = [math.fsum(a * b for a, b in zip(head, key)) / 16 for key in keys]
        maximum = max(scores)
        weights = [math.exp(score - maximum) for score in scores]
        yield math.fsum(w * v for w, v in zip(weights, values)) / math.fsum(weights)


def blank_cache():
    return bytearray(pack("I", [CACHE_POISON]) * (ARENA_BYTES // 4))


def publish(cache, token, logical=None):
    logical = token if logical is None else logical
    physical = PAGE_MAP[logical // 64] * 64 + logical % 64
    for name, row in (
        ("io", stored_index_key(token)),
        ("ko", tuple(map(bf16_bits, attention_row(main_key(token))))),
        ("vo", tuple(map(bf16_bits, main_value(token)))),
    ):
        data = pack("H", row)
        start = ORIGINS[name] + physical * len(data)
        cache[start : start + len(data)] = data


def rodata(out, name, data):
    out.lines.insert(1, f'global.rodata.def @{name} = bytes("{data.hex()}")\n')


def copy(out, name, target, size):
    out.add(
        f"  %{target}_source = global.load @{name} : buffer\n"
        f"  %{target}_size = index.constant {size} : offset\n"
        f"  buffer.copy %{target}_source[%origin], %{target}[%origin], %{target}_size"
    )


def seed(out, name, buffers):
    for key, data in buffers.items():
        rodata(out, f"{name}.{key}", data)
        copy(out, f"{name}.{key}", key, len(data))


def inputs(tokens, controls):
    return dict(
        control=pack("i", controls),
        map=pack("i", [-7] * 4 + PAGE_MAP),
        index_q=pack("f", (v for _ in tokens for h in INDEX_Q for v in h)),
        index_k=pack("f", (v for t in tokens for v in index_key(t))),
        index_weights=pack("f", (v for _ in tokens for v in INDEX_WEIGHTS)),
        index_gamma=pack("f", GAMMA),
        index_bias=pack("f", BIAS),
        key=pack("f", (v for t in tokens for v in attention_row(main_key(t)))),
        value=pack("f", (v for t in tokens for v in main_value(t))),
    )


def broadcast_query(out, rows):
    out.add(f"""  %q = global.load @fixture.query : buffer
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %rows = index.constant {rows} : index
  %stride = index.constant 16384 : offset
  scf.for %row = [%zero to %rows step %one] {{
    %base = index.scale %row, %stride : index, offset -> offset
    buffer.copy %q[%origin], %query[%base], %stride
  }}""")


def scenario_tensors(provided, rows, extras=()):
    result = [
        (
            key,
            len(data) // 4,
            "i32" if key in ("control", "map", "arena") else "f32",
            -97 if key in ("control", "map", "arena") else "nan",
        )
        for key, data in provided.items()
    ]
    result.extend(
        [
            ("query", rows * 4096, "f32", "nan"),
            ("selected", rows * 2048, "i32", -97),
            ("output", rows * 4096, "f32", "nan"),
        ]
    )
    by_name = {entry[0]: entry for entry in result}
    return [by_name[key] for key in BASE_NAMES] + list(extras)


def expected_rows(out, name, field, row_ids):
    # The fixture V is a dyadic sum of a token term and an independent channel
    # term, exactly representable as BF16. Compute reference softmax in F64.
    table = pack("f", (v for ids in row_ids for v in averages(ids)))
    rodata(out, f"{name}.{field}.averages", table)
    rows = len(row_ids)
    out.add(f"""  %{field}_base = global.load @{name}.{field}.averages : buffer
  %{field}_mean = buffer.view %{field}_base[%origin] : buffer -> view<{rows}x16xf32>
  %{field}_bias_base = global.load @fixture.channels : buffer
  %{field}_bias = buffer.view %{field}_bias_base[%origin] : buffer -> view<256xf32>
  %{field}_out = buffer.view %{field}[%origin] : buffer -> view<{rows}x16x256xf32>
  %{field}_zero = index.constant 0 : index
  %{field}_one = index.constant 1 : index
  %{field}_rows = index.constant {rows} : index
  %{field}_heads = index.constant 16 : index
  %{field}_width = index.constant 256 : index
  scf.for %row = [%{field}_zero to %{field}_rows step %{field}_one] {{
    scf.for %head = [%{field}_zero to %{field}_heads step %{field}_one] {{
      %mean = view.load %{field}_mean[%row, %head] : view<{rows}x16xf32> -> f32
      scf.for %column = [%{field}_zero to %{field}_width step %{field}_one] {{
        %bias = view.load %{field}_bias[%column] : view<256xf32> -> f32
        %value = scalar.addf %mean, %bias : f32
        view.store %value, %{field}_out[%row, %head, %column] : f32, view<{rows}x16x256xf32>
      }}
    }}
  }}""")


def prefill(out):
    name = "sparse_prefill"
    rows = 512
    provided = inputs(range(rows), [-19] * 3 + [rows, 0])
    provided["arena"] = bytes(blank_cache())
    out.func(name + ".init", BASE_NAMES)
    seed(out, name, provided)
    broadcast_query(out, rows)
    out.end()
    out.command(
        name + ".actual", BASE_NAMES, launch(rows, CAPACITY, POOL, ORIGINS, BASE_NAMES)
    )
    out.func(name + ".expected", BASE_NAMES)
    expected = blank_cache()
    for token in range(rows):
        publish(expected, token)
    seed(out, name + ".expected", {"arena": expected})
    out.add("""  %ids = buffer.view %selected[%origin] : buffer -> view<512x2048xi32>
  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %rows = index.constant 512 : index
  %top = index.constant 2048 : index
  %padding = scalar.constant -1 : i32
  scf.for %row = [%zero to %rows step %one] {
    scf.for %slot = [%zero to %top step %one] {
      %valid = index.cmp ule, %slot, %row : index
      %i = index.cast %slot : index to i32
      %id = scf.select %valid, %i, %padding : i32
      view.store %id, %ids[%row, %slot] : i32, view<512x2048xi32>
    }
  }""")
    expected_rows(out, name, "output", [range(r + 1) for r in range(rows)])
    out.end()
    out.scenario(
        name,
        scenario_tensors(provided, rows),
        {"arena", "selected", "output"},
        approx={"output": (3e-6, 3e-5)},
    )
    out.add(f"check.benchmark<@{name}> @bench_mistral5_sparse_prefill_p512")


def decode_and_reset(out):
    name = "sparse_decode_reset"
    last = 2074
    provided = inputs([last], [-19] * 3 + [1, last, -19, 1, 0])
    arena = blank_cache()
    for token in range(last):
        publish(arena, token)
    provided["arena"] = bytes(arena)
    names = BASE_NAMES + ("reset_selected", "reset_output")
    out.func(name + ".init", names)
    seed(out, name, provided)
    broadcast_query(out, 1)
    out.end()
    reset_origins = {**ORIGINS, "co": 24}
    reset_names = BASE_NAMES[:-2] + ("reset_selected", "reset_output")
    out.command(
        name + ".actual",
        names,
        launch(1, CAPACITY, POOL, ORIGINS, BASE_NAMES)
        + "\n"
        + launch(1, CAPACITY, POOL, reset_origins, reset_names, "_reset"),
    )
    out.func(name + ".expected", names)
    publish(arena, last)
    publish(arena, last, logical=0)
    ids = top_ids(last)
    assert len(ids) == 2048 and 0 < max(ids) <= last and ids != list(range(2048))
    # The cutoff lies inside a tie spanning multiple selector lane intervals.
    assert index_score(1546) == index_score(1565)
    assert 1546 in ids and 1565 not in ids
    seed(
        out,
        name + ".expected",
        {
            "arena": arena,
            "selected": pack("i", ids),
            "reset_selected": pack("i", [0] + [-1] * 2047),
        },
    )
    expected_rows(out, name, "output", [ids])
    # After dirty reset only the new token is visible. Its value remains the
    # same physical bit pattern even though its logical slot has changed.
    expected_rows(out, name, "reset_output", [[last]])
    out.end()
    out.scenario(
        name,
        scenario_tensors(
            provided,
            1,
            (
                ("reset_selected", 2048, "i32", -97),
                ("reset_output", 4096, "f32", "nan"),
            ),
        ),
        {"arena", "selected", "output", "reset_selected", "reset_output"},
        approx={"output": (3e-6, 3e-5), "reset_output": (3e-6, 3e-5)},
    )
    out.add(f"check.benchmark<@{name}> @bench_mistral5_sparse_decode_reset_t1_c2075")


def score_scale(out):
    name = "sparse_score_scale"
    last = 2074
    scale = f32(1 / math.sqrt(512))
    arena = blank_cache()
    keys = []
    for token in range(last + 1):
        row = tuple(((token * (head + 1)) % 23 - 11) / 8 for head in range(4))
        keys.append(row)
        physical = PAGE_MAP[token // 64] * 64 + token % 64
        start = ORIGINS["io"] + physical * 256
        arena[start : start + 256] = pack("H", tuple(map(bf16_bits, row)) + (0,) * 124)
    provided = dict(
        control=pack("i", [-19] * 3 + [1, last]),
        map=pack("i", [-7] * 4 + PAGE_MAP),
        index_q=pack("f", (float(c == head) for head in range(4) for c in range(128))),
        weights=pack("f", INDEX_WEIGHTS),
        arena=arena,
    )
    names = (*provided, "output")
    out.add(
        "kernel.decl @mistral5.index_scores(%tile: index, %capacity: index) launch(%rows: index, %tile: index, %first: index, %capacity: index, %pool: index, %stride: index, %co: offset, %mo: offset, %io: offset, %control: buffer, %map: buffer, %query: buffer, %weights: buffer, %arena: buffer, %scores: buffer)"
    )
    out.func(name + ".init", names)
    seed(out, name, provided)
    out.end()
    out.command(
        name + ".actual",
        names,
        f"""  %one = index.constant 1 : index
  %zero = index.constant 0 : index
  %capacity = index.constant {CAPACITY} : index
  %pool = index.constant {POOL} : index
  %co = index.constant {ORIGINS["co"]} : offset
  %mo = index.constant {ORIGINS["mo"]} : offset
  %io = index.constant {ORIGINS["io"]} : offset
  %stride = index.constant 128 : index
  kernel.launch @mistral5.index_scores[%one, %capacity](%one, %one, %zero, %capacity, %pool, %stride, %co, %mo, %io, %control, %map, %index_q, %weights, %arena, %output) : [index, index](index, index, index, index, index, index, offset, offset, offset, buffer, buffer, buffer, buffer, buffer, buffer)""",
    )
    ranked = []
    for row in keys:
        score = f32(
            scale * math.fsum(weight * k for weight, k in zip(INDEX_WEIGHTS, row))
        )
        bits = struct.unpack("<I", struct.pack("<f", score))[0]
        ranked.append(bits ^ (0xFFFFFFFF if score < 0 else 0x80000000))
    ranked.extend([0xFFFFFF9F] * (CAPACITY - last - 1))
    out.func(name + ".expected", names)
    seed(out, name + ".expected", {"output": pack("I", ranked)})
    out.end()
    out.scenario(
        name,
        [
            (
                key,
                len(data) // 4,
                "f32" if key in ("index_q", "weights") else "i32",
                "nan" if key in ("index_q", "weights") else -97,
            )
            for key, data in provided.items()
        ]
        + [("output", CAPACITY, "i32", -97)],
        {"output"},
    )
    out.add(f"check.benchmark<@{name}> @bench_mistral5_index_scores_t1_c2075")


def query_norm(out):
    name = "sparse_query_norm_c2_a1"
    width = 3072
    names = ("control", "input", "gamma", "bias", "output")
    source = [0.125 + ((i * 11) % 73 - 9) / 8192 for i in range(width)]
    gamma = [0.5 + (i % 13) / 16 for i in range(width)]
    bias = [(i % 11 - 2) / 64 for i in range(width)]
    provided = dict(
        control=pack("i", [-7] * 3 + [1, 0]),
        input=pack("f", source),
        gamma=pack("f", gamma),
        bias=pack("f", bias),
    )
    out.func(name + ".init", names)
    seed(out, name, provided)
    out.end()
    out.command(
        name + ".actual",
        names,
        """  %rows = index.constant 2 : index
  %hidden = index.constant 3072 : index
  %offset = index.constant 12 : offset
  command.launch @mistral5.index_query_input[%rows, %hidden, %offset](%control, %input, %gamma, %bias, %output) : [index, index, offset](buffer, buffer, buffer, buffer, buffer)""",
    )
    out.func(name + ".expected", names)
    seed(
        out,
        name + ".expected",
        {"output": pack("f", layernorm(source, gamma, bias) + (0.0,) * width)},
    )
    out.end()
    out.scenario(
        name,
        [
            ("control", 5, "i32", -97),
            ("input", 2 * width, "f32", "nan"),
            ("gamma", width, "f32", "nan"),
            ("bias", width, "f32", "nan"),
            ("output", 2 * width, "f32", "nan"),
        ],
        {"output"},
        approx={"output": (3e-6, 3e-5)},
    )


def main():
    spec = importlib.util.spec_from_file_location("fixture_helpers", sys.argv[1])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    out = helper.Emit()
    out.add(DECLARATIONS)
    rodata(out, "fixture.query", pack("f", (v for head in Q for v in head)))
    rodata(out, "fixture.channels", pack("f", CHANNEL_BIAS))
    prefill(out)
    decode_and_reset(out)
    score_scale(out)
    query_norm(out)
    Path(sys.argv[-1]).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
