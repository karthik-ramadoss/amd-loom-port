# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Shared Loom fixture construction and GGML storage sizes."""

import struct
import sys


def pack(values, kind="f"):
    if not isinstance(values, (tuple, list, range)):
        values = list(values)
    return struct.pack(f"<{len(values)}{kind}", *values)


class Subject:
    def __init__(self, name, scenario):
        self.name = name
        self.scenario = scenario
        self.constants = []
        self.types = {}
        self.declaration = ""
        self.body = ""

    def constants_of(self, kind="index", **values):
        op = "scalar" if kind in ("f32", "i1") else "index"
        if kind == "i1":
            values = {
                key: "true" if value else "false" for key, value in values.items()
            }
        for key, value in values.items():
            self.types[key] = kind
            self.constants.append(f"  %{key} = {op}.constant {value} : {kind}\n")

    def views(self, **types):
        for name, ty in types.items():
            self.body += (
                f"  %{name}_view = buffer.view %{name}[%origin] : buffer -> {ty}\n"
            )
        return [name + "_view" for name in types], list(types.values())

    def template(self, symbol, indices, operands, types):
        args = [*indices, *operands]
        types = ["index"] * len(indices) + types
        return self.call("template", symbol, (), args, types)

    def call(self, kind, symbol, grid, args, types):
        names = lambda fields, ts: ",".join(
            f"%{name}:{t}" for name, t in zip(fields, ts)
        )
        if len(args) != len(types):
            raise ValueError(f"bad fixture contract for {symbol}")
        unique = [a if a not in args[:i] else f"arg_{i}" for i, a in enumerate(args)]
        if kind == "template":
            self.declaration += f"template.decl @{symbol}({names(unique, types)})\n"
            self.body += (
                f"  template.apply<@{symbol}>({','.join('%'+a for a in args)})"
                f" : ({','.join(types)})\n"
            )
            return
        grid_names = ["grid_" + g for g in grid]
        grid_types = [self.types[g] for g in grid]
        launch_types = ",".join(grid_types)
        self.declaration += (
            f"{kind}.decl @{symbol}({names(grid_names, grid_types)})"
            f" launch({names(unique, types)})\n"
        )
        self.body += (
            f"  {kind}.launch @{symbol}[{','.join('%'+g for g in grid)}]"
            f"({','.join('%'+a for a in args)}) : [{launch_types}]({','.join(types)})\n"
        )

    def padded_attention(self):
        shape = "view<[%C]x[%QH]x[%H]xf32>"
        views, types = self.views(
            epoch="view<5xi32>",
            map="view<[%pages]xi32>",
            query=shape,
            cache="view<[%cache_bytes]xi8>",
            product=shape,
        )
        self.template(
            "llm.attention.padded_evaluate",
            "C H QH KH M capacity pool window pages cache_bytes key_origin value_origin".split(),
            views,
            types,
        )

    def decoder_attention(self, head, *, decode, windowed=False):
        if windowed:
            symbol = "llm.attention.decode_window_rows"
            dimensions = "H C QH KH layer layers capacity window pool"
        elif decode:
            symbol = "llm.attention.decode_native_or_scalar"
            dimensions = "H C QH KH layer layers capacity pool"
        else:
            symbol = f"llm.decoder.attend_h{head}"
            dimensions = "C QH KH layer layers capacity pool"
        self.template(
            symbol,
            dimensions.split(),
            "scale origin origin origin epoch map query cache product".split(),
            ["f32", "offset", "offset", "offset", *["buffer"] * 5],
        )

    def emit(self, buffers, inputs, outputs, tolerances=(), **kwargs):
        return self.declaration + self.scenario(
            self.name,
            buffers,
            inputs,
            outputs,
            "".join(self.constants) + self.body,
            benchmark=True,
            approximate=tuple(dict(tolerances)),
            tolerances=dict(tolerances),
            **kwargs,
        )


def fixture_scenario(root):
    helpers = str(root / "lib/programs/projection/testing/matrix")
    if helpers not in sys.path:
        sys.path.insert(0, helpers)
    from preparation_subjects_fixtures import scenario

    return scenario


def paged_geometry(capacity):
    pages = (capacity + 63) // 64
    return pages * 64, pages


def paged_buffers(pages):
    return [("epoch", "i32", 5, -77), ("map", "i32", pages, -1)]


def paged_inputs(rows, base, page_order):
    return {
        "epoch": pack((rows, base, 0, 0, 0), "i"),
        "map": pack(page_order, "i"),
    }


_GGML_BLOCKS = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
    30: (1, 2),
    39: (32, 17),
    41: (128, 18),
    42: (64, 18),
}


def encoded_bytes(tag, elements):
    block = _GGML_BLOCKS.get(tag)
    if not block or elements % block[0]:
        return 0
    return elements // block[0] * block[1]
