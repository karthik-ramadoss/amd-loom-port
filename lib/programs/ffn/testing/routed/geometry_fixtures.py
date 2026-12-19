#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Finite G1/G2 profile cases using the maintained independent routed oracles.

Usage: geometry_fixtures.py HELPERS.py OUTPUT STAGE CAPACITY [TAGS...]
No source rewriting, observed GPU inputs or alternate math implementation.
"""

import importlib.util
import sys
from pathlib import Path


def main():
    arguments = sys.argv[1:]
    g2b = next(
        (flag for flag in ("--g2b-top4", "--g2b-top6") if flag in arguments), None
    )
    if g2b:
        arguments.remove(g2b)
    residual = "--residual" in arguments
    if residual:
        arguments.remove("--residual")
    seeded = "--seeded" in arguments
    if seeded:
        arguments.remove("--seeded")
    g2c = "--g2c" in arguments
    if g2c:
        arguments.remove("--g2c")
    g2a = "--g2a" in arguments
    if g2a:
        arguments.remove("--g2a")
    shape = next((arg for arg in arguments if arg.startswith("--shape=")), None)
    if shape:
        arguments.remove(shape)
        assert not (g2a or g2b or g2c)
    iq2 = next((arg for arg in arguments if arg.startswith("--iq2-oracle=")), None)
    if iq2:
        arguments.remove(iq2)
    helper, destination, stage, capacity, *tags = arguments
    spec = importlib.util.spec_from_file_location("routed_geometry_helpers", helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    if iq2:
        iq2_spec = importlib.util.spec_from_file_location(
            "iq2_scalar", iq2.split("=", 1)[1]
        )
        h.IQ2_ORACLE = importlib.util.module_from_spec(iq2_spec)
        iq2_spec.loader.exec_module(h.IQ2_ORACLE)
    c = int(capacity)
    assert 1 <= c <= 512
    tags = [int(tag) for tag in tags]
    width, hidden, experts = (2304, 896, 64) if g2a else (2048, 512, 256)
    if g2c:
        width, hidden, experts = 3072, 1024, 256
    fanout = 8
    if shape:
        dimensions = tuple(map(int, shape.split("=", 1)[1].split(",")))
        assert len(dimensions) in (2, 4)
        if len(dimensions) == 2:
            width, hidden = dimensions
            experts = 256
        else:
            width, hidden, experts, fanout = dimensions
    if g2b:
        width, hidden, experts, fanout = (
            (2048, 1536, 64, 4) if g2b.endswith("top4") else (2048, 512, 256, 6)
        )
    out = h.Emit(hidden=hidden, experts=experts, model_width=width, fanout=fanout)
    if stage == "router":
        assert not tags and not g2b
        h.CAPACITIES = (c,)
        h.emit_router(out, experts=experts)
    elif stage in ("pack", "pack_selected"):
        assert not tags
        h.CAPACITIES = (c,)
        h.emit_pack(out, hidden=hidden, selected=stage == "pack_selected")
    elif stage == "combine":
        assert not tags
        h.CAPACITIES = (c,)
        h.emit_combine(out)
        h.emit_combine(out, residual=True)
    elif stage == "seeded_combine":
        assert not tags
        h.CAPACITIES = (c,)
        h.emit_combine(out, seeded=True)
    elif stage == "pair":
        assert len(tags) == 2
        h.emit_formats_pair(
            out, *tags, c=c, expert_width=hidden, experts=experts, codec_sweep=g2c
        )
    elif stage == "id_bounds":
        assert len(tags) == 1
        h.emit_formats_down(
            out, *tags, c=c, hidden=hidden, experts=experts, invalid_ids=True
        )
    elif stage == "down":
        assert len(tags) == 1
        h.emit_formats_down(out, *tags, c=c, hidden=hidden, experts=experts)
    elif stage == "composition":
        assert len(tags) == 3
        h.emit_formats_composition(
            out,
            *tags,
            c=c,
            expert_width=hidden,
            experts=experts,
            selected=bool(g2b) or seeded or residual or fanout != 8,
            seeded=seeded,
            residual=residual,
        )
    else:
        raise ValueError(stage)
    Path(destination).write_text("".join(out.lines))


if __name__ == "__main__":
    main()
