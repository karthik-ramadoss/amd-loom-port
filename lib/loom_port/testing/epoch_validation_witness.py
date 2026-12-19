# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Structural witnesses for selected epoch module routes."""

import re

from epoch_validation_state import h


def gemma_window_witness(module, windows):
    """Follow each generated layer's actual window operand to shared evaluators."""
    text = module.read_text()
    roots = dict(
        re.findall(
            r"^command.def[^\n]*@(generated\.gemma3_(?:(?:decode_)?epoch|t[0-9]+_epoch))\([^\n]*\{\n(.*?)^}",
            text,
            re.M | re.S,
        )
    )
    assert "generated.gemma3_epoch" in roots
    pattern = r"kernel.launch @(llm\.attention\.attend_(?:h256_scaled_(?:rows|small)|padded_h256_scaled_bulk))\[[^\]]*\]\(([^)]*)\)"
    launches = {}
    selected = set()
    for root, body in roots.items():
        constants = dict(
            (name, int(value))
            for name, value in re.findall(
                r"(%[\w.$-]+) = index.constant (\d+) : index", body
            )
        )
        records = [
            (name, [arg.strip() for arg in args.split(",")])
            for name, args in re.findall(pattern, body)
        ]
        assert records, (root, "missing actual attention launches")
        windows_by_layer = []
        index = 0
        while index < len(records):
            name, args = records[index]
            assert len(args) == 23 and args[0] in constants, (root, name, args)
            capacity = constants[args[0]]
            if capacity > 16:
                assert name.endswith("_small"), (root, name)
                assert index + 1 < len(records)
                other, other_args = records[index + 1]
                assert other.endswith("_bulk") and args == other_args, (root, other)
                selected.update((name, other))
                index += 2
            else:
                assert name.endswith("_rows"), (root, name)
                selected.add(name)
                index += 1
            assert args[4] in constants, (root, "unresolved window", args[4])
            windows_by_layer.append(constants[args[4]])
        assert windows_by_layer == windows, (root, windows_by_layer, windows)
        launches[root] = len(records)
    assert len(re.findall(pattern, text)) == sum(launches.values())
    hashes = {}
    for symbol in selected:
        match = re.search(
            r"^kernel.def[^\n]*@" + re.escape(symbol) + r"\b.*?(?=^kernel.def |\Z)",
            text,
            re.M | re.S,
        )
        assert match, ("missing selected evaluator", symbol)
        body = match.group()
        if symbol.endswith("_bulk"):
            # The tile traversal and per-query mask both use the passed window.
            for fragment in (
                "%global_window = index.cmp eq, %window, %c0",
                "%first_keep = index.min %window, %first_end",
                "%row_keep = index.min %window, %row_end",
                "%row_begin = scf.select %global_window, %c0, %row_window_begin",
                "%retained = vector.cmpi sge, %key_positions, %row_begins",
                "%bulk = scalar.cmpi sgt, %count, %sixteen",
            ):
                assert fragment in body, (symbol, fragment)
        else:
            for fragment in (
                "%windowed = index.cmp ne, %window, %c0",
                "%requested = scf.select %windowed, %window, %context_count",
                "%shorter = index.cmp ult, %requested, %context_count",
                "%retained = scf.select %shorter, %requested, %context_count",
                "%key_begin = index.sub %context_count, %retained",
            ):
                assert fragment in body, (symbol, fragment)
            assert re.search(
                r"scf.for %token(?:\$\d+)? = \[%key_begin to %context_count step %c1\]",
                body,
            )
            if symbol.endswith("_small"):
                assert "%small = scalar.cmpi sle, %count, %sixteen" in body
        hashes[symbol] = h.digest(body.encode())
    return dict(
        module_sha256=h.digest(module.read_bytes()),
        evaluator_kernel_sha256=hashes,
        actual_attention_launches=sum(launches.values()),
        attention_launches_by_root=launches,
        effective_windows=windows,
    )
