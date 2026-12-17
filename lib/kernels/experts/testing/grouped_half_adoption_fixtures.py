#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Original-slot raw/half-policy oracles at actual-count dispatch boundaries."""

from pathlib import Path
import sys
import tempfile


def generate(paths, destination):
    sys.path.insert(0, str(Path(paths["grouped_half_composition_fixtures.py"]).parent))
    import grouped_half_composition_fixtures as composition

    text = []
    with tempfile.TemporaryDirectory() as scratch:
        cases = (
            (2, (1, 2), None),
            (4, (4,), ("mxfp4",)),
            (7, (7,), ("mxfp4",)),
            (8, (8,), ("mxfp4",)),
            (15, (15,), ("mxfp4",)),
            (16, (15, 16), ("mxfp4",)),
            (17, (0, 1, 8, 16, 17), None),
            (31, (16, 31), ("mxfp4",)),
            (32, (2, 4, 7, 8, 15, 16), ("mxfp4",)),
            (64, (0, 1, 8, 16, 17, 63, 64), None),
            (128, (65,), None),
        )
        for rows, counts, families in cases:
            path = Path(scratch) / f"m{rows}.loom"
            composition.generate(
                paths,
                path,
                tokens=rows,
                selected=True,
                active_cases=counts,
                families=families,
                balanced_ids=rows == 31,
                mxfp4_minimum=16 if 16 <= rows <= 32 else None,
            )
            text.extend(path.read_text().splitlines())
    # Every capacity calls the same typed APIs and weighted combine contract.
    seen = set()
    lines = []
    for line in text:
        if line.startswith(("kernel.decl ", "template.decl ")):
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)
    Path(destination).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate({Path(p).name: p for p in sys.argv[1:-1]}, sys.argv[-1])
