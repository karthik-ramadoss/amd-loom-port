#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Composed selected-expert subjects for the core onboarding benchmark suite."""

from pathlib import Path
import sys

import grouped_generic_fixtures as grouped


def main():
    paths = {Path(path).name: path for path in sys.argv[1:-1]}
    helpers = grouped.load(paths["fixtures.py"], "core_generic_math")
    baseline = grouped.load(paths["baseline_fixtures.py"], "core_generic_baseline")
    sys.path.insert(0, str(Path(paths["preparation_subjects_fixtures.py"]).parent))
    preparation = grouped.load(
        paths["preparation_subjects_fixtures.py"], "core_generic_preparation"
    )

    cases = []
    for capacity, phase in ((1, "decode"), (17, "prefill")):
        for top_k, codec, tags in (
            (4, "q4k", (12, 12, 12)),
            (8, "q8", (8, 8, 8)),
        ):
            cases.append(
                grouped.emit_case(
                    helpers,
                    baseline,
                    preparation,
                    capacity,
                    2048,
                    512,
                    64,
                    top_k,
                    tags,
                    capacity,
                    "concentrated",
                    case_name=f"core_moe_{phase}_{codec}_top{top_k}",
                    quantized=True,
                    combine=True,
                    benchmark=True,
                    selection_minimum=0,
                    allow_half_scale_zero=True,
                    device_setup=False,
                )
            )

    declarations = set()
    output = [baseline.rows_kernel()]
    for line in "".join(cases).splitlines(keepends=True):
        if line.startswith("template.decl"):
            if line in declarations:
                continue
            declarations.add(line)
        output.append(line)
    Path(sys.argv[-1]).write_text("".join(output))


if __name__ == "__main__":
    main()
