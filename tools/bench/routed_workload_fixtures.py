# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Composed BailingMoE3 and Mixtral hotspot benchmark subjects."""

from pathlib import Path
import sys

from exact_subjects import render
from fixture_support import encoded_bytes


def main():
    section, rows, output = sys.argv[1:]
    rows = int(rows)
    name = f"{section}_r{rows}"
    root = Path.cwd()
    if section == "bailing_router":
        subject = render(
            root, name, "moe_router", (rows, 2048, 512, 4), 4, 2, 2, 1, 2.5, True
        )
        if rows == 1:
            guard = render(
                root,
                name + "_group_guard",
                "moe_router",
                (rows, 2048, 512, 4),
                4,
                2,
                2,
                1,
                2.5,
                True,
                True,
            )
            subject += guard.split("\n", 1)[1]
    else:
        hidden, width, experts, top = {
            "bailing_experts": (2048, 512, 512, 4),
            "mixtral_experts": (4096, 14336, 8, 2),
        }[section]
        sizes = (encoded_bytes(12, hidden) * width * experts,) * 3
        subject = render(
            root,
            name,
            "moe",
            (rows, hidden, width, experts),
            "indexed",
            top,
            (12, 12, 12),
            sizes,
        )
    Path(output).write_text(subject)


if __name__ == "__main__":
    main()
