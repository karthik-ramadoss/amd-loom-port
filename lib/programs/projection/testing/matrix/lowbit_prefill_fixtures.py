#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Dense and paired low-bit WMMA witnesses using independent wire goldens."""

from pathlib import Path
import sys

import codec_tile_fixtures as codecs
from iq3_s_fixtures import emit
from paired_codec_tile_fixtures import emit as emit_pairs


def main():
    destination, selector = sys.argv[1:]
    if selector == "pairs":
        emit_pairs(
            destination,
            capacity=17,
            public_route=True,
            entrypoint="matrix",
            group_trials=True,
            codec_pairs=[(10, 29), (18, 42), (16, 17), (19, 11), (21, 22)],
        )
        return
    tag = int(selector)
    # Q2_0 has 64-value wire blocks and can exercise K=192. The other
    # formats require whole 256-value wire blocks.
    tail = 192 if tag == 42 else 768
    benchmark = (512, 512, 1024, 128)
    common = dict(
        weight_tag=tag,
        weight_factory=lambda _, width, columns: codecs.weights(tag, width, columns),
        atol=0.0002,
        rtol=0.0005,
        benchmark=True,
    )
    tiled = emit(
        codecs.h,
        "full",
        None,
        format_name=f"lowbit_q{tag}_tiled",
        cases_override=[(17, 0, tail, 65), (17, 3, tail, 65), benchmark],
        scaled_f16=lambda rows, width, columns: True,
        **common,
    )
    fallback = emit(
        codecs.h,
        "full",
        None,
        format_name=f"lowbit_q{tag}_canonical",
        cases_override=[benchmark],
        fallback=True,
        preamble=False,
        **common,
    )
    Path(destination).write_text(tiled + fallback)


if __name__ == "__main__":
    main()
