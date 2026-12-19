# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Strictly link and offline-compile the same command roots used by the goldens."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from lib.platforms.portable.testing.offline_shards import shard_cases


def check_target(tools, inputs, selector, targets, *, spirv):
    linker, compiler, reflector, validator, disassembler = tools
    entries = {
        "shortconv3_append": 1,
        "shortconv3_bad": 1,
        "shortconv7_fresh": 1,
        "shortconv7_append": 1,
        "shortconv3_tile_append": 2,
        "shortconv7_tile_fresh": 2,
        "shortconv3_decode_reset": 1,
        "shortconv7_decode_reset": 1,
        "gdn_bf16": 2,
        "gdn_f32_t16": 1,
        "gdn_f32_t64": 1,
        "gdn_f32_t512": 1,
        "gdn_f32_decode": 1,
        "gdn_f32_fused": 2,
        "mamba_prefill.actual": 2,
        "mamba_decode.actual": 2,
        "mamba_reset_replay.actual": 3,
        "kda_vector_prefill.actual": 1,
        "kda_full_wave_decode.actual": 1,
        "kda_decode_reset_replay.actual": 1,
    }
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        for entry, count in shard_cases(entries.items()):
            root = f"portable.{entry}" if "." not in entry else entry
            directory = Path(scratch) / entry
            directory.mkdir()
            linked = directory / "linked.loombc"
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    f"--target={selector}",
                    f"--root=@{root}",
                    "--require-resolved-config",
                    f"--output={linked}",
                    *inputs,
                    targets,
                ],
                check=True,
            )
            subprocess.run(
                [reflector, f"@{root}", str(linked)],
                env={
                    **os.environ,
                    "PARAMETER_TARGET": selector,
                    "PARAMETER_KERNEL_REQUESTS": str(directory),
                },
                check=True,
            )
            requests = sorted(directory.glob("[0-9]*.loombc"))
            if len(requests) != count:
                raise RuntimeError(
                    f"{selector} {entry}: expected {count} kernel requests, got {len(requests)}"
                )
            for request in requests:
                artifact = request.with_suffix(".spv" if spirv else ".elf")
                flags = ["--format=spirv"] if spirv else []
                subprocess.run(
                    [
                        compiler,
                        f"--target={selector}",
                        *flags,
                        f"--output={artifact}",
                        str(request),
                    ],
                    check=True,
                )
                if spirv:
                    subprocess.run(
                        [validator, "--target-env", "vulkan1.3", str(artifact)],
                        check=True,
                    )
                    assembly = subprocess.run(
                        [disassembler, str(artifact)],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout
                    if (
                        entry.startswith(
                            ("kda_vector_", "kda_full_wave_", "kda_decode_reset_")
                        )
                        and "OpTypeVector %float 4" not in assembly
                    ):
                        raise RuntimeError(f"{entry}: missing vector state math")
                    for forbidden in ("OpFmaKHR", "SPV_KHR_bfloat16"):
                        if forbidden in assembly:
                            raise RuntimeError(f"{entry}: unexpected {forbidden}")
            print(
                f"{selector} {entry}: strict link and {count} offline compiles passed",
                flush=True,
            )


if __name__ == "__main__":
    (
        linker,
        compiler,
        reflector,
        validator,
        disassembler,
        fixture,
        amd,
        spv,
        *providers,
    ) = sys.argv[1:]
    tools = (linker, compiler, reflector, validator, disassembler)
    inputs = [fixture, *providers]
    check_target(tools, inputs, "amdgpu:gfx1151", amd, spirv=False)
    check_target(
        tools,
        inputs,
        "spirv:vulkan1.3+bda+subgroup32+reductions+hal",
        spv,
        spirv=True,
    )
