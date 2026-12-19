# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compile the guarded MMA test roots against both target contracts."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def compile_roots(
    link, compile_, reflect, validate, disassemble, fixture, target, providers, *, spirv
):
    roots = re.findall(
        r"^command\.def public @([^()]+)\(", Path(fixture).read_text(), re.M
    )
    if not roots:
        raise ValueError("No projection witnesses to compile")
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        for root in roots:
            directory = Path(scratch) / root
            directory.mkdir()
            module = directory / "linked.loombc"
            subprocess.run(
                [
                    link,
                    "--mode=link",
                    "--require-resolved-config",
                    f"--root=@{root}",
                    "--to=bc",
                    f"--output={module}",
                    fixture,
                    target,
                    *providers,
                ],
                check=True,
            )
            subprocess.run(
                [reflect, f"@{root}", module],
                env={**os.environ, "PARAMETER_KERNEL_REQUESTS": str(directory)},
                check=True,
            )
            requests = sorted(directory.glob("[0-9]*.loombc"))
            staged = root.startswith("packed_mma_")
            codec = root.removeprefix("packed_")
            indexed = codec.startswith(("mma_iq1_", "mma_iq2_", "mma_iq3_"))
            if len(requests) != 1 + indexed + staged:
                raise ValueError(
                    f"Unexpected dispatch count for {root}: {len(requests)}"
                )
            matrix_count = 0
            for index, request in enumerate(requests):
                artifact = directory / (f"{index}.spv" if spirv else f"{index}.elf")
                flag = "--format=spirv" if spirv else "--target=amdgpu:gfx1151"
                subprocess.run(
                    [compile_, flag, f"--output={artifact}", request],
                    check=True,
                )
                if spirv:
                    subprocess.run(
                        [validate, "--target-env", "vulkan1.3", artifact], check=True
                    )
                    assembly = subprocess.check_output(
                        [disassemble, artifact], text=True
                    )
                    matrix_count += "OpCooperativeMatrixMulAddKHR" in assembly
                    if any(op in assembly for op in ("OpFmaKHR", "SPV_KHR_bfloat16")):
                        raise ValueError(
                            f"{root} compiled with an unexpected matrix ABI"
                        )
            if spirv and matrix_count != 1:
                raise ValueError(f"{root} must use exactly one cooperative dispatch")


if __name__ == "__main__":
    link, compile_, reflect, validate, disassemble, fixture, amd, spirv, *providers = (
        sys.argv[1:]
    )
    tools = (link, compile_, reflect, validate, disassemble)
    compile_roots(*tools, fixture, amd, providers, spirv=False)
    compile_roots(*tools, fixture, spirv, providers, spirv=True)
