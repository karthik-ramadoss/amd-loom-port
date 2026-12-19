# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Strict-link and offline-compile portable bookend roots for both targets."""

import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

ROOTS = tuple(
    f"portable_bookends.{name}.actual" for name in ("f16", "q8_0", "q4_k", "q6_k")
) + tuple(
    f"portable_bookends.argmax_v{vocab}.actual"
    for vocab in ("32003", "128257", "262144", "262208_late")
)


def compile_root(work, root, source, target, tools, spirv):
    linker, compiler, reflect, validator, disassembler = tools
    linked = work / "linked.loombc"
    subprocess.run(
        [
            linker,
            "--mode=link",
            "--to=bc",
            f"--target={target}",
            f"--root=@{root}",
            "--require-resolved-config",
            f"--output={linked}",
            source,
        ],
        check=True,
    )
    requests = work / "requests"
    requests.mkdir()
    env = {
        **os.environ,
        "PARAMETER_KERNEL_REQUESTS": str(requests),
        "PARAMETER_TARGET": target,
    }
    subprocess.run(
        [reflect, f"@{root}", str(linked)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    kernels = sorted(requests.glob("[0-9]*.loombc"))
    assert kernels, root
    for ordinal, kernel in enumerate(kernels):
        artifact = work / f"kernel-{ordinal}.bin"
        subprocess.run(
            [
                compiler,
                f"--target={target}",
                *(["--format=spirv"] if spirv else []),
                str(kernel),
                f"--output={artifact}",
            ],
            check=True,
        )
        if spirv:
            subprocess.run(
                [validator, "--target-env", "vulkan1.3", artifact], check=True
            )
            assembly = subprocess.run(
                [disassembler, artifact],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            assert "OpFmaKHR" not in assembly
            assert "amdgpu." not in assembly
            assert "BFloat16TypeKHR" not in assembly
    print(f"{target}: {root}: {len(kernels)} kernels passed")


def main():
    (
        linker,
        compiler,
        reflect,
        validator,
        disassembler,
        amd,
        spirv,
        wide_amd,
        wide_spirv,
    ) = sys.argv[1:]
    tools = linker, compiler, reflect, validator, disassembler
    targets = (
        ("amdgpu:gfx1151", amd, False),
        ("spirv:vulkan1.3+bda+subgroup32+reductions+hal", spirv, True),
    )
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        base = Path(scratch)
        for backend, ((target, source, is_spirv), wide_source) in enumerate(
            zip(targets, (wide_amd, wide_spirv), strict=True)
        ):
            for root in ROOTS:
                work = base / f"{backend}-{root}"
                work.mkdir()
                compile_root(work, root, source, target, tools, is_spirv)
            wide_roots = re.findall(
                r"^command\.def public @(head_q\d+_k\d+_v\d+\.(?:greedy|logits))\(",
                Path(wide_source).read_text(),
                re.MULTILINE,
            )
            assert len(set(wide_roots)) == 12, wide_roots
            for root in wide_roots:
                work = base / f"{backend}-{root}"
                work.mkdir()
                compile_root(work, root, wide_source, target, tools, is_spirv)


if __name__ == "__main__":
    main()
