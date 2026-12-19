# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def check_target(tools, sources, target, roots, spirv, config=()):
    linker, compiler, reflector, validator = tools
    target_flag = f"--target={target}"
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as directory:
        scratch = Path(directory)
        for root in roots:
            work = scratch / root
            work.mkdir()
            linked = work / "linked.loombc"
            subprocess.run(
                [
                    linker,
                    target_flag,
                    "--mode=link",
                    "--to=bc",
                    f"--root=@{root}",
                    "--require-resolved-config",
                    *config,
                    f"--output={linked}",
                    *sources,
                ],
                check=True,
            )
            subprocess.run(
                [reflector, f"@{root}", str(linked)],
                env={
                    **os.environ,
                    "PARAMETER_TARGET": target,
                    "PARAMETER_KERNEL_REQUESTS": str(work),
                },
                check=True,
            )
            requests = sorted(work.glob("[0-9]*.loombc"))
            if not requests:
                raise RuntimeError(f"{root}: expected GPU kernel requests")
            for request in requests:
                artifact = work / ("kernel.spv" if spirv else "kernel.elf")
                format_flags = ["--format=spirv"] if spirv else []
                subprocess.run(
                    [
                        compiler,
                        target_flag,
                        *format_flags,
                        str(request),
                        f"--output={artifact}",
                    ],
                    check=True,
                )
                if spirv:
                    subprocess.run(
                        [validator, "--target-env", "vulkan1.3", artifact], check=True
                    )
            print(f"{target} {root}: {len(requests)} kernels compiled", flush=True)


def main():
    (
        linker,
        compiler,
        reflector,
        validator,
        fixture,
        amd,
        spv,
        projected,
        adapter,
        projection,
        portable,
        *shared,
    ) = sys.argv[1:]
    tools = linker, compiler, reflector, validator
    sources = [fixture, *shlex.split(" ".join(shared))]
    roots = [
        "sparse_prefill.actual",
        "sparse_decode_reset.actual",
        "sparse_query_norm_c2_a1.actual",
    ]
    check_target(tools, [*sources, amd], "amdgpu:gfx1151", roots, False)
    check_target(
        tools,
        [*sources[1:], projected, adapter, projection],
        "amdgpu:gfx1151",
        ["mistral5_projected_prefill"],
        False,
    )
    check_target(
        tools,
        [*sources, spv],
        "spirv:vulkan1.3+bda+subgroup32+reductions+hal",
        roots,
        True,
    )
    check_target(
        tools,
        [
            *(
                source
                for source in sources[1:]
                if not source.endswith("/descriptor.loom")
            ),
            spv,
            projected,
            adapter,
            portable,
        ],
        "spirv:vulkan1.3+bda+subgroup32+reductions+hal",
        ["mistral5_projected_prefill"],
        True,
        ["--config=llm.platform.projection.opaque_mma=0"],
    )


if __name__ == "__main__":
    main()
