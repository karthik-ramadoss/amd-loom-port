# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Strict-link and offline-compile portable grouped-expert dispatches."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check_target(tools, commands, kernels, providers, target, targets, spirv):
    linker, compiler, validator, disassembler = tools
    entries = [
        f"portable_experts.{codec}_{operation}"
        for codec in ("q4k", "q6k")
        for operation in ("swiglu", "down", "relu2")
    ]
    entries.append("portable_experts.mxfp4_relu2")
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        for name in entries:
            directory = Path(scratch) / name
            directory.mkdir()
            linked = directory / "linked.loombc"
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    f"--target={target}",
                    f"--root=@{name}",
                    "--strip-check",
                    "--require-resolved-config",
                    f"--output={linked}",
                    commands,
                    *providers,
                    targets,
                ],
                check=True,
            )
        for name in entries:
            kernel_name = f"portable_experts.kernel_{name.split('.', 1)[1]}"
            directory = Path(scratch) / kernel_name
            directory.mkdir()
            request = directory / "request.loombc"
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    f"--target={target}",
                    f"--root=@{kernel_name}",
                    "--require-resolved-config",
                    f"--output={request}",
                    kernels,
                    *providers,
                    targets,
                ],
                check=True,
            )
            artifact = directory / ("kernel.spv" if spirv else "kernel.elf")
            compile_args = [
                compiler,
                f"--target={target}",
                f"--root=@{kernel_name}",
                str(request),
                f"--output={artifact}",
            ]
            if spirv:
                compile_args.append("--format=spirv")
            subprocess.run(compile_args, check=True)
            if spirv:
                subprocess.run(
                    [validator, "--target-env", "vulkan1.3", str(artifact)],
                    check=True,
                )
                assembly = directory / "kernel.spvasm"
                subprocess.run(
                    [disassembler, str(artifact), "-o", str(assembly)], check=True
                )
                text = assembly.read_text(encoding="utf-8")
                assert "OpFmaKHR" not in text
            print(f"{target} {name}: strict link and offline compile passed")


def main():
    mode = sys.argv[-1]
    if mode == "--amdgpu":
        (
            linker,
            compiler,
            commands,
            kernels,
            targets,
            provider,
            common,
            q8,
            q5,
            mxfp4,
            epilogue,
        ) = sys.argv[1:-1]
        validator = None
        disassembler = None
        target = "amdgpu:gfx1151"
        spirv = False
    else:
        (
            linker,
            compiler,
            validator,
            disassembler,
            commands,
            kernels,
            targets,
            provider,
            common,
            q8,
            q5,
            mxfp4,
            epilogue,
        ) = sys.argv[1:-1]
        target = "spirv:vulkan1.3+bda+subgroup32+reductions+hal"
        spirv = True
    tools = linker, compiler, validator, disassembler
    providers = [provider, common, q8, q5, mxfp4, epilogue]
    check_target(tools, commands, kernels, providers, target, targets, spirv)


if __name__ == "__main__":
    main()
