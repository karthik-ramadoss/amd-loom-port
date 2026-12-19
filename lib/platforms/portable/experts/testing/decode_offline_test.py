# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Strict-link and compile the singleton router and both expert stages."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def compile_all(linker, reflector, compiler, sources, target, spirv_tools=()):
    for case in ("qwen", "lfm", "lfm64", "tail", "q8", "inactive"):
        with TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as tmp:
            directory = Path(tmp)
            root = f"@portable_decode_{case}.actual"
            module = directory / "linked.loombc"
            flag = f"--target={target}"
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    "--strip-check",
                    "--require-resolved-config",
                    flag,
                    f"--root={root}",
                    f"--output={module}",
                    *sources,
                ],
                check=True,
            )
            env = dict(
                os.environ, PARAMETER_KERNEL_REQUESTS=tmp, PARAMETER_TARGET=target
            )
            subprocess.run([reflector, root, module], env=env, check=True)
            requests = sorted(directory.glob("[0-9]*.loombc"))
            # A fallback or a missing stage must fail the gate.
            stages = {
                "llm.portable.experts.decode_scores": 128,
                "llm.portable.experts.decode_select": 256,
                "llm.portable.experts.decode_down": 256,
                "llm.experts.pack_split_q8_small": None,
                "llm.experts.indexed_swiglu_split_q8": None,
            }
            assert len(requests) == len(stages), (case, requests)
            for request in requests:
                ir = subprocess.check_output(
                    [linker, "--mode=merge", "--to=text", request], text=True
                )
                stage = next((s for s in stages if f"@{s}(" in ir), None)
                assert stage is not None, (case, request)
                local_size = stages.pop(stage)
                output = request.with_suffix(".spv" if spirv_tools else ".elf")
                subprocess.run(
                    [
                        compiler,
                        flag,
                        *(["--format=spirv"] if spirv_tools else []),
                        f"--output={output}",
                        request,
                    ],
                    check=True,
                )
                if spirv_tools:
                    validator, disassembler = spirv_tools
                    subprocess.run(
                        [validator, "--target-env", "vulkan1.3", output], check=True
                    )
                    code = subprocess.check_output([disassembler, output], text=True)
                    assert "OpFmaKHR" not in code and "BFloat16TypeKHR" not in code
                    if local_size:
                        assert f"LocalSize {local_size} 1 1" in code, (case, stage)
            print(f"{target}: {case}, {len(requests)} portable dispatches passed")


def main():
    (
        linker,
        reflector,
        compiler,
        fixture,
        implementation,
        geometry,
        routed,
        amd,
        *direct,
    ) = sys.argv[1:]
    spirv = []
    if "--spirv" in direct:
        split = direct.index("--spirv")
        direct, spirv = direct[:split], direct[split + 1 :]
    common = list(dict.fromkeys([fixture, implementation, geometry, routed, *direct]))
    compile_all(linker, reflector, compiler, [amd, *common], "amdgpu:gfx1151")
    if spirv:
        profile, *tools = spirv
        compile_all(
            linker,
            reflector,
            compiler,
            [profile, *common],
            "spirv:vulkan1.3+bda+subgroup32+reductions+hal",
            tools,
        )


if __name__ == "__main__":
    main()
