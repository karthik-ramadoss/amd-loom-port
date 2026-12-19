# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Verify the grouped cooperative kernel on the AMD and SPIR-V compilers."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def compile_cases(tools, inputs, target=None):
    linker, reflector, compiler, validator, disassembler = tools
    flags = [f"--target={target}"] if target else []
    env = os.environ.copy()
    cases = [
        (f"@portable.moe.tag{tag}.kind{kind}", True, 1, ())
        for tag in (8, 12, 14, 39)
        for kind in (0, 4)
    ]
    cases.extend(
        (f"@portable.moe.tag39.kind{kind}.biased", True, 1, ()) for kind in (0, 4)
    )
    cases.extend(
        (f"@portable.moe.tag12.kind4.clip{rows}", True, 1, ()) for rows in (16, 17)
    )
    cases.append(("@portable.moe.tag12.kind4.second_slice_only", True, 1, ()))
    cases.append(("@portable.moe.tag8.kind4.k32", True, 1, ()))
    cases.extend(
        (
            ("@portable.moe.q4k_precision.grouped", True, 1, ()),
            ("@portable.moe.q4k_precision.indexed", False, 2, ()),
        )
    )
    root = "@mxfp4_residual_d128_f96_c1_a1.actual"
    cases.extend(
        (
            (root, False, 3, ()),
            (
                root,
                False,
                2,
                ("--config=llm.platform.experts.mxfp4_integer_gate_up=0",),
            ),
        )
    )
    for root, cooperative, count, configs in cases:
        with tempfile.TemporaryDirectory(dir=env["TEST_TMPDIR"]) as tmp:
            directory = Path(tmp)
            module = directory / "linked.loombc"
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    "--strip-check",
                    "--require-resolved-config",
                    *flags,
                    *configs,
                    f"--root={root}",
                    f"--output={module}",
                    *inputs,
                ],
                check=True,
            )
            reflect_env = {**env, "PARAMETER_KERNEL_REQUESTS": tmp}
            if target:
                reflect_env["PARAMETER_TARGET"] = target
            reflected = subprocess.run(
                [reflector, root, str(module)],
                env=reflect_env,
                check=True,
                capture_output=True,
                text=True,
            )
            if target:
                assert f"dispatches={count}\n" in reflected.stderr, (
                    root,
                    reflected.stderr,
                )
            requests = sorted(directory.glob("[0-9]*.loombc"))
            # Both activation packs use the same kernel code.
            assert len(requests) == min(count, 3), (root, requests)
            integer_dot_kernels = 0
            for request in requests:
                artifact = request.with_suffix(".elf" if target else ".spv")
                subprocess.run(
                    [
                        compiler,
                        *flags,
                        *([] if target else ["--format=spirv"]),
                        f"--output={artifact}",
                        str(request),
                    ],
                    check=True,
                )
                if not target:
                    subprocess.run(
                        [validator, "--target-env", "vulkan1.3", str(artifact)],
                        check=True,
                    )
                    code = subprocess.check_output(
                        [disassembler, str(artifact)], text=True
                    )
                    assert ("OpCooperativeMatrixMulAddKHR" in code) == cooperative
                    assert "OpFmaKHR" not in code
                    assert "BFloat16TypeKHR" not in code
                    integer_dot_kernels += "OpSDot" in code
            if not target and root.startswith("@mxfp4_residual"):
                assert integer_dot_kernels == {2: 0, 3: 2}[count]
            print(f"{target or 'Vulkan 1.3'} {root}: {count} dispatches passed")


def main():
    linker, reflector, compiler, amd, *inputs = sys.argv[1:]
    spirv = None
    if inputs[-1] == "--spirv":
        *inputs, validator, disassembler, spirv, _ = inputs
    inputs = list(dict.fromkeys(inputs))
    compile_cases(
        (linker, reflector, compiler, None, None), [amd, *inputs], "amdgpu:gfx1151"
    )
    if spirv:
        # The authored offline profile supplies the same cooperative F16,
        # Int64, and workgroup storage capabilities as the live target.
        bits = (
            sum(
                1 << i
                for i in (1, 2, 3, 5, 6, 7, 8, 11, 15, 31, 42, 47, 49, 50, 61, 63)
            )
            - 2**64
        )
        with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
            profile = Path(scratch) / "cooperative.loom"
            profile.write_text(
                Path(spirv)
                .read_text()
                .replace(
                    "subgroup_size = 32}",
                    f"subgroup_size = 32, contract_feature_bits = {bits}}}",
                )
            )
            compile_cases(
                (linker, reflector, compiler, validator, disassembler),
                [str(profile), *inputs],
            )


if __name__ == "__main__":
    main()
