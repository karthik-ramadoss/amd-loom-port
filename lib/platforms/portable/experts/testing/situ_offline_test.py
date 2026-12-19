# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compile NVFP4 and Q8 SiTU kernels from their existing numerical fixtures."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    linker, reflector, compiler, validator, disassembler, target, *products = sys.argv[
        1:
    ]
    cases = [
        (f"mma_tag{codec}_k{width}.actual", True, 1)
        for codec in (8, 40)
        for width in (1152, 2304)
    ] + [(f"direct_situ_tag{codec}_count1.actual", False, 4) for codec in (8, 40)]
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        directory = Path(scratch)
        # Vulkan storage, subgroup, and F16 cooperative matrix features used
        # by the authored wave32 provider in lieu of live device selection.
        bits = (
            sum(
                1 << i
                for i in (1, 2, 3, 5, 6, 7, 8, 11, 15, 31, 42, 47, 49, 50, 61, 63)
            )
            - 2**64
        )
        profile = directory / "targets.loom"
        profile.write_text(
            Path(target)
            .read_text()
            .replace(
                "subgroup_size = 32}",
                f"subgroup_size = 32, contract_feature_bits = {bits}}}",
            )
        )
        for root, cooperative, count in cases:
            run = directory / root
            run.mkdir()
            linked = run / "linked.loombc"
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    "--strip-check",
                    "--config=llm.platform.separate_multiply_add=1",
                    f"--root=@{root}",
                    f"--output={linked}",
                    profile,
                    *products,
                ],
                check=True,
            )
            subprocess.run(
                [reflector, f"@{root}", linked],
                check=True,
                env={**os.environ, "PARAMETER_KERNEL_REQUESTS": str(run)},
            )
            requests = sorted(run.glob("[0-9]*.loombc"))
            assert len(requests) == count, (root, requests)
            found_mma = False
            for request in requests:
                artifact = request.with_suffix(".spv")
                result = subprocess.run(
                    [compiler, "--format=spirv", f"--output={artifact}", request],
                    capture_output=True,
                    text=True,
                )
                if result.returncode and "without a concrete target" in result.stderr:
                    subprocess.run(
                        [
                            compiler,
                            "--target=spirv:vulkan1.3+bda+subgroup32+reductions+hal",
                            "--format=spirv",
                            f"--output={artifact}",
                            request,
                        ],
                        check=True,
                    )
                else:
                    assert result.returncode == 0, result.stderr
                subprocess.run(
                    [validator, "--target-env", "vulkan1.3", artifact], check=True
                )
                code = subprocess.check_output([disassembler, artifact], text=True)
                assert "OpFmaKHR" not in code
                assert "BFloat16TypeKHR" not in code
                found_mma |= "OpCooperativeMatrixMulAddKHR" in code
            assert found_mma == cooperative, root
            print(f"{root}: {count} Vulkan shaders compiled and validated")


if __name__ == "__main__":
    main()
