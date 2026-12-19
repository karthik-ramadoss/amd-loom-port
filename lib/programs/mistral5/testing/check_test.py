# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Run the scalar goldens on the CPU and materialize both GPU targets offline."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(args, **kwargs):
    result = subprocess.run(args, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{args!r}\n{result.stdout}\n{result.stderr}")
    return result


def cpu(tester, sources):
    for source in sources:
        report = json.loads(
            run(
                [
                    tester,
                    source,
                    "--device=task",
                    "--target=x86:avx2",
                    "--config=llm.mistral5.wide_residual_serial=1",
                ]
            ).stdout
        )
        assert report["scenario_count"] == report["trial_count"] == 7, report
        assert all(trial["passed"] for trial in report["trials"]), report
        for field in (
            "failed_trial_count",
            "skipped_scenario_count",
            "planning_issue_count",
        ):
            assert report[field] == 0, report
        print(f"{source}: 7 CPU scalar goldens passed")


def offline(linker, compiler, reflector, validator, disassembler, *sources):
    roots = {
        "prefill": (3, 2),
        "decode": (3, 2),
        "hc_mix_f32": (3, 2),
        "hc_mix_f16": (3, 2),
        "shortcut_read": (1, 1),
        "zero_active": (1, 1),
        "invalid_count": (2, 2),
    }
    targets = ("amdgpu:gfx1151", "spirv:vulkan1.3+bda+subgroup32+reductions+hal")
    for source in sources:
        for target in targets:
            spirv = target.startswith("spirv:")
            total = 0
            for scenario, (dispatches, count) in roots.items():
                root = f"@wide_residual.{scenario}.actual"
                with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as temp:
                    directory = Path(temp)
                    linked = directory / "linked.loombc"
                    run(
                        [
                            linker,
                            "--mode=link",
                            "--to=bc",
                            f"--target={target}",
                            f"--root={root}",
                            "--require-resolved-config",
                            f"--output={linked}",
                            source,
                        ]
                    )
                    requirements = run(
                        [reflector, root, linked],
                        env={
                            **os.environ,
                            "PARAMETER_KERNEL_REQUESTS": str(directory),
                            "PARAMETER_TARGET": target,
                        },
                    )
                    assert (
                        f"dispatches={dispatches}\n" in requirements.stderr
                    ), requirements
                    requests = sorted(directory.glob("[0-9]*.loombc"))
                    assert len(requests) == count, (root, target, requests)
                    for request in requests:
                        artifact = request.with_suffix(".spv" if spirv else ".elf")
                        run(
                            [
                                compiler,
                                request,
                                f"--target={target}",
                                f"--output={artifact}",
                            ]
                        )
                        if spirv:
                            run([validator, "--target-env", "vulkan1.3", artifact])
                            assembly = run([disassembler, artifact]).stdout
                            assert "OpFmaKHR" not in assembly, root
                            assert "SPV_KHR_bfloat16" not in assembly, root
                    total += count
            print(
                f"{source}: {target}: {len(roots)} roots, {total} offline kernel compiles"
            )


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "cpu":
        cpu(args[0], args[1:])
    else:
        offline(*args)
