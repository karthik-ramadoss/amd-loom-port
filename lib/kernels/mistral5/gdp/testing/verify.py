# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Check generated GDP scenarios and offline kernel closure."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SCENARIOS = ("prefill", "fresh_in_place", "decode", "continuation", "idle", "handoff")
TARGETS = ("amdgpu:gfx1151", "spirv:vulkan1.3+bda+subgroup32+reductions+hal")


def run(*args, env=None):
    result = subprocess.run(args, capture_output=True, text=True, env=env)
    if result.returncode:
        raise RuntimeError(f"{args!r}\n{result.stdout}\n{result.stderr}")
    return result


def cpu(tester, *sources):
    for source in sources:
        summary = json.loads(
            run(tester, source, "--device=task", "--target=x86:avx2").stdout
        )
        assert summary["trial_count"] == len(SCENARIOS), summary
        for field in (
            "failed_trial_count",
            "skipped_scenario_count",
            "planning_issue_count",
        ):
            assert summary[field] == 0, summary
        assert all(
            trial["expectations"]["failure_count"] == 0 and trial["passed"]
            for trial in summary["trials"]
        ), summary


def offline(linker, compiler, reflector, validator, disassembler, *sources):
    for target in TARGETS:
        for source in sources:
            spirv = target.startswith("spirv:")
            for scenario in (*SCENARIOS, "production", "partial_wave"):
                root = f"@mistral5.gdp.{scenario}.actual"
                with tempfile.TemporaryDirectory(
                    dir=os.environ["TEST_TMPDIR"]
                ) as temporary:
                    directory = Path(temporary)
                    linked = directory / "linked.loombc"
                    run(
                        linker,
                        "--mode=link",
                        "--to=bc",
                        f"--target={target}",
                        f"--root={root}",
                        "--require-resolved-config",
                        f"--output={linked}",
                        source,
                    )
                    reflected = run(
                        reflector,
                        root,
                        linked,
                        env={
                            **os.environ,
                            "PARAMETER_KERNEL_REQUESTS": temporary,
                            "PARAMETER_TARGET": target,
                        },
                    )
                    dispatches = 12 if scenario == "handoff" else 6
                    assert (
                        f"dispatches={dispatches}\n" in reflected.stderr
                    ), reflected.stderr
                    requests = sorted(directory.glob("[0-9]*.loombc"))
                    assert len(requests) == 4, requests
                    for request in requests:
                        artifact = request.with_suffix(".spv" if spirv else ".elf")
                        run(
                            compiler,
                            request,
                            f"--target={target}",
                            f"--output={artifact}",
                        )
                        if spirv:
                            run(validator, "--target-env", "vulkan1.3", artifact)
                            text = run(disassembler, artifact).stdout
                            assert "OpFmaKHR" not in text
                            assert "SPV_KHR_bfloat16" not in text


if __name__ == "__main__":
    mode, *arguments = sys.argv[1:]
    (cpu if mode == "cpu" else offline)(*arguments)
