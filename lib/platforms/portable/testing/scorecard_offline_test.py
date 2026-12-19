# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Strict-link and offline-compile both numerical model epochs without weights."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from lib.platforms.portable.testing.matrix_fixtures import MODELS, QWEN4, write_model
from lib.platforms.portable.testing.model_offline_test import check_root, run_checked

from tools.bench.model_native import SPIRV_OFFLINE_TARGET, epoch_roots
from tools.bench.packs import load

_AMD = "amdgpu:gfx1151"
# Only the target declarations change for the AMDGPU cross-compile. The
# portable dispatches, shapes and binding choices stay as exported for SPIR-V.
_TARGET = re.compile(
    r"^spirv[.]target<vulkan1_3> (@[\w.]+) "
    r"\{abi = hal_kernel, subgroup_size = (32|64)\}$",
    re.MULTILINE,
)


def export(converter, gguf, directory, platform, context):
    module = directory / (platform.split(":")[0] + ".loom")
    run_checked(
        [
            converter,
            gguf,
            f"--platform={platform}",
            "--prefill-capacity=512",
            f"--context-capacity={context}",
            "--format=loom",
            f"--output={module}",
        ],
    )
    return module


def check_model(converter, tools, directory, name, packs):
    directory.mkdir()
    gguf = directory / "model.gguf"
    prefix = "qwen4exp" if name == QWEN4 else None
    scorecard_routes = name in (
        "muse-glimmer",
        "gpt-oss-20b",
        "bonsai-1.7b-q1-0",
        "llama3",
    )
    context = 4096 if scorecard_routes else 2048
    write_model(gguf, name, packs, minimum_context=context)
    if name in ("muse-glimmer", "gpt-oss-20b"):
        # The scorecard uses cooperative prefill when available. Verify that
        # profile links too; the standard offline target lacks cooperative MMA.
        cooperative = directory / "cooperative"
        cooperative.mkdir()
        export(converter, gguf, cooperative, "spirv:vulkan1.3+coopmat", context)
    module = export(converter, gguf, directory, "spirv:vulkan1.3", context)
    source = module.read_text(encoding="utf-8")
    if name == "gpt-oss-20b":
        if "kernel.launch @llm.portable.attention.rows_narrow[" not in source:
            raise RuntimeError("GPT-OSS did not select portable prefill attention")
        if (
            "kernel.launch @llm.platform.attention.flash_prefill_h128_gqa8_sink"
            in source
        ):
            raise RuntimeError("GPT-OSS selected a native-only sink provider")
    if (
        name == "llama3"
        and "kernel.launch @llm.platform.projection.split_q8_gemv_256[" not in source
    ):
        raise RuntimeError("Llama 3 did not exercise split-Q8 GEMV")
    if (
        name == "muse-glimmer"
        and "kernel.launch @llm.platform.q8_scaled_m256[" in source
    ):
        raise RuntimeError("Muse-Glimmer selected a native-only projection")
    amd_source, declarations = _TARGET.subn(
        r"amdgpu.target<gfx11-generic> \1 {subgroup_size = \2}",
        source,
    )
    if not declarations:
        raise ValueError("portable export has no SPIR-V target declarations")
    amd_module = directory / "portable-amdgpu.loom"
    amd_module.write_text(amd_source, encoding="utf-8")
    variants = ((SPIRV_OFFLINE_TARGET, module), (_AMD, amd_module))
    failures = []
    for target, module in variants:
        for phase, root in epoch_roots(module, prefix=prefix).items():
            print(f"{name} {target} {phase}", flush=True)
            spirv = target == SPIRV_OFFLINE_TARGET
            try:
                check_root(
                    tools,
                    directory / f"{module.stem}-{phase}",
                    target,
                    root,
                    [module],
                    "",
                    spirv,
                    execution_units=40 if name == QWEN4 else None,
                )
            except (subprocess.CalledProcessError, RuntimeError) as error:
                failures.append((name, f"{target} {phase}", error))
    return failures


def main():
    converter, *tools = sys.argv[1:]
    packs = {arch["id"]: arch for arch in load()["architectures"]}
    index = int(os.environ.get("TEST_SHARD_INDEX", "0"))
    count = int(os.environ.get("TEST_TOTAL_SHARDS", "1"))
    if status := os.environ.get("TEST_SHARD_STATUS_FILE"):
        Path(status).touch()
    failures = []
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        for name in MODELS[index::count]:
            try:
                failures.extend(
                    check_model(converter, tools, Path(scratch) / name, name, packs)
                )
            except (subprocess.CalledProcessError, ValueError, RuntimeError) as error:
                failures.append((name, "export", error))
    for name, stage, error in failures:
        print(f"FAIL {name} {stage}: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, end="", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
