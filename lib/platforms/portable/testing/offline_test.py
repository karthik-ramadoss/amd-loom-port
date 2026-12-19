# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

from lib.platforms.portable.testing.offline_shards import shard_cases


def compile_case(
    root,
    case,
    fixture,
    stages,
    target,
    tools,
    providers,
    validator,
    configs=(),
    dispatches=None,
    disassembler=None,
):
    linker, compiler, reflect = tools
    root.mkdir()
    linked = root / "linked.loombc"
    target_flags = [f"--target={target}"] if target else []
    subprocess.run(
        [
            linker,
            "--mode=link",
            "--to=bc",
            *target_flags,
            f"--root=@{case}",
            "--require-resolved-config",
            *(f"--config={binding}" for binding in configs),
            f"--output={linked}",
            fixture,
            *providers,
        ],
        check=True,
    )
    env = {**os.environ, "PARAMETER_KERNEL_REQUESTS": str(root)}
    if target:
        env["PARAMETER_TARGET"] = target
    reflected = subprocess.run(
        [reflect, f"@{case}", str(linked)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    requests = sorted(root.glob("[0-9]*.loombc"))
    if dispatches is None:
        assert len(requests) == stages, case
    else:
        # Identical launch specializations can share one compile request.
        count = re.search(r"COMMANDS total=\d+ dispatches=(\d+)", reflected.stderr)
        assert count and int(count[1]) == dispatches, (case, reflected.stderr)
        assert 1 <= len(requests) <= dispatches, case
    if "_packed_singleton" in case:
        text = subprocess.check_output(
            [linker, "--mode=merge", "--to=text", "--output=-", requests[0]],
            text=True,
        )
        assert "@llm.portable.packed_singleton_gemv(" in text, case
    if case.startswith("lowbit_decode_"):
        requests_text = subprocess.check_output(
            [linker, "--mode=merge", "--to=text", "--output=-", *requests],
            text=True,
        )
        assert "@llm.portable.lowbit_decode_gemv(" in requests_text, case
    for request in requests:
        artifact = f"{request}.bin"
        subprocess.run(
            [
                compiler,
                *target_flags,
                *(["--format=spirv"] if validator else []),
                str(request),
                f"--output={artifact}",
            ],
            check=True,
        )
        if validator:
            subprocess.run(
                [validator, "--target-env", "vulkan1.3", artifact], check=True
            )
        if disassembler and case.startswith(
            ("lowbit_decode_", "qwen4_arithmetic.", "q1_decode_")
        ):
            assembly = subprocess.check_output([disassembler, artifact], text=True)
            assert "OpFmaKHR" not in assembly, case
    print(
        f"{target or 'authored target'}: {case}: strict link and {len(requests)} kernel compiles passed"
    )


def main():
    tools = sys.argv[1:4]
    q4k, codecs, lowbit = sys.argv[4:7]
    qwen4, arithmetic, rotary = sys.argv[7:10]
    providers = sys.argv[10:]
    spirv = ()
    disassembler = None
    if "--spirv" in providers:
        split = providers.index("--spirv")
        spirv = (
            "spirv:vulkan1.3+bda+subgroup32+reductions+hal",
            *providers[split + 1 : -1],
        )
        disassembler = providers[-1]
        providers = providers[:split]
    split = providers.index("--q1")
    # Bazel may pass rootpaths as one argument or as separate paths.
    q1_sources = " ".join(providers[split + 1 :]).split()
    *shared, amd = providers[:split]

    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        root = Path(scratch)
        configurations = [("amdgpu:gfx1151", amd, None)]
        if spirv:
            configurations.append(spirv)
        cases = []
        cases.extend(
            (
                f"lowbit_decode_q{tag}_tail.actual",
                lowbit,
                None,
                3 if tag in (16, 17, 18, 19, 21, 22, 29) else 2,
            )
            for tag in (10, 11, *range(16, 24), 29, 41, 42)
        )
        cases.append(("portable_test.actual", q4k, 2))
        cases.extend(
            (f"portable_codecs.{name}", codecs, 1)
            for name in (
                "q8_integer",
                "q8_0",
                "q4_0_decode",
                "q8_0_decode",
                "f16_decode",
                "bf16_decode",
                "q4_0_empty",
                "q8_1",
                "q4_k_decode",
                "q5_k_decode",
                "q6_k_decode",
                "q4_k_many",
                "q5_k",
                "q6_k",
                "q4_k_packed_singleton",
                "q5_k_packed_singleton",
                "q6_k_packed_singleton",
                "q6_k_packed_singleton_empty",
                "q5_0_packed_singleton",
                "q5_0_packed_singleton_tail",
                "q8_0_packed_singleton",
                "q8_0_packed_singleton_tail",
                "q5_k_packed",
                "q6_k_compat",
                "f16",
                "bf16",
                "q8_empty",
            )
        )
        cases.extend(
            (f"portable_codecs.batch_{tag}_t{rows}", codecs, 1)
            for tag, rows in zip((1, 8, 12, 13, 14, 30), (2, 4, 8, 15, 16, 3))
        )
        cases.extend(
            (f"portable_codecs.{name}", codecs, None, dispatches)
            for name, dispatches in (
                ("q4_k_row_tail", 3),
                ("q4_k_column_tail", 6),
                ("q4_k_bounded_empty", 6),
            )
        )
        cases.append(("portable_codecs.swiglu", codecs, 2))
        cases.extend(
            (f"portable_codecs.gated_{name}", codecs, None, 1)
            for name in (
                "f16",
                "bf16",
                "q8",
                "q4k",
                "q5k",
                "q6k",
                "gemma",
                "mixed_capped",
                "erf",
                "inactive_silu",
                "inactive_gelu",
            )
        )
        cases.extend(
            (f"portable_codecs.qkv_{suffix}.actual", codecs, None, dispatches)
            for suffix, dispatches in (
                ("f16", 1),
                ("bf16", 1),
                ("q8", 1),
                ("q4k", 1),
                ("q5k", 1),
                ("q6k", 1),
                ("inactive", 1),
                ("mixed", 3),
                ("bias", 4),
            )
        )
        for backend, (target, targets, validator) in enumerate(configurations):
            for case, fixture, stages, *dispatches in shard_cases(cases):
                compile_case(
                    root / f"{backend}-{case}",
                    case,
                    fixture,
                    stages,
                    target,
                    tools,
                    [*shared, targets],
                    validator,
                    dispatches=dispatches[0] if dispatches else None,
                    disassembler=disassembler if validator else None,
                )

        # Exercise the same QSA rotary and arithmetic providers that the
        # full decoder links. Vulkan must lower them without global loads
        # or fused multiply-add, while native builds retain fused arithmetic.
        for case in shard_cases(("qwen4_arithmetic.actual",)):
            for backend, (target, targets, validator) in enumerate(configurations):
                compile_case(
                    root / f"{backend}-{case}",
                    case,
                    qwen4,
                    1,
                    target,
                    tools,
                    [arithmetic, rotary, targets],
                    validator,
                    ("llm.platform.separate_multiply_add=1",) if validator else (),
                    disassembler=disassembler if validator else None,
                )

        for case in shard_cases(("q1_decode_k2048_q17_kv9_active1_add0.actual",)):
            for backend, (target, targets, validator) in enumerate(configurations):
                merged = root / f"q1-source-{backend}.loombc"
                subprocess.run(
                    [
                        tools[0],
                        "--mode=merge",
                        "--to=bc",
                        f"--output={merged}",
                        *q1_sources,
                        targets,
                    ],
                    check=True,
                )
                for representation, fixture, providers in (
                    ("source", q1_sources[0], [*q1_sources[1:], targets]),
                    ("bytecode", merged, []),
                ):
                    compile_case(
                        root / f"q1-{backend}-{representation}",
                        case,
                        fixture,
                        2,
                        target,
                        tools,
                        providers,
                        validator,
                        configs=(
                            ("llm.platform.projection.q1_qkv_direct_load=1",)
                            if validator
                            else ()
                        ),
                        disassembler=disassembler if validator else None,
                    )


if __name__ == "__main__":
    main()
