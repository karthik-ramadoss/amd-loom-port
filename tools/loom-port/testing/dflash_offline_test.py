# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Export real DFlash entry points and offline-compile every captured request."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

from dflash_fixture import draft, muse_target, target

ROOTS = ("target", "warm", "propose", "verify", "continue")
SPIRV = "spirv:vulkan1.3+bda+subgroup32+reductions+hal"


def run(*args, env=None):
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise RuntimeError(
            f"{' '.join(map(str, args))} exited {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result.stdout


def compile_export(
    converter,
    reflector,
    compiler,
    linker,
    tools,
    directory,
    model,
    sidecar,
    platform,
    backend,
    check_gdn_source=False,
):
    spirv = backend == SPIRV
    directory.mkdir()
    module = directory / "dflash.loombc"
    run(
        converter,
        model,
        f"--dflash={sidecar}",
        f"--platform={platform}",
        "--prefill-capacity=32" if model.stem == "muse" else "--prefill-capacity=128",
        "--context-capacity=512",
        f"--output={module}",
    )
    if spirv:
        source = directory / "dflash.loom"
        run(linker, module, "--mode=merge", "--to=text", f"--output={source}")
        if "amdgpu." in source.read_text(encoding="utf-8"):
            raise RuntimeError("SPIR-V DFlash export retains AMDGPU dialect operations")

    gdn_exports = {
        "qwen38_gdn_capture_spans",
        "qwen38_gdn_recurrent_verify_spans",
        "qwen38_gdn_recurrent_commit_spans",
    }
    seen_gdn_exports = set()
    for root in ROOTS:
        requests = directory / root
        requests.mkdir()
        run(
            reflector,
            f"@loom_port.dflash.{root}",
            module,
            env={
                **os.environ,
                "PARAMETER_TARGET": backend,
                "PARAMETER_KERNEL_REQUESTS": str(requests),
            },
        )
        artifacts = sorted(requests.glob("*.loombc"))
        if not artifacts:
            raise RuntimeError(f"{backend} {root}: materialized no dispatches")
        kernels = []
        for request in artifacts:
            output = request.with_suffix(".spv" if spirv else ".elf")
            flags = ["--format=spirv"] if spirv else []
            run(compiler, f"--target={backend}", *flags, request, f"--output={output}")
            if root in ("target", "propose", "verify") or (
                check_gdn_source and root == "continue"
            ):
                text = request.with_suffix(".loom")
                run(linker, request, "--mode=merge", "--to=text", f"--output={text}")
                source = text.read_text(encoding="utf-8")
                kernels.append(source)
                if check_gdn_source:
                    present = {
                        name for name in gdn_exports if f'export("{name}")' in source
                    }
                    if present:
                        run(
                            compiler,
                            f"--target={backend}",
                            *flags,
                            text,
                            f"--output={output.with_suffix('.source.elf')}",
                        )
                        seen_gdn_exports.update(present)
            if spirv:
                validator, disassembler = tools
                run(validator, "--target-env", "vulkan1.3", output)
                assembly = run(disassembler, output)
                if any(op in assembly for op in ("OpFmaKHR", "SPV_KHR_bfloat16")):
                    raise RuntimeError(f"{backend} {root}: unexpected SPIR-V operation")
        lowered = "\n".join(kernels)
        if model.stem == "muse" and root in ("target", "verify"):
            if (
                "@qwen38_dflash_capture_feature" not in lowered
                or "gdn_commit" in lowered
            ):
                raise RuntimeError(f"{backend} {root}: wrong Muse capture or replay")
        if root == "propose":
            chain = "@qwen38_dflash_select(" in lowered
            convolution = "@qwen38_dflash_convolve_prepare(" in lowered
            selector = sidecar.stem not in ("draft", "draft-bf16")
            compact = sidecar.stem == "draft2-compact"
            compact_publisher = "@loom_port.dflash.publish_compacted(" in lowered
            full_publisher = "@qwen38_dflash_proposal_publish(" in lowered
            if compact_publisher != compact or full_publisher == compact:
                raise RuntimeError(
                    f"{backend}: wrong verifier publication for {sidecar.stem}"
                )
            if chain != selector or convolution != selector:
                raise RuntimeError(
                    f"{backend}: wrong selector or convolution path for {sidecar.stem}"
                )
        if root == "verify":
            expected = (
                ("qwen38_output_normalize_spans", "ggml_quantize_q8_1_x4_f32")
                if spirv
                else ("loom_port.qwen.verify_pack",)
            )
            if not all(name in lowered for name in expected):
                raise RuntimeError(
                    f"{backend}: verifier did not use its expected pack provider"
                )
        print(
            f"{backend} {sidecar.stem} {root}: {len(artifacts)} kernel requests",
            flush=True,
        )
    if check_gdn_source and seen_gdn_exports != gdn_exports:
        raise RuntimeError(
            f"Missing compact GDN kernels: {gdn_exports - seen_gdn_exports}"
        )


def main():
    converter, reflector, compiler, linker, *spirv_tools = map(Path, sys.argv[1:])
    entries = [
        ("amdgpu:gfx1100", "amdgpu:gfx1100"),
        ("amdgpu:gfx1151", "amdgpu:gfx1151"),
    ]
    if spirv_tools:
        entries.append(("spirv:vulkan1.3", SPIRV))
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        directory = Path(scratch)
        model = directory / "target.gguf"
        target(model)
        compact_gdn_model = directory / "target-32-value-heads.gguf"
        target(compact_gdn_model, value_heads=32)
        for selector, floor in ((True, 1001), (False, 250)):
            invalid = directory / f"draft-invalid-{floor}.gguf"
            draft(invalid, selector=selector, confidence_floor_milli=floor)
            try:
                run(
                    converter,
                    model,
                    f"--dflash={invalid}",
                    "--platform=amdgpu:gfx1151",
                    f"--output={directory / 'invalid.loombc'}",
                )
            except RuntimeError as error:
                if "DFlash confidence_floor_milli requires DFlash2" not in str(error):
                    raise
            else:
                raise RuntimeError(
                    f"Invalid DFlash confidence floor {floor} was accepted"
                )
        muse = directory / "muse.gguf"
        muse_target(muse)
        trained_shape = directory / "muse-draft2.gguf"
        draft(
            trained_shape,
            block_size=16,
            embedding_length=6656,
            target_layers=[0, 1, 2, 3, 4],
            conv_kernel_size=2,
            conv_group_size=16,
            logit_scale=0.1961161345243454,
            final_logit_softcapping=20.0,
        )
        platform = "amdgpu:gfx1151"
        compile_export(
            converter,
            reflector,
            compiler,
            linker,
            (),
            directory / "muse-gfx1151",
            muse,
            trained_shape,
            platform,
            platform,
        )
        for variant, selector, floor in (
            ("draft", False, None),
            ("draft-bf16", False, None),
            ("draft2", True, None),
            ("draft2-bf16-projections", True, None),
            ("draft2-compact", True, 250),
        ):
            sidecar = directory / f"{variant}.gguf"
            draft(
                sidecar,
                selector=selector,
                confidence_floor_milli=floor,
                projection_type=30 if "bf16" in variant else 8,
            )
            for platform, backend in entries:
                compile_export(
                    converter,
                    reflector,
                    compiler,
                    linker,
                    spirv_tools,
                    directory / f"{variant}-{platform.replace(':', '-')}",
                    compact_gdn_model if variant == "draft" else model,
                    sidecar,
                    platform,
                    backend,
                    check_gdn_source=variant == "draft" and backend == "amdgpu:gfx1151",
                )


if __name__ == "__main__":
    main()
