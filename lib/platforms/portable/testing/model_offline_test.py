# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Qualify full decoder roots using native offline tools."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from lib.platforms.portable.testing.offline_shards import shard_cases


def run_checked(command, **kwargs):
    result = subprocess.run(command, stderr=subprocess.PIPE, text=True, **kwargs)
    if result.returncode:
        raise subprocess.CalledProcessError(
            result.returncode, command, stderr=result.stderr
        )
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)


def check_root(
    tools,
    directory,
    target,
    root,
    inputs,
    binding,
    spirv,
    expected_count=None,
    materialized=None,
    *,
    execution_units=None,
):
    linker, compiler, reflector, validator, disassembler = tools
    directory.mkdir()
    linked = materialized or (directory / "linked.loombc")
    if materialized is None:
        run_checked(
            [
                linker,
                "--mode=link",
                "--to=bc",
                f"--target={target}",
                f"--root=@{root}",
                "--require-resolved-config",
                *(f"--config={key}=1" for key in binding.split(",") if key),
                f"--output={linked}",
                *inputs,
            ],
        )
    compile_root(
        compiler,
        reflector,
        validator,
        disassembler,
        directory,
        target,
        root,
        linked,
        spirv,
        expected_count,
        compiled=set() if target == "amdgpu:gfx1201" else None,
        execution_units=execution_units,
    )


def compile_root(
    compiler,
    reflector,
    validator,
    disassembler,
    directory,
    target,
    root,
    linked,
    spirv,
    expected_count=None,
    compiled=None,
    execution_units=None,
):
    capture_env = {
        **os.environ,
        "PARAMETER_TARGET": target,
        "PARAMETER_KERNEL_REQUESTS": str(directory),
    }
    capture_env.pop("PARAMETER_EXECUTION_UNITS", None)
    if execution_units is not None:
        capture_env["PARAMETER_EXECUTION_UNITS"] = str(execution_units)
    run_checked(
        [reflector, f"@{root}", linked],
        env=capture_env,
        stdout=subprocess.DEVNULL,
    )
    requests = sorted(directory.glob("[0-9]*.loombc"))
    if not requests:
        raise RuntimeError(f"{root} on {target} materialized no kernel requests")
    if expected_count is not None and len(requests) != expected_count:
        raise RuntimeError(
            f"{root} on {target}: expected {expected_count} dispatches, got {len(requests)}"
        )
    # Refined properties such as execution-unit count live in the capsule.
    compiler_target = [] if execution_units is not None else [f"--target={target}"]
    unique = 0
    for request in requests:
        if compiled is not None:
            digest = hashlib.sha256(request.read_bytes()).digest()
            if digest in compiled:
                continue
        artifact = directory / ("kernel.spv" if spirv else "kernel.elf")
        run_checked(
            [
                compiler,
                *compiler_target,
                *(["--format=spirv"] if spirv else []),
                request,
                f"--output={artifact}",
            ],
        )
        if spirv:
            run_checked([validator, "--target-env", "vulkan1.3", artifact])
            assembly = subprocess.check_output([disassembler, artifact], text=True)
            for forbidden in ("OpFmaKHR", "SPV_KHR_bfloat16"):
                if forbidden in assembly:
                    raise RuntimeError(f"{root}: unexpected {forbidden}")

        elf_machine = {"amdgpu:gfx1100": 0x41, "amdgpu:gfx1201": 0x4E}.get(target)
        if elf_machine is not None:
            with artifact.open("rb") as stream:
                header = stream.read(64)
            # ELF64 LE, EM_AMDGPU, and the target machine flag.
            if (
                header[:6] != b"\x7fELF\x02\x01"
                or int.from_bytes(header[18:20], "little") != 224
                or (int.from_bytes(header[48:52], "little") & 0xFF) != elf_machine
            ):
                raise RuntimeError(
                    f"{root} request {request.name}: expected {target} ELF"
                )
        unique += 1
        if compiled is not None:
            compiled.add(digest)
    print(
        f"{target} {root}: {len(requests)} materialized, {unique} compiled",
        flush=True,
    )


def check_mma_route(linker, reflector, directory, target, inputs, binding, family):
    opaque = "llm.platform.projection.opaque_mma"
    gated_mma = "llm.platform.projection.fused_gated_mma"
    defaults = [key for key in binding.split(",") if key not in (opaque, gated_mma)]
    dispatch_counts = {}
    for phase, cooperative, fused in (
        ("", False, False),
        ("", True, False),
        ("", True, True),
        ("_decode", True, False),
        ("_decode", True, True),
    ):
        if fused and not target.startswith("spirv:"):
            continue
        root = f"generated.{family}{phase}_epoch"
        run = directory / f"{target}-{family}-mma-plan-{phase}-{cooperative}-{fused}"
        run.mkdir()
        linked = run / "linked.loombc"
        subprocess.run(
            [
                linker,
                "--mode=link",
                "--to=bc",
                f"--target={target}",
                f"--root=@{root}",
                "--require-resolved-config",
                *(f"--config={key}=1" for key in defaults),
                f"--config={opaque}={int(cooperative)}",
                f"--config={gated_mma}={int(fused)}",
                f"--output={linked}",
                *inputs,
            ],
            check=True,
        )
        reflection = subprocess.run(
            [reflector, f"@{root}", linked],
            env={
                **os.environ,
                "PARAMETER_TARGET": target,
                "PARAMETER_KERNEL_REQUESTS": str(run),
            },
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        dispatches = re.search(
            r"(?m)^COMMANDS total=\d+ dispatches=(\d+)$", reflection.stderr
        )
        if not dispatches:
            raise RuntimeError(f"{root}: missing dispatch inventory")
        dispatch_count = int(dispatches[1])
        requests = sorted(run.glob("[0-9]*.loombc"))
        if not requests:
            raise RuntimeError(f"{root}: no materialized requests")
        kernels = [
            subprocess.check_output(
                [linker, "--mode=merge", "--to=text", "--output=-", request],
                text=True,
            )
            for request in requests
        ]
        tiled = any("@llm.portable.mma.macro64(" in kernel for kernel in kernels)
        if family == "qwen3" and tiled != (cooperative and not phase):
            raise RuntimeError(f"{root}: unexpected cooperative prefill route")
        gated = sum(
            any(f"@llm.portable.mma.gate_up{tile}(" in kernel for tile in (32, 64))
            for kernel in kernels
        )
        if bool(gated) != (fused and not phase):
            raise RuntimeError(f"{root}: unexpected fused gate/up route")
        if cooperative and not fused:
            dispatch_counts[phase] = dispatch_count
        if fused:
            layer_count = re.search(
                r"config.def @loom_port.model.layer_count = (\d+) : index",
                Path(inputs[0]).read_text(encoding="utf-8"),
            )
            if not layer_count:
                raise RuntimeError(f"{root}: missing fixture layer count")
            removed = 0 if phase else 2 * int(layer_count[1])
            if dispatch_count + removed != dispatch_counts[phase]:
                raise RuntimeError(
                    f"{root}: {dispatch_counts[phase]} to {dispatch_count} dispatches, expected removal of {removed}"
                )
            print(
                f"{root}: {dispatch_counts[phase]} to {dispatch_count} dispatches",
                flush=True,
            )


def check_gfx1100(compiler, reflector, facts, family):
    target = "amdgpu:gfx1100"
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        directory = Path(scratch)
        linked = directory / "linked.loombc"
        roots = subprocess.check_output([facts, family, target, linked], text=True)
        prefill, decode = roots.split()
        compiled = set()
        for root in (prefill, decode):
            requests = directory / root
            requests.mkdir()
            compile_root(
                compiler,
                reflector,
                None,
                None,
                requests,
                target,
                root,
                linked,
                spirv=False,
                compiled=compiled,
            )


def main():
    (
        linker,
        compiler,
        reflector,
        facts,
        validator,
        disassembler,
        portable,
        amd,
        vulkan,
        recurrent,
        llama,
        gemma3,
        qwen3,
        qwen35,
        llama_fused,
        gemma3_fused,
        qwen35_fused,
        rdna4_targets,
        rdna4_wmma,
    ) = sys.argv[1:]
    models = {"llama": llama, "gemma3": gemma3, "qwen3": qwen3, "qwen35": qwen35}
    fused = {"llama": llama_fused, "gemma3": gemma3_fused, "qwen35": qwen35_fused}
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        directory = Path(scratch)
        backends = (
            ("amdgpu", "amdgpu:gfx1151", amd),
            ("amdgpu:gfx1201", "amdgpu:gfx1201", rdna4_targets),
            ("spirv", "spirv:vulkan1.3+bda+subgroup32+reductions+hal", vulkan),
        )
        cases = (
            (family, model, backend, target, declarations)
            for backend, target, declarations in backends
            for family, model in models.items()
        )
        for family, model, backend, target, declarations in shard_cases(cases):
            recipe = subprocess.check_output([facts, family, backend], text=True)
            bundle, binding, configuration = recipe.split("\n", 2)
            if bundle != portable:
                raise RuntimeError(f"expected {portable}, recipe chose {bundle}")
            original_configuration = configuration
            config = directory / "numeric.loom"
            if family == "qwen35" and backend != "amdgpu:gfx1201":
                # Keep both hybrid tables while measuring the GDN layer alone.
                setting = "config.def @loom_port.model.layer_count = 4 : index"
                if setting not in configuration:
                    raise RuntimeError("Missing Qwen hybrid layer count")
                configuration = configuration.replace(
                    setting, setting.replace("= 4", "= 1")
                )
            config.write_text(configuration, encoding="utf-8")
            providers = [recurrent] if family == "qwen35" else []
            if backend == "amdgpu:gfx1201":
                providers.append(rdna4_wmma)
            if (backend == "spirv" and family in ("gemma3", "qwen3")) or (
                backend == "amdgpu:gfx1201" and family == "qwen3"
            ):
                check_mma_route(
                    linker,
                    reflector,
                    directory,
                    target,
                    [config, model, portable, declarations, *providers],
                    binding,
                    family,
                )
            materialized = None
            if backend == "amdgpu:gfx1201":
                materialized = directory / f"gfx1201-{family}.loombc"
                roots = subprocess.check_output(
                    [facts, family, backend, materialized], text=True
                ).split()
                if len(roots) != 2:
                    raise RuntimeError(f"{family}: expected prefill and decode roots")
            for phase in ("", "_decode"):
                prefix = "qwen" if family == "qwen35" else family
                root = f"generated.{prefix}{phase}_epoch"
                check_root(
                    (linker, compiler, reflector, validator, disassembler),
                    directory / f"{backend}-{root}",
                    target,
                    root,
                    [config, model, portable, declarations, *providers],
                    binding,
                    backend == "spirv",
                    materialized=materialized,
                )
            if family in fused and backend != "amdgpu:gfx1201":
                fixture = Path(fused[family])
                fixture_source = fixture.read_text(encoding="utf-8")
                overrides = set(
                    re.findall(r"^config.def (@[^ ]+)", fixture_source, re.M)
                )
                config.write_text(
                    "\n".join(
                        line
                        for line in original_configuration.splitlines()
                        if not any(
                            line.startswith(f"config.def {key} ") for key in overrides
                        )
                    ),
                    encoding="utf-8",
                )
                for root in re.findall(
                    r"^command.def public @([^\(]+)", fixture_source, re.M
                ):
                    check_root(
                        (linker, compiler, reflector, validator, disassembler),
                        directory / f"{backend}-{root}",
                        target,
                        root,
                        [
                            config,
                            fixture,
                            model,
                            portable,
                            declarations,
                            *providers,
                        ],
                        binding,
                        backend == "spirv",
                        expected_count=1,
                    )


if __name__ == "__main__":
    if sys.argv[1] == "--gfx1100":
        check_gfx1100(*sys.argv[2:])
    else:
        main()
