# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Strictly link portable commands and offline-compile every GPU dispatch."""

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from lib.platforms.portable.testing.offline_shards import shard_cases


def check_target(tools, entries, target, targets, spirv):
    linker, compiler, reflector, validator, disassembler = tools
    target_flags = [f"--target={target}"] if target else []
    label = target or "authored cooperative SPIR-V target"
    env = os.environ.copy()
    if target:
        env["PARAMETER_TARGET"] = target
    else:
        env.pop("PARAMETER_TARGET", None)
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        for name, inputs in shard_cases(entries.items()):
            directory = Path(scratch) / name
            directory.mkdir()
            linked = directory / "linked.loombc"
            override = []
            if name in (
                "portable.reference_llama_prefill",
                "portable.reference_llama_decode",
            ):
                # GGUF omits head_count_kv for this MHA model.
                override = [
                    "--config=loom_port.model.head_size=48",
                    "--config=loom_port.model.query_heads=6",
                    "--config=loom_port.model.kv_heads=6",
                    "--config=loom_port.model.attention_scale=0.1443375673",
                ]
            subprocess.run(
                [
                    linker,
                    "--mode=link",
                    "--to=bc",
                    *target_flags,
                    f"--root=@{name}",
                    "--require-resolved-config",
                    f"--output={linked}",
                    *override,
                    *inputs,
                    targets,
                ],
                check=True,
            )
            subprocess.run(
                [reflector, f"@{name}", str(linked)],
                env={
                    **env,
                    "PARAMETER_KERNEL_REQUESTS": str(directory),
                },
                check=True,
            )
            requests = list(directory.glob("[0-9]*.loombc"))
            expected_count = (
                2
                if name in ("portable.decode_h512_split", "portable.fast.h48.p1.kv193")
                else 1
            )
            if name.endswith("_gate1"):
                expected_count = 2
            elif name.startswith("portable.variant.softplus."):
                expected_count = 3 if ".p1." in name else 2
            elif (
                name.startswith("portable.variant.")
                and ".p1." in name
                and name != "portable.variant.sink.p1.kv512"
            ):
                expected_count = 2
            elif name.startswith("portable_mla_prefill_"):
                expected_count = 2
            elif name.startswith("portable_mla_decode_"):
                expected_count = 2 if name.endswith("_64.actual") else 4
            elif name == "portable_combined_prefill.actual":
                expected_count = 4
            elif name.startswith("portable_combined_decode_"):
                expected_count = (
                    4 if name.endswith(("_64.actual", "_wider_rank.actual")) else 6
                )
            if len(requests) != expected_count:
                raise RuntimeError(
                    f"{label} {name}: expected {expected_count} dispatches, got {requests}"
                )
            has_mma = False
            for request in requests:
                artifact = directory / ("kernel.spv" if spirv else "kernel.elf")
                args = [
                    compiler,
                    *target_flags,
                    str(request),
                    f"--output={artifact}",
                ]
                if spirv:
                    args.append("--format=spirv")
                    if (
                        not target
                        and name.startswith("portable.variant.softplus.")
                        and request.name == "1.loombc"
                    ):
                        # The separate gate has no authored target. Keep the
                        # attention request on its cooperative target.
                        args.append(
                            "--target=spirv:vulkan1.3+bda+subgroup32+reductions+hal"
                        )
                subprocess.run(args, check=True)
                if spirv:
                    subprocess.run(
                        [validator, "--target-env", "vulkan1.3", str(artifact)],
                        check=True,
                    )
                    assembly = subprocess.check_output(
                        [disassembler, artifact], text=True
                    )
                    has_mma |= "OpCooperativeMatrixMulAddKHR" in assembly
                    if "OpFmaKHR" in assembly or "SPV_KHR_bfloat16" in assembly:
                        raise RuntimeError(
                            f"{label} {name}: forbidden SPIR-V instruction or capability"
                        )
            if not target and not has_mma:
                raise RuntimeError(
                    f"{label} {name}: cooperative implementation was not selected"
                )
            print(f"{label} {name}: strict link and offline compile passed", flush=True)


def main():
    (
        linker,
        compiler,
        reflector,
        validator,
        disassembler,
        fixture,
        amd,
        spv,
        provider,
        ordinary_fixture,
        ordinary_provider,
        fast_fixture,
        variants_fixture,
        mma_provider,
        latent_prefill,
        latent_decode,
        latent_provider,
        combined_fixture,
        combined_provider,
        *shared,
    ) = sys.argv[1:]
    tools = linker, compiler, reflector, validator, disassembler
    shared = [provider, *shlex.split(" ".join(shared))]
    names = [
        f"portable.{phase}_h{width}"
        for width in (48, 64, 128, 256, 512)
        for phase in ("prefill", "decode")
    ]
    names += [
        "portable.prefill_h96_gate1",
        "portable.prefill_h128_gate1",
        "portable.decode_h192_gate1",
        "portable.decode_h96_gate2",
        "portable.prefill_h192_gate2",
        "portable.decode_h512_split",
        "portable.rope_neox",
        "portable.rope_adjacent",
        "portable.qwen_prefill",
        "portable.qwen_decode",
    ]
    names += [
        f"portable.reference_{family}_{phase}"
        for family in ("llama", "gemma", "qwen3")
        for phase in ("prefill", "decode")
    ]
    names += [
        f"portable.reference_{family}_rope" for family in ("llama", "gemma", "qwen35")
    ]
    entries = dict.fromkeys(names, [fixture, *shared])
    entries["portable.rope_ordinary"] = [ordinary_fixture, ordinary_provider, *shared]
    entries["portable.fast.h64.p16.kv33"] = [fast_fixture, *shared]
    mma = {"portable.fast.h64.p16.kv33": [fast_fixture, mma_provider, *shared]}
    entries["portable.fast.h48.p1.kv193"] = [fast_fixture, *shared]
    mma["portable.fast.h48.p16.kv33"] = [fast_fixture, mma_provider, *shared]
    for mode in ("sink", "window", "softcap", "gate", "prepared_gate", "softplus"):
        decode = f"portable.variant.{mode}.p1.kv512"
        prefill = f"portable.variant.{mode}.p16.kv64"
        entries[decode] = [variants_fixture, *shared]
        entries[prefill] = [variants_fixture, *shared]
        mma[prefill] = [variants_fixture, mma_provider, *shared]
    entries["portable.variant.sink.p1.kv2048"] = [variants_fixture, *shared]
    entries.update(
        (f"portable_mla_decode_{visible}.actual", [latent_decode, latent_provider])
        for visible in (64, 512, 2048, 8192)
    )
    mma.update(
        (
            f"portable_mla_prefill_{width}.actual",
            [latent_prefill, latent_provider, mma_provider],
        )
        for width in (64, 128, 576)
    )
    entries.update(
        (
            f"portable_combined_decode_{context}.actual",
            [combined_fixture, combined_provider],
        )
        for context in (64, 512, 2048)
    )
    entries["portable_combined_prefill.actual"] = [combined_fixture, combined_provider]
    entries["portable_combined_decode_wider_rank.actual"] = [
        combined_fixture,
        combined_provider,
    ]
    check_target(tools, entries, "amdgpu:gfx1151", amd, False)
    check_target(tools, mma, "amdgpu:gfx1151", amd, False)
    check_target(
        tools, entries, "spirv:vulkan1.3+bda+subgroup32+reductions+hal", spv, True
    )
    # HRX's pinned feature bits cover Vulkan shaders, physical storage,
    # Float16/64, Int8/16, 8/16-bit buffers, cooperative matrix, Int64, subgroup
    # arithmetic, and explicit 16-bit workgroup storage. Live Vulkan
    # supplies this contract from the device instead.
    bits = sum(1 << i for i in (1, 2, 3, 4, 5, 6, 7, 8, 11, 15, 31, 42, 61, 63)) - 2**64
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        cooperative = Path(scratch) / "cooperative.loom"
        cooperative.write_text(
            Path(spv)
            .read_text()
            .replace(
                "subgroup_size = 32}",
                f"subgroup_size = 32, contract_feature_bits = {bits}}}",
            )
        )
        check_target(tools, mma, None, str(cooperative), True)


if __name__ == "__main__":
    main()
