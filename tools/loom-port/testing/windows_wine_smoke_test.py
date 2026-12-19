#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Smoke-test the staged Windows CLIs and offline conversion under Wine."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from synthetic_llama_test import write_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converter", type=Path)
    parser.add_argument("inspector", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument(
        "--spirv", action="store_true", help="also export an offline SPIR-V package"
    )
    args = parser.parse_args()
    converter, inspector, assets = args.converter, args.inspector, args.assets
    wine = os.environ.get("WINE", "wine")
    wineserver = os.environ.get("WINESERVER", "wineserver")
    with tempfile.TemporaryDirectory(prefix="loom-port-wine-") as scratch:
        root = Path(scratch)
        bundle = root / "Windows tools"
        work = root / "separate working directory"
        bundle.mkdir()
        work.mkdir()
        for source in (converter, inspector, assets):
            shutil.copy2(source, bundle / source.name)
        gguf, tokenizer = work / "fixture model.gguf", work / "tokenizer.json"
        write_fixture(gguf, tokenizer)
        environment = {
            **os.environ,
            "WINEARCH": "win64",
            "WINEPREFIX": str(root / "prefix"),
            "WINEDLLOVERRIDES": "mscoree,mshtml=",
        }
        for variable in ("RUNFILES_DIR", "RUNFILES_MANIFEST_FILE", "TEST_SRCDIR"):
            environment.pop(variable, None)

        def run(*args, capture=False):
            print(*args, flush=True)
            result = subprocess.run(
                args,
                cwd=work,
                env=environment,
                timeout=120,
                text=True,
                stdout=subprocess.PIPE if capture else None,
            )
            if capture and result.returncode:
                print(result.stdout, end="")
            result.check_returncode()
            return result.stdout

        def windows_path(path):
            return run(wine, "winepath.exe", "-w", str(path), capture=True).strip()

        try:
            run(wine, "--version")
            run(wine, "wineboot.exe", "--init")
            report = run(
                wine,
                bundle / inspector.name,
                f"--gguf={windows_path(gguf)}",
                capture=True,
            )
            print(report, end="")
            if "llama" not in report or "token_embd.weight" not in report:
                raise RuntimeError("Inspector did not report the synthetic Llama model")

            packages = [
                (
                    "explicit tokenizer",
                    "amdgpu:gfx11-generic",
                    [f"--tokenizer={windows_path(tokenizer)}"],
                ),
                ("reconstructed tokenizer", "amdgpu:gfx11-generic", []),
            ]
            if args.spirv:
                # The full profile selects offline export without device discovery.
                packages.append(("portable SPIR-V", "spirv:vulkan1.3", []))
            for name, platform, tokenizer_args in packages:
                package = work / name
                run(
                    wine,
                    bundle / converter.name,
                    f"--gguf={windows_path(gguf)}",
                    f"--output-dir={windows_path(package)}",
                    *tokenizer_args,
                    "--format=bc",
                    f"--platform={platform}",
                    "--prefill-capacity=8",
                    "--context-capacity=64",
                )
                definition = json.loads(
                    (package / "model.json").read_text(encoding="utf-8")
                )["definition"]
                if definition["sources"] != ["model.loombc"]:
                    raise RuntimeError(
                        f"Unexpected package source: {definition['sources']}"
                    )
                for product in (
                    "model.loombc",
                    "prepare.loom",
                    "control.loom",
                    "weights.loom",
                ):
                    if (package / product).stat().st_size == 0:
                        raise RuntimeError(f"Empty package product: {product}")
                weights = run(
                    wine, "winepath.exe", "-u", definition["weights"], capture=True
                )
                if not Path(weights.strip()).samefile(gguf):
                    raise RuntimeError(
                        "Package weights do not point to the synthetic GGUF"
                    )
                if definition["tokenizer"] != "tokenizer.json":
                    raise RuntimeError(
                        "Package tokenizer does not use its relative path"
                    )
                exported_tokenizer = package / definition["tokenizer"]
                if tokenizer_args:
                    if exported_tokenizer.read_bytes() != tokenizer.read_bytes():
                        raise RuntimeError("Package changed the explicit tokenizer")
                else:
                    data = json.loads(exported_tokenizer.read_text(encoding="utf-8"))
                    if data["model"]["merges"] != [["a", "b"]]:
                        raise RuntimeError("Package did not reconstruct the GGUF merge")
                    if set(data["post_processor"]["special_tokens"]) != {"<s>", "</s>"}:
                        raise RuntimeError(
                            "Package did not reconstruct the GGUF framing"
                        )
            print(
                "Windows inspection and bytecode export passed under Wine"
                + (" (including portable SPIR-V)" if args.spirv else ""),
                flush=True,
            )
        finally:
            # This prefix belongs to the smoke test. Finish Wine before removing it.
            if (root / "prefix").exists():
                subprocess.run(
                    [wineserver, "-k"], env=environment, timeout=15, check=False
                )
                subprocess.run(
                    [wineserver, "-w"], env=environment, timeout=15, check=False
                )


if __name__ == "__main__":
    main()
