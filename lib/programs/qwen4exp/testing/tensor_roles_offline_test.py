# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Strict-link both tensor-role fixture forms and compile the F16 router."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    compiler, reflect, *modules = sys.argv[1:]
    target = "amdgpu:gfx1151"
    root = "@shared_router_tag1_rows1.actual"
    for module in modules:
        with tempfile.TemporaryDirectory() as scratch:
            subprocess.run(
                [reflect, root, module],
                env={
                    **os.environ,
                    "PARAMETER_TARGET": target,
                    "PARAMETER_KERNEL_REQUESTS": scratch,
                },
                check=True,
            )
            (request,) = Path(scratch).glob("[0-9]*.loombc")
            output = Path(scratch) / "router.elf"
            subprocess.run(
                [compiler, request, f"--target={target}", f"--output={output}"],
                check=True,
            )
            assert output.stat().st_size > 0, module


if __name__ == "__main__":
    main()
