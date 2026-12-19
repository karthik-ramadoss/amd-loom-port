# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
import subprocess
import sys


def main():
    runner, fixture = sys.argv[1:]
    result = subprocess.run(
        [
            runner,
            fixture,
            "--device=amdgpu://0",
            "--target=amdgpu:gfx1151",
            "--sanitizer=access",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    print(result.stdout, end="")
    result.check_returncode()
    summary = json.loads(result.stdout)
    if (
        summary["scenario_count"] != 98
        or summary["trial_count"] != 98
        or summary["failed_trial_count"]
        or summary["skipped_scenario_count"]
    ):
        raise RuntimeError("expected all 98 portable projection scenarios to pass")


if __name__ == "__main__":
    main()
