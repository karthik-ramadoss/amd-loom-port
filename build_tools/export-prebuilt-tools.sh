#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${LOOM_PORT_TEST_PYTHON:-python3}
exec "$python" "$root/tools/bench/prebuilt_tools.py" "$root" "$@"
