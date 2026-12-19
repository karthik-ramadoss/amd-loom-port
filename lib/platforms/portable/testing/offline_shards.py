# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Partition stable offline case lists using the Bazel test protocol."""

from itertools import islice
import os
from pathlib import Path


def shard_cases(cases):
    """Yield this shard's cases, or every case in a standalone run."""
    count = int(os.environ.get("TEST_TOTAL_SHARDS", "1"))
    index = int(os.environ.get("TEST_SHARD_INDEX", "0"))
    if not 0 <= index < count:
        raise ValueError(f"Invalid Bazel test shard {index} of {count}")

    if status := os.environ.get("TEST_SHARD_STATUS_FILE"):
        Path(status).touch()
    return islice(cases, index, None, count)
