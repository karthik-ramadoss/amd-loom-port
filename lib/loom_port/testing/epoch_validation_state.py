# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""File-backed state and byte-preserving capture utilities."""

import ast
import hashlib
import importlib.util
import math
import mmap
import os
from pathlib import Path
import struct

# Reuse the maintained bank runner's byte-preserving NPY/capture utilities.
helper_path = (
    Path(__file__).resolve().parents[2]
    / "architectures/qwen35/testing/run_block_validation.py"
)
spec = importlib.util.spec_from_file_location("epoch_capture_bytes", helper_path)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)


class MappedState:
    """File-backed byte state; slices and comparisons use bounded host memory.

    Mappings remain valid after unlink, allowing each completed capture file to
    be retired while a dependent invocation still owns its state. Small slices
    return bytes for existing scalar/guard assertions; large slices retain a view.
    """

    chunk = 1024 * 1024

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            value = self.data[key]
            return bytes(value) if len(value) <= self.chunk else MappedState(value)
        return self.data[key]

    def __eq__(self, other):
        if len(self) != len(other):
            return False
        return all(
            bytes(self.data[i : i + self.chunk]) == bytes(other[i : i + self.chunk])
            for i in range(0, len(self), self.chunk)
        )

    @classmethod
    def create(cls, path, length):
        with path.open("w+b") as file:
            file.truncate(length)
            data = mmap.mmap(file.fileno(), length)
        return cls(memoryview(data))

    @classmethod
    def load(cls, path):
        with path.open("rb") as file:
            assert file.read(8) == b"\x93NUMPY\x01\x00"
            length = int.from_bytes(file.read(2), "little")
            info = ast.literal_eval(file.read(length).decode())
            assert info["descr"] == "|i1" and not info["fortran_order"]
            data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        assert len(data) == 10 + length + info["shape"][0]
        return cls(memoryview(data)[10 + length :])

    def digest(self):
        digest = hashlib.sha256()
        for i in range(0, len(self), self.chunk):
            digest.update(self.data[i : i + self.chunk])
        return digest.hexdigest()

    def save(self, path):
        with path.open("wb") as file:
            file.write(h.npy_header(len(self)))
            zero = bytes(self.chunk)
            for i in range(0, len(self), self.chunk):
                block = bytes(self.data[i : i + self.chunk])
                if block == zero[: len(block)]:
                    file.seek(len(block), os.SEEK_CUR)
                else:
                    file.write(block)
            file.truncate()


def state_digest(state):
    return state.digest() if isinstance(state, MappedState) else h.digest(state)


def state_differences(actual, expected, storage):
    """Describe typed differences without defining an acceptance tolerance."""
    assert storage in ("f32", "f16") and len(actual) == len(expected)
    width = 4 if storage == "f32" else 2
    assert len(actual) % width == 0
    if storage == "f32":
        a, b = h.floats(actual), h.floats(expected)
    else:
        a = [x[0] for x in struct.iter_unpack("<e", actual)]
        b = [x[0] for x in struct.iter_unpack("<e", expected)]
    error = math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)))
    norm = math.sqrt(math.fsum(y * y for y in b))
    return {
        "storage": storage,
        "exact": actual == expected,
        "changed_values": sum(x != y for x, y in zip(a, b)),
        "total_values": len(a),
        "max_absolute_difference": max(abs(x - y) for x, y in zip(a, b)),
        "relative_l2_difference": error / norm if norm else None,
        "absolute_l2_difference": error,
        "reference_l2_norm": norm,
    }
