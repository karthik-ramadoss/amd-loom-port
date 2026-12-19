# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Publish and resolve standalone native tools with a checksum manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ENV = "LOOM_BENCH_TOOLS_DIR"
ASSETS = "loom-port.assets"
HRX_TOOLS = ("loom-link", "loom-compile", "loom-test", "loom-benchmark")
BINARIES = ("loom-port", "reflect_parameters", *HRX_TOOLS)
INSPECTOR = "loom-model-inspect"
ARTIFACTS = {
    "loom-port": "tools/loom-port/loom-port",
    ASSETS: "tools/loom-port/loom-port.assets",
    "reflect_parameters": "lib/loom_port/reflect_parameters",
    INSPECTOR: "tools/loom-model-inspect/loom-model-inspect",
    **{name: f"external/hrx+/loom/src/loom/tools/{name}/{name}" for name in HRX_TOOLS},
}
TARGETS = {
    "//:loom-port": "loom-port",
    "//tools/loom-port:loom-port": "loom-port",
    "//lib/loom_port:reflect_parameters": "reflect_parameters",
    "//:loom-model-inspect": INSPECTOR,
    "//tools/loom-model-inspect:loom-model-inspect": INSPECTOR,
    **{
        f"{repo}//loom/src/loom/tools/{name}{suffix}": name
        for name in HRX_TOOLS
        for repo in ("@@hrx+", "@hrx_system")
        for suffix in ("", f":{name}")
    },
}


def add_tools_dir(parser):
    parser.add_argument(
        "--tools-dir",
        type=Path,
        help=f"prebuilt native tool snapshot (default: ${ENV})",
    )


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def _hex(value, size):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{size}}}", value)


class SnapshotError(ValueError):
    """A requested tool snapshot is missing or invalid."""


class Snapshot:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        manifest = self.directory / "manifest.json"
        try:
            if manifest.is_symlink() or not manifest.is_file():
                raise ValueError("manifest must be a regular file")
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or type(data.get("schema_version")) is not int
            ):
                raise ValueError("missing schema version")
            if data["schema_version"] != 1:
                raise ValueError("unsupported schema version")
            for key in ("git_head", "hrx_pin"):
                if not _hex(data.get(key), 40):
                    raise ValueError(f"invalid {key}")
            flags = data.get("bazel_flags")
            if not isinstance(flags, list) or not all(
                isinstance(f, str) for f in flags
            ):
                raise ValueError("bazel_flags must be an array of strings")
            hashes = data.get("sha256")
            if (
                not isinstance(hashes, dict)
                or not set((*BINARIES, ASSETS)).issubset(hashes)
                or any(
                    name not in ARTIFACTS or not _hex(value, 64)
                    for name, value in hashes.items()
                )
            ):
                raise ValueError("invalid SHA-256 artifact inventory")
        except (OSError, ValueError) as error:
            raise SnapshotError(
                f"invalid tool snapshot manifest {manifest}: {error}"
            ) from error
        self._hashes = hashes
        self._verified = set()

    @classmethod
    def discover(cls, directory):
        selected = directory if directory is not None else os.getenv(ENV)
        return cls(selected) if selected else None

    def resolve(self, name):
        path = self._verify(name)
        if name == "loom-port":
            self._verify(ASSETS)
        return path

    def _verify(self, name):
        path = self.directory / name
        if name not in self._verified:
            if name not in self._hashes or path.is_symlink() or not path.is_file():
                raise SnapshotError(f"tool snapshot is missing {name}: {path}")
            if name != ASSETS and not os.access(path, os.X_OK):
                raise SnapshotError(f"snapshot binary is not executable: {path}")
            try:
                actual = digest(path)
            except OSError as error:
                raise SnapshotError(
                    f"cannot read snapshot artifact {path}: {error}"
                ) from error
            if actual != self._hashes[name]:
                raise SnapshotError(f"snapshot SHA-256 mismatch: {path}")
            self._verified.add(name)
        return path


def _source_identity(root):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("export the snapshot from a clean tracked source checkout")
    pin = re.search(
        r'git_override\(\s*module_name\s*=\s*"hrx"\s*,\s*commit\s*=\s*"([0-9a-f]{40})"',
        (root / "MODULE.bazel").read_text(encoding="utf-8"),
    )
    if not pin:
        raise ValueError("MODULE.bazel does not specify a pinned HRX git revision")
    return git("rev-parse", "HEAD"), pin[1]


def publish(root, bazel_bin, destination, flags):
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError(f"snapshot destination is a symlink: {destination}")
    root, bazel_bin, destination = (
        Path(path).resolve() for path in (root, bazel_bin, destination)
    )
    if any(
        destination == parent or parent in destination.parents
        for parent in (root, bazel_bin)
    ):
        raise ValueError(
            "snapshot directory must be outside the checkout and Bazel bin tree"
        )
    if destination.exists():
        raise ValueError(f"snapshot destination already exists: {destination}")
    if any(flag.startswith("--override_module=hrx=") for flag in flags) or any(
        option == "--override_module" and value.startswith("hrx=")
        for option, value in zip(flags, flags[1:])
    ):
        raise ValueError("snapshot provenance requires the published HRX pin")
    head, pin = _source_identity(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".prebuilt-", dir=destination.parent
    ) as tmp:
        stage = Path(tmp)
        hashes = {}
        for name, relative in ARTIFACTS.items():
            source = bazel_bin / relative
            if name == INSPECTOR and not source.exists():
                continue
            if not source.is_file():
                raise ValueError(f"missing built artifact {name}: {source}")
            if name != ASSETS and not os.access(source, os.X_OK):
                raise ValueError(f"built artifact is not executable: {source}")
            path = stage / name
            shutil.copyfile(source, path)
            path.chmod(0o444 if name == ASSETS else 0o555)
            hashes[name] = digest(path)
        manifest = stage / "manifest.json"
        manifest.write_text(
            json.dumps(
                dict(
                    schema_version=1,
                    git_head=head,
                    hrx_pin=pin,
                    bazel_flags=flags,
                    sha256=hashes,
                ),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        manifest.chmod(0o444)
        stage.chmod(0o555)
        try:
            stage.rename(destination)
        except OSError:
            stage.chmod(0o755)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="export-prebuilt-tools.sh",
        usage="%(prog)s BAZEL_BIN DESTINATION [-- BUILD_FLAGS ...]",
        description="Copy already-built tools into a new read-only snapshot.",
    )
    parser.add_argument("root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("bazel_bin", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("bazel_flags", nargs=argparse.REMAINDER, metavar="BUILD_FLAGS")
    opts = parser.parse_args(argv)
    try:
        publish(opts.root, opts.bazel_bin, opts.destination, opts.bazel_flags)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
