# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.bench.prebuilt_tools import ARTIFACTS, ASSETS, Snapshot, publish


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        self.bazel_bin = self.root / "bazel-bin"
        self.destination = self.root / "snapshots" / "baseline"
        self.pin = "1" * 40
        for name, relative in ARTIFACTS.items():
            path = self.bazel_bin / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name, encoding="utf-8")
            path.chmod(0o644 if name == ASSETS else 0o755)

    def test_shell_exports_standalone_read_only_tools_and_provenance(self):
        repo = Path(__file__).absolute().parents[2]
        for name in (
            "build_tools/export-prebuilt-tools.sh",
            "tools/bench/prebuilt_tools.py",
        ):
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / name, target)
        (self.source / "MODULE.bazel").write_text(
            f'git_override(module_name = "hrx", commit = "{self.pin}")\n',
            encoding="utf-8",
        )

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(self.source), *args], text=True
            ).strip()

        git("init", "-q", "--template=")
        git("add", ".")
        git(
            "-c",
            "user.name=Snapshot Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-qm",
            "Fixture source",
        )
        flags = ["-c", "opt", "--features=-thin_lto", "--define=example=with spaces"]
        command = [
            "bash",
            str(self.source / "build_tools/export-prebuilt-tools.sh"),
            str(self.bazel_bin),
            str(self.destination),
            "--",
            *flags,
        ]
        subprocess.run(command, check=True)
        manifest = json.loads((self.destination / "manifest.json").read_text())
        self.assertEqual(manifest["git_head"], git("rev-parse", "HEAD"))
        self.assertEqual(manifest["hrx_pin"], self.pin)
        self.assertEqual(manifest["bazel_flags"], flags)
        self.assertEqual(self.destination.stat().st_mode & 0o777, 0o555)
        self.assertEqual(
            (self.destination / "manifest.json").stat().st_mode & 0o777, 0o444
        )
        shutil.rmtree(self.bazel_bin)
        with patch.dict(os.environ, LOOM_BENCH_TOOLS_DIR=str(self.destination)):
            snapshot = Snapshot.discover(None)
            with self.assertRaisesRegex(ValueError, "invalid tool snapshot manifest"):
                Snapshot.discover(self.root / "explicit-missing")
        for name in ARTIFACTS:
            with self.subTest(name=name):
                path = snapshot.resolve(name)
                self.assertEqual(path.read_text(), name)
                self.assertFalse(path.is_symlink())
                self.assertEqual(
                    path.stat().st_mode & 0o777, 0o444 if name == ASSETS else 0o555
                )
        self.assertIn(
            "already exists",
            subprocess.run(command, capture_output=True, text=True).stderr,
        )

    def test_missing_input_does_not_publish_partial_snapshot(self):
        missing = self.bazel_bin / ARTIFACTS["loom-link"]
        missing.unlink()
        with patch(
            "tools.bench.prebuilt_tools._source_identity",
            return_value=("2" * 40, self.pin),
        ):
            with self.assertRaisesRegex(ValueError, "missing built artifact loom-link"):
                publish(self.source, self.bazel_bin, self.destination, [])
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_manifest_and_artifact_failures(self):
        with patch(
            "tools.bench.prebuilt_tools._source_identity",
            return_value=("2" * 40, self.pin),
        ):
            publish(self.source, self.bazel_bin, self.destination, [])
        self.destination.chmod(0o755)
        (self.destination / "loom-test").unlink()
        with self.assertRaisesRegex(ValueError, "missing loom-test"):
            Snapshot(self.destination).resolve("loom-test")
        assets = self.destination / ASSETS
        assets.chmod(0o644)
        assets.write_text("damaged", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch.*loom-port.assets"):
            Snapshot(self.destination).resolve("loom-port")
        path = self.destination / "manifest.json"
        data = json.loads(path.read_text())
        path.chmod(0o644)
        for key, value in (
            ("git_head", "bad"),
            ("hrx_pin", None),
            ("bazel_flags", "-c opt"),
            ("sha256", {}),
        ):
            with self.subTest(key=key):
                path.write_text(json.dumps({**data, key: value}), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "invalid tool snapshot manifest"
                ):
                    Snapshot(self.destination)


if __name__ == "__main__":
    unittest.main()
