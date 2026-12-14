# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
import urllib.request
import zipfile

import nightly_artifacts

PIN_A = "4804a0259e18e7c0073be27064deeda40c380855"
PIN_B = "9999999999999999999999999999999999999999"
COMMIT_1 = "1" * 40
COMMIT_2 = "2" * 40
COMMIT_3 = "3" * 40


def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buf.getvalue()


def write_repo(
    root,
    *,
    hrx_pin=PIN_A,
    patch_body="diff --git a/x b/x\n",
    lib_body="func.def @demo() {}\n",
    version="0.2.0.dev0",
):
    root = Path(root)
    files = {
        ".bazelrc": "build --enable_runfiles\n",
        ".bazelversion": "9.3.2\n",
        "BUILD.bazel": 'alias(name = "loom-serve", actual = "@hrx_system//loom/src/loom/tools/loom-serve")\n',
        "MODULE.bazel": (
            "git_override(\n"
            '    module_name = "hrx",\n'
            f'    commit = "{hrx_pin}",\n'
            "    patches = [\n"
            '        "//build_tools:patches/fix.patch",\n'
            '        "//lib/text/tokenizer:tok.patch",\n'
            "    ],\n"
            ")\n"
        ),
        "MODULE.bazel.lock": "{}\n",
        "version.json": json.dumps({"package-version": version}) + "\n",
        "pyproject.toml": '[project]\nname = "loom-port"\n',
        "build_tools/patches/fix.patch": patch_body,
        "lib/text/tokenizer/tok.patch": "diff --git a/t b/t\n",
        "lib/demo.loom": lib_body,
        "tools/loom-port/main.cc": "int main() { return 0; }\n",
        "python/loom_port/__init__.py": "",
        "README.md": "# docs\n",
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


class FakeActionsClient:
    def __init__(self, runs, artifacts_by_run, zips_by_artifact):
        self._runs = runs
        self._artifacts_by_run = artifacts_by_run
        self._zips_by_artifact = zips_by_artifact

    def list_successful_runs(self, workflow=None, branch=None, limit=20):
        return list(self._runs[:limit])

    def list_run_artifacts(self, run_id):
        return list(self._artifacts_by_run.get(int(run_id), []))

    def download_artifact_zip(self, artifact_id):
        return self._zips_by_artifact[int(artifact_id)]


def make_run_bundle(
    repo_root,
    *,
    run_id,
    commit,
    wheel_name="loom_port-0.2.0.dev0-py3-none-manylinux_2_28_x86_64.whl",
    wheel_bytes=b"PK-wheel-payload",
    serve_bytes=b"\x7fELF-loom-serve",
    expired=False,
    wheel_sha_override=None,
    serve_sha_override=None,
):
    manifest = nightly_artifacts.build_manifest(
        repo_root=repo_root,
        commit=commit,
        ref="main",
        wheel_filename=wheel_name,
        wheel_sha256=wheel_sha_override or hashlib.sha256(wheel_bytes).hexdigest(),
        loom_serve_sha256=serve_sha_override or hashlib.sha256(serve_bytes).hexdigest(),
        run_id=run_id,
        run_url=f"https://github.com/loom-fun/loom-next/actions/runs/{run_id}",
        built_at="2026-12-14T04:00:00Z",
    )
    manifest_id = run_id * 10 + 1
    wheel_id = run_id * 10 + 2
    serve_id = run_id * 10 + 3
    run = {"id": run_id, "head_sha": commit}
    artifacts = [
        {
            "id": manifest_id,
            "name": nightly_artifacts.MANIFEST_ARTIFACT,
            "expired": expired,
        },
        {
            "id": wheel_id,
            "name": nightly_artifacts.WHEEL_ARTIFACT,
            "expired": expired,
        },
        {
            "id": serve_id,
            "name": nightly_artifacts.LOOM_SERVE_ARTIFACT,
            "expired": expired,
        },
    ]
    zips = {
        manifest_id: make_zip({"manifest.json": json.dumps(manifest).encode("utf-8")}),
        wheel_id: make_zip({wheel_name: wheel_bytes}),
        serve_id: make_zip({"loom-serve": serve_bytes}),
    }
    return run, artifacts, zips, manifest


class NightlyArtifactsTest(unittest.TestCase):
    def test_module_patch_paths_parses_local_labels(self):
        text = (
            "git_override(\n"
            '    module_name = "hrx",\n'
            "    patches = [\n"
            '        "//build_tools:patches/a.patch",\n'
            '        "//lib/text/tokenizer:b.patch",\n'
            "    ],\n"
            ")\n"
        )
        self.assertEqual(
            nightly_artifacts.module_patch_paths(text),
            ["build_tools/patches/a.patch", "lib/text/tokenizer/b.patch"],
        )

    def test_input_digests_track_relevant_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = write_repo(tmp)
            serve_0 = nightly_artifacts.loom_serve_inputs_sha256(repo)
            port_0 = nightly_artifacts.loom_port_inputs_sha256(repo)

            # Docs and __pycache__ edits change neither digest.
            (repo / "README.md").write_text("# updated\n", encoding="utf-8")
            cache_dir = repo / "python" / "loom_port" / "__pycache__"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "x.pyc").write_bytes(b"bytecode")
            self.assertEqual(nightly_artifacts.loom_serve_inputs_sha256(repo), serve_0)
            self.assertEqual(nightly_artifacts.loom_port_inputs_sha256(repo), port_0)

            # Editing lib/demo.loom changes loom-port digest, NOT loom-serve digest.
            (repo / "lib" / "demo.loom").write_text(
                "func.def @demo_v2() {}\n", encoding="utf-8"
            )
            self.assertEqual(nightly_artifacts.loom_serve_inputs_sha256(repo), serve_0)
            port_1 = nightly_artifacts.loom_port_inputs_sha256(repo)
            self.assertNotEqual(port_1, port_0)

            # Editing an HRX patch changes BOTH digests.
            (repo / "build_tools" / "patches" / "fix.patch").write_text(
                "diff --git a/x b/x\n+new\n", encoding="utf-8"
            )
            self.assertNotEqual(
                nightly_artifacts.loom_serve_inputs_sha256(repo), serve_0
            )
            self.assertNotEqual(nightly_artifacts.loom_port_inputs_sha256(repo), port_1)

    def test_fetch_wheel_selection_modes_and_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_old = write_repo(root / "old", lib_body="v1\n")
            repo_new = write_repo(root / "new", lib_body="v2\n")

            run1, arts1, zips1, _ = make_run_bundle(
                repo_old, run_id=101, commit=COMMIT_1, wheel_bytes=b"wheel-1"
            )
            run2, arts2, zips2, _ = make_run_bundle(
                repo_old, run_id=102, commit=COMMIT_2, wheel_bytes=b"wheel-2"
            )
            client = FakeActionsClient(
                runs=[run2, run1],
                artifacts_by_run={101: arts1, 102: arts2},
                zips_by_artifact={**zips1, **zips2},
            )

            # Exact commit match wins even over a newer run.
            res_commit = nightly_artifacts.fetch_wheel(
                client,
                repo_root=repo_old,
                out_dir=root / "out_commit",
                commit=COMMIT_1,
                match="exact",
            )
            self.assertEqual(res_commit["run_id"], 101)
            self.assertEqual(res_commit["match"], "exact-commit")
            self.assertEqual(res_commit["commit"], COMMIT_1)
            self.assertEqual(Path(res_commit["wheel"]).read_bytes(), b"wheel-1")

            # Different commit with identical inputs matches exact-inputs on newest run.
            res_inputs = nightly_artifacts.fetch_wheel(
                client,
                repo_root=repo_old,
                out_dir=root / "out_inputs",
                commit=COMMIT_3,
                match="exact",
            )
            self.assertEqual(res_inputs["run_id"], 102)
            self.assertEqual(res_inputs["match"], "exact-inputs")

            # Changed lib/ misses in exact mode, hits latest run in latest mode.
            self.assertIsNone(
                nightly_artifacts.fetch_wheel(
                    client,
                    repo_root=repo_new,
                    out_dir=root / "out_miss",
                    commit=COMMIT_3,
                    match="exact",
                )
            )
            res_latest = nightly_artifacts.fetch_wheel(
                client,
                repo_root=repo_new,
                out_dir=root / "out_latest",
                commit=COMMIT_3,
                match="latest",
            )
            self.assertEqual(res_latest["run_id"], 102)
            self.assertEqual(res_latest["match"], "latest")
            self.assertEqual(res_latest["commit"], COMMIT_2)

    def test_fetch_wheel_rejects_bad_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = write_repo(root / "repo")
            run, arts, zips, _ = make_run_bundle(
                repo,
                run_id=201,
                commit=COMMIT_1,
                wheel_bytes=b"actual",
                wheel_sha_override="0" * 64,
            )
            client = FakeActionsClient([run], {201: arts}, zips)
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                nightly_artifacts.fetch_wheel(
                    client,
                    repo_root=repo,
                    out_dir=root / "out",
                    commit=COMMIT_1,
                    match="latest",
                )

    def test_fetch_loom_serve_matches_inputs_and_rejects_hrx_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_a = write_repo(root / "a", hrx_pin=PIN_A, lib_body="v1\n")
            repo_a_new_lib = write_repo(root / "a2", hrx_pin=PIN_A, lib_body="v2\n")
            repo_b = write_repo(root / "b", hrx_pin=PIN_B, lib_body="v2\n")

            run_exp, arts_exp, zips_exp, _ = make_run_bundle(
                repo_a, run_id=302, commit=COMMIT_2, expired=True
            )
            run_ok, arts_ok, zips_ok, _ = make_run_bundle(
                repo_a, run_id=301, commit=COMMIT_1, serve_bytes=b"\x7fELF-ok"
            )
            client = FakeActionsClient(
                runs=[run_exp, run_ok],
                artifacts_by_run={302: arts_exp, 301: arts_ok},
                zips_by_artifact={**zips_exp, **zips_ok},
            )

            # Different commit & changed lib/, same HRX inputs -> still compatible!
            res = nightly_artifacts.fetch_loom_serve(
                client,
                repo_root=repo_a_new_lib,
                out_dir=root / "out_ok",
                commit=COMMIT_3,
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["run_id"], 301)
            self.assertEqual(res["match"], "exact-inputs")
            self.assertEqual(res["artifact_id"], 3013)
            serve_path = Path(res["loom_serve"])
            self.assertEqual(serve_path.read_bytes(), b"\x7fELF-ok")
            self.assertTrue(serve_path.stat().st_mode & stat.S_IXUSR)

            # Different HRX pin -> incompatible, returns None so caller builds locally.
            self.assertIsNone(
                nightly_artifacts.fetch_loom_serve(
                    client,
                    repo_root=repo_b,
                    out_dir=root / "out_b",
                    commit=COMMIT_3,
                )
            )

            # Explicit run_id with incompatible HRX pin raises instead of using stale binary.
            with self.assertRaisesRegex(RuntimeError, "do not match"):
                nightly_artifacts.fetch_loom_serve(
                    client,
                    repo_root=repo_b,
                    out_dir=root / "out_b_explicit",
                    commit=COMMIT_3,
                    run_id=301,
                )

    def test_redirect_handler_strips_authorization_cross_host(self):
        handler = nightly_artifacts._NoAuthRedirectHandler()
        req = urllib.request.Request(
            "https://api.github.com/repos/loom-fun/loom-next/actions/artifacts/1/zip",
            headers={"Authorization": "Bearer secret", "Accept": "*/*"},
        )
        cross = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://pipelines.actions.githubusercontent.com/blob?sig=xyz",
        )
        self.assertNotIn("Authorization", cross.headers)
        self.assertNotIn("Authorization", cross.unredirected_hdrs)

        same = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://api.github.com/other",
        )
        self.assertEqual(same.headers.get("Authorization"), "Bearer secret")


if __name__ == "__main__":
    unittest.main()
