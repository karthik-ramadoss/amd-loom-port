# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest

import draft_sync
import loom_draft


def blob_oid(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


class FakeHubApi:
    def __init__(self, models=None, repos=None):
        self.models = models or []
        self.repos = repos or {}
        self.list_models_calls = []

    def list_models(self, **kwargs):
        self.list_models_calls.append(kwargs)
        if "author" in kwargs:
            prefix = kwargs["author"] + "/"
            return [
                types.SimpleNamespace(id=repo)
                for repo in sorted(self.repos)
                if repo.startswith(prefix)
            ]
        limit = kwargs.get("limit")
        return self.models[:limit] if limit is not None else self.models

    def repo_exists(self, repo_id):
        return repo_id in self.repos

    def list_repo_tree(self, repo_id, recursive=False, expand=False):
        entries = [types.SimpleNamespace(path="program")]  # folder without size/blob_id
        for rel, content in sorted(self.repos[repo_id].items()):
            entries.append(
                types.SimpleNamespace(
                    path=rel,
                    size=len(content),
                    blob_id=blob_oid(content),
                    lfs=types.SimpleNamespace(
                        sha256=hashlib.sha256(content).hexdigest()
                    ),
                )
            )
        return entries


def write_tree(root, files):
    root = Path(root)
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return root


def sample_repo_files(
    *,
    program=b"func.def public @model() {}\n",
    weights=b"// weights\n",
    revision="a" * 40,
    commit="c" * 40,
    hrx="d" * 40,
    tokenizer=b'{"vocab": {}}',
    readme=b"# Card\n",
    presets=None,
):
    model = {
        "schema_version": 1,
        "origins": {
            "checkpoint": {
                "kind": "hf",
                "repository": "org/Demo-GGUF",
                "revision": revision,
            }
        },
        "presets": (
            presets
            if presets is not None
            else {
                "chat": {
                    "service": "chat",
                    "variant": "gguf",
                    "programs": "source",
                }
            }
        ),
    }
    lock = {
        "schema_version": 2,
        "origins": {
            "checkpoint": {
                "requested": {
                    "kind": "hf",
                    "repository": "org/Demo-GGUF",
                    "revision": revision,
                },
                "resolved": {"revision": revision},
            }
        },
    }
    llm_config = {
        "model_id": "Org/Demo",
        "generator": {
            "loom_port": {"version": "0.2.0", "commit": commit, "hrx_system": hrx}
        },
    }
    return {
        "program/model.loom": program,
        "weights.loom": weights,
        "tokenizer.json": tokenizer,
        "model.json": (json.dumps(model, indent=2) + "\n").encode(),
        "model.json.lock": (json.dumps(lock, indent=2) + "\n").encode(),
        "llm_config.json": (json.dumps(llm_config, indent=2) + "\n").encode(),
        "config.json": (json.dumps(loom_draft.DOWNLOAD_MARKER) + "\n").encode(),
        "README.md": readme,
        "info.json": b"{}\n",
    }


class DraftSyncTest(unittest.TestCase):
    def test_discover_checkpoints_keeps_llms_and_excludes_audio_and_non_llms(self):
        api = FakeHubApi(
            models=[
                types.SimpleNamespace(
                    id="unsloth/Qwen4-35B-A3B-GGUF",
                    pipeline_tag="image-text-to-text",
                    tags=["gguf", "conversational"],
                ),
                types.SimpleNamespace(
                    id="audio-cpp/audio.cpp-gguf",
                    pipeline_tag="text-to-speech",
                    tags=["gguf", "audio.cpp", "text-to-speech"],
                ),
                types.SimpleNamespace(
                    id="unsloth/MiniMax-H3-GGUF",
                    pipeline_tag="image-text-to-video",
                    tags=["gguf", "stable-diffusion.cpp"],
                ),
                types.SimpleNamespace(
                    id="unsloth/Qwen3.8-27B-GGUF",
                    pipeline_tag=None,
                    tags=["gguf", "qwen", "conversational"],
                ),
                types.SimpleNamespace(
                    id="org/Untagged-Audio-GGUF",
                    pipeline_tag=None,
                    tags=["gguf", "whisper", "asr"],
                ),
                types.SimpleNamespace(
                    id="ornith-ai/Ornith-1.5-9B-GGUF",
                    pipeline_tag="text-generation",
                    tags=["gguf", "text-generation", "feature-extraction"],
                ),
            ]
        )
        found = draft_sync.discover_checkpoints(api, limit=3, sort="downloads")
        self.assertEqual(
            found,
            [
                "unsloth/Qwen4-35B-A3B-GGUF",
                "unsloth/Qwen3.8-27B-GGUF",
                "ornith-ai/Ornith-1.5-9B-GGUF",
            ],
        )
        self.assertEqual(
            api.list_models_calls,
            [{"filter": "gguf", "sort": "downloads", "limit": 50}],
        )
        self.assertNotIn("pipeline_tag", api.list_models_calls[0])

    def test_compare_repo_classifies_all_states(self):
        base = sample_repo_files()
        repo = "loom-draft/org-Demo-loom"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Missing remote repository -> new
            local_dir = write_tree(root / "new", base)
            state, diff = draft_sync.compare_repo(FakeHubApi(), repo, local_dir)
            self.assertEqual((state, diff), ("new", []))

            # Remote downloader backed by FakeHubApi.repos
            def make_download(remote_files):
                dl_root = root / f"dl_{id(remote_files)}"

                def download(r, path):
                    self.assertEqual(r, repo)
                    dst = dl_root / path
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(remote_files[path])
                    return str(dst)

                return download

            # Identical non-card files (even if README/info.json differ) -> unchanged
            remote_measured = dict(
                base,
                **{"README.md": b"# Measured\n", "info.json": b'{"sessions": [1]}\n'},
            )
            api = FakeHubApi(repos={repo: remote_measured})
            state, diff = draft_sync.compare_repo(
                api, repo, local_dir, download_fn=make_download(remote_measured)
            )
            self.assertEqual((state, diff), ("unchanged", []))

            # CRLF-only difference in program/* -> unchanged
            remote_crlf = dict(
                base, **{"program/model.loom": b"func.def public @model() {}\r\n"}
            )
            api = FakeHubApi(repos={repo: remote_crlf})
            state, diff = draft_sync.compare_repo(
                api, repo, local_dir, download_fn=make_download(remote_crlf)
            )
            self.assertEqual((state, diff), ("unchanged", []))

            # Only upstream revision + loom_port.commit changed -> metadata
            local_meta = write_tree(
                root / "meta",
                sample_repo_files(revision="1" * 40, commit="2" * 40),
            )
            api = FakeHubApi(repos={repo: base})
            state, diff = draft_sync.compare_repo(
                api, repo, local_meta, download_fn=make_download(base)
            )
            self.assertEqual(state, "metadata")
            self.assertEqual(diff, ["llm_config.json", "model.json", "model.json.lock"])

            # Remote model.json has DevLab-added device presets -> metadata
            remote_devlab_presets = sample_repo_files(
                presets={
                    "chat": {
                        "service": "chat",
                        "variant": "gguf",
                        "programs": "source",
                    },
                    "chat-16gb": {
                        "service": "chat",
                        "variant": "gguf",
                        "programs": "source",
                        "execution": {},
                    },
                }
            )
            api_presets = FakeHubApi(repos={repo: remote_devlab_presets})
            state, diff = draft_sync.compare_repo(
                api_presets,
                repo,
                local_dir,
                download_fn=make_download(remote_devlab_presets),
            )
            self.assertEqual(state, "metadata")
            self.assertEqual(diff, ["model.json"])

            # Modified base preset in model.json -> package
            local_changed_preset = write_tree(
                root / "changed_preset",
                sample_repo_files(
                    presets={
                        "chat": {
                            "service": "chat",
                            "variant": "fast",
                            "programs": "source",
                        }
                    }
                ),
            )
            state, diff = draft_sync.compare_repo(
                api, repo, local_changed_preset, download_fn=make_download(base)
            )
            self.assertEqual(state, "package")
            self.assertEqual(diff, ["model.json"])

            # Tokenizer or hrx_system changed (programs unchanged) -> package
            local_pkg = write_tree(
                root / "pkg",
                sample_repo_files(tokenizer=b'{"vocab": {"a": 1}}', hrx="9" * 40),
            )
            state, diff = draft_sync.compare_repo(
                api, repo, local_pkg, download_fn=make_download(base)
            )
            self.assertEqual(state, "package")
            self.assertEqual(diff, ["llm_config.json", "tokenizer.json"])

            # Program changed -> programs
            local_prog = write_tree(
                root / "prog",
                sample_repo_files(program=b"func.def public @model() { /* v2 */ }\n"),
            )
            state, diff = draft_sync.compare_repo(
                api, repo, local_prog, download_fn=make_download(base)
            )
            self.assertEqual(state, "programs")
            self.assertEqual(diff, ["program/model.loom"])

            # weights.loom changed -> programs
            local_weights = write_tree(
                root / "weights",
                sample_repo_files(weights=b"// weights v2\n"),
            )
            state, diff = draft_sync.compare_repo(
                api, repo, local_weights, download_fn=make_download(base)
            )
            self.assertEqual(state, "programs")
            self.assertEqual(diff, ["weights.loom"])

    def test_should_push_policy(self):
        self.assertTrue(draft_sync.should_push("new", "a-loom"))
        self.assertTrue(draft_sync.should_push("programs", "a-loom"))
        self.assertFalse(draft_sync.should_push("package", "a-loom"))
        self.assertTrue(
            draft_sync.should_push("package", "a-loom", push_package_only={"a-loom"})
        )
        self.assertFalse(draft_sync.should_push("metadata", "a-loom"))
        self.assertFalse(draft_sync.should_push("unchanged", "a-loom"))

    def test_sync_checkpoints_pushes_only_changed_and_cleans_up_weights(self):
        unchanged_files = sample_repo_files()
        changed_remote = sample_repo_files(program=b"// old program\n")
        api = FakeHubApi(
            repos={
                "loom-draft/org-Same-loom": unchanged_files,
                "loom-draft/org-Changed-loom": changed_remote,
            }
        )
        uploaded = []
        weights_seen_after_export = []

        def fake_resolve(checkpoint, work, **kwargs):
            if checkpoint == "audio-cpp/audio.cpp-gguf":
                raise SystemExit("Q4_K_M: expected one matching GGUF, found []")
            work = Path(work)
            ckpt_dir = work / "checkpoint"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            gguf = ckpt_dir / "model-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            tok = work / "tokenizer.json"
            tok.write_text("{}")
            return {
                "repository": checkpoint,
                "revision": "a" * 40,
                "file": "model-Q4_K_M.gguf",
                "sha256": "b" * 64,
                "size": 4,
                "gguf": str(gguf),
                "tokenizer": str(tok),
                "tokenizer_repository": checkpoint,
                "model_id": checkpoint,
                "context_length": 4096,
                "context_capacity": 4096,
                "name": loom_draft.repo_name(checkpoint),
            }

        def fake_export(loom_port, source, out, **kwargs):
            if source["repository"] == "org/Unsupported-GGUF":
                return types.SimpleNamespace(
                    returncode=1, stdout="loom-port: unsupported architecture\n"
                )
            Path(out).mkdir(parents=True, exist_ok=True)
            return types.SimpleNamespace(returncode=0, stdout="exported ok\n")

        def fake_card(source, pkg, out, **kwargs):
            # Downloaded GGUF checkpoint directory must already be removed before card step.
            ckpt_dir = Path(source["gguf"]).parent
            weights_seen_after_export.append(ckpt_dir.exists())
            write_tree(out, sample_repo_files())

        def fake_upload(out_dir, repo, message, api=None):
            uploaded.append((repo, message))
            return types.SimpleNamespace(
                commit_url=f"https://huggingface.co/{repo}/commit/1"
            )

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "sync"
            dl_root = Path(tmp) / "dl"

            def fake_download(repo_id, rel_path):
                dst = dl_root / repo_id / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(api.repos[repo_id][rel_path])
                return str(dst)

            rc = draft_sync.sync_checkpoints(
                [
                    "org/New-GGUF",
                    "org/Same-GGUF",
                    "org/Changed-GGUF",
                    "audio-cpp/audio.cpp-gguf",
                    "org/Unsupported-GGUF",
                ],
                api=api,
                work=work,
                loom_port="/bin/loom-port",
                commit="c" * 40,
                download_fn=fake_download,
                resolve_fn=fake_resolve,
                export_fn=fake_export,
                card_fn=fake_card,
                upload_fn=fake_upload,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(weights_seen_after_export, [False, False, False])
            self.assertEqual(
                [repo for repo, _ in uploaded],
                ["loom-draft/org-New-loom", "loom-draft/org-Changed-loom"],
            )
            results = json.loads((work / "results.json").read_text())
            by_ckpt = {r["checkpoint"]: r["state"] for r in results["models"]}
            self.assertEqual(
                by_ckpt,
                {
                    "org/New-GGUF": "pushed",
                    "org/Same-GGUF": "unchanged",
                    "org/Changed-GGUF": "pushed",
                    "audio-cpp/audio.cpp-gguf": "skipped",
                    "org/Unsupported-GGUF": "unsupported",
                },
            )
            exported = {
                r["checkpoint"] for r in results["models"] if "export_seconds" in r
            }
            self.assertEqual(
                exported,
                {
                    "org/New-GGUF",
                    "org/Same-GGUF",
                    "org/Changed-GGUF",
                    "org/Unsupported-GGUF",
                },
            )
            self.assertTrue((work / "logs" / "org-Unsupported-loom.log").is_file())

    def test_dry_run_never_uploads(self):
        api = FakeHubApi(repos={})
        uploaded = []

        def fake_resolve(checkpoint, work, **kwargs):
            work = Path(work)
            (work / "checkpoint").mkdir(parents=True, exist_ok=True)
            gguf = work / "checkpoint" / "m.gguf"
            gguf.write_bytes(b"GGUF")
            return {
                "repository": checkpoint,
                "revision": "a" * 40,
                "file": "m.gguf",
                "gguf": str(gguf),
                "tokenizer": str(work / "tok.json"),
                "context_capacity": 4096,
                "name": loom_draft.repo_name(checkpoint),
            }

        with tempfile.TemporaryDirectory() as tmp:
            rc = draft_sync.sync_checkpoints(
                ["org/New-GGUF"],
                api=api,
                work=Path(tmp) / "sync",
                loom_port="/bin/loom-port",
                commit="c" * 40,
                dry_run=True,
                resolve_fn=fake_resolve,
                export_fn=lambda *a, **kw: types.SimpleNamespace(
                    returncode=0, stdout=""
                ),
                card_fn=lambda source, pkg, out, **kw: write_tree(
                    out, sample_repo_files()
                ),
                upload_fn=lambda *a, **kw: uploaded.append(a),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(uploaded, [])

    def test_sync_checkpoints_target_fills_exact_non_skipped_count(self):
        api = FakeHubApi(repos={})
        seen = []

        def fake_resolve(checkpoint, work, **kwargs):
            seen.append(checkpoint)
            if "Skip" in checkpoint:
                raise SystemExit("exceeds --max-gb 50")
            work = Path(work)
            (work / "checkpoint").mkdir(parents=True, exist_ok=True)
            gguf = work / "checkpoint" / "m.gguf"
            gguf.write_bytes(b"GGUF")
            return {
                "repository": checkpoint,
                "revision": "a" * 40,
                "file": "m.gguf",
                "gguf": str(gguf),
                "tokenizer": str(work / "tok.json"),
                "context_capacity": 4096,
                "name": loom_draft.repo_name(checkpoint),
            }

        def fake_export(loom_port, source, out, **kwargs):
            if "Unsupported" in source["repository"]:
                return types.SimpleNamespace(
                    returncode=1, stdout="loom-port: unsupported architecture\n"
                )
            Path(out).mkdir(parents=True, exist_ok=True)
            return types.SimpleNamespace(returncode=0, stdout="ok\n")

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "sync"
            rc = draft_sync.sync_checkpoints(
                iter(
                    [
                        "org/Model1-GGUF",
                        "org/Skip1-GGUF",
                        "org/Unsupported-GGUF",
                        "org/Skip2-GGUF",
                        "org/Model2-GGUF",
                        "org/NeverReached-GGUF",
                    ]
                ),
                api=api,
                work=work,
                loom_port="/bin/loom-port",
                commit="c" * 40,
                dry_run=True,
                target=3,
                resolve_fn=fake_resolve,
                export_fn=fake_export,
                card_fn=lambda source, pkg, out, **kw: write_tree(
                    out, sample_repo_files()
                ),
            )
            self.assertEqual(rc, 0)
            # Stopped immediately after hitting 3 non-skipped models; never touched #6.
            self.assertNotIn("org/NeverReached-GGUF", seen)
            results = json.loads((work / "results.json").read_text())
            self.assertEqual(results["target"], 3)
            self.assertEqual(
                [r["checkpoint"] for r in results["models"]],
                ["org/Model1-GGUF", "org/Unsupported-GGUF", "org/Model2-GGUF"],
            )
            self.assertEqual(
                [r["checkpoint"] for r in results["skipped"]],
                ["org/Skip1-GGUF", "org/Skip2-GGUF"],
            )
            self.assertTrue(all(r["state"] != "skipped" for r in results["models"]))

    def test_render_summary_includes_skipped_candidates_when_target_mode(self):
        md = draft_sync.render_summary(
            [
                {
                    "checkpoint": "org/Model1-GGUF",
                    "repo": "loom-draft/org-Model1-loom",
                    "state": "unsupported",
                    "seconds": 2.0,
                    "detail": "loom-port: unsupported",
                }
            ],
            dry_run=True,
            sort="downloads",
            limit=1,
            skipped=[
                {
                    "checkpoint": "org/Big-GGUF",
                    "seconds": 0.1,
                    "detail": "exceeds --max-gb 50",
                }
            ],
        )
        self.assertIn("Top 1 attempted Hugging Face LLM GGUF models", md)
        self.assertIn("skipped 1 candidates", md)
        self.assertIn("Skipped candidates (1)", md)
        self.assertIn("org/Big-GGUF", md)

    def prune_records(self):
        return [
            {"repo": "loom-draft/org-Pushed-loom", "state": "pushed"},
            {"repo": "loom-draft/org-Same-loom", "state": "unchanged"},
            {"repo": "loom-draft/org-Flaky-loom", "state": "error"},
            {"repo": "loom-draft/org-Broken-loom", "state": "unsupported"},
        ]

    def prune_api(self):
        return FakeHubApi(
            repos={
                "loom-draft/org-Pushed-loom": {},
                "loom-draft/org-Same-loom": {},
                "loom-draft/org-Flaky-loom": {},
                "loom-draft/org-Broken-loom": {},
                "loom-draft/org-Dropped-loom": {},
                "other-org/org-Pushed-loom": {},
            }
        )

    def test_prune_deletes_unsupported_and_dropped_repos(self):
        deleted = []
        prune = draft_sync.prune_repos(
            self.prune_records(),
            api=self.prune_api(),
            target=4,
            delete_fn=deleted.append,
        )
        self.assertEqual(prune["status"], "ok")
        self.assertEqual(
            deleted, ["loom-draft/org-Broken-loom", "loom-draft/org-Dropped-loom"]
        )
        self.assertEqual([r["state"] for r in prune["repos"]], ["deleted", "deleted"])

    def test_prune_dry_run_never_deletes(self):
        deleted = []
        prune = draft_sync.prune_repos(
            self.prune_records(),
            api=self.prune_api(),
            target=4,
            dry_run=True,
            delete_fn=deleted.append,
        )
        self.assertEqual(deleted, [])
        self.assertEqual(
            prune["repos"],
            [
                {"repo": "loom-draft/org-Broken-loom", "state": "would delete"},
                {"repo": "loom-draft/org-Dropped-loom", "state": "would delete"},
            ],
        )

    def test_prune_refuses_short_runs_and_mass_deletion(self):
        deleted = []
        short = draft_sync.prune_repos(
            self.prune_records(),
            api=self.prune_api(),
            target=5,
            delete_fn=deleted.append,
        )
        self.assertEqual(short["status"], "refused")
        self.assertIn("only 4 of 5", short["detail"])

        mass = draft_sync.prune_repos(
            self.prune_records(),
            api=self.prune_api(),
            target=4,
            max_prune=1,
            delete_fn=deleted.append,
        )
        self.assertEqual(mass["status"], "refused")
        self.assertEqual([r["state"] for r in mass["repos"]], ["kept", "kept"])
        self.assertEqual(deleted, [])

    def test_prune_reports_delete_errors(self):
        def failing_delete(repo):
            raise RuntimeError("403 Forbidden")

        prune = draft_sync.prune_repos(
            self.prune_records(),
            api=self.prune_api(),
            target=4,
            delete_fn=failing_delete,
        )
        self.assertEqual([r["state"] for r in prune["repos"]], ["error", "error"])
        self.assertIn("403 Forbidden", prune["repos"][0]["detail"])

    def run_prune_sync(self, checkpoints, *, target, api, deleted, **kwargs):
        def fake_resolve(checkpoint, work, **kw):
            work = Path(work)
            (work / "checkpoint").mkdir(parents=True, exist_ok=True)
            gguf = work / "checkpoint" / "m.gguf"
            gguf.write_bytes(b"GGUF")
            return {
                "repository": checkpoint,
                "revision": "a" * 40,
                "file": "m.gguf",
                "gguf": str(gguf),
                "tokenizer": str(work / "tok.json"),
                "context_capacity": 4096,
                "name": loom_draft.repo_name(checkpoint),
            }

        def fake_export(loom_port, source, out, **kw):
            if "Broken" in source["repository"]:
                return types.SimpleNamespace(returncode=1, stdout="unsupported\n")
            Path(out).mkdir(parents=True, exist_ok=True)
            return types.SimpleNamespace(returncode=0, stdout="ok\n")

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name) / "sync"
        rc = draft_sync.sync_checkpoints(
            checkpoints,
            api=api,
            work=work,
            loom_port="/bin/loom-port",
            commit="c" * 40,
            target=target,
            prune=True,
            resolve_fn=fake_resolve,
            export_fn=fake_export,
            card_fn=lambda source, pkg, out, **kw: write_tree(out, sample_repo_files()),
            upload_fn=lambda out_dir, repo, message, api=None: types.SimpleNamespace(
                commit_url=f"https://huggingface.co/{repo}/commit/1"
            ),
            delete_fn=deleted.append,
            **kwargs,
        )
        return rc, json.loads((work / "results.json").read_text())

    def test_sync_checkpoints_prunes_after_full_run(self):
        api = FakeHubApi(
            repos={
                "loom-draft/org-Broken-loom": sample_repo_files(),
                "loom-draft/org-Dropped-loom": sample_repo_files(),
            }
        )
        deleted = []
        rc, results = self.run_prune_sync(
            iter(["org/New-GGUF", "org/Broken-GGUF"]),
            target=2,
            api=api,
            deleted=deleted,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            deleted, ["loom-draft/org-Broken-loom", "loom-draft/org-Dropped-loom"]
        )
        self.assertEqual(results["prune"]["status"], "ok")

    def test_sync_checkpoints_fails_when_prune_is_refused(self):
        api = FakeHubApi(repos={"loom-draft/org-Dropped-loom": sample_repo_files()})
        deleted = []
        rc, results = self.run_prune_sync(
            iter(["org/New-GGUF"]),
            target=2,
            api=api,
            deleted=deleted,
        )
        self.assertEqual(rc, 1)
        self.assertEqual(deleted, [])
        self.assertEqual(results["prune"]["status"], "refused")

    def test_sync_checkpoints_never_prunes_explicit_checkpoints(self):
        api = FakeHubApi(repos={"loom-draft/org-Dropped-loom": sample_repo_files()})
        deleted = []
        rc, results = self.run_prune_sync(
            ["org/New-GGUF"], target=None, api=api, deleted=deleted
        )
        self.assertEqual(rc, 0)
        self.assertEqual(deleted, [])
        self.assertNotIn("prune", results)

    def test_prune_flags(self):
        base = ["--loom-port", "/bin/loom-port", "--work", "/tmp/work"]
        args = draft_sync.build_parser().parse_args(base)
        self.assertTrue(args.prune)
        self.assertEqual(args.max_prune, draft_sync.DEFAULT_MAX_PRUNE)
        args = draft_sync.build_parser().parse_args(
            base + ["--no-prune", "--max-prune", "200"]
        )
        self.assertFalse(args.prune)
        self.assertEqual(args.max_prune, 200)

    def test_default_limit_is_500(self):
        args = draft_sync.build_parser().parse_args(
            ["--loom-port", "/bin/loom-port", "--work", "/tmp/work"]
        )
        self.assertEqual(draft_sync.DEFAULT_LIMIT, 500)
        self.assertEqual(args.limit, 500)


if __name__ == "__main__":
    unittest.main()
