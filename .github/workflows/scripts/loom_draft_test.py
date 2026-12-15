# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import loom_draft

PREPARE = """func.decl import("prepare") @source(%directory: buffer, %path: buffer) -> (i32)
func.def public retain @prepare(%prefill: i64, %weights: buffer) -> (i64, buffer) {
  func.return
}
"""
CONTROL = """type.decl import("hal", "buffer") @HalBuffer
func.def public retain @bind_request(%state: buffer, %row: i32) {
  func.return
}
func.def public retain @model_name() -> (buffer) {
  func.return
}
func.def @private_helper(%x: i64) -> (i64) {
  func.return
}
"""


def gguf_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path, context):
    entries = [
        gguf_string("general.architecture")
        + struct.pack("<I", 8)
        + gguf_string("qwen3"),
        gguf_string("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + gguf_string("a")
        + gguf_string("b"),
        gguf_string("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 2) + bytes(8),
        gguf_string("qwen3.context_length") + struct.pack("<II", 4, context),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries))
    path.write_bytes(header + b"".join(entries))


class LoomDraftTest(unittest.TestCase):
    def test_repository_name_drops_the_gguf_suffix(self):
        self.assertEqual(
            loom_draft.repo_name("unsloth/Qwen3-0.6B-GGUF"), "unsloth-Qwen3-0.6B-loom"
        )
        self.assertEqual(loom_draft.repo_name("org/Model-gguf"), "org-Model-loom")

    def test_quant_selects_one_file(self):
        files = [
            "Model-Q4_K_M.gguf",
            "Model-Q4_K_S.gguf",
            "Model-IQ4_K_M.gguf",
            "mmproj-Model-Q4_K_M.gguf",
            "MTP/dflash-Model-Q4_K_M.gguf",
            "mtp-Model-Q4_K_M.gguf",
            "README.md",
        ]
        self.assertEqual(loom_draft.pick_gguf(files, "Q4_K_M"), "Model-Q4_K_M.gguf")
        self.assertEqual(loom_draft.pick_gguf(files, "q4_k_s"), "Model-Q4_K_S.gguf")

    def test_quant_prefers_plain_over_ud_when_both_exist(self):
        files = ["Model-Q4_K_M.gguf", "Model-UD-Q4_K_M.gguf"]
        self.assertEqual(loom_draft.pick_gguf(files, "Q4_K_M"), "Model-Q4_K_M.gguf")
        self.assertEqual(
            loom_draft.pick_gguf(["Model-UD-Q4_K_M.gguf"], "Q4_K_M"),
            "Model-UD-Q4_K_M.gguf",
        )

    def test_quant_refuses_ambiguous_missing_and_incomplete_splits(self):
        with self.assertRaisesRegex(SystemExit, "expected one"):
            loom_draft.pick_ggufs(["a/M-Q8_0.gguf", "b/M-Q8_0.gguf"], "Q8_0")
        with self.assertRaisesRegex(SystemExit, "expected one"):
            loom_draft.pick_ggufs(["M-Q4_K_M.gguf"], "Q4_K")
        incomplete = ["M-Q4_K_M-00001-of-00002.gguf"]
        with self.assertRaisesRegex(SystemExit, "incomplete split"):
            loom_draft.pick_ggufs(incomplete, "Q4_K_M")

    def test_quant_prefers_q4_k_xl_over_q4_k_m_and_handles_splits(self):
        files = [
            "UD-Q4_K_M/M-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/M-UD-Q4_K_M-00002-of-00002.gguf",
            "UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
            "UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
        ]
        self.assertEqual(
            loom_draft.pick_ggufs(files, "Q4_K_XL,Q4_K_M"),
            [
                "UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
                "UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
            ],
        )
        # Falls back to Q4_K_M when Q4_K_XL is absent, preferring top-level split over nested copy
        fallback = [
            "M-AD-Q4_K_M-00002-of-00002.gguf",
            "M-AD-Q4_K_M-00001-of-00002.gguf",
            "archive/gguf/M-AD-Q4_K_M.gguf",
        ]
        self.assertEqual(
            loom_draft.pick_ggufs(fallback, "Q4_K_XL,Q4_K_M"),
            [
                "M-AD-Q4_K_M-00001-of-00002.gguf",
                "M-AD-Q4_K_M-00002-of-00002.gguf",
            ],
        )

    def test_native_context_reads_the_gguf_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.gguf"
            write_gguf(path, 40960)
            self.assertEqual(loom_draft.native_context(path), 40960)

    def test_context_capacity_defaults_to_a_capped_multiple_of_64(self):
        self.assertEqual(loom_draft.context_capacity(None, 40960), 32768)
        self.assertEqual(loom_draft.context_capacity(None, 2050), 2048)
        self.assertEqual(loom_draft.context_capacity(None, None), 4096)
        self.assertEqual(loom_draft.context_capacity(8192, 40960), 8192)

    def test_service_adapter_forwards_public_roles(self):
        adapter = loom_draft.service_adapter([PREPARE, CONTROL])
        self.assertIn(
            "func.def public @text_prepare_v2(%prefill: i64, %weights: buffer) -> (i64, buffer) {\n"
            "  %result_0, %result_1 = func.call @prepare(%prefill, %weights) : "
            "(i64, buffer) -> (i64, buffer)\n"
            "  func.return %result_0, %result_1 : i64, buffer\n}",
            adapter,
        )
        self.assertIn(
            "func.def public @text_bind_request_v2(%state: buffer, %row: i32) {\n"
            "  func.call @bind_request(%state, %row) : (buffer, i32)\n"
            "  func.return\n}",
            adapter,
        )
        self.assertIn(
            "  %result_0 = func.call @model_name() : () -> (buffer)\n", adapter
        )
        self.assertNotIn("private_helper", adapter)
        self.assertNotIn("@text_source", adapter)

    def write_package(self, root, **definition):
        package = root / "package"
        package.mkdir()
        (package / "prepare.loom").write_text(PREPARE)
        (package / "control.loom").write_text(CONTROL)
        (package / "model.loom").write_text("// model\n")
        (package / "weights.loom").write_text("// policy\n")
        (package / "tokenizer.json").write_text('{"model": {}}')
        (package / "token-conventions.json").write_text("{}")
        document = {
            "kind": "text",
            "prepare": "prepare.loom",
            "control": "control.loom",
            "sources": ["model.loom"],
            "weights": "/checkpoints/Model-Q4_K_M.gguf",
            "tokenizer": "tokenizer.json",
            "rows": 1,
            "max_sessions": 1,
            "context_capacity": 2048,
            "prefill_capacity": 512,
            "max_tokens": 16,
            "session_cache_capacity": 0,
            "prefix_cache_capacity": 0,
        }
        document.update(definition)
        (package / "model.json").write_text(
            json.dumps({"name": "loom-port-qwen3", "definition": document})
        )
        return package

    SOURCE = {
        "repository": "org/Model-GGUF",
        "revision": "a" * 40,
        "file": "Model-Q4_K_M.gguf",
        "sha256": "b" * 64,
        "size": 1234,
        "tokenizer": "/unused/tokenizer.json",
        "model_id": "Org/Model-1B",
        "context_length": 40960,
        "name": "org-Model-loom",
        "generator": {"version": "0.2.0", "commit": "c" * 40, "hrx_system": "d" * 40},
    }

    def test_layout_writes_a_loom_fun_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = self.write_package(root)
            out = root / "repo"
            loom_draft.layout(self.SOURCE, package, out)
            self.assertEqual(
                sorted(
                    p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
                ),
                [
                    "config.json",
                    "llm_config.json",
                    "model.json",
                    "model.json.lock",
                    "program/control.loom",
                    "program/model.loom",
                    "program/prepare.loom",
                    "program/service.loom",
                    "token-conventions.json",
                    "tokenizer.json",
                    "weights.loom",
                ],
            )
            model = json.loads((out / "model.json").read_text())
            self.assertEqual(
                model["model"],
                {"id": "Org/Model-1B", "name": "Model 1B (Loom port, GGUF)"},
            )
            self.assertEqual(
                model["programs"]["source"]["inputs"],
                [
                    {"path": "program/prepare.loom", "data": ["weights.loom"]},
                    "program/control.loom",
                    "program/model.loom",
                    "program/service.loom",
                ],
            )
            self.assertEqual(
                model["services"], {"chat": {"kind": "text", "version": 2}}
            )
            chat = model["variants"]["gguf"]["services"]["chat"]
            self.assertEqual(
                chat["parameters"]["model"]["files"],
                [
                    {
                        "path": "parameter/Model-Q4_K_M.gguf",
                        "format": "gguf",
                        "origin": "@checkpoint/Model-Q4_K_M.gguf",
                    }
                ],
            )
            self.assertEqual(chat["tokenizers"], {"text": "tokenizer.json"})
            self.assertEqual(
                model["presets"]["chat"]["execution"],
                {
                    "rows": 1,
                    "max_sessions": 1,
                    "context_capacity": 2048,
                    "prefill_capacity": 512,
                    "session_cache_capacity": 0,
                    "prefix_cache_capacity": 0,
                    "max_tokens": 2048,
                },
            )
            origin = {
                "kind": "hf",
                "repository": "org/Model-GGUF",
                "revision": "a" * 40,
            }
            self.assertEqual(model["origins"], {"checkpoint": origin})
            lock = json.loads((out / "model.json.lock").read_text())
            tokenizer = (out / "tokenizer.json").read_bytes()
            self.assertEqual(
                lock["files"],
                [
                    {
                        "origin": "@checkpoint/Model-Q4_K_M.gguf",
                        "sha256": "b" * 64,
                        "size": 1234,
                    },
                    {
                        "origin": "tokenizer.json",
                        "sha256": hashlib.sha256(tokenizer).hexdigest(),
                        "size": len(tokenizer),
                    },
                ],
            )
            self.assertEqual(
                lock["origins"]["checkpoint"],
                {"requested": origin, "resolved": {"revision": "a" * 40}},
            )
            self.assertEqual((lock["schema_version"], lock["scope"]), (2, "assets"))
            config = json.loads((out / "llm_config.json").read_text())
            self.assertEqual(config["sdk"], {"hrx_loom": "0.3.0", "source": "pypi"})
            self.assertEqual(config["context_length"], 40960)
            self.assertEqual(config["generator"]["loom_port"]["commit"], "c" * 40)
            self.assertEqual(
                json.loads((out / "config.json").read_text()),
                loom_draft.DOWNLOAD_MARKER,
            )

    def test_layout_keeps_package_options(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = self.write_package(
                root, options={"table_placement": "resident"}, context_capacity=8192
            )
            loom_draft.layout(self.SOURCE, package, root / "repo")
            preset = json.loads((root / "repo" / "model.json").read_text())["presets"][
                "chat"
            ]
            self.assertEqual(preset["options"], {"table_placement": "resident"})
            self.assertEqual(preset["execution"]["max_tokens"], 4096)

    def test_layout_refuses_drafting_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = self.write_package(root, draft_depth=2)
            with self.assertRaisesRegex(SystemExit, "not supported"):
                loom_draft.layout(self.SOURCE, package, root / "repo")

    def test_layout_supports_split_packages_with_subfolder_origins(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = self.write_package(root)
            (package / "source-identity.json").write_text("{}\n")
            source = dict(
                self.SOURCE,
                file="UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
                files=[
                    {
                        "file": "UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
                        "sha256": "1" * 64,
                        "size": 1000,
                        "gguf": "/tmp/part1.gguf",
                    },
                    {
                        "file": "UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
                        "sha256": "2" * 64,
                        "size": 500,
                        "gguf": "/tmp/part2.gguf",
                    },
                ],
            )
            out = root / "repo"
            loom_draft.layout(source, package, out)
            self.assertFalse((out / "source-identity.json").exists())
            model = json.loads((out / "model.json").read_text())
            self.assertEqual(
                model["variants"]["gguf"]["services"]["chat"]["parameters"]["model"][
                    "files"
                ],
                [
                    {
                        "path": "parameter/M-UD-Q4_K_XL-00001-of-00002.gguf",
                        "format": "gguf",
                        "origin": "@checkpoint/UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
                    },
                    {
                        "path": "parameter/M-UD-Q4_K_XL-00002-of-00002.gguf",
                        "format": "gguf",
                        "origin": "@checkpoint/UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
                    },
                ],
            )
            lock = json.loads((out / "model.json.lock").read_text())
            self.assertEqual(
                lock["files"][:2],
                [
                    {
                        "origin": "@checkpoint/UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
                        "sha256": "1" * 64,
                        "size": 1000,
                    },
                    {
                        "origin": "@checkpoint/UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
                        "sha256": "2" * 64,
                        "size": 500,
                    },
                ],
            )

    def test_template_features_become_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "info.json"
            no, yes = {"status": "no", "value": None}, {"status": "yes", "value": None}
            features = {"tool_calling": no, "thinking": yes, "audio": no}
            path.write_text(json.dumps({"card": {"features": features}}))
            loom_draft.undetermined_features(path)
            features = json.loads(path.read_text())["card"]["features"]
            self.assertEqual(
                features["tool_calling"], {"status": "unknown", "value": None}
            )
            self.assertEqual(features["thinking"], yes)
            self.assertEqual(features["audio"], no)

    def test_hrx_pin_reads_the_module_override(self):
        module = (
            'git_override(\n    module_name = "hrx",\n    commit = "'
            + "e" * 40
            + '",\n'
        )
        self.assertEqual(loom_draft.hrx_pin(module), "e" * 40)
        self.assertIsNone(loom_draft.hrx_pin("bazel_dep(name = 'hrx')"))

    def test_readme_names_loom_port_and_its_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            readme = Path(temporary) / "README.md"
            readme.write_text(
                "# M\n\nA package, generated with the [loom-skills](https://x/skills) "
                "workflow. Learn more.\n\n## Quick start\n\nrun\n"
            )
            loom_draft.restate_generator(readme, self.SOURCE["generator"])
            text = readme.read_text()
            self.assertIn(
                f"A package, {loom_draft.LOOM_PORT_SENTENCE} Learn more.", text
            )
            self.assertNotIn("loom-skills", text)
            self.assertIn(
                f"loom-port `{'c' * 10}`, built against ROCm/hrx-system `{'d' * 10}`",
                text,
            )
            self.assertLess(text.index("Draft runtime"), text.index("## Quick start"))

    def test_export_package_invokes_loom_port_with_expected_flags(self):
        source = {
            "gguf": "/tmp/model.gguf",
            "tokenizer": "/tmp/tokenizer.json",
            "context_capacity": 8192,
        }
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "pkg"
            with mock.patch("loom_draft.subprocess.run") as run_mock:
                run_mock.return_value = mock.Mock(returncode=0, stdout="ok")
                loom_draft.export_package(
                    "/bin/loom-port",
                    source,
                    out,
                    prefill_capacity=256,
                    capture_output=True,
                )
            cmd = run_mock.call_args[0][0]
            self.assertEqual(
                cmd,
                [
                    "/bin/loom-port",
                    "--gguf=/tmp/model.gguf",
                    "--tokenizer=/tmp/tokenizer.json",
                    f"--output-dir={out}",
                    "--format=loom",
                    "--context-capacity=8192",
                    "--prefill-capacity=256",
                ],
            )

    def test_export_package_omits_tokenizer_when_relying_on_gguf_tokenizer(self):
        source = {
            "gguf": "/tmp/model.gguf",
            "tokenizer": None,
            "context_capacity": 4096,
        }
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "pkg"
            with mock.patch("loom_draft.subprocess.run") as run_mock:
                run_mock.return_value = mock.Mock(returncode=0, stdout="ok")
                loom_draft.export_package(
                    "/bin/loom-port",
                    source,
                    out,
                    prefill_capacity=512,
                    capture_output=True,
                )
            cmd = run_mock.call_args[0][0]
            self.assertEqual(
                cmd,
                [
                    "/bin/loom-port",
                    "--gguf=/tmp/model.gguf",
                    f"--output-dir={out}",
                    "--format=loom",
                    "--context-capacity=4096",
                    "--prefill-capacity=512",
                ],
            )

    def test_export_package_passes_gguf_part_flags_for_splits(self):
        source = {
            "gguf": "/tmp/part1.gguf",
            "files": [
                {"file": "p1.gguf", "gguf": "/tmp/part1.gguf"},
                {"file": "p2.gguf", "gguf": "/tmp/part2.gguf"},
                {"file": "p3.gguf", "gguf": "/tmp/part3.gguf"},
            ],
            "tokenizer": None,
            "context_capacity": 8192,
        }
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "pkg"
            with mock.patch("loom_draft.subprocess.run") as run_mock:
                run_mock.return_value = mock.Mock(returncode=0, stdout="ok")
                loom_draft.export_package(
                    "/bin/loom-port",
                    source,
                    out,
                    prefill_capacity=512,
                    capture_output=True,
                )
            cmd = run_mock.call_args[0][0]
            self.assertEqual(
                cmd,
                [
                    "/bin/loom-port",
                    "--gguf=/tmp/part1.gguf",
                    "--gguf-part=/tmp/part2.gguf",
                    "--gguf-part=/tmp/part3.gguf",
                    f"--output-dir={out}",
                    "--format=loom",
                    "--context-capacity=8192",
                    "--prefill-capacity=512",
                ],
            )

    def test_resolve_checkpoint_checks_total_split_size_before_download(self):
        class FakeApi:
            def model_info(self, repo, files_metadata=False):
                return mock.Mock(
                    sha="a" * 40,
                    card_data=None,
                    siblings=[
                        mock.Mock(
                            rfilename="UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf",
                            lfs=mock.Mock(size=30 * 10**9, sha256="1" * 64),
                        ),
                        mock.Mock(
                            rfilename="UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
                            lfs=mock.Mock(size=25 * 10**9, sha256="2" * 64),
                        ),
                    ],
                )

        downloads = []

        def fake_download(*args, **kwargs):
            downloads.append((args, kwargs))
            raise AssertionError("should not download oversized split")

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(SystemExit, "55.0 GB.*--max-gb 50"):
                loom_draft.resolve_checkpoint(
                    "org/Big-GGUF",
                    work=temporary,
                    quant="Q4_K_XL,Q4_K_M",
                    max_gb=50,
                    api=FakeApi(),
                    download_fn=fake_download,
                )
        self.assertEqual(downloads, [])

    def test_layout_uses_packaged_tokenizer_when_external_tokenizer_is_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "pkg"
            package.mkdir()
            (package / "prepare.loom").write_text(
                "func.def public retain @prepare(%x: i32) {\n  func.return\n}\n"
            )
            (package / "control.loom").write_text(
                "func.def public retain @encode_epoch_stops(%x: i32) -> (i32) {\n"
                "  func.return %x : i32\n}\n"
            )
            (package / "model.loom").write_text("module {}\n")
            (package / "weights.loom").write_text("weights {}\n")
            (package / "tokenizer.json").write_text('{"version": "1.0"}\n')
            (package / "model.json").write_text(
                json.dumps(
                    {
                        "name": "m",
                        "definition": {
                            "kind": "text",
                            "prepare": "prepare.loom",
                            "control": "control.loom",
                            "sources": ["model.loom"],
                            "tokenizer": "tokenizer.json",
                            "rows": 1,
                            "max_sessions": 1,
                            "context_capacity": 4096,
                            "prefill_capacity": 512,
                            "session_cache_capacity": 0,
                            "prefix_cache_capacity": 0,
                        },
                    }
                )
            )
            source = dict(self.SOURCE, tokenizer=None)
            out = root / "repo"
            loom_draft.layout(source, package, out)
            self.assertEqual(
                (out / "tokenizer.json").read_text(), '{"version": "1.0"}\n'
            )
            self.assertIn(
                "func.def public @text_encode_epoch_stops_v2",
                (out / "program" / "service.loom").read_text(),
            )

    def test_generator_info_accepts_nightly_overrides(self):
        info = loom_draft.generator_info(
            commit="a" * 40,
            version="0.2.0.dev0",
            hrx_system="b" * 40,
        )
        self.assertEqual(
            info,
            {
                "version": "0.2.0.dev0",
                "commit": "a" * 40,
                "hrx_system": "b" * 40,
            },
        )


if __name__ == "__main__":
    unittest.main()
