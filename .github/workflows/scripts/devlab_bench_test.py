# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import devlab_bench

COMMIT = "a" * 40
PIN = "5fbb30ba847ffadf872e3f2fe527ad4f36f69180"
NOW = datetime.datetime(2026, 12, 14, 12, tzinfo=datetime.timezone.utc)


def card(programs="1" * 64, measured=(), commit=COMMIT, weights=5_000_000_000):
    return {
        "sha": "f" * 40,
        "commit": commit,
        "programs": programs,
        "measured": list(measured),
        "weights": weights,
    }


def bench_job(conclusion, failed_step=None):
    steps = [{"name": failed_step, "conclusion": "failure"}] if failed_step else []
    return [{"name": "bench", "conclusion": conclusion, "steps": steps}]


class DevlabBenchTest(unittest.TestCase):
    def test_generator_commit_marks_loom_port_cards(self):
        config = {"generator": {"loom_port": {"version": "0.2.0", "commit": COMMIT}}}
        self.assertEqual(devlab_bench.generator_commit(config), COMMIT)
        self.assertIsNone(devlab_bench.generator_commit({"arch": "qwen3"}))
        self.assertIsNone(
            devlab_bench.generator_commit(
                {"generator": {"loom_port": {"commit": None}}}
            )
        )

    def test_measured_programs_reads_strix_halo_sessions(self):
        info = {
            "devices": {
                "strix-halo": {
                    "performance": {
                        "sessions": [
                            {"programs_sha256": "b"},
                            {"programs_sha256": "a"},
                            {},
                        ]
                    }
                },
                "radeon-r9700": {
                    "performance": {"sessions": [{"programs_sha256": "c"}]}
                },
            }
        }
        self.assertEqual(devlab_bench.measured_programs(info), ["a", "b"])
        self.assertEqual(devlab_bench.measured_programs({}), [])

    def test_checkpoint_bytes_skips_projectors_and_package_files(self):
        lock = {
            "files": [
                {"origin": "@checkpoint/model-Q4_K_M.gguf", "size": 10},
                {"origin": "@checkpoint/mmproj-F16.gguf", "size": 5},
                {"origin": "tokenizer.json", "size": 3},
            ]
        }
        self.assertEqual(devlab_bench.checkpoint_bytes(lock), 10)

    def test_failure_kind_separates_card_publish_and_infra(self):
        self.assertEqual(devlab_bench.failure_kind(bench_job("success")), "publish")
        self.assertEqual(
            devlab_bench.failure_kind(bench_job("failure", "card steps passed")), "card"
        )
        self.assertEqual(
            devlab_bench.failure_kind(bench_job("failure", "build loom-serve")), "infra"
        )
        self.assertEqual(devlab_bench.failure_kind([]), "infra")

    def test_failure_state_retries_and_blocks(self):
        old = {"updated_at": "2026-12-14T08:00:00Z"}
        recent = {"updated_at": "2026-12-14T11:30:00Z"}
        state = devlab_bench.failure_state
        self.assertEqual(state([old], ["card"], NOW)[0], "blocked")
        self.assertEqual(state([old], ["publish"], NOW)[0], "retry")
        self.assertEqual(state([old, old], ["publish", "publish"], NOW)[0], "blocked")
        self.assertEqual(state([recent], ["infra"], NOW)[0], "wait")
        self.assertEqual(state([old], ["infra"], NOW)[0], "retry")
        self.assertEqual(state([old] * 3, ["infra"] * 3, NOW)[0], "blocked")

    def test_plan_starts_unmeasured_loom_port_cards(self):
        cache = {
            "loom-draft/b": card(),
            "loom-draft/a": card(),
            "loom-draft/done": card(measured=["1" * 64]),
            "loom-draft/legacy": {"sha": "f" * 40, "commit": None},
            "loom-draft/busy": card(),
            "loom-draft/broken": card(programs="2" * 64),
        }
        runs = {("loom-draft/busy", "1" * 16): [{"status": "in_progress"}]}
        states = {
            ("loom-draft/broken", "2" * 16): ("blocked", "failed on these programs")
        }
        start, later, skipped, _ = devlab_bench.plan(
            cache, cache, runs, states, set(), 1
        )
        self.assertEqual(start, ["loom-draft/a"])
        self.assertEqual(later, ["loom-draft/b"])
        self.assertEqual(
            sorted(skipped),
            [
                ("loom-draft/broken", "failed on these programs"),
                ("loom-draft/busy", "queued or running"),
            ],
        )

    def test_plan_puts_forced_cards_first_past_their_failures(self):
        cache = {"loom-draft/a": card(), "loom-draft/z": card()}
        states = {("loom-draft/z", "1" * 16): ("blocked", "failed on these programs")}
        start, _, skipped, retried = devlab_bench.plan(
            cache, cache, {}, states, {"loom-draft/z"}, 2
        )
        self.assertEqual(start, ["loom-draft/z", "loom-draft/a"])
        self.assertEqual(skipped, [])
        self.assertEqual(retried["loom-draft/z"], "forced: failed on these programs")

    def test_dispatch_inputs(self):
        inputs = devlab_bench.dispatch_inputs(
            "loom-draft/a",
            card(weights=1_000),
            {"memory_bytes": 34_000_000_000, "llamacpp": "b1371"},
            "b1374",
        )
        self.assertEqual(
            inputs,
            {
                "repo": "loom-draft/a",
                "revision": "f" * 40,
                "programs": "1" * 16,
                "commit": COMMIT,
                "memory_bytes": "34000000000",
                "llamacpp": "b1374",
                "fast": "1",
            },
        )
        self.assertEqual(
            devlab_bench.run_title("loom-draft/a", "1" * 64),
            "bench loom-draft/a " + "1" * 16,
        )
        self.assertTrue(
            devlab_bench.RUN_TITLE.fullmatch(
                devlab_bench.run_title("loom-draft/a", "1" * 64)
            )
        )

    def test_scheduled_cards_default_to_the_latest_llama_cpp(self):
        parsed = {}
        with mock.patch.object(
            devlab_bench, "cmd_schedule", side_effect=lambda a: parsed.update(vars(a))
        ):
            devlab_bench.main(["schedule", "--skills", "s"])
        self.assertEqual(parsed["llamacpp"], "latest")

    def test_newest_llama_cpp_has_the_strix_halo_archive(self):
        def release(tag, *assets, **flags):
            return {"tag_name": tag, "assets": [{"name": a} for a in assets], **flags}

        asset = "llama-{}-ubuntu-rocm-gfx1151-x64.zip"
        releases = [
            release("b1410", asset.format("b1410"), draft=True),
            release("b1409", asset.format("b1409"), prerelease=True),
            release("b1408", "qualification-" + asset.format("b1408")),
            release("b1407", "llama-b1407-windows-rocm-gfx1151-x64.zip"),
            release("b1406", asset.format("b1406")),
            release("b1405", asset.format("b1405")),
        ]
        self.assertEqual(devlab_bench.newest_llamacpp(releases), "b1406")
        with self.assertRaises(SystemExit):
            devlab_bench.newest_llamacpp(releases[:4])

    def test_resolve_llama_cpp_keeps_a_named_build(self):
        with mock.patch.object(devlab_bench, "github") as github:
            self.assertEqual(devlab_bench.resolve_llamacpp("b1374"), "b1374")
            github.assert_not_called()
            github.return_value = [
                {
                    "tag_name": "b1408",
                    "assets": [{"name": "llama-b1408-ubuntu-rocm-gfx1151-x64.zip"}],
                }
            ]
            self.assertEqual(devlab_bench.resolve_llamacpp("latest"), "b1408")
            github.assert_called_once_with(
                "repos/lemonade-sdk/llamacpp-rocm/releases?per_page=30"
            )

    def test_experiment_measures_the_card_against_undrafted_llama_cpp(self):
        exp = devlab_bench.experiment("loom-draft/a", "f" * 40, 80, "b1374", 0)
        self.assertEqual(exp["card"], "loom-draft/a@" + "f" * 40)
        job = exp["jobs"][0]
        self.assertEqual(job["llama_spec"], "")
        self.assertEqual(job["variants"], [{"name": "card"}])
        self.assertEqual(job["steps"].count("perf:card:1"), 3)
        self.assertIn("c4:card", job["steps"])
        self.assertIn("llamac4@rocm.nodraft", job["steps"])
        self.assertNotIn("repeat_rows", job)
        fast = devlab_bench.experiment("loom-draft/a", "f" * 40, 80, "b1374", 1)[
            "jobs"
        ][0]
        self.assertEqual(fast["steps"].count("perf:card:1:long"), 6)
        self.assertEqual(fast["repeat_rows"], 3)

    def test_runtime_identity_names_the_loom_port_build(self):
        module = f'git_override(\n    module_name = "hrx",\n    commit = "{PIN}",\n)'
        identity = devlab_bench.runtime_identity(module, COMMIT, "c" * 64)
        self.assertEqual(identity["hrx_system_sha"], PIN)
        self.assertEqual(identity["source"], "loom-port")
        self.assertEqual(identity["loom_port_commit"], COMMIT)
        self.assertIn(COMMIT[:10], identity["hrx_loom"])
        self.assertIsNone(identity["artifact_id"])

        with_artifact = devlab_bench.runtime_identity(
            module, COMMIT, "c" * 64, artifact_id=424242
        )
        self.assertEqual(with_artifact["artifact_id"], 424242)

    def test_failed_steps(self):
        results = {
            "perf:card:1": "PASS decode 50",
            "c4:card": "ERROR",
            "llama@rocm.np1:3": "FAIL: unknown model architecture",
        }
        self.assertEqual(devlab_bench.failed_steps(results, "card")[1], ["c4:card"])
        self.assertEqual(
            devlab_bench.failed_steps(results, "llama")[1], ["llama@rocm.np1:3"]
        )
        self.assertEqual(len(devlab_bench.failed_steps(results)[1]), 2)

    def test_presets_only_added(self):
        before = {
            "model": {"id": "m"},
            "presets": {
                "chat": {"service": "chat", "variant": "gguf", "programs": "source"}
            },
        }
        added = {
            **before,
            "presets": {
                **before["presets"],
                "chat-16gb": {**before["presets"]["chat"], "execution": {}},
            },
        }
        self.assertIsNone(devlab_bench.presets_only_added(before, added))
        self.assertEqual(
            devlab_bench.presets_only_added(before, {**before, "model": {"id": "n"}}),
            "outside presets",
        )

    def test_perf_package_dir_stages_programs_when_chat_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg"
            (pkg / "program").mkdir(parents=True)
            (pkg / "program" / "model.loom").write_text("// model\n", encoding="utf-8")
            (pkg / "tokenizer.json").write_text("{}", encoding="utf-8")
            (pkg / "llm_config.json").write_text(
                json.dumps({"model_id": "m", "context_length": 32768}), encoding="utf-8"
            )

            staged, cleanup = devlab_bench.perf_package_dir(str(pkg))
            try:
                self.assertEqual(staged, cleanup)
                self.assertNotEqual(staged, str(pkg))
                self.assertTrue(
                    os.path.isfile(os.path.join(staged, "program", "model.loom"))
                )
                self.assertFalse(os.path.exists(os.path.join(staged, "tokenizer.json")))
                self.assertFalse(
                    os.path.exists(os.path.join(staged, "llm_config.json"))
                )
            finally:
                if cleanup:
                    shutil.rmtree(cleanup, ignore_errors=True)

            (pkg / "llm_config.json").write_text(
                json.dumps({"model_id": "m", "chat": {"bos": ""}}), encoding="utf-8"
            )
            direct, cleanup = devlab_bench.perf_package_dir(str(pkg))
            self.assertEqual(direct, str(pkg))
            self.assertIsNone(cleanup)

    def test_fill_over_context_tokens_populates_null_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "tokenizer.json").write_text("{}", encoding="utf-8")

            loom_jsonl = root / "perf_card.jsonl"
            loom_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "nonce": "n1",
                                "prefill_nonce": "p1",
                                "over_context": ["prefill_32000", "decode_tps_32k"],
                            }
                        ),
                        json.dumps(
                            {
                                "nonce": "n2long",
                                "prefill_nonce": "p2long",
                                "over_context": ["prefill_32000", "decode_tps_32k"],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            evidence = root / "ev_perf.json"
            evidence.write_text(
                json.dumps(
                    {
                        "performance": {
                            "session": {
                                "over_context": {
                                    "prefill_32k": None,
                                    "decode_32k": None,
                                    "prefill_16k": 16500,
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            class FakeEncoding:
                def __init__(self, text):
                    self.ids = list(range(len(text)))

            class FakeTokenizer:
                @classmethod
                def from_file(cls, _path):
                    return cls()

                def encode(self, text, add_special_tokens=False):
                    assert add_special_tokens is False
                    return FakeEncoding(text)

            fake_bench_common = types.ModuleType("bench_common")
            fake_bench_common.long_prompt = lambda metric, nonce: f"{metric}:{nonce}"
            fake_bench_common.no_dummy_prefix = lambda tok: tok
            fake_card_lib = types.ModuleType("card_lib")
            fake_card_lib.ROOFLINE_METRIC = {
                "prefill_32k": "prefill_32000",
                "decode_32k": "decode_tps_32k",
                "prefill_16k": "prefill_16000",
            }
            fake_tokenizers = types.ModuleType("tokenizers")
            fake_tokenizers.Tokenizer = FakeTokenizer

            with mock.patch.dict(
                sys.modules,
                {
                    "bench_common": fake_bench_common,
                    "card_lib": fake_card_lib,
                    "tokenizers": fake_tokenizers,
                },
            ):
                changed = devlab_bench.fill_over_context_tokens(
                    str(evidence), str(loom_jsonl), str(pkg), str(root / "skills")
                )
                self.assertTrue(changed)
                updated = json.loads(evidence.read_text(encoding="utf-8"))
                self.assertEqual(
                    updated["performance"]["session"]["over_context"],
                    {
                        "prefill_32k": len("prefill_32000:p1"),
                        "decode_32k": len("decode_tps_32k:n1"),
                        "prefill_16k": 16500,
                    },
                )
                self.assertFalse(
                    devlab_bench.fill_over_context_tokens(
                        str(evidence), str(loom_jsonl), str(pkg), str(root / "skills")
                    )
                )


if __name__ == "__main__":
    unittest.main()
