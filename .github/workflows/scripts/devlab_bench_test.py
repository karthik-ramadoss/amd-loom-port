# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import datetime
import unittest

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
            {"memory_bytes": 34_000_000_000},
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


if __name__ == "__main__":
    unittest.main()
