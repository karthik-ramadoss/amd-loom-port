# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import types
import unittest

import report_hub


def info(*sessions, baseline="llamacpp-rocm/b1410"):
    return {
        "devices": {
            "strix-halo": {
                "performance": {
                    "baseline": {"version": baseline},
                    "sessions": list(sessions),
                }
            }
        }
    }


def session(source, date, **metrics):
    return {
        "source": source,
        "date": date,
        "metrics": {k: {"loom": l, "baseline": b} for k, (l, b) in metrics.items()},
    }


class HubTest(unittest.TestCase):
    def test_unmeasured_card_has_no_row(self):
        self.assertIsNone(
            report_hub.card_summary("r", "o/c", {"state": "not_measured"})
        )
        self.assertIsNone(report_hub.card_summary("r", "o/c", info()))

    def test_last_session_per_metric_and_geomean(self):
        card = info(
            session("devlab-1", "2026-12-16", decode=(10, 10), prefill_2k=(100, 100)),
            session("devlab-2", "2026-12-17", decode=(20, 10)),
        )
        row = report_hub.card_summary("loom-draft/o-c-loom", "o/c-GGUF", card)
        self.assertEqual(row["metrics"], {"decode": 2.0, "prefill_2k": 1.0})
        self.assertEqual(row["speedup"], 1.414)
        self.assertEqual((row["run"], row["date"]), ("2", "2026-12-17"))
        self.assertEqual(row["baseline"], "llamacpp-rocm/b1410")

    def test_untimed_or_partial_metrics_are_ignored(self):
        card = info(
            session(
                "devlab-3",
                "2026-12-17",
                decode=(10, 20),
                ttft=(1, 1),
                prefill_1k=(None, 5),
            )
        )
        self.assertEqual(
            report_hub.card_summary("r", None, card)["metrics"], {"decode": 0.5}
        )

    def test_summarize_sorts_and_counts(self):
        rows = [
            {"speedup": 0.5, "baseline": "b1410"},
            {"speedup": 2.0, "baseline": "b1411"},
            {"speedup": 1.2, "baseline": "b1410"},
        ]
        out = report_hub.summarize(rows, total=10)
        self.assertEqual((out["cards"], out["measured"], out["faster"]), (10, 3, 2))
        self.assertEqual(out["speedup_median"], 1.2)
        self.assertEqual([r["speedup"] for r in out["models"]], [2.0, 1.2, 0.5])
        self.assertEqual(out["baselines"], {"b1410": 2, "b1411": 1})
        self.assertEqual(out["commits"], {"unknown": 3})

    def test_summarize_counts_package_commits(self):
        old, new = "a" * 40, "b" * 40
        rows = [
            {"speedup": 1.0, "baseline": "b1410", "commit": c}
            for c in (old, new, new, None)
        ]
        commits = report_hub.summarize(rows, total=4)["commits"]
        self.assertEqual(list(commits.items()), [(new, 2), (old, 1), ("unknown", 1)])

    def test_package_commit_from_llm_config(self):
        sha = "c78994a9570a94d0da032681a66503a79bf138f7"
        config = {"generator": {"loom_port": {"commit": sha}}}
        self.assertEqual(report_hub.package_commit(config), sha)
        self.assertIsNone(report_hub.package_commit(None))
        self.assertIsNone(
            report_hub.package_commit({"generator": {"loom_port": {"commit": "local"}}})
        )

    def test_checkpoint_from_card_data(self):
        model = types.SimpleNamespace(card_data={"base_model": ["o/c-GGUF"]})
        self.assertEqual(report_hub.checkpoint_of(model), "o/c-GGUF")
        self.assertIsNone(
            report_hub.checkpoint_of(types.SimpleNamespace(card_data=None))
        )


if __name__ == "__main__":
    unittest.main()
