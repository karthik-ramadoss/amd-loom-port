# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
from pathlib import Path
import tempfile
import unittest

import report_coverage


def rec(state, detail=None, **extra):
    record = {
        "checkpoint": f"org/{state}-{len(detail or '')}-GGUF",
        "repo": "loom-draft/x",
        "state": state,
    }
    if detail is not None:
        record["detail"] = detail
    return record | extra


class ClassifyTest(unittest.TestCase):
    def test_reasons(self):
        cases = {
            "loom-port: unsupported architecture: dflash": ("arch", "dflash"),
            "loom-port: unsupported architecture feature: qwen3.pooling_type": (
                "feature",
                None,
            ),
            "loom-port: missing required tensor: token_embd.weight": ("feature", None),
            "loom-port: unsupported configuration token/context capacities": (
                "capacity",
                None,
            ),
            "{%- set reasoning_effort = store.reasoning_effort %}": ("chat", None),
            'loom-port: analyzed assistant frame has no native special terminal: "x"': (
                "chat",
                None,
            ),
            "loom-port: cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre": (
                "tokenizer",
                None,
            ),
            "loom-port: unable to read bounded GGUF metadata: invalid GGUF tensor rank": (
                "gguf",
                None,
            ),
            "loom-port timed out after 1800s": ("other", None),
        }
        for detail, expected in cases.items():
            with self.subTest(detail=detail):
                self.assertEqual(
                    report_coverage.classify(rec("unsupported", detail)), expected
                )

    def test_publisher_error_is_other(self):
        self.assertEqual(
            report_coverage.classify(
                rec("error", "loom-port: unsupported architecture: x")
            ),
            ("other", None),
        )


class FullSyncTest(unittest.TestCase):
    def test_only_draft_sync_defaults_are_full(self):
        full = dict(report_coverage.FULL_SYNC, models=[])
        self.assertIsNone(report_coverage.not_full(full))
        for change in (
            {"dry_run": True},
            {"target": 20},
            {"sort": "trending_score"},
            {"quant": "Q8_0"},
        ):
            with self.subTest(change=change):
                self.assertIsNotNone(report_coverage.not_full(full | change))
        only = {k: v for k, v in full.items() if k != "target"}
        self.assertEqual(report_coverage.not_full(only), "target is None")

    def test_check_full_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            for payload, code in (
                (dict(report_coverage.FULL_SYNC, models=[]), 0),
                (dict(report_coverage.FULL_SYNC, models=[], target=5), 1),
            ):
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(SystemExit) as exit_:
                    report_coverage.main(["--results", str(path), "--check-full"])
                self.assertEqual(exit_.exception.code, code)


class SummarizeTest(unittest.TestCase):
    def payload(self, **timing):
        return {
            "commit": "c" * 40,
            "sort": "downloads",
            "dry_run": False,
            "models": [
                rec("pushed", seconds=20.0, **timing.get("a", {})),
                rec("unchanged", seconds=10.0, **timing.get("b", {})),
                rec("unsupported", "loom-port: unsupported architecture: bert"),
                rec("pushed", seconds=30.0, push_error="503", **timing.get("c", {})),
                rec("unsupported", "loom-port: unsupported architecture: bert x"),
            ],
            "skipped": [rec("skipped", "Q4_K_M: expected one matching GGUF")],
        }

    def test_counts_and_ranks(self):
        out = report_coverage.summarize(self.payload(), run_url="u", run_date="d")
        self.assertEqual(
            (out["targets"], out["ported"], out["not_ported"], out["skipped"]),
            (5, 3, 2, 1),
        )
        self.assertEqual(out["reasons"]["arch"], 2)
        self.assertEqual(
            out["new_archs"], {"count": 1, "top": [{"arch": "bert", "models": 2}]}
        )
        self.assertEqual([m["rank"] for m in out["not_ported_models"]], [3, 5])
        self.assertEqual((out["run"], out["date"]), ("u", "d"))

    def test_end_to_end_seconds_without_export_timing(self):
        seconds = report_coverage.summarize(self.payload())["seconds"]
        self.assertEqual(seconds["timing"], "end_to_end")
        self.assertEqual(seconds["all"], [10.0, 20.0, 30.0])
        self.assertEqual(seconds["median"], 20.0)
        self.assertEqual(seconds["max"], 30.0)

    def test_export_seconds_when_every_ported_model_has_them(self):
        timing = {
            k: {"export_seconds": v} for k, v in (("a", 2.0), ("b", 1.0), ("c", 3.0))
        }
        seconds = report_coverage.summarize(self.payload(**timing))["seconds"]
        self.assertEqual(seconds["timing"], "export")
        self.assertEqual(seconds["all"], [1.0, 2.0, 3.0])

    def test_main_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "results.json", Path(tmp) / "coverage.json"
            src.write_text(json.dumps(self.payload()), "utf-8")
            report_coverage.main(["--results", str(src), "-o", str(dst)])
            self.assertEqual(json.loads(dst.read_text("utf-8"))["ported"], 3)


if __name__ == "__main__":
    unittest.main()
