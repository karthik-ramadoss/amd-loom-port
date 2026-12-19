# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools.bench import scorecard_diff as diff


def model(workload="fresh-p512", ms=100.0, **overrides):
    return {
        "model": "Gemma | 3",
        "workload": workload,
        "context": 4096,
        "prefill_capacity": 512,
        "gguf_sha256": "a" * 64,
        "prompt_sha256": "b" * 64,
        "unit": "ms/tok" if workload.startswith("decode") else "ms",
        "loom_ms": ms,
        "platform": "amdgpu:gfx1151",
        "target": "amdgpu:gfx1151",
        "device": "amdgpu://0",
        "native": {"tokens": [17, 26], "dirty_reset": {"passed": True}},
        "token_comparisons": 2,
        "token_mismatches": [],
        **overrides,
    }


def bench(tier="ops", **overrides):
    return {
        "tier": tier,
        "case": "gemma_ffn",
        "architecture": "gemma3",
        "layer": 0,
        "phase": "prefill",
        "operation": "ffn",
        "platform": "spirv",
        "device": "vulkan",
        "status": "measured",
        "cache_mode": "hot",
        "p50_us": 125.0,
        "p90_us": 140.0,
        **overrides,
    }


class ScorecardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def compare(self, base, other, reference=None, threshold=0):
        return diff.scorecard(
            {
                "Base | gfx1151": self.write("base.jsonl", base),
                "SPIR-V": self.write("new.jsonl", other),
            },
            "Base | gfx1151",
            reference,
            threshold,
        )

    def test_models_compare_only_matching_workload_and_provenance(self):
        base = [
            model(),
            model("cont-p512-at-2048", 200),
            model("decode-32-at-512", 2.0),
        ]
        other = [
            model(ms=80, platform="spirv", device="vulkan"),
            model("cont-p512-at-2048", 180, prompt_sha256="d" * 64),
            model("decode-32-at-512", 2.2),
        ]
        result = self.compare(base, other)
        fresh = next(
            r for r in result["rows"] if r["identity"]["workload"] == "fresh-p512"
        )
        candidate = fresh["results"]["SPIR-V"]
        self.assertEqual(candidate["latency_ms"], 80)
        self.assertEqual(candidate["tokens_per_second"], 6400)
        self.assertEqual(candidate["speedup"], 1.25)
        self.assertEqual(candidate["greedy_vs_baseline"], "pass")
        self.assertEqual(candidate["dirty_reset"], "pass")
        decode = next(
            r for r in result["rows"] if r["identity"]["workload"].startswith("decode")
        )
        self.assertAlmostEqual(
            decode["results"]["SPIR-V"]["tokens_per_second"], 1000 / 2.2
        )
        self.assertEqual(decode["results"]["SPIR-V"]["flags"], ["latency_regression"])
        continuation = [
            r for r in result["rows"] if r["identity"]["workload"].startswith("cont")
        ]
        self.assertEqual(len(continuation), 2)
        for row in continuation:
            self.assertIn(
                "missing", {cell["status"] for cell in row["results"].values()}
            )
            self.assertNotIn("speedup", row["results"]["SPIR-V"])

    def test_checkpoint_context_capacity_and_unverified_measurements(self):
        for key, value in (
            ("context", 32768),
            ("prefill_capacity", 64),
            ("gguf_sha256", "c" * 64),
        ):
            with self.subTest(key=key):
                report = self.compare([model()], [model(**{key: value})])
                self.assertEqual(len(report["rows"]), 2)
                self.assertTrue(
                    all(
                        "speedup" not in row["results"]["SPIR-V"]
                        for row in report["rows"]
                    )
                )
        report = self.compare([model(prompt_sha256=None)], [model(prompt_sha256=None)])
        self.assertEqual(len(report["rows"]), 1)
        self.assertNotIn("speedup", report["rows"][0]["results"]["SPIR-V"])

    def test_parity_and_reset_fail_independently(self):
        failed = model(
            native={"tokens": [17, 28], "dirty_reset": {"passed": False}},
            token_mismatches=[{"window": 0, "sample": 1, "index": 1}],
        )
        report = self.compare([model()], [failed])
        cell = report["rows"][0]["results"]["SPIR-V"]
        self.assertEqual(
            cell["flags"],
            [
                "reference_greedy_mismatch",
                "baseline_greedy_mismatch",
                "dirty_reset_failure",
            ],
        )
        self.assertEqual(cell["greedy_vs_reference"]["comparisons"], 2)
        self.assertEqual(report["runs"]["SPIR-V"]["summary"]["dirty_reset_fail"], 1)
        empty = self.compare(
            [model()], [model(native={}, token_comparisons=0, token_mismatches=[])]
        )["rows"][0]["results"]["SPIR-V"]
        self.assertEqual(empty["greedy_vs_reference"]["state"], "not_reported")
        self.assertEqual(empty["dirty_reset"], "not_reported")
        self.assertNotIn("greedy_vs_baseline", empty)

    def test_embedded_vulkan_reference_does_not_compare_cold_continuation(self):
        reference = {"reference_backend": "vulkan", "reference_ms": 120}
        report = self.compare(
            [
                model(**reference),
                model(
                    "decode-32-at-512", 5, reference_backend="vulkan", reference_ms=7
                ),
                model(
                    "cont-p512-at-2048",
                    **reference,
                    reference_cold_prefill_ms=400,
                ),
            ],
            [model(ms=125)],
            "Base | gfx1151",
        )
        results = {
            r["identity"]["workload"]: r["results"][diff.VULKAN_LABEL]
            for r in report["rows"]
        }
        self.assertAlmostEqual(results["fresh-p512"]["speedup"], 100 / 120)
        self.assertAlmostEqual(
            results["decode-32-at-512"]["tokens_per_second"], 1000 / 7
        )
        continuation = results["cont-p512-at-2048"]
        self.assertEqual(continuation["status"], "incomparable")
        self.assertEqual(continuation["reference_cold_prefill_ms"], 400)
        self.assertNotIn("speedup", continuation)
        self.assertEqual(continuation["dirty_reset"], "not_reported")
        self.assertNotIn("latency_regression", continuation["flags"])

    def test_ops_and_layer_keep_modes_and_binding_sweeps_separate(self):
        report = self.compare(
            [
                bench(),
                bench(cache_mode="displaced"),
                bench("layer"),
                bench(binding="wide"),
            ],
            [bench(p50_us=250), bench("layer", p50_us=80), bench(binding="narrow")],
            threshold=25,
        )
        self.assertEqual(len(report["rows"]), 5)
        hot = next(
            r
            for r in report["rows"]
            if r["identity"]["tier"] == "ops"
            and r["identity"]["cache_mode"] == "hot"
            and not r["identity"]["binding"]
        )
        self.assertEqual(hot["results"]["SPIR-V"]["p90_ms"], 0.14)
        self.assertEqual(hot["results"]["SPIR-V"]["speedup"], 0.5)
        self.assertEqual(hot["results"]["SPIR-V"]["flags"], ["latency_regression"])
        layer = next(r for r in report["rows"] if r["identity"]["tier"] == "layer")
        self.assertAlmostEqual(layer["results"]["SPIR-V"]["speedup"], 0.125 / 0.08)
        missing = next(
            r for r in report["rows"] if r["identity"]["cache_mode"] == "displaced"
        )
        self.assertEqual(missing["results"]["SPIR-V"]["status"], "missing")
        self.assertIn("## Operations", diff.markdown(report))
        self.assertIn("## Layers", diff.markdown(report))

    def test_global_unsupported_and_model_error_attach_to_observed_rows(self):
        report = self.compare(
            [bench(), bench(cache_mode="displaced"), model()],
            [
                bench(
                    status="unsupported", cache_mode=None, reason="feature | missing"
                ),
                model(
                    ms=None, prompt_sha256=None, gguf_sha256=None, error="device lost"
                ),
            ],
        )
        self.assertEqual(len(report["rows"]), 3)
        for row in report["rows"]:
            cell = row["results"]["SPIR-V"]
            self.assertEqual(
                cell["status"], "error" if row["kind"] == "model" else "unsupported"
            )
            self.assertNotIn("speedup", cell)
        self.assertIn(r"feature \| missing", diff.markdown(report))

    def test_unknown_checkpoint_error_does_not_attach_to_multiple_checkpoints(self):
        report = self.compare(
            [model(), model(gguf_sha256="c" * 64)],
            [
                model(
                    ms=None, gguf_sha256=None, prompt_sha256=None, error="missing GGUF"
                )
            ],
        )
        self.assertEqual(len(report["rows"]), 3)
        rows = {
            r["identity"]["gguf_sha256"]: r["results"]["SPIR-V"] for r in report["rows"]
        }
        self.assertEqual(rows[None]["status"], "error")
        self.assertEqual(rows["a" * 64]["status"], "missing")
        self.assertEqual(rows["c" * 64]["status"], "missing")

    def test_markdown_handles_empty_platform_and_escapes_input(self):
        report = self.compare([model(model="<x> | _test_*", ms=100)], [])
        output = diff.markdown(report)
        self.assertIn(r"Base \| gfx1151", output)
        self.assertIn(r"&lt;x&gt; \| \_test\_\*", output)
        self.assertIn("100.000 ms; 5120.00 tok/s", output)
        self.assertIn("| missing |", output)
        self.assertEqual(report["runs"]["SPIR-V"]["summary"]["missing"], 1)

    def test_threshold_and_vulkan_baseline_cli_outputs(self):
        a = self.write("a.jsonl", [model(reference_backend="vulkan", reference_ms=99)])
        b = self.write("b.jsonl", [model(ms=101)])
        md, js = self.root / "report.md", self.root / "report.json"
        code = diff.main(
            [
                f"gfx1151={a}",
                f"gfx1201={b}",
                "--vulkan-reference",
                "gfx1151",
                "--baseline",
                diff.VULKAN_LABEL,
                "--regression-percent",
                "5",
                "--markdown-out",
                str(md),
                "--json-out",
                str(js),
            ]
        )
        self.assertEqual(code, 0)
        report = json.loads(js.read_text())
        self.assertEqual(report["baseline"], diff.VULKAN_LABEL)
        cell = report["rows"][0]["results"]["gfx1201"]
        self.assertEqual(cell["flags"], [])
        self.assertAlmostEqual(cell["speedup"], 99 / 101)
        self.assertIn("llama.cpp Vulkan", md.read_text())
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(diff.main([f"gfx1151={a}", f"gfx1201={b}"]), 0)
        self.assertIn("# Benchmark scorecard", output.getvalue())

    def test_reject_malformed_and_duplicate_input_with_location(self):
        paths = (
            self.write("duplicate.jsonl", [bench(), bench()]),
            self.write("invalid-timing.jsonl", [bench(p50_us=0)]),
            self.write("invalid-unit.jsonl", [model(unit="ms/tok")]),
        )
        malformed = self.root / "malformed.jsonl"
        malformed.write_text("{\n")
        for path, line in zip((*paths, malformed), (2, 1, 1, 1), strict=True):
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ValueError, rf"{path}:{line}:"),
            ):
                diff.load_run(path)

    def test_vulkan_baseline_compares_only_stable_reference_tokens(self):
        for second, expected in (([17, 26], "pass"), ([18, 26], None)):
            with self.subTest(second=second):
                a = self.write(
                    "a.jsonl",
                    [
                        model(
                            reference_backend="vulkan",
                            reference_ms=110,
                            reference=[
                                {
                                    "samples": [
                                        {"tokens": [99], "warmup": True},
                                        {"tokens": [17, 26], "warmup": False},
                                        {"tokens": second, "warmup": False},
                                    ]
                                }
                            ],
                        )
                    ],
                )
                b = self.write("b.jsonl", [model()])
                report = diff.scorecard({"a": a, "b": b}, diff.VULKAN_LABEL, "a", 0)
                cell = report["rows"][0]["results"]["b"]
                self.assertEqual(cell.get("greedy_vs_baseline"), expected)
                self.assertEqual(cell["speedup"], 1.1)

    def test_cli_rejects_invalid_labels_reference_and_output_collisions(self):
        a = self.write("a.jsonl", [bench()])
        b = self.write("b.jsonl", [bench()])
        for args in (
            [f"x={a}", f"x={b}"],
            [f"x={a}", "--baseline", "missing"],
            [f"x={a}", "--vulkan-reference", "x"],
            [f"x={a}", "--json-out", str(a)],
            [f"x={a}", "--regression-percent", "nan"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                diff.main(args)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
