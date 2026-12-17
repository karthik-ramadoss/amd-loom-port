# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
from pathlib import Path
import tempfile
import unittest

from tools.bench.core_suite import CORE_CASES
from tools.bench.loom_bench import (
    Result,
    cache_modes,
    check_trials,
    markdown,
    measurement,
    median,
    parse_args,
    rates,
    result_for,
    selected_kernel,
    target_parts,
    write_jsonl,
)


class LoomBenchTest(unittest.TestCase):
    def test_cli_parses_required_modes(self):
        args = parse_args(
            [
                "--device=gfx1151",
                "--suite=core",
                "--filter=moe_",
                "--cache-mode=both",
                "--compare-ref=develop",
                "--output-base=/tmp/loom-bench-output",
                "--runtime-device=amdgpu://0",
                "--interleave=ABABA",
                "--baseline=llama-ops",
                "--check",
            ]
        )
        self.assertEqual(args.compare_ref, "develop")
        self.assertEqual(args.runtime_device, "amdgpu://0")
        self.assertTrue(args.check)
        self.assertEqual(cache_modes(args.cache_mode), ("hot", "displaced"))
        self.assertEqual(
            target_parts(args.device), ("amdgpu", "amdgpu:gfx1151", "gfx1151")
        )
        self.assertEqual(median([5.0, 1.0, 3.0]), 3.0)

    def test_measurement_kernel_and_peak_math(self):
        events = [
            {
                "row": "benchmark",
                "benchmark_result": {
                    "measurement": {"operation_timing_ns": {"p50": 2000, "p90": 2500}},
                    "compile_report": {
                        "entries": {"rows": [{"function_name": "production_kernel"}]}
                    },
                },
            },
            {
                "row": "profile_replay",
                "profile_replay": {
                    "summary": {
                        "rows": [
                            {
                                "type": "dispatch_function",
                                "function_name": "production_kernel",
                                "timing": {"total_ns": 9000},
                            },
                            {
                                "type": "dispatch_function",
                                "function_name": "staging_kernel",
                                "timing": {"total_ns": 1000},
                            },
                        ]
                    }
                },
            },
        ]
        self.assertEqual(measurement(events), (2000.0, 2500.0))
        self.assertEqual(selected_kernel(events), "production_kernel")
        case = CORE_CASES[0]
        values = rates(case, 2000.0, 20.0, 200.0)
        self.assertAlmostEqual(values[0], case.flops / 2_000_000.0)
        self.assertAlmostEqual(values[1], values[0] * 5.0)
        self.assertAlmostEqual(values[2], case.bytes_touched / 2000.0)

    def test_ababa_reports_the_same_candidate_median_used_for_ratio(self):
        def run(ns):
            return [
                {
                    "row": "benchmark",
                    "benchmark_result": {
                        "measurement": {
                            "operation_timing_ns": {"p50": ns, "p90": ns + 1000}
                        }
                    },
                }
            ]

        result = result_for(
            CORE_CASES[0],
            "hot",
            [run(ns) for ns in (9000, 2000, 6000, 4000, 5000)],
            (20.0, 200.0),
            "ABABA",
        )
        self.assertEqual((result.p50_us, result.p90_us, result.ratio), (3.0, 4.0, 2.0))
        self.assertEqual(result.comparison["baseline_p50_us"], 6.0)
        self.assertEqual(
            [row["arm"] for row in result.comparison["samples"]], list("ABABA")
        )

    def test_access_check_rejects_empty_or_skipped_trials(self):
        report = {
            "trials": [],
            "skipped_scenario_count": 0,
            "failed_trial_count": 0,
        }
        with self.assertRaisesRegex(RuntimeError, "nonempty"):
            check_trials(json.dumps(report), "subject")
        report["trials"].append(
            {"scenario": "subject", "passed": True, "expectations": {"passed_count": 1}}
        )
        self.assertEqual(check_trials(json.dumps(report), "subject"), 1)
        report["skipped_scenario_count"] = 1
        with self.assertRaisesRegex(RuntimeError, "nonempty"):
            check_trials(json.dumps(report), "subject")

    def test_markdown_and_jsonl_are_compact(self):
        result = Result(
            "case",
            "projection",
            "decode",
            "hot",
            1.0,
            1.2,
            2.0,
            10.0,
            100.0,
            50.0,
            1.25,
            "kernel",
        )
        table = markdown([result])
        self.assertIn("| case | hot | 1.000 |", table)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.jsonl"
            write_jsonl(path, [result])
            row = json.loads(path.read_text())
            self.assertEqual(row["kernel"], "kernel")
            self.assertNotIn("events", row)


if __name__ == "__main__":
    unittest.main()
