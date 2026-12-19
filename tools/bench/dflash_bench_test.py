# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.bench import dflash_bench as bench


def span(epoch, position, *, known, consumed, output, rounds=0, proposed=0):
    return {
        "event": "span",
        "request": 2,
        "epoch": epoch,
        "position": position,
        "kind": "verify" if rounds else "prefill",
        "known_tokens": known,
        "consumed_tokens": consumed,
        "output_tokens": output,
        "verification_epochs": rounds,
        "proposed_tokens": proposed,
    }


def fixture_trace():
    # One continued cohort performs two verifications but owns one elapsed time.
    reply = {
        "id": "loom-2",
        "choices": [{"finish_reason": "length"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 5},
        "timings": {"draft_n": 6, "draft_n_accepted": 2},
    }
    records = [
        {**span(0, 0, known=7, consumed=7, output=6), "request": 1},
        span(1, 0, known=4, consumed=4, output=1),
        {"event": "epoch", "epoch": 1, "model_ns": 10},
        span(2, 4, known=0, consumed=4, output=4, rounds=2, proposed=6),
        {"event": "epoch", "epoch": 2, "model_ns": 30},
    ]
    return reply, records


class MetricsTest(unittest.TestCase):
    def test_breakdown_counts_verification_and_catch_up_once(self):
        reply, records = fixture_trace()
        phases = bench.phase_breakdown(reply, records)
        self.assertEqual(
            phases,
            {
                "proposed_tokens": 6,
                "accepted_tokens": 2,
                "verification_rounds": 2,
                "verified_span_output_tokens": 4,
                "verified_catch_up_inputs": 4,
                "speculative_cohort_ns": 30,
                "other_cohort_ns": 10,
            },
        )
        first = {**phases, "seconds": 0.25, "output_tokens": 5}
        second = {
            **phases,
            "seconds": 0.5,
            "output_tokens": 5,
            "proposed_tokens": 2,
            "accepted_tokens": 1,
        }
        total = bench.summarize([first, second])
        self.assertEqual(total["end_to_end_tokens_per_second"], 10 / 0.75)
        self.assertEqual(total["acceptance_rate"], 3 / 8)
        self.assertEqual(total["proposals_per_verification"], 2)
        self.assertEqual(total["output_tokens_per_verified_round"], 2)

    def test_breakdown_waits_for_late_epoch_and_checks_draft_counts(self):
        reply, records = fixture_trace()
        self.assertIsNone(bench.phase_breakdown(reply, records[:-1]))
        reply["timings"]["draft_n_accepted"] = 1
        with self.assertRaisesRegex(ValueError, "telemetry disagree"):
            bench.phase_breakdown(reply, records)
        records[-2]["proposed_tokens"] = None
        with self.assertRaisesRegex(ValueError, "unknown proposal"):
            bench.phase_breakdown(reply, records)

    def test_verifier_dispatch_time_excludes_draft_adaptation_and_replay(self):
        def event(ordinal, name, ns, submission=2, valid=True):
            return {
                "type": "dispatch_event",
                "session_id": 1,
                "physical_device_ordinal": 0,
                "queue_ordinal": 0,
                "submission_id": submission,
                "command_buffer_id": 3,
                "command_index": ordinal * 2,
                "event_id": ordinal,
                "key": name,
                "valid": valid,
                "duration_ns": ns,
            }

        adapt = event(7, "loom_port.dflash.adapt_target", 2)
        forward = event(8, "target_attention", 60)
        expert = event(9, "llm.experts.indexed_down", 30)
        accept = event(10, "qwen38_accept_spans", 3)
        replay = event(11, "qwen38_gdn_recurrent_commit_spans", 4)
        proposal = event(6, "draft_projection", 10, submission=1)
        incomplete = event(12, "loom_port.dflash.adapt_target", 2, submission=4)
        (result,) = bench.verifier_dispatches(
            [proposal, adapt, expert, forward, accept, replay, incomplete]
        )
        self.assertEqual(result["submission_id"], 2)
        self.assertEqual(result["target_forward_dispatches"], 2)
        self.assertEqual(result["target_forward_dispatch_ns"], 90)
        self.assertEqual(result["expert_dispatches"], 1)
        self.assertEqual(result["expert_dispatch_ns"], 30)
        self.assertEqual(result["adapt_dispatch_ns"], 2)
        self.assertEqual(result["accept_dispatch_ns"], 3)
        self.assertEqual(bench.verifier_dispatches([adapt, expert, accept]), [])
        self.assertEqual(
            bench.verifier_dispatches(
                [adapt, forward, dict(expert, valid=False), accept]
            ),
            [],
        )

    def test_rejects_cached_or_truncated_samples(self):
        reply, _ = fixture_trace()
        self.assertEqual(bench.checked_counts(reply, 5), (4, 5))
        with self.assertRaisesRegex(ValueError, "incomplete completion"):
            bench.checked_counts(reply, 6)
        reply["choices"][0]["finish_reason"] = "stop"
        self.assertEqual(bench.checked_counts(reply, 6), (4, 5))
        reply["usage"]["prompt_tokens_details"] = {"cached_tokens": 1}
        with self.assertRaisesRegex(ValueError, "reused cached tokens"):
            bench.checked_counts(reply, 5)

    def test_cursor_drains_multiple_pages(self):
        def page(cursor, payload):
            return "\n".join(
                json.dumps(row)
                for row in (
                    {"event": "stream", "head": 70},
                    payload,
                    {"event": "cursor", "value": f"1:2:{cursor}"},
                )
            ).encode()

        history = bench.History("http://example.invalid", "pair", 1)
        older = {"event": "gap", "from": 0, "to": 32}
        current = {"event": "span", "request": 2}
        with patch.object(
            bench, "request", side_effect=[page(64, older), page(70, current)]
        ) as send:
            self.assertEqual(history.drain(), [older, current])
            self.assertEqual(history.cursor, "1:2:70")
            self.assertEqual(
                send.call_args.kwargs["headers"]["X-Loom-Cursor"], "1:2:64"
            )

    def test_gpu_measurements_use_current_clock_and_convert_microwatts(self):
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)
            sensor = device / "hwmon/hwmon7/power1_average"
            sensor.parent.mkdir(parents=True)
            sensor.write_text("92125000\n")
            (device / "pp_dpm_sclk").write_text("0: 800Mhz\n1: 2472Mhz *\n")
            self.assertEqual(
                bench.sample_gpu(device),
                {"sclk": "1: 2472Mhz *", "hwmon7_power_w": 92.125},
            )


class RunTest(unittest.TestCase):
    def test_package_requires_explicit_memory_and_cache_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "model.json"
            package.write_text(json.dumps({"definition": {"kind": "text"}}))
            with self.assertRaisesRegex(
                ValueError, "one row/session and disabled caches"
            ):
                bench.run_arm(None, package, "prompt", "dirty", paired=True)

    def test_process_disk_read_bytes_excludes_cached_reads(self):
        with patch.object(
            bench.Path, "read_text", return_value="rchar: 65536\nread_bytes: 0\n"
        ):
            self.assertEqual(bench.process_disk_read_bytes(17), 0)
        with patch.object(bench.Path, "read_text", side_effect=PermissionError):
            self.assertIsNone(bench.process_disk_read_bytes(17))

    def test_dirty_replay_is_excluded_from_scoring_and_must_match(self):
        reply, records = fixture_trace()
        win = {
            **bench.phase_breakdown(reply, records),
            "seconds": 0.5,
            "text": "answer",
            "prompt_tokens": 4,
            "output_tokens": 5,
            "finish_reason": "length",
        }
        cold = {
            **win,
            "seconds": 10.5,
            "output_tokens": 1,
            "timings": {"queue_ms": 9950.0, "prompt_ms": 500.0, "predicted_ms": 0.0},
        }
        dirty = {**win, "text": "other", "prompt_tokens": 9}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "model.json"
            package.write_text(
                json.dumps(
                    {
                        "name": "pair",
                        "definition": {
                            "kind": "text",
                            "draft_depth": 3,
                            "rows": 1,
                            "max_sessions": 1,
                            "prefix_cache_capacity": 0,
                            "session_cache_capacity": 0,
                        },
                    }
                )
            )
            opts = SimpleNamespace(
                output_tokens=5,
                log_dir=root,
                loom_serve=Path("unused"),
                device="task",
                gpu_sysfs=None,
                startup_timeout=1,
                timeout=1,
                requests=2,
            )
            with (
                patch.object(bench, "server") as serve,
                patch.object(bench.time, "monotonic", side_effect=[2.0, 4.5]),
                patch.object(
                    bench, "process_disk_read_bytes", side_effect=[8192, 12288]
                ) as disk_reads,
                patch.object(
                    bench, "completion", side_effect=[cold, win, win, dirty, win]
                ) as complete,
            ):
                serve.return_value.__enter__.return_value = ("http://test", 17)
                report = bench.run_arm(opts, package, "prompt", "dirty", paired=True)
                self.assertEqual(report["aggregate"]["output_tokens"], 10)
                self.assertEqual(report["aggregate"]["seconds"], 1.0)
                self.assertEqual(
                    report["cold_start"],
                    {
                        "registration_seconds": 2.5,
                        "first_request": cold,
                        "process_disk_read_bytes": 4096,
                    },
                )
                self.assertEqual(
                    [call.args for call in disk_reads.call_args_list], [(17,), (17,)]
                )
                self.assertEqual(report["dirty_reset"]["dirty_prompt_tokens"], 9)
                self.assertEqual(
                    [call.args[1:4:2] for call in complete.call_args_list],
                    [
                        ("prompt", 1),
                        ("prompt", 5),
                        ("prompt", 5),
                        ("dirty", 5),
                        ("prompt", 5),
                    ],
                )
            with (
                patch.object(bench, "server") as serve,
                patch.object(
                    bench, "completion", side_effect=[win, win, win, dirty, dirty]
                ),
            ):
                serve.return_value.__enter__.return_value = ("http://test", 17)
                with self.assertRaisesRegex(ValueError, "after dirty reset"):
                    bench.run_arm(opts, package, "prompt", "dirty", paired=True)


if __name__ == "__main__":
    unittest.main()
