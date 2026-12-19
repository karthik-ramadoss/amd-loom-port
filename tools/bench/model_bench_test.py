# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

from contextlib import ExitStack, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from io import BytesIO

import model_bench
import model_native
import prefill_telemetry as telemetry
from model_native import (
    GIB,
    binding_ring,
    generated_layout,
    sequence_source,
    _snapshot,
    save,
    load,
)


class PrefillTelemetryTest(unittest.TestCase):
    @staticmethod
    def sample(ms=400, sclk=2000, power=80, missing=False):
        sensors = dict(sclk_mhz=sclk, power_w=power, cpu_load_1m=8)
        return dict(
            ms=ms,
            tokens=[42],
            telemetry={
                "samples": 25,
                "missed_intervals": int(missing),
                **{
                    key: dict(median=value, missing=0) for key, value in sensors.items()
                },
            },
        )

    def test_reads_active_dpm_row_and_converts_amd_microwatts(self):
        with tempfile.TemporaryDirectory() as scratch:
            sclk = Path(scratch) / "pp_dpm_sclk"
            power = Path(scratch) / "power1_average"
            sclk.write_text("0: 748Mhz\n1: 2439Mhz *\n")
            power.write_text("83570000\n")
            sensors = telemetry.PrefillTelemetry(sclk, power)
            values = sensors.sample()
            self.assertEqual(values["sclk_mhz"], 2439)
            self.assertEqual(values["power_w"], 83.57)
            sclk.write_text("0: 748Mhz\n")
            power.unlink()
            values = sensors.sample()
            self.assertIsNone(values["sclk_mhz"])
            self.assertIsNone(values["power_w"])

    def test_counts_sensor_failures_and_missed_polling_slots(self):
        good = dict(sclk_mhz=2000, power_w=80, cpu_load_1m=5)
        result = telemetry.summarize_samples(
            10,
            10.070,
            [(10.003, good), (10.015, dict(good, power_w=None)), (10.051, good)],
        )
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["missed_intervals"], 3)
        self.assertEqual(result["power_w"]["missing"], 1)
        self.assertEqual(result["power_w"]["median"], 80)

    def test_warms_exact_work_until_three_stable_samples_then_scores_fixed_batch(self):
        run = Mock(
            side_effect=[
                self.sample(924, 748),
                self.sample(377, 2439),
                *(self.sample(ms) for ms in (400, 401, 399, 401, 402, 405)),
            ]
        )
        samples, timing, reasons = telemetry.warm_prefill(run, 3)
        self.assertEqual(len(samples), 8)
        self.assertEqual([s["warmup"] for s in samples], [True] * 5 + [False] * 3)
        self.assertEqual(timing, 402)
        self.assertEqual(reasons, [])

    def test_caps_warmup_when_telemetry_is_unavailable(self):
        run = Mock(return_value=self.sample(missing=True))
        samples, timing, reasons = telemetry.warm_prefill(run, 3)
        self.assertEqual(run.call_count, telemetry.MAX_WARMUPS)
        self.assertTrue(all(s["warmup"] for s in samples))
        self.assertIsNone(timing)
        self.assertEqual(reasons, ["warmup_limit", "telemetry_gaps"])

    def test_retains_all_scores_and_rejects_drift_without_retrying(self):
        run = Mock(side_effect=[self.sample()] * 5 + [self.sample(500, 1650, 68)])
        samples, timing, reasons = telemetry.warm_prefill(run, 3)
        self.assertEqual(run.call_count, 6)
        self.assertEqual(samples[-1]["ms"], 500)
        self.assertFalse(samples[-1]["warmup"])
        self.assertIsNone(timing)
        self.assertEqual(reasons, ["prompt_ms", "sclk_mhz", "power_w"])

    def test_rejects_clock_mismatched_bookends_but_keeps_token_comparisons(self):
        row = model_bench.Workload("fresh-p512", False, 0, 512)
        windows = [
            dict(
                ms=400,
                samples=[dict(self.sample(sclk=mhz), warmup=False)] * 3,
                prefill_telemetry=dict(instability=[]),
            )
            for mhz in (2000, 1700)
        ]
        result = model_bench.summarize_row(row, dict(ms=300, tokens=[42]), windows)
        self.assertIsNone(result["reference_ms"])
        self.assertIsNone(result["speedup"])
        self.assertEqual(result["reference_prefill_instability"], ["sclk_mhz"])
        self.assertEqual(result["token_comparisons"], 6)
        self.assertEqual(result["token_mismatches"], [])


class ModelBenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_explicit_tool_overrides_snapshot_and_snapshot_overrides_path(self):
        snapshot = Mock()
        snapshot.resolve.side_effect = lambda name: self.root / "snapshot" / name
        explicit = self.root / "explicit-test"
        opts = model_bench.parser().parse_args(
            ["--tools-dir", str(self.root / "snapshot"), "--loom-test", str(explicit)]
        )
        opts.reference_backend = "none"
        with (
            patch.object(
                model_bench.Snapshot, "discover", return_value=snapshot
            ) as discover,
            patch.object(
                model_bench.shutil, "which", return_value=str(explicit)
            ) as which,
        ):
            model_bench._tools(opts)
        discover.assert_called_once_with(self.root / "snapshot")
        which.assert_called_once_with(str(explicit))
        self.assertEqual(opts.loom_test, str(explicit))
        self.assertEqual(opts.loom_port, str(self.root / "snapshot/loom-port"))
        self.assertEqual(
            opts.reflect_parameters, str(self.root / "snapshot/reflect_parameters")
        )
        self.assertNotIn(
            "loom-test", [call.args[0] for call in snapshot.resolve.call_args_list]
        )

    def test_binding_policy(self):
        self.assertEqual(binding_ring(11 * GIB, 0, 100 * GIB, 100 * GIB), 1)
        self.assertEqual(binding_ring(1 * GIB, 0, 100 * GIB), 1)
        self.assertEqual(binding_ring(1 * GIB, 0, 5 * GIB, 100 * GIB), 1)
        self.assertEqual(binding_ring(1 * GIB, 0, 100 * GIB, 5 * GIB), 1)
        self.assertEqual(binding_ring(1 * GIB, 0, 16 * GIB, 16 * GIB), 3)
        self.assertEqual(binding_ring(1 * GIB, GIB, 16 * GIB, 16 * GIB), 1)

    def test_kv_arena_counts_physical_state_slots(self):
        path = self.root / "numeric.loom"
        facts = {
            "attention.cache_capacity": 64,
            "attention.pool_capacity": 64,
            "attention.cache_base": 4096,
            "attention.map_origin": 2048,
            "serving.token_capacity": 16,
            "serving.layer_count": 6,
            "serving.kv_size": 128,
            "model.layer_count": 4,
            "model.kv_size": 128,
            "model.hidden_size": 128,
            "model.vocabulary_size": 16,
            "publication.terminal_id": 1,
            "publication.stop_count": 0,
        }
        path.write_text(
            "".join(
                f"config.def @loom_port.{key} = {value} : index\n"
                for key, value in facts.items()
            )
        )
        layout = generated_layout(path, 64, 16)
        self.assertEqual(layout["sizes"][3], 4096 + 64 * 4 * 6 * 128 + 256)

    def test_rocm_reference_backend_resolution_and_environment(self):
        workspaces = self.root / "project-workspaces"
        server = workspaces / "hrx-solutions/tools/llama-rocm/current/llama-server"
        server.parent.mkdir(parents=True)
        server.write_bytes(b"server")
        server.chmod(0o755)
        opts = model_bench.parser().parse_args(["--reference-backend=rocm"])
        with patch.dict(
            os.environ,
            {"CODEX_PROJECT_WORKSPACES": str(workspaces), "LD_LIBRARY_PATH": "old"},
        ):
            self.assertEqual(model_bench._reference_server_binary(opts), str(server))
            opts.llama_server = str(server)
            environment = model_bench._reference_server_environment(
                opts, self.root / "scratch"
            )
        self.assertEqual(opts.reference_backend, "rocm")
        self.assertEqual(environment["LD_LIBRARY_PATH"], str(server.parent))
        self.assertEqual(environment["TMPDIR"], str(self.root / "scratch"))
        self.assertEqual(
            model_bench._reference_server_flags(opts, 4096)[:2],
            ["--device", "ROCm0"],
        )

    def test_scratch_rejects_ram_and_symlink(self):
        link = self.root / "tmpfs-link"
        link.symlink_to("/dev/shm")
        for path in (Path("/dev/shm/subdir"), link / "subdir"):
            with self.assertRaisesRegex(ValueError, "disk-backed"):
                model_bench.disk_scratch(path)
        self.assertEqual(model_bench.disk_scratch(link, True), Path("/dev/shm"))
        self.assertEqual(model_bench.disk_scratch("/var/tmp"), Path("/var/tmp"))

    def test_custom_workloads(self):
        rows = model_bench.workloads("fresh-p128,cont-p64-at-240,decode-5-at-360", 128)
        self.assertEqual(
            [(w.prompt, w.count, w.decode) for w in rows],
            [(128, 128, False), (304, 64, False), (360, 5, True)],
        )
        for spec in ("fresh-p129", "decode-1-at-0", "fresh-p2,fresh-p2", "bad"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                model_bench.workloads(spec, 128)

    def test_chunked_prefill_scores_only_the_requested_suffix(self):
        (row,) = model_bench.workloads("cont-p320-at-2048", 128, chunk_prefill=True)
        model = model_bench.NativeModel.__new__(model_bench.NativeModel)
        model.chunk = 128
        launches = []

        def score_epoch(epoch, ids):
            launches.append((epoch.position, epoch.count))
            return dict(
                ms=epoch.count / 8,
                tokens=[epoch.prompt],
                windows=[epoch.name],
                timed_state_restore_dispatches=0,
                dirty_reset={"passed": True},
            )

        model.score_epoch = score_epoch
        result = model.score(row, [])
        self.assertEqual(launches, [(2048, 128), (2176, 128), (2304, 64)])
        self.assertEqual(result["ms"], 40)
        self.assertEqual(result["tokens"], [2368])
        self.assertEqual(result["prefill_chunk_count"], 3)
        self.assertEqual(result["timed_state_restore_dispatches"], 0)
        self.assertEqual(len(result["windows"]), 3)

    def test_dry_runs_are_offline_and_large_is_explicit(self):
        common = [
            "--dry-run",
            "--scratch-dir",
            "/var/tmp",
            "--output-dir",
            str(self.root / "never"),
        ]
        with (
            patch.object(model_bench.packs, "local_checkpoint", return_value=None),
            patch.object(
                model_bench.packs, "fetch_checkpoint", side_effect=AssertionError
            ),
            patch.object(model_bench, "NativeModel", side_effect=AssertionError),
        ):
            for suffix, count in (
                ([], 6),
                (["--pack", "large", "--fetch"], 5),
                (["--model", "minicpm3"], 1),
            ):
                stdout = StringIO()
                with redirect_stdout(stdout):
                    self.assertEqual(model_bench.main(common + suffix), 0)
                self.assertEqual(len(json.loads(stdout.getvalue())["models"]), count)
        self.assertFalse((self.root / "never").exists())

    def test_platform_target_device_and_fetch_plan(self):
        stdout = StringIO()
        with (
            redirect_stdout(stdout),
            patch.object(model_bench.packs, "local_checkpoint", return_value=None),
        ):
            model_bench.main(
                [
                    "--dry-run",
                    "--model",
                    "minicpm3",
                    "--fetch",
                    "--platform",
                    "spirv",
                    "--target",
                    "spirv:vulkan",
                    "--device",
                    "vulkan://0",
                    "--model-dir",
                    str(self.root),
                ]
            )
        plan = json.loads(stdout.getvalue())
        self.assertEqual(
            (plan["platform"], plan["target"], plan["device"]),
            ("spirv", "spirv:vulkan", "vulkan://0"),
        )
        self.assertIsNone(plan["models"][0]["gguf"])
        self.assertIn("https://huggingface.co/", plan["models"][0]["fetch"]["url"])

    def test_vulkan_defaults_separate_offline_profile_from_device(self):
        output = StringIO()
        with redirect_stdout(output):
            status = model_bench.main(
                ["--dry-run", "--model", "gemma3-1b", "--device=vulkan"]
            )
        self.assertEqual(status, 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["platform"], "spirv")
        self.assertEqual(plan["target"], model_bench.SPIRV_OFFLINE_TARGET)
        self.assertEqual(plan["device"], "vulkan")

    def test_device_lost_when_successful_invocation_hides_ring_reset(self):
        native = model_bench.NativeModel.__new__(model_bench.NativeModel)
        native.opts = Mock(check_amdgpu_resets=True)
        native.run = Mock(return_value=Path("accepted.json"))
        with patch.object(
            model_native,
            "kernel_journal",
            side_effect=[
                "-- cursor: before\n",
                "amdgpu 0000:c4:00.0: ring comp_1.0.1 timeout, signaled seq=7",
            ],
        ):
            with self.assertRaisesRegex(
                ValueError, "VK_ERROR_DEVICE_LOST.*sample discarded"
            ):
                native.run_device(["loom-benchmark"], Path("."), "measure")
        native.run.assert_called_once()
        with patch.object(
            model_native,
            "kernel_journal",
            side_effect=[
                "-- cursor: before\n",
                "audit: unrelated warning",
            ],
        ):
            self.assertEqual(
                native.run_device(["loom-benchmark"], Path("."), "measure"),
                Path("accepted.json"),
            )

    def test_report_quantifies_parity_and_matched_delta(self):
        cont, dec = model_bench.workloads("cont-p512-at-2048,decode-2-at-512", 512)
        reference = {
            "ms": 5,
            "samples": [
                {"warmup": True, "tokens": [9]},
                {"warmup": False, "tokens": [1, 2, 4]},
            ],
        }
        native = {"ms": 4, "tokens": [1, 2, 3], "dirty_reset": {"passed": True}}
        decoded = model_bench.summarize_row(dec, native, [reference, reference])
        self.assertEqual(decoded["speedup"], 1.25)
        self.assertEqual(decoded["token_mismatches"][0]["index"], 2)
        base = dict(
            model="test",
            platform="spirv",
            target="spirv:vulkan",
            device="vulkan://0",
            context=4096,
            prefill_capacity=512,
            prompt_sha256="aaa",
            gguf_sha256="bbb",
        )
        out = {**base, **decoded}
        md = model_bench.render([out], [{**out, "loom_ms": 8}])
        self.assertIn("-50.0%", md)
        self.assertIn("index 2, Loom 3, reference 4", md)
        self.assertNotIn(
            "-50.0%",
            model_bench.render([out], [{**out, "loom_ms": 8, "gguf_sha256": "ccc"}]),
        )
        prefill = model_bench.summarize_row(
            cont,
            {"ms": 4, "tokens": [1]},
            [{"ms": 100, "samples": []}, {"ms": 120, "samples": []}],
        )
        self.assertIsNone(prefill["speedup"])
        self.assertEqual(prefill["reference_cold_prefill_ms"], 110)

    def test_reference_context_gap_and_cleanup(self):
        rows = model_bench.workloads("fresh-p1,decode-1-at-2", 512)
        opts = model_bench.parser().parse_args(
            ["--llama-server", "llama-server", "--reference-backend", "cpu"]
        )
        server = Mock()
        server.poll.return_value = None
        calls = []

        def request(url, payload=None):
            if payload is None:
                return {"status": "ok"}
            calls.append(payload)
            if len(payload["prompt"]) == 2:
                raise HTTPError(
                    url,
                    400,
                    "context",
                    None,
                    BytesIO(b"request exceeds the available context size"),
                )
            return {
                "tokens": [3],
                "timings": {"cache_n": 0, "prompt_n": 1, "prompt_ms": 2.0},
            }

        with (
            patch.object(model_bench, "_port", return_value=14080),
            patch.object(model_bench, "_request", side_effect=request),
            patch.object(
                model_bench.subprocess, "Popen", return_value=server
            ) as launch,
        ):
            result = model_bench.reference_window(
                opts, self.root / "m.gguf", [2, 4], rows, 4096, self.root / "server.log"
            )
        self.assertEqual(result["fresh-p1"]["ms"], 2.0)
        self.assertEqual(len(result["fresh-p1"]["samples"]), 4)
        self.assertIn("exceeds", result["decode-1-at-2"]["gap"])
        self.assertEqual(calls[0]["prompt"], [2])
        self.assertEqual(calls[-1]["prompt"], [2, 4])
        self.assertFalse(calls[0]["cache_prompt"])
        self.assertTrue(calls[0]["ignore_eos"])
        self.assertIn("none", launch.call_args.args[0])
        server.terminate.assert_called_once()
        server.wait.assert_called_once()

    def test_wrapper_restore_is_proof_only(self):
        args = ("generated.model_decode_epoch", (), (16, 32, 64), 3, 512, True)
        timing = sequence_source(*args)
        self.assertNotIn("%a7,%a", timing)
        self.assertNotIn("kernel.launch @model_bench.poison", timing)
        self.assertEqual(
            timing.count("command.launch @generated.model_decode_epoch"), 3
        )
        proof = sequence_source(
            args[0], (256, 16, 32, 2048, 64, 80), *args[2:], trace=True, poison=True
        )
        self.assertEqual(proof.count("kernel.launch @model_bench.poison"), 3)
        self.assertEqual(proof.count("%a7,%a"), 6)

    def test_sparse_snapshot_bitwise(self):
        inputs = [self.root / "state1.npy", self.root / "state2.npy"]
        parts = [
            b"guard" + b"\0" * (1024**2 * 2) + b"sentinel",
            b"metadata" + bytes(range(128)),
        ]
        for path, value in zip(inputs, parts, strict=True):
            save(path, value)
        snapshot = self.root / "snapshot.npy"
        _snapshot(snapshot, inputs)
        self.assertEqual(
            hashlib.sha256(load(snapshot)).digest(),
            hashlib.sha256(b"".join(parts)).digest(),
        )


class ReferenceCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        mocks.enter_context(patch.dict(os.environ, {"LOOM_BENCH_REF_CACHE": ""}))
        self.directory = self.root / "baselines"
        self.gguf = self.root / "checkpoint.gguf"
        self.gguf.write_bytes(b"model-a")
        self.binary = self.root / "llama-server"
        self.binary.write_bytes(b"server-a")
        self.prompt = self.root / "prompt.json"
        self.prompt.write_text("[1, 2]")
        self.output_number = 0
        self.events = []
        self.ms = 8.0
        self.reference_gap = False
        self.last_native_token = None
        self.vocabulary = 10
        mocks.enter_context(patch.object(model_bench, "_tools"))
        mocks.enter_context(
            patch.object(model_bench, "reference_window", side_effect=self.reference)
        )
        mocks.enter_context(
            patch.object(model_bench, "NativeModel", side_effect=self.native)
        )
        mocks.enter_context(
            patch.object(model_bench.subprocess, "Popen", side_effect=AssertionError)
        )

    def reference(self, opts, gguf, ids, rows, context, log, *, extra_flags=()):
        arm = log.stem.removeprefix("reference-")
        self.events.append((arm, [row.name for row in rows]))
        if opts.reference_backend == "none":
            return {row.name: {"gap": "Reference disabled"} for row in rows}
        if self.reference_gap:
            return {row.name: {"gap": "unsupported context"} for row in rows}
        ms = self.ms + (2 if arm == "after" else 0)
        results = {}
        for row in rows:
            request = model_bench._reference_request(row, ids)
            samples = [
                {
                    "ms": ms,
                    "tokens": list(range(1, request["n_predict"] + 1)),
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": row.prompt,
                        "prompt_ms": ms,
                        "predicted_ms": ms * row.count,
                    },
                    "warmup": i == 0,
                }
                for i in range(4)
            ]
            results[row.name] = dict(
                ms=ms,
                samples=samples,
                request=request,
                argv=model_bench._reference_server_flags(opts, context, extra_flags),
            )
        return results

    def native(self, opts, gguf, directory, context):
        def score(row, ids):
            tokens = list(range(1, (row.count + 2) if row.decode else 2))
            if self.last_native_token is not None:
                tokens[-1] = self.last_native_token
            return {"ms": 4.0, "tokens": tokens, "dirty_reset": {"passed": True}}

        self.events.append(("native", None))
        return Mock(layout={"vocabulary": self.vocabulary}, score=score)

    def run_model(self, *extra, cache=True, workloads="fresh-p1"):
        self.events.clear()
        self.output_number += 1
        output = self.root / f"run-{self.output_number}"
        argv = [
            f"--gguf={self.gguf}",
            f"--prompt-ids={self.prompt}",
            f"--llama-server={self.binary}",
            f"--workloads={workloads}",
            "--prefill-capacity=4",
            "--context-capacity=64",
            f"--scratch-dir={self.root}",
            "--unsafe-allow-tmpfs",  # This test uses tiny mocked checkpoints.
            f"--output-dir={output}",
        ]
        if cache:
            argv.append(f"--reference-cache-dir={self.directory}")
        self.assertEqual(model_bench.main([*argv, *extra]), 0)
        return [
            json.loads(line)
            for line in (output / "results.jsonl").read_text().splitlines()
        ]

    def test_vulkan_prefill_device_loss_invalidates_the_run(self):
        self.prompt.write_text(json.dumps([1] * 512))
        rows = model_bench.workloads("fresh-p512,decode-1-at-512", 512)
        opts = model_bench.parser().parse_args(
            [
                f"--gguf={self.gguf}",
                f"--prompt-ids={self.prompt}",
                "--platform=spirv:vulkan1.3+coopmat+coop-experts",
                "--device=vulkan",
                "--reference-backend=none",
                "--prefill-capacity=512",
                "--context-capacity=4096",
            ]
        )
        failure = "vkQueueSubmit2 VK_ERROR_DEVICE_LOST"
        score = Mock(side_effect=ValueError(failure))
        with patch.object(
            model_bench,
            "NativeModel",
            return_value=Mock(layout={"vocabulary": 10}, score=score),
        ):
            records = model_bench._run_model(
                opts, None, rows, self.directory, self.root
            )

        score.assert_called_once_with(rows[0], [1] * 512)
        self.assertIn(failure, records[0]["error"])
        self.assertIn("--chunk-prefill", model_bench.render(records))
        self.assertIn("--prefill-capacity", records[0]["error"])
        self.assertNotIn("native", records[0])
        self.assertIn("preceding native workload lost", records[1]["gap"])

    def test_cache_hit_preserves_both_bookends_and_compares_cached_tokens(self):
        fresh = self.run_model()[0]
        self.assertEqual(
            self.events,
            [("before", ["fresh-p1"]), ("native", None), ("after", ["fresh-p1"])],
        )
        self.assertFalse(fresh["reference_cached"])
        self.last_native_token = 2
        hit = self.run_model()[0]
        self.assertEqual(self.events, [("native", None)])
        self.assertTrue(hit["reference_cached"])
        self.assertEqual(hit["reference_cache_key"], fresh["reference_cache_key"])
        self.assertEqual(hit["reference"], fresh["reference"])
        self.assertEqual(hit["reference_ms"], 9.0)
        self.assertEqual(hit["token_comparisons"], 6)
        self.assertEqual(len(hit["token_mismatches"]), 6)
        self.assertIn("9.000 cached", model_bench.render([hit]))

    def test_default_still_runs_live_bookends_even_with_a_matching_record(self):
        self.run_model()
        row = self.run_model(cache=False)[0]
        self.assertEqual([arm for arm, _ in self.events], ["before", "native", "after"])
        self.assertNotIn("reference_cached", row)
        self.assertNotIn("reference_cache_key", row)

    def test_cache_misses_when_identity_changes(self):
        baseline = self.run_model()[0]["reference_cache_key"]
        cases = [
            ("server flags", ["--reference-device=Vulkan1"], None, None),
            ("backend", ["--reference-backend=cpu"], None, None),
            ("prefill capacity", ["--prefill-capacity=8"], None, None),
            ("context capacity", ["--context-capacity=128"], None, None),
            ("binary contents", [], self.binary, b"server-b"),
            ("checkpoint contents", [], self.gguf, b"model-b"),
            ("prompt contents", [], self.prompt, b"[3, 2]"),
        ]
        for label, options, path, replacement in cases:
            with self.subTest(label=label):
                original = path.read_bytes() if path else None
                try:
                    if path:
                        path.write_bytes(replacement)
                    row = self.run_model(*options)[0]
                    self.assertFalse(row["reference_cached"])
                    self.assertNotEqual(row["reference_cache_key"], baseline)
                    self.assertEqual(
                        [arm for arm, _ in self.events], ["before", "native", "after"]
                    )
                finally:
                    if path:
                        path.write_bytes(original)
        with patch.dict(os.environ, {"LLAMA_ARG_THREADS": "2"}):
            row = self.run_model()[0]
        self.assertFalse(row["reference_cached"])
        self.assertNotEqual(row["reference_cache_key"], baseline)

    def test_rocm_and_vulkan_use_separate_cache_keys(self):
        vulkan = self.run_model()[0]["reference_cache_key"]
        rocm = self.run_model("--reference-backend=rocm")[0]
        self.assertFalse(rocm["reference_cached"])
        self.assertNotEqual(rocm["reference_cache_key"], vulkan)
        self.assertEqual([arm for arm, _ in self.events], ["before", "native", "after"])

    def test_mixed_hits_measure_only_missing_workloads(self):
        fresh = self.run_model()[0]
        decoded, reused = self.run_model(workloads="decode-2-at-2,fresh-p1")
        self.assertFalse(decoded["reference_cached"])
        self.assertTrue(reused["reference_cached"])
        self.assertEqual(reused["reference_cache_key"], fresh["reference_cache_key"])
        self.assertEqual(
            self.events,
            [
                ("before", ["decode-2-at-2"]),
                ("native", None),
                ("after", ["decode-2-at-2"]),
            ],
        )

    def test_lfm25_kv512_vulkan_reference_uses_a_separate_f32_key_cache(self):
        model = next(
            m for m in model_bench.packs.load()["models"] if m["id"] == "lfm2.5-24b"
        )
        ids = model["raw_prompt_ids_2048"]
        self.prompt.write_text(json.dumps(ids))
        self.vocabulary = max(ids) + 1
        options = ("--prefill-capacity=512", "--context-capacity=4096")
        workload = "decode-32-at-512"
        historical = self.run_model(*options, workloads=workload)[0]
        with patch.object(
            model_bench, "LFM25_E5_GGUF_SHA256", hashlib.sha256(b"model-a").hexdigest()
        ):
            pinned, other = self.run_model(
                *options, workloads=workload + ",decode-32-at-2048"
            )
            self.assertEqual(
                self.events,
                [
                    ("before-pinned", [workload]),
                    ("before", ["decode-32-at-2048"]),
                    ("native", None),
                    ("after-pinned", [workload]),
                    ("after", ["decode-32-at-2048"]),
                ],
            )
            self.assertFalse(pinned["reference_cached"])
            self.assertNotEqual(
                pinned["reference_cache_key"], historical["reference_cache_key"]
            )
            for window in pinned["reference"]:
                self.assertEqual(
                    window["argv"][-4:],
                    ["--cache-type-k", "f32", "--cache-type-v", "f16"],
                )
            for window in other["reference"]:
                self.assertNotIn("--cache-type-k", window["argv"])
            self.assertTrue(
                self.run_model(*options, workloads=workload)[0]["reference_cached"]
            )
            rocm = self.run_model(
                *options, "--reference-backend=rocm", workloads=workload
            )[0]
            self.assertNotIn("--cache-type-k", rocm["reference"][0]["argv"])
            ids[0] = (ids[0] + 1) % self.vocabulary
            self.prompt.write_text(json.dumps(ids))
            different_prompt = self.run_model(*options, workloads=workload)[0]
            self.assertNotIn("--cache-type-k", different_prompt["reference"][0]["argv"])

    def test_live_telemetry_bypasses_existing_cache(self):
        self.run_model()
        live = self.run_model("--reference-telemetry", "/sclk", "/power")[0]
        self.assertEqual(
            self.events,
            [("before", ["fresh-p1"]), ("native", None), ("after", ["fresh-p1"])],
        )
        self.assertNotIn("reference_cached", live)
        self.assertTrue(self.run_model()[0]["reference_cached"])

    def test_prompt_suffix_outside_workload_keeps_cached_reference(self):
        self.run_model()
        self.prompt.write_text("[1, 7]")
        hit = self.run_model()[0]
        self.assertEqual(self.events, [("native", None)])
        self.assertTrue(hit["reference_cached"])

    def test_disabled_reference_does_not_read_or_create_a_cache(self):
        row = self.run_model("--reference-backend=none")[0]
        self.assertNotIn("reference_cache_key", row)
        self.assertFalse(self.directory.exists())

    def test_corrupt_and_mismatched_cache_recovery(self):
        row = self.run_model()[0]
        path = self.directory / (row["reference_cache_key"] + ".json")
        valid = json.loads(path.read_text())

        def alter_record(record, kind):
            if kind == "checksum":
                record["payload"]["windows"][0]["samples"][0]["tokens"] = [3]
            elif kind == "tokens":
                record["payload"]["windows"][0]["samples"][0]["tokens"] = ["invalid"]
                record["sha256"] = model_bench._json_digest(
                    record["payload"], sort_keys=True
                )
            else:
                record["payload"]["identity"]["workload"] = "fresh-p2"
                record["sha256"] = model_bench._json_digest(
                    record["payload"], sort_keys=True
                )
            return json.dumps(record)

        for kind in ("invalid JSON", "checksum", "tokens", "identity"):
            with self.subTest(kind=kind):
                path.write_text(
                    "{"
                    if kind == "invalid JSON"
                    else alter_record(json.loads(json.dumps(valid)), kind)
                )
                fresh = self.run_model()[0]
                self.assertFalse(fresh["reference_cached"])
                self.assertEqual(
                    fresh["reference_cache_key"], row["reference_cache_key"]
                )
                self.assertTrue(self.run_model()[0]["reference_cached"])

    def test_refresh_replaces_both_windows(self):
        original = self.run_model()[0]
        self.ms = 20.0
        refreshed = self.run_model("--refresh-reference-cache")[0]
        self.assertEqual([arm for arm, _ in self.events], ["before", "native", "after"])
        self.assertFalse(refreshed["reference_cached"])
        self.assertEqual(
            refreshed["reference_cache_key"], original["reference_cache_key"]
        )
        self.assertEqual(refreshed["reference_ms"], 21.0)
        self.assertEqual(self.run_model()[0]["reference"], refreshed["reference"])

    def test_gaps_are_not_cached_and_failed_refresh_keeps_good_record(self):
        self.reference_gap = True
        missing = self.run_model()[0]
        self.assertFalse(missing["reference_cached"])
        self.assertIsNone(missing["reference_ms"])
        self.assertFalse(self.directory.exists())
        self.reference_gap = False
        good = self.run_model()[0]
        self.reference_gap = True
        self.run_model("--refresh-reference-cache")
        hit = self.run_model()[0]
        self.assertTrue(hit["reference_cached"])
        self.assertEqual(hit["reference"], good["reference"])

    def test_reference_batch_is_independent_and_part_of_the_cache_identity(self):
        default = self.run_model()[0]
        overridden = self.run_model("--reference-batch-size=512")[0]
        self.assertEqual(overridden["prefill_capacity"], default["prefill_capacity"])
        self.assertEqual(overridden["reference_batch_size"], 512)
        self.assertNotEqual(
            overridden["reference_cache_key"], default["reference_cache_key"]
        )
        self.assertFalse(overridden["reference_cached"])
        replay = self.run_model("--reference-batch-size=512", "--prefill-capacity=8")[0]
        self.assertEqual(
            replay["reference_cache_key"], overridden["reference_cache_key"]
        )
        self.assertTrue(replay["reference_cached"])

        opts = model_bench.parser().parse_args(
            ["--prefill-capacity=128", "--reference-batch-size=512"]
        )
        flags = model_bench._reference_server_flags(opts, 4096)
        self.assertEqual(flags[flags.index("--batch-size") + 1], "512")
        self.assertEqual(flags[flags.index("--ubatch-size") + 1], "512")

    def test_environment_cache_directory_and_explicit_override(self):
        with patch.dict(os.environ, {"LOOM_BENCH_REF_CACHE": str(self.directory)}):
            initial = self.run_model(cache=False)[0]
            self.assertTrue(self.run_model(cache=False)[0]["reference_cached"])
            override = self.root / "override"
            fresh = self.run_model(f"--reference-cache-dir={override}")[0]
        self.assertFalse(fresh["reference_cached"])
        self.assertEqual(fresh["reference_cache_key"], initial["reference_cache_key"])
        self.assertTrue((override / (fresh["reference_cache_key"] + ".json")).is_file())


if __name__ == "__main__":
    unittest.main()
