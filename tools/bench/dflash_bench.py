# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Measure serial paired DFlash completions or use profile-verifier for dispatch timing."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, route, timeout, *, payload=None, headers=None):
    headers = dict(headers or {})
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    try:
        with urlopen(Request(base + route, body, headers), timeout=timeout) as reply:
            return reply.read()
    except HTTPError as error:
        detail = error.read(4096).decode(errors="replace")
        raise ValueError(f"{route}: HTTP {error.code}: {detail}") from error


class History:
    """Follow the bounded model log without attributing other requests' spans."""

    def __init__(self, base, model, timeout):
        self.base = base
        self.headers = {"X-Loom-Model": model}
        self.timeout = timeout
        self.cursor = None

    def drain(self):
        records = []
        # A response contains at most one page, even if the ring holds more.
        while True:
            headers = dict(self.headers)
            if self.cursor is not None:
                headers["X-Loom-Cursor"] = self.cursor
            raw = request(self.base, "/logz", self.timeout, headers=headers)
            stream, *page, footer = [json.loads(line) for line in raw.splitlines()]
            cursor = footer["value"]
            if cursor == self.cursor and int(cursor.rsplit(":", 1)[1]) < stream["head"]:
                raise ValueError("Serve telemetry cursor did not advance")
            self.cursor = cursor
            records.extend(page)
            if int(self.cursor.rsplit(":", 1)[1]) >= stream["head"]:
                return records


def checked_counts(reply, limit):
    usage = reply["usage"]
    count = usage["completion_tokens"]
    if not 0 < count <= limit or usage["prompt_tokens"] <= 0:
        raise ValueError(
            f"expected nonempty prefill and up to {limit} generated tokens: {usage}"
        )
    finish = reply["choices"][0]["finish_reason"]
    if finish not in ("stop", "length") or (count < limit and finish != "stop"):
        raise ValueError(
            f"incomplete completion: {count}/{limit} tokens, finish={finish}"
        )
    if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise ValueError("benchmark prompt reused cached tokens")
    return usage["prompt_tokens"], count


def phase_breakdown(reply, records):
    """Count proposal, verification and catch-up work from completed spans.

    Serve reports one duration for a cohort, which can include multiple phases.
    Accepted target inputs (including the anchor) feed the draft catch-up stage.
    """
    request_id = int(reply["id"].removeprefix("loom-"))
    spans = [
        row
        for row in records
        if row["event"] == "span" and row["request"] == request_id
    ]
    usage = reply["usage"]
    if sum(row["output_tokens"] for row in spans) != usage["completion_tokens"]:
        return None
    if not spans or spans[0]["position"] != 0 or spans[0]["kind"] != "prefill":
        raise ValueError(f"completion {request_id} did not start with fresh prefill")
    epochs = {row["epoch"]: row for row in records if row["event"] == "epoch"}
    owners = {row["epoch"] for row in spans}
    if not owners <= epochs.keys():
        return None
    verified = [row for row in spans if row["verification_epochs"]]
    spec_epochs = {row["epoch"] for row in verified}
    if any(row["proposed_tokens"] is None for row in spans):
        raise ValueError(f"completion {request_id} has unknown proposal counts")
    proposed = sum(row["proposed_tokens"] for row in spans)
    rounds = sum(row["verification_epochs"] for row in verified)
    catch_up = sum(row["consumed_tokens"] - row["known_tokens"] for row in verified)
    accepted = catch_up - rounds
    if not 0 <= accepted <= proposed:
        raise ValueError(f"completion {request_id} has inconsistent draft counts")
    timings = reply["timings"]
    if proposed and (timings.get("draft_n"), timings.get("draft_n_accepted")) != (
        proposed,
        accepted,
    ):
        raise ValueError(f"completion {request_id} response and telemetry disagree")
    return {
        "proposed_tokens": proposed,
        "accepted_tokens": accepted,
        "verification_rounds": rounds,
        "verified_span_output_tokens": sum(row["output_tokens"] for row in verified),
        "verified_catch_up_inputs": catch_up,
        "speculative_cohort_ns": sum(
            epochs[epoch]["model_ns"] for epoch in spec_epochs
        ),
        "other_cohort_ns": sum(
            epochs[epoch]["model_ns"] for epoch in owners - spec_epochs
        ),
    }


def verifier_dispatches(records):
    """Separate target-forward GPU dispatch time from adaptation and acceptance."""
    submissions = defaultdict(list)
    for row in records:
        if row["type"] == "dispatch_event":
            key = tuple(
                row[field]
                for field in (
                    "session_id",
                    "physical_device_ordinal",
                    "queue_ordinal",
                    "submission_id",
                    "command_buffer_id",
                )
            )
            submissions[key].append(row)

    results = []
    for key, dispatches in submissions.items():
        ordered = sorted(dispatches, key=lambda row: row["command_index"])
        start = None
        for index, row in enumerate(ordered):
            if row["key"] == "loom_port.dflash.adapt_target":
                start = index
            if row["key"] != "qwen38_accept_spans" or start is None:
                continue
            target = ordered[start + 1 : index]
            window = ordered[start : index + 1]
            start = None
            # Incomplete or filtered captures must not look like valid timings.
            if not target or not all(
                sample["valid"] and sample.get("duration_ns") is not None
                for sample in window
            ):
                continue
            event_ids = [sample["event_id"] for sample in window]
            if event_ids != list(range(event_ids[0], event_ids[0] + len(window))):
                continue
            experts = [
                sample for sample in target if sample["key"].startswith("llm.experts.")
            ]
            results.append(
                {
                    "session_id": key[0],
                    "physical_device_ordinal": key[1],
                    "queue_ordinal": key[2],
                    "submission_id": key[3],
                    "command_buffer_id": key[4],
                    "target_forward_dispatches": len(target),
                    "target_forward_dispatch_ns": sum(
                        sample["duration_ns"] for sample in target
                    ),
                    "expert_dispatches": len(experts),
                    "expert_dispatch_ns": sum(
                        sample["duration_ns"] for sample in experts
                    ),
                    "adapt_dispatch_ns": window[0]["duration_ns"],
                    "accept_dispatch_ns": row["duration_ns"],
                }
            )
    return results


def profile_verifier(argv):
    parser = argparse.ArgumentParser(
        prog="dflash-bench profile-verifier",
        description="Report verifier dispatch timing from iree-profile dispatch --dispatch_events --format=jsonl.",
    )
    parser.add_argument("capture", type=Path)
    opts = parser.parse_args(argv)
    try:
        with opts.capture.open() as source:
            results = verifier_dispatches(json.loads(line) for line in source)
        if not results:
            raise ValueError(
                "capture contains no complete verifier target-forward window"
            )
        for row in results:
            print(json.dumps(row))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"dflash-bench: {error}", file=sys.stderr)
        return 1
    return 0


def sample_gpu(directory):
    if directory is None:
        return {}
    paths = {"sclk": directory / "pp_dpm_sclk"}
    paths.update(
        (f"{path.parent.name}_power_w", path)
        for path in sorted(directory.glob("hwmon/hwmon*/power1_average"))
    )
    sample = {}
    for key, path in paths.items():
        try:
            value = path.read_text().strip()
        except OSError:
            continue
        if key == "sclk":
            sample[key] = next(
                (line.strip() for line in value.splitlines() if "*" in line), value
            )
        else:
            sample[key] = int(value) / 1_000_000
    return sample


def completion(history, prompt, model, limit, timeout, gpu, executor):
    history.drain()  # Start at the current head before sending the request.
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": limit,
        "temperature": 0,
        "seed": 1,
    }

    def send():
        start = time.monotonic()
        raw = request(history.base, "/v1/completions", timeout, payload=payload)
        return json.loads(raw), time.monotonic() - start

    pending = executor.submit(send)
    records = []
    samples = []
    next_sample = 0
    received = None
    while True:
        if time.monotonic() >= next_sample:
            sample = sample_gpu(gpu)
            if sample:
                samples.append(sample)
            next_sample = time.monotonic() + 0.2
        page = history.drain()
        if any(row["event"] == "gap" for row in page):
            raise ValueError("Serve telemetry gap while measuring a completion")
        records.extend(row for row in page if row["event"] in ("span", "epoch"))
        if pending.done():
            reply, elapsed = pending.result()
            if received is None:
                prompt_tokens, generated = checked_counts(reply, limit)
                received = time.monotonic()
            phases = phase_breakdown(reply, records)
            if phases is not None:
                choice = reply["choices"][0]
                return {
                    "seconds": elapsed,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": generated,
                    "text": choice["text"],
                    "finish_reason": choice["finish_reason"],
                    "timings": reply["timings"],
                    "gpu_samples": samples,
                    **phases,
                }
            if time.monotonic() - received > min(5, timeout):
                raise ValueError(f"incomplete Serve telemetry for {reply['id']}")
        time.sleep(0.05)


def signature(row):
    return row["text"], row["prompt_tokens"], row["output_tokens"], row["finish_reason"]


def summarize(rows):
    seconds = sum(row["seconds"] for row in rows)
    tokens = sum(row["output_tokens"] for row in rows)
    breakdown = {
        key: sum(row[key] for row in rows)
        for key in (
            "proposed_tokens",
            "accepted_tokens",
            "verification_rounds",
            "verified_span_output_tokens",
            "verified_catch_up_inputs",
            "speculative_cohort_ns",
            "other_cohort_ns",
        )
    }
    proposed = breakdown["proposed_tokens"]
    rounds = breakdown["verification_rounds"]
    return {
        "requests": len(rows),
        "seconds": seconds,
        "output_tokens": tokens,
        "end_to_end_tokens_per_second": tokens / seconds,
        "acceptance_rate": (
            breakdown["accepted_tokens"] / proposed if proposed else None
        ),
        "proposals_per_verification": proposed / rounds if rounds else None,
        "output_tokens_per_verified_round": (
            breakdown["verified_span_output_tokens"] / rounds if rounds else None
        ),
        **breakdown,
    }


def process_disk_read_bytes(pid):
    """Read the process-accounted Linux storage byte counter if available."""
    try:
        for line in Path(f"/proc/{pid}/io").read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key == "read_bytes":
                return int(value)
    except (OSError, ValueError):
        pass
    return None


@contextmanager
def server(binary, package, device, model, log, startup_timeout):
    command = [
        str(binary),
        f"--model={package}",
        f"--device={device}",
        "--listen=127.0.0.1:0",
    ]
    if device != "task":
        command.extend(
            [
                "--pool_backing=elastic",
                "--memory_bytes=88gib",
                "--weight_slab_bytes=256mib",
                "--state_slab_bytes=256mib",
            ]
        )
    with log.open("w") as output, log.open() as lines:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + startup_timeout
            base = None
            while process.poll() is None and time.monotonic() < deadline:
                if base is None:
                    for line in lines:
                        if line.startswith('{"event":"ready"'):
                            base = "http://" + json.loads(line)["address"]
                            break
                if base is not None:
                    status = json.loads(
                        request(base, "/v1/status", min(5, startup_timeout))
                    )
                    for entry in status["data"]:
                        if entry["id"] != model:
                            continue
                        state = entry["loom"]
                        if state["registration"] == "failed":
                            raise ValueError(
                                f"{model} registration failed: {state.get('error')}"
                            )
                        if state["registration"] == "ready":
                            yield base, process.pid
                            return
                time.sleep(0.1)
            raise ValueError(f"Serve failed to become ready; see {log}")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def run_arm(opts, package, prompt, dirty, *, paired):
    manifest = json.loads(package.read_text())
    definition = manifest["definition"]
    if (
        definition.get("kind") != "text"
        or definition.get("rows") != 1
        or definition.get("max_sessions") != 1
        or definition.get("prefix_cache_capacity") != 0
        or definition.get("session_cache_capacity") != 0
    ):
        raise ValueError("use one text deployment, one row/session and disabled caches")
    depth = definition.get("draft_depth", 0)
    if bool(depth) != paired:
        raise ValueError(
            "paired package must enable drafting and baseline must disable it"
        )
    log = opts.log_dir / ("paired-server.log" if paired else "baseline-server.log")
    model = manifest["name"]
    gpu_sysfs = opts.gpu_sysfs if opts.device != "task" else None
    registration_start = time.monotonic()
    with server(
        opts.loom_serve, package, opts.device, model, log, opts.startup_timeout
    ) as (base, pid):
        registration_seconds = time.monotonic() - registration_start
        history = History(base, model, min(5, opts.timeout))
        with ThreadPoolExecutor(max_workers=1) as executor:

            def measure(text, limit):
                return completion(
                    history, text, model, limit, opts.timeout, gpu_sysfs, executor
                )

            before_reads = process_disk_read_bytes(pid)
            cold = measure(prompt, 1)
            after_reads = process_disk_read_bytes(pid)
            cold_disk_read_bytes = (
                after_reads - before_reads
                if before_reads is not None
                and after_reads is not None
                and after_reads >= before_reads
                else None
            )
            # Preserve admission and first-request costs outside sustained scores.
            rows = [measure(prompt, opts.output_tokens) for _ in range(opts.requests)]
            for row in rows[1:]:
                if signature(row) != signature(rows[0]):
                    raise ValueError(
                        "greedy output changed during sustained measurement"
                    )
            dirty_row = measure(dirty, opts.output_tokens)
            replay = measure(prompt, opts.output_tokens)
            if signature(replay) != signature(rows[0]):
                raise ValueError("greedy output changed after dirty reset")
    aggregate = summarize(rows)
    if paired and not aggregate["proposed_tokens"]:
        raise ValueError("paired run made no draft proposals")
    if not paired and aggregate["proposed_tokens"]:
        raise ValueError("standalone baseline made draft proposals")
    return {
        "package": str(package),
        "draft_depth": depth,
        "cold_start": {
            "registration_seconds": registration_seconds,
            "first_request": cold,
            "process_disk_read_bytes": cold_disk_read_bytes,
        },
        "aggregate": aggregate,
        "dirty_reset": {
            "exact_text_and_usage": True,
            "dirty_prompt_tokens": dirty_row["prompt_tokens"],
        },
        "samples": rows,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["profile-verifier"]:
        return profile_verifier(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loom-serve", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True, help="paired model.json")
    parser.add_argument("--baseline-package", type=Path, help="standalone model.json")
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--dirty-prompt-file", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--device", default="amdgpu://0")
    parser.add_argument(
        "--gpu-sysfs", type=Path, default=Path("/sys/class/drm/card1/device")
    )
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--startup-timeout", type=float, default=90)
    opts = parser.parse_args(argv)
    if min(opts.requests, opts.output_tokens, opts.timeout, opts.startup_timeout) <= 0:
        parser.error("counts and timeouts must be positive")
    try:
        prompt = opts.prompt_file.read_text()
        dirty = opts.dirty_prompt_file.read_text()
        if not prompt.strip() or not dirty.strip() or prompt.strip() == dirty.strip():
            raise ValueError(
                "supply distinct nonempty benchmark and dirty-reset prompts"
            )
        opts.log_dir.mkdir(parents=True, exist_ok=True)
        baseline = (
            run_arm(opts, opts.baseline_package.resolve(), prompt, dirty, paired=False)
            if opts.baseline_package
            else None
        )
        paired = run_arm(opts, opts.package.resolve(), prompt, dirty, paired=True)
        result = {"paired": paired}
        if baseline is not None:
            if signature(paired["samples"][0]) != signature(baseline["samples"][0]):
                raise ValueError("paired and standalone greedy completions differ")
            result.update(
                baseline=baseline,
                exact_baseline_text_and_usage=True,
                paired_speedup=paired["aggregate"]["end_to_end_tokens_per_second"]
                / baseline["aggregate"]["end_to_end_tokens_per_second"],
            )
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"dflash-bench: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
