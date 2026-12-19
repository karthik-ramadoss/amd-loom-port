# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Read-only APU telemetry for live reference prefill bookends."""

import math
from pathlib import Path
import re
from statistics import median
from threading import Event, Thread
from time import monotonic

SAMPLE_SECONDS = 0.012
STABLE_RUNS = 3
MAX_WARMUPS = 12
TOLERANCE = 0.10
FIELDS = ("sclk_mhz", "power_w", "cpu_load_1m")
_ACTIVE_CLOCK = re.compile(r"^\s*\d+:\s*(\d+(?:\.\d+)?)\s*Mhz\s*\*\s*$", re.I | re.M)


class PrefillTelemetry:
    def __init__(self, sclk, power):
        self.sclk = sclk
        self.power = power

    @staticmethod
    def _read(path, parse):
        try:
            value = parse(path.read_text())
            return value if math.isfinite(value) and value >= 0 else None
        except (OSError, ValueError, IndexError, AttributeError):
            return None

    def sample(self):
        return {
            "sclk_mhz": self._read(
                self.sclk, lambda text: float(_ACTIVE_CLOCK.search(text).group(1))
            ),
            "power_w": self._read(self.power, lambda text: int(text) / 1_000_000),
            "cpu_load_1m": self._read(
                Path("/proc/loadavg"), lambda text: float(text.split()[0])
            ),
        }

    def capture(self, run):
        stop = Event()
        points = []

        def poll():
            while not stop.is_set():
                now = monotonic()
                points.append((now, self.sample()))
                stop.wait(max(0, SAMPLE_SECONDS - (monotonic() - now)))

        worker = Thread(target=poll)
        start = monotonic()
        worker.start()
        try:
            result = run()
        finally:
            end = monotonic()
            stop.set()
            worker.join()
        return result, summarize_samples(start, end, points)


def summarize_samples(start, end, points):
    points = [(when, sample) for when, sample in points if start <= when <= end]
    timestamps = [start, *(when for when, _ in points), end]
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    summary = {
        "period_ms": SAMPLE_SECONDS * 1000,
        "request_ms": (end - start) * 1000,
        "samples": len(points),
        "missed_intervals": sum(
            max(0, math.floor(gap / SAMPLE_SECONDS + 0.5) - 1) for gap in gaps
        ),
        "max_sample_gap_ms": max(gaps) * 1000,
    }
    for field in FIELDS:
        values = [sample[field] for _, sample in points if sample[field] is not None]
        summary[field] = {
            "missing": len(points) - len(values),
            "min": min(values, default=None),
            "median": median(values) if values else None,
            "max": max(values, default=None),
        }
    return summary


def _within_tolerance(values):
    middle = median(values)
    return max(values) - min(values) <= TOLERANCE * middle


def instability(samples):
    """Return reasons a group of adjacent requests cannot qualify as stable."""
    telemetry = [sample["telemetry"] for sample in samples]
    if any(
        item["samples"] < STABLE_RUNS
        or item["missed_intervals"]
        or any(item[field]["missing"] for field in FIELDS)
        for item in telemetry
    ):
        return ["telemetry_gaps"]
    unstable = []
    if not _within_tolerance([sample["ms"] for sample in samples]):
        unstable.append("prompt_ms")
    unstable.extend(
        field
        for field in ("sclk_mhz", "power_w")
        if not _within_tolerance([item[field]["median"] for item in telemetry])
    )
    return unstable


def warm_prefill(run, score_count):
    """Warm the exact request, then retain a fixed score batch even if it drifts."""
    samples = []
    for _ in range(MAX_WARMUPS):
        samples.append(dict(run(), warmup=True))
        if len(samples) >= STABLE_RUNS and not instability(samples[-STABLE_RUNS:]):
            break
    else:
        return samples, None, ["warmup_limit", *instability(samples[-STABLE_RUNS:])]

    warm = samples[-STABLE_RUNS:]
    scored = [dict(run(), warmup=False) for _ in range(score_count)]
    reasons = instability(warm + scored)
    timing = None if reasons else median(sample["ms"] for sample in scored)
    return samples + scored, timing, reasons
