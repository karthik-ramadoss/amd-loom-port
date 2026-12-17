#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Thin production-op runner over the pinned Loom benchmark tools."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from tools.bench.core_suite import SUITES, select_cases
from tools.bench.exact_fixtures import generate_fixture, plan_fixture
from tools.bench.gguf_hotspots import operation_histogram, parse_report

DEFAULT_PEAKS = {"gfx1151": (24.6, 256.0)}
BENCHMARK_OVERLAY = (
    "lib/kernels/projection/testing/q1/role_subjects_fixtures.py",
    "lib/kernels/attention/testing/flash_h64_h128/BUILD.bazel",
    "lib/kernels/convolution/testing/checks.loom",
    "lib/kernels/convolution/testing/shortconv3_checks.loom",
    "lib/kernels/decoder/testing/kda_fixtures.py",
    "lib/kernels/experts/testing/BUILD.bazel",
    "lib/kernels/experts/testing/baseline_fixtures.py",
    "lib/kernels/experts/testing/core_benchmark_fixtures.py",
    "lib/programs/ffn/testing/independent_fixtures.py",
    "lib/programs/projection/testing/bf16_rows_fixtures.py",
    "lib/programs/projection/testing/matrix/BUILD.bazel",
    "lib/programs/projection/testing/matrix/core_qkv_smoke_cases.json",
    "lib/programs/projection/testing/matrix/regular_tail_fixtures.py",
    "lib/programs/projection/testing/matrix/lowbit_decode_fixtures.py",
    "tools/bench/BUILD.bazel",
    "tools/bench/core_suite.py",
    "tools/bench/exact_subjects.py",
    "tools/bench/fixture_support.py",
    "tools/bench/long_attention_fixtures.py",
    "tools/bench/routed_workload_fixtures.py",
)


@dataclass(frozen=True)
class Result:
    case: str
    family: str
    phase: str
    cache_mode: str
    p50_us: float
    p90_us: float
    tflops: float
    peak_flops_percent: float
    gbps: float
    peak_bandwidth_percent: float
    ratio: float | None
    kernel: str
    state: str = "ok"
    comparison: dict | None = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="loom-bench")
    parser.add_argument(
        "--device", default="amdgpu:gfx1151", help="compiler family and target"
    )
    parser.add_argument(
        "--runtime-device", help="HAL device URI, for example amdgpu://0"
    )
    parser.add_argument("--suite", choices=tuple(SUITES), default="core")
    parser.add_argument("--filter", default="")
    parser.add_argument(
        "--cache-mode", choices=("hot", "displaced", "both"), default="both"
    )
    parser.add_argument("--compare-ref")
    parser.add_argument("--interleave", choices=("ABABA",), default="ABABA")
    parser.add_argument("--baseline", choices=("llama-ops",))
    parser.add_argument("--from-gguf-header", type=Path)
    parser.add_argument("--loom-model-inspect", type=Path)
    parser.add_argument("--fixture-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--run-under",
        type=Path,
        help="wrap each native GPU check or timing command",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--jsonl", type=Path)
    parser.add_argument(
        "--output-base", type=Path, default=os.getenv("LOOM_BAZEL_OUTPUT_BASE")
    )
    parser.add_argument("--bazel", default=os.getenv("LOOM_BAZEL", "bazel"))
    parser.add_argument("--loom-benchmark", type=Path)
    parser.add_argument("--loom-test", type=Path)
    parser.add_argument("--peak-tflops", type=float)
    parser.add_argument("--peak-gbps", type=float)
    parser.add_argument("--reference-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.output_base:
        args.output_base = args.output_base.resolve()
    if args.compare_ref and not args.dry_run and not args.output_base:
        parser.error("--compare-ref requires --output-base")
    return args


def target_parts(device):
    target = device if ":" in device else "amdgpu:" + device
    selector = target.rsplit(":", 1)[-1]
    runtime = "amdgpu" if target.startswith("amdgpu:") else target.split(":", 1)[0]
    return runtime, target, selector


def cache_modes(mode):
    return ("hot", "displaced") if mode == "both" else (mode,)


def peak_rates(selector, tflops=None, gbps=None):
    default_tflops, default_gbps = DEFAULT_PEAKS.get(selector, (0.0, 0.0))
    return tflops or default_tflops, gbps or default_gbps


def rates(case, p50_ns, peak_tflops, peak_gbps):
    tflops = case.flops / p50_ns / 1000.0 if case.flops and p50_ns else 0.0
    gbps = case.bytes_touched / p50_ns if case.bytes_touched and p50_ns else 0.0
    return (
        tflops,
        100.0 * tflops / peak_tflops if peak_tflops else 0.0,
        gbps,
        100.0 * gbps / peak_gbps if peak_gbps else 0.0,
    )


def _rows(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("rows", "entries") and isinstance(child, list):
                yield from child
            yield from _rows(child)
    elif isinstance(value, list):
        for child in value:
            yield from _rows(child)


def selected_kernel(events):
    dispatches = []
    for event in events:
        if event.get("row") != "profile_replay":
            continue
        rows = event.get("profile_replay", {}).get("summary", {}).get("rows", [])
        dispatches.extend(
            row
            for row in rows
            if row.get("type") == "dispatch_function"
            and row.get("function_name")
            and not row["function_name"].startswith(("fixture.", "check."))
        )
    if dispatches:
        dominant = max(
            dispatches,
            key=lambda row: row.get("timing", {}).get("total_ns", 0),
        )
        return dominant["function_name"]
    preferred = ("selected_symbol", "kernel_symbol", "function_name", "function")
    for event in reversed(events):
        for row in _rows(event.get("benchmark_result", event)):
            if not isinstance(row, dict):
                continue
            for key in preferred:
                value = row.get(key)
                if isinstance(value, str) and value and not value.startswith("bench_"):
                    return value
    return "-"


def measurement(events):
    for event in reversed(events):
        if event.get("row") != "benchmark":
            continue
        result = event.get("benchmark_result", {})
        timing = result.get("measurement", {}).get("operation_timing_ns", {})
        if timing.get("p50") is not None:
            return float(timing["p50"]), float(timing.get("p90", timing["p50"]))
    raise RuntimeError("loom-benchmark emitted no operation timing")


def parse_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Resolver:
    def __init__(self, root, bazel, output_base):
        self.root = Path(root)
        self.bazel = bazel
        self.output_base = Path(output_base) if output_base else None
        self._paths = {}
        self._execution_root = None

    @staticmethod
    def _configuration():
        return (
            "-c",
            "opt",
            "--features=-thin_lto",
            "--define=LOOM_PORT_PYTHON=" + sys.executable,
        )

    def _bazel(self, *args, capture=False):
        command = [self.bazel]
        if self.output_base:
            command.append("--output_base=" + str(self.output_base))
        command.extend(args)
        return subprocess.run(
            command,
            cwd=self.root,
            check=True,
            text=True,
            capture_output=capture,
        )

    def build(self, targets):
        self._bazel(
            "build",
            *self._configuration(),
            *sorted(set(targets)),
        )

    def resolve(self, target):
        if target not in self._paths:
            result = self._bazel(
                "cquery",
                *self._configuration(),
                target,
                "--output=files",
                capture=True,
            )
            relative = next(
                (
                    line
                    for line in result.stdout.splitlines()
                    if line.startswith("bazel-out/")
                ),
                None,
            )
            if not relative:
                raise RuntimeError(f"Bazel returned no output file for {target}")
            if self._execution_root is None:
                self._execution_root = Path(
                    self._bazel("info", "execution_root", capture=True).stdout.strip()
                )
            self._paths[target] = self._execution_root / relative
        return self._paths[target]


def tool_target(name):
    return f"@@hrx+//loom/src/loom/tools/{name}:{name}"


def check_trials(output, scenario):
    report = json.loads(output)
    trials = report["trials"]
    if (
        not trials
        or report.get("skipped_case_count", 0)
        or report["skipped_scenario_count"]
        or report["failed_trial_count"]
        or any(
            trial["scenario"] != scenario
            or not trial["passed"]
            or trial["expectations"]["passed_count"] == 0
            for trial in trials
        )
    ):
        raise RuntimeError(f"access sanitizer did not pass a nonempty {scenario} trial")
    return len(trials)


def run_check(tool, module, case, runtime, target, configs=(), run_under=None):
    command = [
        str(tool),
        str(module),
        "--case=@" + case.scenario,
        "--device=" + runtime,
        "--target=" + target,
        "--sanitizer=access",
    ]
    command.extend("--config=" + config for config in configs)
    if run_under:
        command.insert(0, str(run_under))
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        result.check_returncode()
    trials = check_trials(result.stdout, case.scenario)
    print(
        f"{case.name}: {Path(module).suffix} access sanitizer passed ({trials} trials)",
        file=sys.stderr,
    )


def run_benchmark(
    tool, module, case, mode, runtime, target, dry_run=False, configs=(), run_under=None
):
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as output:
        output_path = Path(output.name)
    command = [
        str(tool),
        str(module),
        "--benchmark=@" + case.benchmark,
        "--target=" + target,
        "--output-format=jsonl",
        "--output=" + str(output_path),
    ]
    command.extend("--config=" + config for config in configs)
    if dry_run:
        command.append("--dry-run")
    else:
        command.extend(
            (
                "--device=" + runtime,
                "--scenario-correctness=true",
                "--profile-final-batch=true",
            )
        )
        if mode == "hot":
            command.append("--input-ring-count=1")
        else:
            command.append("--input-ring-min-bytes=67108865")
    if run_under and not dry_run:
        command.insert(0, str(run_under))
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        return parse_jsonl(output_path)
    finally:
        output_path.unlink(missing_ok=True)


def timing_fields(case, p50_ns, p90_ns, peaks):
    tflops, peak_flops, gbps, peak_bw = rates(case, p50_ns, *peaks)
    return {
        "p50_us": p50_ns / 1000.0,
        "p90_us": p90_ns / 1000.0,
        "tflops": tflops,
        "peak_flops_percent": peak_flops,
        "gbps": gbps,
        "peak_bandwidth_percent": peak_bw,
    }


def result_for(case, mode, events, peaks, schedule=None):
    comparison = None
    ratio = None
    if schedule:
        observations = [
            {
                "arm": arm,
                "p50_us": p50 / 1000,
                "p90_us": p90 / 1000,
                "kernel": selected_kernel(run),
            }
            for arm, run in zip(schedule, events, strict=True)
            for p50, p90 in [measurement(run)]
        ]
        baseline = [row for row in observations if row["arm"] == "A"]
        candidate = [row for row in observations if row["arm"] == "B"]
        b50 = median([row["p50_us"] for row in baseline])
        p50_ns = 1000 * median([row["p50_us"] for row in candidate])
        p90_ns = 1000 * median([row["p90_us"] for row in candidate])
        ratio = b50 / (p50_ns / 1000)
        comparison = {
            "schedule": schedule,
            "baseline_p50_us": b50,
            "samples": observations,
        }
        kernel = ", ".join(sorted({row["kernel"] for row in candidate}))
    else:
        p50_ns, p90_ns = measurement(events)
        kernel = selected_kernel(events)
    return Result(
        case=case.name,
        family=case.family,
        phase=case.phase,
        cache_mode=mode,
        ratio=ratio,
        kernel=kernel,
        comparison=comparison,
        **timing_fields(case, p50_ns, p90_ns, peaks),
    )


def markdown(results):
    lines = [
        "| case | cache | p50 us | p90 us | TFLOPS (%peak) | GB/s (%peak) | ratio | kernel |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        ratio = "-" if result.ratio is None else f"{result.ratio:.3f}x"
        lines.append(
            f"| {result.case} | {result.cache_mode} | {result.p50_us:.3f} | "
            f"{result.p90_us:.3f} | {result.tflops:.3f} ({result.peak_flops_percent:.1f}%) | "
            f"{result.gbps:.2f} ({result.peak_bandwidth_percent:.1f}%) | {ratio} | {result.kernel} |"
        )
    return "\n".join(lines)


def _write_jsonl_rows(path, rows):
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def write_jsonl(path, results):
    _write_jsonl_rows(path, (asdict(result) for result in results))


def optional_llama_baseline():
    return os.getenv("LLAMA_TEST_BACKEND_OPS") or shutil.which("test-backend-ops")


def gguf_members(path):
    path = Path(path)
    if path.is_dir():
        candidates = sorted(
            item for item in path.rglob("*.gguf") if "mmproj" not in item.name.lower()
        )
        if not candidates:
            raise SystemExit("no local GGUF found under " + str(path))
        path = candidates[0]
    if not path.is_file():
        raise SystemExit("--from-gguf-header must name a local GGUF or directory")
    split = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", path.name, re.IGNORECASE)
    if not split:
        return [path]
    members = sorted(
        path.parent.glob(split.group(1) + "-*-of-" + split.group(2) + ".gguf")
    )
    expected = int(split.group(2))
    if len(members) != expected:
        raise SystemExit(f"split GGUF has {len(members)} of {expected} local members")
    return members


def inspect_header(tool, members):
    command = [str(tool), "--gguf=" + str(members[0])]
    command.extend("--gguf-part=" + str(member) for member in members[1:])
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(result.stderr.strip() or "GGUF header inspection failed")
    return result.stdout


def header_markdown(model, rows):
    lines = [
        f"Model: {model.name} ({model.architecture}), {len(model.layers)} layers",
        "| phase | op | exact dimensions | codecs | count | status | layer us | projected ms | TFLOPS (%peak) | GB/s (%peak) | kernel/reason |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    ordered = sorted(
        rows,
        key=lambda row: (
            row["status"] == "measured",
            row.get("projected_ms") or 0.0,
        ),
        reverse=True,
    )
    for row in ordered:
        dimensions = "x".join(map(str, row["dimensions"]))
        codecs = "+".join(row["codecs"]) or "-"
        if row["status"] == "measured":
            layer = f"{row['p50_us']:.3f}"
            projected = f"{row['projected_ms']:.3f}"
            flops = f"{row['tflops']:.3f} ({row['peak_flops_percent']:.1f}%)"
            bandwidth = f"{row['gbps']:.2f} ({row['peak_bandwidth_percent']:.1f}%)"
            note = row["kernel"]
        else:
            layer = projected = flops = bandwidth = "-"
            note = row["reason"]
        lines.append(
            f"| {row['phase']} | {row['op']} | {dimensions} | {codecs} | "
            f"{row['multiplicity']} | {row['status']} | {layer} | {projected} | "
            f"{flops} | {bandwidth} | {note} |"
        )
    return "\n".join(lines)


def _operation_row(model, operation):
    return {
        "model": model.name,
        "architecture": model.architecture,
        "phase": operation.phase,
        "op": operation.kind,
        "dimensions": operation.dimensions,
        "codecs": operation.codecs,
        "multiplicity": operation.multiplicity,
        "detail": operation.detail,
    }


def run_header_mode(args, root, resolver, runtime, target, peaks):
    members = gguf_members(args.from_gguf_header)
    if args.loom_model_inspect:
        inspector = args.loom_model_inspect
    else:
        resolver.build(["//:loom-model-inspect"])
        inspector = resolver.resolve("//:loom-model-inspect")
    model = parse_report(inspect_header(inspector, members))
    operations = [
        operation
        for operation in operation_histogram(model)
        if args.filter in operation.key
    ]
    if not operations:
        raise SystemExit("no GGUF header operations matched --filter")
    planned = []
    rows = []
    for operation in operations:
        plan, reason = plan_fixture(operation)
        if plan:
            planned.append(plan)
        else:
            rows.append(
                dict(
                    _operation_row(model, operation),
                    status="unsupported",
                    reason=reason,
                )
            )
    check = args.check and not args.dry_run
    if planned:
        linker_target = tool_target("loom-link")
        targets = [linker_target, *(plan.provider_target for plan in planned)]
        if not args.loom_benchmark:
            targets.append(tool_target("loom-benchmark"))
        if check and not args.loom_test:
            targets.append(tool_target("loom-test"))
        resolver.build(targets)
        linker = resolver.resolve(linker_target)
        benchmark_tool = args.loom_benchmark or resolver.resolve(
            tool_target("loom-benchmark")
        )
        if check:
            test_tool = args.loom_test or resolver.resolve(tool_target("loom-test"))
    fixture_root = args.fixture_dir or (
        (args.output_base.parent if args.output_base else Path(tempfile.gettempdir()))
        / "loom-bench-exact"
    )
    for plan in planned:
        directory = fixture_root / plan.case_id
        text_module, bytecode_module = generate_fixture(
            root,
            plan,
            directory,
            sys.executable,
            linker,
            resolver.resolve(plan.provider_target),
        )
        if check:
            for module in (text_module, bytecode_module):
                run_check(
                    test_tool,
                    module,
                    plan,
                    runtime,
                    target,
                    plan.configs,
                    args.run_under,
                )
        for mode in cache_modes(args.cache_mode):
            events = run_benchmark(
                benchmark_tool,
                text_module,
                plan,
                mode,
                runtime,
                target,
                dry_run=args.dry_run,
                configs=plan.configs,
                run_under=args.run_under,
            )
            if args.dry_run:
                continue
            p50_ns, p90_ns = measurement(events)
            rows.append(
                {
                    **_operation_row(model, plan.operation),
                    **timing_fields(plan, p50_ns, p90_ns, peaks),
                    "cache_mode": mode,
                    "status": "measured",
                    "exact_shape": True,
                    "fixture": plan.descriptor,
                    "projected_ms": p50_ns / 1e6 * plan.operation.multiplicity,
                    "kernel": selected_kernel(events),
                }
            )
    if args.dry_run:
        print(f"planned {len(planned)} exact operations; {len(rows)} unsupported")
        return 0
    _write_jsonl_rows(args.jsonl, rows)
    print(header_markdown(model, rows))
    return 0


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def materialize_reference_modules(args, root, cases, stack):
    directory = Path(
        stack.enter_context(
            tempfile.TemporaryDirectory(
                prefix="loom-bench-ref-", dir=args.output_base.parent
            )
        )
    )
    reference_root = args.reference_root
    if not reference_root:
        reference_root = directory / "source"
        reference_root.mkdir()
        archive_path = directory / "reference.tar"
        subprocess.run(
            ["git", "archive", "--output=" + str(archive_path), args.compare_ref],
            cwd=root,
            check=True,
        )
        subprocess.run(["tar", "-xf", archive_path, "-C", reference_root], check=True)
        archive_path.unlink()
        for relative in BENCHMARK_OVERLAY:
            source = root / relative
            destination = reference_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    reference = Resolver(reference_root, args.bazel, args.output_base)
    targets = sorted({case.module_text for case in cases})
    reference.build(targets)
    modules = {}
    for index, target in enumerate(targets):
        source = reference.resolve(target)
        destination = directory / f"{index}{source.suffix}"
        shutil.copy2(source, destination)
        modules[target] = destination
    return modules


def main(argv=None):
    args = parse_args(argv)
    root = Path.cwd()
    runtime, target, selector = target_parts(args.device)
    runtime = args.runtime_device or runtime
    peaks = peak_rates(selector, args.peak_tflops, args.peak_gbps)
    resolver = Resolver(root, args.bazel, args.output_base)
    if args.from_gguf_header:
        if args.compare_ref or args.baseline:
            raise SystemExit(
                "--from-gguf-header cannot be combined with --compare-ref/--baseline"
            )
        return run_header_mode(args, root, resolver, runtime, target, peaks)
    cases = select_cases(args.filter or None, suite=args.suite)
    if not cases:
        raise SystemExit(f"no {args.suite} cases matched --filter")
    targets = [case.module_text for case in cases]
    if args.check and not args.dry_run:
        targets.extend(case.module_bc for case in cases)
        if not args.loom_test:
            targets.append(tool_target("loom-test"))
    if not args.loom_benchmark:
        targets.append(tool_target("loom-benchmark"))
    if args.baseline and not optional_llama_baseline():
        print(
            "llama-ops baseline: skipped (test-backend-ops not found)", file=sys.stderr
        )

    results = []
    with ExitStack() as stack:
        reference = (
            materialize_reference_modules(args, root, cases, stack)
            if args.compare_ref and not args.dry_run
            else None
        )
        resolver.build(targets)
        benchmark_tool = args.loom_benchmark or resolver.resolve(
            tool_target("loom-benchmark")
        )
        for case in cases:
            text_module = resolver.resolve(case.module_text)
            if args.check and not args.dry_run:
                test_tool = args.loom_test or resolver.resolve(tool_target("loom-test"))
                run_check(
                    test_tool,
                    text_module,
                    case,
                    runtime,
                    target,
                    configs=case.configs,
                    run_under=args.run_under,
                )
                run_check(
                    test_tool,
                    resolver.resolve(case.module_bc),
                    case,
                    runtime,
                    target,
                    configs=case.configs,
                    run_under=args.run_under,
                )
            for mode in cache_modes(args.cache_mode):
                if reference:
                    events = [
                        run_benchmark(
                            benchmark_tool,
                            reference[case.module_text] if arm == "A" else text_module,
                            case,
                            mode,
                            runtime,
                            target,
                            configs=case.configs,
                            run_under=args.run_under,
                        )
                        for arm in args.interleave
                    ]
                    results.append(
                        result_for(case, mode, events, peaks, args.interleave)
                    )
                else:
                    events = run_benchmark(
                        benchmark_tool,
                        text_module,
                        case,
                        mode,
                        runtime,
                        target,
                        dry_run=args.dry_run,
                        configs=case.configs,
                        run_under=args.run_under,
                    )
                    if not args.dry_run:
                        results.append(result_for(case, mode, events, peaks))
    if args.dry_run:
        print(
            f"planned {len(cases)} cases x {len(cache_modes(args.cache_mode))} cache modes"
        )
        return 0
    write_jsonl(args.jsonl, results)
    print(markdown(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
