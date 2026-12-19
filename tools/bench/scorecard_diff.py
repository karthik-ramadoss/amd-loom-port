# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compare existing model-bench and loom-bench JSONL without launching tools."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
import json
import math
from pathlib import Path
import re

MODEL_FIELDS = (
    "model",
    "workload",
    "context",
    "prefill_capacity",
    "gguf_sha256",
    "prompt_sha256",
)
BENCH_FIELDS = (
    "tier",
    "case",
    "architecture",
    "layer",
    "phase",
    "operation",
    "cache_mode",
    "binding",
)
VULKAN_LABEL = "llama.cpp Vulkan"


@dataclass
class Record:
    key: tuple
    result: dict
    tokens: list | None = None
    # Missing provenance or cache metadata on an unmeasured row can explain
    # a matched workload, but can never produce a timing ratio.
    measured: bool = False


def positive(value, field):
    if value is None:
        return None
    if type(value) not in (int, float) or value <= 0 or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite positive number")
    return value


def token_check(row):
    total = row.get("token_comparisons", 0)
    mismatches = row.get("token_mismatches", [])
    if (
        type(total) is not int
        or total < 0
        or not isinstance(mismatches, list)
        or len(mismatches) > total
    ):
        raise ValueError("Invalid token_comparisons or token_mismatches")
    return {
        "state": "fail" if mismatches else "pass" if total else "not_reported",
        "comparisons": total,
        "mismatches": len(mismatches),
    }


def stable_reference_tokens(row):
    sequences = [
        sample.get("tokens")
        for window in row.get("reference", [])
        for sample in window.get("samples", [])
        if not sample.get("warmup")
    ]
    if not sequences or not sequences[0]:
        return None
    first = sequences[0]
    if (
        isinstance(first, list)
        and all(type(token) is int for token in first)
        and all(tokens == first for tokens in sequences)
    ):
        return first
    return None


def model_record(row, reference=False):
    workload = row.get("workload")
    match = re.fullmatch(
        r"fresh-p([1-9]\d*)|cont-p([1-9]\d*)-at-[1-9]\d*|decode-([1-9]\d*)-at-[1-9]\d*",
        workload or "",
    )
    if not isinstance(row.get("model"), str) or not row["model"] or not match:
        raise ValueError("Expected a model name and a model-bench workload")
    unit = "ms/tok" if match[3] else "ms"
    if row.get("unit", unit) != unit:
        raise ValueError(f"{workload} requires unit {unit}")
    key = ("model", *(row.get(field) for field in MODEL_FIELDS))
    field = "reference_ms" if reference else "loom_ms"
    ms = positive(row.get(field), field)
    greedy = token_check(row)
    native = row.get("native") or {}
    tokens = native.get("tokens")
    if tokens is not None and (
        not isinstance(tokens, list) or any(type(token) is not int for token in tokens)
    ):
        raise ValueError("native.tokens must be a list of integers")
    reset = (native.get("dirty_reset") or {}).get("passed")
    detail = row.get("error") or row.get("gap")
    status = "error" if row.get("error") else "unavailable"
    cold = None
    if reference:
        cold = positive(
            row.get("reference_cold_prefill_ms"), "reference_cold_prefill_ms"
        )
        # The reference recomputes the prefix, even if a producer also emitted
        # a reference_ms field for continuation prefill.
        if workload.startswith("cont-") and (cold is not None or ms is not None):
            cold = cold if cold is not None else ms
            ms = None
            status = "incomparable"
            detail = "Reference time includes prefix recomputation"
        elif ms is None and not detail:
            gaps = [
                window["gap"] for window in row.get("reference", []) if "gap" in window
            ]
            detail = "; ".join(dict.fromkeys(gaps)) or "Vulkan timing unavailable"
        if status == "error":
            status = "unavailable"
        reset = None
        tokens = stable_reference_tokens(row)
    measured = ms is not None and status != "error" and not row.get("gap")
    return Record(
        key,
        {
            "status": "measured" if measured else status,
            "unit": unit,
            "latency_ms": ms if measured else None,
            "tokens_per_second": (
                (1000 if match[3] else 1000 * int(match[1] or match[2])) / ms
                if measured
                else None
            ),
            "reference_cold_prefill_ms": cold,
            "greedy_vs_reference": greedy,
            "dirty_reset": (
                "pass"
                if reset is True
                else "fail" if reset is False else "not_reported"
            ),
            "reason": detail,
        },
        tokens or None,
        measured,
    )


def bench_record(row):
    if (
        row.get("tier") not in ("ops", "layer")
        or not isinstance(row.get("case"), str)
        or not row["case"]
    ):
        raise ValueError("Expected a loom-bench ops or layer row with a case name")
    status = row.get("status", "measured")
    if status not in ("measured", "planned", "unsupported", "error", "skipped"):
        raise ValueError(f"Unknown benchmark status {status!r}")
    measured = status == "measured"
    median = positive(row.get("p50_us"), "p50_us") if measured else None
    p90 = positive(row.get("p90_us"), "p90_us") if measured else None
    if measured and (median is None or not row.get("cache_mode")):
        raise ValueError("Measured loom-bench rows require p50_us and cache_mode")
    return Record(
        ("bench", *(row.get(field) for field in BENCH_FIELDS)),
        {
            "status": status,
            "unit": "ms",
            "latency_ms": median / 1000 if median is not None else None,
            "p90_ms": p90 / 1000 if p90 is not None else None,
            "kernel": row.get("kernel"),
            "reason": row.get("reason"),
        },
        measured=measured,
    )


def load_run(path):
    records = {}
    platforms, targets, devices = set(), set(), set()
    vulkan = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
                record = model_record(row) if "workload" in row else bench_record(row)
                if record.key in records:
                    raise ValueError("Duplicate benchmark identity in one run")
                records[record.key] = record
                for field, values in (
                    ("platform", platforms),
                    ("target", targets),
                    ("device", devices),
                ):
                    if row.get(field):
                        values.add(str(row[field]))
                if "workload" in row and row.get("reference_backend") == "vulkan":
                    vulkan.append(model_record(row, reference=True))
            except (
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                OverflowError,
            ) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return (
        {
            "path": str(path),
            "platforms": sorted(platforms),
            "targets": sorted(targets),
            "devices": sorted(devices),
        },
        records,
        vulkan,
    )


def covers(partial, full):
    """Only skip fields which failed or planned input rows could not produce."""
    if partial[0] == "model":
        required = 3  # kind, model, workload
    else:
        required = 7  # through operation; cache and sweep metadata may be absent
    return partial[:required] == full[:required] and all(
        a is None or a == b
        for a, b in zip(partial[required:], full[required:], strict=True)
    )


def compatible_timing(key):
    if key[0] == "model":
        return all(value is not None and value != "" for value in key[3:])
    return bool(key[BENCH_FIELDS.index("cache_mode") + 1])


def describe(key):
    fields = MODEL_FIELDS if key[0] == "model" else BENCH_FIELDS
    return dict(zip(fields, key[1:], strict=True))


def scorecard(inputs, baseline, vulkan_from, regression_percent):
    runs, rows, references = {}, {}, {}
    for label, path in inputs.items():
        runs[label], rows[label], references[label] = load_run(path)
    if vulkan_from is not None:
        if not references[vulkan_from]:
            raise ValueError(
                f"{vulkan_from!r} has no model-bench Vulkan reference rows"
            )
        runs[VULKAN_LABEL] = {
            "path": runs[vulkan_from]["path"],
            "platforms": [VULKAN_LABEL],
            "targets": [],
            "devices": [],
            "reference_from": vulkan_from,
        }
        rows[VULKAN_LABEL] = {record.key: record for record in references[vulkan_from]}
    all_keys = {key for records in rows.values() for key in records}
    by_case = defaultdict(list)
    for key in all_keys:
        by_case[key[:3]].append(key)
    model_matches = {
        partial: sum(full != partial and covers(partial, full) for full in peers)
        for peers in by_case.values()
        for partial in peers
        if partial[0] == "model"
    }
    summaries = {label: Counter() for label in runs}
    result_rows = []
    for key in sorted(
        all_keys, key=lambda k: tuple("" if v is None else str(v) for v in k)
    ):
        peers = by_case[key[:3]]
        # A generic unsupported/planned row need not create a duplicate row
        # for a case that has concrete measurements in another run.
        if not any(
            key in records and records[key].measured for records in rows.values()
        ) and (
            model_matches.get(key) == 1
            if key[0] == "model"
            else any(key != other and covers(key, other) for other in peers)
        ):
            continue
        base = rows[baseline].get(key)
        results = {}
        for label, records in rows.items():
            record = records.get(key)
            if record is None:
                candidates = [
                    records[other]
                    for other in peers
                    if other in records
                    and not records[other].measured
                    and covers(other, key)
                    and (other[0] != "model" or model_matches[other] == 1)
                ]
                record = candidates[0] if len(candidates) == 1 else None
            cell = dict(record.result) if record else {"status": "missing"}
            flags = []
            if (
                record
                and record.measured
                and base
                and base.measured
                and compatible_timing(key)
            ):
                prior = base.result["latency_ms"]
                current = cell["latency_ms"]
                cell["speedup"] = prior / current
                cell["delta_percent"] = (current - prior) / prior * 100
                if label != baseline and cell["delta_percent"] > regression_percent:
                    flags.append("latency_regression")
                if label != baseline and record.tokens and base.tokens:
                    cell["greedy_vs_baseline"] = (
                        "pass" if record.tokens == base.tokens else "fail"
                    )
            if cell.get("greedy_vs_reference", {}).get("state") == "fail":
                flags.append("reference_greedy_mismatch")
            if cell.get("greedy_vs_baseline") == "fail":
                flags.append("baseline_greedy_mismatch")
            if cell.get("dirty_reset") == "fail":
                flags.append("dirty_reset_failure")
            if cell["status"] == "error":
                flags.append("benchmark_error")
            cell["flags"] = flags
            summary = summaries[label]
            summary[cell["status"]] += 1
            summary.update(flags)
            for field in ("dirty_reset", "greedy_vs_baseline", "greedy_vs_reference"):
                state = cell.get(field)
                if isinstance(state, dict):
                    state = state["state"]
                if state in ("pass", "fail"):
                    summary[f"{field}_{state}"] += 1
            results[label] = cell
        result_rows.append(
            {"kind": key[0], "identity": describe(key), "results": results}
        )
    return {
        "schema_version": 1,
        "baseline": baseline,
        "regression_percent": regression_percent,
        "runs": {
            label: {**run, "summary": dict(summaries[label])}
            for label, run in runs.items()
        },
        "rows": result_rows,
    }


def markdown_text(value):
    text = escape(" ".join(str(value).split()), quote=False)
    return re.sub(r"([\\|*_~\x60\[\]])", r"\\\1", text)


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def timing_cell(cell):
    unit = cell.get("unit", "ms")
    lead = cell["status"]
    if lead == "measured":
        lead = f'{cell["latency_ms"]:.3f} {unit}'
        if cell.get("p90_ms") is not None:
            lead += f' (p90 {cell["p90_ms"]:.3f} ms)'
        if cell.get("tokens_per_second") is not None:
            lead += f'; {cell["tokens_per_second"]:.2f} tok/s'
        if cell.get("speedup") is not None:
            lead += f'; {cell["speedup"]:.3f}×'
    elif cell.get("reference_cold_prefill_ms") is not None:
        lead += f' ({cell["reference_cold_prefill_ms"]:.3f} ms cold)'
    checks = []
    greedy = cell.get("greedy_vs_reference", {})
    if greedy.get("comparisons"):
        total = greedy["comparisons"]
        checks.append(f'ref exact {total - greedy["mismatches"]}/{total}')
    if cell.get("greedy_vs_baseline"):
        checks.append(f'baseline greedy {cell["greedy_vs_baseline"]}')
    if cell.get("dirty_reset") in ("pass", "fail"):
        checks.append(f'reset {cell["dirty_reset"]}')
    flags = [flag.replace("_", " ") for flag in cell["flags"]]
    return "; ".join([lead, *checks, *(f"**{flag}**" for flag in flags)])


def markdown(report):
    runs = report["runs"]
    lines = [
        "# Benchmark scorecard",
        "",
        f'Baseline **{markdown_text(report["baseline"])}**. Speedup is baseline latency divided by run latency.',
        f'Latency increases above {report["regression_percent"]:g}% are flagged.',
        "Ratios require matching workloads and measured timings.",
        "",
        *table(
            [
                "Run",
                "Platform / target / device",
                "Measured / missing",
                "Regressions",
                "Greedy fail¹",
                "Reset pass / fail",
                "Errors",
            ],
            (
                [
                    markdown_text(label),
                    " / ".join(
                        markdown_text(", ".join(run[field])) or "—"
                        for field in ("platforms", "targets", "devices")
                    ),
                    f'{counts.get("measured", 0)} / {counts.get("missing", 0)}',
                    str(counts.get("latency_regression", 0)),
                    f'{counts.get("reference_greedy_mismatch", 0)} / {counts.get("baseline_greedy_mismatch", 0)}',
                    f'{counts.get("dirty_reset_pass", 0)} / {counts.get("dirty_reset_fail", 0)}',
                    str(counts.get("error", 0)),
                ]
                for label, run in runs.items()
                for counts in (run["summary"],)
            ),
        ),
        "",
        "¹ Greedy failures are counted separately against the run’s reference and the selected baseline.",
    ]
    notes = []
    for kind, title in (
        ("model", "Models"),
        ("ops", "Operations"),
        ("layer", "Layers"),
    ):
        selected = [
            row
            for row in report["rows"]
            if (row["kind"] if row["kind"] == "model" else row["identity"]["tier"])
            == kind
        ]
        if not selected:
            continue
        body = []
        for row in selected:
            key = row["identity"]
            if kind == "model":
                name = f'{key["model"]} · {key["workload"]}'
                details = [
                    f'ctx {key["context"]}' if key["context"] is not None else "",
                    (
                        f'capacity {key["prefill_capacity"]}'
                        if key["prefill_capacity"] is not None
                        else ""
                    ),
                    (
                        f'GGUF {str(key["gguf_sha256"])[:12]}'
                        if key["gguf_sha256"]
                        else ""
                    ),
                    (
                        f'prompt {str(key["prompt_sha256"])[:12]}'
                        if key["prompt_sha256"]
                        else ""
                    ),
                ]
            else:
                name = key["case"]
                details = [
                    str(key["architecture"] or ""),
                    f'layer {key["layer"]}' if key["layer"] is not None else "",
                    str(key["phase"] or ""),
                    str(key["cache_mode"] or ""),
                    str(key["binding"] or ""),
                ]
            subject = markdown_text(" · ".join([name, *(d for d in details if d)]))
            body.append([subject, *(timing_cell(c) for c in row["results"].values())])
            for label, cell in row["results"].items():
                if cell.get("reason"):
                    notes.append(
                        f'- {subject} · {markdown_text(label)} · {markdown_text(str(cell["reason"])[:1000])}'
                    )
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                *table(["Workload", *map(markdown_text, runs)], body),
            ]
        )
    if notes:
        lines.extend(["", "## Unavailable or incomparable results", "", *notes])
    if not report["rows"]:
        lines.extend(["", "No benchmark rows were supplied."])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", metavar="LABEL=RESULTS.jsonl")
    parser.add_argument(
        "--baseline", help="column to compare against (default: first input)"
    )
    parser.add_argument(
        "--vulkan-reference",
        metavar="LABEL",
        help="add the Vulkan reference from this input as a column",
    )
    parser.add_argument(
        "--regression-percent",
        type=float,
        default=0,
        help="allow this much latency increase before flagging a regression",
    )
    parser.add_argument(
        "--markdown-out", type=Path, help="Markdown output file (default: stdout)"
    )
    parser.add_argument("--json-out", type=Path, help="structured JSON output file")
    args = parser.parse_args(argv)
    try:
        inputs = {}
        for spec in args.inputs:
            label, separator, path = spec.partition("=")
            label = label.strip()
            if not separator or not label or not path or label in inputs:
                raise ValueError(
                    f"Expected a unique LABEL=RESULTS.jsonl input, got {spec!r}"
                )
            inputs[label] = Path(path)
        if args.vulkan_reference is not None and (
            args.vulkan_reference not in inputs or VULKAN_LABEL in inputs
        ):
            raise ValueError(
                "--vulkan-reference requires an input label and an unused Vulkan column name"
            )
        baseline = args.baseline or next(iter(inputs))
        if baseline not in inputs and not (
            baseline == VULKAN_LABEL and args.vulkan_reference
        ):
            raise ValueError(f"Unknown baseline {baseline!r}")
        if not math.isfinite(args.regression_percent) or args.regression_percent < 0:
            raise ValueError("--regression-percent must be finite and nonnegative")
        outputs = [
            p.resolve() for p in (args.markdown_out, args.json_out) if p is not None
        ]
        if len(set(outputs)) != len(outputs) or set(outputs) & {
            p.resolve() for p in inputs.values()
        }:
            raise ValueError(
                "Output paths must be distinct and cannot overwrite an input"
            )
        report = scorecard(
            inputs, baseline, args.vulkan_reference, args.regression_percent
        )
        md = markdown(report)
        if args.json_out:
            args.json_out.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        if args.markdown_out:
            args.markdown_out.write_text(md, encoding="utf-8")
        else:
            print(md, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
