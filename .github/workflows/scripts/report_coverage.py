# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Summarize one draft-sync results.json for the report's coverage and conversion-time sections.

  report_coverage.py --results results.json [--run-url URL] [--run-date ISO] -o coverage.json
  report_coverage.py --results results.json --check-full

--check-full exits 1 unless results.json is a full sync: draft-sync's defaults
(top 500 by downloads, default quantization order), not a dry run.

A model is ported when loom-port exported it and its card rendered, whatever
draft-sync then did with the repository (pushed, unchanged, ...). Skipped
candidates (no matching quantization, over the size limit, unreadable
metadata) are outside the target set, as draft-sync does not count them
toward --limit. Every model loom-port refused gets one reason.
"""

import argparse
import collections
import json
import re
import statistics
import sys

import loom_draft

FULL_SYNC = {
    "dry_run": False,
    "target": 500,
    "sort": "downloads",
    "quant": loom_draft.DEFAULT_QUANT,
}
NOT_PORTED = frozenset({"unsupported", "error"})
REASONS = ("arch", "feature", "capacity", "tokenizer", "chat", "gguf", "other")
ARCH = re.compile(r"unsupported architecture: (\S+)")
TEMPLATE_START = ("{%", "{{", "{#")


def classify(record):
    """(reason, architecture or None) for a model loom-port did not port."""
    if record["state"] == "error":
        return "other", None
    detail = (record.get("detail") or "").strip()
    message = detail.removeprefix("loom-port:").strip()
    lower = message.lower()
    if match := ARCH.match(message):
        return "arch", match.group(1)
    # draft-sync keeps the log's last line: a rejected chat template leaves an excerpt of it there.
    if (
        message.startswith(TEMPLATE_START)
        or "chat_template" in lower
        or "assistant frame" in lower
    ):
        return "chat", None
    if "tokenizer" in lower or "token convention" in lower:
        return "tokenizer", None
    if "capacit" in lower:
        return "capacity", None
    if "gguf" in lower:
        return "gguf", None
    if "timed out" in lower or not detail.startswith("loom-port:"):
        return "other", None
    return "feature", None


def not_full(payload):
    """Why PAYLOAD is not a full sync (--only has no target), or None when it is."""
    for key, value in FULL_SYNC.items():
        if payload.get(key) != value:
            return f"{key} is {payload.get(key)!r}"
    return None


def percentile(values, fraction):
    return values[min(len(values) - 1, int(fraction * len(values)))] if values else None


def summarize(payload, run_url=None, run_date=None):
    records = payload["models"]
    reasons = collections.Counter()
    archs = collections.Counter()
    not_ported = []
    for rank, record in enumerate(records, 1):
        if record["state"] not in NOT_PORTED:
            continue
        reason, arch = classify(record)
        reasons[reason] += 1
        if arch:
            archs[arch] += 1
        not_ported.append(
            {
                "rank": rank,
                "checkpoint": record["checkpoint"],
                "repo": record["repo"],
                "arch": arch,
                "reason": reason,
                "detail": (record.get("detail") or "")[:240],
            }
        )
    ported = [r for r in records if r["state"] not in NOT_PORTED]
    export_timed = all("export_seconds" in r for r in ported)
    seconds = sorted(
        r["export_seconds" if export_timed else "seconds"]
        for r in ported
        if r.get("export_seconds" if export_timed else "seconds") is not None
    )
    return {
        "commit": payload.get("commit"),
        "sort": payload.get("sort"),
        "dry_run": bool(payload.get("dry_run")),
        "run": run_url,
        "date": run_date,
        "targets": len(records),
        "ported": len(ported),
        "not_ported": len(not_ported),
        "skipped": len(payload.get("skipped") or ()),
        "reasons": {k: reasons[k] for k in REASONS},
        "new_archs": {
            "count": len(archs),
            "top": [{"arch": a, "models": n} for a, n in archs.most_common(8)],
        },
        "seconds": {
            "timing": "export" if export_timed else "end_to_end",
            "all": seconds,
            "median": round(statistics.median(seconds), 1) if seconds else None,
            "p90": percentile(seconds, 0.9),
            "max": seconds[-1] if seconds else None,
        },
        "not_ported_models": not_ported,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", required=True, help="draft-sync results.json")
    parser.add_argument("--run-url", help="the draft-sync run that wrote it")
    parser.add_argument("--run-date", help="when that run started (ISO 8601)")
    parser.add_argument("-o", help="coverage.json to write")
    parser.add_argument(
        "--check-full", action="store_true", help="exit 1 unless a full sync"
    )
    args = parser.parse_args(argv)
    if not (args.o or args.check_full):
        parser.error("-o or --check-full is required")
    with open(args.results, encoding="utf-8") as f:
        payload = json.load(f)
    if args.check_full:
        reason = not_full(payload)
        print(f"not a full sync: {reason}" if reason else "full sync")
        sys.exit(1 if reason else 0)
    out = summarize(payload, run_url=args.run_url, run_date=args.run_date)
    with open(args.o, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(
        f"{out['ported']}/{out['targets']} ported, {out['skipped']} skipped; "
        + ", ".join(f"{k} {v}" for k, v in out["reasons"].items() if v)
    )


if __name__ == "__main__":
    main()
