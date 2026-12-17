# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Summarize the loom-draft cards on Hugging Face for the report: their Strix Halo speed against llama.cpp.

  report_hub.py -o hub.json

Reads every loom-draft repository and its info.json. A card's speedup is the
geometric mean of loom / llama.cpp over the timed metrics its DevLab sessions
measured, each metric taken from the last session that measured it.
Republishing a package resets its card, so every measured card measured the
package it holds now.
"""

import argparse
import concurrent.futures
import datetime
import json
import math
import re
import statistics
import time

ORG = "loom-draft"
DEVICE = "strix-halo"
TIMED = (
    "decode",
    "decode_2k",
    "decode_32k",
    "prefill_1k",
    "prefill_2k",
    "prefill_8k",
    "prefill_16k",
    "prefill_32k",
    "streams4",
)


def performance(info):
    return (((info or {}).get("devices") or {}).get(DEVICE) or {}).get(
        "performance"
    ) or {}


def headline(info):
    """{metric: (loom, llama.cpp)} from the last session that measured each timed metric, and that session."""
    out, last = {}, None
    for session in performance(info).get("sessions") or ():
        for key, metric in (session.get("metrics") or {}).items():
            if key in TIMED and (metric or {}).get("loom") and metric.get("baseline"):
                out[key] = (metric["loom"], metric["baseline"])
                last = session
    return out, last


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values)) if values else None


def package_commit(config):
    """The loom-port commit that built a card's package, from its llm_config.json."""
    commit = (((config or {}).get("generator") or {}).get("loom_port") or {}).get(
        "commit"
    ) or ""
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


def card_summary(repo, checkpoint, info):
    """The page's row for one card, or None when it has no Strix Halo measurement."""
    metrics, session = headline(info)
    if not metrics:
        return None
    ratios = {
        k: metrics[k][0] / metrics[k][1] for k in sorted(metrics, key=TIMED.index)
    }
    source = (session or {}).get("source") or ""
    return {
        "repo": repo,
        "checkpoint": checkpoint,
        "speedup": round(geomean(list(ratios.values())), 3),
        "metrics": {k: round(v, 3) for k, v in ratios.items()},
        "baseline": (performance(info).get("baseline") or {}).get("version"),
        "date": (session or {}).get("date"),
        "run": source.removeprefix("devlab-") if source.startswith("devlab-") else None,
        "commit": None,
    }


def summarize(cards, total):
    """COMMITS counts the measured cards per package commit, most first; cards the
    latest draft-sync could not rebuild keep an older commit's package."""
    speedups = [c["speedup"] for c in cards]
    baselines, commits = {}, {}
    for c in cards:
        baselines[c["baseline"]] = baselines.get(c["baseline"], 0) + 1
        commit = c.get("commit") or "unknown"
        commits[commit] = commits.get(commit, 0) + 1
    return {
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "cards": total,
        "measured": len(cards),
        "speedup_median": (round(statistics.median(speedups), 3) if speedups else None),
        "faster": sum(s > 1 for s in speedups),
        "baselines": dict(sorted(baselines.items(), key=lambda kv: str(kv[0]))),
        "commits": dict(sorted(commits.items(), key=lambda kv: (-kv[1], kv[0]))),
        "models": sorted(cards, key=lambda c: -c["speedup"]),
    }


def checkpoint_of(model):
    base = ((getattr(model, "card_data", None) or {}) or {}).get("base_model")
    if isinstance(base, list):
        base = base[0] if base else None
    return base


def fetch_json(repo, name, download, attempts=5):
    for attempt in range(attempts):
        try:
            with open(download(repo, name), encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts - 1:
                print(f"{repo}: no {name} ({type(exc).__name__})", flush=True)
                return None
            time.sleep(2 * (attempt + 1))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-o", required=True, help="hub.json to write")
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi, hf_hub_download

    def download(repo, name):
        return hf_hub_download(repo, name)

    models = list(HfApi().list_models(author=ORG, cardData=True))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        infos = list(
            pool.map(lambda m: fetch_json(m.id, "info.json", download), models)
        )
        cards = [
            row
            for model, info in zip(models, infos)
            if (row := card_summary(model.id, checkpoint_of(model), info))
        ]
        configs = pool.map(
            lambda c: fetch_json(c["repo"], "llm_config.json", download), cards
        )
        for card, config in zip(cards, configs):
            card["commit"] = package_commit(config)
    out = summarize(cards, len(models))
    with open(args.o, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(
        f"{out['cards']} cards, {out['measured']} measured, median speedup "
        f"{out['speedup_median']}, faster on {out['faster']}; package commits "
        + ", ".join(f"{c[:10]}={n}" for c, n in out["commits"].items())
    )


if __name__ == "__main__":
    main()
