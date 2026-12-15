# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Strix Halo (gfx1151) performance of the Loom Port cards on loom-draft, measured on DevLab.

devlab_bench.py schedule --skills DIR [--max 10] [--limit 20] [--cache F] [--dry-run] [--force A,B] [--llamacpp latest]
    Every loom-draft card whose llm_config.json names the loom-port commit that
    generated it (loom-draft.yml) and whose current programs have no Strix Halo
    performance session (info.json devices.strix-halo.performance.sessions[]
    .programs_sha256 against card_lib.programs_sha256 of the program/ files).
    A card republished with new programs needs a session again. Skipped: a
    card with a devlab-bench-model run queued or running, and a card whose
    current programs already have a run that failed in a Loom step. A run that
    failed only in publish is started again once (PUBLISH_RETRIES); one that
    failed elsewhere (runner lost, a download, the loom-serve build, llama.cpp)
    twice, each INFRA_WAIT after the failure (INFRA_RETRIES). Cards go by name.
    Dispatches devlab-bench-model.yml for up to --max cards, fewer while
    earlier runs still wait for a runner (one runner per card: at most --max
    runs waiting and --limit runs not finished). --force A,B starts those
    cards even when their failures would block them, ahead of the others.
    Every run benchmarks against --llamacpp (default latest).
devlab_bench.py llamacpp [BUILD=latest]
    The lemonade-sdk/llamacpp-rocm build to benchmark against: BUILD, or for
    latest the newest release with a Linux gfx1151 archive.
devlab_bench.py experiment --repo ORG/NAME --revision SHA --memory-bytes N --llamacpp BUILD --fast 0|1 -o EXP.json
    The loom-skills devlab_perf.sh experiment of one card: Loom's card preset
    and llama.cpp ROCm without drafting (Loom Port cards do not draft).
devlab_bench.py runtime --module MODULE.bazel --loom-serve BIN --commit SHA -o RUNTIME.json
    The identity of the loom-serve built from the card's loom-port commit, the
    server the programs need (published hrx-loom cannot serve them yet).
devlab_bench.py check OUT [--steps card|llama]
    Exit 1 unless every step of the job's summary.json passed (with --steps:
    only Loom's steps, or only llama.cpp's).
devlab_bench.py ingest --skills DIR --repo ORG/NAME --revision SHA --out OUT --run ID --url URL --llamacpp BUILD
    make_info.py perf on the job's files, make_info.py build --from-info,
    render_card.py, and a card-only upload (README.md, info.json, REPORT.md)
    on top of SHA: refused if the repository moved since.
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

import loom_draft

ORG = "loom-draft"
GPU = "strix-halo"
WORKFLOW = "devlab-bench-model.yml"
# loom-serve's budget on a Strix Halo (the device.json build_memory_gib is 75 GiB).
DEFAULT_MEMORY = 80_000_000_000
# Decode above ~100 tok/s on a Strix Halo: 6 sessions and --repeat-rows 3.
FAST_WEIGHTS = 2_500_000_000
WAITING = ("queued", "waiting", "pending", "requested")
FAILED = ("failure", "timed_out", "startup_failure")
# The llama.cpp ROCm baseline: "latest" is resolved to a build when a run starts.
LLAMACPP_REPO = "lemonade-sdk/llamacpp-rocm"
LLAMACPP_ASSET = "-ubuntu-rocm-gfx1151-x64.zip"
LATEST = "latest"
PUBLISH_RETRIES = 1
INFRA_RETRIES = 2
INFRA_WAIT = datetime.timedelta(hours=2)
# devlab-bench-model.yml bench steps whose failure is the card's.
CARD_STEPS = {"card steps passed"}
RUN_TITLE = re.compile(r"bench (\S+) ([0-9a-f]{16})")


def card_lib(skills):
    sys.path.insert(
        0, os.path.join(skills, "skills", "loom-benchmark", "scripts", "card")
    )
    import card_lib as cl

    return cl


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, document):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=1, sort_keys=True)
        f.write("\n")


def summary(lines):
    print("\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def run_title(repo, programs):
    return f"bench {repo} {programs[:16]}"


def github(path, method="GET", body=None):
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    request = urllib.request.Request(
        f"https://api.github.com/{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    return json.loads(data) if data else None


def gh(path, method="GET", body=None):
    return github(f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", method, body)


def newest_llamacpp(releases):
    """The tag of the newest published release in RELEASES (GitHub's newest
    first) with the Linux gfx1151 archive fetch_llamacpp.sh downloads."""
    for release in releases:
        if release.get("draft") or release.get("prerelease"):
            continue
        if any(
            a["name"].endswith(LLAMACPP_ASSET)
            and not a["name"].startswith("qualification")
            for a in release.get("assets") or []
        ):
            return release["tag_name"]
    raise SystemExit(f"no {LLAMACPP_REPO} release has a {LLAMACPP_ASSET} archive")


def resolve_llamacpp(build):
    """BUILD, or the newest lemonade-sdk/llamacpp-rocm build for "latest"."""
    if build != LATEST:
        return build
    return newest_llamacpp(github(f"repos/{LLAMACPP_REPO}/releases?per_page=30"))


def hub_json(repo, revision, path):
    """PATH of REPO at REVISION, read with HF_TOKEN (loom-draft repositories are private)."""
    request = urllib.request.Request(
        f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
    )
    if os.environ.get("HF_TOKEN"):
        request.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def bench_runs():
    """{(repo, programs[:16]): [run]} of devlab-bench-model.yml, from the run titles."""
    runs, page = {}, 1
    while True:
        try:
            got = gh(f"actions/workflows/{WORKFLOW}/runs?per_page=100&page={page}")
        except urllib.error.HTTPError as error:
            if error.code == 404:  # not on the default branch yet: no runs
                return runs
            raise
        for run in got["workflow_runs"]:
            match = RUN_TITLE.fullmatch(run.get("display_title") or "")
            if match:
                runs.setdefault(match.groups(), []).append(run)
        if len(got["workflow_runs"]) < 100:
            return runs
        page += 1


def failure_kind(jobs):
    """ "card": a Loom step of the bench failed; "publish": the bench passed and
    the ingest or upload failed; "infra": anything else."""
    bench = {job["name"]: job for job in jobs}.get("bench") or {}
    if bench.get("conclusion") == "success":
        return "publish"
    failed = {
        step["name"]
        for step in bench.get("steps") or []
        if step.get("conclusion") == "failure"
    }
    return "card" if failed & CARD_STEPS else "infra"


def iso(text):
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))


def failure_state(fails, kinds, now):
    """(state, why) of a card whose current programs have the failed runs FAILS
    (oldest first) of KINDS: "blocked", "wait" (an infra failure less than
    INFRA_WAIT ago) or "retry"."""
    publish, infra = kinds.count("publish"), kinds.count("infra")
    if "card" in kinds:
        return "blocked", "failed on these programs"
    if publish > PUBLISH_RETRIES:
        return "blocked", f"failed in publish {publish} times on these programs"
    if infra > INFRA_RETRIES:
        return "blocked", f"failed {infra} times on these programs (retries used up)"
    if kinds[-1] == "infra":
        after = iso(fails[-1]["updated_at"]) + INFRA_WAIT
        if after > now:
            return (
                "wait",
                f"infra failure {infra} of {INFRA_RETRIES}, retry after {after:%H:%M} UTC",
            )
        return (
            "retry",
            f"retry {infra} of {INFRA_RETRIES}: the last run failed outside Loom's steps",
        )
    return (
        "retry",
        f"retry {publish} of {PUBLISH_RETRIES}: the last run failed in publish only",
    )


def failure_states(runs, now):
    out = {}
    for key, rs in runs.items():
        fails = sorted(
            (r for r in rs if r["conclusion"] in FAILED), key=lambda r: r["updated_at"]
        )
        if fails:
            kinds = [
                failure_kind(gh(f"actions/runs/{r['id']}/jobs")["jobs"]) for r in fails
            ]
            out[key] = failure_state(fails, kinds, now)
    return out


def generator_commit(config):
    """The loom-port commit of a card's llm_config.json, or None for a card Loom Port did not publish."""
    generator = (config.get("generator") or {}).get("loom_port") or {}
    commit = generator.get("commit") or ""
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


def measured_programs(info):
    perf = ((info.get("devices") or {}).get(GPU) or {}).get("performance") or {}
    return sorted(
        {s.get("programs_sha256") for s in perf.get("sessions") or []} - {None}
    )


def checkpoint_bytes(lock):
    return sum(
        f.get("size") or 0
        for f in lock.get("files") or []
        if f["origin"].startswith("@checkpoint/")
        and "mmproj" not in f["origin"].lower()
    )


def card_facts(cl, repo, sha):
    """The card at SHA: its loom-port commit, programs_sha256, the programs its
    Strix Halo sessions measured, and its checkpoint size."""
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as d:
        snapshot_download(
            repo,
            revision=sha,
            local_dir=d,
            allow_patterns=[
                "program/**",
                "info.json",
                "model.json.lock",
                "llm_config.json",
            ],
        )
        commit = generator_commit(load_json(os.path.join(d, "llm_config.json")))
        if not commit:
            return {"sha": sha, "commit": None}
        return {
            "sha": sha,
            "commit": commit,
            "programs": cl.programs_sha256(d),
            "measured": measured_programs(load_json(os.path.join(d, "info.json"))),
            "weights": checkpoint_bytes(load_json(os.path.join(d, "model.json.lock"))),
        }


def nightly(skills):
    """{repo name, lowercase: entry} of loom-skills' .github/nightly-models.json (memory_bytes).
    Its llamacpp pins are the nightly gates' and do not apply here."""
    d = load_json(os.path.join(skills, ".github", "nightly-models.json"))
    return {m["repo"].split("/")[1].lower(): m for m in d["models"]}


def dispatch_inputs(repo, card, entry, llamacpp):
    return {
        "repo": repo,
        "revision": card["sha"],
        "programs": card["programs"][:16],
        "commit": card["commit"],
        "memory_bytes": str(entry.get("memory_bytes") or DEFAULT_MEMORY),
        "llamacpp": llamacpp,
        "fast": str(int(card["weights"] < FAST_WEIGHTS)),
    }


def plan(cards, cache, runs, states, force, slots):
    """(start, later, skipped, retried): the cards to start now, in order, the
    cards that need a run but got no slot, the cards held back and why, and why
    each restarted card is started again."""
    busy = {
        repo
        for (repo, _), rs in runs.items()
        if any(r["status"] != "completed" for r in rs)
    }
    need, skipped, retried = [], [], {}
    for repo in sorted(cards, key=lambda r: (r not in force, r.lower())):
        card = cache.get(repo) or {}
        if not card.get("commit") or not card.get("programs"):
            continue
        if card["programs"] in card["measured"]:
            continue
        state, why = states.get((repo, card["programs"][:16]), (None, None))
        if repo in busy:
            skipped.append((repo, "queued or running"))
        elif state in ("blocked", "wait") and repo not in force:
            skipped.append((repo, why))
        else:
            need.append(repo)
            if state:
                retried[repo] = (
                    f"forced: {why}" if repo in force and state != "retry" else why
                )
    return need[:slots], need[slots:], skipped, retried


def cmd_schedule(a):
    from huggingface_hub import HfApi

    cl = card_lib(a.skills)
    api = HfApi()
    cache = load_json(a.cache) if a.cache and os.path.exists(a.cache) else {}
    cards = {m.id: m.sha for m in api.list_models(author=ORG, expand=["sha"])}
    for repo, sha in sorted(cards.items()):
        if (cache.get(repo) or {}).get("sha") == sha:
            continue
        try:
            cache[repo] = card_facts(cl, repo, sha)
        except Exception as error:  # noqa: BLE001
            print(
                f"{repo}: unreadable at {sha[:12]} ({error!r:.200}), skipped this round"
            )
            cache.pop(repo, None)
    for repo in set(cache) - set(cards):
        del cache[repo]
    if a.cache:
        write_json(a.cache, cache)

    runs = bench_runs()
    waiting = sum(r["status"] in WAITING for rs in runs.values() for r in rs)
    active = sum(r["status"] != "completed" for rs in runs.values() for r in rs)
    states = failure_states(runs, datetime.datetime.now(datetime.timezone.utc))
    force = {
        f"{ORG}/{r.split('/')[-1]}"
        for r in (a.force or "").replace(" ", "").split(",")
        if r
    }
    slots = max(0, min(a.max - waiting, a.limit - active))
    start, later, skipped, retried = plan(cards, cache, runs, states, force, slots)
    ported = sum(bool((cache.get(r) or {}).get("commit")) for r in cards)
    entries = nightly(a.skills)
    lines = [
        f"loom-draft cards: {len(cards)}, from Loom Port: {ported}; need a Strix Halo session: "
        f"{len(start) + len(later) + len(skipped)}; runs waiting for a runner: {waiting}; runs not "
        f"finished: {active} of at most {a.limit}; dispatching {len(start)}"
        + (" (dry run)" if a.dry_run else "")
    ]
    for repo in start:
        card = cache[repo]
        inputs = dispatch_inputs(
            repo, card, entries.get(repo.split("/")[1].lower()) or {}, a.llamacpp
        )
        lines.append(
            f"- {repo} (programs {card['programs'][:12]}, loom-port {card['commit'][:10]}, "
            f"llama.cpp {inputs['llamacpp']})"
            + (f" ({retried[repo]})" if repo in retried else "")
        )
        if not a.dry_run:
            gh(
                f"actions/workflows/{WORKFLOW}/dispatches",
                "POST",
                {"ref": a.ref, "inputs": inputs},
            )
    lines += [f"- skipped {repo}: {why}" for repo, why in skipped]
    waiting_forced = [r for r in later if r in force]
    if waiting_forced:
        lines.append(f"- forced but no slot this round: {', '.join(waiting_forced)}")
    for repo in sorted(force - set(start) - set(later) - {r for r, _ in skipped}):
        card = cache.get(repo) or {}
        why = (
            "not on the Hub"
            if repo not in cards
            else (
                "not published by Loom Port"
                if not card.get("commit")
                else "its current programs are already measured"
            )
        )
        lines.append(f"- forced {repo}: not started, {why}")
    summary(lines)


def experiment(repo, revision, memory_bytes, llamacpp, fast):
    sessions = 6 if fast else 3
    steps = (
        ["perf:card:1"] * sessions
        + ["perf:card:1:long"] * sessions
        + ["c4:card", f"llama@rocm.np1:{sessions}", f"llama@rocm.np1:{sessions}:long"]
        + ["llamac4@rocm.nodraft"]
    )
    # An empty llama_spec on the job is no drafting; the experiment level reads it as "matched".
    job = {
        "name": "bench",
        "runner": "strix",
        "variants": [{"name": "card"}],
        "steps": steps,
        "llama_spec": "",
        **({"repeat_rows": 3} if fast else {}),
    }
    return {
        "card": f"{repo}@{revision}",
        "memory_bytes": memory_bytes,
        "kit": None,
        "llamacpp": llamacpp,
        "jobs": [job],
    }


def cmd_experiment(a):
    document = experiment(a.repo, a.revision, a.memory_bytes, a.llamacpp, a.fast)
    with open(a.o, "w", encoding="utf-8") as f:
        json.dump(document, f, indent=1)
    write_json(a.config, hub_json(a.repo, a.revision, "llm_config.json"))
    print(json.dumps(document, indent=1))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_identity(module_bazel, commit, loom_serve_sha256, artifact_id=None):
    """The make_info.py perf --hrx-loom identity of a loom-serve built from loom-port COMMIT."""
    return {
        "hrx_loom": f"loom-serve from loom-port {commit[:10]}",
        "source": "loom-port",
        "hrx_system_sha": loom_draft.hrx_pin(module_bazel),
        "loom_port_commit": commit,
        "loom_serve_sha256": loom_serve_sha256,
        "artifact_id": artifact_id,
        "branch": None,
        "wheel_sha256": None,
    }


def cmd_runtime(a):
    with open(a.module, encoding="utf-8") as f:
        identity = runtime_identity(
            f.read(), a.commit, sha256(a.loom_serve), artifact_id=a.artifact_id
        )
    write_json(a.o, identity)
    print(json.dumps(identity, indent=1))


def failed_steps(results, steps=None):
    if steps:
        results = {
            k: v
            for k, v in results.items()
            if k.startswith("llama") == (steps == "llama")
        }
    bad = [
        k
        for k, v in results.items()
        if re.match(r"(FAIL|ERROR|not supported)", str(v), re.I)
        or "FAIL" in str(v)[:40]
    ]
    return results, bad


def cmd_check(a):
    results, bad = failed_steps(
        load_json(os.path.join(a.out, "summary.json"))["results"], a.steps
    )
    for k, v in results.items():
        print(f"{k}: {v}")
    if bad or not results:
        sys.exit(f"{len(bad)} step(s) failed: {', '.join(bad) or 'no results'}")


def one(pattern):
    got = sorted(glob.glob(pattern))
    if len(got) != 1:
        sys.exit(f"expected one file {pattern}, found {got}")
    return got[0]


def presets_only_added(before, after):
    """None when AFTER is BEFORE plus presets that serve an existing preset's
    service, variant and programs (make_info.py build's device presets); else
    what else changed."""
    if {k: v for k, v in after.items() if k != "presets"} != {
        k: v for k, v in before.items() if k != "presets"
    }:
        return "outside presets"
    old, new = before.get("presets") or {}, after.get("presets") or {}
    changed = sorted(k for k in old if new.get(k) != old[k])
    if changed:
        return f"presets {', '.join(changed)} changed or removed"

    def keys(p):
        return p.get("service"), p.get("variant"), p.get("programs")

    known = {keys(p) for p in old.values()}
    odd = sorted(k for k in new.keys() - old.keys() if keys(new[k]) not in known)
    return (
        f"new presets {', '.join(odd)} serve something no existing preset does"
        if odd
        else None
    )


def stale_memory_bytes(cl, pkg, memory_bytes):
    """["--memory-bytes", N] when make_info.py build would refuse the card's
    card.memory_bytes as an older build's, with N this bench's budget; else []."""
    info = load_json(os.path.join(pkg, "info.json"))
    measured = {
        g["programs_sha256"]
        for d in (info.get("devices") or {}).values()
        for g in (d.get("gates") or {}).values()
        if g.get("programs_sha256")
    }
    if not (info.get("card") or {}).get("memory_bytes") or not measured:
        return []
    if cl.programs_sha256(pkg) in measured:
        return []
    return ["--memory-bytes", str(memory_bytes)]


def perf_package_dir(pkg):
    """(dir, cleanup_dir) passed to make_info.py perf --package.

    Loom Port v0.2.0 cards omit llm_config.json["chat"], which causes
    loom-skills' bench_common.Package to raise KeyError("chat") when
    make_info.py perf tries to count refused over_context prompts. Staging a
    directory with only program/ keeps programs_sha256 verification intact and
    lets fill_over_context_tokens count refused prompts directly from
    tokenizer.json."""
    cfg_path = os.path.join(pkg, "llm_config.json")
    if os.path.exists(cfg_path) and load_json(cfg_path).get("chat"):
        return pkg, None
    staged = tempfile.mkdtemp(prefix="perf-pkg-")
    program_src = os.path.join(pkg, "program")
    if os.path.isdir(program_src):
        shutil.copytree(program_src, os.path.join(staged, "program"))
    return staged, staged


def fill_over_context_tokens(evidence_path, loom_jsonl_path, pkg, skills):
    """Populate null over_context token counts in EVIDENCE_PATH using pkg/tokenizer.json."""
    ev = load_json(evidence_path)
    session = ((ev.get("performance") or {}).get("session")) or {}
    over = session.get("over_context")
    if not over:
        return False
    missing = {k for k, v in over.items() if v is None}
    if not missing:
        return False
    tok_path = os.path.join(pkg, "tokenizer.json")
    if not os.path.exists(tok_path):
        return False

    scripts_dir = os.path.join(skills, "skills", "loom-benchmark", "scripts")
    card_dir = os.path.join(scripts_dir, "card")
    for path in (card_dir, scripts_dir):
        if path not in sys.path:
            sys.path.insert(0, path)
    from bench_common import long_prompt, no_dummy_prefix
    from card_lib import ROOFLINE_METRIC
    from tokenizers import Tokenizer

    tok = no_dummy_prefix(Tokenizer.from_file(tok_path))
    card_key = {v: k for k, v in ROOFLINE_METRIC.items()}
    rows = []
    with open(loom_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    updated = False
    for row in rows:
        nonce = row.get("nonce")
        if not nonce:
            continue
        for metric in row.get("over_context") or []:
            key = card_key.get(metric)
            if not key or key not in missing:
                continue
            prompt_nonce = (
                nonce
                if metric.startswith("decode")
                else row.get("prefill_nonce", nonce)
            )
            count = len(
                tok.encode(
                    long_prompt(metric, prompt_nonce), add_special_tokens=False
                ).ids
            )
            prev = over[key]
            if prev is None or count < prev:
                over[key] = count
                updated = True
    if updated:
        write_json(evidence_path, ev)
    return updated


def cmd_ingest(a):
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

    api = HfApi()
    head = api.model_info(a.repo).sha
    if head != a.revision and not a.no_upload:
        sys.exit(
            f"{a.repo} moved from {a.revision[:12]} to {head[:12]} since this job fetched it: "
            "not ingested (the new revision is scheduled on its own)"
        )
    card = os.path.join(a.skills, "skills", "loom-benchmark", "scripts", "card")
    out = os.path.abspath(a.out)
    pkg = tempfile.mkdtemp(prefix="card-")
    snapshot_download(
        a.repo,
        revision=a.revision,
        local_dir=pkg,
        allow_patterns=[
            "program/**",
            "*.json",
            "*.lock",
            "README.md",
            "REPORT.md",
            "weights.loom",
        ],
    )
    shutil.rmtree(os.path.join(pkg, ".cache"), ignore_errors=True)
    with open(os.path.join(pkg, "model.json"), "rb") as f:
        model_before = f.read()
    generator = (
        load_json(os.path.join(pkg, "llm_config.json")).get("generator") or {}
    ).get("loom_port") or {}

    def run(*args):
        print("+", " ".join(args), flush=True)
        subprocess.run([sys.executable, *args], check=True)

    run(
        os.path.join(card, "pull_devlab.py"),
        "--identity",
        out,
        "--device-out",
        os.path.join(out, "device.json"),
    )
    llama = one(os.path.join(out, "perf_llamacpp-rocm.np1_n*.jsonl"))
    n_max = re.search(r"_n(\d+)\.jsonl$", llama).group(1)
    args_file = next(
        p
        for p in (
            os.path.join(out, f"llamacpp_args-rocm.np1.n{n_max}.txt"),
            os.path.join(out, "llamacpp_args-rocm.np1.txt"),
        )
        if os.path.exists(p)
    )
    with open(args_file, encoding="utf-8") as f:
        baseline_args = f.read().strip()
    with open(os.path.join(out, "programs_sha256.txt"), encoding="utf-8") as f:
        fetched = f.read().strip()
    hits = os.path.join(out, "baseline_cache_hits.json")
    evidence = os.path.join(out, "ev_perf.json")
    loom_jsonl = os.path.join(out, "perf_card.jsonl")
    perf_pkg, perf_pkg_cleanup = perf_package_dir(pkg)
    try:
        run(
            os.path.join(card, "make_info.py"),
            "perf",
            "--loom-jsonl",
            loom_jsonl,
            "--llama-jsonl",
            llama,
            "--c4-loom",
            os.path.join(out, "c4_card.txt"),
            "--c4-llama",
            one(os.path.join(out, "c4_llamacpp-rocm*_n*.txt")),
            "--package",
            perf_pkg,
            "--source-kind",
            "devlab",
            "--run",
            a.run,
            "--url",
            a.url,
            "--device",
            os.path.join(out, "device.json"),
            "--hrx-loom",
            os.path.join(out, "runtime.json"),
            "--baseline-version",
            f"llamacpp-rocm/{a.llamacpp}",
            "--baseline-args",
            baseline_args,
            *(["--baseline-cache-hits", hits] if os.path.exists(hits) else []),
            "--fetched-programs",
            fetched,
            "--gpu",
            GPU,
            "-o",
            evidence,
        )
    finally:
        if perf_pkg_cleanup:
            shutil.rmtree(perf_pkg_cleanup, ignore_errors=True)
    fill_over_context_tokens(evidence, loom_jsonl, pkg, a.skills)
    run(
        os.path.join(card, "make_info.py"),
        "build",
        pkg,
        "--from-info",
        os.path.join(pkg, "info.json"),
        "--evidence",
        evidence,
        *stale_memory_bytes(card_lib(a.skills), pkg, a.memory_bytes),
    )
    with open(os.path.join(pkg, "model.json"), "rb") as f:
        model_changed = f.read() != model_before
    if model_changed:
        why = presets_only_added(
            json.loads(model_before), load_json(os.path.join(pkg, "model.json"))
        )
        if why:
            sys.exit(
                f"make_info.py build changed model.json ({why}): a card-only upload "
                "would not match its package; not uploaded"
            )
    loom_draft.undetermined_features(Path(pkg) / "info.json")
    run(os.path.join(card, "render_card.py"), pkg)
    loom_draft.restate_generator(Path(pkg) / "README.md", generator)
    if a.no_upload:
        print(f"not uploaded (--no-upload): the card is in {pkg}")
        return
    files = ("README.md", "info.json", "REPORT.md") + (
        ("model.json",) if model_changed else ()
    )
    operations = [
        CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(pkg, f))
        for f in files
        if os.path.exists(os.path.join(pkg, f))
    ]
    commit = api.create_commit(
        a.repo,
        operations,
        parent_commit=a.revision,
        commit_message="Strix Halo performance (DevLab)",
        commit_description=f"devlab_perf.sh job {a.url}, ingested with make_info.py perf --source-kind devlab.",
    )
    summary([f"{a.repo}: Strix Halo performance uploaded ({commit.oid[:12]})"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("schedule")
    s.add_argument("--skills", required=True)
    s.add_argument("--max", type=int, default=10)
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--cache")
    s.add_argument("--ref", default="main")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument(
        "--force",
        help="comma-separated loom-draft repositories started first, even after failures",
    )
    s.add_argument(
        "--llamacpp",
        default=LATEST,
        help=f"{LLAMACPP_REPO} build for every card (default: {LATEST}, resolved when each run starts)",
    )
    b = commands.add_parser("llamacpp")
    b.add_argument("build", nargs="?", default=LATEST)
    e = commands.add_parser("experiment")
    e.add_argument("--repo", required=True)
    e.add_argument("--revision", required=True)
    e.add_argument("--memory-bytes", type=int, required=True)
    e.add_argument("--llamacpp", required=True)
    e.add_argument("--fast", type=int, default=0)
    e.add_argument(
        "--config", required=True, help="where to write the card's llm_config.json"
    )
    e.add_argument("-o", required=True)
    r = commands.add_parser("runtime")
    r.add_argument(
        "--module", required=True, help="MODULE.bazel of the loom-port commit"
    )
    r.add_argument("--loom-serve", required=True)
    r.add_argument("--commit", required=True)
    r.add_argument(
        "--artifact-id",
        type=int,
        default=None,
        help="GitHub Actions artifact ID when loom-serve came from a nightly build",
    )
    r.add_argument("-o", required=True)
    c = commands.add_parser("check")
    c.add_argument("out")
    c.add_argument("--steps", choices=("card", "llama"))
    i = commands.add_parser("ingest")
    for flag in (
        "--skills",
        "--repo",
        "--revision",
        "--out",
        "--run",
        "--url",
        "--llamacpp",
    ):
        i.add_argument(flag, required=True)
    i.add_argument("--memory-bytes", type=int, default=DEFAULT_MEMORY)
    i.add_argument(
        "--no-upload", action="store_true", help="write the card locally only"
    )
    a = parser.parse_args(argv)
    handlers = {
        "schedule": cmd_schedule,
        "llamacpp": lambda a: print(resolve_llamacpp(a.build)),
        "experiment": cmd_experiment,
        "runtime": cmd_runtime,
        "check": cmd_check,
        "ingest": cmd_ingest,
    }
    handlers[a.command](a)


if __name__ == "__main__":
    main()
