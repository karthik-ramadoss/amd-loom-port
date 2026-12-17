# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Write SITE/assets/report-data.js from the artifacts of .github/workflows/report.yml.

The report page reads every number from that one generated file, so no number on it is typed by hand. A section whose
job failed (or didn't run) keeps its previous value and its previous run, so the page shows how old it is.

    python docs/build_data.py --artifacts DIR --run-url URL --commit SHA [--results coverage=success,hub=success]
        [--site SITE]

DIR holds the downloaded artifacts: report-coverage/ (coverage.json, from the latest draft-sync results.json) and
report-hub/ (hub.json). SITE is the root of the published page, docs/ by default; report.yml points it at a checkout
of the gh-pages branch, the only place the generated data is committed (docs/.gitignore keeps it off main).

The Hugging Face avatar of each measured card's GGUF uploader is downloaded here too, into SITE/assets/avatars/, so
the page never loads anything from Hugging Face (some corporate proxies block it). An org whose file is already there
is neither looked up nor downloaded again; delete the file to refresh it.
"""

import argparse
import datetime
import glob
import json
import os
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "window.REPORT_DATA = "
SECTIONS = {
    "coverage": ("report-coverage", "coverage.json"),
    "hub": ("report-hub", "hub.json"),
}
EXT = {
    "image/webp": "webp",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/svg+xml": "svg",
}


def previous(path):
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        return json.loads(text[text.index(PREFIX) + len(PREFIX) :].rstrip().rstrip(";"))
    except (OSError, ValueError):
        return {}


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def avatar(name):
    """Avatar URL for a Hugging Face org or user, or None if neither lookup answers."""
    for kind in ("organizations", "users"):
        url = f"https://huggingface.co/api/{kind}/{urllib.parse.quote(name)}/avatar"
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                found = json.load(r).get("avatarUrl")
        except (OSError, ValueError):
            continue
        if found:
            return found
    return None


def avatar_file(site, org):
    """Path of ORG's avatar relative to SITE, downloading it on first use; None if Hugging Face has none."""
    avatars = os.path.join(site, "assets", "avatars")
    have = glob.glob(os.path.join(avatars, f"{glob.escape(org)}.*"))
    if not have:
        url = avatar(org)
        if not url:
            return None
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                ext, body = EXT.get(r.headers.get_content_type()), r.read()
        except (OSError, ValueError):
            return None
        if not ext:
            return None
        os.makedirs(avatars, exist_ok=True)
        have = [os.path.join(avatars, f"{org}.{ext}")]
        with open(have[0], "wb") as f:
            f.write(body)
    return os.path.relpath(have[0], site).replace(os.sep, "/")


def card_orgs(hub):
    """The GGUF uploader of every measured card in HUB, from the checkpoint its package was exported from."""
    return {
        m["checkpoint"].split("/")[0]
        for m in hub.get("models", ())
        if m.get("checkpoint")
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--run-url", default=None)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--results", default="", help="job=result,... (needs.<job>.result)")
    ap.add_argument("--site", default=HERE, help="root of the published page")
    a = ap.parse_args()
    out = os.path.join(a.site, "assets", "report-data.js")

    results = dict(kv.split("=", 1) for kv in a.results.split(",") if "=" in kv)
    old = previous(out)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    data = {"generated": now, "run": a.run_url, "commit": a.commit}
    for key, (artifact, name) in SECTIONS.items():
        fresh = load(os.path.join(a.artifacts, artifact, name))
        if fresh is not None and results.get(key, "success") == "success":
            data[key] = {
                "date": now,
                "run": a.run_url,
                "commit": a.commit,
                "data": fresh,
            }
        elif old.get(key):
            data[key] = old[key] | {
                "stale": True,
                "last_result": results.get(key, "missing"),
            }
        else:
            data[key] = None
    if data.get("hub"):
        orgs = sorted(card_orgs(data["hub"]["data"]), key=str.lower)
        data["avatars"] = {o: avatar_file(a.site, o) for o in orgs}
        missing = sum(v is None for v in data["avatars"].values())
        print(f"avatars: {len(orgs)} orgs, {missing} without one")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "// Generated by docs/build_data.py from the artifacts of .github/workflows/report.yml. Do not edit.\n"
        )
        f.write(PREFIX)
        json.dump(data, f, indent=1)
        f.write(";\n")
    print(
        f"{out}: "
        + ", ".join(
            f"{k} {'new' if data.get(k) and not data[k].get('stale') else 'kept' if data.get(k) else 'none'}"
            for k in SECTIONS
        )
    )


if __name__ == "__main__":
    main()
