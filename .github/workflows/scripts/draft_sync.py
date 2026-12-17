# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Sync the top Hugging Face GGUF models to loom-draft when their packages change.

  draft_sync.py --loom-port BIN --work DIR [--limit 500] [--sort downloads]
                [--quant Q4_K_XL,Q4_K_M] [--card-tools DIR] [--commit SHA] [--dry-run]
                [--no-prune] [--max-prune 50]

1. Queries Hugging Face for the top --limit LLM GGUF repositories (accepting
   text-generation, image-text-to-text, and untagged LLM repos while excluding
   audio, image/video generation, embedding, and other non-LLM models), or uses
   --only when provided.
2. For each checkpoint, resolves, exports with loom-port, and lays out / renders
   the card using the shared helpers in loom_draft.py (removing downloaded GGUF
   weights immediately after export to keep runner disk usage bounded).
3. Compares each built repository's non-card files against the live
   loom-draft/<name> repository:
     new        repository does not exist on loom-draft yet
     programs   program/* or weights.loom differs (DevLab will re-measure it)
     package    other non-card files differ beyond upstream revision / commit
     metadata   only upstream checkpoint revision or loom_port.commit differs
     unchanged  non-card files match byte-for-byte
4. Uploads repositories in state new or programs (plus any repo named in
   --push-package whose state is package), leaving unchanged models and their
   existing DevLab measurements untouched.
5. After a full top-N run (not --only), deletes every loom-draft repository
   that is no longer a converting member of the target list: its checkpoint
   left the top N, was skipped, or loom-port now reports it unsupported. Repos
   whose run ended in error are kept. Pruning is refused when the run fell
   short of the target or would delete more than --max-prune repositories.
"""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import devlab_bench  # noqa: E402
import loom_draft  # noqa: E402

CARD_FILES = frozenset({"README.md", "REPORT.md", "info.json"})
DEFAULT_LIMIT = 500
DEFAULT_MAX_PRUNE = 50
PRUNE_STATES = frozenset({"unsupported"})
DEFAULT_PUSH_STATES = frozenset({"new", "programs"})
METADATA_JSON_FILES = frozenset({"model.json", "model.json.lock", "llm_config.json"})
LLM_PIPELINE_TAGS = frozenset({None, "", "text-generation", "image-text-to-text"})
NON_LLM_TAGS = frozenset(
    {
        "audio",
        "audio.cpp",
        "asr",
        "automatic-speech-recognition",
        "speech",
        "speech-to-text",
        "text-to-speech",
        "tts",
        "text-to-audio",
        "audio-to-audio",
        "audio-classification",
        "voice-conversion",
        "transcribe.cpp",
        "whisper",
        "text-to-image",
        "image-to-image",
        "text-to-video",
        "image-to-video",
        "image-text-to-video",
        "video-generation",
        "text-to-3d",
        "image-to-3d",
        "diffusers",
        "stable-diffusion",
        "stable-diffusion.cpp",
        "comfyui",
        "embedding",
        "embeddings",
        "sentence-similarity",
        "reranker",
        "rerank",
        "text-ranking",
        "text-classification",
        "token-classification",
        "zero-shot-classification",
        "fill-mask",
        "image-classification",
        "decision-model",
        "text-encoder",
    }
)


def is_llm_model(model):
    """True when MODEL is an LLM (including multimodal LLMs), excluding audio/diffusion/encoders."""
    pipeline_tag = getattr(model, "pipeline_tag", None)
    if pipeline_tag not in LLM_PIPELINE_TAGS:
        return False
    tags = {tag.lower() for tag in (getattr(model, "tags", None) or ())}
    return not (tags & NON_LLM_TAGS)


def iter_candidate_checkpoints(api, sort="downloads", max_candidates=None):
    """Yield Hugging Face LLM GGUF repository IDs in SORT order (excluding non-LLMs)."""
    fetch_limit = max(max_candidates * 5, 50) if max_candidates is not None else None
    models = api.list_models(filter="gguf", sort=sort, limit=fetch_limit)
    yielded = 0
    for model in models:
        if not is_llm_model(model):
            continue
        yield model.id
        yielded += 1
        if max_candidates is not None and yielded >= max_candidates:
            break


def discover_checkpoints(api, limit=DEFAULT_LIMIT, sort="downloads"):
    """Top LIMIT Hugging Face LLM GGUF repositories (no audio/diffusion/encoder repos)."""
    if limit <= 0:
        return []
    return list(iter_candidate_checkpoints(api, sort=sort, max_candidates=limit))


def git_blob_and_sha256(path):
    """Return (git blob SHA-1, file SHA-256) hex digests for PATH."""
    data = Path(path).read_bytes()
    blob_header = f"blob {len(data)}\0".encode("ascii")
    return (
        hashlib.sha1(blob_header + data).hexdigest(),
        hashlib.sha256(data).hexdigest(),
    )


def norm_json_doc(name, text):
    """Parse and normalize JSON metadata so commit/revision-only churn is ignored."""
    doc = json.loads(text)
    if name == "model.json":
        for origin in (doc.get("origins") or {}).values():
            if isinstance(origin, dict):
                origin.pop("revision", None)
    elif name == "model.json.lock":
        for origin in (doc.get("origins") or {}).values():
            if not isinstance(origin, dict):
                continue
            if isinstance(origin.get("requested"), dict):
                origin["requested"].pop("revision", None)
            if isinstance(origin.get("resolved"), dict):
                origin["resolved"].pop("revision", None)
    elif name == "llm_config.json":
        gen = (doc.get("generator") or {}).get("loom_port")
        if isinstance(gen, dict):
            gen.pop("commit", None)
    return doc


def norm_json(name, text):
    """Normalized JSON string representation of metadata file NAME."""
    return json.dumps(norm_json_doc(name, text), sort_keys=True)


def is_metadata_only_json_diff(name, remote_text, local_text):
    """True when REMOTE_TEXT and LOCAL_TEXT differ only in commit/revision or DevLab presets."""
    theirs = norm_json_doc(name, remote_text)
    ours = norm_json_doc(name, local_text)
    if theirs == ours:
        return True
    if name == "model.json":
        return devlab_bench.presets_only_added(ours, theirs) is None
    return False


def same_program_text(repo, rel_path, local_path, download_fn):
    """Treat CRLF-only line ending differences in program/ files as identical."""
    if not rel_path.startswith("program/"):
        return False
    remote_bytes = Path(download_fn(repo, rel_path)).read_bytes()
    local_bytes = Path(local_path).read_bytes()
    return b"\r\n" in remote_bytes and remote_bytes.replace(
        b"\r\n", b"\n"
    ) == local_bytes.replace(b"\r\n", b"\n")


def compare_repo(api, repo, out_dir, download_fn=None):
    """Classify OUT_DIR against live REPO: new | programs | package | metadata | unchanged."""

    def fetch(repo_id, rel_path):
        if download_fn is not None:
            return download_fn(repo_id, rel_path)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id, rel_path)

    if not api.repo_exists(repo):
        return "new", []

    remote = {}
    for entry in api.list_repo_tree(repo, recursive=True, expand=False):
        if (
            getattr(entry, "blob_id", None) is not None
            or getattr(entry, "size", None) is not None
        ):
            lfs = getattr(entry, "lfs", None)
            remote[entry.path] = (
                getattr(entry, "blob_id", None),
                getattr(lfs, "sha256", None) if lfs is not None else None,
            )
    remote.pop(".gitattributes", None)

    out_path = Path(out_dir)
    local = {
        p.relative_to(out_path).as_posix() for p in out_path.rglob("*") if p.is_file()
    } - {".gitattributes"}

    diff = []
    for rel in sorted((local | set(remote)) - CARD_FILES):
        if rel not in remote or rel not in local:
            diff.append(rel)
            continue
        blob_oid, file_sha = git_blob_and_sha256(out_path / rel)
        remote_oid, remote_sha = remote[rel]
        if remote_oid != blob_oid and remote_sha != file_sha:
            if not same_program_text(repo, rel, out_path / rel, fetch):
                diff.append(rel)

    if any(f.startswith("program/") or f == "weights.loom" for f in diff):
        return "programs", diff

    meta_only = []
    for rel in diff:
        if rel in METADATA_JSON_FILES and rel in remote and rel in local:
            theirs = Path(fetch(repo, rel)).read_text("utf-8")
            ours = (out_path / rel).read_text("utf-8")
            try:
                if is_metadata_only_json_diff(rel, theirs, ours):
                    meta_only.append(rel)
            except ValueError:
                pass

    rest = [f for f in diff if f not in meta_only]
    if rest:
        return "package", rest
    if meta_only:
        return "metadata", meta_only
    return "unchanged", []


def should_push(
    state,
    repo_short_name,
    push_states=DEFAULT_PUSH_STATES,
    push_package_only=frozenset(),
):
    if state in push_states:
        return True
    return state == "package" and repo_short_name in push_package_only


def _last_line(text, fallback=""):
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:240] if lines else fallback


def process_checkpoint(
    checkpoint,
    *,
    api,
    work,
    loom_port,
    quant=loom_draft.DEFAULT_QUANT,
    prefill_capacity=loom_draft.DEFAULT_PREFILL_CAPACITY,
    max_gb=50.0,
    card_tools=None,
    commit=None,
    generator_version=None,
    hrx_system=None,
    dry_run=False,
    push_package_only=frozenset(),
    export_timeout=1800,
    download_fn=None,
    export_fn=None,
    card_fn=None,
    upload_fn=None,
    resolve_fn=None,
):
    """Resolve, export, render, compare, and conditionally upload one checkpoint."""
    resolve_fn = resolve_fn or loom_draft.resolve_checkpoint
    export_fn = export_fn or loom_draft.export_package
    card_fn = card_fn or loom_draft.build_card
    upload_fn = upload_fn or loom_draft.upload_repo

    name = loom_draft.repo_name(checkpoint)
    repo = f"{loom_draft.ORG}/{name}"
    work_path = Path(work)
    model_work = work_path / "models" / name
    logs_dir = work_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(model_work, ignore_errors=True)

    started = time.monotonic()
    record = {
        "checkpoint": checkpoint,
        "name": name,
        "repo": repo,
        "state": "error",
    }

    try:
        try:
            source = resolve_fn(
                checkpoint,
                work=model_work / "source",
                quant=quant,
                max_gb=max_gb or None,
                api=api,
                download_fn=download_fn,
            )
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            record["state"] = "skipped"
            record["detail"] = str(exc)[:240]
            return record

        record["file"] = source["file"]
        record["revision"] = source["revision"]

        pkg_dir = model_work / "package"
        export_started = time.monotonic()
        try:
            proc = export_fn(
                loom_port,
                source,
                pkg_dir,
                prefill_capacity=prefill_capacity,
                timeout=export_timeout,
                capture_output=True,
            )
        except subprocess.TimeoutExpired as exc:
            log_text = (
                exc.stdout.decode("utf-8", "replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            (logs_dir / f"{name}.log").write_text(log_text, "utf-8")
            record["state"] = "unsupported"
            record["detail"] = f"loom-port timed out after {export_timeout}s"
            return record
        finally:
            shutil.rmtree(model_work / "source" / "checkpoint", ignore_errors=True)

        record["export_seconds"] = round(time.monotonic() - export_started, 1)
        log_text = getattr(proc, "stdout", "") or ""
        (logs_dir / f"{name}.log").write_text(log_text, "utf-8")
        if proc.returncode != 0:
            record["state"] = "unsupported"
            record["detail"] = _last_line(
                log_text, f"loom-port exited with code {proc.returncode}"
            )
            return record

        repo_dir = model_work / "repo"
        try:
            card_kwargs = {
                "card_tools": card_tools,
                "commit": commit,
            }
            if generator_version:
                card_kwargs["generator_version"] = generator_version
            if hrx_system:
                card_kwargs["hrx_system"] = hrx_system
            card_fn(
                source,
                pkg_dir,
                repo_dir,
                **card_kwargs,
            )
        except SystemExit as exc:
            record["state"] = "skipped"
            record["detail"] = str(exc)[:240]
            return record

        state, diff = compare_repo(api, repo, repo_dir, download_fn=download_fn)
        record["state"] = state
        record["diff"] = diff

        if should_push(state, name, push_package_only=push_package_only):
            commit_prefix = (commit or "local")[:10]
            message = f"loom-port {commit_prefix}: {checkpoint} {source['file']}"
            if dry_run:
                record["would_push"] = True
            else:
                try:
                    uploaded = upload_fn(repo_dir, repo, message=message, api=api)
                    record["previous_state"] = state
                    record["state"] = "pushed"
                    record["commit_url"] = getattr(
                        uploaded, "commit_url", str(uploaded)
                    )
                except Exception as exc:  # noqa: BLE001
                    record["push_error"] = repr(exc)[:300]
        return record
    except Exception as exc:  # noqa: BLE001
        record["state"] = "error"
        record["detail"] = repr(exc)[:300]
        record["trace"] = traceback.format_exc()[-1000:]
        return record
    finally:
        record["seconds"] = round(time.monotonic() - started, 1)
        shutil.rmtree(model_work, ignore_errors=True)


def prune_repos(
    records,
    *,
    api,
    target,
    dry_run=False,
    max_prune=DEFAULT_MAX_PRUNE,
    delete_fn=None,
):
    """Delete loom-draft repos outside the converting top-TARGET RECORDS.

    Returns {"status": ..., "detail": ..., "repos": [{"repo", "state", ...}]}.
    """
    delete_fn = delete_fn or (lambda repo: api.delete_repo(repo, repo_type="model"))
    if len(records) < target:
        return {
            "status": "refused",
            "detail": f"only {len(records)} of {target} target models were attempted",
            "repos": [],
        }

    keep = {r["repo"] for r in records if r["state"] not in PRUNE_STATES}
    existing = {m.id for m in api.list_models(author=loom_draft.ORG)}
    stale = sorted(existing - keep)
    if len(stale) > max_prune:
        return {
            "status": "refused",
            "detail": f"{len(stale)} stale repositories exceed --max-prune {max_prune}",
            "repos": [{"repo": repo, "state": "kept"} for repo in stale],
        }

    pruned = []
    for repo in stale:
        if dry_run:
            pruned.append({"repo": repo, "state": "would delete"})
            continue
        try:
            delete_fn(repo)
            pruned.append({"repo": repo, "state": "deleted"})
        except Exception as exc:  # noqa: BLE001
            pruned.append({"repo": repo, "state": "error", "detail": repr(exc)[:300]})
    return {"status": "ok", "detail": "", "repos": pruned}


def render_prune_summary(prune):
    repos = prune["repos"]
    lines = [f"### Pruned loom-draft repositories ({len(repos)})", ""]
    if prune["status"] == "refused":
        lines.extend([f"Pruning refused: {prune['detail']}.", ""])
    if repos:
        lines.extend(["| Repository | State | Detail |", "| --- | --- | --- |"])
        for rec in repos:
            lines.append(
                f"| `{rec['repo']}` | `{rec['state']}` | {rec.get('detail', '')} |"
            )
        lines.append("")
    return "\n".join(lines)


def render_summary(
    records, *, dry_run=False, sort="downloads", limit=DEFAULT_LIMIT, skipped=None
):
    counts = collections.Counter(r["state"] for r in records)
    title = "## loom-draft sync" + (" (dry run)" if dry_run else "")
    if skipped is not None:
        skip_note = f", skipped {len(skipped)} candidates" if skipped else ""
        header = (
            f"Top {len(records)} attempted Hugging Face LLM GGUF models "
            f"(target={limit}, `sort={sort}`{skip_note}): "
        )
    else:
        header = f"Top {limit} Hugging Face LLM GGUF models (`sort={sort}`): "
    lines = [
        title,
        "",
        header
        + ", ".join(f"{state}={count}" for state, count in sorted(counts.items())),
        "",
        "| # | Checkpoint | loom-draft repo | State | Time | Detail |",
        "| ---: | --- | --- | --- | ---: | --- |",
    ]
    for index, rec in enumerate(records, 1):
        state = rec["state"]
        if rec.get("previous_state"):
            state = f"{state} ({rec['previous_state']})"
        elif rec.get("would_push"):
            state = f"would push ({state})"
        detail = rec.get("push_error") or rec.get("detail") or ""
        if not detail and rec.get("commit_url"):
            detail = f"[commit]({rec['commit_url']})"
        elif not detail and rec.get("diff"):
            shown = ", ".join(rec["diff"][:4])
            if len(rec["diff"]) > 4:
                shown += f" (+{len(rec['diff']) - 4} more)"
            detail = shown
        lines.append(
            f"| {index} | `{rec['checkpoint']}` | `{rec['repo']}` | `{state}` "
            f"| {rec.get('seconds', 0):.1f}s | {detail} |"
        )
    lines.append("")
    if skipped:
        lines.extend(
            [
                "<details>",
                f"<summary>Skipped candidates ({len(skipped)})</summary>",
                "",
                "| # | Checkpoint | Time | Detail |",
                "| ---: | --- | ---: | --- |",
            ]
        )
        for index, rec in enumerate(skipped, 1):
            detail = rec.get("detail") or ""
            lines.append(
                f"| {index} | `{rec['checkpoint']}` | {rec.get('seconds', 0):.1f}s | {detail} |"
            )
        lines.extend(["", "</details>", ""])
    return "\n".join(lines)


def append_summary(markdown):
    print(markdown, flush=True)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(markdown + "\n")


def sync_checkpoints(
    checkpoints,
    *,
    api,
    work,
    loom_port,
    quant=loom_draft.DEFAULT_QUANT,
    prefill_capacity=loom_draft.DEFAULT_PREFILL_CAPACITY,
    max_gb=50.0,
    card_tools=None,
    commit=None,
    generator_version=None,
    hrx_system=None,
    dry_run=False,
    push_package_only=frozenset(),
    sort="downloads",
    export_timeout=1800,
    target=None,
    prune=False,
    max_prune=DEFAULT_MAX_PRUNE,
    download_fn=None,
    export_fn=None,
    card_fn=None,
    upload_fn=None,
    resolve_fn=None,
    delete_fn=None,
):
    work_path = Path(work)
    work_path.mkdir(parents=True, exist_ok=True)
    records = []
    skipped_records = []

    if target is None:
        checkpoint_list = list(checkpoints)
        for index, checkpoint in enumerate(checkpoint_list, 1):
            print(f"[{index}/{len(checkpoint_list)}] {checkpoint}", flush=True)
            rec = process_checkpoint(
                checkpoint,
                api=api,
                work=work_path,
                loom_port=loom_port,
                quant=quant,
                prefill_capacity=prefill_capacity,
                max_gb=max_gb,
                card_tools=card_tools,
                commit=commit,
                generator_version=generator_version,
                hrx_system=hrx_system,
                dry_run=dry_run,
                push_package_only=push_package_only,
                export_timeout=export_timeout,
                download_fn=download_fn,
                export_fn=export_fn,
                card_fn=card_fn,
                upload_fn=upload_fn,
                resolve_fn=resolve_fn,
            )
            records.append(rec)
            print(
                f"  -> {rec['repo']}: {rec['state']} ({rec['seconds']:.1f}s) "
                f"{rec.get('push_error') or rec.get('detail') or rec.get('diff') or ''}",
                flush=True,
            )
    else:
        for checkpoint in checkpoints:
            if len(records) >= target:
                break
            print(
                f"[{len(records) + 1}/{target} attempted, {len(skipped_records)} skipped] {checkpoint}",
                flush=True,
            )
            rec = process_checkpoint(
                checkpoint,
                api=api,
                work=work_path,
                loom_port=loom_port,
                quant=quant,
                prefill_capacity=prefill_capacity,
                max_gb=max_gb,
                card_tools=card_tools,
                commit=commit,
                generator_version=generator_version,
                hrx_system=hrx_system,
                dry_run=dry_run,
                push_package_only=push_package_only,
                export_timeout=export_timeout,
                download_fn=download_fn,
                export_fn=export_fn,
                card_fn=card_fn,
                upload_fn=upload_fn,
                resolve_fn=resolve_fn,
            )
            if rec["state"] == "skipped":
                skipped_records.append(rec)
                print(
                    f"  -> skipped #{len(skipped_records)} ({rec['seconds']:.1f}s) "
                    f"{rec.get('detail') or ''}",
                    flush=True,
                )
            else:
                records.append(rec)
                print(
                    f"  -> [{len(records)}/{target}] {rec['repo']}: {rec['state']} "
                    f"({rec['seconds']:.1f}s) "
                    f"{rec.get('push_error') or rec.get('detail') or rec.get('diff') or ''}",
                    flush=True,
                )

    payload = {
        "commit": commit,
        "sort": sort,
        "quant": quant,
        "dry_run": dry_run,
        "models": records,
    }
    if target is not None:
        payload["target"] = target
        payload["skipped"] = skipped_records
    prune_result = None
    if prune and target is not None and target > 0:
        prune_result = prune_repos(
            records,
            api=api,
            target=target,
            dry_run=dry_run,
            max_prune=max_prune,
            delete_fn=delete_fn,
        )
        payload["prune"] = prune_result
    loom_draft.write_json(work_path / "results.json", payload)
    summary = render_summary(
        records,
        dry_run=dry_run,
        sort=sort,
        limit=target if target is not None else len(records),
        skipped=skipped_records if target is not None else None,
    )
    if prune_result is not None:
        summary += "\n" + render_prune_summary(prune_result)
    append_summary(summary)
    failed = [r for r in records if r["state"] == "error" or r.get("push_error")]
    if prune_result is not None:
        failed += [r for r in prune_result["repos"] if r["state"] == "error"]
        if prune_result["status"] == "refused":
            failed.append(prune_result)
    return 1 if failed else 0


def parse_csv(value):
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--loom-port", required=True, help="path to loom-port binary")
    parser.add_argument("--work", required=True, help="scratch directory for sync run")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="target number of top non-skipped Hugging Face GGUF models to attempt to convert",
    )
    parser.add_argument(
        "--sort",
        default="downloads",
        choices=("downloads", "trending_score", "likes", "last_modified", "created_at"),
        help="Hugging Face sort order for discovering GGUF models",
    )
    parser.add_argument(
        "--quant",
        default=loom_draft.DEFAULT_QUANT,
        help="preferred quantization token(s), comma-separated",
    )
    parser.add_argument(
        "--prefill-capacity",
        type=int,
        default=loom_draft.DEFAULT_PREFILL_CAPACITY,
        help="prefill capacity passed to loom-port",
    )
    parser.add_argument(
        "--max-gb",
        type=float,
        default=50.0,
        help="maximum single GGUF size in GB (0 disables limit)",
    )
    parser.add_argument("--card-tools", help="path to loom-skills checkout")
    parser.add_argument("--commit", help="loom-port commit SHA")
    parser.add_argument(
        "--generator-version",
        help="override loom-port package version (e.g. from a nightly build manifest)",
    )
    parser.add_argument(
        "--hrx-system",
        help="override ROCm/hrx-system pin SHA (e.g. from a nightly build manifest)",
    )
    parser.add_argument(
        "--push-package",
        default="",
        help="comma-separated loom-draft repo names (no org) also uploaded when state is package",
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated checkpoint repos (OWNER/NAME) to process instead of querying Hub",
    )
    parser.add_argument("--export-timeout", type=int, default=1800)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and compare without uploading to or deleting from Hugging Face",
    )
    parser.add_argument(
        "--no-prune",
        dest="prune",
        action="store_false",
        help="keep loom-draft repos outside the converting top-N list",
    )
    parser.add_argument(
        "--max-prune",
        type=int,
        default=DEFAULT_MAX_PRUNE,
        help="refuse to prune when more than this many repos would be deleted",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    from huggingface_hub import HfApi

    api = HfApi()
    explicit = parse_csv(args.only)
    if explicit:
        checkpoints = explicit
        target = None
    else:
        target = args.limit
        max_candidates = max(target * 10, 100) if target > 0 else 0
        checkpoints = (
            iter_candidate_checkpoints(
                api, sort=args.sort, max_candidates=max_candidates
            )
            if target > 0
            else []
        )
    push_package_only = frozenset(
        item.split("/")[-1] for item in parse_csv(args.push_package)
    )
    return sync_checkpoints(
        checkpoints,
        api=api,
        work=args.work,
        loom_port=args.loom_port,
        quant=args.quant,
        prefill_capacity=args.prefill_capacity,
        max_gb=args.max_gb,
        card_tools=args.card_tools,
        commit=args.commit,
        generator_version=args.generator_version,
        hrx_system=args.hrx_system,
        dry_run=args.dry_run,
        push_package_only=push_package_only,
        sort=args.sort,
        export_timeout=args.export_timeout,
        target=target,
        prune=args.prune,
        max_prune=args.max_prune,
    )


if __name__ == "__main__":
    raise SystemExit(main())
