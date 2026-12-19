# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Versioned model benchmark catalog and opt-in checkpoint cache."""

from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.parse import quote
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).with_name("packs.json")
PACKS = ("starter", "large")
CHUNK = 64 * 1024**2
HEX = re.compile(r"[0-9a-f]+")
ID = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(items, label):
    ids = [item["id"] for item in items]
    require(
        all(isinstance(i, str) and ID.fullmatch(i) for i in ids), f"Invalid {label} ID"
    )
    require(len(set(ids)) == len(ids), f"Duplicate {label} ID")
    return set(ids)


def validate(data):
    """Validate schema v1 before exposing any geometry or resolving local files."""
    require(
        isinstance(data, dict)
        and type(data.get("schema_version")) is int
        and data["schema_version"] == 1,
        "Expected pack schema version 1",
    )
    architectures, models = data.get("architectures"), data.get("models")
    require(
        isinstance(architectures, list)
        and architectures
        and isinstance(models, list)
        and models
        and all(
            isinstance(item, dict) and "id" in item for item in architectures + models
        ),
        "Invalid catalog entries",
    )
    architecture_ids = _unique(architectures, "architecture")
    _unique(models, "model")
    for arch in architectures:
        label = arch["id"]
        counts = ("layer_count", "embedding_length", "context_length")
        require(
            all(type(arch.get(k)) is int and arch[k] > 0 for k in counts)
            and isinstance(arch.get("gguf_architecture"), str)
            and bool(arch["gguf_architecture"])
            and isinstance(arch.get("source"), dict)
            and isinstance(arch.get("parameters"), dict),
            f"Invalid geometry for {label}",
        )
        groups = arch.get("layer_profiles")
        require(
            isinstance(groups, list) and groups, f"Missing layer profiles for {label}"
        )
        covered = []
        for group in groups:
            require(
                isinstance(group, dict)
                and isinstance(group.get("layers"), list)
                and group["layers"]
                and all(type(i) is int for i in group["layers"])
                and all(
                    type(group.get(k)) is int and group[k] >= 0
                    for k in ("qh", "kvh", "key_width", "value_width", "ffn_width")
                )
                and isinstance(group.get("tensors"), dict),
                f"Invalid layer profile for {label}",
            )
            for role, tensor in group["tensors"].items():
                require(
                    isinstance(role, str)
                    and isinstance(tensor, list)
                    and len(tensor) == 2
                    and type(tensor[0]) is int
                    and tensor[0] >= 0
                    and isinstance(tensor[1], list)
                    and 1 <= len(tensor[1]) <= 4
                    and all(type(n) is int and n > 0 for n in tensor[1]),
                    f"Invalid tensor storage for {label}/{role}",
                )
            covered.extend(group["layers"])
        require(
            sorted(covered) == list(range(arch["layer_count"])),
            f"Invalid layer coverage for {label}",
        )

    for model in models:
        label = model["id"]
        filename, repo = model.get("filename"), model.get("repo")
        revision, digest = model.get("revision"), model.get("sha256")
        require(
            model.get("architecture") in architecture_ids
            and model.get("pack") in PACKS,
            f"Unknown architecture or pack for {label}",
        )
        require(
            isinstance(repo, str)
            and REPO.fullmatch(repo)
            and not {".", ".."}.intersection(repo.split("/"))
            and isinstance(revision, str)
            and len(revision) == 40
            and HEX.fullmatch(revision)
            and isinstance(filename, str)
            and filename.endswith(".gguf")
            and not set(filename).intersection("\\\x00?#")
            and all(
                re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."}
                for part in filename.split("/")
            )
            and not PurePosixPath(filename).is_absolute(),
            f"Invalid checkpoint pin for {label}",
        )
        require(
            digest is None
            or isinstance(digest, str)
            and len(digest) == 64
            and HEX.fullmatch(digest),
            f"Invalid SHA-256 for {label}",
        )
        require(
            type(model.get("approx_bytes")) is int and model["approx_bytes"] > 0,
            f"Invalid checkpoint size for {label}",
        )
        capacity = model.get("default_capacity")
        require(
            type(capacity) is int and capacity > 0 and capacity % 64 == 0,
            f"Invalid context capacity for {label}",
        )
        for length in (512, 2048):
            ids = model.get(f"raw_prompt_ids_{length}")
            require(
                isinstance(ids, list)
                and len(ids) == length
                and all(type(i) is int and 0 <= i < 2**31 for i in ids),
                f"Invalid raw prompt IDs for {label}/{length}",
            )
        ids = model.get("raw_prompt_ids_continuation")
        require(
            isinstance(ids, list)
            and len(ids) == 512
            and all(type(i) is int and 0 <= i < 2**31 for i in ids)
            and model["raw_prompt_ids_512"] == model["raw_prompt_ids_2048"][:512],
            f"Invalid prompt continuation/prefix for {label}",
        )
    return data


def load(path=MANIFEST):
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))


def models_dir(explicit=None):
    return (
        Path(
            explicit
            or os.environ.get("LOOM_BENCH_MODELS_DIR")
            or Path.home() / ".cache/loom-bench/models"
        )
        .expanduser()
        .resolve()
    )


def download_plan(model, directory):
    repo, revision, filename = (
        model[field] for field in ("repo", "revision", "filename")
    )
    return (
        f"https://huggingface.co/{quote(repo)}/resolve/{revision}/{quote(filename)}",
        directory / repo / revision / filename,
    )


def _verified(path, model, digest):
    if not path.is_file() or path.stat().st_size != model["approx_bytes"]:
        return False
    if digest and model.get("sha256"):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == model["sha256"]
    return True


def local_checkpoint(model, directory, *, verify_digest=True, search_roots=None):
    """Prefer the canonical pin, then local aliases with the same size and digest."""
    _, pinned = download_plan(model, directory)
    filename = Path(model["filename"]).name
    repo_cache = "models--" + model["repo"].replace("/", "--")
    pinned_snapshot = (
        Path(repo_cache) / "snapshots" / model["revision"] / model["filename"]
    )
    roots = (
        search_roots
        if search_roots is not None
        else (
            Path.home() / "Downloads/gguf",
            Path(
                os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")
            ),
            Path("/srv/loom-models/cache/huggingface"),
        )
    )
    candidates = (
        pinned,
        directory / model["filename"],
        directory / filename,
        directory / pinned_snapshot,
        *(root / pinned_snapshot for root in roots),
    )
    for candidate in dict.fromkeys(candidates):
        if _verified(candidate, model, verify_digest):
            return candidate.resolve()
    for root in (directory, *roots):
        for candidate in sorted(root.rglob(filename)):
            if _verified(candidate, model, verify_digest):
                return candidate.resolve()
    return None


def fetch_checkpoint(model, directory, *, opener=urlopen):
    """Resume a pinned download using validated, bounded HTTP byte ranges."""
    url, destination = download_plan(model, directory)
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(
        destination.parent.resolve().is_relative_to(directory.resolve()),
        "Checkpoint cache destination escapes the model directory",
    )
    partial = destination.with_suffix(destination.suffix + ".part")
    lock = destination.with_suffix(destination.suffix + ".lock")
    size = model["approx_bytes"]
    with os.fdopen(
        os.open(lock, os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600), "r+b"
    ) as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        if _verified(destination, model, True):
            return destination
        require(
            not partial.is_symlink(), "Checkpoint partial must be a regular cache file"
        )
        with os.fdopen(
            os.open(partial, os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600), "r+b"
        ) as output:
            offset = output.seek(0, os.SEEK_END)
            require(
                offset <= size, f"Partial checkpoint exceeds pinned size: {partial}"
            )
            require(
                shutil.disk_usage(destination.parent).free >= size - offset,
                f"Insufficient space for pinned checkpoint: {destination}",
            )
            while offset < size:
                end = min(size, offset + CHUNK) - 1
                request = Request(
                    url,
                    headers={
                        "Range": f"bytes={offset}-{end}",
                        "Accept-Encoding": "identity",
                    },
                )
                with closing(opener(request, timeout=30)) as response:
                    require(
                        response.status == 206
                        and response.headers.get("Content-Range")
                        == f"bytes {offset}-{end}/{size}",
                        "Server did not honor the exact checkpoint byte range",
                    )
                    while offset <= end:
                        block = response.read(min(end + 1 - offset, 1024**2))
                        require(block, f"Interrupted download; resume from {partial}")
                        output.write(block)
                        offset += len(block)
        if not _verified(partial, model, True):
            partial.unlink()
            raise ValueError(
                f"Downloaded checkpoint failed verification: {destination}"
            )
        partial.replace(destination)
    return destination
