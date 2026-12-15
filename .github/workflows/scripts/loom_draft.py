# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Publish a Loom Port package to the loom-draft Hugging Face organization.

  loom_draft.py resolve CHECKPOINT --quant Q4_K_XL,Q4_K_M [--tokenizer-repo REPO] --work DIR
      Download only the bounded GGUF header(s) into sparse files sized to the Hub's LFS
      entries (plus optional tokenizer.json) at a pinned revision; write DIR/source.json.
  loom_draft.py export --loom-port BIN --source DIR/source.json --out PKG [--prefill-capacity 512]
      Run loom-port --format=loom on the resolved checkpoint into PKG.
  loom_draft.py card --source DIR/source.json --package PKG --out OUT [--card-tools DIR]
      Lay out a loom-port --format=loom package as a loom-fun model repository in OUT.
  loom_draft.py upload OUT --repo loom-draft/NAME
      Replace the repository's files with OUT in one commit.

The repository matches the loom-fun layout: a model card (model.json) whose
checkpoint is an @checkpoint origin pinned in model.json.lock, program/, the
weights.loom policy, tokenizer.json, llm_config.json, config.json, and the
README.md and info.json that the loom-skills card tools render. The GGUF is not
uploaded; loom-fetch downloads it from the pinned upstream revision.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ORG = "loom-draft"
SDK = {"hrx_loom": "0.3.0", "source": "pypi"}
CARD_GPUS = "strix-halo"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_PREFILL_CAPACITY = 512
DEFAULT_CONTEXT_CAP = 40960
DEFAULT_QUANT = ",".join(
    (
        "Q4_K_XL",
        "Q4_K_M",
        "Q8_0",
        "Q6_K_XL",
        "Q6_K_L",
        "Q6_K",
        "Q5_K_XL",
        "Q5_K_L",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_K",
        "Q4_K_L",
        "Q4_K_S",
        "Q4_K",
        "IQ4_XS",
        "IQ4_NL",
        "MXFP4_MOE",
        "MXFP4",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q3_K_XL",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "IQ3_S",
        "IQ2_S",
        "Q1_0",
        "BF16",
        "F16",
        "F32",
    )
)
# Must stay aligned with kHeaderLimit in tools/model/gguf_catalog.cc.
GGUF_HEADER_LIMIT = 64 * 1024 * 1024
GGUF_INITIAL_RANGE = 2 * 1024 * 1024
GGUF_SCALAR_WIDTHS = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,  # uint16
    3: 2,  # int16
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")
LOOM_PORT_URL = "https://github.com/loom-fun/loom-port"
LOOM_PORT_SENTENCE = (
    f"generated with [loom-port]({LOOM_PORT_URL}) "
    "(the generator alone, no LLM in the loop)."
)
DOWNLOAD_MARKER = {
    "library": "hrx-loom",
    "format": "loom-package",
    "note": "Marker so the Hugging Face Hub counts downloads; Loom does not read it.",
}
SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)
SIDECAR = re.compile(
    r"(?:^|[/._-])(mmproj|dflash|dspark|mtp|draft|lora)(?:[/._-]|$)", re.I
)
ROLE = re.compile(
    r"^func\.def public retain @(\w+)\(([^)]*)\)(?: -> \(([^)]*)\))? \{$", re.M
)
SERVICE_VERSION = 2
# The card tools probe huggingface.co with urllib; gated upstream repositories
# answer only authenticated requests.
HF_AUTH = """import os, runpy, sys, urllib.request as u
class Auth(u.BaseHandler):
    def https_request(self, req):
        if req.host == "huggingface.co" and os.environ.get("HF_TOKEN"):
            req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
        return req
u.install_opener(u.build_opener(Auth()))
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def repo_name(checkpoint):
    return re.sub(r"-GGUF$", "", checkpoint, flags=re.I).replace("/", "-") + "-loom"


def _pick_gguf_set_for_quant(ggufs, quant, *, file_sizes=None, max_gb=None):
    """Return the selected ordered GGUF file list for one QUANT, or (None, reason).

    When multiple complete sets match QUANT, tie-break deterministically so
    ambiguous quants never fail selection: prefer plain over UD- (when QUANT is
    not UD-*), shallower paths over nested folders, single files over splits,
    shorter basenames over suffixed variants, then lexicographic path order.
    If FILE_SIZES and MAX_GB are provided, skip candidates exceeding MAX_GB."""
    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(quant)}(?![A-Za-z0-9_])", re.I)
    matched = [
        f
        for f in ggufs
        if pattern.search(os.path.basename(f)) and not SIDECAR.search(f)
    ]
    if not matched:
        return None, f"{quant}: expected one matching GGUF, found []"

    singles = []
    split_groups = {}
    for path in matched:
        m = SPLIT.match(path)
        if not m:
            singles.append([path])
            continue
        prefix, part_no, total = m.group(1), int(m.group(2)), int(m.group(3))
        key = (prefix.lower(), total)
        split_groups.setdefault(key, []).append((part_no, path))

    complete_splits = []
    incomplete_reasons = []
    for (_, total), parts in sorted(split_groups.items()):
        part_map = {}
        duplicate = False
        for part_no, path in parts:
            if part_no in part_map:
                duplicate = True
            part_map[part_no] = path
        if (
            not duplicate
            and total >= 2
            and set(part_map.keys()) == set(range(1, total + 1))
        ):
            complete_splits.append([part_map[i] for i in range(1, total + 1)])
        else:
            incomplete_reasons.append(
                f"incomplete split ({len(parts)}/{total} parts): "
                f"{sorted(p for _, p in parts)}"
            )

    candidates = singles + complete_splits
    if not candidates:
        detail = "; ".join(incomplete_reasons) or f"found {sorted(matched)}"
        return None, f"{quant}: {detail}"

    ud_pattern = (
        None
        if quant.upper().startswith("UD-")
        else re.compile(rf"(?:^|[/._-])UD-{re.escape(quant)}(?![A-Za-z0-9_])", re.I)
    )

    def candidate_rank(cand):
        primary = cand[0]
        base = os.path.basename(primary)
        is_ud = 1 if (ud_pattern and ud_pattern.search(base)) else 0
        return (
            is_ud,
            primary.count("/"),
            len(cand),
            len(base),
            primary.lower(),
            primary,
        )

    candidates.sort(key=candidate_rank)

    if file_sizes is not None and max_gb:
        limit_bytes = max_gb * 1e9
        fitting = [
            c for c in candidates if sum(file_sizes.get(p, 0) for p in c) <= limit_bytes
        ]
        if not fitting:
            best = candidates[0]
            total_gb = sum(file_sizes.get(p, 0) for p in best) / 1e9
            label = best[0] if len(best) == 1 else f"{best[0]} ({len(best)} parts)"
            return (
                None,
                f"{quant}: {label} is {total_gb:.1f} GB (exceeds --max-gb {max_gb:g})",
            )
        return fitting[0], None

    return candidates[0], None


def pick_ggufs(files, quant=DEFAULT_QUANT, *, file_sizes=None, max_gb=None):
    """Select an ordered list of GGUF paths (single file or complete split set).

    QUANT may be a single token (e.g. 'Q4_K_XL') or a comma-separated preference
    list tried in order (default DEFAULT_QUANT). Sidecar GGUFs (mmproj, dflash,
    mtp, draft) are excluded. Ambiguous matches within a quant are resolved
    deterministically; when FILE_SIZES and MAX_GB are given, oversized matches
    fall through to the next quant in preference order."""
    ggufs = [f for f in files if f.lower().endswith(".gguf")]
    if isinstance(quant, str):
        quants = [q.strip() for q in quant.split(",") if q.strip()]
    else:
        quants = [str(q).strip() for q in quant if str(q).strip()]
    if not quants:
        raise SystemExit("quant must not be empty")

    errors = []
    oversized = []
    for q in quants:
        selected, reason = _pick_gguf_set_for_quant(
            ggufs, q, file_sizes=file_sizes, max_gb=max_gb
        )
        if selected is not None:
            return selected
        if reason and "exceeds --max-gb" in reason:
            oversized.append(reason)
        errors.append(reason)
    if oversized:
        raise SystemExit(f"{'; '.join(oversized)} among {sorted(ggufs)}")
    raise SystemExit(f"{'; '.join(errors)} among {sorted(ggufs)}")


def pick_gguf(files, quant=DEFAULT_QUANT):
    """Single-file convenience wrapper around pick_ggufs."""
    selected = pick_ggufs(files, quant)
    if len(selected) != 1:
        raise SystemExit(f"{quant}: expected single GGUF, got split set {selected}")
    return selected[0]


def source_files(source):
    """Ordered list of checkpoint GGUF entries from SOURCE (single or split)."""
    if source.get("files"):
        return list(source["files"])
    return [
        {
            "file": source.get("file"),
            "sha256": source.get("sha256"),
            "size": source.get("size"),
            "gguf": source.get("gguf"),
        }
    ]


def base_models(card_data):
    base = (card_data or {}).get("base_model") or []
    return [base] if isinstance(base, str) else list(base)


def read_gguf_metadata(path, keys):
    """The scalar and string values of KEYS from a GGUF header."""
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?"}
    scalar.update({10: "Q", 11: "q", 12: "d"})
    found = {}
    with open(path, "rb") as f:

        def read(fmt):
            size = struct.calcsize("<" + fmt)
            return struct.unpack("<" + fmt, f.read(size))[0]

        def string():
            return f.read(read("Q")).decode("utf-8", "replace")

        def value(kind):
            if kind in scalar:
                return read(scalar[kind])
            if kind == 8:
                return string()
            if kind == 9:
                item, count = read("I"), read("Q")
                if item in scalar:
                    f.seek(struct.calcsize("<" + scalar[item]) * count, 1)
                else:
                    for _ in range(count):
                        value(item)
                return None
            raise ValueError(f"{path}: unknown GGUF value type {kind}")

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        read("I")
        read("Q")
        for _ in range(read("Q")):
            key = string()
            v = value(read("I"))
            if key in keys:
                found[key] = v
                if len(found) == len(keys):
                    break
    return found


def native_context(gguf):
    arch = read_gguf_metadata(gguf, {"general.architecture"})["general.architecture"]
    key = f"{arch}.context_length"
    return read_gguf_metadata(gguf, {key}).get(key)


def context_capacity(requested, native):
    """REQUESTED tokens, or the native context capped at DEFAULT_CONTEXT_CAP, as a multiple of 64."""
    if requested:
        return int(requested)
    tokens = min(native or 4096, DEFAULT_CONTEXT_CAP)
    return max(64, tokens // 64 * 64)


def service_adapter(programs, version=SERVICE_VERSION):
    """A program exporting each public role of PROGRAMS under its versioned card name.

    Model cards resolve text roles as @text_<role>_v<version>; Loom Port
    exports the unversioned development roles, which share the contract."""
    out = ['type.decl import("hal", "buffer") @HalBuffer', ""]
    for text in programs:
        for match in ROLE.finditer(text):
            name, arguments, results = match.group(1), match.group(2), match.group(3)
            parameters = (
                [a.split(": ", 1) for a in arguments.split(", ")] if arguments else []
            )
            values = ", ".join(p[0] for p in parameters)
            types = ", ".join(p[1] for p in parameters)
            returns = results.split(", ") if results else []
            signature = f"({arguments})" + (f" -> ({results})" if results else "")
            call = f"func.call @{name}({values}) : ({types})" + (
                f" -> ({results})" if results else ""
            )
            names = ", ".join(f"%result_{i}" for i in range(len(returns)))
            out.append(f"func.decl @{name}{signature}")
            out.append(f"func.def public @text_{name}_v{version}{signature} {{")
            out.append(f"  {names} = {call}" if returns else f"  {call}")
            out.append(
                f"  func.return {names} : {results}" if returns else "  func.return"
            )
            out += ["}", ""]
    return "\n".join(out)


def display_name(model_id):
    return model_id.split("/")[-1].replace("-", " ")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def card_documents(source, definition, tokenizer):
    """model.json, model.json.lock and llm_config.json of the published card.

    SOURCE is resolve's source.json, DEFINITION the package's model.json
    definition and TOKENIZER the published tokenizer.json path."""
    parts = source_files(source)
    primary_file = os.path.basename(parts[0]["file"])
    execution = {
        k: definition[k]
        for k in (
            "rows",
            "max_sessions",
            "context_capacity",
            "prefill_capacity",
            "draft_depth",
            "session_cache_capacity",
            "prefix_cache_capacity",
        )
        if k in definition
    }
    execution["max_tokens"] = min(DEFAULT_MAX_TOKENS, definition["context_capacity"])
    preset = {"service": "chat", "variant": "gguf", "programs": "source"}
    preset["execution"] = execution
    if definition.get("options"):
        preset["options"] = definition["options"]
    origin = {
        "kind": "hf",
        "repository": source["repository"],
        "revision": source["revision"],
    }
    model = {
        "schema_version": 1,
        "model": {
            "id": source["model_id"],
            "name": f"{display_name(source['model_id'])} (Loom port, GGUF)",
        },
        "programs": {
            "source": {
                "inputs": [
                    {"path": "program/prepare.loom", "data": ["weights.loom"]},
                    "program/control.loom",
                ]
                + [f"program/{s}" for s in definition["sources"]]
                + ["program/service.loom"],
                "libraries": [],
            }
        },
        "services": {"chat": {"kind": "text", "version": SERVICE_VERSION}},
        "variants": {
            "gguf": {
                "services": {
                    "chat": {
                        "programs": ["source"],
                        "parameters": {
                            "model": {
                                "files": [
                                    {
                                        "path": f"parameter/{os.path.basename(part['file'])}",
                                        "format": "gguf",
                                        "origin": f"@checkpoint/{part['file']}",
                                    }
                                    for part in parts
                                ]
                            }
                        },
                        "tokenizers": {"text": "tokenizer.json"},
                    }
                }
            }
        },
        "presets": {"chat": preset},
        "origins": {"checkpoint": origin},
    }
    lock = {
        "files": [
            {
                "origin": f"@checkpoint/{part['file']}",
                "sha256": part["sha256"],
                "size": part["size"],
            }
            for part in parts
        ]
        + [
            {
                "origin": "tokenizer.json",
                "sha256": sha256(tokenizer),
                "size": os.path.getsize(tokenizer),
            }
        ],
        "origins": {
            "checkpoint": {
                "requested": origin,
                "resolved": {"revision": source["revision"]},
            }
        },
        "schema_version": 2,
        "scope": "assets",
    }
    config = {
        "model_id": source["model_id"],
        "name": display_name(source["model_id"]),
        "gguf": primary_file,
        "context_length": source.get("context_length"),
        "generator": {"loom_port": source.get("generator")},
        "sdk": dict(SDK),
    }
    return model, lock, config


def write_json(path, document, indent=2):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=indent, ensure_ascii=False)
        f.write("\n")


def layout(source, package, out):
    """Copy PACKAGE (loom-port --format=loom output) into OUT in the loom-fun layout."""
    package, out = Path(package), Path(out)
    definition = json.loads((package / "model.json").read_text("utf-8"))["definition"]
    if definition.get("kind") != "text":
        raise SystemExit(f"{package}: only text packages can be published")
    if definition.get("draft_depth"):
        raise SystemExit(f"{package}: drafting packages are not supported")
    shutil.rmtree(out, ignore_errors=True)
    (out / "program").mkdir(parents=True)
    for name in [definition["prepare"], definition["control"], *definition["sources"]]:
        shutil.copy2(package / name, out / "program" / os.path.basename(name))
    roles = [
        (package / definition[k]).read_text("utf-8") for k in ("prepare", "control")
    ]
    (out / "program" / "service.loom").write_text(
        service_adapter(roles), "utf-8", newline="\n"
    )
    shutil.copy2(package / "weights.loom", out / "weights.loom")
    tokenizer = package / definition["tokenizer"]
    if not tokenizer.is_file():
        if not source.get("tokenizer"):
            raise SystemExit(f"{package}: missing {definition['tokenizer']}")
        tokenizer = Path(source["tokenizer"])
    shutil.copy2(tokenizer, out / "tokenizer.json")
    if (package / "token-conventions.json").exists():
        shutil.copy2(package / "token-conventions.json", out / "token-conventions.json")
    model, lock, config = card_documents(source, definition, out / "tokenizer.json")
    write_json(out / "model.json", model)
    write_json(out / "model.json.lock", lock)
    write_json(out / "llm_config.json", config)
    write_json(out / "config.json", DOWNLOAD_MARKER)


def hrx_pin(module_bazel):
    match = re.search(r'module_name = "hrx",\s*commit = "([0-9a-f]{40})"', module_bazel)
    return match.group(1) if match else None


def generator_info(commit=None, repo_root=None, version=None, hrx_system=None):
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
    if not version:
        version = json.loads((root / "version.json").read_text("utf-8"))[
            "package-version"
        ]
    if not hrx_system:
        hrx_system = hrx_pin((root / "MODULE.bazel").read_text("utf-8"))
    return {
        "version": version,
        "commit": commit,
        "hrx_system": hrx_system,
    }


def runtime_note(generator):
    commit = generator.get("commit") or "this"
    hrx = (generator.get("hrx_system") or "")[:10]
    return (
        f"> **Draft runtime.** These programs come from loom-port `{commit[:10]}`, built "
        f"against ROCm/hrx-system `{hrx}` with loom-port's runtime backports. "
        "Published hrx-loom 0.3.0 and Lemonade cannot serve them yet. Until an "
        "hrx-loom release includes that revision, build `loom-serve` from the same "
        f"[loom-port commit]({LOOM_PORT_URL}/tree/{commit}) with "
        "`bazel build -c opt --features=-thin_lto @hrx_system//loom/src/loom/tools/loom-serve` "
        "and use it in place of the `loom-serve` below."
    )


def drop_frontmatter_tag(text, tag):
    """Remove TAG from the YAML frontmatter's tags list in a card README."""
    match = re.match(r"^(---\r?\n)(.*?)(\r?\n---(?:\r?\n|$))", text, re.DOTALL)
    if not match:
        return text
    frontmatter = match.group(2)
    out = []
    in_tags = False
    tags_header_index = None
    kept_tags = 0
    tag_re = re.compile(rf"^\s*-\s*(['\"]?){re.escape(tag)}\1\s*$")
    for line in frontmatter.splitlines():
        if re.match(r"^tags\s*:\s*$", line):
            in_tags = True
            tags_header_index = len(out)
            kept_tags = 0
            out.append(line)
            continue
        if in_tags:
            if re.match(r"^\s*-", line):
                if tag_re.match(line):
                    continue
                kept_tags += 1
                out.append(line)
                continue
            if line.strip() == "":
                out.append(line)
                continue
            if tags_header_index is not None and kept_tags == 0:
                del out[tags_header_index]
            in_tags = False
            tags_header_index = None
        out.append(line)
    if in_tags and tags_header_index is not None and kept_tags == 0:
        del out[tags_header_index]
    return match.group(1) + "\n".join(out) + match.group(3) + text[match.end() :]


def restate_generator(readme, generator):
    text = readme.read_text("utf-8")
    text = drop_frontmatter_tag(text, "loom-serve")
    text = re.sub(
        r"generated (on an .*? )?with the \[loom-skills\]\([^)]*\) workflow\.",
        LOOM_PORT_SENTENCE,
        text,
        count=1,
    )
    text = text.replace(
        "## Quick start\n", f"{runtime_note(generator)}\n\n## Quick start\n", 1
    )
    readme.write_text(text, "utf-8", newline="\n")


def render_card(out, repo, card_tools, generator):
    """README.md, REPORT.md and info.json from the loom-skills card tools, without measurements."""
    tools = Path(card_tools) / "skills" / "loom-benchmark" / "scripts" / "card"

    def run(script, *args):
        for wait in (60, 180, 0):
            result = subprocess.run(
                [sys.executable, "-c", HF_AUTH, str(script), *args],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return
            if not wait or "cannot read https://huggingface.co/" not in result.stderr:
                raise RuntimeError(
                    f"{script.name}: " + (result.stdout + result.stderr).strip()[-400:]
                )
            time.sleep(wait)

    run(
        tools / "make_info.py",
        "build",
        str(out),
        "--repo",
        repo,
        "--gpus",
        CARD_GPUS,
        "--device-results",
        "none",
        "--report",
        "generated",
    )
    undetermined_features(Path(out) / "info.json")
    run(tools / "render_card.py", str(out))
    restate_generator(Path(out) / "README.md", generator)


def undetermined_features(path):
    """Mark template-derived chat features unknown rather than missing.

    Without a loom-skills chat block, the card tools report a feature of the
    upstream chat template as absent; Loom Port's control may serve it, and no
    gate has measured it."""
    info = json.loads(path.read_text("utf-8"))
    features = info.get("card", {}).get("features", {})
    for key in ("tool_calling", "thinking", "reasoning_effort"):
        if (features.get(key) or {}).get("status") == "no":
            features[key] = {"status": "unknown", "value": None}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")


def fetch_hf_range(repo, filename, revision, start, end, *, file_size, token=None):
    """Fetch inclusive byte range [START, END] of a Hugging Face Hub file."""
    if start < 0 or end < start or end >= file_size:
        raise ValueError(f"invalid byte range {start}-{end} for file size {file_size}")
    expected_len = end - start + 1
    quoted = urllib.parse.quote(filename, safe="/")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{quoted}"
    token = token if token is not None else os.environ.get("HF_TOKEN")
    last_error = None
    for wait in (2, 5, 0):
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "loom-port-draft-publisher",
            },
        )
        if token:
            # Unredirected so Hugging Face CDN/Xet signed URLs never receive our Bearer token.
            req.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = (
                    resp.status
                    if getattr(resp, "status", None) is not None
                    else resp.getcode()
                )
                if status == 206:
                    content_range = resp.headers.get("Content-Range", "")
                    match = CONTENT_RANGE_RE.match(content_range.strip())
                    if not match:
                        raise RuntimeError(
                            f"{filename}: invalid Content-Range header {content_range!r}"
                        )
                    r_start, r_end, r_total = (
                        int(match.group(1)),
                        int(match.group(2)),
                        match.group(3),
                    )
                    if (
                        r_start != start
                        or r_end < r_start
                        or (r_total != "*" and int(r_total) != file_size)
                    ):
                        raise RuntimeError(
                            f"{filename}: unexpected Content-Range {content_range!r} "
                            f"(expected start={start}, total={file_size})"
                        )
                    want = min(expected_len, r_end - r_start + 1)
                    data = resp.read(want)
                elif status == 200 and start == 0:
                    # Server ignored Range; read only the requested prefix and close immediately.
                    want = expected_len
                    data = resp.read(want)
                else:
                    raise RuntimeError(
                        f"{filename}: unexpected HTTP {status} for Range bytes={start}-{end}"
                    )
                if len(data) != want:
                    raise RuntimeError(
                        f"{filename}: short range read ({len(data)} of {want} bytes)"
                    )
                return data
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in (429, 500, 502, 503, 504) or not wait:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if not wait:
                raise
        time.sleep(wait)
    raise last_error


def scan_gguf_header_end(buf, *, file_size, ensure_bytes):
    """Return the byte offset immediately after the GGUF header and tensor catalog.

    Calls ENSURE_BYTES(need) whenever parsing requires more bytes in BUF."""
    limit = min(int(file_size), GGUF_HEADER_LIMIT)
    pos = 0

    def need(count):
        if count < 0 or count > limit - pos:
            raise ValueError(
                f"GGUF header truncated or exceeds {GGUF_HEADER_LIMIT // (1024 * 1024)} MiB limit"
            )
        target = pos + count
        if target > len(buf):
            ensure_bytes(target)
            if target > len(buf):
                raise ValueError("unexpected EOF while reading GGUF header")

    def read_u32():
        nonlocal pos
        need(4)
        val = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        return val

    def read_u64():
        nonlocal pos
        need(8)
        val = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
        return val

    def skip(count):
        nonlocal pos
        need(count)
        pos += count

    def skip_string():
        length = read_u64()
        skip(length)

    def skip_value(kind):
        width = GGUF_SCALAR_WIDTHS.get(kind)
        if width is not None:
            skip(width)
            return
        if kind == 8:
            skip_string()
            return
        if kind == 9:
            elem_type = read_u32()
            count = read_u64()
            elem_width = GGUF_SCALAR_WIDTHS.get(elem_type)
            if elem_width is not None:
                skip(count * elem_width)
            else:
                if count > limit - pos:
                    raise ValueError(
                        f"GGUF header truncated or exceeds {GGUF_HEADER_LIMIT // (1024 * 1024)} MiB limit"
                    )
                for _ in range(count):
                    skip_value(elem_type)
            return
        raise ValueError(f"unknown GGUF value type {kind}")

    need(24)
    if bytes(buf[0:4]) != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = 4
    version = read_u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    tensor_count = read_u64()
    metadata_count = read_u64()

    for _ in range(metadata_count):
        skip_string()
        skip_value(read_u32())

    for _ in range(tensor_count):
        skip_string()
        n_dims = read_u32()
        skip(n_dims * 8 + 4 + 8)

    return pos


def download_gguf_header(
    checkpoint,
    filename,
    *,
    revision,
    file_size,
    dest,
    range_fetch_fn=None,
    initial_chunk=GGUF_INITIAL_RANGE,
):
    """Download only the GGUF header via HTTP Range requests into a sparse file of FILE_SIZE."""
    fetch = range_fetch_fn or fetch_hf_range
    file_size = int(file_size)
    limit = min(file_size, GGUF_HEADER_LIMIT)
    buf = bytearray()
    chunk_size = max(1, int(initial_chunk))

    def ensure_bytes(target):
        nonlocal chunk_size
        while len(buf) < target:
            start = len(buf)
            want_end = min(limit, max(target, start + chunk_size))
            if want_end <= start:
                break
            chunk = fetch(
                checkpoint,
                filename,
                revision,
                start,
                want_end - 1,
                file_size=file_size,
            )
            if not chunk:
                break
            buf.extend(chunk)
            chunk_size = min(chunk_size * 2, 16 * 1024 * 1024)

    header_end = scan_gguf_header_end(
        buf, file_size=file_size, ensure_bytes=ensure_bytes
    )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as handle:
        handle.write(memoryview(buf)[:header_end])
        handle.truncate(file_size)
    print(
        f"fetched {len(buf) / (1024 * 1024):.2f} MiB (header {header_end / (1024 * 1024):.2f} MiB) "
        f"for {filename} ({file_size / 1e9:.2f} GB sparse)",
        flush=True,
    )
    return str(dest.resolve())


def resolve_checkpoint(
    checkpoint,
    work,
    quant=DEFAULT_QUANT,
    file=None,
    tokenizer_repo=None,
    context_capacity_override=None,
    max_gb=None,
    api=None,
    download_fn=None,
    range_fetch_fn=None,
):
    """Download bounded GGUF header(s) into sparse files and optional tokenizer.json; write work/source.json."""
    if api is None or download_fn is None:
        from huggingface_hub import HfApi, hf_hub_download

        api = api or HfApi()
        download_fn = download_fn or hf_hub_download

    info = api.model_info(checkpoint, files_metadata=True)
    files = {s.rfilename: s for s in info.siblings}
    file_sizes = {rel: s.lfs.size for rel, s in files.items() if s.lfs}
    selected = (
        [file]
        if file
        else pick_ggufs(files, quant, file_sizes=file_sizes, max_gb=max_gb)
    )
    entries = []
    for rel in selected:
        entry = files.get(rel)
        if not entry or not entry.lfs:
            raise SystemExit(
                f"{checkpoint}: {rel} is not an LFS file of the repository"
            )
        entries.append((rel, entry))
    total_size = sum(entry.lfs.size for _, entry in entries)
    if max_gb and total_size > max_gb * 1e9:
        label = (
            selected[0]
            if len(selected) == 1
            else f"{selected[0]} ({len(selected)} parts)"
        )
        raise SystemExit(
            f"{checkpoint}: {label} is {total_size / 1e9:.1f} GB "
            f"(exceeds --max-gb {max_gb:g})"
        )
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    resolved_files = []
    for rel, entry in entries:
        gguf = download_gguf_header(
            checkpoint,
            rel,
            revision=info.sha,
            file_size=entry.lfs.size,
            dest=work / "checkpoint" / rel,
            range_fetch_fn=range_fetch_fn,
        )
        if os.path.getsize(gguf) != entry.lfs.size:
            raise SystemExit(f"{rel}: sparse file size differs from the Hub's")
        resolved_files.append(
            {
                "file": rel,
                "sha256": entry.lfs.sha256,
                "size": entry.lfs.size,
                "gguf": str(Path(gguf).resolve()),
            }
        )
    primary = resolved_files[0]
    candidates = [tokenizer_repo] if tokenizer_repo else []
    if not tokenizer_repo:
        candidates.append(checkpoint)
        for base in base_models(info.card_data and info.card_data.to_dict()):
            candidates.append(base)
            try:
                parent = api.model_info(base).card_data
            except Exception:  # noqa: BLE001
                continue
            candidates += base_models(parent and parent.to_dict())
    tokenizer, resolved_tok_repo, errors = None, None, []
    for repo in dict.fromkeys(candidates):
        try:
            tokenizer = download_fn(
                repo, "tokenizer.json", local_dir=work / "tokenizer" / repo
            )
            resolved_tok_repo = repo
            break
        except Exception as error:  # noqa: BLE001
            errors.append(f"{repo}: {type(error).__name__}")
    if not tokenizer and tokenizer_repo:
        raise SystemExit(
            "no tokenizer.json found; pass a tokenizer repository. Tried "
            + ", ".join(errors)
        )
    bases = base_models(info.card_data and info.card_data.to_dict())
    source = {
        "repository": checkpoint,
        "revision": info.sha,
        "file": primary["file"],
        "sha256": primary["sha256"],
        "size": primary["size"],
        "total_size": total_size,
        "gguf": primary["gguf"],
        "files": resolved_files,
        "tokenizer": str(Path(tokenizer).resolve()) if tokenizer else None,
        "tokenizer_repository": resolved_tok_repo,
        "model_id": (
            bases[0] if bases else re.sub(r"-GGUF$", "", checkpoint, flags=re.I)
        ),
        "context_length": native_context(primary["gguf"]),
        "name": repo_name(checkpoint),
    }
    source["context_capacity"] = context_capacity(
        context_capacity_override, source["context_length"]
    )
    write_json(work / "source.json", source)
    return source


def export_package(
    loom_port,
    source,
    out,
    prefill_capacity=DEFAULT_PREFILL_CAPACITY,
    timeout=1800,
    capture_output=False,
):
    """Run loom-port --format=loom on SOURCE into a fresh OUT directory."""
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    parts = source_files(source)
    cmd = [
        str(loom_port),
        f"--gguf={parts[0]['gguf']}",
    ]
    for part in parts[1:]:
        cmd.append(f"--gguf-part={part['gguf']}")
    if source.get("tokenizer"):
        cmd.append(f"--tokenizer={source['tokenizer']}")
    cmd += [
        f"--output-dir={out}",
        "--format=loom",
        f"--context-capacity={source['context_capacity']}",
        f"--prefill-capacity={prefill_capacity}",
    ]
    if capture_output:
        return subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    return subprocess.run(cmd, timeout=timeout, check=True)


def build_card(
    source,
    package,
    out,
    card_tools=None,
    commit=None,
    repo_root=None,
    generator_version=None,
    hrx_system=None,
):
    """Lay out PACKAGE into OUT and optionally render README.md / info.json."""
    generator = generator_info(
        commit=commit,
        repo_root=repo_root,
        version=generator_version,
        hrx_system=hrx_system,
    )
    enriched = dict(source, generator=generator)
    layout(enriched, package, out)
    if card_tools:
        render_card(out, f"{ORG}/{enriched['name']}", card_tools, generator)
    return enriched


def upload_repo(out, repo, message="Loom Port package", api=None):
    """Replace REPO's files with OUT in one Hugging Face commit."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = api or HfApi()
    out = Path(out)
    local = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {
        ".gitattributes"
    }
    api.create_repo(repo, exist_ok=True)
    remote = set(api.list_repo_files(repo)) - {".gitattributes"}
    operations = [CommitOperationAdd(f, str(out / f)) for f in sorted(local)]
    operations += [CommitOperationDelete(f) for f in sorted(remote - local)]
    return api.create_commit(repo, operations, commit_message=message)


def cmd_resolve(a):
    source = resolve_checkpoint(
        a.checkpoint,
        work=a.work,
        quant=a.quant,
        file=a.file,
        tokenizer_repo=a.tokenizer_repo,
        context_capacity_override=a.context_capacity,
        max_gb=a.max_gb,
    )
    print(json.dumps(source, indent=2))


def cmd_export(a):
    source = json.loads(Path(a.source).read_text("utf-8"))
    export_package(
        a.loom_port,
        source,
        a.out,
        prefill_capacity=a.prefill_capacity,
    )


def cmd_card(a):
    source = json.loads(Path(a.source).read_text("utf-8"))
    build_card(
        source,
        a.package,
        a.out,
        card_tools=a.card_tools,
        commit=a.commit,
        generator_version=a.generator_version,
        hrx_system=a.hrx_system,
    )


def cmd_upload(a):
    commit = upload_repo(a.out, a.repo, message=a.message)
    print(commit.commit_url)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve")
    resolve.add_argument("checkpoint")
    resolve.add_argument("--quant", default=DEFAULT_QUANT)
    resolve.add_argument("--file", help="the GGUF path in the repository")
    resolve.add_argument("--tokenizer-repo")
    resolve.add_argument("--context-capacity", type=int)
    resolve.add_argument("--max-gb", type=float)
    resolve.add_argument("--work", required=True)
    export = commands.add_parser("export")
    export.add_argument("--loom-port", required=True)
    export.add_argument("--source", required=True)
    export.add_argument("--out", required=True)
    export.add_argument(
        "--prefill-capacity", type=int, default=DEFAULT_PREFILL_CAPACITY
    )
    card = commands.add_parser("card")
    card.add_argument("--source", required=True)
    card.add_argument("--package", required=True)
    card.add_argument("--out", required=True)
    card.add_argument("--card-tools", help="a loom-skills checkout")
    card.add_argument("--commit", help="the loom-port commit that built PACKAGE")
    card.add_argument(
        "--generator-version",
        help="override loom-port package version (e.g. from a nightly build manifest)",
    )
    card.add_argument(
        "--hrx-system",
        help="override ROCm/hrx-system pin SHA (e.g. from a nightly build manifest)",
    )
    upload = commands.add_parser("upload")
    upload.add_argument("out")
    upload.add_argument("--repo", required=True)
    upload.add_argument("--message", default="Loom Port package")
    a = parser.parse_args(argv)
    {
        "resolve": cmd_resolve,
        "export": cmd_export,
        "card": cmd_card,
        "upload": cmd_upload,
    }[a.command](a)


if __name__ == "__main__":
    main()
