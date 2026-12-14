# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Publish a Loom Port package to the loom-draft Hugging Face organization.

  loom_draft.py resolve CHECKPOINT --quant Q4_K_M [--tokenizer-repo REPO] --work DIR
      Download the GGUF and a tokenizer.json at a pinned revision; write DIR/source.json.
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

ORG = "loom-draft"
SDK = {"hrx_loom": "0.3.0", "source": "pypi"}
CARD_GPUS = "strix-halo"
DEFAULT_MAX_TOKENS = 4096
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
SPLIT = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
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


def pick_gguf(files, quant):
    """The single GGUF file whose name carries QUANT; split and projector files are refused."""
    ggufs = [f for f in files if f.lower().endswith(".gguf")]
    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(quant)}(?![A-Za-z0-9_])", re.I)
    wanted = [
        f
        for f in ggufs
        if pattern.search(os.path.basename(f))
        and "mmproj" not in os.path.basename(f).lower()
    ]
    if any(SPLIT.search(f) for f in wanted):
        raise SystemExit(f"{quant}: split GGUFs are not supported: {sorted(wanted)}")
    if len(wanted) != 1:
        raise SystemExit(
            f"{quant}: expected one matching GGUF, found {sorted(wanted)} among {sorted(ggufs)}"
        )
    return wanted[0]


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
    """REQUESTED tokens, or the native context capped at 32768, as a multiple of 64."""
    if requested:
        return int(requested)
    tokens = min(native or 4096, 32768)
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
    file = os.path.basename(source["file"])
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
                                        "path": f"parameter/{file}",
                                        "format": "gguf",
                                        "origin": f"@checkpoint/{file}",
                                    }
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
                "origin": f"@checkpoint/{file}",
                "sha256": source["sha256"],
                "size": source["size"],
            },
            {
                "origin": "tokenizer.json",
                "sha256": sha256(tokenizer),
                "size": os.path.getsize(tokenizer),
            },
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
        "gguf": file,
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
    if (package / "source-identity.json").exists() or definition.get("draft_depth"):
        raise SystemExit(f"{package}: split and drafting packages are not supported")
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


def restate_generator(readme, generator):
    text = readme.read_text("utf-8")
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
        subprocess.run([sys.executable, "-c", HF_AUTH, str(script), *args], check=True)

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


def cmd_resolve(a):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.model_info(a.checkpoint, files_metadata=True)
    files = {s.rfilename: s for s in info.siblings}
    file = a.file or pick_gguf(files, a.quant)
    entry = files.get(file)
    if not entry or not entry.lfs:
        raise SystemExit(f"{a.checkpoint}: {file} is not an LFS file of the repository")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    gguf = hf_hub_download(
        a.checkpoint, file, revision=info.sha, local_dir=work / "checkpoint"
    )
    if os.path.getsize(gguf) != entry.lfs.size:
        raise SystemExit(f"{file}: downloaded size differs from the Hub's")
    candidates = [a.tokenizer_repo] if a.tokenizer_repo else []
    if not a.tokenizer_repo:
        candidates.append(a.checkpoint)
        for base in base_models(info.card_data and info.card_data.to_dict()):
            candidates.append(base)
            try:
                parent = api.model_info(base).card_data
            except Exception:  # noqa: BLE001
                continue
            candidates += base_models(parent and parent.to_dict())
    tokenizer, tokenizer_repo, errors = None, None, []
    for repo in dict.fromkeys(candidates):
        try:
            tokenizer = hf_hub_download(
                repo, "tokenizer.json", local_dir=work / "tokenizer" / repo
            )
            tokenizer_repo = repo
            break
        except Exception as error:  # noqa: BLE001
            errors.append(f"{repo}: {type(error).__name__}")
    if not tokenizer:
        raise SystemExit(
            "no tokenizer.json found; pass a tokenizer repository. Tried "
            + ", ".join(errors)
        )
    bases = base_models(info.card_data and info.card_data.to_dict())
    source = {
        "repository": a.checkpoint,
        "revision": info.sha,
        "file": file,
        "sha256": entry.lfs.sha256,
        "size": entry.lfs.size,
        "gguf": str(Path(gguf).resolve()),
        "tokenizer": str(Path(tokenizer).resolve()),
        "tokenizer_repository": tokenizer_repo,
        "model_id": (
            bases[0] if bases else re.sub(r"-GGUF$", "", a.checkpoint, flags=re.I)
        ),
        "context_length": native_context(gguf),
        "name": repo_name(a.checkpoint),
    }
    source["context_capacity"] = context_capacity(
        a.context_capacity, source["context_length"]
    )
    write_json(work / "source.json", source)
    print(json.dumps(source, indent=2))


def cmd_card(a):
    source = json.loads(Path(a.source).read_text("utf-8"))
    root = Path(__file__).resolve().parents[3]
    version = json.loads((root / "version.json").read_text("utf-8"))
    generator = {
        "version": version["package-version"],
        "commit": a.commit,
        "hrx_system": hrx_pin((root / "MODULE.bazel").read_text("utf-8")),
    }
    source["generator"] = generator
    layout(source, a.package, a.out)
    if a.card_tools:
        render_card(a.out, f"{ORG}/{source['name']}", a.card_tools, generator)


def cmd_upload(a):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    out = Path(a.out)
    local = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {
        ".gitattributes"
    }
    api.create_repo(a.repo, exist_ok=True)
    remote = set(api.list_repo_files(a.repo)) - {".gitattributes"}
    operations = [CommitOperationAdd(f, str(out / f)) for f in sorted(local)]
    operations += [CommitOperationDelete(f) for f in sorted(remote - local)]
    commit = api.create_commit(a.repo, operations, commit_message=a.message)
    print(commit.commit_url)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve")
    resolve.add_argument("checkpoint")
    resolve.add_argument("--quant", default="Q4_K_M")
    resolve.add_argument("--file", help="the GGUF path in the repository")
    resolve.add_argument("--tokenizer-repo")
    resolve.add_argument("--context-capacity", type=int)
    resolve.add_argument("--work", required=True)
    card = commands.add_parser("card")
    card.add_argument("--source", required=True)
    card.add_argument("--package", required=True)
    card.add_argument("--out", required=True)
    card.add_argument("--card-tools", help="a loom-skills checkout")
    card.add_argument("--commit", help="the loom-port commit that built PACKAGE")
    upload = commands.add_parser("upload")
    upload.add_argument("out")
    upload.add_argument("--repo", required=True)
    upload.add_argument("--message", default="Loom Port package")
    a = parser.parse_args(argv)
    {"resolve": cmd_resolve, "card": cmd_card, "upload": cmd_upload}[a.command](a)


if __name__ == "__main__":
    main()
