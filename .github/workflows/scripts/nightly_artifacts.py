# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Build manifest generation and artifact retrieval for nightly Loom Port builds.

Nightly builds are stored purely as GitHub Actions workflow artifacts (never as
GitHub Releases, git tags, or PyPI uploads). This script provides:

  nightly_artifacts.py manifest ... -o manifest.json
      Compute deterministic input hashes and write the nightly build manifest.
  nightly_artifacts.py fetch-wheel --repo-root DIR --commit SHA --match latest|exact --out DIR
      Download and verify the prebuilt manylinux wheel from nightly.yml.
  nightly_artifacts.py fetch-loom-serve --repo-root DIR --commit SHA --out DIR
      Download and verify a compatible prebuilt loom-serve binary from nightly.yml.

Exit codes for fetch-* commands:
  0  Artifact downloaded and verified against its nightly manifest.
  2  No matching non-expired nightly artifact found (caller may build from source).
  1  Hard error (explicit --run-id invalid/incompatible, checksum mismatch, etc.).
"""

import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import loom_draft  # noqa: E402

SCHEMA_VERSION = 1
NIGHTLY_WORKFLOW = "nightly.yml"
DEFAULT_BRANCH = "main"
WHEEL_ARTIFACT = "loom-port-wheel-linux-x86_64"
LOOM_SERVE_ARTIFACT = "loom-serve-linux-x86_64"
MANIFEST_ARTIFACT = "nightly-manifest"
MAX_RUNS_TO_SCAN = 20

EXIT_NOT_FOUND = 2

LOOM_SERVE_TOP_FILES = (
    ".bazelrc",
    ".bazelversion",
    "BUILD.bazel",
    "MODULE.bazel",
    "MODULE.bazel.lock",
)

LOOM_PORT_TOP_FILES = (
    ".bazelrc",
    ".bazelversion",
    "BUILD.bazel",
    "MODULE.bazel",
    "MODULE.bazel.lock",
    "version.json",
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
)

LOOM_PORT_INPUT_DIRS = (
    "lib",
    "tools",
    "python",
    "build_tools",
)

PATCHES_BLOCK_RE = re.compile(r"patches\s*=\s*\[([^\]]*)\]", re.S)
QUOTED_LABEL_RE = re.compile(r'"([^"]+)"|\'([^\']+)\'')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_to_relpath(label):
    """Convert a local Bazel label like '//pkg:sub/file' into 'pkg/sub/file'."""
    if not label.startswith("//"):
        return None
    body = label[2:]
    if ":" in body:
        pkg, target = body.split(":", 1)
        return f"{pkg}/{target}" if pkg else target
    return body


def module_patch_paths(module_bazel_text):
    """Return sorted relative paths of all local patch files declared in MODULE.bazel."""
    found = set()
    for block in PATCHES_BLOCK_RE.finditer(module_bazel_text):
        for match in QUOTED_LABEL_RE.finditer(block.group(1)):
            label = match.group(1) or match.group(2)
            rel = label_to_relpath(label)
            if rel:
                found.add(rel)
    return sorted(found)


def _hash_files(repo_root, relpaths):
    digest = hashlib.sha256()
    root = Path(repo_root).resolve()
    for rel in sorted(set(relpaths)):
        path = (root / rel).resolve()
        if not path.is_file():
            continue
        try:
            path.relative_to(root)
        except ValueError:
            continue
        data = path.read_bytes()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def loom_serve_inputs_sha256(repo_root):
    """Deterministic SHA-256 over all files that can affect //:loom-serve."""
    root = Path(repo_root)
    relpaths = list(LOOM_SERVE_TOP_FILES)
    module_file = root / "MODULE.bazel"
    if module_file.is_file():
        relpaths.extend(module_patch_paths(module_file.read_text("utf-8")))
    patches_dir = root / "build_tools" / "patches"
    if patches_dir.is_dir():
        for path in patches_dir.rglob("*.patch"):
            if path.is_file():
                relpaths.append(path.relative_to(root).as_posix())
    return _hash_files(root, relpaths)


def loom_port_inputs_sha256(repo_root):
    """Deterministic SHA-256 over all files that can affect loom-port and the wheel."""
    root = Path(repo_root)
    relpaths = list(LOOM_PORT_TOP_FILES)
    for directory in LOOM_PORT_INPUT_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for current, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            current_path = Path(current)
            for name in sorted(files):
                if name.endswith((".pyc", ".pyo")):
                    continue
                path = current_path / name
                if path.is_file() and not path.is_symlink():
                    relpaths.append(path.relative_to(root).as_posix())
    return _hash_files(root, relpaths)


def build_manifest(
    *,
    repo_root,
    commit,
    ref,
    wheel_filename,
    wheel_sha256,
    loom_serve_sha256,
    run_id=None,
    run_url=None,
    built_at=None,
):
    """Create the JSON-serializable nightly build manifest document."""
    root = Path(repo_root)
    version = json.loads((root / "version.json").read_text("utf-8"))["package-version"]
    hrx_sha = loom_draft.hrx_pin((root / "MODULE.bazel").read_text("utf-8"))
    if built_at is None:
        built_at = (
            datetime.datetime.now(datetime.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "commit": commit,
        "ref": ref,
        "version": version,
        "hrx_system_sha": hrx_sha,
        "loom_port_inputs_sha256": loom_port_inputs_sha256(root),
        "loom_serve_inputs_sha256": loom_serve_inputs_sha256(root),
        "wheel": {
            "artifact": WHEEL_ARTIFACT,
            "filename": wheel_filename,
            "sha256": wheel_sha256,
        },
        "loom_serve": {
            "artifact": LOOM_SERVE_ARTIFACT,
            "filename": "loom-serve",
            "sha256": loom_serve_sha256,
        },
        "run_id": int(run_id) if run_id not in (None, "") else None,
        "run_url": run_url or None,
        "built_at": built_at,
    }


class _NoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when redirecting away from the original API host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc
        new_host = urllib.parse.urlparse(redirected.full_url).netloc
        if old_host != new_host:
            for key in list(redirected.headers):
                if key.lower() == "authorization":
                    redirected.headers.pop(key, None)
            for key in list(redirected.unredirected_hdrs):
                if key.lower() == "authorization":
                    redirected.unredirected_hdrs.pop(key, None)
        return redirected


class GitHubActionsClient:
    """Minimal stdlib GitHub Actions API client for reading workflow artifacts."""

    def __init__(self, repo, token):
        if not repo:
            raise RuntimeError("GITHUB_REPOSITORY is required")
        if not token:
            raise RuntimeError("GH_TOKEN or GITHUB_TOKEN is required")
        self.repo = repo
        self.token = token
        self._opener = urllib.request.build_opener(_NoAuthRedirectHandler())

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "loom-port-nightly-artifacts",
        }

    def get_json(self, path):
        request = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}/{path}",
            headers=self._headers(),
        )
        with self._opener.open(request, timeout=60) as response:
            return json.loads(response.read())

    def list_successful_runs(
        self, workflow=NIGHTLY_WORKFLOW, branch=DEFAULT_BRANCH, limit=MAX_RUNS_TO_SCAN
    ):
        query = urllib.parse.urlencode(
            {"branch": branch, "status": "success", "per_page": limit}
        )
        try:
            data = self.get_json(f"actions/workflows/{workflow}/runs?{query}")
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return []
            raise
        return data.get("workflow_runs") or []

    def list_run_artifacts(self, run_id):
        artifacts, page = [], 1
        while True:
            data = self.get_json(
                f"actions/runs/{run_id}/artifacts?per_page=100&page={page}"
            )
            batch = data.get("artifacts") or []
            artifacts.extend(batch)
            if len(batch) < 100:
                return artifacts
            page += 1

    def download_artifact_zip(self, artifact_id):
        request = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}/actions/artifacts/{artifact_id}/zip",
            headers=self._headers(),
        )
        with self._opener.open(request, timeout=300) as response:
            return response.read()


def _artifact_by_name(artifacts, name):
    for artifact in artifacts:
        if artifact.get("name") == name and not artifact.get("expired"):
            return artifact
    return None


def _extract_single_file(zip_bytes, dest_dir, *, exact_name=None, suffix=None):
    """Extract one expected file from ZIP_BYTES into DEST_DIR safely."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        members = [
            info
            for info in archive.infolist()
            if not info.is_dir() and not info.filename.endswith("/")
        ]
        matched = []
        for info in members:
            name = Path(info.filename).name
            if exact_name is not None and name != exact_name:
                continue
            if suffix is not None and not name.endswith(suffix):
                continue
            matched.append(info)
        if len(matched) != 1:
            raise RuntimeError(
                f"expected 1 matching file in artifact zip, found "
                f"{[m.filename for m in matched]!r}"
            )
        member = matched[0]
        target = dest / Path(member.filename).name
        with archive.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        return target


def _load_run_manifest(client, run_id, required_artifact):
    """Return (manifest_dict, artifact_dict) for RUN_ID, or (None, None) if missing/expired."""
    artifacts = client.list_run_artifacts(run_id)
    manifest_art = _artifact_by_name(artifacts, MANIFEST_ARTIFACT)
    payload_art = _artifact_by_name(artifacts, required_artifact)
    if not manifest_art or not payload_art:
        return None, None
    manifest_zip = client.download_artifact_zip(manifest_art["id"])
    with zipfile.ZipFile(io.BytesIO(manifest_zip)) as archive:
        members = [
            info
            for info in archive.infolist()
            if not info.is_dir() and Path(info.filename).name == "manifest.json"
        ]
        if len(members) != 1:
            return None, None
        manifest = json.loads(archive.read(members[0]).decode("utf-8"))
    return manifest, payload_art


def _ordered_runs(runs, commit):
    """Place runs matching COMMIT first while preserving newest-first order."""
    if not commit:
        return list(runs)
    exact = [r for r in runs if r.get("head_sha") == commit]
    rest = [r for r in runs if r.get("head_sha") != commit]
    return exact + rest


def select_wheel_candidate(
    client,
    *,
    repo_root,
    commit=None,
    match="latest",
    branch=DEFAULT_BRANCH,
    run_id=None,
    workflow=NIGHTLY_WORKFLOW,
):
    """Find a matching nightly wheel run. Returns (run_id, manifest, artifact, match_kind) or None."""
    if match not in ("latest", "exact"):
        raise ValueError(f"unsupported match mode: {match}")
    expected_inputs = loom_port_inputs_sha256(repo_root)

    if run_id:
        manifest, artifact = _load_run_manifest(client, int(run_id), WHEEL_ARTIFACT)
        if not manifest or not artifact:
            raise RuntimeError(
                f"nightly run {run_id} has no non-expired {MANIFEST_ARTIFACT} and {WHEEL_ARTIFACT}"
            )
        return int(run_id), manifest, artifact, "explicit"

    runs = _ordered_runs(
        client.list_successful_runs(workflow=workflow, branch=branch), commit
    )
    latest_fallback = None
    for run in runs:
        rid = int(run["id"])
        manifest, artifact = _load_run_manifest(client, rid, WHEEL_ARTIFACT)
        if not manifest or not artifact:
            continue
        if commit and manifest.get("commit") == commit:
            return rid, manifest, artifact, "exact-commit"
        if manifest.get("loom_port_inputs_sha256") == expected_inputs:
            return rid, manifest, artifact, "exact-inputs"
        if match == "latest" and latest_fallback is None:
            latest_fallback = (rid, manifest, artifact, "latest")
    return latest_fallback


def select_loom_serve_candidate(
    client,
    *,
    repo_root,
    commit=None,
    branch=DEFAULT_BRANCH,
    run_id=None,
    workflow=NIGHTLY_WORKFLOW,
):
    """Find a compatible nightly loom-serve run. Returns (run_id, manifest, artifact, match_kind) or None."""
    root = Path(repo_root)
    expected_inputs = loom_serve_inputs_sha256(root)
    expected_hrx = loom_draft.hrx_pin((root / "MODULE.bazel").read_text("utf-8"))

    def is_compatible(manifest):
        return (
            manifest.get("loom_serve_inputs_sha256") == expected_inputs
            and manifest.get("hrx_system_sha") == expected_hrx
        )

    if run_id:
        manifest, artifact = _load_run_manifest(
            client, int(run_id), LOOM_SERVE_ARTIFACT
        )
        if not manifest or not artifact:
            raise RuntimeError(
                f"nightly run {run_id} has no non-expired {MANIFEST_ARTIFACT} and {LOOM_SERVE_ARTIFACT}"
            )
        if not is_compatible(manifest):
            raise RuntimeError(
                f"nightly run {run_id} loom-serve inputs do not match {commit or 'checkout'} "
                f"(expected hrx={expected_hrx}, inputs={expected_inputs[:12]}; "
                f"got hrx={manifest.get('hrx_system_sha')}, "
                f"inputs={(manifest.get('loom_serve_inputs_sha256') or '')[:12]})"
            )
        return int(run_id), manifest, artifact, "explicit"

    runs = _ordered_runs(
        client.list_successful_runs(workflow=workflow, branch=branch), commit
    )
    for run in runs:
        rid = int(run["id"])
        manifest, artifact = _load_run_manifest(client, rid, LOOM_SERVE_ARTIFACT)
        if not manifest or not artifact:
            continue
        if not is_compatible(manifest):
            continue
        kind = (
            "exact-commit"
            if commit and manifest.get("commit") == commit
            else "exact-inputs"
        )
        return rid, manifest, artifact, kind
    return None


def fetch_wheel(
    client,
    *,
    repo_root,
    out_dir,
    commit=None,
    match="latest",
    branch=DEFAULT_BRANCH,
    run_id=None,
    workflow=NIGHTLY_WORKFLOW,
):
    """Download and verify a nightly wheel into OUT_DIR. Returns metadata dict or None."""
    selected = select_wheel_candidate(
        client,
        repo_root=repo_root,
        commit=commit,
        match=match,
        branch=branch,
        run_id=run_id,
        workflow=workflow,
    )
    if selected is None:
        return None
    rid, manifest, artifact, match_kind = selected
    wheel_info = manifest.get("wheel") or {}
    expected_sha = wheel_info.get("sha256")
    expected_name = wheel_info.get("filename")
    if not expected_sha or not expected_name:
        raise RuntimeError(f"nightly run {rid} manifest is missing wheel checksum")
    zip_bytes = client.download_artifact_zip(artifact["id"])
    wheel_path = _extract_single_file(zip_bytes, out_dir, suffix=".whl")
    if wheel_path.name != expected_name:
        raise RuntimeError(
            f"nightly wheel filename mismatch: expected {expected_name}, got {wheel_path.name}"
        )
    actual_sha = sha256_file(wheel_path)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"nightly wheel SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    result = {
        "wheel": str(wheel_path.resolve()),
        "wheel_filename": wheel_path.name,
        "wheel_sha256": actual_sha,
        "commit": manifest["commit"],
        "version": manifest["version"],
        "hrx_system_sha": manifest["hrx_system_sha"],
        "run_id": rid,
        "run_url": manifest.get("run_url"),
        "artifact_id": int(artifact["id"]),
        "match": match_kind,
    }
    loom_draft.write_json(Path(out_dir) / "result.json", result)
    return result


def fetch_loom_serve(
    client,
    *,
    repo_root,
    out_dir,
    commit=None,
    branch=DEFAULT_BRANCH,
    run_id=None,
    workflow=NIGHTLY_WORKFLOW,
):
    """Download and verify a compatible nightly loom-serve into OUT_DIR. Returns metadata dict or None."""
    selected = select_loom_serve_candidate(
        client,
        repo_root=repo_root,
        commit=commit,
        branch=branch,
        run_id=run_id,
        workflow=workflow,
    )
    if selected is None:
        return None
    rid, manifest, artifact, match_kind = selected
    serve_info = manifest.get("loom_serve") or {}
    expected_sha = serve_info.get("sha256")
    if not expected_sha:
        raise RuntimeError(f"nightly run {rid} manifest is missing loom_serve checksum")
    zip_bytes = client.download_artifact_zip(artifact["id"])
    serve_path = _extract_single_file(zip_bytes, out_dir, exact_name="loom-serve")
    actual_sha = sha256_file(serve_path)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"nightly loom-serve SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    serve_path.chmod(0o755)
    result = {
        "loom_serve": str(serve_path.resolve()),
        "loom_serve_sha256": actual_sha,
        "commit": manifest["commit"],
        "version": manifest["version"],
        "hrx_system_sha": manifest["hrx_system_sha"],
        "run_id": rid,
        "run_url": manifest.get("run_url"),
        "artifact_id": int(artifact["id"]),
        "match": match_kind,
    }
    loom_draft.write_json(Path(out_dir) / "result.json", result)
    return result


def _make_client(args):
    repo = args.repository or os.environ.get("GITHUB_REPOSITORY")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    return GitHubActionsClient(repo, token)


def cmd_manifest(args):
    manifest = build_manifest(
        repo_root=args.repo_root,
        commit=args.commit,
        ref=args.ref,
        wheel_filename=args.wheel_filename,
        wheel_sha256=args.wheel_sha256,
        loom_serve_sha256=args.loom_serve_sha256,
        run_id=args.run_id,
        run_url=args.run_url,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    loom_draft.write_json(out, manifest)
    print(json.dumps(manifest, indent=2))
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        lines = [
            "## Nightly build artifacts (workflow artifacts only — not a release)",
            "",
            f"- Commit: `{manifest['commit']}` (`{manifest['ref']}`)",
            f"- Package version: `{manifest['version']}`",
            f"- HRX pin: `{manifest['hrx_system_sha']}`",
            f"- Wheel: `{manifest['wheel']['filename']}` (`{manifest['wheel']['sha256'][:16]}...`)",
            f"- `loom-serve`: `{manifest['loom_serve']['sha256'][:16]}...`",
            f"- `loom-port` inputs digest: `{manifest['loom_port_inputs_sha256'][:16]}...`",
            f"- `loom-serve` inputs digest: `{manifest['loom_serve_inputs_sha256'][:16]}...`",
            "",
        ]
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
    return 0


def cmd_fetch_wheel(args):
    client = _make_client(args)
    result = fetch_wheel(
        client,
        repo_root=args.repo_root,
        out_dir=args.out,
        commit=args.commit or None,
        match=args.match,
        branch=args.branch,
        run_id=args.run_id or None,
        workflow=args.workflow,
    )
    if result is None:
        print(
            f"No matching nightly wheel found (match={args.match}, branch={args.branch}).",
            file=sys.stderr,
        )
        return EXIT_NOT_FOUND
    print(
        f"Downloaded nightly wheel {result['wheel_filename']} from run {result['run_id']} "
        f"(commit {result['commit'][:10]}, match={result['match']})."
    )
    return 0


def cmd_fetch_loom_serve(args):
    client = _make_client(args)
    result = fetch_loom_serve(
        client,
        repo_root=args.repo_root,
        out_dir=args.out,
        commit=args.commit or None,
        branch=args.branch,
        run_id=args.run_id or None,
        workflow=args.workflow,
    )
    if result is None:
        print(
            f"No compatible nightly loom-serve found (commit={(args.commit or '')[:10]}, "
            f"branch={args.branch}).",
            file=sys.stderr,
        )
        return EXIT_NOT_FOUND
    print(
        f"Downloaded nightly loom-serve from run {result['run_id']} "
        f"(commit {result['commit'][:10]}, artifact {result['artifact_id']}, "
        f"match={result['match']})."
    )
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("manifest", help="Write nightly build manifest.json")
    m.add_argument("--repo-root", default=".")
    m.add_argument("--commit", required=True)
    m.add_argument("--ref", default=DEFAULT_BRANCH)
    m.add_argument("--wheel-filename", required=True)
    m.add_argument("--wheel-sha256", required=True)
    m.add_argument("--loom-serve-sha256", required=True)
    m.add_argument("--run-id", default="")
    m.add_argument("--run-url", default="")
    m.add_argument("-o", "--output", required=True)

    fw = sub.add_parser(
        "fetch-wheel", help="Download and verify a nightly manylinux wheel"
    )
    fw.add_argument("--repo-root", default=".")
    fw.add_argument("--commit", default="")
    fw.add_argument("--match", choices=("latest", "exact"), default="latest")
    fw.add_argument("--branch", default=DEFAULT_BRANCH)
    fw.add_argument("--run-id", default="")
    fw.add_argument("--workflow", default=NIGHTLY_WORKFLOW)
    fw.add_argument("--repository", default="")
    fw.add_argument("--out", required=True)

    fs = sub.add_parser(
        "fetch-loom-serve", help="Download and verify a compatible nightly loom-serve"
    )
    fs.add_argument("--repo-root", default=".")
    fs.add_argument("--commit", default="")
    fs.add_argument("--branch", default=DEFAULT_BRANCH)
    fs.add_argument("--run-id", default="")
    fs.add_argument("--workflow", default=NIGHTLY_WORKFLOW)
    fs.add_argument("--repository", default="")
    fs.add_argument("--out", required=True)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    handlers = {
        "manifest": cmd_manifest,
        "fetch-wheel": cmd_fetch_wheel,
        "fetch-loom-serve": cmd_fetch_loom_serve,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
