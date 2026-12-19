# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Run full-model Loom Port benchmarks with optional llama-server bookends."""

import argparse
from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from statistics import median
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if __package__:
    from . import packs, prefill_telemetry
    from .model_native import NativeModel, SPIRV_OFFLINE_TARGET
    from .packs import require
    from .prebuilt_tools import Snapshot, add_tools_dir
else:
    import packs
    import prefill_telemetry
    from model_native import NativeModel, SPIRV_OFFLINE_TARGET
    from packs import require
    from prebuilt_tools import Snapshot, add_tools_dir

DEFAULT_WORKLOADS = "fresh-p512,cont-p512-at-2048,decode-32-at-512,decode-32-at-2048"
WORKLOAD = re.compile(
    r"(?:fresh-p([1-9]\d*)|cont-p([1-9]\d*)-at-([1-9]\d*)|decode-([1-9]\d*)-at-([1-9]\d*))"
)
TARGET = re.compile(r"[a-z0-9_-]+(?::[a-z0-9_.+-]+)?")
REFERENCE_CACHE_VERSION = 1
REFERENCE_SAMPLES = 4
LFM25_E5_GGUF_SHA256 = (
    "5c286f305e7f485c00b86db6faf75876cab96ecbca024b1931324d3be8351272"
)
LFM25_E5_KV512_SHA256 = (
    "adbe6ab5d13a064e24de198278280c59af2cdda8143bb0ee46e09f8e199a60c6"
)
ROCM_LLAMA_SERVER_ENV = "LOOM_BENCH_ROCM_LLAMA_SERVER"
REFERENCE_GAP = re.compile(
    r"unknown model architecture|unsupported (?:model |tensor )?(?:architecture|type)|"
    r"unknown ggml type|exceeds the available context size|exceed_context_size|"
    r"requested context .* exceeds|not enough context",
    re.I,
)


@dataclass(frozen=True)
class Workload:
    name: str
    decode: bool
    position: int
    count: int

    @property
    def prompt(self):
        return self.position if self.decode else self.position + self.count


def workloads(text, capacity, *, chunk_prefill=False):
    rows = []
    names = text.split(",")
    require(len(set(names)) == len(names), "Duplicate workload")
    for name in names:
        match = WORKLOAD.fullmatch(name)
        require(match, f"Invalid workload: {name}")
        fresh, cont, depth, steps, decode_depth = match.groups()
        row = Workload(
            name,
            bool(steps),
            int(depth or decode_depth or 0),
            int(fresh or cont or steps),
        )
        require(
            (row.decode and row.count <= 512)
            or (not row.decode and row.count <= (512 if chunk_prefill else capacity)),
            f"Workload exceeds prefill capacity or the 512-step decode limit: {name}",
        )
        rows.append(row)
    return rows


def disk_scratch(root, unsafe=False):
    root = Path(root).expanduser().resolve()
    if not unsafe:
        mounts = []
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            before, after = line.split(" - ", 1)
            mount = Path(
                re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), before.split()[4])
            )
            if root.is_relative_to(mount):
                mounts.append((len(mount.parts), after.split()[0]))
        require(
            not root.is_relative_to("/dev/shm")
            and mounts
            and max(mounts)[1] not in {"tmpfs", "ramfs", "hugetlbfs"},
            "Scratch must be disk-backed; use --unsafe-allow-tmpfs only if intentional",
        )
    return root


def default_scratch():
    """Respect a disk-backed TMPDIR, falling back to the system disk."""
    for candidate in (
        Path(tempfile.gettempdir()),
        Path("/var/tmp"),
        Path.home() / ".cache/loom-bench",
    ):
        try:
            return disk_scratch(candidate)
        except ValueError:
            continue
    raise ValueError("No default disk-backed scratch location; supply --scratch-dir")


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _rocm_llama_server():
    configured = os.environ.get(ROCM_LLAMA_SERVER_ENV)
    if configured:
        return Path(configured).expanduser()
    workspaces = Path(
        os.environ.get("CODEX_PROJECT_WORKSPACES")
        or Path.home() / "codex/project-workspaces"
    )
    return workspaces / "hrx-solutions/tools/llama-rocm/current/llama-server"


def _reference_server_binary(opts):
    if opts.llama_server:
        return shutil.which(opts.llama_server)
    if opts.reference_backend == "rocm":
        return shutil.which(str(_rocm_llama_server()))
    return shutil.which("llama-server")


def _reference_server_environment(opts, temporary_directory):
    environment = {**os.environ, "TMPDIR": str(temporary_directory)}
    if opts.reference_backend == "rocm":
        environment["LD_LIBRARY_PATH"] = str(Path(opts.llama_server).resolve().parent)
    return environment


def _request(url, payload=None):
    if payload is not None:
        url = Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
    with urlopen(url, timeout=180 if payload is not None else 2) as reply:
        return json.load(reply)


def _reference_batch_size(opts):
    return opts.reference_batch_size or opts.prefill_capacity


def _reference_cache_flags(opts, row, context, model_digest, prompt_digest):
    # The E5 LFM2.5 row has different greedy traces with F16 and F32 keys.
    if (
        opts.reference_backend == "vulkan"
        and row.name == "decode-32-at-512"
        and context == 4096
        and model_digest == LFM25_E5_GGUF_SHA256
        and prompt_digest == LFM25_E5_KV512_SHA256
    ):
        return ("--cache-type-k", "f32", "--cache-type-v", "f16")
    return ()


def _reference_server_flags(opts, context, extra_flags=()):
    cpu = opts.reference_backend == "cpu"
    default_device = "ROCm0" if opts.reference_backend == "rocm" else "Vulkan0"
    return [
        "--device",
        "none" if cpu else opts.reference_device or default_device,
        "--n-gpu-layers",
        "0" if cpu else "99",
        "--flash-attn",
        "on",
        "--ctx-size",
        str(context),
        "--batch-size",
        str(_reference_batch_size(opts)),
        "--ubatch-size",
        str(_reference_batch_size(opts)),
        "--parallel",
        "1",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        *extra_flags,
    ]


def _reference_request(row, ids):
    return dict(
        prompt=ids[: row.prompt],
        n_predict=row.count + 1 if row.decode else 1,
        cache_prompt=False,
        ignore_eos=True,
        temperature=0,
        return_tokens=True,
        seed=1,
    )


def reference_window(opts, gguf, ids, rows, context, log, *, extra_flags=()):
    """Execute one reference window. All backends use identical requests."""
    if opts.reference_backend == "none":
        return {row.name: {"gap": "Reference disabled"} for row in rows}
    port = _port()
    url = f"http://127.0.0.1:{port}"
    argv = [
        opts.llama_server,
        "-m",
        str(gguf),
        *_reference_server_flags(opts, context, extra_flags),
        "--port",
        str(port),
    ]
    with log.open("w") as output:
        process = subprocess.Popen(
            argv,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=_reference_server_environment(opts, log.parent),
        )
        try:
            for _ in range(600):
                if process.poll() is not None:
                    detail = log.read_text(errors="replace")[-8000:]
                    if REFERENCE_GAP.search(detail):
                        return {
                            row.name: {"gap": detail.strip(), "argv": argv}
                            for row in rows
                        }
                    raise ValueError(f"llama-server startup failed: {detail.strip()}")
                try:
                    if _request(url + "/health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise ValueError("llama-server readiness timeout")
            return {
                row.name: _reference_samples(opts, url, argv, row, ids) for row in rows
            }
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    return results


def _reference_bookend(opts, gguf, ids, rows, context, log, flags_by_row):
    groups = {}
    for row in rows:
        groups.setdefault(flags_by_row[row.name], []).append(row)
    results = {}
    for flags, group in groups.items():
        # Cache precision is a server setting, so isolate the pinned row.
        group_log = log.with_name(f"{log.stem}-pinned{log.suffix}") if flags else log
        results.update(
            reference_window(
                opts, gguf, ids, group, context, group_log, extra_flags=flags
            )
        )
    return results


def _reference_samples(opts, url, argv, row, ids):
    payload = _reference_request(row, ids)
    addresses = getattr(opts, "reference_telemetry", None)
    sensors = (
        prefill_telemetry.PrefillTelemetry(*addresses)
        if addresses and not row.decode
        else None
    )

    def completion():
        return _request(url + "/completion", payload)

    def sample():
        reply, telemetry = (
            sensors.capture(completion) if sensors else (completion(), None)
        )
        timing, tokens = reply["timings"], reply["tokens"]
        require(
            timing["cache_n"] == 0
            and timing["prompt_n"] == row.prompt
            and len(tokens) == payload["n_predict"],
            f"Reference produced a different prompt or token count: {row.name}",
        )
        ms = timing["predicted_ms"] / row.count if row.decode else timing["prompt_ms"]
        require(math.isfinite(ms) and ms > 0, f"Invalid reference timing: {row.name}")
        result = dict(ms=ms, tokens=tokens, timings=timing)
        if telemetry is not None:
            result["telemetry"] = telemetry
        return result

    record = dict(argv=argv, request=payload)
    try:
        if sensors:
            samples, timing, reasons = prefill_telemetry.warm_prefill(
                sample, REFERENCE_SAMPLES - 1
            )
            record["prefill_telemetry"] = dict(
                sclk_path=str(sensors.sclk),
                power_path=str(sensors.power),
                tolerance=prefill_telemetry.TOLERANCE,
                max_warmups=prefill_telemetry.MAX_WARMUPS,
                instability=reasons,
            )
        else:
            samples = [
                dict(sample(), warmup=index == 0) for index in range(REFERENCE_SAMPLES)
            ]
            timing = median(x["ms"] for x in samples[1:])
    except HTTPError as error:
        with error:
            detail = error.read(65536).decode(errors="replace")
        if REFERENCE_GAP.search(detail):
            return dict(record, gap=detail)
        raise
    return dict(record, samples=samples, ms=timing)


def _json_digest(value, *, sort_keys=False):
    encoded = json.dumps(
        value, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reference_flags_digest(opts, context, request, extra_flags=()):
    # Model and prompt contents have their own digests. The server port is
    # allocated per process, so including it would prevent cache hits.
    environment_flags = {
        name: value
        for name, value in os.environ.items()
        if name.startswith(("LLAMA_ARG_", "GGML_", "VK_"))
        or name == "MESA_VK_DEVICE_SELECT"
    }
    return _json_digest(
        {
            "server": _reference_server_flags(opts, context, extra_flags),
            "completion": {
                key: value for key, value in request.items() if key != "prompt"
            },
            "environment": environment_flags,
            "samples_per_window": REFERENCE_SAMPLES,
        },
        sort_keys=True,
    )


def _reference_cache_identity(
    opts, row, context, model_digest, binary_digest, request, extra_flags=()
):
    return dict(
        model_sha256=model_digest,
        prompt_sha256=_json_digest(request["prompt"]),
        workload=row.name,
        context_capacity=context,
        prefill_capacity=_reference_batch_size(opts),
        reference_backend=opts.reference_backend,
        llama_server_sha256=binary_digest,
        reference_flags_digest=_reference_flags_digest(
            opts, context, request, extra_flags
        ),
    )


def _validate_reference_windows(windows, row, request):
    # Only complete, comparable windows from successful reference requests are
    # reusable. Gaps and interrupted runs must get a fresh attempt.
    require(
        isinstance(windows, list) and len(windows) == 2, "Missing reference windows"
    )
    for window in windows:
        require(
            "gap" not in window
            and window["request"] == request
            and len(window["samples"]) == REFERENCE_SAMPLES,
            "Invalid cached reference window",
        )
        for index, sample in enumerate(window["samples"]):
            tokens = sample["tokens"]
            timing = sample["timings"]
            ms = (
                timing["predicted_ms"] / row.count
                if row.decode
                else timing["prompt_ms"]
            )
            require(
                sample["warmup"] is (index == 0)
                and isinstance(tokens, list)
                and len(tokens) == request["n_predict"]
                and all(type(token) is int and 0 <= token < 2**31 for token in tokens)
                and timing["cache_n"] == 0
                and timing["prompt_n"] == len(request["prompt"])
                and math.isfinite(ms)
                and ms > 0
                and ms == sample["ms"],
                "Invalid cached reference sample",
            )
        require(
            window["ms"] == median(sample["ms"] for sample in window["samples"][1:]),
            "Invalid cached reference median",
        )


def _load_reference_cache(path, identity, row, request):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        payload = record["payload"]
        require(
            payload["version"] == REFERENCE_CACHE_VERSION
            and payload["identity"] == identity
            and _json_digest(payload, sort_keys=True) == record["sha256"],
            "Reference cache identity or checksum mismatch",
        )
        windows = payload["windows"]
        _validate_reference_windows(windows, row, request)
        return windows
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None


def _store_reference_cache(path, identity, row, request, windows):
    try:
        _validate_reference_windows(windows, row, request)
        payload = dict(
            version=REFERENCE_CACHE_VERSION, identity=identity, windows=windows
        )
        record = dict(payload=payload, sha256=_json_digest(payload, sort_keys=True))
    except (ValueError, TypeError, KeyError, OverflowError):
        return

    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish both windows together so concurrent readers see a complete
        # record even when a worker is interrupted during measurement.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".reference-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, allow_nan=False)
        temporary.replace(path)
    except OSError as error:
        warnings.warn(f"Could not write reference cache entry {path}: {error}")
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def summarize_row(row, native, windows):
    timing = (
        None
        if any(window.get("ms") is None for window in windows)
        else median(w["ms"] for w in windows)
    )
    metadata = {}
    if any("prefill_telemetry" in window for window in windows):
        reasons = list(
            dict.fromkeys(
                reason
                for window in windows
                for reason in window.get("prefill_telemetry", {}).get("instability", [])
            )
        )
        if timing is not None:
            scored = [
                sample
                for window in windows
                for sample in window["samples"]
                if not sample["warmup"]
            ]
            reasons = prefill_telemetry.instability(scored)
        metadata["reference_prefill_instability"] = reasons
        if reasons:
            timing = None
    mismatches, samples = [], 0
    for arm, window in zip(("before", "after"), windows, strict=True):
        for index, sample in enumerate(window.get("samples", [])):
            if sample["warmup"]:
                continue
            samples += 1
            first = next(
                (
                    (i, a, b)
                    for i, (a, b) in enumerate(
                        zip(native["tokens"], sample["tokens"], strict=True)
                    )
                    if a != b
                ),
                None,
            )
            if first is not None:
                mismatches.append(
                    dict(
                        window=arm,
                        sample=index,
                        index=first[0],
                        loom=first[1],
                        reference=first[2],
                    )
                )
    # The reference recomputes the whole prefix with cache_prompt=false.
    comparable = row.decode or row.position == 0
    return dict(
        workload=row.name,
        unit="ms/tok" if row.decode else "ms",
        loom_ms=native["ms"],
        native=native,
        reference=windows,
        reference_ms=timing if comparable else None,
        reference_cold_prefill_ms=timing if not comparable else None,
        speedup=timing / native["ms"] if comparable and timing is not None else None,
        token_comparisons=samples,
        token_mismatches=mismatches,
        **metadata,
    )


def _number(value, suffix=""):
    return "—" if value is None else f"{value:.3f}{suffix}"


def _comparison_key(row):
    return (
        row["model"],
        row["workload"],
        row.get("context"),
        row.get("prefill_capacity"),
        row.get("prompt_sha256"),
        row.get("gguf_sha256"),
    )


def render(records, previous=()):
    old = {_comparison_key(row): row for row in previous}
    lines = [
        "# Full-model benchmark",
        "",
        "Prefill is milliseconds per operation. Decode is milliseconds per dependent token.",
        "Continuation reference timings include prefix recomputation and have no speedup ratio.",
        "",
        "| Model | Workload | Platform / target / device | Loom | Prior Loom | Δ | Reference | Ref / Loom | Dirty reset | Tokens |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    notes = []
    for row in records:
        prior = old.get(_comparison_key(row), {}).get("loom_ms")
        current = row.get("loom_ms")
        delta = f"{100*(current/prior-1):+.1f}%" if prior and current else "—"
        ref = _number(row.get("reference_ms"))
        if row.get("reference_cold_prefill_ms") is not None:
            ref = _number(row["reference_cold_prefill_ms"], " cold")
        if row.get("reference_cached"):
            ref += " cached"
        n = row.get("token_comparisons", 0)
        tokens = f'{n-len(row["token_mismatches"])}/{n} exact' if n else "—"
        dirty = (
            "pass"
            if row.get("native", {}).get("dirty_reset", {}).get("passed")
            else "—"
        )
        label = " / ".join(
            str(row[k]).replace("|", "\\|") for k in ("platform", "target", "device")
        )
        name = row["model"].replace("|", "\\|")
        lines.append(
            f'| {name} | {row["workload"]} | {label} | {_number(current)} | {_number(prior)} | {delta} | {ref} | {_number(row.get("speedup"),"×")} | {dirty} | {tokens} |'
        )
        gaps = sorted({w["gap"] for w in row.get("reference", ()) if "gap" in w})
        if row.get("error") or row.get("gap") or gaps:
            detail = " ".join(
                " ".join(message.split())
                for message in (
                    [row["error"]]
                    if row.get("error")
                    else [row["gap"]] if row.get("gap") else gaps
                )
            )
            notes.append(f'- {row["model"]} {row["workload"]} · {detail[:1000]}')
        instability = row.get("reference_prefill_instability")
        if instability:
            detail = ", ".join(instability)
            notes.append(
                f'- {name} {row["workload"]} · Reference prefill unqualified ({detail})'
            )
        mismatches = row.get("token_mismatches", ())
        if mismatches:
            fields = sorted(
                {(x["index"], x["loom"], x["reference"]) for x in mismatches}
            )
            detail = ", ".join(
                f"index {i}, Loom {a}, reference {b}" for i, a, b in fields
            )
            notes.append(f'- {row["model"]} {row["workload"]} · {detail}')
    return "\n".join(lines + ["", *notes, ""])


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    selector = cli.add_mutually_exclusive_group()
    selector.add_argument("--pack", choices=packs.PACKS)
    selector.add_argument("--model")
    selector.add_argument("--gguf", type=Path)
    cli.add_argument("--manifest", type=Path, default=packs.MANIFEST)
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument(
        "--prompt-ids", type=Path, help="JSON array of raw IDs for an explicit GGUF"
    )
    cli.add_argument("--platform")
    cli.add_argument("--target")
    cli.add_argument("--device")
    cli.add_argument("--context-capacity", type=int)
    cli.add_argument("--prefill-capacity", type=int, default=512)
    cli.add_argument("--workloads", default=DEFAULT_WORKLOADS)
    cli.add_argument(
        "--chunk-prefill",
        action="store_true",
        help="Run a logical prefill as successive submissions up to --prefill-capacity",
    )
    cli.add_argument(
        "--check-amdgpu-resets",
        action="store_true",
        help="reject Vulkan samples if the Linux kernel journal records an AMDGPU reset",
    )
    cli.add_argument(
        "--execution-units",
        type=int,
        default=40,
        help="execution units used for transient reflection; set for the selected device",
    )
    cli.add_argument(
        "--device-memory-gib",
        type=float,
        help="explicit available device memory; absent uses single binding",
    )
    cli.add_argument("--reference-backend", choices=("vulkan", "rocm", "cpu", "none"))
    cli.add_argument("--reference-device")
    cli.add_argument(
        "--reference-batch-size",
        type=int,
        help="llama-server batch and ubatch size, independent of Loom prefill capacity",
    )
    cli.add_argument(
        "--reference-telemetry",
        type=Path,
        nargs=2,
        metavar=("SCLK_PATH", "POWER_PATH"),
        help="Warm live GPU reference prefill until stable using AMD sclk and power sysfs files; bypass the reference cache",
    )
    cli.add_argument(
        "--reference-cache-dir",
        type=Path,
        default=os.environ.get("LOOM_BENCH_REF_CACHE") or None,
        help="Reuse saved reference bookends for identical inputs (or set LOOM_BENCH_REF_CACHE)",
    )
    cli.add_argument(
        "--refresh-reference-cache",
        action="store_true",
        help="Measure live reference bookends and replace successful cache entries",
    )
    cli.add_argument("--llama-server")
    add_tools_dir(cli)
    for tool in (
        "loom-port",
        "loom-link",
        "loom-test",
        "loom-benchmark",
        "reflect-parameters",
    ):
        cli.add_argument(f"--{tool}", help=f"path or PATH name for {tool}")
    cli.add_argument("--scratch-dir", type=Path)
    cli.add_argument("--unsafe-allow-tmpfs", action="store_true")
    cli.add_argument("--output-dir", type=Path)
    cli.add_argument("--compare", type=Path)
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--list-packs", action="store_true")
    cli.add_argument("--list-architectures", action="store_true")
    return cli


_NATIVE_RUNFILES = {
    "loom_port": ("tools/loom-port/loom-port", False),
    "reflect_parameters": ("lib/loom_port/reflect_parameters", False),
    "loom_link": ("loom/src/loom/tools/loom-link/loom-link", True),
    "loom_test": ("loom/src/loom/tools/loom-test/loom-test", True),
    "loom_benchmark": ("loom/src/loom/tools/loom-benchmark/loom-benchmark", True),
}


def _tools(opts):
    snapshot = Snapshot.discover(opts.tools_dir)
    root = Path(os.environ.get("RUNFILES_DIR") or Path(__file__).absolute().parents[3])
    for attr in (
        *_NATIVE_RUNFILES,
        *(("llama_server",) if opts.reference_backend != "none" else ()),
    ):
        value = getattr(opts, attr)
        binary = (
            _reference_server_binary(opts)
            if attr == "llama_server"
            else shutil.which(value) if value else None
        )
        if (
            attr != "llama_server"
            and not value
            and attr in _NATIVE_RUNFILES
            and snapshot
        ):
            name = attr if attr == "reflect_parameters" else attr.replace("_", "-")
            binary = snapshot.resolve(name)
        elif not value and attr in _NATIVE_RUNFILES:
            path, external = _NATIVE_RUNFILES[attr]
            candidates = (
                root.glob(f"hrx*/{path}") if external else (root / "_main" / path,)
            )
            binary = next(
                (candidate for candidate in candidates if candidate.is_file()), None
            )
            binary = binary or shutil.which(
                attr if attr == "reflect_parameters" else attr.replace("_", "-")
            )
        require(binary, f"Set --{attr.replace('_','-')} to an executable")
        setattr(opts, attr, str(Path(binary).absolute()))


def _prompt(opts, model, rows):
    needed = max(row.prompt for row in rows)
    if opts.prompt_ids is not None:
        ids = json.loads(opts.prompt_ids.read_text())
    elif model is not None:
        ids = model["raw_prompt_ids_2048"] + model["raw_prompt_ids_continuation"]
    else:
        ids = [1] * needed
    require(
        isinstance(ids, list)
        and len(ids) >= needed
        and all(type(i) is int and 0 <= i < 2**31 for i in ids),
        "Invalid or insufficient raw prompt IDs",
    )
    return ids


def _run_model(opts, model, rows, cache, scratch):
    name = model["id"] if model else opts.gguf.stem
    context = opts.context_capacity or (model["default_capacity"] if model else 4096)
    common = dict(
        schema_version=1,
        model=name,
        platform=opts.platform,
        target=opts.target,
        device=opts.device,
        context=context,
        prefill_capacity=opts.prefill_capacity,
        reference_backend=opts.reference_backend,
        **(
            {"check_amdgpu_resets": True}
            if getattr(opts, "check_amdgpu_resets", False)
            else {}
        ),
        **(
            {"reference_batch_size": opts.reference_batch_size}
            if opts.reference_batch_size is not None
            else {}
        ),
    )
    active = [r for r in rows if r.position + r.count <= context]
    records = {
        r.name: {
            **common,
            "workload": r.name,
            "gap": "Workload exceeds selected context capacity",
        }
        for r in rows
        if r not in active
    }
    if not active:
        return [records[row.name] for row in rows]
    try:
        gguf = (
            opts.gguf.resolve(strict=True)
            if model is None
            else packs.local_checkpoint(model, cache)
        )
        if gguf is None and opts.fetch:
            gguf = packs.fetch_checkpoint(model, cache)
        require(
            gguf is not None and gguf.is_file(),
            f"Missing checkpoint {name}; supply --model-dir or --fetch",
        )
        ids = _prompt(opts, model, active)
        with gguf.open("rb") as stream:
            common["gguf_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        with tempfile.TemporaryDirectory(prefix="loom-model-", dir=scratch) as stage:
            directory = Path(stage)
            cache_entries, cached = {}, {}
            flags_by_row = {
                row.name: _reference_cache_flags(
                    opts,
                    row,
                    context,
                    common["gguf_sha256"],
                    _json_digest(ids[: row.prompt]),
                )
                for row in active
            }
            if (
                opts.reference_cache_dir is not None
                and opts.reference_backend != "none"
                and not opts.reference_telemetry
            ):
                with Path(opts.llama_server).open("rb") as stream:
                    binary_digest = hashlib.file_digest(stream, "sha256").hexdigest()
                cache_dir = opts.reference_cache_dir.expanduser()
                for row in active:
                    request = _reference_request(row, ids)
                    identity = _reference_cache_identity(
                        opts,
                        row,
                        context,
                        common["gguf_sha256"],
                        binary_digest,
                        request,
                        flags_by_row[row.name],
                    )
                    key = _json_digest(identity, sort_keys=True)
                    path = cache_dir / f"{key}.json"
                    cache_entries[row.name] = (path, identity, request)
                    if not opts.refresh_reference_cache:
                        windows = _load_reference_cache(path, identity, row, request)
                        if windows is not None:
                            cached[row.name] = windows

            live = [row for row in active if row.name not in cached]
            previous = _reference_bookend(
                opts,
                gguf,
                ids,
                live,
                context,
                directory / "reference-before.log",
                flags_by_row,
            )
            native = NativeModel(opts, gguf, directory, context)
            require(
                all(
                    i < native.layout["vocabulary"]
                    for i in ids[: max(r.prompt for r in active)]
                ),
                "Prompt token exceeds exported vocabulary",
            )
            scores = {}
            device_lost = False
            for row in active:
                if device_lost:
                    records[row.name] = {
                        **common,
                        "workload": row.name,
                        "gap": "A preceding native workload lost the Vulkan device",
                    }
                    continue
                try:
                    scores[row.name] = native.score(row, ids)
                except (ValueError, OSError, subprocess.SubprocessError) as error:
                    detail = str(error)
                    device_lost = "VK_ERROR_DEVICE_LOST" in detail
                    if device_lost and not row.decode and opts.prefill_capacity > 1:
                        detail = (
                            "Vulkan device lost during prefill. To split the prompt, "
                            "use --chunk-prefill and a smaller --prefill-capacity. "
                            + detail
                        )
                    records[row.name] = {
                        **common,
                        "workload": row.name,
                        "error": detail,
                    }
            live_scores = tuple(row for row in live if row.name in scores)
            after = _reference_bookend(
                opts,
                gguf,
                ids,
                live_scores,
                context,
                directory / "reference-after.log",
                flags_by_row,
            )
            for row in active:
                if row.name in scores:
                    prompt = ids[: row.prompt]
                    windows = cached.get(row.name)
                    reused = windows is not None
                    if not reused:
                        windows = [previous[row.name], after[row.name]]
                    metadata = {}
                    if row.name in cache_entries:
                        path, identity, request = cache_entries[row.name]
                        metadata = dict(
                            reference_cached=reused, reference_cache_key=path.stem
                        )
                        if not reused:
                            _store_reference_cache(
                                path, identity, row, request, windows
                            )
                    records[row.name] = {
                        **common,
                        "prompt_sha256": _json_digest(prompt),
                        "raw_prompt_ids": prompt,
                        **summarize_row(row, scores[row.name], windows),
                        **metadata,
                    }
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        for row in active:
            records.setdefault(
                row.name, {**common, "workload": row.name, "error": str(error)}
            )
    return [records[row.name] for row in rows]


def main(argv=None):
    cli = parser()
    opts = cli.parse_args(argv)
    try:
        catalog = packs.load(opts.manifest)
        if opts.list_packs or opts.list_architectures:
            if opts.list_packs:
                for pack in packs.PACKS:
                    selected = [m for m in catalog["models"] if m["pack"] == pack]
                    print(
                        f'{pack} ({sum(m["approx_bytes"] for m in selected)/1e9:.2f} GB): '
                        + ", ".join(m["id"] for m in selected)
                    )
            if opts.list_architectures:
                for item in catalog["architectures"]:
                    print(
                        f'{item["id"]} · {item["gguf_architecture"]} · {item["layer_count"]} layers'
                    )
            return 0
        selected = (
            [None]
            if opts.gguf
            else [
                m
                for m in catalog["models"]
                if m["id"] == opts.model
                or not opts.model
                and m["pack"] == (opts.pack or "starter")
            ]
        )
        require(selected, f"Unknown model or empty pack: {opts.model or opts.pack}")
        require(not opts.prompt_ids or opts.gguf, "--prompt-ids requires --gguf")
        require(
            opts.prefill_capacity > 0
            and opts.prefill_capacity <= 512
            and opts.execution_units > 0
            and (
                opts.context_capacity is None
                or opts.context_capacity > 0
                and opts.context_capacity % 64 == 0
            ),
            "Expected context in multiples of 64, prefill capacity 1–512 and positive execution units",
        )
        require(
            opts.device_memory_gib is None
            or math.isfinite(opts.device_memory_gib)
            and opts.device_memory_gib > 0,
            "Invalid device memory budget",
        )
        if opts.platform is None:
            opts.platform = (
                "spirv"
                if (opts.device or "").split(":")[0] == "vulkan"
                else "amdgpu:gfx1151"
            )
        spirv = opts.platform.split(":")[0] == "spirv"
        if opts.device is None:
            opts.device = "vulkan" if spirv else "amdgpu://0"
        opts.runtime_target = opts.target
        opts.target = opts.target or (SPIRV_OFFLINE_TARGET if spirv else opts.platform)
        require(
            spirv == (opts.device.split(":")[0] == "vulkan")
            and opts.target.split(":")[0] == opts.platform.split(":")[0],
            "Platform, compiler target, and runtime device must use the same backend",
        )
        require(
            TARGET.fullmatch(opts.platform)
            and TARGET.fullmatch(opts.target)
            and ("://" in opts.device or opts.device == "vulkan"),
            "Expected a compiler platform/target and a runtime device URI",
        )
        require(
            not opts.check_amdgpu_resets or (spirv and sys.platform == "linux"),
            "--check-amdgpu-resets requires Vulkan on Linux with kernel journal access",
        )
        opts.reference_backend = opts.reference_backend or (
            "vulkan" if opts.llama_server else "none"
        )
        require(
            opts.reference_batch_size is None or 0 < opts.reference_batch_size < 2**31,
            "--reference-batch-size must be a positive 32-bit count",
        )
        rows = workloads(
            opts.workloads, opts.prefill_capacity, chunk_prefill=opts.chunk_prefill
        )
        if opts.reference_telemetry:
            require(
                opts.reference_backend in {"rocm", "vulkan"}
                and any(not row.decode for row in rows),
                "--reference-telemetry requires a live GPU reference and a prefill workload",
            )
        scratch = (
            default_scratch()
            if opts.scratch_dir is None
            else disk_scratch(opts.scratch_dir, opts.unsafe_allow_tmpfs)
        )
        cache = packs.models_dir(opts.model_dir)
        if opts.dry_run:
            Snapshot.discover(opts.tools_dir)
            plan = []
            for model in selected:
                if model is None:
                    plan.append(dict(gguf=str(opts.gguf)))
                    continue
                url, destination = packs.download_plan(model, cache)
                found = packs.local_checkpoint(model, cache, verify_digest=False)
                plan.append(
                    dict(
                        id=model["id"],
                        context=opts.context_capacity or model["default_capacity"],
                        gguf=str(found) if found else None,
                        fetch=(
                            dict(url=url, path=str(destination))
                            if opts.fetch and not found
                            else None
                        ),
                    )
                )
            print(
                json.dumps(
                    dict(
                        platform=opts.platform,
                        target=opts.target,
                        device=opts.device,
                        scratch=str(scratch),
                        workloads=[r.name for r in rows],
                        models=plan,
                    ),
                    indent=2,
                )
            )
            return 0
        require(opts.output_dir is not None, "--output-dir is required for live runs")
        _tools(opts)
        older = (
            []
            if opts.compare is None
            else [
                json.loads(x)
                for x in opts.compare.read_text().splitlines()
                if x.strip()
            ]
        )
        scratch.mkdir(parents=True, exist_ok=True)
        opts.output_dir.mkdir(parents=True, exist_ok=True)
        records = []
        with (opts.output_dir / "results.jsonl").open("x") as report:
            for model in selected:
                new = _run_model(opts, model, rows, cache, scratch)
                for row in new:
                    report.write(json.dumps(row, allow_nan=False) + "\n")
                report.flush()
                records.extend(new)
                (opts.output_dir / "summary.md").write_text(render(records, older))
        return int(
            any("error" in row for row in records)
            or not any("native" in row for row in records)
        )
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        cli.error(str(error))


def _terminate(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    raise SystemExit(main())
