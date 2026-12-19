# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Plan and run weight-free Loom hardware bring-up cases."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from tools.bench import packs
from tools.bench.bringup_fixtures import (
    MATRIX,
    codec,
    matrix,
    merge_fixture,
    mxfp4,
    packing,
    projection_group,
    rmsnorm,
    rope,
    scalar_silu,
)
from tools.bench.core_suite import (
    CORE_CASES,
    LOWBIT_CASES,
    LOWBIT_FORMATS,
    ROUTED_CASES,
    select_cases,
)
from tools.bench.exact_fixtures import generate_fixture, plan_fixture
from tools.bench.fixture_support import encoded_bytes
from tools.bench.gguf_hotspots import OpShape

CODECS = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    30: "BF16",
    39: "MXFP4",
    41: "Q1_0",
    **{tag: name for tag, name, _, _ in LOWBIT_FORMATS},
}
ROWS = (1, 4, 16, 512)
CONTEXTS = (512, 2048)
LAYERS = {
    "llama",
    "qwen3",
    "qwen35",
    "gemma3",
    "gemma4",
    "gpt-oss",
    "minicpm3",
    "deepseek2",
}
LIMIT = 2_000_000_000


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    phase: str
    scenario: str = ""
    benchmark: str = ""
    renderer: str = ""
    args: tuple = ()
    provider: str = ""
    configs: tuple = ()
    module_text: str = ""
    module_bc: str = ""
    flops: int = 0
    bytes_touched: int = 0
    reason: str = ""
    architecture: str = ""
    layer: int | None = None
    capacity: int = 0


def named(name, family, renderer, *, args=(), provider="", scenario=None, **kw):
    scenario = scenario or name
    return Case(
        name,
        family,
        kw.pop("phase", "primitive"),
        scenario,
        "bench_" + scenario,
        renderer,
        args,
        provider,
        **kw,
    )


def primitive_cases():
    core = next(c for c in CORE_CASES if c.name == "rmsnorm_rope_decode")
    yield replace(
        Case(core.name, "norm_rope", "primitive"),
        scenario=core.scenario,
        benchmark=core.benchmark,
        module_text=core.module_text,
        module_bc=core.module_bc,
        configs=core.configs,
    )
    yield named("silu", "elementwise", "silu")
    yield named("rmsnorm", "normalization", "rmsnorm")
    yield named("rope", "rotary", "rope")
    for name in ("f16", "q8_0", "q4_k", "q6_k"):
        yield named(
            "embedding_first_rmsnorm_" + name,
            "bookend",
            "bookend",
            scenario="portable_bookends." + name,
            module_text="//lib/platforms/portable/testing:bookend_vulkan_text",
            module_bc="//lib/platforms/portable/testing:bookend_vulkan_bc",
        )
    for vocab in (32003, 128257, 262144):
        yield named(
            f"greedy_argmax_v{vocab}",
            "bookend",
            "bookend",
            scenario=f"portable_bookends.argmax_v{vocab}",
            module_text="//lib/platforms/portable/testing:bookend_vulkan_text",
            module_bc="//lib/platforms/portable/testing:bookend_vulkan_bc",
        )
    yield named(
        "q8_1_pack",
        "packing",
        "packing",
        provider=MATRIX,
        scenario="prepare_canonical_c17_a17_k256_o0_dynamic",
    )
    for tag, name in CODECS.items():
        if tag == 39:
            yield named("codec_mxfp4", "codec", "mxfp4")
        else:
            yield named(
                "codec_" + name.lower(),
                "codec",
                "codec",
                args=(tag,),
                provider=MATRIX,
                scenario=f"codec{tag}_staging",
            )


def select_architectures(catalog, name):
    matches = [
        a
        for a in catalog["architectures"]
        if not name or name in (a["id"], a["gguf_architecture"])
    ]
    if not matches:
        raise ValueError(f"Unknown architecture or shape pack {name!r}")
    return matches


def phase(rows, context=None):
    if context is not None:
        return f"T{rows}_KV{context}"
    return f"T{rows}"


def codec_size(tag, dims):
    block_rows = 1
    for count in dims[1:]:
        block_rows *= count
    return encoded_bytes(tag, dims[0]) * block_rows


def shape_arrays(group, roles):
    return tuple(
        (tag, (*dims, *((1,) * (4 - len(dims)))), codec_size(tag, dims))
        for role in roles
        if (value := group["tensors"].get(role))
        for tag, dims in (value,)
    )


def exact_case(item, group, kind, dims, tensors=(), facts=(), context=None):
    rows = dims[0]
    arch = item["gguf_architecture"]
    tags = tuple(t[0] for t in tensors)
    codecs = tuple(CODECS.get(tag, f"tag{tag}") for tag in tags)
    op = OpShape(
        kind,
        phase(rows, context),
        dims,
        tags,
        codecs,
        arch,
        group["layers"][0],
        1,
        facts=facts,
    )
    key = f"{item['id']}_l{group['layers'][0]}_{kind}_{op.phase.lower()}"
    plan, reason = plan_fixture(op, generic_attention=True)
    if not plan:
        return Case(key, kind, op.phase, reason=reason, architecture=item["id"])
    if plan.bytes_touched >= LIMIT:
        return Case(
            key, kind, op.phase, reason="fixture exceeds 2 GB", architecture=item["id"]
        )
    return Case(
        key,
        kind,
        op.phase,
        plan.scenario,
        plan.benchmark,
        "exact",
        (plan,),
        plan.provider_target,
        plan.configs,
        flops=plan.flops,
        bytes_touched=plan.bytes_touched,
        architecture=item["id"],
        capacity=rows,
    )


def dense_cases(item, prefix, role, tag, width, columns):
    size = codec_size(tag, (width, columns))
    for rows in (1, 4, 8, 16, 512):
        name = f"{prefix}_dense_{role}_q{tag}_k{width}_n{columns}_t{rows}"
        if (
            tag not in CODECS
            or tag == 39
            or not size
            or size + rows * (width + columns) * 4 >= 2**30
        ):
            yield Case(
                name,
                "dense",
                phase(rows),
                reason="unmodeled or oversized dense storage",
                architecture=item["id"],
            )
        else:
            yield named(
                name,
                "dense",
                "matrix",
                args=(rows, width, columns, tag),
                provider=MATRIX,
                phase=phase(rows),
                flops=2 * rows * width * columns,
                scenario=name.replace("-", "_").replace(".", "_"),
                bytes_touched=size + 4 * rows * (width + columns),
                architecture=item["id"],
                capacity=rows,
            )


PORTABLE_PROJECTION_TAGS = frozenset((1, 2, 3, 6, 7, 8, 12, 13, 14, 30))


def projection_group_cases(item, group, prefix):
    for family, roles in (
        ("qkv", ("attn_q", "attn_k", "attn_v")),
        ("gate_up", ("ffn_gate", "ffn_up")),
        ("shared_gate_up", ("ffn_gate_shexp", "ffn_up_shexp")),
    ):
        tensors = [group["tensors"].get(role) for role in roles]
        if not all(t and len(t[1]) == 2 for t in tensors):
            continue
        tags = tuple(t[0] for t in tensors)
        columns = tuple(t[1][1] for t in tensors)
        width = tensors[0][1][0]
        if (
            any(t[1][0] != width for t in tensors)
            or columns[-2] != columns[-1]
            or (family == "qkv" and columns[0] < columns[1])
        ):
            continue
        sizes = [codec_size(tag, t[1]) for tag, t in zip(tags, tensors, strict=True)]
        for rows in ROWS:
            name = f"{prefix}_{family}_t{rows}"
            size = sum(sizes) + 4 * rows * (width + sum(columns))
            reason = ""
            if not all(sizes):
                reason = "projection group has unmodeled weight storage"
            elif size >= LIMIT:
                reason = "projection group exceeds fixture memory budget"
            yield named(
                name,
                family,
                "projection_group",
                args=(rows, width, columns, tags),
                provider=MATRIX if family == "qkv" else "//tools/bench:shared_provider",
                phase=phase(rows),
                bytes_touched=size,
                reason=reason,
                flops=2 * rows * width * sum(columns),
                architecture=item["id"],
                capacity=rows,
            )


def op_cases(architectures, *, include_mamba=False):
    for item in architectures:
        arch = item["gguf_architecture"]
        params = item["parameters"]
        embeddings = item["embedding_tensors"]
        head = embeddings.get("output.weight") or embeddings.get("token_embd.weight")
        if head is not None:
            tag, (width, vocab) = head
            if (tag, width, vocab) in (
                (14, 2560, 151936),
                (14, 1024, 248320),
                (8, 1152, 262144),
            ):
                shape = f"head_q{tag}_k{width}_v{vocab}"
                yield named(
                    f"{item['id']}_lm_{shape}_t1",
                    "lm_head",
                    "bookend",
                    scenario=f"{shape}.greedy_check",
                    module_text="//lib/platforms/portable/testing:wide_head_vulkan_text",
                    module_bc="//lib/platforms/portable/testing:wide_head_vulkan_bc",
                    phase="T1",
                    flops=2 * width * vocab,
                    bytes_touched=codec_size(tag, (width, vocab)),
                    architecture=item["id"],
                    capacity=1,
                )
        output = embeddings.get("output.weight", embeddings.get("token_embd.weight"))
        if output and len(output[1]) == 2:
            yield from dense_cases(item, item["id"], "lm_head", output[0], *output[1])
        for group in item["layer_profiles"]:
            index = group["layers"][0]
            hidden = item["embedding_length"]
            kind = group["kind"]
            k, v, qh, kvh = (
                group[key] for key in ("key_width", "value_width", "qh", "kvh")
            )
            prefix = f"{item['id']}_l{index}"
            seen = set()
            for role, (tag, dims) in group["tensors"].items():
                if len(dims) != 2 or not (
                    role.startswith(("attn_", "ffn_", "ssm_", "shortconv."))
                ):
                    continue
                if (
                    "norm" in role
                    or "bias" in role
                    or role in ("shortconv.conv", "ssm_conv1d")
                ):
                    continue
                if (tag, *dims) in seen:
                    continue
                seen.add((tag, *dims))
                yield from dense_cases(item, prefix, role, tag, *dims)
            yield from projection_group_cases(item, group, prefix)
            for rows in ROWS:
                if kind in ("attention", "mla"):
                    contexts = (
                        (*CONTEXTS, 8192) if kind == "mla" and rows == 1 else CONTEXTS
                    )
                    for context in contexts:
                        if kind == "mla" and arch in ("deepseek2", "minicpm3"):
                            rank = params["attention.kv_lora_rank"]
                            width = (
                                rank + params["rope.dimension_count"]
                                if arch == "minicpm3"
                                else params["attention.key_length"]
                            )
                            yield exact_case(
                                item,
                                group,
                                "mla",
                                (rows, context, qh, width, rank),
                                facts=(1 / math.sqrt(k),),
                                context=context,
                            )
                            if arch == "deepseek2":
                                continue
                        yield exact_case(
                            item,
                            group,
                            "attention",
                            (rows, context, k, v, qh, kvh, group["window"]),
                            facts=(
                                (
                                    max(
                                        g["kvh"] * g["key_width"]
                                        for g in item["layer_profiles"]
                                    )
                                    if arch == "gemma4"
                                    else 0
                                ),
                            ),
                            context=context,
                        )
                if kind == "gdn":
                    value_heads = params.get("ssm.time_step_rank", 0)
                    yield exact_case(
                        item,
                        group,
                        "gdn",
                        (rows, hidden, value_heads),
                        facts=tuple(
                            params.get(n, 0)
                            for n in (
                                "ssm.group_count",
                                "ssm.time_step_rank",
                                "ssm.inner_size",
                                "ssm.state_size",
                            )
                        )
                        + (0,),
                    )
                if kind == "shortconv":
                    tensors = shape_arrays(group, ("shortconv.conv",))
                    if not tensors:
                        tensors = shape_arrays(
                            group, ("shortconv.conv.weight", "shortconv.conv1d")
                        )
                    taps = tensors[0][1][0] if tensors else 0
                    yield exact_case(
                        item,
                        group,
                        "shortconv",
                        (rows, hidden, taps),
                        tensors,
                        facts=(0, *((dims, size) for _, dims, size in tensors)),
                    )
                if group["experts"]:
                    tensors = shape_arrays(
                        group, ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
                    )
                    bias = shape_arrays(
                        group,
                        (
                            "ffn_gate_exps.bias",
                            "ffn_up_exps.bias",
                            "ffn_down_exps.bias",
                        ),
                    )
                    if arch == "gpt-oss" and not bias:
                        # GPT-OSS binds F32 per-expert biases for all three legs.
                        bias = tuple(
                            (0, (dims[1], dims[2], 1, 1), 4 * dims[1] * dims[2])
                            for _, dims, _ in tensors
                        )
                    yield exact_case(
                        item,
                        group,
                        "moe",
                        (rows, hidden, group["ffn_width"], group["experts"]),
                        tensors,
                        facts=(
                            group["top_k"],
                            params.get("expert_group_count", 0),
                            params.get("expert_group_used_count", 0),
                            tuple((dims, tag) for tag, dims, _ in bias),
                            tuple((dims, size) for _, dims, size in tensors),
                        ),
                    )

    # Use one catalog-derived, block-aligned FFN shape for comparison
    # across the complete dense codec inventory, including absent pack codecs.
    for item in architectures:
        anchor = next(
            (
                (g["layers"][0], *g["tensors"]["ffn_gate"][1])
                for g in item["layer_profiles"]
                if "ffn_gate" in g["tensors"]
                and len(g["tensors"]["ffn_gate"][1]) == 2
                and g["tensors"]["ffn_gate"][1][0] % 32 == 0
            ),
            None,
        )
        if anchor is not None:
            index, width, columns = anchor
            for tag in CODECS:
                if tag != 39:  # MXFP4 is covered by the packed routed-expert path.
                    yield from dense_cases(
                        item, f"{item['id']}_l{index}", "codec", tag, width, columns
                    )
            break
    if include_mamba:
        # The checked-in checkpoint packs contain no Mamba2 architecture.
        # Reuse the existing Nemotron-H scan fixture ABI at a bounded geometry.
        pack = {"id": "synthetic-mamba2", "gguf_architecture": "nemotron_h_moe"}
        for rows in ROWS:
            yield exact_case(
                pack, {"layers": [0]}, "mamba2", (rows, 4, 16, 1024, 64, 4), facts=(0,)
            )


def binding_groups(path):
    groups = {}
    for match in re.finditer(
        r"BindingGroup (\w+) = \{(.*?)\};", path.read_text(), re.S
    ):
        flags = tuple(
            (name, int(cap or 0))
            for name, cap in re.findall(r'\{"([^"]+)"(?:,\s*(\d+))?\}', match[2])
        )
        if flags:
            groups[match[1]] = flags
    return groups


def binding_variants(groups, names, configs, capacity):
    flags = {key: cap for value in groups.values() for key, cap in value}
    current = dict(config.split("=", 1) for config in configs)
    for name in names:
        entries = groups.get(name, ((name, flags[name]),) if name in flags else ())
        if not entries:
            raise ValueError(f"Unknown early binding group or flag {name!r}")
        keys = tuple(key for key, cap in entries if cap in (0, capacity))
        if not keys:
            continue
        arms = tuple(
            tuple(
                f"{key}={value}"
                for key, value in sorted((current | dict.fromkeys(keys, arm)).items())
            )
            for arm in ("0", "1")
        )
        yield name, keys, arms


def operation_group(name):
    for label, pattern in (
        (
            "norm/staging",
            r"norm|prepare|pack|quantize|rotary|rope|publish|convert|snapshot",
        ),
        ("recurrent", r"gdn|mamba|shortconv|recur|ssm"),
        ("ffn/moe", r"expert|swiglu|gate_up|routing|router|ffn"),
        ("attention", r"attention|attend|flash|softmax"),
        ("projection", r"projection|linear|gemm|qkv|matrix"),
        ("elementwise", r"silu"),
    ):
        if re.search(pattern, name, re.I):
            return label
    return "other"


def profile_rows(events):
    return [
        dict(
            kernel=row["function_name"],
            category=operation_group(row["function_name"]),
            **row.get("timing", {}),
        )
        for event in events
        if event.get("row") == "profile_replay"
        for row in event.get("profile_replay", {}).get("summary", {}).get("rows", [])
        if row.get("type") == "dispatch_function"
        and row.get("function_name")
        and not row["function_name"].startswith(("fixture.", "check."))
    ]


def full_profile(events, profiler, directory):
    summary = next(
        (
            event["profile_replay"]["summary"]
            for event in events
            if event.get("row") == "profile_replay"
        ),
        {},
    )
    rows = profile_rows(events)
    dropped = summary.get("dropped_record_count")
    if profiler:
        artifacts = tuple(directory.glob("*.irpf"))
        if len(artifacts) != 1:
            return dict(
                dispatch_profile=rows,
                profile_state="raw_profile_missing",
                profile_dropped_records=dropped,
            )
        output = subprocess.run(
            [
                str(profiler),
                "dispatch",
                "--format=jsonl",
                "--dispatch_events",
                str(artifacts[0]),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        rows = [
            dict(
                kernel=row["key"],
                category=operation_group(row["key"]),
                total_ns=(
                    row["duration_ns"]
                    if row["valid"] and row["duration_scale_available"]
                    else None
                ),
                dispatch_count=1,
                command_index=row["command_index"],
                event_id=row["event_id"],
                grid=row["workgroup_count"],
                valid=row["valid"],
            )
            for line in output.stdout.splitlines()
            if line.strip()
            and (row := json.loads(line)).get("type") == "dispatch_event"
        ]
    totals = {}
    for row in rows:
        if row.get("total_ns") is not None:
            category = row["category"]
            totals[category] = totals.get(category, 0) + row["total_ns"]
    state = (
        "dropped_records"
        if dropped
        else (
            "unavailable"
            if not rows
            else (
                "truncated_summary"
                if not profiler and summary.get("truncated_row_count")
                else "captured"
            )
        )
    )
    return dict(
        dispatch_profile=rows,
        operation_total_ns=totals,
        profile_state=state,
        profile_dropped_records=dropped,
    )


def layer_cases(architectures):
    from tools.bench.bringup_layer import layer_inputs, tensor_layout

    for item in architectures:
        if item["gguf_architecture"] not in LAYERS:
            continue
        group = item["layer_profiles"][0]
        if item["gguf_architecture"] == "deepseek2":
            # Native admission requires a routed block in an MoE package.
            group = next((g for g in item["layer_profiles"] if g["experts"]), group)
        try:
            _, tensors = layer_inputs(item, group)
            _, size = tensor_layout(tensors)
            reason = ""
        except ValueError as error:
            size, reason = 0, str(error)
        for stage, rows in (("prefill", 512), ("decode", 1)):
            yield Case(
                f"{item['id']}_l{group['layers'][0]}_{stage}_t{rows}",
                "layer",
                stage,
                "model_bench.scenario",
                "model_bench.full",
                "layer",
                (item, group),
                bytes_touched=size,
                reason=reason,
                architecture=item["id"],
                layer=group["layers"][0],
            )


def kda_cases():
    for c in ROUTED_CASES:
        if c.name.startswith("kda_split_"):
            yield Case(
                c.name,
                "kda",
                c.phase,
                c.scenario,
                c.benchmark,
                module_text=c.module_text,
                module_bc=c.module_bc,
                flops=c.flops,
                bytes_touched=c.bytes_touched,
                capacity=c.rows,
                architecture="synthetic-kda",
            )


def model_command(args, root, platform, runtime, target):
    model_args = list(args.model_args)
    if model_args and model_args[0] == "--":
        model_args.pop(0)
    tool = (
        [str(args.model_bench)]
        if args.model_bench
        else [
            sys.executable,
            str(root / "tools/bench/model_bench.py"),
        ]
    )
    if args.manifest:
        tool.append(f"--manifest={args.manifest}")
    if args.tools_dir:
        tool.append(f"--tools-dir={args.tools_dir}")
    if args.arch:
        catalog = packs.load(args.manifest or packs.MANIFEST)
        variants = {a["id"] for a in select_architectures(catalog, args.arch)}
        models = [m["id"] for m in catalog["models"] if m["architecture"] in variants]
        if len(models) != 1:
            raise ValueError(
                "--arch needs one catalog model in Tier 4; use -- --model ID"
            )
        tool.append("--model=" + models[0])
    if args.list:
        return tool + ["--list-packs", "--list-architectures"]
    if args.dry_run:
        if "--fetch" in model_args:
            model_args.remove("--fetch")
        tool.append("--dry-run")
    tool.extend(
        (
            "--platform=" + platform,
            "--device=" + ("amdgpu://0" if runtime == "amdgpu" else runtime),
        )
    )
    if target:
        tool.append("--target=" + target)
    for flag in ("loom-benchmark", "loom-test"):
        if value := getattr(args, flag.replace("-", "_")):
            tool.extend((f"--{flag}", str(value)))
    return tool + model_args


def plan(args):
    if args.tier == "primitives":
        cases = primitive_cases()
    elif args.tier in ("ops", "layer"):
        architectures = select_architectures(
            packs.load(args.manifest or packs.MANIFEST), args.arch
        )
        cases = (
            (
                *op_cases(architectures, include_mamba=not args.arch),
                *(() if args.arch else kda_cases()),
                *(
                    named(
                        f"lowbit_{c.codec.lower()}_decode",
                        "projection",
                        "lowbit_decode",
                        scenario=c.scenario,
                        phase="T1",
                        module_text=c.module_text,
                        module_bc=c.module_bc,
                        flops=c.flops,
                        bytes_touched=c.bytes_touched,
                        architecture=(
                            "bonsai-1.7b-q1-0"
                            if c.codec == "Q1_0"
                            else "synthetic-lowbit"
                        ),
                        capacity=1,
                    )
                    for c in LOWBIT_CASES
                    if not args.arch
                    or (args.arch == "bonsai-1.7b-q1-0" and c.codec == "Q1_0")
                ),
            )
            if args.tier == "ops"
            else layer_cases(architectures)
        )
    else:
        cases = (
            Case(
                c.name,
                c.family,
                c.phase,
                c.scenario,
                c.benchmark,
                configs=c.configs,
                module_text=c.module_text,
                module_bc=c.module_bc,
                flops=c.flops,
                bytes_touched=c.bytes_touched,
                capacity=c.rows,
            )
            for c in select_cases(suite=args.suite)
        )
    matches = tuple(c for c in cases if args.filter in c.name)
    exact = tuple(c for c in matches if args.filter == c.name)
    return exact or matches


def provider_overrides(values):
    providers = {}
    for word in values:
        family, separator, path = word.partition("=")
        if not separator or not family or not path or family in providers:
            raise ValueError("Expected one --provider=OPERATION=FILE per operation")
        providers[family] = Path(path).resolve()
    return providers


PORTABLE_MATRIX_INPUTS = (
    "//lib/kernels/elementwise:swiglu_launches.loom",
    "//lib/kernels/elementwise:swiglu_row.loom",
    "//lib/programs/projection:matrix",
    "//lib/programs/projection:packed",
    "//lib/programs/projection:prepared_rows",
)


def portable_matrix_inputs(platform):
    if platform == "amdgpu:gfx1201":
        return (
            "//lib/platforms/amdgpu/gfx12:targets_gfx1201",
            "//lib/platforms/amdgpu/gfx12:wmma_abi",
            *PORTABLE_MATRIX_INPUTS,
        )
    return ("//lib/platforms/spirv:targets", *PORTABLE_MATRIX_INPUTS)


GFX11_BACKENDS = frozenset(("amdgpu:gfx1151", "amdgpu:gfx1100", "amdgpu:gfx11-generic"))


def portable_backend(platform):
    return platform.split(":")[0] == "spirv" or platform == "amdgpu:gfx1201"


def portable_product(name, platform):
    suffix = "_gfx12" if platform == "amdgpu:gfx1201" else ""
    return f"//tools/bench:portable_{name}_provider{suffix}"


def attention_route(case, platform):
    if case.family != "attention" or case.renderer != "exact":
        return None
    route, _ = case.args[0].descriptor["facts"]
    if not portable_backend(platform) and (
        platform not in GFX11_BACKENDS
        or not (route.startswith("portable") or route == "expanded_mla")
    ):
        return None
    if route in ("sink", "softplus", "portable_sigmoid"):
        return route
    return "portable_expanded" if route == "expanded_mla" else "portable"


def portable_projection_group(case, platform):
    return (
        portable_backend(platform)
        and case.renderer == "projection_group"
        and set(case.args[-1]) <= PORTABLE_PROJECTION_TAGS
    )


def portable_matrix(case, platform):
    return (
        portable_backend(platform)
        and case.renderer == "matrix"
        and (
            case.args[-1] == 0
            or case.args[-1] in PORTABLE_PROJECTION_TAGS
            or (
                case.args[0] >= 17
                and case.args[-1]
                in (10, 11, 16, 17, 18, 19, 20, 21, 22, 23, 29, 41, 42)
            )
        )
    )


def portable_recurrent(case, platform):
    return portable_backend(platform) and case.family in (
        "shortconv",
        "gdn",
        "mamba2",
        "kda",
    )


def portable_mla(case, platform):
    return (
        case.family == "mla"
        and case.renderer == "exact"
        and (portable_backend(platform) or platform in GFX11_BACKENDS)
    )


def portable_moe(case, platform):
    if not portable_backend(platform) or case.renderer != "exact":
        return False
    fixture = case.args[0]
    if fixture.operation.kind != "moe":
        return False
    route, top, tags, _ = fixture.descriptor["facts"]
    rows, hidden, width, experts = fixture.operation.dimensions
    return (
        route == "indexed"
        and 1 <= rows <= 512
        and top in (1, 4, 6, 8, 10)
        and (experts in (16, 288, 512) or 32 <= experts <= 256)
        and 256 <= hidden <= 8192
        and 256 <= width <= 8192
        and tags[0] == tags[1]
        and set(tags) <= {8, 12, 14}
        and hidden % 256 == width % 256 == 0
    )


def portable_mxfp4(case, platform):
    return (
        platform.split(":")[0] == "spirv"
        and case.renderer == "exact"
        and case.family == "moe"
        and case.args[0].descriptor["facts"][0] == "mxfp4"
    )


def select_provider(case, platform):
    if case.renderer == "lowbit_decode" and platform.split(":")[0] == "spirv":
        return replace(
            case,
            module_text="//lib/platforms/portable/testing:lowbit_vulkan_text",
            module_bc="//lib/platforms/portable/testing:lowbit_vulkan_bc",
        )
    if portable_mxfp4(case, platform):
        mode = "cooperative" if platform.endswith("+coop-experts") else "scalar"
        return replace(case, provider=f"//tools/bench:portable_mxfp4_{mode}_provider")
    if route := attention_route(case, platform):
        fixture = case.args[0]
        _, pitch = fixture.descriptor["facts"]
        fixture = replace(
            fixture, descriptor={**fixture.descriptor, "facts": (route, pitch)}
        )
        suffix = "_gfx11" if not portable_backend(platform) else ""
        return replace(
            case,
            provider=portable_product("attention", platform) + suffix,
            args=(fixture,),
            configs=(),
        )
    if portable_moe(case, platform):
        fixture = case.args[0]
        _, *facts = fixture.descriptor["facts"]
        fixture = replace(
            fixture, descriptor={**fixture.descriptor, "facts": ("bucketed", *facts)}
        )
        provider = "moe" if platform.endswith("+coop-experts") else "moe_scalar"
        return replace(
            case,
            provider=portable_product(provider, platform),
            args=(fixture,),
        )
    if portable_mla(case, platform):
        suffix = "_gfx11" if not portable_backend(platform) else ""
        return replace(
            case,
            provider=portable_product("mla_generic", platform) + suffix,
            configs=(),
        )
    if portable_matrix(case, platform) or portable_projection_group(case, platform):
        configs = (
            ("llm.platform.projection.opaque_mma=1",)
            if platform == "amdgpu:gfx1201"
            else case.configs
        )
        return replace(case, provider="//lib/platforms/portable:dense", configs=configs)
    if case.renderer == "exact" and case.args[0].mode == "gdn_bf16":
        suffix = "_gfx11" if not portable_backend(platform) else ""
        return replace(case, provider=portable_product("recurrent", platform) + suffix)
    if portable_recurrent(case, platform):
        if case.family == "kda":
            suffix = "_gfx12" if platform == "amdgpu:gfx1201" else ""
            return replace(
                case,
                module_text=f"//tools/bench:portable_kda_text{suffix}",
                module_bc=f"//tools/bench:portable_kda_bc{suffix}",
            )
        return replace(case, provider=portable_product("recurrent", platform))
    return case


def check_platform(case, platform):
    if (
        platform in GFX11_BACKENDS
        or case.provider
        and platform.startswith("spirv")
        and case.renderer == "codec"
    ):
        return ""
    if (
        attention_route(case, platform)
        or portable_matrix(case, platform)
        or portable_recurrent(case, platform)
        or portable_mla(case, platform)
        or portable_moe(case, platform)
        or portable_mxfp4(case, platform)
    ):
        return ""
    if case.renderer in ("bookend", "lowbit_decode"):
        return "" if platform.split(":")[0] == "spirv" else "SPIR-V fixture"
    if portable_projection_group(case, platform):
        return ""
    if case.renderer in ("silu", "mxfp4", "rmsnorm", "rope"):
        return ""
    if case.renderer == "layer":
        architecture, layer = case.args
        family = architecture["gguf_architecture"]
        if family == "llama" or (
            family in ("gemma3", "qwen3")
            and all(
                tag in (0, 1, 6, 8, 12, 13, 14, 30)
                for tag, _ in layer["tensors"].values()
            )
        ):
            return ""
    if case.renderer == "matrix":
        codec = CODECS.get(case.args[-1], f"tag{case.args[-1]}")
        return f"{platform} has no matrix provider for GGML {codec}"
    if case.family == "moe" and case.renderer == "exact":
        codec = "/".join(case.args[0].operation.codecs)
        return f"{platform} has no routed expert provider for {codec} at this geometry"
    if case.renderer == "projection_group":
        codecs = "/".join(CODECS[tag] for tag in case.args[-1])
        return f"{platform} has no projection group provider for {codecs}"
    return f"{platform} has no benchmark provider for {case.family}"


def run(args, root, resolver, platform, runtime, target, peaks):
    from tools.bench import loom_bench as bench
    from tools.bench.bringup_layer import prepare_layer, qwen_layer_products
    from tools.bench.model_bench import default_scratch, disk_scratch

    if args.tier == "model":
        command = model_command(args, root, platform, runtime, target)
        if args.run_under and not (args.list or args.dry_run):
            command.insert(0, str(args.run_under))
        return subprocess.run(
            command, cwd=root, env=bench.native_environment(args.run_under)
        ).returncode

    cases = plan(args)
    if not cases:
        raise ValueError("No benchmark cases matched the selection")
    providers = provider_overrides(args.provider)
    cases = tuple(
        (
            c
            if c.provider and c.family in providers
            else select_provider(
                replace(c, reason=c.reason or check_platform(c, platform)), platform
            )
        )
        for c in cases
    )
    groups = (
        binding_groups(root / "lib/loom_port/platforms.cc")
        if args.sweep_bindings
        else None
    )
    if groups is not None:
        tuple(binding_variants(groups, args.sweep_bindings, (), 512))

    reports = []
    for case in cases:
        row = {
            "case": case.name,
            "tier": args.tier or "core",
            "phase": case.phase,
            "operation": case.family,
            "architecture": case.architecture,
            "layer": case.layer,
            "platform": platform,
            "device": runtime,
            "target": target,
            "download_bytes": 0,
            "size_estimate_bytes": case.bytes_touched,
        }
        if case.reason:
            row.update(
                status="unsupported",
                reason=case.reason,
                reason_code=(
                    "memory_budget"
                    if "budget" in case.reason or "exceeds" in case.reason
                    else (
                        "provider_unavailable"
                        if case.renderer
                        else "fixture_unavailable"
                    )
                ),
            )
        else:
            row.update(status="planned", scenario=case.scenario)
            if case.provider:
                row["provider"] = case.provider
        reports.append(row)

    if args.list or args.dry_run:
        for case, row in zip(cases, reports, strict=True):
            details = row.get("reason", case.scenario)
            if not args.list:
                if case.renderer in ("matrix", "projection_group"):
                    row["shape"] = case.args
                elif case.renderer == "exact":
                    row["shape"] = case.args[0].operation.dimensions
                if groups is not None:
                    row["binding_variants"] = list(
                        variants(case, args, groups, platform)
                    )
                print(json.dumps(row))
            else:
                print(f"{case.name}\t{details}")
        bench._write_jsonl_rows(args.jsonl, reports)
        return 0

    active = [c for c in cases if not c.reason]
    if not active:
        for row in reports:
            print(json.dumps(row))
        bench._write_jsonl_rows(args.jsonl, reports)
        return 1

    labels = {c.provider for c in active if c.provider and c.family not in providers}
    if any(
        portable_matrix(c, platform) or portable_projection_group(c, platform)
        for c in active
    ):
        labels.update(portable_matrix_inputs(platform))
    labels |= {c.module_text for c in active if c.module_text}
    if args.check:
        labels |= {c.module_bc for c in active if c.module_bc}
    linker_label = bench.tool_target("loom-link")
    layer_tools = {}
    if any(c.renderer for c in active):
        labels.add(linker_label)
    if any(c.renderer == "layer" for c in active):
        layer_tools = {
            "loom_port": "//tools/loom-port:loom-port",
            "reflect_parameters": "//lib/loom_port:reflect_parameters",
        }
        labels.update(layer_tools.values())
    qwen_labels = (
        qwen_layer_products(platform)
        if any(
            c.renderer == "layer" and c.args[0]["gguf_architecture"] == "qwen35"
            for c in active
        )
        else ()
    )
    labels.update(qwen_labels)
    if not args.loom_benchmark:
        labels.add(bench.tool_target("loom-benchmark"))
    if args.check and not args.loom_test:
        labels.add(bench.tool_target("loom-test"))
    if labels:
        resolver.build(labels)
    runner = args.loom_benchmark or resolver.resolve(
        bench.tool_target("loom-benchmark")
    )
    profiler = args.iree_profile
    tester = None
    if args.check:
        tester = args.loom_test or resolver.resolve(bench.tool_target("loom-test"))
    linker = resolver.resolve(linker_label) if linker_label in labels else None
    resolved_tools = {k: resolver.resolve(label) for k, label in layer_tools.items()}
    resolved_tools["loom_link"] = linker
    qwen_products = tuple(resolver.resolve(label) for label in qwen_labels)
    early_flags = ()
    if qwen_products:
        selections = binding_groups(root / "lib/loom_port/platforms.cc")
        if platform != "amdgpu:gfx1151":
            selections = {"generic": selections["kGfx11Attention"]}
        early_flags = tuple(
            f"{key}=1"
            for rules in selections.values()
            for key, cap in rules
            if cap in (0, 512)
        )
    build_root = (
        disk_scratch(args.fixture_dir) if args.fixture_dir else default_scratch()
    )
    build_root.mkdir(parents=True, exist_ok=True)
    results = [r for r in reports if r["status"] == "unsupported"]

    for case, row in zip(cases, reports, strict=True):
        if case.reason:
            continue
        with tempfile.TemporaryDirectory(
            prefix="loom-bringup-", dir=build_root
        ) as path:
            directory = Path(path)
            try:
                modules, size = materialize(
                    case,
                    root,
                    directory,
                    resolver,
                    linker,
                    args.check,
                    prepare_layer,
                    resolved_tools,
                    platform,
                    runtime,
                    target,
                    providers,
                    qwen_products,
                    early_flags,
                )
                measured = run_case(
                    case,
                    row,
                    modules,
                    size,
                    args,
                    runner,
                    tester,
                    runtime,
                    target,
                    platform,
                    peaks,
                    groups,
                    profiler if case.renderer == "layer" else None,
                    directory,
                )
                results.extend(measured)
            except (
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
                OSError,
            ) as error:
                results.append(dict(row, status="error", reason=str(error)))

    if groups is None:
        for row in results:
            print(json.dumps(row))
    else:
        print("| Case | Cache | Binding | Off p50 (µs) | On p50 (µs) | Off/on |")
        print("| --- | --- | --- | ---: | ---: | ---: |")
        for row in results:
            if row["status"] == "measured":
                print(
                    f"| {row['case']} | {row['cache_mode']} | {row['binding']} | "
                    f"{row['comparison']['baseline_p50_us']:.3f} | {row['p50_us']:.3f} | "
                    f"{row['ratio']:.3f}× |"
                )
            else:
                print(
                    f"| {row['case']} | — | {row['status']} | — | — | {row['reason']} |"
                )
    bench._write_jsonl_rows(args.jsonl, results)
    return int(
        not any(row["status"] == "measured" for row in results)
        or any(row["status"] == "error" for row in results)
    )


def materialize(
    case,
    root,
    directory,
    resolver,
    linker,
    check,
    prepare_layer,
    tools,
    platform,
    runtime,
    target,
    providers,
    qwen_products,
    early_flags,
):
    if case.module_text:
        paths = [resolver.resolve(case.module_text)]
        if check:
            paths.append(resolver.resolve(case.module_bc))
        return paths, 0
    if case.renderer == "layer":
        products = prepare_layer(
            root,
            directory,
            *case.args,
            (case.phase,),
            tools,
            platform,
            runtime,
            target,
            qwen_products=qwen_products,
            early_flags=early_flags,
        )
        module, size = products[case.phase]
        return [module], size
    provider = providers.get(case.family)
    if provider is None and case.provider:
        provider = resolver.resolve(case.provider)
    if case.renderer == "exact":
        modules = generate_fixture(
            root, case.args[0], directory, sys.executable, linker, provider
        )
        return modules if check else modules[:1], 0
    if case.renderer == "matrix":
        source = matrix(root, case.scenario, *case.args)
    elif case.renderer == "projection_group":
        source = projection_group(root, case.scenario, *case.args)
    elif case.renderer == "codec":
        source = codec(root, *case.args)
    elif case.renderer == "packing":
        source = packing(root)
    elif case.renderer == "mxfp4":
        source = mxfp4(root, case.scenario)
        provider = root / "lib/kernels/experts/mxfp4.loom"
    elif case.renderer == "rmsnorm":
        source = rmsnorm(root)
        provider = root / "lib/kernels/normalization/rmsnorm_row.loom"
    elif case.renderer == "rope":
        source = rope(root)
        provider = root / "lib/kernels/attention/rotary.loom"
    elif case.renderer == "silu":
        source = scalar_silu(root, case.scenario)
    else:
        raise ValueError(f"Unknown benchmark fixture {case.renderer}")
    inputs = (provider,) if provider else ()
    if portable_matrix(case, platform) or portable_projection_group(case, platform):
        inputs += tuple(
            resolver.resolve(label) for label in portable_matrix_inputs(platform)
        )
    return merge_fixture(linker, source, directory, inputs, bytecode=check), 0


def variants(case, args, groups, platform):
    configs = case.configs if platform in ("amdgpu:gfx1151", "amdgpu:gfx1201") else ()
    return binding_variants(groups, args.sweep_bindings, configs, case.capacity)


def run_case(
    case,
    row,
    modules,
    size,
    args,
    runner,
    tester,
    runtime,
    target,
    platform,
    peaks,
    groups,
    profiler,
    directory,
):
    from tools.bench import loom_bench as bench

    configs = case.configs if platform in ("amdgpu:gfx1151", "amdgpu:gfx1201") else ()
    variants_ = (
        list(variants(case, args, groups, platform)) if groups is not None else []
    )
    if groups is not None and not variants_:
        return [
            dict(
                row, status="unsupported", reason="binding is inactive at this capacity"
            )
        ]
    if tester:
        for module in modules:
            for config in (
                [configs]
                if not variants_
                else [cfg for _, _, arms in variants_ for cfg in arms]
            ):
                bench.run_check(
                    tester, module, case, runtime, target, config, args.run_under
                )
    results = []

    def measure(mode, bindings):
        profile_dir = directory / (mode + "-profile") if profiler else None
        if profile_dir:
            profile_dir.mkdir()

        return bench.run_benchmark(
            runner,
            modules[0],
            case,
            mode,
            runtime,
            target,
            configs=bindings,
            run_under=args.run_under,
            iterations=args.iterations,
            profile_dir=profile_dir,
            profile=groups is None,
        )

    for mode in bench.cache_modes(args.cache_mode):
        if groups is None:
            events = measure(mode, configs)
            p50, p90 = bench.measurement(events)
            results.append(
                dict(
                    row,
                    status="measured",
                    cache_mode=mode,
                    synthetic_gguf_bytes=size,
                    kernel=bench.selected_kernel(events),
                    **full_profile(events, profiler, directory / (mode + "-profile")),
                    **bench.timing_fields(case, p50, p90, peaks),
                )
            )
        else:
            for binding, keys, arms in variants_:
                schedule = "ABABA"
                events = [measure(mode, arms[arm == "B"]) for arm in schedule]
                score = bench.result_for(case, mode, events, peaks, schedule)
                results.append(
                    dict(
                        row,
                        **{
                            **asdict(score),
                            "status": "measured",
                            "binding": binding,
                            "changed_flags": keys,
                            "baseline_bindings": arms[0],
                            "candidate_bindings": arms[1],
                            "synthetic_gguf_bytes": size,
                        },
                    )
                )
    return results
