# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact model-shaped fixture plans built from maintained production subjects."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess

from tools.bench.exact_subjects import render
from tools.bench.fixture_support import encoded_bytes
from tools.bench.gguf_hotspots import OpShape, supported_fixture

QKV_PROVIDER = "//lib/programs/projection/testing/matrix:exact_qkv_provider_text"
FFN_PROVIDER = "//lib/programs/ffn/testing:exact_ffn_provider_text"

GFX1151_PROJECTION_CONFIGS = (
    "llm.platform.projection.block32_pair_decode=1",
    "llm.platform.projection.checked_gated_prefill=1",
    "llm.platform.projection.decode_rows_enabled=1",
    "llm.platform.projection.donor_q4_prefill_shapes=1",
    "llm.platform.projection.m128_block32_prefill=1",
    "llm.platform.projection.m256=1",
    "llm.platform.projection.split_q8_t4=1",
    "llm.platform.projection.split_q8_t8=1",
)


@dataclass(frozen=True)
class ExactFixture:
    operation: OpShape
    case_id: str
    mode: str
    provider_target: str
    scenario: str
    benchmark: str
    descriptor: dict
    flops: int
    bytes_touched: int
    configs: tuple[str, ...] = ()

    @property
    def name(self):
        return self.case_id


def _case_id(op):
    digest = hashlib.sha256(op.key.encode()).hexdigest()[:12]
    return f"model_{op.kind}_{op.phase.lower()}_{digest}"


def plan_subject(op, *, generic_attention=False):
    mode, dims = op.kind, op.dimensions
    plan_facts = ()
    configs = ()
    flops = traffic = 0
    provider = mode
    if mode == "attention":
        rows, context, head, value, qh, kh, window = dims
        expanded = (
            generic_attention
            and op.architecture == "minicpm3"
            and (0 < value < 128 and 0 < head < 128 and qh == kh and not window)
        )
        if (
            not 1 <= rows <= min(context, 512)
            or context > 262144
            or not 1 <= kh <= qh <= 128
            or qh % kh
            or (head != value and not expanded)
        ):
            return None, "invalid prepared attention shape"
        pitch = op.facts[0] if op.facts else 0
        if expanded:
            route = "expanded_mla"
        elif op.architecture == "gemma4" and head in (256, 512) and pitch >= head * kh:
            route = "padded"
        elif op.architecture == "gpt-oss" and head == 64:
            route = "sink"
        elif op.architecture in ("cohere2", "exaone4") and head == 128:
            route = "window" if window else "ordinary_prefill"
        elif window == 0 and (
            (op.architecture in ("lfm2", "lfm2moe") and head == 64)
            or (op.architecture == "qwen3" and head == 128)
        ):
            route = "ordinary_prefill" if head == 128 else "ordinary"
        elif generic_attention and op.architecture == "laguna":
            route = "softplus"
        elif generic_attention and op.architecture == "spark2_5":
            route = "portable_sigmoid"
        elif generic_attention and head == 48:
            route = "portable"
        elif generic_attention and head in (256, 512):
            route = "padded"
        elif generic_attention and head in (64, 128):
            route = (
                "window"
                if window
                else ("ordinary_prefill" if head == 128 and rows > 1 else "ordinary")
            )
        else:
            return (
                None,
                "prepared attention route for this architecture, window, or layout is unmodeled",
            )
        effective = sum(
            min(i, window) if window else i
            for i in range(context - rows + 1, context + 1)
        )
        flops = 4 * effective * qh * head
        cache_rows = min(context, rows + window - 1) if window else context
        traffic = 4 * head * kh * cache_rows + 8 * rows * qh * head
        plan_facts = (route, pitch)
        if route in ("ordinary", "ordinary_prefill", "window"):
            configs = (
                "llm.platform.attention.direct_flash2=1",
                "llm.platform.attention.grouped_h128_decode=1",
                "loom_port.attention.grouped_h128_gqa7=1",
            )
    elif mode == "mla":
        rows, context, heads, width, rank = dims
        if (
            not 1 <= rows <= min(context, 512)
            or context > 262144
            or not 1 <= heads <= 128
            or not 0 < rank < width <= 1024
            or width % 32
            or not op.facts
            or not math.isfinite(op.facts[0])
            or op.facts[0] <= 0
        ):
            return None, "unsupported latent cache or attention scale"
        flops = 2 * heads * (width + rank) * sum(range(context - rows + 1, context + 1))
        traffic = 2 * context * width + 4 * rows * (width + heads * (width + rank))
        provider = "latent"
        plan_facts = op.facts
    elif mode in ("mla_key_b", "mla_value_b"):
        rows, k, n, heads, istride, ostride = dims
        tags = (0, 1, 6, 8, 12, 13, 14, 30)
        size = encoded_bytes(op.tags[0], k) * n * heads if op.tags else 0
        if (
            not op.tags
            or op.tags[0] not in tags
            or not op.facts
            or not 1 <= rows <= 512
            or not 1 <= heads <= 128
            or not 4 <= k <= min(istride, 1024)
            or k % 4
            or not 1 <= n <= min(ostride, 1024)
            or not size
            or size != op.facts[0]
            or not op.facts[1]
        ):
            return None, "unsupported rank-3 codec, stride, or encoded size"
        flops = 2 * rows * k * n * heads
        traffic = size + 4 * rows * heads * (istride + ostride)
        mode = "per_head"
        provider = "latent"
        plan_facts = (op.tags[0], size)
    elif mode in ("moe", "shared_ffn"):
        rows, hidden, width, experts = dims
        if mode == "moe":
            top, groups, selected_groups, biases, banks = op.facts
        else:
            top = groups = selected_groups = 1
            biases, banks = (), op.facts
        shapes = (
            (hidden, width, experts, 1),
            (hidden, width, experts, 1),
            (width, hidden, experts, 1),
        )
        sizes = tuple(
            encoded_bytes(tag, shape[0]) * shape[1] * experts
            for tag, shape in zip(op.tags, shapes)
        )
        if (
            not 1 <= rows <= 512
            or not 1 <= top <= min(experts, 16)
            or not 1 <= experts <= 512
            or not 1 <= hidden <= 16384
            or not 1 <= width <= 32768
            or len(sizes) != 3
            or not all(sizes)
            or tuple(zip(shapes, sizes)) != banks
        ):
            return (
                None,
                "routed/shared expert banks do not match production extents or encoded sizes",
            )
        if sum(sizes) > 2 * 1024**3:
            return None, "expert banks exceed the standalone fixture memory budget"
        if (
            op.architecture == "gpt-oss"
            and op.tags == (39, 39, 39)
            and (hidden, width, experts, top) == (2880, 2880, 32, 4)
            and biases
            == (((width, experts, 1, 1), 0),) * 2 + (((hidden, experts, 1, 1), 0),)
        ):
            route, provider = "mxfp4", "mxfp4"
        elif (
            mode == "moe"
            and (
                op.architecture in ("lfm2moe", "qwen35moe")
                or (
                    generic_attention
                    and op.architecture in ("qwen3moe", "laguna", "qwen4exp")
                )
            )
            and not biases
            and 2048 <= hidden <= 8192
            and hidden % 256 == 0
            and 512 <= width <= 16384
            and width % 128 == 0
            and set(op.tags) <= {2, 6, 8, 12, 13, 14, 16, 17, 19, 21, 22, 23, 29}
            and groups in (0, 1)
            and selected_groups in (0, 1)
        ):
            route, provider = "indexed", "moe"
        elif (
            mode == "moe"
            and op.architecture == "deepseek2"
            and not biases
            and set(op.tags) <= {2, 6, 8, 12, 13, 14, 16, 17, 19, 29}
        ):
            route, provider = "indexed", "latent_moe"
        elif (
            mode == "shared_ffn"
            and op.architecture == "deepseek2"
            and set(op.tags) <= {2, 6, 8, 12, 13, 14}
        ):
            route, provider = "shared", "shared"
            configs = GFX1151_PROJECTION_CONFIGS
        else:
            return (
                None,
                "expert activation, routing, or bank codec is unmodeled for this architecture",
            )
        flops = 6 * rows * hidden * width * top
        traffic = sum(sizes) // experts * min(rows * top, experts) + 8 * rows * hidden
        plan_facts = (route, top, op.tags, sizes)
    elif mode == "moe_router":
        rows, hidden, experts, top = dims
        groups, kept, score, normalized, scale, shapes = op.facts
        if (
            op.architecture != "deepseek2"
            or score not in (1, 2)
            or normalized not in (0, 1)
            or not math.isfinite(scale)
            or scale <= 0
            or not 1 <= rows <= 512
            or not 512 <= hidden <= 8192
            or hidden % 32
            or not 32 <= experts <= 256
            or experts % 32
            or not 1 <= kept <= groups <= experts
            or experts % groups
            or not 1 <= top <= min(16, experts // groups * kept)
            or (groups > 1 and experts // groups < 2)
            or shapes
            not in (
                ((hidden, experts, 1, 1),),
                ((hidden, experts, 1, 1), (experts, 1, 1, 1)),
            )
            or op.tags != (0,) * len(shapes)
        ):
            return None, "router scoring, group policy, or weight geometry is unmodeled"
        flops = 2 * rows * hidden * experts
        traffic = 4 * (hidden * experts + rows * (hidden + 2 * top))
        provider = "latent_moe"
        plan_facts = (
            groups if groups > 1 else 0,
            kept,
            score,
            normalized,
            scale,
            len(shapes) == 2,
        )
    elif mode == "gdn":
        if len(op.facts) != 5 or op.architecture not in (
            "qwen35",
            "qwen35moe",
            "qwen4exp",
        ):
            return None, "GDN recurrent descriptor or provider is missing"
        rows, _, heads = dims
        key_heads, value_heads, width, state, _ = op.facts
        if (
            not 1 <= rows <= 512
            or heads != value_heads
            or not 1 <= key_heads <= value_heads <= 64
            or value_heads % key_heads
            or state not in (64, 128)
            or width != value_heads * state
        ):
            return None, "GDN recurrent head geometry is unsupported"
        flops = 8 * rows * width * state
        traffic = 4 * (
            2 * width * state
            + rows * (2 * key_heads * state + 2 * width + 2 * value_heads)
        )
        plan_facts = op.facts
        if op.architecture == "qwen4exp":
            if key_heads != 16 or state != 128 or op.facts[-1]:
                return (
                    None,
                    "BF16 GDN provider requires its four-tap, H128 packet geometry",
                )
            mode = "gdn_bf16"
            provider = "gdn_bf16"
            traffic += 2 * rows * (2 * key_heads * state + width)
    elif mode == "shortconv":
        rows, width, taps = dims
        if (
            op.architecture not in ("lfm2", "lfm2moe")
            or taps != 3
            or not 256 <= width <= 8192
            or width % 256
            or op.tags != (0,)
            or op.facts[1:] != (((taps, width, 1, 1), 4 * taps * width),)
        ):
            return None, "only the F32 three-tap convolution route is modeled"
        flops = rows * width * 8
        traffic = 4 * width * (4 * rows + 7)
        plan_facts = op.facts[:1]
    elif mode == "mamba2":
        if len(dims) != 6 or op.architecture != "nemotron_h_moe":
            return None, "Mamba2 scan geometry or provider is not modeled"
        rows, groups, heads, inner, state, taps = dims
        if (
            not 1 <= rows <= 512
            or not 1 <= groups <= heads
            or heads % groups
            or inner % heads
            or not 1024 <= inner <= 8192
            or inner % 128
            or not 16 <= state <= 256
            or state % 16
            or not taps
        ):
            return None, "unsupported Mamba2 scan geometry"
        flops = rows * inner * state * 6
        traffic = 4 * (
            2 * inner * state + rows * (4 * inner + 4 * groups * state + heads)
        )
        plan_facts = op.facts
    else:
        return None, f"exact {mode} production subject is not modeled"
    case_id = _case_id(op)
    target = (
        LATENT_PROVIDER
        if provider == "latent"
        else f"//tools/bench:{provider}_provider"
    )
    return (
        ExactFixture(
            op,
            case_id,
            mode,
            target,
            case_id,
            "bench_" + case_id,
            {"dimensions": dims, "facts": plan_facts},
            flops,
            traffic,
            configs,
        ),
        "",
    )


LATENT_PROVIDER = (
    "//lib/kernels/attention/testing/latent_prefix:latent_prefix_provider_text"
)


def plan_fixture(op, *, generic_attention=False):
    if op.kind in (
        "attention",
        "mla",
        "mla_key_b",
        "mla_value_b",
        "shortconv",
        "mamba2",
        "moe",
        "shared_ffn",
        "moe_router",
        "gdn",
    ):
        return plan_subject(op, generic_attention=generic_attention)
    supported, reason = supported_fixture(op)
    if not supported:
        return None, reason
    case_id = _case_id(op)
    if op.kind == "qkv":
        rows, hidden, query, key, value = op.dimensions
        if key != value:
            return None, "QKV fixture requires equal key/value projection widths"
        case = {
            "id": case_id,
            "rows": rows,
            "hidden": hidden,
            "query": query,
            "kv": key,
            "qkv_tags": list(op.tags),
            "profile": op.profile,
            "ffn": hidden * 3,
            "gate_tag": op.tags[0],
            "up_tag": op.tags[1],
            "down_tag": op.tags[2],
            "epsilon": 0.000001,
        }
        name = f"prefill_{case_id}_norm_qkv_policy"
        weight_bytes = sum(
            encoded_bytes(tag, hidden * columns)
            for tag, columns in zip(op.tags, (query, key, value))
        )
        return (
            ExactFixture(
                op,
                case_id,
                "prefill_qkv",
                QKV_PROVIDER,
                name + ".witness",
                "bench_" + name,
                {"cases": [case]},
                2 * rows * hidden * (query + key + value),
                weight_bytes + 4 * rows * (2 * hidden + query + key + value),
                GFX1151_PROJECTION_CONFIGS
                + (
                    ("llm.platform.projection.full_count_f16_qkv=1",)
                    if op.profile == 1
                    else ()
                ),
            ),
            "",
        )
    rows, hidden, ffn, experts = op.dimensions
    if experts != 1:
        return None, "dense FFN fixture cannot model routed experts"
    profile = op.profile
    tags = tuple(op.tags)
    case = {
        "id": case_id,
        "rows": rows,
        "hidden": hidden,
        "ffn": ffn,
        "profile": profile,
        "tags": list(tags),
    }
    name = f"independent_p{profile}_{tags[0]}_{tags[1]}_{tags[2]}_t{rows}_a{rows}"
    weight_bytes = (
        encoded_bytes(tags[0], hidden * ffn)
        + encoded_bytes(tags[1], hidden * ffn)
        + encoded_bytes(tags[2], ffn * hidden)
    )
    return (
        ExactFixture(
            op,
            case_id,
            "exact_ffn",
            FFN_PROVIDER,
            name + ".witness",
            "bench_" + name,
            {"cases": [case]},
            6 * rows * hidden * ffn,
            weight_bytes + 4 * rows * (2 * hidden + ffn),
            GFX1151_PROJECTION_CONFIGS,
        ),
        "",
    )


def generate_fixture(root, plan, directory, python, linker, provider):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = directory / "case.json"
    fixture = directory / "fixture.loom"
    text = directory / "module.loom"
    bytecode = directory / "module.loombc"
    descriptor.write_text(json.dumps(plan.descriptor, sort_keys=True))
    if plan.mode not in ("prefill_qkv", "exact_ffn"):
        fixture.write_text(
            render(
                root,
                plan.case_id,
                plan.mode,
                plan.descriptor["dimensions"],
                *plan.descriptor["facts"],
            )
        )
    else:
        script = root / "lib/programs/ffn/testing/independent_fixtures.py"
        helper = root / "lib/kernels/qwen/testing/common/fixture_helpers.py"
        command = [str(python), str(script), str(helper), plan.mode, str(fixture)]
        if plan.mode == "prefill_qkv":
            command.extend((str(descriptor), plan.case_id, "policy"))
        else:
            command.append(str(descriptor))
        subprocess.run(command, cwd=root, check=True)
    common = [str(linker), str(fixture), str(provider), "--mode=merge"]
    subprocess.run(common + ["--to=text", "--output=" + str(text)], check=True)
    subprocess.run(common + ["--to=bc", "--output=" + str(bytecode)], check=True)
    return text, bytecode
