# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Header-only model geometry extraction for exact operation benchmarks."""

from collections import Counter
from dataclasses import dataclass, field, replace
import re


@dataclass(frozen=True)
class Tensor:
    role: str
    extents: tuple[int, int, int, int]
    codec: str
    tag: int
    encoded_bytes: int = 0


@dataclass
class Layer:
    index: int
    kind: str
    width: int = 0
    ffn_width: int = 0
    query_heads: int = 0
    kv_heads: int = 0
    key_width: int = 0
    value_width: int = 0
    recurrent_heads: int = 0
    convolution_kernel: int = 0
    window: int = 0
    tensors: dict[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelHeader:
    name: str
    architecture: str
    width: int
    vocabulary: int
    training_context: int
    layers: tuple[Layer, ...]
    globals: tuple[Tensor, ...]
    facts: dict = field(default_factory=dict)


@dataclass(frozen=True, order=True)
class OpShape:
    kind: str
    phase: str
    dimensions: tuple[int, ...]
    tags: tuple[int, ...]
    codecs: tuple[str, ...]
    architecture: str
    profile: int
    multiplicity: int
    detail: str = ""
    facts: tuple = ()

    @property
    def key(self):
        encoded = "x".join(map(str, self.dimensions))
        codecs = "+".join(self.codecs)
        return (
            f"{self.kind}:{self.phase}:{encoded}:{codecs}:"
            f"{self.architecture}:p{self.profile}:{self.facts}"
        )


_ROW = re.compile(r"^  (?P<label>[^ ].*?)\s{2,}(?P<value>.*)$")
_LAYER = re.compile(r"^Layer (?P<index>\d+) (?P<kind>\w+)$")
_BINDING = re.compile(r'^    (?P<role>[a-z0-9_]+) -> (?P<name>"(?:[^"\\]|\\.)*")')
_DETAIL = re.compile(
    r"GGML extents \[(?P<extents>[0-9,]+)\]; storage (?P<codec>[^ ]+) "
    r"\(tag (?P<tag>\d+)\); encoded bytes (?P<bytes>\d+)"
)


def _leading_int(value):
    return int(value.split()[0])


def _integers(value):
    return tuple(map(int, re.findall(r"\d+", value)))


def parse_report(text):
    name = architecture = ""
    width = vocabulary = training_context = 0
    facts = {}
    layers = []
    globals_ = []
    layer = None
    pending_role = pending_name = None
    catalog = {}
    in_globals = False
    for line in text.splitlines():
        match = _LAYER.match(line)
        if match:
            layer = Layer(int(match["index"]), match["kind"])
            layers.append(layer)
            in_globals = False
            pending_role = None
            continue
        if line.startswith("Global tensors"):
            in_globals = True
            layer = None
            continue
        binding = _BINDING.match(line)
        if binding:
            pending_role, pending_name = binding["role"], binding["name"]
            if pending_name not in catalog:
                continue
            tensor = replace(catalog[pending_name], role=pending_role)
        elif (detail := _DETAIL.search(line)) and pending_role:
            tensor = Tensor(
                pending_role,
                tuple(map(int, detail["extents"].split(","))),
                detail["codec"].upper(),
                int(detail["tag"]),
                int(detail["bytes"]),
            )
            catalog[pending_name] = tensor
        else:
            tensor = None
        if tensor is not None:
            if layer:
                layer.tensors[pending_role] = tensor
            elif in_globals:
                globals_.append(tensor)
            pending_role = None
            continue
        row = _ROW.match(line)
        if not row:
            continue
        label, value = row["label"].strip(), row["value"].strip()
        if not layers:
            if label == "Name":
                name = value.strip('"')
            elif label == "Architecture":
                architecture = value
            elif label == "Embedding width":
                width = _leading_int(value)
            elif label == "Vocabulary":
                vocabulary = _leading_int(value)
            elif label == "Training context":
                training_context = _leading_int(value)
            elif label in (
                "Convolution kernel",
                "Inner width",
                "State width",
                "Heads",
                "Latent rank",
                "MLA query width",
                "MLA value width",
                "MLA attention scale",
                "Experts per token",
                "Expert groups",
                "Kept expert groups",
                "Expert score mode",
                "Normalize experts",
                "Expert weight scale",
                "Padded KV width",
            ):
                facts[label] = value
        if layer:
            if label == "Feed-forward width":
                layer.ffn_width = _leading_int(value)
            elif label == "Attention heads":
                layer.query_heads, layer.kv_heads = _integers(value)[:2]
            elif label == "Head widths":
                layer.key_width, layer.value_width = _integers(value)[:2]
            elif label == "Recurrent heads":
                layer.recurrent_heads = _integers(value)[-1]
            elif label == "Convolution geometry":
                values = _integers(value)
                layer.convolution_kernel = values[1] if len(values) > 1 else 0
            elif label in ("Attention window", "Sliding window", "Window"):
                layer.window = _integers(value)[0]
    for item in layers:
        item.width = width
    if not layers or not width:
        raise ValueError("inspector report has no model layers or embedding width")
    return ModelHeader(
        name,
        architecture,
        width,
        vocabulary,
        training_context,
        tuple(layers),
        tuple(globals_),
        facts,
    )


def _tensors(layer, *roles):
    return tuple(layer.tensors[role] for role in roles if role in layer.tensors)


def _record(
    counter,
    kind,
    phase,
    dimensions,
    tensors=(),
    detail="",
    architecture="",
    profile=0,
    facts=(),
):
    tags = tuple(tensor.tag for tensor in tensors)
    codecs = tuple(tensor.codec for tensor in tensors)
    counter[
        (
            kind,
            phase,
            tuple(dimensions),
            tags,
            codecs,
            architecture,
            profile,
            detail,
            facts,
        )
    ] += 1


def operation_histogram(model, prefill_rows=512, decode_contexts=(512, 2048)):
    def fact(label):
        return _leading_int(model.facts.get(label, "0"))

    ssm_heads = _integers(model.facts.get("Heads", ""))
    counts = Counter()
    projection_profile = 1 if model.architecture.startswith("gemma") else 0
    ffn_profile = 1 if model.architecture in ("qwen35", "qwen4exp") else 0
    continuation = f"P{prefill_rows}_KV2048"
    for layer in model.layers:
        experts = max(
            (
                tensor.extents[2]
                for tensor in _tensors(layer, "ffn_gate", "ffn_up", "ffn_down")
            ),
            default=1,
        )
        phases = [
            (f"P{prefill_rows}", prefill_rows, prefill_rows),
            (continuation, prefill_rows, 2048 + prefill_rows),
            *((f"D1_KV{context}", 1, context) for context in decode_contexts),
        ]
        for phase, rows, context in phases:
            if layer.kind == "attention":
                query = layer.query_heads * layer.key_width
                key = layer.kv_heads * layer.key_width
                value = layer.kv_heads * layer.value_width
                qkv = _tensors(layer, "query", "key", "value")
                if phase != continuation:
                    expected = tuple(
                        (layer.width, columns, 1, 1) for columns in (query, key, value)
                    )
                    _record(
                        counts,
                        "qkv",
                        phase,
                        (rows, layer.width, query, key, value),
                        qkv,
                        architecture=model.architecture,
                        profile=projection_profile,
                        facts=(tuple(t.extents for t in qkv) == expected,),
                    )
                detail = (
                    f"head={layer.key_width}/{layer.value_width};"
                    f"qh={layer.query_heads};kvh={layer.kv_heads};"
                    f"gqa={layer.query_heads // max(1, layer.kv_heads)};"
                    f"window={layer.window};mla={int(layer.key_width != layer.value_width)}"
                )
                _record(
                    counts,
                    "attention",
                    phase,
                    (
                        rows,
                        context,
                        layer.key_width,
                        layer.value_width,
                        layer.query_heads,
                        layer.kv_heads,
                        layer.window,
                    ),
                    detail=detail,
                    architecture=model.architecture,
                    facts=(fact("Padded KV width"),),
                )
                if model.architecture == "deepseek2" and fact("Latent rank"):
                    rank = fact("Latent rank")
                    query_width = fact("MLA query width")
                    projected_value = fact("MLA value width")
                    width = layer.key_width
                    _record(
                        counts,
                        "mla",
                        phase,
                        (rows, context, layer.query_heads, width, rank),
                        architecture=model.architecture,
                        facts=(float(model.facts["MLA attention scale"]),),
                    )
                    for role, stride_in, stride_out, k, n in (
                        (
                            "key_b",
                            query_width,
                            width,
                            query_width - (width - rank),
                            rank,
                        ),
                        ("value_b", rank, projected_value, rank, projected_value),
                    ):
                        if role in layer.tensors:
                            tensor = layer.tensors[role]
                            _record(
                                counts,
                                "mla_" + role,
                                phase,
                                (rows, *tensor.extents[:3], stride_in, stride_out),
                                (tensor,),
                                architecture=model.architecture,
                                facts=(
                                    tensor.encoded_bytes,
                                    tensor.extents == (k, n, layer.query_heads, 1),
                                ),
                            )
            elif layer.kind == "gated_delta_net":
                _record(
                    counts,
                    "gdn",
                    phase,
                    (rows, layer.width, layer.recurrent_heads),
                    _tensors(
                        layer,
                        "recurrent_qkv",
                        "recurrent_gate",
                        "recurrent_output",
                    ),
                    f"conv={fact('Convolution kernel') or layer.convolution_kernel}",
                    architecture=model.architecture,
                    facts=(
                        *ssm_heads,
                        fact("Inner width"),
                        fact("State width"),
                        context - rows,
                    ),
                )
            elif layer.kind == "short_convolution":
                conv = _tensors(layer, "convolution")
                _record(
                    counts,
                    "shortconv",
                    phase,
                    (rows, layer.width, layer.convolution_kernel),
                    conv,
                    architecture=model.architecture,
                    facts=(
                        context - rows,
                        *((t.extents, t.encoded_bytes) for t in conv),
                    ),
                )
            elif layer.kind == "mamba2":
                _record(
                    counts,
                    "mamba2",
                    phase,
                    (
                        rows,
                        *ssm_heads,
                        fact("Inner width"),
                        fact("State width"),
                        fact("Convolution kernel"),
                    ),
                    architecture=model.architecture,
                    facts=(context - rows,),
                )
            roles = _tensors(layer, "expert_gate", "expert_up", "expert_down")
            if (layer.ffn_width or roles) and phase != continuation:
                kind = "moe" if roles or experts > 1 else "ffn"
                if roles:
                    experts = roles[0].extents[2]
                width = roles[0].extents[1] if roles else layer.ffn_width
                weights = roles or _tensors(layer, "ffn_gate", "ffn_up", "ffn_down")
                _record(
                    counts,
                    kind,
                    phase,
                    (rows, layer.width, width, experts),
                    weights,
                    architecture=model.architecture,
                    profile=ffn_profile,
                    facts=(
                        (
                            fact("Experts per token"),
                            fact("Expert groups"),
                            fact("Kept expert groups"),
                            tuple(
                                (t.extents, t.tag)
                                for t in _tensors(
                                    layer,
                                    "expert_gate_bias",
                                    "expert_up_bias",
                                    "expert_down_bias",
                                )
                            ),
                            tuple((t.extents, t.encoded_bytes) for t in roles),
                        )
                        if kind == "moe"
                        else ()
                    ),
                )
            if roles and phase != continuation:
                router = _tensors(layer, "expert_router", "expert_correction_bias")
                _record(
                    counts,
                    "moe_router",
                    phase,
                    (rows, layer.width, experts, fact("Experts per token")),
                    router,
                    architecture=model.architecture,
                    facts=(
                        fact("Expert groups"),
                        fact("Kept expert groups"),
                        fact("Expert score mode"),
                        fact("Normalize experts"),
                        float(model.facts.get("Expert weight scale", "0")),
                        tuple(t.extents for t in router),
                    ),
                )
            shared = _tensors(layer, "shared_gate", "shared_up", "shared_down")
            if shared and phase != continuation:
                _record(
                    counts,
                    "shared_ffn",
                    phase,
                    (rows, layer.width, shared[0].extents[1], 1),
                    shared,
                    architecture=model.architecture,
                    facts=tuple((t.extents, t.encoded_bytes) for t in shared),
                )
            _record(counts, "norm_rope", phase, (rows, layer.width))
    output = next((tensor for tensor in model.globals if tensor.role == "output"), None)
    if output is None:
        output = next(
            (tensor for tensor in model.globals if tensor.role == "token_embedding"),
            None,
        )
    if output:
        for phase, rows in (("P512", prefill_rows), ("D1_KV512", 1), ("D1_KV2048", 1)):
            _record(
                counts,
                "lm_head",
                phase,
                (rows, model.width, model.vocabulary),
                (output,),
            )
    return tuple(
        OpShape(
            kind, phase, dims, tags, codecs, architecture, profile, count, detail, facts
        )
        for (
            kind,
            phase,
            dims,
            tags,
            codecs,
            architecture,
            profile,
            detail,
            facts,
        ), count in sorted(counts.items())
    )


def supported_fixture(op):
    supported_tags = {1, 2, 3, 6, 8, 12, 13, 14}
    if op.kind == "qkv":
        if op.facts and not op.facts[0]:
            return (
                False,
                "reported QKV widths do not match the three separate weight matrices",
            )
        if len(op.tags) != 3 or not set(op.tags) <= supported_tags:
            return False, "QKV weight codecs are not supported by the exact fixture"
        return True, "exact RMSNorm->QKV->destination fixture"
    if op.kind == "ffn":
        if op.facts and not op.facts[0]:
            return (
                False,
                "reported FFN widths do not match the three separate weight matrices",
            )
        if op.architecture.startswith("gemma"):
            return False, "exact GeGLU FFN fixture synthesis is not implemented"
        if op.profile == 1:
            return False, (
                "exact canonical architecture-root FFN fixture synthesis "
                "is not implemented"
            )
        if len(op.tags) != 3 or not set(op.tags) <= supported_tags:
            return False, "FFN weight codecs are not supported by the exact fixture"
        return True, "exact RMSNorm->gate/up->SwiGLU->down->residual fixture"
    if op.kind == "moe":
        return False, "exact routed-MoE fixture synthesis is not implemented"
    if op.kind == "attention":
        return False, "exact production attention fixture synthesis is not implemented"
    if op.kind in ("gdn", "shortconv"):
        return False, f"exact {op.kind} fixture synthesis is not implemented"
    return False, f"{op.kind} is not modeled as a standalone composed fixture"
