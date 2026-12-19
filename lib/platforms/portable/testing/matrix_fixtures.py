# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Sparse numerical-export fixtures for the portable model matrix."""

from tools.bench.bringup_layer import gguf_header, layer_inputs, tensor_layout

PACK_MODELS = (
    "stories15m",
    "qwen35-0.8b",
    "gemma3-1b",
    "qwen3-4b",
    "minicpm3",
    "qwen3-30b-a3b",
    "lfm2-1.2b",
    "lfm2.5-24b",
    "gpt-oss-20b",
    "bonsai-1.7b-q1-0",
    "deepseek2",
)
EXTRA_MODELS = ("llama3", "mistral", "phi3", "nemotron-h", "muse-glimmer")
QWEN4 = "qwen4-35b-a3b"
MODELS = PACK_MODELS + EXTRA_MODELS + (QWEN4,)


def ordinary_profile(width, heads, kv_heads, head_width, ffn):
    query_width, kv_width = heads * head_width, kv_heads * head_width
    return {
        "kind": "attention",
        "layers": [0],
        "qh": heads,
        "kvh": kv_heads,
        "key_width": head_width,
        "value_width": head_width,
        "ffn_width": ffn,
        "experts": 0,
        "tensors": {
            "attn_q": (12, [width, query_width]),
            "attn_k": (12, [width, kv_width]),
            "attn_v": (14, [width, kv_width]),
            "attn_output": (12, [query_width, width]),
            "ffn_gate": (12, [width, ffn]),
            "ffn_up": (12, [width, ffn]),
            "ffn_down": (14, [ffn, width]),
        },
    }


def extra_model(model, stories):
    # The benchmark packs do not catalog these families. Use compact
    # descriptors with their characteristic GQA, LongRoPE or Mamba2 geometry.
    dimensions = {
        "llama3": ("llama", 4096, 32, 8, 128, 14336),
        "muse-glimmer": ("muse-glimmer", 6656, 32, 2, 128, 19968),
        "mistral": ("mistral3", 3072, 32, 8, 128, 9216),
        "phi3": ("phi3", 3072, 24, 8, 128, 8192),
        "nemotron-h": ("nemotron_h_moe", 2048, 16, 2, 128, 512),
    }
    family, width, heads, kv_heads, head, ffn = dimensions[model]
    arch = {
        **stories,
        "gguf_architecture": family,
        "embedding_length": width,
        "layer_count": 1,
        "embedding_tensors": {"token_embd.weight": (12, [width, 259])},
        "parameters": {
            "attention.layer_norm_rms_epsilon": 1e-5,
            "rope.freq_base": 500000.0 if model == "llama3" else 10000.0,
            "rope.dimension_count": head,
        },
    }
    profile = ordinary_profile(width, heads, kv_heads, head, ffn)
    metadata, tensors = layer_inputs(arch, profile, affine=("attn_norm", "ffn_norm"))
    if model == "muse-glimmer":
        metadata.update(
            {
                "muse-glimmer.attention.sliding_window": 2048,
                "muse-glimmer.attention.sliding_window_pattern": 4,
                "muse-glimmer.rope.freq_base": 500000.0,
                "muse-glimmer.logit_scale": 0.1961161345,
                "muse-glimmer.final_logit_softcapping": 20.0,
            }
        )
        for role in ("post_attention_norm", "post_ffw_norm"):
            tensors[f"blk.0.{role}.weight"] = (0, [width])
        for axis in ("q", "k"):
            tensors[f"blk.0.attn_{axis}_norm.weight"] = (0, [head])
        tensors["blk.0.attn_gate.weight"] = (12, [width, heads * head])
    elif model == "mistral":
        metadata.update(
            {
                "mistral3.rope.scaling.type": "yarn",
                "mistral3.rope.scaling.factor": 16.0,
                "mistral3.rope.scaling.original_context_length": 16384,
                "mistral3.attention.temperature_scale": 0.1,
                "mistral3.context_length": 262144,
            }
        )
    elif model == "phi3":
        metadata.update(
            {
                "phi3.rope.dimension_count": 96,
                "phi3.rope.scaling.original_context_length": 4096,
                "phi3.rope.scaling.attn_factor": 1.1902381,
                "phi3.context_length": 131072,
            }
        )
        for kind in ("short", "long"):
            tensors[f"rope_factors_{kind}.weight"] = (0, [48])
        for projection in ("attn_q", "attn_k", "attn_v", "ffn_gate"):
            del tensors[f"blk.0.{projection}.weight"]
        tensors["blk.0.attn_qkv.weight"] = (13, [width, (heads + 2 * kv_heads) * head])
        tensors["blk.0.ffn_up.weight"] = (12, [width, 2 * ffn])
    elif model == "nemotron-h":
        metadata.update(
            {
                family + ".block_count": 3,
                family + ".attention.head_count_kv": [kv_heads, 0, 0],
                family + ".feed_forward_length": [0, 0, ffn],
                family + ".expert_count": 128,
                family + ".expert_used_count": 6,
                family + ".expert_feed_forward_length": ffn,
                family + ".expert_shared_feed_forward_length": ffn,
                family + ".expert_shared_count": 1,
                family + ".expert_gating_func": 2,
                family + ".expert_weights_norm": True,
                family + ".expert_weights_scale": 2.5,
                family + ".ssm.conv_kernel": 4,
                family + ".ssm.inner_size": 2048,
                family + ".ssm.state_size": 128,
                family + ".ssm.group_count": 8,
                family + ".ssm.time_step_rank": 32,
            }
        )
        for role in ("ffn_norm", "ffn_gate", "ffn_up", "ffn_down"):
            del tensors[f"blk.0.{role}.weight"]
        tensors.update(
            {
                "blk.1.attn_norm.weight": (0, [width]),
                "blk.1.ssm_in.weight": (8, [width, 4128 + 2048]),
                "blk.1.ssm_conv1d.weight": (0, [4, 4096]),
                "blk.1.ssm_conv1d.bias": (0, [4096]),
                "blk.1.ssm_dt.bias": (0, [32]),
                "blk.1.ssm_a": (0, [1, 32]),
                "blk.1.ssm_d": (0, [1, 32]),
                "blk.1.ssm_norm.weight": (0, [256, 8]),
                "blk.1.ssm_out.weight": (8, [2048, width]),
                "blk.2.attn_norm.weight": (0, [width]),
                "blk.2.ffn_gate_inp.weight": (0, [width, 128]),
                "blk.2.exp_probs_b.bias": (0, [128]),
                "blk.2.ffn_up_exps.weight": (12, [width, ffn, 128]),
                "blk.2.ffn_down_exps.weight": (14, [ffn, width, 128]),
                "blk.2.ffn_up_shexp.weight": (8, [width, ffn]),
                "blk.2.ffn_down_shexp.weight": (8, [ffn, width]),
            }
        )
    return metadata, tensors


def pack_model(arch):
    family = arch["gguf_architecture"]
    profiles = arch["layer_profiles"]
    if family == "qwen35":
        return layer_inputs(arch, profiles[0])
    affines = {
        "lfm2": ("attn_norm", "ffn_norm"),
        "lfm2moe": ("attn_norm", "ffn_norm"),
        "qwen3moe": ("attn_norm", "ffn_norm"),
    }
    parts = [
        layer_inputs(arch, profile, affine=affines.get(family)) for profile in profiles
    ]
    metadata, tensors = parts[0]
    metadata[f"{family}.block_count"] = len(parts)
    if family == "deepseek2":
        metadata[f"{family}.leading_dense_block_count"] = sum(
            not profile["experts"] for profile in profiles
        )
    if family == "gemma3":
        # Include a local layer and the first global layer in the six-slot cadence.
        parts = [parts[0]] * 5 + [parts[1]]
        profiles = [profiles[0]] * 5 + [profiles[1]]
        metadata["gemma3.block_count"] = len(parts)
    if family in ("lfm2", "lfm2moe"):
        metadata[f"{family}.attention.head_count_kv"] = [
            profile["kvh"] if profile["kind"] == "attention" else 0
            for profile in profiles
        ]
        metadata[f"{family}.attention.head_count"] = arch["parameters"][
            "attention.head_count"
        ]
        if family == "lfm2moe":
            metadata[f"{family}.leading_dense_block_count"] = sum(
                not profile["experts"] for profile in profiles
            )
        tensors["token_embd_norm.weight"] = tensors.pop("output_norm.weight")
    tensors = {
        name: value for name, value in tensors.items() if not name.startswith("blk.")
    }
    for index, (profile, (_, layer)) in enumerate(zip(profiles, parts, strict=True)):
        layer = dict(layer)
        if family in ("qwen3moe", "lfm2", "lfm2moe") and profile["kind"] == "attention":
            for axis in ("q", "k"):
                layer[f"blk.0.attn_{axis}_norm.weight"] = (0, [profile["key_width"]])
        if family == "lfm2moe" and profile["experts"]:
            layer["blk.0.exp_probs_b.bias"] = (0, [profile["experts"]])
        if family == "gemma3":
            # Q5_0 is the scorecard's prefill-sensitive projection codec.
            for name in ("attn_q", "ffn_gate", "ffn_up"):
                key = f"blk.0.{name}.weight"
                layer[key] = (6, layer[key][1])
        for name, value in layer.items():
            if name.startswith("blk.0."):
                tensors[f"blk.{index}." + name.removeprefix("blk.0.")] = value
    return metadata, tensors


def qwen4_model(arch):
    gdn, attention = arch["layer_profiles"]
    width = arch["embedding_length"]
    params = arch["parameters"]
    streams = width * params["hyper_connection.count"]
    rank = params["hyper_connection.low_rank"]
    ple_width = params["embedding_length_per_layer_input"]
    metadata, base = layer_inputs(arch, gdn, affine=())
    lookup_heads = (params["ple.ngram_size"] - 1) * params["ple.heads_per_ngram"]
    # Four slots exercise the complete GDN / compressed-attention cadence.
    # The vocabulary and PLE hash tables need only enough rows to be legal.
    metadata.update(
        {
            "qwen4exp.block_count": 4,
            "qwen4exp.nextn_predict_layers": 0,
            "qwen4exp.attention.compress_ratios": [0, 0, 0, 4],
            "qwen4exp.attention.recurrent_layers": [True, True, True, False],
            "qwen4exp.ple.eos_token_id": 1,
            "qwen4exp.ple.image_token_id": 2,
            "qwen4exp.ple.head_offsets": [17 * head for head in range(lookup_heads)],
            "qwen4exp.ple.head_vocab_sizes": [17] * lookup_heads,
            "qwen4exp.ple.layer_multipliers": [3, 5, 7],
        }
    )
    tensors = {
        "token_embd.weight": base["token_embd.weight"],
        "output.weight": base["output.weight"],
        "output_hc_norm.weight": (0, [streams]),
        "output_hc_down.weight": (8, [streams, rank]),
        "output_hc_up.weight": (8, [rank, streams]),
        "per_layer_token_embd.weight": (8, [ple_width, 17 * lookup_heads]),
    }
    for index, profile in enumerate((gdn, gdn, gdn, attention)):
        prefix = f"blk.{index}."
        _, layer = layer_inputs(arch, profile, affine=())
        tensors.update(
            {
                prefix + name.removeprefix("blk.0."): value
                for name, value in layer.items()
                if name.startswith("blk.0.")
            }
        )
        for path in ("hc_attn_norm", "hc_ffn_norm"):
            tensors[prefix + path + ".weight"] = (0, [streams])
        if profile is gdn:
            tensors[prefix + "ssm_dt.bias"] = (0, [params["ssm.time_step_rank"]])
            tensors[prefix + "ssm_norm.weight"] = (0, [params["ssm.state_size"]])
        else:
            for axis in ("q", "k"):
                tensors[prefix + f"attn_{axis}_norm.weight"] = (
                    0,
                    [profile["key_width"]],
                )
                tensors[prefix + f"indexer.{axis}_norm.weight"] = (
                    0,
                    [params["attention.indexer.key_length"]],
                )
        if index in params["ple.layers"]:
            tensors[prefix + "ple_key.weight"] = (8, [width, streams])
            tensors[prefix + "ple_value.weight"] = (8, [width, width])
            tensors[prefix + "ple_conv1d.weight"] = (
                0,
                [params["ple.conv_kernel"], streams],
            )
            for suffix in ("conv", "key", "query"):
                tensors[prefix + f"ple_norm_{suffix}.weight"] = (0, [streams])
    return metadata, tensors


def write_model(path, model, packs, minimum_context=0):
    if model == QWEN4:
        metadata, tensors = qwen4_model(packs[model])
    elif model in PACK_MODELS:
        metadata, tensors = pack_model(packs[model])
    else:
        metadata, tensors = extra_model(model, packs["stories15m"])
    if minimum_context:
        context_key = metadata["general.architecture"] + ".context_length"
        metadata[context_key] = max(metadata.get(context_key, 0), minimum_context)
    layout, size = tensor_layout(tensors, maximum_bytes=8 * 1024**3)
    header = gguf_header(metadata, layout)
    # The export and capture paths read only metadata, never tensor payloads.
    with path.open("xb") as stream:
        stream.write(header)
        stream.truncate(len(header) + size)
