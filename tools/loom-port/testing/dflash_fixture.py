# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Sparse, independently authored target and sidecar headers for compile tests."""

from struct import pack

HIDDEN = 1024
VOCAB = 512
FF = 1024


def string(value):
    value = value.encode()
    return pack("<Q", len(value)) + value


def write(path, family, metadata, tensors):
    values = {
        "general.architecture": family,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": ["<|endoftext|>"]
        + ["<|end|>"]
        + [f"tok{i}" for i in range(2, VOCAB)],
        "tokenizer.ggml.eos_token_id": 0,
        **(
            {"tokenizer.ggml.token_type": [3, 3] + [1] * (VOCAB - 2)}
            if family == "muse-glimmer"
            else {}
        ),
        **({"tokenizer.ggml.mask_token_id": 1} if family == "dflash" else {}),
        **{f"{family}.{k}": v for k, v in metadata.items()},
    }
    header = bytearray(b"GGUF" + pack("<IQQ", 3, len(tensors), len(values)))

    def typed(value):
        if type(value) is bool:
            return 7, pack("<?", value)
        if isinstance(value, int):
            return 4, pack("<I", value)
        if isinstance(value, float):
            return 6, pack("<f", value)
        if isinstance(value, str):
            return 8, string(value)
        elements = [typed(x) for x in value]
        return 9, pack("<IQ", elements[0][0], len(elements)) + b"".join(
            x[1] for x in elements
        )

    for name, value in values.items():
        tag, data = typed(value)
        if name == "tokenizer.ggml.token_type":
            data = pack("<I", 5) + data[4:]
        header.extend(string(name) + pack("<I", tag) + data)
    offset = 0
    for name, shape, tag in tensors:
        header.extend(
            string(name)
            + pack("<I", len(shape))
            + pack("<" + "Q" * len(shape), *shape)
            + pack("<IQ", tag, offset)
        )
        block, size = {
            0: (1, 4),
            8: (32, 34),
            12: (256, 144),
            14: (256, 210),
            30: (1, 2),
        }[tag]
        count = 1
        for dim in shape:
            count *= dim
        assert shape[0] % block == 0
        offset += (count // block * size + 31) // 32 * 32
    header.extend(b"\0" * (-len(header) % 32))
    with path.open("wb") as out:
        out.write(header)
        out.truncate(len(header) + offset)


def target(path, value_heads=48):
    state_width = 128
    key_heads = 16
    recurrent_width = value_heads * state_width
    qkv_width = (2 * key_heads + value_heads) * state_width
    tensors = [
        ("token_embd.weight", (HIDDEN, VOCAB), 14),
        ("output_norm.weight", (HIDDEN,), 0),
    ]
    for i in range(2):
        norm = {"attn_norm.weight": HIDDEN, "post_attention_norm.weight": HIDDEN}
        mat = {
            "ffn_gate.weight": (HIDDEN, FF),
            "ffn_up.weight": (HIDDEN, FF),
            "ffn_down.weight": (FF, HIDDEN),
        }
        if i == 0:
            norm.update(
                {
                    "ssm_dt.bias": value_heads,
                    "ssm_a": value_heads,
                    "ssm_norm.weight": state_width,
                }
            )
            mat.update(
                {
                    "attn_qkv.weight": (HIDDEN, qkv_width),
                    "attn_gate.weight": (HIDDEN, recurrent_width),
                    "ssm_alpha.weight": (HIDDEN, value_heads),
                    "ssm_beta.weight": (HIDDEN, value_heads),
                    "ssm_out.weight": (recurrent_width, HIDDEN),
                }
            )
            tensors.append(("blk.0.ssm_conv1d.weight", (4, qkv_width), 0))
        else:
            norm.update({"attn_q_norm.weight": 256, "attn_k_norm.weight": 256})
            mat.update(
                {
                    "attn_q.weight": (HIDDEN, 4096),
                    "attn_k.weight": (HIDDEN, 512),
                    "attn_v.weight": (HIDDEN, 512),
                    "attn_output.weight": (2048, HIDDEN),
                }
            )
        tensors.extend((f"blk.{i}.{k}", (n,), 0) for k, n in norm.items())
        tensors.extend((f"blk.{i}.{k}", v, 14) for k, v in mat.items())
    write(
        path,
        "qwen35",
        {
            "block_count": 2,
            "attention.recurrent_layers": [True, False],
            "embedding_length": HIDDEN,
            "context_length": 512,
            "feed_forward_length": FF,
            "attention.head_count": 8,
            "attention.head_count_kv": 2,
            "attention.key_length": 256,
            "attention.value_length": 256,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "vocab_size": VOCAB,
            "rope.dimension_count": 64,
            "rope.dimension_sections": [11, 11, 10, 0],
            "ssm.conv_kernel": 4,
            "ssm.inner_size": recurrent_width,
            "ssm.state_size": state_width,
            "ssm.group_count": key_heads,
            "ssm.time_step_rank": value_heads,
        },
        tensors,
    )


def muse_target(path):
    hidden = 6656
    layers = 5
    tensors = [
        ("token_embd.weight", (hidden, VOCAB), 8),
        ("output.weight", (hidden, VOCAB), 8),
        ("output_norm.weight", (hidden,), 0),
    ]
    for i in range(layers):
        prefix = f"blk.{i}."
        for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            tensors.append((f"{prefix}{name}.weight", (hidden,), 0))
        for name in ("attn_q_norm", "attn_k_norm"):
            tensors.append((f"{prefix}{name}.weight", (128,), 0))
        for name, shape in {
            "attn_q": (hidden, 4096),
            "attn_k": (hidden, 256),
            "attn_v": (hidden, 256),
            "attn_gate": (hidden, 4096),
            "attn_output": (4096, hidden),
            "ffn_gate": (hidden, FF),
            "ffn_up": (hidden, FF),
            "ffn_down": (FF, hidden),
        }.items():
            tensors.append((f"{prefix}{name}.weight", shape, 8))
    write(
        path,
        "muse-glimmer",
        {
            "block_count": layers,
            "context_length": 512,
            "embedding_length": hidden,
            "feed_forward_length": FF,
            "attention.head_count": 32,
            "attention.head_count_kv": 2,
            "attention.key_length": 128,
            "attention.value_length": 128,
            "attention.sliding_window": 2048,
            "attention.sliding_window_pattern": [i % 4 != 3 for i in range(layers)],
            "attention.layer_norm_rms_epsilon": 1e-5,
            "rope.freq_base": 500000.0,
            "logit_scale": 0.1961161345243454,
            "final_logit_softcapping": 20.0,
        },
        tensors,
    )


def draft(
    path, selector=True, confidence_floor_milli=None, projection_type=8, **overrides
):
    taps = overrides.get("target_layers", [0, 1])
    hidden = overrides.get("embedding_length", HIDDEN)
    tensors = [
        (
            "fc.weight",
            (hidden * len(taps), hidden),
            (
                12
                if projection_type == 8 and hidden * len(taps) > 32768
                else projection_type
            ),
        ),
        ("enc.output_norm.weight", (hidden,), 0),
        ("output_norm.weight", (hidden,), 0),
    ]
    settings = {
        "block_count": 2,
        "embedding_length": hidden,
        "context_length": 512,
        "block_size": 8,
        "attention.head_count": 8,
        "attention.head_count_kv": 2,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "feed_forward_length": FF,
        "target_layers": taps,
        "attention.sliding_window": 32,
        "attention.sliding_window_pattern": [True, False],
        "attention.causal": [False, True],
    }
    if confidence_floor_milli is not None:
        settings["confidence_floor_milli"] = confidence_floor_milli
    if selector:
        settings.update(
            {
                "conv_kernel_size": 4,
                "conv_group_size": 128,
                "selector_rank": 256,
                "selector_top_k": 16,
            }
        )
        tensors.extend(
            [
                (
                    "selector_hidden.weight",
                    (hidden, 256),
                    30 if projection_type == 30 else 12,
                ),
                ("selector_predecessor.weight", (256, VOCAB), 12),
                ("selector_successor.weight", (256, VOCAB), 12),
            ]
        )
    settings.update(overrides)
    for i in range(2):
        for k, n in {
            "attn_norm": hidden,
            "attn_q_norm": 128,
            "attn_k_norm": 128,
            "ffn_norm": hidden,
        }.items():
            tensors.append((f"blk.{i}.{k}.weight", (n,), 0))
        for k, shape in {
            "attn_q": (hidden, 1024),
            "attn_k": (hidden, 256),
            "attn_v": (hidden, 256),
            "attn_output": (1024, hidden),
            "ffn_gate": (hidden, FF),
            "ffn_up": (hidden, FF),
            "ffn_down": (FF, hidden),
        }.items():
            tensors.append((f"blk.{i}.{k}.weight", shape, projection_type))
        if selector:
            kernel = settings["conv_kernel_size"]
            coefficients = hidden // settings["conv_group_size"] * kernel * 2
            for section in ("attn", "ffn"):
                tensors.append((f"blk.{i}.{section}_conv_base", (hidden, kernel, 2), 0))
                tensors.append(
                    (
                        f"blk.{i}.{section}_conv_proj.weight",
                        (hidden, coefficients),
                        projection_type,
                    )
                )
    write(path, "dflash", settings, tensors)
