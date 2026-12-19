# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Create a bounded synthetic layer package and benchmark its native roots."""

import math
import re
import struct
from pathlib import Path
from types import SimpleNamespace

from tools.bench.bringup_fixtures import weight_sample
from tools.bench.fixture_support import encoded_bytes
from tools.bench.model_native import (
    BENCHMARK,
    SPIRV_OFFLINE_TARGET,
    NativeModel,
    fixture,
    save,
)

CONTEXT = 2048
VOCABULARY = 259
MAX_BYTES = 2_000_000_000

# Required affine weights are not part of the pack's projection inventory.
AFFINE = {
    "llama": ("attn_norm", "ffn_norm"),
    "qwen3": ("attn_norm", "ffn_norm"),
    "qwen35": ("attn_norm", "post_attention_norm"),
    "gemma3": ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"),
    "gemma4": (
        "attn_norm",
        "post_attention_norm",
        "ffn_norm",
        "post_ffw_norm",
        "post_norm",
    ),
    "gpt-oss": ("attn_norm", "post_attention_norm"),
    "minicpm3": ("attn_norm", "ffn_norm"),
    "deepseek2": ("attn_norm", "ffn_norm"),
}


def metadata_value(value):
    if isinstance(value, bool):
        return 7, struct.pack("<?", value)
    if isinstance(value, int):
        return 4, struct.pack("<I", value)
    if isinstance(value, float) and math.isfinite(value):
        return 6, struct.pack("<f", value)
    if isinstance(value, str):
        data = value.encode("utf-8")
        return 8, struct.pack("<Q", len(data)) + data
    if isinstance(value, (list, tuple)) and value:
        fields = [metadata_value(item) for item in value]
        kind = fields[0][0]
        if any(k != kind for k, _ in fields):
            raise ValueError("GGUF metadata arrays must be homogeneous")
        return 9, struct.pack("<IQ", kind, len(value)) + b"".join(
            data for _, data in fields
        )
    raise ValueError(f"Unsupported GGUF metadata value {value!r}")


def gguf_string(value):
    return metadata_value(value)[1]


def layer_inputs(arch, profile, *, affine=None):
    family = arch["gguf_architecture"]
    width = arch["embedding_length"]
    vocabulary = VOCABULARY + int(family == "gemma3")
    parameters = {
        key: (
            value[profile["layers"][0]]
            if isinstance(value, list) and len(value) == arch["layer_count"]
            else value
        )
        for key, value in arch["parameters"].items()
    }
    parameters.update(
        block_count=1,
        embedding_length=width,
        context_length=CONTEXT,
        vocab_size=vocabulary,
    )
    if profile["kind"] == "attention" and family != "gemma4":
        parameters.update(
            {
                "attention.head_count": profile["qh"],
                "attention.head_count_kv": profile["kvh"],
                "attention.key_length": profile["key_width"],
                "attention.value_length": profile["value_width"],
            }
        )
    if profile["ffn_width"] and not profile["experts"]:
        parameters["feed_forward_length"] = profile["ffn_width"]
    if family == "deepseek2":
        parameters["leading_dense_block_count"] = int(not profile["experts"])
    elif family == "gemma4":
        parameters["attention.shared_kv_layers"] = 0
        parameters["attention.sliding_window_pattern"] = [bool(profile["window"])]
    if family == "minicpm3":
        parameters.update(
            context_length=32768,
            **{
                "rope.scaling.type": "linear",
                "rope.scaling.factor": 1.0,
                "rope.scaling.original_context_length": 32768,
            },
        )
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    tokens = (
        ["<s>", "</s>"]
        + [chr(byte if byte in visible else next(extra)) for byte in range(256)]
        + ["ab"]
    )
    if family == "gemma3":
        tokens.append("<end_of_turn>")
    metadata = {
        "general.architecture": family,
        "general.name": "Loom synthetic one-layer " + family,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.chat_template": "{% for message in messages %}{{ message['content'] + '</s>' }}{% endfor %}",
        **{f"{family}.{key}": value for key, value in parameters.items()},
    }
    tensors = {
        "token_embd.weight": (
            arch["embedding_tensors"]["token_embd.weight"][0],
            [width, vocabulary],
        ),
        "output_norm.weight": (0, [width]),
        **{
            f"blk.0.{role}.weight": (0, [width])
            for role in (AFFINE[family] if affine is None else affine)
        },
    }
    if output := arch["embedding_tensors"].get("output.weight"):
        tensors["output.weight"] = output[0], [width, vocabulary]
    for role, (tag, dims) in profile["tensors"].items():
        name = (
            role
            if role == "ssm_a" or role.endswith((".bias", ".weight"))
            else role + ".weight"
        )
        tensors[f"blk.0.{name}"] = tag, dims
    if family == "qwen35" and profile["kind"] == "gdn":
        tensors["blk.0.ssm_dt.bias"] = 0, [parameters["ssm.time_step_rank"]]
        tensors["blk.0.ssm_norm.weight"] = 0, [parameters["ssm.state_size"]]
    if family == "gemma4":
        ple = parameters["embedding_length_per_layer_input"]
        tensors["rope_freqs.weight"] = 0, [parameters["rope.dimension_count"] // 2]
        tensors["per_layer_token_embd.weight"] = arch["embedding_tensors"][
            "per_layer_token_embd.weight"
        ][0], [ple, VOCABULARY]
        tensors["per_layer_model_proj.weight"] = 1, [width, ple]
        tensors["per_layer_proj_norm.weight"] = 0, [ple]
        for role in ("attn_q_norm", "attn_k_norm"):
            tensors[f"blk.0.{role}.weight"] = 0, [profile["key_width"]]
    if family in ("gemma3", "qwen3"):
        for role in ("attn_q_norm", "attn_k_norm"):
            tensors[f"blk.0.{role}.weight"] = 0, [profile["key_width"]]
    if family == "minicpm3":
        for variant in ("short", "long"):
            tensors[f"rope_factors_{variant}.weight"] = 0, [
                parameters["rope.dimension_count"] // 2
            ]
    if family in ("minicpm3", "deepseek2"):
        for axis in ("q", "kv"):
            key = f"attention.{axis}_lora_rank"
            tensors[f"blk.0.attn_{axis}_a_norm.weight"] = 0, [parameters[key]]
    if family == "gpt-oss":
        for role in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp"):
            tensors[f"blk.0.{role}.bias"] = 0, [tensors[f"blk.0.{role}.weight"][1][1]]
        for role in ("gate", "up", "down"):
            _, dims = tensors[f"blk.0.ffn_{role}_exps.weight"]
            tensors[f"blk.0.ffn_{role}_exps.bias"] = 0, dims[1:]
    if family == "qwen35":
        recurrent = profile["kind"] == "gdn"
        companion = next(
            g for g in arch["layer_profiles"] if (g["kind"] == "gdn") != recurrent
        )
        metadata["qwen35.block_count"] = 2
        metadata["qwen35.attention.recurrent_layers"] = [recurrent, not recurrent]
        for role in AFFINE[family]:
            tensors[f"blk.1.{role}.weight"] = 0, [width]
        for role, (tag, dims) in companion["tensors"].items():
            suffix = (
                role
                if role == "ssm_a" or role.endswith((".bias", ".weight"))
                else role + ".weight"
            )
            tensors[f"blk.1.{suffix}"] = tag, dims
        if recurrent:
            for role in ("attn_q_norm", "attn_k_norm"):
                tensors[f"blk.1.{role}.weight"] = 0, [companion["key_width"]]
        else:
            tensors["blk.1.ssm_dt.bias"] = 0, [parameters["ssm.time_step_rank"]]
            tensors["blk.1.ssm_norm.weight"] = 0, [parameters["ssm.state_size"]]
            for role in ("attn_q_norm", "attn_k_norm"):
                tensors[f"blk.0.{role}.weight"] = 0, [profile["key_width"]]
    return metadata, tensors


def tensor_layout(tensors, *, maximum_bytes=MAX_BYTES):
    end = 0
    layout = []
    for name, (tag, dims) in tensors.items():
        stride = encoded_bytes(tag, dims[0])
        if not stride:
            raise ValueError(
                f"Unsupported synthetic weight storage {name} tag {tag} shape {dims}"
            )
        size = stride * math.prod(dims[1:])
        end += -end % 32
        layout.append((name, tag, dims, end, size))
        end += size
    if end >= maximum_bytes:
        raise ValueError(
            f"Synthetic tensor layout exceeds {maximum_bytes} bytes ({end} bytes)"
        )
    return layout, end


def gguf_header(metadata, layout):
    prefix = bytearray(
        struct.pack("<4sIQQ", b"GGUF", 3, len(layout), len(metadata) + 1)
    )
    for key, value in metadata.items():
        tag, data = metadata_value(value)
        prefix += gguf_string(key) + struct.pack("<I", tag) + data
    tokens = metadata["tokenizer.ggml.tokens"]
    token_types = [
        3 if token in {"<s>", "</s>", "<end_of_turn>"} else 1 for token in tokens
    ]
    prefix += gguf_string("tokenizer.ggml.token_type")
    prefix += struct.pack(f"<IIQ{len(tokens)}i", 9, 5, len(tokens), *token_types)
    for name, tag, dims, offset, _ in layout:
        prefix += gguf_string(name) + struct.pack("<I", len(dims))
        prefix += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tag, offset)
    prefix += bytes(-len(prefix) % 32)
    return prefix


def write_layer(root, path, arch, profile):
    metadata, tensors = layer_inputs(arch, profile)
    layout, end = tensor_layout(tensors)
    prefix = gguf_header(metadata, layout)
    if len(prefix) + end >= MAX_BYTES:
        raise ValueError("Synthetic layer plus header would exceed 2 GB")

    with path.open("xb") as stream:
        stream.write(prefix)
        seeds = {}
        for name, tag, dims, offset, length in layout:
            stream.seek(len(prefix) + offset)
            if tag == 0 and len(dims) == 1:
                sample = struct.pack("<f", 0.0 if name.endswith(".bias") else 1.0)
            elif tag == 0:
                sample = struct.pack("<2f", 1 / 256, -1 / 512)
            else:
                row = 256
                while row and not encoded_bytes(tag, row):
                    row //= 2
                sample = seeds.get(tag)
                if sample is None:
                    sample, _ = weight_sample(root, tag, row)
                    # MXFP4 has one 32-element sample.
                    seeds[tag] = sample
            repeats = max(1, 1048576 // len(sample))
            chunk = sample * repeats
            chunks, tail = divmod(length, len(chunk))
            for _ in range(chunks):
                stream.write(chunk)
            stream.write(chunk[:tail])
    return path.stat().st_size


def qwen_layer_products(platform):
    base = "//lib/platforms/amdgpu/gfx11:"
    return (
        "//lib/architectures/qwen35:implementation",
        base + ("targets_gfx1151" if platform == "amdgpu:gfx1151" else "targets"),
        base + "wmma_abi",
        "//lib/platforms/amdgpu/gfx11/projection:implementation",
        *(
            base + name + "_implementation"
            for name in (
                "attention_decode",
                "attention_h256",
                "attention_h512",
                "attention_h128",
                "gdn_chunked",
            )
        ),
    )


def isolate_qwen_layer(native, configuration, products, flags):
    # The model loader requires both hybrid lookup tables to be nonempty.
    # Keep its validated tables and shrink the relocatable epoch loop to slot 0.
    source = native.directory / "one-layer-numeric.loom"
    text, substitutions = re.subn(
        r"(?m)^config[.]def @loom_port[.]model[.]layer_count = 2 : index$",
        "config.def @loom_port.model.layer_count = 1 : index",
        configuration.read_text(),
    )
    if substitutions != 1:
        raise ValueError("Expected the synthetic two-slot Qwen numerical configuration")
    source.write_text(text)
    result = native.directory / "one-layer-native.loombc"
    native.run(
        [
            native.opts.loom_link,
            "--mode=link",
            "--to=bc",
            "--target=" + native.opts.target,
            "--require-resolved-config",
            "--root=@generated.qwen_epoch",
            "--root=@generated.qwen_decode_epoch",
            "--output=" + str(result),
            *("--config=" + flag for flag in flags),
            source,
            *products,
        ],
        native.directory,
        "isolate-qwen-layer",
    )
    return result


def prepare_layer(
    root,
    directory,
    arch,
    profile,
    stages,
    tools,
    platform,
    device,
    target,
    *,
    qwen_products=(),
    early_flags=(),
):
    gguf = directory / "one-layer.gguf"
    size = write_layer(root, gguf, arch, profile)
    opts = SimpleNamespace(
        **tools,
        prefill_capacity=512,
        execution_units=40,
        device_memory_gib=2,
        platform=platform,
        device=device,
        target=target or SPIRV_OFFLINE_TARGET,
        runtime_target=target,
    )
    qwen = arch["gguf_architecture"] == "qwen35"
    if qwen and not qwen_products:
        raise ValueError(
            "Qwen single-layer relink requires the relocatable hybrid products"
        )
    native = NativeModel(
        opts,
        gguf,
        directory,
        CONTEXT,
        transform_export=(
            (
                lambda model, config: isolate_qwen_layer(
                    model, config, qwen_products, early_flags
                )
            )
            if qwen
            else None
        ),
    )
    if qwen:
        for stage in native.roots:
            bindings = (directory / f"reflect-{stage}.stdout").read_text()
            if re.search(r"(?m)^blk[.]1[.]", bindings):
                raise ValueError(
                    "Companion Qwen layer leaked into the benchmark parameter bank"
                )
    result = {}
    for stage in stages:
        prefill = stage == "prefill"
        count = 512 if prefill else 1
        # The synthetic decode fixture seeds a finite zero prefix at position 1
        # and uses a fixed token to exercise the T=1 production root.
        position = 0 if prefill else 1
        inputs = list(native.prefixes[0])
        inputs[0] = native.banks[stage]
        for i, data in zip(
            (2, 3, 5),
            native.packet([2 + i % 31 for i in range(count)], position),
            strict=True,
        ):
            inputs[i] = directory / f"{stage}-packet-{i}.npy"
            save(inputs[i], data)
        detail = directory / f"{stage}-fixture.loom"
        product = directory / f"{stage}-fixture.loombc"
        fixture(native.roots[stage], inputs, detail, BENCHMARK, readonly=(0, 2, 3, 5))
        native.merge(
            [native.modules[stage], detail], product, directory, f"{stage}-fixture"
        )
        result[stage] = product, size
    return result
