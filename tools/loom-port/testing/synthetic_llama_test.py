#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Export and compile a small, synthetic TinyStories-style Llama package."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def write_fixture(gguf, tokenizer, *, profile="qwen2", embedded=None, merge="a b"):
    # A scaled-down TinyStories decoder: full multi-head attention, RoPE, RMS
    # normalization, SwiGLU, and tied token embeddings. Matrices use Q4_K, with Q8_0 for the output projection.
    width, heads, head_width, inner, layers = 1024, 2, 64, 256, 1
    specials = ["<s>", "</s>"]
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    tokens = specials + [
        chr(byte if byte in visible else next(extra)) for byte in range(256)
    ]
    tokens.append("ab")
    template = (
        "{% for message in messages %}"
        "{{ message['role'] + ': ' + message['content'] + '</s>' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    )
    architecture = {
        "block_count": layers,
        "embedding_length": width,
        "context_length": 64,
        "feed_forward_length": inner,
        "attention.head_count": heads,
        "attention.head_count_kv": heads,
        "attention.key_length": head_width,
        "attention.value_length": head_width,
        "rope.dimension_count": head_width,
        "vocab_size": len(tokens),
    }
    metadata = [
        ("general.architecture", 8, gguf_string("llama")),
        ("tokenizer.ggml.model", 8, gguf_string("gpt2")),
        ("tokenizer.ggml.pre", 8, gguf_string(profile)),
        ("tokenizer.chat_template", 8, gguf_string(template)),
        ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
        ("tokenizer.ggml.add_bos_token", 7, struct.pack("<?", True)),
        ("tokenizer.ggml.add_eos_token", 7, struct.pack("<?", True)),
        (
            "tokenizer.ggml.tokens",
            9,
            struct.pack("<IQ", 8, len(tokens)) + b"".join(map(gguf_string, tokens)),
        ),
        (
            "tokenizer.ggml.token_type",
            9,
            struct.pack("<IQ", 5, len(tokens))
            + struct.pack(f"<{len(tokens)}i", 3, 3, *([1] * (len(tokens) - 2))),
        ),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
    ]
    if merge is not None:
        metadata.append(
            ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + gguf_string(merge))
        )
    if embedded is not None:
        tag, value = embedded
        metadata.append(("tokenizer.huggingface.json", tag, value))
    metadata.extend(
        ("llama." + key, 4, struct.pack("<I", value))
        for key, value in architecture.items()
    )

    tensors = [
        ("token_embd.weight", (width, len(tokens))),
        ("output_norm.weight", (width,)),
    ]
    for layer in range(layers):
        for name, shape in [
            ("attn_norm", (width,)),
            ("ffn_norm", (width,)),
            ("attn_q", (width, heads * head_width)),
            ("attn_k", (width, heads * head_width)),
            ("attn_v", (width, heads * head_width)),
            ("attn_output", (heads * head_width, width)),
            ("ffn_gate", (width, inner)),
            ("ffn_up", (width, inner)),
            ("ffn_down", (inner, width)),
        ]:
            tensors.append((f"blk.{layer}.{name}.weight", shape))

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, tag, value in metadata:
        header += gguf_string(key) + struct.pack("<I", tag) + value
    weights = bytearray()
    for name, shape in tensors:
        norm = len(shape) == 1
        tag = 0 if norm else (8 if name == "blk.0.attn_output.weight" else 12)
        header += (
            gguf_string(name)
            + struct.pack("<I", len(shape))
            + struct.pack(f"<{len(shape)}Q", *shape)
            + struct.pack("<IQ", tag, len(weights))
        )
        if norm:
            weights += struct.pack("<f", 1.0) * math.prod(shape)
        elif tag == 12:
            block = struct.pack("<ee", 1 / 128, 0) + bytes([1]) * 12 + bytes(range(128))
            weights += block * (math.prod(shape) // 256)
        else:
            # Each GGML Q8_0 block stores an F16 scale and 32 signed codes.
            block = struct.pack("<e32b", 1 / 128, *(i % 17 - 8 for i in range(32)))
            weights += block * (math.prod(shape) // 32)
        weights += bytes(-len(weights) % 32)
    header += bytes(-len(header) % 32)
    assert len(header) + len(weights) < 1_000_000
    gguf.write_bytes(header + weights)

    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": True,
    }
    tokenizer.write_text(
        json.dumps(
            {
                "version": "1.0",
                "pre_tokenizer": byte_level,
                "decoder": byte_level,
                "added_tokens": [
                    {
                        "id": i,
                        "content": token,
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                    for i, token in enumerate(specials)
                ],
                "model": {
                    "type": "BPE",
                    "vocab": dict(zip(tokens, range(len(tokens)))),
                    "merges": [],
                },
            }
        ),
        encoding="utf-8",
    )


def main():
    # Keep the absolute runfiles path so the converter can find its libraries
    # after changing away from the Bazel runfiles working directory.
    converter, reflector, linker, compiler = map(os.path.abspath, sys.argv[1:])
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        root = Path(scratch)
        gguf, tokenizer = root / "stories.gguf", root / "tokenizer.json"
        write_fixture(gguf, tokenizer)

        def run(*args, **kwargs):
            return subprocess.run(args, cwd=root, check=True, timeout=120, **kwargs)

        package = root / "package"
        bytecode = root / "standalone.loombc"
        options = [
            "--platform=amdgpu:gfx11-generic",
            f"--gguf={gguf}",
            "--format=bc",
            "--prefill-capacity=8",
            "--context-capacity=64",
        ]
        run(converter, *options, f"--output-dir={package}", f"--tokenizer={tokenizer}")
        run(converter, *options, f"--output={bytecode}")

        definition = json.loads((package / "model.json").read_text())["definition"]
        assert definition["kind"] == "text", definition
        assert definition["sources"] == ["model.loombc"], definition
        assert definition["prepare"] == "prepare.loom", definition
        assert definition["control"] == "control.loom", definition
        assert Path(definition["weights"]) == gguf, definition
        assert definition["tokenizer"] == "tokenizer.json", definition
        original_tokenizer = tokenizer.read_bytes()
        assert (package / "tokenizer.json").read_bytes() == original_tokenizer
        assert definition["context_capacity"] == 64, definition
        assert definition["prefill_capacity"] == 8, definition
        for name in ("model.loombc", "prepare.loom", "control.loom", "weights.loom"):
            assert (package / name).stat().st_size > 0, name

        for module in (bytecode, package / "model.loombc"):
            linked = root / f"linked-{module.name}"
            run(linker, module, "--to=bc", f"--output={linked}")
            assert linked.stat().st_size > 0

        # Prepare the real decode command program on the host and verify its
        # parameter bindings against the fixture. This opens no device.
        reflection = run(
            reflector,
            "generated.llama_decode_epoch",
            package / "model.loombc",
            env={
                **os.environ,
                "PARAMETER_TARGET": "amdgpu:gfx11-generic",
                "PARAMETER_GGUF": str(gguf),
            },
            stdout=subprocess.PIPE,
            text=True,
        ).stdout
        for tensor in (
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.ffn_down.weight",
        ):
            assert tensor + "\t" in reflection, reflection

        # Compile actual package text/control without a HAL device.
        vmfb = root / "control.vmfb"
        run(
            compiler,
            package / "control.loom",
            "--target=vm:core",
            "--root=model_name",
            "--root=chat_begin",
            "--root=chat_message",
            "--root=chat_end",
            "--format=vm",
            f"--output={vmfb}",
        )
        assert vmfb.stat().st_size > 0

        def export_variant(name, *, override=False, should_fail=False, **metadata):
            source = root / f"{name}.gguf"
            out = root / name
            write_fixture(source, tokenizer, **metadata)
            args = [
                converter,
                *options[:1],
                *options[2:],
                f"--gguf={source}",
                f"--output-dir={out}",
            ]
            if override:
                args.append(f"--tokenizer={tokenizer}")
            result = subprocess.run(
                args, cwd=root, capture_output=True, text=True, timeout=120
            )
            if should_fail:
                assert result.returncode != 0, result
                assert "--tokenizer" in result.stderr, result.stderr
                assert not out.exists(), out
                return result.stderr
            assert result.returncode == 0, result.stderr
            assert (
                json.loads((out / "model.json").read_text())["definition"]["tokenizer"]
                == "tokenizer.json"
            )
            return (out / "tokenizer.json").read_bytes()

        reconstructed = json.loads(export_variant("reconstructed"))
        assert reconstructed["model"]["merges"] == [["a", "b"]]
        assert set(reconstructed["post_processor"]["special_tokens"]) == {"<s>", "</s>"}

        embedded = (8, gguf_string(original_tokenizer.decode() + "\n"))
        assert (
            export_variant("embedded", embedded=embedded) == original_tokenizer + b"\n"
        )
        assert (
            export_variant("explicit-first", embedded=embedded, override=True)
            == original_tokenizer
        )
        repair_input = json.loads(original_tokenizer)
        repair_input["added_tokens"][1]["special"] = False
        repair_fixture = (8, gguf_string(json.dumps(repair_input)))
        repaired = json.loads(
            export_variant("embedded-repair", embedded=repair_fixture)
        )
        assert repaired["added_tokens"][1]["special"] is True
        for name, field in (
            ("bad-json", (8, gguf_string("{broken"))),
            ("trailing-data", (8, gguf_string(original_tokenizer.decode() + " x"))),
            ("wrong-type", (4, struct.pack("<I", 7))),
            ("raw-nul", (8, gguf_string("\0"))),
        ):
            assert "tokenizer.huggingface.json" in export_variant(
                name, should_fail=True, embedded=field
            )
            assert (
                export_variant(f"{name}-override", embedded=field, override=True)
                == original_tokenizer
            )
        for name, metadata in (
            ("unknown-profile", {"profile": "gpt-2"}),
            ("missing-merges", {"merge": None}),
            ("bad-merge", {"merge": "ab"}),
        ):
            assert "cannot reconstruct" in export_variant(
                name, should_fail=True, **metadata
            )
        run(
            converter,
            *options[:1],
            *options[2:],
            f"--gguf={root / 'raw-nul.gguf'}",
            f"--output={root / 'metadata-independent.loombc'}",
        )
        relocation = root / "relocated"
        package.rename(relocation)
        tokenizer.unlink()
        relative = Path(
            json.loads((relocation / "model.json").read_text())["definition"][
                "tokenizer"
            ]
        )
        assert relative == Path("tokenizer.json")
        assert (relocation / relative).read_bytes() == original_tokenizer
        print(
            f"Exported {gguf.stat().st_size}-byte synthetic GGUF and compiled VM control"
        )


if __name__ == "__main__":
    main()
