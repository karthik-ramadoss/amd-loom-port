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


STORIES_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] + ': ' + message['content'] + '</s>' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
)


def write_fixture(
    gguf,
    tokenizer,
    *,
    profile="qwen2",
    embedded=None,
    merge="a b",
    split_part=None,
    chat_template=STORIES_TEMPLATE,
):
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
    if chat_template is not None:
        metadata.append(("tokenizer.chat_template", 8, gguf_string(chat_template)))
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

    members = [(gguf, tensors)]
    if split_part is not None:
        members = [(gguf, tensors[::2]), (split_part, tensors[1::2])]
    for ordinal, (member, member_tensors) in enumerate(members):
        member_metadata = list(metadata) if ordinal == 0 else []
        if split_part is not None:
            member_metadata += [
                (key, 4, struct.pack("<I", value))
                for key, value in (
                    ("split.no", ordinal),
                    ("split.count", len(members)),
                    ("split.tensors.count", len(tensors)),
                )
            ]
        header = bytearray(
            struct.pack("<4sIQQ", b"GGUF", 3, len(member_tensors), len(member_metadata))
        )
        for key, tag, value in member_metadata:
            header += gguf_string(key) + struct.pack("<I", tag) + value
        weights = bytearray()
        for name, shape in member_tensors:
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
                block = (
                    struct.pack("<ee", 1 / 128, 0) + bytes([1]) * 12 + bytes(range(128))
                )
                weights += block * (math.prod(shape) // 256)
            else:
                # Each GGML Q8_0 block stores an F16 scale and 32 signed codes.
                block = struct.pack("<e32b", 1 / 128, *(i % 17 - 8 for i in range(32)))
                weights += block * (math.prod(shape) // 32)
            weights += bytes(-len(weights) % 32)
        header += bytes(-len(header) % 32)
        assert len(header) + len(weights) < 1_000_000
        member.write_bytes(header + weights)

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


def check_offline_platforms(run, converter, linker, gguf, root):
    options = ["--prefill-capacity=8", "--context-capacity=64"]
    for platform in ("gfx11-generic", "gfx1100", "gfx1151", "gfx1201"):
        for fmt, suffix in (("loom", "loom"), ("bc", "loombc")):
            output = root / f"{platform}.{suffix}"
            run(
                converter,
                gguf,
                *options,
                f"--platform=amdgpu:{platform}",
                f"--format={fmt}",
                f"--output={output}",
            )
            if fmt == "bc":
                source = root / f"{platform}-roundtrip.loom"
                run(linker, output, "--mode=merge", "--to=text", f"--output={source}")
            else:
                source = output
            text = source.read_text(encoding="utf-8")
            assert "@generated.llama_epoch" in text, (platform, fmt)
            target = "gfx11-generic" if platform == "gfx1151" else platform
            assert f"amdgpu.target<{target}>" in text, (platform, fmt)
            if platform in ("gfx1100", "gfx1201"):
                assert "amdgpu.target<gfx11-generic>" not in text, (platform, fmt)
            if platform != "gfx1151":
                assert "amdgpu.target<gfx1151>" not in text, (platform, fmt)

    unsupported = root / "unsupported-gfx1200.loom"
    result = subprocess.run(
        [
            converter,
            gguf,
            *options,
            "--platform=amdgpu:gfx1200",
            "--format=loom",
            f"--output={unsupported}",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode, result.stderr
    assert "unsupported platform 'amdgpu:gfx1200'" in result.stderr, result.stderr
    assert not unsupported.exists()


def check_context_limit_diagnostics(converter, gguf, root):
    output = root / "invalid-context.loombc"
    for capacity, constraint in (
        (63, "context aligned to 64 tokens"),
        (1048576, "training context 64"),
    ):
        result = subprocess.run(
            [
                converter,
                gguf,
                "--platform=amdgpu:gfx11-generic",
                "--prefill-capacity=8",
                f"--context-capacity={capacity}",
                f"--output={output}",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode, result.stderr
        assert f"requested token=8, context={capacity}" in result.stderr, result.stderr
        assert constraint in result.stderr, result.stderr
        assert not output.exists()


def check_missing_template(run, converter, options, root):
    gguf = root / "no-template.gguf"
    tokenizer = root / "no-template-tokenizer.json"
    write_fixture(gguf, tokenizer, chat_template=None)
    args = [converter, gguf, *options, f"--tokenizer={tokenizer}"]
    warning = (
        "WARNING: GGUF has no chat template. Using the built-in plain ChatML template."
    )
    package = root / "default-template-package"
    result = run(*args, f"--output-dir={package}", capture_output=True, text=True)
    assert warning in result.stderr, result.stderr
    conventions = json.loads((package / "token-conventions.json").read_text())
    assert conventions["missing_gguf_chat_template"] is True, conventions
    assert "temporary_chat_template_fallback" not in conventions, conventions

    report = root / "default-template-check.json"
    result = run(
        *args,
        "--check-control",
        f"--check-result={report}",
        capture_output=True,
        text=True,
    )
    assert warning in result.stderr, result.stderr
    check = json.loads(report.read_text())
    assert check["effective_template"]["name"] == "builtin.chatml", check
    assert not check.get("temporary_chat_template_fallback"), check

    unsupported = root / "embedded-unsupported.gguf"
    write_fixture(unsupported, tokenizer, chat_template="{{ name | wordwrap(20) }}")
    failed_package = root / "invalid-template-package"
    for extra_args, diagnostic in (
        ([gguf, "--chat-template=absent"], "chat template name is absent: absent"),
        ([unsupported], "filter.wordwrap"),
    ):
        result = subprocess.run(
            [
                converter,
                *extra_args,
                *options,
                f"--tokenizer={tokenizer}",
                f"--output-dir={failed_package}",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode and diagnostic in result.stderr, result.stderr
        assert warning not in result.stderr, result.stderr
        assert not failed_package.exists()


def main():
    # Keep the absolute runfiles path so the converter can find its libraries
    # after changing away from the Bazel runfiles working directory.
    converter, reflector, linker, compiler = map(os.path.abspath, sys.argv[1:])
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        root = Path(scratch)
        gguf, tokenizer = root / "stories with spaces.gguf", root / "tokenizer.json"
        write_fixture(gguf, tokenizer)

        def run(*args, **kwargs):
            return subprocess.run(args, cwd=root, check=True, timeout=120, **kwargs)

        check_offline_platforms(run, converter, linker, gguf, root)
        check_context_limit_diagnostics(converter, gguf, root)

        package = root / "package"
        bytecode = root / "standalone.loombc"
        options = [
            "--platform=amdgpu:gfx11-generic",
            "--format=bc",
            "--prefill-capacity=8",
            "--context-capacity=64",
        ]
        run(
            converter,
            gguf,
            *options,
            f"--output-dir={package}",
            f"--tokenizer={tokenizer}",
        )
        check_missing_template(run, converter, options, root)

        unsupported = root / "unsupported.jinja"
        unsupported.write_text(
            "{{ name | wordwrap(20) }}{% include 'roles.jinja' %}", encoding="utf-8"
        )
        fallback = root / "compatible.jinja"
        fallback.write_text(
            "{% for m in messages %}{{ m.role + ': ' + m.content + '</s>' }}"
            "{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}",
            encoding="utf-8",
        )
        fallback_package = root / "fallback-package"
        fallback_args = [
            converter,
            gguf,
            *options,
            f"--tokenizer={tokenizer}",
            f"--chat-template-file={unsupported}",
        ]
        rejected = subprocess.run(
            [*fallback_args, f"--output-dir={fallback_package}"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert rejected.returncode != 0, rejected.stderr
        assert not fallback_package.exists()
        assert "Missing Jinja features (2)" in rejected.stderr, rejected.stderr
        recovered = run(
            *fallback_args,
            f"--output-dir={fallback_package}",
            f"--chat-template-fallback={fallback}",
            capture_output=True,
            text=True,
        )
        for witness in (
            "WARNING: temporary chat-template fallback used",
            "filter.wordwrap",
            "statement.include",
        ):
            assert witness in recovered.stderr, recovered.stderr
        conventions = json.loads(
            (fallback_package / "token-conventions.json").read_text()
        )
        assert conventions["temporary_chat_template_fallback"] is True
        check_result = root / "fallback-check.json"
        run(
            *fallback_args,
            "--check-control",
            f"--check-result={check_result}",
            f"--chat-template-fallback={fallback}",
        )
        check = json.loads(check_result.read_text())
        assert check["temporary_chat_template_fallback"] is True, check
        assert (
            check["effective_template"]["name"] == "local.chat_template_fallback"
        ), check

        run(converter, gguf, *options, f"--output={bytecode}")
        legacy = root / "legacy.loombc"
        run(converter, *options, f"--gguf={gguf}", f"--output={legacy}")
        assert bytecode.read_bytes() == legacy.read_bytes()

        help_text = run(converter, "--help", capture_output=True, text=True).stdout
        assert "loom-port MODEL.gguf --output=" in help_text, help_text
        assert "--gguf=MODEL instead of the positional path" in help_text, help_text
        assert run(
            converter, "--version", capture_output=True, text=True
        ).stdout.startswith("loom-port ")

        for inputs, diagnostic in (
            ([], "a GGUF checkpoint is required"),
            (["--gguf="], "a GGUF checkpoint is required"),
            ([gguf, f"--gguf={gguf}"], "specify the GGUF checkpoint once"),
            (
                [gguf, f"--gguf={root / 'other.gguf'}"],
                "specify the GGUF checkpoint once",
            ),
            ([f"--gguf={gguf}", f"--gguf={gguf}"], "specify the GGUF checkpoint once"),
            ([gguf, "extra.gguf"], "expected one positional GGUF checkpoint"),
        ):
            result = subprocess.run(
                [converter, *inputs, *options, f"--output={root / 'invalid.loombc'}"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert result.returncode != 0 and diagnostic in result.stderr, result
        assert not (root / "invalid.loombc").exists()

        control = root / "check-control.json"
        run(
            converter,
            gguf,
            f"--tokenizer={tokenizer}",
            "--check-control",
            f"--check-result={control}",
        )
        assert json.loads(control.read_text())["outcome"] == "compiled"

        split_primary, split_part = root / "part zero.gguf", root / "part one.gguf"
        write_fixture(split_primary, tokenizer, split_part=split_part)
        inspection = root / "split-inspection"
        run(
            converter,
            split_primary,
            *options,
            f"--gguf-part={split_part}",
            f"--configuration-output={inspection}",
        )
        source_identity = next(
            line
            for line in (inspection / "numeric.loom").read_text().splitlines()
            if line.startswith("global.rodata.def @loom_port.source_identity_data =")
        )
        identity = json.loads(bytes.fromhex(source_identity.split('"')[1]))
        assert [Path(member["alias"]) for member in identity["members"]] == [
            split_primary,
            split_part,
        ]
        assert {tensor["name"]: tensor["member"] for tensor in identity["tensors"]}[
            "blk.0.attn_k.weight"
        ] == 1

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

        # Bind the late KV pool as serving preparation does before reflecting
        # the decode command program on the host.
        decode = root / "linked-decode.loombc"
        run(
            linker,
            package / "model.loombc",
            "--mode=link",
            "--root=@generated.llama_decode_epoch",
            "--config=loom_port.attention.pool_capacity=64",
            "--target=amdgpu:gfx11-generic",
            "--to=bc",
            f"--output={decode}",
        )
        reflection = run(
            reflector,
            "generated.llama_decode_epoch",
            decode,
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
                *options,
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
        gpt2 = json.loads(export_variant("gpt2-profile", profile="gpt-2"))
        assert gpt2["model"]["merges"] == [["a", "b"]]
        for name, metadata in (
            ("unknown-profile", {"profile": "fixture-unknown-profile"}),
            ("missing-merges", {"merge": None}),
            ("bad-merge", {"merge": "ab"}),
        ):
            assert "cannot reconstruct" in export_variant(
                name, should_fail=True, **metadata
            )
        run(
            converter,
            *options,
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
