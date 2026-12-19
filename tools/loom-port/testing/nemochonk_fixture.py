#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Make header-only Mistral 5 GGUFs with the published tensor layouts.

The vocabulary is synthetic. Tensor dimensions and codecs follow the published
layouts; logical payload ranges are sparse holes, and no tensor bytes are written.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

F32, F16, Q8, Q4, Q6, BF16, MXFP4 = 0, 1, 8, 12, 14, 30, 39
ENCODINGS = {
    F32: (1, 4),
    F16: (1, 2),
    Q8: (32, 34),
    Q4: (256, 144),
    Q6: (256, 210),
    BF16: (1, 2),
    MXFP4: (32, 17),
}
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
Q6_V = {0, 1, 2, 3, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 35, 36, 37, 38, 39}
Q6_DOWN = {3, 4, 7, 10, 13, 19, 22, 25, 28, 34, 36, 37}
SPECIALS = (
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[THINK]",
    "[/THINK]",
    "[ARGS]",
)
MERGES = ("1 2", "12 3", "2 3", "23 4", "3 4", "34 5", "4 5", "45 6", "5 6", "56 7")


@dataclass(frozen=True)
class Layout:
    name: str
    architecture: str
    projection: int
    expert: int
    template: str | None
    split_at: int | None
    pad_rank: bool = False

    @property
    def matrix(self):
        return self.architecture == "nemochonk"

    @property
    def expanded(self):
        return self.split_at is None

    def spelling(self, matrix, fused, expanded):
        return matrix if self.matrix else expanded if self.expanded else fused


LAYOUTS = (
    Layout("atomic", "nemochonk", Q4, Q4, "e3cf896f.jinja", 577, True),
    Layout("ox", "nemochonk", BF16, MXFP4, "0755a8bb.jinja", 52),
    Layout("mrfakename", "mistral5", Q4, Q4, "c343f261.jinja", 679, True),
    Layout("danil", "mistral5", Q8, MXFP4, None, None),
)


def schedule():
    """Read one mixer and its optional FFN from the published pattern."""
    pending = None
    for c in PATTERN:
        if c in "M*":
            if pending is not None:
                yield pending, ""
            pending = c
        else:
            assert pending is not None and c in "-E"
            yield pending, c
            pending = None
    if pending is not None:
        yield pending, ""


def vocabulary(layout):
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escaped = iter(range(256, 512))
    special = list(SPECIALS)
    if layout.expanded:
        special.extend(f"<unused_{i}>" for i in range(len(special), 1000))
    bytes_ = [chr(i if i in visible else next(escaped)) for i in range(256)]
    return special, bytes_ + [merge.replace(" ", "") for merge in MERGES]


def catalog(layout, stock):
    spell = layout.spelling
    special, normal = vocabulary(layout)
    vocab = len(special) + len(normal)
    block_schedule = list(schedule())
    assert len(block_schedule) == 40
    arch = {
        "block_count": 44 if layout.expanded else 40,
        "embedding_length": 3072,
        "context_length": 1048576,
        "attention.head_count": 16,
        "attention.key_length": 256,
        "attention.value_length": 256,
        "attention.layer_norm_rms_epsilon": 1e-5,
        spell(
            "hyper_connection.count",
            "wide_residual.stream_count",
            "wide_residual.count",
        ): 3,
        "expert_count": 512,
        "expert_used_count": 10,
        "expert_shared_count": 1,
        "router_bias_space": "score",
        spell("moe_latent_size", "expert_latent_length", "expert_latent_dim"): 768,
        "expert_weight_scale" if layout.expanded else "expert_weights_scale": 3.16,
    }
    if layout.expanded:
        arch.update(
            {
                "attention.head_count_kv": 1,
                "feed_forward_length": 12288,
                "expert_feed_forward_length": 4096,
                "dsa.head_count": 4,
                "dsa.head_dim": 128,
                "dsa.top_k": 2048,
                "gdp.qk_head_count": 24,
                "gdp.qk_head_dim": 128,
                "gdp.v_head_count": 24,
                "gdp.v_head_dim": 64,
                "gdp.conv_kernel": 4,
                "gdp.num_householder": 3,
                "gdp.decay_lower_bound": 0.0,
                "wide_residual.max_forget": 0.1,
                "hybrid_layer_pattern": PATTERN,
                "squared_relu_tanh_clamp_scale": 16.0,
                "nextn_predict_layers": 1,
                "variant": "nano",
            }
        )
    else:
        arch.update(
            {
                "vocab_size": vocab,
                "attention.head_count_kv": [int(m == "*") for m, _ in block_schedule],
                "feed_forward_length": [
                    12288 if f == "-" else 0 for _, f in block_schedule
                ],
                "expert_feed_forward_length": [
                    4096 if f == "E" else 0 for _, f in block_schedule
                ],
                "attention.layer_norm_epsilon": 1e-6,
                "attention.indexer.head_count": 4,
                "attention.indexer.key_length": 128,
                "attention.indexer.top_k": 2048,
                "ssm.group_count": 24,
                "ssm.time_step_rank": 24,
                "ssm.state_size": 128,
                "ssm.inner_size": 1536,
                "ssm.conv_kernel": 4,
                "expert_weights_norm": True,
                "expert_gating_func": 2,
            }
        )
        if layout.matrix:
            arch["rope.freq_base"] = 10000.0
        else:
            arch.update(
                {
                    "attention.indexer.types": [m == "*" for m, _ in block_schedule],
                    "wide_residual.max_forget": 0.1,
                    "gdp.householder_count": 3,
                    "activation.relu_sqr_clamp": 16.0,
                    "expert_shared_feed_forward_length": 4096,
                    "expert_bias_in_logits": False,
                }
            )
    metadata = {f"{layout.architecture}.{key}": value for key, value in arch.items()}
    metadata.update(
        {
            "general.architecture": layout.architecture,
            "general.name": f"Synthetic Mistral 5 ({layout.name})",
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "tekken" if layout.expanded else "tekken-num3",
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.tokens": special + normal,
        }
    )
    if layout.expanded:
        metadata["tokenizer.ggml.merges"] = (8, [])
        metadata["tokenizer.ggml.tekken_special_count"] = 1000
    else:
        metadata.update(
            {
                "tokenizer.ggml.merges": list(MERGES),
                "tokenizer.ggml.token_type": (
                    5,
                    [3] * len(special) + [1] * len(normal),
                ),
                "tokenizer.ggml.scores": (6, [0.0] * vocab),
                "tokenizer.ggml.unknown_token_id": 0,
                "tokenizer.ggml.padding_token_id": 11,
                "tokenizer.ggml.add_bos_token": True,
                "tokenizer.ggml.add_eos_token": False,
                "tokenizer.chat_template": stock,
            }
        )
    return metadata, vocab, block_schedule


def tensors(layout, vocab, blocks):
    p, expert = layout.projection, layout.expert
    spell = layout.spelling
    result = []

    def add(name, shape, tag=F32):
        result.append((name, shape, tag))

    def residual(prefix, ffn=False):
        key = "ffn" if ffn else "attn"
        for role in ("read", "write"):
            add(
                prefix
                + spell(f"hc_{key}_{role}", f"{key}_wide_res_{role}", f"{key}_{role}")
                + ".weight",
                (3,),
            )
        name = spell(f"hc_{key}_mix", f"{key}_wide_res_retention", f"{key}_retain")
        # The ox layout exercises its audited F32 variant of the matrix.
        add(
            prefix + name + ".weight",
            (3, 3) if layout.matrix else (3,),
            F16 if layout.name == "atomic" else F32,
        )

    def attention(prefix):
        for name, shape in (
            ("q", (3072, 4096)),
            ("k", (3072, 256)),
            ("v", (3072, 256)),
            ("output", (4096, 3072)),
        ):
            add(prefix + f"attn_{name}.weight", shape, p)
        indexer = BF16 if layout.name == "mrfakename" else p
        for fused, expanded, width, tag in (
            ("indexer.attn_k", "idx_wk", 128, indexer),
            ("indexer.attn_q_b", "idx_wq_b", 512, indexer),
            ("indexer.proj", "idx_weights", 4, F32 if layout.name == "ox" else indexer),
        ):
            name = expanded if layout.expanded else fused
            add(prefix + name + ".weight", (3072, width), tag)
        for role, width in (("q", 3072), ("k", 128)):
            norm = spell(
                f"indexer.{role}_norm", f"indexer.{role}_norm", f"idx_{role}_norm"
            )
            for field in ("weight", "bias"):
                add(prefix + f"{norm}.{field}", (width,))

    def gdp(prefix, mixed_v):
        for role, output, tag in (
            ("q", 3072, p),
            ("k", 9216, p),
            ("v", 4608, Q6 if mixed_v else p),
            ("gate", 1536, p),
        ):
            base = "gdp" if layout.expanded else "attn"
            add(prefix + f"{base}_{role}.weight", (3072, output), tag)
        if layout.expanded:
            for role, width in (("q", 3072), ("k", 9216), ("v", 4608)):
                add(prefix + f"gdp_{role}_conv.weight", (4, width))
        else:
            add(prefix + "ssm_conv1d.weight", (4, 16896))
        small = BF16 if layout.name == "mrfakename" else p
        for names, shape, tag in (
            (
                ("attn_output.weight", "ssm_out.weight", "gdp_out.weight"),
                (1536, 3072),
                p,
            ),
            (("ssm_a.weight", "ssm_a", "gdp_a_log.weight"), (24,), F32),
            (
                ("ssm_alpha.weight", "ssm_alpha.weight", "gdp_decay.weight"),
                (3072, 24),
                small,
            ),
            (
                ("ssm_beta.weight", "ssm_beta.weight", "gdp_beta.weight"),
                (3072, 72),
                small,
            ),
            (("ssm_dt.bias", "ssm_dt.bias", "gdp_dt_bias.weight"), (24,), F32),
            (("ssm_norm.weight", "ssm_norm.weight", "gdp_o_norm.weight"), (1536,), F32),
        ):
            add(prefix + spell(*names), shape, tag)

    def ffn(prefix, dense, mixed_down=False, predictor=False):
        add(prefix + "ffn_norm.weight", (3072,))
        down = Q6 if p == Q4 and (dense or mixed_down) else p
        if dense:
            add(prefix + "ffn_up.weight", (3072, 12288), p)
            add(prefix + "ffn_down.weight", (12288, 3072), down)
            return
        if not predictor:
            add(
                prefix
                + spell(
                    "hc_moe_read.weight",
                    "ffn_shortcut_wide_res_read.weight",
                    "moe_sc_read.weight",
                ),
                (3,),
            )
        add(
            prefix
            + spell(
                "ffn_pre_exp_norm.weight",
                "ffn_shortcut_norm.weight",
                "moe_sc_norm.weight",
            ),
            (3072,),
        )
        add(prefix + "ffn_gate_inp.weight", (3072, 512))
        add(
            prefix + spell("exp_probs_b.bias", "exp_probs_b.bias", "ffn_exp_probs_b"),
            (512,),
        )
        latent = p if layout.matrix else Q8
        add(
            prefix
            + spell(
                "ffn_latent_down.weight",
                "ffn_routed_down.weight",
                "moe_down_proj.weight",
            ),
            (3072, 768),
            latent,
        )
        add(
            prefix
            + spell(
                "ffn_routed_norm.weight", "ffn_routed_norm.weight", "moe_up_norm.weight"
            ),
            (768,),
        )
        add(
            prefix
            + spell(
                "ffn_latent_up.weight", "ffn_routed_up.weight", "moe_up_proj.weight"
            ),
            (768, 3072),
            latent,
        )
        add(prefix + "ffn_up_shexp.weight", (3072, 4096), p)
        add(prefix + "ffn_down_shexp.weight", (4096, 3072), down)
        add(prefix + "ffn_up_exps.weight", (768, 4096, 512), expert)
        add(
            prefix + "ffn_down_exps.weight",
            (4096, 768, 512),
            Q6 if expert == Q4 and mixed_down else expert,
        )

    add("token_embd.weight", (3072, vocab), p)
    add("output.weight", (3072, vocab), Q6 if p == Q4 else p)
    add("output_norm.weight", (3072,))
    add(
        spell(
            "hc_head_read.weight", "wide_res_readout.weight", "output_wide_read.weight"
        ),
        (3,),
    )
    physical = 0
    for logical, (mixer, feed_forward) in enumerate(blocks):
        prefix = f"blk.{physical}."
        residual(prefix)
        add(prefix + "attn_norm.weight", (3072,))
        if mixer == "*":
            attention(prefix)
        else:
            gdp(prefix, p == Q4 and logical in Q6_V)
        if feed_forward:
            if layout.expanded and feed_forward == "-":
                physical += 1
                prefix = f"blk.{physical}."
            residual(prefix, ffn=True)
            ffn(prefix, feed_forward == "-", logical in Q6_DOWN)
        physical += 1
    if layout.expanded:
        for name in ("enorm", "hnorm", "shared_head_norm", "attn_norm"):
            add(f"mtp.{name}.weight", (3072,))
        add("mtp.eh_proj.weight", (6144, 3072), Q8)
        attention("mtp.")
        ffn("mtp.", False, predictor=True)
    assert len(result) == (1139 if layout.expanded else 1048)
    assert len({name for name, _, _ in result}) == len(result)
    return result


def gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def field(value):
    if isinstance(value, bool):
        return 7, struct.pack("<?", value)
    if isinstance(value, int):
        return 4, struct.pack("<I", value)
    if isinstance(value, float):
        return 6, struct.pack("<f", value)
    if isinstance(value, str):
        return 8, gguf_string(value)
    if isinstance(value, tuple):
        tag, values = value
    else:
        tag, _ = field(value[0])
        values = value
    if tag == 5:
        payload = struct.pack(f"<{len(values)}i", *values)
    else:
        payload = b"".join(field(v)[1] for v in values)
    return 9, struct.pack("<IQ", tag, len(values)) + payload


def write_member(path, metadata, records, pad_rank):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(records), len(metadata)))
    for key, value in metadata.items():
        kind, payload = field(value)
        header += gguf_string(key) + struct.pack("<I", kind) + payload
    offset = 0
    for name, shape, tag in records:
        block, bytes_ = ENCODINGS[tag]
        assert shape[0] % block == 0
        physical_shape = shape + (1,) * (4 - len(shape)) if pad_rank else shape
        header += (
            gguf_string(name)
            + struct.pack("<I", len(physical_shape))
            + struct.pack(f"<{len(physical_shape)}Q", *physical_shape)
            + struct.pack("<IQ", tag, offset)
        )
        offset += math.prod(shape) // block * bytes_
        offset += -offset % 32
    header += bytes(-len(header) % 32)
    assert len(header) < 128 * 1024
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate(len(header) + offset)


def write_layout(directory, layout, stock_templates):
    stock = (
        (stock_templates / layout.template).read_text(encoding="utf-8")
        if layout.template
        else None
    )
    metadata, vocab, blocks = catalog(layout, stock)
    records = tensors(layout, vocab, blocks)
    if layout.expanded:
        write_member(directory / "model.gguf", metadata, records, layout.pad_rank)
    else:
        for i, member in enumerate(
            (records[: layout.split_at], records[layout.split_at :])
        ):
            fields = dict(metadata) if i == 0 else {}
            fields.update(
                {"split.no": i, "split.count": 2, "split.tensors.count": len(records)}
            )
            write_member(
                directory / f"model-{i+1:05d}-of-00002.gguf",
                fields,
                member,
                layout.pad_rank,
            )
    # Danil's published compact header has no merges or template. This local
    # full Tekken donor only supplies its matching synthetic tokenizer for the
    # explicit override test. The model header itself remains compact.
    if layout.expanded:
        donor = dict(metadata)
        special, normal = vocabulary(layout)
        donor["tokenizer.ggml.pre"] = "tekken-num3"
        donor["tokenizer.ggml.merges"] = list(MERGES)
        donor["tokenizer.ggml.token_type"] = (5, [3] * len(special) + [1] * len(normal))
        donor["tokenizer.ggml.add_bos_token"] = True
        donor["tokenizer.ggml.add_eos_token"] = False
        write_member(directory / "tokenizer-donor.gguf", donor, [], False)


def checkpoint_arguments(folder, layout):
    if layout.expanded:
        return [folder / "model.gguf"]
    return [
        folder / "model-00001-of-00002.gguf",
        f"--gguf-part={folder / 'model-00002-of-00002.gguf'}",
    ]


def check_exports(directory, converter, linker, reflector, compiler, validator):
    """Require both epoch roots to materialize and compile for each export."""
    platforms = (
        ("amdgpu:gfx1151", "amdgpu:gfx1151"),
        ("spirv:vulkan1.3", "spirv:vulkan1.3+bda+subgroup32+reductions+hal"),
    )
    for platform, target in platforms:
        spirv = platform == "spirv:vulkan1.3"
        compiled = set()
        for layout in LAYOUTS:
            folder = directory / layout.name
            for source_format, extension in (("loom", "loom"), ("bc", "loombc")):
                run = folder / f"{platform.replace(':', '-')}-{extension}"
                run.mkdir()
                module = run / f"model.{extension}"
                config = run / "config"
                print(
                    f"Exporting {layout.name} P512/C32768 {platform} {source_format}",
                    flush=True,
                )
                subprocess.run(
                    [
                        converter,
                        *checkpoint_arguments(folder, layout),
                        f"--platform={platform}",
                        "--prefill-capacity=512",
                        "--context-capacity=32768",
                        f"--format={source_format}",
                        f"--output={module}",
                        f"--configuration-output={config}",
                    ],
                    check=True,
                )
                numeric = (config / "numeric.loom").read_text(encoding="utf-8")
                for key, value in (
                    ("loom_port.serving.token_capacity", 512),
                    ("loom_port.attention.cache_capacity", 32768),
                ):
                    if f"@{key} = {value} :" not in numeric:
                        raise AssertionError(
                            f"{layout.name}: missing configured {key}={value}"
                        )
                for root in (
                    "generated.mistral5_epoch",
                    "generated.mistral5_decode_epoch",
                ):
                    stage = run / root
                    stage.mkdir()
                    linked = stage / "linked.loombc"
                    subprocess.run(
                        [
                            linker,
                            "--mode=link",
                            "--to=bc",
                            "--require-resolved-config",
                            f"--root=@{root}",
                            f"--target={target}",
                            f"--output={linked}",
                            module,
                        ],
                        check=True,
                    )
                    subprocess.run(
                        [reflector, f"@{root}", linked],
                        env={
                            **os.environ,
                            "PARAMETER_TARGET": target,
                            "PARAMETER_KERNEL_REQUESTS": str(stage),
                        },
                        stdout=subprocess.DEVNULL,
                        check=True,
                    )
                    requests = sorted(stage.glob("[0-9]*.loombc"))
                    if not requests:
                        raise AssertionError(
                            f"{layout.name}: {root} emitted no kernels"
                        )
                    for request in requests:
                        digest = hashlib.sha256(request.read_bytes()).digest()
                        if digest in compiled:
                            continue
                        artifact = stage / ("kernel.spv" if spirv else "kernel.elf")
                        subprocess.run(
                            [
                                compiler,
                                f"--target={target}",
                                *(["--format=spirv"] if spirv else []),
                                request,
                                f"--output={artifact}",
                            ],
                            check=True,
                        )
                        if spirv:
                            subprocess.run(
                                [validator, "--target-env", "vulkan1.3", artifact],
                                check=True,
                            )
                        artifact.unlink()
                        compiled.add(digest)
                    print(f"{root}: {len(requests)} materialized requests", flush=True)


def main():
    args = sys.argv[1:]
    export = args[0] == "--export"
    if export:
        converter, stock_dir, linker, reflector, compiler, validator = map(
            Path, args[1:]
        )
    else:
        checker, converter, stock_dir = map(Path, args)
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as temporary:
        directory = Path(temporary)
        for layout in LAYOUTS:
            folder = directory / layout.name
            folder.mkdir()
            write_layout(folder, layout, stock_dir)
        if export:
            check_exports(directory, converter, linker, reflector, compiler, validator)
            return
        # Use the emitted package, including its real VM preparation, for the
        # elastic allocator's cold probes. The fixture never loads weights.
        layout = LAYOUTS[0]
        folder = directory / layout.name
        subprocess.run(
            [
                converter,
                *checkpoint_arguments(folder, layout),
                "--platform=amdgpu:gfx1151",
                "--prefill-capacity=512",
                "--context-capacity=4096",
                f"--output-dir={directory / 'elastic-prepare'}",
            ],
            check=True,
        )
        subprocess.run(
            [checker],
            env={**os.environ, "NEMOCHONK_FIXTURES": str(directory)},
            check=True,
        )
        for layout in LAYOUTS:
            folder = directory / layout.name
            override = (
                [f"--chat-template-file={stock_dir / 'c343f261.jinja'}"]
                if layout.expanded
                else []
            )
            primary = folder / (
                "model.gguf" if layout.expanded else "model-00001-of-00002.gguf"
            )
            subprocess.run(
                [
                    converter,
                    primary,
                    "--check-control",
                    f"--tokenizer={folder / 'tokenizer.json'}",
                    *override,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
