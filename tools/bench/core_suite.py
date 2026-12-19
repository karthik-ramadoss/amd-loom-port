#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Production-linked composed operation subjects used by loom-bench."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class CoreCase:
    name: str
    family: str
    phase: str
    module_text: str
    module_bc: str
    scenario: str
    benchmark: str
    boundary: str
    codec: str = ""
    rows: int = 0
    head_size: int = 0
    gqa: int = 0
    kv: int = 0
    top_k: int = 0
    flops: int = 0
    bytes_touched: int = 0
    cache_displaced: bool = False
    configs: tuple[str, ...] = ()


def _case(name, family, phase, module, scenario, boundary, **kwargs):
    benchmark = kwargs.pop("benchmark", "bench_" + scenario.removesuffix(".witness"))
    return CoreCase(
        name=name,
        family=family,
        phase=phase,
        module_text=module,
        module_bc=module.replace("_text", "_bc"),
        scenario=scenario,
        benchmark=benchmark,
        boundary=boundary,
        **kwargs,
    )


CORE_CASES = (
    _case(
        "qkv_q4k_prefill_m512",
        "projection",
        "prefill",
        "//lib/programs/projection/testing/matrix:core_qkv_smoke_text",
        "prefill_core_q4k_qkv_m512_norm_qkv_policy.witness",
        "rmsnorm -> Q/K/V projection -> three destination writes",
        benchmark="bench_prefill_core_q4k_qkv_m512_norm_qkv_policy",
        codec="Q4_K/Q6_K",
        rows=512,
        flops=2 * 512 * 1024 * 1536,
        bytes_touched=1024 * 1536,
        cache_displaced=True,
    ),
    _case(
        "matrix_q8_prefill_m512_k288_n768",
        "projection",
        "prefill",
        "//lib/programs/projection/testing/matrix:regular_tail_text_test_module",
        "regular_tail_q8_m512_k288_n768_a512",
        "F32 activation -> Q8_0 projection -> destination write",
        codec="Q8_0",
        rows=512,
        flops=2 * 512 * 288 * 768,
        bytes_touched=512 * (288 + 768) * 4 + 768 * 9 * 34,
    ),
    _case(
        "matrix_q4k_decode",
        "projection",
        "decode",
        "//lib/programs/projection/testing/matrix:dense_small_row_text_test_module",
        "dense_ordinary_p0_q12_c1_a1_k256_n256_complete_explicit",
        "F32 activation -> compatible Q8 staging -> Q4_K product -> output",
        codec="Q4_K",
        rows=1,
        flops=2 * 256 * 256,
        bytes_touched=256 * 144,
        cache_displaced=True,
    ),
    _case(
        "matrix_q5k_decode",
        "projection",
        "decode",
        "//lib/programs/projection/testing/matrix:dense_small_row_text_test_module",
        "dense_ordinary_p1_q13_c1_a1_k256_n13_complete_explicit",
        "F32 activation -> canonical Q8 staging -> Q5_K product -> output",
        codec="Q5_K",
        rows=1,
        flops=2 * 256 * 13,
        bytes_touched=256 * 13,
        cache_displaced=True,
    ),
    _case(
        "matrix_q6k_decode",
        "projection",
        "decode",
        "//lib/programs/projection/testing/matrix:dense_small_row_text_test_module",
        "dense_ordinary_p0_q14_c16_a9_k256_n256_complete_explicit",
        "F32 activation -> compatible Q8 staging -> Q6_K product -> output",
        codec="Q6_K",
        rows=16,
        flops=2 * 9 * 256 * 256,
        bytes_touched=256 * 210,
        cache_displaced=True,
    ),
    _case(
        "matrix_bf16_decode",
        "projection",
        "decode",
        "//lib/programs/projection/testing:bf16_rows_text_test_module",
        "bf16_rows_r1_k128_n7_c1_p1.witness",
        "F32 activation -> public BF16 projection -> destination write",
        benchmark="bench_bf16_rows_r1_k128_n7_c1_p1.witness",
        codec="BF16",
        rows=1,
        flops=2 * 128 * 7,
        bytes_touched=128 * 7 * 2,
        cache_displaced=True,
    ),
    _case(
        "matrix_bf16_prefill",
        "projection",
        "prefill",
        "//lib/programs/projection/testing:bf16_rows_text_test_module",
        "bf16_rows_r64_k128_n7_c64_p64.witness",
        "F32 activation -> public BF16 projection -> destination write",
        benchmark="bench_bf16_rows_r64_k128_n7_c64_p64.witness",
        codec="BF16",
        rows=64,
        flops=2 * 64 * 128 * 7,
        bytes_touched=64 * 128 * 4 + 128 * 7 * 2,
    ),
    _case(
        "matrix_q1_decode_k2048",
        "projection",
        "decode",
        "//lib/kernels/projection/testing/q1:role_subjects_text_test_module",
        "q1_role_c1_a1_k2048_n1024_complete",
        "F32 activation -> canonical Q8 staging -> Q1 product -> output",
        codec="Q1_0",
        rows=1,
        flops=2 * 2048 * 1024,
        bytes_touched=2048 * 1024 * 18 // 128,
        cache_displaced=True,
    ),
    _case(
        "matrix_q1_decode_k2560",
        "projection",
        "decode",
        "//lib/kernels/projection/testing/q1:role_subjects_text_test_module",
        "q1_role_c1_a1_k2560_n1024_complete",
        "F32 activation -> canonical Q8 staging -> Q1 product -> output",
        codec="Q1_0",
        rows=1,
        flops=2 * 2560 * 1024,
        bytes_touched=2560 * 1024 * 18 // 128,
        cache_displaced=True,
    ),
    *(
        _case(
            f"matrix_q1_decode_k{width}_n{columns}",
            "projection",
            "decode",
            "//lib/kernels/projection/testing/q1:role_subjects_text_test_module",
            f"q1_role_c1_a1_k{width}_n{columns}_complete",
            "F32 activation -> canonical Q8 staging -> Q1 product -> output",
            codec="Q1_0",
            rows=1,
            flops=2 * width * columns,
            bytes_touched=width * columns * 18 // 128,
            cache_displaced=True,
        )
        for width, columns in ((2048, 6144), (2560, 1536))
    ),
    _case(
        "matrix_q4k_prefill",
        "projection",
        "prefill",
        "//lib/programs/projection/testing/matrix:q8_bulk_text_test_module",
        "q8_projection_p1_q12_r128_a128_candidate",
        "F32 activation -> canonical Q8 staging -> Q4_K product -> output",
        codec="Q4_K",
        rows=128,
        cache_displaced=True,
    ),
    _case(
        "matrix_q6k_prefill",
        "projection",
        "prefill",
        "//lib/programs/projection/testing/matrix:q8_bulk_text_test_module",
        "q8_projection_p1_q14_r128_a128_candidate",
        "F32 activation -> canonical Q8 staging -> Q6_K product -> output",
        codec="Q6_K",
        rows=128,
        cache_displaced=True,
    ),
    *(
        _case(
            f"matrix_{codec.lower()}_prefill_m512",
            "projection",
            "prefill",
            f"//lib/programs/projection/testing/matrix:lowbit_prefill_{tag}_text_test_module",
            f"lowbit_q{tag}_tiled_t512_a512_k1024_n128.witness",
            "F32 activation -> scaled F16 staging -> WMMA projection -> F32 output",
            codec=codec,
            rows=512,
            flops=2 * 512 * 1024 * 128,
            bytes_touched=1024 * 128 * wire_bytes // block,
            cache_displaced=True,
        )
        for codec, tag, block, wire_bytes in (
            ("Q2_K", 10, 256, 84),
            ("IQ3_XXS", 18, 256, 98),
            ("Q2_0", 42, 64, 18),
        )
    ),
    _case(
        "attention_h64_gqa4_prefill_kv512",
        "attention",
        "prefill",
        "//lib/kernels/attention/testing/flash_h64_h128:gqa4_h64_role_text_test_module",
        "candidate_c32_a17_n17_b240_channels",
        "prepared query -> production flash attention -> destination write",
        rows=32,
        head_size=64,
        gqa=4,
        kv=512,
    ),
    _case(
        "attention_h128_gqa3_prefill_kv512",
        "attention",
        "prefill",
        "//lib/kernels/attention/testing/flash_h64_h128:first_case_text_test_module",
        "candidate_c32_a32_n32_b256",
        "prepared query -> production flash attention -> destination write",
        rows=32,
        head_size=128,
        gqa=3,
        kv=512,
    ),
    _case(
        "attention_h128_gqa4_prefill_kv512",
        "attention",
        "prefill",
        "//lib/kernels/attention/testing/flash_h64_h128:gqa4_h128_role_text_test_module",
        "candidate_c32_a17_n17_b240_channels",
        "prepared query -> production flash attention -> destination write",
        rows=32,
        head_size=128,
        gqa=4,
        kv=512,
    ),
    _case(
        "attention_h256_gqa2_prefill_kv2048_c64",
        "attention",
        "prefill",
        "//lib/kernels/attention/testing/h512_tiled:h256_primary_benchmarks_text_test_module",
        "selected_h256_primary_c64_n64_b1088_mixed_p1",
        "prepared query/cache -> production tiled attention -> destination write",
        rows=64,
        head_size=256,
        gqa=2,
        kv=2048,
    ),
    _case(
        "attention_h256_gqa2_prefill_kv2048_c128",
        "attention",
        "prefill",
        "//lib/kernels/attention/testing/h512_tiled:h256_primary_benchmarks_text_test_module",
        "selected_h256_primary_c128_n128_b1088_mixed_p1",
        "prepared query/cache -> production tiled attention -> destination write",
        rows=128,
        head_size=256,
        gqa=2,
        kv=2048,
    ),
    _case(
        "attention_h256_gqa4_decode_kv32",
        "attention",
        "decode",
        "//lib/kernels/attention/testing/wide_decode:qwen_prepared_short_hot_module_text",
        "qwen_prepared_q8_short_hot_candidate",
        "prepared query/cache -> production Qwen attention -> destination write",
        rows=1,
        head_size=256,
        gqa=4,
        kv=32,
        cache_displaced=True,
    ),
    _case(
        "attention_h256_gqa4_decode_kv2048",
        "attention",
        "decode",
        "//lib/kernels/attention/testing/wide_decode:qwen_prepared_long_module_text",
        "qwen_prepared_q8_long_candidate",
        "prepared query/cache -> production Qwen attention -> destination write",
        rows=1,
        head_size=256,
        gqa=4,
        kv=2048,
        cache_displaced=True,
    ),
    _case(
        "attention_h512_gqa8_decode_kv512",
        "attention",
        "decode",
        "//lib/kernels/attention/testing/h512:split_g2_k512_text_test_module",
        "attention_g2_c128_a1_count1_p511_paged1",
        "prepared query/cache -> production padded attention -> destination write",
        rows=1,
        head_size=512,
        gqa=8,
        kv=512,
        cache_displaced=True,
    ),
    _case(
        "attention_h512_gqa8_decode_kv2048",
        "attention",
        "decode",
        "//lib/kernels/attention/testing/h512:split_g2_k2048_text_test_module",
        "attention_g2_c128_a1_count1_p2047_paged1",
        "prepared query/cache -> production padded attention -> destination write",
        rows=1,
        head_size=512,
        gqa=8,
        kv=2048,
        cache_displaced=True,
    ),
    *(
        _case(
            f"moe_{phase}_{codec}_top{top_k}",
            "moe",
            phase,
            "//lib/kernels/experts/testing:core_benchmark_text_test_module",
            f"core_moe_{phase}_{codec}_top{top_k}",
            "activation preparation -> gate/up -> SwiGLU -> down -> weighted destination",
            codec={"q4k": "Q4_K", "q8": "Q8_0", "mxfp4": "MXFP4"}[codec],
            rows=1 if phase == "decode" else 17,
            top_k=top_k,
            cache_displaced=True,
        )
        for phase in ("decode", "prefill")
        for top_k, codec in ((4, "q4k"), (8, "q8"))
    ),
    *(
        _case(
            f"moe_{phase}_mxfp4_top4",
            "moe",
            phase,
            "//lib/kernels/experts/testing:benchmark_mxfp4_text",
            f"dense_mxfp4_selected_c{rows}_a{rows}",
            "activation preparation -> MXFP4 gate/up -> SwiGLU -> down -> weighted destination",
            benchmark=f"bench_mxfp4_selected_c{rows}",
            codec="MXFP4",
            rows=rows,
            top_k=4,
            cache_displaced=True,
        )
        for phase, rows in (("decode", 1), ("prefill", 17))
    ),
    _case(
        "gdn_h48_decode",
        "recurrent",
        "decode",
        "//lib/kernels/qwen/gdn/testing:packet_48_text_test_module",
        "gdn_packet_h48_r1_c1_n1_z0_fused",
        "QKV staging -> convolution/recurrent update -> destination write",
        rows=1,
        head_size=48,
    ),
    _case(
        "gdn_h48_prefill",
        "recurrent",
        "prefill",
        "//lib/kernels/qwen/gdn/testing:packet_48_text_test_module",
        "gdn_packet_h48_r17_c32_n17_z0_fused",
        "QKV staging -> convolution/recurrent update -> destination write",
        rows=17,
        head_size=48,
    ),
    _case(
        "gdn_h64_decode",
        "recurrent",
        "decode",
        "//lib/kernels/qwen/gdn/testing:packet_64_text_test_module",
        "gdn_packet_h64_r1_c1_n1_z0_fused",
        "QKV staging -> convolution/recurrent update -> destination write",
        rows=1,
        head_size=64,
    ),
    _case(
        "rmsnorm_rope_decode",
        "recurrent",
        "decode",
        "//lib/kernels/decoder/testing:qk_shared_text_test_module",
        "qk.shared.one.candidate.case",
        "RMSNorm -> RoPE/QK preparation -> F16 KV destination publication",
        benchmark="bench_qk_one_candidate",
        rows=1,
        head_size=128,
    ),
    _case(
        "rmsnorm_rope_prefill",
        "recurrent",
        "prefill",
        "//lib/kernels/decoder/testing:qk_shared_text_test_module",
        "qk.shared.full128.candidate.case",
        "RMSNorm -> RoPE/QK preparation -> F16 KV destination publication",
        benchmark="bench_qk_full128_candidate",
        rows=128,
        head_size=128,
    ),
    _case(
        "shortconv7_prefill",
        "recurrent",
        "prefill",
        "//lib/kernels/convolution/testing:shortconv_text_test_module",
        "shortconv.wide2048.fresh",
        "input/state staging -> shortconv7 -> state and output destinations",
        benchmark="bench_shortconv_wide2048_fresh",
        rows=5,
    ),
    _case(
        "shortconv3_decode",
        "recurrent",
        "decode",
        "//lib/kernels/convolution/testing:shortconv3_text_test_module",
        "shortconv3.n1_base37",
        "input/state staging -> shortconv3 -> state and output destinations",
        benchmark="bench_shortconv3_n1_base37",
        rows=1,
    ),
)


LOWBIT_WIDTH = 4096
LOWBIT_COLUMNS = 4096


def lowbit_shape(tag):
    # Bonsai 1.7B attention query and output projection geometry.
    return (2048, 2048) if tag == 41 else (LOWBIT_WIDTH, LOWBIT_COLUMNS)


# GGML tag, format name, values per wire block, bytes per wire block.
LOWBIT_FORMATS = (
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (23, "IQ4_XS", 256, 136),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (18, "IQ3_XXS", 256, 98),
    (22, "IQ2_S", 256, 82),
    (17, "IQ2_XS", 256, 74),
    (16, "IQ2_XXS", 256, 66),
    (29, "IQ1_M", 256, 56),
    (19, "IQ1_S", 256, 50),
    (41, "Q1_0", 128, 18),
    (42, "Q2_0", 64, 18),
)
LOWBIT_CASES = tuple(
    _case(
        f"matrix_{codec.lower()}_decode",
        "projection",
        "decode",
        "//lib/programs/projection/testing/matrix:lowbit_decode_text",
        f"lowbit_decode_q{tag}",
        "F32 activation -> canonical Q8 staging -> packed matvec -> output",
        codec=codec,
        rows=1,
        flops=2 * k * n,
        bytes_touched=k // block * stride * n,
        cache_displaced=True,
    )
    for tag, codec, block, stride in LOWBIT_FORMATS
    for k, n in (lowbit_shape(tag),)
)
ROUTED_CASES = (
    *(
        _case(
            f"kda_split_h4_d64_r{rows}_kv{position}",
            "recurrent",
            "decode" if rows == 1 else "prefill",
            "//tools/bench:kda_routed_text",
            f"kda_split_h4_d64_r{rows}_kv{position}",
            "short Q/K/V convolution -> vector decay -> output and state publication",
            rows=rows,
            head_size=64,
            kv=position,
            # Portable boundary model: one history/state read and write, plus
            # row operands. Internal state rereads are implementation-dependent.
            bytes_touched=4
            * (2 * 4 * 64**2 + 6 * 4 * 64 * 2 + rows * (6 * 4 * 64 + 4)),
        )
        for rows, position in ((512, 0), (1, 512), (1, 2048))
    ),
    *(
        _case(
            f"bailing_router_r{rows}",
            "moe",
            "decode" if rows == 1 else "prefill",
            f"//tools/bench:bailing_router_r{rows}_text",
            f"bailing_router_r{rows}",
            "F32 routing projection -> sigmoid and correction -> grouped top-k",
            rows=rows,
            top_k=4,
            flops=2 * rows * 2048 * 512,
            bytes_touched=4 * (2048 * 512 + 512 + rows * (2048 + 8)),
        )
        for rows in (1, 512)
    ),
    *(
        _case(
            f"{section}_r{rows}",
            "moe",
            "decode" if rows == 1 else "prefill",
            f"//tools/bench:{section}_r{rows}_text",
            f"{section}_r{rows}",
            "selected IDs -> indexed SwiGLU and down projection -> weighted output",
            codec="Q4_K",
            rows=rows,
            top_k=top,
            flops=6 * rows * hidden * width * top,
            bytes_touched=(
                3 * hidden * width * 144 // 256 * min(rows * top, experts)
                + 8 * rows * (hidden + top)
            ),
        )
        for section, hidden, width, experts, top in (
            ("bailing_experts", 2048, 512, 512, 4),
            ("mixtral_experts", 4096, 14336, 8, 2),
        )
        for rows in (1, 512)
    ),
)

LONG_ATTENTION_SHAPES = (
    ("h64g4", 64, 16, 4, 0),
    ("h128g4", 128, 16, 4, 0),
    ("h128g8", 128, 16, 2, 0),
    ("h256g4", 256, 16, 4, 0),
    ("mla", 576, 16, 1, 512),
)
LONG_ATTENTION_CONTEXTS = (512, 2048, 8192, 16384)
LONG_ATTENTION_CONFIGS = (
    "llm.platform.attention.direct_flash2=1",
    "llm.platform.attention.grouped_h128_decode=1",
    "loom_port.attention.grouped_h128_gqa7=1",
)


def _long_attention_case(geometry, rows, kv):
    family, head, qh, kh, rank = geometry
    name = f"{family}_t{rows}_kv{kv}"
    # Decode's KV includes the current token. Prefill's KV is the prefix.
    visible = kv if rows == 1 else kv + rows
    causal_pairs = rows * (2 * visible - rows + 1) // 2
    return _case(
        name,
        "attention",
        "decode" if rows == 1 else "prefill",
        "//tools/bench:long_attention_text",
        name,
        (
            "latent key publication -> absorbed attention -> F32 output"
            if rank
            else "published F16 K/V -> paged causal attention -> F32 output"
        ),
        rows=rows,
        head_size=head,
        gqa=qh // kh if not rank else 0,
        kv=kv,
        flops=2 * qh * (head + (rank or head)) * causal_pairs,
        # Unique cache payload, excluding query/output and internal rereads.
        bytes_touched=(2 * head if rank else 4 * head * kh) * visible,
        cache_displaced=True,
        configs=LONG_ATTENTION_CONFIGS,
    )


LONG_ATTENTION_CASES = tuple(
    _long_attention_case(geometry, rows, kv)
    for geometry in LONG_ATTENTION_SHAPES
    for rows in (1, 512)
    for kv in LONG_ATTENTION_CONTEXTS
)

SUITES = {
    "core": CORE_CASES,
    "lowbit": LOWBIT_CASES,
    "routed": ROUTED_CASES,
    "long-attention": LONG_ATTENTION_CASES,
}


def select_cases(pattern=None, *, suite="core"):
    cases = SUITES[suite]
    if not pattern:
        return list(cases)
    expression = re.compile(pattern)
    return [case for case in cases if expression.search(case.name)]


def module_targets(form="text", *, suite="core"):
    attribute = "module_text" if form == "text" else "module_bc"
    return sorted({getattr(case, attribute) for case in SUITES[suite]})
