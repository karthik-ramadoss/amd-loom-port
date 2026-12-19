# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Finite actual-GGUF epoch equivalence/ownership gate, without a math oracle.

Consume emit_epoch_validation outputs at T8/C64 (Gemma: local window +64). Compare B0/S0 and B2/S7
with the same logical inputs, position and persistent state; then continuation,
reset and no-output. Source/bytecode, full state, active residuals and output
slots must match bitwise. Run only in the coordinator's isolated venv/GPU lane.
The Mellum/Laguna opt-in window contract compares slots within each root;
partitioned singleton and sequential full-row attention need not match bitwise.
The opt-in Qwen specialization mode uses actual T128/C512 geometry, poisoned
unconsumed residual rows, mapped-page boundaries and dependent mixed epochs.
"""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import site
import signal
import struct
import subprocess
import sys

from epoch_validation_state import MappedState, h, state_differences, state_digest
from epoch_validation_profiles import (
    lfm3_state_layout,
    mellum_prefill_validation_mode,
    laguna_prefill_validation_mode,
    qwen2vl_prefill_validation_mode,
    minicpm3_prefill_validation_mode,
    phi3_prefill_validation_mode,
    muse_prefill_validation_mode,
    lfm3_validation_mode,
    lfm3_attention_windows,
    lfm3_expired_local_ranges,
    lfm3_restore_injected_copy,
)
from epoch_validation_witness import gemma_window_witness
from epoch_validation_regimes import (
    run_stateful_regime,
    run_stateful_shapes_preflight,
    run_grown_shape_epochs,
)
from epoch_validation_continuation import (
    run_plain_prefill,
    run_singleton_late_history,
    run_phi_late_history,
    run_lfm3_window_continuation,
    run_llama_continuation,
)


def main():
    def interrupt(signum, _frame):
        # subprocess.run kills and waits for its owned child when unwinding.
        # Further cancellation must not interrupt that cleanup before lease exit.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise InterruptedError(f"epoch validation interrupted by signal {signum}")

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitted", "gguf", "reflector", "observer", "output", "gpu-lock"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--specialized-qwen",
        action="store_true",
        help="actual T128/C512 whole-state specialization cases",
    )
    parser.add_argument(
        "--decode-root",
        default="",
        help="candidate one-row root; omit for original-reference run",
    )
    parser.add_argument(
        "--ordinary-shapes",
        action="store_true",
        help="exercise shared ordinary shape roots with retained maxT storage",
    )
    parser.add_argument(
        "--ordinary-offsets-only",
        action="store_true",
        help="bounded retained-backing B2/N3 bucket witness without repeating the shape sequence",
    )
    parser.add_argument(
        "--ordinary-shapes-reference",
        action="store_true",
        help="run the shared shape sequence through original prefill/decode roots",
    )
    parser.add_argument(
        "--stateful-shapes-preflight",
        action="store_true",
        help="bounded paired short/maxT persistent-state checkpoint before wider stateful qualification",
    )
    parser.add_argument(
        "--stateful-regime-diagnostic",
        action="store_true",
        help="bounded same-arithmetic bucket pairs and chronological decode witness",
    )
    parser.add_argument(
        "--stateful-regime-validation",
        action="store_true",
        help="remaining same-regime split/history/reset and inactive-state witnesses",
    )
    parser.add_argument(
        "--ordinary-short-benchmarks-only",
        action="store_true",
        help="time only the existing N3/9/33 complete epoch cases after qualification",
    )
    parser.add_argument(
        "--benchmark-tool",
        type=Path,
        help="optional pinned loom-benchmark for qualified short-row comparisons",
    )
    parser.add_argument(
        "--benchmark-linker",
        type=Path,
        help="matching loom-link for benchmark fixture composition",
    )
    parser.add_argument(
        "--source-module",
        type=Path,
        help="explicit original SOURCE product with emitted layout",
    )
    parser.add_argument(
        "--bytecode-module",
        type=Path,
        help="explicit original bytecode product with emitted layout",
    )
    parser.add_argument(
        "--phi-late-history",
        action="store_true",
        help="bounded full-model Phi late history, append and sensitivity checks",
    )
    parser.add_argument(
        "--phi-preflight",
        action="store_true",
        help="execute just the first bounded late Phi query in each form",
    )
    parser.add_argument(
        "--singleton-late-history",
        action="store_true",
        help="bounded T8/C4096 singleton feedback/reset for Llama/Qwen2/Phi3 and GPT-OSS sinks",
    )
    parser.add_argument(
        "--same-root-window",
        "--mellum-singleton-window",
        dest="same_root_window",
        action="store_true",
        help="Mellum/Laguna bitwise window/state equality across slots within each singleton and full root",
    )
    parser.add_argument(
        "--mellum-prefill-window",
        action="store_true",
        help="bounded Mellum P32/C1152 window prefill and dependent state checks",
    )
    parser.add_argument(
        "--laguna-prefill-window",
        action="store_true",
        help="bounded Laguna P32/C640 window prefill and dependent state checks",
    )
    parser.add_argument(
        "--llama-continuation",
        action="store_true",
        help="actual Llama P128/C512 three-chunk continuation and predicted feedback",
    )
    parser.add_argument(
        "--lfm3-window-continuation",
        action="store_true",
        help="actual LFM3 P128/C512 window expiry, feedback/reset and expired local KV invariance",
    )
    parser.add_argument(
        "--qwen2vl-prefill",
        action="store_true",
        help="bounded Qwen2VL P32/C512 same-root bulk state and offset checks",
    )
    parser.add_argument(
        "--minicpm3-prefill",
        action="store_true",
        help="bounded MiniCPM3 P32/C512 same-root bulk state and offset checks",
    )
    parser.add_argument(
        "--phi3-prefill",
        action="store_true",
        help="bounded Phi3 P32/C512 same-root bulk state and offset checks",
    )
    parser.add_argument(
        "--muse-prefill",
        action="store_true",
        help="bounded Muse P32/C512 complete-chunk same-root state checks",
    )
    parser.add_argument("--execution-timeout", type=float, default=420)
    args = parser.parse_args()
    assert args.execution_timeout > 0
    assert bool(args.benchmark_tool) == bool(args.benchmark_linker)
    assert not args.benchmark_tool or (
        args.ordinary_shapes and not args.ordinary_shapes_reference
    )
    assert not args.ordinary_offsets_only or (
        args.ordinary_shapes and not args.ordinary_shapes_reference
    )
    assert not args.ordinary_shapes_reference or args.ordinary_shapes
    assert not args.stateful_shapes_preflight or (
        args.ordinary_shapes and not args.ordinary_shapes_reference
    )
    assert not args.stateful_regime_diagnostic or (
        args.ordinary_shapes
        and not args.ordinary_shapes_reference
        and not args.stateful_shapes_preflight
        and not args.benchmark_tool
    )
    assert not args.stateful_regime_validation or (
        args.ordinary_shapes
        and not args.ordinary_shapes_reference
        and not args.stateful_shapes_preflight
        and not args.stateful_regime_diagnostic
        and not args.benchmark_tool
    )
    assert not args.ordinary_short_benchmarks_only or (
        args.benchmark_tool
        and not args.stateful_regime_diagnostic
        and not args.stateful_regime_validation
        and not args.stateful_shapes_preflight
    )
    assert not args.phi_preflight or args.phi_late_history
    assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE
    assert sys.byteorder == "little"
    assert not os.environ.get("PYTHONPATH") and not os.environ.get("PYTHONHOME")
    # Keep all dependent SOURCE/BC captures in one canonical GPU lane through
    # owned child shutdown; a per-capture lease can split this comparison across
    # unrelated long-running benchmark campaigns.
    with args.gpu_lock.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        validate(args)


def validate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    layout = json.loads((args.emitted / "layout.json").read_text())
    family = layout["family"]
    assert family in (
        "llama",
        "qwen35",
        "qwen35moe",
        "gemma3",
        "gemma4",
        "qwen3",
        "qwen2",
        "phi3",
        "minicpm3",
        "mellum",
        "laguna",
        "flint",
        "gpt-oss",
        "muse-glimmer",
        "qwen2vl",
        "qwen3vl",
        "smollm3",
        "mistral3",
        "spark2_5",
        "lfm3",
    )
    mellum_prefill_validation_mode(args, layout)
    laguna_prefill_validation_mode(args, layout)
    qwen2vl_prefill_validation_mode(args, layout)
    minicpm3_prefill_validation_mode(args, layout)
    phi3_prefill_validation_mode(args, layout)
    muse_prefill_validation_mode(args, layout)
    plain_prefill = (
        args.qwen2vl_prefill
        or args.minicpm3_prefill
        or args.phi3_prefill
        or args.muse_prefill
    )
    prefill_window = args.mellum_prefill_window or args.laguna_prefill_window
    lfm3 = family == "lfm3"
    assert not args.lfm3_window_continuation or lfm3
    if lfm3:
        lfm3_validation_mode(args, layout)
    qwen = family in ("qwen35", "qwen35moe")
    shape_family = "qwen" if qwen else family
    gemma = family == "gemma3"
    routed_window = family in ("mellum", "laguna", "muse-glimmer", "spark2_5")
    flint = family == "flint"
    gptoss = family == "gpt-oss"
    context = layout["context"]
    gemma4 = family == "gemma4"
    windowed = gemma or routed_window or flint or gptoss or (gemma4 and context > 1024)
    local_window = max(layout["layer_windows"]) if windowed else 0
    pool_capacity = (context + 63) // 64 * 64
    assert family == "phi3" or pool_capacity == context
    assert not args.phi_late_history or (family == "phi3" and context >= 4097)
    if args.singleton_late_history:
        assert family in ("llama", "qwen2", "phi3", "gpt-oss") and not qwen
        assert windowed == gptoss
        assert context == 4096 and layout["tokens"] == 8
        assert args.decode_root and args.decode_root == layout["decode_root"]
        assert not args.ordinary_shapes and not args.specialized_qwen
        assert not args.ordinary_offsets_only and not args.phi_late_history
        assert not args.benchmark_tool

    if args.same_root_window:
        assert family in ("mellum", "laguna")
        assert layout["tokens"] == (32 if prefill_window else 8)
        assert context == (1152 if family == "mellum" else 640)
        assert args.decode_root and args.decode_root == layout["decode_root"]
        assert not args.ordinary_shapes and not args.specialized_qwen
        assert not args.phi_late_history and not args.singleton_late_history
        assert not args.llama_continuation and not args.benchmark_tool

    tokens_capacity = layout["tokens"]
    if args.llama_continuation:
        assert family == "llama" and tokens_capacity == 128 and context == 512
        assert (
            not args.specialized_qwen
            and not args.ordinary_shapes
            and not args.phi_late_history
        )
        assert args.decode_root == layout["decode_root"]
    elif plain_prefill:
        assert tokens_capacity == 32 and context == 512
    elif prefill_window:
        assert tokens_capacity == 32
        assert (family, context) in (("mellum", 1152), ("laguna", 640))
    elif (
        lfm3
        or args.specialized_qwen
        or (args.ordinary_shapes and tokens_capacity == 128)
    ):
        assert lfm3 or (
            qwen
            if args.specialized_qwen
            else qwen
            or family
            in ("qwen2", "qwen3", "llama", "gemma3", "smollm3", "qwen3vl", "mistral3")
        )
        assert tokens_capacity == 128
        assert context == (local_window + 64 if gemma else 512)
        assert not args.decode_root or args.decode_root == layout["decode_root"]
    elif not args.singleton_late_history:
        assert tokens_capacity in ((8, 17) if gemma4 else (8,))
        assert (
            (64 <= context <= 131072 if family == "phi3" else context in (64, 4096))
            if family in ("phi3", "minicpm3", "gemma4")
            else context
            == (
                (local_window + 127) // 64 * 64
                if flint or gptoss
                else (
                    local_window + (64 if family == "muse-glimmer" else 128)
                    if routed_window
                    else local_window + 64 if gemma else 64
                )
            )
        )
        assert not args.decode_root or args.decode_root == layout["decode_root"]
    hidden = layout["hidden"]
    assert not args.ordinary_shapes or args.decode_root
    assert not args.stateful_shapes_preflight or (qwen and tokens_capacity == 128)
    assert not (args.stateful_regime_diagnostic or args.stateful_regime_validation) or (
        qwen and tokens_capacity == 128
    )
    facts = {
        key: int(value)
        for key, value in re.findall(
            r"config.def @([\w.-]+) = (\d+) :",
            (args.emitted / "configuration.loom").read_text(),
        )
    }
    if lfm3:
        state_begin, kv_begin, state_bytes, plane_count, plane_token_bytes = (
            lfm3_state_layout(facts, tokens_capacity, context, hidden)
        )
        assert 2 * layout["attention_layers"] == plane_count
        assert (
            layout["attention_layers"] + layout["convolution_layers"]
            == facts["loom_port.model.layer_count"]
        )
        residual_bytes = tokens_capacity * hidden * 4
        metadata_bytes = 2064
        map_origin = facts["loom_port.attention.map_origin"]
        eos = facts["loom_port.publication.terminal_id"]
        vocabulary = facts["loom_port.model.vocabulary_size"]
        gdn_end = kv_begin
        if args.lfm3_window_continuation:
            lfm3_windows = lfm3_attention_windows(layout, facts)
    elif qwen:
        state_begin = facts["loom_port.serving.recurrent_origin"]
        kv_begin = facts["loom_port.attention.cache_base"]
        state_bytes = kv_begin + context * facts["qwen.model.target_kv_token_bytes"]
        residual_bytes = facts["qwen.model.hidden_capacity_bytes"]
        metadata_bytes = 4192
        map_origin = facts["loom_port.attention.map_origin"]
        eos = 0  # Qwen numerical publication returns the raw selected token.
        vocabulary = facts["loom_port.model.vocabulary_size"]
        plane_count = facts["qwen.model.target_kv_planes"]
        plane_token_bytes = facts["qwen.model.kv_plane_token_bytes"]
        gdn_end = state_begin + facts["loom_port.serving.recurrent_bytes"]
    else:
        prefix = (
            "loom_port"
            if "loom_port.attention.cache_base" in facts
            else (
                "qwen3"
                if flint or gptoss or family == "qwen3vl"
                else "qwen2" if family == "qwen2vl" else "gemma3" if gemma else family
            )
        )
        if gemma4:
            state_begin = kv_begin = facts["loom_port.serving.cache_base"]
            state_bytes = facts["gemma4.model.cache_bytes"]
            residual_bytes = tokens_capacity * hidden * 4
            metadata_bytes = 2064
            map_origin = facts["loom_port.attention.map_origin"]
            eos = facts["loom_port.publication.terminal_id"]
            vocabulary = facts["loom_port.model.vocabulary_size"]
            plane_count = 2 * facts["loom_port.model.layer_count"]
            plane_token_bytes = 2 * facts["gemma4.model.padded_kv_width"]
            gdn_end = state_begin
        else:
            state_begin = kv_begin = facts[prefix + ".attention.cache_base"]
            state_bytes = (
                kv_begin
                + 4
                * facts[prefix + ".model.layer_count"]
                * pool_capacity
                * facts[prefix + ".model.kv_size"]
            )
            residual_bytes = tokens_capacity * hidden * 4
            metadata_bytes = 2064
            map_origin = facts[prefix + ".attention.map_origin"]
            eos = (
                facts["loom_port.publication.terminal_id"]
                if prefix == "loom_port"
                else (
                    facts[family + ".publication.eos_id"]
                    if flint or family in ("minicpm3", "smollm3", "spark2_5")
                    else facts[
                        (
                            family
                            if family in ("qwen2vl", "qwen3vl", "gpt-oss")
                            else prefix
                        )
                        + ".publication.end_turn_id"
                    ]
                )
            )
            vocabulary = facts[prefix + ".model.vocabulary_size"]
            plane_count = 2 * facts[prefix + ".model.layer_count"]
            plane_token_bytes = 2 * facts[prefix + ".model.kv_size"]
            gdn_end = state_begin
    plane_owned_bytes = [plane_token_bytes] * plane_count
    if gemma4:
        layer_count = plane_count // 2
        shared = layout.get("shared_kv_layers", 0)
        dense_inputs = layout.get("layer_input_width", 0) != 0
        if dense_inputs:
            assert hidden == 2560 and layer_count == 42 and plane_token_bytes == 2048
            assert layout["layer_input_width"] == 256 and shared == 18
        else:
            assert hidden == 2816 and layer_count == 30 and plane_token_bytes == 4096
            assert shared == 0
        local_window = 512 if dense_inputs else 1024
        assert layout["layer_windows"] == [
            local_window if i % 6 != 5 else 0 for i in range(layer_count)
        ]
        assert layout["layer_kv_widths"] == [
            (512 if dense_inputs else 2048) if i % 6 != 5 else 1024
            for i in range(layer_count)
        ]
        assert layout["layer_rope_bases"] == [
            10000 if i % 6 != 5 else 1000000 for i in range(layer_count)
        ]
        assert state_bytes == kv_begin + plane_count * pool_capacity * plane_token_bytes
        # Reserved consumer planes are never written; their reads alias the
        # compatible producer. Preserve the entire reserved/tail region.
        plane_owned_bytes = [
            2 * w if i < layer_count - shared else 0
            for i, w in enumerate(layout["layer_kv_widths"])
            for _ in range(2)
        ]
    if family == "phi3":
        assert facts["loom_port.serving.cache_capacity"] == context
        assert facts["loom_port.serving.pool_capacity"] == pool_capacity
        assert state_bytes == kv_begin + plane_count * pool_capacity * plane_token_bytes
    assert vocabulary > 400
    page_count = pool_capacity // 64
    page_map = [
        (
            (page + 3) % page_count
            if args.specialized_qwen
            or routed_window
            or gemma4
            or args.singleton_late_history
            else page
        )
        for page in range(page_count)
    ]

    def physical_position(position):
        return page_map[position // 64] * 64 + position % 64

    rows = bytearray([83]) * (map_origin + 4 * page_count + 64)
    struct.pack_into(
        "<4q",
        rows,
        0,
        state_begin,
        state_begin,
        kv_begin,
        0 if args.specialized_qwen else 11,
    )
    for page, physical in enumerate(page_map):
        struct.pack_into("<i", rows, map_origin + page * 4, physical)
    mapped_state = family == "phi3" and context >= 32768
    if mapped_state:
        initial_state = MappedState.create(
            args.output / "initial-state.raw", state_bytes + 256
        )
        initial_state.data[:state_begin] = bytes([91]) * state_begin
        initial_state.data[state_bytes:] = bytes([91]) * 256
        (args.output / "initial-state.raw").unlink()
    else:
        initial_state = (
            bytes([91]) * state_begin
            + bytes(state_bytes - state_begin)
            + bytes([91]) * 256
        )
    root = (
        "generated.qwen_epoch"
        if qwen
        else "generated.gemma3_epoch" if gemma else f"generated.{family}_epoch"
    )
    env = dict(os.environ, PYTHONNOUSERSITE="1", PARAMETER_GGUF=str(args.gguf))
    record = {
        "passed": False,
        "layout": layout,
        "criteria": "bitwise equivalence/ownership; no numerical accuracy qualification",
        "runs": [],
        "comparisons": [],
    }
    prior_form = {}
    if gemma:
        layer_count = facts[prefix + ".model.layer_count"]
        global_factor = layout["rope_scaling_factor"]
        assert math.isfinite(global_factor) and global_factor > 0
        factor_match = re.search(
            rf"config.def @{prefix}.model.rope_factor_global = ([^ ]+) : f32",
            (args.emitted / "configuration.loom").read_text(),
        )
        assert factor_match and math.isclose(
            float(factor_match[1]), global_factor, rel_tol=1e-7
        )
        assert len(layout["layer_windows"]) == layer_count
        assert local_window > 0 and 0 in layout["layer_windows"]
        assert all(window in (0, local_window) for window in layout["layer_windows"])
        assert layout["layer_rope_bases"] == [
            10000 if window else 1000000 for window in layout["layer_windows"]
        ]
        assert plane_count == 2 * layer_count
        assert (
            plane_token_bytes
            == 2
            * facts[prefix + ".model.kv_heads"]
            * facts[prefix + ".model.head_size"]
        )
        assert state_bytes == kv_begin + plane_count * context * plane_token_bytes
        record["window_validation"] = {
            "native_route": gemma_window_witness(
                args.emitted / "epoch.loom", layout["layer_windows"]
            ),
            "configuration_sha256": h.digest(
                (args.emitted / "configuration.loom").read_bytes()
            ),
            "layer_windows": layout["layer_windows"],
            "layer_rope_bases": layout["layer_rope_bases"],
            "local_rotary_factor": 1,
            "global_rotary_factor": global_factor,
            "numerical_oracle": "separate shared attention window oracle; this gate proves full-model routing and ownership",
            "criteria": f"P{local_window - 1}/N3 then dependent P{local_window + 2}/N1; excluded local KV invariance and included lower-edge sensitivity",
        }

    if routed_window:
        if family == "mellum":
            assert layout["layer_windows"] == [
                1024 if i % 4 != 3 else 0 for i in range(28)
            ]
            assert layout["layer_rope_bases"] == [500000] * 28
            assert layout["rope_scaling_factor"] == 16
            assert plane_count == 56 and plane_token_bytes == 1024
            if args.mellum_prefill_window:
                assert facts["loom_port.model.query_heads"] == 32
                assert facts["loom_port.model.kv_heads"] == 4
                assert facts["loom_port.model.head_size"] == 128
        elif family == "laguna":
            assert layout["layer_windows"] == [512 if i % 4 else 0 for i in range(40)]
            assert layout["layer_rope_bases"] == [
                10000 if i % 4 else 500000 for i in range(40)
            ]
            assert layout["rope_scaling_factor"] == 32
            assert plane_count == 80 and plane_token_bytes == 2048
            if args.laguna_prefill_window:
                # The scalar fact describes the global layer; layer_info owns
                # local Q64 versus global Q48 in the actual configured source.
                assert facts["loom_port.model.query_heads"] == 48
                assert facts["loom_port.model.kv_heads"] == 8
                assert facts["loom_port.model.head_size"] == 128
        elif family == "muse-glimmer":
            assert layout["layer_windows"] == [
                2048 if i % 4 != 3 else 0 for i in range(52)
            ]
            assert layout["layer_rope_bases"] == [500000] * 52
            assert layout["rope_scaling_factor"] == 1
            assert plane_count == 104 and plane_token_bytes == 512
        else:
            assert family == "spark2_5"
            assert len(layout["layer_windows"]) == facts[prefix + ".model.layer_count"]
            assert local_window > 0 and 0 in layout["layer_windows"]
            assert all(w in (0, local_window) for w in layout["layer_windows"])
            assert layout["rope_scaling_factor"] == 1
        record["window_validation"] = {
            "layer_windows": layout["layer_windows"],
            "layer_rope_bases": layout["layer_rope_bases"],
            "page_map": page_map,
            "local_rotary_factor": 1,
            "global_rotary_factor": layout["rope_scaling_factor"],
            "numerical_oracle": "separate owned attention/window oracle; this gate proves actual model routing/state",
            "criteria": (
                "P1088/N17 then dependent P1105/N1; prefill local NaN exclusion, local exclusion/lower-edge/global-prefix sensitivity and dirty reset; synthetic prefix and fixed token400 feedback"
                if args.mellum_prefill_window
                else (
                    "P576/N17 then dependent P593/N1; prefill local NaN exclusion, local exclusion/lower-edge/global-prefix sensitivity and dirty reset; synthetic prefix and fixed token400 dependent state"
                    if args.laguna_prefill_window
                    else f"P{local_window-1}/N3 then dependent P{local_window+2}/N1; local exclusion/lower-edge/global-prefix sensitivity and dirty reset"
                )
            ),
        }

    if args.muse_prefill:
        record["window_validation"][
            "criteria"
        ] = "P0/N32 complete-chunk shared prefill, dependent P32/N1 fallback; same-root output-slot/input-offset/reset ownership. Window-edge math is separately qualified, not this short-context state profile."

    if flint:
        assert len(layout["layer_windows"]) == facts["loom_port.model.layer_count"]
        assert local_window == 513 and 0 in layout["layer_windows"]
        assert all(window in (0, local_window) for window in layout["layer_windows"])
        record["window_validation"] = {
            "layer_windows": layout["layer_windows"],
            "numerical_oracle": "separate shared sink/window scalar oracle; this gate proves full-model state equivalence/ownership",
            "criteria": f"P{local_window - 1}/N3 then dependent P{local_window + 2}/N1; excluded local KV invariance, included lower-edge and global-prefix sensitivity",
        }

    if gptoss:
        assert layout["layer_windows"] == [128 if i % 2 == 0 else 0 for i in range(24)]
        assert layout["layer_rope_bases"] == [150000] * 24
        assert layout["rope_scaling_factor"] == 32
        assert plane_count == 48 and plane_token_bytes == 1024
        assert state_bytes == kv_begin + plane_count * context * plane_token_bytes
        record["window_validation"] = {
            "layer_windows": layout["layer_windows"],
            "layer_rope_bases": layout["layer_rope_bases"],
            "local_rotary_factor": layout["rope_scaling_factor"],
            "global_rotary_factor": layout["rope_scaling_factor"],
            "numerical_oracle": "separate owned H64 sink/YaRN independent component proofs; this gate proves actual full-model routing/state/ownership",
            "criteria": f"P{local_window - 1}/N3 then dependent P{local_window + 2}/N1; excluded local KV invariance, included lower-edge and global-prefix sensitivity",
        }

    def publish():
        (args.output / "results.json").write_text(json.dumps(record, indent=2) + "\n")

    for form in ("loom", "loombc"):
        module = (
            args.source_module if form == "loom" else args.bytecode_module
        ) or args.emitted / ("epoch." + form)
        work = args.output / form
        work.mkdir(exist_ok=True)
        with (
            (work / "parameters.tsv").open("w") as out,
            (work / "reflection.log").open("w") as err,
        ):
            subprocess.run(
                [str(args.reflector), root, str(module)],
                env=env,
                stdout=out,
                stderr=err,
                check=True,
            )
        roots = re.findall(
            r"ROOT (\d+) length=(\d+) alignment=(\d+)",
            (work / "reflection.log").read_text(),
        )
        assert len(roots) == 1 and roots[0][0] == "0"
        length = int(roots[0][1])
        fd = os.memfd_create("actual-epoch-immutable-bank", os.MFD_CLOEXEC)
        header = h.npy_header(length)
        os.ftruncate(fd, len(header) + length)
        os.pwrite(fd, header, 0)
        payloads = []
        with args.gguf.open("rb", buffering=0) as source:
            for line in (work / "parameters.tsv").read_text().splitlines():
                name, offset, size, buffer, origin = line.split("\t")
                assert int(buffer) == 0
                source.seek(int(origin))
                remaining, destination = int(size), len(header) + int(offset)
                while remaining:
                    data = source.read(min(remaining, 1024 * 1024))
                    assert data and os.pwrite(fd, data, destination) == len(data)
                    remaining -= len(data)
                    destination += len(data)
                payloads.append(
                    {"name": name, "bytes": int(size), "source": int(origin)}
                )
        assert payloads
        record["runs"].append(
            {
                "form": form,
                "module_sha256": h.digest(module.read_bytes()),
                "bindings": payloads,
            }
        )

        # Independently reflect every selected public root before reusing a bank.
        # A different layout must be handled explicitly, never fed normal-root bytes.
        other_roots = [("decode", args.decode_root)] if args.decode_root else []
        if args.ordinary_shapes and not args.ordinary_shapes_reference:
            other_roots += [
                (f"shape-{bucket}", f"generated.{shape_family}_t{bucket}_epoch")
                for bucket in (2, 4, 8, 16, 32, 64, 128, 256)
                if bucket < tokens_capacity
            ]
        for label, other_root in other_roots:
            with (
                (work / f"{label}-parameters.tsv").open("w") as out,
                (work / f"{label}-reflection.log").open("w") as err,
            ):
                subprocess.run(
                    [str(args.reflector), other_root, str(module)],
                    env=env,
                    stdout=out,
                    stderr=err,
                    check=True,
                )
            assert (work / f"{label}-parameters.tsv").read_bytes() == (
                work / "parameters.tsv"
            ).read_bytes(), "public roots require different parameter banks"
            reflected_roots = re.findall(
                r"ROOT (\d+) length=(\d+) alignment=(\d+)",
                (work / f"{label}-reflection.log").read_text(),
            )
            assert reflected_roots == roots, (form, other_root)
        observations = {}
        last_residual = {}
        preflight_active = {}

        def run(
            name,
            begin,
            slot,
            position,
            tokens,
            state,
            selected=True,
            poison_word=0x7FC50001,
            rejected=False,
            force_prefill=False,
            force_rows=None,
            gdn_read_origin=None,
            expected_proof=None,
            residual_seed=None,
            benchmark_reference_fixture=None,
        ):
            case = work / name
            case.mkdir(exist_ok=True)
            epoch = bytearray([79]) * (metadata_bytes + 64)
            count = int(selected)
            struct.pack_into(
                "<8i",
                epoch,
                0,
                begin + len(tokens),
                1,
                count,
                len(tokens),
                position,
                begin,
                0,
                slot if selected else -1,
            )
            struct.pack_into("<i", epoch, 1292, begin + len(tokens) - 1)
            struct.pack_into("<i", epoch, 1292 + 7 * 4, 0)
            struct.pack_into("<2i", epoch, 1548, 0, 0)
            struct.pack_into("<i", epoch, 2060, eos)
            # Qwen eagerly embeds valid padding. Llama's stronger active guard
            # must avoid invalid IDs outside its descriptor's input span.
            ids = [0 if qwen else -1] * tokens_capacity
            ids[begin : begin + len(tokens)] = tokens
            input_ids = struct.pack("<" + "i" * len(ids), *ids) + bytes([71]) * 64
            output_ids = struct.pack("<20i", *(-99 - 7 * i for i in range(20)))
            residual = struct.pack("<f", -31.0) * (residual_bytes // 4 + 64)
            case_root = (
                args.decode_root
                if not force_prefill
                and args.decode_root
                and begin == 0
                and len(tokens) == 1
                else root
            )
            execution_rows = 1 if case_root != root else tokens_capacity
            if (
                args.ordinary_shapes
                and not args.ordinary_shapes_reference
                and not force_prefill
                and case_root == root
            ):
                bucket = 2
                while bucket < begin + len(tokens):
                    bucket *= 2
                if bucket < tokens_capacity:
                    case_root = f"generated.{shape_family}_t{bucket}_epoch"
                    execution_rows = bucket
            if force_rows is not None:
                assert (
                    args.stateful_regime_diagnostic or args.stateful_regime_validation
                ) and not force_prefill
                assert force_rows in (4, 8, 16, 32, 64, tokens_capacity)
                assert begin + len(tokens) <= force_rows
                case_root = (
                    root
                    if force_rows == tokens_capacity
                    else f"generated.{shape_family}_t{force_rows}_epoch"
                )
                execution_rows = force_rows
            specialized = execution_rows < tokens_capacity
            if specialized:
                # Only the candidate's forbidden-read suffix is poisoned. The
                # original embedding legitimately writes all static ID rows.
                residual = (
                    residual[: execution_rows * hidden * 4]
                    + struct.pack("<I", poison_word)
                    * (residual_bytes // 4 - execution_rows * hidden)
                    + residual[residual_bytes:]
                )
            if residual_seed is not None:
                assert args.ordinary_short_benchmarks_only
                assert isinstance(residual_seed, bytes)
                assert len(residual_seed) == len(residual)
                residual = residual_seed
            if (
                args.benchmark_tool
                and qwen
                and gdn_read_origin is None
                and name in ("small_shape_3", "small_shape_9", "small_shape_33")
            ):
                gdn_read_origin = len(state)
                state = state + bytes(gdn_end - state_begin)
            case_rows = bytearray(rows)
            if gdn_read_origin is not None:
                assert (
                    (args.stateful_regime_validation or args.benchmark_tool)
                    and qwen
                    and position == 0
                )
                assert gdn_read_origin >= state_bytes + 256
                assert gdn_read_origin % 256 == 0
                assert gdn_read_origin + gdn_end - state_begin <= len(state)
                assert state[
                    gdn_read_origin : gdn_read_origin + gdn_end - state_begin
                ] == bytes(gdn_end - state_begin)
                # The public row ABI reads an immutable fork anchor, then writes
                # its separate destination. P0 alone is not a reset operation.
                struct.pack_into("<q", case_rows, 0, gdn_read_origin)
            buffers = [
                residual,
                bytes(epoch),
                bytes(case_rows),
                state,
                input_ids,
                output_ids,
            ]
            for i, data in enumerate(buffers, 1):
                if isinstance(data, MappedState):
                    data.save(case / f"arg{i}.npy")
                else:
                    h.save(case / f"arg{i}.npy", data)
            declarations = ",".join(f"%a{i}:buffer" for i in range(7))
            tensors = ",".join(
                [f"tensor<{length}xi8>"] + [f"tensor<{len(x)}xi8>" for x in buffers]
            )
            fixture = f"command.decl @{case_root}() launch({declarations})\nfunc.def @noop({declarations}) {{ func.return }}\ncheck.scenario @actual_epoch {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
            fixture += f'  %a0 = check.file.read.npy path("/proc/self/fd/{fd}") : tensor<{length}xi8>\n'
            for i, data in enumerate(buffers, 1):
                fixture += f'  %a{i} = check.file.read.npy path("{case / f"arg{i}.npy"}") : tensor<{len(data)}xi8>\n'
            fixture += f"  check.compare<@{case_root},@noop>(%a0,%a1,%a2,%a3,%a4,%a5,%a6) : ({tensors}) -> () {{\n"
            for i in (0, 2, 3, 5):
                size = length if i == 0 else len(buffers[i - 1])
                fixture += f"   check.expect.bitwise actual(%a{i}) expected(%a{i}) : tensor<{size}xi8>\n"
            fixture += "  }\n }\n check.return\n}\n"
            (case / "check.loom").write_text(fixture)
            captures = case / "capture"
            captures.mkdir(exist_ok=True)
            command = [
                str(args.observer),
                str(case / "check.loom"),
                "--library=" + str(module),
                "--case=@actual_epoch",
                "--device=amdgpu",
                "--capture-output-root=" + str(captures.resolve()),
                *["--capture-argument=" + str(index) for index in range(1, 7)],
            ]
            with (case / "execution.log").open("w") as log:
                result = subprocess.run(
                    command,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(fd,),
                    timeout=args.execution_timeout,
                )
            assert result.returncode == 0, case / "execution.log"
            actual = {
                i: (MappedState.load if mapped_state and i == 4 else h.load)(
                    captures / f"product0_call0_after_arg{i}.npy"
                )
                for i in range(1, 7)
            }
            assert actual[1][residual_bytes:] == residual[residual_bytes:]
            if specialized:
                assert (
                    actual[1][execution_rows * hidden * 4 : residual_bytes]
                    == residual[execution_rows * hidden * 4 : residual_bytes]
                ), (name, "specialized root touched unconsumed residual suffix")
            assert actual[4][:state_begin] == state[:state_begin]
            assert actual[4][state_bytes:] == state[state_bytes:]
            if rejected:
                assert actual[4] == state, (form, name, "rejected packet mutated state")
            elif expected_proof is None:
                assert actual[4] != state, (
                    form,
                    name,
                    "persistent computation must execute",
                )
            permitted = [(state_begin, gdn_end)] if qwen or lfm3 else []
            permitted += [
                (
                    kv_begin
                    + (
                        plane * pool_capacity
                        + page_map[logical // 64] * 64
                        + logical % 64
                    )
                    * plane_token_bytes,
                    kv_begin
                    + (
                        plane * pool_capacity
                        + page_map[logical // 64] * 64
                        + logical % 64
                    )
                    * plane_token_bytes
                    + plane_owned_bytes[plane],
                )
                for plane in range(plane_count)
                for logical in (
                    range(position, position + len(tokens)) if not rejected else ()
                )
            ]
            cursor = 0
            for low, high in sorted(permitted):
                assert actual[4][cursor:low] == state[cursor:low], (
                    form,
                    name,
                    "unrelated state",
                )
                cursor = high
            assert actual[4][cursor:] == state[cursor:], (
                form,
                name,
                "unrelated state tail",
            )
            assert (
                actual[2] == buffers[1]
                and actual[3] == buffers[2]
                and actual[5] == buffers[4]
            )
            out = bytearray(output_ids)
            if selected and not rejected:
                out[slot * 4 : slot * 4 + 4] = actual[6][slot * 4 : slot * 4 + 4]
            assert actual[6] == bytes(out), (
                form,
                name,
                "only selected physical output may change",
            )
            active_begin = begin if qwen else 0
            active = actual[1][
                active_begin * hidden * 4 : (active_begin + len(tokens)) * hidden * 4
            ]
            last_residual[name] = h.digest(active[-hidden * 4 :])
            values = h.floats(active)
            assert all(math.isfinite(value) for value in values), (
                form,
                name,
                "nonfinite active residual",
            )
            if (
                args.stateful_shapes_preflight
                or args.stateful_regime_diagnostic
                or args.stateful_regime_validation
                or args.ordinary_short_benchmarks_only
            ):
                preflight_active[name] = active
                h.save(case / "active.npy", active)
                h.save(case / "post-state.npy", actual[4])
            if rejected:
                execution_bytes = execution_rows * hidden * 4
                assert actual[1][:execution_bytes] == bytes(execution_bytes), (
                    form,
                    name,
                    "rejected scratch rows",
                )
            else:
                assert (
                    any(x != 0.0 for x in values) and active != residual[: len(active)]
                )
            if gemma:
                active_end = (active_begin + len(tokens)) * hidden * 4
                assert (
                    actual[1][active_end:residual_bytes]
                    == residual[active_end:residual_bytes]
                ), (form, name, "inactive residual")
            if (
                family
                in (
                    "qwen3",
                    "qwen2",
                    "phi3",
                    "minicpm3",
                    "gemma4",
                    "mellum",
                    "laguna",
                    "flint",
                    "gpt-oss",
                    "muse-glimmer",
                    "spark2_5",
                    "qwen2vl",
                    "qwen3vl",
                    "smollm3",
                    "mistral3",
                    "lfm3",
                )
                and not rejected
            ):
                # The ordinary gather zeroes inactive rows inside its execution
                # extent. A singleton root has no inactive logical rows; its
                # untouched backing suffix is checked against the poison above.
                active_end = (active_begin + len(tokens)) * hidden * 4
                execution_bytes = execution_rows * hidden * 4
                assert actual[1][active_end:execution_bytes] == bytes(
                    execution_bytes - active_end
                )
            selected_id = (
                actual[6][slot * 4 : slot * 4 + 4]
                if selected and not rejected
                else None
            )
            if selected and not rejected:
                assert 0 <= struct.unpack("<i", selected_id)[0] < vocabulary
            proof = (
                h.digest(active),
                state_digest(actual[4]),
                selected_id.hex() if selected_id else None,
            )
            if expected_proof is not None:
                assert proof == expected_proof, (form, name, "fixed-point timing input")
                assert actual[4] == state, (form, name, "timing replay advanced state")
            if (
                windowed
                or args.phi_late_history
                or args.singleton_late_history
                or plain_prefill
            ):
                observations[name] = (
                    h.digest(active),
                    selected_id,
                    tuple(
                        h.digest(
                            b"".join(
                                actual[4][
                                    kv_begin
                                    + (
                                        plane * pool_capacity
                                        + physical_position(position + row)
                                    )
                                    * plane_token_bytes : kv_begin
                                    + (
                                        plane * pool_capacity
                                        + physical_position(position + row)
                                        + 1
                                    )
                                    * plane_token_bytes
                                ]
                                for row in (range(len(tokens)) if not rejected else ())
                            )
                        )
                        for plane in range(plane_count)
                    ),
                )
            if form == "loom":
                prior_form[name] = proof
            else:
                assert prior_form[name] == proof, (name, "SOURCE/BC")
            comparison = {
                "form": form,
                "case": name,
                "position": position,
                "begin": begin,
                "length": len(tokens),
                "slot": slot if selected else -1,
                "root": case_root,
                "execution_rows": execution_rows,
                "module_sha256": h.digest(module.read_bytes()),
                "specialized_suffix_preserved": specialized,
                "packet_rejected": rejected,
                "active_sha256": proof[0],
                "full_state_sha256": proof[1],
                "selected_i32_bytes": proof[2],
            }
            if benchmark_reference_fixture is not None:
                assert args.ordinary_short_benchmarks_only
                assert expected_proof is not None
                assert benchmark_reference_fixture.parent.parent == work
                reference_text = benchmark_reference_fixture.read_text()
                assert f"check.compare<@{root},@noop>" in reference_text
                assert f'path("/proc/self/fd/{fd}")' in reference_text
                shared_inputs = {}
                for index in (1, 2, 3, 5, 6):
                    current = h.load(case / f"arg{index}.npy")
                    reference = h.load(
                        benchmark_reference_fixture.parent / f"arg{index}.npy"
                    )
                    assert current == reference, (form, name, "timing read inputs")
                    shared_inputs[str(index)] = h.digest(current)
                reference_state = h.load(
                    benchmark_reference_fixture.parent / "arg4.npy"
                )
                assert len(state) == len(reference_state)
                # Reuse the exact write ranges already checked above. Both
                # fixed writer seeds came from the same read state; every
                # immutable byte, including the fork anchor, must still match.
                cursor = 0
                for low, high in sorted(permitted):
                    assert state[cursor:low] == reference_state[cursor:low], (
                        form,
                        name,
                        "timing state outside owned writes",
                    )
                    cursor = high
                assert state[cursor:] == reference_state[cursor:], (
                    form,
                    name,
                    "timing state immutable tail/anchor",
                )
                comparison["benchmark_pair_preflight"] = {
                    "reference_case": benchmark_reference_fixture.parent.name,
                    "reference_fixture_sha256": h.digest(
                        benchmark_reference_fixture.read_bytes()
                    ),
                    "candidate_state_sha256": state_digest(state),
                    "reference_state_sha256": h.digest(reference_state),
                    "shared_input_sha256": shared_inputs,
                    "parameter_bank": "same independently reflected per-form bank",
                    "permitted_state_difference_ranges": permitted,
                }
            if (
                args.stateful_regime_diagnostic
                or args.stateful_regime_validation
                or args.ordinary_short_benchmarks_only
            ):
                comparison["input_sha256"] = {
                    "persistent_state": state_digest(state),
                    "epoch": h.digest(buffers[1]),
                    "rows": h.digest(buffers[2]),
                    "input_ids": h.digest(buffers[4]),
                    "active_residual_seed": h.digest(
                        residual[
                            begin * hidden * 4 : (begin + len(tokens)) * hidden * 4
                        ]
                    ),
                }
            if gdn_read_origin is not None:
                comparison["gdn_fork_binding"] = {
                    "read_origin": gdn_read_origin,
                    "write_origin": state_begin,
                    "fork_position": 0,
                    "zero_anchor_bytes": gdn_end - state_begin,
                    "zero_anchor_sha256": h.digest(
                        state[gdn_read_origin : gdn_read_origin + gdn_end - state_begin]
                    ),
                    "fixed_point_preflight_required": expected_proof is not None,
                }
            if (
                windowed
                or args.phi_late_history
                or args.singleton_late_history
                or plain_prefill
            ):
                comparison["input_state_sha256"] = state_digest(state)
                comparison["written_kv_sha256"] = observations[name][2]
            record["comparisons"].append(comparison)
            publish()
            if (
                args.benchmark_tool
                and form == "loombc"
                and name in ("small_shape_3", "small_shape_9", "small_shape_33")
            ):
                # Short-only comparisons use identical read inputs and each
                # arm's own proven writer seed. The complete authored epoch,
                # including packing and publication, is the measured operation.
                if benchmark_reference_fixture is not None:
                    # Use exactly the full-root fixture whose own writer state
                    # and outputs passed replay; only scenario names differ.
                    reference = (
                        benchmark_reference_fixture.read_text()
                        .replace("@actual_epoch", "@reference_epoch")
                        .replace("@noop", "@reference_noop")
                    )
                else:
                    reference = (
                        fixture.replace("@actual_epoch", "@reference_epoch")
                        .replace("@noop", "@reference_noop")
                        .replace("@" + case_root, "@" + root)
                    )
                native_fixture = fixture
                if benchmark_reference_fixture is not None:
                    # Both arms start with the exact common preflight seed.
                    # Native warmup then reaches each proven writer fixed point.
                    common_seed = work / f"{name}_preflight" / "arg4.npy"
                    full_seed = work / f"{name}_full_preflight" / "arg4.npy"
                    assert h.load(common_seed) == h.load(full_seed)
                    old_candidate = f'path("{case / "arg4.npy"}")'
                    old_reference = (
                        f'path("{benchmark_reference_fixture.parent / "arg4.npy"}")'
                    )
                    new_seed = f'path("{common_seed}")'
                    assert native_fixture.count(old_candidate) == 1
                    assert reference.count(old_reference) == 1
                    native_fixture = native_fixture.replace(old_candidate, new_seed)
                    reference = reference.replace(old_reference, new_seed)
                    comparison["benchmark_pair_preflight"].update(
                        native_initial_state_sha256=h.digest(h.load(common_seed)),
                        native_initial_state_fixture=str(common_seed),
                        native_warmup="common seed to per-arm proven fixed point before scoring",
                    )
                    publish()
                benchmark_source = case / "benchmark.loom"
                benchmark_source.write_text(
                    native_fixture
                    + reference
                    + "\ncheck.benchmark<@reference_epoch> @baseline\ncheck.benchmark<@reference_epoch> @control\ncheck.benchmark<@actual_epoch> @candidate\n"
                )
                merged = case / "benchmark.loombc"
                link_command = [
                    str(args.benchmark_linker),
                    str(benchmark_source),
                    str(module),
                    "--mode=merge",
                    "--to=bc",
                    "--output=" + str(merged),
                ]
                with (case / "benchmark-link.log").open("w") as log:
                    subprocess.run(
                        link_command,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        pass_fds=(fd,),
                    )
                command = [
                    str(args.benchmark_tool),
                    str(merged),
                    "--device=amdgpu",
                    "--interleave=ABABA",
                    "--repetitions=3",
                    "--iterations=10",
                    "--warmup-iterations=3",
                    "--min-time-ms=300",
                    "--warmup-time-ms=200",
                    "--stable-p90-to-p50-ppm=0",
                    "--batch-size=1",
                    "--input-ring-count=1",
                    "--profile-final-batch=false",
                ]
                for label, pair in (
                    ("calibration", "@baseline,@control"),
                    ("benchmark", "@baseline,@candidate"),
                ):
                    invocation = command + [
                        "--compare=" + pair,
                        "--output=" + str(case / (label + ".json")),
                    ]
                    with (case / (label + ".log")).open("w") as log:
                        subprocess.run(
                            invocation,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            pass_fds=(fd,),
                            timeout=args.execution_timeout,
                        )
                comparison["benchmark"] = {
                    "command": invocation,
                    "calibration": str(case / "calibration.json"),
                    "result": str(case / "benchmark.json"),
                }
                publish()
            for path in captures.glob("*.npy"):
                path.unlink()
            for path in case.glob("arg*.npy"):
                if not (
                    args.stateful_regime_diagnostic
                    or args.stateful_regime_validation
                    or args.ordinary_short_benchmarks_only
                ):
                    path.unlink()
            return proof, actual[4]

        if args.stateful_regime_diagnostic or args.stateful_regime_validation:
            run_stateful_regime(
                run,
                args,
                form,
                initial_state,
                gdn_end,
                kv_begin,
                physical_position,
                plane_count,
                plane_token_bytes,
                pool_capacity,
                preflight_active,
                publish,
                record,
                state_begin,
                state_bytes,
            )
            os.close(fd)
            continue

        if args.stateful_shapes_preflight:
            run_stateful_shapes_preflight(
                run,
                form,
                initial_state,
                gdn_end,
                kv_begin,
                preflight_active,
                publish,
                record,
                state_begin,
                state_bytes,
                tokens_capacity,
            )
            os.close(fd)
            continue

        if plain_prefill:
            run_plain_prefill(
                run, args, form, initial_state, family, publish, record, root
            )
            os.close(fd)
            continue

        if args.ordinary_offsets_only:
            canonical, _ = run(
                "offset_reference", 0, 0, 11, [100, 101, 102], initial_state
            )
            offset, _ = run("offset_bucket", 2, 7, 11, [100, 101, 102], initial_state)
            assert canonical == offset, (form, "B2/N3 bucket8 vs B0/N3 bucket4")
            record.setdefault("offset_validation", []).append(
                {
                    "form": form,
                    "input_begin": 2,
                    "live_rows": 3,
                    "workload": 5,
                    "execution_rows": 8,
                    "capacity": tokens_capacity,
                    "passed": True,
                }
            )
            os.close(fd)
            continue

        if args.singleton_late_history:
            run_singleton_late_history(
                run,
                args,
                form,
                initial_state,
                family,
                kv_begin,
                observations,
                physical_position,
                plane_count,
                plane_token_bytes,
                pool_capacity,
                record,
                windowed,
            )
            # Each run already requires unchanged retained/future state bytes.
            os.close(fd)
            continue

        if args.phi_late_history:
            run_phi_late_history(
                run,
                args,
                form,
                initial_state,
                context,
                kv_begin,
                last_residual,
                mapped_state,
                observations,
                physical_position,
                plane_token_bytes,
                pool_capacity,
                state_begin,
                state_bytes,
                tokens_capacity,
                work,
            )
            os.close(fd)
            continue

        if args.lfm3_window_continuation:
            run_lfm3_window_continuation(
                run,
                form,
                initial_state,
                eos,
                kv_begin,
                lfm3_windows,
                physical_position,
                plane_token_bytes,
                pool_capacity,
                publish,
                record,
                vocabulary,
            )
            os.close(fd)
            continue

        if args.llama_continuation:
            run_llama_continuation(
                run, form, initial_state, eos, publish, record, vocabulary
            )
            os.close(fd)
            continue

        if args.ordinary_short_benchmarks_only:
            for live in (3, 9, 33):
                seed_state = initial_state
                anchor = None
                if qwen:
                    anchor = len(seed_state)
                    seed_state = seed_state + bytes(gdn_end - state_begin)
                tokens = [100 + i for i in range(live)]
                fixed_proof, fixed_state = run(
                    f"small_shape_{live}_preflight",
                    0,
                    0,
                    0,
                    tokens,
                    seed_state,
                    gdn_read_origin=anchor,
                )
                # Prove the full root independently. Across arithmetic
                # regimes its overwritten writer bytes may legitimately differ
                # from the bucket, but its read anchor and other inputs do not.
                common_residual = h.load(
                    work / f"small_shape_{live}_preflight" / "arg1.npy"
                )
                full_proof, full_state = run(
                    f"small_shape_{live}_full_preflight",
                    0,
                    0,
                    0,
                    tokens,
                    seed_state,
                    force_prefill=True,
                    gdn_read_origin=anchor,
                    residual_seed=common_residual,
                )
                full_case = work / f"small_shape_{live}_full_fixed"
                run(
                    full_case.name,
                    0,
                    0,
                    0,
                    tokens,
                    full_state,
                    force_prefill=True,
                    gdn_read_origin=anchor,
                    expected_proof=full_proof,
                    residual_seed=common_residual,
                )
                run(
                    f"small_shape_{live}",
                    0,
                    0,
                    0,
                    tokens,
                    fixed_state,
                    gdn_read_origin=anchor,
                    expected_proof=fixed_proof,
                    residual_seed=common_residual,
                    benchmark_reference_fixture=full_case / "check.loom",
                )
            os.close(fd)
            continue

        if (
            lfm3
            or args.specialized_qwen
            or (args.ordinary_shapes and tokens_capacity == 128)
        ):
            run_grown_shape_epochs(run, args, initial_state)
            os.close(fd)
            continue

        canonical, canonical_state = run(
            "canonical", 0, 0, 11, [100, 200, 300], initial_state
        )
        offset, offset_state = run("offset", 2, 7, 11, [100, 200, 300], initial_state)
        assert canonical == offset, (form, "B0/S0 vs B2/S7")
        # The P32 opt-in compares slots within one projection/attention root.
        # Singleton and P32 roots use different projection precision policies.
        continuation, _ = run(
            "canonical_continuation",
            0,
            0,
            14,
            [400],
            canonical_state,
            force_prefill=prefill_window,
        )
        offset_continuation, _ = run(
            "offset_continuation",
            2,
            7,
            14,
            [400],
            offset_state,
            force_prefill=prefill_window,
        )
        assert continuation == offset_continuation, (form, "dependent continuation")
        reset, _ = run("reset", 2, 7, 11, [100, 200, 300], initial_state)
        assert reset == offset, (form, "reset replay")
        no_output, _ = run("no_output", 2, 7, 11, [100, 200, 300], initial_state, False)
        assert no_output[:2] == offset[:2], (form, "unselected computation/state")
        if family in ("minicpm3", "phi3", "gemma4"):
            fresh_origin, fresh_state = run(
                "fresh_origin", 0, 0, 0, [100, 200, 300], initial_state
            )
            _, boundary_state = run(
                "last_valid", 0, 0, context - 1, [100], initial_state
            )
            run(
                "rejected_position", 0, 0, context, [400], boundary_state, rejected=True
            )
            run(
                "rejected_crossing_chunk",
                0,
                7,
                context - 1,
                [400, 500],
                boundary_state,
                rejected=True,
            )
            run(
                "rejected_input_span",
                tokens_capacity - 1,
                0,
                0,
                [400, 500],
                boundary_state,
                rejected=True,
            )
            run(
                "rejected_row_count",
                0,
                0,
                0,
                [400] * (tokens_capacity + 1),
                boundary_state,
                rejected=True,
            )
            run(
                "rejected_selected_negative_slot",
                0,
                -1,
                0,
                [400],
                boundary_state,
                rejected=True,
            )
            reset_origin, reset_state = run(
                "reset_after_boundary", 0, 0, 0, [100, 200, 300], boundary_state
            )
            assert (
                reset_origin[0] == fresh_origin[0]
                and reset_origin[2] == fresh_origin[2]
            )
            for plane in range(plane_count):
                offset = kv_begin + plane * pool_capacity * plane_token_bytes
                size = 3 * plane_token_bytes
                assert (
                    reset_state[offset : offset + size]
                    == fresh_state[offset : offset + size]
                )
        if windowed:
            # Finite, fully defined prior F16 K/V. This is a legal synthetic cache,
            # not a claim that the prefix was produced by a reference tokenizer/model.
            window_position = (
                (1088 if family == "mellum" else 576)
                if prefill_window
                else local_window - 1
            )
            window_tokens = list(range(100, 117)) if prefill_window else [100, 200, 300]
            decode_position = window_position + len(window_tokens)
            expired_edge = decode_position + 1 - local_window
            history = bytearray(initial_state)
            width = plane_token_bytes // 2
            for plane in range(plane_count):
                for position in range(window_position):
                    values = [
                        (((plane * 7 + position * 3 + lane) % 31) - 15) / 64.0
                        for lane in range(width)
                    ]
                    offset = (
                        kv_begin
                        + (plane * pool_capacity + physical_position(position))
                        * plane_token_bytes
                    )
                    history[offset : offset + plane_token_bytes] = struct.pack(
                        "<" + "e" * width, *values
                    )
            history = bytes(history)
            window, window_state = run(
                "window_prefill", 0, 0, window_position, window_tokens, history
            )
            window_offset, window_offset_state = run(
                "window_offset", 2, 7, window_position, window_tokens, history
            )
            assert window == window_offset, (form, "window crossing B/S equivalence")
            if prefill_window:
                masked = bytearray(history)
                prefill_lower = window_position + 1 - local_window
                assert prefill_lower == 65 and expired_edge == 82
                for layer, window_size in enumerate(layout["layer_windows"]):
                    if not window_size:
                        continue
                    for plane in (2 * layer, 2 * layer + 1):
                        for position in range(prefill_lower):
                            offset = (
                                kv_begin
                                + (plane * pool_capacity + physical_position(position))
                                * plane_token_bytes
                            )
                            masked[offset : offset + plane_token_bytes] = struct.pack(
                                "<" + "e" * width, *([float("nan")] * width)
                            )
                run(
                    "window_prefill_excluded_local_prefix",
                    0,
                    0,
                    window_position,
                    window_tokens,
                    bytes(masked),
                )
                assert (
                    observations["window_prefill_excluded_local_prefix"]
                    == observations["window_prefill"]
                ), (form, "excluded local prefix changed prefill computation")
                del masked
            window_decode, window_decode_state = run(
                "window_decode", 0, 0, decode_position, [400], window_state
            )
            # The opt-in contract compares one selected algorithm/root. The
            # default retains its stronger cross-root bitwise assertion.
            window_decode_offset, window_decode_offset_state = run(
                (
                    "window_same_route_slot_decode"
                    if args.same_root_window
                    else "window_offset_decode"
                ),
                0 if args.same_root_window else 2,
                7,
                decode_position,
                [400],
                window_offset_state,
            )
            assert window_decode == window_decode_offset, (
                form,
                "window dependent decode",
            )
            if args.same_root_window:
                pair = record["comparisons"][-2:]
                assert all(
                    item["root"] == args.decode_root
                    and item["execution_rows"] == 1
                    and item["begin"] == 0
                    for item in pair
                )
                assert [item["slot"] for item in pair] == [0, 7]
                assert state_digest(window_decode_state) == state_digest(
                    window_decode_offset_state
                ), (form, "same-root singleton full state")
                record["window_validation"].setdefault(
                    "same_route_singleton_slots", []
                ).append(
                    {
                        "form": form,
                        "root": args.decode_root,
                        "execution_rows": 1,
                        "input_begin": 0,
                        "output_slots": [0, 7],
                        "active_selected_written_kv_exact": True,
                        "full_state_exact": True,
                        "cross_root_bitwise_equivalence": "not asserted by this opt-in mode; default cross-root check unchanged",
                    }
                )
                full_decode, full_decode_state = run(
                    "window_full_route_decode",
                    0,
                    0,
                    decode_position,
                    [400],
                    window_state,
                    force_prefill=True,
                )
                full_decode_offset, full_decode_offset_state = run(
                    "window_full_route_slot_decode",
                    2,
                    7,
                    decode_position,
                    [400],
                    window_offset_state,
                    force_prefill=True,
                )
                assert full_decode == full_decode_offset, (
                    form,
                    "same-root full-row dependent decode",
                )
                pair = record["comparisons"][-2:]
                assert all(
                    item["root"] == root and item["execution_rows"] == tokens_capacity
                    for item in pair
                )
                assert [item["begin"] for item in pair] == [0, 2]
                assert [item["slot"] for item in pair] == [0, 7]
                assert state_digest(full_decode_state) == state_digest(
                    full_decode_offset_state
                ), (form, "same-root full-row full state")
                record["window_validation"].setdefault(
                    "same_route_full_slots", []
                ).append(
                    {
                        "form": form,
                        "root": root,
                        "execution_rows": tokens_capacity,
                        "input_begins": [0, 2],
                        "output_slots": [0, 7],
                        "active_selected_written_kv_exact": True,
                        "full_state_exact": True,
                    }
                )
                del full_decode_state, full_decode_offset_state
            del window_decode_state, window_decode_offset_state
            excluded = bytearray(window_state)
            for layer, window_size in enumerate(layout["layer_windows"]):
                if not window_size:
                    continue
                for plane in (2 * layer, 2 * layer + 1):
                    for position in range(expired_edge):
                        offset = (
                            kv_begin
                            + (plane * pool_capacity + physical_position(position))
                            * plane_token_bytes
                        )
                        excluded[offset : offset + plane_token_bytes] = struct.pack(
                            "<" + "e" * width, *([4.0] * width)
                        )
            assert bytes(excluded) != window_state
            run(
                "window_excluded_local_prefix",
                0,
                0,
                decode_position,
                [400],
                bytes(excluded),
            )
            assert (
                observations["window_excluded_local_prefix"]
                == observations["window_decode"]
            ), (form, "excluded local prefix changed computation")
            # Change the included lower edge only in the first local
            # layer's V row so full-model sensitivity has one unambiguous cause.
            included = bytearray(window_state)
            first_local = next(
                i for i, width in enumerate(layout["layer_windows"]) if width
            )
            offset = (
                kv_begin
                + ((2 * first_local + 1) * context + physical_position(expired_edge))
                * plane_token_bytes
            )
            included[offset : offset + plane_token_bytes] = struct.pack(
                "<" + "e" * width, *([8.0] * width)
            )
            run(
                "window_included_local_edge",
                0,
                0,
                decode_position,
                [400],
                bytes(included),
            )
            assert (
                observations["window_included_local_edge"][0]
                != observations["window_decode"][0]
            ), (form, "included local lower edge had no effect")
            global_prefix = bytearray(window_state)
            first_global = layout["layer_windows"].index(0)
            plane = 2 * first_global + 1
            for position in range(expired_edge):
                offset = (
                    kv_begin
                    + (plane * pool_capacity + physical_position(position))
                    * plane_token_bytes
                )
                global_prefix[offset : offset + plane_token_bytes] = struct.pack(
                    "<" + "e" * width, *([8.0] * width)
                )
            run(
                "window_included_global_prefix",
                0,
                0,
                decode_position,
                [400],
                bytes(global_prefix),
            )
            assert (
                observations["window_included_global_prefix"][0]
                != observations["window_decode"][0]
            ), (form, "global attention incorrectly discarded prefix")
            record["window_validation"].setdefault("metamorphic_checks", []).append(
                {
                    "form": form,
                    "excluded_local_prefix_unchanged": True,
                    "included_local_lower_edge_sensitive": True,
                    "global_prefix_sensitive": True,
                }
            )
            publish()
            if routed_window:
                fresh, _ = run("fresh_origin", 0, 0, 0, [100, 200, 300], initial_state)
                reset, _ = run(
                    "dirty_reset_after_window", 0, 0, 0, [100, 200, 300], window_state
                )
                assert (
                    observations["fresh_origin"]
                    == observations["dirty_reset_after_window"]
                ), (form, "dirty reset affected active output/new KV")
        os.close(fd)
    record["passed"] = not args.stateful_shapes_preflight or all(
        item["persistent_exact"]
        and item["selected_exact"]
        and item["active_residual"]["exact"]
        for item in record["stateful_preflight"]
    )
    if args.stateful_regime_diagnostic or args.stateful_regime_validation:
        pairs = record["stateful_regime"]
        expected_pairs = 14 if args.stateful_regime_validation else 6
        record["passed"] = len(pairs) == expected_pairs and all(
            item["exact"] for item in pairs
        )
        record["verdict"] = (
            "PASS"
            if record["passed"]
            else (
                "FAIL"
                if any(
                    not item["exact"]
                    for item in pairs
                    if "sequential" not in item["comparison"]
                )
                else "INCONCLUSIVE"
            )
        )
    publish()
    assert record[
        "passed"
    ], "Paired full-model post-state differs; no accumulated-state numerical tolerance is supplied"


if __name__ == "__main__":
    main()
