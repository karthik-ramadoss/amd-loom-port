# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Admit model validation profiles and describe their state ownership."""


def lfm3_state_layout(facts, tokens, context, hidden):
    """Bound the hybrid history/KV ownership using current emitted facts."""
    assert (tokens, context) == (128, 512)
    assert hidden == facts["loom_port.model.hidden_size"] and hidden > 0
    assert facts["loom_port.shortconv.taps"] == 7
    assert facts["loom_port.attention.cache_capacity"] == context
    pool = facts["loom_port.attention.pool_capacity"]
    assert pool == context
    layers = facts["loom_port.model.layer_count"]
    attention = facts["loom_port.model.attention_layer_count"]
    assert 0 < attention < layers <= 64
    state_begin = facts["loom_port.shortconv.history_base"]
    kv_begin = facts["loom_port.attention.cache_base"]
    history_bytes = (layers - attention) * 6 * hidden * 4
    assert 0 < state_begin < kv_begin
    assert state_begin % 256 == 0 and kv_begin % 4 == 0
    assert kv_begin - state_begin == history_bytes
    plane_count = 2 * attention
    plane_token_bytes = 2 * facts["loom_port.model.kv_size"]
    assert plane_token_bytes > 0
    state_bytes = kv_begin + plane_count * pool * plane_token_bytes
    return state_begin, kv_begin, state_bytes, plane_count, plane_token_bytes


def mellum_prefill_validation_mode(args, layout):
    """Admit only the reviewed actual-model prefill window profile."""
    if not args.mellum_prefill_window:
        return
    assert args.same_root_window and layout["family"] == "mellum"
    assert layout["tokens"] == 32 and layout["context"] == 1152
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )


def laguna_prefill_validation_mode(args, layout):
    """Admit only the reviewed actual-model prefill window profile."""
    if not args.laguna_prefill_window:
        return
    assert not args.mellum_prefill_window
    assert args.same_root_window and layout["family"] == "laguna"
    assert layout["tokens"] == 32 and layout["context"] == 640
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )


def qwen2vl_prefill_validation_mode(args, layout):
    """Admit only the actual seven-head model's bounded bulk-state profile."""
    if not args.qwen2vl_prefill:
        return
    assert not any(
        getattr(args, name, False)
        for name in ("minicpm3_prefill", "phi3_prefill", "muse_prefill")
    )
    assert layout["family"] == "qwen2vl"
    assert layout["tokens"] == 32 and layout["context"] == 512
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "same_root_window",
            "mellum_prefill_window",
            "laguna_prefill_window",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )


def minicpm3_prefill_validation_mode(args, layout):
    """Admit only the actual one-head-group model's bounded bulk-state profile."""
    if not args.minicpm3_prefill:
        return
    assert (
        not args.qwen2vl_prefill
        and not getattr(args, "phi3_prefill", False)
        and not getattr(args, "muse_prefill", False)
    )
    assert layout["family"] == "minicpm3"
    assert layout["tokens"] == 32 and layout["context"] == 512
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "same_root_window",
            "mellum_prefill_window",
            "laguna_prefill_window",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )


def phi3_prefill_validation_mode(args, layout):
    """Admit only the actual three-head-group model's bounded bulk-state profile."""
    if not args.phi3_prefill:
        return
    assert (
        not args.qwen2vl_prefill
        and not args.minicpm3_prefill
        and not getattr(args, "muse_prefill", False)
    )
    assert layout["family"] == "phi3"
    assert layout["tokens"] == 32 and layout["context"] == 512
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "same_root_window",
            "mellum_prefill_window",
            "laguna_prefill_window",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )


def muse_prefill_validation_mode(args, layout):
    """Admit only the actual Muse model's complete-chunk bulk-state profile."""
    if not args.muse_prefill:
        return
    assert (
        not args.qwen2vl_prefill and not args.minicpm3_prefill and not args.phi3_prefill
    )
    assert layout["family"] == "muse-glimmer"
    assert layout["tokens"] == 32 and layout["context"] == 512
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "same_root_window",
            "mellum_prefill_window",
            "laguna_prefill_window",
            "llama_continuation",
            "lfm3_window_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )


def lfm3_validation_mode(args, layout):
    """Preserve LFM3 admission using actual parser destination names."""
    assert layout["family"] == "lfm3"
    assert args.decode_root and args.decode_root == layout["decode_root"]
    assert not any(
        getattr(args, name)
        for name in (
            "specialized_qwen",
            "ordinary_shapes",
            "ordinary_shapes_reference",
            "ordinary_offsets_only",
            "phi_late_history",
            "phi_preflight",
            "singleton_late_history",
            "same_root_window",
            "llama_continuation",
            "stateful_shapes_preflight",
            "stateful_regime_diagnostic",
            "stateful_regime_validation",
            "ordinary_short_benchmarks_only",
            "benchmark_tool",
        )
    )
    if args.lfm3_window_continuation:
        assert layout["tokens"] == 128 and layout["context"] == 512


def lfm3_attention_windows(layout, facts):
    """Admit the bounded window-expiry fixtures in attention/KV ordinal order."""
    windows = layout["attention_windows"]
    assert all(type(window) is int and window in (0, 256) for window in windows)
    assert len(windows) == layout["attention_layers"] == 11
    assert facts["loom_port.model.attention_layer_count"] == 11
    assert windows.count(0) == layout["global_attention_layers"] == 6
    assert windows.count(256) == 5
    assert layout["convolution_layers"] == 13
    assert facts["loom_port.model.layer_count"] == 24
    return tuple(windows)


def lfm3_expired_local_ranges(windows, kv_begin, pool, token_bytes, physical_zero):
    """Only local256 logical row0 is expired for every query at base256."""
    assert len(windows) == 11 and all(window in (0, 256) for window in windows)
    assert kv_begin > 0 and pool == 512 and 0 <= physical_zero < pool
    assert token_bytes > 0 and token_bytes % 2 == 0
    return tuple(
        (
            kv_begin + (plane * pool + physical_zero) * token_bytes,
            kv_begin + (plane * pool + physical_zero + 1) * token_bytes,
        )
        for attention, window in enumerate(windows)
        if window == 256
        for plane in (2 * attention, 2 * attention + 1)
    )


def lfm3_restore_injected_copy(original_input, poisoned_input, output, ranges):
    """Normalize only verified untouched injected bytes in a separate copy."""
    assert len(original_input) == len(poisoned_input) == len(output)
    normalized = bytearray(output)
    previous = 0
    for low, high in ranges:
        assert previous <= low < high <= len(output)
        assert output[low:high] == poisoned_input[low:high]
        assert poisoned_input[low:high] != original_input[low:high]
        normalized[low:high] = original_input[low:high]
        previous = high
    return bytes(normalized)
