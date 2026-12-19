# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Compare capacity-selection and stateful regime paths."""

import struct
from epoch_validation_state import state_differences


def run_stateful_regime(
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
):

    def compare(
        label,
        active,
        other_active,
        state,
        other_state,
        selected,
        other_selected,
        owned_positions=None,
    ):
        def kv_bytes(value):
            if owned_positions is None:
                return value[kv_begin:state_bytes]
            return b"".join(
                value[
                    kv_begin
                    + (plane * pool_capacity + physical_position(position))
                    * plane_token_bytes : kv_begin
                    + (plane * pool_capacity + physical_position(position) + 1)
                    * plane_token_bytes
                ]
                for plane in range(plane_count)
                for position in owned_positions
            )

        left_kv, right_kv = kv_bytes(state), kv_bytes(other_state)
        paired = {
            "form": form,
            "comparison": label,
            "persistent_exact": (
                (state == other_state)
                if owned_positions is None
                else (
                    state[state_begin:gdn_end] == other_state[state_begin:gdn_end]
                    and left_kv == right_kv
                )
            ),
            "persistent_scope": (
                "entire state"
                if owned_positions is None
                else "complete GDN plus newly written KV; original per-run outside-write guards retained"
            ),
            "owned_positions": owned_positions,
            "selected_exact": selected == other_selected,
            "selected_i32_bytes": selected,
            "reference_selected_i32_bytes": other_selected,
            "active_residual": state_differences(active, other_active, "f32"),
            "gdn": state_differences(
                state[state_begin:gdn_end],
                other_state[state_begin:gdn_end],
                "f32",
            ),
            "kv": state_differences(
                left_kv,
                right_kv,
                "f16",
            ),
            "interpretation": "Exact diagnostic witness; differences define no accuracy tolerance",
        }
        paired["exact"] = (
            paired["persistent_exact"]
            and paired["selected_exact"]
            and paired["active_residual"]["exact"]
        )
        record.setdefault("stateful_regime", []).append(paired)
        publish()
        return paired["exact"]

    if args.stateful_regime_validation:

        def observe(
            name,
            position,
            tokens,
            state,
            rows,
            selected=True,
            begin=0,
            slot=0,
            **kwargs,
        ):
            proof, post = run(
                name,
                begin,
                slot,
                position,
                tokens,
                state,
                selected=selected,
                force_rows=rows,
                **kwargs,
            )
            return preflight_active[name], post, proof[2]

        def pair(label, left, right, **kwargs):
            return compare(
                label,
                left[0],
                right[0],
                left[1],
                right[1],
                left[2],
                right[2],
                **kwargs,
            )

        def joined(first, last):
            return first[0] + last[0], last[1], last[2]

        history = observe(
            "history_prefix63",
            0,
            list(range(100, 163)),
            initial_state,
            64,
            selected=False,
        )[1]
        tokens9 = list(range(100, 109))
        whole9 = observe("small_n9_t16", 0, tokens9, initial_state, 16)
        first3 = observe(
            "small_n9_first3", 0, tokens9[:3], initial_state, 4, selected=False
        )
        last6 = observe("small_n9_append6", 3, tokens9[3:], first3[1], 8)
        assert pair("small_n9_split3_append6", whole9, joined(first3, last6))
        poison9 = observe(
            "small_n9_dirty_suffix",
            0,
            tokens9,
            initial_state,
            16,
            poison_word=0x7FC60002,
        )
        assert pair("small_n9_inactive_suffix_invariance", whole9, poison9)

        tokens33 = list(range(200, 233))
        whole33 = observe("large_n33_p63_t64", 63, tokens33, history, 64)
        max33 = observe("large_n33_p63_t128", 63, tokens33, history, 128)
        assert pair("large_n33_t64_vs_t128_nonzero_history", whole33, max33)
        first17 = observe(
            "large_n33_first17", 63, tokens33[:17], history, 32, selected=False
        )
        last16 = observe(
            "large_n33_append16_forced32", 80, tokens33[17:], first17[1], 32
        )
        assert pair(
            "large_n33_split17_append16_same_arithmetic",
            whole33,
            joined(first17, last16),
        )

        tokens3 = [100, 200, 300]
        cross4 = observe("small_p63_t4", 63, tokens3, history, 4)
        cross8 = observe("small_p63_t8", 63, tokens3, history, 8)
        assert pair("small_n3_cross_page_nonzero_history", cross4, cross8)
        offset8 = observe(
            "small_p63_b2_s7_t8", 63, tokens3, history, 8, begin=2, slot=7
        )
        assert pair("small_n3_offset_input_and_output", cross4, offset8)
        anchor_origin = len(initial_state)
        zero_anchor = bytes(gdn_end - state_begin)
        fresh = observe(
            "small_n3_fresh_reset",
            0,
            tokens3,
            initial_state + zero_anchor,
            4,
            gdn_read_origin=anchor_origin,
        )
        dirty = observe(
            "small_n3_dirty_reset",
            0,
            tokens3,
            whole33[1] + zero_anchor,
            4,
            gdn_read_origin=anchor_origin,
        )
        assert pair(
            "small_n3_dirty_reset_active_and_written_state",
            fresh,
            dirty,
            owned_positions=[0, 1, 2],
        )
        return

    observations_by_rows = {}
    for execution_rows in (4, 8, 32, 128):
        name = f"regime_n3_t{execution_rows}"
        proof, state = run(
            name,
            0,
            0,
            0,
            [100, 200, 300],
            initial_state,
            force_rows=execution_rows,
        )
        observations_by_rows[execution_rows] = (
            preflight_active[name],
            state,
            proof[2],
        )
    small_exact = compare(
        "small_4_vs_8_n3",
        *(
            observations_by_rows[4][0],
            observations_by_rows[8][0],
            observations_by_rows[4][1],
            observations_by_rows[8][1],
            observations_by_rows[4][2],
            observations_by_rows[8][2],
        ),
    )
    large_exact = compare(
        "large_32_vs_128_n3",
        *(
            observations_by_rows[32][0],
            observations_by_rows[128][0],
            observations_by_rows[32][1],
            observations_by_rows[128][1],
            observations_by_rows[32][2],
            observations_by_rows[128][2],
        ),
    )
    if small_exact and large_exact:
        state = initial_state
        sequential_active = []
        for position, token in enumerate((100, 200, 300)):
            name = f"regime_decode_p{position}"
            proof, state = run(
                name, 0, 0, position, [token], state, selected=position == 2
            )
            sequential_active.append(preflight_active[name])
        compare(
            "small_4_vs_sequential_decode_n3",
            observations_by_rows[4][0],
            b"".join(sequential_active),
            observations_by_rows[4][1],
            state,
            observations_by_rows[4][2],
            proof[2],
        )


def run_stateful_shapes_preflight(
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
):
    candidate, candidate_state = run(
        "stateful_bucket3", 0, 0, 0, [100, 200, 300], initial_state
    )
    reference, reference_state = run(
        "stateful_maxT3",
        0,
        0,
        0,
        [100, 200, 300],
        initial_state,
        force_prefill=True,
    )

    paired = {
        "form": form,
        "live_rows": 3,
        "bucket_rows": 4,
        "maxT": tokens_capacity,
        "persistent_exact": candidate_state == reference_state,
        "selected_exact": candidate[2] == reference[2],
        "candidate_selected_i32": candidate[2],
        "reference_selected_i32": reference[2],
        "active_residual": state_differences(
            preflight_active["stateful_bucket3"],
            preflight_active["stateful_maxT3"],
            "f32",
        ),
        "gdn": state_differences(
            candidate_state[state_begin:gdn_end],
            reference_state[state_begin:gdn_end],
            "f32",
        ),
        "kv": state_differences(
            candidate_state[kv_begin:state_bytes],
            reference_state[kv_begin:state_bytes],
            "f16",
        ),
        "interpretation": "Differences are diagnostics, not a numerical tolerance or fidelity oracle",
    }
    record.setdefault("stateful_preflight", []).append(paired)
    publish()


def run_grown_shape_epochs(run, args, initial_state):

    def prediction(proof):
        assert proof[2] is not None
        return struct.unpack("<i", bytes.fromhex(proof[2]))[0]

    full, full_state = run(
        "full_prefill", 0, 0, 0, [100 + i for i in range(128)], initial_state
    )
    d1, state = run("decode_after_full", 0, 7, 128, [prediction(full)], full_state)
    d2, state = run("second_decode", 0, 0, 129, [prediction(d1)], state)
    partial, state = run(
        "partial_prefill_after_decode",
        0,
        0,
        130,
        [200 + i for i in range(17)],
        state,
    )
    next_position = 147
    if args.ordinary_shapes:
        partial, state = run(
            "small_tail_after_partial", 0, 7, 147, [300, 301, 302], state
        )
        next_position = 150
        for live in (2, 3, 5, 9, 33):
            run(
                f"small_shape_{live}",
                0,
                0,
                0,
                [100 + i for i in range(live)],
                initial_state,
            )
    d3, state = run(
        "decode_after_partial",
        0,
        0,
        next_position,
        [prediction(partial)],
        state,
    )
    _, state = run(
        "no_output_decode",
        0,
        0,
        next_position + 1,
        [prediction(d3)],
        state,
        False,
    )
    run("decode_after_no_output", 0, 0, next_position + 2, [401], state)
    # Independent fresh chains cross a real64-row physical page boundary.
    prefix, prefix_state = run(
        "page_prefix", 0, 0, 0, [100 + i for i in range(63)], initial_state
    )
    edge, edge_state = run(
        "decode_page63", 0, 0, 63, [prediction(prefix)], prefix_state
    )
    across, _ = run("decode_page64", 0, 0, 64, [prediction(edge)], edge_state)
    poison_a, _ = run(
        "suffix_poison_a",
        0,
        7,
        128,
        [prediction(full)],
        full_state,
        poison_word=0x7FC50001,
    )
    poison_b, _ = run(
        "suffix_poison_b",
        0,
        7,
        128,
        [prediction(full)],
        full_state,
        poison_word=0x7FC60002,
    )
    assert poison_a == poison_b
    fresh, _ = run(
        "reset_replay", 0, 0, 0, [100 + i for i in range(128)], initial_state
    )
    assert fresh == full
