# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Run dependent continuation, late history, and reset validation cases."""

import struct
from epoch_validation_state import MappedState, state_digest
from epoch_validation_profiles import (
    lfm3_expired_local_ranges,
    lfm3_restore_injected_copy,
)


def run_plain_prefill(run, args, form, initial_state, family, publish, record, root):
    # Keep the full-row projection/evaluator root in every capture.
    # Distinct singleton projection arithmetic is not an exact oracle.
    cases = {}

    def capture(name, begin, slot, position, ids, state, selected=True):
        proof, post = run(
            name,
            begin,
            slot,
            position,
            ids,
            state,
            selected=selected,
            force_prefill=True,
        )
        cases[name] = proof
        return proof, post

    # Muse's conservative gate admission uses the complete32-row chunk.
    # A full chunk cannot also have a nonzero input begin; shift only
    # its output slot, and retain B2 for the dependent singleton.
    live_rows = 32 if args.muse_prefill else 17
    bulk_begin = 0 if args.muse_prefill else 2
    ids = list(range(100, 100 + live_rows))
    fresh, fresh_state = capture("prefill_fresh", 0, 0, 0, ids, initial_state)
    offset, offset_state = capture(
        "prefill_offset", bulk_begin, 7, 0, ids, initial_state
    )
    assert fresh == offset, (form, f"same-root bulk B0/S0 vs B{bulk_begin}/S7")
    dependent, _ = capture("prefill_dependent", 0, 0, live_rows, [400], fresh_state)
    offset_dependent, _ = capture(
        "prefill_offset_dependent", 2, 7, live_rows, [400], offset_state
    )
    assert dependent == offset_dependent, (form, "same-root dependent offsets")
    # Reset supplies the original request-owned initial state after the
    # dependent invocations; it does not claim position zero clears KV.
    reset, _ = capture("prefill_reset", bulk_begin, 7, 0, ids, initial_state)
    assert reset == offset, (form, "reset replay")
    no_output, _ = capture(
        "prefill_no_output",
        bulk_begin,
        7,
        0,
        ids,
        initial_state,
        selected=False,
    )
    assert no_output[:2] == offset[:2], (form, "no-output state/residual")
    profiles = record.setdefault(f"{family}_prefill_validation", [])
    profiles.append(
        {
            "form": form,
            "root": root,
            "execution_rows": 32,
            "live_rows": live_rows,
            "dependent_position": live_rows,
            "dependent_token": 400,
            "case_proofs": cases,
            "scope": "same full root; reset rebinds initial state; no singleton-root or math-oracle claim",
        }
    )
    if args.muse_prefill:
        profiles[-1].update(
            offset_bulk_begin=0, offset_bulk_slot=7, dependent_offset_begin=2
        )
    if len(profiles) == 2:
        assert (
            profiles[0]["case_proofs"] == profiles[1]["case_proofs"]
        ), "SOURCE/BC full-root state/residual/selected bytes"
    publish()


def run_singleton_late_history(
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
):
    if windowed:
        record["window_validation"]["criteria"] = (
            "Singleton eight-case SOURCE/BC state/feedback/reset only; "
            "later N3/window-edge metamorphic matrix is not executed"
        )
        record["window_validation"]["metamorphic_matrix_executed"] = False
        record["window_validation"]["numerical_oracle"] = (
            "Separate window/sink F64 and actual-sink scalar-reference region checks; "
            "this mode compares SOURCE/BC and state/reset ownership only"
        )
    record["singleton_validation"] = {
        "root": args.decode_root,
        "history": "defined synthetic zero K/V, nonidentity64page map; not real-text prefill",
        "criteria": "SOURCE/BC bitwise state/active/selected guards, predicted-ID feedback, p255/256 and p2046/2047/2048, dirty reset/replay",
        "numerical_oracle": (
            "separate window/sink F64 and actual-sink scalar-reference checks; no checkpoint-accuracy oracle"
            if windowed
            else (
                "separate component F64 and native F32 checks; no checkpoint-accuracy oracle"
                if family == "phi3"
                else "separate component F64 and native short F16-P checks"
            )
        ),
    }

    def prediction(proof):
        assert proof[2] is not None
        return struct.unpack("<i", bytes.fromhex(proof[2]))[0]

    fresh, fresh_state = run("singleton_fresh", 0, 0, 0, [100], initial_state)
    short, short_state = run("singleton_p255", 0, 0, 255, [100], initial_state)
    run("singleton_p256", 0, 7, 256, [prediction(short)], short_state)
    before, before_state = run("singleton_p2046", 0, 0, 2046, [100], initial_state)
    at, at_state = run(
        "singleton_p2047", 0, 7, 2047, [prediction(before)], before_state
    )
    after, after_state = run("singleton_p2048", 0, 0, 2048, [prediction(at)], at_state)
    replay, replay_state = run(
        "singleton_late_replay", 0, 0, 2046, [100], initial_state
    )
    assert replay == before and replay_state == before_state, (
        form,
        "fresh late replay",
    )
    reset, reset_state = run("singleton_dirty_reset", 0, 0, 0, [100], after_state)
    assert reset[0] == fresh[0] and reset[2] == fresh[2], (
        form,
        "dirty reset active/selected",
    )
    assert observations["singleton_dirty_reset"] == observations["singleton_fresh"], (
        form,
        "dirty reset active/selected/new KV",
    )
    for plane in range(plane_count):
        offset = (
            kv_begin
            + (plane * pool_capacity + physical_position(0)) * plane_token_bytes
        )
        assert (
            reset_state[offset : offset + plane_token_bytes]
            == fresh_state[offset : offset + plane_token_bytes]
        )


def run_phi_late_history(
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
):
    # Defined zero keys plus distinct finite early/far V bands. Every
    # prior slot is initialized; this is synthetic state, not text.
    history = initial_state

    def copied_state(name, source):
        if mapped_state:
            target = MappedState.create(work / (name + ".raw"), len(source))
            if source is initial_state:
                target.data[:state_begin] = source[:state_begin]
                target.data[state_bytes:] = source[state_bytes:]
            else:
                zero = bytes(MappedState.chunk)
                for i in range(0, len(source), MappedState.chunk):
                    block = source[i : i + MappedState.chunk]
                    # Preserve sparse zero pages in the synthetic history;
                    # no prior state byte is left undefined.
                    if block != zero[: len(block)]:
                        target.data[i : i + len(block)] = block
            (work / (name + ".raw")).unlink()
            return target
        return bytearray(source)

    def fill_band(target, low, high, value):
        # Original first-layer V plane; end-to-end output must witness
        # this attention input, while remaining layers execute normally.
        row = struct.pack(
            "<" + "e" * (plane_token_bytes // 2),
            *([value] * (plane_token_bytes // 2)),
        )
        for position in range(low, high):
            offset = (
                kv_begin
                + (pool_capacity + physical_position(position)) * plane_token_bytes
            )
            (target.data if mapped_state else target)[
                offset : offset + plane_token_bytes
            ] = row

    history = copied_state("history", initial_state)
    position = context - 2
    width = min(128, position // 4)
    fill_band(history, 0, width, 1.0)
    fill_band(history, position - width, position, -1.0)
    if not mapped_state:
        history = bytes(history)
    first, first_state = run("late_first", 0, 0, position, [100], history)
    if args.phi_preflight:
        del first_state, history
        return
    dependent = struct.unpack("<i", bytes.fromhex(first[2]))[0]
    late_tokens = [100, dependent]
    whole, whole_state = run("late_whole", 0, 0, position, late_tokens, history)
    appended, appended_state = run(
        "late_append", 0, 0, position + 1, [dependent], first_state
    )
    assert whole[1:] == appended[1:], (form, "late append state/output")
    # Only the final residual row is shared by the two call shapes.
    assert last_residual["late_whole"] == last_residual["late_append"]
    del whole_state, first_state, appended_state
    for name, low, high in (
        ("early", 0, width),
        ("far", position - width, position),
    ):
        perturbed = copied_state("perturbed_" + name, history)
        fill_band(perturbed, low, high, 64.0)
        if not mapped_state:
            perturbed = bytes(perturbed)
        run("late_" + name, 0, 0, position, late_tokens, perturbed)
        assert observations["late_" + name][0] != observations["late_whole"][0], (
            form,
            name,
            "history had no observable effect",
        )
        del perturbed
    run("late_rejected_position", 0, 0, context, [400], history, rejected=True)
    run(
        "late_rejected_crossing",
        0,
        0,
        context - 1,
        [400, 500],
        history,
        rejected=True,
    )
    run("late_rejected_input_span", 7, 0, 0, [400, 500], history, rejected=True)
    run(
        "late_rejected_row_count",
        0,
        0,
        0,
        [400] * (tokens_capacity + 1),
        history,
        rejected=True,
    )
    run("late_rejected_negative_slot", 0, -1, 0, [400], history, rejected=True)
    run("late_fresh", 0, 0, 0, [100, 200, 300], initial_state)
    run("late_reset", 0, 0, 0, [100, 200, 300], history)
    assert observations["late_fresh"] == observations["late_reset"], (
        form,
        "active reset replay",
    )
    del history


def run_lfm3_window_continuation(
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
):
    chunks = [[100 + 100 * part + i for i in range(128)] for part in range(3)]

    def predicted(proof):
        assert proof[2] is not None
        token = struct.unpack("<i", bytes.fromhex(proof[2]))[0]
        assert 0 <= token < vocabulary and token != eos, (
            form,
            "fixed feedback workload terminated; do not feed EOS or skip a step",
        )
        return token

    _, state = run("lfm3_window_prefix0", 0, 0, 0, chunks[0], initial_state)
    _, prefix_state = run("lfm3_window_prefix128", 0, 0, 128, chunks[1], state)
    bulk, bulk_state = run(
        "lfm3_window_continuation256", 0, 7, 256, chunks[2], prefix_state
    )
    d1, state = run("lfm3_window_decode384", 0, 0, 384, [predicted(bulk)], bulk_state)
    _, state = run("lfm3_window_decode385", 0, 7, 385, [predicted(d1)], state)
    _, replay = run("lfm3_window_reset_prefix0", 0, 0, 0, chunks[0], initial_state)
    _, replay = run("lfm3_window_reset_prefix128", 0, 0, 128, chunks[1], replay)
    reset, replay = run(
        "lfm3_window_reset_continuation256", 0, 7, 256, chunks[2], replay
    )
    assert reset == bulk and replay == bulk_state, (form, "window reset replay")
    ranges = lfm3_expired_local_ranges(
        lfm3_windows,
        kv_begin,
        pool_capacity,
        plane_token_bytes,
        physical_position(0),
    )
    assert len(ranges) == 10
    poison_records = []
    for label, word in (("a", 0x7E55), ("b", 0x7E66)):
        poisoned = bytearray(prefix_state)
        for low, high in ranges:
            poisoned[low:high] = struct.pack("<H", word) * ((high - low) // 2)
        poisoned = bytes(poisoned)
        proof, poisoned_state = run(
            "lfm3_window_expired_local_" + label,
            0,
            7,
            256,
            chunks[2],
            poisoned,
        )
        assert proof[0] == bulk[0] and proof[2] == bulk[2], (
            form,
            label,
            "expired local KV changed output or selection",
        )
        normalized = lfm3_restore_injected_copy(
            prefix_state, poisoned, poisoned_state, ranges
        )
        assert normalized == bulk_state, (form, label, "normalized whole state")
        poison_records.append(
            {
                "case": "lfm3_window_expired_local_" + label,
                "f16_payload": word,
                "injected_ranges": ranges,
                "input_state_sha256": state_digest(poisoned),
                "raw_output_state_sha256": state_digest(poisoned_state),
                "normalized_copy_state_sha256": state_digest(normalized),
                "baseline_output_state_sha256": state_digest(bulk_state),
                "injected_bytes_unchanged": True,
                "active_and_selected_equal": True,
                "normalized_whole_state_equal": True,
            }
        )
    record.setdefault("lfm3_window_continuation", []).append(
        {
            "form": form,
            "prompt_tokens": 384,
            "full_chunks": 3,
            "selected_continuation_base": 256,
            "selected_continuation_count": 128,
            "dependent_decode_steps": 2,
            "attention_windows": lfm3_windows,
            "reset_replay_matches": True,
            "expired_local_poison": poison_records,
            "numerical_scope": "actual generated command/state/IDs; independent arithmetic remains operation-owned",
        }
    )
    publish()


def run_llama_continuation(run, form, initial_state, eos, publish, record, vocabulary):
    # These are the maintained runner's existing valid-ID seed pattern.
    # A full third chunk crosses native's absolute256 arithmetic bound.
    chunks = [[100 + 100 * part + i for i in range(128)] for part in range(3)]

    def predicted(proof):
        assert proof[2] is not None
        token = struct.unpack("<i", bytes.fromhex(proof[2]))[0]
        assert 0 <= token < vocabulary and token != eos, (
            form,
            "fixed feedback workload terminated; do not feed EOS or skip a step",
        )
        return token

    _, state = run("llama_prefix0", 0, 0, 0, chunks[0], initial_state)
    _, state = run("llama_prefix128", 0, 0, 128, chunks[1], state)
    bulk, bulk_state = run("llama_continuation256", 0, 7, 256, chunks[2], state)
    d1, state = run("llama_decode384", 0, 0, 384, [predicted(bulk)], bulk_state)
    _, state = run("llama_decode385", 0, 7, 385, [predicted(d1)], state)
    # Restore exact visible inputs and replay the original three chunks;
    # compare to chunk3 BEFORE dependent decode changed its state.
    _, replay = run("llama_reset_prefix0", 0, 0, 0, chunks[0], initial_state)
    _, replay = run("llama_reset_prefix128", 0, 0, 128, chunks[1], replay)
    reset, replay = run("llama_reset_continuation256", 0, 7, 256, chunks[2], replay)
    assert reset == bulk and state_digest(replay) == state_digest(bulk_state), (
        form,
        "three-chunk initial-state reset/replay",
    )
    record.setdefault("llama_continuation", []).append(
        {
            "form": form,
            "prompt_tokens": 384,
            "full_chunks": 3,
            "selected_continuation_base": 256,
            "selected_continuation_count": 128,
            "dependent_decode_steps": 2,
            "reset_replay_matches": True,
            "numerical_scope": "actual generated command/state/IDs; independent arithmetic remains operation-owned",
        }
    )
    publish()
