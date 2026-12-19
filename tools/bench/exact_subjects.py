# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Header-sized operands and independent oracles for production hotspot cuts."""

import math
import struct

if __package__:
    from . import fixture_support as fixtures
else:
    import fixture_support as fixtures

pack = fixtures.pack


def attention(s, dims, route, pitch):
    rows, context, key_width, value_width, qh, kh, window = dims
    head = 128 if route in ("expanded_mla", "portable_expanded") else key_width
    gated = route in ("portable_sigmoid", "softplus")
    pool, pages = fixtures.paged_geometry(context)
    pitch = pitch or head * kh
    qwidth = qh * head
    physical_plane = pool * pitch
    base = context - rows
    # Equal, finite scores with position-, head-, and lane-dependent values
    # give a cheaply computed independent causal/window oracle.
    stripe = [(i % 9 - 4) / 16 for i in range(head * kh)]
    values = [0.0] * physical_plane
    for t in range(context):
        level = (t % 7 - 3) / 8
        values[t * pitch : t * pitch + len(stripe)] = [
            v + level if i % head < value_width else 0.0 for i, v in enumerate(stripe)
        ]
    prefix = [0]
    for t in range(context):
        prefix.append(prefix[-1] + (t % 7 - 3))
    output = []
    for t in range(base + 1, context + 1):
        start = max(0, t - window) if window else 0
        count = t - start
        mean = (prefix[t] - prefix[start]) / (8 * count)
        for q in range(qh):
            k = q // (qh // kh)
            # The sink adds a zero logit and no value to the denominator.
            weight = count / (count + 1) if route == "sink" else 1.0
            if gated:
                weight *= math.log(2) if route == "softplus" else 0.5
            output.extend(
                (v + mean) * weight if i < value_width else 0.0
                for i, v in enumerate(stripe[k * head : (k + 1) * head])
            )
    s.constants_of(
        C=rows,
        H=head,
        QH=qh,
        KH=kh,
        M=pitch,
        capacity=context,
        pool=pool,
        window=window,
        pages=pages,
        cache_bytes=4 * physical_plane,
        key_origin=0,
        value_origin=2 * physical_plane,
        layer=0,
        layers=1,
        key_width=key_width,
        value_width=value_width,
    )
    s.constants_of("offset", origin=0)
    s.constants_of("f32", scale=1 / math.sqrt(key_width))
    if route == "sink":
        s.constants_of("offset", stride=2 * pitch, value_plane=2 * physical_plane)
        views, types = s.views(sinks="view<[%QH]xf32>")
        s.template(
            "llm.attention.decode_sink_rows",
            "H C QH KH capacity window pool".split(),
            [
                "scale",
                "stride",
                "origin",
                "value_plane",
                "origin",
                "origin",
                "origin",
                "origin",
                "epoch",
                "map",
                "query",
                "cache",
                *views,
                "product",
            ],
            ["f32", *["offset"] * 7, *["buffer"] * 4, *types, "buffer"],
        )
    elif route.startswith("portable"):
        s.constants_of("offset", stride=2 * pitch, value_plane=2 * physical_plane)
        s.constants_of("f32", cap=0.0)
        s.constants_of("i1", strict=1, gated=int(gated))
        s.template(
            "llm.portable.attention.evaluate",
            "H C QH KH capacity window pool".split(),
            "scale cap stride origin value_plane origin origin origin origin epoch map query cache product strict gated origin".split()
            + ["gate" if gated else "query"],
            [
                "f32",
                "f32",
                *["offset"] * 7,
                *["buffer"] * 5,
                "i1",
                "i1",
                "offset",
                "buffer",
            ],
        )
    elif route == "softplus":
        s.constants_of(gate_kind=1)
        s.template(
            "llm.attention.decode_gated_rows",
            "gate_kind H C QH KH layer layers capacity window pool".split(),
            "scale origin origin origin epoch map query gate cache product".split(),
            ["f32", *["offset"] * 3, *["buffer"] * 6],
        )
    elif route == "padded":
        s.padded_attention()
    elif route == "expanded_mla":
        s.template(
            "llm.attention.decode_padded_h128",
            "key_width value_width C QH KH layer layers capacity pool".split(),
            "scale origin origin origin epoch map query cache product".split(),
            ["f32", "offset", "offset", "offset", *["buffer"] * 5],
        )
    else:
        s.decoder_attention(
            head, decode=route != "ordinary_prefill", windowed=route == "window"
        )
    return s.emit(
        [
            *fixtures.paged_buffers(pages),
            ("query", "f32", rows * qwidth, 0.0625),
            ("cache", "i8", 4 * physical_plane, -113),
            ("product", "f32", len(output), -123.0),
            *([("sinks", "f32", qh, 0.0)] if route == "sink" else []),
            *([("gate", "f32", rows * qh, 0.0)] if gated else []),
        ],
        {
            **fixtures.paged_inputs(rows, base, range(pages)),
            "cache": bytes(2 * physical_plane) + pack(values, "e"),
        },
        {"product": pack(output)},
        (("product", (0.0007, 0.002)),),
    )


def latent(s, dims, scale):
    rows, context, heads, width, rank = dims
    pool, pages = fixtures.paged_geometry(context)
    base = context - rows
    stripe = [(i % 11 - 5) / 32 for i in range(width)]
    # Identical latent keys make the independent softmax result the value
    # prefix for every row; history and newly published rows must both be valid.
    start = stripe * base + [-19.0] * ((pool - base) * width)
    after = stripe * context + [-19.0] * ((pool - context) * width)
    s.constants_of(
        C=rows, heads=heads, width=width, rank=rank, capacity=context, pool=pool
    )
    s.constants_of("offset", zero=0, control_origin=0, map_origin=0)
    s.constants_of("f32", scale=scale)
    s.template(
        "llm.attention.latent_prefix",
        "C heads width rank capacity pool".split(),
        "zero control_origin map_origin scale epoch map query key cache product".split(),
        ["offset", "offset", "offset", "f32", *["buffer"] * 6],
    )
    return s.emit(
        [
            *fixtures.paged_buffers(pages),
            ("query", "f32", rows * heads * width, 0.125),
            ("key", "f32", rows * width, -11.0),
            ("cache", "f16", len(start), -29.0),
            ("product", "f32", rows * heads * rank, -123.0),
        ],
        {
            **fixtures.paged_inputs(rows, base, range(pages)),
            "key": pack(stripe * rows),
            "cache": pack(start, "e"),
        },
        {"cache": pack(after, "e"), "product": pack(stripe[:rank] * (rows * heads))},
        (("product", (0.0002, 0.001)),),
    )


def per_head(s, dims, tag, size):
    from canonical_fixtures import encoded_weight

    rows, k, n, heads, istride, ostride = dims
    if tag in (0, 1, 30):
        logical = [[(i % 11 - 5) / 256 for i in range(k)] for _ in range(4)]
        if tag == 30:
            patterns = [
                pack(
                    (struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in bank),
                    "H",
                )
                for bank in logical
            ]
        else:
            patterns = [pack(bank, "f" if tag == 0 else "e") for bank in logical]
    else:
        wire, logical = encoded_weight(tag, k, 4)
        patterns = [
            wire[i * len(wire) // 4 : (i + 1) * len(wire) // 4] for i in range(4)
        ]
    encoded = b"".join(patterns[i % 4] for i in range(heads * n))
    if len(encoded) != size:
        raise ValueError("rank-3 encoded size differs from the GGUF binding")
    # Nonzero output, codec-defined row order, and an untouched output stride tail.
    dot = [sum(0.125 * v for v in w) for w in logical]
    expected = []
    for head in range(heads):
        expected.extend(dot[(head * n + col) % 4] for col in range(n))
        expected.extend([-123.0] * (ostride - n))
    s.constants_of(
        C=rows,
        heads=heads,
        K=k,
        N=n,
        istride=istride,
        ostride=ostride,
        tag=tag,
        size=size,
    )
    s.constants_of("offset", origin=0)
    s.body += "  %wire = buffer.view %weight[%origin] : buffer -> view<[%size]xi8>\n"
    s.template(
        "llm.projection.per_head",
        "C heads K N istride ostride tag size".split(),
        "count input wire product".split(),
        ["buffer", "buffer", "view<[%size]xi8>", "buffer"],
    )
    return s.emit(
        [
            ("count", "i32", 3, -77),
            ("input", "f32", rows * heads * istride, 0.125),
            ("weight", "i8", size, 91),
            ("product", "f32", rows * heads * ostride, -123.0),
        ],
        {"count": pack((rows, 0, 0), "i"), "weight": encoded},
        {"product": pack(expected * rows)},
        (("product", (0.0002, 0.001)),),
    )


def shortconv(s, dims, base):
    rows, width, _ = dims
    initial = (0.25, -0.125) if base else (0.0, 0.0)
    coefficients = (0.25, -0.5, 0.75)
    hist = list(initial)
    output = []
    for _ in range(rows):
        next_value = 0.125 * 0.5
        output.append(
            0.25 * sum(x * w for x, w in zip((*hist, next_value), coefficients))
        )
        hist = [hist[1], next_value]
    s.constants_of(C=rows, E=width, B=width * 3)
    s.constants_of("offset", history=0, origin=0)
    weights, types = s.views(weight="view<[%B]xf32>")
    s.call(
        "template",
        "llm.platform.recurrent.shortconv3",
        (),
        [
            "C",
            "E",
            "B",
            "history",
            "origin",
            "count",
            "epoch",
            "bcx",
            *weights,
            "state",
            "product",
        ],
        [
            "index",
            "index",
            "index",
            "offset",
            "offset",
            "buffer",
            "buffer",
            "buffer",
            *types,
            "buffer",
            "buffer",
        ],
    )
    return s.emit(
        [
            ("count", "i32", 3, -77),
            ("epoch", "i32", 5, -77),
            ("bcx", "f32", rows * 3 * width, -77.0),
            ("weight", "f32", width * 3, -77.0),
            ("state", "f32", 2 * width, -45.0),
            ("product", "f32", rows * width, -123.0),
        ],
        {
            "count": pack((rows, 0, 0), "i"),
            "epoch": pack((rows, base, 0, 0, 0), "i"),
            "bcx": pack(([0.125] * width + [0.25] * width + [0.5] * width) * rows),
            "weight": pack(coefficients * width),
            "state": pack([0.25] * width + [-0.125] * width),
        },
        {
            "state": pack([hist[0]] * width + [hist[1]] * width),
            "product": pack(v for out in output for v in [out] * width),
        },
    )


def mamba(s, dims, base):
    rows, groups, heads, inner, state_width, _ = dims
    convolved = inner + 2 * groups * state_width
    projected = inner + convolved + heads
    # A zero log transition gives exact unit decay. Constant nonzero B/C/X
    # make both the state update and the skip/gate output observable.
    x, z, bc = 0.25, 0.125, 0.25
    dt = math.log1p(math.exp(z))
    delta = dt * bc * x
    gate = z / (1 + math.exp(-z))
    prior = 0.125 if base else 0.0
    expected = [
        (x + state_width * bc * (prior + (t + 1) * delta)) * gate for t in range(rows)
    ]
    facts = {
        "mamba_conv_width": convolved,
        "mamba_input_width": projected,
        "mamba_groups": groups,
        "mamba_heads": heads,
        "mamba_head_width": inner // heads,
    }
    s.constants_of(C=rows, W=inner, D=state_width, H=heads)
    s.constants_of("offset", zero=0, origin=0)
    weights, types = s.views(
        decay="view<[%H]xf32>", skip="view<[%H]xf32>", dt_bias="view<[%H]xf32>"
    )
    s.call(
        "template",
        "llm.platform.recurrent.mamba_scan",
        (),
        [
            "C",
            "W",
            "D",
            "H",
            "zero",
            "count",
            "projected",
            "convolved",
            *weights,
            "state",
            "product",
        ],
        [
            "index",
            "index",
            "index",
            "index",
            "offset",
            "buffer",
            "buffer",
            "buffer",
            *types,
            "buffer",
            "buffer",
        ],
    )
    return "".join(
        f"config.def @nemotron.model.{key} = {v} : index\n" for key, v in facts.items()
    ) + s.emit(
        [
            ("count", "i32", 3, -77),
            ("projected", "f32", rows * projected, z),
            ("convolved", "f32", rows * convolved, bc),
            ("decay", "f32", heads, 0.0),
            ("skip", "f32", heads, 1.0),
            ("dt_bias", "f32", heads, 0.0),
            ("state", "f32", inner * state_width, prior),
            ("product", "f32", rows * inner, -123.0),
        ],
        {"count": pack((rows, 0, 0), "i")},
        {
            "state": pack([prior + rows * delta] * (inner * state_width)),
            "product": pack(v for out in expected for v in [out] * inner),
        },
        (("state", (0.0001, 0.001)), ("product", (0.0002, 0.001))),
    )


def experts(s, dims, route, top, tags, sizes):
    rows, hidden, width, count = dims
    s.constants_of(
        C=rows,
        D=hidden,
        F=width,
        X=count,
        T=top,
        gt=tags[0],
        ut=tags[1],
        dt=tags[2],
        gb=sizes[0],
        ub=sizes[1],
        db=sizes[2],
    )
    s.constants_of("offset", origin=0)
    banks = dict(gate="view<[%gb]xi8>", up="view<[%ub]xi8>", down="view<[%db]xi8>")
    # 0x7f encodes a normal MXFP4 exponent and paired -6/+6 codes.
    # Constant activations retain the bias-only oracle and time normal decode.
    weight_fill = 127 if route == "mxfp4" else 0
    buffers = [
        ("active", "i32", 3, -77),
        ("input", "f32", rows * hidden, 0.125),
        *[(name, "i8", size, weight_fill) for name, size in zip(banks, sizes)],
    ]
    inputs = {"active": pack((rows, 0, 0), "i")}
    if route != "shared":
        ids = [(row * top + slot) % count for row in range(rows) for slot in range(top)]
        buffers += [
            ("ids", "i32", rows * top, -1),
            ("weights", "f32", rows * top, 1 / top),
        ]
        inputs["ids"] = pack(ids, "i")
    product_size = rows * hidden
    initial, expected = -0.5, 0.0
    configs = ""
    if route == "indexed":
        views, types = s.views(**banks)
        s.template(
            "llm.ffn.selected_experts",
            "C D F X T gt ut dt gb ub db".split(),
            ["active", "input", "ids", "weights", *views, "product"],
            [*["buffer"] * 4, *types, "buffer"],
        )
    elif route == "bucketed":
        product_size *= top
        views, types = s.views(
            active="view<3xi32>",
            ids="view<[%C]x[%T]xi32>",
            input="view<[%C]x[%D]xf32>",
            **banks,
            product="view<[%C]x[%T]x[%D]xf32>",
        )
        s.template(
            "llm.ffn.grouped_generic.swiglu",
            "C D F X T gt ut dt gb ub db".split(),
            views,
            types,
        )
    elif route == "shared":
        from fixture_config import fixture_config

        maximum_width = max(hidden, width)
        configs = fixture_config(
            tokens=512,
            outputs=maximum_width,
            groups=512 * ((maximum_width + 127) // 128),
        )
        views, types = s.views(**banks)
        s.constants.append(
            f"  %prefill = scalar.constant {str(rows > 1).lower()} : i1\n"
        )
        s.call(
            "template",
            "llm.ffn.corrected_shared_products",
            (),
            [
                "prefill",
                *"C D F gt ut dt gb ub db".split(),
                "active",
                "input",
                *views,
                "product",
            ],
            ["i1", *["index"] * 9, "buffer", "buffer", *types, "buffer"],
        )
    else:
        buffers += [
            ("bg", "f32", count * width, 0.125),
            ("bu", "f32", count * width, 0.125),
            ("bd", "f32", count * hidden, 0.25),
        ]
        common = dict(active="view<3xi32>", ids="view<[%C]x4xi32>")
        if rows == 1:
            views, types = s.views(
                **common,
                weights="view<[%C]x4xf32>",
                input="view<[%C]x[%D]xf32>",
                gate="view<[%gb]xi8>",
                up="view<[%gb]xi8>",
                down="view<[%db]xi8>",
                bg="view<[%X]x[%F]xf32>",
                bu="view<[%X]x[%F]xf32>",
                bd="view<[%X]x[%D]xf32>",
                product="view<[%C]x[%D]xf32>",
            )
            s.template(
                "llm.ffn.mxfp4_decode_residual", "C D F X gb db".split(), views, types
            )
            expected = initial + 0.25
        else:
            product_size *= top
            views, types = s.views(
                **common,
                input="view<[%C]x2880xf32>",
                **{name: "view<141004800xi8>" for name in banks},
                bg="view<32x2880xf32>",
                bu="view<32x2880xf32>",
                bd="view<32x2880xf32>",
                product="view<[%C]x4x2880xf32>",
            )
            s.template(
                "llm.ffn.grouped_half.mxfp4_experts_selected", ["C"], views, types
            )
            expected = 0.25
    buffers.append(("product", "f32", product_size, initial))
    return configs + s.emit(
        buffers,
        inputs,
        {"product": pack([expected]) * product_size},
        (("product", (0.0001, 0.001)),),
        unchecked=tuple(banks),
    )


def moe_router(
    s, dims, groups, kept, score, normalized, scale, biased, adversarial=False
):
    rows, width, experts, top = dims
    # Strictly monotone logits make group and expert selection unambiguous.
    # The final groups have the largest top-two sums for either score policy.
    matrix = [(i - experts / 2) * 32 / (width * experts) for i in range(experts)]
    logit = [w * width / 8 for w in matrix]
    if score == 1:
        unnormalized = [math.exp(x - logit[-1]) for x in logit]
        probability = [x / sum(unnormalized) for x in unnormalized]
    else:
        probability = [1 / (1 + math.exp(-x)) for x in logit]
    correction = [0.03125 if biased else 0.0] * experts
    if adversarial:
        # One high-scoring expert is in a group with a weak runner-up, so
        # ignoring group eligibility changes the result. Within a kept group,
        # make the corrected ranking differ from the uncorrected ranking.
        correction[0] += 0.78
        correction[-9] += 0.08
    ranking = [p + b for p, b in zip(probability, correction)]
    selected = range(experts)
    if groups > 1:
        group_size = experts // groups

        def members(group):
            return range(group * group_size, (group + 1) * group_size)

        def group_score(group):
            return sum(sorted((ranking[i] for i in members(group)), reverse=True)[:2])

        winning_groups = sorted(range(groups), key=lambda g: (-group_score(g), g))[
            :kept
        ]
        selected = [i for g in winning_groups for i in members(g)]
    ids = sorted(selected, key=lambda i: (-ranking[i], i))[:top]
    weights = [probability[i] for i in ids]
    total = sum(weights) if normalized else 1.0
    s.constants_of(
        C=rows,
        E=experts,
        D=width,
        T=top,
        groups=groups,
        kept=kept,
        normalization=0 if normalized else 2,
    )
    s.constants_of("f32", scale=scale)
    s.constants.append(f"  %biased = scalar.constant {str(biased).lower()} : i1\n")
    s.constants.append(f"  %softmax = scalar.constant {str(score == 1).lower()} : i1\n")
    wide = experts > 256
    if wide and biased:
        s.constants_of("offset", origin=0)
        values, types = s.views(
            input="view<[%C]x[%D]xf32>",
            router="view<[%E]x[%D]xf32>",
            count="view<3xi32>",
            bias="view<[%E]xf32>",
            ids="view<[%C]x[%T]xi32>",
            weights="view<[%C]x[%T]xf32>",
        )
        symbol = "llm.routing.wide_topk"
        kind, grid = "template", []
    else:
        values = [
            "input",
            "router",
            "count",
            "bias" if biased else "router",
            "ids",
            "weights",
        ]
        types = ["buffer"] * len(values)
        symbol = "llm.routing.probability_topk_" + ("wide" if wide else "policy")
        kind, grid = "kernel", ["C"]
    s.call(
        kind,
        symbol,
        grid,
        [
            "C",
            "E",
            "D",
            "T",
            "scale",
            "biased",
            "softmax",
            "normalization",
            "groups",
            "kept",
            *values,
        ],
        [*["index"] * 4, "f32", "i1", "i1", *["index"] * 3, *types],
    )
    return s.emit(
        [
            ("input", "f32", rows * width, 0.125),
            ("router", "f32", experts * width, -77.0),
            ("count", "i32", 3, -77),
            ("ids", "i32", rows * top, -1),
            ("weights", "f32", rows * top, -77.0),
            *([("bias", "f32", experts, 0.03125)] if biased else []),
        ],
        {
            "count": pack((rows, 0, 0), "i"),
            "router": b"".join(pack([w]) * width for w in matrix),
            **({"bias": pack(correction)} if adversarial else {}),
        },
        {
            "ids": pack(ids, "i") * rows,
            "weights": pack(x * scale / total for x in weights) * rows,
        },
        (("weights", (0.0001, 0.001)),),
    )


def gdn(s, dims, key_heads, value_heads, width, head, base):
    rows, _, _ = dims
    qk = key_heads * head
    qkv = 2 * qk + width
    state = width * head
    configs = {
        "gdn_gate_row_bytes": value_heads * 4,
        "gdn_inverse_row_bytes": key_heads * 8,
        "projection_row_bytes": width * 4,
        "gdn_qkv_size": qkv,
        "gdn_width": width,
        "gdn_qk_norm_elements": key_heads * 2,
        "gdn_capture_qkv_elements": qkv * 4,
        "gdn_state_elements": state,
        "gdn_value_heads": value_heads,
        "gdn_key_heads": key_heads,
        "gdn_head_size": head,
        "gdn_q_channels": qk,
        "gdn_v_base": 2 * qk,
        "gdn_column_tiles": head // 4,
    }
    s.constants_of(C=rows, spans=1, heads=value_heads)
    s.constants_of("offset", origin=0)
    s.constants_of("f32", epsilon=0.000001)
    views, types = s.views(a="view<[%heads]xf32>", bias="view<[%heads]xf32>")
    s.call(
        "template",
        "llm.gdn.recurrence",
        (),
        [
            "C",
            "spans",
            "epsilon",
            "heads",
            "epoch",
            "row_table",
            "origin",
            "qkv",
            "inverse",
            "alpha",
            "beta",
            *views,
            "state",
            "product",
        ],
        [
            "index",
            "index",
            "f32",
            "index",
            "buffer",
            "buffer",
            "offset",
            *["buffer"] * 4,
            *types,
            "buffer",
            "buffer",
        ],
    )
    # Zero Q and K give zero product and leave continued state invariant
    # when A is zero. A fresh epoch must discard the seeded state.
    prior = 0.125 if base else 0.0
    return "".join(
        f"config.def @qwen.model.{name} = {v} : index\n" for name, v in configs.items()
    ) + s.emit(
        [
            ("epoch", "i32", 8, -77),
            ("row_table", "i32", 8, 0),
            ("qkv", "f32", rows * qkv, 0.0),
            ("inverse", "f32", rows * key_heads * 2, 1.0),
            ("alpha", "f32", rows * value_heads, 0.0),
            ("beta", "f32", rows * value_heads, 0.0),
            ("a", "f32", value_heads, 0.0),
            ("bias", "f32", value_heads, 0.0),
            ("state", "f32", state, 0.125),
            ("product", "f32", rows * width, -123.0),
        ],
        {"epoch": pack((rows, 1, 0, rows, base, 0, 0, -1), "i")},
        {"state": pack([prior]) * state, "product": pack([0.0]) * (rows * width)},
        (("state", (0.0001, 0.001)), ("product", (0.0001, 0.001))),
    )


def gdn_bf16(s, dims, key_heads, value_heads, width, head, _base):
    rows, _, _ = dims
    qkv = 2 * key_heads * head + width
    state_bytes = 4 * width * head
    state_words = state_bytes // 4 + 3 * qkv // 2
    s.constants_of(C=rows, spans=1)
    s.constants_of("offset", convolution=state_bytes, origin=0)
    s.template(
        "llm.platform.recurrent.gdn_bf16",
        "C spans".split(),
        "epoch origins convolution origin qkv weight state convolved norm alpha beta a bias product".split(),
        ["buffer", "buffer", "offset", "offset", *["buffer"] * 10],
    )
    # A fresh span must clear stale history and matrix state. Zero Q/K/V keep
    # both zero after the update. Check output and state, initially poisoned.
    return (
        f"config.def @loom_port.model.token_capacity = {rows} : index\n"
        f"config.def @qwen4exp.model.ssm_value_heads = {value_heads} : index\n"
        + s.emit(
            [
                ("epoch", "i32", 9, -77),
                ("origins", "i32", 10, 0),
                ("qkv", "f16", rows * qkv, 0.0),
                ("weight", "f32", 4 * qkv, 0.125),
                ("state", "f32", state_words, 0.125),
                ("convolved", "f16", rows * qkv, -123.0),
                ("norm", "f32", rows * 2 * key_heads, -123.0),
                ("alpha", "f32", rows * value_heads, 0.0),
                ("beta", "f32", rows * value_heads, 0.0),
                ("a", "f32", value_heads, -0.125),
                ("bias", "f32", value_heads, 0.0),
                ("product", "f16", rows * width, -123.0),
            ],
            {"epoch": pack((rows, 1, 0, rows, 0, 0, 0, 0, 0), "i")},
            {
                "state": bytes(4 * state_words),
                "convolved": bytes(2 * rows * qkv),
                "norm": pack([1000.0]) * (rows * 2 * key_heads),
                "product": bytes(2 * rows * width),
            },
            (("norm", (0.001, 0.00001)),),
        )
    )


def render(root, name, mode, dims, *facts):
    subject = fixtures.Subject(name, fixtures.fixture_scenario(root))
    renderer = {
        "attention": attention,
        "mla": latent,
        "per_head": per_head,
        "shortconv": shortconv,
        "mamba2": mamba,
        "moe": experts,
        "shared_ffn": experts,
        "gdn": gdn,
        "gdn_bf16": gdn_bf16,
        "moe_router": moe_router,
    }[mode]
    return renderer(subject, dims, *facts)
