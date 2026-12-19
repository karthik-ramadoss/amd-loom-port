#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Full-vocabulary head cuts using maintained projection and scalar wire helpers.

Selected explicit output roles: Qwen2.5-7B Q6_K and Mellum2.1 Q8_0.
Only geometry/policy comes from those heads; synthetic sparse banks are not
real model values. No tensor payload is read by this generator.
"""

import importlib.util
import math
from pathlib import Path
import sys

# Actual fixture inputs, not production selection or a model registry.
CASES = {
    "qwen2_q6": (3584, 152064, 14),
    "q6_top1": (1024, 65539, 14),
    "mellum_q8": (2304, 98304, 8),
}
CODES = [127, -63, 31, -7, 127, 63, -31, 7] * 2 + [63, -31, 15, -3, 63, 31, -15, 3] * 2


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(prep, h, raw, family):
    k, vocab, tag = CASES[family]
    block, block_bytes = (256, 210) if tag == 14 else (32, 34)
    row_bytes = k // block * block_bytes
    weight_bytes = vocab * row_bytes
    normalized = [CODES[i % 32] / 128 for i in range(k)]
    packet = prep.packet_bytes(normalized, CODES * (k // 32), False)
    candidates = []
    for amplitude in ((-1, 1) if tag == 14 else (1,)):
        for seed in range(5):
            chunks = [
                h.packet(tag, 0, seed, b, amplitude=amplitude)
                for b in range(k // block)
            ]
            logical = []
            for chunk in chunks:
                for j in range(block):
                    q, d, minimum = h.decode(chunk, tag, j)
                    logical.append(q * d - minimum)
            score = h.F(math.fsum(x * w for x, w in zip(normalized, logical)))
            candidates.append((score, b"".join(chunks)))
    low, high = min(candidates, key=lambda x: x[0]), max(candidates, key=lambda x: x[0])
    assert 0 < high[0] and low[0] < high[0]
    anchors = [(0, low), (4095, low), (4096, high), (vocab - 1, high)]
    logits = [0.0] * vocab
    for index, (score, _) in anchors:
        logits[index] = score
    assert max(range(vocab), key=lambda i: (logits[i], -i)) == 4096

    out = h.Emit()
    raw.blob_initializer(
        out, "head.weights", [(i * row_bytes, wire) for i, (_, wire) in anchors]
    )
    text = [
        "// Copyright 2026 AMD ROCm™ Software\n// SPDX-License-Identifier: MIT\n",
        prep.fixture_config(
            tokens=1,
            outputs=1,
            groups=k // 128,
            overrides={"q6k" if tag == 14 else "q8_0": (1, vocab)},
        ),
        "config.def @loom_port.model.rms_epsilon = 9.999999974752427e-7 : f32\n",
        f"config.def @qwen38.greedy_argmax.output_capacity = {vocab} : index\n",
        """template.decl @llm.output.norm_last(%capacity:index,%begin:index,%origin:offset,%hidden:index,%control:buffer,%input:buffer,%gamma:view<[%hidden]xf32>,%output:buffer)
template.decl @llm.projection.project_prepared(%policy:index,%rows:index,%capacity:index,%hidden:index,%vocab:index,%tag:index,%bytes:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer,%weight:view<[%bytes]xi8>,%output:buffer)
func.decl pure @llm.projection.policy(%profile:index,%tag:index) -> (index)
template.decl @llm.output.last_greedy(%capacity:index,%begin:index,%origin:offset,%hidden:index,%vocab:index,%bytes:index,%policy:index,%tag:index,%input:buffer,%count:buffer,%gamma:view<[%hidden]xf32>,%weight:view<[%bytes]xi8>,%token:buffer)
""",
        prep.HEADER,
        "".join(out.lines),
    ]
    cuts = [
        ("prepared", 2),
        ("complete", 2),
        ("zero", 0),
        ("negative", -1),
        ("overflow", 4),
        ("full_head", 2),
    ]
    if family == "q6_top1":
        text.append(
            "template.decl @llm.platform.output.packed_top1(%policy:index,%K:index,%N:index,%tag:index,%B:index,%packed:buffer,%weight:view<[%B]xi8>,%output:buffer) -> (i1)\n"
            "template.decl @llm.output.select_logits_f32(%vocab:index,%logits:buffer,%token:buffer)\n"
        )
        cuts = [("fused", 2), ("unfused", 2)]
    for cut, active in cuts:
        name = f"head_{family}_{cut}"
        prepared, full = cut == "prepared", cut == "full_head"
        live = active == 2
        source = [math.nan] * (4 * k)
        if live and not prepared:
            source[2 * k : 3 * k] = [
                math.copysign(127.0, CODES[i % 32]) for i in range(k)
            ]
        inputs = {
            "input": prep.bytes_of(source, "f"),
            "count": prep.bytes_of([0x1234, active, 7, 11], "i"),
            "gamma": prep.bytes_of([abs(CODES[i % 32]) / 128 for i in range(k)], "f"),
        }
        outputs = {}
        buffers = [
            ("input", "f32", 4 * k, -777.0),
            ("count", "i32", 4, -19),
            ("gamma", "f32", k, -777.0),
            ("weight", "i8", weight_bytes, 0),
        ]
        command = f"""  %C = index.constant 4 : index
  %begin = index.constant 1 : index
  %count_origin = index.constant 4 : offset
  %origin = index.constant 0 : offset
  %K = index.constant {k} : index
  %V = index.constant {vocab} : index
  %B = index.constant {weight_bytes} : index
  %tag = index.constant {tag} : index
  %profile = index.constant 0 : index
  %policy = func.call pure @llm.projection.policy(%profile,%tag) : (index,index) -> (index)
  %one = index.constant 1 : index
  %zero = index.constant 0 : index
  %fixed = scalar.constant 1 : i32
  %gv = buffer.view %gamma[%origin] : buffer -> view<[%K]xf32>
  %wv = buffer.view %weight[%origin] : buffer -> view<[%B]xi8>
"""
        approximate = ()
        if family == "q6_top1":
            buffers += [
                ("packed", "i8", len(packet), 91),
                ("token", "i32", 1, -19),
            ]
            inputs["packed"] = packet
            outputs["token"] = prep.bytes_of([4096], "i")
            command += "  %canonical = index.constant 1 : index\n"
            if cut == "fused":
                command += "  %selected = template.apply<@llm.platform.output.packed_top1>(%canonical,%K,%V,%tag,%B,%packed,%wv,%token) : (index,index,index,index,index,buffer,view<[%B]xi8>,buffer) -> (i1)\n"
            else:
                command += f"""  %logit_bytes = index.constant {vocab * 4} : offset
  %logits = buffer.alloca<global> align(256) %logit_bytes : buffer
  template.apply<@llm.projection.project_packed>(%canonical,%tag,%one,%one,%K,%V,%B,%zero,%fixed,%origin,%count,%packed,%wv,%logits) : (index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%B]xi8>,buffer)
  template.apply<@llm.output.select_logits_f32>(%V,%logits,%token) : (index,buffer,buffer)
"""
        elif full:
            buffers.append(("token", "i32", 1, -19))
            outputs["token"] = prep.bytes_of([4096], "i")
            command += "  template.apply<@llm.output.last_greedy>(%C,%begin,%count_origin,%K,%V,%B,%policy,%tag,%input,%count,%gv,%wv,%token) : (index,index,offset,index,index,index,index,index,buffer,buffer,view<[%K]xf32>,view<[%B]xi8>,buffer)\n"
        else:
            buffers += [
                ("normalized", "f32", k, -991.0),
                ("packed", "i8", len(packet), 91),
                ("product", "f32", vocab, -991.0),
            ]
            values = normalized if live else [0.0] * k
            packed = packet if live else bytes(len(packet))
            if prepared:
                inputs.update(normalized=prep.bytes_of(values, "f"), packed=packed)
            else:
                outputs.update(normalized=prep.bytes_of(values, "f"), packed=packed)
                command += "  template.apply<@llm.output.norm_last>(%C,%begin,%count_origin,%K,%count,%input,%gv,%normalized) : (index,index,offset,index,buffer,buffer,view<[%K]xf32>,buffer)\n"
                command += "  template.apply<@llm.projection.pack_input>(%policy,%one,%one,%K,%zero,%fixed,%count_origin,%count,%normalized,%packed) : (index,index,index,index,index,i32,offset,buffer,buffer,buffer)\n"
            outputs["product"] = prep.bytes_of(logits if live else [0.0] * vocab, "f")
            command += "  template.apply<@llm.projection.project_prepared>(%policy,%one,%one,%K,%V,%tag,%B,%fixed,%count_origin,%count,%normalized,%packed,%wv,%product) : (index,index,index,index,index,index,index,i32,offset,buffer,buffer,buffer,view<[%B]xi8>,buffer)\n"
            approximate = ("product",) if prepared else ("product", "normalized")
        text.append(
            prep.scenario(
                name,
                buffers,
                inputs,
                outputs,
                command,
                approximate=approximate,
                initializers="  func.call @head.weights(%weight) : (buffer)\n",
            )
        )
        if cut in ("prepared", "complete", "fused", "unfused"):
            for suffix in ("", "_control"):
                text.append(f"check.benchmark<@{name}> @bench_{name}{suffix}\n")
    return "".join(text)


def main():
    *helpers, destination, family = sys.argv[1:]
    paths = {Path(p).name: Path(p) for p in helpers}
    sys.path.insert(0, str(paths["preparation_subjects_fixtures.py"].parent))
    prep = load(paths["preparation_subjects_fixtures.py"], "head_scenario_helpers")
    h = load(paths["fixtures.py"], "head_scalar_wire_helpers")
    raw = load(paths["real_weight_fixtures.py"], "head_chunk_helpers")
    Path(destination).write_text(emit(prep, h, raw, family))


if __name__ == "__main__":
    main()
