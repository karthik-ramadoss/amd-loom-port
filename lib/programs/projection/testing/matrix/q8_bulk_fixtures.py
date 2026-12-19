#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Bitwise Q8 bulk/retained-provider differentials, with compact guarded owners.

Independent scalar MMQ/canonical numerical anchors remain in policy_qkv_fixtures.
This fixture checks exact packet/rounding/reduction preservation and ABI fallback.
"""

from pathlib import Path
import struct
import sys

from fixtures import f32
import canonical_fixtures as h
import policy_qkv_fixtures as q
from preparation_subjects_fixtures import scenario


def floats(values):
    return struct.pack("<" + "f" * len(values), *values)


def command(
    policy, tag, rows, width, columns, size, *, bulk, begin=0, fixed=-1, origin=0
):
    api = "bulk_packed" if bulk else "project_packed"
    text = f"""  %P=index.constant {policy}:index
  %R=index.constant {rows}:index
  %K=index.constant {width}:index
  %N=index.constant {columns}:index
  %tag=index.constant {tag}:index
  %B=index.constant {size}:index
  %begin=index.constant {begin}:index
  %fixed=scalar.constant {fixed}:i32
  %origin=index.constant {origin}:offset
  %zero=index.constant 0:offset
  %packed_bytes=index.constant {rows*((width+127)//128)*144}:offset
  %packed=buffer.alloca<global> align(256) %packed_bytes:buffer
  %w=buffer.view %weight[%zero]:buffer -> view<[%B]xi8>
"""
    if policy == 1:
        text += f"""  %input_bytes=index.constant {rows*width*4}:offset
  %defined=buffer.alloca<global> align(256) %input_bytes:buffer
  kernel.launch @llm.projection.prepare_f32_prefix[%R,%K](%R,%K,%count,%input,%defined):[index,index](index,index,buffer,buffer,buffer)
"""
        source = "%defined"
    else:
        source = "%input"
    text += f"""  template.apply<@llm.projection.pack_input>(%P,%R,%R,%K,%begin,%fixed,%origin,%count,{source},%packed):(index,index,index,index,index,i32,offset,buffer,buffer,buffer)
  template.apply<@llm.projection.{api}>(%P,%tag,%R,%R,%K,%N,%B,%begin,%fixed,%origin,%count,%packed,%w,%product):(index,index,index,index,index,index,index,index,i32,offset,buffer,buffer,view<[%B]xi8>,buffer)
"""
    return text


def emit(*, m256=False):
    # Declarations come from maintained interfaces; expected execution remains
    # the separately retained exact row provider, not a captured candidate.
    packed = "template.decl @llm.projection.project_packed(%policy:index,%tag:index,%rows:index,%capacity:index,%K:index,%N:index,%B:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%packed:buffer,%weight:view<[%B]xi8>,%output:buffer)"
    text = [
        h.fixture_config(tokens=512),
        packed + "\n",
        packed.replace("@llm.projection.project_packed", "@llm.projection.bulk_packed")
        + "\n",
        "template.decl @llm.projection.pack_input(%P:index,%R:index,%C:index,%K:index,%begin:index,%fixed:i32,%origin:offset,%count:buffer,%input:buffer,%packed:buffer)\n",
        "kernel.decl @llm.projection.prepare_f32_prefix(%R:index,%K:index) launch(%R:index,%K:index,%count:buffer,%input:buffer,%output:buffer)\n",
    ]
    max_elements = 256 * 1024 if m256 else 32768
    text.append("""kernel.def @q8_bulk_equal_bits(%length:index) {
  %threads=index.constant 256:index
  %one=index.constant 1:index
  %bias=index.constant 255:index
  %rounded=index.add %length,%bias:index
  %groups=index.div %rounded,%threads:index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%threads,%one,%one):index
} launch(%length0:index,%lhs:buffer,%rhs:buffer,%flags:buffer) {
  %length=index.assume %length0 [range(%length0,1,MAX_ELEMENTS)]:index
  %group=kernel.workgroup.id<x>:index
  %lane=kernel.workitem.id<x>:index
  %threads=index.constant 256:index
  %base=index.mul %group,%threads:index
  %i0=index.add %base,%lane:index
  %live=index.cmp ult,%i0,%length:index
  scf.if %live {
    %i=index.assume %i0 [lt(%i0,%length)]:index
    %origin=index.constant 0:offset
    %a=buffer.view %lhs[%origin]:buffer -> view<[%length]xi32>
    %b=buffer.view %rhs[%origin]:buffer -> view<[%length]xi32>
    %f=buffer.view %flags[%origin]:buffer -> view<[%length]xi32>
    %x=view.load %a[%i]:view<[%length]xi32> -> i32
    %y=view.load %b[%i]:view<[%length]xi32> -> i32
    %different=scalar.cmpi ne,%x,%y:i32
    %flag=scalar.extui %different:i1 to i32
    view.store %flag,%f[%i]:i32,view<[%length]xi32>
  }
  kernel.return
}
""".replace("MAX_ELEMENTS", str(max_elements)))
    cases = [
        (r, a, 256, 13, 0, -1, 0)
        for r, a in [
            (1, 1),
            (16, 3),
            (17, -1),
            (17, 0),
            (17, 1),
            (17, 3),
            (17, 8),
            (17, 9),
            (17, 17),
            (17, 18),
            (64, 63),
            (128, 19),
            (128, 128),
        ]
    ]
    cases += [(17, 9, 1024, 64, 0, -1, 0), (128, 128, 1024, 64, 0, -1, 0)]
    cases += [
        (17, 3, 256, 13, 2, -1, 0),
        (17, 3, 256, 13, 0, 3, 0),
        (17, 3, 256, 13, 0, -1, 4),
    ]
    if m256:
        # Same physical tile with full and partial counts must select exactly
        # one writer. Check all output bits and the surrounding guard bands.
        cases = [(256, active, 512, 1024, 0, -1, 0) for active in (255, 256)]
    for policy in (1,) if m256 else (0, 1):
        for tag in (12,) if m256 else (12, 14):
            for rows, active, width, columns, begin, fixed, origin in cases:
                name = (
                    f"q8_bulk_p{policy}_q{tag}_r{rows}_a"
                    + str(active).replace("-", "neg")
                    + f"_k{width}_n{columns}_b{begin}_f"
                    + str(fixed).replace("-", "neg")
                    + f"_o{origin}"
                )
                wire = q.weights(h, tag, 0, width, columns)
                # Compatible inactive input may be poison. Canonical APIs require every
                # packed row defined; their prefix adapter owns zeroing inactive rows.
                # Invalid counts are compared against pinned existing-provider behavior,
                # with all source rows finite so no new NaN-domain rule is invented.
                values = [
                    v
                    for r in range(rows)
                    for v in (
                        q.input_row(r, width)
                        if policy or active < 0 or active > rows or r < active + begin
                        else [float("nan")] * width
                    )
                ]
                counts = [active, active if origin else 17, 29, 31]
                if origin:
                    counts[1] = active
                inputs = {
                    "input": floats(values),
                    "weight": wire,
                    "count": struct.pack("<4i", *counts),
                }
                buffers = [
                    ("count", "i32", 4, 0),
                    ("input", "f32", rows * width, -777.0),
                    ("weight", "i8", len(wire), -23),
                    ("product", "f32", rows * columns, -991.0),
                ]
                args = ",".join("%" + r + ":buffer" for r, _, _, _ in buffers)
                actual = command(
                    policy,
                    tag,
                    rows,
                    width,
                    columns,
                    len(wire),
                    bulk=True,
                    begin=begin,
                    fixed=fixed,
                    origin=origin,
                )
                expected = command(
                    policy,
                    tag,
                    rows,
                    width,
                    columns,
                    len(wire),
                    bulk=False,
                    begin=begin,
                    fixed=fixed,
                    origin=origin,
                )
                text.append(
                    f"command.def @{name}.candidate() launch({args}) {{\n"
                    + actual
                    + "  command.return\n}\n"
                )
                text.append(
                    f"command.def @{name}.reference() launch({args}) {{\n"
                    + expected
                    + "  command.return\n}\n"
                )
                buffers += [
                    ("baseline", "f32", rows * columns, -991.0),
                    ("flags", "i32", rows * columns, -1),
                ]
                combined = f"""  command.launch @{name}.candidate(%count,%input,%weight,%product):(buffer,buffer,buffer,buffer)
  command.launch @{name}.reference(%count,%input,%weight,%baseline):(buffer,buffer,buffer,buffer)
  %length=index.constant {rows*columns}:index
  kernel.launch @q8_bulk_equal_bits[%length](%length,%product,%baseline,%flags):[index](index,buffer,buffer,buffer)
"""
                part = scenario(
                    name,
                    buffers,
                    inputs,
                    {"flags": bytes(rows * columns * 4)},
                    combined,
                    approximate=("product", "baseline"),
                )
                # Only compare produced values through the independent integer checker;
                # retain exact guards and all immutable input-owner comparisons.
                part = (
                    "\n".join(
                        line
                        for line in part.splitlines()
                        if not (
                            "check.expect.approximate actual(%product)" in line
                            or "check.expect.approximate actual(%baseline)" in line
                        )
                    )
                    + "\n"
                )
                text.append(part)
    return "".join(text)


def emit_benchmarks():
    text = []
    for policy in (0, 1):
        for tag in (12, 14):
            for active in (128, 19):
                rows, width, columns = 128, 1024, 64
                wire = q.weights(h, tag, 0, width, columns)
                values = [
                    v
                    for r in range(rows)
                    for v in (q.input_row(r, width) if r < active else [0.0] * width)
                ]
                inputs = {
                    "input": floats(values),
                    "weight": wire,
                    "count": struct.pack("<4i", active, 0, 0, 0),
                }
                expected = [
                    (
                        q.dot(h, tag, 0, c, r, width, policy, active)
                        if r < active
                        else (0.0 if policy else -991.0)
                    )
                    for r in range(rows)
                    for c in range(columns)
                ]
                buffers = [
                    ("count", "i32", 4, 0),
                    ("input", "f32", rows * width, -777.0),
                    ("weight", "i8", len(wire), -23),
                    ("product", "f32", rows * columns, -991.0),
                ]
                for arm, bulk in [("baseline", False), ("candidate", True)]:
                    name = f"q8_projection_p{policy}_q{tag}_r128_a{active}_{arm}"
                    body = command(
                        policy, tag, rows, width, columns, len(wire), bulk=bulk
                    )
                    text.append(
                        scenario(
                            name,
                            buffers,
                            inputs,
                            {"product": floats(expected)},
                            body,
                            benchmark=True,
                            approximate=("product",),
                            inactive=(rows - active) * columns,
                            inactive_numeric_zero=bool(policy),
                            tolerances={"product": (0.00001, 0.00001)},
                        )
                    )
                    if arm == "baseline":
                        text.append(f"check.benchmark<@{name}> @bench_{name}_control\n")
    return "".join(text)


if __name__ == "__main__":
    m256 = "--m256" in sys.argv[2:]
    Path(sys.argv[1]).write_text(emit(m256=m256) + ("" if m256 else emit_benchmarks()))
