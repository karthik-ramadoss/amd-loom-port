#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Expose intermediate values from the actual provider bodies for isolated checks.

This is instrumentation, never an expectation generator. The independent oracle
lives in fixtures.py; production signatures and allocations stay unchanged.
"""

import sys
from pathlib import Path


def replace_once(source, before, after):
    assert source.count(before) == 1, (before, source.count(before))
    return source.replace(before, after, 1)


router = Path(sys.argv[1]).read_text()
router = router.split("// The singleton assigns", 1)[0]
# The observer instruments the single-row route. Paired production leaves
# remain in the provider module and keep their normal signatures.
pair_start = router.index("func.decl @llm.routing.prefill_pair_tokens(")
single_start = router.index("template.decl @llm.routing.softmax_topk_body(", pair_start)
router = router[:pair_start] + router[single_start:]
router = replace_once(router, "@llm.routing.softmax_topk(", "@routed.observe_route(")
router = router.replace("@llm.routing.softmax_bias_topk", "@routed.observe_bias_route")
router = router.replace(
    "@llm.routing.select_softmax_topk", "@routed.observe_select_softmax_topk"
).replace("@llm_routing_select_softmax_topk", "@routed_observe_select_softmax_topk")
router = router.replace(
    "@llm.routing.softmax_topk_body", "@routed.observe_softmax_topk_body"
).replace("@llm_routing_softmax_topk_body", "@routed_observe_softmax_topk_body")
signature_tail = (
    "%lg: buffer, %bias: buffer, %corrected: i1, %ids: buffer, %wts: buffer)"
)
assert router.count(signature_tail) == 2
router = router.replace(
    signature_tail,
    "%lg: buffer, %bias: buffer, %corrected: i1, %ids: buffer, %wts: buffer, %logits_out: buffer, %probabilities_out: buffer)",
)
router = replace_once(
    router,
    "%lg, %bias, %corrected, %ids, %wts) : (index, index, index, index, buffer, buffer, i1, buffer, buffer)",
    "%lg, %bias, %corrected, %ids, %wts, %logits_out, %probabilities_out) : (index, index, index, index, buffer, buffer, i1, buffer, buffer, buffer, buffer)",
)
body_tail = "%count: buffer, %ids: buffer, %wts: buffer)"
assert router.count(body_tail) == 4
router = router.replace(
    body_tail,
    "%count: buffer, %ids: buffer, %wts: buffer, %logits_out: buffer, %probabilities_out: buffer)",
)
body_call_tail = (
    "%count, %ids, %wts) : (index, index, index, index, buffer, buffer, buffer, "
    "i1, buffer, buffer, buffer)"
)
assert router.count(body_call_tail) == 2
router = router.replace(
    body_call_tail,
    "%count, %ids, %wts, %logits_out, %probabilities_out) : (index, index, "
    "index, index, buffer, buffer, buffer, i1, buffer, buffer, buffer, buffer, "
    "buffer)",
)
router = replace_once(
    router,
    "  %prob = scalar.divf %lex_in, %lden : f32",
    """  %prob = scalar.divf %lex_in, %lden : f32
  scf.if %in_range {
    %observe_e = index.assume %tb [range(%tb, 0, 255)] : index
    %observe_logits = buffer.view %logits_out[%zero] : buffer -> view<[%tokens]x[%cE]xf32>
    %observe_probabilities = buffer.view %probabilities_out[%zero] : buffer -> view<[%tokens]x[%cE]xf32>
    view.store %raw, %observe_logits[%token, %observe_e] : f32, view<[%tokens]x[%cE]xf32>
    view.store %prob, %observe_probabilities[%token, %observe_e] : f32, view<[%tokens]x[%cE]xf32>
  }""",
)
router = replace_once(
    router,
    "  } else {\n    %tid_inactive =",
    """  } else {
    %observe_thread = kernel.workitem.id<x> : index
    %observe_limit = index.assume %experts_arg [range(%experts_arg, 64, 256)] : index
    %observe_writes = index.cmp ult, %observe_thread, %observe_limit : index
    scf.if %observe_writes {
      %observe_origin = index.constant 0 : offset
      %observe_zero = scalar.constant 0.0 : f32
      %observe_logits = buffer.view %logits_out[%observe_origin] : buffer -> view<[%tokens]x[%experts_arg]xf32>
      %observe_probabilities = buffer.view %probabilities_out[%observe_origin] : buffer -> view<[%tokens]x[%experts_arg]xf32>
      view.store %observe_zero, %observe_logits[%token, %observe_thread] : f32, view<[%tokens]x[%experts_arg]xf32>
      view.store %observe_zero, %observe_probabilities[%token, %observe_thread] : f32, view<[%tokens]x[%experts_arg]xf32>
    }
    %tid_inactive =""",
)
indexed = Path(sys.argv[2]).read_text()
# Instrument the actual shared production body, not the codec-parameterized
# kernel wrapper. Keep the body text verbatim except observer arguments/stores.
marker = "func.def inline @llm_indexed_swiglu_body("
start = indexed.index(marker)
opening = indexed.index("{", start)
depth = 1
end = opening + 1
while depth:
    depth += (indexed[end] == "{") - (indexed[end] == "}")
    end += 1
indexed = indexed[:end] + "\n"
# The observer and the production provider can be merged into one module.
# Keep the copied helper in the observer namespace.
indexed = indexed.replace(
    "@llm.experts.load_indexed_activation(", "@routed.observe_load_indexed_activation("
)
indexed = replace_once(
    indexed, "@llm_indexed_swiglu_body(", "@routed.observe_gate_up_body("
)
indexed = replace_once(
    indexed,
    "%w2: buffer, %y: buffer, %rows_per: index, %cohorts: index, %packed_output: i1, %activation_limit: f32) {",
    "%w2: buffer, %y: buffer, %rows_per: index, %cohorts: index, %packed_output: i1, %activation_limit: f32, %gate_out: buffer, %up_out: buffer) {",
)
needle = "    func.call @llm.experts.store_row(%y, %tokens, %n, %a, %out_row, %value, %c0_i32) : (buffer, index, index, index, index, f32, i32)"
indexed = replace_once(
    indexed,
    needle,
    needle
    + """
    func.call @llm.experts.store_row(%gate_out, %tokens, %n, %a, %out_row, %t0, %c0_i32) : (buffer, index, index, index, index, f32, i32)
    func.call @llm.experts.store_row(%up_out, %tokens, %n, %a, %out_row, %t1, %c0_i32) : (buffer, index, index, index, index, f32, i32)""",
)
indexed = replace_once(
    indexed,
    "      view.store %zero_inactive, %output_inactive[%a, %col_inactive] : f32, view<[%tokens]x[%n]xf32>",
    """      view.store %zero_inactive, %output_inactive[%a, %col_inactive] : f32, view<[%tokens]x[%n]xf32>
      %observe_gate = buffer.view %gate_out[%origin_inactive] : buffer -> view<[%tokens]x[%n]xf32>
      %observe_up = buffer.view %up_out[%origin_inactive] : buffer -> view<[%tokens]x[%n]xf32>
      view.store %zero_inactive, %observe_gate[%a, %col_inactive] : f32, view<[%tokens]x[%n]xf32>
      view.store %zero_inactive, %observe_up[%a, %col_inactive] : f32, view<[%tokens]x[%n]xf32>""",
)
# Both providers share declarations; each merged source module declares once.
for declaration in (
    "func.decl @llm.experts.active(%rows: index, %multiplier: index, %row: index, %count: buffer) -> (i1)\n",
    "target.decl @llm.platform.target.wave32\n",
):
    assert router.count(declaration) == 1
    assert indexed.count(declaration) == 1
    indexed = indexed.replace(declaration, "", 1)
blocks = {12: (256, 144), 13: (256, 176), 14: (256, 210), 8: (32, 34)}
for gate in blocks:
    for up in blocks:
        for width in (2048, 3072):
            symbol = (
                "routed.observe_gate_up"
                if gate == up == 12
                else f"routed.observe_gate_up_g{gate}_u{up}"
            )
            symbol += "_three_wave" if width != 2048 else ""
            indexed += f"""
    kernel.def target(@llm.platform.target.wave32) @{symbol}(%N: index, %R: index, %K: index, %X: index, %T: index) {{
      %one = index.constant 1 : index
      %two = index.constant 2 : index
      %threads = index.constant {64 if width == 2048 else 96} : index
      %groups = index.div %N, %two : index
      kernel.launch.config workgroups(%R, %groups, %one) workgroup_size(%threads, %one, %one) : index
    }} launch(%N0: index, %R0: index, %K0: index, %X0: index, %T0: index, %count: buffer, %ids: buffer, %packed: buffer, %gate: buffer, %up: buffer, %hidden: buffer, %gate_out: buffer, %up_out: buffer) {{
      %W = index.assume %K0 [{"eq(%K0, 2048)" if width == 2048 else "range(%K0, 2304, 3072), multiple_of(%K0, 256)"}] : index
  %GT = index.constant {gate} : index
      %UT = index.constant {up} : index
      %GR = func.call pure @llm.experts.row_bytes(%GT,%W) : (index,index) -> (offset)
      %GE = index.scale %N0, %GR : index, offset -> offset
      %UR = func.call pure @llm.experts.row_bytes(%UT,%W) : (index,index) -> (offset)
      %UE = index.scale %N0, %UR : index, offset -> offset
      %rows_per = index.constant 2 : index
      %cohorts = index.constant 1 : index
      %packed_output = scalar.constant false : i1
      %limit = scalar.constant 0.0 : f32
      func.call @routed.observe_gate_up_body(%N0,%R0,%W,%X0,%T0,%GT,%UT,%GR,%GE,%UR,%UE,%count,%ids,%packed,%gate,%up,%hidden,%rows_per,%cohorts,%packed_output,%limit,%gate_out,%up_out) : (index,index,index,index,index,index,index,offset,offset,offset,offset,buffer,buffer,buffer,buffer,buffer ,buffer,index,index,i1,f32,buffer,buffer)
      kernel.return
    }}
    """
Path(sys.argv[3]).write_text(router + "\n" + indexed)
