# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import unittest

from tools.bench.exact_fixtures import plan_fixture
from tools.bench.gguf_hotspots import OpShape, operation_histogram, parse_report


def report(kind="attention", experts=1):
    recurrent = (
        """  Recurrent heads       16 key / 16 value
  Convolution geometry  3 channels / 4 taps
  Recurrent
    recurrent_qkv -> "blk.0.attn_qkv.weight"
      GGML extents [2048,6144,1,1]; storage q5_K (tag 13); encoded bytes 1
    recurrent_gate -> "blk.0.attn_gate.weight"
      GGML extents [2048,2048,1,1]; storage q4_K (tag 12); encoded bytes 1
    recurrent_output -> "blk.0.ssm_out.weight"
      GGML extents [2048,2048,1,1]; storage q5_K (tag 13); encoded bytes 1
"""
        if kind == "gated_delta_net"
        else """  Attention heads       8 query / 2 KV
  Head widths           128 key / 128 value
  Attention window      4096 tokens
  Attention
    query -> "blk.0.attn_q.weight"
      GGML extents [2048,1024,1,1]; storage q4_K (tag 12); encoded bytes 1
    key -> "blk.0.attn_k.weight"
      GGML extents [2048,256,1,1]; storage q5_K (tag 13); encoded bytes 1
    value -> "blk.0.attn_v.weight"
      GGML extents [2048,256,1,1]; storage q6_K (tag 14); encoded bytes 1
"""
    )
    return f"""Model
  Name                  "synthetic"
  Architecture          qwen35
  Embedding width       2048
  Vocabulary            32000 tokens
  Training context      8192 tokens
Global tensors (GGML order; four padded extents)
  Embedding
    token_embedding -> "token_embd.weight"
      GGML extents [2048,32000,1,1]; storage q6_K (tag 14); encoded bytes 1
Layer details: 1 of 1 model layers
Layer 0 {kind}
  Feed-forward width    6144
{recurrent}  Feed-forward
    ffn_gate -> "blk.0.ffn_gate.weight"
      GGML extents [2048,6144,{experts},1]; storage q4_K (tag 12); encoded bytes 1
    ffn_up -> "blk.0.ffn_up.weight"
      GGML extents [2048,6144,{experts},1]; storage q4_K (tag 12); encoded bytes 1
    ffn_down -> "blk.0.ffn_down.weight"
      GGML extents [6144,2048,{experts},1]; storage q6_K (tag 14); encoded bytes 1
"""


class HeaderHotspotTest(unittest.TestCase):
    def test_dense_gqa_geometry_and_exact_plans(self):
        model = parse_report(report())
        operations = operation_histogram(model)
        qkv = next(op for op in operations if op.kind == "qkv" and op.phase == "P512")
        attention = next(
            op
            for op in operations
            if op.kind == "attention" and op.phase == "D1_KV2048"
        )
        ffn = next(op for op in operations if op.kind == "ffn" and op.phase == "P512")
        self.assertEqual(qkv.dimensions, (512, 2048, 1024, 256, 256))
        self.assertEqual(qkv.tags, (12, 13, 14))
        self.assertEqual(qkv.profile, 0)
        self.assertIn("gqa=4", attention.detail)
        self.assertIn("window=4096", attention.detail)
        qkv_plan, reason = plan_fixture(qkv)
        self.assertFalse(reason)
        self.assertEqual(qkv_plan.descriptor["cases"][0]["rows"], 512)
        ffn_plan, reason = plan_fixture(ffn)
        self.assertIsNone(ffn_plan)
        self.assertIn("architecture-root", reason)
        self.assertIsNone(plan_fixture(attention)[0])

        minicpm = parse_report(
            report().replace(
                "Architecture          qwen35", "Architecture          minicpm3"
            )
        )
        minicpm_ffn = next(
            op
            for op in operation_histogram(minicpm)
            if op.kind == "ffn" and op.phase == "P512"
        )
        ffn_plan, reason = plan_fixture(minicpm_ffn)
        self.assertFalse(reason)
        self.assertEqual(ffn_plan.descriptor["cases"][0]["tags"], [12, 12, 14])
        self.assertEqual(ffn_plan.descriptor["cases"][0]["profile"], 0)

    def test_moe_is_distinct_and_not_substituted(self):
        operations = operation_histogram(parse_report(report(experts=8)))
        moe = next(op for op in operations if op.kind == "moe")
        self.assertEqual(moe.dimensions[-1], 8)
        plan, reason = plan_fixture(moe)
        self.assertIsNone(plan)
        self.assertIn("expert banks", reason)

    def test_prepared_attention_keeps_window_pitch_and_continuation(self):
        raw = (
            report()
            .replace("qwen35", "gemma4")
            .replace("128 key / 128 value", "256 key / 256 value")
            .replace("Global tensors", "  Padded KV width       1024\nGlobal tensors")
        )
        operations = operation_histogram(parse_report(raw))
        op = next(
            op
            for op in operations
            if op.kind == "attention" and op.phase == "P512_KV2048"
        )
        plan, reason = plan_fixture(op)
        self.assertFalse(reason)
        self.assertEqual(op.dimensions, (512, 2560, 256, 256, 8, 2, 4096))
        self.assertEqual(plan.descriptor["facts"], ("padded", 1024))
        qkv = next(op for op in operations if op.kind == "qkv")
        self.assertIn("do not match", plan_fixture(qkv)[1])

    def test_expert_plan_uses_exact_matrix_orientation_and_byte_length(self):
        raw = (
            report(experts=8)
            .replace("qwen35", "lfm2moe")
            .replace("Global tensors", "  Experts per token     4\nGlobal tensors")
        )
        for role in ("gate", "up", "down"):
            raw = raw.replace("    ffn_" + role + " ->", "    expert_" + role + " ->")
        raw = raw.replace(
            "q4_K (tag 12); encoded bytes 1\n",
            "q4_K (tag 12); encoded bytes 56623104\n",
        )
        raw = raw.replace(
            "[6144,2048,8,1]; storage q6_K (tag 14); encoded bytes 1",
            "[6144,2048,8,1]; storage q6_K (tag 14); encoded bytes 82575360",
        )
        selected = lambda text: next(
            op for op in operation_histogram(parse_report(text)) if op.kind == "moe"
        )
        op = selected(raw)
        plan, reason = plan_fixture(op)
        self.assertFalse(reason)
        self.assertEqual(
            plan.descriptor["facts"],
            ("indexed", 4, (12, 12, 14), (56623104, 56623104, 82575360)),
        )
        self.assertIsNone(
            plan_fixture(selected(raw.replace("[6144,2048,8,1]", "[2048,6144,8,1]")))[0]
        )

    def test_tensor_alias_retains_storage_and_shape(self):
        raw = report().replace(
            '    value -> "blk.0.attn_v.weight"\n'
            "      GGML extents [2048,256,1,1]; storage q6_K (tag 14); encoded bytes 1",
            '    value -> "blk.0.attn_k.weight" (alias of layer 0.key)',
        )
        layer = parse_report(raw).layers[0]
        self.assertEqual(layer.tensors["value"].extents, layer.tensors["key"].extents)
        self.assertEqual(layer.tensors["value"].tag, 13)

    def test_grouped_router_preserves_the_production_policy(self):
        op = OpShape(
            "moe_router",
            "D1_KV512",
            (1, 2048, 64, 4),
            (0, 0),
            ("F32", "F32"),
            "deepseek2",
            0,
            1,
            facts=(8, 2, 2, 1, 1.8, ((2048, 64, 1, 1), (64, 1, 1, 1))),
        )
        plan, reason = plan_fixture(op)
        self.assertFalse(reason)
        self.assertEqual(plan.descriptor["facts"], (8, 2, 2, 1, 1.8, True))

    def test_hybrid_gdn_geometry(self):
        operations = operation_histogram(parse_report(report("gated_delta_net")))
        gdn = next(op for op in operations if op.kind == "gdn")
        self.assertEqual(gdn.dimensions, (1, 2048, 16))
        self.assertEqual(gdn.tags, (13, 12, 13))
        self.assertIn("conv=4", gdn.detail)

    def test_gemma_uses_canonical_projection_profile(self):
        model = parse_report(
            report().replace(
                "Architecture          qwen35", "Architecture          gemma3"
            )
        )
        qkv = next(
            op
            for op in operation_histogram(model)
            if op.kind == "qkv" and op.phase == "P512"
        )
        self.assertEqual(qkv.profile, 1)
        plan, reason = plan_fixture(qkv)
        self.assertFalse(reason)
        self.assertEqual(plan.descriptor["cases"][0]["profile"], 1)
        self.assertEqual(
            plan.configs[-1],
            "llm.platform.projection.full_count_f16_qkv=1",
        )
        gemma_ffn = next(
            op
            for op in operation_histogram(model)
            if op.kind == "ffn" and op.phase == "P512"
        )
        self.assertIn("GeGLU", plan_fixture(gemma_ffn)[1])


if __name__ == "__main__":
    unittest.main()
