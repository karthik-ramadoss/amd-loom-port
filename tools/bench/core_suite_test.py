# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import unittest

from tools.bench.core_suite import (
    CORE_CASES,
    ROUTED_CASES,
    module_targets,
    select_cases,
)


class CoreSuiteTest(unittest.TestCase):
    def test_routed_workload_uses_both_phases_and_contexts(self):
        kda = select_cases("kda", suite="routed")
        self.assertEqual(
            {(case.rows, case.kv) for case in kda}, {(512, 0), (1, 512), (1, 2048)}
        )
        for name in ("bailing_router", "bailing_experts", "mixtral_experts"):
            self.assertEqual(
                {case.rows for case in select_cases(name, suite="routed")}, {1, 512}
            )
        self.assertTrue(all(case.bytes_touched for case in ROUTED_CASES))

    def test_long_attention_covers_geometry_and_prefix_scaling(self):
        cases = select_cases(suite="long-attention")
        for family in ("h64g4", "h128g4", "h128g8", "h256g4", "mla"):
            matching = select_cases("^" + family + "_", suite="long-attention")
            self.assertEqual(
                {(row.rows, row.kv) for row in matching},
                {(rows, kv) for rows in (1, 512) for kv in (512, 2048, 8192, 16384)},
            )
        self.assertTrue(all(row.bytes_touched > 0 and row.configs for row in cases))
        self.assertEqual(len(module_targets(suite="long-attention")), 1)

    def test_suite_is_compact_and_unique(self):
        self.assertGreaterEqual(len(CORE_CASES), 25)
        self.assertLessEqual(len(CORE_CASES), 38)
        self.assertEqual(len(CORE_CASES), len({case.name for case in CORE_CASES}))
        self.assertEqual(
            len(CORE_CASES),
            len({(case.module_text, case.benchmark) for case in CORE_CASES}),
        )

    def test_all_cases_are_composed_and_link_both_forms(self):
        for case in CORE_CASES:
            self.assertIn("->", case.boundary, case.name)
            self.assertTrue(case.module_text.startswith("//lib/"), case.name)
            self.assertIn("_text", case.module_text, case.name)
            self.assertIn("_bc", case.module_bc, case.name)
            self.assertNotIn("baseline", case.benchmark, case.name)
            self.assertNotIn("control", case.benchmark, case.name)

    def test_required_families_phases_and_formats_are_represented(self):
        self.assertEqual(
            {case.family for case in CORE_CASES},
            {"projection", "attention", "moe", "recurrent"},
        )
        for family in ("projection", "attention", "moe", "recurrent"):
            self.assertEqual(
                {case.phase for case in CORE_CASES if case.family == family},
                {"decode", "prefill"},
            )
        codecs = {case.codec for case in CORE_CASES}
        self.assertTrue(
            {
                "Q4_K",
                "Q5_K",
                "Q6_K",
                "Q8_0",
                "BF16",
                "Q1_0",
                "MXFP4",
                "Q2_K",
                "IQ3_XXS",
                "Q2_0",
            }
            <= codecs
        )
        self.assertEqual(
            {case.top_k for case in CORE_CASES if case.family == "moe"},
            {4, 8},
        )
        self.assertTrue(
            all(case.cache_displaced for case in CORE_CASES if case.family == "moe")
        )

    def test_lowbit_suite_covers_all_decode_formats(self):
        cases = select_cases(suite="lowbit")
        self.assertEqual(
            {case.codec for case in cases},
            {
                "Q2_K",
                "Q3_K",
                "IQ4_XS",
                "IQ4_NL",
                "IQ3_S",
                "IQ3_XXS",
                "IQ2_S",
                "IQ2_XS",
                "IQ2_XXS",
                "IQ1_M",
                "IQ1_S",
                "Q1_0",
                "Q2_0",
            },
        )
        self.assertTrue(all(case.rows == 1 and case.cache_displaced for case in cases))
        self.assertTrue(all(case.bytes_touched > 0 for case in cases))
        self.assertEqual(len(module_targets(suite="lowbit")), 1)
        self.assertNotEqual(
            module_targets(suite="lowbit"), module_targets("bc", suite="lowbit")
        )

    def test_filter_and_module_inventory(self):
        self.assertEqual(
            len(select_cases("^moe_")),
            len([case for case in CORE_CASES if case.family == "moe"]),
        )
        self.assertTrue(module_targets("text"))
        self.assertTrue(module_targets("bc"))
        self.assertNotEqual(module_targets("text"), module_targets("bc"))


if __name__ == "__main__":
    unittest.main()
