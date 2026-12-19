# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import unittest

from build_tools.check_platform_routes import findings


class PlatformRoutesTest(unittest.TestCase):
    def test_flags_exact_tensor_bytes_and_narrow_dimensions(self):
        source = """template.def<@ffn> priority(20) @specific(%D: index, %gb: index)
    where [eq(%gb, 14155776),
           range(%D, 1024, 3072)] {
  template.return
}"""
        self.assertEqual(
            [(x.line, x.predicate) for x in findings(source)],
            [(2, "eq(%gb, 14155776)"), (3, "range(%D, 1024, 3072)")],
        )

    def test_flags_reversed_runtime_equality(self):
        source = """func.def @route(%capacity: index) -> (i1) {
  %literal = index.constant 512 : index
  %result = index.cmp eq, %literal, %capacity : index
  func.return %result : i1
}"""
        self.assertEqual(
            [x.predicate for x in findings(source)], ["eq(%capacity, 512)"]
        )

    def test_keeps_hardware_and_codec_rules_and_memory_assertions(self):
        source = """template.def<@ffn> @generic(%D: index, %tile_width: index, %tag: index)
    where [eq(%tag, 8), eq(%tile_width, 512), multiple_of(%D, 256), range(%D, 128, 8192)] {
  %bound = index.assume %D [range(%D, 1024, 3072)] : index
  // where [eq(%gb, 14155776)]
  template.return
}"""
        self.assertEqual(list(findings(source)), [])

    def test_exception_names_one_predicate_and_gives_a_reason(self):
        source = """template.def<@foo> @hardware(%width: index, %height: index)
    where [eq(%width, 512), eq(%height, 1024)] { // loom-route-lint: allow eq(%width, 512) -- Fixed hardware packet ABI.
  template.return
}"""
        self.assertEqual([x.predicate for x in findings(source)], ["eq(%height, 1024)"])

    def test_flags_exact_expert_count(self):
        source = """template.def<@ffn> @specific(%X: index) where [eq(%X, 256)] {
  template.return
}"""
        self.assertEqual([x.predicate for x in findings(source)], ["eq(%X, 256)"])


if __name__ == "__main__":
    unittest.main()
