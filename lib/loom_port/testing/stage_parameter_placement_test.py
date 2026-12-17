# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Shared stage placement is independent of each command schedule."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REFLECT, LINK = map(Path, sys.argv[1:])
del sys.argv[1:]

KERNELS = """\
kernel.def @write_parameter_value() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%parameter: buffer, %output: buffer) {
  %origin = index.constant 0 : offset
  %read = buffer.view %parameter[%origin] : buffer -> view<1xi32>
  %value = view.load %read[0] : view<1xi32> -> i32
  %view = buffer.view %output[%origin] : buffer -> view<1xi32>
  view.store %value, %view[0] : i32, view<1xi32>
  kernel.return
}
"""
# Same key may appear with several view lengths in the same binding. The
# maximum extent is the shared placement. A second binding owns separate keys.
PARAMETERS = {
    "first": ("weights", "alpha", 3),
    "alias": ("weights", "alpha", 1),
    "second": ("weights", "zeta", 2),
    "third": ("other", "zeta", 4),
}


def stage(name, order):
    module = (
        f"command.def public @{name}() "
        "launch(%weights: buffer, %other: buffer, %output: buffer) {\n"
    )
    for variable in order:
        root, key, size = PARAMETERS[variable]
        module += (
            f'  %{variable} = command.parameter %{root}, "{key}" : view<{size}xi32>\n'
            f"  kernel.launch @write_parameter_value(%{variable}, %output)"
            f" : (view<{size}xi32>, buffer)\n"
        )
    return module + "  command.return\n}\n"


class StageParameterPlacementTest(unittest.TestCase):
    def test_shared_stages_pack_by_binding_and_key(self):
        stages = {
            "prefill": ("first", "second", "alias", "third"),
            "decode": ("third", "second", "alias", "first"),
            "short_prefill": ("alias", "third", "first", "second"),
        }
        with tempfile.TemporaryDirectory() as temp:
            source, bytecode = (
                Path(temp) / name for name in ("stages.loom", "stages.loombc")
            )
            source.write_text(
                KERNELS + "".join(stage(name, order) for name, order in stages.items())
            )
            merged = subprocess.run(
                [
                    LINK.absolute(),
                    "--mode=merge",
                    "--to=bc",
                    f"--output={bytecode}",
                    source,
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(merged.returncode, 0, merged.stderr)
            for module in (source, bytecode):
                for name in stages:
                    with self.subTest(format=module.suffix, stage=name):
                        result = subprocess.run(
                            [REFLECT.absolute(), name, module],
                            text=True,
                            capture_output=True,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(
                            result.stdout.splitlines(),
                            ["alpha\t0\t12\t0", "zeta\t256\t8\t0", "zeta\t0\t16\t1"],
                        )
                        self.assertIn("ROOT 0 length=264 alignment=256", result.stderr)
                        self.assertIn("ROOT 1 length=16 alignment=256", result.stderr)


if __name__ == "__main__":
    unittest.main()
