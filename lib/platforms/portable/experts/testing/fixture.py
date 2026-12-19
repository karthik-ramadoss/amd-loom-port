# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Generate portable grouped-expert offline-compilation roots."""

import sys
from pathlib import Path


def command(tag: int, kind: int) -> str:
    codec = {12: "q4k", 14: "q6k", 39: "mxfp4"}[tag]
    operation = {0: "down", 4: "swiglu", 5: "relu2"}[kind]
    row_bytes = {12: 144, 14: 210, 39: 17}[tag]
    rows = 1 if kind == 4 else 64
    weight_bytes = 256 * row_bytes
    return f"""
command.def public @portable_experts.{codec}_{operation}() launch(%tiles_buffer: buffer, %map_buffer: buffer, %input_buffer: buffer, %factor_buffer: buffer, %gate_buffer: buffer, %up_buffer: buffer, %output_buffer: buffer) {{
  %G = index.constant 64 : index
  %M = index.constant 1 : index
  %K = index.constant 256 : index
  %N = index.constant 256 : index
  %X = index.constant 1 : index
  %T = index.constant 1 : index
  %Q = index.constant 1 : index
  %R = index.constant {rows} : index
  %B = index.constant {weight_bytes} : index
  %tag = index.constant {tag} : index
  %kind = index.constant {kind} : index
  %origin = index.constant 0 : offset
  %tiles = buffer.view %tiles_buffer[%origin] : buffer -> view<1xi32>
  %map = buffer.view %map_buffer[%origin] : buffer -> view<64xi32>
  %input = buffer.view %input_buffer[%origin] : buffer -> view<{rows}x256xf16>
  %factors = buffer.view %factor_buffer[%origin] : buffer -> view<{rows}x2xf32>
  %gate = buffer.view %gate_buffer[%origin] : buffer -> view<{weight_bytes}xi8>
  %up = buffer.view %up_buffer[%origin] : buffer -> view<{weight_bytes}xi8>
  %output = buffer.view %output_buffer[%origin] : buffer -> view<64x256xf32>
  template.apply<@llm.ffn.grouped_generic.launch>(%G, %M, %K, %N, %X, %T, %Q, %R, %B, %B, %tag, %tag, %kind, %tiles, %map, %input, %factors, %gate, %up, %output) : (index, index, index, index, index, index, index, index, index, index, index, index, index, view<1xi32>, view<64xi32>, view<{rows}x256xf16>, view<{rows}x2xf32>, view<{weight_bytes}xi8>, view<{weight_bytes}xi8>, view<64x256xf32>)
  command.return
}}
"""


def kernel_fixture(tag: int, kind: int) -> str:
    codec = {12: "q4k", 14: "q6k", 39: "mxfp4"}[tag]
    operation = {0: "down", 4: "swiglu", 5: "relu2"}[kind]
    return f"""
kernel.def target(@llm.platform.target.wave32) export("portable_experts.{codec}_{operation}") @portable_experts.kernel_{codec}_{operation}() {{
  %one = index.constant 1 : index
  %columns = index.constant 8 : index
  %rows = index.constant 64 : index
  %wave = target.subgroup.size : index
  kernel.launch.config workgroups(%columns, %rows, %one) workgroup_size(%wave, %one, %one) : index
}} launch(%tiles: buffer, %map: buffer, %input: buffer, %factors: buffer, %gate: buffer, %up: buffer, %output: buffer) {{
  %G = index.constant 64 : index
  %M = index.constant 1 : index
  %K = index.constant 256 : index
  %N = index.constant 256 : index
  %X = index.constant 1 : index
  %T = index.constant 1 : index
  %tag = index.constant {tag} : index
  %kind = index.constant {kind} : index
  %limit = scalar.constant 0.0 : f32
  template.apply<@llm.portable.experts.grouped_body>(%kind, %tag, %tag, %G, %M, %K, %N, %X, %T, %tiles, %map, %input, %factors, %gate, %up, %output, %limit) : (index, index, index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, f32)
  kernel.return
}}
"""


def main() -> None:
    header = """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
"""
    commands = header + """

template.decl @llm.ffn.grouped_generic.launch(%G: index, %M: index, %K: index, %N: index, %X: index, %T: index, %Q: index, %R: index, %GB: index, %UB: index, %tag: index, %up_tag: index, %kind: index, %tiles: view<[%Q]xi32>, %map: view<[%G]xi32>, %input: view<[%R]x[%K]xf16>, %factors: view<[%R]x2xf32>, %gate: view<[%GB]xi8>, %up: view<[%UB]xi8>, %output: view<[%G]x[%N]xf32>)
"""
    commands += "".join(command(tag, kind) for tag in (12, 14) for kind in (4, 0, 5))
    commands += command(39, 5)
    kernels = (
        header
        + """
target.decl @llm.platform.target.wave32
template.decl @llm.portable.experts.grouped_body(%kind: index, %tag: index, %up_tag: index, %G_arg: index, %M_arg: index, %K_arg: index, %N_arg: index, %X_arg: index, %T_arg: index, %tiles: buffer, %map: buffer, %input: buffer, %factors: buffer, %gate: buffer, %up: buffer, %output: buffer, %activation_limit: f32)
"""
        + "".join(kernel_fixture(tag, kind) for tag in (12, 14) for kind in (4, 0, 5))
        + kernel_fixture(39, 5)
    )
    Path(sys.argv[1]).write_text(commands, encoding="utf-8")
    Path(sys.argv[2]).write_text(kernels, encoding="utf-8")
    Path(sys.argv[3]).write_text(
        "// Copyright 2026 AMD ROCm™ Software\n"
        "// SPDX-License-Identifier: MIT\n"
        "spirv.target<vulkan1_3> @llm.platform.target.wave32 "
        "{abi = hal_kernel, subgroup_size = 32}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
