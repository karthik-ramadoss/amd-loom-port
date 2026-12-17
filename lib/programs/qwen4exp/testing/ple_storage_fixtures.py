#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Independent scalar witness for resident and cached Q2_0 and Q5_1 PLE rows."""

import importlib.util
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from ultralow_fixtures import helpers, q2_block


def bf16(value):
    bits = int.from_bytes(struct.pack("<f", value), "little")
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def emit(h, output, tag, block_bytes, blocks, encoder):
    rows, values = bytearray(), []
    for row in range(3):
        decoded = []
        for block in range(blocks):
            packet, samples = encoder(row, block)
            rows.extend(packet)
            decoded.extend(samples)
        values.append(decoded)
    selected = [2, 0, 1, 2] * 4
    golden = b"".join(
        struct.pack("<H", bf16(v)) for row in selected for v in values[row]
    )
    out = [
        """// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
config.def @loom_port.model.token_capacity = 1 : index
config.def @qwen4exp.model.ple_table_rows = 3 : index
config.def @qwen4exp.model.ple_width = 128 : index
config.def @qwen4exp.model.ple_embedding_tag = $TAG : index
config.def @qwen4exp.model.ple_block_bytes = $BLOCK_BYTES : index
kernel.decl @qwen4exp_ple_lookup() launch(%epoch: buffer, %ids: buffer, %weights: buffer, %output: buffer)
kernel.decl @qwen4exp_ple_lookup_file() launch(%map_origin: offset, %cached_rows: index, %epoch: buffer, %ids: buffer, %weights: buffer, %output: buffer)
command.def @ple_storage_resident() launch(%epoch: buffer, %ids: buffer, %weights: buffer, %output: buffer) {
  kernel.launch @qwen4exp_ple_lookup(%epoch, %ids, %weights, %output) : (buffer, buffer, buffer, buffer)
  command.return
}
command.def @ple_storage_cached() launch(%epoch: buffer, %ids: buffer, %weights: buffer, %output: buffer) {
  %origin = index.constant 0 : offset
  %rows = index.constant 3 : index
  kernel.launch @qwen4exp_ple_lookup_file(%origin, %rows, %epoch, %ids, %weights, %output) : (offset, index, buffer, buffer, buffer, buffer)
  command.return
}
""".replace("$TAG", str(tag)).replace("$BLOCK_BYTES", str(block_bytes)),
        h.bank("ple_storage_weights", rows),
        h.bank("ple_storage_golden", golden),
        h.bank("ple_storage_ids32", struct.pack("<16i", *selected)),
        h.bank("ple_storage_ids64", struct.pack("<16q", *selected)),
    ]
    for variant, typ in (("resident", "i32"), ("cached", "i64")):
        name = f"ple_storage_{variant}"
        out.append(
            f"func.def @{name}_init(%ids: buffer, %weights: buffer) {{\n"
            + h.copy_body(f"ple_storage_ids{typ[1:]}", "ids", 16, typ)
            + h.copy_body("ple_storage_weights", "weights", len(rows), "i8")
            + "  func.return\n}\n"
            + f"func.def @{name}_expected(%epoch: buffer, %ids: buffer, %weights: buffer, %output: buffer) {{\n"
            + h.copy_body("ple_storage_golden", "output", 2048, "i16")
            + "  func.return\n}\n"
            + f"""check.scenario @{name}_witness {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %epoch = check.generate.fill value(1) : tensor<3xi32>
    %ids = check.generate.fill value(-1) : tensor<16x{typ}>
    %storage = check.generate.fill value(-42) : tensor<{len(rows) + 32}xi8>
    %weights = check.tensor.view %storage offset(16) : tensor<{len(rows) + 32}xi8> -> tensor<{len(rows)}xi8>
    check.generate<@{name}_init>(%ids, %weights) : (tensor<16x{typ}>, tensor<{len(rows)}xi8>) -> ()
    %guarded = check.generate.fill value(-777) : tensor<2064xi16>
    %output = check.tensor.view %guarded offset(16) : tensor<2064xi16> -> tensor<2048xi16>
    check.compare<@{name}, @{name}_expected>(%epoch, %ids, %weights, %output) : (tensor<3xi32>, tensor<16x{typ}>, tensor<{len(rows)}xi8>, tensor<2048xi16>) -> () {{
      check.expect.bitwise actual(%guarded) expected(%guarded) : tensor<2064xi16>
      check.expect.bitwise actual(%storage) expected(%storage) : tensor<{len(rows) + 32}xi8>
    }}
  }}
  check.return
}}
"""
        )
    output.write_text("".join(out))


if __name__ == "__main__":
    h = helpers(sys.argv[2])
    if len(sys.argv) == 4:
        emit(h, Path(sys.argv[3]), 42, 9, 2, q2_block)
    else:
        spec = importlib.util.spec_from_file_location("q51_reference", sys.argv[3])
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        emit(
            h,
            Path(sys.argv[4]),
            7,
            24,
            4,
            lambda row, block: reference.q51(4 * row + block, (row + block) % 3),
        )
