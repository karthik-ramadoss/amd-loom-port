#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
set -euo pipefail

clang=${1:?usage: check-amdgpu-toolchain.sh CLANG}
clang=$(readlink -f -- "$clang")
test -x "$clang"

echo "AMDGPU device clang: $clang"
"$clang" --version
if ! "$clang" --print-targets | grep -Eq '^[[:space:]]*amdgcn[[:space:]]'; then
  echo "Clang does not support the amdgcn target: $clang" >&2
  exit 1
fi

for name in llvm-ar llvm-link ld.lld llvm-objcopy; do
  tool=$($clang --print-prog-name="$name")
  if [[ $tool != /* ]]; then
    tool=$(dirname -- "$clang")/$tool
  fi
  test -x "$tool"
  echo "AMDGPU companion $name: $(readlink -f -- "$tool") (invoked as $tool)"
  "$tool" --version | head -n 1
done
