# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compiler-specific flags for Loom Port native targets."""

CXX17_OPTS = select({
    "@hrx_system//build_tools/bazel:cc_compiler_clang_cl": ["/std:c++17"],
    "@hrx_system//build_tools/bazel:cc_compiler_msvc": ["/std:c++17"],
    "//conditions:default": ["-std=c++17"],
})
