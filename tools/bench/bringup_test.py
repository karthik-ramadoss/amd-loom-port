# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from tools.bench import bringup, packs
from tools.bench.bringup_layer import layer_inputs, tensor_layout
from tools.bench.loom_bench import (
    device_flags,
    execution_target,
    main,
    parse_args,
    run_benchmark,
)


class BringupTest(TestCase):
    def test_exact_decode_case_does_not_select_the_longer_token_count(self):
        name = "qwen3-4b_l0_dense_codec_q12_k2560_n9728_t1"
        args = parse_args(["--tier=ops", "--arch=qwen3", "--filter=" + name])
        self.assertEqual([case.name for case in bringup.plan(args)], [name])

    def test_target_and_device_are_separate(self):
        for sku in ("gfx1151", "gfx1100", "gfx1201", "gfx11-generic"):
            platform = "amdgpu:" + sku
            args = parse_args(["--platform=" + platform, "--device=amdgpu://0"])
            self.assertEqual(execution_target(args), (platform, "amdgpu://0", platform))
        args = parse_args(["--device=vulkan"])
        self.assertEqual(execution_target(args), ("spirv", "vulkan", None))
        self.assertEqual(
            device_flags("vulkan", None, check=True),
            ["--device=vulkan", "--vulkan_validation_layers=false"],
        )
        alias = parse_args(["--platform=spirv:vulkan1.3"])
        self.assertEqual(execution_target(alias), ("spirv:vulkan1.3", "vulkan", None))
        explicit = "spirv:vulkan1.3+bda+subgroup32+reductions+hal"
        args = parse_args(["--device=vulkan", "--target=" + explicit])
        self.assertEqual(execution_target(args), ("spirv", "vulkan", explicit))
        self.assertIn("--target=" + explicit, device_flags("vulkan", explicit))
        self.assertIn("--sanitizer=access", device_flags("amdgpu", None, check=True))

    def test_gfx1201_matrix_uses_portable_provider_and_wmma(self):
        args = parse_args(
            [
                "--tier=ops",
                "--arch=qwen3",
                "--filter=qwen3-4b_l0_dense_codec_q12_k2560_n9728_t512",
            ]
        )
        (case,) = bringup.plan(args)
        platform = "amdgpu:gfx1201"
        self.assertEqual(bringup.check_platform(case, platform), "")
        selected = bringup.select_provider(case, platform)
        self.assertEqual(selected.provider, "//lib/platforms/portable:dense")
        self.assertEqual(selected.configs, ("llm.platform.projection.opaque_mma=1",))
        self.assertIn(
            "//lib/platforms/amdgpu/gfx12:wmma_abi",
            bringup.portable_matrix_inputs(platform),
        )

    def test_vulkan_benchmark_native_command(self):
        case = next(c for c in bringup.primitive_cases() if c.name == "silu")
        with mock.patch("tools.bench.loom_bench.subprocess.run") as launch:
            run_benchmark(
                "loom-benchmark", "silu.loom", case, "hot", "vulkan", None, iterations=2
            )
        (arguments,), options = launch.call_args
        self.assertIn("--vulkan_validation_layers=false", arguments)
        self.assertIn("--iterations=2", arguments)
        self.assertFalse(
            any(arg.startswith(("--target", "--sanitizer")) for arg in arguments)
        )
        self.assertTrue(options["check"])

    def test_primitive_inventory(self):
        cases = bringup.plan(parse_args(["--tier=primitives"]))
        names = {c.name for c in cases}
        self.assertTrue(
            {
                "silu",
                "rmsnorm_rope_decode",
                "q8_1_pack",
                "embedding_first_rmsnorm_q4_k",
                "greedy_argmax_v262144",
            }
            <= names
        )
        self.assertEqual(
            {c.name for c in cases if c.family == "codec"},
            {"codec_" + name.lower() for name in bringup.CODECS.values()},
        )

    def test_ops_derive_shapes_and_heads_from_packs(self):
        catalog = packs.load()
        cases = bringup.plan(parse_args(["--tier=ops"]))
        self.assertEqual(
            {c.architecture for c in cases}
            - {"synthetic-mamba2", "synthetic-kda", "synthetic-lowbit"},
            {item["id"] for item in catalog["architectures"]},
        )
        self.assertTrue(
            {"dense", "attention", "moe", "gdn", "mamba2", "kda", "shortconv", "mla"}
            <= {c.family for c in cases if not c.reason}
        )
        self.assertEqual(
            {c.args for c in cases if c.name.startswith("stories15m_l0_dense_attn_q_")},
            {(r, 288, 288, 8) for r in (1, 4, 8, 16, 512)},
        )
        self.assertTrue(
            {
                (r, kv, head)
                for r in (1, 4, 16, 512)
                for kv in (512, 2048)
                for head in (64, 128, 256, 512)
            }
            <= {
                tuple(c.args[0].operation.dimensions[:3])
                for c in cases
                if c.family == "attention" and not c.reason
            }
        )

    def test_full_layer_profile_preserves_dispatch_counts_and_categories(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "case.irpf").touch()
            rows = [
                dict(
                    type="dispatch_event",
                    key=key,
                    duration_ns=ns,
                    valid=True,
                    duration_scale_available=True,
                    event_id=i,
                    command_index=i,
                    workgroup_count=[1, 1, 1],
                )
                for i, (key, ns) in enumerate(
                    (
                        ("llm.attention", 5),
                        ("llm.attention", 3),
                        ("llm.projection.prepare", 4),
                    )
                )
            ]
            with mock.patch("tools.bench.bringup.subprocess.run") as parse:
                parse.return_value.stdout = "\n".join(map(json.dumps, rows))
                profile = bringup.full_profile([], "iree-profile", directory)
            self.assertEqual(
                profile["operation_total_ns"], {"attention": 8, "norm/staging": 4}
            )
            self.assertEqual(len(profile["dispatch_profile"]), 3)
            self.assertEqual(profile["dispatch_profile"][1]["command_index"], 1)

    def test_layer_weight_budget_and_tensor_geometry(self):
        cases = bringup.plan(parse_args(["--tier=layer"]))
        self.assertEqual(len(cases), 18)
        self.assertEqual({c.phase for c in cases}, {"prefill", "decode"})
        for case in cases:
            arch, layer = case.args
            _, tensors = layer_inputs(arch, layer)
            if arch["gguf_architecture"] == "gemma3":
                self.assertEqual(bringup.check_platform(case, "spirv"), "")
                self.assertIn("blk.0.post_ffw_norm.weight", tensors)
                self.assertIn("blk.0.attn_k_norm.weight", tensors)
            layout, size = tensor_layout(tensors)
            self.assertLess(size, 2_000_000_000)
            self.assertEqual(size, case.bytes_touched)
            self.assertTrue(all(row[3] % 32 == 0 for row in layout))
            for role, (tag, shape) in layer["tensors"].items():
                if role == "ssm_a" or role.endswith((".weight", ".bias")):
                    name = f"blk.0.{role}"
                else:
                    name = f"blk.0.{role}.weight"
                self.assertEqual(tensors[name], (tag, shape))

    def test_ops_dry_run_registers_pack_providers(self):
        common = {
            "stories15m_l0_attention_t1_kv512",
            "stories15m_l0_qkv_t1",
            "qwen35-0.8b_l0_gate_up_t16",
            "qwen35-0.8b_dense_lm_head_q14_k1024_n248320_t1",
            "qwen35-0.8b_l0_gdn_t1",
            "qwen4-35b-a3b_l0_gdn_t1",
            "qwen4-35b-a3b_l0_moe_t1",
            "qwen3-30b-a3b_l0_moe_t1",
            "laguna_l1_attention_t1_kv512",
            "spark-x2.5-4b_l0_attention_t1_kv512",
            "gpt-oss-20b_l0_attention_t1_kv512",
            "deepseek2_l0_mla_t1_kv512",
            "lfm2-1.2b_l0_shortconv_t1",
            "synthetic-mamba2_l0_mamba2_t1",
            "kda_split_h4_d64_r1_kv512",
        }
        for platform in ("spirv", "amdgpu:gfx1151", "amdgpu:gfx1100", "amdgpu:gfx1201"):
            with self.subTest(platform=platform):
                with (
                    mock.patch(
                        "tools.bench.loom_bench.Resolver.build",
                        side_effect=AssertionError,
                    ),
                    mock.patch(
                        "tools.bench.packs.fetch_checkpoint", side_effect=AssertionError
                    ),
                    redirect_stdout(io.StringIO()) as out,
                ):
                    self.assertEqual(
                        main(["--tier=ops", "--dry-run", f"--platform={platform}"]), 0
                    )
                rows = [json.loads(line) for line in out.getvalue().splitlines()]
                cases = {row["case"]: row for row in rows}
                self.assertEqual(len(cases), len(rows))
                self.assertTrue(all(row["download_bytes"] == 0 for row in rows))
                for name in common:
                    self.assertEqual(cases[name]["status"], "planned", cases[name])
                mxfp4 = cases["gpt-oss-20b_l0_moe_t1"]
                if platform != "amdgpu:gfx1201":
                    self.assertEqual(mxfp4["status"], "planned")
                else:
                    self.assertEqual(mxfp4["reason_code"], "provider_unavailable")
                    self.assertIn("MXFP4", mxfp4["reason"])
                if platform == "spirv":
                    self.assertEqual(
                        mxfp4["provider"],
                        "//tools/bench:portable_mxfp4_scalar_provider",
                    )
                    self.assertEqual(
                        cases["stories15m_l0_attention_t1_kv512"]["provider"],
                        "//tools/bench:portable_attention_provider",
                    )
                self.assertTrue(
                    any(
                        row["status"] == "planned"
                        and row.get("shape") == [1, 1152, 1024, 6]
                        for row in rows
                    )
                )

    def test_spirv_expert_profiles_keep_the_same_bucketed_case(self):
        for model, scalar, cooperative in (
            (
                "gpt-oss-20b",
                "portable_mxfp4_scalar_provider",
                "portable_mxfp4_cooperative_provider",
            ),
            ("qwen3-30b-a3b", "portable_moe_scalar_provider", "portable_moe_provider"),
        ):
            with self.subTest(model=model):
                rows = []
                for platform in (
                    "spirv",
                    "spirv:vulkan1.3+coopmat",
                    "spirv:vulkan1.3+coop-experts",
                    "spirv:vulkan1.3+coopmat+coop-experts",
                ):
                    with redirect_stdout(io.StringIO()) as out:
                        self.assertEqual(
                            main(
                                [
                                    "--tier=ops",
                                    "--dry-run",
                                    f"--platform={platform}",
                                    f"--arch={model}",
                                    f"--filter={model}_l0_moe_t512",
                                ]
                            ),
                            0,
                        )
                    rows.append(json.loads(out.getvalue()))
                for row, provider in zip(
                    rows, (scalar, scalar, cooperative, cooperative), strict=True
                ):
                    self.assertEqual(row["scenario"], rows[0]["scenario"])
                    self.assertEqual(row["shape"], rows[0]["shape"])
                    self.assertEqual(row["provider"], f"//tools/bench:{provider}")

    def test_synthetic_list_and_dry_run_never_build_or_fetch(self):
        for tier, extras in (
            ("primitives", []),
            ("ops", ["--arch=stories15m"]),
            ("layer", ["--arch=llama"]),
        ):
            for option in ("--list", "--dry-run"):
                with (
                    mock.patch(
                        "tools.bench.loom_bench.Resolver.build",
                        side_effect=AssertionError,
                    ),
                    mock.patch(
                        "tools.bench.packs.fetch_checkpoint", side_effect=AssertionError
                    ),
                    mock.patch(
                        "tools.bench.bringup.subprocess.run", side_effect=AssertionError
                    ),
                    redirect_stdout(io.StringIO()) as out,
                ):
                    self.assertEqual(main(["--tier=" + tier, option, *extras]), 0)
                if option == "--dry-run":
                    self.assertTrue(
                        all(
                            json.loads(line)["download_bytes"] == 0
                            for line in out.getvalue().splitlines()
                        )
                    )

    def test_model_delegation_dry_run_and_list(self):
        root = Path.cwd()
        args = parse_args(
            [
                "--tier=model",
                "--dry-run",
                "--tools-dir=/snapshot",
                "--",
                "--model=stories15m",
                "--fetch",
            ]
        )
        command = bringup.model_command(
            args, root, "amdgpu:gfx1100", "amdgpu", "amdgpu:gfx1100"
        )
        self.assertTrue(command[1].endswith("tools/bench/model_bench.py"))
        self.assertIn("--model=stories15m", command)
        self.assertIn("--tools-dir=/snapshot", command)
        self.assertIn("--device=amdgpu://0", command)
        self.assertIn("--dry-run", command)
        self.assertNotIn("--fetch", command)
        command = bringup.model_command(
            parse_args(["--tier=model", "--list"]), root, "spirv", "vulkan", None
        )
        self.assertIn("--list-packs", command)

    def test_sweep_changes_only_requested_capacity_qualified_bindings(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "platforms.cc"
            source.write_text(
                "const BindingGroup gfx11_projection_tiles = {\n"
                '    {"llm.platform.projection.block32_pair_decode"},\n'
                '    {"llm.platform.projection.m256", 512},\n'
                "};\n"
            )
            groups = bringup.binding_groups(source)
        group = "gfx11_projection_tiles"
        [(name, flags, (baseline, candidate))] = bringup.binding_variants(
            groups,
            [group],
            ("llm.platform.attention.wide_split_rows=1",),
            4,
        )
        self.assertEqual(name, group)
        self.assertNotIn("llm.platform.projection.m256", flags)
        parse = lambda arm: dict(option.split("=") for option in arm)
        a, b = parse(baseline), parse(candidate)
        self.assertEqual({flag for flag in a if a[flag] != b[flag]}, set(flags))
        self.assertEqual(a["llm.platform.attention.wide_split_rows"], "1")
        self.assertFalse(
            list(
                bringup.binding_variants(
                    groups, ["llm.platform.projection.m256"], (), 4
                )
            )
        )
        self.assertEqual(
            len(
                list(
                    bringup.binding_variants(
                        groups, ["llm.platform.projection.m256"], (), 512
                    )
                )
            ),
            1,
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
