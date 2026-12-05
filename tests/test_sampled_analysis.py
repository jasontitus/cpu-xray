"""Sampled release evidence must not become synthetic or whole-function costs."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

from cpu_xray import cli
from cpu_xray.cpu_profiles import resolve_cpu_profile
from cpu_xray.ir_asm_analyzer import MCALoopSimulation, analyze_source_function
from cpu_xray.cost_model import evaluate_cpu_cost


class SampledAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cpu = resolve_cpu_profile("m2_max")
        self.region = SimpleNamespace(
            available=True, unavailable_reason="", isa="aarch64",
            matched_symbol="native_kernel", asm_lines=["add x0, x0, #1", "cbnz x0, loop"],
            loop_insns=["add x0, x0, #1"], selection_method="sampled_cfg_cycle",
            provenance={
                "artifact": "/retained/kernel", "artifact_sha256": "a" * 64,
                "selected_addresses": ["0x1000", "0x1004"],
                "selected_sample_weight": 12, "total_sample_weight": 20,
                "selection_basis": "unique matching sampled PCs",
                "limitations": "Sample weights do not establish executed paths.",
            },
        )
        selection = patch("cpu_xray.sampled_mca.select_sampled_region", return_value=self.region)
        selection.start()
        self.addCleanup(selection.stop)
        simulation = patch("cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop", return_value=MCALoopSimulation(
            available=True, mcpu=self.cpu.llvm_mcpu, effective_mcpu=self.cpu.llvm_mcpu,
            mtriple=self.cpu.llvm_mtriple, mca_cycles_per_iter=3.25, mca_ipc=1.5,
            loop_asm_insns=1, loop_asm_preview=["add x0, x0, #1"],
        ))
        self.simulate = simulation.start()
        self.addCleanup(simulation.stop)

    def invoke(self, args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = cli.main(args)
        return status, out.getvalue(), err.getvalue()

    def analyze(self, *extra):
        status, output, error = self.invoke([
            "analyze", "/source-not-required/kernel.c", "--function", "kernel",
            "--cpu", "m2_max", "--sampled-profile", "/retained/profile.json", *extra,
        ])
        self.assertEqual(error, "")
        return status, json.loads(output)

    def test_release_cost_uses_only_mca_not_synthetic_ir_or_cache_penalties(self):
        for working_set in (1, 1048576):
            with self.subTest(working_set=working_set):
                status, result = self.analyze("--working-set-kb", str(working_set))
                self.assertEqual(status, 0)
                self.assertEqual(result["est_cycles_per_iter"], 3.25)
                self.assertTrue(result["ranking_eligible"])
                self.assertEqual(result["primary_regime"], "SAMPLED_RELEASE_CYCLE")
                self.assertEqual(result["static_profile"]["matched_symbol"], "native_kernel")
                self.assertEqual(result["static_profile"]["compile_provenance"]["selected_sample_weight"], 12)
                self.assertIn("not comparable whole-function", " ".join(result["assumptions"]))

    def test_hottest_cycle_with_calls_is_not_replaced_or_costed(self):
        self.region.selection_method = "sampled_cfg_cycle_with_calls"
        self.region.loop_insns = ["bl helper", "add x0, x0, #1"]
        status, result = self.analyze()
        self.assertEqual(status, 2)
        self.assertTrue(result["evidence_available"])
        self.assertFalse(result["ranking_eligible"])
        self.assertIsNone(result["est_cycles_per_iter"])
        self.assertIn("contains calls", result["unavailable_reason"])
        self.assertIn("bl helper", result["static_profile"]["mca"]["loop_asm_preview"])
        self.simulate.assert_not_called()

    def test_dossier_identifies_blocking_calls_without_inventing_indirect_targets(self):
        self.region.selection_method = "sampled_cfg_cycle_with_calls"
        self.region.loop_insns = ["bl 0x2000", "blr x8"]
        self.region.provenance["call_sites"] = [
            {"object_address": "0x1000", "instruction": "bl 0x2000",
             "target_address": "0x2000", "target_symbol": "fill_input_successors"},
            {"object_address": "0x1004", "instruction": "blr x8",
             "target_address": None, "target_symbol": None},
        ]
        for phase in ("turn2", "full"):
            with self.subTest(phase=phase):
                status, text, error = self.invoke([
                    "dossier", "--phase", phase, "--source", "/source-not-required/kernel.c",
                    "--function", "kernel", "--cpus", "m2_max", "--sampled-profile", "profile.json",
                ])
                self.assertEqual((status, error), (0, ""))
                self.assertIn("0x1000: bl 0x2000 -> fill_input_successors", text)
                self.assertIn("0x1004: blr x8 -> indirect target unresolved", text)
                self.assertIn("not measured call frequencies", text)
                self.assertIn("contains calls", text)
        self.simulate.assert_not_called()

    def test_call_preview_truncation_preserves_complete_json_evidence(self):
        self.region.selection_method = "sampled_cfg_cycle_with_calls"
        self.region.loop_insns = ["bl 0x2000"] * 5
        sites = [
            {"object_address": hex(0x1000 + 4 * index), "instruction": "bl 0x2000",
             "target_address": "0x2000", "target_symbol": None}
            for index in range(5)
        ]
        self.region.provenance["call_sites"] = sites
        status, result = self.analyze()
        self.assertEqual(status, 2)
        self.assertFalse(result["ranking_eligible"])
        self.assertEqual(result["static_profile"]["compile_provenance"]["call_sites"], sites)
        for phase in ("turn2", "full"):
            with self.subTest(phase=phase):
                status, text, error = self.invoke([
                    "dossier", "--phase", phase, "--source", "/source-not-required/kernel.c",
                    "--function", "kernel", "--cpus", "m2_max", "--sampled-profile", "profile.json",
                ])
                self.assertEqual((status, error), (0, ""))
                self.assertIn("Selected-cycle calls (5 total; not measured call frequencies)", text)
                self.assertIn("0x100c: bl 0x2000 -> 0x2000 (symbol unavailable)", text)
                self.assertNotIn("0x1010: bl", text)
                self.assertIn("Remaining call sites are retained in JSON", text)
        self.simulate.assert_not_called()

    def test_counter_updating_branches_are_not_costed_as_free_transfers(self):
        self.cpu = resolve_cpu_profile("intel_kabylake")
        self.region.isa = self.cpu.isa
        self.region.selection_method = "sampled_cfg_cycle_with_counter_branches"
        self.region.loop_insns = ["addq %rcx, %rax", "loop 0x1000"]
        status, output, error = self.invoke([
            "analyze", "/retained/kernel.c", "--function", "kernel",
            "--cpu", "intel_kabylake", "--sampled-profile", "profile.json",
        ])
        result = json.loads(output)
        self.assertEqual((status, error), (2, ""))
        self.assertTrue(result["evidence_available"])
        self.assertFalse(result["ranking_eligible"])
        self.assertIsNone(result["est_cycles_per_iter"])
        self.assertIn("counter-updating", result["unavailable_reason"])
        self.assertIn("loop 0x1000", result["static_profile"]["mca"]["loop_asm_preview"])
        self.simulate.assert_not_called()

    def test_unavailable_release_evidence_has_no_synthetic_fallback(self):
        self.region.available = False
        self.region.unavailable_reason = "Artifact SHA-256 mismatch"
        status, result = self.analyze()
        self.assertEqual(status, 2)
        self.assertFalse(result["evidence_available"])
        self.assertIsNone(result["est_cycles_per_iter"])
        self.assertIn("SHA-256 mismatch", result["unavailable_reason"])
        self.simulate.assert_not_called()

    def test_wrong_isa_is_unrankable(self):
        self.region.isa = "x86_64"
        status, result = self.analyze()
        self.assertEqual(status, 2)
        self.assertIsNone(result["est_cycles_per_iter"])
        self.assertIn("does not match", result["unavailable_reason"])
        self.simulate.assert_not_called()

    def test_compilation_options_cannot_be_silently_ignored(self):
        cases: list[dict[str, Any]] = [
            {"compile_commands": "db.json"}, {"translation_unit": "other.c"},
            {"extra_cflags": ["-DCHOICE=1"]}, {"extra_defines": {"CHOICE": 1}},
            {"release_artifact": "other-binary"},
        ]
        for options in cases:
            with self.subTest(options=options):
                profile = analyze_source_function("missing.c", "kernel", cpu=self.cpu,
                                                  sampled_profile="profile.json", **options)
                self.assertFalse(profile.available)
                self.assertIn("cannot be combined", profile.unavailable_reason)
                self.assertIsNone(evaluate_cpu_cost(profile, self.cpu).est_cycles_per_iter)
        self.simulate.assert_not_called()

    def test_dossiers_label_sampled_model_and_unavailable_ir(self):
        for phase in ("turn2", "full"):
            with self.subTest(phase=phase):
                status, text, error = self.invoke([
                    "dossier", "--phase", phase, "--source", "/source-not-required/kernel.c",
                    "--function", "kernel", "--cpus", "m2_max", "--sampled-profile", "profile.json",
                ])
                self.assertEqual((status, error), (0, ""))
                self.assertIn("Sample-guided release", text)
                self.assertIn("IR metrics unavailable", text)
                self.assertIn("cycle weight=12/20", text)
                self.assertIn("0x1000", text)
                self.assertIn("not a measured path", text)
                self.assertNotIn("Heuristic-region", text)
                self.assertNotIn("loops=0", text)
                self.assertNotIn("Static regime hypothesis:", text)

    def test_turn1_rejects_unused_profile(self):
        status, text, error = self.invoke([
            "dossier", "--phase", "turn1", "--cpus", "m2_max", "--sampled-profile", "profile.json",
        ])
        self.assertEqual(status, 2)
        self.assertIn("requires a turn2 or full dossier", error)
        self.assertEqual(text, "")


if __name__ == "__main__":
    unittest.main()
