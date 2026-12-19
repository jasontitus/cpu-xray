"""Adversarial checks for the optimization effectiveness review."""
from dataclasses import fields, replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import autopilot, autotuner, cost_model, diff_tester, hotspot, profiler
from cpu_xray.cpu_profiles import CPU_PROFILES
from cpu_xray.ir_asm_analyzer import StaticCodeProfile, MCALoopSimulation, analyze_ir_function


class AdviceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_corpus_advice_and_negative_controls(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks/known_speedups"
        keys = {f.name for f in fields(StaticCodeProfile)}
        for case in sorted(root.glob("*/case.json")):
            spec = json.loads(case.read_text())
            for version in ("slow", "fast"):
                with self.subTest(case=case.parent.name, version=version):
                    ir = subprocess.check_output(["clang", "-O2", "-S", "-emit-llvm",
                                                  str(case.with_name(version + ".c")), "-o", "-"], text=True)
                    info = analyze_ir_function(ir, spec["function"])
                    self.assertTrue(info["found"])
                    # Test IR advice even without a matching MCA installation.
                    code = StaticCodeProfile(function_name=spec["function"], compile_backend="clang",
                                             isa="aarch64", target_cpu_id="m1",
                                             **{k: v for k, v in info.items() if k in keys})
                    estimate = cost_model.evaluate_cpu_cost(code, "m1")
                    self.assertFalse(estimate.ranking_eligible)
                    if version == "fast":
                        self.assertNotEqual(estimate.primary_regime, spec["expected_regime"])
                    else:
                        self.assertEqual(estimate.primary_regime, spec["expected_regime"])
                        self.assertIn(spec["advice_keyword"], estimate.prescriptions[0].lower())

    def test_multiply_does_not_prove_random_access_or_cache_residency(self):
        cpu = CPU_PROFILES["m1"]
        mca = MCALoopSimulation(True, cpu.llvm_mcpu, cpu.llvm_mtriple, cpu.llvm_mcpu,
                                selection_method="cfg_cycle", mca_cycles_per_iter=5)
        code = StaticCodeProfile("sum", "sum", "clang", cpu.isa, target_cpu_id="m1",
                                 num_loops=4, num_basic_blocks=6, loop_mul_hash_ops=4,
                                 loop_cond_branches=4, mca=mca)
        estimate = cost_model.evaluate_cpu_cost(code, cpu, working_set_kb=65536)
        self.assertEqual(estimate.primary_regime, "SCALAR_PORT_OR_MISSED_SIMD_BOUND")
        self.assertNotIn("chunks_exact", estimate.prescriptions[0])
        estimate = cost_model.evaluate_cpu_cost(code, cpu, measured={"ipc": 0.22, "peak_rss_mb": 128})
        self.assertEqual(estimate.primary_regime, "LOW_PROCESS_IPC")
        self.assertEqual(estimate.cache_residency_tier, "UNKNOWN")
        self.assertIsNone(estimate.modeled_random_load_cycles)
        self.assertNotIn("RLE", cost_model.render_turn1_guardrails(cpu, lang="c"))

    def test_rust_test_import_and_module_do_not_hide_following_functions(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "lib.rs"
            src.write_text("#[cfg(test)] use crate::helper;\nfn first() {}\n"
                           "#[cfg(test)] mod checks {\nfn hidden() {}\n}\nfn last() {}\n")
            self.assertEqual([i.name for i in hotspot.index_source_tree(src) if i.kind == "fn"], ["first", "last"])


class HardwareTests(unittest.TestCase):
    def compare(self, gains, before=None, after=None, spread=10):
        def phase(ratios):
            samples = []
            for i, ratio in enumerate(ratios):
                for j in range(4):
                    base = (j in (0, 3)) == (i % 2 == 0)
                    duration = (100 - spread if i % 2 else 100 + spread) / (1 if base else ratio)
                    samples.append(profiler.ExecSample("", 0, duration, int(duration * 10000),
                                                       1000, 1, .99, None, 1, pmu_ok=True, residency_known=True))
            return samples
        runs = iter(phase(before or [1]*6) + phase(gains) + phase(after or [1]*6))

        def measure(argv, *, label, **kwargs):
            return replace(next(runs), label=label)

        with patch.object(profiler, "query_host_status", return_value={"quiet_for_timing": True}), \
                patch.object(profiler, "exec_with_counters", side_effect=measure):
            return profiler.run_abba_comparison(["base"], ["cand"], rounds=6, warmup=False,
                                                fixed_work=True, control=True)

    def test_paired_drift_survives_high_global_cv(self):
        result = self.compare([13]*6)
        self.assertGreater(result.noise_cv_pct, 8)
        self.assertTrue(profiler.accepts_autotune_winner(result, parity_passed=True))
        self.assertFalse(profiler.accepts_autotune_winner(replace(result, controls=[]), parity_passed=True))

    def test_both_controls_and_lower_bounds_matter(self):
        for result in (self.compare([1.04]*6, after=[1.06]*6),
                       self.compare([1.04]*6, before=[1.06]*6),
                       self.compare([1.04]*5 + [.965], spread=0)):
            self.assertEqual(result.verdict, "UNCERTAINTY")
            self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))
            self.assertNotIn("regression", str(autopilot._diagnose_iteration(result, "REJECTED_UNCERTAINTY")))
        result = self.compare([13]*6, before=[1.4]*6)
        self.assertEqual(result.verdict, "CONTROL_FAILED")
        self.assertEqual(result.hardware_gate["wall"]["rounds"], 6)
        self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))

    def test_positive_ratio_on_loaded_host_is_not_a_regression(self):
        busy = replace(self.compare([1.10]*6), verdict="NOISY_OR_ECORE_DRIFT", quiet_for_timing=False)
        notes = str(autopilot._diagnose_iteration(busy, "REJECTED_NOISY_OR_ECORE_DRIFT"))
        self.assertNotIn("regression", notes)
        self.assertIn("--wait-quiet-seconds", notes)


class EditTests(unittest.TestCase):
    def test_patch_preserves_crlf_and_non_utf8_and_refuses_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            source = repo / "file"
            source.write_bytes(b"before\r\n")
            for args in (["init", "-q"], ["add", "file"], ["-c", "user.name=T", "-c", "user.email=t@example.org",
                                                        "commit", "-qm", "base"]):
                subprocess.run(["git", *args], cwd=repo, check=True)
            source.write_bytes(b"after\xff\r\n")
            data, files, _ = autopilot._git_diff_vs_head(repo)
            self.assertEqual(files, ["file"])
            self.assertIn(b"+after\xff\r\n", data)
            saved = repo / "candidate.patch"
            saved.write_bytes(data)
            digest = autopilot._sha256(saved)
            autopilot._validate_candidate_patch(repo, saved, digest)
            saved.write_bytes(b"")
            with self.assertRaises(ValueError):
                autopilot._validate_candidate_patch(repo, saved, digest)
            with patch.object(autopilot, "_exec_runner", side_effect=subprocess.TimeoutExpired("diff", 1)):
                with self.assertRaisesRegex(ValueError, "patch"):
                    autopilot._git_diff_vs_head(repo)

    def test_c_specialization_and_language_selection(self):
        code = "#include <stdio.h>\n#define K 64\nint f(void){return K;}\n"
        fence = chr(96)*3
        parsed = autotuner.parse_llm_optimization_response(
            f"{fence}bash\n{'echo foo' * 40}\n{fence}\n{fence}c\n{code}{fence}", default_lang="c")
        self.assertTrue(parsed.ok)
        self.assertEqual(autotuner.apply_const_overrides(parsed.code, {"K": 10}, lang="c"), code.replace("64", "10"))
        self.assertFalse(autotuner.parse_llm_optimization_response(
            f"{fence}c\n{code}{fence}\n{fence}tuning\n[broken]{fence}").ok)

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_read_overrun_and_large_input_mismatch_rejected_before_timing(self):
        with tempfile.TemporaryDirectory() as d:
            base, cand = Path(d) / "base.c", Path(d) / "cand.c"
            code = "uint64_t f(const uint8_t *p, size_t n) { return n; }"
            base.write_text(code)
            for change, reason in [("volatile uint8_t v = p[n+63]; return n;", "CANDIDATE_SANITIZER_FAILED"),
                                   ("if (n == 65536) { volatile uint8_t v = p[n+63]; } return n;",
                                    "CANDIDATE_SANITIZER_FAILED"),
                                   ("return n + (n > 100000);", "VALUE_MISMATCH")]:
                cand.write_text(code.replace("return n;", change))
                with patch.object(diff_tester, "run_abba_comparison") as timing:
                    result = diff_tester.run_differential_micro_fuzz(base, cand, function_name="f", abi="byte_reduce")
                    self.assertFalse(result.parity_passed)
                    self.assertEqual(result.bug_category, reason, result.diagnostic_summary)
                    timing.assert_not_called()
