"""Isolated evidence-gate and selected-candidate application regressions."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray import autotuner, cli, diff_tester, profiler


def evidence(**changes):
    result = profiler.ABBAResult(
        ok=True, rounds=1, baseline_label="baseline", candidate_label="candidate",
        baseline_median_ms=100, candidate_median_ms=80, wall_speedup=1.25,
        cycle_reduction_ratio=1.25, instruction_ratio_cand_over_base=0.9,
        baseline_ipc=2, candidate_ipc=2, min_pcore_share=0.95, noise_cv_pct=1,
        verdict="VERIFIED_FASTER", pmu_ok=True, residency_known=True,
        quiet_for_timing=True, fixed_work=True,
    )
    return replace(result, **changes)


def controlled(**changes):
    return evidence(rounds=6, controls=[{}, {}], hardware_gate={"passed": True}, **changes)


def sample(label, cycles, wall=100, **changes):
    result = profiler.ExecSample(label, 0, wall, cycles, cycles * 2, 2, 0.95, 0, 1,
                                 pmu_ok=True, residency_known=True)
    return replace(result, **changes)


class TestAcceptanceEvidence(unittest.TestCase):
    def test_each_acceptance_gate_fails_closed(self):
        self.assertTrue(profiler.accepts_optimization(evidence(), parity_passed=True))
        self.assertFalse(profiler.accepts_optimization(None, parity_passed=True))
        self.assertFalse(profiler.accepts_optimization(evidence(), parity_passed=False))
        for changes in (
            {"ok": False}, {"fixed_work": False}, {"verdict": "NEAR_PARITY"},
            {"pmu_ok": False}, {"residency_known": False}, {"min_pcore_share": None},
            {"min_pcore_share": 0.89999}, {"min_pcore_share": float("nan")},
            {"noise_cv_pct": 8.00001}, {"noise_cv_pct": float("nan")},
            {"quiet_for_timing": False},
        ):
            with self.subTest(changes=changes):
                self.assertFalse(profiler.accepts_optimization(evidence(**changes), parity_passed=True))
        self.assertTrue(profiler.accepts_optimization(
            evidence(min_pcore_share=0.9, noise_cv_pct=8), parity_passed=True))

    def compare(self, samples, *, hosts=None, fixed_work=True):
        with patch.object(profiler, "query_host_status", side_effect=hosts or [
            {"quiet_for_timing": True}, {"quiet_for_timing": True}
        ]), patch.object(profiler, "exec_with_counters", side_effect=samples):
            return profiler.run_abba_comparison(["base"], ["cand"], rounds=1, warmup=False,
                                                fixed_work=fixed_work)

    def steady(self, **changes):
        return [sample("baseline", 1000, **changes), sample("candidate", 800, 80, **changes),
                sample("candidate", 800, 80, **changes), sample("baseline", 1000, **changes)]

    def test_cycle_noise_rejects_large_effect_with_stable_wall_time(self):
        samples = [sample("baseline", 600), sample("candidate", 500, 60),
                   sample("candidate", 500, 60), sample("baseline", 1400)]
        result = self.compare(samples)
        self.assertGreater(result.cycle_reduction_ratio, 1.08)
        self.assertGreater(result.noise_cv_pct, 8)
        self.assertEqual(result.verdict, "NOISY_OR_ECORE_DRIFT")

    def test_wall_noise_rejects_even_large_cycle_saving(self):
        samples = self.steady()
        samples[0].wall_ms = 60
        samples[-1].wall_ms = 140
        self.assertEqual(self.compare(samples).verdict, "NOISY_OR_ECORE_DRIFT")

    def test_residency_noise_and_load_verdicts(self):
        self.assertEqual(self.compare(self.steady()).verdict, "VERIFIED_FASTER")
        for share in (0.85, 0.89, 0.89999):
            with self.subTest(share=share):
                self.assertEqual(self.compare(self.steady(pcore_cycle_share=share)).verdict,
                                 "NOISY_OR_ECORE_DRIFT")
        result = self.compare(self.steady(), hosts=[{"quiet_for_timing": True}, {"quiet_for_timing": False}])
        self.assertFalse(result.quiet_for_timing)
        self.assertEqual(result.verdict, "NOISY_OR_ECORE_DRIFT")

    def test_unavailable_counters_and_unconfirmed_work_never_verify(self):
        for changes in ({"pmu_ok": False}, {"cycles": 0},
                        {"residency_known": False, "pcore_cycle_share": None}):
            samples = [replace(s, **changes) for s in self.steady()]
            result = self.compare(samples)
            self.assertEqual(result.verdict, "HARDWARE_EVIDENCE_UNAVAILABLE")
            self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))
        self.assertEqual(self.compare(self.steady(), fixed_work=False).verdict, "FIXED_WORK_UNCONFIRMED")

    def test_execution_failure_cannot_verify(self):
        result = self.compare([sample("baseline", 1000, exit_code=125)])
        self.assertFalse(result.ok)
        self.assertEqual(result.verdict, "EXEC_FAILED")

    def test_python_preserves_unknown_hardware_and_native_failure(self):
        for raw, returncode in (
            ({"ok": True, "exit_code": 0, "wall_ns": 1000, "cycles": 4, "instructions": 8}, 0),
            ({"ok": False, "exit_code": 0}, 0),
            ({"ok": True, "exit_code": 0}, 2),
        ):
            with self.subTest(raw=raw, returncode=returncode), patch.object(profiler, "build_cpu_runner", return_value=Path("runner")), patch.object(
                profiler, "_exec_runner", return_value=SimpleNamespace(stdout=json.dumps(raw), returncode=returncode)
            ):
                result = profiler.exec_with_counters(["target"])
                self.assertIsNone(result.pcore_cycle_share)
                self.assertFalse(result.pmu_ok)
                self.assertFalse(result.residency_known)
                if raw["ok"] is False or returncode:
                    self.assertNotEqual(result.exit_code, 0)

    def test_unknown_host_load_is_not_quiet(self):
        for load in (None, -1, float("nan")):
            with self.subTest(load=load), patch.object(profiler, "build_cpu_runner", return_value=Path("runner")), patch.object(
                profiler.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps({"loadavg_1m": load}))
            ), patch.object(  # GPU state is a separate query, and only the load may decide here
                profiler, "inspect_apple_unified_contention", return_value={"applicable": True, "contended": False}
            ):
                self.assertFalse(profiler.query_host_status()["quiet_for_timing"])


class TestSelectedCandidate(unittest.TestCase):
    response = ('```rust\nconst TILE: usize = 1;\npub fn transform() {}\n```\n'
                '```tuning\n[{"label":"second","defines":{"TILE":2}}]\n```')

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.source = self.root / "lib.rs"
        self.original = "pub fn transform() {}\n"
        self.source.write_text(self.original)
        (self.root / "cand").write_text("candidate benchmark")
        (self.root / "base").write_text("baseline benchmark")
        self.chunk = SimpleNamespace(language="rust", forbid_unsafe=False, table_footprints={},
                                     target_function="transform",
                                     file_path=str(self.source), start_line=1, end_line=1)
        self.stack.enter_context(patch.object(autotuner, "extract_optimization_chunk", return_value=self.chunk))
        self.analyzer = self.stack.enter_context(patch.object(autotuner, "analyze_source_function", side_effect=lambda path, fn, cpu, source_span=None: SimpleNamespace(
            available=True, unavailable_reason=None, num_loops=1, max_simd_bits=128, loop_max_simd_bits=128,
            loop_bounds_check_edges=0, target_cpu_id=cpu)))
        self.cost = self.stack.enter_context(patch.object(autotuner, "evaluate_cpu_cost", side_effect=lambda profile, cpu, **kw: SimpleNamespace(
            ranking_eligible=True, est_cycles_per_iter=10, primary_regime="TEST", cache_residency_tier="L1",
            static_profile=profile)))

    def sweep(self, **kwargs):
        return autotuner.evaluate_and_sweep_llm_response(
            self.response, source_path=self.source, function_name="transform", target_cpus=["m2_max", "intel_kabylake"], **kwargs)

    @staticmethod
    def build_candidate(argv, *, cwd, **kwargs):
        if argv[0] == "build":
            (Path(cwd) / "cand").write_text("rebuilt candidate benchmark")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def test_static_only_is_not_correctness_evidence(self):
        result = self.sweep()
        self.assertFalse(result.parity_passed)
        self.assertTrue(all(v.parity_passed is None for v in result.variants))
        self.assertEqual([c.kwargs["cpu"] for c in self.analyzer.call_args_list],
                         ["m2_max", "intel_kabylake", "m2_max", "intel_kabylake"])

    def test_unavailable_or_zero_cost_cannot_rank_or_dispatch(self):
        for value in (None, 0, float("nan")):
            with self.subTest(value=value):
                self.cost.side_effect = lambda profile, cpu, **kw: SimpleNamespace(
                    ranking_eligible=value is not None, est_cycles_per_iter=value, primary_regime="UNKNOWN",
                    cache_residency_tier="L1", static_profile=profile)
                result = self.sweep()
                self.assertEqual(result.static_best_by_cpu, {})
                self.assertEqual(result.rust_cfg_dispatch_snippet, "")
                self.assertFalse(result.parity_passed)

    def test_unavailable_target_does_not_inherit_primary_codegen(self):
        def analyze(path, fn, cpu, source_span=None):
            return SimpleNamespace(available=cpu == "m2_max", unavailable_reason="unsupported" if cpu != "m2_max" else None,
                                   num_loops=1, max_simd_bits=128, loop_max_simd_bits=128, loop_bounds_check_edges=0)
        self.analyzer.side_effect = analyze
        self.cost.side_effect = lambda profile, cpu, **kw: SimpleNamespace(
            ranking_eligible=profile.available, est_cycles_per_iter=10 if profile.available else None,
            primary_regime="TEST", cache_residency_tier="L1", static_profile=profile)
        result = self.sweep()
        self.assertEqual(result.static_best_by_cpu, {"m2_max": "default"})
        self.assertFalse(result.variants[0].per_cpu_cost["intel_kabylake"]["available"])

    def test_dispatch_is_scoped_to_available_isa_and_rejects_conflicting_choices(self):
        variant = autotuner.VariantEvaluation(label="arm", defines={"TILE": 2}, compiled=True)
        snippet = autotuner._render_rust_cfg_dispatch({"m2_max": variant})
        self.assertEqual(snippet, '#[cfg(target_arch = "aarch64")]\nconst TILE: usize = 2;')
        conflicting = replace(variant, defines={"TILE": 4})
        self.assertEqual(autotuner._render_rust_cfg_dispatch({"m2_max": variant, "m1": conflicting}), "")

    def test_noisy_apparent_winner_cannot_displace_accepted_variant(self):
        bad = diff_tester.DiffTestVerdict(ok=True, parity_passed=True, bug_category="NONE", diagnostic_summary="ok",
                                        abba_result=evidence(cycle_reduction_ratio=2, noise_cv_pct=10))
        good = replace(bad, abba_result=controlled(cycle_reduction_ratio=1.2))
        with patch.object(autotuner, "run_differential_micro_fuzz", side_effect=[bad, good]):
            result = self.sweep(baseline_standalone_file=self.source)
        self.assertEqual(result.winning_label, "second")
        self.assertIs(result.diff_verdict, good)
        self.assertIs(result.abba_result, good.abba_result)
        self.assertTrue(result.parity_passed)
        self.assertIn("TILE: usize = 2", result.winning_code)

    def test_selected_failing_candidate_cannot_inherit_other_parity(self):
        failed = diff_tester.DiffTestVerdict(ok=False, parity_passed=False, bug_category="PANIC_OR_CRASH", diagnostic_summary="crash")
        passing = diff_tester.DiffTestVerdict(ok=True, parity_passed=True, bug_category="NONE", diagnostic_summary="ok",
                                           abba_result=controlled(verdict="NEAR_PARITY"))
        with patch.object(autotuner, "run_differential_micro_fuzz", side_effect=[failed, passing]):
            result = self.sweep(baseline_standalone_file=self.source)
        self.assertIsNone(result.winning_label)
        self.assertEqual(result.winning_code, "")
        self.assertFalse(result.parity_passed)
        self.assertIs(result.diff_verdict, failed)
        self.assertIsNone(result.abba_result)

    def test_project_build_failure_cannot_inherit_static_compilation(self):
        failed = SimpleNamespace(returncode=1, stdout="", stderr="build failed")
        with patch.object(autotuner, "_run_project_command", side_effect=[failed, failed]), patch.object(autotuner, "run_abba_comparison") as abba:
            result = self.sweep(test_cmd="test", build_cmd="build", baseline_bench_cmd="base", candidate_bench_cmd="cand", fixed_work=True)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.diff_verdict.bug_category, "BUILD_FAILED")
        abba.assert_not_called()
        self.assertEqual(self.source.read_text(), self.original)

    def test_build_only_cannot_prove_correctness(self):
        with patch.object(autotuner, "_run_project_command", side_effect=self.build_candidate), patch.object(
            autotuner, "run_abba_comparison", return_value=controlled()
        ):
            result = self.sweep(build_cmd="build", baseline_bench_cmd="base", candidate_bench_cmd="cand", fixed_work=True)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.diff_verdict.bug_category, "CORRECTNESS_UNVERIFIED")
        self.assertFalse(profiler.accepts_optimization(result.abba_result, parity_passed=result.parity_passed))

    def test_project_selection_filters_acceptance_without_touching_source(self):
        with patch.object(autotuner, "_run_project_command", side_effect=self.build_candidate), patch.object(
            autotuner, "run_abba_comparison", side_effect=[controlled(cycle_reduction_ratio=3, min_pcore_share=0.88), controlled()]
        ):
            result = self.sweep(test_cmd="test", build_cmd="build", baseline_bench_cmd="base", candidate_bench_cmd="cand", fixed_work=True)
        self.assertEqual(result.winning_label, "second")
        self.assertTrue(result.parity_passed)
        self.assertEqual(result.abba_result.min_pcore_share, 0.95)
        self.assertEqual(self.source.read_text(), self.original)

    def test_repeated_variant_labels_keep_evidence_with_exact_code(self):
        self.response = self.response.replace('"second"', '"default"')
        passed = diff_tester.DiffTestVerdict(ok=True, parity_passed=True, bug_category="NONE", diagnostic_summary="ok", abba_result=controlled())
        failed = replace(passed, parity_passed=False, abba_result=None)
        with patch.object(autotuner, "run_differential_micro_fuzz", side_effect=[passed, failed]):
            result = self.sweep(baseline_standalone_file=self.source)
        self.assertEqual(result.winning_label, "default")
        self.assertIn("TILE: usize = 1", result.winning_code)
        self.assertTrue(result.parity_passed)


class TestApplicationPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "run_llm_optimize.py"
        spec = importlib.util.spec_from_file_location("acceptance_llm_driver", path)
        cls.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.driver)

    def test_cli_and_llm_only_apply_fully_accepted_candidate(self):
        cases = [None, evidence(), controlled(verdict="NEAR_PARITY"), controlled(min_pcore_share=0.89),
                 controlled(noise_cv_pct=9), controlled(pmu_ok=False), controlled(residency_known=False),
                 controlled(quiet_for_timing=False), controlled(fixed_work=False), controlled(ok=False), controlled()]
        for entry in ("cli", "llm"):
            for measurement in cases:
                for parity in (False, True):
                    accepted = profiler.accepts_autotune_winner(measurement, parity_passed=parity)
                    with self.subTest(entry=entry, measurement=measurement, parity=parity), tempfile.TemporaryDirectory() as td, ExitStack() as stack:
                        source = Path(td) / "lib.rs"
                        source.write_text("old\n")
                        reply = Path(td) / "reply.txt"
                        reply.write_text("response")
                        report = autotuner.AutotuneSweepReport(ok=True, function_name="f", parsed_variants_count=1,
                            compiling_variants_count=1, winning_label="winner", winning_code="new\n",
                            parity_passed=parity, abba_result=measurement)
                        module = cli if entry == "cli" else self.driver
                        stack.enter_context(patch.object(module, "evaluate_and_sweep_llm_response", return_value=report))
                        stack.enter_context(patch.object(module, "extract_optimization_chunk", return_value=SimpleNamespace(
                            file_path=str(source), start_line=1, end_line=1, language="rust")))
                        stack.enter_context(redirect_stdout(io.StringIO()))
                        stack.enter_context(redirect_stderr(io.StringIO()))
                        if entry == "cli":
                            rc = cli.main(["autotune", str(source), "--function", "f", "--response", str(reply), "--apply-winner"])
                        else:
                            stack.enter_context(patch.object(module, "build_llm_optimization_prompt", return_value="prompt"))
                            stack.enter_context(patch.object(module, "call_chat_completions", return_value="reply"))
                            stack.enter_context(patch.object(sys, "argv", ["driver", str(source), "--function", "f", "--turns", "1", "--apply-winner", "--baseline-file", str(source), "--api-base", "http://localhost:8080"]))
                            rc = module.main()
                        self.assertEqual(source.read_text(), "new\n" if accepted else "old\n")
                        self.assertEqual(rc, 0 if accepted else 2)

    def test_cli_discovery_forwards_warmup(self):
        with patch.object(cli, "discover_hotspots_live", return_value=SimpleNamespace(to_dict=lambda: {})) as discover, redirect_stdout(io.StringIO()):
            cli.main(["discover", "--warmup-seconds", "1.25", "--json", "--", "binary"])
        self.assertEqual(discover.call_args.kwargs["warmup_seconds"], 1.25)

    def test_cli_discovery_renders_unavailable_amdahl_for_stack_observations(self):
        for speedup, ceiling, expected in (
            (None, None, "unavailable (unavailable)"),
            (1.25, 2.0, "1.250x (2.00x)"),
        ):
            with self.subTest(speedup=speedup):
                hotspot = SimpleNamespace(
                    rank=1, exclusive_pct=40, inclusive_pct=60, source_location="worker.c:12",
                    hot_offsets=[], amdahl_speedup_if_2_0x=speedup, amdahl_max_ceiling=ceiling,
                    demangled="worker", top_caller="main",
                )
                report = SimpleNamespace(
                    mode="sample", total_weight=100, weight_unit="stack observations",
                    warnings=["Stack observations are not CPU fractions."], exec_counters=None,
                    bottleneck_shares={}, hotspots=[hotspot], sampled_code=None,
                )
                output = io.StringIO()
                with patch.object(cli, "discover_hotspots_live", return_value=report), redirect_stdout(output):
                    self.assertEqual(cli.main(["discover", "--", "binary"]), 0)
                self.assertIn(expected, output.getvalue())
                self.assertIn("Stack observations are not CPU fractions.", output.getvalue())


class TestDifferentialExecution(unittest.TestCase):
    def test_signal_or_missing_failure_records_are_execution_failures(self):
        baseline_rows = "\n".join(
            f"CASE:{name}|in={len(data)}|ret=0|value=0|data="
            for name, data in diff_tester._edge_corpora()
        )
        compiled = SimpleNamespace(returncode=0, stdout="", stderr="")
        verified = SimpleNamespace(returncode=0, stdout=baseline_rows, stderr="")
        for role in ("BASELINE", "CANDIDATE"):
            for exit_code, category in ((-11, "PANIC_OR_CRASH"), (139, "EXEC_FAILED"), (2, "EXEC_FAILED"), (0, "EXEC_FAILED")):
                with self.subTest(role=role, exit_code=exit_code), tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "reduce.c"
                    path.write_text("source")
                    failed = SimpleNamespace(returncode=exit_code, stdout="", stderr="")
                    sequence = [compiled, failed] if role == "BASELINE" else [compiled, verified, compiled, failed]
                    with patch.object(diff_tester, "_exec_runner", side_effect=sequence), patch.object(
                        diff_tester, "run_abba_comparison"
                    ) as abba:
                        verdict = diff_tester.run_differential_micro_fuzz(path, path, function_name="reduce", abi="byte_reduce")
                    self.assertEqual(verdict.bug_category, f"{role}_{category}")
                    self.assertFalse(verdict.parity_passed)
                    self.assertFalse(verdict.ok)
                    abba.assert_not_called()


@unittest.skipUnless(shutil.which("clang") or shutil.which("cc"), "native compiler unavailable")
class TestNativeExecution(unittest.TestCase):
    def test_native_success_failure_signal_and_missing_output_directory(self):
        true_bin = shutil.which("true") or "/usr/bin/true"
        false_bin = shutil.which("false") or "/usr/bin/false"
        with tempfile.TemporaryDirectory() as td:
            runner = profiler.build_cpu_runner(Path(td) / "runner")
            for argv, code in (([true_bin], 0), ([false_bin], 1),
                               ([str(Path(td) / "missing")], 127),
                               (["/bin/sh", "-c", "kill -TERM $$"], 143)):
                with self.subTest(argv=argv):
                    proc = subprocess.run([str(runner), "exec", "--", *argv], capture_output=True, text=True, timeout=5)
                    raw = json.loads(proc.stdout)
                    self.assertEqual(raw["exit_code"], code)
                    self.assertEqual(raw["ok"], code == 0)
                    if not raw["residency_known"]:
                        self.assertIsNone(raw["pcore_cycle_share"])
                    if raw["pmu_ok"]:
                        self.assertGreater(raw["cycles"], 0)
                        self.assertGreater(raw["instructions"], 0)
            proc = subprocess.run([str(runner), "exec", "--stdout", str(Path(td) / "missing" / "out"),
                                   "--", true_bin], capture_output=True, text=True, timeout=5)
            self.assertEqual(json.loads(proc.stdout)["exit_code"], 126)


if __name__ == "__main__":
    unittest.main()
