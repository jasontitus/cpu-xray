"""The native optimizer must confirm the exact selected specialization."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray import llm_optimizer as opt
from cpu_xray.autotuner import AutotuneSweepReport, conservative_score
from cpu_xray.profiler import ABBAResult


def candidate(code, point, cycles, wall):
    abba = ABBAResult(
        ok=True, rounds=6, baseline_label="base", candidate_label="default",
        baseline_median_ms=10, candidate_median_ms=5, wall_speedup=point,
        cycle_reduction_ratio=point, instruction_ratio_cand_over_base=0.5,
        baseline_ipc=2, candidate_ipc=3, min_pcore_share=1, noise_cv_pct=1,
        verdict="VERIFIED_FASTER", pmu_ok=True, residency_known=True,
        quiet_for_timing=True, fixed_work=True, controls=[{}, {}],
        hardware_gate={"passed": True, "cycles": {"lower": cycles, "ratio": point, "upper": 4},
                       "wall": {"lower": wall, "ratio": point, "upper": 4}},
    )
    return AutotuneSweepReport(ok=True, function_name="f", parsed_variants_count=1,
                               compiling_variants_count=1, winning_label="default",
                               winning_code=code, parity_passed=True, abba_result=abba)


class RobustTests(unittest.TestCase):
    def run_sweep(self, robust, fresh=None):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "f.c"
            source.write_text("void f(void) {}\n")
            chunk = SimpleNamespace(language="c", target_function="f", file_path=str(source), assembled_prompt_chunk="f")
            replies = iter(["```c\nA\n```", "```c\nB\n```"])
            evaluated = []

            def evaluate(text, **kw):
                evaluated.append(text)
                return [candidate("A\n", 3, 1.7, 1.02), candidate("B\n", 2, 1.4, 1.5),
                        fresh][len(evaluated)-1]

            with patch.object(opt, "extract_optimization_chunk", return_value=chunk), \
                    patch.object(opt, "build_llm_optimization_prompt", return_value="prompt"), \
                    patch.object(opt, "append_ir_vault_record") as export:
                result = opt.run_lazy_best_of_k_cpu_optimization(
                    source, function_name="f", model="test", api_base="unused", target_cpus=["amd_zen4"],
                    baseline_standalone_file=source, k=2, turns=1, robust=robust, concurrency=1,
                    emit_xray_trace=Path(td) / "vault", chat_fn=lambda *a, **kw: next(replies),
                    eval_fn=evaluate)
                self.assertEqual(export.called, result["ok"])
            return result, evaluated

    def test_default_point_ranking_is_unchanged(self):
        result, evaluated = self.run_sweep(False)
        self.assertEqual(result["best_speedup_x"], 3)
        self.assertEqual(len(evaluated), 2)

    def test_robust_ranks_weaker_bound_and_reports_fresh_measurement(self):
        result, evaluated = self.run_sweep(True, candidate("B\n", 1.8, 1.3, 1.4))
        self.assertEqual(evaluated[-1], "```c\nB\n```")
        self.assertEqual(result["best_speedup_x"], 1.8)
        self.assertEqual(result["llm_calls"], 2)
        self.assertTrue(result["confirmation"]["passed"])

    def test_confirmation_failure_or_different_code_withholds_winner_and_export(self):
        failed = candidate("B\n", 2, 1.3, 1.4)
        failed.parity_passed = False
        for fresh in (failed, candidate("A\n", 2, 1.3, 1.4)):
            result, _ = self.run_sweep(True, fresh)
            self.assertFalse(result["ok"])
            self.assertIsNone(result["best_winner"])
            self.assertFalse(result["confirmation"]["passed"])

    def test_missing_or_corrupt_bounds_cannot_rank(self):
        for value in (float("nan"), 0.9, None, 4):
            self.assertEqual(conservative_score(candidate("A", 2, value, 1.05).abba_result), 0)

    def test_diagnostics_need_quiet_fixed_work_counters(self):
        from cpu_xray.autotuner import counter_feedback
        abba = candidate("B", 1.8, 1.3, 1.4).abba_result
        abba.cycle_reduction_ratio = 0.95
        abba.candidate_ipc = 1.0
        self.assertIn("independent accumulators", counter_feedback(abba)["next_experiment"])
        abba.instruction_ratio_cand_over_base = 1.2
        self.assertIn("packing overhead", counter_feedback(abba)["next_experiment"])
        abba.pmu_ok = False
        self.assertEqual(counter_feedback(abba), {})

    def test_semantic_whitespace_survives_duplicate_filter(self):
        for a, b in [('puts("a b");', 'puts("a  b");'), ("// x\nf();", "// x f();")]:
            self.assertNotEqual(opt._code_fingerprint(a, []), opt._code_fingerprint(b, []))


class AnalysisTests(unittest.TestCase):
    def test_c_ir_avoids_external_demanglers(self):
        from cpu_xray.ir_asm_analyzer import analyze_ir_function
        with patch("cpu_xray.hotspot._find_demangler", side_effect=AssertionError):
            info = analyze_ir_function("define i32 @sum_bytes() {\n  ret i32 0\n}\n", "sum_bytes")
            self.assertTrue(info["found"])

    def test_cpp_ir_reuses_the_decoded_names_for_selection(self):
        from cpu_xray.ir_asm_analyzer import analyze_ir_function
        with patch("cpu_xray.ir_asm_analyzer.demangle_symbols", return_value={"_Z3foov": "foo()"}) as demangle:
            info = analyze_ir_function("define i32 @_Z3foov() {\n  ret i32 0\n}\n", "foo")
            self.assertEqual(info["function_selection"]["candidates"][0]["demangled"], "foo()")
            demangle.assert_called_once_with(["_Z3foov"])

    def test_quoted_phi_predecessor_keeps_outer_column_index(self):
        from cpu_xray.ir_asm_analyzer import analyze_ir_function
        ir = """define void @columns(ptr %m, i64 %width, i64 %n) {
entry:
  br label %"outer loop"
"outer loop":
  %col = phi i64 [ 0, %entry ], [ %next, %latch ]
  br label %inner
inner:
  %i = phi i64 [ %col, %"outer loop" ], [ %step, %inner ]
  %p = getelementptr double, ptr %m, i64 %i
  %v = load volatile double, ptr %p
  %step = add i64 %i, %width
  %more = icmp ult i64 %step, %n
  br i1 %more, label %inner, label %latch
latch:
  %next = add i64 %col, 1
  %repeat = icmp ult i64 %next, %width
  br i1 %repeat, label %"outer loop", label %exit
exit:
  ret void
}
"""
        self.assertTrue(analyze_ir_function(ir, "columns")["runtime_row_step"])
        one_column = ir.replace("[ %col,", "[ 0,")
        self.assertFalse(analyze_ir_function(one_column, "columns")["runtime_row_step"])
