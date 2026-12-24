"""Adversarial checks for the optimization effectiveness review."""
from dataclasses import fields, replace
import itertools
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from cpu_xray import autopilot, autotuner, cost_model, diff_tester, hotspot, profiler
from cpu_xray.cpu_profiles import CPU_PROFILES
from cpu_xray.ir_asm_analyzer import StaticCodeProfile, MCALoopSimulation, _Address, _Addresses, _load_patterns, analyze_ir_function

# Baseline x86-64 or arm64, scalarized AVX2 gathers, two gather widths, NEON and scalable vectors.
MARCHES = [["--target=x86_64-linux-gnu", *flags] for flags in (
    [], ["-march=haswell"], ["-march=skylake-avx512"], ["-march=znver4"])] + [
    ["--target=arm64-apple-macos13", "-mcpu=apple-m1"], ["--target=aarch64-linux-gnu", "-mcpu=neoverse-v1"]]


class AdviceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_corpus_advice_and_negative_controls(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks/known_speedups"
        keys = {f.name for f in fields(StaticCodeProfile)}
        # These include system headers, so only this machine's own architecture compiles.
        native = [[], *(march[1:] for march in MARCHES[1:4])] if platform.machine() in ("x86_64", "AMD64") else [[]]
        for case in sorted(root.glob("*/case.json")):
            spec = json.loads(case.read_text())
            for version, march in itertools.product(("slow", "fast"), native):
                with self.subTest(case=case.parent.name, version=version, march=march):
                    ir = subprocess.check_output(["clang", "-O2", *march, "-S", "-emit-llvm",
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

    @staticmethod
    def steps(source, *flags):
        ir = subprocess.run(["clang", "-O2", *flags, "-x", "c", "-S", "-emit-llvm", "-", "-o", "-"],
                            input=source, text=True, capture_output=True, check=True).stdout
        return analyze_ir_function(ir, "f")["load_index_scales"]

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_column_walks_are_found_for_every_type_shape_and_target(self):
        shapes = {
            "const T *m": ("m[i * 512 + j]", "m[j * 512 + i]"),
            "const T m[][512]": ("m[i][j]", "m[j][i]"),
            "T (*unused)[512]": ("table[i][j]", "table[j][i]"),
        }
        for (shape, order), march, (name, size) in itertools.product(
                shapes.items(), MARCHES, (("unsigned char", 1), ("int", 4), ("float", 4), ("double", 8))):
            for access, expected in zip(order, ([512 * size], [])):
                with self.subTest(shape=shape, march=march, type=name, access=access):
                    self.assertEqual(self.steps(
                        f"typedef {name} T; extern T table[512][512];\n"
                        f"T f({shape}) {{ T s = 0; for (long j = 0; j < 512; j++)"
                        f" for (long i = 0; i < 512; i++) s += {access}; return s; }}", *march), expected)

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_large_steps_that_are_not_column_walks_stay_quiet(self):
        quiet = {
            "one load per row, then along the row":
                "int f(int m[][512], long n) { int s = 0; for (long i = 0; i < n; i++) { int k = m[i][0];"
                " for (long j = 1; j < n; j++) s += m[i][j] ^ k; } return s; }",
            "row unrolled by the compiler":
                "int f(int m[][32], long n) { int s = 0; for (long i = 0; i < n; i++)"
                " for (long j = 0; j < 32; j++) s += m[i][j]; return s; }",
            "column chosen by data":
                "int f(int m[][512], const int *c, long n) { int s = 0; for (long i = 0; i < n; i++) s += m[i][c[i]];"
                " return s; }",
            "row chosen by data":
                "int f(int m[][512], const int *c, long n) { int s = 0; for (long i = 0; i < n; i++) s += m[c[i]][0];"
                " return s; }",
            "row-major LU":
                "void f(double A[][256], long n) { for (long k = 0; k < n; k++) for (long i = k + 1; i < n; i++) {"
                " double q = A[i][k] / A[k][k]; for (long j = k + 1; j < n; j++) A[i][j] -= q * A[k][j]; } }",
            "Floyd-Warshall":
                "void f(int d[][256], long n) { for (long k = 0; k < n; k++) for (long i = 0; i < n; i++)"
                " for (long j = 0; j < n; j++) { int t = d[i][k] + d[k][j]; if (t < d[i][j]) d[i][j] = t; } }",
            "blocked matrix product":
                "void f(double a[][256], double b[][256], double c[][256]) {"
                " for (int I = 0; I < 256; I += 32) for (int K = 0; K < 256; K += 32) for (int J = 0; J < 256; J += 32)"
                " for (int i = I; i < I + 32; i++) for (int k = K; k < K + 32; k++) for (int j = J; j < J + 32; j++)"
                " c[i][j] += a[i][k] * b[k][j]; }",
            "part of each row":
                "int f(int m[][512], long n) { int s = 0; for (long i = 0; i < n; i++)"
                " for (long j = 0; j < 20; j++) s += m[i][j]; return s; }",
            "eight neighbours in each row":
                "int f(int m[][64], long n) { int s = 0; for (long i = 0; i < n; i++) s += m[i][5] + m[i][6] + m[i][7]"
                " + m[i][8] + m[i][9] + m[i][10] + m[i][11] + m[i][12]; return s; }",
            "triangular solve with a diagonal":
                "void f(double a[][128], double *x, long n) { for (long i = 0; i < n; i++) { double t = x[i];"
                " for (long j = 0; j < i; j++) t -= a[i][j] * x[j]; x[i] = t / a[i][i]; } }",
            "row handed to a function":
                "void g(int *); void f(int m[][512], long n) { for (long i = 0; i < n; i++) if (m[i][0]) g(m[i]); }",
            "row copied when one item is set":
                "void *memcpy(void *, const void *, unsigned long); void f(char *o, int m[][512], long n, long c) {"
                " for (long i = 0; i < n; i++) if (m[i][c]) memcpy(o + i * 2048, m[i], 2048); }",
            "LU with a row function":
                "void axpy(double *, const double *, double, long); void f(double A[][256], long n) {"
                " for (long k = 0; k < n; k++) for (long i = k + 1; i < n; i++) axpy(&A[i][k], &A[k][k], A[i][k], n - k); }",
            "row scaled by its first item":
                "void f(float A[][1024], float *b, long n) { for (long i = 0; i < n; i++) { float t = b[i] / A[i][0];"
                " for (long j = 0; j < 1024; j++) A[i][j] *= t; } }",
            "row scaled by a chosen item":
                "void f(float A[][1024], float *b, long n, long c) { for (long i = 0; i < n; i++) {"
                " float t = b[i] / A[i][c]; for (long j = 0; j < 1024; j++) A[i][j] *= t; } }",
            "step known only at run time":
                "int f(const int *m, long n, long w) { int s = 0; for (long i = 0; i < n; i++) s += m[i * w]; return s; }",
            "stores only": "void f(int m[][512], long n) { for (long i = 0; i < n; i++) m[i][3] = 0; }",
        }
        loud = {
            "textbook matrix product": (
                "void f(double a[][256], double b[][256], double c[][256]) { for (int i = 0; i < 256; i++)"
                " for (int j = 0; j < 256; j++) for (int k = 0; k < 256; k++) c[i][j] += a[i][k] * b[k][j]; }", 2048),
            "one column, walked backwards": (
                "int f(int m[][512], long n, long c) { int s = 0; for (long i = n; i-- > 0;) s += m[i][c]; return s; }",
                2048),
            "column values passed to a function": (
                "int g(int); int f(int m[][512], long n, long c) { int s = 0; for (long i = 0; i < n; i++)"
                " s += g(m[i][c]); return s; }", 2048),
            "column known to be aligned": (
                "int f(int m[][512], long n, long c) { int s = 0; for (long i = 0; i < n; i++)"
                " s += *(int *)__builtin_assume_aligned(&m[i][c], 16); return s; }", 2048),
            "function applied to a column": (
                "double g(double); void f(double a[][512], double b[][512], long n, long call) {"
                " for (long i = 0; i < n; i++) b[i][call] = g(a[i][call]); }", 4096),
            "column with an unrelated inner loop": (
                "int f(unsigned m[][512], long n, long c) { int s = 0; for (long i = 0; i < n; i++) {"
                " unsigned t = m[i][c]; while (t > 1) { t = t & 1 ? 3 * t + 1 : t / 2; s++; } } return s; }", 2048),
            "three neighbouring columns": (
                "int f(int m[][512], long n, long c) { int s = 0; for (long i = 0; i < n; i++)"
                " s += m[i][c - 1] + m[i][c] * 2 + m[i][c + 1]; return s; }", 2048),
        }
        for (name, source), march in itertools.product(quiet.items(), MARCHES):
            with self.subTest(name, march=march):
                self.assertEqual(self.steps(source, *march), [])
        for (name, (source, step)), march in itertools.product(loud.items(), MARCHES):
            with self.subTest(name, march=march):
                self.assertEqual(self.steps(source, "-fno-discard-value-names", *march), [step])

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_pairwise_scans_of_part_of_an_object_are_found(self):
        def pairwise(declare, left, right, *march):
            source = (f"struct S {{ long n; int a[512]; }}; struct P {{ int x, y; }};\nint f({declare}, long n) {{"
                      f" int c = 0; for (long i = 0; i < n; i++) for (long j = 0; j < i; j++) if ({left} == {right})"
                      " return i; return c; }")
            ir = subprocess.run(["clang", "-O2", *march, "-x", "c", "-S", "-emit-llvm", "-", "-o", "-"],
                                input=source, text=True, capture_output=True, check=True).stdout
            return analyze_ir_function(ir, "f")["pairwise_scan"]

        for march in MARCHES:
            with self.subTest(march=march):
                self.assertTrue(pairwise("const int *a", "a[i]", "a[j]", *march))
                self.assertTrue(pairwise("const int *a", "a[i + 4]", "a[j + 4]", *march))
                self.assertFalse(pairwise("const int *a, const int *b", "a[i]", "b[j]", *march))
                self.assertFalse(pairwise("int m[][512]", "m[0][i]", "m[1][j]", *march))

        def scan(first, second):
            return _load_patterns({
                "outer": ["%i = phi i64 [ 0, %entry ], [ %i1, %latch ]", f"%p = getelementptr i8, ptr %s, i64 {first}",
                          "%q = getelementptr [2 x i32], ptr %p, i64 %i", "%x = load i32, ptr %q, align 4"],
                "inner": ["%j = phi i64 [ 0, %outer ], [ %j1, %inner ]", f"%r = getelementptr i8, ptr %s, i64 {second}",
                          "%t = getelementptr [2 x i32], ptr %r, i64 %j", "%y = load i32, ptr %t, align 4",
                          "%same = icmp eq i32 %x, %y", "%j1 = add i64 %j, 1"],
                "latch": ["%i1 = add i64 %i, 1"],
            }, [("outer", "latch", {"outer", "inner", "latch"}), ("inner", "inner", {"inner"})], {
                "outer": [("%i", "phi i64 [ 0, %entry ], [ %i1, %latch ]")],
                "inner": [("%j", "phi i64 [ 0, %outer ], [ %j1, %inner ]")]})[1]

        self.assertTrue(scan(8, 8))     # s->items[i].x == s->items[j].x
        self.assertTrue(scan(8, 16))    # the same field, one item further
        self.assertFalse(scan(8, 12))   # .x against .y
        self.assertFalse(scan(8, 408))  # s->a[i] == s->b[j], as when comparing two sequences

    def test_huge_loops_are_analysed_in_linear_time(self):
        def seconds(count):
            body = ["%i = phi i64 [ 0, %entry ], [ %i1, %loop ]", "%i1 = add i64 %i, 1"]
            for n in range(count):
                body += [f"%o{n} = add i64 %i, {n * 3}", f"%p{n} = getelementptr [512 x i32], ptr %m{n}, i64 %o{n}, i64 %c",
                         f"%x{n} = load i32, ptr %p{n}, align 4"]
            started = time.process_time()
            steps, _ = _load_patterns({"loop": body}, [("loop", "loop", {"loop"})], {"loop": [("%i", body[0][5:])]})
            self.assertEqual(steps, [2048])
            return time.process_time() - started

        self.assertLess(seconds(16000), 20 * max(seconds(2000), 0.02))  # quadratic would be 64 times

    def test_two_counters_in_one_address_are_not_guessed(self):
        def steps(second):
            return analyze_ir_function(f"""define i32 @f(ptr %m) {{
entry:
  br label %loop
loop:
  %a = phi i64 [ 0, %entry ], [ %a1, %loop ]
  %b = phi i64 [ 0, %entry ], [ %b1, %loop ]
  %row = getelementptr [512 x i32], ptr %m, i64 %a, i64 {second}
  %x = load i32, ptr %row, align 4
  %a1 = add i64 %a, 1
  %b1 = add i64 %b, -512
  %done = icmp eq i32 %x, 0
  br i1 %done, label %out, label %loop
out:
  ret i32 %x
}}
""", "f")["load_index_scales"]

        self.assertEqual(steps("7"), [2048])
        self.assertEqual(steps("%b"), [])  # here the two cancel out

    def test_vector_lane_addresses(self):
        def of(*lines, value="%v"):
            return _Addresses(dict(line.split(" = ", 1) for line in lines), {}).of(value)

        self.assertEqual(of("%v = shl nuw <4 x i64> <i64 0, i64 1, i64 2, i64 3>, <i64 9, i64 9, i64 9, i64 9>").lane, 512)
        self.assertEqual(of("%v = mul <4 x i64> <i64 5, i64 6, i64 7, i64 8>, splat (i64 100)"), _Address((), 500, 100))
        for uneven in ("<i64 0, i64 1, i64 3, i64 4>", "<i64 0, i64 poison, i64 2, i64 3>"):
            self.assertIsNone(of(f"%v = shl <4 x i64> {uneven}, splat (i64 9)"))
        self.assertIsNone(of("%v = load <4 x i64>, ptr %p, align 8"))
        shifted = "%s = shl i64 %i, 4"
        self.assertEqual(of(shifted, "%v = or i64 %s, 15"), _Address((("%i", 16),), 15))  # LLVM before 18
        self.assertEqual(of(shifted, "%v = or i64 %s, 16"), _Address((("%v", 1),)))
        self.assertEqual(of("%v = getelementptr inbounds [4 x [8 x double]], ptr @m, i64 0, i64 %i, i64 %j"),
                         _Address((("%i", 64), ("%j", 8), ("@m", 1))))
        self.assertEqual(of("%v = getelementptr %struct.S, ptr %p, i64 %i"), _Address((("%v", 1),)))
        chain = [f"%{n} = add i64 %{n + 1}, 1" for n in range(5000)]
        self.assertIsNone(of(*chain, value="%0"))  # no recursion error

    def test_independent_leads_are_both_shown(self):
        code = StaticCodeProfile("sum", "sum", "clang", "aarch64", target_cpu_id="m1", num_basic_blocks=3, num_loops=1,
                                 load_index_scales=[4096], invariant_callers=["main"], loop_callees=["memcpy"],
                                 loop_calls=1)
        estimate = cost_model.evaluate_cpu_cost(code, "m1")
        self.assertEqual(estimate.primary_regime, "STRIDED_ACCESS_LAYOUT")
        self.assertIn("loop interchange", estimate.prescriptions[0])
        self.assertIn("redundant copies", estimate.secondary_advice)
        self.assertIn("Hoist the call", estimate.prescriptions[2])
        with patch("cpu_xray.cost_model.analyze_source_function", return_value=code):
            self.assertIn("Also Consider: Check for redundant copies",
                          cost_model.render_compact_turn2_digest("work.c", "sum", "m1"))
        cpu = CPU_PROFILES["m1"]
        mca = MCALoopSimulation(True, cpu.llvm_mcpu, cpu.llvm_mtriple, cpu.llvm_mcpu,
                                selection_method="cfg_cycle", mca_cycles_per_iter=5)
        costed = cost_model.evaluate_cpu_cost(replace(code, mca=mca), "m1")
        self.assertTrue(costed.ranking_eligible)
        self.assertEqual(costed.prescriptions, estimate.prescriptions)
        alone = cost_model.evaluate_cpu_cost(replace(code, load_index_scales=[], loop_callees=[], loop_calls=0), "m1")
        self.assertEqual((alone.primary_regime, alone.secondary_advice), ("CALLER_INVARIANT_ARGUMENTS", ""))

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
