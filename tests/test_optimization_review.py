"""Adversarial checks for the optimization effectiveness review."""
from dataclasses import fields, replace
import itertools
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from cpu_xray import autopilot, autotuner, cost_model, diff_tester, hotspot, profiler
from cpu_xray.cpu_profiles import CPU_PROFILES
from cpu_xray.ir_asm_analyzer import StaticCodeProfile, MCALoopSimulation, _LANE, _Address, _Addresses, _load_patterns, analyze_ir_function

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
    def leads(source, *flags):
        """Column steps, record steps and whether a run-time row width (True) or a pointer to each row was seen."""
        return AdviceTests.leads_in(AdviceTests.compiled(source, *flags), "f")

    @staticmethod
    def compiled(source, *flags):
        return subprocess.run(["clang", "-O2", *flags, "-x", "c", "-S", "-emit-llvm", "-", "-o", "-"],
                              input=source, text=True, capture_output=True, check=True).stdout

    @staticmethod
    def leads_in(ir, function):
        info = analyze_ir_function(ir, function)
        return info["load_index_scales"], info["record_steps"], info["row_pointer_step"] and "pointers" or info["runtime_row_step"]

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
                    self.assertEqual(self.leads(
                        f"typedef {name} T; extern T table[512][512];\n"
                        f"T f({shape}) {{ T s = 0; for (long j = 0; j < 512; j++)"
                        f" for (long i = 0; i < 512; i++) s += {access}; return s; }}", *march), (expected, [], False))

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
                self.assertEqual(self.leads(source, *march), ([], [], False))
        for (name, (source, step)), march in itertools.product(loud.items(), MARCHES):
            with self.subTest(name, march=march):
                self.assertEqual(self.leads(source, "-fno-discard-value-names", *march), ([step], [], False))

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
                "outer": [("%i", "i64 [ 0, %entry ], [ %i1, %latch ]")],
                "inner": [("%j", "i64 [ 0, %outer ], [ %j1, %inner ]")]})["pairwise_scan"]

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
            found = _load_patterns({"loop": body}, [("loop", "loop", {"loop"})], {"loop": [("%i", body[0][9:])]})
            self.assertEqual(found["load_index_scales"], [2048])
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
""", "f")["record_steps"]

        self.assertEqual(steps("7"), [2048])
        self.assertEqual(steps("%b"), [])  # here the two cancel out

    def test_vector_lane_addresses(self):
        def of(*lines, value="%v"):
            return _Addresses(dict(line.split(" = ", 1) for line in lines), {}).of(value)

        def sum_of(offset=0, **terms):
            return _Address.total([(["%" + v if v != "lane" else _LANE for v in name.split("_")], count)
                                   for name, count in terms.items()], offset)

        self.assertEqual(of("%v = shl nuw <4 x i64> <i64 0, i64 1, i64 2, i64 3>, <i64 9, i64 9, i64 9, i64 9>"),
                         sum_of(lane=512))
        self.assertEqual(of("%v = mul <4 x i64> <i64 5, i64 6, i64 7, i64 8>, splat (i64 100)"), sum_of(500, lane=100))
        for uneven in ("<i64 0, i64 1, i64 3, i64 4>", "<i64 0, i64 poison, i64 2, i64 3>"):
            self.assertIsNone(of(f"%v = shl <4 x i64> {uneven}, splat (i64 9)"))
        self.assertIsNone(of("%v = load <4 x i64>, ptr %p, align 8"))
        shifted = "%s = shl i64 %i, 4"
        self.assertEqual(of(shifted, "%v = or i64 %s, 15"), sum_of(15, i=16))  # LLVM before 18
        self.assertEqual(of(shifted, "%v = or i64 %s, 16"), sum_of(v=1))
        self.assertEqual(of("%v = getelementptr inbounds [4 x [8 x double]], ptr %m, i64 0, i64 %i, i64 %j"),
                         sum_of(i=64, j=8, m=1))
        self.assertEqual(of("%v = getelementptr %struct.S, ptr %p, i64 %i"), sum_of(v=1))
        chain = [f"%{n} = add i64 %{n + 1}, 1" for n in range(5000)]
        self.assertIsNone(of(*chain, value="%0"))  # no recursion error

        # (i + 3) * (w - 2), and the same for the lanes i, i + 1, ...
        lines = ["%a = add i64 %i, 3", "%b = add i64 %w, -2", "%v = mul nsw i64 %a, %b",
                 "%n = insertelement <4 x i64> poison, i64 %i, i64 0",
                 "%s = shufflevector <4 x i64> %n, <4 x i64> poison, <4 x i32> zeroinitializer",
                 "%l = add <4 x i64> %s, <i64 0, i64 1, i64 2, i64 3>",
                 "%m = insertelement <4 x i64> poison, i64 %w, i64 0",
                 "%t = shufflevector <4 x i64> %m, <4 x i64> poison, <4 x i32> zeroinitializer",
                 "%x = mul <4 x i64> %l, %t", "%y = extractelement <4 x i64> %x, i64 2"]
        self.assertEqual(of(*lines), sum_of(-6, i_w=1, w=3, i=-2))
        self.assertEqual(of(*lines, value="%x"), sum_of(i_w=1, lane_w=1))
        self.assertEqual(of(*lines, value="%y"), sum_of(i_w=1, w=2))
        # LLVM may calculate an `int` index in either width.
        for product in ("%t = trunc nuw nsw i64 %i to i32", "%m = mul i32 %t, %w", "%v = zext i32 %m to i64"), (
                "%m = mul nsw i64 %i, %w", "%v = and i64 %m, 4294967295"):
            self.assertEqual(of(*product), sum_of(i_w=1))
        self.assertEqual(of("%v = and i64 %i, 255"), sum_of(v=1))
        self.assertEqual(of("%v = trunc i64 %i to i8"), sum_of(v=1))
        self.assertEqual(of("%s = tail call range(i64 1, 17) i64 @llvm.vscale.i64()", "%v = shl nuw i64 %s, 2"),
                         sum_of(4))
        self.assertEqual(of("%s = tail call <vscale x 2 x i64> @llvm.stepvector.nxv2i64()",
                            "%v = shl <vscale x 2 x i64> %s, splat (i64 12)"), sum_of(lane=4096))
        powers = ["%0 = mul i64 %p, %q"] + [f"%{n + 1} = mul i64 %{n}, %{n}" for n in range(30)]
        self.assertIsNotNone(of(*powers, value="%30"))  # no explosion

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_column_walks_with_a_run_time_width(self):
        loops = "T s = 0; for (long j = 0; j < w; j++) for (long i = 0; i < h; i++) s += "
        for (parameters, order), (name, march) in itertools.product({
                "const T *m, long h, long w": ("m[i * w + j]", "m[j * h + i]"),
                "const T *m, int h, int w": ("m[i * w + j]", "m[j * h + i]"),
                "long h, long w, const T m[h][w]": ("m[i][j]", "m[j][i]"),
                "const T *m, long h, long w, long c": ("m[c + (i + 1) * w + j]", "m[c + (j + 1) * h + i]"),
        }.items(), itertools.product(("unsigned char", "int", "float", "double"), MARCHES)):
            for access, expected in zip(order, (True, False)):
                with self.subTest(parameters=parameters, march=march, type=name, access=access):
                    self.assertEqual(self.leads(
                        f"typedef {name} T; T f({parameters}) {{ {loops}{access}; return s; }}", *march),
                        ([], [], expected))
        for name, body in {
            "textbook matrix product": "for (long i = 0; i < n; i++) for (long j = 0; j < n; j++)"
                                       " for (long k = 0; k < n; k++) c[i * n + j] += a[i * n + k] * b[k * n + j];",
            "transpose": "for (long i = 0; i < n; i++) for (long j = 0; j < n; j++) c[i * n + j] = a[j * n + i];",
        }.items():
            for march, index in itertools.product(MARCHES, ("long", "int")):
                with self.subTest(name, march=march, index=index):
                    self.assertEqual(self.leads(f"void f(double *restrict a, double *restrict b, double *restrict c,"
                                                f" long n) {{ {body} }}".replace("long", index), *march), ([], [], True))

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_loops_that_step_by_a_row_or_load_row_pointers(self):
        total, width, pointers = "double s = 0;", ([], [], True), ([], [], "pointers")
        cases = {
            "pointer from each column": (width, "const double *m, long n, long w", f"{total} for (long j = 0; j < w; j++) {{"
                " const double *p = m + j; for (long i = 0; i < n; i++, p += w) s += *p; } return s;"),
            "row pointer, column index": (width, "const double *m, long n, long w", f"{total} for (long j = 0; j < w; j++) {{"
                " const double *r = m; for (long i = 0; i < n; i++, r += w) s += r[j]; } return s;"),
            "the column is a pointer too": (width, "const double *m, const double *e, long w", f"{total}"
                " for (const double *c = m; c != m + w; c++) for (const double *p = c; p < e; p += w) s += *p; return s;"),
            "index from each column": (width, "const double *m, long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = j; i < n; i += w) s += m[i]; return s;"),
            "one vector with a step": (quiet := ([], [], False), "const double *p, long n, long w",
                f"{total} for (long i = 0; i < n; i++, p += w) s += *p; return s;"),
            "rows": (quiet, "const double *m, long n, long w", f"{total} for (long t = 0; t < 9; t++) {{ const double *p = m;"
                " for (long i = 0; i < n; i++, p += w) for (long j = 0; j < w; j++) s += p[j] * t; } return s;"),
            "row reduced by one of its items": (quiet, "double *m, long n, long w", "for (long k = 0; k < w; k++) {"
                " double *r = m; for (long i = 0; i < n; i++, r += w) { double q = r[k];"
                " if (i != k) for (long j = 0; j < w; j++) r[j] -= q * m[k * w + j]; } } return 0;"),
            "sieve": (quiet, "char *c, long n, long w", f"{total} for (long i = 2; i < n; i++)"
                " for (long j = i; j < n; j += i) s += c[j]; return s;"),
            "sieve by pointer": (quiet, "char *c, long n, long w", f"{total} for (long i = 2; i < n; i++)"
                " for (char *p = c + i; p < c + n; p += i) s += *p; return s;"),
            "a step for each start": (quiet, "char *c, long n, const long *w", f"{total} for (long i = 0; i < n; i++)"
                " for (long j = i; j < n; j += w[i]) s += c[j]; return s;"),
            "shell sort": (quiet, "double *a, long n, long g", "for (long i = g; i < n; i++) { double t = a[i]; long j = i;"
                " for (; j >= g && a[j - g] > t; j -= g) a[j] = a[j - g]; a[j] = t; } return 0;"),
            "eight columns at once": (quiet, "unsigned char *d, const unsigned char *a, long n, long w",
                "for (long x = 0; x < n; x += 8) { const unsigned char *p = a + x; for (long y = 0; y < 16; y++, p += w)"
                " for (int k = 0; k < 8; k++) d[k] += p[k]; } return 0;"),
            "column of row pointers": (pointers, "double **m, long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) s += m[i][j]; return s;"),
            "column of a list of rows": (pointers, "double **m, double **e, long w",
                f"{total} for (long j = 0; j < w; j++) for (double **r = m; r != e; r++) s += (*r)[j]; return s;"),
            "column of rows in structs": (pointers, "struct { double *x; long n; } *m, long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) s += m[i].x[j]; return s;"),
            "column of a list of structs": (pointers, "struct R { double *x; long n; } *m, struct R *e, long w",
                f"{total} for (long j = 0; j < w; j++) for (struct R *r = m; r != e; r++) s += r->x[j]; return s;"),
            "column of a changing matrix": (pointers, "char ***m, long n, long w",  # `char` may overwrite the pointers
                "for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) (*m)[i][j] += 1; return 0;"),
            "column of rows in separate structs": (pointers, "struct { long n; double *x; } **m, long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) s += m[i]->x[j]; return s;"),
            "column of an unrolled list of structs": (pointers, "struct Q { double *x; long n; } *m, struct Q *e, long w",
                f"{total} for (long j = 0; j < w; j++) _Pragma(\"clang loop unroll_count(4)\")"
                " for (struct Q *r = m; r != e; r++) s += r->x[j]; return s;"),
            "row picked by a long calculation": (quiet, "struct { long n; double *x; } *m, const unsigned char *c, long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) {{ unsigned char h = 0;"
                " for (int k = 0; k < 24; k++) h = h * 31 + c[i * 24 + k]; s += m[h].x[j]; } return s;"),
            "list of structs linked by index": (quiet, "struct L { double *x; long next; } *m, long n, long w", f"{total}"
                " for (long j = 0; j < w; j++) for (struct L *r = m; r != m + n; r = &m[r->next]) s += r->x[j]; return s;"),
            "list of structs with a step each": (quiet, "struct M { double *x; long skip; } *m, struct M *e, long w", f"{total}"
                " for (long j = 0; j < w; j++) for (struct M *r = m; r != e; r += r->skip) s += r->x[j]; return s;"),
            "list of structs after a header each": (quiet, "struct H { struct H *next; double *x; } *m, struct H *e, long w", f"{total}"
                " for (long j = 0; j < w; j++) for (struct H *r = m; r != e; r = r->next + 1) s += r->x[j]; return s;"),
            "one row, loaded again": (quiet, "char **m, long n, long w",
                "for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) (*m)[j] ^= i * w; return 0;"),
            "eight columns of rows at once": (quiet, "unsigned char *d, unsigned char **m, long n, long w",
                "for (long x = 0; x < w; x += 8) for (long y = 0; y < n; y++)"
                " for (int k = 0; k < 8; k++) d[k] += m[y][x + k]; return 0;"),
            "a step for each item": (quiet, "const double *m, const double *e, const long *o, long w",
                f"{total} for (long j = 0; j < w; j++) for (const double *p = m + j; p < e; p += *o++) s += *p; return s;"),
            "pages": (quiet, "const double *m, const double *e, long n, long w", f"{total} for (; m != e; m += 512) {{"
                " const double *p = m; for (long i = 0; i < n; i++, p += w) s += *p; } return s;"),
            "one channel of the pixels": (([], [4], False), "unsigned char *o, const unsigned char *p, long n, long w",
                "for (long i = 0; i < n; i++, p += 4) o[i] = p[1]; return 0;"),
            "eight columns of wide rows": (([4096], [], False), "unsigned char *d, unsigned char (*m)[4096], long n, long w",
                "for (long x = 0; x < w; x += 8) for (long y = 0; y < n; y++)"
                " for (int k = 0; k < 8; k++) d[k] += m[y][x + k]; return 0;"),
            "large records": (quiet, "double (*m)[32], long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = j; i < n; i += w) s += m[i][0]; return s;"),
            "rows by pointer": (quiet, "double **m, long n, long w", f"{total} for (long t = 0; t < 9; t++)"
                " for (long i = 0; i < n; i++) for (long j = 0; j < w; j++) s += m[i][j] * t; return s;"),
            "one item of each row": (quiet, "double **m, long n, long w",
                f"{total} for (long t = 0; t < n; t++) for (long i = 0; i < n; i++) s = s * 2 + m[i][w]; return s;"),
            "product with rows inside": (quiet, "double **a, double **b, double **c, long n", "for (long k = 0; k < n; k++)"
                " for (long i = 0; i < n; i++) { double x = a[i][k]; for (long j = 0; j < n; j++) c[i][j] += x * b[k][j]; } return 0;"),
            "rows in another order": (quiet, "double **m, const long *o, long n, long w",
                f"{total} for (long j = 0; j < w; j++) for (long i = 0; i < n; i++) s += m[o[i]][j]; return s;"),
            "linked list": (quiet, "struct N { struct N *n; double *r; } *h, long w", f"{total}"
                " for (long j = 0; j < w; j++) for (struct N *p = h; p; p = p->n) s += p->r[j]; return s;"),
            "row copied when one item is set": (quiet, "char *o, char **m, long n, long w", "for (long k = 0; k < w; k++)"
                " for (long i = 0; i < n; i++) if (m[i][k]) __builtin_memcpy(o + i * w, m[i], w); return 0;"),
        }
        source = "\n".join(f"double f{k}({parameters}) {{ {body} }}" for k, (_, parameters, body) in enumerate(cases.values()))
        for march, index in [*((march, "long") for march in MARCHES), (MARCHES[0], "int")]:
            ir = self.compiled(source.replace("long", index), *march)
            for k, (name, (expected, _, _)) in enumerate(cases.items()):
                with self.subTest(name, march=march, index=index):
                    self.assertEqual(self.leads_in(ir, f"f{k}"), expected)

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_run_time_steps_that_are_not_column_walks_stay_quiet(self):
        quiet = {
            "vector with a step, as in BLAS":
                "double f(double *x, long incx, double *y, long incy, long n) { double s = 0;"
                " for (long i = 0; i < n; i++) s += x[i * incx] * y[i * incy]; return s; }",
            "matrix times vector by rows":
                "void f(double *a, double *x, double *y, long n, long w) { for (long i = 0; i < n; i++) {"
                " double s = 0; for (long j = 0; j < w; j++) s += a[i * w + j] * x[j]; y[i] = s; } }",
            "row-major LU":
                "void f(double *a, long n) { for (long k = 0; k < n; k++) for (long i = k + 1; i < n; i++) {"
                " double q = a[i * n + k] / a[k * n + k];"
                " for (long j = k + 1; j < n; j++) a[i * n + j] -= q * a[k * n + j]; } }",
            "Floyd-Warshall":
                "void f(int *d, long n) { for (long k = 0; k < n; k++) for (long i = 0; i < n; i++)"
                " for (long j = 0; j < n; j++) { int t = d[i * n + k] + d[k * n + j];"
                " if (t < d[i * n + j]) d[i * n + j] = t; } }",
            "interchanged product":
                "void f(double *restrict a, double *restrict b, double *restrict c, long n) {"
                " for (long i = 0; i < n; i++) for (long k = 0; k < n; k++) for (long j = 0; j < n; j++)"
                " c[i * n + j] += a[i * n + k] * b[k * n + j]; }",
            "3-D stencil":
                "void f(double *restrict o, double *restrict m, long x, long y, long z) { for (long k = 1; k < z - 1; k++)"
                " for (long j = 1; j < y - 1; j++) for (long i = 1; i < x - 1; i++) o[(k * y + j) * x + i] ="
                " m[(k * y + j) * x + i - 1] + m[(k * y + j) * x + i + 1] + m[(k * y + j - 1) * x + i]"
                " + m[(k * y + j + 1) * x + i] + m[((k - 1) * y + j) * x + i] + m[((k + 1) * y + j) * x + i]; }",
            "block search in an image":
                "int f(const unsigned char *a, const unsigned char *b, long p, long r) { int best = 1 << 30;"
                " for (long d = 0; d < r; d++) { int s = 0; for (long y = 0; y < 16; y++) for (long x = 0; x < 16; x++)"
                " s += __builtin_abs(a[y * p + x] - b[y * p + x + d]); if (s < best) best = s; } return best; }",
            "multiples":
                "int f(const char *s, long n) { int c = 0; for (long i = 2; i < n; i++) for (long j = 2; j < n / i; j++)"
                " c += s[j * i]; return c; }",
            "diagonal":
                "double f(double *m, long n) { double s = 0; for (long i = 0; i < n; i++) s += m[i * n + i]; return s; }",
            "row read by pointer up to a zero":
                "long f(const long *m, const long *e, long k) { long s = 0; for (const long *r = m; r != e; r += 512) {"
                " long q = r[k]; for (const long *x = r; *x; x++) s = (s ^ *x) * q; } return s; }",
            "row copied when one item is set":
                "void *memcpy(void *, const void *, unsigned long); void f(char *o, char *m, long n, long w) {"
                " for (long k = 0; k < w; k++) for (long i = 0; i < n; i++)"
                " if (m[i * w + k]) memcpy(o + i * w, m + i * w, w); }",
        }
        for (name, source), march, index in itertools.product(quiet.items(), MARCHES, ("long", "int")):
            with self.subTest(name, march=march, index=index):
                self.assertEqual(self.leads(source.replace("unsigned long", "size_t").replace("long", index).replace(
                    "size_t", "unsigned long"), *march), ([], [], False))

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_records_and_diagonals_get_their_own_advice(self):
        for (source, step), march in itertools.product((
                ("double f(double m[][512], long n) { double s = 0; for (long i = 0; i < n; i++) s += m[i][i];"
                 " return s; }", 4104),
                ("int f(int m[][512], long n) { int s = 0; for (long i = 0; i < n; i++) s += m[i][3]; return s; }", 2048),
                ("int f(int *p, int *end) { int s = 0; for (; p != end; p += 64) s += p[3]; return s; }", 256),
                ("int f(const int *m, long n) { int s = 0; for (long j = 0; j < n; j++) { const int *p = m + j * 8192;"
                 " for (long i = 0; i < 128; i++, p += 64) s += *p; } return s; }", 256),  # the outer loop picks a page
        ), MARCHES):
            with self.subTest(source, march=march):
                self.assertEqual(self.leads(source, *march), ([], [step], False))
        # `p += c ? 64 : 128` has no single step.
        self.assertEqual(analyze_ir_function("""define i32 @f(ptr %p, ptr %e) {
entry:
  br label %loop
loop:
  %i = phi ptr [ %p, %entry ], [ %a, %left ], [ %b, %right ]
  %v = load i32, ptr %i, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %left, label %right
left:
  %a = getelementptr i8, ptr %i, i64 256
  br label %loop
right:
  %b = getelementptr i8, ptr %i, i64 512
  %d = icmp eq ptr %b, %e
  br i1 %d, label %out, label %loop
out:
  ret i32 0
}""", "f")["record_steps"], [])
        # `p += c ? w : v` neither.
        self.assertFalse(analyze_ir_function("""define i32 @f(ptr %p, i64 %n, i64 %w, i64 %x) {
entry:
  br label %outer
outer:
  %j = phi i64 [ 0, %entry ], [ %j1, %next ]
  %q = getelementptr i32, ptr %p, i64 %j
  br label %loop
loop:
  %i = phi ptr [ %q, %outer ], [ %a, %left ], [ %b, %right ]
  %v = load i32, ptr %i, align 4
  %c = icmp eq i32 %v, 0
  br i1 %c, label %left, label %right
left:
  %a = getelementptr i32, ptr %i, i64 %w
  br label %loop
right:
  %b = getelementptr i32, ptr %i, i64 %x
  %d = icmp eq i32 %v, 1
  br i1 %d, label %next, label %loop
next:
  %j1 = add i64 %j, 1
  %e = icmp eq i64 %j1, %n
  br i1 %e, label %out, label %outer
out:
  ret i32 0
}""", "f")["runtime_row_step"])
        # Narrow vectors, far apart, are not a row.
        ir = """define float @f(ptr %p, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
""" + "".join(f"  %g{k} = getelementptr [256 x float], ptr %p, i64 %i, i64 {k * 64}\n"
              f"  %v{k} = load <2 x float>, ptr %g{k}, align 4\n" for k in range(4)) + """  %i1 = add i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %out, label %loop
out:
  ret float 0.0
}"""
        self.assertEqual(analyze_ir_function(ir, "f")["record_steps"], [1024])
        # Scalable SVE row loops stay quiet; scalable gathers and byte-GEP `r += r->skip` behave like fixed IR.
        self.assertFalse(analyze_ir_function("""define void @f(ptr %a, i64 %n) {
entry:
  %vs = tail call i64 @llvm.vscale.i64()
  %step = shl nuw nsw i64 %vs, 2
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i1, %next ]
  %row = getelementptr [2048 x i8], ptr %a, i64 %i
  br label %inner
inner:
  %j = phi i64 [ 0, %outer ], [ %j1, %inner ]
  %p = getelementptr [8 x i8], ptr %row, i64 %j
  %v = load <vscale x 2 x double>, ptr %p, align 8
  %j1 = add nuw i64 %j, %step
  %c = icmp eq i64 %j1, %n
  br i1 %c, label %next, label %inner
next:
  %i1 = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %i1, %n
  br i1 %d, label %out, label %outer
out:
  ret void
}""", "f")["runtime_row_step"])
        self.assertEqual(analyze_ir_function("""define double @f(ptr %m, i64 %n) {
entry:
  %vs = tail call i64 @llvm.vscale.i64()
  %w = shl nuw nsw i64 %vs, 1
  %ins = insertelement <vscale x 2 x i64> poison, i64 %w, i64 0
  %splat = shufflevector <vscale x 2 x i64> %ins, <vscale x 2 x i64> poison, <vscale x 2 x i32> zeroinitializer
  %sv = tail call <vscale x 2 x i64> @llvm.stepvector.nxv2i64()
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %vec = phi <vscale x 2 x i64> [ %sv, %entry ], [ %vec1, %loop ]
  %off = shl nsw <vscale x 2 x i64> %vec, splat (i64 12)
  %ptrs = getelementptr inbounds i8, ptr %m, <vscale x 2 x i64> %off
  %g = tail call <vscale x 2 x double> @llvm.masked.gather.nxv2f64.nxv2p0(<vscale x 2 x ptr> align 8 %ptrs, <vscale x 2 x i1> splat (i1 true), <vscale x 2 x double> poison)
  %i1 = add nuw i64 %i, %w
  %vec1 = add nuw <vscale x 2 x i64> %vec, %splat
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %out, label %loop
out:
  ret double 0.0
}""", "f")["record_steps"], [4096])
        self.assertFalse(analyze_ir_function("""define double @f(ptr %m, ptr %e, i64 %w) {
entry:
  br label %outer
outer:
  %j = phi i64 [ 0, %entry ], [ %j1, %next ]
  br label %inner
inner:
  %r = phi ptr [ %m, %outer ], [ %r1, %inner ]
  %row = load ptr, ptr %r, align 8
  %p = getelementptr inbounds [8 x i8], ptr %row, i64 %j
  %v = load double, ptr %p, align 8
  %sf = getelementptr inbounds i8, ptr %r, i64 8
  %skip = load i64, ptr %sf, align 8
  %r1 = getelementptr inbounds [16 x i8], ptr %r, i64 %skip
  %c = icmp eq ptr %r1, %e
  br i1 %c, label %next, label %inner
next:
  %j1 = add nuw nsw i64 %j, 1
  %d = icmp eq i64 %j1, %w
  br i1 %d, label %out, label %outer
out:
  ret double 0.0
}""", "f")["row_pointer_step"])
        # The same walk, but an outer loop picks the column where the pointer starts.
        for name, march in itertools.product(("long", "double", "int"), MARCHES):
            with self.subTest("pointer down each column", type=name, march=march):
                self.assertEqual(self.leads(
                    f"typedef {name} T; T f(const T *m, long n) {{ T s = 0; for (long j = 0; j < 512; j++) {{"
                    " const T *p = m + j; for (long i = 0; i < n; i++, p += 512) s += *p; } return s; }",
                    *march), ([4096 if name != "int" else 2048], [], False))
        code = StaticCodeProfile("f", "f", "clang", "aarch64", target_cpu_id="m1", num_basic_blocks=3, num_loops=1,
                                 record_steps=[4104])
        alone = cost_model.evaluate_cpu_cost(code, "m1")
        self.assertEqual(alone.primary_regime, "SPARSE_RECORD_ACCESS")
        self.assertNotIn("interchange", " ".join(alone.prescriptions))
        self.assertIn("If this loop runs often, keep the values it reads in a compact array", alone.prescriptions[0])
        both = cost_model.evaluate_cpu_cost(replace(code, loop_callees=["memcpy"], loop_calls=1), "m1")
        self.assertEqual(both.primary_regime, "COPY_IN_LOOP")  # a weaker lead, so it comes last
        self.assertIn("compact array", both.secondary_advice)
        width = cost_model.evaluate_cpu_cost(replace(code, record_steps=[], runtime_row_step=True), "m1")
        self.assertEqual(width.primary_regime, "STRIDED_ACCESS_LAYOUT")
        self.assertIn("loop interchange", width.prescriptions[0])
        self.assertIn("If a row is longer than 128 bytes", width.prescriptions[0])
        rows = cost_model.evaluate_cpu_cost(replace(code, record_steps=[], row_pointer_step=True), "m1")
        self.assertEqual(rows.primary_regime, "STRIDED_ACCESS_LAYOUT")
        self.assertIn("through its own pointer", rows.prescriptions[0])
        self.assertIn("loop interchange", rows.prescriptions[0])

    def test_pointer_starts_take_linear_time(self):
        blocks = ["define i32 @f(ptr %p0, ptr %q0, i1 %c) {\nentry:\n  br label %b0", "b0:\n  br i1 %c, label %l0, label %r0"]
        for k in range(1, 40):  # an optional field each: 2 ** 39 paths
            j = k - 1
            blocks.append(f"l{j}:\n  br label %b{k}\nr{j}:\n  %s{j} = getelementptr i8, ptr %q{j}, i64 {k}\n  br label %b{k}")
            blocks.append(f"b{k}:\n  %p{k} = phi ptr [ %p{j}, %l{j} ], [ %s{j}, %r{j} ]\n"
                          f"  %q{k} = phi ptr [ %q{j}, %l{j} ], [ %p{j}, %r{j} ]\n"
                          + ("  br label %loop" if k == 39 else f"  br i1 %c, label %l{k}, label %r{k}"))
        blocks.append("""loop:
  %i = phi ptr [ %p39, %b39 ], [ %i1, %loop ]
  %v = load i32, ptr %i, align 4
  %i1 = getelementptr i8, ptr %i, i64 256
  %e = icmp eq i32 %v, 0
  br i1 %e, label %out, label %loop
out:
  ret i32 %v
}""")
        self.assertEqual(analyze_ir_function("\n".join(blocks), "f")["record_steps"], [256])

    @unittest.skipUnless(shutil.which("clang"), "needs native clang")
    def test_nested_searches(self):
        for name, (expected, source) in {
            "membership": (True, "int f(int *a, long n, int *b, long m) { int c = 0; for (long i = 0; i < n; i++)"
                                 " for (long j = 0; j < m; j++) if (a[i] == b[j]) { c++; break; } return c; }"),
            "pointer to pointer": (True, "int f(int *a, int *e, int *b, int *g) { int c = 0; for (; a < e; a++)"
                                         " for (int *p = b; p < g; p++) if (*p == *a) { c++; break; } return c; }"),
            "every match counts": (False, "int f(int *a, long n, int *b, long m) { int c = 0; for (long i = 0; i < n; i++)"
                                          " for (long j = 0; j < m; j++) c += a[i] == b[j]; return c; }"),
            "hash table probe": (False, "int f(int *a, long n, int *t, long m) { int c = 0; for (long i = 0; i < n; i++)"
                                        " for (long h = a[i] * 31L & m; t[h]; h = (h + 1) & m)"
                                        " if (t[h] == a[i]) { c++; break; } return c; }"),
            "bounded hash table probe": (False, "int f(int *a, long n, int *t, long m) { int c = 0; for (long i = 0; i < n;"
                                                " i++) for (long h = a[i] * 31L & m, e = h + 8; h < e; h++)"
                                                " if (t[h] == a[i]) { c++; break; } return c; }"),
            "merge": (False, "int f(int *a, long n, int *b, long m) { int c = 0; long j = 0; for (long i = 0; i < n; i++) {"
                             " while (j < m && b[j] != a[i]) j++; if (j == m) break; c++; j++; } return c; }"),
            "merge of pointers": (False, "int f(int *a, int *e, int *b, int *g) { int c = 0; for (; a < e; a++) {"
                                         " while (b < g && *b != *a) b++; if (b == g) break; c++; b++; } return c; }"),
            "hash bucket": (False, "int f(int *a, long n, int (*t)[8], int *w) { int c = 0; for (long i = 0; i < n; i++) {"
                                   " long h = a[i] * 31L & 63; for (long k = 0; k < w[h]; k++)"
                                   " if (t[h][k] == a[i]) { c++; break; } } return c; }"),
            "graph row": (False, "int f(long *row, int *col, int *u, int *v, long n) { int c = 0; for (long e = 0; e < n; e++)"
                                 " for (long k = row[u[e]]; k < row[u[e] + 1]; k++) if (col[k] == v[e]) { c++; break; }"
                                 " return c; }"),
            "list of each item": (False, "int f(int **p, int *w, int *v, long n) { int c = 0; for (long e = 0; e < n; e++)"
                                         " for (long k = 0; k < w[e]; k++) if (p[e][k] == v[e]) { c++; break; } return c; }"),
            "common prefix": (False, "long f(int *a, int *b, long n) { long c = 0; for (long i = 0; i < n; i++)"
                                     " { long k = 0; while (k < n && a[i + k] == b[k]) k++; c += k; } return c; }"),
            "edit distance": (False, "void f(const char *a, const char *b, int *d, long n, long m) {"
                                     " for (long i = 1; i < n; i++) { int p = d[0]; for (long j = 1; j < m; j++) {"
                                     " int t = d[j], q = p + (a[i] != b[j]); p = t; d[j] = q < t ? q : t; } } }"),
        }.items():
            for march in MARCHES:
                with self.subTest(name, march=march):
                    ir = subprocess.run(["clang", *march, "-O2", "-S", "-emit-llvm", "-x", "c", "-", "-o", "-"],
                                        input=source, text=True, capture_output=True, check=True).stdout
                    # The same test the other way round.
                    turned = re.sub(r"icmp eq (i32 .*\n\s+br i1 %\S+), label (\S+), label (\S+)",
                                    r"icmp ne \1, label \3, label \2", ir)
                    self.assertTrue(turned != ir or not expected)
                    for text in (ir, turned):
                        info = analyze_ir_function(text, "f")
                        self.assertEqual((info["nested_search"], info["pairwise_scan"]), (expected, False))
        code = StaticCodeProfile("f", "f", "clang", "aarch64", target_cpu_id="m1", num_basic_blocks=3, num_loops=2,
                                 nested_search=True)
        lead = cost_model.evaluate_cpu_cost(code, "m1")
        self.assertEqual(lead.primary_regime, "NESTED_LINEAR_SEARCH")
        self.assertIn("If the array can grow long, look the item up in a hash set", lead.prescriptions[0])

    @unittest.skipUnless(shutil.which("rustc"), "needs rustc")
    def test_rust_iterators(self):
        cpus = ["generic"]
        if platform.machine() in ("x86_64", "AMD64"):
            cpus = ["x86-64", "haswell", "skylake-avx512", "znver4"]
        column, record, quiet = ([4096], [], False), ([], [256], False), ([], [], False)
        width, pointers = ([], [], True), ([], [], "pointers")
        cases = {
            "column of row arrays": (column, "m: &[[f64; 512]], j: usize) -> f64 {"
                                     " let mut s = 0.0; for r in m { s += r[j]; } s"),
            "every column": (column, "m: &[[f64; 512]], o: &mut [f64; 512]) {"
                             " for j in 0..512 { let mut s = 0.0; for r in m { s += r[j]; } o[j] = s; }"),
            "column of chunks": (column, "m: &[f64], j: usize) -> f64 {"
                                 " let mut s = 0.0; for r in m.chunks_exact(512) { s += r[j]; } s"),
            "one field of a large record": (record, "m: &[[u64; 32]]) -> u64 { let mut s = 0; for r in m { s ^= r[3]; } s"),
            "rows": (quiet, "m: &[[f64; 512]]) -> f64 { let mut s = 0.0; for r in m { for x in r { s += x; } } s"),
            "rows scaled by one item": (quiet, "m: &mut [[f32; 1024]], k: usize) {"
                                        " for r in m { let q = r[k]; for x in r.iter_mut() { *x /= q; } }"),
            "rows hashed one item at a time": (quiet, "m: &[[u64; 512]], k: usize) -> u64 { let mut s = 0u64;"
                                               " for r in m { let q = r[k & 511]; for x in r { s = (s.rotate_left(5) ^ x)"
                                               ".wrapping_mul(q); } } s"),
            "every column, by step": (width, "m: &[f64], w: usize) -> f64 {"
                                      " let mut s = 0.0; for j in 0..w { for x in m[j..].iter().step_by(w) { s += x; } } s"),
            "every column, by index step": (width, "m: &[f64], w: usize) -> f64 {"
                                            " let mut s = 0.0; for j in 0..w { for i in (j..m.len()).step_by(w) { s += m[i]; } } s"),
            "every column of chunks": (width, "m: &[f64], w: usize) -> f64 {"
                                       " let mut s = 0.0; for j in 0..w { for r in m.chunks_exact(w) { s += r[j]; } } s"),
            "every column of vectors": (pointers, "m: &[Vec<f64>], w: usize) -> f64 {"
                                        " let mut s = 0.0; for j in 0..w { for r in m { s += r[j]; } } s"),
            "every column of vectors, by index": (pointers, "m: &Vec<Vec<f64>>, w: usize) -> f64 {"
                                                  " let mut s = 0.0; for j in 0..w { for i in 0..m.len() { s += m[i][j]; } } s"),
            "rows of vectors": (quiet, "m: &[Vec<f64>]) -> f64 { let mut s = 0.0; for r in m { for x in r { s += x; } } s"),
            "elimination in vectors": (quiet, "a: &mut Vec<Vec<f64>>) { let n = a.len(); for k in 0..n { for i in k + 1..n {"
                                       " let q = a[i][k] / a[k][k]; for j in k..n { let t = a[k][j]; a[i][j] -= q * t; } } }"),
            "elimination": (quiet, "m: &mut [[f64; 256]], p: &[f64; 256], k: usize) {"
                            " for r in m { let q = r[k]; for (x, y) in r.iter_mut().zip(p) { *x -= q * y; } }"),
            "whole small records": (quiet, "m: &[[u64; 16]]) -> u64 {"
                                    " let mut s = 0; for r in m { s ^= r.iter().fold(0, |a, b| a ^ b); } s"),
            "small pairs": (quiet, "m: &[(u32, u32)]) -> u32 { let mut s = 0; for (a, _) in m { s ^= a; } s"),
            "two sequences": (quiet, "a: &[u32], b: &[u32]) -> usize {"
                              " let mut n = 0; for x in a { for y in b { n += (x == y) as usize; } } n"),
            "two arrays of one object": (quiet, "t: &([u32; 64], [u32; 64])) -> usize {"
                                         " let mut n = 0; for x in &t.0 { for y in &t.1 { n += (x == y) as usize; } } n"),
            "two fields of one array": (quiet, "a: &[(u32, u32)]) -> usize {"
                                        " let mut n = 0; for x in a { for y in a { n += (x.0 == y.1) as usize; } } n"),
            "PAIRS, one slice": (quiet, "a: &[u32]) -> usize {"
                                 " let mut n = 0; for x in a { for y in a { n += (x == y) as usize; } } n"),
            "PAIRS, the rest of the slice": (quiet, "a: &[u32]) -> bool {"
                                             " for i in 0..a.len() { for y in &a[i + 1..] { if a[i] == *y { return true; } } } false"),
            "PAIRS, by index": (quiet, "a: &[u32]) -> bool {"
                                " for i in 0..a.len() { for j in 0..i { if a[i] == a[j] { return true; } } } false"),
            "SEARCH, collected so far": (quiet, "a: &[u32], o: &mut Vec<u32>) {"
                                         " for x in a { if !o.contains(x) { o.push(*x); } }"),
            "SEARCH, other slice": (quiet, "a: &[u32], b: &[u32]) -> usize {"
                                    " let mut n = 0; for x in a { if b.iter().any(|y| x == y) { n += 1; } } n"),
            "record handed on": (quiet, "m: &[[u8; 512]], g: fn(&[u8; 512])) { for r in m { if r[0] != 0 { g(r); } }"),
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "f.rs"
            for (name, (expected, body)), cpu in itertools.product(cases.items(), cpus):
                with self.subTest(name, cpu=cpu):
                    source.write_text(f"#![crate_type = \"lib\"]\n#[no_mangle] pub fn f({body} }}\n")
                    subprocess.run(["rustc", "-O", "-C", f"target-cpu={cpu}", "--emit=llvm-ir", "-o",
                                    str(source.with_suffix(".ll")), str(source)], check=True, capture_output=True)
                    info = analyze_ir_function(source.with_suffix(".ll").read_text(), "f")
                    self.assertEqual((info["load_index_scales"], info["record_steps"],
                                      info["row_pointer_step"] and "pointers" or info["runtime_row_step"]), expected)
                    self.assertEqual(info["pairwise_scan"], name.startswith("PAIRS"))
                    self.assertEqual(info["nested_search"], name.startswith("SEARCH"))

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
