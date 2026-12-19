"""Consumer regressions for capacity contracts, role attribution, and shared corpora."""
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray import c_harness, diff_tester


C_COPY = """
#include <stddef.h>
#include <stdint.h>
size_t kernel(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) out[i] = inp[i];
    return n;
}
"""
RUST_COPY = """
pub fn kernel(inp: &[u8], out: &mut [u8]) -> usize {
    out[..inp.len()].copy_from_slice(inp);
    inp.len()
}
"""
C_API_COPY = """
#include <stddef.h>
#include <stdint.h>
long long kernel(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {
    if (cap < n) return -1;
    for (size_t i = 0; i < n; i++) out[i] = inp[i];
    return (long long)n;
}
"""
REGIMES = [
    ("empty_0b", 0), ("tiny_1b", 1), ("subvec_15b", 15),
    ("aligned_64b", 64), ("odd_prime_79b", 79),
    ("rle_overlap_257b", 257), ("mixed_text_and_noise_521b", 521),
]


class HarnessReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def diff(self, baseline, candidate, extension="c", **kwargs):
        base = self.root / ("base." + extension)
        cand = self.root / ("cand." + extension)
        base.write_text(baseline, encoding="utf-8")
        cand.write_text(candidate, encoding="utf-8")
        return diff_tester.run_differential_micro_fuzz(
            base, cand, function_name=kwargs.pop("function_name", "kernel"),
            run_abba_on_pass=kwargs.pop("run_abba_on_pass", False), **kwargs,
        )

    def api(self, baseline=C_API_COPY, candidate=C_API_COPY, **kwargs):
        base = self.root / "base_api.c"
        cand = self.root / "cand_api.c"
        header = self.root / "api.h"
        corpus = self.root / "corpus.bin"
        base.write_text(baseline, encoding="utf-8")
        cand.write_text(candidate, encoding="utf-8")
        header.write_text("long long kernel(const uint8_t *, size_t, uint8_t *, size_t);\n", encoding="utf-8")
        corpus.write_bytes(b"abc")
        with patch.object(c_harness, "run_abba_comparison", return_value=SimpleNamespace(
            ok=True, baseline_median_ms=1.0, candidate_median_ms=1.0,
        )):
            return c_harness.run_c_api_harness(
                [base], candidate_sources=[cand], headers=[str(header)], corpus_path=corpus,
                call_expr="kernel(IN, IN_LEN, OUT, OUT_CAP)", **kwargs,
            )

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_rejects_overread_and_large_input_mismatch(self):
        for bug, category in (("if (n == 3) { volatile uint8_t v = inp[n]; }", "CANDIDATE_SANITIZER_FAILED"),
                              ("if (n > 100000) out[0] ^= 1;", "VALUE_MISMATCH")):
            with self.subTest(bug=bug):
                bad = C_API_COPY.replace("return (long long)n;", bug + " return (long long)n;")
                result = self.api(candidate=bad)
                self.assertFalse(result.parity_passed)
                self.assertEqual(result.bug_category, category, result.error)
                self.assertIsNone(result.abba_result)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_exact_capacity_catches_sentinel_write(self):
        bad = C_API_COPY.replace("return (long long)n;", "out[n] = 17; return (long long)n;")
        result = self.api(candidate=bad)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.bug_category, "CANDIDATE_CANARY_OOB_OVERWRITE")
        self.assertEqual(result.exact_capacity_probes[0]["capacity"], 0)
        self.assertFalse(result.exact_capacity_probes[0]["passed"])

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_writes_inside_supplied_capacity_are_legal(self):
        slack_write = C_API_COPY.replace("return (long long)n;", "if (cap > n) out[n] = 17; return (long long)n;")
        result = self.api(candidate=slack_write)
        self.assertTrue(result.parity_passed)
        self.assertTrue(result.exact_capacity_available)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_exact_capacity_requires_matching_bytes_not_only_intact_guards(self):
        changed = C_API_COPY.replace("return (long long)n;", "if (cap == n && n) out[0] ^= 1; return (long long)n;")
        candidate_bad = self.api(candidate=changed)
        self.assertEqual(candidate_bad.bug_category, "CANDIDATE_VALUE_MISMATCH")
        self.assertFalse(candidate_bad.parity_passed)
        baseline_changed = self.api(changed, changed)
        self.assertTrue(baseline_changed.parity_passed)
        self.assertFalse(baseline_changed.exact_capacity_available)
        self.assertTrue(any(p.get("reason") == "BASELINE_OUTPUT_CHANGED" for p in baseline_changed.exact_capacity_probes))

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_unavailable_exact_contract_preserves_full_capacity_parity(self):
        needs_slack = C_API_COPY.replace("cap < n", "cap <= n")
        result = self.api(needs_slack, needs_slack, output_capacity=1024)
        self.assertTrue(result.parity_passed)
        self.assertFalse(result.exact_capacity_available)
        self.assertTrue(all(not p["available"] for p in result.exact_capacity_probes))
        self.assertEqual(result.capacity_provenance["source"], "explicit")
        self.assertEqual(result.capacity_provenance["bytes"], 1024)
        self.assertEqual([(r["case"], r["in"]) for r in result.case_digests_base], REGIMES + [("corpus", 3)])

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_empty_and_zero_output_capacity_are_valid(self):
        zero = C_API_COPY.replace("if (cap < n) return -1;", "return 0;")
        result = self.api(zero, zero, output_capacity=0)
        self.assertTrue(result.parity_passed)
        self.assertTrue(result.exact_capacity_available)
        self.assertEqual(result.case_digests_base[0]["case"], "empty_0b")
        self.assertEqual(result.case_digests_base[0]["ret"], 0)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_inadequate_baseline_capacity_is_not_candidate_failure(self):
        result = self.api(output_capacity=0)
        self.assertFalse(result.ok)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.bug_category, "BASELINE_INVALID_RETURN_LENGTH")

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_diff_baseline_guard_failure_is_attributed(self):
        overwrite = C_COPY.replace("return n;", "out[0] = 1; return n;")
        result = self.diff(overwrite, C_COPY, output_capacity=0)
        self.assertFalse(result.ok)
        self.assertEqual(result.bug_category, "BASELINE_CANARY_OOB_OVERWRITE")

    @unittest.skipUnless(shutil.which("rustc"), "rustc required")
    def test_diff_expansion_and_baseline_capacity_panic(self):
        expand = """
pub fn kernel(inp: &[u8], out: &mut [u8]) -> usize {
    for (i, value) in inp.iter().enumerate() { out[i * 16..(i + 1) * 16].fill(*value); }
    inp.len() * 16
}
"""
        insufficient = self.diff(expand, expand, "rs")
        self.assertEqual(insufficient.bug_category, "BASELINE_PANIC_OR_CRASH")
        self.assertFalse(insufficient.parity_passed)
        sufficient = self.diff(expand, expand, "rs", output_capacity=10000)
        self.assertTrue(sufficient.parity_passed)
        self.assertTrue(sufficient.exact_capacity_available)
        self.assertEqual(sufficient.capacity_provenance["bytes"], 10000)

    @unittest.skipUnless(shutil.which("rustc"), "rustc required")
    def test_diff_exact_contract_unavailable_is_not_candidate_panic(self):
        needs_slack = RUST_COPY.replace("out[..inp.len()]", "assert!(out.len() > inp.len()); out[..inp.len()]")
        result = self.diff(needs_slack, needs_slack, "rs")
        self.assertTrue(result.parity_passed)
        self.assertFalse(result.exact_capacity_available)
        self.assertTrue(all(p["reason"] == "PANIC_OR_CRASH" for p in result.exact_capacity_probes))

    @unittest.skipUnless(shutil.which("rustc"), "rustc required")
    def test_reduction_identifier_containing_inp_compiles(self):
        source = "pub fn inp_func(inp: &[u8]) -> u64 { inp.iter().map(|v| *v as u64).sum() }"
        result = self.diff(source, source, "rs", function_name="inp_func", abi="byte_reduce", output_capacity=0)
        self.assertTrue(result.parity_passed, result.diagnostic_summary)
        self.assertEqual(result.cases_passed, [name for name, _ in REGIMES])

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_candidate_timeout_does_not_prevent_next_candidate(self):
        hang = C_COPY.replace("for (size_t i = 0; i < n; i++) out[i] = inp[i];", "for (;;) { __asm__ __volatile__(\"\" ::: \"memory\"); }")
        result = self.diff(C_COPY, hang, timeout_seconds=1.0)
        self.assertEqual(result.bug_category, "CANDIDATE_TIMEOUT")
        self.assertFalse(result.parity_passed)
        next_result = self.diff(C_COPY, C_COPY)
        self.assertTrue(next_result.parity_passed)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_compile_failure_and_timeout_distinguish_roles(self):
        baseline_bad = self.diff("this is not C", C_COPY)
        candidate_bad = self.diff(C_COPY, "this is not C")
        self.assertEqual(baseline_bad.bug_category, "BASELINE_COMPILE_ERROR")
        self.assertEqual(candidate_bad.bug_category, "CANDIDATE_COMPILE_ERROR")
        with patch.object(diff_tester, "_exec_runner", side_effect=subprocess.TimeoutExpired("clang", 30)):
            timeout = self.diff(C_COPY, C_COPY)
        self.assertEqual(timeout.bug_category, "BASELINE_COMPILE_TIMEOUT")

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_api_baseline_timeout_and_compile_timeout_are_typed(self):
        hang = C_API_COPY.replace("if (cap < n) return -1;", "for (;;) { __asm__ __volatile__(\"\" ::: \"memory\"); }")
        result = self.api(baseline=hang, timeout_seconds=0.2)
        self.assertEqual(result.bug_category, "BASELINE_TIMEOUT")
        self.assertFalse(result.ok)
        with patch.object(c_harness, "_exec_runner", side_effect=subprocess.TimeoutExpired("clang", 45)):
            result = self.api()
        self.assertEqual(result.bug_category, "BASELINE_COMPILE_TIMEOUT")

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_roundtrip_allows_larger_encoding_but_catches_its_exact_overrun(self):
        larger = C_API_COPY.replace("cap < n", "cap < n + 1").replace(
            "return (long long)n;", "out[n] = 17; return (long long)n + 1;",
        )
        verifier = (
            "((RET == (int64_t)IN_LEN || "
            "(RET == (int64_t)IN_LEN + 1 && OUT[IN_LEN] == 17)) "
            "? (memcpy(VERIFY_BUF, OUT, IN_LEN), (int64_t)IN_LEN) : -1)"
        )
        valid = self.api(candidate=larger, verify_call_expr=verifier)
        self.assertTrue(valid.parity_passed, valid.error)
        self.assertFalse(valid.byte_identical)
        self.assertTrue(valid.exact_capacity_available)
        self.assertEqual(valid.exact_capacity_probes[0]["baseline_capacity"], 0)
        self.assertEqual(valid.exact_capacity_probes[0]["candidate_capacity"], 1)
        overrun = larger.replace("out[n] = 17;", "out[n] = 17; out[n + 1] = 23;")
        invalid = self.api(candidate=overrun, verify_call_expr=verifier)
        self.assertFalse(invalid.parity_passed)
        self.assertEqual(invalid.bug_category, "CANDIDATE_CANARY_OOB_OVERWRITE")

    @unittest.skipUnless(shutil.which("clang") and shutil.which("rustc"), "C and Rust compilers required")
    def test_c_and_rust_receive_identical_edge_and_benchmark_bytes(self):
        observed = []
        real_probe = diff_tester._probe

        def capture(*args, **kwargs):
            result = real_probe(*args, **kwargs)
            # Compare the optimized binaries. C additionally checks a separate
            # instrumented build against those same records.
            if args[0].name == "harness" and args[1] in (["verify"], ["stress"], ["verify_bench"]):
                observed.append(result[0])
            return result

        reports = []
        with patch.object(diff_tester, "_probe", side_effect=capture), patch.object(diff_tester, "run_abba_comparison", return_value=None):
            for source, extension in ((C_COPY, "c"), (RUST_COPY, "rs")):
                observed.clear()
                result = self.diff(source, source, extension, run_abba_on_pass=True)
                self.assertTrue(result.parity_passed, result.diagnostic_summary)
                reports.append(list(observed))
        self.assertEqual(len(reports[0]), 6)
        self.assertEqual(reports[0], reports[1])
        self.assertEqual([(r["case"], r["in"]) for r in reports[0][0]], REGIMES)
        mixed = bytes.fromhex(reports[0][0][-1]["data"])
        self.assertTrue(mixed.startswith(b"the quick brown fox"))
        self.assertNotEqual(mixed[64:128], mixed[:64])
        self.assertEqual(reports[0][-1][0]["in"], 65536)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_reduction_verifies_each_timed_offset(self):
        source = """
#include <stdint.h>
#include <stddef.h>
uint64_t kernel(const uint8_t *inp, size_t n) {
    uint64_t value = 0;
    for (size_t i = 0; i < n; i++) value += inp[i];
    return value;
}
"""
        candidate = source.replace("return value;", "return value + (n == 65535);")
        with patch.object(diff_tester, "run_abba_comparison") as abba:
            result = self.diff(source, candidate, abi="byte_reduce", run_abba_on_pass=True)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.bug_category, "VALUE_MISMATCH")
        abba.assert_not_called()

    @unittest.skipUnless(shutil.which("rustc"), "rustc required")
    def test_rust_reduction_verifies_each_timed_offset(self):
        source = "pub fn kernel(inp: &[u8]) -> u64 { inp.iter().map(|v| *v as u64).sum::<u64>() }"
        candidate = source.replace(".sum::<u64>()", ".sum::<u64>() + u64::from(inp.len() == 65534)")
        with patch.object(diff_tester, "run_abba_comparison") as abba:
            result = self.diff(source, candidate, "rs", abi="byte_reduce", run_abba_on_pass=True)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.bug_category, "VALUE_MISMATCH")
        abba.assert_not_called()

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_benchmark_checks_the_timed_initial_output_contents(self):
        candidate = C_COPY.replace(
            "for (size_t i", "if (n == 65536 && out[0] == 0) return 0; for (size_t i",
        )
        with patch.object(diff_tester, "run_abba_comparison") as abba:
            result = self.diff(C_COPY, candidate, run_abba_on_pass=True)
        self.assertFalse(result.parity_passed)
        self.assertEqual(result.bug_category, "VALUE_MISMATCH")
        abba.assert_not_called()

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_roundtrip_verifier_overrun_and_invalid_return_are_typed(self):
        for write in ("VERIFY_BUF[-1] = 7", "VERIFY_BUF[IN_LEN] = 7"):
            with self.subTest(write=write):
                verifier = f"(memcpy(VERIFY_BUF, OUT, IN_LEN), {write}, (int64_t)IN_LEN)"
                result = self.api(verify_call_expr=verifier)
                self.assertFalse(result.ok)
                self.assertEqual(result.bug_category, "BASELINE_CANARY_OOB_OVERWRITE")
                self.assertIn("stage=verify", result.error)
        result = self.api(verify_call_expr="-1")
        self.assertEqual(result.bug_category, "BASELINE_ROUNDTRIP_FAIL")
        self.assertIn("case=empty_0b", result.error)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_bad_return_reports_actual_length_and_capacity(self):
        candidate = C_COPY.replace("return n;", "return 9999;")
        result = self.diff(C_COPY, candidate)
        self.assertEqual(result.bug_category, "CANDIDATE_INVALID_RETURN_LENGTH")
        self.assertIn("ret=9999", result.diagnostic_summary)
        self.assertIn("cap=4096", result.diagnostic_summary)

    def test_malformed_native_output_is_typed_without_hiding_a_crash(self):
        for code, category in ((0, "EXEC_FAILED"), (-11, "PANIC_OR_CRASH")):
            with self.subTest(code=code), patch.object(
                diff_tester, "_exec_runner", return_value=SimpleNamespace(
                    returncode=code, stdout="CASE:broken|ret=oops\n", stderr="",
                ),
            ):
                rows, actual, detail = diff_tester._probe(Path("unused"), [], 1)
            self.assertEqual(actual, category)
            self.assertEqual(rows, [])
            self.assertTrue(detail)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_failed_timing_preserves_parity_but_fails_overall(self):
        failed = SimpleNamespace(ok=False, verdict="EXEC_TIMEOUT", warnings=["candidate timed out"])
        with patch.object(diff_tester, "run_abba_comparison", return_value=failed):
            result = self.diff(C_COPY, C_COPY, run_abba_on_pass=True)
        self.assertFalse(result.ok)
        self.assertTrue(result.parity_passed)
        self.assertEqual(result.bug_category, "BENCHMARK_EXEC_TIMEOUT")
        self.assertIs(result.abba_result, failed)

        base = self.root / "timing.c"
        header = self.root / "timing.h"
        base.write_text(C_API_COPY, encoding="utf-8")
        header.write_text("long long kernel(const uint8_t *, size_t, uint8_t *, size_t);\n", encoding="utf-8")
        with patch.object(c_harness, "run_abba_comparison", return_value=failed):
            result = c_harness.run_c_api_harness(
                [base], candidate_sources=[base], headers=[str(header)],
                call_expr="kernel(IN, IN_LEN, OUT, OUT_CAP)",
            )
        self.assertFalse(result.ok)
        self.assertTrue(result.parity_passed)
        self.assertEqual(result.bug_category, "BENCHMARK_EXEC_TIMEOUT")
        self.assertIs(result.abba_result, failed)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_corpus_snapshot_is_shared_with_timing_and_reports_truncation(self):
        base = self.root / "snapshot.c"
        header = self.root / "snapshot.h"
        corpus = self.root / "changing.bin"
        base.write_text(C_API_COPY, encoding="utf-8")
        header.write_text("long long kernel(const uint8_t *, size_t, uint8_t *, size_t);\n", encoding="utf-8")
        corpus.write_bytes(b"original")
        real_probe = c_harness._probe

        def change_original(*args, **kwargs):
            result = real_probe(*args, **kwargs)
            corpus.write_bytes(b"changed input")
            return result

        def compare(base_argv, cand_argv, **kwargs):
            self.assertEqual(base_argv[2], cand_argv[2])
            self.assertNotEqual(base_argv[2], str(corpus))
            self.assertEqual(Path(base_argv[2]).read_bytes(), b"original")
            return SimpleNamespace(ok=True, baseline_median_ms=1, candidate_median_ms=1)

        with patch.object(c_harness, "_probe", side_effect=change_original), patch.object(
            c_harness, "run_abba_comparison", side_effect=compare,
        ):
            result = c_harness.run_c_api_harness(
                [base], candidate_sources=[base], headers=[str(header)], corpus_path=corpus,
                call_expr="kernel(IN, IN_LEN, OUT, OUT_CAP)",
            )
        self.assertTrue(result.parity_passed, result.error)
        self.assertEqual(result.capacity_provenance["corpus"]["bytes"], 8)
        self.assertFalse(result.capacity_provenance["corpus"]["truncated"])

    @unittest.skipUnless(hasattr(os, "fork"), "POSIX process groups required")
    def test_probe_timeout_terminates_pipe_holding_child(self):
        marker = self.root / "child-survived"
        script = (
            "import os, pathlib, time\n"
            "if os.fork() == 0:\n"
            "    time.sleep(1)\n"
            f"    pathlib.Path({str(marker)!r}).write_text('survived')\n"
            "else:\n"
            "    time.sleep(60)\n"
        )
        rows, category, detail = diff_tester._probe(Path(sys.executable), ["-c", script], 0.5)
        self.assertEqual(category, "TIMEOUT")
        self.assertEqual(rows, [])
        self.assertFalse(marker.exists(), "Timed-out harness left its pipe-holding child running")

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_discovery_execution_failure_is_not_success(self):
        base = self.root / "discovery.c"
        header = self.root / "discovery.h"
        base.write_text(C_API_COPY, encoding="utf-8")
        header.write_text("long long kernel(const uint8_t *, size_t, uint8_t *, size_t);\n", encoding="utf-8")
        report = c_harness.HotspotReport(
            mode="live_sample", total_weight=0, weight_unit="samples",
            exec_counters=SimpleNamespace(exit_code=124, timed_out=True, error="target timed out"),
        )
        with patch.object(c_harness, "discover_hotspots_live", return_value=report):
            result = c_harness.run_c_api_harness(
                [base], headers=[str(header)], call_expr="kernel(IN, IN_LEN, OUT, OUT_CAP)",
            )
        self.assertFalse(result.ok)
        self.assertEqual(result.bug_category, "DISCOVERY_TIMEOUT")
        self.assertIs(result.hotspot_report, report)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_optimized_inline_benchmark_retains_output_work(self):
        header = self.root / "inline.h"
        header.write_text("""
static inline long long kernel(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {
    if (cap < n) return -1;
    memcpy(out, inp, n);
    return (long long)n;
}
""", encoding="utf-8")
        driver = c_harness._render_c_api_driver([str(header)], "kernel(IN, IN_LEN, OUT, OUT_CAP)")
        # Specialize the real driver to a fixed timed invocation. Untimed verification
        # copies disappear, so only the timed kernel can account for the retained copy.
        driver = driver.replace(
            "int main(int argc, char **argv)",
            "__attribute__((always_inline)) static inline int harness_main(int argc, char **argv)",
        )
        driver += """
int main(void) {
    char *args[] = {"harness", "iters", "", "3"};
    return harness_main(4, args);
}
"""
        source = self.root / "inline_driver.c"
        ir_path = self.root / "inline_driver.ll"
        source.write_text(driver, encoding="utf-8")
        subprocess.run(
            [shutil.which("clang"), "-O3", "-S", "-emit-llvm", str(source), "-o", str(ir_path)],
            check=True, capture_output=True, timeout=15,
        )
        ir = ir_path.read_text(encoding="utf-8")
        main = re.search(r"^define\b[^\n]*@main\([^\n]*\).*?^}", ir, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(main, ir)
        self.assertRegex(main.group(), r"\bcall\b[^\n]*@(?:llvm\.memcpy[^(]*|memcpy)\(")

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_large_corpus_reports_the_actual_bounded_snapshot(self):
        base = self.root / "bounded.c"
        header = self.root / "bounded.h"
        corpus = self.root / "large.bin"
        base.write_text(C_API_COPY.replace("if (cap < n) return -1;", "return 0;"), encoding="utf-8")
        header.write_text("long long kernel(const uint8_t *, size_t, uint8_t *, size_t);\n", encoding="utf-8")
        limit = 16 * 1024 * 1024
        with corpus.open("wb") as stream:
            stream.truncate(limit + 1)

        def discover(argv, **kwargs):
            self.assertEqual(Path(argv[2]).stat().st_size, limit)
            return c_harness.HotspotReport(mode="counters_only", total_weight=0, weight_unit="samples")

        with patch.object(c_harness, "discover_hotspots_live", side_effect=discover):
            result = c_harness.run_c_api_harness(
                [base], headers=[str(header)], corpus_path=corpus,
                call_expr="kernel(IN, IN_LEN, OUT, OUT_CAP)",
            )
        self.assertTrue(result.ok, result.error)
        self.assertTrue(result.capacity_provenance["corpus"]["truncated"])
        self.assertEqual(result.capacity_provenance["corpus"]["bytes"], limit)

    def test_missing_corpus_is_a_typed_baseline_failure(self):
        result = c_harness.run_c_api_harness(
            [], corpus_path=self.root / "missing.bin", call_expr="0",
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.bug_category, "BASELINE_CORPUS_READ_FAILED")


if __name__ == "__main__":
    unittest.main()
