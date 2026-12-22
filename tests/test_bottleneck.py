"""Measured bottleneck evidence: parsing, idiom detection and advice."""
from __future__ import annotations

import collections
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpu_xray import autopilot, bottleneck  # noqa: E402

EMULATED = """
0000000000001000 <hash_round>:
    1000: movdqu	(%rdi), %xmm0
    1004: pshufd	$0xf5, %xmm0, %xmm1
    1008: pmuludq	%xmm3, %xmm0
    100c: pmuludq	%xmm3, %xmm1
    1010: pshufd	$0xe8, %xmm0, %xmm0
    1014: pshufd	$0xe8, %xmm1, %xmm1
    1018: punpckldq	%xmm1, %xmm0
    101c: retq

0000000000002000 <wide_multiply>:
    2000: pmuludq	%xmm3, %xmm0
    2004: paddq	%xmm0, %xmm1
    2008: pmuludq	%xmm3, %xmm2
    200c: vpaddd	%ymm0, %ymm1, %ymm2
    2010: retq
"""


def _scan(text, weights, total):
    return bottleneck.scan_hot_code(bottleneck._Disassembly(text), weights, total)


class IdiomTests(unittest.TestCase):
    def setUp(self):
        self.code = bottleneck._Disassembly(EMULATED)

    def test_emulated_multiply_is_weighted(self):
        scan = _scan(EMULATED, {0x1008: 30, 0x2008: 70}, 100)
        self.assertEqual(scan["emulated_multiply"], {"share": 0.3, "function": "hash_round"})

    def test_gcc_shuffle_form(self):
        self.assertIn("emulated_multiply", _scan(EMULATED.replace("$0xe8", "$0x8"), {0x1008: 1}, 1))

    def test_shufps_form(self):
        text = EMULATED.replace("pshufd\t$0xe8, %xmm0, %xmm0", "shufps\t$0x88, %xmm1, %xmm0").replace(
            "pshufd\t$0xe8, %xmm1, %xmm1", "nop")
        self.assertIn("emulated_multiply", _scan(text, {0x1008: 1}, 1))

    def test_high_half_multiply_is_not_flagged(self):
        # Division by a constant keeps the high halves; scalar code is slower there.
        self.assertNotIn("emulated_multiply", _scan(EMULATED.replace("$0xe8", "$0xed"), {0x1008: 1}, 1))

    def test_mixed_low_and_high_halves_are_not_flagged(self):
        text = EMULATED.replace("    101c: retq", "    101c: pshufd\t$0xed, %xmm0, %xmm2\n    1020: retq")
        self.assertNotIn("emulated_multiply", _scan(text, {0x1008: 1}, 1))

    def test_shifted_products_are_not_flagged(self):
        # GCC's ((uint64_t)a * b) >> 32: the shift, not the shuffle, picks the high half.
        text = """
0000000000001000 <high>:
    1000: pmuludq\t%xmm3, %xmm0
    1004: movdqa\t%xmm1, %xmm2
    1008: pmuludq\t%xmm4, %xmm2
    100c: psrlq\t$0x20, %xmm0
    1010: psrlq\t$0x20, %xmm2
    1014: shufps\t$0x88, %xmm2, %xmm0
    1018: retq
"""
        self.assertNotIn("emulated_multiply", _scan(text, {0x1000: 1}, 1))

    def test_shifted_inputs_are_still_flagged(self):
        text = EMULATED.replace("pshufd\t$0xf5, %xmm0, %xmm1", "psrlq\t$0x20, %xmm1")
        self.assertIn("emulated_multiply", _scan(text, {0x1008: 1}, 1))

    def test_widening_multiply_is_not_flagged(self):
        self.assertNotIn("emulated_multiply", _scan(EMULATED, {0x2000: 50, 0x2008: 50}, 100))

    def test_whole_loop_is_charged(self):
        filler = "".join(f"    {0x101c + 4 * i:x}: addl\t%eax, %ecx\n" for i in range(41))
        body = EMULATED.split("    101c")[0] + filler + "    10c0: jb\t0x1000 <hash_round>\n    10c2: retq\n"
        code = bottleneck._Disassembly(body)
        self.assertEqual(code.innermost_loop(code.index(0x1080)), (0, code.index(0x10c0)))
        self.assertTrue(bottleneck._emulated_multiply_at(code, code.index(0x1080)))
        self.assertFalse(bottleneck._emulated_multiply_at(code, code.index(0x10c2)))

    def _flagged(self, *lines):
        text = "\n0000000000001000 <f>:\n" + "\n".join(
            f"    {0x1000 + 4 * i:x}: {line}" for i, line in enumerate(lines)) + "\n"
        return "emulated_multiply" in _scan(text, {0x1000: 1}, 1)

    def test_product_tracking(self):
        two = ("pmuludq\t%xmm3, %xmm0", "pmuludq\t%xmm3, %xmm1")
        low = ("pshufd\t$0xe8, %xmm0, %xmm0", "pshufd\t$0xe8, %xmm1, %xmm1")
        self.assertTrue(self._flagged(*two, *low))
        self.assertTrue(self._flagged(*two, "movdqa\t%xmm0, (%rdi)", *low))
        self.assertTrue(self._flagged(*two, "movdqa\t%xmm0, %xmm5", "pshufd\t$0xe8, %xmm5, %xmm0", low[1]))
        # One multiply is not the idiom, and narrowing other data is not a low half.
        self.assertFalse(self._flagged(two[0], "pshufd\t$0xe8, %xmm0, %xmm1", "pshufd\t$0xe8, %xmm0, %xmm2"))
        self.assertFalse(self._flagged(*two, "pshufd\t$0xe8, %xmm6, %xmm6", "pshufd\t$0xe8, %xmm7, %xmm7"))
        self.assertFalse(self._flagged(*two, "shufps\t$0x88, %xmm6, %xmm7"))
        self.assertFalse(self._flagged(*two, "paddq\t%xmm6, %xmm0", "paddq\t%xmm6, %xmm1", *low))
        for high in ("pshufd\t$0xf5, %xmm0, %xmm2", "pshufd\t$0xd, %xmm0, %xmm2", "pshufd\t$0xed, %xmm0, %xmm2",
                     "shufps\t$0xdd, %xmm1, %xmm0", "psrlq\t$0x20, %xmm0", "psllq\t$0x20, %xmm0",
                     "psrldq\t$0x4, %xmm0", "pslldq\t$0x4, %xmm0"):
            with self.subTest(high=high):
                self.assertFalse(self._flagged(*two, high, *low, *two, *low))

    def test_loops_stay_in_one_function_and_the_innermost_wins(self):
        code = bottleneck._Disassembly("""
0000000000001000 <f>:
    1000: nop
    1001: nop
    1002: jne\t0x1001
    1004: jne\t0x1000
0000000000001006 <g>:
    1006: nop
    1007: jne\t0x1000
""")
        self.assertEqual(code.innermost_loop(1), (1, 2))
        self.assertEqual(code.innermost_loop(0), (0, 3))
        self.assertIsNone(code.innermost_loop(5))

    def test_baseline_claim_needs_most_of_the_time(self):
        scan = {"legacy_sse": True, "beyond_baseline": False}
        self.assertEqual(bottleneck.code_advice({**scan, "executable_share": 0.4}, cpu_has_avx=True), [])
        self.assertEqual(len(bottleneck.code_advice({**scan, "executable_share": 0.6}, cpu_has_avx=True)), 1)

    def test_bmi_is_not_baseline(self):
        for name in ("blsiq", "blsmskl", "bextrq", "shlxq", "mulxq", "andnl"):
            self.assertTrue(bottleneck._uses_modern_isa(name, "%rax, %rcx"), name)
        self.assertFalse(bottleneck._uses_modern_isa("tzcntq", "%rax, %rcx"))  # also `rep bsf`

    LOW_LOOPS = {
        "mul": "d[i] = a[i] * b[i]",
        "scale": "d[i] = a[i] * 2654435761u",
        "poly": "d[i] = (a[i] * 31u + b[i]) * 17u",
    }
    OTHER_LOOPS = {
        "high": "d[i] = ((u64)a[i] * b[i]) >> 32",
        "fixed15": "d[i] = ((u64)a[i] * b[i] + 16384) >> 15",
        "carry": "d[i] = ((u64)a[i] * b[i] + d[i]) >> 32",
        "blend": "d[i] = ((u64)a[i] * t + (u64)b[i] * (65536 - t)) >> 16",
        "weights": "d[i] = ((u64)a[i] * 3000000000u + (u64)b[i] * 1000000000u) >> 32",
        "signed16": "d[i] = ((long long)(int)a[i] * (int)b[i]) >> 16",
        "high64": "d[i] = (x[i] * y[i]) >> 32",
        "widen": "x[i] = (u64)a[i] * b[i]; d[i] = (u32)y[i]",
        "sum": "s += (u64)a[i] * b[i]; d[i] = (u32)y[i]",
        "fold": "u64 m = (u64)a[i] * b[i]; d[i] = (u32)m ^ (u32)(m >> 32)",
        "tenth": "d[i] = a[i] / 10",
    }

    @unittest.skipUnless(platform.machine() == "x86_64", "x86-64 code")
    def test_compiled_loops(self):
        objdump = bottleneck._binary_tool("objdump")
        compilers = [name for name in ("gcc", "clang") if shutil.which(name)]
        if not objdump or not compilers:
            self.skipTest("compiler and objdump required")
        loops = {**self.LOW_LOOPS, **self.OTHER_LOOPS}
        source = "typedef unsigned u32; typedef unsigned long long u64;\n" + "".join(
            f"u64 {name}(u32 *restrict d, const u32 *restrict a, const u32 *restrict b, u64 *restrict x, "
            f"const u64 *restrict y, u32 t, long n) {{ u64 s = 0; for (long i = 0; i < n; i++) {{ {body}; }} "
            "return s; }\n" for name, body in loops.items())
        with tempfile.TemporaryDirectory() as tmp:
            path, obj = Path(tmp) / "loops.c", Path(tmp) / "loops.o"
            path.write_text(source)
            for compiler in compilers:
                for flags in (["-O2"], ["-O3"], ["-O3", "-mssse3"], ["-O3", "-msse4.1"], ["-O3", "-funroll-loops"]):
                    subprocess.run([compiler, "-std=gnu11", "-c", *flags, str(path), "-o", str(obj)], check=True)
                    text = subprocess.run([objdump, "-d", "--no-show-raw-insn", str(obj)], check=True,
                                          capture_output=True, text=True).stdout
                    code = bottleneck._Disassembly(text)
                    flagged = {code.symbols[i] for i in range(len(code.addresses))
                               if bottleneck._emulated_multiply_at(code, i)}
                    emulated = {code.symbols[i] for i, name in enumerate(code.mnemonics) if name == "pmuludq"}
                    with self.subTest(compiler=compiler, flags=flags):
                        self.assertEqual(flagged & set(self.OTHER_LOOPS), set())
                        self.assertEqual(flagged & set(self.LOW_LOOPS), emulated & set(self.LOW_LOOPS))

    def test_window_does_not_cross_functions(self):
        self.assertFalse(bottleneck._emulated_multiply_at(self.code, self.code.index(0x2000)))

    def test_rare_idiom_is_ignored(self):
        self.assertNotIn("emulated_multiply", _scan(EMULATED, {0x1008: 1, 0x2000: 99}, 100))

    def test_address_lookup(self):
        self.assertEqual(self.code.index(0x1006), 1)
        self.assertIsNone(self.code.index(0x900))
        self.assertIsNone(self.code.index(0x9000))

    def test_baseline_advice(self):
        def says_baseline(scan, avx=True):
            return any("baseline x86-64" in a for a in bottleneck.code_advice(scan, cpu_has_avx=avx))
        plain = _scan(EMULATED, {0x1000: 10}, 10)
        self.assertTrue(says_baseline(plain))
        self.assertFalse(says_baseline(plain, avx=False))
        # Scalar code looks the same for every target, so it proves nothing.
        scalar = "\n0000000000001000 <f>:\n    1000: imull\t%eax, %ecx\n    1003: retq\n"
        self.assertFalse(says_baseline(_scan(scalar, {0x1000: 10}, 10)))
        # AVX anywhere in a sampled function counts, not only at a sampled address.
        self.assertFalse(says_baseline(_scan(EMULATED, {0x2000: 10}, 10)))
        self.assertFalse(says_baseline(_scan(EMULATED.replace("movdqu\t(%rdi), %xmm0", "shrxl\t%eax, %ecx, %edx"),
                                             {0x1008: 10}, 10)))
        # Time spent in libc says nothing about how this binary was built.
        self.assertFalse(says_baseline(_scan(EMULATED, {0x1000: 10}, 1000)))


class CounterTests(unittest.TestCase):
    def test_parse_skips_uncounted_and_scaled_rows(self):
        text = ("1000,,cycles:u,5,100.00,,\n<not counted>,,branch-misses:u,0,0.00,,\n"
                "500,,instructions:u,5,20.00,,\n# comment\n250,,topdown-retiring:u,5,100.00,,\n")
        self.assertEqual(bottleneck.parse_perf_stat(text), {"cycles": 1000.0, "topdown-retiring": 250.0})

    def test_shares(self):
        summary = bottleneck.summarize_counters({
            "cycles": 1000, "instructions": 2000, "branch-misses": 10,
            "topdown-retiring": 40, "topdown-bad-spec": 20, "topdown-fe-bound": 10, "topdown-be-bound": 30,
            "cycle_activity.stalls_l2_miss": 150, "cycle_activity.stalls_l3_miss": 100})
        self.assertAlmostEqual(summary["bad_spec_share"], 0.2)
        self.assertAlmostEqual(summary["l2_miss_stall_share"], 0.15)
        self.assertAlmostEqual(summary["branch_mpki"], 5.0)

    def test_incomplete_topdown_gives_no_shares(self):
        self.assertNotIn("retiring_share", bottleneck.summarize_counters({"topdown-retiring": 40}))

    def test_memory_and_core_bound_get_different_advice(self):
        memory = " ".join(bottleneck.counter_advice({"be_bound_share": 0.5, "l2_miss_stall_share": 0.3}))
        core = " ".join(bottleneck.counter_advice({"be_bound_share": 0.5, "l2_miss_stall_share": 0.01}))
        self.assertIn("prefetching addresses", memory)
        self.assertIn("Prefetching is unlikely", core)

    def test_bad_speculation_without_mispredicts_is_not_blamed_on_branches(self):
        clears = " ".join(bottleneck.counter_advice({"bad_spec_share": 0.2, "branch_mpki": 0.0}))
        self.assertIn("machine clears", clears)
        branches = " ".join(bottleneck.counter_advice({"bad_spec_share": 0.2, "branch_mpki": 5.0}))
        self.assertIn("mispredicted branches", branches)

    def test_counted_clears_decide(self):
        def advice(**summary):
            return " ".join(bottleneck.counter_advice(summary))
        # False sharing beside a few hard branches: neither prefetching nor the branches are the fix.
        text = advice(bad_spec_share=0.19, branch_mpki=3.5, clear_mpki=3.0, l2_miss_stall_share=0.15)
        self.assertIn("3.0 machine clears", text)
        self.assertNotIn("can recover", text)
        self.assertNotIn("branchless", text)
        # Clears are named even when slots were not counted.
        self.assertIn("machine clears", advice(clear_mpki=3.0))
        text = advice(bad_spec_share=0.19, branch_mpki=9.0, clear_mpki=1.5, l2_miss_stall_share=0.15)
        self.assertNotIn("machine clears", text)
        self.assertIn("can recover", text)
        self.assertIn("9.0 mispredicted branches", text)
        self.assertEqual(advice(bad_spec_share=0.19, branch_mpki=0.1, clear_mpki=0.1), "")
        self.assertEqual(bottleneck.summarize_counters(
            {"instructions": 1000.0, "machine_clears.count": 2.0})["clear_mpki"], 2.0)

    def test_thresholds(self):
        for summary, words in (({"fe_bound_share": 0.25}, "instruction fetch"),
                               ({"l2_miss_stall_share": 0.12}, "prefetching"),
                               ({"be_bound_share": 0.4, "l2_miss_stall_share": 0.05}, "dependency chains")):
            self.assertIn(words, " ".join(bottleneck.counter_advice(summary)))
        self.assertEqual(bottleneck.counter_advice(
            {"fe_bound_share": 0.15, "l2_miss_stall_share": 0.05, "be_bound_share": 0.3, "bad_spec_share": 0.1,
             "branch_mpki": 5.0}), [])

    def test_uncounted_mispredicts_support_no_claim(self):
        self.assertEqual(bottleneck.counter_advice({"bad_spec_share": 0.3}), [])

    def test_machine_clears_replace_the_prefetch_advice(self):
        text = " ".join(bottleneck.counter_advice(
            {"bad_spec_share": 0.3, "branch_mpki": 0.0, "l2_miss_stall_share": 0.4}))
        self.assertIn("coherence", text)
        self.assertNotIn("can recover", text)
        text = " ".join(bottleneck.counter_advice(
            {"bad_spec_share": 0.3, "branch_mpki": 0.0, "l2_miss_stall_share": 0.0}))
        self.assertNotIn("coherence", text)

    def test_hybrid_rows_use_the_p_core(self):
        text = "900,,cpu_core/cycles/u,5,100.00,,\n70,,cpu_atom/cycles/u,5,100.00,,\n"
        self.assertEqual(bottleneck.parse_perf_stat(text), {"cycles": 900.0})

    def test_backend_without_stall_counters_makes_no_memory_claim(self):
        self.assertEqual(bottleneck.counter_advice({"be_bound_share": 0.6}), [])


class ReportTests(unittest.TestCase):
    def test_unavailable_is_rendered_with_its_reason(self):
        text = "\n".join(bottleneck.render_bottleneck({"available": False, "reason": "no perf"}))
        self.assertIn("Unavailable: no perf", text)
        self.assertEqual(bottleneck.render_bottleneck(None), [])

    def test_nothing_to_report_is_said(self):
        text = "\n".join(bottleneck.render_bottleneck({"available": True, "counters": {}}))
        self.assertIn("do not identify a limiting factor", text)

    def test_samples_outside_the_executable_are_not_attributed(self):
        from cpu_xray import linux_perf
        exe, other = Path("/x/exe"), Path("/x/libother.so")
        mappings = {0x1000: SimpleNamespace(path=str(exe)), 0x2000: SimpleNamespace(path=str(other))}
        index = SimpleNamespace(find=lambda pid, ip, when: mappings.get(ip))
        samples = [SimpleNamespace(pid=1, time_ns=0, period=5, frames=[SimpleNamespace(ip=ip)])
                   for ip in (0x1000, 0x2000, 0x3000)]
        with mock.patch.object(linux_perf, "_MappingIndex", return_value=index), \
                mock.patch.object(linux_perf, "_same_file", side_effect=lambda path, target: path == str(target)), \
                mock.patch.object(linux_perf, "_object_address", side_effect=lambda mapping, metadata, ip: ip):
            self.assertEqual(dict(bottleneck._addresses_in(samples, [], exe, None)), {0x1000: 5})

    def test_mispredicts_are_charged_to_the_project_line(self):
        from cpu_xray import linux_perf
        def frame(function, line):
            return SimpleNamespace(function=function, file="a.rs", line=line)
        chains = {1: [frame("core", 1), frame("mine", 7)], 2: [frame("core", 1), frame("rare", 9)]}
        with mock.patch.object(linux_perf, "_symbolize", return_value=chains), \
                mock.patch.object(linux_perf, "_inline_project_index", return_value=1):
            sites = bottleneck._mispredict_sites(collections.Counter({1: 98, 2: 2}), 100, Path("x"), 6)
        self.assertEqual(sites, [{"function": "mine", "source": "a.rs:7", "share": 0.98}])

    def test_failure_never_fails_the_hunt(self):
        with mock.patch.object(autopilot, "measure_bottleneck", side_effect=ZeroDivisionError("x")):
            report = autopilot._measure_bottleneck(["x"], exe=Path("x"), wall_ms=1.0, cwd=Path("."),
                                                   stdin_path=None, clean_outputs=[], timeout_s=1)
        self.assertFalse(report["available"])

    def test_long_workloads_are_skipped(self):
        with mock.patch.object(autopilot, "measure_bottleneck") as measure:
            report = autopilot._measure_bottleneck(["x"], exe=Path("x"), wall_ms=60_000.0, cwd=Path("."),
                                                   stdin_path=None, clean_outputs=[], timeout_s=1)
        measure.assert_not_called()
        self.assertIn("skipped", report["reason"])

    def test_host_avx_is_passed_on(self):
        for avx in (True, False):
            with mock.patch.object(autopilot, "host_has_avx", return_value=avx), \
                    mock.patch.object(autopilot, "measure_bottleneck", return_value={}) as measure:
                autopilot._measure_bottleneck(["x"], exe=Path("x"), wall_ms=1.0, cwd=Path("."), stdin_path=None,
                                              clean_outputs=[], timeout_s=1)
            self.assertIs(measure.call_args.kwargs["cpu_has_avx"], avx)

    def test_compiler_note(self):
        for compiler, expected in (("gcc", True), ("clang", False), (None, False)):
            with mock.patch.object(autopilot, "recorded_compiler", return_value=compiler):
                note = autopilot._forensics_compiler_note(Path("x"), {"available": False})
                self.assertEqual(bool(note), expected)
        with mock.patch.object(autopilot, "recorded_compiler", return_value="gcc"):
            self.assertNotIn("measured section", autopilot._forensics_compiler_note(Path("x"), {"available": False}))
            self.assertIn("measured section", autopilot._forensics_compiler_note(Path("x"), {"available": True}))

    def test_avx_comes_from_the_running_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp) / "cpuinfo"
            info.write_text("flags\t\t: fpu sse2 avx avx2\n")
            self.assertTrue(bottleneck.host_has_avx(info))
            info.write_text("flags\t\t: fpu sse2 avx512f\n")
            self.assertFalse(bottleneck.host_has_avx(info))
        self.assertFalse(bottleneck.host_has_avx(Path("/nonexistent")))


@unittest.skipUnless(platform.system() == "Linux", "Linux process handling")
class RunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _run(self, script, timeout_s=20, **kwargs):
        return bottleneck._run_workload(["sh", "-c", script], cwd=self.tmp, timeout_s=timeout_s,
                                        **{"stdin_path": None, "clean_outputs": None, **kwargs})

    def test_stdin_and_stale_output(self):
        (self.tmp / "in").write_text("payload")
        (self.tmp / "out").write_text("stale")
        code, stderr = self._run("test ! -e out && cat >&2", stdin_path=str(self.tmp / "in"),
                                 clean_outputs=[self.tmp / "out"])
        self.assertEqual((code, stderr), (0, "payload"))

    def test_timeout_kills_the_whole_group(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self._run("sleep 300 & echo $! > pid; wait", timeout_s=1)
        pid = int((self.tmp / "pid").read_text())
        for _ in range(100):  # an orphan can stay a zombie until init reaps it
            try:
                if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    return
            except OSError:
                return
            time.sleep(0.05)
        self.fail("child survived the timeout")

    def test_lingering_child_does_not_block(self):
        started = time.monotonic()
        code, _ = self._run("sleep 30 >&2 & exit 0")
        self.assertEqual(code, 0)
        self.assertLess(time.monotonic() - started, 15)


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64" and shutil.which("gcc"),
                     "needs Linux x86-64 and GCC")
class RealBinaryTests(unittest.TestCase):
    SOURCE = """#include <emmintrin.h>
#include <stdio.h>
int main(int argc, char **argv) {
  __m128i v = _mm_set1_epi32(argc + 6), k = _mm_set1_epi32(-1640531535);
  for (long i = 0; i < 100000000; i++) {
    __m128i even = _mm_mul_epu32(v, k), odd = _mm_mul_epu32(_mm_shuffle_epi32(v, 0xf5), k);
    v = _mm_unpacklo_epi32(_mm_shuffle_epi32(even, IMM), _mm_shuffle_epi32(odd, IMM));
    v = _mm_add_epi32(v, k);
  }
  FILE *f = fopen("out", "w"); fputs("x", f); fclose(f);
  printf("%d\\n", _mm_cvtsi128_si32(v)); fprintf(stderr, "no newline"); return 0; }"""

    def _measure(self, tmp, immediate):
        exe = Path(tmp) / f"mul{immediate}"
        source = Path(tmp) / "mul.c"
        source.write_text(self.SOURCE.replace("IMM", immediate))
        subprocess.run(["gcc", "-O2", "-g", str(source), "-o", str(exe)], check=True)
        report = bottleneck.measure_bottleneck([str(exe)], exe=exe, cwd=tmp, timeout_s=60, cpu_has_avx=True,
                                               clean_outputs=[Path(tmp) / "out"])
        self.assertFalse((Path(tmp) / "out").exists())
        return exe, report

    def test_low_and_high_half(self):
        from cpu_xray.linux_perf import find_perf, perf_capabilities
        perf = find_perf()
        if perf is None or not perf_capabilities(perf)["hardware_cycles"]:
            self.skipTest("no hardware counters")
        with tempfile.TemporaryDirectory() as tmp:
            exe, low = self._measure(tmp, "0xe8")
            self.assertEqual(bottleneck.recorded_compiler(exe), "gcc")
            self.assertGreater(low["code"]["emulated_multiply"]["share"], 0.8)
            self.assertIn("branch_mpki", low["counters"])  # survives the workload's own stderr
            _, high = self._measure(tmp, "0xed")
            self.assertGreater(high["code"]["executable_share"], 0.8)
            self.assertNotIn("emulated_multiply", high["code"])

    BRANCHY = """#include <stdio.h>
int main(void) { unsigned x = 1; volatile unsigned a = 0;
  for (long i = 0; i < 40000000; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    if (x & 1) /* HARD */
      a += i; }
  printf("%u\\n", a); return 0; }"""

    def test_mispredicted_line_and_sampled_function_only(self):
        from cpu_xray import linux_perf
        perf = linux_perf.find_perf()
        if perf is None or not linux_perf.perf_capabilities(perf)["hardware_cycles"]:
            self.skipTest("no hardware counters")
        with tempfile.TemporaryDirectory() as tmp:
            exe, source = Path(tmp) / "branchy", Path(tmp) / "branchy.c"
            unused = "void unused_function(void) { puts(\"x\"); }\n"
            source.write_text(self.BRANCHY.replace("int main", unused + "int main"))
            subprocess.run(["gcc", "-O1", "-g", str(source), "-o", str(exe)], check=True)
            line = next(n for n, text in enumerate(source.read_text().splitlines(), 1) if "HARD" in text)
            seen = []
            real = bottleneck._disassemble
            with mock.patch.object(bottleneck, "_disassemble", side_effect=lambda *a: seen.append(real(*a)) or seen[-1]):
                report = bottleneck.measure_bottleneck([str(exe)], exe=exe, cwd=tmp, timeout_s=60)
            self.assertIn("main", seen[0][0].symbols)
            self.assertNotIn("unused_function", seen[0][0].symbols)
            if bottleneck._precise_branch_misses(perf, linux_perf.perf_capabilities(perf)["user_only"]) is None:
                self.assertTrue(any("no precise" in note for note in report["notes"]))
                return
            top = report["mispredict_sites"][0]
            self.assertTrue(top["source"].endswith(f"branchy.c:{line}"), top)
            self.assertGreater(top["share"], 0.8)
            with mock.patch.object(bottleneck, "_precise_branch_misses", return_value=None):
                report = bottleneck.measure_bottleneck([str(exe)], exe=exe, cwd=tmp, timeout_s=60)
            self.assertNotIn("mispredict_sites", report)
            self.assertTrue(any("no precise" in note for note in report["notes"]))
            with mock.patch.object(bottleneck, "_record", return_value=([], [])):
                report = bottleneck.measure_bottleneck([str(exe)], exe=exe, cwd=tmp, timeout_s=60)
            self.assertNotIn("code", report)
            self.assertTrue(any("only 0 samples" in note for note in report["notes"]))

    def test_size_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "big"
            exe.write_bytes(b"")
            os.truncate(exe, bottleneck._MAX_STRIPPED_BYTES + 1)
            with mock.patch.object(bottleneck, "_function_ranges", return_value=None):
                listing, problem = bottleneck._disassemble(exe, {1: 1})
            self.assertIsNone(listing)
            self.assertIn("without symbols", problem)
            with mock.patch.object(bottleneck, "_function_ranges",
                                   return_value=[(0, bottleneck._MAX_FUNCTION_BYTES + 1)]):
                listing, problem = bottleneck._disassemble(exe, {1: 1})
            self.assertEqual(listing.addresses, [])
            self.assertIn("over 1 MiB", problem)

    def test_too_short_to_judge(self):
        from cpu_xray.linux_perf import find_perf, perf_capabilities
        perf = find_perf()
        if perf is None or not perf_capabilities(perf)["hardware_cycles"]:
            self.skipTest("no hardware counters")
        report = bottleneck.measure_bottleneck(["true"], exe=Path(shutil.which("true")), timeout_s=20)
        self.assertFalse(report["available"])
        self.assertEqual(report["advice"], [])
        self.assertIn("too short", report["reason"])


class CallchainOptionTests(unittest.TestCase):
    def test_probe_reads_the_usage_text(self):
        from cpu_xray import linux_perf
        for usage, expected in (("  --user-callchains  x", True), ("  --call-graph x", False)):
            result = SimpleNamespace(returncode=0, stdout="", stderr=usage)
            linux_perf.perf_capabilities.cache_clear()
            self.addCleanup(linux_perf.perf_capabilities.cache_clear)
            with mock.patch.object(linux_perf.subprocess, "run", return_value=result):
                self.assertIs(linux_perf.perf_capabilities("fake-perf")["user_callchains"], expected)

    def test_option_is_used_only_when_supported(self):
        from cpu_xray import linux_perf
        for supported in (True, False):
            caps = {"event": "cycles:u", "user_only": True, "user_callchains": supported, "hardware_cycles": True}
            with mock.patch.object(linux_perf, "find_perf", return_value="perf"), \
                    mock.patch.object(linux_perf, "perf_capabilities", return_value=caps), \
                    mock.patch.object(linux_perf.subprocess, "Popen", side_effect=OSError("stop")) as popen:
                with self.assertRaises(OSError):
                    linux_perf.record_command(["true"], Path("x"))
            self.assertEqual("--user-callchains" in popen.call_args[0][0], supported)


def _abba(cycles, wall, resolution, passed=False):
    def interval(low, high):
        return {"lower": low, "upper": high, "ratio": (low * high) ** 0.5}
    return SimpleNamespace(hardware_gate={
        "cycles": interval(*cycles), "wall": interval(*wall), "aa_resolution": resolution, "passed": passed,
        "cycles_required": max(1.02, 1 + resolution), "wall_required": max(1.01, 1 + resolution)})


class SmallGainTests(unittest.TestCase):
    def _note(self, *args, **kwargs):
        return autopilot._small_gain_note(_abba(*args, **kwargs))

    def test_silent_cases(self):
        self.assertIsNone(self._note((0.99, 1.01), (0.99, 1.01), 0.01))
        self.assertIsNone(self._note((1.03, 1.05), (1.02, 1.1), 0.01, passed=True))
        self.assertIsNone(autopilot._small_gain_note(SimpleNamespace(hardware_gate={})))

    def test_inside_control_drift(self):
        self.assertIn("Not distinguishable from drift", self._note((1.005, 1.015), (1.0, 1.02), 0.03))

    def test_slower_wall_time(self):
        self.assertIn("slower wall time", self._note((1.03, 1.05), (0.95, 0.97), 0.01))

    def test_gain_too_small(self):
        note = self._note((1.007, 1.015), (0.99, 1.02), 0.005)
        self.assertIn("too small", note)
        self.assertIn("not an accepted speedup", note)

    def test_wide_interval_is_not_called_hopeless(self):
        note = self._note((1.011, 1.038), (1.0, 1.05), 0.01)
        self.assertIn("narrow it", note)
        self.assertNotIn("too small", note)

    def test_upper_bound_decides_hopeless(self):
        # The ratio is below the bar, but the interval still reaches above it.
        self.assertNotIn("too small", self._note((1.011, 1.028), (1.0, 1.05), 0.01))

    def test_only_wall_misses(self):
        self.assertIn("wall time does not", self._note((1.03, 1.035), (1.006, 1.039), 0.02))

    def test_uncertainty_verdict_reaches_the_note(self):
        abba = _abba((1.03, 1.035), (1.006, 1.039), 0.02)
        vars(abba).update(ok=True, verdict="UNCERTAINTY", pmu_ok=True, quiet_for_timing=True,
                          cycle_reduction_ratio=1.03, wall_speedup=1.02)
        self.assertIn("wall time does not", autopilot._diagnose_iteration(abba, "REJECTED_UNCERTAINTY")[0])


if __name__ == "__main__":
    unittest.main()
