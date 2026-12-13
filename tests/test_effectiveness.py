"""Tests for the effectiveness-plan changes (docs/EFFECTIVENESS_PLAN.md)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray import profiler
from cpu_xray.profiler import ExecSample, _cpu_time_evidence, describe_cpu_time_evidence


def _sample(task_ms: float) -> ExecSample:
    return ExecSample("x", 0, task_ms, 0, 0, 0.0, None, None, 1.0, task_clock_ms=task_ms)


def _pairs(ratios: list[float]) -> tuple[list[ExecSample], list[ExecSample]]:
    """Two baseline and two candidate samples per round with the given base/cand ratio."""
    base, cand = [], []
    for ratio in ratios:
        base.extend([_sample(100.0), _sample(100.0)])
        cand.extend([_sample(100.0 / ratio), _sample(100.0 / ratio)])
    return base, cand


class CpuTimeTaxonomyTests(unittest.TestCase):
    def test_resolved_small_slowdown_is_slower_not_noisy(self):
        # Mirrors the dogfood run: interval roughly [0.964, 0.988].
        base, cand = _pairs([0.972, 0.985, 0.99, 0.98, 0.975, 0.988, 0.982])
        result = _cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.02)
        self.assertLess(result["speedup_95pct_interval"]["upper"], 1.0)
        self.assertGreater(result["speedup_95pct_interval"]["upper"], 1 / 1.02)
        self.assertEqual(result["verdict"], "CPU_TIME_SLOWER")

    def test_resolved_small_gain(self):
        base, cand = _pairs([1.012, 1.03, 1.018, 1.025, 1.015, 1.028, 1.02])
        result = _cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.02)
        self.assertGreater(result["speedup_95pct_interval"]["lower"], 1.0)
        self.assertLess(result["speedup_95pct_interval"]["lower"], 1.02)
        self.assertEqual(result["verdict"], "CPU_TIME_SMALL_GAIN")

    def test_spanning_parity_stays_noisy(self):
        base, cand = _pairs([0.95, 1.05, 0.96, 1.04, 0.97, 1.06, 0.94])
        result = _cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.02)
        self.assertEqual(result["verdict"], "CPU_TIME_NOISY")

    def test_description_is_rounded_and_explains(self):
        base, cand = _pairs([0.972, 0.985, 0.99, 0.98, 0.975, 0.988, 0.982])
        evidence = _cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.02)
        evidence["aa_controls"] = {"before": {"resolution": 0.016}}
        line = describe_cpu_time_evidence(evidence)
        self.assertIn("95% interval [", line)
        self.assertIn("A/A resolution ±1.6%", line)
        self.assertIn("CPU_TIME_SLOWER", line)
        self.assertIn("resolved slower", line)
        self.assertNotRegex(line, r"\d\.\d{6,}")
        self.assertIsNone(describe_cpu_time_evidence({"available": False}))


@unittest.skipUnless(platform.system() in ("Linux", "Darwin") and (shutil.which("clang") or shutil.which("cc")),
                     "native runner needs a C compiler")
class RunnerStdinTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cpu-xray-stdin-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_stdin_redirect_and_rusage(self):
        data = self.tmp / "in.txt"
        data.write_text("one two three\n")
        out = self.tmp / "out.txt"
        sample = profiler.exec_with_counters(["wc", "-w"], stdout_path=out, stdin_path=data)
        self.assertEqual(sample.exit_code, 0)
        self.assertTrue(sample.stdin_redirected)
        self.assertEqual(out.read_text().strip(), "3")
        self.assertIsInstance(sample.minor_faults, int)
        self.assertIsInstance(sample.voluntary_ctx_switches, int)

    def test_default_stdin_is_empty(self):
        out = self.tmp / "out.txt"
        sample = profiler.exec_with_counters(["wc", "-c"], stdout_path=out)
        self.assertEqual(sample.exit_code, 0)
        self.assertFalse(sample.stdin_redirected)
        self.assertEqual(out.read_text().strip(), "0")

    def test_rejects_symlink_and_directory(self):
        data = self.tmp / "in.txt"
        data.write_text("x")
        link = self.tmp / "link.txt"
        os.symlink(data, link)
        for bad in (link, self.tmp, self.tmp / "missing"):
            sample = profiler.exec_with_counters(["true"], stdin_path=bad)
            self.assertNotEqual(sample.exit_code, 0, bad)
            self.assertIn("invalid_stdin", sample.error or "")



CALLGRIND_SAMPLE = """# callgrind format
version: 1
positions: line
events: Ir
summary: 1000

fl={src}
fn=main
10 40
cfl={src}
cfn=upcase
calls=3 7
20 700
cfi=???
cfn=0x109100
calls=1 0
21 10
fn=upcase
8 100
cob=???
cfi=???
cfn=0x1090b0
calls=6000 0
9 600
fi=/usr/include/ctype.h
50 5

fl=sort.c
fn=count_distinct
30 50
cfl=???
cfn=qsort
calls=1 0
31 150

fl=elf/dl-lookup.c
fn=do_lookup_x
1 45
"""


class CallgrindAttributionTests(unittest.TestCase):
    def test_library_calls_are_charged_to_the_project_caller(self):
        from cpu_xray.cachegrind import attribute_to_project, parse_callgrind_output

        total, functions = parse_callgrind_output(CALLGRIND_SAMPLE.format(src="/p/prog.c"))
        self.assertEqual(total, 1000)
        rows = {r["function"]: r for r in attribute_to_project(total, functions,
                                                                  lambda f: f in ("/p/prog.c", "sort.c"))}
        self.assertEqual(set(rows), {"main", "upcase", "count_distinct"})
        self.assertEqual(rows["upcase"]["self_ir"], 105)
        self.assertEqual(rows["upcase"]["attributed_ir"], 705)
        self.assertEqual(rows["upcase"]["hot_line"], 9)
        # main's call into upcase (project) is not added, its call into a PLT stub is.
        self.assertEqual(rows["main"]["attributed_ir"], 50)
        self.assertEqual(rows["main"]["inclusive_ir"], 750)
        self.assertEqual(rows["main"]["hot_line"], 10)
        self.assertEqual(rows["count_distinct"]["attributed_ir"], 200)

    def test_compressed_names(self):
        from cpu_xray.cachegrind import parse_callgrind_output

        text = "events: Ir\nfl=(1) /p/a.c\nfn=(1) f\n3 10\ncfl=(1)\ncfn=(2) g\ncalls=1 5\n3 20\nfn=(2)\n5 20\n"
        _, functions = parse_callgrind_output(text)
        self.assertEqual(functions[("f", "/p/a.c")].calls, {("g", "/p/a.c"): 20})
        self.assertEqual(functions[("g", "/p/a.c")].self_ir, 20)

    def test_hunt_fallback_ranks_project_functions(self):
        from unittest.mock import patch
        from cpu_xray import autopilot

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "prog.c"
            src.write_text("int main(void){return 0;}\n")
            text = CALLGRIND_SAMPLE.format(src=src)
            with patch("cpu_xray.cachegrind.find_valgrind", return_value="/usr/bin/valgrind"), \
                    patch("cpu_xray.cachegrind.callgrind_command", return_value=([text], "", 0)):
                entries, warnings = autopilot._cachegrind_hotspots(
                    ["x"], cwd=Path(td), exe_path=Path(td) / "x", native_wall_ms=10.0, clean_outputs=[])
        self.assertEqual([e.bare_name for e in entries], ["upcase", "main"])
        self.assertEqual(entries[0].exclusive_pct, 70.5)
        self.assertIsNone(entries[0].amdahl_speedup_if_2_0x)
        self.assertTrue(entries[0].source_location.endswith("prog.c:9"))
        self.assertTrue(any(w.startswith("HOTSPOTS_FROM_INSTRUCTION_COUNTS") for w in warnings))

    def test_missing_valgrind_is_silent(self):
        from unittest.mock import patch
        from cpu_xray import autopilot

        with patch("cpu_xray.cachegrind.find_valgrind", return_value=None):
            self.assertEqual(autopilot._cachegrind_hotspots(
                ["x"], cwd=Path("."), exe_path=Path("x"), native_wall_ms=1.0, clean_outputs=[]), ([], []))

    def test_callbacks_are_not_charged_to_the_wrapper(self):
        from cpu_xray.cachegrind import attribute_to_project, parse_callgrind_output

        text = ("events: Ir\nob=/p/prog\nfl=/p/prog.c\nfn=main\n1 5\ncfn=sort_all\ncalls=1 0\n2 1010\n"
                "fn=sort_all\n10 10\ncob=/lib/libc.so.6\ncfl=???\ncfn=qsort\ncalls=1 0\n11 1000\n"
                "fn=cmp\n20 940\n"
                "ob=/lib/libc.so.6\nfl=???\nfn=qsort\n0 60\ncob=/p/prog\ncfl=/p/prog.c\ncfn=cmp\n"
                "calls=900 0\n0 940\n")
        total, functions = parse_callgrind_output(text)
        rows = attribute_to_project(total, functions, lambda f: f == "/p/prog.c")
        self.assertEqual([r["function"] for r in rows][:2], ["cmp", "sort_all"])
        by_name = {r["function"]: r for r in rows}
        self.assertEqual(by_name["sort_all"]["attributed_ir"], 70)  # own 10 + qsort's own 60
        self.assertNotIn("qsort", by_name)

    def test_header_first_function_is_project_code_with_an_own_file_hot_line(self):
        from cpu_xray.cachegrind import attribute_to_project, parse_callgrind_output

        # Rust/C++: the function's first instruction comes from an inlined header, its loop from main.rs.
        text = ("events: Ir\nfl=/rustc/lib/core/src/cmp.rs\nfn=prog::hot\n5 10\nfi=/p/src/main.rs\n"
                "7 100\nfi=/rustc/lib/core/src/iter.rs\n90 500\nfi=/p/src/main.rs\n8 50\n"
                "fl=/rustc/lib/core/src/cmp.rs\nfn=core::cmp::max\n5 30\n")
        total, functions = parse_callgrind_output(text)
        rows = attribute_to_project(total, functions, lambda f: f.startswith("/p/"))
        self.assertEqual([r["function"] for r in rows], ["prog::hot"])
        self.assertEqual(rows[0]["file"], "/p/src/main.rs")
        # The inlined iterator cost (500) is charged to the main.rs line before it.
        self.assertEqual(rows[0]["hot_line"], 7)

    def test_callee_without_cfl_is_in_the_current_inline_file(self):
        from cpu_xray.cachegrind import parse_callgrind_output

        text = "events: Ir\nfl=/p/a.cc\nfn=f\n1 1\nfi=/usr/include/c++/bits/stl_algo.h\ncfn=g\ncalls=1 0\n9 5\n"
        _, functions = parse_callgrind_output(text)
        self.assertEqual(functions[("f", "/p/a.cc")].calls, {("g", "/usr/include/c++/bits/stl_algo.h"): 5})

    def test_std_names_inside_the_binary_are_library_code(self):
        from cpu_xray.cachegrind import classify_functions, parse_callgrind_output

        text = ("events: Ir\nob=/p/prog\nfl=/p/a.cc\nfn=main\n1 1\n"
                "fn=std::vector<int>::push_back\n2 5\nfn=work(int)\n3 9\n"
                "ob=/lib/libm.so.6\nfl=/p/a.cc\nfn=helper\n4 2\n")
        _, functions = parse_callgrind_output(text)
        project = {key[0]: value for key, value in classify_functions(functions, lambda f: f == "/p/a.cc").items()}
        self.assertEqual(project, {"main": True, "std::vector<int>::push_back": False, "work(int)": True,
                                   "helper": False})

    def test_recursion_levels_and_clones_merge_into_one_row(self):
        from unittest.mock import patch
        from cpu_xray import autopilot

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "prog.c"
            src.write_text("int main(void){return 0;}\n")
            text = (f"events: Ir\nfl={src}\nfn=main\n1 10\ncfn=walk\ncalls=1 0\n2 400\n"
                    f"fn=walk\n5 100\ncfn=walk'2\ncalls=1 0\n6 300\nfn=walk'2\n5 200\ncfi=???\ncfn=strlen\n"
                    f"calls=1 0\n7 100\nfn=walk.constprop.0\n5 50\n")
            with patch("cpu_xray.cachegrind.find_valgrind", return_value="/usr/bin/valgrind"), \
                    patch("cpu_xray.cachegrind.callgrind_command", return_value=([text, text], "", 0)):
                entries, warnings = autopilot._cachegrind_hotspots(
                    ["x"], cwd=Path(td), exe_path=Path(td) / "x", native_wall_ms=10.0, clean_outputs=[])
        self.assertEqual([e.bare_name for e in entries], ["walk", "main"])
        # Two processes x (100 + 200 + 100 strlen + 50 clone).
        self.assertEqual(entries[0].exclusive_weight, 900.0)
        self.assertTrue(any(w.startswith("MULTIPLE_PROCESSES(2)") for w in warnings))

    def test_clang_comp_dir_double_slash_and_relative_paths_resolve(self):
        from unittest.mock import patch
        from cpu_xray import autopilot

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src").mkdir()
            src = root / "src" / "prog.c"
            src.write_text("int main(void){return 0;}\n")
            other = root / "src" / "util.c"
            other.write_text("\n")
            text = (f"events: Ir\nfl=/build/dir//{str(src).lstrip('/')}\nfn=main\n3 40\n"
                    f"fl=../src/util.c\nfn=util\n2 60\n")
            with patch("cpu_xray.cachegrind.find_valgrind", return_value="/usr/bin/valgrind"), \
                    patch("cpu_xray.cachegrind.callgrind_command", return_value=([text], "", 0)):
                entries, _ = autopilot._cachegrind_hotspots(
                    ["x"], cwd=root, exe_path=root / "x", native_wall_ms=10.0, clean_outputs=[])
        self.assertEqual([(e.bare_name, Path(e.source_location.rsplit(":", 1)[0]).name) for e in entries],
                         [("util", "util.c"), ("main", "prog.c")])

    @unittest.skipUnless(shutil.which("valgrind") and shutil.which("cc"), "needs valgrind and a C compiler")
    def test_real_callgrind_finds_strlen_loop(self):
        from cpu_xray import autopilot

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "prog.c"
            src.write_text(
                "#include <string.h>\n#include <stdio.h>\n"
                "__attribute__((noinline)) static void up(char *s) {\n"
                "    for (size_t i = 0; i < strlen(s); i++) s[i] = (char)(s[i] & ~32);\n}\n"
                "int main(void) { static char b[3001]; memset(b, 'a', 3000); up(b); puts(b + 2990); return 0; }\n")
            subprocess.run(["cc", "-O2", "-g", "-o", str(root / "prog"), str(src)], check=True)
            entries, _ = autopilot._cachegrind_hotspots(
                [str(root / "prog")], cwd=root, exe_path=root / "prog", native_wall_ms=5.0, clean_outputs=[])
        self.assertEqual(entries[0].bare_name, "up")
        self.assertGreater(entries[0].exclusive_pct, 50.0)
        self.assertTrue(entries[0].source_location.endswith("prog.c:4"))


class StudentTTests(unittest.TestCase):
    def test_quantiles_match_tables(self):
        from cpu_xray.stats import t_ppf

        for df, expected in ((1, 12.7062047), (4, 2.7764451), (9, 2.2621572), (30, 2.0422725)):
            self.assertAlmostEqual(t_ppf(0.975, df), expected, places=6)

    def test_t_interval_wider_than_bootstrap_at_five_rounds(self):
        import math
        from cpu_xray.stats import t_interval_on_logs

        logs = [math.log(v) for v in (1.01, 1.03, 0.99, 1.04, 1.02)]
        t = t_interval_on_logs(logs, 0.95)
        base, cand = _pairs([1.01, 1.03, 0.99, 1.04, 1.02])
        boot = _cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.02)["speedup_95pct_interval"]
        self.assertLess(t["lower"], boot["lower"])
        self.assertGreater(t["upper"], boot["upper"])


def _abba(round_ratios, *, wall_ratios=None, pmu=False, steal=0.0, controls=True, aa_res=0.01, control_rounds=6):
    """Build an ABBAResult whose samples follow ABBA/BAAB order with given per-round base/cand ratios."""
    samples = []
    wall_ratios = wall_ratios or round_ratios
    for r, (ratio, wall) in enumerate(zip(round_ratios, wall_ratios)):
        b = dict(task=100.0, wall=100.0)
        c = dict(task=100.0 / ratio, wall=100.0 / wall)
        order = ("b", "c", "c", "b") if r % 2 == 0 else ("c", "b", "b", "c")
        for kind in order:
            v = b if kind == "b" else c
            samples.append(ExecSample("base" if kind == "b" else "cand", 0, v["wall"], 1000 if pmu else 0,
                                      1000 if pmu else 0, 1.0, None, None, 1.0, pmu_ok=pmu,
                                      task_clock_ms=v["task"]))
    result = profiler.ABBAResult(
        ok=True, rounds=len(round_ratios), baseline_label="base", candidate_label="cand",
        baseline_median_ms=100.0, candidate_median_ms=100.0, wall_speedup=1.0, cycle_reduction_ratio=0.0,
        instruction_ratio_cand_over_base=0.0, baseline_ipc=0.0, candidate_ipc=0.0, min_pcore_share=None,
        noise_cv_pct=1.0, verdict="HARDWARE_EVIDENCE_UNAVAILABLE", samples=samples, pmu_ok=pmu,
        quiet_for_timing=True, fixed_work=True, host_steal_fraction=steal,
    )
    control = {"t_resolution": aa_res, "pmu_seen": False, "host_steal_fraction": steal,
               "t_interval": {"rounds": control_rounds}}
    result.cpu_time_evidence = {"available": True,
                                "aa_controls": {"before": dict(control), "after": dict(control)} if controls else {}}
    return result


class CpuTimeTierGateTests(unittest.TestCase):
    def test_clear_gain_passes(self):
        gate = profiler.cpu_time_tier_gate(_abba([1.2, 1.21, 1.19, 1.2, 1.22, 1.2]), hunt_saw_pmu=False)
        self.assertTrue(gate["passed"], gate["reasons"])

    def test_wall_co_gate_blocks_cpu_only_gain(self):
        # Sleeping instead of spinning: less CPU time, but slower in wall time.
        gate = profiler.cpu_time_tier_gate(
            _abba([1.5] * 6, wall_ratios=[0.8, 0.81, 0.79, 0.8, 0.8, 0.82]), hunt_saw_pmu=False)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("wall-time co-gate" in r for r in gate["reasons"]))

    def test_aa_resolution_raises_the_bar(self):
        gate = profiler.cpu_time_tier_gate(_abba([1.04, 1.05, 1.045, 1.05, 1.04, 1.045], aa_res=0.08),
                                           hunt_saw_pmu=False)
        self.assertFalse(gate["passed"])
        self.assertAlmostEqual(gate["required_lower_bound"], 1.08)

    def test_ineligible_with_pmu_missing_controls_few_rounds_or_steal(self):
        cases = {
            "hardware counters": dict(round_ratios=[1.3] * 6, pmu=True),
            "A/A controls": dict(round_ratios=[1.3] * 6, controls=False),
            "rounds": dict(round_ratios=[1.3] * 5),
            "steal": dict(round_ratios=[1.3] * 6, steal=0.12),
            "needs at least 6 rounds": dict(round_ratios=[1.3] * 6, control_rounds=3),
        }
        for needle, kwargs in cases.items():
            gate = profiler.cpu_time_tier_gate(_abba(**kwargs), hunt_saw_pmu=False)
            self.assertFalse(gate["passed"], needle)
            self.assertTrue(any(needle in r for r in gate["reasons"]), (needle, gate["reasons"]))
        self.assertFalse(profiler.cpu_time_tier_gate(_abba([1.3] * 6), hunt_saw_pmu=True)["passed"])

    def test_sequential_look_uses_the_steal_scaled_bar(self):
        base, cand = _pairs([1.06] * 6)
        samples = base + cand
        clean = profiler._sequential_decision(base, cand, samples, confidence=0.95, threshold=1.02, steal=0.01)
        noisy = profiler._sequential_decision(base, cand, samples, confidence=0.95, threshold=1.02, steal=0.05)
        self.assertAlmostEqual(clean["primary_bar"], 1.02)
        self.assertAlmostEqual(noisy["primary_bar"], 1.02 * 1.06)
        self.assertNotEqual(noisy["decision"], "gain")

    def test_moderate_steal_raises_the_bar_instead_of_vetoing(self):
        # 30x on a host with 2.1% steal: the bar rises negligibly and the gain passes.
        self.assertTrue(profiler.cpu_time_tier_gate(_abba([30.0] * 6, steal=0.021), hunt_saw_pmu=False)["passed"])
        clean = profiler.cpu_time_tier_gate(_abba([1.06] * 6, steal=0.01), hunt_saw_pmu=False)
        self.assertTrue(clean["passed"], clean["reasons"])
        self.assertAlmostEqual(clean["required_lower_bound"], 1.02)
        noisy = profiler.cpu_time_tier_gate(_abba([1.06] * 6, steal=0.05), hunt_saw_pmu=False)
        self.assertFalse(noisy["passed"])
        self.assertAlmostEqual(noisy["required_lower_bound"], 1.02 * 1.06)
        self.assertIn("raised the bar", profiler.describe_cpu_time_gate(noisy))
        def held(ratio, steal):
            return profiler.cpu_time_nonregression_gate(_abba([ratio] * 6, steal=steal), hunt_saw_pmu=False,
                                                        min_ratio=0.98)
        self.assertTrue(held(0.99, 0.01)["passed"])
        self.assertFalse(held(0.99, 0.05)["passed"])  # floor 0.98 * 1.06, capped at 1.0
        self.assertTrue(held(1.0, 0.09)["passed"])
        self.assertAlmostEqual(held(1.0, 0.09)["min_ratio"], 1.0)
        self.assertEqual(profiler.steal_bar_factor(0.02), 1.0)
        self.assertEqual(profiler.steal_bar_factor(None), 1.0)

    def test_sequential_requires_corrected_gain(self):
        result = _abba([1.3] * 6)
        result.sequential = {"enabled": True, "decision": "no_gain", "per_look_confidence": 0.99}
        gate = profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["confidence"], 0.99)

    def test_nonregression_gate(self):
        ok = profiler.cpu_time_nonregression_gate(_abba([1.0, 1.01, 0.995, 1.0, 1.005, 1.0]),
                                                  hunt_saw_pmu=False, min_ratio=0.98)
        self.assertTrue(ok["passed"], ok["reasons"])
        bad = profiler.cpu_time_nonregression_gate(_abba([0.96, 0.97, 0.965, 0.96, 0.97, 0.965]),
                                                   hunt_saw_pmu=False, min_ratio=0.98)
        self.assertFalse(bad["passed"])


class SequentialTests(unittest.TestCase):
    def test_schedule_uses_even_round_counts(self):
        self.assertEqual(profiler.sequential_look_schedule(5, 40), [6, 10, 16, 24, 36, 40])
        self.assertEqual(profiler.sequential_look_schedule(6, 7), [6])
        for look in profiler.sequential_look_schedule(5, 41):
            self.assertEqual(look % 2, 0)

    def test_decision_uses_gate_metrics(self):
        def run(ratios, wall=None):
            result = _abba(ratios, wall_ratios=wall)
            base = [s for s in result.samples if s.label == "base"]
            cand = [s for s in result.samples if s.label == "cand"]
            return profiler._sequential_decision(base, cand, result.samples, confidence=0.99, threshold=1.02)
        self.assertEqual(run([1.3, 1.31, 1.29, 1.3, 1.3, 1.31])["decision"], "gain")
        self.assertEqual(run([0.9, 0.91, 0.9, 0.89, 0.9, 0.9])["decision"], "no_gain")
        # CPU time clearly better but wall time clearly worse: acceptance impossible.
        self.assertEqual(run([1.3] * 6, wall=[0.8, 0.81, 0.8, 0.79, 0.8, 0.8])["decision"], "no_gain")
        self.assertEqual(run([0.9, 1.2, 0.95, 1.15, 1.0, 1.1])["decision"], "continue")

    def test_decision_matches_the_gate_bar(self):
        result = _abba([1.04, 1.045, 1.05, 1.04, 1.045, 1.05], wall_ratios=[1.005] * 6)
        base = [x for x in result.samples if x.label == "base"]
        cand = [x for x in result.samples if x.label == "cand"]
        decide = profiler._sequential_decision
        # Wall barely faster: the co-gate's 1.01 point estimate is not met, so no early "gain".
        self.assertNotEqual(decide(base, cand, result.samples, confidence=0.99, threshold=1.02)["decision"], "gain")
        result = _abba([1.04, 1.045, 1.05, 1.04, 1.045, 1.05])
        base = [x for x in result.samples if x.label == "base"]
        cand = [x for x in result.samples if x.label == "cand"]
        self.assertEqual(decide(base, cand, result.samples, confidence=0.99, threshold=1.02)["decision"], "gain")
        raised = decide(base, cand, result.samples, confidence=0.99, threshold=1.02, aa_resolution=0.08)
        self.assertEqual(raised["primary_bar"], 1.08)
        self.assertEqual(raised["decision"], "no_gain")

    def test_schedule_never_exceeds_the_cap(self):
        self.assertEqual(profiler.sequential_look_schedule(5, 5), [5])
        self.assertEqual(profiler.sequential_look_schedule(7, 7), [7])
        for lo in range(2, 12):
            for hi in range(lo, 30):
                self.assertLessEqual(max(profiler.sequential_look_schedule(lo, hi)), hi)

    def test_steal_ignores_idle_time(self):
        from unittest.mock import mock_open, patch

        line = "cpu  100 0 50 10000 20 0 0 30 0 0\n"
        with patch("builtins.open", mock_open(read_data=line)):
            self.assertEqual(profiler.read_proc_stat_steal(), (30, 180))

    def test_uncertainty_gate_refuses_without_sequential_gain(self):
        result = _abba([1.3] * 6, pmu=True)
        result.sequential = {"enabled": True, "decision": "undecided"}
        self.assertFalse(profiler.uncertainty_supports_gain(result))


class ExecBatchTests(unittest.TestCase):
    def test_aggregation_rules(self):
        from unittest.mock import patch

        members = [
            ExecSample("x", 0, 10.0, 100, 200, 2.0, 1.0, 1.0, 5.0, pmu_ok=True, residency_known=True,
                       task_clock_ms=9.0, minor_faults=3),
            ExecSample("x", 0, 20.0, 300, 300, 1.0, 0.5, 2.0, 7.0, pmu_ok=True, residency_known=True,
                       task_clock_ms=19.0, minor_faults=4),
        ]
        with patch.object(profiler, "exec_with_counters", side_effect=members):
            sample = profiler.exec_batch(["x"], 2, label="x")
        self.assertEqual(sample.wall_ms, 30.0)
        self.assertEqual(sample.cycles, 400)
        self.assertEqual(sample.peak_rss_mb, 7.0)
        self.assertAlmostEqual(sample.pcore_cycle_share, (1.0 * 100 + 0.5 * 300) / 400)
        self.assertEqual(sample.task_clock_ms, 28.0)
        self.assertEqual(sample.minor_faults, 7)
        self.assertEqual(sample.batch, 2)

    def test_failing_member_fails_sample(self):
        from unittest.mock import patch

        good = ExecSample("x", 0, 10.0, 0, 0, 0.0, None, None, 1.0)
        bad = ExecSample("x", 3, 10.0, 0, 0, 0.0, None, None, 1.0)
        with patch.object(profiler, "exec_with_counters", side_effect=[good, bad]):
            sample = profiler.exec_batch(["x"], 3, label="x")
        self.assertEqual(sample.exit_code, 3)
        self.assertIn("batch member 2/3", sample.error)


class SessionMigrationTests(unittest.TestCase):
    def test_auto_batch(self):
        from cpu_xray.autopilot import _auto_batch

        self.assertEqual(_auto_batch(500.0), 1)
        self.assertEqual(_auto_batch(10.0), 30)
        self.assertEqual(_auto_batch(0.01), 1000)

    def test_freeze_stdin_copies_read_only_and_detects_change(self):
        from cpu_xray.autopilot import _freeze_stdin, _session_stdin

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "baseline").mkdir()
            source = root / "input.txt"
            source.write_text("hello\n")
            record = _freeze_stdin(source, root / "baseline")
            source.write_text("changed\n")
            session = {"stdin": record}
            self.assertEqual(Path(_session_stdin(session, root)).read_text(), "hello\n")
            frozen = Path(record["path"])
            self.assertEqual(frozen.stat().st_mode & 0o777, 0o444)
            os.chmod(frozen, 0o644)
            frozen.write_text("tampered\n")
            with self.assertRaises(ValueError):
                _session_stdin(session, root)
            link = root / "link.txt"
            os.symlink(source, link)
            (root / "b2").mkdir()
            with self.assertRaises(OSError):
                _freeze_stdin(link, root / "b2")



class IterationSimulationTests(unittest.TestCase):
    def _report(self, ir):
        from cpu_xray.cachegrind import SimulationReport, SimulationRow

        return SimulationReport(available=True, command=["x"], totals={"Ir": ir, "Bc": ir // 10},
                                functions=[SimulationRow("hot", "/src/proj/hot.c", None, {"Ir": ir})])

    def test_cache_key_reuses_identical_runs_only(self):
        from unittest.mock import patch
        from cpu_xray import autopilot

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = root / "tool"
            exe.write_bytes(b"v1")
            calls = []

            def fake(argv, **kwargs):
                calls.append(list(argv))
                return self._report(1000)

            common = dict(sdir=root, cwd=root, stdin_path=None, stdin_sha=None, clean_outputs=[],
                          timeout_s=60, valgrind="valgrind")
            with patch("cpu_xray.cachegrind.simulate_command", side_effect=fake), \
                    patch.object(autopilot, "_valgrind_version", return_value="valgrind-3.22.0"):
                first, cached1 = autopilot._cached_simulation([str(exe), "a"], **common)
                second, cached2 = autopilot._cached_simulation([str(exe), "a"], **common)
                _, cached3 = autopilot._cached_simulation([str(exe), "b"], **common)
                exe.write_bytes(b"v2")
                _, cached4 = autopilot._cached_simulation([str(exe), "a"], **common)
                _, cached5 = autopilot._cached_simulation([str(exe), "a"], **{**common, "stdin_sha": "abc"})
            self.assertEqual((cached1, cached2, cached3, cached4, cached5), (False, True, False, False, False))
            self.assertEqual(len(calls), 4)
            self.assertEqual(second.totals, first.totals)
            self.assertEqual(second.functions[0].function, "hot")

    def test_auto_skips_with_pmu_or_long_runs_and_never_is_silent(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from cpu_xray import autopilot

        session = {"baseline": {"wall_ms": 10.0}}
        kwargs = dict(session=session, sdir=Path("."), compare_argv=["a"], cand_argv=["b"], cwd=Path("."),
                      stdin_path=None, clean_outputs=[], batch=1)
        pmu = SimpleNamespace(ok=True, pmu_ok=True, candidate_median_ms=10.0)
        slow = SimpleNamespace(ok=True, pmu_ok=False, candidate_median_ms=5000.0)
        with patch("cpu_xray.cachegrind.find_valgrind", return_value="/usr/bin/valgrind"):
            self.assertIsNone(autopilot._iteration_simulation("never", abba=pmu, **kwargs))
            self.assertIn("hardware counters", autopilot._iteration_simulation("auto", abba=pmu, **kwargs)["skipped_reason"])
            self.assertIn("--simulate always", autopilot._iteration_simulation("auto", abba=slow, **kwargs)["skipped_reason"])
        with patch("cpu_xray.cachegrind.find_valgrind", return_value=None):
            self.assertIsNone(autopilot._iteration_simulation("auto", abba=slow, **kwargs))
            self.assertFalse(autopilot._iteration_simulation("always", abba=slow, **kwargs)["ran"])

    def test_brief_lines(self):
        from cpu_xray.autopilot import _render_simulation_lines
        from cpu_xray.cachegrind import compare_simulations

        comparison = compare_simulations(self._report(1000), self._report(800))
        text = "\n".join(_render_simulation_lines({"ran": True, "comparison": comparison, "note": "diag"}, "baseline"))
        self.assertIn("instructions `0.8000x`", text)
        self.assertIn("| `hot` | `proj/hot.c` | -200 |", text)
        self.assertEqual(_render_simulation_lines(None, "baseline"), [])



class SimulateProcessTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("valgrind") and shutil.which("sh"), "needs valgrind")
    def test_child_processes_are_combined_and_binary_stdout_is_ignored(self):
        from cpu_xray.cachegrind import simulate_command

        report = simulate_command(["sh", "-c", "head -c 4096 /dev/urandom; cat /dev/null"], cache_sim=False,
                                  branch_sim=False, timeout_s=300)
        self.assertTrue(report.available, report.unavailable_reason)
        self.assertTrue(any("processes" in w for w in report.warnings), report.warnings)
        self.assertGreater(report.totals["Ir"], 0)


class ResourceCheckTests(unittest.TestCase):
    def test_waiting_and_rss_growth_are_flagged(self):
        from cpu_xray.autopilot import _resource_checks

        result = _abba([1.0] * 6)
        self.assertEqual(_resource_checks(result)["notes"], [])
        for sample in result.samples:
            if sample.label == "cand":
                sample.task_clock_ms = sample.wall_ms * 0.4
                sample.peak_rss_mb = 1.5
        checks = _resource_checks(result)
        self.assertEqual(checks["candidate_cpu_wall_ratio"], 0.4)
        self.assertEqual(checks["rss_ratio"], 1.5)
        self.assertEqual(len(checks["notes"]), 2)
        self.assertIsNone(_resource_checks(None))

    def test_launch_overhead_on_short_runs_is_not_waiting(self):
        from cpu_xray.autopilot import _resource_checks

        result = _abba([1.0] * 6)
        for sample in result.samples:
            sample.wall_ms, sample.task_clock_ms = 4.0, 1.0  # ratio 0.25 but only 3 ms off CPU per run
        checks = _resource_checks(result)
        self.assertEqual(checks["candidate_cpu_wall_ratio"], 0.25)
        self.assertEqual(checks["notes"], [])



class GateReportingTests(unittest.TestCase):
    def test_dossier_and_brief_show_the_gated_interval(self):
        from cpu_xray.autopilot import _render_turn2_brief
        from cpu_xray.pr_dossier import _cpu_time_gate_lines

        result = _abba([1.2, 1.21, 1.19, 1.2, 1.22, 1.2])
        gate = profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)
        lines = _cpu_time_gate_lines("primary", gate)
        self.assertIn("PASSED (Student-t, 95% intervals)", lines[0])
        self.assertIn("required lower bound 1.02", lines[0])
        self.assertEqual(_cpu_time_gate_lines("primary", None), [])
        row = {"iter": 1, "verdict": "ACCEPTED_CPU_TIME", "hypothesis": "h", "compared_against": "baseline",
               "incumbent_iteration_before": 0, "changed_files": [], "build_ok": True, "build_ms": 1.0,
               "parity_ok": True, "abba": {"ok": True, "pmu_ok": False, "verdict": "HARDWARE_EVIDENCE_UNAVAILABLE",
                                           "cpu_time_evidence": result.cpu_time_evidence},
               "cpu_time_gate": gate}
        brief = _render_turn2_brief({}, row, [dict(row, cpu_time_speedup=1.2)])
        self.assertIn("CPU-time gate vs `baseline`", brief)
        self.assertIn("1.2033x [1.193, 1.214] t", brief)


if __name__ == "__main__":
    unittest.main()


class FieldTrialFixTests(unittest.TestCase):
    def test_simd_target_names_an_extension_with_the_profile_width(self):
        from cpu_xray.cost_model import simd_target
        from cpu_xray.cpu_profiles import CPU_PROFILES
        self.assertEqual(simd_target(CPU_PROFILES["intel_emeraldrapids"]), "AVX512F")
        self.assertEqual(simd_target(CPU_PROFILES["intel_kabylake"]), "AVX2")
        self.assertEqual(simd_target(CPU_PROFILES["amd_zen3"]), "AVX2")
        self.assertEqual(simd_target(CPU_PROFILES["m1"]), "NEON")

    @unittest.skipUnless(shutil.which("clang") or shutil.which("cc"), "needs a C compiler for chunk extraction")
    def test_brief_names_the_inlined_function_that_holds_the_hot_line(self):
        from cpu_xray.autopilot import _extract_target_brief
        from cpu_xray.hotspot import HotspotEntry
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sorter.c"
            src.write_text(
                "static int inner(int *a, int n) {\n"
                "  int s = 0;\n"
                "  for (int i = 0; i < n; i++) s += a[i];\n"
                "  return s;\n"
                "}\n"
                "int outer(int *a, int n) {\n"
                "  return inner(a, n) + 1;\n"
                "}\n")
            exe = Path(td) / "sorter"
            exe.write_bytes(b"")
            hot = HotspotEntry(1, "outer", "outer", "outer", str(exe), 90.0, 90.0, 9, 9, "main",
                               source_location=f"{src}:3")
            target = _extract_target_brief([hot], Path(td), exe, None, 1)
        self.assertTrue(target["available"])
        self.assertEqual(target.get("source_function"), "inner")
        self.assertTrue(any("inlined into `outer`" in note for note in target["notes"]), target["notes"])

    @unittest.skipUnless(shutil.which("clang") or shutil.which("cc"), "needs a C compiler for chunk extraction")
    def test_brief_adds_no_inlining_note_when_the_hot_line_is_in_the_profiled_function(self):
        from cpu_xray.autopilot import _extract_target_brief
        from cpu_xray.hotspot import HotspotEntry
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sorter.c"
            src.write_text("int outer(int *a, int n) {\n  int s = 0;\n  for (int i = 0; i < n; i++) s += a[i];\n"
                           "  return s;\n}\n")
            exe = Path(td) / "sorter"
            exe.write_bytes(b"")
            hot = HotspotEntry(1, "outer", "outer", "outer", str(exe), 90.0, 90.0, 9, 9, "main",
                               source_location=f"{src}:3")
            target = _extract_target_brief([hot], Path(td), exe, None, 1)
        self.assertNotIn("source_function", target)
        self.assertFalse(any("inlined into" in note for note in target["notes"]), target["notes"])

    def test_source_lookup_skips_patch_backups(self):
        from cpu_xray.autopilot import _resolve_hotspot_file
        from cpu_xray.hotspot import HotspotEntry
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "src").mkdir()
            (repo / ".pc" / "fix.patch" / "src").mkdir(parents=True)
            (repo / "src" / "sort.c").write_text("int compare(void) { return 0; }\n")
            (repo / ".pc" / "fix.patch" / "src" / "sort.c").write_text("int compare(void) { return 1; }\n")
            hot = HotspotEntry(1, "compare", "compare", "compare", "sort", 60.0, 60.0, 6, 6, "mergelines",
                               source_location="sort.c:1")
            path, line = _resolve_hotspot_file(hot, repo)
        self.assertEqual(path, (repo / "src" / "sort.c").resolve())
        self.assertEqual(line, 1)

    def test_brief_lists_library_code_charged_to_the_target(self):
        from cpu_xray.autopilot import _extract_target_brief
        from cpu_xray.hotspot import HotspotEntry
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sort.c"
            src.write_text('#include "missing_config.h"\nint compare(const char *a, const char *b) {\n'
                           "  return a[0] - b[0];\n}\n")
            exe = Path(td) / "sort"
            exe.write_bytes(b"")
            hot = HotspotEntry(1, "compare", "compare", "compare", str(exe), 62.0, 62.0, 6, 6, "mergelines",
                               source_location=f"{src}:3",
                               inlined_library_helpers=[{"function": "__memcmp_evex_movbe", "exclusive_pct": 52.0}])
            target = _extract_target_brief([hot], Path(td), exe, None, 1)
        self.assertEqual(target["library_helpers"][0]["function"], "__memcmp_evex_movbe")
        if shutil.which("clang"):  # the extractor preprocesses with clang; without it the error differs
            self.assertTrue(any("bear -- make" in note for note in target["notes"]), target["notes"])

    def test_gcc_compile_database_uses_clang_for_ir(self):
        import json
        from cpu_xray.ir_asm_analyzer import compile_source_to_ir_and_asm
        if not shutil.which("clang"):
            self.skipTest("needs clang")
        gnu_gcc = None
        for cand_name in ("gcc", "gcc-15", "gcc-14", "gcc-13", "gcc-12"):
            cand = shutil.which(cand_name)
            if not cand:
                continue
            ver = subprocess.run([cand, "--version"], capture_output=True, text=True, timeout=5)
            if ver.returncode == 0 and "clang" not in ver.stdout.lower():
                gnu_gcc = cand
                break
        if gnu_gcc is None:
            self.skipTest("needs real GNU gcc (not Apple clang shim) and clang")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "inc").mkdir()
            (root / "inc" / "cfg.h").write_text("#define SCALE 3\n")
            src = root / "work.c"
            # GCC's own intrinsic headers do not compile with clang: preprocessing must use clang too.
            src.write_text(
                '#include "cfg.h"\n'
                '#if defined(__x86_64__) || defined(__i386__)\n'
                '#include <emmintrin.h>\n'
                '#elif defined(__aarch64__) || defined(__arm64__)\n'
                '#include <arm_neon.h>\n'
                '#endif\n'
                'int work(const int *a, int n) {\n'
                '  int s = 0;\n'
                '  for (int i = 0; i < n; i++) s += a[i] * SCALE;\n'
                '#if defined(__x86_64__) || defined(__i386__)\n'
                '  __m128i v = _mm_set1_epi32(s);\n'
                '  return _mm_cvtsi128_si32(v);\n'
                '#elif defined(__aarch64__) || defined(__arm64__)\n'
                '  int32x4_t v = vdupq_n_s32(s);\n'
                '  return vgetq_lane_s32(v, 0);\n'
                '#else\n'
                '  return s;\n'
                '#endif\n'
                '}\n'
            )
            (root / "compile_commands.json").write_text(json.dumps([{
                "directory": str(root), "file": str(src),
                "arguments": [gnu_gcc, "-O2", "-Iinc", "-c", str(src), "-o", "work.o"]}]))
            provenance: dict = {}
            ir, _, _, _ = compile_source_to_ir_and_asm(src, cpu="local", retain_symbol="work", provenance=provenance,
                                                       compile_commands=root / "compile_commands.json")
        self.assertIn("define", ir)
        self.assertIn("clang", Path(provenance["compiler"]).name)
        self.assertIn("gcc", Path(provenance["compiler_substituted_for"]).name)


DEVNULL_PROBE = ("import os, sys; open(sys.argv[1], 'w').write("
                 "str(os.path.samestat(os.fstat(1), os.stat(os.devnull))))")


class StdoutNotDevNullTests(unittest.TestCase):
    """GNU grep stops at the first match when stdout is /dev/null; measured runs must not use it."""

    def probe(self, run):
        with tempfile.TemporaryDirectory() as td:
            flag = Path(td) / "saw_devnull"
            run([sys.executable, "-c", DEVNULL_PROBE, str(flag)])
            return flag.read_text()

    def test_counter_runs(self):
        try:
            profiler.build_cpu_runner()
        except Exception as error:  # no C compiler
            self.skipTest(f"cpu_runner unavailable: {error}")
        self.assertEqual(self.probe(lambda argv: profiler.exec_with_counters(argv)), "False")

    def test_startup_runs(self):
        from cpu_xray.startup import analyze_startup
        self.assertEqual(self.probe(lambda argv: analyze_startup(argv, repeat=1)), "False")

    @unittest.skipUnless(shutil.which("strace"), "needs strace")
    def test_syscall_runs(self):
        from cpu_xray.syscalls import trace_syscalls
        self.assertEqual(self.probe(lambda argv: trace_syscalls(argv)), "False")

    def test_sink_is_a_regular_file(self):
        import stat
        from cpu_xray.sinks import stdout_sink
        with stdout_sink() as sink:
            self.assertTrue(stat.S_ISREG(os.fstat(sink.fileno()).st_mode))


class WorkloadEnvTests(unittest.TestCase):
    def test_locale_change_is_refused(self):
        from unittest.mock import patch
        from cpu_xray import autopilot
        session = {"workload_env": {"LC_ALL": "C.UTF-8"}}
        with patch.dict(os.environ, {"LC_ALL": "C.UTF-8"}, clear=False):
            for key in [k for k in os.environ if k.startswith("LC_") and k != "LC_ALL"] + ["LANG", "LANGUAGE"]:
                os.environ.pop(key, None)
            autopilot._check_workload_env(session)  # same locale: allowed
            os.environ["LC_ALL"] = "C"
            with self.assertRaisesRegex(ValueError, r"export LC_ALL=C.UTF-8"):
                autopilot._check_workload_env(session)
        autopilot._check_workload_env({})  # older sessions carry no record

    def test_missing_compile_database_entry_is_named(self):
        import json
        from cpu_xray.c_context import resolve_c_context
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.c").write_text("int a(void) { return 1; }\n")
            (root / "b.c").write_text("int b(void) { return 2; }\n")
            (root / "compile_commands.json").write_text(json.dumps([{
                "directory": str(root), "file": "a.c", "arguments": ["cc", "-c", "a.c"]}]))
            with self.assertRaisesRegex(ValueError, r"no entry for b\.c"):
                resolve_c_context(root / "b.c", cpu="local", compile_commands=root / "compile_commands.json")

    def test_cpu_time_evidence_defaults_to_enough_rounds(self):
        # Field trial 4 (zstd): `confirm --evidence cpu-time` used the 5-round default and
        # failed the 6-round minimum on every gate although each interval cleared its bar.
        from cpu_xray import autopilot
        from cpu_xray.cli import build_parser
        self.assertEqual(autopilot._resolve_rounds(None, "hardware"), 5)
        self.assertEqual(autopilot._resolve_rounds(None, "cpu-time"), profiler.CPU_TIME_TIER_MIN_ROUNDS)
        self.assertEqual(autopilot._resolve_rounds(3, "hardware"), 3)
        self.assertEqual(autopilot._resolve_rounds(9, "cpu-time"), 9)
        with self.assertRaisesRegex(ValueError, r"--rounds >= 6"):
            autopilot._resolve_rounds(5, "cpu-time")
        for fn in (autopilot.iterate_session, autopilot.confirm_session):
            with self.assertRaisesRegex(ValueError, r"--rounds >= 6"):
                fn("/nonexistent-session", rounds=5, evidence="cpu-time")
        with self.assertRaisesRegex(ValueError, r"--max-rounds must be >= --rounds"):
            autopilot.iterate_session("/nonexistent-session", evidence="cpu-time", max_rounds=5)
        for cmd in ("iterate", "confirm"):
            self.assertIsNone(build_parser().parse_args([cmd, "s"]).rounds)

    def test_confirm_brief_counts_cpu_time_held_out_passes(self):
        from cpu_xray import autopilot
        report = {"held_out": [
            {"passed": False, "cpu_time_gate": {"passed": True}},
            {"passed": False, "cpu_time_gate": {"passed": False}},
            {"passed": True, "cpu_time_gate": None},
            {"passed": False, "kind": "case", "cpu_time_gate": {"passed": True}},
        ]}
        self.assertEqual(autopilot._kind_count(report, "held_out"), "2/3")
        self.assertEqual(autopilot._kind_count(report, "case"), "1/1")
