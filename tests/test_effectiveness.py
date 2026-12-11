"""Tests for the effectiveness-plan changes (docs/EFFECTIVENESS_PLAN.md)."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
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
        self.assertIn("slower, resolved", line)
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


if __name__ == "__main__":
    unittest.main()
