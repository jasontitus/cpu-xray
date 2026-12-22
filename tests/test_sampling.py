"""Sampling windows and whole-workload leverage must remain honest."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from cpu_xray.hotspot import discover_hotspots_live, parse_macos_sample_output


SAMPLE = """
Call graph:
    100 start (in dyld) + 0
      100 caller (in bench) + 0
        90 memcpy (in libsystem_c.dylib) + 0
        10 compute (in bench) + 0
Total number in stack:
"""


class TestSampling(unittest.TestCase):
    def test_hidden_system_work_does_not_inflate_amdahl(self):
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            hidden = parse_macos_sample_output(SAMPLE)
            shown = parse_macos_sample_output(SAMPLE, include_system=True)
        for report in (hidden, shown):
            self.assertEqual(report.total_weight, 100)
            compute = next(h for h in report.hotspots if h.symbol == "compute")
            self.assertEqual(compute.exclusive_pct, 10)
            self.assertEqual(compute.amdahl_speedup_if_2_0x, 1.053)
        self.assertNotIn("memcpy", [h.symbol for h in hidden.hotspots])

    def test_library_attribution_conserves_nested_samples_and_call_site(self):
        tree = SAMPLE.replace("caller (in bench) + 0", "caller (in bench) + 4 bench.c:17").replace(
            "        10 compute", "          70 copy (in libsystem_platform.dylib) + 0\n        10 compute")
        report = parse_macos_sample_output(tree, attribute_library=True)
        caller, compute = report.hotspots
        self.assertEqual(caller.symbol, "caller")
        self.assertEqual(caller.source_location, "bench.c:17")
        self.assertEqual(caller.exclusive_pct, 90)
        self.assertEqual(caller.inclusive_pct, 100)
        self.assertEqual(caller.amdahl_speedup_if_2_0x, 1.818)
        self.assertEqual(compute.top_caller, "caller")
        self.assertEqual(sum(h.exclusive_weight for h in report.hotspots), report.total_weight)
        self.assertEqual(caller.inlined_library_helpers, [
            {"function": "copy", "exclusive_pct": 70}, {"function": "memcpy", "exclusive_pct": 20}])
        shown = parse_macos_sample_output(tree, attribute_library=True, include_system=True)
        self.assertEqual(sum(h.exclusive_weight for h in shown.hotspots), report.total_weight)
        self.assertEqual(shown.hotspots[0].symbol, "copy")
        blocked = parse_macos_sample_output(tree.replace("copy", "wait"), attribute_library=True)
        self.assertIsNone(blocked.hotspots[0].amdahl_max_ceiling)

    def test_macos_stdin_reopened_for_profile_and_sample(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "input"
            path.write_bytes(b"frozen input")
            def launch(*args, **kwargs):
                self.assertEqual(kwargs["stdin"].read(), b"frozen input")
                return Mock(pid=123, poll=Mock(return_value=None))
            with patch("cpu_xray.hotspot.platform.system", return_value="Darwin"), \
                 patch("cpu_xray.hotspot.exec_with_counters", return_value=SimpleNamespace(
                     exit_code=0, wall_ms=3000)) as probe, \
                 patch("cpu_xray.hotspot.shutil.which", return_value=str(path)), \
                 patch("cpu_xray.hotspot.subprocess.Popen", side_effect=launch), \
                 patch("cpu_xray.hotspot.subprocess.run", return_value=SimpleNamespace(
                     returncode=0, stdout=SAMPLE)):
                report = discover_hotspots_live(["bench"], stdin_path=path, attribute_library=True)
            self.assertEqual(probe.call_args.kwargs["stdin_path"], path)
            self.assertEqual(report.hotspots[0].symbol, "caller")

    def test_wrapper_leverage_uses_own_work_not_callee_work(self):
        sample = SAMPLE.replace("90 memcpy", "85 memcpy")
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            report = parse_macos_sample_output(sample)
        caller = next(h for h in report.hotspots if h.symbol == "caller")
        self.assertEqual(caller.exclusive_pct, 5)
        self.assertEqual(caller.inclusive_pct, 100)
        self.assertEqual(caller.amdahl_speedup_if_2_0x, 1.026)

    def test_all_system_samples_still_have_a_denominator(self):
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            report = parse_macos_sample_output("Call graph:\n    90 memcpy (in libsystem_c.dylib) + 0\nTotal number in stack:\n")
        self.assertEqual(report.total_weight, 90)
        self.assertEqual(report.hotspots, [])

    def test_blocked_and_multiple_threads_have_no_cpu_amdahl(self):
        samples = [
            SAMPLE.replace("memcpy", "__psynch_cvwait"),
            SAMPLE.replace("Total number in stack:", "    100 worker (in bench) + 0\nTotal number in stack:"),
        ]
        with patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            for sample in samples:
                report = parse_macos_sample_output(sample)
                self.assertTrue(report.hotspots)
                self.assertTrue(all(h.amdahl_speedup_if_2_0x is None for h in report.hotspots))
                self.assertTrue(any("AMDAHL_UNAVAILABLE" in warning for warning in report.warnings))

    def _discover(self, *, exited=False, wall_ms=3000, warmup=0.5, sampler_exit=0):
        events = []
        child = Mock(pid=12345)
        child.poll.return_value = 0 if exited else None
        child.wait.return_value = 0
        counter = SimpleNamespace(exit_code=0, wall_ms=wall_ms)
        def sample(argv, **kwargs):
            events.append(("sample", argv))
            return SimpleNamespace(returncode=sampler_exit, stdout=SAMPLE, stderr="sample failed" if sampler_exit else "")
        with TemporaryDirectory() as d:
            sampler = Path(d) / "sample"
            sampler.touch()
            with patch("cpu_xray.hotspot.platform.system", return_value="Darwin"), \
                 patch("cpu_xray.hotspot.exec_with_counters", return_value=counter), \
                 patch("cpu_xray.hotspot.shutil.which", return_value=str(sampler)), \
                 patch("cpu_xray.hotspot.subprocess.Popen", return_value=child) as launch, \
                 patch("cpu_xray.hotspot.subprocess.run", side_effect=sample), \
                 patch("cpu_xray.hotspot.time.sleep", side_effect=lambda seconds: events.append(("sleep", seconds))), \
                 patch("cpu_xray.hotspot.demangle_symbols", side_effect=lambda names: {n: n for n in names}):
                report = discover_hotspots_live(["/nonexistent/bench", "spin"], warmup_seconds=warmup)
            return report, events, launch.call_args.args[0]

    def test_sampling_delays_attachment_and_never_substitutes_a_shell(self):
        report, events, argv = self._discover(wall_ms=100)
        self.assertEqual(argv, ["/nonexistent/bench", "spin"])
        self.assertEqual(events[0], ("sleep", 0.51))
        self.assertEqual(events[1][0], "sample")
        self.assertEqual(events[1][1][1], "12345")
        self.assertTrue(any("SHORT_WORKLOAD" in w for w in report.warnings))
        self.assertTrue(any("INSUFFICIENT_SAMPLES" in w for w in report.warnings))
        self.assertTrue(any("COUNTER_SCOPE" in w for w in report.warnings))
        self.assertEqual(report.total_weight, 100)

    def test_early_exit_and_sampler_failure_are_not_silent_success(self):
        report, events, _ = self._discover(exited=True)
        self.assertEqual(report.mode, "counters_only")
        self.assertEqual(report.hotspots, [])
        self.assertEqual([event[0] for event in events], ["sleep"])
        self.assertTrue(any("TARGET_EXITED_BEFORE_SAMPLING" in w for w in report.warnings))
        report, _, _ = self._discover(sampler_exit=1)
        self.assertTrue(any("SAMPLER_FAILED" in w for w in report.warnings))

    def test_invalid_warmup_cannot_launch_a_target(self):
        with patch("cpu_xray.hotspot.exec_with_counters") as execute:
            for delay in [-1, float("inf"), float("nan")]:
                with self.subTest(delay=delay), self.assertRaises(ValueError):
                    discover_hotspots_live(["bench"], warmup_seconds=delay)
            execute.assert_not_called()
