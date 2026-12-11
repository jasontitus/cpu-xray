from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from cpu_xray.bench_import import compare_results, load_results, render_comparison


class ImportBenchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, payload):
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
        return path

    def test_hyperfine(self):
        path = self.write("h.json", {"results": [{"command": "./tool a", "mean": 0.011, "median": 0.010,
                                                  "times": [0.010, 0.011, 0.009]}]})
        entry = load_results(path)["./tool a"]
        self.assertEqual(entry["source"], "hyperfine")
        self.assertAlmostEqual(entry["point_ns"], 1e7)
        self.assertEqual(len(entry["samples_ns"]), 3)

    def test_google_benchmark_skips_aggregates_and_normalizes_units(self):
        path = self.write("g.json", {"context": {}, "benchmarks": [
            {"name": "BM_x", "run_name": "BM_x", "run_type": "iteration", "cpu_time": 2.0, "real_time": 2.1,
             "time_unit": "us"},
            {"name": "BM_x", "run_name": "BM_x", "run_type": "iteration", "cpu_time": 4.0, "time_unit": "us"},
            {"name": "BM_x_mean", "run_name": "BM_x", "run_type": "aggregate", "cpu_time": 3.0, "time_unit": "us"}]})
        entry = load_results(path)["BM_x"]
        self.assertEqual(entry["samples_ns"], [2000.0, 4000.0])
        self.assertEqual(entry["point_ns"], 3000.0)

    def test_pytest_benchmark(self):
        path = self.write("p.json", {"machine_info": {}, "benchmarks": [
            {"name": "test_a", "fullname": "t.py::test_a", "stats": {"median": 1e-6, "data": [1e-6, 2e-6]}}]})
        self.assertEqual(load_results(path)["t.py::test_a"]["samples_ns"], [1000.0, 2000.0])

    def test_criterion_directory(self):
        self.write("crit/group/bench/new/estimates.json",
                   {"mean": {"point_estimate": 10.0, "confidence_interval": {"lower_bound": 9, "upper_bound": 11}},
                    "median": {"point_estimate": 9.5}})
        self.write("crit/group/bench/new/sample.json", {"iters": [10, 20], "times": [100.0, 180.0]})
        results = load_results(self.tmp / "crit")
        entry = results["group/bench"]
        self.assertEqual(entry["point_ns"], 9.5)
        self.assertEqual(entry["samples_ns"], [10.0, 9.0])

    def test_go_bench_text(self):
        text = ("goos: linux\nBenchmarkParse-8   \t 1000\t 1200 ns/op\t 64 B/op\t 2 allocs/op\n"
                "BenchmarkParse-8   \t 1000\t 1000 ns/op\nPASS\n")
        entry = load_results(self.write("go.txt", text))["BenchmarkParse"]
        self.assertEqual(entry["samples_ns"], [1200.0, 1000.0])

    def test_unrecognized(self):
        with self.assertRaises(ValueError):
            load_results(self.write("x.json", {"foo": 1}))

    def test_compare_verdicts(self):
        base = {"a": {"point_ns": 100.0, "samples_ns": [99.0, 100.0, 101.0, 100.0]},
                "b": {"point_ns": 100.0, "samples_ns": [100.0]},
                "c": {"point_ns": 100.0, "samples_ns": [99.0, 100.0, 101.0, 100.0]},
                "gone": {"point_ns": 1.0, "samples_ns": []}}
        cand = {"a": {"point_ns": 80.0, "samples_ns": [79.0, 80.0, 81.0, 80.0]},
                "b": {"point_ns": 50.0, "samples_ns": [50.0]},
                "c": {"point_ns": 120.0, "samples_ns": [119.0, 120.0, 121.0, 120.0]}}
        result = compare_results(base, cand)
        verdicts = {row["name"]: row["verdict"] for row in result["rows"]}
        self.assertEqual(verdicts, {"a": "FASTER", "b": "NO_INTERVAL", "c": "SLOWER"})
        self.assertEqual(result["only_in_baseline"], ["gone"])
        self.assertIn("Diagnostic", render_comparison(result))


if __name__ == "__main__":
    unittest.main()
