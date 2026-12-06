"""Work normalization must not invent counters or hide setup measurements."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray.work_metrics import (measure_regions, normalize_comparison,
                                   normalize_sample, parse_regions, validate_work)


class WorkMetricsTests(unittest.TestCase):
    def test_normalizes_equal_work_without_subtracting_setup(self):
        sample = dict(label="baseline", exit_code=0, wall_ms=2, cycles=4000,
                      instructions=8000, pmu_ok=True)
        work = {"bytes_per_operation": 10, "operations": 20}
        report = normalize_comparison({"samples": [sample, {**sample, "label": "candidate", "cycles": 2000}]}, work)
        self.assertEqual(report["roles"]["baseline"]["median"]["cycles_per_byte"], 20)
        self.assertEqual(report["roles"]["candidate"]["median"]["cycles_per_operation"], 100)
        self.assertEqual(report["roles"]["baseline"]["median"]["ns_per_operation"], 100000)

    def test_empty_inputs_and_unavailable_pmu_are_not_zero_cost(self):
        sample = dict(exit_code=0, wall_ms=1, pmu_ok=False, cycles=0, instructions=0)
        report = normalize_sample(sample, {"bytes_per_operation": 0, "operations": 3})
        self.assertIsNone(report["cycles_per_operation"])
        self.assertIsNone(report["ns_per_byte"])
        self.assertGreater(report["ns_per_operation"], 0)
        sample["exit_code"] = 1
        self.assertIsNone(normalize_sample(sample, {"bytes_per_operation": 1, "operations": 1})["ns_per_operation"])

    def test_invalid_work_denominators_rejected(self):
        for value in (0, -1, True, 1.2, float("inf"), float("nan"), 2**64):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_work({"bytes_per_operation": 8, "operations": value})
        with self.assertRaises(ValueError):
            validate_work({"operations": 5})

    def test_region_counter_validity_and_multiple_regions(self):
        record = {"cpu_xray_region": 1, "bytes_per_operation": 8, "operations": 10,
                  "wall_ns": 400, "pmu_ok": True, "cycles": 160, "instructions": 240}
        rows = parse_regions("unrelated stdout\n" + json.dumps(record) + "\n" + json.dumps(record))
        self.assertEqual(rows[0]["normalized"]["cycles_per_byte"], 2)
        self.assertEqual(rows[1]["normalized"]["instructions_per_operation"], 24)
        for changes in ({"wall_ns": float("nan")}, {"cycles": 0}, {"pmu_ok": False}, {"operations": 0}, {"cpu_xray_region": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_regions(json.dumps({**record, **changes}))
        with self.assertRaisesRegex(ValueError, "No cpu_xray_region"):
            parse_regions("work completed\n")

    @unittest.skipUnless(shutil.which("clang"), "requires C compiler")
    def test_native_region_excludes_setup_and_reports_work(self):
        include = Path(__file__).resolve().parents[1] / "src/cpu_xray/native"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "region.c"
            binary = root / "region"
            source.write_text('''#include "cpu_xray_region.h"
int main(void) {
    volatile uint64_t sum = 0;
    for (uint64_t i=0; i<1000000; ++i) sum += i;
    cpu_xray_region_snapshot start = cpu_xray_region_begin();
    for (uint64_t i=0; i<100000; ++i) sum += i;
    if (sum != UINT64_C(504999450000)) return 2;
    return cpu_xray_region_end(start, 8, 100000, stdout) ? 0 : 3;
}
''')
            subprocess.run(["clang", "-O2", "-I", str(include), str(source), "-o", str(binary)], check=True, capture_output=True)
            result = measure_regions([str(binary)], timeout_s=5)
            self.assertTrue(result["available"])
            region = result["regions"][0]
            self.assertEqual(region["normalized"]["bytes"], 800000)
            self.assertGreater(region["normalized"]["ns_per_operation"], 0)
            self.assertLess(region["raw"]["wall_ns"], result["process"]["wall_ms"] * 1e6)


if __name__ == "__main__":
    unittest.main()
