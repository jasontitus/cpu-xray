"""Language dispatch must preserve evidence type and reject unsupported analysis."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

from cpu_xray import cli
from cpu_xray.hotspot import extract_optimization_chunk, discover_static_candidates
from cpu_xray.ir_asm_analyzer import analyze_source_function
from cpu_xray.cost_model import render_synthesis_dossier


class MultilingualCLITests(unittest.TestCase):
    def invoke(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = cli.main(list(args))
        return status, out.getvalue(), err.getvalue()

    def test_python_cli_reports_real_functions_without_amdahl(self):
        status, out, err = self.invoke(
            "discover", "--python-profile", "--top", "100", "--json", "--",
            sys.executable, "-c", "def work():\n return sum(range(10000))\nwork()")
        self.assertEqual(status, 0, err)
        report = json.loads(out)
        self.assertEqual(report["mode"], "python_profile")
        self.assertIn("instrumented", report["weight_unit"])
        self.assertTrue(any("work" in h["symbol"] for h in report["hotspots"]))
        self.assertIsNone(report["sampled_code"])
        self.assertIsNone(report["exec_counters"])
        for h in report["hotspots"]:
            self.assertIsNone(h["amdahl_speedup_if_2_0x"])

    def test_python_cli_failure_and_sampling_conflicts(self):
        status, out, err = self.invoke("discover", "--python-profile", "--json", "--",
                                       sys.executable, "-c", "raise RuntimeError('target failure')")
        self.assertEqual(status, 2)
        self.assertIn("target failure", err)
        self.assertEqual(out, "")
        for options in (("--seconds", "1"), ("--instructions",), ("--warmup-seconds", "1"),
                        ("--call-graph", "none"), ("--include-system",)):
            with self.subTest(options=options):
                status, out, err = self.invoke("discover", "--python-profile", *options, "--",
                                               sys.executable, "-c", "pass")
                self.assertEqual(status, 2)
                self.assertIn("Error:", err)
        status, _, _ = self.invoke("discover", "--python-timeout", "1", "--", sys.executable, "-c", "pass")
        self.assertEqual(status, 2)

    def test_zig_extraction_and_synthetic_analysis_are_not_c_or_rust(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "normalizer.zig"
            source.write_text("pub fn scan(bytes: []const u8) usize {\n var n: usize = 0;\n for (bytes) |b| { n += b; }\n return n;\n}\n")
            for root in (source, source.parent):
                chunk = extract_optimization_chunk(root, "normalizer.scan")
                self.assertEqual(chunk.language, "zig")
                self.assertEqual(chunk.target_function, "normalizer.scan")
                self.assertIn("for (bytes)", chunk.function_source)
            profile = analyze_source_function(source, "scan", cpu="m2_max")
            self.assertFalse(profile.available)
            self.assertIn("Synthetic Zig", profile.unavailable_reason)
            self.assertIn("--sampled-profile", profile.unavailable_reason)
            dossier = render_synthesis_dossier(source, "scan", ["m2_max"])
            self.assertIn("ZIG SOURCE CONTEXT", dossier)
            self.assertNotIn("regime hypothesis=", dossier)
            self.assertNotIn("lang=rust", dossier)
            with self.assertRaisesRegex(ValueError, "C compilation options"):
                extract_optimization_chunk(source, "scan", extra_cflags=["-DVALUE=1"])

    def test_mixed_zig_tree_requires_explicit_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.zig").write_text("pub fn scan() void {}\n")
            (root / "a.c").write_text("void scan(void) {}\n")
            with self.assertRaisesRegex(ValueError, "Mixed Zig"):
                extract_optimization_chunk(root, "scan")
            self.assertEqual(extract_optimization_chunk(root / "a.zig", "scan").language, "zig")

    def test_zig_static_scan_indexes_real_loop_not_string_literal(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "work.zig"
            source.write_text('const fake = "fn pretend() void { while (true) {} }";\n'
                              'pub fn scan(bytes: []u8) void { for (bytes) |*b| { b.* += 1; } }\n')
            report = discover_static_candidates(source, entry_fn="scan")
            names = [h.bare_name for h in report.hotspots]
            self.assertIn("scan", names)
            self.assertNotIn("pretend", names)
            for hotspot in report.hotspots:
                self.assertIsNone(hotspot.amdahl_speedup_if_2_0x)


if __name__ == "__main__":
    unittest.main()
