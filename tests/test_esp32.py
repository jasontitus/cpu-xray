import tempfile
from pathlib import Path
import unittest

from cpu_xray.cli import main

from cpu_xray.esp32.board import summarize
from cpu_xray.esp32.measure import count_trace, MARKER


class TraceTests(unittest.TestCase):
    ranges = {MARKER: (1, 2), "dot": (10, 8)}

    def count(self, pcs):
        lines = (f"Trace 0: 0x1234 [00000000/{pc:016x}/123/456]" for pc in pcs)
        return count_trace(lines, self.ranges)

    def test_retries_and_repeated_loop(self):
        sample = [1, 2, 10, 12, 12, 14, 12, 14, 16]
        self.assertEqual(self.count(sample * 3 + [1]), [{"dot": 6}] * 3)

    def test_reject_truncated_missing_or_extra_call(self):
        for trace in ([1, 10, 12], [1, 2, 1], [1, 10, 12, 10, 12, 1]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                self.count(trace)


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.receipt = {"machines": [{"target": "esp32c3", "elf_sha256": "a" * 64}]}
        samples = "".join((f"ABBA {name} n=1024 reps=16 100 50 50 100\n"
                           f"AAAA {name} n=1024 reps=16 100 100 100 100\n") * 9
                          for name in ("q4_c/q4_opt", "s16_c/s16_opt"))
        self.log = "XRAY_ELF esp32c3 " + "a"*64 + "\nXRAY_PASS checks=123\n" + samples + "XRAY_DONE\n"

    def test_pairing_and_completeness(self):
        result = summarize(self.log, self.receipt)["comparisons"]["s16_c/s16_opt"]
        self.assertEqual(result["status"], "fewer_cycles")
        self.assertAlmostEqual(result["cycles"]["ratio"], 2.0)
        for broken in (self.log * 2, self.log.replace("ABBA", "lost", 1),
                       self.log.replace("AAAA", "lost", 1), self.log + "XRAY_FAIL",
                       self.log.replace("a"*64, "b"*64)):
            with self.assertRaises(ValueError):
                summarize(broken, self.receipt)

    def test_control_drift_blocks_gain(self):
        drift = self.log.replace("100 100 100 100", "100 80 80 100")
        result = summarize(drift, self.receipt)["comparisons"]["q4_c/q4_opt"]
        self.assertEqual(result["status"], "unstable_control")

    def test_sweep_requires_the_widths_in_the_linked_firmware(self):
        self.receipt["sweep"] = True
        def add_width(log, width):
            rounds = (f"ABBA s16_c/u{width} n=1024 reps=16 100 50 50 100\n"
                      f"AAAA s16_c/u{width} n=1024 reps=16 100 100 100 100\n") * 9
            return log.replace("XRAY_DONE", rounds + "XRAY_DONE")

        log = self.log
        for width in (1, 2, 8):
            log = add_width(log, width)
        self.assertEqual(len(summarize(log, self.receipt)["comparisons"]), 5)
        self.receipt["machines"][0]["kernel_sections"] = {"xray_s16_u16": ".iram0.text"}
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            summarize(log, self.receipt)
        new = summarize(add_width(log, 16), self.receipt)["comparisons"]
        self.assertEqual(new["s16_c/u16"]["status"], "fewer_cycles")

    def test_example_initialization_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "bench"
            args = ["esp32", "init", str(dest)]
            self.assertEqual(main(args), 0)
            src = dest / "components/xray_kernels/kernels.c"
            self.assertIn("xray_dot_s16", src.read_text())
            src.write_text("preserve me")
            self.assertEqual(main(args), 2)
            self.assertEqual(src.read_text(), "preserve me")


class ScreenTests(unittest.TestCase):
    def test_budget_and_workload_can_change_the_shortlist(self):
        from cpu_xray.esp32 import shortlist
        machine = {
            "symbol_bytes": {"xray_dot_s16": 146, "xray_s16_u8": 246, "xray_s16_u16": 386},
            "guest_instructions_by_length": {
                "32": {"xray_dot_s16": 170, "xray_s16_u8": 172, "xray_s16_u16": 176},
                "1024": {"xray_dot_s16": 4882, "xray_s16_u8": 4512, "xray_s16_u16": 4330},
            },
        }
        self.assertEqual(shortlist(machine, 386), {"32": "xray_dot_s16", "1024": "xray_s16_u16"})
        self.assertEqual(shortlist(machine, 246), {"32": "xray_dot_s16", "1024": "xray_s16_u8"})
        self.assertEqual(shortlist(machine, 146)["1024"], "xray_dot_s16")
        self.assertIsNone(shortlist(machine, 100)["32"])
        with self.assertRaises(ValueError):
            shortlist(machine, -1)
