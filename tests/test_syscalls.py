from __future__ import annotations

import shutil
import sys
import unittest

from cpu_xray.syscalls import parse_strace_summary, summarize, trace_syscalls

SUMMARY = """\
% time     seconds  usecs/call     calls    errors syscall
------ ----------- ----------- --------- --------- ----------------
 70.00    0.700000         700      1000           futex
 20.00    0.200000           1    150000           write
  9.00    0.090000          28       300       250 newfstatat
  1.00    0.010000          10         1           execve
------ ----------- ----------- --------- --------- ----------------
100.00    1.000000           6    151301       250 total
"""


class SyscallTests(unittest.TestCase):
    def test_parse_skips_total_and_reads_errors(self):
        rows = parse_strace_summary(SUMMARY)
        self.assertEqual([r["syscall"] for r in rows], ["futex", "write", "newfstatat", "execve"])
        self.assertEqual(rows[2]["errors"], 250)
        self.assertEqual(rows[0]["errors"], 0)

    def test_notes(self):
        report = summarize(parse_strace_summary(SUMMARY))
        self.assertEqual(report["total_calls"], 151301)
        self.assertEqual(report["by_calls"][0]["syscall"], "write")
        joined = " ".join(report["notes"])
        self.assertIn("waiting", joined)
        self.assertIn("read/write calls", joined)
        self.assertIn("path probing", joined)

    @unittest.skipUnless(shutil.which("strace"), "needs strace")
    def test_real_trace(self):
        report = trace_syscalls([sys.executable, "-c", "pass"])
        if not report["available"]:
            self.skipTest(report["unavailable_reason"])
        self.assertGreater(report["total_calls"], 10)
        self.assertEqual(report["exit_code"], 0)


if __name__ == "__main__":
    unittest.main()
