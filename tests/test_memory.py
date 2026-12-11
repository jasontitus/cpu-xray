from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray.memory import _site, profile_memory, render_memory, summarize_dhat

DHAT = {
    "dhatFileVersion": 2, "mode": "heap", "verb": "Allocated", "bklt": True, "bkacc": True, "tu": "instrs",
    "cmd": "./prog", "te": 1_000_000,
    "pps": [
        {"tb": 64_000, "tbk": 1000, "tl": 50_000, "mb": 64, "mbk": 1, "gb": 0, "gbk": 0, "eb": 0, "ebk": 0,
         "rb": 1000, "wb": 1000, "fs": [1, 2, 3]},
        {"tb": 8 << 20, "tbk": 1, "tl": 900_000, "mb": 8 << 20, "mbk": 1, "gb": 8 << 20, "gbk": 1, "eb": 8 << 20,
         "ebk": 1, "rb": 10, "wb": 10, "fs": [4, 5]},
    ],
    "ftbl": ["[root]",
             "0x4846828: malloc (in /usr/libexec/valgrind/vgpreload_dhat-amd64-linux.so)",
             "0x109361: alloc::alloc::alloc (alloc.rs:98)",
             "0x109234: parse_line (parse.c:13)",
             "0x4846828: calloc (in /usr/libexec/valgrind/vgpreload_dhat-amd64-linux.so)",
             "0x109111: load_table (table.c:40)"],
}


class DhatSummaryTests(unittest.TestCase):
    def test_sites_skip_allocator_frames(self):
        self.assertEqual(_site(DHAT["ftbl"][1:4]), ("parse_line", "parse.c:13"))
        self.assertEqual(_site(DHAT["ftbl"][1:2]), ("(allocator only)", ""))

    def test_totals_ranking_and_notes(self):
        summary = summarize_dhat(DHAT)
        self.assertEqual(summary["totals"]["blocks"], 1001)
        self.assertEqual(summary["totals"]["end_bytes"], 8 << 20)
        self.assertEqual(summary["sites_by_blocks"][0]["function"], "parse_line")
        self.assertEqual(summary["sites_by_peak_bytes"][0]["function"], "load_table")
        self.assertEqual(summary["sites_by_blocks"][0]["mean_block_bytes"], 64.0)
        joined = " ".join(summary["notes"])
        self.assertIn("short-lived", joined)
        self.assertIn("oversized", joined)

    def test_rejects_non_heap_profiles(self):
        with self.assertRaises(ValueError):
            summarize_dhat(dict(DHAT, mode="copy"))

    @unittest.skipUnless(shutil.which("valgrind") and shutil.which("cc"), "needs valgrind and a C compiler")
    def test_real_run(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "churn.c"
            src.write_text(
                "#include <stdio.h>\n#include <stdlib.h>\n"
                "__attribute__((noinline)) static int work(int i) { volatile char *b = malloc(32); b[0] = (char)i;"
                " int r = b[0]; free((void *)b); return r; }\n"
                "int main(void) { int t = 0; for (int i = 0; i < 3000; i++) t += work(i); printf(\"%d\\n\", t);"
                " return 0; }\n")
            exe = Path(td) / "churn"
            subprocess.run(["cc", "-O2", "-g", "-o", str(exe), str(src)], check=True)
            report = profile_memory([str(exe)], top=3)
        self.assertTrue(report["available"], report.get("unavailable_reason"))
        self.assertEqual(report["sites_by_blocks"][0]["function"], "work")
        self.assertEqual(report["sites_by_blocks"][0]["blocks"], 3000)
        self.assertEqual(report["native"]["exit_code"], 0)
        self.assertIn(f"`{exe}`", render_memory(report))


if __name__ == "__main__":
    unittest.main()
