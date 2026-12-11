"""Recorded workload cases (`hunt --case`) and the warm-cache file-access guard, end to end."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray.autopilot import hunt_command, iterate_session
from cpu_xray.file_access import compare_file_access, parse_strace, strace_available
from cpu_xray.profiler import run_abba_comparison

PROGRAM = r"""#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "%s: usage: prog N\n", argv[0]); return 2; }
    long n = atol(argv[1]);
    /*EXTRA*/
    unsigned long long s = 0;
    for (long i = 0; i < n * SCALE; i++) s += (unsigned long long)(i % 7);
    printf("%llu\n", s);
    return 0;
}
"""


def _source(scale: int, extra: str = "") -> str:
    return PROGRAM.replace("SCALE", str(scale)).replace("/*EXTRA*/", extra)


@unittest.skipUnless(shutil.which("cc") and shutil.which("git"), "needs a C compiler and git")
class RecordedCaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "prog.c").write_text(_source(2000))
        (self.repo / ".gitignore").write_text("prog\nmemo.txt\n")
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@localhost"]
        subprocess.run(git + ["init", "-q"], cwd=self.repo, check=True)
        subprocess.run(git + ["add", "."], cwd=self.repo, check=True)
        subprocess.run(git + ["commit", "-q", "-m", "init"], cwd=self.repo, check=True)
        self.build = "cc -O1 -o prog prog.c"
        subprocess.run(self.build, shell=True, cwd=self.repo, check=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _hunt(self, cases):
        return hunt_command(["./prog", "300"], output=self.root / "session", cwd=self.repo, repo=self.repo,
                            build_cmd=self.build, sample_seconds=1, cases=cases)["session"]

    def _iterate(self, source, **kwargs):
        (self.repo / "prog.c").write_text(source)
        return iterate_session(self.root / "session", hypothesis="t", rounds=2, control=False, simulate="never",
                               **kwargs)

    def test_cases_are_recorded_deduplicated_and_checked(self):
        session = self._hunt(["7", "", "7", "300"])
        cases = session["cases"]
        self.assertEqual([c["raw"] for c in cases], ["7", ""])  # duplicate and primary dropped
        self.assertEqual([c["exit_code"] for c in cases], [0, 2])
        self.assertIsNotNone(cases[1]["stderr_sha256"])
        self.assertEqual(session["version"], 3)

        row = self._iterate(_source(2000, "volatile int pad = 0; (void)pad;"))
        self.assertTrue(row["parity_ok"], row.get("error"))
        self.assertEqual(row["cases"], {"checked": 2, "total": 2, "mode": "byte-exact", "timed": False})
        brief = (Path(row["iter_dir"]) / "turn2_brief.md").read_text()
        self.assertIn("2/2 passed parity", brief)

    def test_a_broken_case_fails_parity(self):
        self._hunt(["7"])
        row = self._iterate(_source(2000, "if (n == 7) n = 8;"))
        self.assertEqual(row["verdict"], "PARITY_FAILED")
        self.assertIn("case #1 (7)", row["error"])

    def test_a_changed_error_path_fails_parity(self):
        self._hunt([""])
        broken = _source(2000).replace("return 2;", "return 3;")
        row = self._iterate(broken)
        self.assertEqual(row["verdict"], "PARITY_FAILED")
        self.assertIn("exits 3", row["error"])

    def test_nondeterministic_case_is_rejected_at_hunt(self):
        (self.repo / "prog.c").write_text(_source(2000, '#include <time.h>\n    if (n == 5) printf("%ld\\n", (long)clock() + (long)&n);'))
        subprocess.run(self.build, shell=True, cwd=self.repo, check=True)
        with self.assertRaises(ValueError) as ctx:
            self._hunt(["5"])
        self.assertIn("different output", str(ctx.exception))

    @unittest.skipUnless(strace_available(), "needs strace")
    def test_disk_cache_is_caught_before_timing(self):
        self._hunt([])
        memo = 'FILE *memo = fopen("memo.txt", "a"); if (memo) { fputs("x", memo); fclose(memo); }'
        row = self._iterate(_source(2000, memo))
        self.assertEqual(row["verdict"], "UNTRACKED_FILE_ACCESS")
        self.assertIn("memo.txt", row["error"])
        self.assertIsNone(row["abba"])
        row = self._iterate(_source(2000, memo.replace('"x"', '"yy"')), allow_file_access=["*/memo.txt"])
        self.assertNotEqual(row["verdict"], "UNTRACKED_FILE_ACCESS")
        self.assertIsNotNone(row["file_access"], row["verdict"])
        self.assertTrue(row["file_access"]["available"])
        self.assertEqual(row["file_access"]["findings"], [])


class FileAccessParseTests(unittest.TestCase):
    def test_parse_and_compare(self):
        trace = "\n".join([
            '101 openat(AT_FDCWD</w>, "in.txt", O_RDONLY) = 3</w/in.txt>',
            '101 openat(AT_FDCWD</w>, "missing", O_RDONLY) = -1 ENOENT (No such file or directory)',
            '101 openat(AT_FDCWD</w>, "out.txt", O_WRONLY|O_CREAT|O_TRUNC, 0644 <unfinished ...>',
            '102 openat(AT_FDCWD</w>, "/proc/self/maps", O_RDONLY) = 4</proc/1/maps>',
            '101 <... openat resumed>) = 5</w/out.txt>',
            '101 unlinkat(AT_FDCWD</w>, "tmp/x", 0) = 0',
            '101 openat(AT_FDCWD</w>, "/build/prog.data", O_RDONLY) = 6</build/prog.data>',
        ])
        access = parse_strace(trace, Path("/w"))
        self.assertEqual(access["/w/in.txt"], "r")
        self.assertEqual(access["/w/out.txt"], "w")
        self.assertEqual(access["/w/tmp/x"], "w")
        self.assertNotIn("/w/missing", access)
        base = {"/w/in.txt": "r", "/w/out.txt": "w", "/frozen/prog.data": "r", "/proc/1/maps": "r"}
        findings = compare_file_access(base, access, base_exe=Path("/frozen/prog"), cand_exe=Path("/build/prog"))
        self.assertEqual(findings, [{"path": "/w/tmp/x", "candidate": "w", "baseline": "none"}])
        upgraded = compare_file_access({"/w/in.txt": "r"}, {"/w/in.txt": "w"}, base_exe=Path("/a/p"),
                                       cand_exe=Path("/b/p"))
        self.assertEqual(upgraded, [{"path": "/w/in.txt", "candidate": "w", "baseline": "r"}])
        self.assertEqual(compare_file_access({}, {"/w/lut.bin": "r"}, base_exe=Path("/a/p"), cand_exe=Path("/b/p"),
                                             allow=["*.bin"]), [])


@unittest.skipUnless(shutil.which("sh"), "needs sh")
class TimedOutputTests(unittest.TestCase):
    def test_candidate_output_must_match_in_timed_runs(self):
        expected = hashlib.sha256(b"a\n").hexdigest()
        same = run_abba_comparison(["sh", "-c", "echo a"], ["sh", "-c", "echo a"], rounds=2,
                                   expected_stdout_sha256=expected)
        self.assertNotEqual(same.verdict, "TIMED_OUTPUT_CHANGED")
        changed = run_abba_comparison(["sh", "-c", "echo a"], ["sh", "-c", "echo b"], rounds=2,
                                      expected_stdout_sha256=expected)
        self.assertEqual(changed.verdict, "TIMED_OUTPUT_CHANGED")
        self.assertFalse(changed.ok)


if __name__ == "__main__":
    unittest.main()
