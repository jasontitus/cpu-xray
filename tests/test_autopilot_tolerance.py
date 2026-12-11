"""End-to-end tests for typed stdout tolerance, build-recipe parity, and PR dossier export."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from cpu_xray.autopilot import confirm_session, hunt_command, iterate_session
from cpu_xray.cli import main as cli_main
from cpu_xray.pr_dossier import export_pr_dossier
from cpu_xray.profiler import ABBAResult

_PROGRAM = """\
#include <stdio.h>

static volatile double sink;

int main(void) {
    double v = __VALUE__;
    for (long i = 0; i < 2000000; i++) sink += (double)(i & 7);
    printf("value=%.9f\\n", v);
    return 0;
}
"""

_MAKEFILE = """CC ?= cc
CFLAGS ?= -O2

prog: prog.c
\t$(CC) $(CFLAGS) -o prog prog.c
"""


def _good_uncertainty(rounds: int = 5, ratio: float = 4.0) -> dict:
    return {
        "available": True,
        "method": "paired_round_percentile_bootstrap",
        "confidence_level": 0.95,
        "rounds": rounds,
        "wall": {"ratio": ratio, "lower": 3.5, "upper": 4.5},
        "cycles": {"ratio": ratio, "lower": 3.5, "upper": 4.5},
    }


_CHECKED = {"available": True, "findings": [], "reason": ""}


def _fake_good_abba(*, rounds: int = 5) -> ABBAResult:
    return ABBAResult(
        ok=True, rounds=rounds, baseline_label="incumbent", candidate_label="iter",
        baseline_median_ms=100.0, candidate_median_ms=25.0,
        wall_speedup=4.0, cycle_reduction_ratio=4.0,
        instruction_ratio_cand_over_base=0.10,
        baseline_ipc=2.0, candidate_ipc=2.5,
        min_pcore_share=0.99, noise_cv_pct=1.0, verdict="VERIFIED_FASTER",
        fixed_work=True, pmu_ok=True, residency_known=True, quiet_for_timing=True,
        uncertainty=_good_uncertainty(rounds=rounds),
    )


@unittest.skipUnless(
    shutil.which("cc") and shutil.which("make") and shutil.which("git"),
    "requires cc, make, git",
)
class ToleranceLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cpu-xray-tol-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "prog.c").write_text(_PROGRAM.replace("__VALUE__", "1.0"), encoding="utf-8")
        (self.repo / "Makefile").write_text(_MAKEFILE, encoding="utf-8")
        self._git("init")
        self._git("add", "prog.c", "Makefile")
        self._git("commit", "-m", "initial")
        subprocess.run(["make", "prog"], cwd=str(self.repo), check=True, capture_output=True)
        self.work = self.root / "work"
        self.work.mkdir()

    def _git(self, *args: str) -> None:
        subprocess.run(
            ["git", *args], cwd=str(self.repo), check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"},
        )

    def _write(self, value: str) -> None:
        path = self.repo / "prog.c"
        path.write_text(_PROGRAM.replace("__VALUE__", value), encoding="utf-8")
        # make compares second-granularity mtimes on macOS; force a visible bump.
        future = time.time() + 2.0
        os.utime(path, (future, future))

    def test_tolerance_recipe_and_dossier_end_to_end(self) -> None:
        sess = hunt_command(
            [str(self.repo / "prog")], output=self.root / "session",
            cwd=self.work, sample_seconds=1,
        )
        self.assertTrue(sess["ok"])
        sdir = Path(sess["session_dir"])
        self.assertEqual(sess["session"]["build_cmd"], "make -j prog")
        self.assertIsNotNone(sess["session"]["build_cmd_sha256"])

        # 1. A 1e-7 numeric drift fails byte-exact parity and reverts.
        self._write("1.0000001")
        failed = iterate_session(
            sdir, hypothesis="tiny numeric drift", rounds=5, revert_on_reject=True)
        self.assertFalse(failed["accepted"])
        self.assertEqual(failed["verdict"], "PARITY_FAILED")
        self.assertEqual(failed["correctness_mode"], "byte_exact")

        # 2. The same drift passes under an explicit rtol and records evidence.
        self._write("1.0000001")
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            accepted = iterate_session(
                sdir, hypothesis="tiny numeric drift", rounds=5,
                tolerance={"stdout": {"rtol": 1e-5}}, promote=True,
            )
        self.assertTrue(accepted["accepted"])
        self.assertEqual(accepted["correctness_mode"], "typed_tolerance")
        self.assertIsNotNone(accepted["tolerance_evidence"])
        self.assertGreater(accepted["tolerance_evidence"]["rel"], 0.0)
        self.assertFalse(accepted["build_recipe_changed"])

        # 3. A build-recipe change cannot be promoted silently.
        self._write("1.0000002")
        with self.assertRaisesRegex(ValueError, "allow-build-change"):
            iterate_session(
                sdir, hypothesis="flag drift", rounds=5,
                build_cmd='CFLAGS="-O1" make -j prog',
                tolerance={"stdout": {"rtol": 1e-5}}, promote=True,
            )
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            changed = iterate_session(
                sdir, hypothesis="flag drift", rounds=5,
                build_cmd='CFLAGS="-O1" make -j prog',
                tolerance={"stdout": {"rtol": 1e-5}}, promote=True,
                allow_build_change=True,
            )
        self.assertTrue(changed["accepted"])
        self.assertTrue(changed["build_recipe_changed"])
        self.assertTrue(changed["promoted"])

        # 3b. Reverting to the baseline recipe is also a drift relative to the incumbent.
        self._write("1.0000004")
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            back = iterate_session(
                sdir, hypothesis="back to baseline recipe", rounds=5,
                tolerance={"stdout": {"rtol": 1e-5}},
            )
        self.assertTrue(back["build_recipe_changed"])
        self.assertFalse(back["promoted"])

        # 4. Confirmation gates: exact mode fails, recipe drift blocks SHIP_READY,
        #    and explicit tolerance + recipe acknowledgement reaches SHIP_READY.
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            exact = confirm_session(sdir, rounds=5, allow_build_change=True)
        self.assertFalse(exact["primary"]["parity_ok"])
        self.assertEqual(exact["correctness_mode"], "byte_exact")

        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            confounded = confirm_session(
                sdir, rounds=5, tolerance={"stdout": {"rtol": 1e-5}})
        self.assertFalse(confounded["ship_ready"])
        self.assertTrue(confounded["build_recipe"]["changed"])
        self.assertFalse(confounded["build_recipe"]["change_allowed"])

        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()), \
                mock.patch("cpu_xray.autopilot.check_file_access", return_value=_CHECKED):
            shipped = confirm_session(
                sdir, rounds=5, tolerance={"stdout": {"rtol": 1e-5}},
                allow_build_change=True,
            )
        self.assertTrue(shipped["ship_ready"])
        self.assertEqual(shipped["correctness_mode"], "typed_tolerance")
        self.assertIsNotNone(shipped["tolerance_evidence"])
        self.assertTrue(shipped["build_recipe"]["change_allowed"])

        # 5. The dossier reflects the shipped report and stays path-sanitized.
        self._write("1.0000003")
        out = self.root / "pr"
        dossier = export_pr_dossier(sdir, out)
        summary = Path(dossier["summary_path"]).read_text(encoding="utf-8")
        self.assertIn("SHIP_READY", summary)
        self.assertIn("typed_tolerance", summary)
        self.assertNotIn(str(sdir), summary)
        self.assertNotIn(str(self.root), summary)
        self.assertTrue((out / "candidate.patch").is_file())
        self.assertIn("prog.c", (out / "candidate.patch").read_text(encoding="utf-8"))

        cli_out = self.root / "pr_cli"
        self.assertEqual(cli_main(["report", str(sdir), "--export-pr", str(cli_out), "--json"]), 0)
        self.assertTrue((cli_out / "PR_SUMMARY.md").is_file())

    def test_tolerance_rejects_allow_different_output_and_bad_schema(self) -> None:
        sess = hunt_command(
            [str(self.repo / "prog")], output=self.root / "session2",
            cwd=self.work, sample_seconds=1,
        )
        sdir = Path(sess["session_dir"])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            iterate_session(
                sdir, rounds=5, verify_cmd="true",
                allow_different_output=True,
                tolerance={"stdout": {"rtol": 1e-5}},
            )
        with self.assertRaises(ValueError):
            iterate_session(sdir, rounds=5, tolerance={"stdout": {"rtol": -1}})
        with self.assertRaises(ValueError):
            confirm_session(sdir, rounds=5, tolerance={"stdout": {}})


if __name__ == "__main__":
    unittest.main()
