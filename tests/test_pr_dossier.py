"""Tests for the read-only PR dossier exporter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

from cpu_xray.pr_dossier import export_pr_dossier


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=str(repo), check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"},
    )


def _write_session(root: Path, *, with_confirm: bool) -> Path:
    sdir = root / "session"
    sdir.mkdir()
    (sdir / "session.json").write_text(json.dumps({
        "version": 1,
        "session_name": "session",
        "cwd": str(root / "work"),
        "original_argv": [str(root / "repo" / "tool"), "x.txt"],
        "frozen_baseline_sha256": "a" * 64,
        "repo": str(root / "repo"),
        "git_root": str(root / "repo"),
        "build_cmd": "make -j tool",
    }), encoding="utf-8")
    (sdir / "history.json").write_text(json.dumps([{
        "iter": 1, "verdict": "ACCEPTED", "accepted": True,
        "wall_speedup": 2.0, "cycle_reduction_ratio": 2.1, "instruction_ratio": 0.5,
        "hypothesis": "tighten loop", "changed_files": ["tool.c"],
    }]), encoding="utf-8")
    if with_confirm:
        confirm_dir = sdir / "confirm"
        confirm_dir.mkdir()
        (confirm_dir / "confirm_report.json").write_text(json.dumps({
            "ok": True,
            "ship_ready": True,
            "candidate_sha256": "b" * 64,
            "candidate_source": "promoted_iter_1",
            "correctness_mode": "typed_tolerance",
            "tolerance": {"stdout": {"rtol": 1e-5, "max_ulp": 1}},
            "tolerance_evidence": {"abs": 1e-7, "rel": 1e-7, "ulp": 1},
            "build_recipe": {"changed": False, "change_allowed": False,
                             "baseline_sha256": "c" * 64, "candidate_sha256": "c" * 64},
            "primary": {
                "parity_ok": True, "passed": True, "error": None,
                "abba": {
                    "ok": True, "wall_speedup": 2.0, "cycle_reduction_ratio": 2.1,
                    "instruction_ratio_cand_over_base": 0.5,
                    "baseline_median_ms": 100.0, "candidate_median_ms": 50.0,
                    "baseline_ipc": 2.0, "candidate_ipc": 2.5,
                    "noise_cv_pct": 1.0, "min_pcore_share": 0.99,
                    "verdict": "VERIFIED_FASTER",
                    "uncertainty": {
                        "wall": {"lower": 1.9, "upper": 2.1},
                        "cycles": {"lower": 1.9, "upper": 2.1},
                    },
                },
            },
            "held_out": [{
                "args_str": "y.txt", "parity_ok": True, "passed": True,
                "wall_speedup": 1.5, "cycle_reduction_ratio": 1.6,
                "verdict": "HELD_OUT_FASTER",
            }],
            "tests": [{"command": "pytest -q", "passed": True, "exit_code": 0, "wall_ms": 12.0}],
            "advisories": ["Warm-cache execution measured."],
        }), encoding="utf-8")
    return sdir


class PrDossierTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "tool.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
        (self.repo / "other.c").write_text("int other(void) { return 0; }\n", encoding="utf-8")
        _git(self.repo, "init")
        _git(self.repo, "add", "tool.c", "other.c")
        _git(self.repo, "commit", "-m", "initial")
        (self.repo / "tool.c").write_text("int main(void) { return 1; }\n", encoding="utf-8")
        (self.repo / "other.c").write_text("int other(void) { return 1; }\n", encoding="utf-8")

    def test_exports_patch_and_sanitized_summary(self):
        sdir = _write_session(self.root, with_confirm=True)
        out = self.root / "pr"
        result = export_pr_dossier(sdir, out)
        self.assertTrue(result["ok"])
        summary = Path(result["summary_path"]).read_text(encoding="utf-8")
        patch = Path(result["patch_path"]).read_text(encoding="utf-8")
        self.assertIn("SHIP_READY", summary)
        self.assertIn("typed_tolerance", summary)
        self.assertIn("2.000x", summary)
        self.assertIn("tool.c", patch)
        self.assertNotIn("other.c", patch)  # scoped to iteration history
        self.assertIn("Patch limited to files recorded", summary)
        self.assertNotIn(str(sdir), summary)
        self.assertNotIn(str(self.root), summary)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(Path(result["summary_path"]).stat().st_mode), 0o600)

    def test_stale_confirmation_is_flagged(self):
        sdir = _write_session(self.root, with_confirm=True)
        session = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
        session["incumbent_sha256"] = "d" * 64
        (sdir / "session.json").write_text(json.dumps(session), encoding="utf-8")
        result = export_pr_dossier(sdir, self.root / "pr_stale")
        summary = Path(result["summary_path"]).read_text(encoding="utf-8")
        self.assertEqual(result["verdict"], "STALE_CONFIRMATION")
        self.assertIn("predates the current promoted candidate", summary)

    def test_prefers_promoted_patch_when_history_is_empty(self):
        sdir = _write_session(self.root, with_confirm=False)
        (sdir / "history.json").write_text("[]", encoding="utf-8")
        best = sdir / "best"
        best.mkdir()
        (best / "promoted.patch").write_text(
            "diff --git a/tool.c b/tool.c\n--- a/tool.c\n+++ b/tool.c\n", encoding="utf-8")
        result = export_pr_dossier(sdir, self.root / "pr_promoted")
        patch = Path(result["patch_path"]).read_text(encoding="utf-8")
        self.assertIn("tool.c", patch)
        self.assertNotIn("other.c", patch)

    def test_history_only_session_omits_patch_when_no_git_root(self):
        sdir = _write_session(self.root, with_confirm=False)
        session = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
        session["git_root"] = None
        (sdir / "session.json").write_text(json.dumps(session), encoding="utf-8")
        out = self.root / "pr2"
        result = export_pr_dossier(sdir, out)
        self.assertIsNone(result["patch_path"])
        summary = Path(result["summary_path"]).read_text(encoding="utf-8")
        self.assertIn("ACCEPTED (unconfirmed)", summary)
        self.assertIn("No `confirm` report", summary)

    def test_refuses_existing_output_symlink_and_nesting(self):
        sdir = _write_session(self.root, with_confirm=True)
        existing = self.root / "exists"
        existing.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_pr_dossier(sdir, existing)
        link = self.root / "link"
        link.symlink_to(existing)
        with self.assertRaisesRegex(ValueError, "symlink"):
            export_pr_dossier(sdir, link)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            export_pr_dossier(sdir, sdir / "nested")
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_pr_dossier(sdir, self.root)

    def test_rejects_bad_target_relpath(self):
        sdir = _write_session(self.root, with_confirm=True)
        for bad in ("/abs/path.c", "../escape.c", "a/../../b.c"):
            with self.assertRaises(ValueError, msg=bad):
                export_pr_dossier(sdir, self.root / ("out-" + str(abs(hash(bad)))), target_relpath=bad)

    def test_rolls_back_partial_output_on_write_failure(self):
        sdir = _write_session(self.root, with_confirm=True)
        out = self.root / "pr3"
        with mock.patch("cpu_xray.pr_dossier._write_private", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                export_pr_dossier(sdir, out)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
