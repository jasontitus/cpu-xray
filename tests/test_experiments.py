"""Persistent evidence and selection safety for multi-case experiment matrices."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import cli
from cpu_xray.experiments import run_experiment_matrix
from cpu_xray.profiler import ABBAResult, ExecSample


def measurement(ratio=1.05, lower=1.03, verdict="VERIFIED_FASTER"):
    return ABBAResult(
        ok=True, rounds=5, baseline_label="baseline", candidate_label="candidate",
        baseline_median_ms=ratio, candidate_median_ms=1, wall_speedup=ratio,
        cycle_reduction_ratio=ratio, instruction_ratio_cand_over_base=1,
        baseline_ipc=1, candidate_ipc=1, min_pcore_share=1, noise_cv_pct=0.1,
        verdict=verdict, pmu_ok=True, residency_known=True, quiet_for_timing=True,
        fixed_work=True, uncertainty={"available": True, "confidence_level": 0.95,
            "rounds": 5, "method": "paired_round_percentile_bootstrap",
            "wall": {"ratio": ratio, "lower": lower, "upper": ratio + 0.01},
            "cycles": {"ratio": ratio, "lower": lower, "upper": ratio + 0.01}},
    )


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        program = (f"#!{sys.executable}\n"
                   "import hashlib, pathlib, sys\n"
                   "print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())\n")
        for name in ("base", "cand", "other"):
            path = self.root / name
            path.write_text(program)
            path.chmod(0o755)
        (self.root / "source.rs").write_text("fn decode() {}\n")
        (self.root / "input.bin").write_bytes(b"deterministic input\x00\xff")
        self.spec = {
            "version": 1, "fixed_work": True, "rounds": 5, "wait_quiet_seconds": 0,
            "baseline": {"binary": "base", "sources": ["source.rs"]},
            "candidates": [{"id": "candidate", "binary": "cand", "sources": ["source.rs"],
                            "hypothesis": "Reduce dependency depth."}],
            "cases": [{"id": "first", "input": "input.bin", "args": ["{input}"],
                       "verify_args": ["{input}"]}],
        }
        self.manifest = self.root / "experiment.json"
        self.bundle = self.root / "bundle"
        self.runner = patch("cpu_xray.experiments.run_abba_comparison")
        self.run_abba = self.runner.start()
        self.addCleanup(self.runner.stop)
        self.run_abba.return_value = measurement()

    def run_matrix(self):
        self.manifest.write_text(json.dumps(self.spec))
        return run_experiment_matrix(self.manifest, self.bundle)

    def test_attested_work_reports_measured_cost_without_changing_selection(self):
        self.spec["cases"][0]["work"] = {"bytes_per_operation": 10, "operations": 20}
        measured = measurement()
        measured.samples = [
            ExecSample(label=role, exit_code=0, wall_ms=2, cycles=cycles,
                       instructions=8000, ipc=2, pcore_cycle_share=1,
                       energy_mj=None, peak_rss_mb=1, pmu_ok=True)
            for role, cycles in (("baseline", 4000), ("candidate", 2000))
        ]
        self.run_abba.return_value = measured
        report = self.run_matrix()
        self.assertEqual(report["accepted_candidate"], "candidate")
        metrics = report["confirmation"][0]["normalized_work"]
        self.assertEqual(metrics["roles"]["baseline"]["median"]["cycles_per_byte"], 20)
        self.assertEqual(metrics["roles"]["candidate"]["median"]["cycles_per_byte"], 10)

    def test_invalid_work_fails_before_running_workload(self):
        self.spec["cases"][0]["work"] = {"bytes_per_operation": 10, "operations": 0}
        with self.assertRaises(ValueError):
            self.run_matrix()
        self.run_abba.assert_not_called()
        self.assertFalse(self.bundle.exists())

    def test_winner_is_frozen_then_independently_confirmed(self):
        self.spec["cases"].append({**self.spec["cases"][0], "id": "second"})
        report = self.run_matrix()
        self.assertEqual(report["accepted_candidate"], "candidate")
        self.assertEqual(self.run_abba.call_count, 4)
        self.assertEqual(len(report["confirmation"]), 2)
        for call in self.run_abba.call_args_list:
            self.assertTrue(call.kwargs["control"])
            self.assertTrue(call.kwargs["fixed_work"])
            self.assertTrue(Path(call.args[0][0]).is_relative_to(self.bundle))
            self.assertTrue(Path(call.args[0][1]).is_relative_to(self.bundle))
        (self.root / "input.bin").write_bytes(b"changed original")
        self.assertEqual((self.bundle / "inputs/first/input.bin").read_bytes(), b"deterministic input\x00\xff")
        saved = json.loads((self.bundle / "results.json").read_text())
        self.assertEqual(saved["accepted_candidate"], "candidate")
        self.assertTrue(all(len(record["sha256"]) == 64 for record in saved["files"]))

    def test_freezing_preserves_symlink_invocation_basename(self):
        program = (f"#!{sys.executable}\n"
                   "import hashlib, pathlib, sys\n"
                   "assert pathlib.Path(sys.argv[0]).name == 'decode-only'\n"
                   "print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())\n")
        for name in ("base", "cand"):
            (self.root / name).write_text(program)
            directory = self.root / (name + "-entry")
            directory.mkdir()
            (directory / "decode-only").symlink_to(self.root / name)
        self.spec["baseline"]["binary"] = "base-entry/decode-only"
        self.spec["candidates"][0]["binary"] = "cand-entry/decode-only"
        report = self.run_matrix()
        self.assertEqual(report["accepted_candidate"], "candidate")
        for row in report["screening"] + report["confirmation"]:
            self.assertTrue(row["parity_passed"])
            for check in row["verification"].values():
                self.assertEqual(Path(check["command"][0]).name, "decode-only")
                self.assertEqual(check["exit_code"], 0)

    def test_failed_confirmation_never_promotes_runner_up(self):
        self.spec["candidates"].append({**self.spec["candidates"][0], "id": "runner-up", "binary": "other"})
        self.run_abba.side_effect = [measurement(1.08), measurement(1.04),
                                     measurement(1.0, 0.99, "NEAR_PARITY")]
        report = self.run_matrix()
        self.assertEqual(report["selected_candidate"], "candidate")
        self.assertIsNone(report["accepted_candidate"])
        self.assertEqual(self.run_abba.call_count, 3)
        self.assertEqual(report["confirmation"][0]["candidate"], "candidate")

    def test_one_regressing_case_rejects_aggregate_winner(self):
        self.spec["cases"].append({**self.spec["cases"][0], "id": "regressing"})
        self.run_abba.side_effect = [measurement(1.2), measurement(0.95, 0.94, "REGRESSION")]
        report = self.run_matrix()
        self.assertIsNone(report["selected_candidate"])
        self.assertEqual(report["confirmation"], [])
        self.assertEqual(len(report["screening"]), 2)

    def test_small_allowed_losses_cannot_outweigh_one_winning_case(self):
        self.spec["cases"] += [{**self.spec["cases"][0], "id": f"loss-{index}"}
                               for index in range(3)]
        self.run_abba.side_effect = [measurement(1.03, 1.02)] + [
            measurement(0.985, 0.982, "NEAR_PARITY") for _ in range(3)
        ]
        report = self.run_matrix()
        self.assertIsNone(report["selected_candidate"])
        self.assertEqual(report["confirmation"], [])
        self.assertEqual(self.run_abba.call_count, 4)

    def test_uncertain_neutral_case_prevents_acceptance(self):
        self.run_abba.return_value = measurement(1.05, 0.97)
        report = self.run_matrix()
        self.assertIsNone(report["selected_candidate"])
        self.assertEqual(self.run_abba.call_count, 1)

    def test_wrong_output_is_preserved_and_never_timed(self):
        (self.root / "cand").write_text(f"#!{sys.executable}\nprint('wrong output')\n")
        report = self.run_matrix()
        self.assertFalse(report["screening"][0]["parity_passed"])
        self.assertIn("wrong output", report["screening"][0]["verification"]["candidate"]["stdout"])
        self.assertIsNone(report["accepted_candidate"])
        self.run_abba.assert_not_called()

    def test_empty_regex_match_set_cannot_pass_parity(self):
        self.spec["cases"][0]["parity_pattern"] = "not present"
        report = self.run_matrix()
        self.assertFalse(report["screening"][0]["parity_passed"])
        self.run_abba.assert_not_called()

    def test_verification_timeout_is_saved_without_timing(self):
        with patch("cpu_xray.experiments._exec_runner", side_effect=subprocess.TimeoutExpired("bench", 1)):
            report = self.run_matrix()
        self.assertEqual(report["screening"][0]["verification"]["candidate"]["error"], "verification timeout")
        self.run_abba.assert_not_called()

    def test_frozen_input_mutation_invalidates_bundle(self):
        def corrupt(*args, **kwargs):
            Path(args[0][1]).write_bytes(b"mutated")
            return measurement()
        self.run_abba.side_effect = corrupt
        with self.assertRaisesRegex(ValueError, "Frozen evidence changed"):
            self.run_matrix()
        saved = json.loads((self.bundle / "results.json").read_text())
        self.assertEqual(saved["status"], "failed")
        self.assertIsNone(saved["accepted_candidate"])
        row = saved["screening"][0]
        self.assertEqual(row["measurement"]["wall_speedup"], 1.05)
        self.assertFalse(row["integrity_verified"])

    def test_late_integrity_failure_clears_selected_acceptance(self):
        from cpu_xray import experiments

        digest = experiments._digest
        confirmed_checks = 0

        def change_after_confirmation(path):
            nonlocal confirmed_checks
            report_path = self.bundle / "results.json"
            if report_path.exists():
                saved = json.loads(report_path.read_text())
                if saved["confirmation"] and saved["confirmation"][0]["integrity_verified"]:
                    confirmed_checks += 1
                    if confirmed_checks == 1:
                        return "changed"
            return digest(path)

        with patch.object(experiments, "_digest", side_effect=change_after_confirmation):
            with self.assertRaisesRegex(ValueError, "Frozen evidence changed"):
                self.run_matrix()
        saved = json.loads((self.bundle / "results.json").read_text())
        self.assertEqual(saved["selected_candidate"], "candidate")
        self.assertIsNone(saved["accepted_candidate"])
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["confirmation"][0]["measurement"]["wall_speedup"], 1.05)

    def test_verification_launch_failure_preserves_prior_output(self):
        from cpu_xray import experiments

        execute = experiments._exec_runner
        calls = 0

        def fail_candidate(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("candidate cannot execute")
            return execute(*args, **kwargs)

        with patch.object(experiments, "_exec_runner", side_effect=fail_candidate):
            with self.assertRaisesRegex(OSError, "candidate cannot execute"):
                self.run_matrix()
        saved = json.loads((self.bundle / "results.json").read_text())
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["screening"][0]["verification"]["baseline"]["exit_code"], 0)
        self.assertFalse(saved["screening"][0]["integrity_verified"])
        self.run_abba.assert_not_called()

    def test_existing_bundle_is_not_overwritten(self):
        self.bundle.mkdir()
        (self.bundle / "keep").write_text("existing evidence")
        with self.assertRaises(FileExistsError):
            self.run_matrix()
        self.assertEqual((self.bundle / "keep").read_text(), "existing evidence")
        self.run_abba.assert_not_called()

    def test_invalid_case_ids_and_short_rounds_are_rejected_before_freezing(self):
        for key, value in (("rounds", 4), ("confirmation_rounds", 0)):
            with self.subTest(key=key):
                self.spec[key] = value
                with self.assertRaises(ValueError):
                    self.run_matrix()
                del self.spec[key]
        self.spec["cases"][0]["id"] = "../escape"
        with self.assertRaises(ValueError):
            self.run_matrix()
        self.assertFalse(self.bundle.exists())

    def test_case_colliding_candidate_names_cannot_overwrite_baseline(self):
        self.spec["candidates"][0]["id"] = "Baseline"
        with self.assertRaisesRegex(ValueError, "case-insensitively unique"):
            self.run_matrix()
        self.assertFalse(self.bundle.exists())
        self.run_abba.assert_not_called()

    def test_case_colliding_input_ids_are_rejected_before_freezing(self):
        self.spec["cases"].append({**self.spec["cases"][0], "id": "FIRST"})
        with self.assertRaisesRegex(ValueError, "Case IDs must be case-insensitively unique"):
            self.run_matrix()
        self.assertFalse(self.bundle.exists())
        self.run_abba.assert_not_called()

    def test_profile_and_explicit_debug_file_are_not_silently_combined(self):
        self.spec["baseline"].update({"profile": "capture.json", "debug_file": "explicit.dwarf"})
        with self.assertRaisesRegex(ValueError, "Choose profile or debug_file"):
            self.run_matrix()
        self.assertFalse(self.bundle.exists())
        self.run_abba.assert_not_called()

    def test_profile_mismatch_is_preserved_as_failure(self):
        (self.root / "profile.json").write_text(json.dumps({"sampled_code": {"artifact_sha256": "wrong"}}))
        self.spec["baseline"]["profile"] = "profile.json"
        with self.assertRaisesRegex(ValueError, "does not match frozen executable"):
            self.run_matrix()
        self.assertEqual(json.loads((self.bundle / "results.json").read_text())["status"], "failed")
        self.run_abba.assert_not_called()

    def test_profile_and_debug_remain_usable_after_originals_are_removed(self):
        debug = self.root / "original.dwarf"
        debug.write_bytes(b"retained debug identity")
        profile = {"mode": "xctrace:instructions", "sampled_code": {
            "artifact_path": str(self.root / "base"),
            "artifact_sha256": hashlib.sha256((self.root / "base").read_bytes()).hexdigest(),
            "debug_artifact_path": str(debug),
            "debug_artifact_sha256": hashlib.sha256(debug.read_bytes()).hexdigest(),
        }}
        original = self.root / "profile.json"
        original.write_text(json.dumps(profile))
        self.spec["baseline"]["profile"] = "profile.json"
        self.run_matrix()
        original.unlink()
        debug.unlink()
        (self.root / "base").unlink()
        frozen = json.loads((self.bundle / "artifacts/baseline/profile.json").read_text())
        self.assertEqual(Path(frozen["sampled_code"]["debug_artifact_path"]).read_bytes(),
                         b"retained debug identity")
        self.assertEqual(hashlib.sha256(Path(frozen["sampled_code"]["artifact_path"]).read_bytes()).hexdigest(),
                         profile["sampled_code"]["artifact_sha256"])
        retained = json.loads((self.bundle / "artifacts/baseline/profile-original.json").read_text())
        self.assertEqual(retained, profile)

    def test_failed_aa_control_prevents_confirmation(self):
        self.run_abba.return_value = measurement()
        self.run_abba.return_value.ok = False
        self.run_abba.return_value.verdict = "CONTROL_FAILED"
        report = self.run_matrix()
        self.assertIsNone(report["selected_candidate"])
        self.assertEqual(report["screening"][0]["measurement"]["verdict"], "CONTROL_FAILED")
        self.assertEqual(self.run_abba.call_count, 1)

    def test_cli_outputs_rejected_experiment_without_claiming_winner(self):
        self.run_abba.return_value = measurement(1.0, 0.99, "NEAR_PARITY")
        self.manifest.write_text(json.dumps(self.spec))
        output, error = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            status = cli.main(["experiment", str(self.manifest), "--output", str(self.bundle)])
        self.assertEqual((status, error.getvalue()), (0, ""))
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "completed")
        self.assertIsNone(result["accepted_candidate"])


if __name__ == "__main__":
    unittest.main()
