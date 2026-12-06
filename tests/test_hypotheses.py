"""Consumer-visible safety cases for diagnostic search and held-out evaluation."""
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import shutil
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray.experiments import run_experiment_matrix
from cpu_xray.hypotheses import (
    _classify, evaluate_search, load_experiment_history, rank_hypotheses, run_probe_manifest,
)
from cpu_xray.profiler import ABBAResult, ExecSample
from cpu_xray.workload import analyze_workload, import_telemetry


def measurement(ratio=1.1, *, lower=None, upper=None, controls=True):
    lower = ratio - 0.01 if lower is None else lower
    upper = ratio + 0.01 if upper is None else upper
    samples = []
    for index in range(20):
        baseline = (index % 4 in (0, 3)) == (index // 4 % 2 == 0)
        cost = ratio if baseline else 1
        samples.append(ExecSample(
            label="baseline" if baseline else "candidate", exit_code=0,
            wall_ms=cost, cycles=int(cost * 100000), instructions=100000,
            ipc=1, pcore_cycle_share=1, energy_mj=None, peak_rss_mb=1,
            pmu_ok=True, residency_known=True,
        ))
    result = ABBAResult(
        ok=True, rounds=5, baseline_label="baseline", candidate_label="candidate",
        baseline_median_ms=ratio, candidate_median_ms=1, wall_speedup=ratio,
        cycle_reduction_ratio=ratio, instruction_ratio_cand_over_base=1,
        baseline_ipc=1, candidate_ipc=1, min_pcore_share=1, noise_cv_pct=0.1,
        verdict="VERIFIED_FASTER" if ratio > 1.02 else "REGRESSION" if ratio < 0.98 else "NEAR_PARITY",
        pmu_ok=True, residency_known=True, quiet_for_timing=True, fixed_work=True,
        samples=samples, uncertainty={"available": True, "confidence_level": 0.95,
            "rounds": 5, "method": "paired_round_percentile_bootstrap",
            "wall": {"ratio": ratio, "lower": lower, "upper": upper},
            "cycles": {"ratio": ratio, "lower": lower, "upper": upper}},
    )
    if controls:
        result.controls = [measurement(1, controls=False), measurement(1, controls=False)]
    return result


class HypothesisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scope = {"cpu": "test-cpu", "platform": platform.platform(),
                      "compiler": "test-compiler", "workload": "workload-a"}
        (self.root / "base").write_text("baseline executable")
        (self.root / "candidate").write_text("intervention executable")
        (self.root / "source.c").write_text("int main(void) { return 0; }")
        (self.root / "input").write_bytes(b"hello")
        self.prediction = {"metric": "cycles", "direction": "decrease", "threshold": 0.05}

    def manifest(self):
        return {"version": 1, "fixed_work": True, "fingerprint": self.scope,
            "hypothesis": {"id": "remove-copy", "statement": "Removing the copy reduces cost by five percent", "family": "copy"},
            "prediction": self.prediction,
            "independent_variable": {"name": "copy pass", "kind": "code", "baseline": "two passes", "intervention": "one pass"},
            "baseline": {"binary": "base", "sources": ["source.c"]},
            "intervention": {"binary": "candidate", "sources": ["source.c"]},
            "cases": [{"id": "small", "input": "input", "args": ["{input}", "10"],
                       "intervention_args": ["{input}", "10"],
                       "work": {"operations": 10, "bytes_per_operation": 5},
                       "intervention_work": {"operations": 10, "bytes_per_operation": 5}}]}

    def probe(self, spec=None, result=None, name="probe"):
        path = self.root / (name + ".json")
        path.write_text(json.dumps(self.manifest() if spec is None else spec))
        with patch("cpu_xray.hypotheses.run_abba_comparison", return_value=result or measurement()) as run:
            report = run_probe_manifest(path, self.root / name)
        return report, run

    def experiment(self, name="experiment", ratio=1.1, scope=None, second=False, input_bytes=None):
        directory = self.root / name
        directory.mkdir()
        for filename in ("base", "candidate", "source.c", "input"):
            (directory / filename).write_text(name + filename)
        if input_bytes is not None:
            (directory / "input").write_bytes(input_bytes)
        spec = {"version": 1, "fixed_work": True, "fingerprint": scope or self.scope,
                "baseline": {"binary": "base", "sources": ["source.c"]},
                "candidates": [{"id": "copy", "binary": "candidate", "sources": ["source.c"],
                                "hypothesis": "Remove redundant copy", "family": "copy"}],
                "cases": [{"id": "one", "input": "input", "args": ["{input}"], "verify_args": ["{input}"]}]}
        if second:
            spec["candidates"].append({**spec["candidates"][0], "id": "other"})
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps(spec))
        with patch("cpu_xray.experiments._exec_runner", return_value=subprocess.CompletedProcess([], 0, "ok", "")), \
                patch("cpu_xray.experiments.run_abba_comparison", side_effect=lambda *a, **kw: measurement(ratio)):
            report = run_experiment_matrix(manifest, directory / "bundle")
        return directory / "bundle" / "results.json", report

    def evaluation(self, holdout, *, training=(), recommendations=(), budget=10, name="evaluation"):
        spec = {"version": 1, "ranking_history": [str(path) for path in training],
                "holdout": holdout, "recommendations": list(recommendations),
                "search_budget": {"max_candidates": budget}}
        manifest = self.root / (name + ".json")
        manifest.write_text(json.dumps(spec))
        return evaluate_search(manifest, self.root / name)

    def test_probe_freezes_raw_results_and_never_accepts_candidate(self):
        report, run = self.probe()
        self.assertEqual(report["classification"], "supported")
        self.assertIsNone(report["accepted_candidate"])
        self.assertTrue(report["cases"][0]["measurement"]["samples"])
        self.assertTrue(report["cases"][0]["integrity_verified"])
        self.assertTrue(run.call_args.kwargs["control"])
        (self.root / "base").write_text("changed original")
        self.assertEqual((self.root / "probe/artifacts/baseline/bin/base").read_text(), "baseline executable")
        with self.assertRaises(FileExistsError):
            self.probe()

    def test_frozen_executable_preserves_basename_selected_behavior(self):
        script = '#!/bin/sh\ncase \"${0##*/}\" in base|candidate) printf ok;; *) exit 64;; esac\n'
        for name in ("base", "candidate"):
            executable = self.root / name
            executable.write_text(script)
            executable.chmod(0o755)
        path = self.root / "invocation.json"
        path.write_text(json.dumps(self.manifest()))

        def measure_commands(baseline, intervention, **kwargs):
            for command in (baseline, intervention):
                process = subprocess.run(command, capture_output=True, text=True, timeout=2)
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertEqual(process.stdout, "ok")
            return measurement()

        with patch("cpu_xray.hypotheses.run_abba_comparison", side_effect=measure_commands):
            result = run_probe_manifest(path, self.root / "invocation")
        self.assertEqual(result["classification"], "supported")

    def test_invalid_nonfinite_work_and_round_counts_never_execute(self):
        bad = [None, True, -1, 0, 1.5, float("nan"), float("inf")]
        for value in bad:
            with self.subTest(value=value):
                spec = self.manifest()
                spec["cases"][0]["work"]["operations"] = value
                path = self.root / "invalid.json"
                path.write_text(json.dumps(spec))
                with patch("cpu_xray.hypotheses.run_abba_comparison") as run, self.assertRaises(ValueError):
                    run_probe_manifest(path, self.root / "invalid")
                run.assert_not_called()
        for value in [True, 4, float("nan"), float("inf"), 5.5]:
            spec = self.manifest()
            spec["rounds"] = value
            with self.subTest(rounds=value), self.assertRaises(ValueError):
                self.probe(spec)

    def test_unequal_work_and_changed_code_probe_arguments_rejected(self):
        for field in ("work", "intervention_args"):
            spec = self.manifest()
            if field == "work":
                spec["cases"][0]["intervention_work"]["operations"] = 20
            else:
                spec["cases"][0][field] = ["{input}", "20"]
            with self.assertRaises(ValueError):
                self.probe(spec)

    def test_input_probe_cannot_claim_cycle_comparison(self):
        spec = self.manifest()
        spec["independent_variable"]["kind"] = "input"
        spec["cases"][0]["intervention_input"] = "input"
        with self.assertRaisesRegex(ValueError, "input interventions"):
            self.probe(spec)

    def test_setup_probe_cannot_change_executable(self):
        spec = self.manifest()
        spec["independent_variable"]["kind"] = "setup"
        with self.assertRaisesRegex(ValueError, "identical executables"):
            self.probe(spec)
        saved = json.loads((self.root / "probe/results.json").read_text())
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["classification"], "inconclusive")

    def test_refuted_and_uncertain_predictions_are_distinct(self):
        self.assertEqual(_classify(measurement(0.9).to_dict(), self.prediction)["classification"], "refuted")
        self.assertEqual(_classify(measurement(1.05, lower=1, upper=1.1).to_dict(), self.prediction)["classification"], "inconclusive")
        increase = {"metric": "wall", "direction": "increase", "threshold": 0.05}
        self.assertEqual(_classify(measurement(0.9).to_dict(), increase)["classification"], "supported")

    def test_missing_uncertainty_controls_or_raw_counts_is_inconclusive(self):
        changes = [lambda r: r.update(uncertainty={}), lambda r: r.update(controls=[]),
                   lambda r: r["uncertainty"].update(method="unpaired"),
                   lambda r: r["samples"][0].update(cycles=float("nan")),
                   lambda r: r["samples"][0].update(instructions=0),
                   lambda r: r["samples"][0].update(label="wrong"),
                   lambda r: r["controls"][0].update(wall_speedup=1.03)]
        for change in changes:
            result = measurement().to_dict()
            change(result)
            self.assertEqual(_classify(result, self.prediction)["classification"], "inconclusive")

    def test_artifact_mutation_retains_raw_probe_but_prevents_support(self):
        path = self.root / "probe.json"
        path.write_text(json.dumps(self.manifest()))
        def tamper(*args, **kwargs):
            Path(args[0][0]).write_text("tampered")
            return measurement()
        with patch("cpu_xray.hypotheses.run_abba_comparison", side_effect=tamper), self.assertRaisesRegex(ValueError, "hash/path"):
            run_probe_manifest(path, self.root / "probe")
        saved = json.loads((self.root / "probe/results.json").read_text())
        self.assertEqual(saved["classification"], "inconclusive")
        self.assertFalse(saved["cases"][0]["integrity_verified"])
        self.assertTrue(saved["cases"][0]["measurement"]["samples"])

    def test_history_reads_actual_matrix_and_excludes_other_scopes(self):
        path, _ = self.experiment()
        other, _ = self.experiment("other", scope={**self.scope, "cpu": "other-cpu"})
        history = load_experiment_history([path, other, path], self.scope)
        self.assertEqual(len(history["entries"]), 1)
        self.assertTrue(history["entries"][0]["confirmed_win"])
        self.assertEqual(len(history["excluded"]), 2)
        self.assertIn("scope mismatch", history["excluded"][0]["reason"])

    def test_same_manifest_with_different_frozen_artifacts_retains_both_attempts(self):
        win, _ = self.experiment("win")
        regression, _ = self.experiment("regression", ratio=0.9)
        history = load_experiment_history([win, regression], self.scope)
        self.assertEqual(history["excluded"], [])
        self.assertEqual({entry["outcome"] for entry in history["entries"]},
                         {"confirmed_win", "measured_regression"})
        self.assertEqual(len({entry["experiment_id"] for entry in history["entries"]}), 2)

    def test_repeated_execution_survives_deduplication_but_copies_do_not(self):
        first, _ = self.experiment()
        manifest = first.parent.parent / "manifest.json"
        second = first.parent.parent / "second"
        with patch("cpu_xray.experiments._exec_runner", return_value=subprocess.CompletedProcess([], 0, "ok", "")), \
                patch("cpu_xray.experiments.run_abba_comparison", return_value=measurement(0.9)):
            run_experiment_matrix(manifest, second)
        second /= "results.json"
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    for path in (first, second):
                        report = json.loads(path.read_text())
                        del report["run_id"]
                        path.write_text(json.dumps(report))
                duplicate = self.root / ("duplicate-legacy" if legacy else "duplicate")
                shutil.copytree(first.parent, duplicate)
                history = load_experiment_history([first, second, duplicate / "results.json"], self.scope)
                self.assertEqual([entry["outcome"] for entry in history["entries"]],
                                 ["confirmed_win", "measured_regression"])
                self.assertEqual(len(history["excluded"]), 1)
                self.assertIn("duplicate", history["excluded"][0]["reason"])
                result = self.evaluation([
                    {"id": "win", "label": "fix", "candidate": "copy", "result": str(first)},
                    {"id": "loss", "label": "regression", "candidate": "copy", "result": str(second)},
                ], name="legacy-evaluation" if legacy else "repeat-evaluation")
                self.assertEqual(result["attempted_candidates"], 2)
                self.assertEqual(result["confirmed_wins_per_attempt"], 0.5)

    def test_identical_measurements_from_distinct_runs_are_not_one_attempt(self):
        first, _ = self.experiment()
        manifest = first.parent.parent / "manifest.json"
        second = first.parent.parent / "second"
        with patch("cpu_xray.experiments._exec_runner", return_value=subprocess.CompletedProcess([], 0, "ok", "")), \
                patch("cpu_xray.experiments.run_abba_comparison", return_value=measurement()):
            run_experiment_matrix(manifest, second)
        history = load_experiment_history([first, second / "results.json"], self.scope)
        self.assertEqual(len(history["entries"]), 2)
        self.assertEqual(history["excluded"], [])

    def test_ranking_reloads_history_instead_of_trusting_positive_flags(self):
        path, _ = self.experiment(ratio=0.9)
        history = load_experiment_history([path], self.scope)
        entry = history["entries"][0]
        entry.update(confirmed_win=True, outcome="confirmed_win")
        proposal = {"id": "copy", "family": "copy", "hypothesis": "Remove redundant copy",
                    "evidence": [{"source": "history", "id": entry["id"], "reason": "same transform"}]}
        row = rank_hypotheses([proposal], scope=self.scope, history=history)["ranked"][0]
        self.assertEqual(row["status"], "contradicted")
        for invalid in (None, str(self.root / "missing.json")):
            if invalid is None:
                del entry["result_path"]
            else:
                entry["result_path"] = invalid
            row = rank_hypotheses([proposal], scope=self.scope, history=history)["ranked"][0]
            self.assertEqual(row["status"], "unsupported")

    def test_history_rejects_wrong_platform_or_changed_artifacts(self):
        path, report = self.experiment()
        report["environment"]["platform"] = "wrong"
        path.write_text(json.dumps(report))
        self.assertFalse(load_experiment_history([path], self.scope)["entries"])
        path2, report2 = self.experiment("tamper")
        (path2.parent / report2["files"][0]["path"]).write_text("tampered")
        self.assertFalse(load_experiment_history([path2], self.scope)["entries"])

    def test_regression_memory_is_scoped_not_a_global_family_blacklist(self):
        path, _ = self.experiment(ratio=0.9)
        history = load_experiment_history([path], self.scope)
        entry = history["entries"][0]
        self.assertEqual(entry["outcome"], "measured_regression")
        proposals = [{"id": "same", "family": "copy", "hypothesis": "Remove redundant copy",
                      "evidence": [{"source": "history", "id": entry["id"], "reason": "same transform and scope"}]},
                     {"id": "different", "family": "copy", "hypothesis": "Fuse a different copy", "evidence": []}]
        ranked = rank_hypotheses(proposals, scope=self.scope, history=history)["ranked"]
        self.assertEqual(ranked[0]["id"], "different")
        self.assertEqual(ranked[0]["status"], "unsupported")
        self.assertEqual(ranked[1]["status"], "contradicted")
        with self.assertRaises(ValueError):
            rank_hypotheses(proposals, scope={**self.scope, "compiler": "different"}, history=history)

    def test_probe_ranking_requires_scope_and_frozen_manifest(self):
        probe, _ = self.probe()
        proposal = {"id": "copy", "family": "copy", "hypothesis": probe["manifest"]["hypothesis"]["statement"],
                    "evidence": [{"source": "probe", "id": "remove-copy", "reason": "controlled threshold support"}]}
        ranked = rank_hypotheses([proposal], scope=self.scope, probes=[probe])["ranked"]
        self.assertEqual(ranked[0]["status"], "worth_probing")
        probe["manifest"]["prediction"]["threshold"] = 0.01
        ranked = rank_hypotheses([proposal], scope=self.scope, probes=[probe])["ranked"]
        self.assertEqual(ranked[0]["status"], "unsupported")

    def test_probe_ranking_rechecks_frozen_files_and_stored_result(self):
        for mutation in ("binary", "manifest", "report"):
            with self.subTest(mutation=mutation):
                probe, _ = self.probe(name=mutation)
                proposal = {"id": "copy", "family": "copy", "hypothesis": probe["manifest"]["hypothesis"]["statement"],
                            "evidence": [{"source": "probe", "id": "remove-copy", "reason": "controlled support"}]}
                if mutation == "binary":
                    (self.root / mutation / "artifacts/baseline/bin/base").write_text("changed frozen binary")
                elif mutation == "manifest":
                    (self.root / mutation / "manifest.json").write_text("{}")
                else:
                    probe["cases"][0]["measurement"]["wall_speedup"] = 2
                row = rank_hypotheses([proposal], scope=self.scope, probes=[probe])["ranked"][0]
                self.assertEqual(row["status"], "unsupported")

    def test_repeated_conflicting_probes_do_not_retry_until_win(self):
        supported, _ = self.probe(name="supported")
        refuted, _ = self.probe(result=measurement(0.9), name="refuted")
        proposal = {"id": "copy", "family": "copy", "hypothesis": supported["manifest"]["hypothesis"]["statement"],
                    "evidence": [{"source": "probe", "id": "remove-copy", "reason": "all controlled results"}]}
        for probes in ([refuted, supported], [supported, refuted, supported]):
            row = rank_hypotheses([proposal], scope=self.scope, probes=probes)["ranked"][0]
            self.assertEqual(row["status"], "unsupported")

    def test_family_presence_and_pc_heat_do_not_invent_bottlenecks(self):
        families = ["redundant_pass", "allocation", "copy", "layout", "algorithm", "simd"]
        proposals = [{"id": family, "family": family, "hypothesis": "Test " + family,
                      "evidence": [{"source": "telemetry", "id": "heat", "reason": "hot category"}]} for family in families]
        telemetry = [{"id": "heat", "kind": "sampled_pc", "scope": self.scope,
                      "provenance": {"verified": True, "artifact_sha256": "a" * 64},
                      "finding": "SIMD operations", "whole_workload_share": 0.9}]
        ranked = rank_hypotheses(proposals, scope=self.scope, telemetry=telemetry)["ranked"]
        self.assertTrue(all(row["status"] == "unsupported" and row["leverage"] is None for row in ranked))

    def test_conditional_leverage_needs_whole_cpu_work_denominator(self):
        proposal = {"id": "copy", "family": "copy", "hypothesis": "Fuse copy", "local_speedup": 2,
                    "evidence": [{"source": "telemetry", "id": "profile", "reason": "same target"}]}
        record = {"id": "profile", "kind": "whole_workload_profile", "scope": self.scope,
                  "finding": "copy takes half of CPU work", "whole_workload_share": 0.5,
                  "provenance": {"verified": True, "artifact_path": str(self.root / "base"),
                                 "artifact_sha256": hashlib.sha256((self.root / "base").read_bytes()).hexdigest(),
                                 "denominator": "whole_workload_cpu_time", "single_running_thread": True}}
        row = rank_hypotheses([proposal], scope=self.scope, telemetry=[record])["ranked"][0]
        self.assertAlmostEqual(row["leverage"]["conditional_whole_workload_speedup"], 4 / 3)
        self.assertFalse(row["leverage"]["measured_gain"])
        record["provenance"]["single_running_thread"] = False
        row = rank_hypotheses([proposal], scope=self.scope, telemetry=[record])["ranked"][0]
        self.assertIsNone(row["leverage"])

    def telemetry_record(self):
        provenance = {}
        for role, filename in (("source", "source.c"), ("artifact", "candidate"), ("workload", "input")):
            path = self.root / filename
            provenance[role] = {"path": "../" + filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        raw = {"version": 1, "provenance": provenance,
               "counters": {"allocations": {"value": 100, "unit": "calls"}}}
        directory = self.root / "telemetry"
        directory.mkdir()
        path = directory / "raw.json"
        path.write_text(json.dumps(raw))
        return import_telemetry(path)

    def test_imported_telemetry_is_diagnostic_and_hash_scoped(self):
        record = self.telemetry_record()
        provenance = record["provenance"]
        scope = {**self.scope, "workload": provenance["workload"]["sha256"]}
        proposal = {"id": "allocate", "family": "allocation", "hypothesis": "Reuse buffers to reduce allocation work",
                    "evidence": [{"source": "telemetry", "id": provenance["import"]["sha256"],
                                  "metric": "counters.allocations.value", "minimum": 10, "reason": "allocations observed"}]}
        row = rank_hypotheses([proposal], scope=scope, telemetry=[record])["ranked"][0]
        self.assertEqual(row["status"], "worth_probing")
        self.assertFalse(row["evidence"][0]["release_timing_proof"])
        self.assertIsNone(row["leverage"])
        (self.root / "candidate").write_text("changed diagnostic artifact")
        row = rank_hypotheses([proposal], scope=scope, telemetry=[record])["ranked"][0]
        self.assertEqual(row["status"], "unsupported")

    def test_mutated_counter_report_cannot_override_original_import(self):
        record = self.telemetry_record()
        provenance = record["provenance"]
        scope = {**self.scope, "workload": provenance["workload"]["sha256"]}
        proposal = {"id": "allocate", "family": "allocation", "hypothesis": "Reuse buffers",
                    "evidence": [{"source": "telemetry", "id": provenance["import"]["sha256"],
                                  "metric": "counters.allocations.value", "minimum": 1000, "reason": "many calls"}]}
        record["counters"]["allocations"]["value"] = 10000
        row = rank_hypotheses([proposal], scope=scope, telemetry=[record])["ranked"][0]
        self.assertEqual(row["status"], "unsupported")

    def test_mutated_lexical_report_is_recomputed_from_original_bytes(self):
        record = analyze_workload(self.root / "input", block_size=2)
        digest = record["provenance"]["workload"]["sha256"]
        scope = {**self.scope, "workload": digest}
        proposal = {"id": "ascii", "family": "simd", "hypothesis": "Try an ASCII fast path",
                    "evidence": [{"source": "telemetry", "id": digest, "metric": "ascii_bytes",
                                  "minimum": 1, "reason": "ASCII input bytes"}]}
        row = rank_hypotheses([proposal], scope=scope, telemetry=[record])["ranked"][0]
        self.assertEqual(row["status"], "worth_probing")
        record["ascii_bytes"] = 10000
        row = rank_hypotheses([proposal], scope=scope, telemetry=[record])["ranked"][0]
        self.assertEqual(row["status"], "unsupported")

    def test_holdout_evaluates_real_results_and_never_counts_regression_as_win(self):
        win, _ = self.experiment("win")
        loss, _ = self.experiment("loss", ratio=0.9)
        result = self.evaluation([
            {"id": "fix", "label": "fix", "candidate": "copy", "result": str(win)},
            {"id": "regression", "label": "regression", "candidate": "copy", "result": str(loss)},
        ], recommendations=["fix", "regression"], budget=1)
        self.assertEqual(result["confirmed_wins_per_attempt"], 0.5)
        self.assertEqual(result["false_recommendations"], ["regression"])
        self.assertEqual(result["escaped_regressions"], [])
        self.assertTrue(result["search_budget"]["exceeded"])
        self.assertAlmostEqual(result["measured_gains"][0]["wall"], 1.1)
        self.assertTrue((self.root / "evaluation/evidence/holdout/0/results.json").is_file())

    def test_holdout_rejects_training_leakage_and_cherry_picked_attempts(self):
        path, _ = self.experiment()
        holdout = [{"id": "fix", "label": "fix", "candidate": "copy", "result": str(path)}]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.evaluation(holdout, training=[path])
        different, _ = self.experiment("same-workload")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.evaluation(holdout, training=[different])
        multi, _ = self.experiment("multi", second=True)
        with self.assertRaisesRegex(ValueError, "every attempted"):
            self.evaluation([{**holdout[0], "result": str(multi)}])

    def test_holdout_detects_shared_inputs_across_different_workload_fingerprints(self):
        train, _ = self.experiment("train", input_bytes=b"shared")
        holdout, _ = self.experiment("holdout", input_bytes=b"shared",
                                     scope={**self.scope, "workload": "different-api-and-corpus"})
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.evaluation([{"id": "fix", "label": "fix", "candidate": "copy", "result": str(holdout)}],
                            training=[train])

    def test_holdout_detects_declared_corpus_membership_overlap(self):
        shared = hashlib.sha256(b"shared corpus member").hexdigest()
        train_scope = {**self.scope, "workload_inputs": [shared, hashlib.sha256(b"traininput").hexdigest()]}
        test_scope = {**self.scope, "workload": "different-workload",
                      "workload_inputs": [shared, hashlib.sha256(b"holdoutinput").hexdigest()]}
        train, _ = self.experiment("train", scope=train_scope)
        holdout, _ = self.experiment("holdout", scope=test_scope)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.evaluation([{"id": "fix", "label": "fix", "candidate": "copy", "result": str(holdout)}],
                            training=[train])

    def test_false_acceptance_flag_cannot_make_regression_a_win(self):
        path, report = self.experiment(ratio=0.9)
        report["accepted_candidate"] = report["selected_candidate"] = "copy"
        report["confirmation"] = copy.deepcopy(report["screening"])
        for row in report["confirmation"]:
            row["measurement"]["verdict"] = "VERIFIED_FASTER"
        path.write_text(json.dumps(report))
        result = self.evaluation([{"id": "regression", "label": "regression", "candidate": "copy", "result": str(path)}],
                                 recommendations=["regression"])
        self.assertEqual(result["confirmed_wins"], 0)
        self.assertEqual(result["false_recommendations"], ["regression"])
        self.assertFalse(result["results"][0]["confirmed_win"])

    def test_missing_confirmation_uncertainty_cannot_confirm_heldout_win(self):
        path, report = self.experiment()
        report["confirmation"][0]["measurement"]["uncertainty"] = {}
        path.write_text(json.dumps(report))
        result = self.evaluation([{"id": "fix", "label": "fix", "candidate": "copy", "result": str(path)}])
        self.assertEqual(result["confirmed_wins"], 0)

    def test_composite_scope_requires_matching_envelope_and_corpus_membership(self):
        record = self.telemetry_record()
        digest = record["provenance"]["workload"]["sha256"]
        scope = {**self.scope, "workload": "dom-api-mode-args-corpus-fingerprint",
                 "workload_inputs": ["b" * 64, digest.upper()]}
        proposal = {"id": "allocation", "family": "allocation", "hypothesis": "Reuse DOM buffers",
                    "evidence": [{"source": "telemetry", "id": record["provenance"]["import"]["sha256"],
                                  "metric": "counters.allocations.value", "minimum": 10,
                                  "reason": "DOM instrumentation observes allocation work"}]}
        envelope = {"scope": {**scope, "workload_inputs": [digest, "b" * 64]}, "report": record}
        ranked = rank_hypotheses([proposal], scope=scope, telemetry=[envelope])
        self.assertEqual(ranked["scope"]["workload_inputs"], sorted([digest, "b" * 64]))
        self.assertEqual(ranked["ranked"][0]["status"], "worth_probing")
        binding = ranked["ranked"][0]["evidence"][0]["scope_binding"]
        self.assertEqual(binding["status"], "caller_attested_api_workload_scope")
        self.assertEqual(binding["scope"], ranked["scope"])
        for invalid in (
                record,
                {"scope": {**scope, "workload": "stage1-api-mode-args-corpus-fingerprint"}, "report": record},
                {"scope": {**self.scope, "workload": scope["workload"]}, "report": record}):
            row = rank_hypotheses([proposal], scope=scope, telemetry=[invalid])["ranked"][0]
            self.assertEqual(row["status"], "unsupported")
        nonmember = {**scope, "workload_inputs": ["b" * 64]}
        row = rank_hypotheses([proposal], scope=nonmember,
                              telemetry=[{"scope": nonmember, "report": record}])["ranked"][0]
        self.assertEqual(row["status"], "unsupported")
        legacy = {**self.scope, "workload": digest}
        row = rank_hypotheses([proposal], scope=legacy, telemetry=[record])["ranked"][0]
        self.assertEqual(row["status"], "worth_probing")
        self.assertEqual(row["evidence"][0]["scope_binding"]["status"], "input_bytes_only")

    def test_workload_inputs_requires_unique_valid_digest_list(self):
        for inputs in (None, {}, [], "a" * 64, [True], [float("nan")], ["a" * 63],
                       ["g" * 64], ["a" * 64, "A" * 64]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                rank_hypotheses([], scope={**self.scope, "workload_inputs": inputs})

    def test_composite_probe_scope_checks_frozen_input_membership(self):
        digest = hashlib.sha256((self.root / "input").read_bytes()).hexdigest()
        scope = {**self.scope, "workload": "dom-api-and-work-fingerprint",
                 "workload_inputs": ["b" * 64, digest.upper()]}
        spec = self.manifest()
        spec["fingerprint"] = scope
        probe, _ = self.probe(spec)
        self.assertEqual(probe["scope"]["workload_inputs"], sorted([digest, "b" * 64]))
        proposal = {"id": "copy", "family": "copy", "hypothesis": spec["hypothesis"]["statement"],
                    "evidence": [{"source": "probe", "id": "remove-copy", "reason": "same API and corpus"}]}
        row = rank_hypotheses([proposal], scope=scope, probes=[probe])["ranked"][0]
        self.assertEqual(row["status"], "worth_probing")
        spec["fingerprint"] = {**scope, "workload_inputs": ["b" * 64]}
        with self.assertRaisesRegex(ValueError, "workload_inputs member"):
            self.probe(spec, name="unknown-input")

    def test_history_matches_canonical_corpus_membership_without_dropping_it(self):
        digest = hashlib.sha256(b"compositeinput").hexdigest()
        scope = {**self.scope, "workload": "dom-api-and-work-fingerprint",
                 "workload_inputs": ["b" * 64, digest.upper()]}
        path, _ = self.experiment("composite", scope=scope)
        canonical = {**scope, "workload_inputs": sorted([digest, "b" * 64])}
        history = load_experiment_history([path], canonical)
        self.assertEqual(history["excluded"], [])
        self.assertEqual(history["entries"][0]["scope"], canonical)
        for mismatch in ({**canonical, "workload_inputs": [digest]},
                         {key: value for key, value in canonical.items() if key != "workload_inputs"},
                         {**canonical, "workload": "stage1-api-and-work-fingerprint"}):
            self.assertEqual(load_experiment_history([path], mismatch)["entries"], [])
        invalid_scope = {**canonical, "workload_inputs": ["b" * 64]}
        invalid, _ = self.experiment("nonmember", scope=invalid_scope)
        rejected = load_experiment_history([invalid], invalid_scope)
        self.assertEqual(rejected["entries"], [])
        self.assertIn("workload_inputs member", rejected["excluded"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
