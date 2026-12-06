"""Preregistered diagnostic probes, scoped search memory and held-out evaluation.

Probe outcomes are never candidate acceptance. Commands are trusted, directly
executed programs; fixed work and fingerprints are explicit caller attestations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
from typing import Any, Iterable

from .experiments import _argv, _digest, _name, _save
from .profiler import run_abba_comparison
from .workload import analyze_workload, import_telemetry


FAMILIES = frozenset(("simd", "redundant_pass", "allocation", "copy", "layout", "algorithm",
                      "branch", "memory", "dependency"))


def _number(value: Any, *, minimum: float = 0, strict: bool = False) -> bool:
    return (type(value) in (int, float) and -1.7976931348623157e308 <= value <= 1.7976931348623157e308
            and (value > minimum if strict else value >= minimum))


def _scope(value: Any) -> dict[str, Any]:
    keys = ("cpu", "platform", "compiler", "workload")
    if not isinstance(value, dict) or any(not isinstance(value.get(k), str) or not value[k].strip() for k in keys):
        raise ValueError("fingerprint requires cpu/platform/compiler/workload strings")
    if set(value) - {*keys, "workload_inputs"}:
        raise ValueError("unsupported fingerprint fields; API/mode/arguments belong in workload identity")
    scope: dict[str, Any] = {key: value[key] for key in keys}
    if "workload_inputs" in value:
        inputs = value["workload_inputs"]
        if (not isinstance(inputs, list) or not inputs
                or any(not isinstance(item, str) or len(item) != 64
                       or any(char not in "0123456789abcdefABCDEF" for char in item) for item in inputs)):
            raise ValueError("workload_inputs requires a nonempty list of SHA-256 digests")
        normalized = [item.lower() for item in inputs]
        if len(set(normalized)) != len(normalized):
            raise ValueError("workload_inputs must be unique")
        scope["workload_inputs"] = sorted(normalized)
    return scope


def _identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _experiment_id(report: dict[str, Any]) -> str:
    files = [{"path": item["path"], "sha256": item["sha256"], "bytes": item["bytes"]}
             for item in report["files"] if "derived_from" not in item]
    # A recipe can be executed repeatedly, including once well and once badly.
    # Older bundles lack run IDs: retain their measured execution evidence in
    # the identity, rather than collapsing all measurements of one recipe.
    execution = (_name(report["run_id"]) if "run_id" in report else
                 {key: report.get(key) for key in ("screening", "confirmation", "status")})
    return _identity({"manifest": report["manifest"], "files": sorted(files, key=lambda item: item["path"]),
                      "execution": execution})


def _load(path: Path) -> dict[str, Any]:
    def invalid(value: str) -> None:
        raise ValueError(f"nonfinite JSON value: {value}")

    value = json.loads(path.read_text(), parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _work(value: Any) -> dict[str, int]:
    if (not isinstance(value, dict) or type(value.get("operations")) is not int
            or value["operations"] <= 0 or type(value.get("bytes_per_operation")) is not int
            or value["bytes_per_operation"] < 0):
        raise ValueError("work requires operations integer >0 and bytes_per_operation integer >=0")
    return {key: value[key] for key in ("operations", "bytes_per_operation")}


def _samples_valid(measurement: dict[str, Any]) -> bool:
    rounds, samples = measurement.get("rounds"), measurement.get("samples")
    if (type(rounds) is not int or rounds < 5 or not isinstance(samples, list)
            or len(samples) != 4 * rounds):
        return False
    for index, sample in enumerate(samples):
        baseline = (index % 4 in (0, 3)) == (index // 4 % 2 == 0)
        label = measurement.get("baseline_label" if baseline else "candidate_label")
        if (not isinstance(sample, dict) or not isinstance(label, str) or sample.get("label") != label
                or sample.get("exit_code") != 0 or sample.get("timed_out") is not False or sample.get("error")
                or sample.get("pmu_ok") is not True or sample.get("residency_known") is not True
                or not _number(sample.get("wall_ms"), strict=True)
                or any(type(sample.get(key)) is not int or sample[key] <= 0 for key in ("cycles", "instructions"))
                or not _number(sample.get("pcore_cycle_share"), minimum=0.9)
                or sample["pcore_cycle_share"] > 1):
            return False
    return True


def _hardware(measurement: Any, *, control: bool = False) -> bool:
    if not isinstance(measurement, dict) or not _samples_valid(measurement):
        return False
    if any(measurement.get(key) is not True for key in
           ("ok", "fixed_work", "pmu_ok", "residency_known", "quiet_for_timing")):
        return False
    share, noise = measurement.get("min_pcore_share"), measurement.get("noise_cv_pct")
    if not (_number(share, minimum=0.9) and share <= 1 and _number(noise)
            and noise <= (5 if control else 8)):
        return False
    ratios = [measurement.get(key) for key in ("wall_speedup", "cycle_reduction_ratio")]
    if not all(_number(ratio, strict=True) for ratio in ratios):
        return False
    if control:
        return all(0.98 <= ratio <= 1.02 for ratio in ratios)
    controls = measurement.get("controls")
    return (isinstance(controls, list) and len(controls) == 2
            and all(_hardware(item, control=True) for item in controls))


def _intervals(measurement: dict[str, Any]) -> dict[str, Any] | None:
    uncertainty = measurement.get("uncertainty")
    if (not isinstance(uncertainty, dict) or uncertainty.get("available") is not True
            or uncertainty.get("method") != "paired_round_percentile_bootstrap"
            or uncertainty.get("confidence_level") != 0.95
            or type(uncertainty.get("rounds")) is not int or uncertainty["rounds"] < 5
            or uncertainty["rounds"] != measurement.get("rounds")):
        return None
    for metric in ("wall", "cycles"):
        interval = uncertainty.get(metric)
        if (not isinstance(interval, dict)
                or not all(_number(interval.get(k), strict=True) for k in ("lower", "ratio", "upper"))
                or not interval["lower"] <= interval["ratio"] <= interval["upper"]):
            return None
    return uncertainty


def _classify(measurement: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(prediction, dict) or prediction.get("metric") not in ("wall", "cycles")
            or prediction.get("direction") not in ("increase", "decrease")
            or not _number(prediction.get("threshold"), strict=True)):
        return {"classification": "inconclusive", "reason": "Invalid preregistered prediction"}
    intervals = _intervals(measurement)
    if not _hardware(measurement) or intervals is None:
        return {"classification": "inconclusive", "reason": "Controlled hardware evidence and paired uncertainty required"}
    interval = intervals[prediction["metric"]]
    # ABBA reports baseline/intervention. Predictions describe intervention cost.
    lower, upper = 1 / interval["upper"] - 1, 1 / interval["lower"] - 1
    if not math.isfinite(lower) or not math.isfinite(upper):
        return {"classification": "inconclusive", "reason": "Cost-change interval is not finite"}
    threshold = prediction["threshold"]
    if prediction["direction"] == "decrease":
        support, refute = upper <= -threshold, lower > -threshold
    else:
        support, refute = lower >= threshold, upper < threshold
    return {"classification": "supported" if support else "refuted" if refute else "inconclusive",
            "fractional_cost_change": {"lower": lower, "upper": upper},
            "confidence_level": 0.95, "reason": "Preregistered threshold versus paired interval"}


class _Bundle:
    def __init__(self, root: str | Path, manifest_path: Path, spec: dict[str, Any]):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.base = manifest_path.parent
        self.files: list[dict[str, Any]] = []
        _save(self.root / "manifest.json", spec)
        self.manifest_digest = _digest(self.root / "manifest.json")

    def freeze(self, value: str, destination: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError("artifact paths must be nonempty strings")
        source = (self.base / value).resolve()
        target = self.root / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        before = _digest(source)
        shutil.copy2(source, target)
        if _digest(target) != before or _digest(source) != before:
            raise ValueError("artifact changed while freezing")
        self.files.append({"original_path": str(source), "path": destination,
                           "sha256": before, "bytes": target.stat().st_size})
        return target

    def intact(self) -> None:
        if _digest(self.root / "manifest.json") != self.manifest_digest:
            raise ValueError("frozen manifest changed")
        _check_files(self.root, self.files)


def _check_files(root: Path, records: Any) -> None:
    if not isinstance(records, list) or not records:
        raise ValueError("missing frozen artifacts")
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("invalid frozen artifact record")
        path = (root / record["path"]).resolve()
        if root not in path.parents or _digest(path) != record.get("sha256"):
            raise ValueError("frozen artifact hash/path mismatch")
        if path.stat().st_size != record.get("bytes"):
            raise ValueError("frozen artifact size mismatch")


def run_probe_manifest(manifest_path: str | Path, bundle_path: str | Path) -> dict[str, Any]:
    """Run each preregistered diagnostic case once with A/A-controlled ABBA.

    Input interventions require intervention_input and wall predictions. Setup
    interventions must keep the same executable/input. Code interventions must
    keep arguments/input fixed. All cases require identical declared work.
    """
    path = Path(manifest_path).resolve()
    spec = _load(path)
    if not isinstance(spec, dict) or spec.get("version") != 1 or spec.get("fixed_work") is not True:
        raise ValueError("probe requires version=1 and fixed_work=true")
    scope = _scope(spec.get("fingerprint"))
    if scope["platform"] != platform.platform():
        raise ValueError("probe platform fingerprint differs from executing host")
    hypothesis = spec.get("hypothesis", {})
    _name(hypothesis.get("id"))
    if hypothesis.get("family") not in FAMILIES or not isinstance(hypothesis.get("statement"), str) or not hypothesis["statement"].strip():
        raise ValueError("hypothesis requires supported family and falsifiable statement")
    prediction = spec.get("prediction", {})
    if (prediction.get("metric") not in ("wall", "cycles")
            or prediction.get("direction") not in ("increase", "decrease")
            or not _number(prediction.get("threshold"), strict=True)
            or (prediction["direction"] == "decrease" and prediction["threshold"] >= 1)):
        raise ValueError("prediction requires wall/cycles, increase/decrease and positive attainable fractional threshold")
    variable = spec.get("independent_variable", {})
    kind = variable.get("kind")
    if (kind not in ("code", "setup", "input") or not isinstance(variable.get("name"), str)
            or not variable["name"].strip() or "baseline" not in variable or "intervention" not in variable
            or variable["baseline"] == variable["intervention"]):
        raise ValueError("declare one changed independent variable and its baseline/intervention levels")
    if kind == "input" and prediction["metric"] == "cycles":
        raise ValueError("input interventions cannot compare unequal-input total cycles")
    rounds = spec.get("rounds", 5)
    if type(rounds) is not int or rounds < 5:
        raise ValueError("at least five rounds required")
    timeout, quiet = spec.get("timeout_seconds", 60), spec.get("wait_quiet_seconds", 30)
    if not _number(timeout, strict=True) or not _number(quiet):
        raise ValueError("invalid timeout or quiet wait")
    cases = spec.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("nonempty cases required")
    ids = []
    for case in cases:
        ids.append(_name(case.get("id")))
        _argv(case.get("args"), "args")
        _argv(case.get("intervention_args"), "intervention_args")
        if _work(case.get("work")) != _work(case.get("intervention_work")):
            raise ValueError("unequal work cannot be compared")
        if kind in ("code", "input") and case["args"] != case["intervention_args"]:
            raise ValueError("code/input probes must keep command arguments fixed")
        if kind != "input" and case.get("intervention_input", case.get("input")) != case.get("input"):
            raise ValueError("only input probes may change input")
        if kind == "input" and not case.get("intervention_input"):
            raise ValueError("input probes require intervention_input")
    if len(set(x.casefold() for x in ids)) != len(ids):
        raise ValueError("case IDs must be unique")
    bundle = _Bundle(bundle_path, path, spec)
    report: dict[str, Any] = {"version": 1, "kind": "diagnostic_probe", "status": "freezing",
        "manifest": spec, "manifest_sha256": bundle.manifest_digest, "scope": scope,
        "bundle_path": str(bundle.root),
        "files": bundle.files, "cases": [], "accepted_candidate": None,
        "limitations": ["Diagnostic perturbations do not accept optimizations or prove a unique causal mechanism.",
                        "Threshold intervals are marginal; no retry or multiple-comparison correction.",
                        "Setup/input changes are not code improvements; work is caller-attested."]}
    output = bundle.root / "results.json"
    _save(output, report)
    try:
        binaries = {}
        for role in ("baseline", "intervention"):
            artifact = spec.get(role, {})
            sources = artifact.get("sources")
            if not isinstance(sources, list) or not sources:
                raise ValueError("each executable requires source/build snapshots")
            binary = artifact.get("binary")
            if not isinstance(binary, str) or not binary:
                raise ValueError("binary paths must be nonempty strings")
            binaries[role] = bundle.freeze(binary, f"artifacts/{role}/bin/{Path(binary).name}")
            for index, source in enumerate(sources):
                bundle.freeze(source, f"artifacts/{role}/sources/{index}/{Path(source).name}")
        if kind != "code" and _digest(binaries["baseline"]) != _digest(binaries["intervention"]):
            raise ValueError("setup/input probes must use identical executables")
        inputs = {}
        for case in cases:
            base = bundle.freeze(case.get("input"), f"inputs/{case['id']}/baseline")
            changed = bundle.freeze(case.get("intervention_input", case["input"]), f"inputs/{case['id']}/intervention")
            if kind != "input" and _digest(base) != _digest(changed):
                raise ValueError("non-input probe changed input")
            if kind == "input" and not (
                    base.stat().st_size == changed.stat().st_size == case["work"]["bytes_per_operation"]):
                raise ValueError("input probes require equal measured input bytes matching declared work")
            if "workload_inputs" in scope and any(
                    _digest(path) not in scope["workload_inputs"] for path in (base, changed)):
                raise ValueError("frozen probe input is not a declared workload_inputs member")
            inputs[case["id"]] = (base, changed)
        report["status"] = "running"
        _save(output, report)
        for case in cases:
            bundle.intact()
            base, changed = inputs[case["id"]]
            commands = [[str(binaries[role]), *[arg.replace("{input}", str(inp)) for arg in args]]
                        for role, inp, args in (("baseline", base, case["args"]),
                                               ("intervention", changed, case["intervention_args"]))]
            result = run_abba_comparison(*commands, rounds=rounds, cwd=bundle.root,
                                        fixed_work=True, control=True, timeout_s=timeout, wait_quiet_s=quiet)
            row = {"id": case["id"], "commands": commands, "work": case["work"],
                   "measurement": result.to_dict(), "integrity_verified": False,
                   "classification": "inconclusive", "intervention_kind": kind}
            report["cases"].append(row)
            _save(output, report)
            bundle.intact()
            row["integrity_verified"] = True
            row.update(_classify(row["measurement"], prediction))
            _save(output, report)
        classifications = {case["classification"] for case in report["cases"]}
        report["classification"] = next(iter(classifications)) if len(classifications) == 1 else "inconclusive"
        report["status"] = "completed"
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        report.update(status="failed", classification="inconclusive", error=str(error))
        _save(output, report)
        raise
    _save(output, report)
    return report


def _experiment(path: Path) -> dict[str, Any]:
    report = _load(path)
    if (not isinstance(report, dict) or report.get("version") != 1
            or report.get("kind") == "diagnostic_probe" or report.get("status") not in ("completed", "failed")
            or not isinstance(report.get("screening"), list) or not isinstance(report.get("confirmation"), list)):
        raise ValueError("expected experiments.py results.json")
    manifest = report.get("manifest", {})
    if not isinstance(manifest, dict) or manifest.get("fixed_work") is not True or manifest.get("version") != 1:
        raise ValueError("experiment lacks fixed-work manifest")
    for collection in ("cases", "candidates"):
        items = manifest.get(collection)
        if not isinstance(items, list) or not items or any(not isinstance(item, dict) for item in items):
            raise ValueError("experiment requires cases and candidates")
        identities = [_name(item.get("id")) for item in items]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate experiment case/candidate")
    for case in manifest["cases"]:
        if "work" in case:
            _work(case["work"])
    scope = _scope(manifest.get("fingerprint"))
    if report.get("environment", {}).get("platform") != scope["platform"]:
        raise ValueError("environment does not match fingerprint platform")
    if _load(path.parent / "manifest.json") != manifest:
        raise ValueError("results manifest differs from frozen manifest")
    _check_files(path.parent.resolve(), report.get("files"))
    if "workload_inputs" in scope:
        inputs = [item["sha256"] for item in report["files"] if item["path"].startswith("inputs/")]
        if not inputs or any(digest not in scope["workload_inputs"] for digest in inputs):
            raise ValueError("frozen experiment input is not a declared workload_inputs member")
    return report


def _candidate_evidence(report: dict[str, Any], identity: str) -> dict[str, Any]:
    cases = {item["id"] for item in report["manifest"]["cases"]}
    rows = [row for row in report["confirmation"] if row.get("candidate") == identity]
    qualified = (bool(cases) and len(rows) == len(cases)
                 and {row.get("case") for row in rows} == cases)
    ratios: dict[str, list[float]] = {"wall": [], "cycles": []}
    gain = False
    for row in rows:
        result = row.get("measurement") or {}
        interval = _intervals(result)
        valid = (row.get("parity_passed") is True and row.get("integrity_verified") is True
                 and _hardware(result) and interval is not None
                 and result.get("verdict") in ("VERIFIED_FASTER", "NEAR_PARITY"))
        if not valid:
            qualified = False
            continue
        for metric, field in (("wall", "wall_speedup"), ("cycles", "cycle_reduction_ratio")):
            qualified = qualified and interval[metric]["lower"] >= 0.98 and result[field] >= 0.98
            ratios[metric].append(result[field])
        gain = gain or (result["verdict"] == "VERIFIED_FASTER"
                        and all(interval[metric]["lower"] > 1 for metric in ("wall", "cycles")))
    means = {metric: math.exp(statistics.mean(math.log(x) for x in values)) if values else None
             for metric, values in ratios.items()}
    confirmed = bool(qualified and gain and all(value is not None and value > 1 for value in means.values())
                     and report.get("status") == "completed"
                     and report.get("accepted_candidate") == identity and report.get("selected_candidate") == identity)
    screened = [row for row in report["screening"] if row.get("candidate") == identity]
    regression = False
    for row in [*screened, *rows]:
        result = row.get("measurement") or {}
        interval = _intervals(result)
        if (row.get("parity_passed") is True and row.get("integrity_verified") is True
                and _hardware(result) and interval is not None
                and any(interval[metric]["upper"] < 0.98 for metric in ("wall", "cycles"))):
            regression = True
    return {"confirmed_win": confirmed, "measured_geomean_ratios": means,
            "screening": screened, "confirmation": rows,
            "outcome": "confirmed_win" if confirmed else "measured_regression" if regression else "not_confirmed"}


def load_experiment_history(result_paths: Iterable[str | Path], scope: dict[str, Any]) -> dict[str, Any]:
    """Load real experiment bundles; mismatched/missing provenance never transfers."""
    scope = _scope(scope)
    entries, excluded, seen = [], [], set()
    for value in result_paths:
        path = Path(value).resolve()
        try:
            report = _experiment(path)
            report_scope = _scope(report["manifest"].get("fingerprint"))
            if report_scope != scope:
                raise ValueError("fingerprint scope mismatch")
            experiment_id = _experiment_id(report)
            if experiment_id in seen:
                raise ValueError("duplicate experiment")
            seen.add(experiment_id)
            for candidate in report["manifest"]["candidates"]:
                identity = candidate["id"]
                entries.append({"id": f"{experiment_id}:{identity}", "experiment_id": experiment_id,
                    "result_path": str(path), "scope": scope, "candidate": identity,
                    "hypothesis": candidate["hypothesis"], "family": candidate.get("family"),
                    **_candidate_evidence(report, identity)})
        except (OSError, ValueError, TypeError, KeyError) as error:
            excluded.append({"path": str(path), "reason": str(error)})
    return {"version": 1, "kind": "experiment_history", "scope": scope,
            "entries": entries, "excluded": excluded,
            "policy": "Exact fingerprint only; failed attempts remain evidence, never a global blacklist."}


def rank_hypotheses(proposals: Iterable[dict[str, Any]], *, scope: dict[str, Any],
                    telemetry: Iterable[dict[str, Any]] = (), probes: Iterable[dict[str, Any]] = (),
                    history: dict[str, Any] | None = None) -> dict[str, Any]:
    """Rank explicit hypotheses, without deriving mechanisms from family presence.

    Composite scopes include workload_inputs and require telemetry envelopes
    {scope: matching_scope, report: original_report}. The envelope attests the
    API/mode/arguments represented by the opaque workload identity; input
    membership alone cannot establish that context. Legacy bare reports bind
    only to a scope whose workload is that one input's SHA-256.
    """
    scope = _scope(scope)
    evidence: dict[tuple[str, str], dict[str, Any]] = {}
    telemetry_records: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for probe in probes:
        if (probe.get("kind") != "diagnostic_probe" or probe.get("status") != "completed"
                or probe.get("scope") != scope
                or probe.get("manifest_sha256") != hashlib.sha256(
                    (json.dumps(probe.get("manifest"), indent=2, allow_nan=False) + "\n").encode()).hexdigest()):
            continue
        try:
            if _scope(probe.get("manifest", {}).get("fingerprint")) != scope:
                continue
            root = Path(probe["bundle_path"]).resolve()
            if (_load(root / "results.json") != probe
                    or _load(root / "manifest.json") != probe["manifest"]
                    or _digest(root / "manifest.json") != probe["manifest_sha256"]):
                continue
            _check_files(root, probe["files"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        hypothesis = probe.get("manifest", {}).get("hypothesis", {})
        rows = probe.get("cases", [])
        if not rows or any(row.get("integrity_verified") is not True for row in rows):
            continue
        prediction = probe.get("manifest", {}).get("prediction", {})
        outcomes = {_classify(row.get("measurement", {}), prediction)["classification"] for row in rows}
        outcome = next(iter(outcomes)) if len(outcomes) == 1 else "inconclusive"
        key = ("probe", hypothesis.get("id"))
        item = {"weight": {"supported": 2, "refuted": -2}.get(outcome, 0),
                "finding": outcome, "hypothesis": hypothesis.get("statement"), "family": hypothesis.get("family")}
        previous = evidence.get(key)
        if previous is not None and previous != item:
            item = {"weight": 0, "finding": "mixed or inconsistent preregistered probes",
                    "hypothesis": hypothesis.get("statement"), "family": hypothesis.get("family")}
        evidence[key] = item
    if history:
        if history.get("kind") != "experiment_history" or history.get("scope") != scope:
            raise ValueError("history scope/provenance mismatch")
        paths = {entry["result_path"] for entry in history.get("entries", [])
                 if isinstance(entry, dict) and isinstance(entry.get("result_path"), str)}
        verified = load_experiment_history(sorted(paths), scope)
        for entry in verified["entries"]:
            if entry.get("scope") == scope:
                evidence[("history", entry["id"])] = {
                    "weight": 1 if entry.get("confirmed_win") is True else -1 if entry.get("outcome") == "measured_regression" else 0,
                    "finding": entry.get("outcome"), "hypothesis": entry.get("hypothesis"), "family": entry.get("family")}
    for supplied in telemetry:
        record, bound_scope = supplied, None
        if "report" in supplied:
            try:
                bound_scope = _scope(supplied.get("scope"))
            except ValueError:
                continue
            if bound_scope != scope or not isinstance(supplied["report"], dict):
                continue
            record = supplied["report"]
        if record.get("mode") in ("instrumented_telemetry", "workload_lexical"):
            provenance = record.get("provenance", {})
            workload = provenance.get("workload", {})
            diagnostic = record["mode"] == "instrumented_telemetry"
            expected_kind = "instrumented_runtime_diagnostic" if diagnostic else "lexical_bytes_not_parser_runtime"
            input_digest = workload.get("sha256")
            member = (bound_scope == scope and input_digest in scope["workload_inputs"]
                      if "workload_inputs" in scope else input_digest == scope["workload"])
            if (record.get("evidence_kind") != expected_kind or not member
                    or (diagnostic and (record.get("release_correspondence") is not False
                                        or provenance.get("identity_status") != "producer_asserted"))):
                continue
            try:
                if diagnostic:
                    import_path = Path(provenance["import"]["path"]).resolve()
                    reconstructed = import_telemetry(import_path)
                    if reconstructed != record:
                        continue
                    if any(_digest((import_path.parent / provenance[key]["path"]).resolve())
                           != provenance[key]["sha256"] for key in ("source", "artifact", "workload")):
                        continue
                else:
                    reconstructed = analyze_workload(workload["path"], block_size=record["blocks"]["size"])
                    if reconstructed != record:
                        continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            identity = provenance["import"]["sha256"] if diagnostic else workload["sha256"]
            binding = ({"status": "caller_attested_api_workload_scope", "scope": bound_scope}
                       if bound_scope is not None else {"status": "input_bytes_only", "sha256": input_digest})
            telemetry_records[identity] = (record, binding)
            continue
        if (record.get("scope") != scope or record.get("kind") not in ("source_observation", "controlled_counter", "whole_workload_profile")
                or record.get("provenance", {}).get("verified") is not True
                or not isinstance(record.get("finding"), str) or not record["finding"].strip()):
            continue
        provenance = record["provenance"]
        digest = provenance.get("artifact_sha256", "")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            continue
        try:
            if _digest(Path(provenance["artifact_path"])) != digest:
                continue
        except (OSError, KeyError, TypeError):
            continue
        evidence[("telemetry", record.get("id"))] = {"weight": 0 if record["kind"] == "whole_workload_profile" else 1,
            "finding": record["finding"], "share": record.get("whole_workload_share") if (
                record["kind"] == "whole_workload_profile" and provenance.get("denominator") == "whole_workload_cpu_time"
                and provenance.get("single_running_thread") is True) else None}
    ranked, ids = [], set()
    for proposal in proposals:
        identity = _name(proposal.get("id"))
        if identity in ids:
            raise ValueError("duplicate hypothesis IDs")
        ids.add(identity)
        if proposal.get("family") not in FAMILIES or not isinstance(proposal.get("hypothesis"), str) or not proposal["hypothesis"].strip():
            raise ValueError("proposal requires family and falsifiable hypothesis")
        used, missing, score, shares, seen = [], [], 0, [], set()
        for reference in proposal.get("evidence", []):
            key = (reference.get("source"), reference.get("id"))
            item = evidence.get(key)
            if key[0] == "telemetry" and key[1] in telemetry_records:
                record, binding = telemetry_records[key[1]]
                value: Any = record
                metric = reference.get("metric", "")
                allowed = ("counters.", "histograms.") if record["mode"] == "instrumented_telemetry" else (
                    "bytes", "ascii_bytes", "structural_bytes", "blocks.", "strings.", "short_input.")
                if isinstance(metric, str) and metric.startswith(allowed):
                    for part in metric.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    minimum = reference.get("minimum", 1)
                    if _number(minimum, strict=True) and _number(value, minimum=minimum):
                        item = {"weight": 1 if record["mode"] == "instrumented_telemetry" else 0.5,
                                "finding": {"metric": metric, "value": value, "minimum": minimum},
                                "applicability": "caller_attested_workload_scope" if "scope" in binding else "workload_only",
                                "scope_binding": binding, "release_timing_proof": False,
                                "provenance": record["provenance"]}
            if (item is None or not isinstance(reference.get("reason"), str) or not reference["reason"].strip()
                    or (item.get("hypothesis") is not None and item["hypothesis"] != proposal["hypothesis"])
                    or (item.get("family") is not None and item["family"] != proposal["family"])):
                missing.append(reference)
                continue
            if key in seen:
                continue
            seen.add(key)
            used.append({**reference, **item})
            score += item["weight"]
            if _number(item.get("share")) and item["share"] <= 1:
                shares.append(item["share"])
        leverage = None
        speedup = proposal.get("local_speedup")
        if shares and _number(speedup, minimum=1, strict=True):
            share = min(shares)
            leverage = {"conditional_whole_workload_speedup": 1 / (1 - share + share / speedup),
                        "share": share, "assumed_local_speedup": speedup, "measured_gain": False}
        ranked.append({"id": identity, "family": proposal["family"], "hypothesis": proposal["hypothesis"],
                       "score": score, "status": "worth_probing" if score > 0 else "unsupported" if score == 0 else "contradicted",
                       "evidence": used, "unusable_evidence": missing, "leverage": leverage})
    ranked.sort(key=lambda row: (-row["score"], -(row["leverage"] or {}).get("conditional_whole_workload_speedup", 1), row["id"]))
    return {"version": 1, "kind": "hypothesis_ranking", "scope": scope, "ranked": ranked,
            "policy": "Evidence prioritizes probes, never accepts code; no mechanism inferred from PC heat/category counts."}


def _leakage_keys(report: dict[str, Any]) -> set[str]:
    manifest = report["manifest"]
    scope = _scope(manifest.get("fingerprint"))
    keys = {"experiment:" + _experiment_id(report), "workload:" + scope["workload"]}
    keys.update("input:" + digest for digest in scope.get("workload_inputs", []))
    for record in report["files"]:
        if record["path"].startswith("artifacts/"):
            keys.add("artifact:" + record["sha256"])
        elif record["path"].startswith("inputs/"):
            keys.add("input:" + record["sha256"])
    return keys


def evaluate_search(manifest_path: str | Path, bundle_path: str | Path) -> dict[str, Any]:
    """Evaluate caller-declared labels against frozen results, without training on labels.

    Manifest: version=1, ranking_history=[results paths], holdout=[{id,label,
    candidate,result}], search_budget={max_candidates:int}, recommendations=[IDs].
    Every holdout result is an attempted candidate; labels never affect acceptance.
    """
    path = Path(manifest_path).resolve()
    spec = _load(path)
    if spec.get("version") != 1 or not isinstance(spec.get("holdout"), list) or not spec["holdout"]:
        raise ValueError("evaluation requires version=1 and nonempty declared holdout")
    limit = spec.get("search_budget", {}).get("max_candidates")
    if type(limit) is not int or limit < 1:
        raise ValueError("search_budget.max_candidates must be a positive integer")
    training, training_keys = [], set()
    for value in spec.get("ranking_history", []):
        result = _experiment((path.parent / value).resolve())
        training.append((value, result))
        training_keys.update(_leakage_keys(result))
    rows, ids, results, heldout_keys = [], set(), [], set()
    for case in spec["holdout"]:
        identity = _name(case.get("id"))
        if identity in ids or case.get("label") not in ("fix", "regression"):
            raise ValueError("holdout IDs must be unique and labels fix/regression")
        ids.add(identity)
        result_path = (path.parent / case["result"]).resolve()
        result = _experiment(result_path)
        keys = _leakage_keys(result)
        if keys & training_keys:
            raise ValueError("ranking/training history overlaps held-out workload, inputs or artifacts")
        attempt_key = (_experiment_id(result), case.get("candidate"))
        if attempt_key in heldout_keys:
            raise ValueError("duplicate held-out candidate attempt")
        heldout_keys.add(attempt_key)
        candidates = {candidate["id"] for candidate in result["manifest"]["candidates"]}
        if case.get("candidate") not in candidates:
            raise ValueError("held-out candidate absent from experiment")
        candidate = _candidate_evidence(result, case["candidate"])
        if not candidate["screening"]:
            raise ValueError("held-out candidate was not attempted")
        results.append((result_path, result))
        rows.append({"id": identity, "label": case["label"], "candidate": case["candidate"], **candidate})
    all_attempts = {(_experiment_id(result), row["candidate"])
                    for _, result in results for row in result["screening"]}
    if all_attempts != heldout_keys:
        raise ValueError("holdout must label every attempted candidate, not only selected winners")
    recommended = spec.get("recommendations", [])
    if not isinstance(recommended, list) or len(set(recommended)) != len(recommended) or not set(recommended) <= ids:
        raise ValueError("recommendations must be unique held-out IDs")
    bundle = _Bundle(bundle_path, path, spec)
    for index, (result_path, result) in enumerate(results):
        frozen = bundle.freeze(str(result_path), f"evidence/holdout/{index}/results.json")
        if _load(frozen) != result:
            raise ValueError("held-out evidence changed during evaluation")
        bundle.freeze(str(result_path.parent / "manifest.json"), f"evidence/holdout/{index}/manifest.json")
    for index, (value, result) in enumerate(training):
        frozen = bundle.freeze(str((path.parent / value).resolve()), f"evidence/training/{index}/results.json")
        if _load(frozen) != result:
            raise ValueError("training evidence changed during evaluation")
    bundle.intact()
    confirmed = [row for row in rows if row["confirmed_win"] and row["label"] == "fix"]
    false = [row["id"] for row in rows if row["id"] in recommended
             and (row["label"] != "fix" or not row["confirmed_win"])]
    escaped = [row["id"] for row in rows if row["label"] == "regression" and row["confirmed_win"]]
    report = {"version": 1, "kind": "held_out_evaluation", "status": "completed",
              "manifest": spec, "files": bundle.files,
              "attempted_candidates": len(rows), "confirmed_wins": len(confirmed),
              "confirmed_wins_per_attempt": len(confirmed) / len(rows),
              "false_recommendations": false, "escaped_regressions": escaped,
              "false_recommendation_count": len(false), "escaped_regression_count": len(escaped),
              "search_budget": {"max_candidates": limit, "used_candidates": len(rows),
                                "exceeded": len(rows) > limit}, "results": rows,
              "measured_gains": [{"id": row["id"], **row["measured_geomean_ratios"]} for row in confirmed],
              "limitations": ["Labels and their predeclaration are caller-asserted; chronology is not verified.",
                              "Evaluation reports existing fresh-confirmation gates; it never changes acceptance."]}
    _save(bundle.root / "results.json", report)
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predeclared held-out CPU-XRay experiment results")
    parser.add_argument("manifest")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_search(args.manifest, args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    _main()
