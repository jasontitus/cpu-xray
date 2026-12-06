"""Frozen, auditable multi-input screening with a fresh winner confirmation.

Commands are trusted, directly executed benchmarks, not sandboxed programs.
Manifest verification commands must validate decoded/output bytes themselves;
matching stdout tokens alone is not a general correctness proof.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Any
from uuid import uuid4

from . import __version__
from .profiler import _exec_runner, accepts_optimization, normalize_cpu_list, run_abba_comparison, uncertainty_supports_gain
from .work_metrics import normalize_comparison, validate_work


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _name(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("IDs must be nonempty filename-safe names")
    return value


def _argv(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(arg, str) for arg in value):
        raise ValueError(f"{field} must be a nonempty string array")
    if not any("{input}" in arg for arg in value):
        raise ValueError(f"{field} must use the {{input}} placeholder")
    return value


def run_experiment_matrix(manifest_path: str | Path, bundle_path: str | Path) -> dict[str, Any]:
    """Freeze the manifest's files, screen every case, confirm only one selected winner.

    Relative paths resolve from the manifest, never the invocation directory.
    A new bundle directory is required. Every completed case is saved atomically,
    including failures and rejections; an interrupted run retains prior evidence.
    """
    manifest_path = Path(manifest_path).resolve()
    spec = json.loads(manifest_path.read_text())
    if not isinstance(spec, dict) or spec.get("version") != 1 or spec.get("fixed_work") is not True:
        raise ValueError("Manifest requires version=1 and fixed_work=true")
    baseline = spec.get("baseline")
    candidates = spec.get("candidates")
    cases = spec.get("cases")
    if not isinstance(baseline, dict) or not isinstance(candidates, list) or not candidates or not isinstance(cases, list) or not cases:
        raise ValueError("Manifest requires baseline, nonempty candidates and cases")
    rounds = spec.get("rounds", 5)
    confirmation_rounds = spec.get("confirmation_rounds", rounds)
    if any(type(value) is not int or value < 5 for value in (rounds, confirmation_rounds)):
        raise ValueError("Screening and confirmation require at least five rounds")
    timeout = spec.get("timeout_seconds", 60.0)
    quiet_wait = spec.get("wait_quiet_seconds", 30.0)
    for name, value in (("timeout_seconds", timeout), ("wait_quiet_seconds", quiet_wait)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (name == "timeout_seconds" and value == 0):
            raise ValueError(f"Invalid {name}")
    pin_cpu = spec.get("pin_cpu")
    try:
        pin_cpu = normalize_cpu_list(pin_cpu)
    except ValueError as exc:
        raise ValueError(f"Invalid pin_cpu: {exc}") from exc
    candidate_ids = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be an object")
        candidate_ids.append(_name(candidate.get("id")))
        if not isinstance(candidate.get("hypothesis"), str) or not candidate["hypothesis"].strip():
            raise ValueError("Each candidate requires a falsifiable hypothesis")
    folded_ids = [identity.casefold() for identity in candidate_ids]
    if len(set(folded_ids)) != len(folded_ids) or "baseline" in folded_ids:
        raise ValueError("Candidate IDs must be case-insensitively unique and not baseline")
    for artifact in [baseline, *candidates]:
        if artifact.get("profile") and artifact.get("debug_file"):
            raise ValueError("Choose profile or debug_file, not both; profiles retain their declared DWARF")
    case_ids = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each case must be an object")
        case_ids.append(_name(case.get("id")))
        _argv(case.get("args"), "args")
        _argv(case.get("verify_args"), "verify_args")
        if "work" in case:
            validate_work(case["work"])
        if "parity_pattern" in case:
            if not isinstance(case["parity_pattern"], str) or not case["parity_pattern"]:
                raise ValueError("parity_pattern must be a nonempty regex")
            re.compile(case["parity_pattern"])
    if len({identity.casefold() for identity in case_ids}) != len(case_ids):
        raise ValueError("Case IDs must be case-insensitively unique")
    root = Path(bundle_path).resolve()
    root.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "version": 1, "run_id": str(uuid4()), "status": "freezing", "manifest": spec, "files": records,
        "screening": [], "selected_candidate": None, "confirmation": [], "accepted_candidate": None,
        "environment": {"cpu_xray_version": __version__, "platform": platform.platform(),
                        "machine": platform.machine(), "python": platform.python_version()},
        "policy": {"screening_rounds": rounds, "confirmation_rounds": confirmation_rounds,
                   "controls": True, "minimum_case_ratio": 0.98,
                   "selection": "highest equal-case geometric mean wall ratio among eligible candidates",
                   "eligibility": "all cases hardware-valid and nonregressing at 95% paired bounds; at least one verified gain and positive equal-case geometric wall/cycle gains",
                   "confirmation": "fresh measurements of every case after selecting one winner; no retries"},
        "limitations": ["Verification commands are trusted to check output correctness; stdout parity is additional evidence.",
                        "Equal fixed work is a manifest attestation, not inferred from process counters.",
                        "Frozen executables must be self-contained or retain accessible runtime libraries.",
                        "Intervals describe independent round variation, not systematic bias or simultaneous multi-case coverage.",
                        "Selected winners require fresh confirmation; selection bias is not removed from screening intervals."],
    }
    result_path = root / "results.json"
    _save(root / "manifest.json", spec)
    _save(result_path, report)

    def resolve(value: Any) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError("Artifact/input/source paths must be nonempty strings")
        return (manifest_path.parent / value).resolve()

    def freeze(value: Any, destination: Path) -> Path:
        original = resolve(value)
        before = _digest(original)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
        if _digest(destination) != before or _digest(original) != before:
            raise ValueError(f"File changed while freezing: {original}")
        records.append({"original_path": str(original), "path": str(destination.relative_to(root)),
                        "sha256": before, "bytes": destination.stat().st_size})
        return destination

    def intact() -> None:
        for record in records:
            if _digest(root / record["path"]) != record["sha256"]:
                raise ValueError(f"Frozen evidence changed: {record['path']}")

    def freeze_artifact(item: dict[str, Any], identity: str) -> Path:
        directory = root / "artifacts" / identity
        original = resolve(item.get("binary"))
        binary = freeze(str(original), directory / "bin" / Path(item["binary"]).name)
        sources = item.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError("Each artifact requires nonempty sources (include relevant build manifests)")
        for index, source in enumerate(sources):
            freeze(source, directory / "sources" / str(index) / resolve(source).name)
        profile_path = item.get("profile")
        if profile_path:
            original_profile = freeze(profile_path, directory / "profile-original.json")
            profile = json.loads(original_profile.read_text())
            if not isinstance(profile, dict) or not isinstance(profile.get("sampled_code"), dict):
                raise ValueError("Expected discover --instructions JSON evidence")
            evidence = profile["sampled_code"]
            if evidence.get("artifact_sha256") != _digest(binary):
                raise ValueError("Sampled profile does not match frozen executable")
            debug_path = evidence.get("debug_artifact_path")
            if debug_path:
                debug = freeze(debug_path, directory / "binary.dwarf")
                if evidence.get("debug_artifact_sha256") != _digest(debug):
                    raise ValueError("Sampled profile does not match frozen DWARF")
                evidence["debug_artifact_path"] = str(debug)
            evidence["artifact_path"] = str(binary)
            _save(directory / "profile.json", profile)
            records.append({"derived_from": "profile-original.json",
                            "path": str((directory / "profile.json").relative_to(root)),
                            "sha256": _digest(directory / "profile.json"),
                            "bytes": (directory / "profile.json").stat().st_size})
        elif item.get("debug_file"):
            freeze(item["debug_file"], directory / "binary.dwarf")
        return binary

    def verification(binary: Path, case: dict[str, Any], input_path: Path) -> dict[str, Any]:
        command = [str(binary), *[arg.replace("{input}", str(input_path)) for arg in case["verify_args"]]]
        try:
            proc = _exec_runner(command, timeout, cwd=root)
        except subprocess.TimeoutExpired:
            return {"ok": False, "command": command, "error": "verification timeout"}
        output = proc.stdout
        pattern = case.get("parity_pattern")
        tokens = [match.group(0) for match in re.finditer(pattern, output)] if pattern else [output]
        return {"ok": proc.returncode == 0 and bool(tokens), "command": command,
                "exit_code": proc.returncode, "tokens": tokens,
                "stdout": output, "stderr": proc.stderr}

    def measure(phase: str, identity: str, binary: Path, case: dict[str, Any],
                input_path: Path, count: int) -> Any:
        row: dict[str, Any] = {
            "candidate": identity, "case": case["id"], "verification": {},
            "measurement": None, "parity_passed": False, "integrity_verified": False,
        }
        report[phase].append(row)
        _save(result_path, report)
        intact()
        for role, executable in (("baseline", base_binary), ("candidate", binary)):
            row["verification"][role] = verification(executable, case, input_path)
            _save(result_path, report)
        base_check, cand_check = row["verification"]["baseline"], row["verification"]["candidate"]
        parity = base_check["ok"] and cand_check["ok"] and base_check["tokens"] == cand_check["tokens"]
        row["parity_passed"] = bool(parity)
        intact()
        result = None
        if parity:
            args = [arg.replace("{input}", str(input_path)) for arg in case["args"]]
            result = run_abba_comparison(
                [str(base_binary), *args], [str(binary), *args], rounds=count,
                cwd=root, fixed_work=True, timeout_s=timeout, wait_quiet_s=quiet_wait,
                control=True, pin_cpu=pin_cpu,
            )
            row["measurement"] = result.to_dict()
            if "work" in case:
                row["normalized_work"] = normalize_comparison(row["measurement"], case["work"])
            # Keep measurements even when the post-run integrity check rejects them.
            _save(result_path, report)
            intact()
        row["integrity_verified"] = True
        _save(result_path, report)
        return result

    def eligible(results: list[Any]) -> bool:
        if len(results) != len(cases) or any(result is None for result in results):
            return False
        for result in results:
            uncertainty = result.uncertainty
            if not (result.ok and result.fixed_work and result.pmu_ok and result.residency_known
                    and result.quiet_for_timing and result.min_pcore_share is not None
                    and 0.9 <= result.min_pcore_share <= 1 and 0 <= result.noise_cv_pct <= 8
                    and result.verdict in ("VERIFIED_FASTER", "NEAR_PARITY")
                    and uncertainty.get("available") is True):
                return False
            for metric in ("wall", "cycles"):
                interval = uncertainty.get(metric)
                if not isinstance(interval, dict):
                    return False
                lower = interval.get("lower")
                if not isinstance(lower, (int, float)) or not math.isfinite(lower) or lower < 0.98:
                    return False
            if any(not math.isfinite(ratio) or ratio < 0.98
                   for ratio in (result.wall_speedup, result.cycle_reduction_ratio)):
                return False
        if any(statistics.mean(math.log(getattr(result, metric)) for result in results) <= 0
               for metric in ("wall_speedup", "cycle_reduction_ratio")):
            return False
        return any(accepts_optimization(result, parity_passed=True) and uncertainty_supports_gain(result)
                   for result in results)

    try:
        base_binary = freeze_artifact(baseline, "baseline")
        binaries = {item["id"]: freeze_artifact(item, item["id"]) for item in candidates}
        inputs = {case["id"]: freeze(case.get("input"), root / "inputs" / case["id"] / resolve(case.get("input")).name)
                  for case in cases}
        report["status"] = "screening"
        _save(result_path, report)
        qualified = []
        for identity, binary in binaries.items():
            results = []
            for case in cases:
                results.append(measure("screening", identity, binary, case, inputs[case["id"]], rounds))
            if eligible(results):
                score = math.exp(statistics.mean(math.log(result.wall_speedup) for result in results))
                qualified.append((score, identity))
        if qualified:
            # Freeze selection before independent confirmation; never pick another winner after failure.
            identity = max(qualified, key=lambda pair: (pair[0], pair[1]))[1]
            report["selected_candidate"] = identity
            report["status"] = "confirming"
            _save(result_path, report)
            confirmation = []
            for case in cases:
                confirmation.append(measure("confirmation", identity, binaries[identity],
                                            case, inputs[case["id"]], confirmation_rounds))
            if eligible(confirmation):
                report["accepted_candidate"] = identity
        intact()
        report["status"] = "completed"
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        report["status"] = "failed"
        report["accepted_candidate"] = None
        report["error"] = str(error)
        _save(result_path, report)
        raise
    _save(result_path, report)
    return report
