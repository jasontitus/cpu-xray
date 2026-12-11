"""Read-only PR dossier export from a `cpu-xray` hunt/confirm session.

Produces a self-contained directory with:

  * ``candidate.patch`` — the tracked git diff (or the promoted patch when the
    session has no git root),
  * ``PR_SUMMARY.md`` — verdict, ABBA evidence, held-out results, test gates,
    correctness mode, build-recipe status, and scope limitations.

The export never modifies the session and refuses to overwrite or nest inside
it. Absolute session/workspace paths are replaced with placeholders so the
summary can be pasted into a public pull request.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

_MAX_PATCH_BYTES = 2 * 1024 * 1024


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize(text: str, replacements: list[tuple[str, str]]) -> str:
    for raw, placeholder in replacements:
        if raw:
            text = text.replace(raw, placeholder)
    return text


def _validate_relpath(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("target_relpath must be a non-empty string")
    if raw.startswith("/") or raw.startswith("~"):
        raise ValueError("target_relpath must be relative")
    parts = Path(raw).parts
    if any(part in ("..", "") for part in parts) or Path(raw).is_absolute():
        raise ValueError("target_relpath must not escape its root")
    return raw


def _git_patch(git_root: Path, *, paths: list[str] | None = None,
               timeout: float = 30.0) -> tuple[str, str | None]:
    command = ["git", "-C", str(git_root), "diff", "HEAD", "--no-color", "--no-ext-diff"]
    if paths:
        command.extend(["--", *paths])
    try:
        proc = subprocess.run(
            command,
            capture_output=True, text=True, timeout=timeout, check=False,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin", "LC_ALL": "C"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "", f"git diff unavailable: {exc}"
    if proc.returncode != 0:
        return "", f"git diff failed (exit={proc.returncode}): {(proc.stderr or '').strip()[:200]}"
    return proc.stdout, None


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _num(value: Any, fmt: str = "{:.3f}") -> str:
    if value is None:
        return "n/a"
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return "n/a"


def _abba_table(abba: dict[str, Any]) -> list[str]:
    unc = abba.get("uncertainty") or {}
    wall_ci = unc.get("wall") or {}
    cyc_ci = unc.get("cycles") or {}
    wall_ci_s = (
        f"[{_num(wall_ci.get('lower'))}x, {_num(wall_ci.get('upper'))}x]"
        if "lower" in wall_ci else "n/a"
    )
    cyc_ci_s = (
        f"[{_num(cyc_ci.get('lower'))}x, {_num(cyc_ci.get('upper'))}x]"
        if "lower" in cyc_ci else "n/a"
    )
    return [
        f"- **Wall:** `{_num(abba.get('wall_speedup'))}x` "
        f"(`{_num(abba.get('baseline_median_ms'), '{:.2f}')} ms -> "
        f"{_num(abba.get('candidate_median_ms'), '{:.2f}')} ms`, 95% CI {wall_ci_s})",
        f"- **Cycles:** `{_num(abba.get('cycle_reduction_ratio'))}x` (95% CI {cyc_ci_s}), "
        f"ins `{_num(abba.get('instruction_ratio_cand_over_base'))}x`, "
        f"IPC `{_num(abba.get('baseline_ipc'))} -> {_num(abba.get('candidate_ipc'))}`",
        f"- **Quality:** CV `{_num(abba.get('noise_cv_pct'), '{:.2f}')}%`, "
        f"P-core `{abba.get('min_pcore_share')}`, verdict `{abba.get('verdict')}`",
    ]


def _cpu_time_gate_lines(label: str, gate: dict[str, Any] | None) -> list[str]:
    from .profiler import describe_cpu_time_gate

    line = describe_cpu_time_gate(gate)
    if not line:
        return []
    out = [f"- **CPU-time gate ({label}):** {line}"]
    if gate.get("reasons"):
        out.append("  - Reasons: " + "; ".join(gate["reasons"]))
    return out


def _evidence_tier(confirm: dict | None, history: list) -> str:
    """Hardware counters, or the weaker task-clock CPU-time tier (stated so reviewers can weigh it)."""
    if confirm is not None:
        tier = confirm.get("ship_ready_tier")
        if tier == "cpu_time":
            return "cpu_time (task-clock CPU time + A/A controls + wall co-gate; no hardware counters)"
        return "hardware" if tier == "hardware" else "none (not ship-ready)"
    if history and history[-1].get("accepted_tier") == "cpu_time":
        return "cpu_time (task-clock CPU time + A/A controls + wall co-gate; no hardware counters)"
    return "hardware" if history and history[-1].get("accepted") else "none"


def export_pr_dossier(
    session_dir: str | Path,
    output_dir: str | Path,
    *,
    target_relpath: str | None = None,
) -> dict[str, Any]:
    """Export a read-only PR patch and Markdown summary for a session."""
    raw_sdir = Path(session_dir)
    if raw_sdir.is_symlink():
        raise ValueError("session directory symlinks are unsupported")
    sdir = raw_sdir.resolve(strict=True)
    if not sdir.is_dir():
        raise ValueError("session path must be a directory: " + str(session_dir))
    session_path = sdir / "session.json"
    if not session_path.is_file():
        raise ValueError("session.json not found in " + str(sdir))
    session = _read_json(session_path)
    if not isinstance(session, dict) or not session.get("original_argv"):
        raise ValueError("invalid session.json")

    raw_out = Path(output_dir)
    if raw_out.is_symlink():
        raise ValueError("PR dossier output symlinks are unsupported")
    if raw_out.exists():
        raise ValueError("PR dossier output already exists: " + str(output_dir))
    out = raw_out.resolve()
    if out == sdir or sdir in out.parents or out in sdir.parents:
        raise ValueError("PR dossier output must be disjoint from the session directory")
    target = _validate_relpath(target_relpath) if target_relpath is not None else None

    history_path = sdir / "history.json"
    history = _read_json(history_path) if history_path.is_file() else []
    if not isinstance(history, list):
        raise ValueError("invalid history.json")
    confirm_path = sdir / "confirm" / "confirm_report.json"
    confirm = _read_json(confirm_path) if confirm_path.is_file() else None
    if confirm is not None and not isinstance(confirm, dict):
        raise ValueError("invalid confirm_report.json")

    changed = sorted({
        str(f) for row in history for f in (row.get("changed_files") or [])
    })
    safe_paths = [
        name for name in changed
        if not name.startswith("-") and not name.startswith("/") and ".." not in Path(name).parts
    ]
    scope_paths = safe_paths if safe_paths else None
    patch = ""
    patch_error: str | None = None
    git_root = session.get("git_root")
    promoted = sdir / "best" / "promoted.patch"
    if git_root and scope_paths is not None:
        patch, patch_error = _git_patch(Path(git_root), paths=scope_paths)
    elif promoted.is_file() and not promoted.is_symlink():
        patch = promoted.read_text(encoding="utf-8")
    elif git_root:
        patch, patch_error = _git_patch(Path(git_root))
    patch_bytes = patch.encode("utf-8")
    if len(patch_bytes) > _MAX_PATCH_BYTES:
        raise ValueError(f"candidate patch exceeds {_MAX_PATCH_BYTES} bytes")

    replacements = [
        (str(sdir), "<session>"),
        (str(session.get("cwd") or ""), "<cwd>"),
        (str(session.get("repo") or ""), "<repo>"),
        (str(Path.home()), "~"),
    ]

    verdict = "NEEDS_WORK"
    stale_confirmation = False
    if confirm is not None:
        verdict = confirm.get("verdict") or ("SHIP_READY" if confirm.get("ship_ready") else "NEEDS_WORK")
        confirmed_sha = confirm.get("candidate_sha256")
        current_sha = session.get("incumbent_sha256")
        source = str(confirm.get("candidate_source") or "")
        if (source.startswith("promoted_iter_") and confirmed_sha and current_sha
                and confirmed_sha != current_sha):
            stale_confirmation = True
            verdict = "STALE_CONFIRMATION"
    elif history and history[-1].get("accepted"):
        verdict = "ACCEPTED (unconfirmed)"
    elif history and history[-1].get("accepted_tier") == "cpu_time":
        verdict = "ACCEPTED_CPU_TIME (unconfirmed)"

    lines: list[str] = [
        f"# CPU X-Ray Optimization Dossier: `{Path(str(session['original_argv'][0])).name}`",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Evidence tier:** `{_evidence_tier(confirm, history)}`",
        f"- **Workload:** `{' '.join(str(a) for a in session['original_argv'])}`",
        f"- **Frozen baseline:** `{session.get('frozen_baseline_sha256', 'unknown')[:12]}`",
    ]
    if confirm is not None:
        lines.append(f"- **Candidate:** `{str(confirm.get('candidate_sha256') or 'unknown')[:12]}`")
        lines.append(f"- **Correctness mode:** `{confirm.get('correctness_mode', 'byte_exact')}`")
        tol = confirm.get("tolerance")
        if tol:
            lines.append(f"- **Tolerance:** `{json.dumps(tol, sort_keys=True)}`")
        ev = confirm.get("tolerance_evidence")
        if ev:
            lines.append(
                f"- **Observed error:** abs `{_num(ev.get('abs'), '{:.6g}')}`, "
                f"rel `{_num(ev.get('rel'), '{:.3g}')}`, ulp `{ev.get('ulp')}`"
            )
        recipe = confirm.get("build_recipe") or {}
        if recipe.get("changed") is not None:
            lines.append(
                f"- **Build recipe:** {'CHANGED' if recipe['changed'] else 'unchanged'} "
                f"(allowed=`{recipe.get('change_allowed')}`)"
            )
    if target:
        lines.append(f"- **Target file:** `{target}`")
    lines.append(
        f"- **Patch artifact:** `{'candidate.patch' if patch.strip() else 'omitted'}`"
        + (f" ({patch_error})" if patch_error and not patch.strip() else "")
    )

    if confirm is not None:
        prim = confirm.get("primary") or {}
        lines.extend(["", "## Primary ABBA (fresh cumulative vs frozen baseline)"])
        if prim.get("abba") and prim["abba"].get("ok"):
            lines.extend(_abba_table(prim["abba"]))
        else:
            lines.append(f"- **Status:** parity=`{prim.get('parity_ok')}`, error=`{prim.get('error')}`")
        lines.extend(_cpu_time_gate_lines("primary", prim.get("cpu_time_gate")))

        held = confirm.get("held_out") or []
        lines.extend(["", "## Held-Out Workloads"])
        if held:
            lines.append("| # | Args | Parity | Wall | Cycles | Verdict |")
            lines.append("|---:|---|---|---:|---:|---|")
            for idx, ho in enumerate(held, start=1):
                args_s = str(ho.get("args_str") or "").replace("|", "/")[:64]
                lines.append(
                    f"| {idx} | `{args_s}` | {'PASS' if ho.get('parity_ok') else 'FAIL'} | "
                    f"{_num(ho.get('wall_speedup'))}x | {_num(ho.get('cycle_reduction_ratio'))}x | "
                    f"`{ho.get('verdict')}` |"
                )
            for idx, ho in enumerate(held, start=1):
                lines.extend(_cpu_time_gate_lines(f"held-out #{idx}", ho.get("cpu_time_gate")))
        else:
            lines.append("_None supplied._")

        tests = confirm.get("tests") or []
        lines.extend(["", "## Test Gates (`--test-cmd`)"])
        if tests:
            lines.append("| # | Command | Status | Time |")
            lines.append("|---:|---|---|---:|")
            for idx, tc in enumerate(tests, start=1):
                cmd_s = str(tc.get("command") or "").replace("|", "/")[:72]
                st_s = "PASS" if tc.get("passed") else f"FAIL (exit={tc.get('exit_code')})"
                lines.append(f"| {idx} | `{cmd_s}` | {st_s} | {_num(tc.get('wall_ms'), '{:.0f}')} ms |")
        else:
            lines.append("_None supplied._")

        advisories = list(confirm.get("advisories") or [])
        if stale_confirmation:
            advisories.insert(
                0,
                "The confirmation report predates the current promoted candidate "
                f"(`{str(confirm.get('candidate_sha256'))[:12]}` vs `{str(session.get('incumbent_sha256'))[:12]}`); "
                "re-run `cpu-xray confirm` before submitting.",
            )
        lines.extend(["", "## Scope Limitations"])
        for adv in advisories:
            lines.append(f"- {adv}")
        if not advisories:
            lines.append("- None recorded.")
    else:
        lines.extend(["", "## Iteration History"])
        if history:
            lines.append("| Iter | Verdict | Wall | Cycles | Ins | Hypothesis |")
            lines.append("|---:|---|---:|---:|---:|---|")
            for row in history:
                hyp = str(row.get("hypothesis") or "").replace("|", "/")[:72]
                lines.append(
                    f"| {row.get('iter')} | `{row.get('verdict')}` | "
                    f"{_num(row.get('wall_speedup'))}x | {_num(row.get('cycle_reduction_ratio'))}x | "
                    f"{_num(row.get('instruction_ratio'))}x | {hyp} |"
                )
        else:
            lines.append("_No iterations recorded._")
        lines.append("")
        lines.append("_No `confirm` report: run `cpu-xray confirm <session> ...` before submitting._")

    untracked = sorted({
        str(name) for row in history for name in (row.get("new_untracked_files") or [])
    })
    if untracked:
        lines.extend(["", "## Untracked Files (not in patch)"])
        for name in untracked:
            lines.append(f"- `{name}`")

    lines.extend(["", "## Changed Files"])
    if changed:
        for name in changed:
            lines.append(f"- `{name}`")
    else:
        lines.append("- (none recorded by git)")

    lines.extend([
        "",
        "## Notes",
        "- Warm-cache execution measured; cold-disk/first-touch I/O regimes are not established unless explicitly tested.",
        ("- Patch limited to files recorded by iteration history."
         if scope_paths else "- Patch is the full tracked working-tree diff (no iteration file list recorded)."),
        "- Profiled and verified with `cpu-xray` (hardware PMU counters + A/A-controlled palindromic ABBA).",
        "- This dossier was generated from recorded evidence; it is not a correctness proof beyond the listed gates.",
        "- Path sanitization covers the session, workspace, repository, and home roots; review the summary before publishing.",
    ])

    summary = _sanitize("\n".join(lines) + "\n", replacements).encode("utf-8")

    out.mkdir(mode=0o700, parents=True)
    try:
        summary_path = out / "PR_SUMMARY.md"
        _write_private(summary_path, summary)
        patch_path: Path | None = None
        if patch.strip():
            patch_path = out / "candidate.patch"
            _write_private(patch_path, _sanitize(patch, replacements).encode("utf-8"))
    except BaseException:
        for child in out.iterdir():
            if child.is_file():
                child.unlink(missing_ok=True)
        out.rmdir()
        raise

    return {
        "ok": True,
        "output_dir": str(out),
        "summary_path": str(summary_path),
        "summary_sha256": _sha256_bytes(summary),
        "patch_path": str(patch_path) if patch_path else None,
        "patch_sha256": _sha256_bytes(patch.encode("utf-8")) if patch_path else None,
        "verdict": verdict,
    }
