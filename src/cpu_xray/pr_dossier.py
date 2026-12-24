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
import re
import stat
import subprocess
from typing import Any

_MAX_PATCH_BYTES = 2 * 1024 * 1024
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_header", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_secret_assignment", re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|auth[_-]?token)\s*[:=]\s*['\"][^'\"]{8,}['\"]")),
)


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


def _ratio(value: Any) -> str:
    """0 stands for "not measured": a host without counters reports no cycle ratio."""
    return f"{_num(value)}x" if value else "n/a"


def shorten_middle(text: str, limit: int = 96) -> str:
    """Cut a command line in the middle: its options are at the start, its file name at the end."""
    if len(text) <= limit:
        return text
    head = (limit - 3) // 3
    return f"{text[:head]}...{text[len(text) - (limit - 3 - head):]}"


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
    cycles = (
        f"- **Cycles:** `{_num(abba.get('cycle_reduction_ratio'))}x` (95% CI {cyc_ci_s}), "
        f"ins `{_num(abba.get('instruction_ratio_cand_over_base'))}x`, "
        f"IPC `{_num(abba.get('baseline_ipc'))} -> {_num(abba.get('candidate_ipc'))}`"
        if abba.get("cycle_reduction_ratio") else "- **Cycles:** n/a (no hardware counters)"
    )
    return [
        f"- **Wall:** `{_num(abba.get('wall_speedup'))}x` "
        f"(`{_num(abba.get('baseline_median_ms'), '{:.2f}')} ms -> "
        f"{_num(abba.get('candidate_median_ms'), '{:.2f}')} ms`, 95% CI {wall_ci_s})",
        cycles,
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


def _read_regular_bytes(path: Path) -> bytes | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    try:
        return path.read_bytes()
    except OSError:
        return None


def _git_head_sha(git_root: Path, *, timeout: float = 15.0) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(git_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=timeout, check=False,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin", "LC_ALL": "C"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    val = (proc.stdout or "").strip()
    return val or None


def _build_replacements(sdir: Path, session: dict[str, Any]) -> list[tuple[str, str]]:
    raw_pairs: list[tuple[str, str]] = [
        (str(sdir), "<session>"),
        (str(session.get("cwd") or ""), "<cwd>"),
        (str(session.get("repo") or ""), "<repo>"),
    ]
    try:
        home_str = str(Path.home())
    except (RuntimeError, OSError):
        home_str = os.environ.get("HOME") or ""
    if home_str:
        raw_pairs.append((home_str, "~"))

    expanded: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw, placeholder in raw_pairs:
        if not raw or raw == "/":
            continue
        variants = [raw]
        try:
            resolved = str(Path(raw).resolve())
            if resolved and resolved != "/" and resolved not in variants:
                variants.append(resolved)
        except OSError:
            pass
        # Handle macOS `/private/var` <-> `/var` and `/private/tmp` <-> `/tmp` alias spellings even if path no longer exists.
        for v in list(variants):
            if v.startswith("/private/var/") and v[len("/private"):] not in variants:
                variants.append(v[len("/private"):])
            elif v.startswith("/var/") and ("/private" + v) not in variants:
                variants.append("/private" + v)
            elif v.startswith("/private/tmp/") and v[len("/private"):] not in variants:
                variants.append(v[len("/private"):])
            elif v.startswith("/tmp/") and ("/private" + v) not in variants:
                variants.append("/private" + v)
        for v in variants:
            if v not in seen:
                seen.add(v)
                expanded.append((v, placeholder))
    # Replace longer prefixes first so `/private/var/.../session` wins before `/private/var/...`.
    expanded.sort(key=lambda item: len(item[0]), reverse=True)
    return expanded


def _scan_patch_warnings(patch_bytes: bytes, replacements: list[tuple[str, str]]) -> list[str]:
    if not patch_bytes:
        return []
    text = patch_bytes.decode("utf-8", errors="replace")
    warnings: list[str] = []
    matched_placeholders: list[str] = []
    for raw, placeholder in replacements:
        if raw and raw != "/" and raw in text and placeholder not in matched_placeholders:
            matched_placeholders.append(placeholder)
    if matched_placeholders:
        warnings.append(
            "candidate.patch is exported byte-for-byte without path rewriting and contains local path literal(s) matching "
            + ", ".join(f"`{p}`" for p in matched_placeholders)
            + "; inspect the patch before publishing."
        )
    for label, pat in _SECRET_PATTERNS:
        if pat.search(text):
            warnings.append(
                f"candidate.patch matches potential credential pattern `{label}`; review carefully before publishing."
            )
    return warnings


def _evidence_tier(confirm: dict | None, history: list, *, stale_confirmation: bool = False) -> str:
    """Hardware counters, or the weaker task-clock CPU-time tier (stated so reviewers can weigh it)."""
    if stale_confirmation:
        return "none (stale confirmation)"
    if confirm is not None:
        tier = confirm.get("ship_ready_tier")
        if tier == "cpu_time":
            return "cpu_time (task-clock CPU time + A/A controls + wall co-gate; no hardware counters)"
        if tier == "hardware" or (tier is None and confirm.get("ship_ready") is True):
            return "hardware"
        return "none (not ship-ready)"
    if history and history[-1].get("accepted_tier") == "cpu_time":
        return "cpu_time (task-clock CPU time + A/A controls + wall co-gate; no hardware counters)"
    return "hardware" if history and history[-1].get("accepted") else "none"


def _evidence_note_line(confirm: dict | None, history: list, *, stale_confirmation: bool = False) -> str:
    if stale_confirmation:
        return "- Recorded by `cpu-xray`, but confirmation artifacts no longer match the session state (`STALE_CONFIRMATION`)."
    if confirm is not None:
        tier = confirm.get("ship_ready_tier")
        if tier == "cpu_time":
            return (
                "- Verified with `cpu-xray` on task-clock CPU time + A/A-controlled palindromic ABBA and wall-time co-gate "
                "(no hardware PMU counters)."
            )
        if tier == "hardware" or (tier is None and confirm.get("ship_ready") is True):
            return "- Profiled and verified with `cpu-xray` (hardware PMU counters + A/A-controlled palindromic ABBA)."
        return "- Measured with `cpu-xray`; confirmation gates did not reach `SHIP_READY`."
    if history and history[-1].get("accepted_tier") == "cpu_time":
        return (
            "- Screened with `cpu-xray` iteration timing on task-clock CPU time (no hardware PMU counters); "
            "not yet independently confirmed with `cpu-xray confirm`."
        )
    if history and history[-1].get("accepted"):
        return (
            "- Screened with `cpu-xray` iteration timing (hardware PMU counters); "
            "not yet independently confirmed with `cpu-xray confirm`."
        )
    return "- Recorded by `cpu-xray`; no accepted or confirmed optimization tier is established."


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
    patch_bytes = b""
    patch_source = "omitted"
    patch_error: str | None = None
    stale_reasons: list[str] = []
    git_root = session.get("git_root")
    promoted = sdir / "best" / "promoted.patch"
    confirmed_patch = sdir / "confirm" / "confirmed.patch"

    verdict = "NEEDS_WORK"
    stale_confirmation = False
    if confirm is not None:
        verdict = confirm.get("verdict") or ("SHIP_READY" if confirm.get("ship_ready") else "NEEDS_WORK")
        confirmed_sha = confirm.get("candidate_sha256")
        current_sha = session.get("incumbent_sha256")
        source = str(confirm.get("candidate_source") or "")
        if source.startswith("promoted_iter_"):
            inc_iter = session.get("incumbent_iteration")
            if isinstance(inc_iter, int) and inc_iter > 0 and source != f"promoted_iter_{inc_iter}":
                stale_confirmation = True
                stale_reasons.append(
                    f"The confirmation report targets `{source}`, whereas the current promoted incumbent is "
                    f"`promoted_iter_{inc_iter}`; re-run `cpu-xray confirm` before submitting."
                )
            if confirmed_sha and current_sha and confirmed_sha != current_sha:
                stale_confirmation = True
                stale_reasons.append(
                    "The confirmation report predates the current promoted candidate "
                    f"(`{str(confirmed_sha)[:12]}` vs `{str(current_sha)[:12]}`); "
                    "re-run `cpu-xray confirm` before submitting."
                )
            inc_patch_sha = session.get("incumbent_patch_sha256")
            conf_patch_sha = confirm.get("patch_sha256")
            if inc_patch_sha and conf_patch_sha != inc_patch_sha:
                stale_confirmation = True
                stale_reasons.append(
                    f"The confirmed patch digest (`{str(conf_patch_sha)[:12]}`) differs from the current promoted "
                    f"patch digest (`{str(inc_patch_sha)[:12]}`); re-run `cpu-xray confirm` before submitting."
                )
            inc_bin = session.get("incumbent_binary")
            if confirmed_sha and inc_bin:
                inc_bytes = _read_regular_bytes(Path(str(inc_bin)))
                if inc_bytes is None or _sha256_bytes(inc_bytes) != confirmed_sha:
                    stale_confirmation = True
                    stale_reasons.append(
                        "The promoted candidate binary on disk no longer matches the confirmed `candidate_sha256`; "
                        "re-run `cpu-xray confirm` before submitting."
                    )
            conf_base = confirm.get("base_commit")
            inc_base = session.get("incumbent_base_commit")
            if conf_base and inc_base and conf_base != inc_base:
                stale_confirmation = True
                stale_reasons.append(
                    f"The confirmed base commit (`{str(conf_base)[:12]}`) differs from the promoted base commit "
                    f"(`{str(inc_base)[:12]}`); re-run `cpu-xray confirm` before submitting."
                )
        elif source == "current_executable":
            exe_p = session.get("executable")
            if confirmed_sha and exe_p:
                exe_bytes = _read_regular_bytes(Path(str(exe_p)))
                if exe_bytes is None or _sha256_bytes(exe_bytes) != confirmed_sha:
                    stale_confirmation = True
                    stale_reasons.append(
                        "The current executable binary on disk no longer matches the confirmed `candidate_sha256`; "
                        "re-run `cpu-xray confirm` before submitting."
                    )
            conf_base = confirm.get("base_commit")
            if conf_base and git_root:
                cur_head = _git_head_sha(Path(git_root))
                if cur_head and cur_head != conf_base:
                    stale_confirmation = True
                    stale_reasons.append(
                        f"Repository HEAD moved since confirmation (`{str(conf_base)[:12]}` -> `{cur_head[:12]}`); "
                        "re-run `cpu-xray confirm` before submitting."
                    )

        if "patch_sha256" in confirm:
            expected_patch_sha = confirm.get("patch_sha256")
            if expected_patch_sha is None:
                patch_bytes = b""
                patch_source = "omitted"
            else:
                loaded_bytes = _read_regular_bytes(confirmed_patch)
                patch_source = "confirmed.patch"
                if loaded_bytes is None and source.startswith("promoted_iter_"):
                    loaded_bytes = _read_regular_bytes(promoted)
                    patch_source = "promoted.patch"
                if loaded_bytes is None:
                    stale_confirmation = True
                    patch_error = "confirmed patch artifact is missing"
                    stale_reasons.append(
                        "The confirmed patch artifact is missing from the session; re-run `cpu-xray confirm`."
                    )
                elif _sha256_bytes(loaded_bytes) != expected_patch_sha:
                    stale_confirmation = True
                    patch_error = "confirmed patch digest mismatch"
                    stale_reasons.append(
                        "The saved patch digest does not match `confirm_report.json` (`patch_sha256` mismatch); "
                        "re-run `cpu-xray confirm`."
                    )
                else:
                    patch_bytes = loaded_bytes
        else:
            # Legacy v1 confirm_report.json without patch_sha256 binding: prefer saved promoted.patch over live git diff.
            loaded_promoted = _read_regular_bytes(promoted)
            if loaded_promoted is not None:
                patch_bytes = loaded_promoted
                patch_source = "promoted.patch"
            elif git_root and scope_paths is not None:
                raw_patch, patch_error = _git_patch(Path(git_root), paths=scope_paths)
                patch_bytes = raw_patch.encode("utf-8")
                patch_source = "git_scoped"
            elif git_root:
                raw_patch, patch_error = _git_patch(Path(git_root))
                patch_bytes = raw_patch.encode("utf-8")
                patch_source = "git_full"

        if stale_confirmation:
            verdict = "STALE_CONFIRMATION"
    else:
        if history and history[-1].get("accepted"):
            verdict = "ACCEPTED (unconfirmed)"
        elif history and history[-1].get("accepted_tier") == "cpu_time":
            verdict = "ACCEPTED_CPU_TIME (unconfirmed)"
        loaded_promoted = _read_regular_bytes(promoted)
        if loaded_promoted is not None:
            patch_bytes = loaded_promoted
            patch_source = "promoted.patch"
        elif git_root and scope_paths is not None:
            raw_patch, patch_error = _git_patch(Path(git_root), paths=scope_paths)
            patch_bytes = raw_patch.encode("utf-8")
            patch_source = "git_scoped"
        elif git_root:
            raw_patch, patch_error = _git_patch(Path(git_root))
            patch_bytes = raw_patch.encode("utf-8")
            patch_source = "git_full"

    if len(patch_bytes) > _MAX_PATCH_BYTES:
        raise ValueError(f"candidate patch exceeds {_MAX_PATCH_BYTES} bytes")
    has_nonempty_patch = bool(patch_bytes.strip())

    replacements = _build_replacements(sdir, session)
    patch_warnings = _scan_patch_warnings(patch_bytes if has_nonempty_patch else b"", replacements)

    lines: list[str] = [
        f"# CPU X-Ray Optimization Dossier: `{Path(str(session['original_argv'][0])).name}`",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Evidence tier:** `{_evidence_tier(confirm, history, stale_confirmation=stale_confirmation)}`",
        f"- **Workload:** `{' '.join(str(a) for a in session['original_argv'])}`",
        f"- **Frozen baseline:** `{session.get('frozen_baseline_sha256', 'unknown')[:12]}`",
    ]
    if confirm is not None:
        lines.append(f"- **Candidate:** `{str(confirm.get('candidate_sha256') or 'unknown')[:12]}`")
        if confirm.get("base_commit"):
            lines.append(f"- **Base commit:** `{str(confirm['base_commit'])[:12]}`")
        lines.append(f"- **Correctness mode:** `{confirm.get('correctness_mode', 'byte_exact')}`")
        ver = confirm.get("verification")
        if isinstance(ver, dict):
            vcases = ver.get("cases") or []
            v_done = sum(1 for r in vcases if isinstance(r, dict) and r.get("verified") is True and r.get("passed") is True)
            v_total = max(len(vcases), int(ver.get("expected_cases") or 0))
            v_status = "PASS" if ver.get("all_cases_covered") else "INCOMPLETE/FAILED"
            lines.append(
                f"- **Verification oracle:** {v_status} (`{v_done}/{v_total}` case(s) verified)"
            )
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
    patch_digest_preview = _sha256_bytes(patch_bytes)[:12] if has_nonempty_patch else None
    lines.append(
        f"- **Patch artifact:** `{'candidate.patch' if has_nonempty_patch else 'omitted'}`"
        + (f" (`sha256:{patch_digest_preview}`, source=`{patch_source}`)" if patch_digest_preview else "")
        + (f" ({patch_error})" if patch_error and not has_nonempty_patch else "")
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
            lines.append("| # | Kind | Args | Parity | Wall | Cycles | Verdict |")
            lines.append("|---:|---|---|---|---:|---:|---|")
            for idx, ho in enumerate(held, start=1):
                args_s = shorten_middle(str(ho.get("args_str") or "").replace("|", "/"))
                kind_s = "recorded case" if ho.get("kind") == "recorded" else "held-out"
                lines.append(
                    f"| {idx} | {kind_s} | `{args_s}` | {'PASS' if ho.get('parity_ok') else 'FAIL'} | "
                    f"{_ratio(ho.get('wall_speedup'))} | {_ratio(ho.get('cycle_reduction_ratio'))} | "
                    f"`{ho.get('verdict')}` |"
                )
            if any(ho.get("kind") == "recorded" for ho in held):
                lines.append(
                    "- Recorded cases (`hunt --case`) were visible during tuning; they guard against "
                    "regressions but are not unseen held-out evidence."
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
                cmd_s = shorten_middle(str(tc.get("command") or "").replace("|", "/"))
                st_s = "PASS" if tc.get("passed") else f"FAIL (exit={tc.get('exit_code')})"
                lines.append(f"| {idx} | `{cmd_s}` | {st_s} | {_num(tc.get('wall_ms'), '{:.0f}')} ms |")
        else:
            lines.append("_None supplied._")

        advisories = list(confirm.get("advisories") or [])
        if stale_reasons:
            advisories = stale_reasons + advisories
        elif stale_confirmation:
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
                    f"{_ratio(row.get('wall_speedup'))} | {_ratio(row.get('cycle_reduction_ratio'))} | "
                    f"{_ratio(row.get('instruction_ratio'))} | {hyp} |"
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

    if patch_warnings:
        lines.extend(["", "## Patch Review Warnings"])
        for pw in patch_warnings:
            lines.append(f"- {pw}")

    if patch_source in ("confirmed.patch", "promoted.patch"):
        patch_scope_note = (
            f"- Patch exported byte-for-byte from frozen `{patch_source}` artifact "
            "(limited to files recorded at promotion/confirmation; never rewritten by prose path redaction)."
        )
    elif scope_paths:
        patch_scope_note = "- Patch limited to files recorded by iteration history."
    else:
        patch_scope_note = "- Patch is the full tracked working-tree diff (no iteration file list recorded)."

    lines.extend([
        "",
        "## Notes",
        "- Warm-cache execution measured; cold-disk/first-touch I/O regimes are not established unless explicitly tested.",
        patch_scope_note,
        _evidence_note_line(confirm, history, stale_confirmation=stale_confirmation),
        "- This dossier was generated from recorded evidence; it is not a correctness proof beyond the listed gates.",
        "- Path sanitization applies to `PR_SUMMARY.md` prose only (`candidate.patch` is exported verbatim); review both files before publishing.",
    ])

    summary = _sanitize("\n".join(lines) + "\n", replacements).encode("utf-8")

    out.mkdir(mode=0o700, parents=True)
    written_patch_sha: str | None = None
    try:
        summary_path = out / "PR_SUMMARY.md"
        _write_private(summary_path, summary)
        patch_path: Path | None = None
        if has_nonempty_patch:
            patch_path = out / "candidate.patch"
            _write_private(patch_path, patch_bytes)
            written_patch_sha = _sha256_bytes(patch_path.read_bytes())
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
        "patch_sha256": written_patch_sha,
        "patch_source": patch_source if patch_path else None,
        "patch_warnings": patch_warnings,
        "verdict": verdict,
    }
