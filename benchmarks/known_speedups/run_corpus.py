#!/usr/bin/env python3
"""Measure cpu-xray against programs with a known bottleneck and a known fix.

For each case directory (slow.c, fast.c, case.json) the runner:

1. builds slow.c in a fresh git repository and runs `cpu-xray hunt`;
   a *hit* means the expected function is the #1 hotspot;
2. replaces the source with fast.c and runs `cpu-xray iterate --promote`;
   the fix should be accepted at the chosen evidence tier;
3. runs `iterate --allow-unchanged-binary` against the promoted binary
   (A/A: identical code) `--aa-runs` times; any acceptance is a false accept.

Results are printed as a table and optionally written as JSON. Run from the
repository root:

    python3 benchmarks/known_speedups/run_corpus.py --json /tmp/corpus.json

`--evidence auto` uses hardware counters when `cpu-xray doctor` reports them
and the CPU-time tier otherwise. Expect several minutes per case.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ACCEPT_VERDICTS = {"hardware": "ACCEPTED", "cpu-time": "ACCEPTED_CPU_TIME"}


def cpu_xray(*args: str, cwd: Path | None = None, timeout: float = 1800.0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-m", "cpu_xray.cli", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=timeout)


def resolve_evidence(requested: str) -> str:
    if requested != "auto":
        return requested
    proc = cpu_xray("doctor", "--json")
    report = json.loads(proc.stdout)
    acceptance = report.get("capabilities", {}).get("acceptance_evidence", "")
    return "hardware" if acceptance.startswith("hardware") else "cpu-time"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=corpus", "-c", "user.email=corpus@localhost", *args],
                   cwd=repo, check=True, capture_output=True)


def run_case(case_dir: Path, work: Path, *, evidence: str, rounds: int, aa_runs: int,
             compiler: str, hunt_only: bool = False) -> dict:
    spec = json.loads((case_dir / "case.json").read_text())
    repo = work / "repo"
    repo.mkdir()
    shutil.copy(case_dir / "slow.c", repo / "prog.c")
    (repo / ".gitignore").write_text("prog\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "slow")
    build = f"{compiler} -O2 -g -o prog prog.c"
    subprocess.run(build, shell=True, cwd=repo, check=True)
    result: dict = {"case": case_dir.name, "expected_function": spec["function"], "evidence": evidence}

    started = time.monotonic()
    session = work / "session"
    hunt = cpu_xray("hunt", "--output", str(session), "--repo", str(repo), "--build", build, "--json",
                    "--", "./prog", *spec.get("args", []), cwd=repo)
    result["hunt_seconds"] = round(time.monotonic() - started, 1)
    if hunt.returncode != 0:
        result["error"] = f"hunt failed ({hunt.returncode}): {hunt.stderr.strip()[-400:]}"
        return result
    data = json.loads(hunt.stdout).get("session") or {}
    names = [h.get("bare_name") or h.get("function") for h in data.get("hotspots") or []]
    result["profile_mode"] = data.get("profile_mode")
    result["batch"] = data.get("batch")
    result["top_hotspots"] = names[:3]
    result["hotspot_rank"] = names.index(spec["function"]) + 1 if spec["function"] in names else None
    result["hotspot_hit"] = result["hotspot_rank"] == 1
    if not result["hotspot_hit"]:
        result["hunt_warnings"] = data.get("warnings")
    target = data.get("target") or {}
    result["regime"] = target.get("regime")
    advice = (target.get("forensics") or "").partition("top advice: ")[2].split("\n")[0]
    result["advice"] = advice
    result["advice_hit"] = (result["hotspot_hit"] and result["regime"] == spec["expected_regime"]
                            and spec["advice_keyword"] in advice.lower())
    if hunt_only:
        return {**result, "fix_verdict": "not tried", "fix_accepted": None, "aa_runs": [], "false_accepts": 0}

    shutil.copy(case_dir / "fast.c", repo / "prog.c")
    started = time.monotonic()
    fix = cpu_xray("iterate", str(session), "--hypothesis", "known fix", "--rounds", str(rounds),
                   "--evidence", evidence, "--promote", "--json")
    result["fix_seconds"] = round(time.monotonic() - started, 1)
    row = json.loads(fix.stdout) if fix.stdout.strip().startswith("{") else {}
    result["fix_verdict"] = row.get("verdict") or f"error: {fix.stderr.strip()[-300:]}"
    result["fix_exit_code"] = fix.returncode
    result["fix_accepted"] = row.get("verdict") == ACCEPT_VERDICTS[evidence] and fix.returncode == 0
    result["fix_speedup"] = row.get("cpu_time_speedup") if evidence == "cpu-time" else row.get("wall_speedup")
    if row.get("verdict") != ACCEPT_VERDICTS[evidence]:
        result["fix_reasons"] = (row.get("cpu_time_gate") or {}).get("reasons") or row.get("error")
    if not result["fix_accepted"]:
        # The fix was not promoted, so the session baseline is still slow.c. Put slow.c back so the
        # A/A runs below compare identical code instead of re-testing the fix.
        shutil.copy(case_dir / "slow.c", repo / "prog.c")
        subprocess.run(build, shell=True, cwd=repo, check=True)

    aa = []
    for index in range(aa_runs):
        proc = cpu_xray("iterate", str(session), "--hypothesis", f"A/A {index + 1}", "--rounds", str(rounds),
                        "--evidence", evidence, "--allow-unchanged-binary", "--simulate", "never", "--json")
        try:
            aa_row = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
        except ValueError:
            aa_row = {}
        verdict = str(aa_row.get("verdict") or "error")
        accepted = bool(aa_row.get("accepted") or aa_row.get("accepted_tier")) or verdict in ACCEPT_VERDICTS.values()
        # An A/A run that crashed or produced no verdict says nothing about false accepts; count it
        # as an error so a broken harness cannot score a clean 0/N.
        errored = not accepted and (not aa_row or verdict.lower().startswith("error") or proc.returncode not in (0, 1))
        aa.append({"verdict": verdict, "exit_code": proc.returncode, "accepted": accepted or proc.returncode == 0,
                   "error": errored,
                   **({"stderr_tail": proc.stderr.strip()[-300:]} if errored else {})})
    result["aa_runs"] = aa
    result["false_accepts"] = sum(1 for run in aa if run["accepted"])
    result["aa_errors"] = sum(1 for run in aa if run["error"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="*", help="Case names (default: all)")
    parser.add_argument("--evidence", choices=["auto", "hardware", "cpu-time"], default="auto")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--aa-runs", type=int, default=2)
    parser.add_argument("--hunt-only", action="store_true",
                        help="Only check the hotspots, for hosts whose evidence cannot accept a fix (see `cpu-xray doctor`)")
    parser.add_argument("--compiler", default=os.environ.get("CC", "cc"))
    parser.add_argument("--json", help="Write results to this file")
    parser.add_argument("--keep", action="store_true", help="Keep work directories")
    args = parser.parse_args()

    evidence = resolve_evidence(args.evidence)
    cases = sorted(p for p in HERE.iterdir() if (p / "case.json").is_file())
    if args.cases:
        cases = [p for p in cases if p.name in set(args.cases)]
    results = []
    for case_dir in cases:
        work = Path(tempfile.mkdtemp(prefix=f"cpu-xray-corpus-{case_dir.name}-"))
        try:
            results.append(run_case(case_dir, work, evidence=evidence, rounds=args.rounds,
                                    aa_runs=args.aa_runs, compiler=args.compiler, hunt_only=args.hunt_only))
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            results.append({"case": case_dir.name, "error": str(error)})
        finally:
            if not args.keep:
                shutil.rmtree(work, ignore_errors=True)
        print(json.dumps(results[-1]), file=sys.stderr)

    scored = [r for r in results if "error" not in r]
    aa_total = sum(len(r["aa_runs"]) for r in scored)
    summary = {
        "evidence": evidence,
        "cases": len(results),
        "errors": len(results) - len(scored),
        "hotspot_hit_rate": (sum(r["hotspot_hit"] for r in scored) / len(scored)) if scored else None,
        "advice_hit_rate": (sum(r["advice_hit"] for r in scored) / len(scored)) if scored else None,
        "fix_accept_rate": (sum(r["fix_accepted"] for r in scored) / len(scored)) if scored and not args.hunt_only else None,
        "aa_false_accepts": sum(r["false_accepts"] for r in scored),
        "aa_runs": aa_total,
        "aa_errors": sum(r.get("aa_errors", 0) for r in scored),
        "fix_errors": sum(1 for r in scored if str(r.get("fix_verdict", "")).startswith("error")),
    }
    print(f"{'case':<20} {'hotspot':<8} {'top':<28} {'fix verdict':<26} {'speedup':>8} {'A/A false':>9}")
    for r in results:
        if "error" in r:
            print(f"{r['case']:<20} ERROR {r['error'][:90]}")
            continue
        speedup = f"{r['fix_speedup']:.2f}x" if isinstance(r.get("fix_speedup"), (int, float)) else "-"
        print(f"{r['case']:<20} {'hit' if r['hotspot_hit'] else 'MISS':<8} {','.join(map(str, r['top_hotspots']))[:28]:<28} "
              f"{r['fix_verdict'][:26]:<26} {speedup:>8} {r['false_accepts']:>4}/{len(r['aa_runs'])}"
              + (f" ({r['aa_errors']} errored)" if r.get("aa_errors") else ""))
    print(json.dumps(summary))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    ok = (summary["errors"] == 0 and summary["aa_false_accepts"] == 0 and summary["aa_errors"] == 0
          and summary["fix_errors"] == 0
          and summary["hotspot_hit_rate"] == 1.0 and (args.hunt_only or summary["fix_accept_rate"] == 1.0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
