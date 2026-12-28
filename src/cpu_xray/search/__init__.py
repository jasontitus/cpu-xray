"""Bounded kernel search for native CPUs and cross-compiled models."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from cpu_xray.cpu_profiles import detect_local_cpu_id
from cpu_xray.profiler import CPU_TIME_TIER_MAX_STEAL, read_proc_stat_steal
from . import build, evidence, plan


def register(sub):
    p = sub.add_parser("search", help="Sweep C kernels on this host and optionally under QEMU user mode")
    p.add_argument("recipe", help="s16, q4 or a directory with search.json, reference.c and kernel.c")
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--report", action="store_true", help="Read a saved result directory or JSON file")
    dest.add_argument("--init", type=Path, help="Copy the recipe to a new, editable directory")
    dest.add_argument("--out", type=Path, help="New result directory for sources and evidence")
    p.add_argument("--emulate", default="", help="Also screen comma-separated CPU profiles with QEMU user mode")
    p.add_argument("--max-text-bytes", type=int, default=4096, help="Kernel code budget, default 4096")
    p.add_argument("--max-scratch-bytes", type=int, help="Maximum temporary storage at the largest length")
    p.add_argument("--pin-cpu", type=int, help="Linux CPU index, default first allowed CPU")
    p.add_argument("--rounds", type=int, default=12, help="Fresh confirmation rounds, default 12, minimum 6")
    p.add_argument("--batch-ms", type=int, default=5, help="Target CPU time per confirmation batch")
    p.add_argument("--json", action="store_true", help="Also print full results")
    p.set_defaults(func=command)


def measurements(work, spec, pin, rounds, ms, confidence, control=False, confirm=False):
    cases = {}
    for i, key in enumerate(("train", "holdout") if confirm else ("train",)):
        raw = build.call(["./bench", str(i), str(int(control)), str(rounds), str(ms), str(pin)],
                         work, timeout=max(60, 1 + rounds * ms * len(spec[key]) // 10))
        cases.update(evidence.parse(raw, spec[key], rounds, confidence))
    return cases


def choose(rows):
    """A single pick for confirmation. Smaller text breaks exact score ties."""
    eligible = (n for n in rows if rows[n].get("score", 0) > 1)
    return min(eligible, key=lambda n: (-rows[n]["score"], rows[n]["text_bytes"], n), default=None)


def deduplicate(rows):
    """Screen a release binary once even when Clang folded several unroll choices."""
    seen = {}
    for name, row in rows.items():
        if row["status"] != "built":
            continue
        key = row["binary_sha256"], row["scratch_bytes"]
        if key in seen:
            row.update(status="duplicate", duplicate_of=seen[key])
        else:
            seen[key] = name


def classify(result):
    """A noisy VM can suggest code for a rerun, never a deployment decision."""
    if result["reasons"]:
        result["verdict"] = "inconclusive"
    elif result.get("host_steal_fraction", 0) > CPU_TIME_TIER_MAX_STEAL:
        result.update(verdict="provisional_region_gain", trial=result["selected"])
    else:
        result.update(verdict="local_region_gain", recommended=result["selected"])


def native(result, work, spec, args, pin):
    rows = result["variants"]
    # Timing is sequential. No compiler workers are active during a comparison.
    for name, row in rows.items():
        if row["status"] != "built":
            continue
        try:
            sample = measurements(work/name, spec, pin, 6, max(1, args.batch_ms//2), 0.90)
            row.update(status="screened", screen=sample, feedback=evidence.feedback(sample))
        except (ValueError, subprocess.TimeoutExpired) as e:
            row.update(status="rejected", error=str(e))

    # If cycles are present anywhere, do not reward candidates that lost them.
    cycles = any(any(r[3] is not None for r in c["rows"]) for row in rows.values()
                 for c in row.get("screen", {}).values())
    for row in rows.values():
        if row["status"] == "screened":
            row["score"] = evidence.score(row["screen"], cycles)
    selected = choose(rows)
    result.update(selected=selected, recommended=None, metrics=evidence.metrics(cycles),
                  verdict="no_screen_gain", pin_cpu=None if pin < 0 else pin)
    if not selected:
        return
    row = rows[selected]
    directory = work/selected
    # The release executable is frozen across the screen and confirmation.
    if build.digest(directory / "bench") != row["binary_sha256"]:
        raise ValueError("Selected executable changed after screening")
    count = len(spec["train"] + spec["holdout"])
    confidence = 1 - .05 / (3 * count * len(evidence.metrics(cycles)))
    start = read_proc_stat_steal()
    confirmation = {}
    result["confirmation"] = confirmation
    try:
        for key in ("before", "fresh", "after"):
            confirmation[key] = measurements(directory, spec, pin, args.rounds, args.batch_ms,
                                            confidence, control=key != "fresh", confirm=True)
        reasons = evidence.decide(**confirmation, with_cycles=cycles)
    except (ValueError, subprocess.TimeoutExpired) as e:
        reasons = [str(e)]
    if build.digest(directory / "bench") != row["binary_sha256"]:
        raise ValueError("Selected executable changed during confirmation")
    end = read_proc_stat_steal()
    if start and end and end[1] > start[1]:
        result["host_steal_fraction"] = (end[0] - start[0]) / (end[1] - start[1])
    result["reasons"] = reasons
    classify(result)


def guest(result, work, spec):
    rows = result["variants"]
    target = result["target"]
    sizes = spec["train"] + spec["holdout"]
    for name, row in rows.items():
        if row["status"] != "built":
            continue
        try:
            counts = build.emulate(work/name, target, sizes)
            ratios = {n: c["reference"]/c["kernel"] for n, c in counts.items()}
            row.update(status="screened", guest_instructions=counts,
                       score=min(ratios[str(n)] for n in spec["train"]))
        except (ValueError, subprocess.TimeoutExpired) as e:
            row.update(status="rejected", error=str(e))
    selected = choose(rows)
    result.update(selected=selected, recommended=None, verdict="no_screen_gain")
    if selected:
        counts = rows[selected]["guest_instructions"]
        repeated = build.emulate(work/selected, target, sizes)
        if repeated != counts:
            result["verdict"] = "unstable_trace"
        elif all(c["kernel"] < c["reference"] for c in counts.values()):
            result.update(verdict="guest_instruction_reduction", shortlist=selected)
        else:
            result["verdict"] = "no_holdout_gain"


def search(args):
    if (not 6 <= args.rounds <= 100 or not 1 <= args.batch_ms <= 100 or args.max_text_bytes <= 0
            or (args.max_scratch_bytes is not None and args.max_scratch_bytes < 0)):
        raise ValueError("Use 6..100 rounds, 1..100 ms, positive code and nonnegative scratch limits")
    allowed = sorted(os.sched_getaffinity(0)) if sys.platform == "linux" else []
    if args.pin_cpu is not None and args.pin_cpu not in allowed:
        raise ValueError("Choose an allowed Linux CPU index")
    pin = args.pin_cpu if args.pin_cpu is not None else (allowed[0] if allowed else -1)
    build.tools(args.emulate)
    targets = [build.target()] + [build.target(n.strip()) for n in args.emulate.split(",") if n.strip()]
    if len({t["name"] for t in targets}) != len(targets):
        raise ValueError("Duplicate CPU target")
    dst = args.out.resolve()
    spec, variants = plan.load_project(args.recipe, dst)
    try:
        cpu_id = detect_local_cpu_id()
    except ValueError:
        cpu_id = None
    report = {"schema": "cpu-xray.search.v1", "ship_ready": False, "plan": spec, "columns": evidence.COLUMNS,
              "host": {"platform": platform.system(), "machine": platform.machine(), "profile": cpu_id},
              "compiler": build.call(["clang", "--version"], dst).splitlines()[0],
              "inputs": {p: plan.digest(dst/p) for p in plan.FILES},
              "driver": {p: plan.digest(plan.ROOT/p) for p in ("fixture.h", "bench.c", "guest.c")},
              "budgets": {"text": args.max_text_bytes, "scratch": args.max_scratch_bytes},
              "rounds": args.rounds, "batch_ms": args.batch_ms, "results": {}}
    for t in targets:
        print(f"Checking {len(variants)} variants for {t['name']}", file=sys.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs = {n: pool.submit(build.prepare, n, v, work, t, spec, dst, args) for n, v in variants.items()}
            rows = {n: job.result() for n, job in jobs.items()}
            deduplicate(rows)
            result = {"target": t, "variants": rows}
            report["results"][t["name"]] = result
            if "qemu" in t:
                guest(result, work, spec)
            else:
                native(result, work, spec, args, pin)
            if not any(v["status"] == "screened" for v in rows.values()):
                result["verdict"] = "no_eligible_candidates"
            for f, digest in report["inputs"].items():
                if plan.digest(dst/f) != digest:
                    raise ValueError("Search inputs changed")
            if result.get("recommended") or result.get("trial"):
                selected = result["selected"]
                src = work / selected / "kernel.c"
                if plan.digest(src) != rows[selected]["source_sha256"]:
                    raise ValueError("Selected source changed")
                result["source_file"] = "local-trial.c" if result.get("trial") else "local-candidate.c"
                shutil.copyfile(src, dst/result["source_file"])
            tmp_report = dst/"results.tmp"
            tmp_report.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
            tmp_report.replace(dst/"results.json")
    return report


def render(report):
    lines = ["Local single-thread region timing. Guest results count instructions only."]
    for name, result in report["results"].items():
        rows = result["variants"]
        pick = result["selected"]
        passed = sum(v["status"] == "screened" for v in rows.values())
        lines.append(f"{name:<20} {passed}/{len(rows)} screened   {result['verdict']}   {pick or 'none'}")
        if pick:
            row = rows[pick]
            lines.append(f"  Code {row['text_bytes']} B, scratch up to {row['scratch_bytes']} B")
        if result.get("source_file"):
            lines.append(f"  Review {result['source_file']} on the deployment host")
        if result.get("trial"):
            lines.append("  Excessive VM steal. Repeat on a quiet host before using the result.")
        if pick and rows[pick].get("feedback"):
            lines.extend("  " + signal for signal in rows[pick]["feedback"])
        if not passed:
            lines.append("  " + next((v["error"] for v in rows.values() if "error" in v), "Check size limits"))
        if "host_steal_fraction" in result:
            lines.append(f"  VM steal {result['host_steal_fraction']:.1%} of host busy time during confirmation")
        if "fresh" in result.get("confirmation", {}):
            for size, c in result["confirmation"]["fresh"].items():
                kind = "holdout" if int(size) in report["plan"]["holdout"] else "repeat"
                labels = []
                for metric in result["metrics"]:
                    v = c["intervals"].get(metric)
                    if v:
                        labels.append(f"{metric} {v['ratio']:.2f}x [{v['lower']:.2f}, {v['upper']:.2f}]")
                lines.append(f"  {kind:<7} {size:>7}  " + "  ".join(labels))
        if "shortlist" in result:
            counts = rows[result["shortlist"]]["guest_instructions"]
            lines.append("  Guest instructions (size, reference -> candidate)  " +
                         ", ".join(f"{n} {c['reference']} -> {c['kernel']}" for n, c in counts.items()))
        lines.extend("  " + reason for reason in result.get("reasons", []))
    return "\n".join(lines)


def command(args):
    if args.init:
        plan.load_project(args.recipe, args.init)
        print(f"Created {args.init}")
        return 0
    if args.report:
        path = Path(args.recipe)
        report = json.loads((path/"results.json" if path.is_dir() else path).read_text())
        if not isinstance(report, dict) or report.get("schema") != "cpu-xray.search.v1":
            raise ValueError("Expected a search results file")
        try:
            print(json.dumps(report, allow_nan=False) if args.json else render(report))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Malformed search results ({exc})") from exc
        return 0
    report = search(args)
    print(json.dumps(report, allow_nan=False) if args.json else render(report))
    print(f"Saved {args.out / 'results.json'}", file=sys.stderr)
    return 2 if any(r["verdict"] == "no_eligible_candidates" for r in report["results"].values()) else 0
