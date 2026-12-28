"""Command-Line Interface (`cpu-xray`) for CPU X-Ray v0.2."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

from . import __version__
from .autopilot import confirm_session, hunt_command, iterate_session, session_status
from .pr_dossier import export_pr_dossier
from .autotuner import (
    build_llm_optimization_prompt,
    confirm_autotune_winner,
    measurement_cpu_id,
    evaluate_and_sweep_llm_response,
    require_spliceable_chunk,
    splice_candidate_into_file_text,
)
from .c_harness import run_c_api_harness
from .compilation import (
    prepare_candidate,
    seal_compilation,
    verify_candidate,
    verify_compilation,
)
from .cost_model import (
    evaluate_cpu_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from .cpu_profiles import CPU_PROFILES, resolve_cpu_profile
from .diff_tester import run_differential_micro_fuzz
from .hotspot import (
    discover_hotspots_live,
    discover_static_candidates,
    extract_optimization_chunk,
    parse_xctrace_bundle,
)
from .trace_instructions import discover_hot_instructions_live
from .linux_perf import is_perf_data, parse_perf_hotspots, parse_perf_instruction_data
from .ir_asm_analyzer import analyze_source_function
from .profiler import (accepts_autotune_winner, describe_cpu_time_evidence, query_host_status,
                       run_abba_comparison, run_memory_hierarchy_probe)
from .source_edit import apply_source_replacement
from .sequence import validate_sequence


def cmd_host_status(args: argparse.Namespace) -> int:
    try:
        detected_profile = resolve_cpu_profile("local").to_dict()
        profile_warning = None
    except ValueError as error:
        detected_profile = None
        profile_warning = str(error)
    report: dict[str, Any] = {
        "detected_profile": detected_profile,
        "live_host": query_host_status(),
    }
    if profile_warning:
        report["profile_warning"] = profile_warning
    if args.mem_probe:
        report["memory_hierarchy_probe"] = run_memory_hierarchy_probe(max_kb=args.max_kb)
    print(json.dumps(report, indent=2))
    failed = report["live_host"].get("ok") is False
    if args.mem_probe:
        failed = failed or report["memory_hierarchy_probe"].get("ok") is False
    return 2 if failed else 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import diagnose, render

    report = diagnose()
    print(json.dumps(report, indent=2) if args.json else render(report), end="" if not args.json else "\n")
    return 0 if report["runner_probe"].get("ok") else 2


def cmd_startup(args: argparse.Namespace) -> int:
    from .startup import analyze_startup, render_startup

    cmd_argv = list(args.command or [])
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    if not cmd_argv:
        raise ValueError("startup requires a command after `--`")
    report = analyze_startup(cmd_argv, cwd=args.cwd, repeat=args.repeat, top=args.top,
                             timeout_s=args.timeout_seconds, stdin_path=args.stdin)
    print(json.dumps(report, indent=2) if args.json else render_startup(report), end="" if not args.json else "\n")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    from .memory import profile_memory, render_memory

    cmd_argv = list(args.command or [])
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    if not cmd_argv:
        raise ValueError("memory requires a command after `--`")
    report = profile_memory(cmd_argv, cwd=args.cwd, stdin_path=args.stdin, timeout_s=args.timeout_seconds,
                            top=args.top)
    print(json.dumps(report, indent=2) if args.json else render_memory(report), end="" if not args.json else "\n")
    return 0 if report.get("available") else 2


def cmd_import_bench(args: argparse.Namespace) -> int:
    from .bench_import import compare_results, load_results, render_comparison, render_results

    base = load_results(args.path)
    if args.compare:
        result = compare_results(base, load_results(args.compare), threshold=args.threshold)
        print(json.dumps(result, indent=2) if args.json else render_comparison(result), end="" if not args.json else "\n")
    else:
        print(json.dumps(base, indent=2) if args.json else render_results(base), end="" if not args.json else "\n")
    return 0


def cmd_pprof(args: argparse.Namespace) -> int:
    from .pprof import analyze_profile, load_profile, render_pprof

    root = Path(args.project) if args.project else Path.cwd()
    report = analyze_profile(load_profile(args.profile), sample_type=args.sample_type,
                             project_root=None if args.no_project else root, top_k=args.top)
    print(json.dumps(report, indent=2) if args.json else render_pprof(report, args.profile),
          end="" if not args.json else "\n")
    return 0


def cmd_syscalls(args: argparse.Namespace) -> int:
    from .syscalls import render_syscalls, trace_syscalls

    cmd_argv = list(args.command or [])
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    if not cmd_argv:
        raise ValueError("syscalls requires a command after `--`")
    report = trace_syscalls(cmd_argv, cwd=args.cwd, stdin_path=args.stdin, timeout_s=args.timeout_seconds,
                            top=args.top)
    print(json.dumps(report, indent=2) if args.json else render_syscalls(report), end="" if not args.json else "\n")
    return 0 if report.get("available") else 2


def cmd_discover(args: argparse.Namespace) -> int:
    cmd_argv = list(args.command or [])
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    # A saved perf.data capture is analyzed whole unless --seconds is given.
    import_seconds = args.seconds
    if args.seconds is None:
        args.seconds = 1

    error = ""
    if args.python_profile:
        if not cmd_argv:
            error = "--python-profile requires a Python command after --."
        elif (args.instructions or args.trace or args.source_dir or args.binary or args.debug_file
              or args.trace_output or args.table is not None or args.include_system
              or args.call_graph != "auto" or args.entry or import_seconds is not None
              or args.warmup_seconds):
            error = "--python-profile runs complete fixed work; sampling, source-scan and native-artifact options do not apply."
    elif args.python_timeout is not None:
        error = "--python-timeout requires --python-profile."
    if args.instructions:
        if args.source_dir:
            error = "--instructions requires a live command or --trace, not --source-dir."
        elif args.trace and cmd_argv:
            error = "--instructions accepts either --trace or a live command, not both."
        elif args.trace and not args.binary:
            error = "--trace with --instructions requires --binary for the matching release artifact."
        elif args.include_system:
            error = "--include-system is only supported by default live stack sampling or perf.data import."
    if args.binary and not (args.instructions and args.trace):
        error = "--binary requires --instructions and --trace."
    if args.debug_file is not None and not args.instructions:
        error = "--debug-file requires --instructions."
    if args.trace_output and not (cmd_argv and not args.trace and (args.instructions or sys.platform.startswith("linux"))):
        error = ("--trace-output requires a live command (with --instructions on macOS; "
                 "Linux saves the perf.data capture for either mode).")
    if args.include_system and (args.instructions or args.source_dir
                                or (args.trace and not is_perf_data(args.trace))
                                or not (cmd_argv or args.trace)):
        error = "--include-system is only supported by default live stack sampling or perf.data import."
    if args.table is not None and (not args.trace or args.instructions):
        error = "--table is only supported by aggregate --trace import."
    if args.table is not None and args.trace and is_perf_data(args.trace):
        error = "--table applies to Instruments traces, not perf.data captures."
    if error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    if args.python_profile:
        from .python_profile import discover_python_profile
        try:
            rep = discover_python_profile(
                cmd_argv, cwd=args.cwd, top_k=args.top,
                timeout_s=args.python_timeout if args.python_timeout is not None else 30,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    elif args.trace and is_perf_data(args.trace):
        if args.instructions:
            rep = parse_perf_instruction_data(
                args.trace, args.binary, warmup_seconds=args.warmup_seconds,
                sample_seconds=import_seconds, top_k=args.top, debug_file=args.debug_file,
            )
        else:
            rep = parse_perf_hotspots(args.trace, top_k=args.top, include_system=args.include_system,
                                      warmup_seconds=args.warmup_seconds, sample_seconds=import_seconds)
    elif args.trace:
        if args.instructions:
            rep = parse_xctrace_bundle(
                args.trace, table="auto", top_k=args.top,
                binary_path=args.binary, warmup_seconds=args.warmup_seconds,
                sample_seconds=args.seconds,
                debug_file=args.debug_file,
            )
        else:
            rep = parse_xctrace_bundle(args.trace, table=args.table or "auto", top_k=args.top)
    elif cmd_argv and args.instructions:
        rep = discover_hot_instructions_live(
            cmd_argv,
            cwd=args.cwd,
            sample_seconds=args.seconds,
            warmup_seconds=args.warmup_seconds,
            top_k=args.top,
            trace_output=args.trace_output,
            debug_file=args.debug_file,
            call_graph="dwarf" if args.call_graph == "auto" else args.call_graph,
        )
    elif cmd_argv:
        rep = discover_hotspots_live(
            cmd_argv,
            cwd=args.cwd,
            sample_seconds=args.seconds,
            top_k=args.top,
            include_system=args.include_system,
            warmup_seconds=args.warmup_seconds,
            call_graph=args.call_graph,
            trace_output=args.trace_output,
        )
    elif args.source_dir:
        rep = discover_static_candidates(args.source_dir, top_k=args.top, entry_fn=args.entry or None)
    else:
        print("Error: provide `-- <cmd> [args...]`, `--trace <file.trace>`, or `--source-dir <dir>`.", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    lines = [
        f"=== CPU X-RAY OUTER-LAYER HOTSPOT DISCOVERY (mode={rep.mode}, total={rep.total_weight} {rep.weight_unit}) ==="
    ]
    for w in rep.warnings:
        lines.append(f"WARNING: {w}")
    if rep.exec_counters:
        ec = rep.exec_counters
        pcore = f"{ec.pcore_cycle_share * 100:.1f}%" if ec.pcore_cycle_share is not None else "unavailable"
        if ec.cycles > 0 and ec.instructions > 0:
            hardware = f"cycles={ec.cycles:,} | instructions={ec.instructions:,} | IPC={ec.ipc:.3f}"
        else:
            hardware = "cycles=unavailable | instructions=unavailable | IPC=unavailable"
        cpu_time = getattr(ec, "task_clock_ms", None)
        cpu_text = f" | cpu_time={cpu_time:.2f}ms (task-clock)" if cpu_time else ""
        lines.append(
            f"Whole-Process PMU Telemetry: wall={ec.wall_ms:.2f}ms | {hardware}{cpu_text} | "
            f"P-core={pcore} | peak_rss={ec.peak_rss_mb:.1f}MB"
        )
    if rep.bottleneck_shares:
        bs = ", ".join(f"{k}={v:.1f}%" for k, v in rep.bottleneck_shares.items())
        lines.append(f"Hardware Bottleneck Breakdown: {bs}")

    lines.append("\n| Rank | Exclusive % | Inclusive % | Amdahl @2x (Max) | Function | Location | Top Caller |")
    lines.append("|---:|---:|---:|---:|---|---|---|")
    for h in rep.hotspots:
        loc = h.source_location or (" ".join(h.hot_offsets[:2]) if h.hot_offsets else "-")
        amdahl = f"{h.amdahl_speedup_if_2_0x:.3f}x" if h.amdahl_speedup_if_2_0x is not None else "unavailable"
        ceiling = f"{h.amdahl_max_ceiling:.2f}x" if h.amdahl_max_ceiling is not None else "unavailable"
        helpers = getattr(h, "inlined_library_helpers", None) or []
        label = "<br>running: " if getattr(h, "symbol", "").startswith("py::") else "<br>incl. inlined "
        via = (label + ", ".join(f"`{item['function']}` {item['exclusive_pct']:.1f}%"
                                 for item in helpers[:2])) if helpers else ""
        lines.append(
            f"| {h.rank} | {h.exclusive_pct:.1f}% | {h.inclusive_pct:.1f}% | "
            f"{amdahl} ({ceiling}) | `{h.demangled}`{via} | `{loc}` | `{h.top_caller}` |"
        )
    code = rep.sampled_code
    if code is not None:
        lines.append("\nSampled release instructions (sampling weights, not causal event counts):")
        lines.append(f"Artifact: {code.artifact_path or 'unavailable'}")
        lines.append(
            f"Identity: SHA-256={code.artifact_sha256 or 'unavailable'} | "
            f"UUID={code.image_uuid or 'unavailable'} | architecture={code.architecture or 'unavailable'}"
        )
        lines.append(f"Debug artifact: {code.debug_artifact_path or 'no separate artifact selected'}")
        if code.debug_artifact_path:
            lines.append(
                f"Debug identity: SHA-256={code.debug_artifact_sha256 or 'unavailable'} | "
                f"UUID={code.debug_image_uuid or 'unavailable'}"
            )
        lines.append(f"Runtime load address: {code.runtime_load_address or 'unavailable'}")
        coverage = (
            f"{100 * code.mapped_sample_weight / code.total_sample_weight:.2f}%"
            if code.total_sample_weight > 0 else "unavailable (no samples)"
        )
        lines.append(
            f"Instruction coverage: {code.mapped_sample_weight:g}/{code.total_sample_weight:g} "
            f"sample weight ({coverage}); site percentages use total workload weight."
        )
        for label, weight in (
            ("Innermost source coverage", code.source_sample_weight),
            ("Supplied multi-frame inline coverage", code.inline_sample_weight),
            ("Verified native caller source context", code.contextual_sample_weight),
        ):
            percentage = (
                f"{100 * weight / code.total_sample_weight:.2f}%"
                if code.total_sample_weight > 0 else "unavailable (no samples)"
            )
            lines.append(f"{label}: {weight:g}/{code.total_sample_weight:g} sample weight ({percentage}).")
        lines.append(
            "Source coverage requires an exact instruction and an innermost file/positive line; "
            "multi-frame coverage requires at least two supplied frames, not complete inline ancestry."
        )
        lines.append(
            "Caller context resolves a native return address to a verified call site; "
            "it is not sampled instruction heat or recovered leaf source."
        )
        if not code.available or code.unavailable_reason:
            lines.append(f"UNAVAILABLE: {code.unavailable_reason or 'sampled instruction evidence unavailable'}")
        if code.mapped_sample_weight < code.total_sample_weight:
            lines.append("WARNING: Incomplete instruction coverage; unmapped workload weight is not redistributed.")
        for warning in code.warnings:
            lines.append(f"WARNING: {warning}")
        for site in code.sites:
            lines.append(
                f"\nWeight {site.sample_weight:g} ({site.sample_pct:.2f}%) | "
                f"runtime PC={site.runtime_address or 'unavailable'} | "
                f"object PC={site.object_address or 'unavailable'} | {site.symbol}"
            )
            lines.append(f"  Instruction: {site.instruction or 'unavailable'}")
            lines.append(
                f"  Source: {site.source_status} | symbolizer={site.symbolizer or 'unavailable'}"
            )
            if site.unavailable_reason:
                lines.append(f"  UNAVAILABLE: {site.unavailable_reason}")
            if site.inline_frames:
                lines.append("  DWARF inline chain (innermost -> outermost; all available frames):")
                for frame in site.inline_frames:
                    lines.append(f"    {frame.function} at {frame.file}:{frame.line}:{frame.column}")
            else:
                lines.append("  DWARF inline chain: unavailable")
            if site.context:
                lines.append("  Instruction context (object addresses; => sampled PC):")
                for instruction in site.context:
                    marker = "=>" if instruction.address == site.object_address else "  "
                    lines.append(f"    {marker} {instruction.address}: {instruction.instruction}")
            if site.caller_contexts:
                lines.append("  Native caller contexts (not sampled PCs; leaf DWARF remains unchanged):")
                for caller in site.caller_contexts:
                    lines.append(
                        f"    Weight {caller.sample_weight:g} ({caller.sample_pct:.2f}%) | "
                        f"native return={caller.native_return_address or 'unavailable'} | "
                        f"object call site={caller.callsite_address or 'unavailable'}"
                    )
                    lines.append(f"      Call instruction: {caller.instruction or 'unavailable'}")
                    lines.append(
                        f"      Caller source: {caller.source_status} | "
                        f"symbolizer={caller.symbolizer or 'unavailable'}"
                    )
                    if caller.unavailable_reason:
                        lines.append(f"      UNAVAILABLE: {caller.unavailable_reason}")
                    for frame in caller.inline_frames:
                        lines.append(f"      {frame.function} at {frame.file}:{frame.line}:{frame.column}")
    print("\n".join(lines))
    return 0


def _c_build_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "compile_commands": args.compile_commands,
        "translation_unit": args.translation_unit,
        "extra_cflags": args.cflag,
    }


def cmd_extract_chunk(args: argparse.Namespace) -> int:
    chunk = extract_optimization_chunk(
        args.source, args.function, max_helper_lines=args.max_helper_lines,
        cpu=args.cpu, **_c_build_options(args),
    )
    if args.json:
        print(json.dumps(chunk.to_dict(), indent=2))
    else:
        print(chunk.assembled_prompt_chunk)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    cpu = resolve_cpu_profile(args.cpu)
    src = Path(args.source).resolve()

    ws_kb = args.working_set_kb
    forbid_unsafe = False
    target_file = src
    sampled_profile = getattr(args, "sampled_profile", None)
    if sampled_profile is None and not (src.is_file() and src.suffix in (".s", ".S")):
        chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
        chunk = extract_optimization_chunk(chunk_root, args.function, cpu=args.cpu, **_c_build_options(args))
        target_file = Path(chunk.preprocessing_provenance.get("entry", chunk.file_path))
        forbid_unsafe = chunk.forbid_unsafe
        if ws_kb is None and chunk.table_footprints:
            ws_kb = sum(chunk.table_footprints.values()) / 1024.0

    sprof = analyze_source_function(
        target_file, args.function,
        cpu=cpu, **_c_build_options(args),
        **({"sampled_profile": sampled_profile} if sampled_profile is not None else {}),
    )
    est = evaluate_cpu_cost(
        sprof,
        cpu,
        working_set_kb=ws_kb,
        forbid_unsafe=forbid_unsafe,
        family=args.family,
    )
    print(json.dumps(est.to_dict(), indent=2))
    return 0 if sprof.available and est.est_cycles_per_iter is not None else 2


def cmd_dossier(args: argparse.Namespace) -> int:
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    sampled_profile = getattr(args, "sampled_profile", None)
    if sampled_profile is not None and args.phase == "turn1":
        raise ValueError("--sampled-profile requires a turn2 or full dossier")
    if args.phase == "turn1":
        forbid = args.forbid_unsafe
        ws_kb = args.working_set_kb
        lang = args.lang
        if args.source and args.function:
            src = Path(args.source).resolve()
            chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
            ch = extract_optimization_chunk(chunk_root, args.function, cpu=cpus[0], **_c_build_options(args))
            forbid = forbid or ch.forbid_unsafe
            lang = ch.language
            if ws_kb is None and ch.table_footprints:
                ws_kb = sum(ch.table_footprints.values()) / 1024.0
        print(
            render_turn1_guardrails(
                cpus[0],
                lang=lang,
                forbid_unsafe=forbid,
                working_set_kb=ws_kb,
                family=args.family,
            )
        )
        return 0

    if not args.source or not args.function:
        print("Error: `--source` and `--function` are required for `turn2` and `full` dossiers.", file=sys.stderr)
        return 2

    if args.phase == "turn2":
        src = Path(args.source).resolve()
        target_file = src
        forbid = args.forbid_unsafe
        ws_kb = args.working_set_kb
        if sampled_profile is None:
            chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
            ch = extract_optimization_chunk(chunk_root, args.function, cpu=cpus[0], **_c_build_options(args))
            target_file = Path(ch.preprocessing_provenance.get("entry", ch.file_path))
            forbid = forbid or ch.forbid_unsafe
            if ws_kb is None and ch.table_footprints:
                ws_kb = sum(ch.table_footprints.values()) / 1024.0
        print(
            render_compact_turn2_digest(
                target_file,
                args.function,
                cpus[0],
                working_set_kb=ws_kb,
                forbid_unsafe=forbid,
                family=args.family,
                **_c_build_options(args),
                **({"sampled_profile": sampled_profile} if sampled_profile is not None else {}),
            )
        )
        return 0

    print(
        render_synthesis_dossier(
            args.source,
            args.function,
            cpus,
            working_set_kb=args.working_set_kb,
            family=args.family,
            include_extracted_chunk=not args.no_chunk,
            **_c_build_options(args),
            **({"sampled_profile": sampled_profile} if sampled_profile is not None else {}),
        )
    )
    return 0


def cmd_diff_test(args: argparse.Namespace) -> int:
    verdict = run_differential_micro_fuzz(
        args.baseline,
        args.candidate,
        function_name=args.function,
        abi=args.abi,
        run_abba_on_pass=not args.no_abba,
        abba_rounds=args.rounds,
        output_capacity=args.output_capacity,
        check_unaligned=bool(getattr(args, "check_unaligned", False)),
    )
    print(json.dumps(verdict.to_dict(), indent=2))
    return 0 if verdict.ok and verdict.parity_passed else 2


def cmd_abba(args: argparse.Namespace) -> int:
    base_argv = shlex.split(args.base)
    cand_argv = shlex.split(args.cand)
    if not base_argv or not cand_argv:
        raise ValueError("--base and --cand must each contain an executable command")
    from .work_metrics import normalize_comparison, validate_work
    work = None
    if args.bytes_per_operation is not None or args.operations is not None:
        if not args.fixed_work:
            raise ValueError("Work normalization requires --fixed-work")
        work = validate_work({"bytes_per_operation": args.bytes_per_operation,
                              "operations": args.operations})
    res = run_abba_comparison(
        base_argv,
        cand_argv,
        rounds=args.rounds,
        cwd=args.cwd,
        baseline_label=args.base_label,
        candidate_label=args.cand_label,
        fixed_work=args.fixed_work,
        wait_quiet_s=args.wait_quiet_seconds,
        control=args.control,
        pin_cpu=args.pin_cpu,
        stdin_path=args.stdin,
        batch=args.batch,
        max_rounds=args.max_rounds,
    )
    report = res.to_dict()
    if work is not None:
        report["normalized_work"] = normalize_comparison(report, work)
    print(json.dumps(report, indent=2))
    summary = describe_cpu_time_evidence(report.get("cpu_time_evidence"))
    if summary and not report.get("pmu_ok"):
        if (report.get("sequential") or {}).get("enabled"):
            summary += (" [after sequential stopping this interval is not a valid 95% interval; "
                        "use the sequential decision]")
        print(f"{res.verdict}: {summary}", file=sys.stderr)
    return 0 if res.ok else 2


def cmd_simulate(args: argparse.Namespace) -> int:
    from .cachegrind import compare_simulations, render_comparison, render_simulation, simulate_command

    cmd_argv = list(args.command or [])
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    if bool(args.base) != bool(args.cand):
        print("Error: --base and --cand must be given together.", file=sys.stderr)
        return 2
    if args.base and cmd_argv:
        print("Error: use either `-- <cmd>` or --base/--cand, not both.", file=sys.stderr)
        return 2
    if args.base:
        base = simulate_command(shlex.split(args.base), cwd=args.cwd, top_k=args.top, stdin_path=args.stdin)
        cand = simulate_command(shlex.split(args.cand), cwd=args.cwd, top_k=args.top, stdin_path=args.stdin)
        result = compare_simulations(base, cand, top_k=args.top)
        print(json.dumps(result, indent=2) if args.json else render_comparison(result))
        return 0 if result["available"] else 2
    if not cmd_argv:
        print("Error: provide `-- <fixed-work command>` or --base/--cand.", file=sys.stderr)
        return 2
    report = simulate_command(cmd_argv, cwd=args.cwd, top_k=args.top, stdin_path=args.stdin)
    print(json.dumps(report.to_dict(), indent=2) if args.json else render_simulation(report, top_k=args.top))
    return 0 if report.available else 2


def cmd_experiment(args: argparse.Namespace) -> int:
    from .experiments import run_experiment_matrix

    report = run_experiment_matrix(args.manifest, args.output)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "completed" else 2


def cmd_compare_release(args: argparse.Namespace) -> int:
    from .release_compare import compare_release_profiles

    report = compare_release_profiles(
        args.baseline, args.candidate, args.function, args.source,
        resolve_cpu_profile(args.cpu).isa,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["available"] else 2


def cmd_analyze_helpers(args: argparse.Namespace) -> int:
    from .release_compare import analyze_blocking_helpers

    report = analyze_blocking_helpers(
        args.sampled_profile, args.function, args.source,
        resolve_cpu_profile(args.cpu).isa,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["available"] else 2


def cmd_analyze_simd(args: argparse.Namespace) -> int:
    from .simd_report import analyze_simd_profile

    report = analyze_simd_profile(
        args.sampled_profile, args.function, args.source, resolve_cpu_profile(args.cpu),
    )
    print(json.dumps(report, indent=2))
    return 0 if report["available"] else 2


def cmd_review_simd(args: argparse.Namespace) -> int:
    from .simd_review import review_simd

    report = review_simd(
        args.sampled_profile, args.function, args.source, resolve_cpu_profile(args.cpu),
        workload_path=args.workload, workload_format=args.workload_format,
        workload_domain=args.workload_domain,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["available"] else 2


def cmd_workload(args: argparse.Namespace) -> int:
    from .workload import analyze_workload, import_telemetry
    report = (import_telemetry(args.input) if args.format == "telemetry"
              else analyze_workload(args.input, format=args.format, block_size=args.block_size))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_control_flow(args: argparse.Namespace) -> int:
    from .control_flow import import_control_flow
    report = import_control_flow(args.input, source=args.source,
                                 artifact=args.artifact, workload=args.workload)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_dependencies(args: argparse.Namespace) -> int:
    from .dependencies import analyze_dependencies
    report = analyze_dependencies(args.sampled_profile, args.function, args.source,
                                  resolve_cpu_profile(args.cpu).isa)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["available"] else 2


def cmd_probe(args: argparse.Namespace) -> int:
    from .hypotheses import run_probe_manifest
    report = run_probe_manifest(args.manifest, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("status") == "completed" else 2


def cmd_rank_hypotheses(args: argparse.Namespace) -> int:
    from .hypotheses import load_experiment_history, rank_hypotheses
    path = Path(args.manifest).resolve()
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict) or not isinstance(spec.get("scope"), dict) or not isinstance(spec.get("proposals"), list):
        raise ValueError("Ranking manifest requires scope and proposals")
    def paths(key: str) -> list[Path]:
        values = spec.get(key, [])
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError(f"{key} must contain file paths")
        return [(path.parent / value).resolve() for value in values]
    history = load_experiment_history(paths("history"), spec["scope"])
    report = rank_hypotheses(spec["proposals"], scope=spec["scope"],
                             telemetry=[json.loads(p.read_text()) for p in paths("telemetry")],
                             probes=[json.loads(p.read_text()) for p in paths("probes")],
                             history=history)
    report["history"] = history
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_evaluate_search(args: argparse.Namespace) -> int:
    from .hypotheses import evaluate_search
    report = evaluate_search(args.manifest, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("status") == "completed" else 2


def cmd_measure_region(args: argparse.Namespace) -> int:
    from .work_metrics import measure_regions
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    report = measure_regions(command, cwd=args.cwd, timeout_s=args.timeout_seconds)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["available"] else 2


def cmd_prompt(args: argparse.Namespace) -> int:
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    prompt = build_llm_optimization_prompt(
        args.source,
        args.function,
        target_cpus=cpus,
        working_set_kb=args.working_set_kb,
        family=args.family,
        include_full_dossier=not args.lean,
    )
    print(prompt)
    return 0


def cmd_autotune(args: argparse.Namespace) -> int:
    if args.robust and args.rounds < 5:
        raise ValueError("--robust requires at least 5 controlled rounds")
    if args.apply_winner and args.rounds < 5:
        raise ValueError("--apply-winner requires at least 5 controlled rounds")
    raw_resp = sys.stdin.read() if args.response == "-" else Path(args.response).read_text(encoding="utf-8")
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    apply_chunk = None
    original = None
    if args.apply_winner:
        src = Path(args.source).resolve()
        chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
        apply_chunk = extract_optimization_chunk(chunk_root, args.function, cpu=cpus[0])
        require_spliceable_chunk(apply_chunk)
        original = Path(apply_chunk.file_path).read_bytes()
    evaluation = dict(
        source_path=args.source,
        function_name=args.function,
        target_cpus=cpus,
        working_set_kb=args.working_set_kb,
        family=args.family,
        baseline_standalone_file=args.baseline_file or None,
        diff_abi=args.abi,
        project_root=args.project_root or None,
        test_cmd=args.test_cmd or None,
        build_cmd=args.build_cmd or None,
        baseline_bench_cmd=args.base_bench or None,
        candidate_bench_cmd=args.cand_bench or None,
        abba_rounds=args.rounds,
        fixed_work=args.fixed_work,
        output_capacity=args.output_capacity,
        expected_source=(Path(apply_chunk.file_path).resolve(), original) if apply_chunk else None,
        provenance=args.provenance or None,
        check_unaligned=not getattr(args, "no_check_unaligned", False),
    )

    if args.robust:
        evaluation["conservative"] = True
    report = evaluate_and_sweep_llm_response(raw_resp, **evaluation)
    confirmation = None
    screen = None
    if args.robust:
        screen = report
        confirmed, confirmation = confirm_autotune_winner(screen, evaluate_and_sweep_llm_response, evaluation)
        if confirmed is None:
            out = screen.to_dict()
            out.update(ok=False, winning_code="", winning_label=None, applied_to_file=None,
                       confirmation=confirmation, selection="min_paired_lower_bound")
            if confirmation:
                out["turn2_prompt"] = "Confirmation failed. No verified winner."
                out["screen_abba_result"] = out.pop("abba_result")
                out["abba_result"] = None
            print(json.dumps(out, indent=2))
            return 2
        report = confirmed

    applied_to: str | None = None
    accepted = accepts_autotune_winner(report.abba_result, parity_passed=report.parity_passed)
    # Read the baseline before --apply-winner can replace it.
    ch_v = None
    if getattr(args, "emit_xray_trace", None) and accepted and report.winning_code:
        src_r = Path(args.source).resolve()
        c_root = src_r.parent if src_r.is_file() and src_r.suffix == ".rs" else src_r
        ch_v = apply_chunk or extract_optimization_chunk(c_root, args.function, cpu=cpus[0])
    if args.apply_winner and accepted and report.winning_code:
        replacement = splice_candidate_into_file_text(
            original.decode("utf-8"), apply_chunk.start_line, apply_chunk.end_line, report.winning_code,
        ).encode("utf-8")
        apply_source_replacement(
            apply_chunk.file_path, expected_original=original, replacement=replacement,
            expected_files=report.application_snapshot,
        )
        applied_to = apply_chunk.file_path

    out = report.to_dict()
    out["applied_to_file"] = applied_to
    if confirmation:
        out.update(confirmation=confirmation, selection="min_paired_lower_bound",
                   screen=screen.screen)
    if ch_v is not None:
        from .ir_vault import append_ir_vault_record
        sp_v = float(report.abba_result.cycle_reduction_ratio or report.abba_result.wall_speedup) if report.abba_result else 1.0
        out["ir_vault"] = append_ir_vault_record(
            args.emit_xray_trace,
            domain="cpu",
            task_id=f"{Path(ch_v.file_path).stem}::{ch_v.target_function}",
            baseline_code=ch_v.assembled_prompt_chunk,
            winner_code=report.winning_code,
            speedup_x=sp_v,
            parity_passed=True,
            bit_exact=True,
            split=getattr(args, "trace_split", "unspecified_quarantine"),
            hardware_id=measurement_cpu_id(),
            forensics={"cpus": cpus, **({"confirmation": confirmation} if confirmation else {})},
            source_path=str(ch_v.file_path),
            function_name=ch_v.target_function,
        )
    print(json.dumps(out, indent=2))
    return 0 if (accepted if args.apply_winner else report.parity_passed) else 2


def cmd_c_harness(args: argparse.Namespace) -> int:
    hdrs = [h.strip() for h in args.headers.split(",") if h.strip()] if args.headers else []
    incs = [d.strip() for d in args.include_dirs.split(",") if d.strip()] if args.include_dirs else []
    cands = [c.strip() for c in args.candidate_sources.split(",") if c.strip()] if args.candidate_sources else None
    res = run_c_api_harness(
        args.sources,
        call_expr=args.call or "",
        headers=hdrs,
        include_dirs=incs,
        corpus_path=args.corpus or None,
        candidate_sources=cands,
        verify_call_expr=args.verify_call or None,
        sample_seconds=args.seconds,
        abba_rounds=args.rounds,
        extra_cflags=args.cflag or None,
        output_capacity=args.output_capacity,
        sequence_path=args.sequence or None,
        record_output=args.record or None,
        sequence_reps=args.reps,
        reset_policy=args.reset,
        provenance=args.provenance or None,
        control=args.control,
        wait_quiet_s=args.wait_quiet_seconds,
        pin_cpu=args.pin_cpu,
        check_unaligned=bool(getattr(args, "check_unaligned", False)),
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.ok and (res.parity_passed is not False) else 2


def cmd_seal_compilation(args: argparse.Namespace) -> int:
    manifest = seal_compilation(args.recipe, args.output, timeout=args.timeout_seconds)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_verify_compilation(args: argparse.Namespace) -> int:
    manifest = verify_compilation(args.provenance, timeout=args.timeout_seconds)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_prepare_candidate(args: argparse.Namespace) -> int:
    proof = prepare_candidate(args.provenance, args.candidates, args.output, timeout=args.timeout_seconds)
    print(json.dumps(proof, indent=2))
    return 0


def cmd_verify_candidate(args: argparse.Namespace) -> int:
    proof = verify_candidate(args.candidate, timeout=args.timeout_seconds)
    print(json.dumps(proof, indent=2))
    return 0


def cmd_sequence_validate(args: argparse.Namespace) -> int:
    sequence, root = validate_sequence(args.bundle, require_expected=not args.spec)
    summary = {
        "ok": True,
        "root": str(root),
        "entrypoint": sequence["entrypoint"],
        "steps": len(sequence["steps"]),
        "scope": sequence["scope"],
        "complete": sequence.get("complete", False),
        "seal": sequence.get("seal"),
        "trace": sequence.get("trace"),
        "compilation": sequence.get("compilation"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_hunt(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("pass the workload command after `--`, e.g. `cpu-xray hunt --output /tmp/hunt -- ./zstd -19 x.txt -o x.txt.zstd`")
    res = hunt_command(
        cmd,
        output=args.output,
        cwd=args.cwd,
        repo=args.repo,
        build_cmd=args.build,
        verify_cmd=args.verify,
        output_files=args.output_file,
        compile_commands=args.compile_commands,
        sample_seconds=args.seconds,
        warmup_seconds=args.warmup_seconds,
        use_instructions=args.instructions,
        target_function=args.target_function,
        target_rank=args.rank,
        timeout_seconds=args.timeout_seconds,
        stdin_path=args.stdin,
        batch=args.batch,
        cases=args.case,
        canary_cmd=getattr(args, "canary_cmd", None),
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(Path(res["brief_path"]).read_text(encoding="utf-8"))
    return 0


def _load_json_option(raw: str | None, flag: str) -> object:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        raise ValueError(f"{flag} must not be empty")
    if text.startswith("{"):
        return json.loads(text)
    path = Path(text)
    if path.is_file() and not path.is_symlink():
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"{flag} must be a JSON object or an existing regular file")


def cmd_iterate(args: argparse.Namespace) -> int:
    res = iterate_session(
        args.session,
        hypothesis=args.hypothesis,
        build_cmd=args.build,
        verify_cmd=args.verify,
        rounds=args.rounds,
        control=not args.no_control,
        against=args.against,
        wait_quiet_seconds=args.wait_quiet_seconds,
        pin_cpu=args.pin_cpu,
        allow_different_output=args.allow_different_output,
        allow_unchanged_binary=args.allow_unchanged_binary,
        revert_on_reject=args.revert_on_reject,
        promote=args.promote,
        tolerance=_load_json_option(args.tolerance, "--tolerance"),
        allow_build_change=args.allow_build_change,
        timeout_seconds=args.timeout_seconds,
        evidence=args.evidence,
        max_rounds=args.max_rounds,
        simulate=args.simulate,
        verify_cases=False if getattr(args, "no_verify_cases", False) else (True if args.verify_cases else None),
        file_access_check=not args.no_file_access_check,
        allow_file_access=args.allow_file_access,
        canary_cmd=getattr(args, "canary_cmd", None),
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(Path(res["brief_path"]).read_text(encoding="utf-8"))
    # accepted_tier == "cpu_time" is only possible when --evidence cpu-time was requested.
    return 0 if res.get("accepted") or res.get("accepted_tier") == "cpu_time" else 1


def cmd_status(args: argparse.Namespace) -> int:
    st = session_status(args.session)
    print(json.dumps(st, indent=2))
    return 0


def cmd_confirm(args: argparse.Namespace) -> int:
    if args.target_relpath is not None and args.export_pr is None:
        raise ValueError("--target-relpath requires --export-pr")
    res = confirm_session(
        args.session,
        held_out=args.held_out,
        test_cmds=args.test_cmd,
        verify_cmd=args.verify,
        allow_different_output=args.allow_different_output,
        rounds=args.rounds,
        control=not args.no_control,
        min_held_out_ratio=args.min_held_out_ratio,
        wait_quiet_seconds=args.wait_quiet_seconds,
        pin_cpu=args.pin_cpu,
        timeout_seconds=args.timeout_seconds,
        use_current_binary=args.use_current_binary,
        tolerance=_load_json_option(args.tolerance, "--tolerance"),
        allow_build_change=args.allow_build_change,
        evidence=args.evidence,
        recorded_cases=args.recorded_cases,
        verify_cases=False if getattr(args, "no_verify_cases", False) else (True if getattr(args, "verify_cases", False) else None),
        file_access_check=not args.no_file_access_check,
        allow_file_access=args.allow_file_access,
    )
    if args.export_pr is not None:
        res["pr_dossier"] = export_pr_dossier(
            args.session, args.export_pr, target_relpath=args.target_relpath)
    if getattr(args, "emit_xray_trace", None) and res.get("ship_ready"):
        from .ir_vault import append_ir_vault_record
        sdir_c = Path(args.session).resolve()
        sess_c = json.loads((sdir_c / "session.json").read_text(encoding="utf-8"))
        patch_p = sdir_c / "confirm" / "confirmed.patch"
        if not patch_p.is_file():
            patch_p = sdir_c / "best" / "promoted.patch"
        patch_txt = patch_p.read_text(encoding="utf-8", errors="replace") if patch_p.is_file() else ""
        base_snip = (sess_c.get("target") or {}).get("snippet") or "baseline"
        prim_abba = (res.get("primary") or {}).get("abba") or {}
        sp_c = float(prim_abba.get("cycle_reduction_ratio") or prim_abba.get("wall_speedup") or 1.0)
        if patch_txt.strip():
            res["ir_vault"] = append_ir_vault_record(
                args.emit_xray_trace,
                domain="cpu",
                task_id=str(sess_c.get("session_name") or sdir_c.name),
                baseline_code=base_snip,
                winner_code=patch_txt,
                speedup_x=sp_c,
                parity_passed=True,
                bit_exact=True,
                split=getattr(args, "trace_split", "unspecified_quarantine"),
                hardware_id=resolve_cpu_profile("local").cpu_id,
                source_path=str((sess_c.get("target") or {}).get("source_file") or sess_c.get("repo") or ""),
                function_name=str((sess_c.get("target") or {}).get("function") or ""),
            )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(Path(res["brief_path"]).read_text(encoding="utf-8"))
        if args.export_pr is not None:
            print(f"PR dossier: {res['pr_dossier']['summary_path']}", file=sys.stderr)
    return 0 if res.get("ship_ready") or res.get("ship_ready_tier") == "cpu_time" else 1


def cmd_report(args: argparse.Namespace) -> int:
    res = export_pr_dossier(args.session, args.export_pr, target_relpath=args.target_relpath)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(Path(res["summary_path"]).read_text(encoding="utf-8"))
        print(f"PR dossier: {res['output_dir']}", file=sys.stderr)
    return 0



def cmd_optimize(args: argparse.Namespace) -> int:
    from .llm_optimizer import resolve_api_endpoint, run_lazy_best_of_k_cpu_optimization
    base_url, api_key = resolve_api_endpoint(args.api_base, args.api_key_env)
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    report = run_lazy_best_of_k_cpu_optimization(
        args.source,
        function_name=args.function,
        model=args.model,
        api_base=base_url,
        api_key=api_key,
        target_cpus=cpus,
        working_set_kb=args.working_set_kb,
        family=args.family,
        baseline_standalone_file=args.baseline_file or None,
        diff_abi=args.abi,
        output_capacity=args.output_capacity,
        project_root=args.project_root or None,
        test_cmd=args.test_cmd or None,
        build_cmd=args.build_cmd or None,
        baseline_bench_cmd=args.base_bench or None,
        candidate_bench_cmd=args.cand_bench or None,
        fixed_work=args.fixed_work,
        abba_rounds=args.rounds,
        check_unaligned=not args.no_check_unaligned,
        k=args.k,
        turns=args.turns,
        mode=args.mode,
        robust=args.robust,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        reasoning_budget_tokens=args.reasoning_budget_tokens,
        apply_winner=args.apply_winner,
        emit_xray_trace=args.emit_xray_trace,
        trace_split=args.trace_split,
    )
    if args.out_json:
        out_p = Path(args.out_json).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get("ok") else 2

def _add_c_build_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--compile-commands", default=None, help="C/C++ compilation database file or directory; ambiguous entries are rejected")
    parser.add_argument("--translation-unit", default=None, help="C/C++ source translation unit for header or directory extraction")
    parser.add_argument("--cflag", action="append", default=None, help="Additional C/C++ compiler flag; repeat as --cflag=-DNAME=VALUE")


def _cpu_list(value: str) -> str:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("at least one CPU profile is required")
    try:
        for name in names:
            resolve_cpu_profile(name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return ",".join(names)


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def _nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def _positive_float(value: str) -> float:
    number = _nonnegative_float(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cpu-xray",
        description="CPU X-Ray: Outer-Layer Hotspot Chunk Extractor, LLVM-IR/ASM/llvm-mca Forensics, 5-Regime Cache/SIMD Cost Model & ABBA Harness",
    )
    p.add_argument("--version", action="version", version=f"cpu-xray {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    from .esp32 import register as register_esp32
    register_esp32(sub)
    from .search import register as register_search
    register_search(sub)

    pdoc = sub.add_parser("doctor", help="Report which tools and measurement evidence this host supports")
    pdoc.add_argument("--json", action="store_true", help="Emit JSON")
    pdoc.set_defaults(func=cmd_doctor)

    pstart = sub.add_parser("startup", help="Where a short command's startup goes: Python imports and dynamic loading")
    pstart.add_argument("--repeat", type=_positive_int, default=5, help="Clean and traced runs each (default 5)")
    pstart.add_argument("--top", type=_positive_int, default=15, help="Rows per table")
    pstart.add_argument("--cwd", help="Working directory for the command")
    pstart.add_argument("--stdin", help="Regular file fed to the command on standard input")
    pstart.add_argument("--timeout-seconds", type=_positive_float, default=120.0, help="Per-run timeout")
    pstart.add_argument("--json", action="store_true", help="Emit JSON")
    pstart.add_argument("command", nargs=argparse.REMAINDER, help="Command after `--`")
    pstart.set_defaults(func=cmd_startup)

    pmem = sub.add_parser("memory", help="Heap allocation sites (Valgrind DHAT) plus native page faults and peak RSS")
    pmem.add_argument("--top", type=_positive_int, default=10, help="Rows per table")
    pmem.add_argument("--cwd", help="Working directory for the command")
    pmem.add_argument("--stdin", help="Regular file fed to the command on standard input")
    pmem.add_argument("--timeout-seconds", type=_positive_float, default=600.0, help="Timeout per run")
    pmem.add_argument("--json", action="store_true", help="Emit JSON")
    pmem.add_argument("command", nargs=argparse.REMAINDER, help="Command after `--`")
    pmem.set_defaults(func=cmd_memory)

    psys = sub.add_parser("syscalls", help="System-call counts, errors and time shares of one run (strace -f -c -w)")
    psys.add_argument("--top", type=_positive_int, default=12, help="Rows per table")
    psys.add_argument("--cwd", help="Working directory for the command")
    psys.add_argument("--stdin", help="Regular file fed to the command on standard input")
    psys.add_argument("--timeout-seconds", type=_positive_float, default=600.0, help="Timeout")
    psys.add_argument("--json", action="store_true", help="Emit JSON")
    psys.add_argument("command", nargs=argparse.REMAINDER, help="Command after `--`")
    psys.set_defaults(func=cmd_syscalls)

    pib = sub.add_parser("import-bench", help="Read hyperfine, Google Benchmark, Criterion, pytest-benchmark or "
                                              "`go test -bench` results; optionally compare two runs (diagnostic)")
    pib.add_argument("path", help="Results file, or a target/criterion directory (the baseline when comparing)")
    pib.add_argument("--compare", help="Second capture (the candidate) to compare against `path`")
    pib.add_argument("--threshold", type=_positive_float, default=1.02, help="Meaningful speedup (default 1.02)")
    pib.add_argument("--json", action="store_true", help="Emit JSON")
    pib.set_defaults(func=cmd_import_bench)

    ppp = sub.add_parser("pprof", help="Rank functions in a pprof profile (Go -cpuprofile, pprof-rs, "
                                       "`pprof -proto`), charging library time to project callers")
    ppp.add_argument("profile", help="pprof profile (.pb.gz or raw protobuf)")
    ppp.add_argument("--sample-type", help="Sample type to rank by (default: the profile's default, else cpu)")
    ppp.add_argument("--project", help="Project root (default: current directory; a go.mod above it names "
                                       "the module)")
    ppp.add_argument("--no-project", action="store_true",
                     help="Treat every non-standard-library function as project code")
    ppp.add_argument("--top", type=_positive_int, default=25, help="Rows to show")
    ppp.add_argument("--json", action="store_true", help="Emit JSON")
    ppp.set_defaults(func=cmd_pprof)

    ph = sub.add_parser("host-status", help="Inspect host CPU/cache topology, loadavg, PMU counters, and optional memory latency ladder")
    ph.add_argument("--mem-probe", action="store_true", help="Run live Sattolo L1D/L2/SLC/DRAM pointer-chase & MLP=8 probe")
    ph.add_argument("--max-kb", type=_positive_int, default=65536, help="Maximum arena size in KiB for `--mem-probe`")
    ph.set_defaults(func=cmd_host_status)

    pdisc = sub.add_parser("discover", help="Outer Layer Step 1: Discover hot functions & Amdahl leverage from live command, `.trace`, or source tree")
    pdisc.add_argument("--source-dir", default="", help="Source directory for static candidate scan")
    pdisc.add_argument("--entry", default="", help="Optional entry API function name to restrict `--source-dir` static scan to reachable call graph")
    pdisc.add_argument("--trace", default="", help="Path to an Instruments `.trace` bundle (macOS) or a `perf.data` capture (Linux)")
    pdisc.add_argument("--table", default=None, help="Aggregate trace schema (`auto`, `cpu-profile`, `time-profile`, `CountingModeSamples`); requires --trace without --instructions")
    pdisc.add_argument("--instructions", action="store_true", help="Resolve raw sampled PCs (Time Profiler on macOS, perf on Linux) to matching release instructions and DWARF inline chains")
    pdisc.add_argument("--python-profile", action="store_true",
                       help="Instrument Python functions in the target interpreter using main-thread CPU time; no native samples or Amdahl estimates")
    pdisc.add_argument("--python-timeout", type=_positive_int, default=None,
                       help="Maximum seconds for the complete --python-profile command (default 30)")
    pdisc.add_argument("--binary", default=None, help="Matching release Mach-O/ELF artifact for --trace --instructions (UUID/build-id and architecture must match)")
    pdisc.add_argument("--debug-file", default=None, help="Matching DWARF file, .dSYM bundle or ELF .debug file for live/saved --instructions; UUID/build-id and architecture must match")
    pdisc.add_argument("--trace-output", default=None, help="Save the live capture (.trace bundle on macOS, perf.data on Linux)")
    pdisc.add_argument("--call-graph", choices=("auto", "dwarf", "fp", "none"), default="auto",
                       help="Linux perf unwinding for inclusive shares and native callers (default auto: dwarf, "
                            "or frame pointers for a CPython >= 3.12 target profiled through perf maps)")
    pdisc.add_argument("--cwd", default=None, help="Working directory for live target command")
    pdisc.add_argument("--seconds", type=_positive_int, default=None,
                       help="Sampling duration in seconds (default 1; a perf.data import is analyzed whole unless given)")
    pdisc.add_argument("--warmup-seconds", type=_nonnegative_float, default=0.0, help="Delay sampling until this many seconds after launching the target")
    pdisc.add_argument("--top", type=_positive_int, default=10, help="Number of top hotspots to report")
    pdisc.add_argument("--include-system", action="store_true", help="List dyld/libsystem (macOS) or kernel/libc/loader (Linux) frames; they always stay in the denominator")
    pdisc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    pdisc.add_argument("command", nargs=argparse.REMAINDER, help="Live command after `--` (e.g. `-- ./lz4r-bench spin ...`)")
    pdisc.set_defaults(func=cmd_discover)

    pext = sub.add_parser("extract-chunk", help="Outer Layer Step 2: Extract self-contained function + helpers + structs + table footprints")
    pext.add_argument("source", help="Crate/source directory or source file")
    pext.add_argument("--function", required=True, help="Target function name (`compress_hash_chain`), path, or `file.rs:line`")
    pext.add_argument("--max-helper-lines", type=_nonnegative_int, default=90, help="Line budget for inlined helper context")
    pext.add_argument("--json", action="store_true", help="Emit JSON metadata instead of prompt slice")
    pext.add_argument("--cpu", default="local", help="Target CPU for synthetic C/C++ preprocessing")
    _add_c_build_options(pext)
    pext.set_defaults(func=cmd_extract_chunk)

    pa = sub.add_parser("analyze", help="Compile Rust/C/C++ to LLVM-IR + ASM, run `llvm-mca` loop simulation & evaluate 5-regime CPU cost")
    pa.add_argument("source", help="Source file or crate directory")
    pa.add_argument("--function", required=True, help="Target function name")
    pa.add_argument("--cpu", default="local", help=f"Target CPU profile (`local`, {', '.join(CPU_PROFILES)})")
    pa.add_argument("--working-set-kb", type=_positive_float, default=None, help="Override hot working-set size in KiB")
    pa.add_argument("--family", default="", help="Algorithmic family hint (e.g. `lz4`, `codec`, `simd`, `hash`)")
    pa.add_argument("--sampled-profile", default=None, help="discover --instructions JSON: select a sample-weighted CFG cycle from its verified release artifact, without recompilation")
    _add_c_build_options(pa)
    pa.set_defaults(func=cmd_analyze)

    pd = sub.add_parser("dossier", help="Render Two-Phase (`turn1`, `turn2`) or `full` multi-CPU LLM synthesis dossier")
    pd.add_argument("--source", default="", help="Source file or crate directory")
    pd.add_argument("--function", default="", help="Target function name")
    pd.add_argument("--phase", choices=["turn1", "turn2", "full"], default="full", help="Prompt phase")
    pd.add_argument("--cpus", type=_cpu_list, default="m2_max,intel_kabylake", help="Comma-separated CPU profile IDs")
    pd.add_argument("--working-set-kb", type=_positive_float, default=None, help="Override hot working-set size in KiB")
    pd.add_argument("--lang", default="rust", help="Language (`rust`, `c`, `cpp`) when `--source` is omitted in `turn1`")
    pd.add_argument("--forbid-unsafe", action="store_true", help="Force `#![forbid(unsafe_code)]` Safe-Rust rules")
    pd.add_argument("--family", default="", help="Algorithmic family hint")
    pd.add_argument("--no-chunk", action="store_true", help="Omit extracted source chunk from `full` dossier")
    pd.add_argument("--sampled-profile", default=None, help="discover --instructions JSON for release CFG/MCA analysis (turn2/full); excludes compilation options")
    _add_c_build_options(pd)
    pd.set_defaults(func=cmd_dossier)

    pt = sub.add_parser("diff-test", help="Run canary-guarded 7-regime differential micro-fuzzer + ABBA timing")
    pt.add_argument("--baseline", required=True, help="Path to reference `.rs` or `.c` source")
    pt.add_argument("--candidate", required=True, help="Path to candidate `.rs` or `.c` source")
    pt.add_argument("--function", required=True, help="Target function name")
    pt.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    pt.add_argument("--rounds", type=_positive_int, default=2, help="ABBA benchmark rounds on parity pass")
    pt.add_argument("--output-capacity", type=_nonnegative_int, default=None, help="Output capacity in bytes; must satisfy the API bound (default: 2*input_length+4096)")
    pt.add_argument("--check-unaligned", action="store_true", help="Also verify sub-16B misaligned input/output slice offsets (+1/+3/+5/+7 B) with two-pass output poison canaries")
    pt.add_argument("--no-abba", action="store_true", help="Skip ABBA timing after parity pass")
    pt.set_defaults(func=cmd_diff_test)

    pab = sub.add_parser("abba", help="Compare equal fixed work using directly executed benchmark binaries",
                         description="ABBA requires equal fixed iterations/inputs, not equal durations. Execute benchmark binaries directly, not shell wrappers that spawn children: macOS counters cover only the direct child; Linux perf_event counters inherit to descendants.")
    pab.add_argument("--base", required=True, help="Direct baseline binary command performing fixed work")
    pab.add_argument("--cand", required=True, help="Direct candidate binary command performing the same fixed work")
    pab.add_argument("--fixed-work", action="store_true", help="Confirm both commands perform equal fixed work (required for verification)")
    pab.add_argument("--rounds", type=_positive_int, default=3, help="Number of ABBA rounds (4 process runs per round)")
    pab.add_argument("--wait-quiet-seconds", type=float, default=0.0,
                     help="Wait up to this many seconds for three consecutive quiet host observations; 0 disables waiting")
    pab.add_argument("--control", action="store_true",
                     help="Require baseline-vs-baseline A/A controls before and after comparison (needs --fixed-work)")
    pab.add_argument("--cwd", default=None, help="Working directory")
    pab.add_argument("--pin-cpu", default=None, metavar="CPUS",
                     help="Linux: bind every run to a logical CPU set, e.g. 2, 2,3 or 2-3 (sched_setaffinity), "
                          "to reduce migration noise. Pin a set when the workload has helper threads.")
    pab.add_argument("--base-label", default="baseline")
    pab.add_argument("--cand-label", default="candidate")
    pab.add_argument("--bytes-per-operation", type=_nonnegative_int, default=None,
                     help="Attested input bytes per operation; requires --operations and --fixed-work")
    pab.add_argument("--operations", type=_positive_int, default=None,
                     help="Attested fixed operation count for whole-process normalization")
    pab.add_argument("--stdin", default=None, help="Regular file fed to both commands on standard input")
    pab.add_argument("--batch", type=_positive_int, default=1,
                     help="Run each command N times per sample (for workloads too short to time alone)")
    pab.add_argument("--max-rounds", type=_positive_int, default=None,
                     help="Enable sequential stopping between --rounds and this many rounds "
                          "(Bonferroni-corrected Student-t looks)")
    pab.set_defaults(func=cmd_abba)

    psim = sub.add_parser(
        "simulate",
        help="Exact instruction counts plus simulated branch/cache misses per function and line (Valgrind Cachegrind)",
        description="Runs a FIXED-WORK command under Cachegrind. Useful where no hardware PMU is exposed (most VMs): "
                    "instruction counts are exact; branch-predictor and cache results are simple models, not hardware "
                    "events. Valgrind cannot run AVX-512 code. Diagnostic only, never release-timing acceptance.")
    psim.add_argument("--base", default=None, help="Baseline fixed-work command for a count comparison")
    psim.add_argument("--cand", default=None, help="Candidate fixed-work command for a count comparison")
    psim.add_argument("--cwd", default=None, help="Working directory")
    psim.add_argument("--top", type=_positive_int, default=15, help="Rows per ranking")
    psim.add_argument("--json", action="store_true", help="Emit JSON")
    psim.add_argument("--stdin", default=None, help="Regular file fed to the command on standard input")
    psim.add_argument("command", nargs=argparse.REMAINDER, help="Fixed-work command after `--`")
    psim.set_defaults(func=cmd_simulate)

    pexp = sub.add_parser("experiment", help="Freeze artifacts and screen a corpus matrix, then independently confirm one winner")
    pexp.add_argument("manifest", help="Version-1 JSON manifest; paths are relative to this file")
    pexp.add_argument("--output", required=True, help="New persistent bundle directory (existing paths rejected)")
    pexp.set_defaults(func=cmd_experiment)

    pcompare = sub.add_parser("compare-release", help="Compare independently verified release instructions and inline regions")
    pcompare.add_argument("--baseline", required=True, help="Baseline discover --instructions JSON")
    pcompare.add_argument("--candidate", required=True, help="Candidate discover --instructions JSON")
    pcompare.add_argument("--source", required=True)
    pcompare.add_argument("--function", required=True, help="Exact common function/specialization identity")
    pcompare.add_argument("--cpu", default="local")
    pcompare.set_defaults(func=cmd_compare_release)

    phelpers = sub.add_parser("analyze-helpers", help="Inspect verified blocking callees separately, without inferred call costs")
    phelpers.add_argument("--sampled-profile", required=True, help="discover --instructions JSON")
    phelpers.add_argument("--source", required=True)
    phelpers.add_argument("--function", required=True)
    phelpers.add_argument("--cpu", default="local")
    phelpers.set_defaults(func=cmd_analyze_helpers)

    psimd = sub.add_parser("analyze-simd", help="Classify verified sampled SIMD instructions and propose testable optimizations")
    psimd.add_argument("--sampled-profile", required=True, help="discover --instructions JSON with retained binary and DWARF")
    psimd.add_argument("--source", required=True)
    psimd.add_argument("--function", required=True, help="Exact sampled function or inline identity")
    psimd.add_argument("--cpu", default="local", help="Same-ISA CPU model; not a runtime feature-support check")
    psimd.set_defaults(func=cmd_analyze_simd)

    preview = sub.add_parser("review-simd", help="Review release SIMD, dependencies and workload evidence as conditional experiments")
    preview.add_argument("--sampled-profile", required=True, help="discover --instructions JSON with retained binary and DWARF")
    preview.add_argument("--source", required=True)
    preview.add_argument("--function", required=True, help="Exact sampled function or inline identity")
    preview.add_argument("--cpu", default="local", help="Same-ISA CPU model; not a runtime feature-support check")
    preview.add_argument("--workload", required=True, help="Input corpus or telemetry attested by the caller to apply to this target")
    preview.add_argument("--workload-format", choices=["json", "telemetry"], default="json")
    preview.add_argument("--workload-domain", choices=["bytes", "json-strings", "json-structurals"], default="bytes",
                         help="Caller-attested association to the target, not verified runtime correspondence")
    preview.set_defaults(func=cmd_review_simd)

    pwork = sub.add_parser("workload", help="Collect lexical input distributions or import instrumented telemetry")
    pwork.add_argument("input")
    pwork.add_argument("--format", choices=["json", "telemetry"], default="json")
    pwork.add_argument("--block-size", type=_positive_int, default=64)
    pwork.set_defaults(func=cmd_workload)

    pflow = sub.add_parser("import-control-flow", help="Import diagnostic LLVM coverage branch/region counts")
    pflow.add_argument("input", help="llvm-cov export JSON from an instrumented build")
    pflow.add_argument("--source", required=True)
    pflow.add_argument("--artifact", required=True, help="Instrumented executable, not a release-profile substitute")
    pflow.add_argument("--workload", required=True)
    pflow.set_defaults(func=cmd_control_flow)

    pdeps = sub.add_parser("analyze-dependencies", help="Decode verified release register and loop-carried dependencies")
    pdeps.add_argument("--sampled-profile", required=True)
    pdeps.add_argument("--source", required=True)
    pdeps.add_argument("--function", required=True)
    pdeps.add_argument("--cpu", default="local")
    pdeps.set_defaults(func=cmd_dependencies)

    pprobe = sub.add_parser("probe", help="Run preregistered bottleneck-discriminating experiments")
    pprobe.add_argument("manifest")
    pprobe.add_argument("--output", required=True, help="New evidence bundle directory")
    pprobe.set_defaults(func=cmd_probe)

    prank = sub.add_parser("rank-hypotheses", help="Rank explicit hypotheses using scoped telemetry, probes and history")
    prank.add_argument("manifest", help="JSON with scope, proposals and telemetry/probes/history file paths")
    prank.set_defaults(func=cmd_rank_hypotheses)

    peval = sub.add_parser("evaluate-search", help="Evaluate search outcomes against held-out fixes and regressions")
    peval.add_argument("manifest")
    peval.add_argument("--output", required=True)
    peval.set_defaults(func=cmd_evaluate_search)

    pregion = sub.add_parser("measure-region", help="Measure workload-defined regions separately from whole-process setup")
    pregion.add_argument("--cwd", default=None)
    pregion.add_argument("--timeout-seconds", type=_positive_float, default=60)
    pregion.add_argument("command", nargs=argparse.REMAINDER)
    pregion.set_defaults(func=cmd_measure_region)

    ppr = sub.add_parser("prompt", help="Emit complete Turn-1 LLM optimization prompt (dossier + chunk + `tuning` output contract)")
    ppr.add_argument("source", help="Source file or crate directory")
    ppr.add_argument("--function", required=True, help="Target function name or `file.rs:line`")
    ppr.add_argument("--cpus", type=_cpu_list, default="m2_max,intel_kabylake", help="Comma-separated target CPU IDs")
    ppr.add_argument("--working-set-kb", type=_positive_float, default=None, help="Override hot working-set size in KiB")
    ppr.add_argument("--family", default="", help="Algorithmic family hint")
    ppr.add_argument("--lean", action="store_true", help="Emit lean Turn-1 guardrails + chunk without full IR/MCA dossier")
    ppr.set_defaults(func=cmd_prompt)

    pat = sub.add_parser("autotune", help="Parse LLM response (`rust`/`c` + `tuning` JSON), compile-gate, verify parity, and ABBA-sweep")
    robust_help = "Rank accepted variants by paired cycle and wall lower bounds, then retest the exact winner before application or trace export"
    pat.add_argument("source", help="Source file or crate directory")
    pat.add_argument("--robust", action="store_true", help=robust_help)
    pat.add_argument("--function", required=True, help="Target function name")
    pat.add_argument("--response", required=True, help="Path to file containing LLM markdown response (or `-` for stdin)")
    pat.add_argument("--cpus", type=_cpu_list, default="m2_max,intel_kabylake", help="Comma-separated target CPU IDs")
    pat.add_argument("--working-set-kb", type=_positive_float, default=None, help="Override hot working-set size in KiB")
    pat.add_argument("--family", default="")
    pat.add_argument("--baseline-file", default="", help="Optional standalone baseline `.rs`/`.c` file for 7-regime canary diff-fuzzing")
    pat.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    pat.add_argument("--project-root", default="", help="Project root for `--test-cmd` / `--build-cmd`")
    pat.add_argument("--test-cmd", default="", help="Optional test command (e.g. `cargo test -p lz4r-core --quiet`)")
    pat.add_argument("--build-cmd", default="", help="Optional release build command before ABBA")
    pat.add_argument("--base-bench", default="", help="Direct frozen baseline binary command for equal fixed work; no shell-wrapper children")
    pat.add_argument("--cand-bench", default="", help="Direct rebuilt candidate binary command for the same fixed work")
    pat.add_argument("--fixed-work", action="store_true", help="Confirm benchmark commands perform equal fixed work")
    pat.add_argument("--rounds", type=_positive_int, default=6, help="ABBA rounds per passing specialization (default 6, below 5 screens only)")
    pat.add_argument("--output-capacity", type=_nonnegative_int, default=None, help="Output capacity in bytes for --baseline-file verification")
    pat.add_argument("--apply-winner", action="store_true", help="Write winning specialization back to target source file if verified")
    pat.add_argument("--provenance", default="", help="Optional sealed compilation provenance.json; requires target source match and checks for drift")
    pat.add_argument("--no-check-unaligned", action="store_true", help="Disable default sub-16B unaligned + two-pass output-poison canaries in standalone micro-fuzzer")
    pat.add_argument("--emit-xray-trace", default=None, help="Append verified winner to split-quarantined IR vault JSONL")
    pat.add_argument("--trace-split", choices=["train", "eval_quarantine", "unspecified_quarantine"], default="unspecified_quarantine", help="Dataset split tag for `--emit-xray-trace`")
    pat.set_defaults(func=cmd_autotune)

    pch = sub.add_parser(
        "c-harness",
        help="Zero-boilerplate C/C++ library call profiler, canary/roundtrip parity verifier & ABBA timer",
    )
    pch.add_argument("sources", nargs="+", help="Baseline `.c`/`.cpp` implementation files plus any `.S` assembly they need (e.g. `../lz4/lib/lz4.c ../lz4/lib/lz4hc.c`)")
    pch.add_argument("--call", default="", help="C call expression over `(IN, IN_LEN, OUT, OUT_CAP)`, e.g. `LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)`")
    pch.add_argument("--sequence", default="", help="Sealed call-sequence bundle dir, `sequence.json`, or sibling `trace.jsonl` (or unsealed spec with `--record`)")
    pch.add_argument("--record", default="", help="Record a new sealed sequence bundle (`sequence.json`, `trace.jsonl`, `inputs/`) using `-DCPU_XRAY_RECORD`")
    pch.add_argument("--reset", choices=["before_sample", "before_step", "never"], default=None, help="Override handle reset policy when recording a sequence")
    pch.add_argument("--reps", type=_positive_int, default=None, help="Fixed sequence replay repetitions for timed ABBA mode")
    pch.add_argument("--provenance", default="", help="Sealed compilation provenance.json enforcing compiler, flags, and drop-in source replacement")
    pch.add_argument("--cflag", action="append", default=None, help="Additional compiler flag (cannot be combined with `--provenance`)")
    pch.add_argument("--headers", default="", help="Comma-separated header names (auto-inferred from `.c` stems if omitted)")
    pch.add_argument("--include-dirs", default="", help="Comma-separated `-I` directories")
    pch.add_argument("--corpus", default="", help="Optional corpus file path (up to 16 MiB)")
    pch.add_argument("--candidate-sources", default="", help="Comma-separated candidate `.c`/`.cpp` files to compare against baseline")
    pch.add_argument("--verify-call", default="", help="Optional roundtrip verification expression over `(OUT, RET, VERIFY_BUF, IN_LEN)`")
    pch.add_argument("--seconds", type=_positive_int, default=1, help="Live sampling duration in discover mode")
    pch.add_argument("--rounds", type=_positive_int, default=3, help="Palindromic ABBA rounds in compare or control-only mode")
    pch.add_argument("--control", action="store_true", help="Run before/after A/A controls (or control-only A/A on a sequence without candidates)")
    pch.add_argument("--wait-quiet-seconds", type=_nonnegative_float, default=0.0, help="Wait up to N seconds for a quiet host before ABBA timing")
    pch.add_argument("--pin-cpu", default=None, help="Linux CPU affinity list for ABBA timing (e.g. `2` or `2,3`)")
    pch.add_argument("--output-capacity", type=_nonnegative_int, default=None, help="Output capacity in bytes; must satisfy the API bound (default: 2*input_length+4096)")
    pch.add_argument("--check-unaligned", action="store_true", help="Also verify sub-16B misaligned input/output slice offsets (+1/+3/+5/+7 B) with two-pass output poison canaries")
    pch.set_defaults(func=cmd_c_harness)

    psc = sub.add_parser("seal-compilation", help="Freeze a C/C++ compilation recipe, verify reproducible double-rebuild, and seal provenance.json")
    psc.add_argument("recipe", help="Compilation recipe JSON path")
    psc.add_argument("--output", required=True, help="New output directory outside source_root")
    psc.add_argument("--timeout-seconds", type=_positive_float, default=120.0)
    psc.set_defaults(func=cmd_seal_compilation)

    pvc = sub.add_parser("verify-compilation", help="Verify sealed compilation provenance.json, frozen files, artifacts and compiler identity")
    pvc.add_argument("provenance", help="Sealed provenance.json path")
    pvc.add_argument("--timeout-seconds", type=_positive_float, default=60.0)
    pvc.set_defaults(func=cmd_verify_compilation)

    ppc = sub.add_parser("prepare-candidate", help="Rebuild sealed baseline, substitute candidate source(s) under the sealed recipe, and seal candidate.json")
    ppc.add_argument("provenance", help="Sealed provenance.json path")
    ppc.add_argument("candidates", nargs="+", help="Candidate source file(s) replacing declared sealed source(s)")
    ppc.add_argument("--output", required=True, help="New candidate proof output directory")
    ppc.add_argument("--timeout-seconds", type=_positive_float, default=120.0)
    ppc.set_defaults(func=cmd_prepare_candidate)

    pvca = sub.add_parser("verify-candidate", help="Verify a sealed candidate.json proof, its artifacts and sealed provenance")
    pvca.add_argument("candidate", help="Sealed candidate.json path")
    pvca.add_argument("--timeout-seconds", type=_positive_float, default=60.0)
    pvca.set_defaults(func=cmd_verify_candidate)

    psv = sub.add_parser("sequence-validate", help="Validate a sealed call-sequence bundle (or unsealed spec with `--spec`)")
    psv.add_argument("bundle", help="Sequence bundle dir, `sequence.json`, or sibling `trace.jsonl`")
    psv.add_argument("--spec", action="store_true", help="Validate an unsealed recording spec instead of a sealed bundle")
    psv.set_defaults(func=cmd_sequence_validate)

    phunt = sub.add_parser(
        "hunt",
        help="High-level one-command intake: freeze baseline, profile hotspots, detect repo/build, emit Turn-1 brief",
    )
    phunt.add_argument("--output", default=None, help="New session directory (default: /tmp/cpu-xray-hunts/<exe>-<timestamp>; existing paths rejected)")
    phunt.add_argument("--cwd", default=None, help="Working directory for the workload command")
    phunt.add_argument("--repo", default=None, help="Override local source repository path (auto-detected from git/DWARF/binary if omitted)")
    phunt.add_argument("--build", default=None, help="Override build command run inside --repo via /bin/sh -c (auto-detected for Cargo/Make/CMake/Zig if omitted)")
    phunt.add_argument(
        "--verify", default=None,
        help="Optional semantic verification command via /bin/sh -c (receives $CPU_XRAY_CANDIDATE_STDOUT, "
             "$CPU_XRAY_BASELINE_STDOUT, $CPU_XRAY_CASE_KIND, $CPU_XRAY_CASE_INDEX, $CPU_XRAY_CASE_ARGS, "
             "$CPU_XRAY_OUTPUT_FILES, $CPU_XRAY_OUTPUT_FILES_JSON)",
    )
    phunt.add_argument("--output-file", action="append", default=None, help="Explicit output file written by the workload (auto-cleaned before/after trials & SHA-256 checked)")
    phunt.add_argument("--compile-commands", default=None, help="Optional compile_commands.json for C/C++ forensics (auto-detected if present in repo/build)")
    phunt.add_argument("--seconds", type=_positive_int, default=2, help="Live sampling duration in seconds")
    phunt.add_argument("--warmup-seconds", type=_nonnegative_float, default=0.0, help="Warmup delay before sampling")
    phunt.add_argument("--instructions", action="store_true", help="Also capture exact release instructions (`xctrace`/`perf`) into baseline/profile.json")
    phunt.add_argument("--target-function", default=None, help="Pin a specific hotspot function instead of rank #1")
    phunt.add_argument("--rank", type=_positive_int, default=1, help="Hotspot rank to extract (default: 1)")
    phunt.add_argument("--timeout-seconds", type=_positive_float, default=60.0, help="Per-run timeout in seconds")
    phunt.add_argument("--stdin", default=None,
                       help="Regular file fed to the workload on standard input (copied read-only into the session)")
    phunt.add_argument("--batch", type=_positive_int, default=None,
                       help="Runs per timed sample (default: auto, ~300 ms per sample for workloads under 80 ms)")
    phunt.add_argument("--canary-cmd", default=None, help="Fast adversarial edge-case command ($CPU_XRAY_BASELINE_BIN vs $CPU_XRAY_CANDIDATE_BIN) run before ABBA on every `iterate`")
    phunt.add_argument("--case", action="append", default=None,
                       help="Repeatable extra argument string for the same executable (e.g. `--case '-1 small.txt'`). "
                            "Recorded on the baseline; iterate checks parity on each (not timed); confirm times some")
    phunt.add_argument("--json", action="store_true", help="Print full session JSON instead of Turn-1 markdown brief")
    phunt.add_argument("command", nargs=argparse.REMAINDER, help="Workload command after `--`, e.g. `-- ./zstd -19 x.txt -o x.txt.zstd`")
    phunt.set_defaults(func=cmd_hunt)

    piter = sub.add_parser(
        "iterate",
        help="Build edited repo, verify parity (exact/tolerance/semantic), run controlled ABBA vs incumbent/baseline, log history & Turn-2 brief",
    )
    piter.add_argument("session", help="Session directory created by `cpu-xray hunt`")
    piter.add_argument("--hypothesis", default="", help="One-line falsifiable optimization hypothesis recorded in history")
    piter.add_argument("--build", default=None, help="Override build command for this iteration")
    piter.add_argument("--canary-cmd", default=None, help="Fast adversarial edge-case command run before ABBA timing (overrides session `--canary-cmd`)")
    piter.add_argument(
        "--verify", default=None,
        help="Override semantic verification command for this iteration (receives $CPU_XRAY_CANDIDATE_STDOUT, "
             "$CPU_XRAY_BASELINE_STDOUT, $CPU_XRAY_CASE_KIND, $CPU_XRAY_CASE_INDEX, $CPU_XRAY_CASE_ARGS, "
             "$CPU_XRAY_OUTPUT_FILES, $CPU_XRAY_OUTPUT_FILES_JSON)",
    )
    piter.add_argument("--rounds", type=_positive_int, default=None,
                       help="Palindromic ABBA rounds (default: 6)")
    piter.add_argument("--control", action="store_true", help="Require before/after baseline A/A controls (enabled by default)")
    piter.add_argument("--no-control", action="store_true", help="Disable A/A controls for fast unverified screening (cannot --promote)")
    piter.add_argument("--against", choices=["incumbent", "baseline"], default="incumbent", help="Compare against promoted incumbent (default) or original frozen baseline")
    piter.add_argument("--wait-quiet-seconds", type=_nonnegative_float, default=0.0, help="Wait up to N seconds for a quiet host")
    piter.add_argument("--pin-cpu", default=None, help="Linux CPU affinity list for ABBA timing")
    piter.add_argument("--allow-different-output", action="store_true", help="Allow byte-different output when --verify proves semantic equivalence (e.g. valid compressed stream)")
    piter.add_argument("--allow-unchanged-binary", action="store_true", help="Allow iterating even if rebuilt binary SHA-256 equals frozen baseline (e.g. A/A check)")
    piter.add_argument("--revert-on-reject", action="store_true", help="Restore tracked git files back to last clean/promoted state if rejected (requires git-clean start)")
    piter.add_argument("--promote", action="store_true", help="Record accepted iteration as the new best milestone + promoted.patch")
    piter.add_argument("--tolerance", default=None, help="Opt-in numeric stdout tolerance JSON or file: {\"stdout\": {\"atol\": 0, \"rtol\": 1e-5, \"max_ulp\": 1}}")
    piter.add_argument("--allow-build-change", action="store_true", help="Allow --promote when the build command differs from the session baseline (records the confound)")
    piter.add_argument("--timeout-seconds", type=_positive_float, default=60.0, help="Per-run timeout in seconds")
    piter.add_argument("--evidence", choices=["hardware", "cpu-time"], default="hardware", help="Acceptance evidence: hardware counters (default) or, on hosts without a PMU, task-clock CPU time with A/A controls and a wall-time co-gate (reported as *_CPU_TIME, never ACCEPTED/SHIP_READY)")
    piter.add_argument("--no-file-access-check", action="store_true",
                     help="Skip the strace comparison of files touched by baseline and candidate (warm-cache guard)")
    piter.add_argument("--allow-file-access", action="append", default=None, metavar="GLOB",
                     help="Repeatable: a path the candidate may touch although the baseline does not")
    piter_vc = piter.add_mutually_exclusive_group()
    piter_vc.add_argument("--verify-cases", action="store_true",
                          help="Also run --verify on each recorded case (enabled automatically whenever --verify is configured)")
    piter_vc.add_argument("--no-verify-cases", action="store_true",
                          help="Skip --verify on recorded cases (withholds acceptance when --verify or --allow-different-output is active)")
    piter.add_argument("--simulate", choices=["auto", "always", "never"], default="auto", help="Diagnostic Cachegrind instruction/branch/cache deltas vs the compared binary (never changes the verdict). auto: only without hardware counters and when one run takes <= 2 s")
    piter.add_argument("--max-rounds", type=_positive_int, default=None,
                       help="Sequential stopping between --rounds and this many rounds (Bonferroni-corrected looks)")
    piter.add_argument("--json", action="store_true", help="Print iteration JSON instead of Turn-2 markdown brief")
    piter.set_defaults(func=cmd_iterate)

    pst = sub.add_parser("status", help="Show summary and iteration history for a `cpu-xray hunt` session")
    pst.add_argument("session", help="Session directory created by `cpu-xray hunt`")
    pst.set_defaults(func=cmd_status)

    pconf = sub.add_parser(
        "confirm",
        help="Vet a promoted candidate before shipping: fresh cumulative ABBA, held-out parity/non-regression, and --test-cmd gates",
    )
    pconf.add_argument("session", help="Session directory created by `cpu-xray hunt`")
    pconf.add_argument("--held-out", action="append", default=None, help="Repeatable held-out arg string tested against frozen baseline for parity and non-regression (e.g. `--held-out 'items.db y'`)")
    pconf.add_argument("--test-cmd", action="append", default=None, help="Repeatable unit test or adversarial differential edge-case command (receives $CPU_XRAY_BASELINE_BIN and $CPU_XRAY_CANDIDATE_BIN)")
    pconf.add_argument(
        "--verify", default=None,
        help="Optional semantic verification command (receives $CPU_XRAY_CANDIDATE_STDOUT, $CPU_XRAY_BASELINE_STDOUT, "
             "$CPU_XRAY_CASE_KIND, $CPU_XRAY_CASE_INDEX, $CPU_XRAY_CASE_ARGS, $CPU_XRAY_OUTPUT_FILES, "
             "$CPU_XRAY_OUTPUT_FILES_JSON)",
    )
    pconf.add_argument("--allow-different-output", action="store_true", help="Allow byte-different output when --verify proves equivalence")
    pconf.add_argument("--rounds", type=_positive_int, default=None,
                       help="Palindromic ABBA rounds (default: 6)")
    pconf.add_argument("--no-control", action="store_true", help="Disable A/A controls (cannot reach SHIP_READY)")
    pconf.add_argument("--min-held-out-ratio", type=float, default=0.98, help="Non-regression floor for held-out workloads (default: 0.98)")
    pconf.add_argument("--wait-quiet-seconds", type=_nonnegative_float, default=0.0, help="Wait up to N seconds for a quiet host")
    pconf.add_argument("--pin-cpu", default=None, help="Linux CPU affinity list")
    pconf.add_argument("--timeout-seconds", type=_positive_float, default=60.0, help="Per-run timeout in seconds")
    pconf.add_argument("--use-current-binary", action="store_true", help="Vet the current repo binary instead of best/ promoted binary")
    pconf.add_argument("--tolerance", default=None, help="Opt-in numeric stdout tolerance JSON or file: {\"stdout\": {\"atol\": 0, \"rtol\": 1e-5, \"max_ulp\": 1}}")
    pconf.add_argument("--allow-build-change", action="store_true", help="Allow a candidate whose build command differs from the session baseline (records the confound)")
    pconf.add_argument("--emit-xray-trace", default=None, help="Append SHIP_READY confirmed patch to split-quarantined IR vault JSONL")
    pconf.add_argument("--trace-split", choices=["train", "eval_quarantine", "unspecified_quarantine"], default="unspecified_quarantine", help="Dataset split tag for `--emit-xray-trace`")
    pconf.add_argument("--export-pr", default=None, help="Export a read-only PR patch + Markdown dossier to this new directory")
    pconf.add_argument("--target-relpath", default=None, help="Target file path recorded in the dossier (must be relative)")
    pconf.add_argument("--evidence", choices=["hardware", "cpu-time"], default="hardware", help="Acceptance evidence: hardware counters (default) or, on hosts without a PMU, task-clock CPU time with A/A controls and a wall-time co-gate (reported as *_CPU_TIME, never ACCEPTED/SHIP_READY)")
    pconf.add_argument("--no-file-access-check", action="store_true",
                     help="Skip the strace comparison of files touched by baseline and candidate (warm-cache guard)")
    pconf.add_argument("--allow-file-access", action="append", default=None, metavar="GLOB",
                     help="Repeatable: a path the candidate may touch although the baseline does not")
    pconf.add_argument("--recorded-cases", type=_nonnegative_int, default=3,
                       help="Time up to N recorded `hunt --case` workloads that exit 0 (default 3; 0 skips)")
    pconf_vc = pconf.add_mutually_exclusive_group()
    pconf_vc.add_argument("--verify-cases", action="store_true",
                          help="Also run --verify on recorded and held-out cases (enabled automatically whenever --verify is configured)")
    pconf_vc.add_argument("--no-verify-cases", action="store_true",
                          help="Skip --verify on recorded/held-out cases (withholds SHIP_READY when --verify or --allow-different-output is active)")
    pconf.add_argument("--json", action="store_true", help="Print full confirm_report.json instead of markdown brief")
    pconf.set_defaults(func=cmd_confirm)


    popt = sub.add_parser("optimize", help="Backend-agnostic Two-Stage Lazy Best-of-k + Counterexample/PMU Repair optimizer over any OpenAI-compatible endpoint")
    popt.add_argument("source", help="Source file or crate directory")
    popt.add_argument("--function", required=True, help="Target function name or `file.rs:line`")
    popt.add_argument("--robust", action="store_true", help=robust_help)
    popt.add_argument("--model", required=True, help="Served model ID on the OpenAI-compatible endpoint")
    popt.add_argument("--api-base", default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1)")
    popt.add_argument("--api-key-env", default="", help="Environment variable holding API key")
    popt.add_argument("--k", type=_positive_int, default=4, help="Rollout budget per turn along temperature ladder 0 -> 0.35 -> 0.55 -> 0.80 (default: 4)")
    popt.add_argument("--turns", type=_positive_int, default=2, help="Maximum optimization/repair turns (default: 2)")
    popt.add_argument("--mode", choices=["best-of-k", "lazy-pass"], default="best-of-k", help="`best-of-k` explores all distinct rollouts for peak cycle speedup; `lazy-pass` stops on first accepted win")
    popt.add_argument("--cpus", type=_cpu_list, default="local", help="Target CPU profiles (default: local)")
    popt.add_argument("--family", default="", help="Algorithmic family hint")
    popt.add_argument("--working-set-kb", type=_positive_float, default=None, help="Override hot working-set size in KiB")
    popt.add_argument("--baseline-file", default="", help="Standalone baseline `.rs`/`.c` file for canary + prime/unaligned fuzzing")
    popt.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    popt.add_argument("--output-capacity", type=_nonnegative_int, default=None, help="Output capacity in bytes for parity checks")
    popt.add_argument("--no-check-unaligned", action="store_true", help="Disable default sub-16B unaligned + output-poison canaries")
    popt.add_argument("--project-root", default="")
    popt.add_argument("--test-cmd", default="")
    popt.add_argument("--build-cmd", default="")
    popt.add_argument("--base-bench", default="", help="Direct baseline binary performing equal fixed work")
    popt.add_argument("--cand-bench", default="", help="Direct candidate binary performing equal fixed work")
    popt.add_argument("--fixed-work", action="store_true", help="Confirm both benchmarks perform equal fixed work")
    popt.add_argument("--rounds", type=_positive_int, default=6, help="Controlled ABBA rounds (default: 6, minimum 5)")
    popt.add_argument("--concurrency", type=_positive_int, default=4, help="Parallel LLM sampling concurrency in best-of-k mode")
    popt.add_argument("--max-tokens", type=_positive_int, default=8192, help="Max completion tokens per rollout")
    popt.add_argument("--reasoning-budget-tokens", type=_positive_int, default=None, help="Optional soft `<think>` reasoning token budget (e.g. 2048 on Sushi)")
    popt.add_argument("--apply-winner", action="store_true", help="Splice verified winner into target source file")
    popt.add_argument("--emit-xray-trace", default=None, help="Append verified winner to split-quarantined IR vault JSONL")
    popt.add_argument("--trace-split", choices=["train", "eval_quarantine", "unspecified_quarantine"], default="unspecified_quarantine", help="Dataset split tag for `--emit-xray-trace`")
    popt.add_argument("--out-json", default="", help="Optional path to save full optimization receipt JSON")
    popt.set_defaults(func=cmd_optimize)

    prep = sub.add_parser(
        "report",
        help="Export a read-only PR patch + Markdown dossier from an existing hunt/confirm session",
    )
    prep.add_argument("session", help="Session directory created by `cpu-xray hunt`")
    prep.add_argument("--export-pr", required=True, help="New directory to receive candidate.patch and PR_SUMMARY.md")
    prep.add_argument("--target-relpath", default=None, help="Target file path recorded in the dossier (must be relative)")
    prep.add_argument("--json", action="store_true", help="Print export JSON instead of the Markdown summary")
    prep.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
