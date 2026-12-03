"""Command-Line Interface (`cpu-xray`) for CPU X-Ray v0.2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
from typing import Any

from . import __version__
from .autotuner import (
    build_llm_optimization_prompt,
    evaluate_and_sweep_llm_response,
    splice_candidate_into_file_text,
)
from .c_harness import run_c_api_harness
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
from .ir_asm_analyzer import analyze_source_function
from .profiler import query_host_status, run_abba_comparison, run_memory_hierarchy_probe


def cmd_host_status(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "detected_profile": resolve_cpu_profile("local").to_dict(),
        "live_host": query_host_status(),
    }
    if args.mem_probe:
        report["memory_hierarchy_probe"] = run_memory_hierarchy_probe(max_kb=args.max_kb)
    print(json.dumps(report, indent=2))
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    cmd_argv = list(args.command or [])
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]

    if args.trace:
        rep = parse_xctrace_bundle(args.trace, table=args.table, top_k=args.top)
    elif cmd_argv:
        rep = discover_hotspots_live(
            cmd_argv,
            cwd=args.cwd,
            sample_seconds=args.seconds,
            top_k=args.top,
            include_system=args.include_system,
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
        lines.append(
            f"Whole-Process PMU Telemetry: wall={ec.wall_ms:.2f}ms | cycles={ec.cycles:,} | "
            f"instructions={ec.instructions:,} | IPC={ec.ipc:.3f} | P-core={ec.pcore_cycle_share*100:.1f}% | peak_rss={ec.peak_rss_mb:.1f}MB"
        )
    if rep.bottleneck_shares:
        bs = ", ".join(f"{k}={v:.1f}%" for k, v in rep.bottleneck_shares.items())
        lines.append(f"Hardware Bottleneck Breakdown: {bs}")

    lines.append("\n| Rank | Exclusive % | Inclusive % | Amdahl @2x (Max) | Function | Location | Top Caller |")
    lines.append("|---:|---:|---:|---:|---|---|---|")
    for h in rep.hotspots:
        loc = h.source_location or (" ".join(h.hot_offsets[:2]) if h.hot_offsets else "-")
        lines.append(
            f"| {h.rank} | {h.exclusive_pct:.1f}% | {h.inclusive_pct:.1f}% | "
            f"{h.amdahl_speedup_if_2_0x:.3f}x ({h.amdahl_max_ceiling:.2f}x) | `{h.demangled}` | `{loc}` | `{h.top_caller}` |"
        )
    print("\n".join(lines))
    return 0


def cmd_extract_chunk(args: argparse.Namespace) -> int:
    chunk = extract_optimization_chunk(args.source, args.function, max_helper_lines=args.max_helper_lines)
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
    try:
        chunk_root = src.parent if src.is_file() else src
        chunk = extract_optimization_chunk(chunk_root, args.function)
        target_file = Path(chunk.file_path)
        forbid_unsafe = chunk.forbid_unsafe
        if ws_kb is None and chunk.table_footprints:
            ws_kb = sum(chunk.table_footprints.values()) / 1024.0
    except Exception:
        pass

    sprof = analyze_source_function(target_file, args.function, cpu=cpu)
    est = evaluate_cpu_cost(
        sprof,
        cpu,
        working_set_kb=ws_kb if ws_kb is not None else 32.0,
        forbid_unsafe=forbid_unsafe,
        family=args.family,
    )
    print(json.dumps(est.to_dict(), indent=2))
    return 0


def cmd_dossier(args: argparse.Namespace) -> int:
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    if args.phase == "turn1":
        forbid = args.forbid_unsafe
        ws_kb = args.working_set_kb
        lang = args.lang
        if args.source and args.function:
            try:
                src = Path(args.source).resolve()
                ch = extract_optimization_chunk(src.parent if src.is_file() else src, args.function)
                forbid = forbid or ch.forbid_unsafe
                lang = ch.language
                if ws_kb is None and ch.table_footprints:
                    ws_kb = sum(ch.table_footprints.values()) / 1024.0
            except Exception:
                pass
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
        try:
            ch = extract_optimization_chunk(src.parent if src.is_file() else src, args.function)
            target_file = Path(ch.file_path)
            forbid = forbid or ch.forbid_unsafe
            if ws_kb is None and ch.table_footprints:
                ws_kb = sum(ch.table_footprints.values()) / 1024.0
        except Exception:
            pass
        print(
            render_compact_turn2_digest(
                target_file,
                args.function,
                cpus[0],
                working_set_kb=ws_kb if ws_kb is not None else 32.0,
                forbid_unsafe=forbid,
                family=args.family,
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
    )
    print(json.dumps(verdict.to_dict(), indent=2))
    return 0 if verdict.parity_passed else 2


def cmd_abba(args: argparse.Namespace) -> int:
    base_argv = shlex.split(args.base)
    cand_argv = shlex.split(args.cand)
    res = run_abba_comparison(
        base_argv,
        cand_argv,
        rounds=args.rounds,
        cwd=args.cwd,
        baseline_label=args.base_label,
        candidate_label=args.cand_label,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.ok else 2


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
    raw_resp = sys.stdin.read() if args.response == "-" else Path(args.response).read_text(encoding="utf-8")
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    report = evaluate_and_sweep_llm_response(
        raw_resp,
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
    )

    applied_to: str | None = None
    if args.apply_winner and report.parity_passed and report.winning_code:
        allow_apply = True
        if report.abba_result is not None and report.abba_result.verdict != "VERIFIED_FASTER":
            allow_apply = False
        if allow_apply:
            src = Path(args.source).resolve()
            chunk = extract_optimization_chunk(src.parent if src.is_file() else src, args.function)
            orig_txt = Path(chunk.file_path).read_text(encoding="utf-8")
            Path(chunk.file_path).write_text(
                splice_candidate_into_file_text(orig_txt, chunk.start_line, chunk.end_line, report.winning_code),
                encoding="utf-8",
            )
            applied_to = chunk.file_path

    out = report.to_dict()
    out["applied_to_file"] = applied_to
    print(json.dumps(out, indent=2))
    return 0 if (report.compiling_variants_count > 0 and report.parity_passed) else 2


def cmd_c_harness(args: argparse.Namespace) -> int:
    hdrs = [h.strip() for h in args.headers.split(",") if h.strip()] if args.headers else []
    incs = [d.strip() for d in args.include_dirs.split(",") if d.strip()] if args.include_dirs else []
    cands = [c.strip() for c in args.candidate_sources.split(",") if c.strip()] if args.candidate_sources else None
    res = run_c_api_harness(
        args.sources,
        call_expr=args.call,
        headers=hdrs,
        include_dirs=incs,
        corpus_path=args.corpus or None,
        candidate_sources=cands,
        verify_call_expr=args.verify_call or None,
        sample_seconds=args.seconds,
        abba_rounds=args.rounds,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.ok and (res.parity_passed is not False) else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cpu-xray",
        description="CPU X-Ray: Outer-Layer Hotspot Chunk Extractor, LLVM-IR/ASM/llvm-mca Forensics, 5-Regime Cache/SIMD Cost Model & ABBA Harness",
    )
    p.add_argument("--version", action="version", version=f"cpu-xray {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    ph = sub.add_parser("host-status", help="Inspect host CPU/cache topology, loadavg, PMU counters, and optional memory latency ladder")
    ph.add_argument("--mem-probe", action="store_true", help="Run live Sattolo L1D/L2/SLC/DRAM pointer-chase & MLP=8 probe")
    ph.add_argument("--max-kb", type=int, default=65536, help="Maximum arena size in KiB for `--mem-probe`")
    ph.set_defaults(func=cmd_host_status)

    pdisc = sub.add_parser("discover", help="Outer Layer Step 1: Discover hot functions & Amdahl leverage from live command, `.trace`, or source tree")
    pdisc.add_argument("--source-dir", default="", help="Source directory for static candidate scan")
    pdisc.add_argument("--entry", default="", help="Optional entry API function name to restrict `--source-dir` static scan to reachable call graph")
    pdisc.add_argument("--trace", default="", help="Path to Instruments `.trace` bundle")
    pdisc.add_argument("--table", default="auto", help="Instruments schema (`auto`, `cpu-profile`, `time-profile`, `CountingModeSamples`)")
    pdisc.add_argument("--cwd", default=None, help="Working directory for live target command")
    pdisc.add_argument("--seconds", type=int, default=1, help="Sampling duration in seconds")
    pdisc.add_argument("--top", type=int, default=10, help="Number of top hotspots to report")
    pdisc.add_argument("--include-system", action="store_true", help="Include dyld/libsystem frames")
    pdisc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    pdisc.add_argument("command", nargs=argparse.REMAINDER, help="Live command after `--` (e.g. `-- ./lz4r-bench spin ...`)")
    pdisc.set_defaults(func=cmd_discover)

    pext = sub.add_parser("extract-chunk", help="Outer Layer Step 2: Extract self-contained function + helpers + structs + table footprints")
    pext.add_argument("source", help="Crate/source directory or source file")
    pext.add_argument("--function", required=True, help="Target function name (`compress_hash_chain`), path, or `file.rs:line`")
    pext.add_argument("--max-helper-lines", type=int, default=90, help="Line budget for inlined helper context")
    pext.add_argument("--json", action="store_true", help="Emit JSON metadata instead of prompt slice")
    pext.set_defaults(func=cmd_extract_chunk)

    pa = sub.add_parser("analyze", help="Compile Rust/C/C++ to LLVM-IR + ASM, run `llvm-mca` loop simulation & evaluate 5-regime CPU cost")
    pa.add_argument("source", help="Source file or crate directory")
    pa.add_argument("--function", required=True, help="Target function name")
    pa.add_argument("--cpu", default="local", help=f"Target CPU profile (`local`, {', '.join(CPU_PROFILES)})")
    pa.add_argument("--working-set-kb", type=float, default=None, help="Override hot working-set size in KiB")
    pa.add_argument("--family", default="", help="Algorithmic family hint (e.g. `lz4`, `codec`, `simd`, `hash`)")
    pa.set_defaults(func=cmd_analyze)

    pd = sub.add_parser("dossier", help="Render Two-Phase (`turn1`, `turn2`) or `full` multi-CPU LLM synthesis dossier")
    pd.add_argument("--source", default="", help="Source file or crate directory")
    pd.add_argument("--function", default="", help="Target function name")
    pd.add_argument("--phase", choices=["turn1", "turn2", "full"], default="full", help="Prompt phase")
    pd.add_argument("--cpus", default="m2_max,intel_kabylake", help="Comma-separated CPU profile IDs")
    pd.add_argument("--working-set-kb", type=float, default=None, help="Override hot working-set size in KiB")
    pd.add_argument("--lang", default="rust", help="Language (`rust`, `c`, `cpp`) when `--source` is omitted in `turn1`")
    pd.add_argument("--forbid-unsafe", action="store_true", help="Force `#![forbid(unsafe_code)]` Safe-Rust rules")
    pd.add_argument("--family", default="", help="Algorithmic family hint")
    pd.add_argument("--no-chunk", action="store_true", help="Omit extracted source chunk from `full` dossier")
    pd.set_defaults(func=cmd_dossier)

    pt = sub.add_parser("diff-test", help="Run canary-guarded 7-regime differential micro-fuzzer + ABBA timing")
    pt.add_argument("--baseline", required=True, help="Path to reference `.rs` or `.c` source")
    pt.add_argument("--candidate", required=True, help="Path to candidate `.rs` or `.c` source")
    pt.add_argument("--function", required=True, help="Target function name")
    pt.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    pt.add_argument("--rounds", type=int, default=2, help="ABBA benchmark rounds on parity pass")
    pt.add_argument("--no-abba", action="store_true", help="Skip ABBA timing after parity pass")
    pt.set_defaults(func=cmd_diff_test)

    pab = sub.add_parser("abba", help="Run palindromic ABBA hardware-counter comparison between two commands")
    pab.add_argument("--base", required=True, help="Baseline command string")
    pab.add_argument("--cand", required=True, help="Candidate command string")
    pab.add_argument("--rounds", type=int, default=3, help="Number of ABBA rounds (4 process runs per round)")
    pab.add_argument("--cwd", default=None, help="Working directory")
    pab.add_argument("--base-label", default="baseline")
    pab.add_argument("--cand-label", default="candidate")
    pab.set_defaults(func=cmd_abba)

    ppr = sub.add_parser("prompt", help="Emit complete Turn-1 LLM optimization prompt (dossier + chunk + `tuning` output contract)")
    ppr.add_argument("source", help="Source file or crate directory")
    ppr.add_argument("--function", required=True, help="Target function name or `file.rs:line`")
    ppr.add_argument("--cpus", default="m2_max,intel_kabylake", help="Comma-separated target CPU IDs")
    ppr.add_argument("--working-set-kb", type=float, default=None, help="Override hot working-set size in KiB")
    ppr.add_argument("--family", default="", help="Algorithmic family hint")
    ppr.add_argument("--lean", action="store_true", help="Emit lean Turn-1 guardrails + chunk without full IR/MCA dossier")
    ppr.set_defaults(func=cmd_prompt)

    pat = sub.add_parser("autotune", help="Parse LLM response (`rust`/`c` + `tuning` JSON), compile-gate, verify parity, and ABBA-sweep")
    pat.add_argument("source", help="Source file or crate directory")
    pat.add_argument("--function", required=True, help="Target function name")
    pat.add_argument("--response", required=True, help="Path to file containing LLM markdown response (or `-` for stdin)")
    pat.add_argument("--cpus", default="m2_max,intel_kabylake", help="Comma-separated target CPU IDs")
    pat.add_argument("--working-set-kb", type=float, default=None, help="Override hot working-set size in KiB")
    pat.add_argument("--family", default="")
    pat.add_argument("--baseline-file", default="", help="Optional standalone baseline `.rs`/`.c` file for 7-regime canary diff-fuzzing")
    pat.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    pat.add_argument("--project-root", default="", help="Project root for `--test-cmd` / `--build-cmd`")
    pat.add_argument("--test-cmd", default="", help="Optional test command (e.g. `cargo test -p lz4r-core --quiet`)")
    pat.add_argument("--build-cmd", default="", help="Optional release build command before ABBA")
    pat.add_argument("--base-bench", default="", help="Frozen baseline benchmark command for ABBA")
    pat.add_argument("--cand-bench", default="", help="Rebuilt candidate benchmark command for ABBA")
    pat.add_argument("--rounds", type=int, default=2, help="ABBA rounds per passing specialization")
    pat.add_argument("--apply-winner", action="store_true", help="Write winning specialization back to target source file if verified")
    pat.set_defaults(func=cmd_autotune)

    pch = sub.add_parser(
        "c-harness",
        help="Zero-boilerplate C/C++ library call profiler, canary/roundtrip parity verifier & ABBA timer",
    )
    pch.add_argument("sources", nargs="+", help="Baseline `.c`/`.cpp` implementation files (e.g. `../lz4/lib/lz4.c ../lz4/lib/lz4hc.c`)")
    pch.add_argument("--call", required=True, help="C call expression over `(IN, IN_LEN, OUT, OUT_CAP)`, e.g. `LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)`")
    pch.add_argument("--headers", default="", help="Comma-separated header names (auto-inferred from `.c` stems if omitted)")
    pch.add_argument("--include-dirs", default="", help="Comma-separated `-I` directories")
    pch.add_argument("--corpus", default="", help="Optional corpus file path (up to 16 MiB)")
    pch.add_argument("--candidate-sources", default="", help="Comma-separated candidate `.c`/`.cpp` files to compare against baseline")
    pch.add_argument("--verify-call", default="", help="Optional roundtrip verification expression over `(OUT, RET, VERIFY_BUF, IN_LEN)`")
    pch.add_argument("--seconds", type=int, default=1, help="Live sampling duration in discover mode")
    pch.add_argument("--rounds", type=int, default=3, help="Palindromic ABBA rounds in compare mode")
    pch.set_defaults(func=cmd_c_harness)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
