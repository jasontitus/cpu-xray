#!/usr/bin/env python3
"""End-to-end live read-only demonstration of `cpu-xray` on `../lz4r`.

Executes the full Outer-to-Inner LLM Optimization Funnel against `lz4r`:
  1. Host & Live Memory-Hierarchy Calibration (`m2_max` L1D/L2/SLC/DRAM latency ladder + MLP=8 speedup).
  2. Live Dynamic Hotspot Discovery (`lz4r-bench spin` on Silesia `dickens` HC-9 compression AND block decode).
  3. Static Crate Hotspot Ranking (`crates/lz4r-core/src`).
  4. Surgical Chunk Extraction + LLVM-IR/ASM/`llvm-mca` + Cross-CPU (`m2_max` vs `intel_kabylake`) Synthesis Dossiers
     on the top discovered compression hotspot, top decode hotspot, and `simd::interleave8`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpu_xray.cost_model import evaluate_cpu_cost, render_synthesis_dossier, render_turn1_guardrails
from cpu_xray.hotspot import discover_hotspots_live, discover_static_candidates, extract_optimization_chunk
from cpu_xray.ir_asm_analyzer import analyze_source_function
from cpu_xray.profiler import query_host_status, run_memory_hierarchy_probe


def main() -> int:
    ap = argparse.ArgumentParser(description="Live read-only CPU X-Ray walkthrough on ../lz4r")
    ap.add_argument("--lz4r-dir", default=str(ROOT.parent / "lz4r"), help="Path to lz4r checkout")
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "receipts" / "lz4r_xray_live_receipt.json"))
    args = ap.parse_args()

    lz4r = Path(args.lz4r_dir).resolve()
    core_src = lz4r / "crates" / "lz4r-core" / "src"
    bench_bin = lz4r / "target" / "release" / "lz4r-bench"
    dickens = lz4r / "testdata" / "silesia" / "dickens"

    receipt: dict = {
        "host": query_host_status(),
        "memory_probe": run_memory_hierarchy_probe(max_kb=65536),
    }

    print("=== 1. STATIC CANDIDATE DISCOVERY (`lz4r-core/src`) ===")
    static_rep = discover_static_candidates(core_src, top_k=8)
    receipt["static_discovery"] = static_rep.to_dict()
    for h in static_rep.hotspots[:6]:
        print(f"  #{h.rank} {h.demangled:<38} score={h.exclusive_weight:<6.1f} loc={h.source_location}")

    discovered_comp_fn = "compress_hash_chain"
    discovered_dec_fn = "decompress_block_into"

    if bench_bin.is_file() and dickens.is_file():
        print("\n=== 2A. LIVE HOTSPOT DISCOVERY: `lz4r` HC-9 COMPRESSION (Silesia `dickens`) ===")
        comp_rep = discover_hotspots_live(
            [str(bench_bin), "spin", str(dickens), "9", "3", "0"],
            cwd=lz4r,
            sample_seconds=1,
            warmup_seconds=1.5,
            top_k=8,
        )
        receipt["live_compress_hc9"] = comp_rep.to_dict()
        if comp_rep.exec_counters:
            ec = comp_rep.exec_counters
            pcore = f"{ec.pcore_cycle_share * 100:.1f}%" if ec.pcore_cycle_share is not None else "unknown"
            print(
                f"  PMU: wall={ec.wall_ms:.1f}ms | cycles={ec.cycles:,} | insns={ec.instructions:,} | "
                f"IPC={ec.ipc:.3f} | P-core={pcore}"
            )
        for h in comp_rep.hotspots[:5]:
            amdahl = f"{h.amdahl_speedup_if_2_0x:.3f}x" if h.amdahl_speedup_if_2_0x is not None else "unavailable"
            print(
                f"  #{h.rank} excl={h.exclusive_pct:5.1f}% incl={h.inclusive_pct:5.1f}% "
                f"amdahl@2x={amdahl}  {h.demangled}  [{h.source_location or '-'}]"
            )
        for h in comp_rep.hotspots:
            if "lz4r_core" in h.demangled:
                discovered_comp_fn = h.bare_name
                break

        print("\n=== 2B. LIVE HOTSPOT DISCOVERY: `lz4r` BLOCK DECODE (Silesia `dickens` L9) ===")
        dec_rep = discover_hotspots_live(
            [str(bench_bin), "spin", str(dickens), "9", "3", "1"],
            cwd=lz4r,
            sample_seconds=1,
            warmup_seconds=1.5,
            top_k=8,
        )
        receipt["live_decode_l9"] = dec_rep.to_dict()
        if dec_rep.exec_counters:
            ec = dec_rep.exec_counters
            pcore = f"{ec.pcore_cycle_share * 100:.1f}%" if ec.pcore_cycle_share is not None else "unknown"
            print(
                f"  PMU: wall={ec.wall_ms:.1f}ms | cycles={ec.cycles:,} | insns={ec.instructions:,} | "
                f"IPC={ec.ipc:.3f} | P-core={pcore}"
            )
        for h in dec_rep.hotspots[:5]:
            amdahl = f"{h.amdahl_speedup_if_2_0x:.3f}x" if h.amdahl_speedup_if_2_0x is not None else "unavailable"
            print(
                f"  #{h.rank} excl={h.exclusive_pct:5.1f}% incl={h.inclusive_pct:5.1f}% "
                f"amdahl@2x={amdahl}  {h.demangled}  [{h.source_location or '-'}]"
            )
        for h in dec_rep.hotspots:
            if "lz4r_core" in h.demangled:
                discovered_dec_fn = h.bare_name
                break

    targets = [
        ("hc_hotspot", "compress_hc", "lz4"),
        ("decode_hotspot", discovered_dec_fn, "lz4"),
        ("simd_interleave8", "interleave8", "simd"),
    ]
    receipt["target_analyses"] = {}

    for label, fn_name, fam in targets:
        print(f"\n=== 3. SURGICAL CHUNK + CROSS-CPU FORENSICS: `{fn_name}` ===")
        chunk = extract_optimization_chunk(core_src, fn_name)
        ws_kb = (sum(chunk.table_footprints.values()) / 1024.0) if chunk.table_footprints else 32.0
        sprof_m2 = analyze_source_function(chunk.file_path, chunk.target_function, cpu="m2_max")
        sprof_x86 = analyze_source_function(chunk.file_path, chunk.target_function, cpu="intel_kabylake")
        est_m2 = evaluate_cpu_cost(sprof_m2, "m2_max", working_set_kb=ws_kb, forbid_unsafe=chunk.forbid_unsafe, family=fam)
        est_x86 = evaluate_cpu_cost(sprof_x86, "intel_kabylake", working_set_kb=ws_kb, forbid_unsafe=chunk.forbid_unsafe, family=fam)

        dossier = render_synthesis_dossier(
            core_src,
            chunk.target_function,
            ["m2_max", "intel_kabylake"],
            working_set_kb=ws_kb,
            family=fam,
            include_extracted_chunk=False,
        )
        t1 = render_turn1_guardrails(
            "m2_max",
            lang="rust",
            forbid_unsafe=chunk.forbid_unsafe,
            working_set_kb=ws_kb,
            family=fam,
        )
        print(dossier)
        print("\n" + t1)

        receipt["target_analyses"][label] = {
            "chunk_meta": {
                "target_function": chunk.target_function,
                "file_path": chunk.file_path,
                "lines": f"{chunk.start_line}-{chunk.end_line}",
                "forbid_unsafe": chunk.forbid_unsafe,
                "msrv": chunk.msrv,
                "table_footprints": chunk.table_footprints,
                "inlined_helpers": [h["name"] for h in chunk.inlined_helpers],
                "prompt_chunk_lines": len(chunk.assembled_prompt_chunk.splitlines()),
            },
            "m2_max_estimate": est_m2.to_dict(),
            "intel_kabylake_estimate": est_x86.to_dict(),
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
