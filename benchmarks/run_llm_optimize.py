#!/usr/bin/env python3
"""Headless 2-Turn LLM CPU Optimization Driver (`run_llm_optimize.py`).

Counterpart to `metal-xray/benchmarks/kbench_eval/run_xray_ab_experiment.py`:
  1. Builds the Turn-1 prompt (`cpu-xray` guardrails + multi-CPU forensics + extracted chunk + `tuning` contract).
  2. Queries any OpenAI-compatible Chat Completions endpoint (`OPENAI_API_KEY`, `DEEPINFRA_API_KEY`,
     `OPENROUTER_API_KEY`, or local `mlx-serve` / `vLLM`).
  3. Runs `evaluate_and_sweep_llm_response(...)` to statically compile-gate all `const`/`#define`
     specializations, verify 7-regime canary parity (or project `--test-cmd`), and run palindromic ABBA
     hardware-counter timing.
  4. If Turn 1 failed parity or did not reach `VERIFIED_FASTER`, sends `report.turn2_prompt` (surgical
     mismatch coordinates + live PMU counters + updated IR/`llvm-mca` forensics) for a Turn-2 refinement!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cpu_xray.autotuner import (
    build_llm_optimization_prompt,
    evaluate_and_sweep_llm_response,
    require_spliceable_chunk,
    splice_candidate_into_file_text,
)
from cpu_xray.hotspot import extract_optimization_chunk
from cpu_xray.profiler import accepts_optimization


def _resolve_api_credentials(api_base: str, api_key_env: str) -> tuple[str, str]:
    if api_key_env and os.environ.get(api_key_env):
        return api_base, os.environ[api_key_env]
    for env_name, default_url in (
        ("OPENAI_API_KEY", "https://api.openai.com/v1"),
        ("DEEPINFRA_API_KEY", "https://api.deepinfra.com/v1/openai"),
        ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    ):
        val = os.environ.get(env_name)
        if val:
            return (api_base or default_url), val
    return (api_base or "http://127.0.0.1:8080/v1"), os.environ.get("API_KEY", "local")


def call_chat_completions(
    messages: list[dict[str, str]],
    *,
    model: str,
    api_base: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser(description="2-Turn Headless LLM CPU Optimizer powered by cpu-xray")
    ap.add_argument("source", help="Source file or crate directory")
    ap.add_argument("--function", required=True, help="Target function name or `file.rs:line`")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017", help="Model ID")
    ap.add_argument("--api-base", default="", help="OpenAI-compatible base URL (auto-detected from env if omitted)")
    ap.add_argument("--api-key-env", default="", help="Env var holding API key")
    ap.add_argument("--cpus", default="m2_max,intel_kabylake", help="Target CPU profiles")
    ap.add_argument("--family", default="", help="Algorithmic family hint")
    ap.add_argument("--turns", type=int, default=2, help="Maximum optimization turns (default 2)")
    ap.add_argument("--baseline-file", default="", help="Standalone baseline `.rs`/`.c` file for 7-regime canary fuzzing")
    ap.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    ap.add_argument("--project-root", default="")
    ap.add_argument("--test-cmd", default="")
    ap.add_argument("--build-cmd", default="")
    ap.add_argument("--base-bench", default="", help="Direct baseline binary performing equal fixed work; no shell-wrapper children")
    ap.add_argument("--cand-bench", default="", help="Direct candidate binary performing the same fixed work")
    ap.add_argument("--fixed-work", action="store_true", help="Confirm both benchmarks perform equal fixed work")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--apply-winner", action="store_true")
    ap.add_argument("--out-json", default="", help="Optional path to save full 2-turn JSON receipt")
    args = ap.parse_args()

    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    base_url, api_key = _resolve_api_credentials(args.api_base, args.api_key_env)

    turn1_prompt = build_llm_optimization_prompt(
        args.source,
        args.function,
        target_cpus=cpus,
        family=args.family,
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are an expert systems performance engineer specializing in SIMD, cache hierarchy, branchless SWAR, and superscalar CPU optimization.",
        },
        {"role": "user", "content": turn1_prompt},
    ]

    history: list[dict] = []
    best_report = None

    for turn_idx in range(1, max(1, args.turns) + 1):
        print(f"=== Turn {turn_idx}: Querying `{args.model}` ===", file=sys.stderr)
        reply = call_chat_completions(messages, model=args.model, api_base=base_url, api_key=api_key)
        messages.append({"role": "assistant", "content": reply})

        rep = evaluate_and_sweep_llm_response(
            reply,
            source_path=args.source,
            function_name=args.function,
            target_cpus=cpus,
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
        )
        history.append({"turn": turn_idx, "raw_reply": reply, "evaluation": rep.to_dict()})

        accepted = accepts_optimization(rep.abba_result, parity_passed=rep.parity_passed)
        if accepted and (best_report is None or rep.abba_result.cycle_reduction_ratio > best_report.abba_result.cycle_reduction_ratio):
            best_report = rep

        verdict_str = rep.abba_result.verdict if rep.abba_result else ("PARITY_OK" if rep.parity_passed else "FAILED")
        print(
            f"  -> compiling={rep.compiling_variants_count}/{rep.parsed_variants_count}, "
            f"parity={rep.parity_passed}, winner={rep.winning_label}, verdict={verdict_str}",
            file=sys.stderr,
        )

        if accepted:
            break
        if turn_idx < args.turns:
            messages.append(
                {
                    "role": "user",
                    "content": rep.turn2_prompt + "\n\nProduce an improved replacement block and `tuning` array addressing the forensics above.",
                }
            )

    if (args.apply_winner and best_report and best_report.winning_code
            and accepts_optimization(best_report.abba_result, parity_passed=best_report.parity_passed)):
        src = Path(args.source).resolve()
        chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
        chunk = extract_optimization_chunk(chunk_root, args.function, cpu=cpus[0])
        require_spliceable_chunk(chunk)
        orig_txt = Path(chunk.file_path).read_text(encoding="utf-8")
        Path(chunk.file_path).write_text(
            splice_candidate_into_file_text(orig_txt, chunk.start_line, chunk.end_line, best_report.winning_code),
            encoding="utf-8",
        )
        print(f"Applied winning variant `{best_report.winning_label}` to {chunk.file_path}", file=sys.stderr)

    receipt = {
        "model": args.model,
        "source": str(args.source),
        "function": args.function,
        "turns": history,
        "best_winner": best_report.to_dict() if best_report else None,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    else:
        print(json.dumps(receipt, indent=2))
    return 0 if best_report else 2


if __name__ == "__main__":
    raise SystemExit(main())
