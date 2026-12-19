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
from email.utils import parsedate_to_datetime
import errno
import http.client
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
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
from cpu_xray.cpu_profiles import resolve_cpu_profile
from cpu_xray.profiler import accepts_autotune_winner
from cpu_xray.source_edit import apply_source_replacement


def _resolve_api_credentials(api_base: str, api_key_env: str) -> tuple[str, str]:
    providers = (
        ("OPENAI_API_KEY", "https://api.openai.com/v1"),
        ("DEEPINFRA_API_KEY", "https://api.deepinfra.com/v1/openai"),
        ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    )
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"API key environment variable is empty: {api_key_env}")
        default = next((url for name, url in providers if name == api_key_env), "http://127.0.0.1:8080/v1")
        return api_base or default, key
    if api_base:
        host = urllib.parse.urlsplit(api_base).hostname
        for name, url in providers:
            if host == urllib.parse.urlsplit(url).hostname:
                return api_base, os.environ.get(name) or os.environ.get("API_KEY", "local")
        return api_base, os.environ.get("API_KEY", "local")
    raise ValueError("Select the source recipient explicitly with --api-base or --api-key-env")


class ChatCompletionError(RuntimeError):
    """The endpoint failed or did not return usable assistant text."""


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    delay = float(2 ** attempt)
    if retry_after:
        try:
            delay = float(retry_after)
        except ValueError:
            try:
                delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                pass
    return min(30.0, max(0.0, delay)) if math.isfinite(delay) else 30.0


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
        },
        method="POST",
    )
    # urllib forwards ordinary headers across redirects, including to another
    # origin. Authentication belongs only to the explicitly selected endpoint.
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            exc.close()
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise ChatCompletionError(f"Chat endpoint returned HTTP {exc.code} after {attempt + 1} attempt(s)") from exc
            time.sleep(_retry_delay(retry_after, attempt))
        except (OSError, http.client.HTTPException) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            transient = isinstance(reason, (
                ConnectionError, TimeoutError, http.client.RemoteDisconnected,
                http.client.IncompleteRead, http.client.BadStatusLine,
            )) or (isinstance(reason, OSError) and reason.errno in {
                errno.EAGAIN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT,
                errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED, errno.EPIPE,
            }) or (isinstance(reason, socket.gaierror) and reason.errno == socket.EAI_AGAIN)
            if not transient or attempt == 2:
                raise ChatCompletionError(f"Chat endpoint connection failed after {attempt + 1} attempt(s): {exc}") from exc
            time.sleep(_retry_delay(None, attempt))
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ChatCompletionError("Chat endpoint returned invalid UTF-8 JSON") from exc
    choices = body.get("choices") if isinstance(body, dict) else None
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ChatCompletionError("Chat endpoint response must contain nonempty choices[0].message.content text")
    return content


def _main() -> int:
    ap = argparse.ArgumentParser(description="2-Turn Headless LLM CPU Optimizer powered by cpu-xray")
    ap.add_argument("source", help="Source file or crate directory")
    ap.add_argument("--function", required=True, help="Target function name or `file.rs:line`")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017", help="Model ID")
    ap.add_argument("--api-base", default="", help="OpenAI-compatible base URL (set this or --api-key-env explicitly)")
    ap.add_argument("--api-key-env", default="", help="Env var holding API key")
    ap.add_argument("--cpus", default="m2_max,intel_kabylake", help="Target CPU profiles")
    ap.add_argument("--family", default="", help="Algorithmic family hint")
    ap.add_argument("--working-set-kb", type=float, default=None, help="Positive working-set KiB override (otherwise inferred)")
    ap.add_argument("--turns", type=int, default=2, help="Maximum optimization turns (default 2)")
    ap.add_argument("--baseline-file", default="", help="Standalone baseline `.rs`/`.c` file for 7-regime canary fuzzing")
    ap.add_argument("--abi", choices=["byte_transform", "byte_reduce"], default="byte_transform")
    ap.add_argument("--output-capacity", type=int, default=None, help="Nonnegative output buffer capacity for parity checks")
    ap.add_argument("--project-root", default="")
    ap.add_argument("--test-cmd", default="")
    ap.add_argument("--build-cmd", default="")
    ap.add_argument("--base-bench", default="", help="Direct baseline binary performing equal fixed work; no shell-wrapper children")
    ap.add_argument("--cand-bench", default="", help="Direct candidate binary performing the same fixed work")
    ap.add_argument("--fixed-work", action="store_true", help="Confirm both benchmarks perform equal fixed work")
    ap.add_argument("--rounds", type=int, default=6, help="Controlled ABBA rounds (default 6, minimum 5)")
    ap.add_argument("--apply-winner", action="store_true")
    ap.add_argument("--out-json", default="", help="Optional path to save full 2-turn JSON receipt")
    args = ap.parse_args()

    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    if not cpus:
        raise ValueError("--cpus requires at least one CPU profile")
    cpus = [resolve_cpu_profile(cpu).cpu_id for cpu in cpus]
    if args.working_set_kb is not None and (not math.isfinite(args.working_set_kb) or args.working_set_kb <= 0):
        raise ValueError("--working-set-kb must be finite and positive")
    if args.output_capacity is not None and args.output_capacity < 0:
        raise ValueError("--output-capacity must be nonnegative")
    if args.turns < 1 or args.rounds < 1:
        raise ValueError("--turns and --rounds must be positive")
    if args.rounds < 5:
        raise ValueError("Headless optimization needs at least 5 controlled rounds")
    if not args.baseline_file and not all((args.project_root, args.test_cmd, args.build_cmd,
                                           args.base_bench, args.cand_bench, args.fixed_work)):
        raise ValueError("Provide --baseline-file or configure --project-root, --build-cmd, --test-cmd, "
                         "--base-bench, --cand-bench and --fixed-work before requesting a model response")
    base_url, api_key = _resolve_api_credentials(args.api_base, args.api_key_env)

    turn1_prompt = build_llm_optimization_prompt(
        args.source,
        args.function,
        target_cpus=cpus,
        family=args.family,
        working_set_kb=args.working_set_kb,
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are an expert systems performance engineer who checks algorithms, repeated work, and access order before microarchitecture.",
        },
        {"role": "user", "content": turn1_prompt},
    ]

    history: list[dict] = []
    best_report = None
    failure = None
    applied = False
    chunk = None
    original = None
    if args.apply_winner:
        src = Path(args.source).resolve()
        chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
        chunk = extract_optimization_chunk(chunk_root, args.function, cpu=cpus[0])
        require_spliceable_chunk(chunk)
        original = Path(chunk.file_path).read_bytes()

    for turn_idx in range(1, args.turns + 1):
        print(f"=== Turn {turn_idx}: Querying `{args.model}` ===", file=sys.stderr)
        try:
            reply = call_chat_completions(messages, model=args.model, api_base=base_url, api_key=api_key)
        except ChatCompletionError as exc:
            failure = str(exc)
            history.append({"turn": turn_idx, "error": failure})
            print(f"Error: {failure}", file=sys.stderr)
            break
        messages.append({"role": "assistant", "content": reply})

        try:
            rep = evaluate_and_sweep_llm_response(
                reply,
                source_path=args.source,
                function_name=args.function,
                target_cpus=cpus,
                family=args.family,
                working_set_kb=args.working_set_kb,
                baseline_standalone_file=args.baseline_file or None,
                diff_abi=args.abi,
                output_capacity=args.output_capacity,
                project_root=args.project_root or None,
                test_cmd=args.test_cmd or None,
                build_cmd=args.build_cmd or None,
                baseline_bench_cmd=args.base_bench or None,
                candidate_bench_cmd=args.cand_bench or None,
                abba_rounds=args.rounds,
                fixed_work=args.fixed_work,
                expected_source=(Path(chunk.file_path).resolve(), original) if chunk is not None else None,
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failure = f"Candidate evaluation failed: {exc}"
            history.append({"turn": turn_idx, "raw_reply": reply, "error": failure})
            print(f"Error: {failure}", file=sys.stderr)
            break
        history.append({"turn": turn_idx, "raw_reply": reply, "evaluation": rep.to_dict()})

        accepted = accepts_autotune_winner(rep.abba_result, parity_passed=rep.parity_passed)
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
                    "content": rep.turn2_prompt + "\n\nProduce an improved replacement block and optional tuning array addressing the forensics above.",
                }
            )

    if (args.apply_winner and best_report and best_report.winning_code
            and accepts_autotune_winner(best_report.abba_result, parity_passed=best_report.parity_passed)):
        try:
            replacement = splice_candidate_into_file_text(
                original.decode("utf-8"), chunk.start_line, chunk.end_line, best_report.winning_code,
            ).encode("utf-8")
            apply_source_replacement(chunk.file_path, expected_original=original, replacement=replacement,
                                     expected_files=best_report.application_snapshot)
            applied = True
            print(f"Applied winning variant `{best_report.winning_label}` to {chunk.file_path}", file=sys.stderr)
        except (OSError, ValueError, RuntimeError) as exc:
            failure = f"Winner application failed: {exc}"
            print(f"Error: {failure}", file=sys.stderr)

    receipt = {
        "model": args.model,
        "source": str(args.source),
        "function": args.function,
        "turns": history,
        "best_winner": best_report.to_dict() if best_report else None,
        "error": failure,
        "applied": applied,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    else:
        print(json.dumps(receipt, indent=2))
    return 0 if best_report and failure is None else 2


def main() -> int:
    try:
        return _main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
