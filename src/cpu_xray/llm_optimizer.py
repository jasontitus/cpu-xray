"""Backend-agnostic Two-Stage Lazy Best-of-k + Counterexample Repair CPU Optimizer (`cpu-xray optimize`).

Works with any OpenAI-compatible `/v1/chat/completions` server (`Sushi`, `mlx-serve`, `vLLM`, or cloud APIs):
1. Temperature-ladder sampling (`T = 0.0 -> 0.35 -> 0.55 -> 0.80` across `k` rollouts) with `<think>...</think>`
   stall protection and optional `reasoning_budget_tokens` forwarding.
2. Stage A (Lock-free Pre-Filter):
   - Parses candidate code + optional `tuning` array and deduplicates identical normalized source candidates
     before invoking compilation, canary fuzzing, or ABBA hardware-counter timing.
3. Stage B (Canary + Palindromic ABBA Evaluation):
   - Runs `evaluate_and_sweep_llm_response(..., check_unaligned=True)` across distinct survivors, enforcing
     prime/SIMD-boundary + sub-16B unaligned + two-pass `0xA5`/`0x5A` output-poison canaries before ABBA.
   - Supports `best-of-k` (explores all distinct rollouts for maximum `cycle_reduction_ratio`) and `lazy-pass`
     (stops early as soon as a candidate passes all acceptance gates).
4. Turn 2+ Counterexample / PMU Forensics Repair + Optional Split-Quarantined IR Vault Emission.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import errno
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from .autotuner import (
    AutotuneSweepReport,
    build_llm_optimization_prompt,
    confirm_autotune_winner,
    conservative_score,
    measurement_cpu_id,
    evaluate_and_sweep_llm_response,
    parse_llm_optimization_response,
    require_spliceable_chunk,
    splice_candidate_into_file_text,
)
from .cpu_profiles import resolve_cpu_profile
from .hotspot import extract_optimization_chunk
from .ir_vault import append_ir_vault_record
from .profiler import accepts_autotune_winner
from .source_edit import apply_source_replacement

MAX_HTTP_BYTES = 8 * 1024 * 1024


class ChatEndpointError(RuntimeError):
    """Raised when the OpenAI-compatible chat endpoint fails or returns unusable text."""


def default_temperature_ladder(k: int) -> list[float]:
    if type(k) is not int or not (1 <= k <= 32):
        raise ValueError("k must be an integer in 1..32")
    ladder: list[float] = []
    for idx in range(k):
        if idx == 0:
            ladder.append(0.0)
        elif idx < 4:
            ladder.append(0.35)
        elif idx < 8:
            ladder.append(0.55)
        else:
            ladder.append(0.80)
    return ladder


def resolve_api_endpoint(api_base: str, api_key_env: str = "") -> tuple[str, str]:
    providers = (
        ("OPENAI_API_KEY", "https://api.openai.com/v1"),
        ("DEEPINFRA_API_KEY", "https://api.deepinfra.com/v1/openai"),
        ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    )
    if api_key_env:
        key = os.environ.get(api_key_env, "")
        if not key:
            raise ValueError(f"API key environment variable {api_key_env!r} is empty")
        default_url = next((u for n, u in providers if n == api_key_env), "http://127.0.0.1:8080/v1")
        return (api_base or default_url), key
    if api_base:
        parsed = urllib.parse.urlsplit(api_base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid --api-base URL: {api_base!r}")
        for env_name, url in providers:
            if parsed.hostname == urllib.parse.urlsplit(url).hostname:
                return api_base, (os.environ.get(env_name) or os.environ.get("API_KEY") or "local")
        return api_base, (os.environ.get("API_KEY") or "local")
    raise ValueError("Specify --api-base (e.g. http://127.0.0.1:11434/v1) or --api-key-env explicitly")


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


def query_chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str,
    api_base: str,
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    reasoning_budget_tokens: int | None = None,
    seed: int | None = None,
    timeout_s: float = 240.0,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
    if seed is not None:
        payload["seed"] = int(seed)

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")

    raw = b""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read(MAX_HTTP_BYTES + 1)
            if len(raw) > MAX_HTTP_BYTES:
                raise ChatEndpointError("Chat endpoint response exceeded 8 MiB safety cap")
            break
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            exc.close()
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise ChatEndpointError(f"Chat endpoint returned HTTP {exc.code}") from exc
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
                raise ChatEndpointError(f"Chat endpoint connection failed: {exc}") from exc
            time.sleep(_retry_delay(None, attempt))

    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ChatEndpointError("Chat endpoint returned invalid UTF-8 JSON") from exc
    choices = body.get("choices") if isinstance(body, dict) else None
    msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        raise ChatEndpointError("Chat endpoint response lacked choices[0].message")
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if isinstance(reasoning, str) and reasoning.strip() and "<think>" not in str(content):
        if isinstance(content, str) and content.strip():
            return f"<think>{reasoning}</think>\n{content}"
        return f"<think>{reasoning}"
    if not isinstance(content, str) or not content.strip():
        raise ChatEndpointError("Chat endpoint returned empty message content")
    return content


def _code_fingerprint(code: str, tuning_specs: list[dict[str, Any]]) -> str:
    # Whitespace inside literals, macro continuations and // comments is semantic.
    mat = json.dumps({"code": code, "tuning": tuning_specs}, separators=(",", ":"))
    return hashlib.sha256(mat.encode("utf-8")).hexdigest()


def run_lazy_best_of_k_cpu_optimization(
    source_path: str | Path,
    *,
    function_name: str,
    model: str,
    api_base: str,
    api_key: str = "local",
    target_cpus: list[str] | None = None,
    working_set_kb: float | None = None,
    family: str = "",
    baseline_standalone_file: str | Path | None = None,
    diff_abi: str = "byte_transform",
    output_capacity: int | None = None,
    project_root: str | Path | None = None,
    test_cmd: str | None = None,
    build_cmd: str | None = None,
    baseline_bench_cmd: str | None = None,
    candidate_bench_cmd: str | None = None,
    fixed_work: bool = False,
    abba_rounds: int = 6,
    check_unaligned: bool = True,
    robust: bool = False,
    k: int = 4,
    turns: int = 2,
    mode: str = "best-of-k",
    concurrency: int = 4,
    max_tokens: int = 8192,
    reasoning_budget_tokens: int | None = None,
    apply_winner: bool = False,
    emit_xray_trace: str | Path | None = None,
    trace_split: str = "unspecified_quarantine",
    chat_fn: Callable[..., str] | None = None,
    eval_fn: Callable[..., AutotuneSweepReport] | None = None,
) -> dict[str, Any]:
    """Execute Two-Stage Lazy Best-of-k + Counterexample/PMU Repair optimization on Rust/C/C++ code."""
    if mode not in ("best-of-k", "lazy-pass"):
        raise ValueError("mode must be 'best-of-k' or 'lazy-pass'")
    if type(turns) is not int or not (1 <= turns <= 4):
        raise ValueError("turns must be an integer in 1..4")
    if abba_rounds < 5:
        raise ValueError("abba_rounds must be >= 5 for hardware/A-A acceptance")
    if not baseline_standalone_file and not all((project_root, test_cmd, build_cmd, baseline_bench_cmd, candidate_bench_cmd, fixed_work)):
        raise ValueError(
            "Provide --baseline-file or configure --project-root, --build-cmd, --test-cmd, "
            "--base-bench, --cand-bench, and --fixed-work"
        )

    cpus = [resolve_cpu_profile(c).cpu_id for c in (target_cpus or ["local"])]
    src = Path(source_path).resolve()
    chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
    chunk = extract_optimization_chunk(chunk_root, function_name, cpu=cpus[0])
    if apply_winner or not baseline_standalone_file:
        require_spliceable_chunk(chunk)
    original_bytes = Path(chunk.file_path).read_bytes()
    baseline_chunk_code = chunk.assembled_prompt_chunk

    eff_chat = chat_fn or query_chat_completion
    eff_eval = eval_fn or evaluate_and_sweep_llm_response
    temps = default_temperature_ladder(k)

    turn1_prompt = build_llm_optimization_prompt(
        source_path, function_name, target_cpus=cpus, family=family, working_set_kb=working_set_kb
    )
    sys_msg = {
        "role": "system",
        "content": "You are an expert systems performance engineer who checks algorithms, repeated work, SIMD, and cache access order before microarchitecture.",
    }

    turns_log: list[dict[str, Any]] = []
    best_report: AutotuneSweepReport | None = None
    best_speedup = 0.0
    best_score = 0.0
    evaluation = dict(
        source_path=source_path,
        function_name=function_name,
        target_cpus=cpus,
        family=family,
        working_set_kb=working_set_kb,
        baseline_standalone_file=baseline_standalone_file,
        diff_abi=diff_abi,
        output_capacity=output_capacity,
        project_root=project_root,
        test_cmd=test_cmd,
        build_cmd=build_cmd,
        baseline_bench_cmd=baseline_bench_cmd,
        candidate_bench_cmd=candidate_bench_cmd,
        abba_rounds=abba_rounds,
        fixed_work=fixed_work,
        expected_source=(Path(chunk.file_path).resolve(), original_bytes),
        check_unaligned=check_unaligned,
    )
    if robust:
        evaluation["conservative"] = True
    repair_seed: dict[str, Any] | None = None
    llm_calls = 0

    for turn_idx in range(1, turns + 1):
        if turn_idx == 1:
            turn_temps = temps
            base_messages = [sys_msg, {"role": "user", "content": turn1_prompt}]
        else:
            if repair_seed is None:
                break
            turn_temps = temps[: min(len(temps), 2)]
            base_messages = [
                sys_msg,
                {"role": "user", "content": turn1_prompt},
                {"role": "assistant", "content": repair_seed["raw_reply"]},
                {
                    "role": "user",
                    "content": repair_seed["turn2_prompt"] + "\n\nProduce an improved replacement block and optional `tuning` array addressing the forensics above.",
                },
            ]

        batch_indices = list(enumerate(turn_temps))
        if mode == "best-of-k" and len(batch_indices) > 1 and concurrency > 1:
            with ThreadPoolExecutor(max_workers=min(concurrency, len(batch_indices))) as pool:
                sampled = list(pool.map(
                    lambda it: _safe_sample(eff_chat, base_messages, model=model, api_base=api_base, api_key=api_key,
                                            temp=it[1], max_tokens=max_tokens, reasoning_budget_tokens=reasoning_budget_tokens,
                                            seed=(1000 * turn_idx + it[0]) if it[1] > 0 else None),
                    batch_indices,
                ))
        else:
            sampled = []

        seen_fps: set[str] = set()
        rollout_rows: list[dict[str, Any]] = []
        turn_candidates: list[dict[str, Any]] = []

        for pos, (r_i, temp) in enumerate(batch_indices):
            reply_txt, err_s = sampled[pos] if sampled else _safe_sample(
                eff_chat, base_messages, model=model, api_base=api_base, api_key=api_key,
                temp=temp, max_tokens=max_tokens, reasoning_budget_tokens=reasoning_budget_tokens,
                seed=(1000 * turn_idx + r_i) if temp > 0 else None,
            )
            llm_calls += 1
            row: dict[str, Any] = {"rollout": r_i, "temperature": temp}
            if err_s or not reply_txt:
                row["status"] = "endpoint_error"
                row["error"] = err_s or "empty_response"
                rollout_rows.append(row)
                continue

            parsed = parse_llm_optimization_response(reply_txt, default_lang=chunk.language)
            if not parsed.ok:
                row["status"] = "parse_failed"
                row["error"] = parsed.error
                rollout_rows.append(row)
                continue

            fp = _code_fingerprint(parsed.code, parsed.tuning_specs)
            if fp in seen_fps:
                row["status"] = "duplicate_source_skipped"
                rollout_rows.append(row)
                continue
            seen_fps.add(fp)

            rep = eff_eval(reply_txt, **evaluation)
            accepted = accepts_autotune_winner(rep.abba_result, parity_passed=rep.parity_passed)
            cyc_sp = float(rep.abba_result.cycle_reduction_ratio) if (rep.abba_result and rep.abba_result.cycle_reduction_ratio) else 0.0
            wall_sp = float(rep.abba_result.wall_speedup) if (rep.abba_result and rep.abba_result.wall_speedup) else 0.0
            eff_sp = cyc_sp if cyc_sp > 0 else wall_sp

            score = eff_sp
            if robust:
                score = conservative_score(rep.abba_result) if accepted else 0.0
                accepted = accepted and rep.ok and bool(rep.winning_code) and score > 1
                row["min_paired_lower_bound"] = score or None
                row["screen"] = rep.screen

            row.update({
                "status": "accepted" if accepted else ("parity_passed_unaccepted" if rep.parity_passed else "rejected"),
                "compiling_variants": rep.compiling_variants_count,
                "parsed_variants": rep.parsed_variants_count,
                "parity_passed": rep.parity_passed,
                "winning_label": rep.winning_label,
                "cycle_speedup_x": round(cyc_sp, 4) if cyc_sp else None,
                "wall_speedup_x": round(wall_sp, 4) if wall_sp else None,
            })
            rollout_rows.append(row)
            turn_candidates.append({
                "raw_reply": reply_txt,
                "report": rep,
                "accepted": accepted,
                "eff_sp": eff_sp,
            })

            if accepted and score > best_score:
                best_score = score
                best_report = rep
                best_speedup = eff_sp
                if mode == "lazy-pass":
                    break

        turns_log.append({"turn": turn_idx, "rollouts": rollout_rows})
        if best_report is not None:
            break

        if turn_candidates:
            def _seed_rank(item: dict[str, Any]) -> tuple[int, int, float]:
                rp: AutotuneSweepReport = item["report"]
                return (1 if rp.parity_passed else 0, rp.compiling_variants_count, float(item["eff_sp"]))

            chosen = max(turn_candidates, key=_seed_rank)
            repair_seed = {
                "raw_reply": chosen["raw_reply"],
                "turn2_prompt": chosen["report"].turn2_prompt,
            }

    confirmation = None
    if robust and best_report is not None:
        best_report, confirmation = confirm_autotune_winner(best_report, eff_eval, evaluation, chunk.language)
        if best_report:
            best_speedup = best_report.abba_result.cycle_reduction_ratio

    applied_to: str | None = None
    if apply_winner and best_report is not None and best_report.winning_code:
        replacement = splice_candidate_into_file_text(
            original_bytes.decode("utf-8"), chunk.start_line, chunk.end_line, best_report.winning_code
        ).encode("utf-8")
        apply_source_replacement(
            chunk.file_path,
            expected_original=original_bytes,
            replacement=replacement,
            expected_files=best_report.application_snapshot,
        )
        applied_to = chunk.file_path

    vault_receipt = None
    if emit_xray_trace and best_report is not None and best_report.winning_code:
        vault_receipt = append_ir_vault_record(
            emit_xray_trace,
            domain="cpu",
            task_id=f"{Path(chunk.file_path).stem}::{chunk.target_function}",
            baseline_code=baseline_chunk_code,
            winner_code=best_report.winning_code,
            speedup_x=best_speedup,
            parity_passed=True,
            bit_exact=True,
            contended=False,
            split=trace_split,
            hardware_id=measurement_cpu_id(),
            source_path=str(chunk.file_path),
            function_name=chunk.target_function,
            forensics={"winning_label": confirmation["selected_label"] if confirmation else best_report.winning_label,
                       "cpus": cpus, **({"confirmation": confirmation} if confirmation else {})},
            repair_trajectory=[{"turns_executed": len(turns_log)}],
            metadata={"model": model, "k": k, "mode": mode, "llm_calls": llm_calls},
        )

    return {
        "ok": best_report is not None,
        **({"confirmation": confirmation, "selection": "min_paired_lower_bound"} if robust else {}),
        "model": model,
        "source": str(source_path),
        "function": function_name,
        "mode": mode,
        "k": k,
        "turns_executed": len(turns_log),
        "llm_calls": llm_calls,
        "best_speedup_x": round(best_speedup, 4) if best_report else None,
        "best_winner": best_report.to_dict() if best_report else None,
        "applied_to_file": applied_to,
        "ir_vault": vault_receipt,
        "turns": turns_log,
    }


def _safe_sample(chat_fn: Callable[..., str], messages: list[dict[str, str]], **kwargs: Any) -> tuple[str | None, str | None]:
    try:
        return chat_fn(
            messages,
            model=kwargs["model"],
            api_base=kwargs["api_base"],
            api_key=kwargs["api_key"],
            temperature=kwargs["temp"],
            max_tokens=kwargs["max_tokens"],
            reasoning_budget_tokens=kwargs["reasoning_budget_tokens"],
            seed=kwargs["seed"],
        ), None
    except Exception as exc:
        return None, str(exc)
