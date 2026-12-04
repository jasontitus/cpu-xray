"""LLM Prompt Builder, Response Parser, `const`/`#define` Specialization Sweeper & Crate Splicer (`autotuner.py`).

Implements the CPU counterpart to `metal-xray`'s `arm2_xray_autotune` closed loop:
  1. `build_llm_optimization_prompt(...)`:
       Generates a complete Turn-1 prompt combining `cpu-xray` guardrails, multi-CPU forensics,
       the extracted self-contained code chunk, and the structured output contract
       (one ```rust / ```c code block + one ```tuning [...] ``` JSON specialization array).
  2. `parse_llm_optimization_response(...)`:
       Strips `<think>...</think>` blocks and extracts `(code, tuning_specs, rationale)`.
  3. `apply_const_overrides(...)`:
       Applies compile-time constant tuples (`{"XRAY_TILE": 64, "XRAY_UNROLL": 4}`) to Rust `const`
       declarations or C/C++ `#define` guards.
  4. `evaluate_and_sweep_llm_response(...)`:
       - Gate A (Zero-Oracle Static Compile & Cost Ranking): Compiles default + all `tuning` variants
         via `rustc`/`clang` + LLVM-IR + `llvm-mca`, filters out uncompilable specializations, and
         ranks passing variants across each target CPU (`m2_max`, `intel_kabylake`, etc.).
       - Gate B (Verification & Live ABBA Hardware-Counter Sweep): Runs either `run_differential_micro_fuzz`
         (for standalone kernels) OR splices top variants into a guarded copy/checkout to run `--test-cmd`,
         `--build-cmd`, and palindromic `run_abba_comparison`, then emits a ready-to-send `turn2_prompt`!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Any

from .cost_model import (
    CPUCostEstimate,
    evaluate_cpu_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from .cpu_profiles import resolve_cpu_profile
from .c_context import CPreprocessingError
from .diff_tester import DiffTestVerdict, run_differential_micro_fuzz
from .hotspot import ExtractedChunk, extract_optimization_chunk
from .ir_asm_analyzer import analyze_source_function
from .profiler import ABBAResult, accepts_optimization, run_abba_comparison

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_TUNING_BLOCK_RE = re.compile(r"```tuning\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?P<lang>rust|rs|c|cpp|c\+\+|cxx)?\s*\n(?P<code>.*?)```", flags=re.DOTALL | re.IGNORECASE)


def build_autotune_contract_footer(lang: str = "rust") -> str:
    """Structured output contract instructing an LLM how to emit code + parameter specializations."""
    if lang.lower() in ("rust", "rs"):
        return (
            "=== CPU X-RAY OUTPUT CONTRACT (REQUIRED FORMAT) ===\n"
            "1. Expose 1-3 compile-time tuning constants at the top of your snippet, e.g.:\n"
            "```rust\n"
            "const XRAY_TILE: usize = 64;\n"
            "const XRAY_STEP: usize = 4;\n"
            "```\n"
            "2. Output ONE complete ```rust ... ``` code block containing the drop-in replacement for the target function "
            "(preserving its exact signature and visibility, plus any private helper functions/consts it needs).\n"
            "3. Immediately after the code block, output ONE ```tuning ... ``` JSON array with 2-4 candidate constant "
            "specializations spanning cache/tile/unroll tradeoffs (every entry MUST preserve identical outputs):\n"
            "```tuning\n"
            "[\n"
            "  {\"label\": \"compact_l1\", \"defines\": {\"XRAY_TILE\": 32, \"XRAY_STEP\": 2}},\n"
            "  {\"label\": \"balanced\", \"defines\": {\"XRAY_TILE\": 64, \"XRAY_STEP\": 4}},\n"
            "  {\"label\": \"wide_unroll\", \"defines\": {\"XRAY_TILE\": 128, \"XRAY_STEP\": 8}}\n"
            "]\n"
            "```"
        )
    return (
        "=== CPU X-RAY OUTPUT CONTRACT (REQUIRED FORMAT) ===\n"
        "1. Expose 1-3 `#ifndef` tuning macros at the top of your snippet, e.g.:\n"
        "```c\n"
        "#ifndef XRAY_TILE\n"
        "#define XRAY_TILE 64\n"
        "#endif\n"
        "```\n"
        "2. Output ONE complete ```c ... ``` code block containing the drop-in replacement function.\n"
        "3. Immediately after the code block, output ONE ```tuning ... ``` JSON array with 2-4 candidate specializations:\n"
        "```tuning\n"
        "[\n"
        "  {\"label\": \"tile32\", \"defines\": {\"XRAY_TILE\": 32}},\n"
        "  {\"label\": \"tile64\", \"defines\": {\"XRAY_TILE\": 64}},\n"
        "  {\"label\": \"tile128\", \"defines\": {\"XRAY_TILE\": 128}}\n"
        "]\n"
        "```"
    )


def require_spliceable_chunk(chunk: ExtractedChunk) -> None:
    """Reject source rewriting unless C preprocessing verified the raw span."""
    if chunk.language in ("c", "cpp") and not chunk.preprocessing_provenance.get("spliceable", False):
        reason = chunk.preprocessing_provenance.get("splice_reason", "original source span is unverified")
        raise CPreprocessingError(f"Cannot safely replace C/C++ source: {reason}")


def build_llm_optimization_prompt(
    source_path: str | Path,
    function_name: str,
    *,
    target_cpus: list[str] | None = None,
    working_set_kb: float | None = None,
    family: str = "",
    include_full_dossier: bool = True,
) -> str:
    """Build the complete Turn-1 prompt sent to an LLM to optimize `function_name`."""
    cpus = target_cpus or ["local"]
    src = Path(source_path).resolve()
    chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
    chunk = extract_optimization_chunk(chunk_root, function_name, cpu=cpus[0])
    ws_kb = working_set_kb
    if ws_kb is None:
        ws_kb = (sum(chunk.table_footprints.values()) / 1024.0) if chunk.table_footprints else 32.0

    guardrails = render_turn1_guardrails(
        cpus[0],
        lang=chunk.language,
        forbid_unsafe=chunk.forbid_unsafe,
        working_set_kb=ws_kb,
        family=family,
        enable_specializations=True,
    )
    if include_full_dossier:
        dossier = render_synthesis_dossier(
            src,
            chunk.target_function,
            cpus,
            working_set_kb=ws_kb,
            family=family,
            include_extracted_chunk=True,
        )
        body = f"{guardrails}\n\n{dossier}"
    else:
        body = f"{guardrails}\n\n{chunk.assembled_prompt_chunk}"

    return f"{body}\n\n{build_autotune_contract_footer(chunk.language)}\n"


@dataclass
class ParsedLLMResponse:
    ok: bool
    code: str
    language: str
    tuning_specs: list[dict[str, Any]] = field(default_factory=list)
    rationale: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_llm_optimization_response(raw_text: str, *, default_lang: str = "rust") -> ParsedLLMResponse:
    """Extract candidate code block and optional ```tuning [...] ``` JSON array from an LLM reply."""
    cleaned = _THINK_RE.sub("", raw_text or "").strip()
    tuning_specs: list[dict[str, Any]] = []

    tm = _TUNING_BLOCK_RE.search(cleaned)
    if tm:
        raw_json = tm.group(1).strip()
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed):
                    if isinstance(item, dict):
                        defs = item.get("defines") if isinstance(item.get("defines"), dict) else {
                            k: v for k, v in item.items() if k != "label" and isinstance(v, (int, float, bool))
                        }
                        if defs:
                            lbl = str(item.get("label") or f"spec_{idx}")
                            tuning_specs.append({"label": lbl, "defines": defs})
        except Exception:
            pass
        cleaned_no_tuning = _TUNING_BLOCK_RE.sub("", cleaned).strip()
    else:
        cleaned_no_tuning = cleaned

    blocks = list(_CODE_BLOCK_RE.finditer(cleaned_no_tuning))
    if not blocks:
        return ParsedLLMResponse(
            ok=False,
            code="",
            language=default_lang,
            tuning_specs=tuning_specs,
            error="No fenced code block found in LLM response.",
        )

    # Choose the longest code block (in case the model wrote a tiny 2-line example before the main implementation)
    best_b = max(blocks, key=lambda m: len(m.group("code")))
    lang = (best_b.group("lang") or default_lang).lower()
    if lang == "rs":
        lang = "rust"
    elif lang in ("c++", "cxx"):
        lang = "cpp"
    code = best_b.group("code").strip() + "\n"
    rationale = (cleaned_no_tuning[: best_b.start()] + "\n" + cleaned_no_tuning[best_b.end() :]).strip()

    return ParsedLLMResponse(
        ok=True,
        code=code,
        language=lang,
        tuning_specs=tuning_specs,
        rationale=rationale[:800],
    )


def apply_const_overrides(code: str, defines: dict[str, Any], *, lang: str = "rust") -> str:
    """Substitute compile-time constants (`const K: ty = V;` in Rust, `#define K V` in C/C++)."""
    if not defines:
        return code

    if lang in ("rust", "rs"):
        out = code
        missing: list[str] = []
        for k, v in defines.items():
            if not re.match(r"^[A-Za-z_]\w*$", str(k)):
                continue
            if isinstance(v, bool):
                val_s = "true" if v else "false"
                default_ty = "bool"
            elif isinstance(v, int):
                val_s = str(v)
                default_ty = "usize"
            elif isinstance(v, float):
                val_s = repr(v)
                default_ty = "f64"
            else:
                continue

            pat = re.compile(
                rf"^([ \t]*(?:pub(?:\([^)]*\))?\s+)?const\s+{re.escape(str(k))}\s*:\s*[^=]+=\s*)([^;]+)(;)",
                flags=re.MULTILINE,
            )
            if pat.search(out):
                out = pat.sub(rf"\g<1>{val_s}\g<3>", out)
            else:
                missing.append(f"const {k}: {default_ty} = {val_s};")
        if missing:
            out = "\n".join(missing) + "\n" + out
        return out

    # C / C++: insert `#define K V` right after `#include` lines
    prefix: list[str] = []
    for k, v in defines.items():
        if re.match(r"^[A-Za-z_]\w*$", str(k)) and isinstance(v, (int, float, bool)):
            val_s = ("1" if v else "0") if isinstance(v, bool) else str(v)
            prefix.append(f"#undef {k}\n#define {k} {val_s}")
    if not prefix:
        return code
    lines = code.splitlines()
    ins_at = 0
    for idx, ln in enumerate(lines):
        if ln.strip().startswith("#include"):
            ins_at = idx + 1
    return "\n".join(lines[:ins_at] + prefix + lines[ins_at:]) + "\n"


def splice_candidate_into_file_text(
    original_file_text: str,
    start_line: int,
    end_line: int,
    replacement_code: str,
) -> str:
    """Replace 1-indexed inclusive `start_line..end_line` in `original_file_text` with `replacement_code`."""
    lines = original_file_text.splitlines()
    s_idx = max(0, start_line - 1)
    e_idx = min(len(lines), end_line)
    rep_lines = replacement_code.rstrip("\n").splitlines()
    merged = lines[:s_idx] + rep_lines + lines[e_idx:]
    return "\n".join(merged) + "\n"


@dataclass
class VariantEvaluation:
    label: str
    defines: dict[str, Any]
    compiled: bool
    compile_error: str | None = None
    per_cpu_cost: dict[str, dict[str, Any]] = field(default_factory=dict)
    parity_passed: bool | None = None
    bug_category: str | None = None
    abba_speedup: float | None = None
    abba_cycle_ratio: float | None = None
    abba_verdict: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AutotuneSweepReport:
    ok: bool
    function_name: str
    parsed_variants_count: int
    compiling_variants_count: int
    static_best_by_cpu: dict[str, str] = field(default_factory=dict)
    winning_label: str | None = None
    winning_code: str = ""
    parity_passed: bool = False
    abba_result: ABBAResult | None = None
    diff_verdict: DiffTestVerdict | None = None
    variants: list[VariantEvaluation] = field(default_factory=list)
    turn2_prompt: str = ""
    rust_cfg_dispatch_snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rank_key_for_cost(est: CPUCostEstimate) -> tuple[float, int, int]:
    sp = est.static_profile
    bounds_pen = sp.loop_bounds_check_edges if sp else 0
    neg_simd = -(sp.max_simd_bits if sp else 0)
    return (est.est_cycles_per_iter + bounds_pen * 0.5, bounds_pen, neg_simd)


def _render_rust_cfg_dispatch(best_by_cpu: dict[str, VariantEvaluation]) -> str:
    """Suggest constants only for analyzed ISAs with an unambiguous static choice."""
    by_isa: dict[str, list[VariantEvaluation]] = {}
    for cid, variant in best_by_cpu.items():
        by_isa.setdefault(resolve_cpu_profile(cid).isa, []).append(variant)
    lines: list[str] = []
    for isa, variants in sorted(by_isa.items()):
        defines = variants[0].defines
        if any(v.defines != defines for v in variants[1:]):
            continue
        for key, value in defines.items():
            if type(value) is int and value >= 0:
                lines.append(f'#[cfg(target_arch = "{isa}")]\nconst {key}: usize = {value};')
    return "\n".join(lines)


def evaluate_and_sweep_llm_response(
    raw_llm_response: str,
    *,
    source_path: str | Path,
    function_name: str,
    target_cpus: list[str] | None = None,
    working_set_kb: float | None = None,
    family: str = "",
    # Standalone diff-test mode:
    baseline_standalone_file: str | Path | None = None,
    diff_abi: str = "byte_transform",
    # Whole-project splice + test + ABBA mode:
    project_root: str | Path | None = None,
    test_cmd: str | None = None,
    build_cmd: str | None = None,
    baseline_bench_cmd: str | None = None,
    candidate_bench_cmd: str | None = None,
    abba_rounds: int = 2,
    max_live_sweep_variants: int = 3,
    fixed_work: bool = False,
) -> AutotuneSweepReport:
    """Parse an LLM response, statically compile-gate & rank all `tuning` variants, verify parity, and ABBA-time."""
    cpus = target_cpus or ["local"]
    primary_cpu = cpus[0]
    src = Path(source_path).resolve()

    chunk: ExtractedChunk | None = None
    try:
        chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
        chunk = extract_optimization_chunk(chunk_root, function_name, cpu=primary_cpu)
    except CPreprocessingError:
        raise
    except Exception:
        chunk = None
    if chunk is not None and not baseline_standalone_file:
        require_spliceable_chunk(chunk)

    lang = chunk.language if chunk else ("rust" if src.suffix == ".rs" else "c")
    forbid_unsafe = chunk.forbid_unsafe if chunk else False
    ws_kb = working_set_kb
    if ws_kb is None:
        ws_kb = (sum(chunk.table_footprints.values()) / 1024.0) if (chunk and chunk.table_footprints) else 32.0

    parsed = parse_llm_optimization_response(raw_llm_response, default_lang=lang)
    if not parsed.ok:
        t2 = f"=== CPU X-RAY FORMAT ERROR ===\n{parsed.error}\n{build_autotune_contract_footer(lang)}"
        return AutotuneSweepReport(
            ok=False,
            function_name=function_name,
            parsed_variants_count=0,
            compiling_variants_count=0,
            turn2_prompt=t2,
        )

    # Assemble candidate variant list: default + all `tuning` entries (deduplicated)
    raw_variants: list[tuple[str, dict[str, Any], str]] = [("default", {}, parsed.code)]
    seen_code: set[str] = {parsed.code.strip()}
    seen_labels = {"default"}
    for spec in parsed.tuning_specs:
        v_code = apply_const_overrides(parsed.code, spec["defines"], lang=lang)
        if v_code.strip() not in seen_code:
            seen_code.add(v_code.strip())
            label = spec["label"]
            suffix = 2
            while label in seen_labels:
                label = f"{spec['label']}_{suffix}"
                suffix += 1
            seen_labels.add(label)
            raw_variants.append((label, spec["defines"], v_code))

    target_fn = chunk.target_function if chunk else function_name
    evals: list[VariantEvaluation] = []
    variant_codes: dict[str, str] = {}

    # -----------------------------------------------------------------------
    # Gate A: Static Compile-Gate & Multi-CPU Cost Ranking (Zero Test Oracle)
    # -----------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        # Copy crate source directory if splicing into a multi-file crate, else write single file
        if chunk and Path(chunk.file_path).parent.is_dir() and not baseline_standalone_file:
            src_dir_orig = Path(chunk.file_path).parent
            work_src_dir = td / "crate_src"
            shutil.copytree(src_dir_orig, work_src_dir)
            rel_target = Path(chunk.file_path).relative_to(src_dir_orig)
            work_file = work_src_dir / rel_target
            orig_file_txt = Path(chunk.file_path).read_text(encoding="utf-8")
        else:
            ext = ".rs" if lang == "rust" else (".cpp" if lang == "cpp" else ".c")
            work_file = td / f"candidate{ext}"
            orig_file_txt = ""

        for lbl, defs, v_code in raw_variants:
            variant_codes[lbl] = v_code
            if forbid_unsafe and lang == "rust" and re.search(r"\bunsafe\b", v_code):
                evals.append(
                    VariantEvaluation(
                        label=lbl,
                        defines=defs,
                        compiled=False,
                        compile_error="Rejected: `unsafe` keyword used inside `#![forbid(unsafe_code)]` crate.",
                    )
                )
                continue

            if orig_file_txt and chunk:
                spliced = splice_candidate_into_file_text(orig_file_txt, chunk.start_line, chunk.end_line, v_code)
                work_file.write_text(spliced, encoding="utf-8")
            else:
                work_file.write_text(v_code, encoding="utf-8")

            per_cpu: dict[str, dict[str, Any]] = {}
            compiled = False
            errors: list[str] = []
            for cid in cpus:
                cpu_id = resolve_cpu_profile(cid).cpu_id
                try:
                    sprof = analyze_source_function(work_file, target_fn, cpu=cid)
                    if sprof.available and chunk and chunk.outer_entry_symbol and sprof.num_loops == 0:
                        alt = analyze_source_function(work_file, chunk.outer_entry_symbol, cpu=cid)
                        if alt.available and alt.num_loops > sprof.num_loops:
                            alt.function_name = target_fn
                            sprof = alt
                    compiled = compiled or sprof.available
                    est = evaluate_cpu_cost(sprof, cid, working_set_kb=ws_kb, forbid_unsafe=forbid_unsafe, family=family)
                    eligible = (est.ranking_eligible and est.est_cycles_per_iter is not None
                                and math.isfinite(est.est_cycles_per_iter) and est.est_cycles_per_iter > 0)
                    per_cpu[cpu_id] = {
                        "available": sprof.available,
                        "unavailable_reason": sprof.unavailable_reason,
                        "ranking_eligible": eligible,
                        "est_cycles_per_iter": est.est_cycles_per_iter,
                        "primary_regime": est.primary_regime,
                        "cache_tier": est.cache_residency_tier,
                        "max_simd_bits": sprof.max_simd_bits,
                        "bounds_panics": sprof.loop_bounds_check_edges,
                    }
                    if eligible:
                        per_cpu[cpu_id]["rank_key"] = _rank_key_for_cost(est)
                    if not sprof.available:
                        errors.append(f"{cpu_id}: {sprof.unavailable_reason}")
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"{cpu_id}: {exc}")
                    per_cpu[cpu_id] = {"available": False, "ranking_eligible": False, "unavailable_reason": str(exc)}
            evals.append(VariantEvaluation(label=lbl, defines=defs, compiled=compiled,
                                           compile_error="; ".join(errors)[-400:] or None, per_cpu_cost=per_cpu))

    compiling = [ev for ev in evals if ev.compiled]
    if not compiling:
        first_err = evals[0].compile_error if evals else "All variants failed compilation."
        t2 = (
            f"=== CPU X-RAY TURN-2 COMPILE FAILURE (`{target_fn}`) ===\n"
            f"All {len(evals)} candidate variant(s) failed compilation:\n{first_err}\n"
            "Fix the compile error while preserving exact function types, imports, and `#![forbid(unsafe_code)]` rules."
        )
        return AutotuneSweepReport(
            ok=True,
            function_name=target_fn,
            parsed_variants_count=len(evals),
            compiling_variants_count=0,
            variants=evals,
            turn2_prompt=t2,
        )

    # Determine analytical static winner per target CPU
    primary_cid = resolve_cpu_profile(primary_cpu).cpu_id
    static_best_by_cpu: dict[str, str] = {}
    best_eval_by_cpu: dict[str, VariantEvaluation] = {}
    for cid in {resolve_cpu_profile(c).cpu_id for c in cpus}:
        ranked_c = sorted(
            (ev for ev in compiling if ev.per_cpu_cost[cid]["ranking_eligible"]),
            key=lambda ev: ev.per_cpu_cost[cid]["rank_key"],
        )
        if ranked_c:
            static_best_by_cpu[cid] = ranked_c[0].label
            best_eval_by_cpu[cid] = ranked_c[0]

    # Unrankable compiled candidates may still be correctness-tested and measured;
    # unavailable costs must never masquerade as zero-cost static winners.
    ordered_compiling = sorted(
        compiling, key=lambda ev: ev.per_cpu_cost[primary_cid].get("rank_key", (math.inf, 0, 0))
    )
    diffs: dict[str, DiffTestVerdict] = {}
    measurements: dict[str, ABBAResult] = {}

    def record(ev: VariantEvaluation, diff: DiffTestVerdict, abba: ABBAResult | None = None) -> None:
        ev.parity_passed = diff.ok and diff.parity_passed
        ev.bug_category = diff.bug_category
        diffs[ev.label] = diff
        if abba is not None:
            measurements[ev.label] = abba
            ev.abba_speedup = abba.wall_speedup
            ev.abba_cycle_ratio = abba.cycle_reduction_ratio
            ev.abba_verdict = abba.verdict

    if baseline_standalone_file is not None:
        base_f = Path(baseline_standalone_file).resolve()
        with tempfile.TemporaryDirectory() as tmpd:
            for index, ev in enumerate(ordered_compiling[:max_live_sweep_variants]):
                cand_f = Path(tmpd) / f"candidate_{index}{base_f.suffix}"
                cand_f.write_text(variant_codes[ev.label], encoding="utf-8")
                diff = run_differential_micro_fuzz(
                    base_f, cand_f, function_name=target_fn, abi=diff_abi,
                    run_abba_on_pass=True, abba_rounds=abba_rounds,
                )
                record(ev, diff, diff.abba_result)
    elif chunk is not None and (test_cmd or (build_cmd and baseline_bench_cmd and candidate_bench_cmd)):
        proj_dir = Path(project_root).resolve() if project_root else Path(chunk.file_path).parent
        target_file = Path(chunk.file_path)
        backup_txt = target_file.read_text(encoding="utf-8")
        try:
            for ev in ordered_compiling[:max_live_sweep_variants]:
                target_file.write_text(
                    splice_candidate_into_file_text(backup_txt, chunk.start_line, chunk.end_line, variant_codes[ev.label]),
                    encoding="utf-8",
                )
                parity = False
                failed = False
                for command, category, timeout in ((test_cmd, "PROJECT_TEST_FAILED", 120),
                                                   (build_cmd, "BUILD_FAILED", 180)):
                    if not command:
                        continue
                    try:
                        proc = subprocess.run(shlex.split(command), cwd=str(proj_dir), capture_output=True,
                                              text=True, timeout=timeout)
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        record(ev, DiffTestVerdict(ok=False, parity_passed=False, bug_category=category,
                                                  diagnostic_summary=str(exc)[-400:]))
                        failed = True
                        break
                    if proc.returncode != 0:
                        record(ev, DiffTestVerdict(ok=False, parity_passed=False, bug_category=category,
                                                  diagnostic_summary=(proc.stdout + "\n" + proc.stderr).strip()[-400:]))
                        failed = True
                        break
                    if category == "PROJECT_TEST_FAILED":
                        parity = True
                if failed:
                    continue
                abba = None
                if build_cmd and baseline_bench_cmd and candidate_bench_cmd:
                    abba = run_abba_comparison(
                        shlex.split(baseline_bench_cmd), shlex.split(candidate_bench_cmd),
                        rounds=abba_rounds, cwd=proj_dir, baseline_label="baseline",
                        candidate_label=ev.label, fixed_work=fixed_work,
                    )
                record(ev, DiffTestVerdict(
                    ok=True, parity_passed=parity,
                    bug_category="NONE" if parity else "CORRECTNESS_UNVERIFIED",
                    diagnostic_summary=f"Project tests passed (`{test_cmd}`)." if parity else "No correctness test command was supplied.",
                ), abba)
        finally:
            target_file.write_text(backup_txt, encoding="utf-8")

    # Filter acceptance BEFORE maximizing speed; a noisy apparent winner cannot
    # displace a slower candidate with valid evidence.
    accepted = [ev for ev in ordered_compiling
                if accepts_optimization(measurements.get(ev.label), parity_passed=ev.parity_passed is True)]
    chosen_winner = (max(accepted, key=lambda ev: measurements[ev.label].cycle_reduction_ratio)
                     if accepted else ordered_compiling[0])
    best_diff = diffs.get(chosen_winner.label)
    best_abba = measurements.get(chosen_winner.label)
    with tempfile.TemporaryDirectory() as tmpd:
        ext = ".rs" if lang == "rust" else (".cpp" if lang == "cpp" else ".c")
        if chunk and not baseline_standalone_file:
            original_path = Path(chunk.file_path)
            work_dir = Path(tmpd) / "source"
            shutil.copytree(original_path.parent, work_dir)
            wf = work_dir / original_path.name
            original = original_path.read_text(encoding="utf-8")
            winner_text = splice_candidate_into_file_text(original, chunk.start_line, chunk.end_line, variant_codes[chosen_winner.label])
        else:
            wf = Path(tmpd) / f"winner{ext}"
            winner_text = variant_codes[chosen_winner.label]
        wf.write_text(winner_text, encoding="utf-8")
        t2 = render_compact_turn2_digest(
            wf, target_fn, primary_cpu, working_set_kb=ws_kb,
            forbid_unsafe=forbid_unsafe, family=family, abba_result=best_abba, diff_verdict=best_diff,
        )

    cfg_snippet = _render_rust_cfg_dispatch(best_eval_by_cpu) if lang == "rust" else ""
    return AutotuneSweepReport(
        ok=True,
        function_name=target_fn,
        parsed_variants_count=len(evals),
        compiling_variants_count=len(compiling),
        static_best_by_cpu=static_best_by_cpu,
        winning_label=chosen_winner.label,
        winning_code=variant_codes[chosen_winner.label],
        parity_passed=chosen_winner.parity_passed is True,
        abba_result=best_abba,
        diff_verdict=best_diff,
        variants=evals,
        turn2_prompt=t2,
        rust_cfg_dispatch_snippet=cfg_snippet,
    )
