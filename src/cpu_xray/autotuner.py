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
       - Gate A: Collects optional synthetic static costs. With explicit project build/test commands,
         compilation in a disposable project copy is authoritative, not standalone rustc/clang.
       - Gate B: Verifies top candidates and compares ABBA evidence without writing candidate source
         into the original tree. Only fully accepted candidates expose winning code; rejected
         variants retain their own diagnostics for the next optimization turn.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
from typing import Any, Callable

from .cost_model import (
    CPUCostEstimate,
    evaluate_cpu_cost,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from .cpu_profiles import detect_local_cpu_id, resolve_cpu_profile
from .c_context import CPreprocessingError
from .diff_tester import DiffTestVerdict, run_differential_micro_fuzz
from .hotspot import ExtractedChunk, extract_optimization_chunk
from .ir_asm_analyzer import analyze_source_function
from .profiler import ABBAResult, _exec_runner as _run_project_command, accepts_autotune_winner, run_abba_comparison
from .project_copy import ProjectCopy, baseline_command
from .source_edit import source_digest, verify_source_snapshot

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", flags=re.DOTALL | re.IGNORECASE)
_TUNING_BLOCK_RE = re.compile(r"```tuning\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?P<lang>[A-Za-z][A-Za-z0-9_+.-]*)?\s*\n(?P<code>.*?)```", flags=re.DOTALL | re.IGNORECASE)
_AUTOTUNE_LANGUAGES = {"rust": "rust", "rs": "rust", "c": "c", "cpp": "cpp", "c++": "cpp", "cxx": "cpp"}


def _autotune_language(lang: str) -> str:
    normalized = _AUTOTUNE_LANGUAGES.get(lang.lower())
    if normalized is None:
        raise ValueError(
            f"Unsupported autotuning language `{lang}`: optimization prompts, candidate evaluation, "
            "and source replacement support only Rust and C/C++. Source-only analysis cannot be used for rewriting."
        )
    return normalized


def build_autotune_contract_footer(lang: str = "rust") -> str:
    """Structured output contract instructing an LLM how to emit code + parameter specializations."""
    lang = _autotune_language(lang)
    if lang == "rust":
        return (
            "=== CPU X-RAY OUTPUT CONTRACT (REQUIRED FORMAT) ===\n"
            "1. First rank opportunities to reduce algorithmic work, reuse results, improve layout or use SIMD. Optionally expose 1-3 compile-time tuning constants at the top of your snippet, e.g.:\n"
            "```rust\n"
            "const XRAY_TILE: usize = 64;\n"
            "const XRAY_STEP: usize = 4;\n"
            "```\n"
            "2. Output ONE complete ```rust ... ``` code block containing the drop-in replacement for the target function "
            "(preserving its exact signature and visibility, plus any private helper functions/consts it needs).\n"
            "3. Only when tuning constants are useful, follow the code with ONE ```tuning ... ``` JSON array with 2-4 candidate constant "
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
        "1. First rank opportunities to reduce algorithmic work, reuse results, improve layout or use SIMD. Optionally expose 1-3 `#ifndef` tuning macros at the top of your snippet, e.g.:\n"
        "```c\n"
        "#ifndef XRAY_TILE\n"
        "#define XRAY_TILE 64\n"
        "#endif\n"
        "```\n"
        "2. Output ONE complete ```c ... ``` code block containing the drop-in replacement function.\n"
        "3. Only when tuning constants are useful, follow the code with ONE ```tuning ... ``` JSON array with 2-4 candidate specializations:\n"
        "```tuning\n"
        "[\n"
        "  {\"label\": \"tile32\", \"defines\": {\"XRAY_TILE\": 32}},\n"
        "  {\"label\": \"tile64\", \"defines\": {\"XRAY_TILE\": 64}},\n"
        "  {\"label\": \"tile128\", \"defines\": {\"XRAY_TILE\": 128}}\n"
        "]\n"
        "```"
    )


def require_spliceable_chunk(chunk: ExtractedChunk) -> None:
    """Reject read-only languages and C/C++ spans not verified by preprocessing."""
    lang = _autotune_language(chunk.language)
    if lang in ("c", "cpp") and not chunk.preprocessing_provenance.get("spliceable", False):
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
    _autotune_language(chunk.language)
    ws_kb = working_set_kb
    if ws_kb is None:
        ws_kb = (sum(chunk.table_footprints.values()) / 1024.0) if chunk.table_footprints else None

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
            function_name,
            cpus,
            working_set_kb=working_set_kb,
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
    try:
        default_lang = _autotune_language(default_lang)
    except ValueError as error:
        return ParsedLLMResponse(ok=False, code="", language=default_lang, error=str(error))
    raw_s = raw_text or ""
    if "<think>" in raw_s.lower() and "</think>" not in raw_s.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", raw_s).strip()
        if not cleaned:
            return ParsedLLMResponse(
                ok=False, code="", language=default_lang,
                error="Truncated <think> reasoning trace without closing </think>; increase max_tokens or set --reasoning-budget-tokens.",
            )
    else:
        cleaned = _THINK_RE.sub("", raw_s).strip()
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
            if not isinstance(parsed, list) or len(tuning_specs) != len(parsed):
                raise ValueError("expected an array of specializations with nonempty defines")
        except ValueError as exc:
            return ParsedLLMResponse(ok=False, code="", language=default_lang, error=f"Invalid tuning JSON: {exc}")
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

    def block_score(block):
        language = _AUTOTUNE_LANGUAGES.get((block["lang"] or default_lang).lower())
        return language == default_lang, language is not None, len(block["code"])

    best_b = max(blocks, key=block_score)
    lang = (best_b.group("lang") or default_lang).lower()
    try:
        lang = _autotune_language(lang)
    except ValueError as error:
        return ParsedLLMResponse(ok=False, code="", language=lang, error=str(error))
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
    lang = _autotune_language(lang)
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

    # Rewrite object macros in place. For absent macros, insert `#define K V` right after `#include` lines
    prefix: list[str] = []
    for k, v in defines.items():
        if re.match(r"^[A-Za-z_]\w*$", str(k)) and isinstance(v, (int, float, bool)):
            val_s = ("1" if v else "0") if isinstance(v, bool) else str(v)
            definition = re.compile(rf"^([ \t]*#[ \t]*define[ \t]+{re.escape(k)})[ \t]+[^\n]*$", re.MULTILINE)
            if definition.search(code):
                if any(m[0].rstrip().endswith("\\") for m in definition.finditer(code)):
                    raise ValueError(f"Cannot specialize multiline macro {k}")
                code = definition.sub(lambda m: f"{m[1]} {val_s}", code)
                continue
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
    """Replace a verified line span without rewriting unrelated bytes or EOF."""
    lines = original_file_text.splitlines(keepends=True)
    if not 1 <= start_line <= end_line <= len(lines):
        raise ValueError("Replacement source span is outside the original file")
    first = lines[start_line - 1]
    newline = "\r\n" if first.endswith("\r\n") else ("\r" if first.endswith("\r") else "\n")
    replacement = newline.join(replacement_code.rstrip("\r\n").splitlines())
    if lines[end_line - 1].endswith(("\r", "\n")) or end_line < len(lines):
        replacement += newline
    return "".join(lines[:start_line - 1]) + replacement + "".join(lines[end_line:])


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
    application_snapshot: dict[str, str] = field(default_factory=dict)
    compilation_provenance: dict[str, Any] | None = None
    screen: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not self.screen:
            out.pop("screen")
        return out


def _rank_key_for_cost(est: CPUCostEstimate) -> tuple[float, int, int]:
    sp = est.static_profile
    bounds_pen = sp.loop_bounds_check_edges if sp else 0
    neg_simd = -(sp.loop_max_simd_bits if sp else 0)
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


def counter_feedback(result: ABBAResult | None) -> dict[str, Any]:
    """Diagnostic for the next optimization turn, separate from winner acceptance."""
    if not (result and result.ok and result.fixed_work and result.pmu_ok and result.quiet_for_timing
            and result.residency_known and result.min_pcore_share is not None
            and 0.9 <= result.min_pcore_share <= 1):
        return {}
    ratio = result.instruction_ratio_cand_over_base
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0
               for v in (ratio, result.baseline_ipc, result.candidate_ipc, result.cycle_reduction_ratio)):
        return {}
    data = {"instruction_ratio_cand_over_base": ratio, "baseline_ipc": result.baseline_ipc,
            "candidate_ipc": result.candidate_ipc}
    if ratio < 0.95 and result.cycle_reduction_ratio <= 1 and result.candidate_ipc < result.baseline_ipc:
        data["next_experiment"] = ("Instruction count fell but IPC also fell. Check dependencies and memory "
                                   "access order, then test independent accumulators or a smaller working set.")
    elif ratio > 1.05 and result.cycle_reduction_ratio <= 1:
        data["next_experiment"] = ("The candidate retired more instructions. Check packing overhead, scalar "
                                   "tails and redundant passes before increasing the unroll factor.")
    return data


def conservative_score(result: ABBAResult) -> float:
    """Rank already accepted candidates by the weaker paired lower bound.

    This is a selection heuristic, not simultaneous coverage across the sweep.
    """
    bounds = []
    for metric in ("cycles", "wall"):
        interval = result.hardware_gate.get(metric)
        if not isinstance(interval, dict):
            return 0.0
        values = [interval.get(key) for key in ("lower", "ratio", "upper")]
        if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
            return 0.0
        lower, ratio, upper = values
        if not 1.0 < lower <= ratio <= upper:
            return 0.0
        bounds.append(lower)
    return min(bounds)


def measurement_cpu_id() -> str:
    """Static target order and profile overrides don't identify the benchmark host."""
    try:
        return detect_local_cpu_id()
    except ValueError:
        return "unknown"


def confirm_autotune_winner(
    screen: AutotuneSweepReport,
    evaluate: Callable[..., AutotuneSweepReport],
    evaluation: dict[str, Any],
    language: str = "",
) -> tuple[AutotuneSweepReport | None, dict[str, Any] | None]:
    """Rebuild one selected specialization with no tuning block or new search."""
    if not (screen.ok and screen.winning_code
            and accepts_autotune_winner(screen.abba_result, parity_passed=screen.parity_passed)
            and conservative_score(screen.abba_result) > 1):
        return None, None
    verify_source_snapshot(screen.application_snapshot)
    selected = screen.winning_code
    fresh = evaluate(f"```{language}\n{selected}```", **evaluation)
    verify_source_snapshot(screen.application_snapshot)
    same_inputs = (fresh.application_snapshot == screen.application_snapshot
                   and fresh.compilation_provenance == screen.compilation_provenance)
    passed = bool(fresh.ok and fresh.winning_code == selected and same_inputs
                  and accepts_autotune_winner(fresh.abba_result, parity_passed=fresh.parity_passed)
                  and conservative_score(fresh.abba_result) > 1)
    details = {
        "passed": passed,
        "selected_label": screen.winning_label,
        "selected_sha256": hashlib.sha256(selected.encode()).hexdigest(),
        "screen_cycle_speedup_x": screen.abba_result.cycle_reduction_ratio,
        "screen_min_paired_lower_bound": conservative_score(screen.abba_result),
        "same_code": fresh.winning_code == selected,
        "same_inputs": same_inputs,
        "parity_passed": fresh.parity_passed,
        "verdict": fresh.abba_result.verdict if fresh.abba_result else None,
        "hardware_gate": fresh.abba_result.hardware_gate if fresh.abba_result else None,
    }
    return (fresh if passed else None), details


def evaluate_and_sweep_llm_response(
    raw_llm_response: str,
    *,
    source_path: str | Path,
    function_name: str,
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
    abba_rounds: int = 6,
    max_live_sweep_variants: int = 3,
    fixed_work: bool = False,
    expected_source: tuple[Path, bytes] | None = None,
    provenance: str | Path | None = None,
    check_unaligned: bool = True,
    conservative: bool = False,
) -> AutotuneSweepReport:
    """Rank candidates, verify them in disposable copies, and emit accepted code only."""
    cpus = target_cpus or ["local"]
    primary_cpu = cpus[0]
    src = Path(source_path).resolve()
    chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
    chunk = extract_optimization_chunk(chunk_root, function_name, cpu=primary_cpu)
    lang = _autotune_language(chunk.language)
    if not baseline_standalone_file:
        require_spliceable_chunk(chunk)
    forbid_unsafe = chunk.forbid_unsafe
    ws_kb = working_set_kb
    if ws_kb is None:
        ws_kb = sum(chunk.table_footprints.values()) / 1024.0 if chunk.table_footprints else None
    parsed = parse_llm_optimization_response(raw_llm_response, default_lang=lang)
    if not parsed.ok:
        return AutotuneSweepReport(
            ok=False, function_name=function_name, parsed_variants_count=0, compiling_variants_count=0,
            turn2_prompt=f"=== CPU X-RAY FORMAT ERROR ===\n{parsed.error}\n{build_autotune_contract_footer(lang)}",
            compilation_provenance=None,
        )

    raw_variants = [("default", {}, parsed.code)]
    seen_code = {parsed.code.strip()}
    seen_labels = {"default"}
    for spec in parsed.tuning_specs:
        code = apply_const_overrides(parsed.code, spec["defines"], lang=lang)
        if code.strip() in seen_code:
            continue
        seen_code.add(code.strip())
        label = spec["label"]
        suffix = 2
        while label in seen_labels:
            label = f"{spec['label']}_{suffix}"
            suffix += 1
        seen_labels.add(label)
        raw_variants.append((label, spec["defines"], code))

    target_fn = chunk.target_function
    original_path = Path(chunk.file_path).resolve()
    original_bytes = original_path.read_bytes()
    if expected_source is not None and (original_path != expected_source[0].resolve()
                                        or original_bytes != expected_source[1]):
        raise ValueError("Source changed before candidate evaluation began")
    original_text = original_bytes.decode("utf-8")
    compilation_info: dict[str, Any] | None = None
    if provenance is not None:
        from .compilation import verify_compilation, verify_source_matches_sealed

        sealed_manifest = verify_compilation(provenance)
        verify_source_matches_sealed(sealed_manifest, [original_path], require_identical=True)
        fn_tail = target_fn.split("::")[-1]
        if sealed_manifest["entrypoint"] not in (target_fn, fn_tail):
            raise ValueError(
                f"sealed provenance entrypoint {sealed_manifest['entrypoint']!r} "
                f"does not match autotune target {target_fn!r}"
            )
        compilation_info = {
            "provenance_path": str(Path(provenance).resolve()),
            "seal_sha256": sealed_manifest["seal"]["sha256"],
            "baseline_sha256": sealed_manifest["baseline_sha256"],
            "compiler": sealed_manifest["compiler"]["path"],
            "entrypoint": sealed_manifest["entrypoint"],
            "scope": "target_source_identity_only_not_autotune_build_recipe",
            "limitations": [
                "Autotune verifies target source identity and entrypoint against the sealed provenance before and after evaluation; synthetic analysis and project --build-cmd run under their own toolchains, not the sealed offline recipe.",
            ],
        }
    proj_dir = Path(project_root).resolve() if project_root else original_path.parent
    project_mode = baseline_standalone_file is None and bool(build_cmd or test_cmd)
    evals: list[VariantEvaluation] = []
    variant_codes = {label: code for label, _, code in raw_variants}
    diffs: dict[str, DiffTestVerdict] = {}
    measurements: dict[str, ABBAResult] = {}
    copies: dict[str, ProjectCopy] = {}
    application_snapshot: dict[str, str] = {str(original_path): hashlib.sha256(original_bytes).hexdigest()}
    candidate_artifacts: dict[str, tuple[list[str], str]] = {}
    copied_inputs: dict[str, dict[str, str]] = {}

    def remember_snapshot(copy: ProjectCopy) -> None:
        for name, digest in copy.snapshot.items():
            if name in application_snapshot and application_snapshot[name] != digest:
                raise ValueError(f"Source input changed between candidate copies: {name}")
            application_snapshot[name] = digest
        verify_source_snapshot(application_snapshot)

    def record(ev: VariantEvaluation, diff: DiffTestVerdict, abba: ABBAResult | None = None) -> None:
        ev.parity_passed = diff.ok and diff.parity_passed
        ev.bug_category = diff.bug_category
        diffs[ev.label] = diff
        if abba is not None:
            measurements[ev.label] = abba
            ev.abba_speedup = abba.wall_speedup
            ev.abba_cycle_ratio = abba.cycle_reduction_ratio
            ev.abba_verdict = abba.verdict

    def run_project(ev: VariantEvaluation, copy: ProjectCopy, command: str, category: str, timeout: int) -> bool:
        try:
            environment = copy.environment()
            proc = _run_project_command(copy.command(shlex.split(command)), cwd=str(copy.cwd),
                                        timeout_s=timeout, env=environment)
        except (OSError, subprocess.TimeoutExpired) as exc:
            category = category + "_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else category
            diagnostic = str(exc)
        else:
            if proc.returncode == 0:
                return True
            diagnostic = proc.stdout + "\n" + proc.stderr
        record(ev, DiffTestVerdict(ok=False, parity_passed=False, bug_category=category,
                                  diagnostic_summary=diagnostic.strip()[:1200]))
        return False

    # Keep each candidate's build artifacts alive through timing. Neither builds
    # nor restoration ever write candidate source into the original project.
    with ExitStack() as stack:
        frozen_baseline = None
        frozen_standalone = None
        frozen_baseline_digest = None
        if project_mode and build_cmd and baseline_bench_cmd and candidate_bench_cmd:
            baseline_argv = baseline_command(shlex.split(baseline_bench_cmd), proj_dir)
            baseline_copy = ProjectCopy(proj_dir, Path(stack.enter_context(tempfile.TemporaryDirectory())) / "baseline")
            baseline_copy._copy(Path(baseline_argv[0]))
            frozen_baseline = baseline_copy.command(baseline_argv)
            frozen_baseline_digest = source_digest(frozen_baseline[0])
            remember_snapshot(baseline_copy)
        elif baseline_standalone_file is not None:
            baseline_path = Path(baseline_standalone_file).resolve()
            baseline_copy = ProjectCopy(baseline_path.parent, Path(stack.enter_context(tempfile.TemporaryDirectory())) / "baseline")
            frozen_standalone = baseline_copy.path(baseline_path)
            remember_snapshot(baseline_copy)
        for label, defines, code in raw_variants:
            ev = VariantEvaluation(label=label, defines=defines, compiled=False)
            evals.append(ev)
            if forbid_unsafe and lang == "rust" and re.search(r"\bunsafe\b", code):
                ev.compile_error = "Rejected: `unsafe` keyword used inside `#![forbid(unsafe_code)]` crate."
                continue
            td = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            if baseline_standalone_file is None:
                copy = ProjectCopy(proj_dir, td / "project")
                copy._copy(original_path.parent)
                copies[label] = copy
                work_file = copy.path(original_path)
                if copy.path(original_path).read_bytes() != copy.rewrite_source(original_path, original_text).encode("utf-8"):
                    raise ValueError("Source changed while preparing candidate copy")
                replacement = splice_candidate_into_file_text(original_text, chunk.start_line, chunk.end_line, code)
                work_file.write_bytes(copy.rewrite_source(original_path, replacement).encode("utf-8"))
                remember_snapshot(copy)
                copied_inputs[label] = {}
                for name in copy.snapshot:
                    source = Path(name)
                    if source.is_dir() and not source.is_symlink():
                        continue  # Builds may add outputs, but may not alter input files or links.
                    copied = copy.destination / source.relative_to(source.anchor)
                    copied_inputs[label][str(copied)] = source_digest(copied)
                if frozen_baseline is not None:
                    copy.environment()  # Register inherited external output paths before relocation.
                    command = copy.candidate_command(shlex.split(candidate_bench_cmd), require_built=False)
                    Path(command[0]).unlink(missing_ok=True)
            else:
                work_file = td / ("candidate" + Path(baseline_standalone_file).suffix)
                work_file.write_text(code, encoding="utf-8")

            analysis_fn = function_name
            source_span = None
            try:
                if baseline_standalone_file is not None:
                    # The isolated declaration has no original crate/module prefix.
                    # Keep explicit type/const arguments, but verify its source span.
                    candidate_chunk = extract_optimization_chunk(work_file, target_fn)
                    if lang == "rust":
                        source_span = (candidate_chunk.start_line, candidate_chunk.end_line)
                    suffix = re.search(
                        rf"(?:^|::)({re.escape(target_fn)}(?:(?:::)?<.*>)?(?:\(.*\))?)$",
                        function_name,
                    )
                    if suffix:
                        analysis_fn = suffix.group(1)
                    elif "::" not in function_name and re.search(r":\d+$", function_name):
                        analysis_fn = target_fn
                    else:
                        raise ValueError("Cannot relocate the requested compiler identity")
                elif "::" not in function_name and re.search(r":\d+$", function_name):
                    # A replacement can prepend constants/attributes and move the fn.
                    snippet = td / ("replacement" + work_file.suffix)
                    snippet.write_text(code, encoding="utf-8")
                    candidate_chunk = extract_optimization_chunk(snippet, target_fn)
                    line = chunk.start_line + candidate_chunk.start_line - 1
                    analysis_fn = f"{work_file}:{line}"
            except (OSError, ValueError) as exc:
                ev.compile_error = str(exc)
                continue

            errors = []
            for cid in cpus:
                cpu_id = resolve_cpu_profile(cid).cpu_id
                try:
                    sprof = analyze_source_function(
                        work_file, analysis_fn, cpu=cid, source_span=source_span,
                    )
                    ev.compiled = ev.compiled or sprof.available
                    est = evaluate_cpu_cost(sprof, cid, working_set_kb=ws_kb, forbid_unsafe=forbid_unsafe, family=family)
                    eligible = (est.ranking_eligible and est.est_cycles_per_iter is not None
                                and math.isfinite(est.est_cycles_per_iter) and est.est_cycles_per_iter > 0)
                    ev.per_cpu_cost[cpu_id] = {
                        "available": sprof.available, "unavailable_reason": sprof.unavailable_reason,
                        "ranking_eligible": eligible, "est_cycles_per_iter": est.est_cycles_per_iter,
                        "primary_regime": est.primary_regime, "cache_tier": est.cache_residency_tier,
                        "max_simd_bits": sprof.max_simd_bits, "loop_max_simd_bits": sprof.loop_max_simd_bits,
                        "bounds_panics": sprof.loop_bounds_check_edges,
                    }
                    if eligible:
                        ev.per_cpu_cost[cpu_id]["rank_key"] = _rank_key_for_cost(est)
                    if not sprof.available:
                        errors.append(f"{cpu_id}: {sprof.unavailable_reason}")
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    errors.append(f"{cpu_id}: {exc}")
                    ev.per_cpu_cost[cpu_id] = {
                        "available": False, "ranking_eligible": False, "unavailable_reason": str(exc),
                    }
            ev.compile_error = "; ".join(errors)[-400:] or None
            if project_mode:
                # Real build context is authoritative; missing synthetic imports
                # or unsupported target analysis must not veto a working project.
                compile_command = build_cmd or test_cmd
                category = "BUILD_FAILED" if build_cmd else "PROJECT_TEST_FAILED"
                ev.compiled = run_project(ev, copy, compile_command, category, 180 if build_cmd else 120)
                if ev.compiled:
                    verify_source_snapshot(copied_inputs[label])
                    if frozen_baseline is not None:
                        try:
                            command = copy.candidate_command(shlex.split(candidate_bench_cmd))
                            candidate_artifacts[label] = (command, source_digest(command[0]))
                        except (OSError, ValueError) as exc:
                            record(ev, DiffTestVerdict(ok=False, parity_passed=False, bug_category="BUILD_FAILED",
                                                      diagnostic_summary=str(exc)))
                            ev.compiled = False
                if ev.compiled:
                    ev.compile_error = None
                    if not build_cmd:
                        record(ev, DiffTestVerdict(ok=True, parity_passed=True, bug_category="NONE",
                                                  diagnostic_summary=f"Project tests passed (`{test_cmd}`)."))
                else:
                    ev.compile_error = diffs[label].diagnostic_summary

        compiling = [ev for ev in evals if ev.compiled]
        primary_cid = resolve_cpu_profile(primary_cpu).cpu_id
        best_eval_by_cpu = {}
        for cid in {resolve_cpu_profile(c).cpu_id for c in cpus}:
            ranked = sorted((ev for ev in compiling if ev.per_cpu_cost[cid]["ranking_eligible"]),
                            key=lambda ev: ev.per_cpu_cost[cid]["rank_key"])
            if ranked:
                best_eval_by_cpu[cid] = ranked[0]
        ordered = sorted(compiling, key=lambda ev: ev.per_cpu_cost[primary_cid].get("rank_key", (math.inf, 0, 0)))
        for ev in ordered[:max_live_sweep_variants]:
            if baseline_standalone_file is not None:
                base_f = frozen_standalone
                td = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                candidate = td / ("candidate" + base_f.suffix)
                candidate.write_text(variant_codes[ev.label], encoding="utf-8")
                try:
                    diff = run_differential_micro_fuzz(
                        base_f, candidate, function_name=target_fn, abi=diff_abi,
                        output_capacity=output_capacity, run_abba_on_pass=True, abba_rounds=abba_rounds,
                        check_unaligned=check_unaligned,
                    )
                except subprocess.TimeoutExpired as exc:
                    diff = DiffTestVerdict(ok=False, parity_passed=False, bug_category="TIMEOUT",
                                           diagnostic_summary=str(exc))
                record(ev, diff, diff.abba_result)
            elif project_mode:
                copy = copies[ev.label]
                if build_cmd and test_cmd:
                    if not run_project(ev, copy, test_cmd, "PROJECT_TEST_FAILED", 120):
                        continue
                parity = bool(test_cmd)
                abba = None
                if frozen_baseline is not None:
                    try:
                        command, digest = candidate_artifacts[ev.label]
                        verify_source_snapshot(copied_inputs[ev.label])
                        verify_source_snapshot({command[0]: digest})
                        verify_source_snapshot({frozen_baseline[0]: frozen_baseline_digest})
                        abba = run_abba_comparison(
                            frozen_baseline,
                            command,
                            rounds=abba_rounds, cwd=copy.cwd, baseline_label="baseline",
                            candidate_label=ev.label, fixed_work=fixed_work, control=fixed_work and abba_rounds >= 5,
                        )
                        verify_source_snapshot({command[0]: digest, frozen_baseline[0]: frozen_baseline_digest})
                        verify_source_snapshot(copied_inputs[ev.label])
                    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                        category = "BENCHMARK_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "BENCHMARK_FAILED"
                        record(ev, DiffTestVerdict(ok=False, parity_passed=False, bug_category=category,
                                                  diagnostic_summary=str(exc)))
                        continue
                record(ev, DiffTestVerdict(
                    ok=True, parity_passed=parity, bug_category="NONE" if parity else "CORRECTNESS_UNVERIFIED",
                    diagnostic_summary=f"Project tests passed (`{test_cmd}`)." if parity else "No correctness test command was supplied.",
                ), abba)
        verify_source_snapshot(application_snapshot)
        if provenance is not None:
            from .compilation import verify_compilation

            verify_compilation(provenance)
    accepted = [ev for ev in ordered
                if accepts_autotune_winner(measurements.get(ev.label), parity_passed=ev.parity_passed is True)]
    screen = {}
    if conservative:
        scores = {ev.label: conservative_score(measurements[ev.label]) for ev in accepted}
        accepted = [ev for ev in accepted if scores[ev.label] > 1]
        winner = max(accepted, key=lambda ev: scores[ev.label], default=None)
        # A failed control can block timing even after all outputs matched.
        # Keep the two diagnostics separate without relaxing acceptance.
        for ev in evals:
            diff = diffs.get(ev.label)
            timing = measurements.get(ev.label)
            screen[ev.label] = {
                "compiled": ev.compiled,
                "output_parity": diff.parity_passed if diff else None,
                "verdict": timing.verdict if timing else None,
                "min_paired_lower_bound": scores.get(ev.label) or None,
                "warnings": timing.warnings if timing else [],
                "counters": counter_feedback(timing) if diff and diff.parity_passed else {},
            }
    else:
        winner = max(accepted, key=lambda ev: measurements[ev.label].cycle_reduction_ratio, default=None)
    # Diagnostics are explicitly separate from an accepted winner.
    diagnostic = winner or next((ev for ev in ordered if ev.label in diffs), None)
    if diagnostic is None:
        diagnostic = next((ev for ev in evals if ev.label in diffs), None)
    best_diff = diffs.get(diagnostic.label) if diagnostic else None
    best_abba = measurements.get(diagnostic.label) if diagnostic else None
    lines = [f"=== CPU X-RAY TURN-2 FORENSICS (`{target_fn}`) ===",
             f"Accepted winner: {winner.label if winner else 'none; no candidate met every acceptance gate'}."]
    for ev in evals:
        lines.append(f"{ev.label}: compiled={ev.compiled}; parity={ev.parity_passed}; "
                     f"verdict={ev.abba_verdict}; error={ev.compile_error or ev.bug_category or 'none'}")
        if ev.label in diffs:
            lines.append(diffs[ev.label].diagnostic_summary)
            if diffs[ev.label].cases_failed:
                lines.append("First failure: " + str(diffs[ev.label].cases_failed[0])[:400])
        timing = measurements.get(ev.label)
        if timing:
            lines.append(f"Wall {timing.wall_speedup:.4f}x, cycles {timing.cycle_reduction_ratio:.4f}x. "
                         f"Paired gate: {timing.hardware_gate or 'screen only'}")
        if conservative and screen[ev.label]["counters"]:
            lines.append("Fixed-work counter diagnostics " + json.dumps(screen[ev.label]["counters"], sort_keys=True))
        lines.append("Synthetic static evidence: " + json.dumps(ev.per_cpu_cost, sort_keys=True))
    return AutotuneSweepReport(
        ok=True, function_name=target_fn, parsed_variants_count=len(evals), compiling_variants_count=len(compiling),
        static_best_by_cpu={cid: ev.label for cid, ev in best_eval_by_cpu.items()},
        winning_label=winner.label if winner else None,
        winning_code=variant_codes[winner.label] if winner else "",
        parity_passed=diagnostic.parity_passed is True if diagnostic else False,
        abba_result=best_abba, diff_verdict=best_diff, variants=evals, turn2_prompt="\n".join(lines),
        rust_cfg_dispatch_snippet=_render_rust_cfg_dispatch(best_eval_by_cpu) if lang == "rust" else "",
        application_snapshot=application_snapshot,
        compilation_provenance=compilation_info, screen=screen,
    )
