"""Static LLVM-IR, Compiler Vectorization Remarks, Native Assembly & `llvm-mca` Forensics (`ir_asm_analyzer.py`).

Supports:
  1. Rust crates (`src/lib.rs` + sibling modules like `hc.rs`, `block.rs`, `simd.rs`) and standalone `.rs` files
     via `rustc -C opt-level=3 -C debuginfo=1 -C remark=loop-vectorize --emit=llvm-ir,asm`.
  2. C / C++ sources via `clang / clang++ -O3 -gline-tables-only -Rpass=loop-vectorize -Rpass-missed=loop-vectorize`.
  3. Caller-provided compiled artifacts (Mach-O / ELF) via `llvm-objdump --disassemble-symbols` (no inferred build equivalence).

Computes:
  - Exact CFG Dominators (`Dom(u)`) on LLVM IR basic blocks for natural-loop detection (`num_loops`, `max_loop_depth`).
  - Function-wide vector width (`max_simd_bits`) separately from IR natural-loop width (`loop_max_simd_bits`),
    vector/scalar memory and ALU counts (`loop_vec_loads`, `loop_scalar_loads`, `loop_vec_alu_ops`, `swar_ctz_xor_ops`).
  - Static-loop `panic_bounds_check` / slice-trap edge detection and loop-carried `phi -> gep -> load -> phi`
    pointer/index-chasing dependency chains.
  - Heuristic assembly-region extraction and `llvm-mca` out-of-order simulation (`mca_ipc`,
    `mca_cycles_per_iter`, `mca_block_rthroughput`, and `dependency_stall_ratio = cycles_per_iter / rthroughput`).
"""
from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field, replace
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from .cpu_profiles import CPUProfile, resolve_cpu_profile
from .c_context import canonical_cpu, preprocess, resolve_c_context
from .hotspot import demangle_symbols, extract_optimization_chunk, short_symbol_leaf
from .profiler import _get_cache_root
from .simd import recommend_simd, summarize_instructions


def _find_llvm_tool(name: str) -> str | None:
    for prefix in ("/opt/homebrew/opt/llvm/bin", "/opt/homebrew/opt/llvm@23/bin", "/usr/local/opt/llvm/bin"):
        cand = Path(prefix) / name
        if cand.is_file():
            return str(cand)
    w = shutil.which(name)
    if w:
        return w
    # Check rustup llvm-tools if installed
    try:
        rustup_dir = Path.home() / ".rustup" / "toolchains"
        if rustup_dir.is_dir():
            for p in sorted(rustup_dir.glob(f"*/lib/rustlib/*/bin/{name}"), reverse=True):
                if p.is_file():
                    return str(p)
    except OSError:
        pass
    try:
        r = subprocess.run(["xcrun", "--find", name], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


@dataclass
class MCALoopSimulation:
    available: bool
    mcpu: str = ""
    mtriple: str = ""
    effective_mcpu: str = ""
    unavailable_reason: str = ""
    selection_method: str = "provided_region"
    loop_asm_insns: int = 0
    iterations: int = 0
    mca_ipc: float = 0.0
    mca_uops_per_cycle: float = 0.0
    mca_cycles_per_iter: float = 0.0
    mca_block_rthroughput: float = 0.0
    dependency_stall_ratio: float = 1.0   # mca_cycles_per_iter / mca_block_rthroughput (>1.6 => serial chain!)
    bottleneck_notes: list[str] = field(default_factory=list)
    top_pressure_ports: list[str] = field(default_factory=list)
    loop_asm_preview: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StaticCodeProfile:
    function_name: str
    matched_symbol: str
    compile_backend: str
    isa: str
    available: bool = True
    unavailable_reason: str = ""
    target_cpu_id: str = ""
    compile_provenance: dict[str, Any] = field(default_factory=dict)

    # CFG & Dominator-verified natural loops (LLVM IR)
    num_basic_blocks: int = 0
    num_loops: int = 0
    max_loop_depth: int = 0

    # Function-wide SIMD width includes native assembly, never proof about a loop.
    max_simd_bits: int = 0
    # SIMD, SWAR & Scalar Mix inside IR natural loops
    loop_max_simd_bits: int = 0
    loop_vec_loads: int = 0
    loop_vec_stores: int = 0
    loop_vec_alu_ops: int = 0
    loop_scalar_loads: int = 0
    loop_scalar_stores: int = 0
    loop_int_alu_ops: int = 0
    loop_mul_hash_ops: int = 0
    loop_div_rem_ops: int = 0
    swar_ctz_xor_ops: int = 0

    # Control-flow, Bounds-Checks & Dependency Chains
    loop_cond_branches: int = 0
    loop_select_branchless_ops: int = 0
    loop_bounds_check_edges: int = 0
    loop_calls: int = 0
    loop_callees: list[str] = field(default_factory=list)
    invariant_callees: list[str] = field(default_factory=list)
    repeated_callers: list[str] = field(default_factory=list)
    invariant_callers: list[str] = field(default_factory=list)
    loop_metrics: list[dict[str, Any]] = field(default_factory=list)
    pairwise_scan: bool = False
    nested_search: bool = False                                 # an inner loop looks for an outer loop's item
    load_index_scales: list[int] = field(default_factory=list)  # bytes per step along a column
    record_steps: list[int] = field(default_factory=list)       # the same, without a second index
    runtime_row_step: bool = False                              # a column walk whose step is a run-time value
    row_pointer_step: bool = False                              # a column walk over rows that are arrays of their own
    loop_dependent_gather_loads: int = 0
    has_loop_carried_load_chain: bool = False
    has_loop_carried_cursor_chain: bool = False

    # Native Assembly Metrics
    asm_total_insns: int = 0
    asm_simd_insns: int = 0
    asm_cond_branches: int = 0
    asm_csel_cmov_insns: int = 0
    asm_stack_spill_ops: int = 0
    simd_summary: dict[str, Any] = field(default_factory=dict)
    simd_recommendations: list[dict[str, Any]] = field(default_factory=list)

    # Compiler Optimization Remarks
    vectorized_remarks: list[str] = field(default_factory=list)
    missed_vectorize_remarks: list[str] = field(default_factory=list)

    # Slice-offset vector alignment UB & NaN-absorbing FP intrinsic forensics
    unaligned_vec_accesses: list[dict[str, Any]] = field(default_factory=list)
    nan_swallow_ops: list[str] = field(default_factory=list)

    # Simulation of a heuristic-selected assembly region, not a measured hot loop.
    mca: MCALoopSimulation = field(default_factory=lambda: MCALoopSimulation(available=False))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Compilation Drivers (Rust Crate/File, C/C++, or Binary Disassembly)
# ---------------------------------------------------------------------------

def _resolve_rust_entry_root(src_path: Path) -> Path:
    """If `src_path` is a submodule inside `src/` (e.g. `crates/lz4r-core/src/hc.rs`), return `src/lib.rs`."""
    if src_path.name in ("lib.rs", "main.rs"):
        return src_path
    cur = src_path.parent
    for _ in range(3):
        cand_lib = cur / "lib.rs"
        if cand_lib.is_file():
            return cand_lib
        if cur.name == "src":
            break
        cur = cur.parent
    return src_path


def _find_cargo_deps_dirs(entry_rs: Path) -> list[Path]:
    """Locate existing `target/release/deps` directories if compiling a crate with external dependencies."""
    out: list[Path] = []
    cur = entry_rs.parent
    for _ in range(5):
        for tname in ("target", "target-stats"):
            d = cur / tname / "release" / "deps"
            if d.is_dir():
                out.append(d)
        if cur.parent == cur:
            break
        cur = cur.parent
    return out


def _cargo_crate_identity(entry: Path) -> tuple[str, Path] | None:
    """Ask Cargo for the target name; never guess a release crate's name from lib.rs."""
    manifest = next((parent / "Cargo.toml" for parent in entry.parents
                     if (parent / "Cargo.toml").is_file()), None)
    if manifest is None:
        return None
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError("Cargo target identity unavailable: cargo not found")
    proc = subprocess.run(
        [cargo, "metadata", "--offline", "--locked", "--no-deps", "--format-version", "1",
         "--manifest-path", str(manifest)],
        capture_output=True, text=True, timeout=15,
    )
    if proc.returncode:
        raise RuntimeError(f"Cargo target identity unavailable: {proc.stderr[-1200:]}")
    metadata = json.loads(proc.stdout)
    targets = [
        target for package in metadata["packages"] for target in package["targets"]
        if Path(target["src_path"]).resolve() == entry.resolve()
    ]
    if not targets:
        return None  # A standalone source can live beside an unrelated Cargo target.
    if len(targets) != 1:
        raise RuntimeError(f"Cargo target identity ambiguous for {entry}")
    return targets[0]["name"].replace("-", "_"), manifest


def _instrument_c_target_for_retention(src_text: str, target_fn: str) -> str:
    """Ensure a `static` or `FORCE_INLINE` C/C++ target function is emitted intact at `-O3` without preventing its callees from inlining."""
    if not target_fn or not re.match(r"^[A-Za-z_]\w*$", target_fn):
        return src_text
    # Match top-level definition of `target_fn(...) {` (not `;` prototype!)
    pat = re.compile(
        rf"(^[ \t]*)"
        rf"(?P<quals>(?:(?:static|inline|__inline__|__forceinline|LZ4_FORCE_INLINE|MEM_FORCE_INLINE|FORCE_INLINE|__attribute__\s*\(\([^)]*\)\))\s+)*)"
        rf"(?P<ret>[A-Za-z_][\w \t\*]*?\s+)(?P<fn>{re.escape(target_fn)})\b(?P<params>\s*\([^;{{}}]*\)\s*\{{)",
        flags=re.MULTILINE,
    )

    def _repl(m: re.Match[str]) -> str:
        indent = m.group(1)
        quals = m.group("quals") or ""
        keep_static = "static " if "static" in quals else ""
        ret = m.group("ret")
        # Strip inline/force-inline macros on the target function itself while keeping its body at -O3
        attributes = []
        for attribute in re.findall(r"__attribute__\s*\(\(([^)]*)\)\)", quals):
            kept = [part.strip() for part in attribute.split(",") if part.strip() not in ("always_inline", "__always_inline__")]
            if kept:
                attributes.append("__attribute__((" + ", ".join(kept) + "))")
        ret_clean = re.sub(r"\b(inline|__inline__|__forceinline|LZ4_FORCE_INLINE|MEM_FORCE_INLINE|FORCE_INLINE)\b", "", ret)
        return f"{indent}{keep_static}{' '.join(attributes)} __attribute__((used, noinline)) {ret_clean}{m.group('fn')}{m.group('params')}"

    modified, count = pat.subn(_repl, src_text)
    return modified if count > 0 else src_text


def compile_source_to_ir_and_asm(
    source_path: str | Path,
    *,
    cpu: CPUProfile | str | None = None,
    extra_defines: dict[str, Any] | None = None,
    retain_symbol: str | None = None,
    provenance: dict[str, Any] | None = None,
    compile_commands: str | Path | None = None,
    translation_unit: str | Path | None = None,
    extra_cflags: list[str] | None = None,
) -> tuple[str, str, list[str], str]:
    """Compile synthetic standalone evidence, never a substitute for release/LTO codegen."""
    src = Path(source_path).resolve()
    if src.suffix == ".zig":
        raise ValueError(
            "Synthetic Zig compilation is unavailable; build with the project's Zig toolchain "
            "and full DWARF, then use discover --instructions and --sampled-profile."
        )
    prof = resolve_cpu_profile(cpu) if not isinstance(cpu, CPUProfile) else cpu
    defs = dict(extra_defines or {})
    is_rust = src.suffix == ".rs"
    entry = _resolve_rust_entry_root(src) if is_rust else src
    c_context = None
    cargo_identity = _cargo_crate_identity(entry) if is_rust else None
    if not is_rust:
        c_context = resolve_c_context(src, cpu=prof, compile_commands=compile_commands,
                                      translation_unit=translation_unit,
                                      extra_cflags=[*(f"-D{k}={v}" for k, v in defs.items()), *(extra_cflags or [])])
        entry = c_context.entry

    tool = shutil.which("rustc") if is_rust else c_context.compiler
    if not tool:
        raise RuntimeError("Rust compiler unavailable: rustc not found")
    # Preserve argv[0]: rustup's rustc proxy and clang++ select behavior by invocation name.
    tool = str(Path(tool).absolute())
    version = subprocess.run([tool, "--version", *(["--verbose"] if is_rust else [])],
                             capture_output=True, text=True, timeout=10)
    if version.returncode:
        raise RuntimeError(f"Compiler version unavailable: {version.stderr[-600:]}")
    substituted_from = None
    if not is_rust and "clang" not in version.stdout.lower():
        # LLVM IR needs clang: a GCC build (from compile_commands.json) keeps its flags, swaps the driver.
        clang = _find_llvm_tool("clang++" if c_context.language in ("cpp", "objcpp") else "clang")
        if not clang:
            raise RuntimeError(f"{Path(tool).name} cannot emit LLVM IR and clang is unavailable")
        substituted_from, tool = tool, str(Path(clang).absolute())
        # Preprocess with clang too: GCC's own intrinsic headers (xmmintrin.h, ...) do not compile with clang.
        c_context = replace(c_context, compiler=tool)
        version = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=10)
        if version.returncode:
            raise RuntimeError(f"Compiler version unavailable: {version.stderr[-600:]}")
    if is_rust:
        host_match = re.search(r"^host:\s*(\S+)", version.stdout, re.MULTILINE)
        if not host_match:
            raise RuntimeError("Rust compiler did not report its host target")
        # Preserve the compiler's OS/ABI while selecting the requested ISA.
        # Missing target libraries are a compiler error, never a host-ISA retry.
        rust_target = prof.isa + "-" + host_match.group(1).split("-", 1)[1]
        flags = ["--edition", "2021", "-C", "opt-level=3", "-C", "debuginfo=1",
                 "-C", "link-dead-code", "-C", "remark=loop-vectorize",
                 "-C", "symbol-mangling-version=v0",
                 "--crate-type", "lib", "--target", rust_target, "-C", f"target-cpu={prof.llvm_mcpu}"]
        if cargo_identity is not None:
            flags.extend(["--crate-name", cargo_identity[0]])
        dependency_dirs = _find_cargo_deps_dirs(entry)
        for ddir in dependency_dirs:
            flags.extend(["-L", f"dependency={ddir}"])
        for k, v in defs.items():
            flags.extend(["--cfg", f'{k}="{v}"' if not isinstance(v, bool) else k])
    else:
        flags = c_context.flags

    context = {
        "kind": "synthetic_standalone",
        "production_equivalent": False,
        "limitations": "Standalone O3; no Cargo/release build configuration or ThinLTO/link-time context. C retention may add used/noinline.",
        "compiler": tool, "compiler_version": version.stdout.strip(),
        "compiler_realpath": str(Path(tool).resolve()),
        "flags": flags, "source": str(src), "entry": str(entry),
        "cwd": str(Path.cwd()), "requested_cpu": prof.cpu_id,
        "effective_mcpu": prof.llvm_mcpu, "effective_isa": prof.isa,
        "environment": {k: os.environ[k] for k in (
            "PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "SDKROOT",
            "MACOSX_DEPLOYMENT_TARGET", "LIBRARY_PATH", "RUSTUP_TOOLCHAIN",
        ) if k in os.environ},
    }
    if is_rust:
        context["requested_triple"] = rust_target
        if cargo_identity is not None:
            context["crate_name"] = cargo_identity[0]
            context["cargo_manifest"] = str(cargo_identity[1])
        # Stable rustc dep-info excludes external crate binaries. Do not reuse
        # source-only cache keys when the compiler can resolve those binaries.
        context["cache_reusable"] = not dependency_dirs
        context["dependency_tracking"] = (
            "rustc source/include/environment dep-info; external crate binaries untracked, cache disabled"
            if dependency_dirs else "rustc source/include/environment dep-info"
        )
    if c_context is not None:
        context.update(c_context.provenance())
        context.pop("effective_mcpu")
        context.pop("effective_isa")
        if substituted_from:
            context["compiler"] = tool
            context["compiler_substituted_for"] = substituted_from
    if provenance is not None:
        provenance.update(context)
    h = hashlib.sha256(b"cpu_xray_ir_v6\0")
    h.update(repr(context).encode())
    h.update((retain_symbol or "").encode())
    if is_rust:
        with tempfile.TemporaryDirectory() as dep_tmp:
            depfile = Path(dep_tmp) / "source.d"
            dep_proc = subprocess.run(
                [tool, *flags, f"--emit=dep-info={depfile}", str(entry)],
                capture_output=True, text=True, timeout=45,
            )
            if dep_proc.returncode or _unsupported_cpu_diagnostic(dep_proc.stderr):
                raise RuntimeError(f"rustc dependency analysis failed for {prof.cpu_id} ({rust_target}): {dep_proc.stderr[-1200:]}")
            if not depfile.is_file():
                raise RuntimeError("rustc produced no dependency provenance")
            dep_text = re.sub(r"\\\r?\n", "", depfile.read_text())
            first_rule = next((line for line in dep_text.splitlines() if line and not line.startswith("#")), "")
            if ":" not in first_rule:
                raise RuntimeError("rustc dependency output is missing its target rule")
            dependencies = sorted({entry, *(Path(p).resolve() for p in
                _parse_make_dependencies("cpu_xray:" + first_rule.partition(":")[2]))})
            # rustc records env!/option_env! inputs separately from file rules.
            h.update("\n".join(line for line in dep_text.splitlines() if line.startswith("# env-dep:")).encode())
            if cargo_identity is not None:
                dependencies = sorted({*dependencies, cargo_identity[1]})
    else:
        pp_text, dependencies = preprocess(c_context)
        if src.is_file() and src not in dependencies:
            raise ValueError("Requested source is not part of the selected translation unit")
        h.update(pp_text.encode())
    for dependency in dependencies:
        h.update(str(dependency).encode())
        h.update(dependency.read_bytes())
    context["dependency_paths"] = [str(p) for p in dependencies]
    if provenance is not None:
        provenance["dependency_paths"] = context["dependency_paths"]
        provenance["cache_fingerprint"] = h.hexdigest()

    cache_dir = _get_cache_root() / "ir_asm" / h.hexdigest()[:24]
    ir_cache, asm_cache = cache_dir / "out.ll", cache_dir / "out.s"
    rem_cache, meta_cache = cache_dir / "remarks.txt", cache_dir / "backend.txt"
    cache_reusable = context.get("cache_reusable", True)
    if cache_reusable and ir_cache.is_file() and asm_cache.is_file() and meta_cache.is_file():
        return (ir_cache.read_text(), asm_cache.read_text(),
                rem_cache.read_text().splitlines() if rem_cache.is_file() else [], meta_cache.read_text().strip())

    with tempfile.TemporaryDirectory() as tmpd:
        if is_rust:
            proc = subprocess.run(
                [tool, *flags, "--emit=llvm-ir,asm", str(entry), "--out-dir", tmpd],
                capture_output=True, text=True, timeout=45,
            )
            if proc.returncode or _unsupported_cpu_diagnostic(proc.stderr):
                raise RuntimeError(f"rustc compile failed for {prof.cpu_id}: {proc.stderr[-600:]}")
            ll_files, s_files = list(Path(tmpd).glob("*.ll")), list(Path(tmpd).glob("*.s"))
            if len(ll_files) != 1 or len(s_files) != 1:
                raise RuntimeError("rustc did not produce unique IR and assembly outputs")
            ir_txt, asm_txt = ll_files[0].read_text(), s_files[0].read_text()
            remarks = [ln.strip() for ln in proc.stderr.splitlines() if "loop-vectorize" in ln]
            backend = f"rustc_O3_{prof.isa}"
        else:
            compile_input = entry
            input_flags: list[str] = []
            if retain_symbol:
                # Instrument the active expanded TU, including header definitions,
                # never the first raw #if branch or a relocated source include tree.
                inst_c = _instrument_c_target_for_retention(pp_text, retain_symbol)
                if inst_c != pp_text:
                    pp_map = {
                        "cpp": ("retained.ii", "c++-cpp-output"),
                        "objcpp": ("retained.mii", "objective-c++-cpp-output"),
                        "objc": ("retained.mi", "objective-c-cpp-output"),
                    }
                    pp_name, pp_lang = pp_map.get(c_context.language, ("retained.i", "cpp-output"))
                    compile_input = Path(tmpd) / pp_name
                    compile_input.write_text(inst_c)
                    input_flags = ["-x", pp_lang]
            ll_out, s_out = Path(tmpd) / "out.ll", Path(tmpd) / "out.s"
            p_ir = subprocess.run(
                [tool, *flags, *input_flags, "-S", "-emit-llvm", str(compile_input), "-o", str(ll_out)],
                cwd=c_context.cwd, capture_output=True, text=True, timeout=30,
            )
            if p_ir.returncode or _unsupported_cpu_diagnostic(p_ir.stderr):
                hint = (f" The project was built with {Path(substituted_from).name}, and its configured headers may "
                        "not compile with clang; reconfigure the build with CC=clang (and regenerate "
                        "compile_commands.json) for IR forensics." if substituted_from else "")
                raise RuntimeError(f"clang IR compile failed for {prof.cpu_id}:{hint} {p_ir.stderr[-600:]}")
            p_asm = subprocess.run(
                [tool, *flags, *input_flags, "-S", str(compile_input), "-o", str(s_out)],
                cwd=c_context.cwd, capture_output=True, text=True, timeout=30,
            )
            if p_asm.returncode or _unsupported_cpu_diagnostic(p_asm.stderr):
                raise RuntimeError(f"clang ASM compile failed for {prof.cpu_id}: {p_asm.stderr[-600:]}")
            ir_txt, asm_txt = ll_out.read_text(), s_out.read_text()
            remarks = [ln.strip() for ln in p_ir.stderr.splitlines() if "loop-vectorize" in ln or "remark:" in ln]
            backend = f"clang_O3_{prof.isa}"
    if cache_reusable:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ir_cache.write_text(ir_txt)
        asm_cache.write_text(asm_txt)
        rem_cache.write_text("\n".join(remarks))
        meta_cache.write_text(backend)
    return ir_txt, asm_txt, remarks, backend


def _unsupported_cpu_diagnostic(stderr: str) -> bool:
    return any(s in stderr.lower() for s in (
        "not a recognized processor", "ignoring processor", "unknown target cpu", "unsupported cpu",
    ))


# ---------------------------------------------------------------------------
# Exact CFG Dominator LLVM-IR Function Analyzer
# ---------------------------------------------------------------------------

_IR_DEF_HEADER_RE = re.compile(r"^define\s+[^@]*@(?P<qname>\"[^\"]+\"|[A-Za-z0-9_$.]+)\s*\(", re.MULTILINE)
_VEC_TYPE_RE = re.compile(r"<\s*(\d+)\s*x\s*(i\d+|float|double|half|bfloat)\s*>")


def _extract_ir_functions_with_sig(ir_txt: str) -> list[tuple[str, str, list[str]]]:
    """Extract `(raw_symbol_name, param_sig_str, body_lines)` for every `define ... @sym(...) { ... }` in LLVM IR."""
    out: list[tuple[str, str, list[str]]] = []
    lines = ir_txt.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("define "):
            header_parts = [ln]
            while not re.sub(r";.*$", "", header_parts[-1]).rstrip().endswith("{") and i + 1 < n:
                i += 1
                header_parts.append(lines[i])
            header_full = " ".join(re.sub(r";.*$", "", s).strip() for s in header_parts)
            m = _IR_DEF_HEADER_RE.match(header_full)
            sym = m.group("qname").strip('"') if m else "unknown"
            sig_str = ""
            if m:
                open_paren = header_full.find("(", m.end() - 1)
                if open_paren >= 0:
                    depth = 0
                    in_q = False
                    for ci in range(open_paren, len(header_full)):
                        ch = header_full[ci]
                        if ch == '"':
                            in_q = not in_q
                            continue
                        if in_q:
                            continue
                        if ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                            if depth == 0:
                                sig_str = header_full[open_paren + 1 : ci]
                                break
            body: list[str] = []
            i += 1
            while i < n and lines[i].strip() != "}":
                body.append(lines[i])
                i += 1
            out.append((sym, sig_str, body))
        i += 1
    return out


def _extract_ir_functions(ir_txt: str) -> list[tuple[str, list[str]]]:
    """Extract `(raw_symbol_name, body_lines)` for every `define ... @sym(...) { ... }` in LLVM IR."""
    return [(sym, body) for sym, _, body in _extract_ir_functions_with_sig(ir_txt)]


def _parse_make_dependencies(text: str) -> list[str]:
    """Read Clang's single -MT cpu_xray rule, including Make-escaped filenames."""
    text = re.sub(r"\\\r?\n", "", text)
    if not text.startswith("cpu_xray:"):
        raise RuntimeError("Compiler dependency output is missing the requested target")
    words = re.findall(r"(?:\\.|[^\s])+", text.partition(":")[2])
    return [re.sub(r"\\([ \t#:\\])", r"\1", word).replace("$$", "$") for word in words]


def _source_symbol_path(symbol: str, *, erase_generics: bool, erase_signature: bool) -> str:
    """Erase only identity details the caller did not explicitly request."""
    symbol = re.sub(r"::h[0-9a-f]{16}$", "", symbol)
    if erase_generics:
        while True:
            stripped = re.sub(r"<[^<>]*>", "", symbol)
            if stripped == symbol:
                break
            symbol = stripped
    if erase_signature:
        symbol = symbol.split("(", 1)[0]
    return symbol.strip().rstrip(":")


def _matching_symbols(
    candidates: list[str],
    target_fn: str,
    file_stem_hint: str = "",
    *,
    demangled: dict[str, str] | None = None,
) -> list[str]:
    if not candidates:
        return []
    dem_map = demangle_symbols(candidates) if demangled is None else demangled
    exact = [raw for raw in candidates if raw == target_fn or raw == f"_{target_fn}" or dem_map.get(raw) == target_fn]
    if exact:
        return exact
    erase_generics = "<" not in target_fn and "(" not in target_fn
    erase_signature = "(" not in target_fn
    target_path = _source_symbol_path(target_fn, erase_generics=erase_generics, erase_signature=erase_signature)
    bare_target = short_symbol_leaf(target_path)
    matches: list[str] = []
    for raw in candidates:
        dem = dem_map.get(raw, raw)
        path = _source_symbol_path(dem, erase_generics=erase_generics, erase_signature=erase_signature)
        # Source attribution folds closures into their parent; compiler identity must not.
        if path.endswith("}") and not target_path.endswith("}"):
            continue
        if short_symbol_leaf(path) != bare_target:
            continue
        # Qualified paths and explicit specializations/signatures must match too.
        if "::" in target_path or not erase_generics or not erase_signature:
            if path != target_path and not path.endswith("::" + target_path):
                continue
        matches.append(raw)
    if file_stem_hint and len(matches) > 1:
        scoped = [raw for raw in matches if f"::{file_stem_hint}::" in dem_map.get(raw, raw)]
        if scoped:
            matches = scoped
    return matches


def _select_best_symbol(
    candidates: list[str],
    target_fn: str,
    file_stem_hint: str = "",
) -> str | None:
    matches = _matching_symbols(candidates, target_fn, file_stem_hint)
    return matches[0] if len(matches) == 1 else None


def _compute_natural_loops(
    blocks: list[str],
    succs: dict[str, list[str]],
) -> tuple[int, int, dict[str, int], list[tuple[str, str, set[str]]]]:
    """Compute exact CFG Dominators `Dom(u)` and natural loops `(header, latch, loop_nodes)`."""
    if not blocks:
        return 0, 0, {}, []
    entry = blocks[0]
    preds: dict[str, list[str]] = {b: [] for b in blocks}
    for u, vs in succs.items():
        for v in vs:
            if v in preds:
                preds[v].append(u)

    # Reachable blocks from entry
    reachable: list[str] = []
    seen_r: set[str] = set()
    stack = [entry]
    while stack:
        u = stack.pop()
        if u in seen_r or u not in succs:
            continue
        seen_r.add(u)
        reachable.append(u)
        for v in reversed(succs.get(u, [])):
            if v not in seen_r:
                stack.append(v)

    all_set = set(reachable)
    dom: dict[str, set[str]] = {b: ( {b} if b == entry else set(all_set) ) for b in reachable}
    changed = True
    while changed:
        changed = False
        for b in reachable:
            if b == entry:
                continue
            p_list = [p for p in preds[b] if p in dom]
            if not p_list:
                new_d = {b}
            else:
                inter = set(dom[p_list[0]])
                for p in p_list[1:]:
                    inter &= dom[p]
                new_d = inter | {b}
            if new_d != dom[b]:
                dom[b] = new_d
                changed = True

    # Backedges `(u -> h)` where `h in dom[u]`
    loops_by_header: dict[str, set[str]] = {}
    backedges: list[tuple[str, str]] = []
    for u in reachable:
        for h in succs.get(u, []):
            if h in dom.get(u, set()):
                backedges.append((h, u))
                loop_set = loops_by_header.setdefault(h, {h})
                if u != h:
                    work = [u]
                    loop_set.add(u)
                    while work:
                        x = work.pop()
                        for p in preds.get(x, []):
                            if p in seen_r and p not in loop_set:
                                loop_set.add(p)
                                work.append(p)

    block_depth: dict[str, int] = {b: 0 for b in blocks}
    for h, lset in loops_by_header.items():
        for b in lset:
            block_depth[b] = block_depth.get(b, 0) + 1

    loop_list = [(h, h, lset) for h, lset in loops_by_header.items()]
    max_depth = max(block_depth.values(), default=0)
    return len(loops_by_header), max_depth, block_depth, loop_list


def _vec_bits(line: str) -> int:
    best = 0
    for count_s, ty in _VEC_TYPE_RE.findall(line):
        cnt = int(count_s)
        elem_b = 32 if ty == "float" else (64 if ty == "double" else (16 if ty in ("half", "bfloat") else int(ty[1:])))
        best = max(best, cnt * elem_b)
    return best


def _ir_symbols_in_source_span(ir_txt: str, source: Path, start: int, end: int) -> set[str]:
    """Constrain source selectors with emitted debug metadata, never module-name guesses."""
    metadata = dict(re.findall(r"^!(\d+) = (.+)$", ir_txt, re.MULTILINE))

    def field_string(record: str, key: str) -> str | None:
        match = re.search(rf'\b{key}: "((?:\\.|[^"\\])*)"', record)
        if match is None:
            return None
        encoded = re.sub(
            rb"\\([0-9a-fA-F]{2})", lambda m: bytes([int(m[1], 16)]),
            match[1].encode("utf-8"),
        )
        return encoded.decode("utf-8", errors="surrogateescape")

    selected = set()
    for header in ir_txt.splitlines():
        symbol = _IR_DEF_HEADER_RE.match(header)
        if symbol is None:
            continue
        debug = re.search(r"!dbg !(\d+)", header)
        if debug is None:
            continue
        subprogram = metadata.get(debug[1], "")
        file_ref = re.search(r"\bfile: !(\d+)", subprogram)
        line = re.search(r"\bline: (\d+)", subprogram)
        if "!DISubprogram(" not in subprogram or file_ref is None or line is None:
            continue
        if not start <= int(line[1]) <= end:
            continue
        file_record = metadata.get(file_ref[1], "")
        filename = field_string(file_record, "filename")
        directory = field_string(file_record, "directory")
        if "!DIFile(" not in file_record or filename is None or directory is None:
            continue
        if (Path(directory) / filename).resolve() == source.resolve():
            selected.add(symbol["qname"].strip('"'))
    return selected


_IR_SCALAR_BYTES = {
    "i1": 1, "i8": 1, "i16": 2, "half": 2, "bfloat": 2,
    "i32": 4, "float": 4, "i64": 8, "double": 8, "i128": 16,
}

_C_SCALAR_ELEM_BYTES = {
    "char": 1, "signed char": 1, "unsigned char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1, "_Bool": 1, "std::byte": 1,
    "short": 2, "signed short": 2, "unsigned short": 2, "int16_t": 2, "uint16_t": 2, "_Float16": 2, "__fp16": 2, "__bf16": 2,
    "int": 4, "signed": 4, "signed int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4, "float": 4, "wchar_t": 4,
    "long": 8, "signed long": 8, "unsigned long": 8, "long long": 8, "signed long long": 8, "unsigned long long": 8,
    "int64_t": 8, "uint64_t": 8, "size_t": 8, "ssize_t": 8, "ptrdiff_t": 8, "intptr_t": 8, "uintptr_t": 8, "double": 8,
    "__int128": 16, "unsigned __int128": 16, "__int128_t": 16, "__uint128_t": 16,
}

_RUST_SCALAR_ELEM_BYTES = {
    "u8": 1, "i8": 1, "bool": 1, "c_char": 1, "c_schar": 1, "c_uchar": 1,
    "u16": 2, "i16": 2, "f16": 2, "bf16": 2, "c_short": 2, "c_ushort": 2,
    "u32": 4, "i32": 4, "f32": 4, "char": 4, "c_int": 4, "c_uint": 4,
    "u64": 8, "i64": 8, "f64": 8, "usize": 8, "isize": 8, "c_long": 8, "c_ulong": 8, "c_longlong": 8, "c_ulonglong": 8,
    "u128": 16, "i128": 16,
}


def _split_top_level_commas_ir(text: str) -> list[str]:
    if not text.strip():
        return []
    parts: list[str] = []
    depth = 0
    in_quote = False
    cur: list[str] = []
    for ch in text:
        if ch == '"':
            in_quote = not in_quote
            cur.append(ch)
            continue
        if not in_quote:
            if ch in "<([{":
                depth += 1
            elif ch in ">)]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _ir_type_bytes_and_lanes(ty_str: str) -> tuple[int, int]:
    t = ty_str.strip()
    m = _VEC_TYPE_RE.match(t)
    if m:
        lanes = int(m.group(1))
        elem = m.group(2)
        eb = _IR_SCALAR_BYTES.get(elem, int(elem[1:]) // 8 if elem.startswith("i") and elem[1:].isdigit() else 4)
        return lanes * eb, lanes
    if t in _IR_SCALAR_BYTES:
        return _IR_SCALAR_BYTES[t], 1
    if t.startswith("i") and t[1:].isdigit():
        return max(1, (int(t[1:]) + 7) // 8), 1
    return 4, 1


def _ir_type_abi_align(ty_str: str) -> int:
    t = ty_str.strip()
    m = _VEC_TYPE_RE.match(t)
    if m:
        lanes = int(m.group(1))
        alloc_lanes = 4 if lanes == 3 else lanes
        elem = m.group(2)
        eb = _IR_SCALAR_BYTES.get(elem, int(elem[1:]) // 8 if elem.startswith("i") and elem[1:].isdigit() else 4)
        return alloc_lanes * eb
    if t == "i128":
        return 8  # C/LLVM DataLayout ABI alignment for i128 on x86_64/arm64 is 8..16; conservative 8
    if t in _IR_SCALAR_BYTES:
        return _IR_SCALAR_BYTES[t]
    nb, _ = _ir_type_bytes_and_lanes(t)
    return nb


def _merge_param_align_hint(dst: dict[int | str, int], key: int | str, val: int) -> None:
    """Merge parameter alignment hints conservatively across overloads/`#ifdef` branches (`0` = excluded non-scalar)."""
    if key not in dst:
        dst[key] = val
    elif dst[key] == 0 or val == 0:
        dst[key] = 0
    else:
        dst[key] = max(dst[key], val)


def _extract_c_param_elem_aligns(source_text: str, target_fn: str) -> dict[int | str, int]:
    """Best-effort map `{param_index_or_name: pointee_elem_bytes}` (`0` = excluded aggregate/vector/aligned pointer)."""
    leaf_fn = short_symbol_leaf(target_fn.split("(", 1)[0]).strip()
    if not source_text or not leaf_fn or not re.match(r"^[A-Za-z_]\w*$", leaf_fn):
        return {}
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source_text, flags=re.S)
    matches = list(re.finditer(rf"\b{re.escape(leaf_fn)}\s*\(([^;{{}}]*)\)\s*(?:const\s*|noexcept\s*)*\{{", clean))
    if not matches:
        return {}
    out: dict[int | str, int] = {}
    quals = {"const", "volatile", "restrict", "__restrict", "__restrict__", "register"}
    val_quals = quals | {"struct", "enum"}
    for m in matches:
        params = _split_top_level_commas_ir(m.group(1))
        if len(params) == 1 and params[0].strip() == "void":
            continue
        allow_positional = True
        for idx, p in enumerate(params):
            p_strip = p.strip()
            if not p_strip or p_strip == "...":
                break
            # Function pointer parameter `ret (*fn)(...)` takes 1 ABI pointer slot, not a buffer pointer
            if re.search(r"\(\s*\*", p_strip):
                continue
            if "**" in p_strip:
                continue
            if "*" not in p_strip and "[" not in p_strip and "&" not in p_strip:
                words_val = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_:]*", p_strip) if w not in val_quals]
                base_val = " ".join(words_val[:-1]) if len(words_val) >= 2 else " ".join(words_val)
                if base_val not in _C_SCALAR_ELEM_BYTES and "enum " not in p_strip:
                    # Aggregate struct/union passed by value can split across multiple ABI IR parameters
                    allow_positional = False
                continue
            if "*" in p_strip:
                pre, post = p_strip.split("*", 1)
            elif "&" in p_strip:
                pre, post = p_strip.split("&", 1)
            else:
                pre, post = p_strip.split("[", 1)[0], ""
                pre_toks = re.findall(r"[A-Za-z_][A-Za-z0-9_:]*", pre)
                if len(pre_toks) >= 2:
                    post = pre_toks[-1]
                    pre = pre[: pre.rfind(post)]
            post_names = [w for w in re.findall(r"[A-Za-z_]\w*", post.split("[", 1)[0]) if w not in val_quals]
            has_explicit_align = bool(re.search(r"\b(?:aligned|__aligned__|_Alignas|alignas)\b", p_strip))
            has_agg_kw = bool(re.search(r"\b(?:struct|union|class)\b", pre))
            words = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_:]*", pre) if w not in quals]
            norm_ty = " ".join(words)
            eb = 0 if (has_explicit_align or has_agg_kw) else _C_SCALAR_ELEM_BYTES.get(norm_ty, 0)
            if allow_positional:
                _merge_param_align_hint(out, idx, eb)
            if post_names:
                _merge_param_align_hint(out, post_names[-1], eb)
    return out


def _extract_rust_param_elem_aligns(source_text: str, target_fn: str) -> dict[int | str, int]:
    """Best-effort map `{param_name: pointee_elem_bytes}` (`0` = excluded non-scalar pointer/ref) for Rust functions."""
    leaf_fn = short_symbol_leaf(target_fn.split("<", 1)[0].split("(", 1)[0]).strip()
    if not source_text or not leaf_fn or not re.match(r"^[A-Za-z_]\w*$", leaf_fn):
        return {}
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source_text, flags=re.S)
    matches = list(re.finditer(rf"\bfn\s+{re.escape(leaf_fn)}\s*(?:<[^;{{}}]*>)?\s*\(([^;{{}}]*)\)", clean))
    if not matches:
        return {}
    out: dict[int | str, int] = {}
    for m in matches:
        params = _split_top_level_commas_ir(m.group(1))
        for p in params:
            if ":" not in p:
                continue
            lhs_p, ty_p = p.split(":", 1)
            nm_toks = [w for w in re.findall(r"[A-Za-z_]\w*", lhs_p) if w not in ("mut", "ref")]
            if not nm_toks:
                continue
            p_name = nm_toks[-1]
            if p_name == "self":
                continue
            ty_s = ty_p.strip()
            m_slice = re.match(r"^&(?:'[A-Za-z_]\w*\s+)?(?:mut\s+)?\[\s*([A-Za-z0-9_:]+)\s*\]$", ty_s)
            m_ptr = re.match(r"^\*(?:const|mut)\s+([A-Za-z0-9_:]+)$", ty_s)
            m_ref = re.match(r"^&(?:'[A-Za-z_]\w*\s+)?(?:mut\s+)?([A-Za-z0-9_:]+)$", ty_s)
            raw_elem = (
                m_slice.group(1) if m_slice else
                m_ptr.group(1) if m_ptr else
                ("u8" if m_ref and m_ref.group(1).endswith("str") else (m_ref.group(1) if m_ref else None))
            )
            if not raw_elem:
                if ty_s.startswith(("&", "*")):
                    _merge_param_align_hint(out, p_name, 0)
                continue
            elem_leaf = raw_elem.rsplit("::", 1)[-1]
            eb = _RUST_SCALAR_ELEM_BYTES.get(elem_leaf, 0)
            _merge_param_align_hint(out, p_name, eb)
    return out


def _compute_cfg_dominators(blocks: list[str], succs: dict[str, list[str]]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    if not blocks:
        return {}, {}
    entry = blocks[0]
    preds: dict[str, set[str]] = {b: set() for b in blocks}
    for u, vs in succs.items():
        for v in vs:
            if v in preds:
                preds[v].add(u)
    reachable: set[str] = {entry}
    changed = True
    while changed:
        changed = False
        for b in blocks:
            if b not in reachable and (preds.get(b, set()) & reachable):
                reachable.add(b)
                changed = True
    dom: dict[str, set[str]] = {
        b: ({entry} if b == entry else (set(reachable) if b in reachable else {b}))
        for b in blocks
    }
    changed = True
    while changed:
        changed = False
        for b in blocks:
            if b == entry or b not in reachable:
                continue
            r_preds = [p for p in preds.get(b, set()) if p in reachable]
            if not r_preds:
                continue
            inter = set(dom[r_preds[0]])
            for p in r_preds[1:]:
                inter &= dom[p]
            new_d = inter | {b}
            if new_d != dom[b]:
                dom[b] = new_d
                changed = True
    return dom, preds


def _merge_align_dict_max(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = max(out.get(k, 0), v)
    return out


def _merge_align_dict_min_inter(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: min(a[k], b[k]) for k in (set(a) & set(b))}


def _strip_ir_metadata(text: str) -> str:
    """Strip trailing `, !dbg !12, !tbaa !8` metadata attachments from an LLVM-IR instruction."""
    parts = _split_top_level_commas_ir(text)
    while parts and parts[-1].lstrip().startswith("!"):
        parts.pop()
    return ", ".join(parts).strip()


def _high_mask_alignment(mask_val: int, bitwidth: int = 64) -> int:
    """Return power-of-two alignment `K >= 8` when `x & mask_val` clears the low `log2(K)` bits (e.g. `-16`, `0xfff...f0`)."""
    mask_u = mask_val & ((1 << bitwidth) - 1)
    inv_u = (~mask_u) & ((1 << bitwidth) - 1)
    align_k = inv_u + 1
    if inv_u >= 7 and (align_k & inv_u) == 0 and (mask_u | inv_u) == ((1 << bitwidth) - 1):
        return align_k
    return 0


# The same quoted label can occur in a definition, branch and phi predecessor.
_IR_LABEL = r'("(?:[^"\\]|\\.)*"|[A-Za-z0-9_$.]+)'
_IR_TARGET = re.compile(r'label\s+%' + _IR_LABEL)


def _analyze_ir_alignment_and_nan_forensics(
    sig_str: str,
    blocks: list[str],
    block_insns: dict[str, list[str]],
    succs: dict[str, list[str]],
    ir_txt: str = "",
    c_param_aligns: dict[int | str, int] | None = None,
    matched_symbol: str = "",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Detect CFG-unguarded over-aligned vector loads/stores and per-operand NaN-swallowing FP intrinsics.

    Known limit: a loop that advances the pointer until it is aligned is not recognized as a guard.
    """
    if not blocks:
        return [], []
    dom, preds = _compute_cfg_dominators(blocks, succs)
    label_set = set(blocks)
    reg_re = re.compile(r'%(?:"[^"]+"|[A-Za-z0-9_$.]+)')

    # Map TBAA metadata `!N -> char_tbaa_set` only as auxiliary hint; never override explicit `align K`.
    tbaa_nodes = dict(re.findall(r"^!(\d+)\s*=\s*(?:distinct\s+)?!\{(.*)\}\s*$", ir_txt, re.MULTILINE)) if ir_txt else {}
    char_tbaa_ids: set[str] = set()
    scalar_tbaa_bytes: dict[str, int] = {}
    for md_id, md_body in tbaa_nodes.items():
        if '"omnipotent char"' in md_body or '"char"' in md_body:
            char_tbaa_ids.add(md_id)
            scalar_tbaa_bytes[md_id] = 1
        elif '"short"' in md_body:
            scalar_tbaa_bytes[md_id] = 2
        elif '"int"' in md_body or '"float"' in md_body:
            scalar_tbaa_bytes[md_id] = 4
        elif '"long"' in md_body or '"long long"' in md_body or '"double"' in md_body:
            scalar_tbaa_bytes[md_id] = 8
    for md_id, md_body in tbaa_nodes.items():
        refs = re.findall(r"!(\d+)", md_body)
        if refs and refs[0] in scalar_tbaa_bytes and md_id not in scalar_tbaa_bytes:
            scalar_tbaa_bytes[md_id] = scalar_tbaa_bytes[refs[0]]

    # 1. Extract pointer parameters from `sig_str` (`0` in `c_align_map` = excluded aggregate/vector/aligned pointer)
    raw_params = _split_top_level_commas_ir(sig_str)
    param_explicit_align: dict[str, int | None] = {}
    excluded_params: set[str] = set()
    param_disp_name: dict[str, str] = {}
    c_align_map = dict(c_param_aligns or {})
    is_rust_sym = matched_symbol.startswith(("_R", "__R", "_ZN", "__ZN")) and ("E" in matched_symbol or matched_symbol.startswith(("_R", "__R")))
    src_param_idx = 0
    for idx_p, p_str in enumerate(raw_params):
        if any(attr in p_str for attr in ("sret(", "swiftself", "nest")):
            continue
        cur_src_idx = src_param_idx
        src_param_idx += 1
        if any(attr in p_str for attr in ("byval(", "preallocated(", "inalloca(")):
            continue
        rm = re.search(r'(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*$', p_str)
        reg = rm.group(1) if rm else f"%{idx_p}"
        type_part = p_str[: rm.start()].strip() if rm else p_str.strip()
        is_ptr = bool(re.search(r"\bptr\b", type_part)) or "*" in type_part
        if not is_ptr:
            continue
        raw_nm = reg.lstrip("%").strip('"')
        clean_nm = raw_nm
        if "." in clean_nm and not clean_nm[0].isdigit():
            clean_nm = clean_nm.split(".", 1)[0]
        named_hint = c_align_map.get(clean_nm) if not clean_nm.isdigit() else None
        pos_hint = c_align_map.get(cur_src_idx)
        chosen_hint = named_hint if named_hint is not None else pos_hint
        if clean_nm.isdigit():
            clean_nm = f"arg{cur_src_idx}"  # not the IR number, which a hidden `sret` pointer shifts
        param_disp_name[reg] = clean_nm
        al_m = re.search(r"\balign\s+(\d+)\b", type_part)
        if al_m:
            param_explicit_align[reg] = int(al_m.group(1))
        elif "*" in type_part:
            pointee = type_part.split("*", 1)[0].strip().split()[-1]
            if pointee in _IR_SCALAR_BYTES or _VEC_TYPE_RE.match(pointee):
                param_explicit_align[reg] = _ir_type_abi_align(pointee)
            elif chosen_hint == 0 or pointee.startswith(("%", "{", "[")):
                excluded_params.add(reg)
                param_explicit_align[reg] = None
            else:
                param_explicit_align[reg] = chosen_hint
        elif chosen_hint == 0:
            excluded_params.add(reg)
            param_explicit_align[reg] = None
        elif chosen_hint is not None:
            param_explicit_align[reg] = chosen_hint
        elif (
            "nonnull" in type_part
            and raw_nm.endswith(".0")
            and idx_p + 1 < len(raw_params)
            and raw_params[idx_p + 1].strip().endswith(f"%{raw_nm[:-2]}.1")
        ) or (is_rust_sym and "nonnull" in type_part):
            # rustc always emits `align K` on `&[T]`/`&T` parameters when `align_of::<T>() >= 2`; omitted `align` on `nonnull` is 1B.
            param_explicit_align[reg] = 1
        else:
            param_explicit_align[reg] = None

    ptr_origins: dict[str, set[str]] = {reg: {reg} for reg in param_disp_name}
    ptr_const_off: dict[str, int | None] = {reg: 0 for reg in param_disp_name}
    ptr_self_align: dict[str, int] = {}
    int_ptr_origins: dict[str, set[str]] = {}
    int_self_align: dict[str, int] = {}
    # `align_equiv_int[int_reg]` holds `{(ptr_ssa, byte_offset)}` ONLY when `int_reg == uintptr_t(ptr_ssa) + byte_offset` (low bits intact)
    align_equiv_int: dict[str, set[tuple[str, int]]] = {}
    # `or_low_bits[int_reg]` holds such pairs for a bitwise OR: if its low bits are zero, so are those of every pair
    or_low_bits: dict[str, set[tuple[str, int]]] = {}
    fp_roots: dict[str, set[str]] = {}
    fp_bitcast_origins: dict[str, set[str]] = {}
    nan_checked: set[str] = set()
    and_align_regs: dict[str, tuple[set[str], int]] = {}
    true_align_guards: dict[str, dict[str, int]] = {}
    false_align_guards: dict[str, dict[str, int]] = {}
    phi_defs: list[tuple[str, str, list[tuple[str | None, str]]]] = []

    nan_bitmask_re = re.compile(
        r"\bicmp\s+(?:ugt|sgt|ult|slt|uge|sge|ule|sle|eq|ne)\b.*"
        r"(?<!\d)(?:2139095040|2139095041|31744|31745|32640|32641|"
        r"4278190080|4278190081|-16777216|-16777215|63488|63489|-2048|-2047|65280|65281|-256|-255|"
        r"9218868437227405312|9218868437227405313|-9007199254740992)\b"
    )
    fp_bitcast_re = re.compile(
        r"^bitcast\s+(?:<\s*\d+\s*x\s*(?:float|half|bfloat|double)\s*>|float|half|bfloat|double)\s+"
        r'(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s+to\s+(?:<\s*\d+\s*x\s*i\d+\s*>|i\d+)\b'
    )
    nan_intrinsic_re = re.compile(
        r"@llvm\.(maxnum|minnum|vector\.reduce\.fmax|vector\.reduce\.fmin)\."
    )
    nan_passthrough_intrinsic_re = re.compile(r"@llvm\.(?:fabs|copysign)\.")
    load_re = re.compile(
        r"^load\s+(?:atomic\s+|volatile\s+)*(.+?),\s*"
        r'(?:ptr(?:\s+addrspace\(\d+\))?|[^,]+?\*)\s+(%(?:"[^"]+"|[A-Za-z0-9_$.]+))'
    )
    store_re = re.compile(
        r'^store\s+(?:atomic\s+|volatile\s+)*(.+?)\s+(?:%(?:"[^"]+"|[A-Za-z0-9_$.]+)|splat\s*\([^)]+\)|<[^>]+>|zeroinitializer|\S+),\s*'
        r'(?:ptr(?:\s+addrspace\(\d+\))?|[^,]+?\*)\s+(%(?:"[^"]+"|[A-Za-z0-9_$.]+))'
    )
    gep_ty_re = re.compile(r"^getelementptr\s+(?:inbounds\s+|nuw\s+|nsw\s+)*([^,]+),")
    align_attr_re = re.compile(r",\s*align\s+(\d+)\b")
    tbaa_attr_re = re.compile(r"!tbaa\s+!(\d+)\b")
    trailing_reg_re = re.compile(r'(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*$')
    trailing_int_re = re.compile(r"(?:^|\s)(-?\d+)\s*$")

    def _trailing_reg(fragment: str) -> str | None:
        m_tr = trailing_reg_re.search(fragment.strip())
        if not m_tr:
            return None
        cand_r = m_tr.group(1)
        return None if cand_r[1:].strip('"') in label_set else cand_r

    def _is_nan_safe_reg(r_chk: str) -> bool:
        if r_chk in nan_checked:
            return True
        roots = (fp_roots.get(r_chk, set()) - {r_chk})
        return bool(roots) and all(rt in nan_checked for rt in roots)

    def _mark_nan_checked(r_chk: str) -> None:
        nan_checked.add(r_chk)
        roots = fp_roots.get(r_chk, set()) - {r_chk}
        if len(roots) == 1:
            nan_checked.update(roots)

    for b in blocks:
        for ins in block_insns[b]:
            lm_p = re.match(r'^(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*=\s*phi\s+(.+)$', ins)
            if lm_p:
                pairs_p: list[tuple[str | None, str]] = []
                for val_frag, lbl_frag in re.findall(r"\[\s*([^,\]]+?)\s*,\s*%(\"(?:[^\"\\]|\\.)*\"|[A-Za-z0-9_$.]+)\s*\]", lm_p.group(2)):
                    pairs_p.append((_trailing_reg(val_frag), lbl_frag))
                phi_defs.append((b, lm_p.group(1), pairs_p))

    for _ in range(16):
        snap_before = (
            sum(len(v) for v in ptr_origins.values()),
            sum(len(v) for v in int_ptr_origins.values()),
            sum(len(v) for v in align_equiv_int.values()),
            sum(len(v) for v in or_low_bits.values()),
            len(ptr_self_align),
            len(int_self_align),
            len(and_align_regs),
            sum(len(v) for v in true_align_guards.values()),
            sum(len(v) for v in false_align_guards.values()),
            len(nan_checked),
            sum(len(v) for v in fp_roots.values()),
            sum(len(v) for v in fp_bitcast_origins.values()),
        )
        for b in blocks:
            for ins in block_insns[b]:
                lm = re.match(r'^(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*=\s*(.+)$', ins)
                lhs = lm.group(1) if lm else None
                rhs = lm.group(2) if lm else ins
                rhs_clean = _strip_ir_metadata(rhs)
                if rhs_clean.startswith("phi "):
                    ops = re.findall(r'\[\s*(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*,', rhs_clean)
                else:
                    ops = [r for r in reg_re.findall(rhs_clean) if r != lhs and r[1:].strip('"') not in label_set]

                if lhs:
                    if rhs_clean.startswith("getelementptr"):
                        gm_p = gep_ty_re.match(rhs_clean)
                        gep_parts = _split_top_level_commas_ir(rhs_clean)
                        base_r = _trailing_reg(gep_parts[1]) if len(gep_parts) >= 2 else (ops[0] if ops else None)
                        if base_r and base_r in ptr_origins:
                            ptr_origins.setdefault(lhs, set()).update(ptr_origins[base_r])
                            g_ty_s = gm_p.group(1).strip() if gm_p else ""
                            new_off: int | None = None
                            if len(gep_parts) == 3 and (g_ty_s in _IR_SCALAR_BYTES or _VEC_TYPE_RE.match(g_ty_s)):
                                idx_m = trailing_int_re.search(gep_parts[2])
                                base_off = ptr_const_off.get(base_r)
                                if idx_m and base_off is not None and len(ptr_origins[base_r]) == 1:
                                    elem_sz, _ = _ir_type_bytes_and_lanes(g_ty_s)
                                    new_off = base_off + int(idx_m.group(1)) * elem_sz
                            ptr_const_off[lhs] = new_off
                            if base_r in ptr_self_align and new_off is not None:
                                sa = ptr_self_align[base_r]
                                if (new_off - (ptr_const_off.get(base_r) or 0)) % sa == 0:
                                    ptr_self_align[lhs] = max(ptr_self_align.get(lhs, 0), sa)
                    elif rhs_clean.startswith(("bitcast ", "addrspacecast ")):
                        cast_split = re.split(r"\bto\b", rhs_clean, maxsplit=1)
                        src_r = _trailing_reg(cast_split[0]) if len(cast_split) == 2 else (ops[0] if ops else None)
                        to_ty = cast_split[1].split(",", 1)[0].strip() if len(cast_split) == 2 else ""
                        if src_r and (to_ty.startswith("ptr") or to_ty.endswith("*")) and src_r in ptr_origins:
                            ptr_origins.setdefault(lhs, set()).update(ptr_origins[src_r])
                            if lhs not in ptr_const_off:
                                ptr_const_off[lhs] = ptr_const_off.get(src_r)
                            if src_r in ptr_self_align:
                                ptr_self_align[lhs] = max(ptr_self_align.get(lhs, 0), ptr_self_align[src_r])
                        bm_fp = fp_bitcast_re.match(rhs_clean)
                        if bm_fp:
                            fp_src = bm_fp.group(1)
                            fp_bitcast_origins.setdefault(lhs, set()).update({fp_src} | fp_roots.get(fp_src, set()))
                    elif rhs_clean.startswith("ptrtoint "):
                        cast_split = re.split(r"\bto\b", rhs_clean, maxsplit=1)
                        src_r = _trailing_reg(cast_split[0]) if len(cast_split) == 2 else (ops[0] if ops else None)
                        if src_r and src_r in ptr_origins:
                            int_ptr_origins.setdefault(lhs, set()).update(ptr_origins[src_r])
                            eq_set = align_equiv_int.setdefault(lhs, set())
                            eq_set.add((src_r, 0))
                            if len(ptr_origins[src_r]) == 1 and ptr_const_off.get(src_r) is not None:
                                root_p = next(iter(ptr_origins[src_r]))
                                eq_set.add((root_p, int(ptr_const_off[src_r])))  # type: ignore[arg-type]
                            if src_r in ptr_self_align:
                                int_self_align[lhs] = max(int_self_align.get(lhs, 0), ptr_self_align[src_r])
                    elif rhs_clean.startswith("inttoptr "):
                        cast_split = re.split(r"\bto\b", rhs_clean, maxsplit=1)
                        src_r = _trailing_reg(cast_split[0]) if len(cast_split) == 2 else (ops[0] if ops else None)
                        if src_r and src_r in int_ptr_origins:
                            ptr_origins.setdefault(lhs, set()).update(int_ptr_origins[src_r])
                            ptr_const_off[lhs] = None
                        if src_r and src_r in int_self_align:
                            ptr_self_align[lhs] = max(ptr_self_align.get(lhs, 0), int_self_align[src_r])
                    elif rhs_clean.startswith("phi "):
                        for r_p in ops:
                            if r_p in ptr_origins:
                                ptr_origins.setdefault(lhs, set()).update(ptr_origins[r_p])
                            if r_p in int_ptr_origins:
                                int_ptr_origins.setdefault(lhs, set()).update(int_ptr_origins[r_p])
                        ptr_const_off[lhs] = None
                        if ops and all(_is_nan_safe_reg(r_p) for r_p in ops):
                            nan_checked.add(lhs)
                    elif rhs_clean.startswith("select "):
                        sel_parts = _split_top_level_commas_ir(rhs_clean)
                        cond_r_s = _trailing_reg(sel_parts[0]) if len(sel_parts) >= 3 else (ops[0] if ops else None)
                        if len(sel_parts) >= 3 and re.match(r"^i1\b", sel_parts[1].strip()):
                            # Boolean `SimplifyCFG` fold: `select i1 %c, i1 %t, i1 false` (`&&`) / `select i1 %c, i1 true, i1 %f` (`||`)
                            t_arm_s, f_arm_s = sel_parts[1].strip(), sel_parts[2].strip()
                            t_reg_b, f_reg_b = _trailing_reg(t_arm_s), _trailing_reg(f_arm_s)
                            c_true = true_align_guards.get(cond_r_s or "", {})
                            c_false = false_align_guards.get(cond_r_s or "", {})
                            if f_reg_b is None and re.search(r"\b(?:false|0)\s*$", f_arm_s) and t_reg_b:
                                comb_t = _merge_align_dict_max(c_true, true_align_guards.get(t_reg_b, {}))
                                if comb_t:
                                    true_align_guards[lhs] = comb_t
                            elif t_reg_b is None and re.search(r"\b(?:true|1|-1)\s*$", t_arm_s) and f_reg_b:
                                comb_f = _merge_align_dict_max(c_false, false_align_guards.get(f_reg_b, {}))
                                if comb_f:
                                    false_align_guards[lhs] = comb_f
                            elif t_reg_b is None and re.search(r"\b(?:false|0)\s*$", t_arm_s) and f_reg_b:
                                comb_t = _merge_align_dict_max(c_false, true_align_guards.get(f_reg_b, {}))
                                if comb_t:
                                    true_align_guards[lhs] = comb_t
                            elif f_reg_b is None and re.search(r"\b(?:true|1|-1)\s*$", f_arm_s) and t_reg_b:
                                comb_f = _merge_align_dict_max(c_true, false_align_guards.get(t_reg_b, {}))
                                if comb_f:
                                    false_align_guards[lhs] = comb_f
                        if len(sel_parts) >= 3:
                            t_val_r, f_val_r = _trailing_reg(sel_parts[1]), _trailing_reg(sel_parts[2])
                            val_ops = [r_v for r_v in (t_val_r, f_val_r) if r_v]
                            has_nonreg_arm = len(val_ops) < 2
                            # Bounce-buffer `select i1 %is_aligned, ptr %p, ptr %stack_bounce`: compute guaranteed minimum arm alignment
                            c_tg = true_align_guards.get(cond_r_s or "", {})
                            c_fg = false_align_guards.get(cond_r_s or "", {})

                            def _arm_guaranteed_align(arm_r: str | None, guard_map: dict[str, int]) -> int:
                                if arm_r is None:
                                    return 0
                                if arm_r in ptr_self_align:
                                    return ptr_self_align[arm_r]
                                if arm_r not in ptr_origins:
                                    # Non-parameter pointer (e.g. aligned stack `alloca` bounce buffer)
                                    return 64
                                direct_g = guard_map.get(arm_r, 0)
                                c_off = ptr_const_off.get(arm_r)
                                best_orig = min(
                                    (
                                        guard_map.get(pr, 0)
                                        if (c_off is None or (guard_map.get(pr, 0) > 0 and c_off % guard_map.get(pr, 1) == 0))
                                        else 0
                                    )
                                    for pr in ptr_origins[arm_r]
                                )
                                return max(direct_g, best_orig)

                            if t_val_r and f_val_r and (t_val_r in ptr_origins or f_val_r in ptr_origins):
                                min_sel_al = min(_arm_guaranteed_align(t_val_r, c_tg), _arm_guaranteed_align(f_val_r, c_fg))
                                if min_sel_al >= 8:
                                    ptr_self_align[lhs] = max(ptr_self_align.get(lhs, 0), min_sel_al)
                        else:
                            val_ops = ops[1:] if len(ops) >= 3 else ops
                            has_nonreg_arm = False
                        for r_s in val_ops:
                            if r_s in ptr_origins:
                                ptr_origins.setdefault(lhs, set()).update(ptr_origins[r_s])
                            if r_s in int_ptr_origins:
                                int_ptr_origins.setdefault(lhs, set()).update(int_ptr_origins[r_s])
                        ptr_const_off[lhs] = None
                        if val_ops and not has_nonreg_arm and all(_is_nan_safe_reg(r_s) for r_s in val_ops):
                            nan_checked.add(lhs)
                    elif rhs_clean.startswith(("add ", "sub ", "or ", "and ", "xor ", "shl ", "lshr ", "ashr ", "zext ", "sext ", "trunc ", "extractelement ", "insertelement ")):
                        for r_i in ops:
                            if r_i in int_ptr_origins:
                                int_ptr_origins.setdefault(lhs, set()).update(int_ptr_origins[r_i])
                            if r_i in fp_bitcast_origins:
                                fp_bitcast_origins.setdefault(lhs, set()).update(fp_bitcast_origins[r_i])
                        # Propagate exact low-bit equivalence ONLY across widening/trunc(>=8b) and constant integer `add`/`sub`
                        if rhs_clean.startswith(("zext ", "sext ")) and len(ops) == 1 and ops[0] in align_equiv_int:
                            align_equiv_int.setdefault(lhs, set()).update(align_equiv_int[ops[0]])
                        elif rhs_clean.startswith("trunc ") and len(ops) == 1 and ops[0] in align_equiv_int and re.search(r"\bto\s+i(?:8|16|32|64)\b", rhs_clean):
                            align_equiv_int.setdefault(lhs, set()).update(align_equiv_int[ops[0]])
                        elif rhs_clean.startswith(("add ", "sub ")) and len(ops) == 1 and ops[0] in align_equiv_int:
                            arith_parts = _split_top_level_commas_ir(rhs_clean)
                            if len(arith_parts) == 2 and _trailing_reg(arith_parts[0]) == ops[0]:
                                cm_a = trailing_int_re.search(arith_parts[1])
                                if cm_a:
                                    delta = int(cm_a.group(1)) * (1 if rhs_clean.startswith("add ") else -1)
                                    for p_eq, off_eq in align_equiv_int[ops[0]]:
                                        align_equiv_int.setdefault(lhs, set()).add((p_eq, off_eq + delta))

                        if rhs_clean.startswith("or ") and not re.match(r"^or\s+(?:disjoint\s+)?i1\b", rhs_clean):
                            for r_or in ops:
                                pairs_or = align_equiv_int.get(r_or, set()) | or_low_bits.get(r_or, set())
                                if pairs_or:
                                    or_low_bits.setdefault(lhs, set()).update(pairs_or)
                        elif rhs_clean.startswith(("zext ", "sext ", "trunc ")) and len(ops) == 1 and ops[0] in or_low_bits:
                            or_low_bits.setdefault(lhs, set()).update(or_low_bits[ops[0]])
                        low_bits = (align_equiv_int.get(ops[0]) or or_low_bits.get(ops[0])) if ops else None

                        if rhs_clean.startswith("and "):
                            if re.match(r"^and\s+i1\b", rhs_clean) and len(ops) >= 2:
                                comb_t = _merge_align_dict_max(
                                    true_align_guards.get(ops[0], {}), true_align_guards.get(ops[1], {})
                                )
                                if comb_t:
                                    true_align_guards[lhs] = comb_t
                                comb_f = _merge_align_dict_min_inter(
                                    false_align_guards.get(ops[0], {}), false_align_guards.get(ops[1], {})
                                )
                                if comb_f:
                                    false_align_guards[lhs] = comb_f
                            elif ops:
                                bw_m = re.match(r"^and\s+i(\d+)\b", rhs_clean)
                                bw_v = int(bw_m.group(1)) if bw_m else 64
                                mask_m = re.search(r",\s*(-?\d+)\s*$", rhs_clean)
                                if mask_m:
                                    mask_v = int(mask_m.group(1))
                                    if mask_v > 0 and low_bits:
                                        align_v = mask_v + 1
                                        if (align_v & mask_v) == 0:
                                            valid_ptrs = {
                                                p_eq for p_eq, off_eq in low_bits
                                                if (off_eq % align_v) == 0
                                            }
                                            if valid_ptrs:
                                                and_align_regs[lhs] = (valid_ptrs, align_v)
                                    hi_al = _high_mask_alignment(mask_v, bw_v)
                                    if hi_al >= 8:
                                        int_self_align[lhs] = max(int_self_align.get(lhs, 0), hi_al)
                        elif rhs_clean.startswith("or ") and re.match(r"^or\s+i1\b", rhs_clean) and len(ops) >= 2:
                            comb_f = _merge_align_dict_max(
                                false_align_guards.get(ops[0], {}), false_align_guards.get(ops[1], {})
                            )
                            if comb_f:
                                false_align_guards[lhs] = comb_f
                            comb_t = _merge_align_dict_min_inter(
                                true_align_guards.get(ops[0], {}), true_align_guards.get(ops[1], {})
                            )
                            if comb_t:
                                true_align_guards[lhs] = comb_t
                        elif rhs_clean.startswith("xor ") and re.match(r"^xor\s+i1\b", rhs_clean) and len(ops) == 1 and re.search(r",\s*(?:true|1|-1)\s*$", rhs_clean):
                            if ops[0] in true_align_guards:
                                false_align_guards[lhs] = dict(true_align_guards[ops[0]])
                            if ops[0] in false_align_guards:
                                true_align_guards[lhs] = dict(false_align_guards[ops[0]])
                        elif rhs_clean.startswith("shl ") and low_bits:
                            sh_m = re.match(r'^shl\s+(?:nuw\s+|nsw\s+)*i(32|64)\s+%(?:"[^"]+"|[A-Za-z0-9_$.]+),\s*(\d+)\s*$', rhs_clean)
                            if sh_m:
                                bw, sh_v = int(sh_m.group(1)), int(sh_m.group(2))
                                if 0 < sh_v < bw:
                                    align_v = 1 << (bw - sh_v)
                                    valid_ptrs = {
                                        p_eq for p_eq, off_eq in low_bits
                                        if (off_eq % align_v) == 0
                                    }
                                    if valid_ptrs:
                                        and_align_regs[lhs] = (valid_ptrs, align_v)
                        elif rhs_clean.startswith("extractelement ") and ops:
                            fp_roots.setdefault(lhs, {lhs}).update({ops[0]} | fp_roots.get(ops[0], set()))
                            if _is_nan_safe_reg(ops[0]):
                                nan_checked.add(lhs)
                        elif rhs_clean.startswith("insertelement "):
                            ins_parts = _split_top_level_commas_ir(rhs_clean)
                            vec_base_r = _trailing_reg(ins_parts[0]) if len(ins_parts) >= 2 else None
                            sc_ins_r = _trailing_reg(ins_parts[1]) if len(ins_parts) >= 2 else None
                            for r_ie in (vec_base_r, sc_ins_r):
                                if r_ie:
                                    fp_roots.setdefault(lhs, {lhs}).update({r_ie} | fp_roots.get(r_ie, set()))
                            base_ok = (vec_base_r is None) or _is_nan_safe_reg(vec_base_r)
                            sc_ok = (sc_ins_r is None) or _is_nan_safe_reg(sc_ins_r)
                            if base_ok and sc_ok and (vec_base_r is not None or sc_ins_r is not None):
                                nan_checked.add(lhs)
                    elif rhs_clean.startswith("shufflevector "):
                        shuf_parts = _split_top_level_commas_ir(rhs_clean)
                        vec_regs = [
                            r_sv for r_sv in (
                                _trailing_reg(shuf_parts[0]) if len(shuf_parts) >= 1 else None,
                                _trailing_reg(shuf_parts[1]) if len(shuf_parts) >= 2 else None,
                            )
                            if r_sv
                        ]
                        for r_sv in vec_regs:
                            fp_roots.setdefault(lhs, {lhs}).update({r_sv} | fp_roots.get(r_sv, set()))
                        if vec_regs and all(_is_nan_safe_reg(r_sv) for r_sv in vec_regs):
                            nan_checked.add(lhs)
                    elif rhs_clean.startswith(("fpext ", "fptrunc ", "fneg ")):
                        if ops:
                            fp_roots.setdefault(lhs, {lhs}).update({ops[0]} | fp_roots.get(ops[0], set()))
                            if _is_nan_safe_reg(ops[0]):
                                nan_checked.add(lhs)
                    elif nan_passthrough_intrinsic_re.search(rhs_clean):
                        open_p_f = rhs_clean.find("(")
                        arg_sub_f = rhs_clean[open_p_f:] if open_p_f >= 0 else rhs_clean
                        arg_regs_f = [r for r in reg_re.findall(arg_sub_f) if r[1:].strip('"') not in label_set]
                        if arg_regs_f:
                            fp_roots.setdefault(lhs, {lhs}).update({arg_regs_f[0]} | fp_roots.get(arg_regs_f[0], set()))
                            if _is_nan_safe_reg(arg_regs_f[0]):
                                nan_checked.add(lhs)

                    if rhs_clean.startswith("icmp "):
                        ic_m = re.match(
                            r'^icmp\s+(eq|ne|ult|ugt)\s+i\d+\s+(%(?:"[^"]+"|[A-Za-z0-9_$.]+)),\s*(0|1|false|true)\b',
                            rhs_clean,
                        )
                        if ic_m:
                            pred_ic, op_ic, lit_ic = ic_m.group(1), ic_m.group(2), ic_m.group(3)
                            if op_ic in and_align_regs:
                                bufs_a, al_bytes = and_align_regs[op_ic]
                                g_map = {p_a: al_bytes for p_a in bufs_a}
                                if (pred_ic == "eq" and lit_ic == "0") or (pred_ic == "ult" and lit_ic == "1"):
                                    true_align_guards[lhs] = _merge_align_dict_max(true_align_guards.get(lhs, {}), g_map)
                                elif (pred_ic == "ne" and lit_ic == "0") or (pred_ic == "ugt" and lit_ic == "0"):
                                    false_align_guards[lhs] = _merge_align_dict_max(false_align_guards.get(lhs, {}), g_map)
                            elif pred_ic in ("eq", "ne") and lit_ic in ("0", "false", "1", "true"):
                                inv_bool = (pred_ic == "eq" and lit_ic in ("0", "false")) or (pred_ic == "ne" and lit_ic in ("1", "true"))
                                if inv_bool:
                                    if op_ic in true_align_guards:
                                        false_align_guards[lhs] = dict(true_align_guards[op_ic])
                                    if op_ic in false_align_guards:
                                        true_align_guards[lhs] = dict(false_align_guards[op_ic])
                                else:
                                    if op_ic in true_align_guards:
                                        true_align_guards[lhs] = dict(true_align_guards[op_ic])
                                    if op_ic in false_align_guards:
                                        false_align_guards[lhs] = dict(false_align_guards[op_ic])
                        if nan_bitmask_re.search(rhs_clean):
                            for r_ic in ops:
                                if r_ic in fp_bitcast_origins:
                                    for fp_r in fp_bitcast_origins[r_ic]:
                                        _mark_nan_checked(fp_r)
                    elif rhs_clean.startswith("fcmp "):
                        # Under `-ffast-math` / `nnan`, `fcmp nnan uno` folds to `false`; only non-`nnan`/`fast` `uno`/`ord` survives!
                        fc_m = re.match(r"^fcmp\s+((?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*)(uno|ord)\b", rhs_clean)
                        if fc_m and not any(fl in fc_m.group(1).split() for fl in ("fast", "nnan")):
                            for r_fc in ops:
                                _mark_nan_checked(r_fc)

                if "@llvm.is.fpclass" in rhs_clean:
                    fpc_m = re.search(r"@llvm\.is\.fpclass\.[^(]+\((.+),\s*i\d+\s+(-?\d+)\s*\)", rhs_clean)
                    if fpc_m and (int(fpc_m.group(2)) & 3) != 0:
                        for r_nan in reg_re.findall(fpc_m.group(1)):
                            if r_nan[1:].strip('"') not in label_set:
                                _mark_nan_checked(r_nan)
        snap_after = (
            sum(len(v) for v in ptr_origins.values()),
            sum(len(v) for v in int_ptr_origins.values()),
            sum(len(v) for v in align_equiv_int.values()),
            sum(len(v) for v in or_low_bits.values()),
            len(ptr_self_align),
            len(int_self_align),
            len(and_align_regs),
            sum(len(v) for v in true_align_guards.values()),
            sum(len(v) for v in false_align_guards.values()),
            len(nan_checked),
            sum(len(v) for v in fp_roots.values()),
            sum(len(v) for v in fp_bitcast_origins.values()),
        )
        if snap_after == snap_before:
            break

    # 2. Infer base element alignment for opaque `ptr` parameters lacking explicit `align K` or source info
    direct_base_align: dict[str, int] = {}
    candidate_offset_align: dict[str, int] = {}
    for b in blocks:
        for ins in block_insns[b]:
            lm = re.match(r'^(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*=\s*(.+)$', ins)
            rhs = lm.group(2) if lm else ins
            rhs_clean = _strip_ir_metadata(rhs)
            if rhs_clean.startswith("getelementptr"):
                gm = gep_ty_re.match(rhs_clean)
                gep_parts = _split_top_level_commas_ir(rhs_clean)
                base_g = _trailing_reg(gep_parts[1]) if len(gep_parts) >= 2 else None
                if gm and base_g and base_g in ptr_origins:
                    g_ty = gm.group(1).strip()
                    if g_ty.startswith(("%", "{", "[")) or len(gep_parts) > 3:
                        # Aggregate struct/array GEP: base is a struct/aggregate pointer, not a flat scalar slice
                        for p_reg in ptr_origins[base_g]:
                            if param_explicit_align.get(p_reg) is None:
                                excluded_params.add(p_reg)
                    elif g_ty != "i8" and g_ty in _IR_SCALAR_BYTES and _IR_SCALAR_BYTES[g_ty] <= 8:
                        eb_g = _IR_SCALAR_BYTES[g_ty]
                        for p_reg in ptr_origins[base_g]:
                            if param_explicit_align.get(p_reg) is None and p_reg not in excluded_params:
                                candidate_offset_align[p_reg] = min(candidate_offset_align.get(p_reg, eb_g), eb_g)
            elif rhs_clean.startswith("load ") or ins.startswith("store "):
                m_ls = load_re.match(rhs_clean) if rhs_clean.startswith("load ") else store_re.match(_strip_ir_metadata(ins))
                if m_ls:
                    ls_ty, p_ptr = m_ls.group(1).strip(), m_ls.group(2)
                    nb_ls, lanes_ls = _ir_type_bytes_and_lanes(ls_ty)
                    al_m = align_attr_re.search(rhs if rhs_clean.startswith("load ") else ins)
                    ls_al = int(al_m.group(1)) if al_m else _ir_type_abi_align(ls_ty)
                    if p_ptr in param_disp_name and param_explicit_align.get(p_ptr) is None:
                        direct_base_align[p_ptr] = max(direct_base_align.get(p_ptr, 0), ls_al)
                    if lanes_ls == 1 and nb_ls <= 8 and ls_al <= 8 and p_ptr in ptr_origins:
                        for p_reg in ptr_origins[p_ptr]:
                            if param_explicit_align.get(p_reg) is None and p_reg not in excluded_params:
                                candidate_offset_align[p_reg] = min(candidate_offset_align.get(p_reg, ls_al), ls_al)
                    elif lanes_ls >= 2 and ls_al <= 8 and p_ptr in ptr_origins:
                        for p_reg in ptr_origins[p_ptr]:
                            if param_explicit_align.get(p_reg) is None and p_reg not in excluded_params:
                                candidate_offset_align[p_reg] = min(candidate_offset_align.get(p_reg, ls_al), ls_al)
                    else:
                        tb_m = tbaa_attr_re.search(rhs if rhs_clean.startswith("load ") else ins)
                        if tb_m and tb_m.group(1) in scalar_tbaa_bytes and tb_m.group(1) not in char_tbaa_ids and p_ptr in ptr_origins:
                            tb_b = scalar_tbaa_bytes[tb_m.group(1)]
                            for p_reg in ptr_origins[p_ptr]:
                                if param_explicit_align.get(p_reg) is None and p_reg not in excluded_params:
                                    candidate_offset_align[p_reg] = min(candidate_offset_align.get(p_reg, tb_b), tb_b)

    inferred_param_align: dict[str, int] = {
        reg: al for reg, al in param_explicit_align.items() if al is not None and reg not in excluded_params
    }
    for p_reg, cand_al in candidate_offset_align.items():
        if p_reg not in inferred_param_align and p_reg not in excluded_params:
            # Never let an interior struct field load (`p_ptr != p_reg`) downgrade a direct base load (`p_ptr == p_reg`)
            inferred_param_align[p_reg] = max(cand_al, direct_base_align.get(p_reg, 0))

    # 3. Compute CFG-dominator-verified `(ptr & mask) == 0` alignment guards per basic block and CFG edge
    block_guarded: dict[str, dict[str, int]] = {b: {} for b in blocks}
    edge_guarded: dict[tuple[str, str], dict[str, int]] = {}
    for b_br in blocks:
        insns_br = block_insns[b_br]
        if not insns_br:
            continue
        term = _strip_ir_metadata(insns_br[-1])
        cond_m = re.match(r'^br\s+i1\s+(%(?:"[^"]+"|[A-Za-z0-9_$.]+)),', term)
        if not cond_m:
            continue
        lbls = _IR_TARGET.findall(term)
        cond_r = cond_m.group(1)
        if len(lbls) != 2 or lbls[0] == lbls[1]:
            continue
        for arm_idx, g_dict in ((0, true_align_guards.get(cond_r, {})), (1, false_align_guards.get(cond_r, {}))):
            if not g_dict:
                continue
            aligned_succ = lbls[arm_idx]
            if aligned_succ not in label_set:
                continue
            edge_guarded[(b_br, aligned_succ)] = _merge_align_dict_max(
                edge_guarded.get((b_br, aligned_succ), {}), g_dict
            )
            succ_preds = preds.get(aligned_succ, set())
            if not succ_preds or not all(p == b_br or aligned_succ in dom.get(p, set()) for p in succ_preds):
                continue
            for blk_t in blocks:
                if aligned_succ in dom.get(blk_t, set()):
                    block_guarded[blk_t] = _merge_align_dict_max(block_guarded[blk_t], g_dict)

    # `llvm.assume` is the programmer's promise (`__builtin_assume_aligned`, `__builtin_assume((p & 15) == 0)`)
    for b_as in blocks:
        promised: dict[str, int] = {}
        for ins in block_insns[b_as]:
            as_m = re.search(r"@llvm\.assume\(i1\s+(?:noundef\s+)?([^)\s]+)\)", ins)
            if not as_m:
                continue
            promised = _merge_align_dict_max(promised, true_align_guards.get(as_m.group(1), {}))
            # A third operand is an offset: `ptr - offset` is aligned, not `ptr`.
            for reg_as, al_as in re.findall(
                r'"align"\(ptr(?:\s+addrspace\(\d+\))?\s+(%(?:"[^"]+"|[A-Za-z0-9_$.]+)),\s*i\d+\s+(\d+)(?:,\s*i\d+\s+0)?\)', ins
            ):
                promised = _merge_align_dict_max(promised, {reg_as: int(al_as)})
        if promised:
            for blk_t in blocks:
                if b_as in dom.get(blk_t, set()):
                    block_guarded[blk_t] = _merge_align_dict_max(block_guarded[blk_t], promised)

    # Upgrade bounce-buffer `phi` pointers (`phi ptr [%p, %aligned_pred], [%stack_buf, %copy_pred]`) when every arm is aligned
    for phi_bb, phi_lhs, phi_arms in phi_defs:
        if phi_lhs not in ptr_origins or not phi_arms:
            continue
        arm_aligns: list[int] = []
        for arm_r, pred_bb in phi_arms:
            if arm_r is None:
                arm_aligns.append(0)
                continue
            if arm_r in ptr_self_align:
                arm_aligns.append(ptr_self_align[arm_r])
                continue
            if arm_r not in ptr_origins:
                arm_aligns.append(64)
                continue
            eg = _merge_align_dict_max(block_guarded.get(pred_bb, {}), edge_guarded.get((pred_bb, phi_bb), {}))
            direct_eg = eg.get(arm_r, 0)
            c_off = ptr_const_off.get(arm_r)
            orig_eg = min(
                (eg.get(pr, 0) if (c_off is None or (eg.get(pr, 0) > 0 and c_off % eg.get(pr, 1) == 0)) else 0)
                for pr in ptr_origins[arm_r]
            )
            arm_aligns.append(max(direct_eg, orig_eg))
        if arm_aligns and min(arm_aligns) >= 8:
            ptr_self_align[phi_lhs] = max(ptr_self_align.get(phi_lhs, 0), min(arm_aligns))

    # 4. Scan loads/stores and NaN-absorbing FP intrinsics
    unaligned_out: list[dict[str, Any]] = []
    seen_oa: set[tuple[Any, ...]] = set()
    nan_ops_seen: set[str] = set()

    for b in blocks:
        local_guard = block_guarded.get(b, {})
        for ins in block_insns[b]:
            lm = re.match(r'^(%(?:"[^"]+"|[A-Za-z0-9_$.]+))\s*=\s*(.+)$', ins)
            rhs = lm.group(2) if lm else ins
            rhs_clean = _strip_ir_metadata(rhs)

            nm = nan_intrinsic_re.search(rhs_clean)
            if nm:
                open_p = rhs_clean.find("(", nm.start())
                arg_sub = rhs_clean[open_p:] if open_p >= 0 else rhs_clean
                arg_regs = [r for r in reg_re.findall(arg_sub) if r[1:].strip('"') not in label_set]
                if not arg_regs or any(not _is_nan_safe_reg(r) for r in arg_regs):
                    raw_op = nm.group(1)
                    nan_ops_seen.add("fmax" if "max" in raw_op else "fmin")

            is_load = rhs_clean.startswith("load ")
            is_store = ins.startswith("store ")
            if not (is_load or is_store):
                continue
            m_ls = load_re.match(rhs_clean) if is_load else store_re.match(_strip_ir_metadata(ins))
            if not m_ls:
                continue
            val_ty, ptr_r = m_ls.group(1).strip(), m_ls.group(2)
            nbytes, lanes = _ir_type_bytes_and_lanes(val_ty)
            al_m = align_attr_re.search(rhs if is_load else ins)
            req_align = int(al_m.group(1)) if al_m else _ir_type_abi_align(val_ty)
            # LLVM narrows a vector load to the lanes used but keeps its alignment: `load i32, align 16`.
            narrowed = lanes < 2 and nbytes < 8 and req_align >= 16
            if lanes < 2 and nbytes < 8 and not narrowed:
                continue
            if ptr_self_align.get(ptr_r, 0) >= req_align or local_guard.get(ptr_r, 0) >= req_align:
                continue
            c_off_ptr = ptr_const_off.get(ptr_r)
            for p_reg in sorted(ptr_origins.get(ptr_r, ())):
                decl_align = inferred_param_align.get(p_reg)
                if decl_align is None or decl_align >= 16:
                    continue
                if narrowed and param_explicit_align.get(p_reg) is None:
                    continue  # only a guess at the element type: could be a field of an aligned struct
                # A base-pointer alignment guard on `p_reg` does NOT protect a constant non-multiple GEP like `p + 4`!
                base_guard_al = local_guard.get(p_reg, 0)
                if c_off_ptr is not None and (c_off_ptr % req_align) != 0:
                    base_guard_al = 0
                if req_align > decl_align and (nbytes > decl_align or narrowed) and base_guard_al < req_align:
                    p_name = param_disp_name.get(p_reg, p_reg)
                    op_kind = "load" if is_load else "store"
                    key_oa = (p_name, op_kind, val_ty, req_align, decl_align)
                    if key_oa not in seen_oa:
                        seen_oa.add(key_oa)
                        unaligned_out.append({
                            "parameter": p_name,
                            "op": op_kind,
                            "ir_type": val_ty,
                            "required_align": req_align,
                            "declared_elem_bytes": decl_align,
                        })

    # Strictest first: compilers order the same loads differently.
    unaligned_out.sort(key=lambda u: -u["required_align"])
    return unaligned_out, sorted(nan_ops_seen)


def _ir_cfg(body_lines: list[str]):
    # Parse basic blocks and terminator edges
    blocks: list[str] = []
    block_insns: dict[str, list[str]] = {}
    cur_bb = "entry"
    blocks.append(cur_bb)
    block_insns[cur_bb] = []

    label_re = re.compile(r'^' + _IR_LABEL + r':\s*(?:;.*)?$')

    for raw in body_lines:
        s = raw.strip()
        if not s or s.startswith(";"):
            continue
        lm = label_re.match(s)
        if lm:
            cur_bb = lm.group(1)
            if cur_bb not in block_insns:
                blocks.append(cur_bb)
                block_insns[cur_bb] = []
            continue
        block_insns[cur_bb].append(s)

    # Drop leading dummy `entry` if empty and another label opened immediately
    if len(blocks) > 1 and not block_insns["entry"]:
        blocks.pop(0)
        del block_insns["entry"]

    succs: dict[str, list[str]] = {b: [] for b in blocks}
    panic_blocks: set[str] = set()
    for b in blocks:
        insns = block_insns[b]
        for ins in insns:
            if any(p in ins for p in ("panic_bounds_check", "slice_index_len_fail", "slice_end_index_len_fail", "panic_nounwind")):
                panic_blocks.add(b)
        # A switch/invoke/callbr may span arbitrarily many lines. Read its
        # entire terminator, not a suffix that can omit the actual backedge.
        term_start = next((
            i for i, ins in enumerate(insns)
            if re.match(r"(?:%[^ ]+\s*=\s*)?(?:br|switch|indirectbr|invoke|callbr|catchswitch|catchret|cleanupret)\b", ins)
        ), None)
        if term_start is not None:
            succs[b] = list(dict.fromkeys(_IR_TARGET.findall(" ".join(insns[term_start:]))))

    return blocks, block_insns, succs, panic_blocks


_REGISTER = re.compile(r"%[\w.$]+")
_DIRECT_CALL = re.compile(r'\b(?:call|invoke)\b[^@]*@([\w.$]+)\((.*)\)')


def _caller_hints(functions, target):
    """Identical SSA arguments are a lead only. Pointees and global state may change."""
    repeated, invariant = [], []
    for caller, body in functions:
        if caller == target or not any("@" + target + "(" in line for line in body):
            continue
        blocks, instructions, edges, _ = _ir_cfg(body)
        sites = []
        for block in blocks:
            for line in instructions[block]:
                match = _DIRECT_CALL.search(line)
                if match and match[1] == target and line.startswith("%"):
                    sites.append((block, match[2]))
        if not sites:
            continue
        if len(set(args for _, args in sites)) < len(sites):
            repeated.append(caller)
        for _, _, nodes in _compute_natural_loops(blocks, edges)[3]:
            local = {line.split()[0] for b in nodes for line in instructions[b] if line.startswith("%")}
            if any(line.startswith("store ") for b in nodes for line in instructions[b]):
                continue
            if any(b in nodes and not local.intersection(_REGISTER.findall(args)) for b, args in sites):
                invariant.append(caller)
                break
    return repeated, invariant


_VALUE = r"(%[\w.$]+|@[\w.$]+|-?\d+|zeroinitializer|splat \(i\d+ -?\d+\)|<i\d+ [^<>]*>)"
_INT_TYPE = r"(?:i\d+|<(?:vscale x )?\d+ x i\d+>)"
_PTR_TYPE = r"(?:ptr|<(?:vscale x )?\d+ x ptr>)"
_IR_TYPE = r"((?:\[\d+ x )*(?:i\d+|half|bfloat|float|double|ptr)\]*|<(?:vscale x )?\d+ x (?:i\d+|half|bfloat|float|double|ptr)>)"
_BINARY = re.compile(rf"(add|sub|mul|shl|or disjoint|or) (?:n[us]w )*{_INT_TYPE} {_VALUE}, {_VALUE}(?:, !|$)")
# LLVM uses 32-bit and 64-bit forms of one `int` index, sometimes in the same loop.
_RESIZE = re.compile(rf"(?:sext|zext)(?: nneg)? {_INT_TYPE} {_VALUE} to |trunc (?:n[us]w )*i64 {_VALUE} to i32|"
                     rf"and i64 {_VALUE}, 4294967295(?:, !|$)")
_GEP = re.compile(rf"getelementptr (?:(?:inbounds|nuw|nusw) )*{_IR_TYPE}, {_PTR_TYPE} {_VALUE}((?:, {_INT_TYPE} {_VALUE})+)(?:, !|$)")
_RECORD = re.compile(rf"getelementptr (?:(?:inbounds|nuw|nusw) )*%(?:\"[^\"]*\"|[\w.$]+), ptr {_VALUE}, {_INT_TYPE} {_VALUE}")
_SPLAT = re.compile(r"shufflevector <[^<>]*> (%[\w.$]+), <[^<>]*> \w+, <[^<>]*> zeroinitializer")
_INSERT = re.compile(rf"insertelement <[^<>]*> (?:poison|undef), \w+ {_VALUE}, i\d+ 0(?:, !|$)")
_LOAD = re.compile(rf"load (?:atomic )?(?:volatile )?{_IR_TYPE}, ptr {_VALUE}")
_GATHER = re.compile(rf"(?:tail )?call (?:\w+ )*<(?:vscale x )?\d+ x (\w+)> @llvm\.masked\.gather[\w.]*\({_PTR_TYPE}(?: align \d+)? {_VALUE}")
_VSCALE = re.compile(r"(?:tail )?call [^@]*@llvm\.vscale\.i\d+\(\)(?:, !|$)")
_STEPVECTOR = re.compile(r"(?:tail )?call [^@]*@llvm\.(?:experimental\.)?stepvector\.[\w.]+\(\)(?:, !|$)")
_CALL = re.compile(r"(?:%\S+ = )?(?:(?:tail|musttail|notail) )?(?:call|invoke) (?!.*@llvm\.(?:prefetch|assume)\b)")
_POINTER_ARGUMENT = re.compile(r"[(,] ?ptr (?:[^,()]|\([^()]*\))*?(%[\w.$]+)")
_INCOMING = re.compile(rf"\[ {_VALUE}, %{_IR_LABEL} \]")


def _type_bytes(text: str) -> int:
    counts = re.findall(r"(\d+) x ", text)
    scalar = re.sub(r"^.* x |[\]>]", "", text)
    bits = int(scalar[1:]) if scalar[0] == "i" else {"half": 16, "bfloat": 16, "float": 32}.get(scalar, 64)
    return math.prod(map(int, counts)) * ((bits + 7) // 8)


_LANE = "<lane>"  # stands for the lane number in the terms of a vector's address


@dataclass(frozen=True)
class _Address:
    """The sum of `factor * product of values` over `terms`, plus `offset`."""
    terms: tuple[tuple[tuple[str, ...], int], ...] = ()
    offset: int = 0

    @classmethod
    def total(cls, parts, offset: int) -> _Address:
        terms = collections.Counter()
        for values, factor in parts:
            terms[tuple(sorted(values))] += factor
        return cls(tuple(sorted((k, v) for k, v in terms.items() if v)), offset)

    def plus(self, other: _Address, factor: int = 1) -> _Address:
        return self.total([*self.terms, *((values, count * factor) for values, count in other.terms)],
                          self.offset + other.offset * factor)

    def times(self, other: _Address) -> _Address | None:
        """None when the product is too large to be an index calculation."""
        mine, others = [*self.terms, ((), self.offset)], [*other.terms, ((), other.offset)]
        parts = [(x + y, m * n) for x, m in mine for y, n in others if x or y]
        if len(parts) > 24 or any(len(values) > 3 for values, _ in parts):
            return None
        return self.total(parts, self.offset * other.offset)

    def at_lane(self, lane: int) -> _Address:
        return self.total([(tuple(v for v in values if v != _LANE), count * lane ** values.count(_LANE))
                           for values, count in self.terms if values != (_LANE,)],
                          self.offset + lane * dict(self.terms).get((_LANE,), 0))


class _Addresses:
    """Express SSA integers and pointers as linear functions of values that cannot be followed further."""

    def __init__(self, ssa: dict[str, str], back_edges: dict[str, frozenset[str]]):
        self.ssa = ssa
        self.back_edges = back_edges  # phi -> blocks whose incoming value belongs to a later iteration
        self.known: dict[str, _Address | None] = {}

    def of(self, value: str, depth: int = 0) -> _Address | None:
        """None when a vector's lanes are not evenly spaced, or not known to be."""
        if value.startswith("@"):
            return _Address((((value,), 1),))
        if value.startswith("%"):
            if value not in self.known:
                self.known[value] = None if depth > 40 else self._instruction(value, depth + 1)
            return self.known[value]
        if value == "zeroinitializer":
            return _Address()
        numbers = [int(n) for n in re.findall(r"(?:^|i\d+ )(-?\d+)", value)]
        steps = {b - a for a, b in zip(numbers, numbers[1:])} or {0}
        if not numbers or len(steps) > 1 or value.startswith("<") and value.count(",") != len(numbers) - 1:
            return None
        return _Address.total([((_LANE,), steps.pop())], numbers[0])

    def _instruction(self, name: str, depth: int) -> _Address | None:
        text = self.ssa.get(name, "")
        itself = _Address((((name,), 1),))
        binary = _BINARY.match(text)
        if binary:
            left, right = self.of(binary[2], depth), self.of(binary[3], depth)
            if left is None or right is None:
                return None
            if binary[1] in ("add", "or disjoint"):
                return left.plus(right)
            if binary[1] == "sub":
                return left.plus(right, -1)
            if binary[1] == "or":  # LLVM before 18 does not say "disjoint"
                step = math.gcd(left.offset, *(count for _, count in left.terms))
                spare_bits = not right.terms and 0 <= right.offset < (step & -step)
                return left.plus(right) if spare_bits else self._opaque(name, text)
            if binary[1] == "mul":
                return left.times(right) or self._opaque(name, text)
            if not right.terms and 0 <= right.offset < 64:
                return _Address().plus(left, 1 << right.offset)
        resized = _RESIZE.match(text)
        if resized:
            return self.of(resized[resized.lastindex], depth)
        gep = _GEP.match(text)
        if gep:
            address, unit = self.of(gep[2], depth), gep[1]
            for index in re.findall(rf", {_INT_TYPE} {_VALUE}", gep[3]):
                part = self.of(index, depth)
                if address is None or part is None or not unit:
                    return None
                address = address.plus(part, _type_bytes(unit))
                inner = re.match(r"\[\d+ x (.*)\]$", unit)
                unit = inner[1] if inner else ""
            return address
        if _VSCALE.match(text):  # matches `_type_bytes` (`vscale = 1`), keeping SVE vector steps out of `striders`
            return _Address(offset=1)
        if _STEPVECTOR.match(text):
            return _Address((((_LANE,), 1),))
        splat = _SPLAT.match(text)
        if splat:
            insert = _INSERT.match(self.ssa.get(splat[1], ""))
            return self.of(insert[1], depth) if insert else None
        lane = re.match(r"extractelement <[^<>]*> (%[\w.$]+), i\d+ (\d+)", text)
        if lane:
            vector = self.of(lane[1], depth)
            return vector.at_lane(int(lane[2])) if vector else itself
        if re.match(r"phi <", text):
            # Lanes keep the spacing they start with: only phis stepped by a constant are used.
            starts = [self.of(value, depth) for value, block in _INCOMING.findall(text)
                      if block not in self.back_edges.get(name, ())]
            lanes = {tuple(t for t in start.terms if _LANE in t[0]) if start else None for start in starts}
            return itself.plus(_Address(lanes.pop())) if len(lanes) == 1 and None not in lanes else None
        return self._opaque(name, text)

    @staticmethod
    def _opaque(name: str, text: str) -> _Address | None:
        return None if re.match(r"(?:\w+ )*?<", text) else _Address((((name,), 1),))


def _load_patterns(block_insns, loops, header_phis) -> dict[str, Any]:
    """Steps between loads that use little of each cache line, and nested comparisons of two array elements.

    Report bytes per index unit, not bytes per unrolled iteration. Ignore addresses that also
    depend on something else the loop computes, such as `m[i][column[i]]`.
    """
    ssa, home = {}, {}
    for block, lines in block_insns.items():
        for line in lines:
            name, assign, rhs = line.partition(" = ")
            if assign and _REGISTER.fullmatch(name):
                ssa[name], home[name] = rhs, block
    regions = {h: frozenset(nodes) for h, _, nodes in loops}
    addresses = _Addresses(ssa, {name: regions.get(block, frozenset()) for name, block in home.items()})
    terms_read: dict[str, set] = {header: set() for header in regions}
    terms_passed: dict[str, set] = {header: set() for header in regions}
    counters: dict[str, str] = {}               # integer phi -> its loop
    pointers: dict[str, tuple[str, int]] = {}   # pointer phi -> its loop and bytes per iteration
    striders: dict[str, tuple[str, set]] = {}   # phi with a run-time step (`p += width`) -> its loop and that step
    for header, nodes in regions.items():
        for var, rhs in header_phis.get(header, []):
            values = [(addresses.of(value), block in nodes) for value, block in _INCOMING.findall(rhs)]
            steps = {v.offset if v and [t for t in v.terms if _LANE not in t[0]] == [((var,), 1)] else 0
                     for v, again in values if again}
            if not steps or 0 in steps:
                strides = {frozenset(t for t in v.terms if t != ((var,), 1)) if v and ((var,), 1) in v.terms else None
                           for v, again in values if again}
                stride = strides.pop() if len(strides) == 1 else None
                # Not backwards (`j -= gap` in shell sort) and not loaded inside the loop (`r += r->skip`).
                if stride and all(count > 0 and home.get(v) not in nodes for vs, count in stride for v in vs):
                    striders[var] = header, {v for vs, _ in stride for v in vs}
                continue
            if not rhs.startswith("ptr "):
                counters[var] = header
                continue
            if len(steps) == 1:
                pointers[var] = header, steps.pop()
            for start, again in values:  # `for x in row` reads along the row it starts from
                terms_read[header].update(start.terms if start and not again else ())

    def moves(values: tuple[str, ...], header: str) -> list[str]:
        return [value for value in values if home.get(value) in regions[header]]

    @functools.lru_cache(maxsize=None)
    def origins(pointer: str) -> tuple[set[tuple], set[tuple]]:
        """Where a pointer loop can start, through the phis around it, and the outer loops' indexes left out of that."""
        found, indexes, seen, todo = set(), set(), set(), [(pointer, 0)]
        while todo and len(seen) < 64:
            name, offset = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            for start in (addresses.of(value) for value, _ in _INCOMING.findall(ssa[name])):
                if start is None:
                    continue
                terms = tuple(t for t in start.terms if t[0][0] not in counters)
                indexes.update(t for t in start.terms if t not in terms)
                indexes.update(t for t in terms if t[0][0] in pointers)
                if len(terms) == 1 and terms[0][1] == 1 and ssa.get(terms[0][0][0], "").startswith(("phi ptr ", "phi i")):
                    todo.append((terms[0][0][0], offset + start.offset))
                else:
                    found.add((terms, offset + start.offset))
        return found, indexes

    def picks_column(terms, nodes: frozenset[str], width: set[str] = frozenset()) -> bool:
        """Whether an outer loop moves the address a little. A row width does not change in that loop."""
        for values, count in terms:
            if len(values) == 1 and values[0] in counters:
                region = regions[counters[values[0]]]
            elif len(values) == 1 and values[0] in pointers and nodes < regions[pointers[values[0]][0]]:
                region, count = regions[pointers[values[0]][0]], count * pointers[values[0]][1]
            else:
                continue
            if nodes <= region and abs(count) <= 64 and not any(home.get(v) in region for v in width):
                return True
        return False

    def steps_in(value: str, header: str) -> bool:
        """Whether the value is the loop's own index."""
        return header in (counters.get(value), pointers.get(value, ("",))[0], striders.get(value, ("",))[0])

    def loaded_from(value: str) -> _Address | None:
        load = _LOAD.match(ssa.get(value, ""))
        return addresses.of(load[2]) if load and load[1] == "ptr" else None

    def row_pointer(terms) -> str | None:
        """The loaded base of an address: `m[i]` in `m[i][j]` when each row is an array of its own."""
        return next((values[0] for values, count in terms if len(values) == 1 and count == 1 and loaded_from(values[0])), None)

    def walks_records(value: str, header: str) -> bool:
        """Whether the value is a pointer that the loop moves by whole structs (`for (auto &row : rows)`)."""
        again = [_RECORD.match(ssa.get(v, "")) for v, block in _INCOMING.findall(ssa[value]) if block in regions[header]]
        return bool(again) and all(
            record and record[1] == value and record[2].lstrip("-").isdigit() for record in again)

    def next_row(pointer: str, header: str) -> bool:
        """Whether the loop loads the pointer from the next element of an array each time."""
        todo, stepped = [loaded_from(pointer)], False
        for address in todo:
            if address is None:
                return False
            for value in moves(tuple(v for values, _ in address.terms for v in values), header):
                record = _RECORD.match(ssa.get(value, ""))
                if steps_in(value, header) or walks_records(value, header):
                    stepped = True
                elif len(todo) < 8 and (record or loaded_from(value)):  # `rows[i]->items`, or `m` loaded again
                    todo += [addresses.of(record[1]), addresses.of(record[2])] if record else [loaded_from(value)]
                else:
                    return False
        return stepped

    def depends_on(names: list[str], stops: set[str], header: str) -> bool:
        """Whether one of the names, as it was when the loop started, was computed from one of the stops."""
        todo = [value for name in names for value, block in (
            _INCOMING.findall(ssa[name]) if home.get(name) == header else [(name, "")]) if block not in regions[header]]
        seen = set()
        while todo and not stops & seen and len(seen) < 200:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                todo += _REGISTER.findall(ssa.get(name, ""))
        return bool(todo or stops & seen)

    def leaves_when_equal(comparison: str, rhs: str, header: str) -> bool:
        for line in block_insns[home[comparison]]:
            branch = re.match(rf"br i1 (%[\w.$]+), label %{_IR_LABEL}, label %{_IR_LABEL}", line)
            if branch and branch[1] == comparison:
                return branch[2 if rhs.startswith("icmp eq") else 3] not in regions[header]
        return False

    elements = {}  # loaded value -> (bytes per step, where that step starts, its loop, its counter)
    # (loop, bytes per step or None, address terms) -> {offset: (bytes read, vector lanes)}
    loads: dict[tuple, dict[int, tuple[int, int]]] = {}
    hops: dict[tuple, dict[int, tuple[int, int]]] = {}  # (loop, address of the row pointer, other terms) -> as `loads`
    innermost = {block: header for header in sorted(regions, key=lambda h: -len(regions[h])) for block in regions[header]}
    for block in innermost:
        for line in block_insns[block]:
            if _CALL.match(line):
                for pointer in _POINTER_ARGUMENT.findall(line):
                    address = addresses.of(pointer)
                    terms_passed[innermost[block]].update(address.terms if address else ())
    for name, rhs in ssa.items():
        header = innermost.get(home[name])
        gather = _GATHER.match(rhs) if header is not None else None
        match = gather or (_LOAD.match(rhs) if header is not None else None)
        address = addresses.of(match[2]) if match else None
        if address is None:
            continue
        terms_read[header].update(address.terms)
        indexes = [(values, count) for values, count in address.terms if any(v in counters for v in values)]
        if len(indexes) == 1 and len(indexes[0][0]) == 1:
            (index,), item = indexes[0]
            rest = tuple(t for t in address.terms if t != indexes[0])
            elements[name] = abs(item), {(rest, address.offset)}, counters[index], index
        elif len(address.terms) == 1 and address.terms[0][0][0] in pointers:
            loop, item = pointers[address.terms[0][0][0]]
            starts = {(terms, offset + address.offset) for terms, offset in origins(address.terms[0][0][0])[0]}
            elements[name] = abs(item), starts, loop, address.terms[0][0][0]

        moving = [(moves(values, header), values, count) for values, count in address.terms if moves(values, header)]
        lanes = re.match(r"<(?:vscale x )?(\d+) x", match[1])
        size = _type_bytes(match[1]), int(lanes[1]) if lanes else 0
        row = row_pointer(address.terms)
        if row and [vs for vs, _, _ in moving] == [[row]] and next_row(row, header):
            if ((row,), 1) not in terms_passed[header]:
                others = tuple(t for t in address.terms if t[0] != (row,))
                hops.setdefault((header, loaded_from(row), others), {})[address.offset] = size
            continue
        if any(len(vs) != 1 or not steps_in(vs[0], header) for vs, _, _ in moving):
            continue
        across = [(values, count) for values, count in address.terms if _LANE in values] if gather else [
            (values, count) for _, values, count in moving]
        if len(across) != 1:
            continue
        values, count = across[0]
        step = None if len(values) > 1 or values[0] in striders else abs(count * pointers[values[0]][1] if values[0] in pointers else count)
        offset = address.offset % step if step else address.offset
        read = loads.setdefault((header, step, address.terms), {})
        read[offset] = max(read.get(offset, size), size)

    rows, records, runtime, separate = set(), set(), False, False
    for header, nodes in regions.items():
        groups = []
        for (h, step, terms), read in loads.items():
            if h == header:
                if any(v in pointers for values, _ in terms for v in moves(values, header)):
                    step, read = _undo_unrolling(step, read)
                groups.append((step, terms, _reads_whole_lines(step, read)))
        # A load per row is no column walk when an inner loop, a callee (`memcpy(out, m[i], n)`)
        # or an unrolled loop also uses the same rows.
        along = {term for other in regions if regions[other] < nodes for term in terms_read[other] | terms_passed[other]}
        along |= terms_passed[header]
        along.update(term for _, terms, whole in groups if whole for term in terms)
        nested = any(other < nodes for other in regions.values())
        for step, terms, whole in groups:
            moving = {term for term in terms if moves(term[0], header)}
            if whole or moving & along:
                continue
            # Left over: the array, and what else picks the item. The lanes of a gather step with this
            # loop's counter, or are all of an inner loop that was unrolled away.
            lanes = [(tuple(v for v in values if v != _LANE), count) for values, count in terms if _LANE in values]
            other = [(values, count) for values, count in terms if _LANE not in values and (
                (values, count) not in moving or values[0] in pointers
                or lanes and (tuple(v for v in values if home.get(v) not in nodes), count) not in lanes)]
            if step is None:
                # `x[i * step]` often has a step of 1. `m[i * width + j]` is a matrix when an outer loop moves `j`,
                # unless that is the width, as in `sieve[i * j + 2 * j]`.
                moved = [(v, count) for values, count in moving for v in values]
                width = {v for v, _ in moved if home.get(v) not in nodes}
                for v, count in moved:
                    if v in striders:
                        width |= striders[v][1]
                        other += [(values, n * count) for values, n in origins(v)[1]]
                runtime |= picks_column(other, nodes, width)
                continue
            # Swapping with a loop that takes even larger steps would not help.
            other = [(values, count) for values, count in other if not (
                values[0] in counters and nodes <= regions[counters[values[0]]] and abs(count) >= step)]
            if len(other) > 1 or any(
                    v in pointers and picks_column(origins(v)[1], nodes) for (v, *_), _ in moving):
                rows.add(step)
            elif not nested:
                # With no second index (`m[i][i]`, `items[i].size`) nothing says that another order exists.
                records.add(step)
    for (header, _, terms), read in hops.items():
        # One load per row costs little next to an inner loop that does the row's work (above: or a call).
        nodes = regions[header]
        separate |= (not any(other < nodes for other in regions.values())
                     and not _reads_whole_lines(None, read) and picks_column(terms, nodes))
    pairwise = search = False
    for name, rhs in ssa.items():
        if rhs.startswith(("icmp eq ", "icmp ne ")):
            pair = sorted((r for r in _REGISTER.findall(rhs) if r in elements), key=lambda r: len(regions[elements[r][2]]))
            if len(pair) == 2 and regions[elements[pair[0]][2]] < regions[elements[pair[1]][2]]:
                (a, first, inner, counter), (b, second, _, outer) = (elements[r] for r in pair)
                # `a[i]` and `a[j + 1]` share an array. Further apart they may be two arrays in one object.
                pairwise |= any(p == q and abs(m - n) in (0, min(a, b)) for p, m in first for q, n in second)
                # Not when each item has its own short list (a hash bucket, a row of a graph),
                # or the loop goes on from where it last stopped (a merge).
                array = [v for terms, _ in first for values, _ in terms for v in values]
                search = search or leaves_when_equal(name, rhs, inner) and not depends_on(
                    [counter, *array], {outer, counter}, inner)
    return {"load_index_scales": sorted(rows), "record_steps": sorted(records), "runtime_row_step": runtime, "row_pointer_step": separate,
            "pairwise_scan": pairwise, "nested_search": search and not pairwise}


def _undo_unrolling(step: int, read: dict[int, tuple[int, int]]) -> tuple[int, dict[int, tuple[int, int]]]:
    """The smallest step after which a pointer loop's loads repeat, and the loads of one such step."""
    for copies in range(min(len(read), 64), 1, -1):
        once = step // copies
        if step % copies == 0 and all(read.get((offset + once) % step) == size for offset, size in read.items()):
            return once, {offset: size for offset, size in read.items() if offset < once}
    return step, read


def _reads_whole_lines(step: int | None, read: dict[int, tuple[int, int]]) -> bool:
    """Blocked loops and unrolled rows use most of every cache line they touch, or already read vectors along the row.

    Eight single values in a row count as a vector if the step is a run-time value: a block of that many columns.
    """
    touched, end = 0, None
    lanes, lanes_end = 0, None  # of vectors that follow each other
    for offset, (size, count) in sorted(read.items()):
        if end is None or offset + size > end:
            touched, end = touched + 64, max(offset, end or offset) + 64
        lanes, lanes_end = (lanes if offset == lanes_end else 0) + (count or step is None), offset + size
        if lanes >= 8:
            return True
    return 2 * sum(size for size, _ in read.values()) >= min(step or touched, touched)


def analyze_ir_function(
    ir_txt: str, target_fn: str, *, file_stem_hint: str = "",
    source_span: tuple[Path, int, int] | None = None,
    c_param_aligns: dict[int | str, int] | None = None,
) -> dict[str, Any]:
    """Analyze the matching LLVM IR function for loops, SIMD width, bounds-checks, and load-to-addr chains."""
    all_funcs_with_sig = funcs_with_sig = _extract_ir_functions_with_sig(ir_txt)
    all_funcs = [(symbol, body) for symbol, _, body in all_funcs_with_sig]
    if source_span is not None:
        allowed = _ir_symbols_in_source_span(ir_txt, *source_span)
        funcs_with_sig = [(symbol, sig, body) for symbol, sig, body in funcs_with_sig if symbol in allowed]
    candidates = [f[0] for f in funcs_with_sig]
    names = demangle_symbols(candidates)
    matches = _matching_symbols(candidates, target_fn, file_stem_hint=file_stem_hint, demangled=names)
    selection = {
        "requested": target_fn,
        "candidates": [{"symbol": raw, "demangled": names.get(raw, raw)} for raw in matches],
        "selected_symbol": matches[0] if len(matches) == 1 else None,
    }
    if source_span is not None:
        selection["source_span"] = [str(source_span[0]), *source_span[1:]]
    if not matches:
        mangled = [symbol for symbol, _, _ in funcs_with_sig if symbol.startswith(("_R", "__R"))]
        selection["demangling_incomplete"] = any(
            names.get(symbol, symbol) in (symbol, symbol.lstrip("_"))
            for symbol in mangled
        )
    if len(matches) != 1:
        return {"found": False, "function_selection": selection}
    matched = matches[0]
    sig_str, body_lines = next((sig, b) for s, sig, b in funcs_with_sig if s == matched)

    blocks, block_insns, succs, panic_blocks = _ir_cfg(body_lines)
    num_loops, max_depth, b_depth, loops = _compute_natural_loops(blocks, succs)

    max_simd = loop_max_simd = 0
    vec_loads = vec_stores = vec_alu = 0
    sc_loads = sc_stores = int_alu = mul_hash = div_rem = swar_ops = 0
    cond_br = select_ops = bounds_edges = loop_calls = 0

    # SSA def tracking inside loops to detect `phi -> gep -> load -> ... -> backedge phi`
    ssa_rhs: dict[str, str] = {}
    header_phis: dict[str, list[tuple[str, str]]] = {}  # header -> [(lhs, rhs)]

    for b in blocks:
        in_loop = b_depth.get(b, 0) > 0
        for ins in block_insns[b]:
            vb = _vec_bits(ins)
            if vb > max_simd:
                max_simd = vb

            assign_m = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*(.+)$", ins)
            lhs = assign_m.group(1) if assign_m else ""
            op_txt = assign_m.group(2) if assign_m else ins
            if in_loop and lhs:
                ssa_rhs[lhs] = op_txt

            if not in_loop:
                continue
            loop_max_simd = max(loop_max_simd, vb)

            if op_txt.startswith("load "):
                if vb >= 64:
                    vec_loads += 1
                else:
                    sc_loads += 1
            elif op_txt.startswith("store "):
                if vb >= 64:
                    vec_stores += 1
                else:
                    sc_stores += 1
            elif vb >= 64 and any(op_txt.startswith(k) for k in ("add", "sub", "mul", "xor", "and", "or", "shl", "lshr", "ashr", "icmp", "fcmp", "fadd", "fmul", "shufflevector", "select", "call", "tail call")):
                vec_alu += 1
            else:
                if any(op_txt.startswith(k) for k in ("add ", "sub ", "xor ", "and ", "or ", "shl ", "lshr ", "ashr ")):
                    int_alu += 1
                if op_txt.startswith("mul ") or "2654435761" in op_txt or "-1640531535" in op_txt:
                    mul_hash += 1
                if any(op_txt.startswith(k) for k in ("udiv ", "sdiv ", "urem ", "srem ")):
                    div_rem += 1

            if "llvm.cttz" in op_txt or "llvm.ctlz" in op_txt:
                swar_ops += 1
            if op_txt.startswith("select "):
                select_ops += 1
            if op_txt.startswith("br i1 "):
                cond_br += 1
                for tgt in succs[b]:
                    if tgt in panic_blocks:
                        bounds_edges += 1
            if ("call " in op_txt) and ("llvm." not in op_txt):
                loop_calls += 1

        if any(h == b for h, _, _ in loops):
            for ins in block_insns[b]:
                pm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*phi\s+(.+)$", ins)
                if pm:
                    header_phis.setdefault(b, []).append((pm.group(1), pm.group(2)))

    callees, invariant = set(), set()
    metrics = []
    for h, _, nodes in loops:
        # Attribute each instruction to its innermost loop. Exclude latch and exit tests.
        owned = [b for b in blocks if b in nodes and b_depth[b] == b_depth[h]]
        local = {line.split()[0] for b in nodes for line in block_insns[b] if line.startswith("%")}
        lines = [line for b in owned for line in block_insns[b]]
        metrics.append({
            "header": h, "depth": b_depth[h],
            "data_branches": sum(len(succs[b]) == 2 and h not in succs[b] and set(succs[b]) <= nodes
                                 for b in owned),
            "selects": sum(" = select " in line for line in lines),
            "simd_bits": max((_vec_bits(line) for line in lines), default=0),
        })
        for line in lines:
            call = _DIRECT_CALL.search(line)
            if not call:
                continue
            name = call[1]
            if name.startswith(("llvm.memcpy.", "llvm.memmove.", "llvm.memset.")):
                name = name.split(".")[1]
            elif name.startswith("llvm."):
                continue
            callees.add(name)
            if not local.intersection(_REGISTER.findall(call[2])):
                invariant.add(name)
    load_patterns = _load_patterns(block_insns, loops, header_phis)
    repeated, invariant_callers = _caller_hints(all_funcs, matched)

    # Detect loop-carried memory chain (`phi` -> `gep` -> `load` -> back into `phi`)
    # vs loop-carried variable-step cursor chain (`phi` -> `load` (token/len) -> `add` -> `phi`)
    has_load_chain = False
    has_cursor_chain = False
    reg_re = re.compile(r"%[A-Za-z0-9_$.]+")

    for h, _, lset in loops:
        for phi_var, phi_rhs in header_phis.get(h, []):
            # Forward taint from `phi_var` within loop
            derived_from_phi: set[str] = {phi_var}
            loads_from_phi: set[str] = set()
            for _pass in range(4):
                for lhs, rhs in ssa_rhs.items():
                    used = set(reg_re.findall(rhs))
                    if used & derived_from_phi:
                        derived_from_phi.add(lhs)
                        if rhs.startswith("load "):
                            loads_from_phi.add(lhs)
            if not loads_from_phi:
                continue
            # Taint forward from `loads_from_phi` to see if any loaded value reaches `phi_var`'s incoming values!
            derived_from_load: set[str] = set(loads_from_phi)
            for _pass in range(4):
                for lhs, rhs in ssa_rhs.items():
                    if set(reg_re.findall(rhs)) & derived_from_load:
                        derived_from_load.add(lhs)
            incoming_regs = set(reg_re.findall(phi_rhs)) - {phi_var}
            if incoming_regs & derived_from_load:
                has_load_chain = True
                # Check if address was stepped by an `add` fed by a loaded byte/token
                for reg in incoming_regs & derived_from_load:
                    if ssa_rhs.get(reg, "").startswith("add "):
                        has_cursor_chain = True

    # Detect 2-stage dependent gather loads (`pos = table[h]` -> `val = window[pos]` within the loop)
    all_loop_load_vars: set[str] = {lhs for lhs, rhs in ssa_rhs.items() if rhs.startswith("load ")}
    tainted_by_load: set[str] = set(all_loop_load_vars)
    addr_ops = ("getelementptr", "zext ", "sext ", "add ", "sub ", "shl ", "lshr ", "and ", "or ", "inttoptr ")
    for _pass in range(4):
        for lhs, rhs in ssa_rhs.items():
            if lhs not in all_loop_load_vars and rhs.startswith(addr_ops):
                if set(reg_re.findall(rhs)) & tainted_by_load:
                    tainted_by_load.add(lhs)
    dep_gather_loads = 0
    for lhs in all_loop_load_vars:
        rhs = ssa_rhs[lhs]
        used_regs = set(reg_re.findall(rhs)) - {lhs}
        if used_regs & (tainted_by_load - all_loop_load_vars):
            dep_gather_loads += 1
        elif used_regs & all_loop_load_vars:
            dep_gather_loads += 1

    unaligned_vec_accesses, nan_swallow_ops = _analyze_ir_alignment_and_nan_forensics(
        sig_str, blocks, block_insns, succs, ir_txt=ir_txt, c_param_aligns=c_param_aligns, matched_symbol=matched,
    )

    return {
        "found": True,
        "matched_symbol": matched,
        "function_selection": selection,
        "num_basic_blocks": len(blocks),
        "num_loops": num_loops,
        "max_loop_depth": max_depth,
        "max_simd_bits": max_simd,
        "loop_max_simd_bits": loop_max_simd,
        "loop_vec_loads": vec_loads,
        "loop_vec_stores": vec_stores,
        "loop_vec_alu_ops": vec_alu,
        "loop_scalar_loads": sc_loads,
        "loop_scalar_stores": sc_stores,
        "loop_int_alu_ops": int_alu,
        "loop_mul_hash_ops": mul_hash,
        "loop_div_rem_ops": div_rem,
        "swar_ctz_xor_ops": swar_ops,
        "loop_cond_branches": cond_br,
        "loop_select_branchless_ops": select_ops,
        "loop_bounds_check_edges": bounds_edges,
        "loop_calls": loop_calls,
        "loop_callees": sorted(callees),
        "invariant_callees": sorted(invariant),
        "invariant_callers": invariant_callers,
        "repeated_callers": repeated,
        "loop_metrics": metrics,
        **load_patterns,
        "loop_dependent_gather_loads": dep_gather_loads,
        "has_loop_carried_load_chain": has_load_chain,
        "has_loop_carried_cursor_chain": has_cursor_chain,
        "unaligned_vec_accesses": unaligned_vec_accesses,
        "nan_swallow_ops": nan_swallow_ops,
    }


# ---------------------------------------------------------------------------
# Native Assembly Extraction & `llvm-mca` Inner-Loop Simulation
# ---------------------------------------------------------------------------

# ELF AArch64 comments start with `//`; Mach-O AArch64 with `;`; x86 with `#`.
_ASM_LABEL_DEF_RE = re.compile(r"^([A-Za-z0-9_$.]+):\s*(?:(?://|[;#@]).*)?$")


def _extract_asm_functions(asm_txt: str) -> dict[str, list[str]]:
    """Split `.s` file into `{symbol_name: lines}`, respecting `.cfi_startproc`..`.cfi_endproc`."""
    funcs: dict[str, list[str]] = {}
    cur_sym: str | None = None
    cur_lines: list[str] = []
    in_cfi = False
    local_lbl_re = re.compile(r"^\.?L(?:BB|tmp|loh|jti|func|set|\d)")

    for raw in asm_txt.splitlines():
        s = raw.strip()
        if s == ".cfi_startproc":
            in_cfi = True
            if cur_sym is not None:
                cur_lines.append(raw)
            continue
        if s.startswith((".cfi_endproc", "; -- End function", "# -- End function")):
            in_cfi = False
            if cur_sym:
                funcs[cur_sym] = cur_lines
                cur_sym = None
                cur_lines = []
            continue
        m = _ASM_LABEL_DEF_RE.match(s)
        if m:
            lbl = m.group(1)
            if not in_cfi and not local_lbl_re.match(lbl):
                if cur_sym and cur_lines:
                    funcs[cur_sym] = cur_lines
                cur_sym = lbl
                cur_lines = []
                continue
        if cur_sym is not None:
            cur_lines.append(raw)

    if cur_sym and cur_lines:
        funcs[cur_sym] = cur_lines
    return funcs


def disassemble_binary_symbol(binary_path: str | Path, target_fn: str) -> tuple[str, list[str], str]:
    """Extract native assembly for `target_fn` directly from an existing Mach-O / ELF binary."""
    objdump = _find_llvm_tool("llvm-objdump") or shutil.which("objdump") or "/usr/bin/objdump"
    nm_tool = _find_llvm_tool("llvm-nm") or shutil.which("nm") or "/usr/bin/nm"

    nm_p = subprocess.run([nm_tool, "-n", str(binary_path)], capture_output=True, text=True, timeout=15)
    syms: list[str] = []
    for ln in nm_p.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[-2] in ("T", "t"):
            syms.append(parts[-1])

    matched = _select_best_symbol(syms, target_fn)
    if not matched:
        return "", [], "unknown"

    dp = subprocess.run(
        [objdump, "--no-show-raw-insn", f"--disassemble-symbols={matched}", str(binary_path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    asm_lines: list[str] = []
    if dp.returncode:
        return "", [], "unknown"
    output = dp.stdout.lower()
    isa = "aarch64" if "arm64" in output or "aarch64" in output else (
        "x86_64" if "x86-64" in output or "x86_64" in output else "unknown"
    )
    for ln in dp.stdout.splitlines():
        # Strip leading hex address `100004a20:      add x0, x1, x2`
        m = re.match(r"^\s*[0-9a-fA-F]+:\s+(.+)$", ln)
        if m:
            insn = m.group(1).strip()
            # Strip trailing `<sym+0x...>` annotations for clean `llvm-mca` input
            insn = re.sub(r"\s*<[^>]+>\s*$", "", insn)
            asm_lines.append("\t" + insn)
    return matched, asm_lines, isa


_ASM_BB_LABEL_RE = re.compile(r"^(LBB\w+|\.LBB\w+):\s*(?:(?://|[;#@])(.*))?$")
_ASM_BB_COMMENT_RE = re.compile(r"^(?://|[;#])\s*%bb\.(\d+):\s*(?:(?://|[;#])(.*))?$")
_ASM_LOOP_HDR_REF_RE = re.compile(r"Header=BB(\d+_\d+)")
_ASM_THIS_HDR_RE = re.compile(r"=>This (?:Inner )?Loop Header:\s*Depth=(\d+)")


def _asm_control_flow(op: str) -> str:
    """Classify supported ISA transfers without confusing BMI blsi/blsr with bl."""
    if op in ("bl", "blr", "blraa", "blrab", "blraaz", "blrabz", "call", "callq", "calll"):
        return "call"
    if op in ("b", "br", "braa", "brab", "braaz", "brabz", "jmp", "jmpq", "jmpl"):
        return "jump"
    if op.startswith("b.") or op in ("cbz", "cbnz", "tbz", "tbnz") or op.startswith("j") or op in ("loop", "loope", "loopne"):
        return "conditional"
    if op in ("ret", "retq", "retl", "retaa", "retab"):
        return "return"
    if op in ("ud2", "brk", "hlt"):
        return "stop"
    return ""


def _sanitize_mca_insns(raw_insns: list[str]) -> list[str]:
    out: list[str] = []
    for ln in raw_insns:
        op = ln.split()[0].lower()
        if _asm_control_flow(op):
            continue
        out.append("\t" + ln)
    return out


def _score_asm_loop_cluster(insns: list[str]) -> float:
    """Rank assembly loop clusters by algorithmic weight so main hash/parser/SIMD loops beat 3-insn `wildCopy8` loops."""
    n = len(insns)
    if n == 0:
        return 0.0
    bonus = 0.0
    for ins in insns:
        low = ins.lower()
        op = low.split()[0]
        if op.startswith(("mul", "imull", "imulq", "eor", "xor", "lsr", "shrq", "shrl", "rbit", "clz", "ctz", "tzcnt")):
            bonus += 3.0
        elif op.startswith(("ld1", "st1", "ldp", "stp", "vmov", "vp", "pxor", "pcmpeq", "cmeq", "tbl", "zip")):
            bonus += 2.5
    # Trivial <= 5-instruction memcpy/memset sub-loops stay low-priority whenever a real outer/main loop exists
    scale = 0.25 if n <= 5 else 1.0
    return (float(n) + bonus) * scale


def _extract_innermost_asm_loop(asm_lines: list[str]) -> tuple[list[str], str]:
    """Select a region and identify its actual tier; none establishes runtime hotness."""
    bbs: list[dict[str, Any]] = []
    bb_map: dict[str, int] = {}
    cur_bb: dict[str, Any] | None = None
    synth_idx = 0
    fallback: list[str] = []

    def new_block(name: str, comment: str = "") -> dict[str, Any]:
        block = {"name": name, "cmt": comment, "insns": [], "br_targets": [], "uncond": False}
        bb_map[name] = len(bbs)
        bbs.append(block)
        return block

    for raw in asm_lines:
        s = raw.strip()
        if not s or s.startswith((".loc", ".cfi_", ".p2align", ".align", ".file", ".data_region", ".loh", "Ltmp", "Lloh", "Lfunc")):
            continue

        m_lbl = _ASM_BB_LABEL_RE.match(s)
        m_cmt = _ASM_BB_COMMENT_RE.match(s)
        if m_lbl or m_cmt:
            if m_lbl:
                bname, cmt = m_lbl.group(1), (m_lbl.group(2) or "")
            else:
                synth_idx += 1
                bname, cmt = f"__ft_bb_{m_cmt.group(1)}_{synth_idx}", (m_cmt.group(2) or "")
            cur_bb = new_block(bname, cmt)
            continue

        label = _ASM_LABEL_DEF_RE.match(s)
        if label:
            cur_bb = new_block(label.group(1))
            continue
        if s.startswith((";", "//", "#")):
            continue

        ins_clean = re.sub(r"(?:;.*|//.*|\s+#\s+.*)$", "", s).strip()
        if not ins_clean:
            continue

        if cur_bb is None:
            cur_bb = new_block("__entry" if not bbs else f"__ft_{len(bbs)}")

        cur_bb["insns"].append(ins_clean)
        flow = _asm_control_flow(ins_clean.split()[0].lower())
        if flow in ("jump", "conditional"):
            target = ins_clean.rsplit(",", 1)[-1].split()[-1]
            if re.fullmatch(r"[A-Za-z0-9_$.]+", target):
                cur_bb["br_targets"].append(target)
        if flow in ("jump", "return", "stop"):
            cur_bb["uncond"] = True
        if flow and flow != "call":
            # Conditional fallthrough is a distinct block even without an
            # assembler label/comment; otherwise exit-path work enters cycles.
            cur_bb = None

    if bbs:
        succs: dict[str, list[str]] = {b["name"]: [] for b in bbs}
        loop_clusters: dict[str, set[str]] = collections.defaultdict(set)

        for idx, b in enumerate(bbs):
            bname = b["name"]
            for tgt in b["br_targets"]:
                if tgt in bb_map and tgt not in succs[bname]:
                    succs[bname].append(tgt)
            if not b["uncond"] and idx + 1 < len(bbs):
                nxt_name = bbs[idx + 1]["name"]
                if nxt_name not in succs[bname]:
                    succs[bname].append(nxt_name)

            hm = _ASM_LOOP_HDR_REF_RE.search(b["cmt"])
            if hm:
                hid = hm.group(1)
                for cand_h in (f"LBB{hid}", f".LBB{hid}"):
                    if cand_h in bb_map:
                        loop_clusters[cand_h].add(bname)
                        loop_clusters[cand_h].add(cand_h)
                        break
            elif _ASM_THIS_HDR_RE.search(b["cmt"]):
                loop_clusters[bname].add(bname)

        # Actual CFG loops remain candidates even when incomplete loop comments
        # identify a different cluster.
        _, _, _, dom_loops = _compute_natural_loops([b["name"] for b in bbs], succs)
        for h_name, _, lset in dom_loops:
            loop_clusters[h_name] |= lset

        if loop_clusters:
            ranked_headers = sorted(
                loop_clusters.items(),
                key=lambda kv: (
                    sum(kv[1] < nodes for _, _, nodes in dom_loops),
                    _score_asm_loop_cluster([ins for bn in kv[1] for ins in bbs[bb_map[bn]]["insns"]]),
                ),
                reverse=True,
            )
            for best_hdr, cluster_nodes in ranked_headers:
                # BFS simple cycles `best_hdr -> ... -> best_hdr` within `cluster_nodes`
                q: collections.deque[list[str]] = collections.deque([[best_hdr]])
                cycles: list[list[str]] = []
                visited_states = 0
                while q and len(cycles) < 10 and visited_states < 400:
                    visited_states += 1
                    path = q.popleft()
                    u = path[-1]
                    for v in succs.get(u, []):
                        if v == best_hdr:
                            cycles.append(path)
                        elif v in cluster_nodes and v not in path and len(path) < 14:
                            q.append(path + [v])

                best_cycle_insns: list[str] = []
                best_cycle_score = -1.0
                best_cycle_has_calls = False
                for cyc in cycles:
                    raw_c = [ins for bn in cyc for ins in bbs[bb_map[bn]]["insns"]]
                    # A cycle with calls is preview-only. Preserve the actual calls.
                    has_calls = any(_asm_control_flow(ins.split()[0].lower()) == "call" for ins in raw_c)
                    san_c = raw_c if has_calls else _sanitize_mca_insns(raw_c)
                    if 1 <= len(san_c) <= 140:
                        sc = _score_asm_loop_cluster([x.strip() for x in san_c])
                        # Prefer compact cycles (8..64 insns); this is not a measured hot path.
                        if 8 <= len(san_c) <= 64:
                            sc *= 1.35
                        if sc > best_cycle_score:
                            best_cycle_score = sc
                            best_cycle_insns = san_c
                            best_cycle_has_calls = has_calls
                if best_cycle_insns:
                    return best_cycle_insns, "cfg_cycle_with_calls" if best_cycle_has_calls else "cfg_cycle"

                # Single-header / non-cyclic fallback over header + immediate cluster blocks
                cluster_ordered = [b["name"] for b in bbs if b["name"] in cluster_nodes]
                raw_all = [ins for bn in cluster_ordered for ins in bbs[bb_map[bn]]["insns"]]
                san_all = _sanitize_mca_insns(raw_all)[:96]
                if san_all and not fallback:
                    fallback = san_all

    if fallback:
        return fallback, "loop_cluster_fallback"

    all_raw = [ins for b in bbs for ins in b["insns"]]
    sanitized = _sanitize_mca_insns(all_raw)
    # Only a complete single straight-line path establishes a function block
    # cost. Concatenated branch arms, removed calls, and truncations do not.
    if (
        all_raw and sanitized and len(sanitized) <= 80
        and _asm_control_flow(all_raw[-1].split()[0].lower()) == "return"
        and not any(_asm_control_flow(ins.split()[0].lower()) for ins in all_raw[:-1])
    ):
        return sanitized, "straight_line_function"
    return sanitized[:80], "straight_line_fallback"


def run_llvm_mca_on_loop(loop_insns: list[str], cpu: CPUProfile, *, iterations: int = 50) -> MCALoopSimulation:
    """Run `llvm-mca -bottleneck-analysis` on extracted inner-loop assembly instructions."""
    mca_bin = _find_llvm_tool("llvm-mca")
    if not mca_bin or not loop_insns:
        return MCALoopSimulation(
            available=False,
            mcpu=cpu.llvm_mcpu,
            mtriple=cpu.llvm_mtriple,
            loop_asm_insns=len(loop_insns),
            loop_asm_preview=[x.strip() for x in loop_insns[:16]],
            unavailable_reason="llvm-mca or assembly region unavailable",
        )

    snippet = "\n".join(loop_insns) + "\n"
    cmd = [
        mca_bin,
        f"-mtriple={cpu.llvm_mtriple}",
        f"-mcpu={cpu.llvm_mcpu}",
        f"-iterations={iterations}",
        "-bottleneck-analysis",
    ]
    try:
        proc = subprocess.run(cmd, input=snippet, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return MCALoopSimulation(
            available=False, mcpu=cpu.llvm_mcpu, mtriple=cpu.llvm_mtriple,
            unavailable_reason=f"llvm-mca unavailable: {exc}",
        )

    if proc.returncode != 0 or _unsupported_cpu_diagnostic(proc.stderr):
        return MCALoopSimulation(
            available=False,
            mcpu=cpu.llvm_mcpu,
            mtriple=cpu.llvm_mtriple,
            loop_asm_insns=len(loop_insns),
            bottleneck_notes=[f"llvm-mca skipped: {proc.stderr.strip()[:160]}"],
            unavailable_reason=f"Requested MCA model unavailable: {proc.stderr.strip()[:160]}",
            loop_asm_preview=[x.strip() for x in loop_insns[:16]],
        )

    txt = proc.stdout
    iters = iterations
    tot_cycles = 0.0
    ipc = 0.0
    uops_per_cyc = 0.0
    rthroughput = 0.0
    notes: list[str] = []

    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("Iterations:"):
            iters = max(1, int(s.split(":", 1)[1].strip()))
        elif s.startswith("Total Cycles:"):
            tot_cycles = float(s.split(":", 1)[1].strip())
        elif s.startswith("IPC:"):
            ipc = float(s.split(":", 1)[1].strip())
        elif s.startswith("uOps Per Cycle:"):
            uops_per_cyc = float(s.split(":", 1)[1].strip())
        elif s.startswith("Block RThroughput:"):
            rthroughput = float(s.split(":", 1)[1].strip())
        elif "cycles with backend pressure" in s or "data dependency" in s or "register dependencies" in s or "memory dependencies" in s:
            notes.append(s)

    cyc_per_iter = tot_cycles / float(iters) if iters > 0 else 0.0
    stall_ratio = (cyc_per_iter / max(0.20, rthroughput)) if rthroughput > 0 else 1.0
    if tot_cycles <= 0 or rthroughput <= 0:
        return MCALoopSimulation(
            available=False, mcpu=cpu.llvm_mcpu, mtriple=cpu.llvm_mtriple,
            unavailable_reason="llvm-mca returned no usable cycle/throughput evidence",
        )

    return MCALoopSimulation(
        available=True,
        mcpu=cpu.llvm_mcpu,
        mtriple=cpu.llvm_mtriple,
        effective_mcpu=cpu.llvm_mcpu,
        loop_asm_insns=len(loop_insns),
        iterations=iters,
        mca_ipc=round(ipc, 3),
        mca_uops_per_cycle=round(uops_per_cyc, 3),
        mca_cycles_per_iter=round(cyc_per_iter, 2),
        mca_block_rthroughput=round(rthroughput, 2),
        dependency_stall_ratio=round(stall_ratio, 2),
        bottleneck_notes=notes[:5],
        loop_asm_preview=[x.strip() for x in loop_insns[:16]],
    )


def analyze_source_function(
    source_path: str | Path,
    function_name: str,
    *,
    cpu: CPUProfile | str | None = None,
    extra_defines: dict[str, Any] | None = None,
    release_artifact: str | Path | None = None,
    compile_commands: str | Path | None = None,
    translation_unit: str | Path | None = None,
    extra_cflags: list[str] | None = None,
    source_span: tuple[int, int] | None = None,
    sampled_profile: str | Path | None = None,
) -> StaticCodeProfile:
    """Build compiler evidence or model a verified sampled release CFG cycle."""
    src = Path(source_path).resolve()
    prof = resolve_cpu_profile(cpu) if not isinstance(cpu, CPUProfile) else cpu
    provenance: dict[str, Any] = {}
    sampled_region = None
    try:
        if sampled_profile is not None and (
            release_artifact is not None or compile_commands is not None
            or translation_unit is not None or extra_defines or extra_cflags
        ):
            raise ValueError("Sampled-release analysis cannot be combined with compilation options or release_artifact")
        target_fn = function_name
        span = (src, *source_span) if source_span is not None else None
        if sampled_profile is None and "::" not in function_name and re.search(r":\d+$", function_name):
            chunk = extract_optimization_chunk(
                src, function_name, cpu=prof, compile_commands=compile_commands,
                translation_unit=translation_unit, extra_cflags=extra_cflags,
            )
            target_fn = chunk.target_function
            if src.suffix == ".rs":
                span = (Path(chunk.file_path), chunk.start_line, chunk.end_line)
        if sampled_profile is not None:
            from .sampled_mca import select_sampled_region

            sampled_region = select_sampled_region(
                sampled_profile, target_fn, span[0] if span else src, prof.isa,
                source_span=(span[1], span[2]) if span else None,
            )
            provenance = {
                **sampled_region.provenance,
                "kind": "sampled_release", "production_equivalent": None,
                "source": str(src), "requested_cpu": prof.cpu_id,
                "cpu_context": "Requested MCA execution model; original compiler target flags are not inferred.",
            }
            if not sampled_region.available:
                raise RuntimeError(sampled_region.unavailable_reason)
            if sampled_region.isa != prof.isa:
                raise RuntimeError(f"Sampled artifact ISA {sampled_region.isa} does not match requested {prof.isa}")
            matched_asm_sym, asm_lines = sampled_region.matched_symbol, sampled_region.asm_lines
            ir_info, remarks, backend = {}, [], f"sampled_release_{sampled_region.isa}"
        elif release_artifact is not None:
            if span is not None:
                raise RuntimeError("Source-span selection requires compiler IR debug metadata")
            artifact = Path(release_artifact).resolve()
            provenance = {
                "kind": "provided_artifact_disassembly", "artifact": str(artifact),
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "production_equivalent": None,
                "limitations": "Caller-provided artifact; source/build correspondence and target CPU flags not verified. No IR or measured loop selection.",
            }
            matched_asm_sym, asm_lines, artifact_isa = disassemble_binary_symbol(artifact, function_name)
            if artifact_isa != prof.isa:
                raise RuntimeError(f"Artifact ISA {artifact_isa} does not match requested {prof.isa}")
            ir_info, remarks, backend = {}, [], f"artifact_{artifact_isa}"
        elif src.suffix in (".s", ".S"):
            if span is not None:
                raise RuntimeError("Source-span selection requires compiler IR debug metadata")
            if compile_commands is not None or translation_unit is not None:
                raise ValueError("compile_commands and translation_unit are unsupported for standalone assembly files")
            if not prof.llvm_mtriple or not prof.llvm_mcpu or prof.isa not in {"aarch64", "x86_64"}:
                raise ValueError(f"Missing or unsupported requested CPU target: {prof.cpu_id}")
            from .c_context import _clean_flags, _requested_target_flags, _retarget_flags

            clang = _find_llvm_tool("clang")
            if not clang:
                raise RuntimeError("Assembler unavailable: clang not found")
            defs = dict(extra_defines or {})
            raw_extra = [*(f"-D{k}={v}" for k, v in defs.items()), *(extra_cflags or [])]
            cleaned = _clean_flags(raw_extra, src, Path.cwd())
            # Reject explicit -x overrides that hijack assembly compilation into C/C++/IR.
            it_chk = iter(cleaned)
            for flg in it_chk:
                lang_ov = next(it_chk, "") if flg == "-x" else (flg[2:] if flg.startswith("-x") else None)
                if lang_ov is not None and lang_ov not in ("assembler", "assembler-with-cpp", "none"):
                    raise ValueError(f"Unsupported language override for standalone assembly: {lang_ov}")
            sanitized, removed_flags = _retarget_flags(cleaned)
            target_flags, effective_triple = _requested_target_flags(clang, prof)
            asm_flags = ["-I", str(src.parent), *sanitized, *target_flags]
            provenance = {
                "kind": "synthetic_standalone_asm",
                "production_equivalent": False,
                "compiler": clang,
                "flags": asm_flags,
                "removed_flags": removed_flags,
                "source": str(src),
                "requested_cpu": prof.cpu_id,
                "effective_triple": effective_triple,
                "effective_mcpu": [prof.llvm_mcpu],
                "limitations": "Standalone assembled object disassembly; no LLVM IR CFG metrics.",
            }
            with tempfile.TemporaryDirectory() as tmpd:
                obj_out = Path(tmpd) / "assembled.o"
                proc = subprocess.run(
                    [clang, *asm_flags, "-c", str(src), "-o", str(obj_out)],
                    capture_output=True, text=True, timeout=30,
                )
                if proc.returncode or _unsupported_cpu_diagnostic(proc.stderr):
                    raise RuntimeError(f"clang assembly failed for {prof.cpu_id}: {proc.stderr[-600:]}")
                matched_asm_sym, asm_lines, artifact_isa = disassemble_binary_symbol(obj_out, target_fn)
            if not matched_asm_sym or not asm_lines:
                raise RuntimeError("Requested function identity absent or ambiguous in assembled object")
            if artifact_isa != prof.isa:
                raise RuntimeError(f"Assembled object ISA {artifact_isa} does not match requested {prof.isa}")
            ir_info, remarks, backend = {}, [], f"clang_asm_{prof.isa}"
        else:
            ir_txt, asm_txt, remarks, backend = compile_source_to_ir_and_asm(
                src, cpu=prof, extra_defines=extra_defines, retain_symbol=target_fn, provenance=provenance,
                compile_commands=compile_commands, translation_unit=translation_unit, extra_cflags=extra_cflags,
            )
            triple_match = re.search(r'^target triple = "([^"]+)"', ir_txt, re.MULTILINE)
            triple = triple_match.group(1) if triple_match else ""
            actual_isa = triple.split("-", 1)[0]
            if actual_isa == "arm64":
                actual_isa = "aarch64"
            provenance["effective_triple"] = triple
            if actual_isa != prof.isa:
                raise RuntimeError(f"Emitted IR target {triple or 'unknown'} does not match requested ISA {prof.isa}")
            c_aligns_hint: dict[int | str, int] = {}
            if src.is_file():
                try:
                    raw_src_txt = src.read_text(encoding="utf-8", errors="ignore")
                    if src.suffix == ".rs":
                        c_aligns_hint = _extract_rust_param_elem_aligns(raw_src_txt, target_fn)
                    else:
                        c_aligns_hint = _extract_c_param_elem_aligns(raw_src_txt, target_fn)
                        if not c_aligns_hint and translation_unit is not None and Path(translation_unit).is_file():
                            c_aligns_hint = _extract_c_param_elem_aligns(
                                Path(translation_unit).read_text(encoding="utf-8", errors="ignore"), target_fn
                            )
                except OSError:
                    c_aligns_hint = {}
            ir_info = analyze_ir_function(
                ir_txt, target_fn, file_stem_hint=src.stem, source_span=span, c_param_aligns=c_aligns_hint,
            )
            provenance["function_selection"] = ir_info["function_selection"]
            if not ir_info.get("found"):
                if ir_info["function_selection"].get("demangling_incomplete"):
                    raise RuntimeError("Rust v0 symbols could not be demangled; install rustfilt or LLVM llvm-cxxfilt")
                candidates = ir_info["function_selection"]["candidates"]
                choices = "; ".join(item["demangled"] for item in candidates)
                raise RuntimeError(
                    "Requested function identity is ambiguous in emitted IR; "
                    f"select an exact --function specialization: {choices}"
                    if candidates else
                    "Requested function identity absent in emitted IR; it may be uninstantiated or fully inlined"
                )
            if src.suffix != ".rs" and provenance:
                effective_cpus = set(re.findall(r'"target-cpu"="([^"]+)"', ir_txt))
                provenance["effective_mcpu"] = sorted(effective_cpus)
                requested_cpu = canonical_cpu(
                    provenance["compiler"], provenance.get("compiler_version", ""),
                    prof.llvm_mtriple, prof.llvm_mcpu, prof.isa,
                )
                provenance["canonical_requested_cpu"] = requested_cpu
                if effective_cpus != {requested_cpu}:
                    raise RuntimeError(f"Emitted CPU context {sorted(effective_cpus)} does not match requested {prof.llvm_mcpu} ({requested_cpu}); conflicting function attributes or compiler target context")
            asm_funcs = _extract_asm_functions(asm_txt)
            # Once IR identity is known, select that exact identity in assembly too.
            matched_asm_sym = _select_best_symbol(
                list(asm_funcs), ir_info.get("matched_symbol", function_name), file_stem_hint=src.stem,
            )
            asm_lines = asm_funcs.get(matched_asm_sym, []) if matched_asm_sym else []
        if not ir_info.get("found") and (not matched_asm_sym or not asm_lines):
            raise RuntimeError("Requested function identity absent or ambiguous in emitted IR/assembly")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return StaticCodeProfile(
            function_name=function_name, matched_symbol="", compile_backend="unavailable", isa=prof.isa,
            available=False, unavailable_reason=str(exc), target_cpu_id=prof.cpu_id, compile_provenance=provenance,
        )

    asm_total = asm_cbr = asm_csel = asm_spills = 0
    simd_summary = summarize_instructions(asm_lines, prof.isa)

    for raw in asm_lines:
        s = raw.strip()
        if not s or s.startswith((".", ";", "//", "#")) or _ASM_LABEL_DEF_RE.match(s):
            continue
        asm_total += 1
        mnem = s.split()[0].lower()
        if mnem.startswith(("b.", "cbz", "cbnz", "tbz", "tbnz")) or (prof.isa == "x86_64" and mnem.startswith("j") and mnem != "jmp"):
            asm_cbr += 1
        if mnem.startswith(("csel", "csinc", "csinv", "csneg", "cset", "cmov")):
            asm_csel += 1
        if ("[sp" in s or "%rsp)" in s) and mnem.startswith(("ldr", "str", "ldp", "stp", "mov")):
            asm_spills += 1

    # Drop unattributable diagnostics, including those for neighboring functions.
    if remarks and span is None:
        try:
            chunk = extract_optimization_chunk(src, target_fn, cpu=prof, compile_commands=compile_commands,
                                               translation_unit=translation_unit, extra_cflags=extra_cflags)
            span = (Path(chunk.file_path), chunk.start_line, chunk.end_line)
        except (ValueError, OSError, RuntimeError):
            pass
    relevant = []
    if span:
        for remark in remarks:
            loc = re.search(r"(?:^|\s)([^\s:]+):(\d+):", remark)
            if loc and Path(loc[1]).name == span[0].name and span[1] <= int(loc[2]) <= span[2]:
                if not Path(loc[1]).is_absolute() or Path(loc[1]).resolve() == span[0].resolve():
                    relevant.append(remark)
    vec_ok = [r for r in relevant if "vectorized loop" in r or "(success)" in r]
    vec_miss = [r for r in relevant if "not vectorized" in r or "missed" in r or "cannot" in r]

    if sampled_region is not None:
        loop_body, selection_method = sampled_region.loop_insns, sampled_region.selection_method
        mca_res = (
            run_llvm_mca_on_loop(loop_body, prof) if selection_method == "sampled_cfg_cycle" else
            MCALoopSimulation(
                available=False,
                unavailable_reason=(
                    "Selected sampled release cycle contains calls; their costs are not modeled"
                    if selection_method == "sampled_cfg_cycle_with_calls" else
                    "Selected sampled release cycle contains counter-updating branches; their effects are not modeled"
                ),
                loop_asm_insns=len(loop_body), loop_asm_preview=[line.strip() for line in loop_body[:16]],
            )
        )
    else:
        loop_body, selection_method = _extract_innermost_asm_loop(asm_lines)
        mca_res = (
            MCALoopSimulation(available=False, unavailable_reason="Cycle contains calls with unknown costs",
                              loop_asm_preview=[line.strip() for line in loop_body[:16]])
            if selection_method == "cfg_cycle_with_calls" else
            run_llvm_mca_on_loop(loop_body, prof) if release_artifact is None else
            MCALoopSimulation(available=False, unavailable_reason="Artifact lacks verified target CPU/build context and loop CFG")
        )
    asm_isa = prof.isa
    mca_res.selection_method = selection_method
    matched_sym = ir_info.get("matched_symbol") or matched_asm_sym or ""
    return StaticCodeProfile(
        function_name=function_name,
        matched_symbol=matched_sym,
        compile_backend=backend,
        isa=asm_isa,
        target_cpu_id=prof.cpu_id,
        compile_provenance=provenance,
        num_basic_blocks=int(ir_info.get("num_basic_blocks", 0)),
        num_loops=int(ir_info.get("num_loops", 0)),
        max_loop_depth=int(ir_info.get("max_loop_depth", 0)),
        max_simd_bits=max(int(ir_info.get("max_simd_bits", 0)), simd_summary["max_vector_bits"]),
        loop_max_simd_bits=int(ir_info.get("loop_max_simd_bits", 0)),
        loop_vec_loads=int(ir_info.get("loop_vec_loads", 0)),
        loop_vec_stores=int(ir_info.get("loop_vec_stores", 0)),
        loop_vec_alu_ops=int(ir_info.get("loop_vec_alu_ops", 0)),
        loop_scalar_loads=int(ir_info.get("loop_scalar_loads", 0)),
        loop_scalar_stores=int(ir_info.get("loop_scalar_stores", 0)),
        loop_int_alu_ops=int(ir_info.get("loop_int_alu_ops", 0)),
        loop_mul_hash_ops=int(ir_info.get("loop_mul_hash_ops", 0)),
        loop_div_rem_ops=int(ir_info.get("loop_div_rem_ops", 0)),
        swar_ctz_xor_ops=int(ir_info.get("swar_ctz_xor_ops", 0)),
        loop_cond_branches=int(ir_info.get("loop_cond_branches", 0)),
        loop_select_branchless_ops=int(ir_info.get("loop_select_branchless_ops", 0)),
        loop_bounds_check_edges=int(ir_info.get("loop_bounds_check_edges", 0)),
        loop_calls=int(ir_info.get("loop_calls", 0)),
        loop_callees=ir_info.get("loop_callees", []),
        invariant_callees=ir_info.get("invariant_callees", []),
        invariant_callers=ir_info.get("invariant_callers", []),
        repeated_callers=ir_info.get("repeated_callers", []),
        load_index_scales=ir_info.get("load_index_scales", []),
        record_steps=ir_info.get("record_steps", []),
        runtime_row_step=ir_info.get("runtime_row_step", False),
        row_pointer_step=ir_info.get("row_pointer_step", False),
        loop_metrics=ir_info.get("loop_metrics", []),
        pairwise_scan=ir_info.get("pairwise_scan", False),
        nested_search=ir_info.get("nested_search", False),
        loop_dependent_gather_loads=int(ir_info.get("loop_dependent_gather_loads", 0)),
        has_loop_carried_load_chain=bool(ir_info.get("has_loop_carried_load_chain", False)),
        has_loop_carried_cursor_chain=bool(ir_info.get("has_loop_carried_cursor_chain", False)),
        asm_total_insns=asm_total,
        asm_simd_insns=simd_summary["kind_counts"].get("vector", 0),
        simd_summary=simd_summary,
        simd_recommendations=recommend_simd(
            simd_summary, prof, "static enclosing-function disassembly; not sampled execution counts",
        ),
        asm_cond_branches=asm_cbr,
        asm_csel_cmov_insns=asm_csel,
        asm_stack_spill_ops=asm_spills,
        vectorized_remarks=vec_ok[:4],
        missed_vectorize_remarks=vec_miss[:4],
        unaligned_vec_accesses=list(ir_info.get("unaligned_vec_accesses", [])),
        nan_swallow_ops=list(ir_info.get("nan_swallow_ops", [])),
        mca=mca_res,
    )
