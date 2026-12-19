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
import hashlib
import json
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
    load_index_scales: list[int] = field(default_factory=list)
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


def _extract_ir_functions(ir_txt: str) -> list[tuple[str, list[str]]]:
    """Extract `(raw_symbol_name, body_lines)` for every `define ... @sym(...) { ... }` in LLVM IR."""
    out: list[tuple[str, list[str]]] = []
    lines = ir_txt.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("define "):
            m = _IR_DEF_HEADER_RE.match(ln)
            sym = m.group("qname").strip('"') if m else "unknown"
            body: list[str] = []
            # Advance to opening `{` then until matching `^}`
            i += 1
            while i < n and lines[i].strip() != "}":
                body.append(lines[i])
                i += 1
            out.append((sym, body))
        i += 1
    return out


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
) -> list[str]:
    if not candidates:
        return []
    dem_map = demangle_symbols(candidates)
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


def _ir_cfg(body_lines: list[str]):
    # Parse basic blocks and terminator edges
    blocks: list[str] = []
    block_insns: dict[str, list[str]] = {}
    cur_bb = "entry"
    blocks.append(cur_bb)
    block_insns[cur_bb] = []

    label_re = re.compile(r'^("(?:[^"\\]|\\.)*"|[A-Za-z0-9_$.]+):\s*(?:;.*)?$')
    target_lbl_re = re.compile(r'label\s+%("(?:[^"\\]|\\.)*"|[A-Za-z0-9_$.]+)')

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
            succs[b] = list(dict.fromkeys(target_lbl_re.findall(" ".join(insns[term_start:]))))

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


def _load_patterns(ssa, loops, header_phis):
    """Recognize simple integer GEP scales and nested comparisons of two array elements.

    Report bytes per index unit, not bytes per unrolled iteration. Ignore complex GEPs.
    """
    induction = {}
    for h, _, _ in loops:
        for var, rhs in header_phis.get(h, []):
            if any(re.match(r"add .*?" + re.escape(var) + r", -?\d+\b", ssa.get(reg, ""))
                   for reg in _REGISTER.findall(rhs)):
                induction[var] = h
    loads = {}
    scales = set()
    for dest, rhs in ssa.items():
        address = re.match(r"load [^,]+, ptr (%[\w.$]+)", rhs)
        if not address:
            continue
        gep = re.match(r"getelementptr (?:\w+ )*?(?:\[(\d+) x i8\]|i(\d+)), ptr (%[\w.$]+), i\d+ (%[\w.$]+)(?:, !|$)",
                       ssa.get(address[1], ""))
        if not gep:
            continue
        scale = int(gep[1]) if gep[1] else int(gep[2]) // 8
        index = gep[4]
        factor = re.match(r"(mul|shl) .*?(%[\w.$]+), (\d+)\b", ssa.get(index, ""))
        if factor and int(factor[3]) < 2**63:
            if factor[1] == "shl" and int(factor[3]) >= 64:
                continue
            scale *= 1 << int(factor[3]) if factor[1] == "shl" else int(factor[3])
            index = factor[2]
        if index in induction:
            scales.add(scale)
            loads[dest] = (gep[3], induction[index])
    regions = {h: nodes for h, _, nodes in loops}
    for rhs in ssa.values():
        if rhs.startswith(("icmp eq ", "icmp ne ")):
            pair = [loads[r] for r in _REGISTER.findall(rhs) if r in loads]
            if len(pair) == 2 and pair[0][0] == pair[1][0]:
                x, y = (regions[h] for _, h in pair)
                if x < y or y < x:
                    return sorted(scales), True
    return sorted(scales), False


def analyze_ir_function(
    ir_txt: str, target_fn: str, *, file_stem_hint: str = "",
    source_span: tuple[Path, int, int] | None = None,
) -> dict[str, Any]:
    """Analyze the matching LLVM IR function for loops, SIMD width, bounds-checks, and load-to-addr chains."""
    all_funcs = funcs = _extract_ir_functions(ir_txt)
    if source_span is not None:
        allowed = _ir_symbols_in_source_span(ir_txt, *source_span)
        funcs = [(symbol, body) for symbol, body in funcs if symbol in allowed]
    matches = _matching_symbols([f[0] for f in funcs], target_fn, file_stem_hint=file_stem_hint)
    names = demangle_symbols(matches)
    selection = {
        "requested": target_fn,
        "candidates": [{"symbol": raw, "demangled": names.get(raw, raw)} for raw in matches],
        "selected_symbol": matches[0] if len(matches) == 1 else None,
    }
    if source_span is not None:
        selection["source_span"] = [str(source_span[0]), *source_span[1:]]
    if not matches:
        mangled = [symbol for symbol, _ in funcs if symbol.startswith(("_R", "__R"))]
        demangled = demangle_symbols(mangled)
        selection["demangling_incomplete"] = any(
            demangled.get(symbol, symbol) in (symbol, symbol.lstrip("_"))
            for symbol in mangled
        )
    if len(matches) != 1:
        return {"found": False, "function_selection": selection}
    matched = matches[0]
    body_lines = next(b for s, b in funcs if s == matched)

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
    scales, pairwise = _load_patterns(ssa_rhs, loops, header_phis)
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
        "load_index_scales": scales,
        "loop_metrics": metrics,
        "pairwise_scan": pairwise,
        "loop_dependent_gather_loads": dep_gather_loads,
        "has_loop_carried_load_chain": has_load_chain,
        "has_loop_carried_cursor_chain": has_cursor_chain,
    }


# ---------------------------------------------------------------------------
# Native Assembly Extraction & `llvm-mca` Inner-Loop Simulation
# ---------------------------------------------------------------------------

_ASM_LABEL_DEF_RE = re.compile(r"^([A-Za-z0-9_$.]+):\s*(?:[;#@].*)?$")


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


_ASM_BB_LABEL_RE = re.compile(r"^(LBB\w+|\.LBB\w+):\s*(?:[;#@](.*))?$")
_ASM_BB_COMMENT_RE = re.compile(r"^[;#]\s*%bb\.(\d+):\s*(?:[;#](.*))?$")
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
            ir_info = analyze_ir_function(ir_txt, target_fn, file_stem_hint=src.stem, source_span=span)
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
        loop_metrics=ir_info.get("loop_metrics", []),
        pairwise_scan=ir_info.get("pairwise_scan", False),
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
        mca=mca_res,
    )
