"""Static LLVM-IR, Compiler Vectorization Remarks, Native Assembly & `llvm-mca` Forensics (`ir_asm_analyzer.py`).

Supports:
  1. Rust crates (`src/lib.rs` + sibling modules like `hc.rs`, `block.rs`, `simd.rs`) and standalone `.rs` files
     via `rustc -C opt-level=3 -C debuginfo=1 -C remark=loop-vectorize --emit=llvm-ir,asm`.
  2. C / C++ sources via `clang / clang++ -O3 -gline-tables-only -Rpass=loop-vectorize -Rpass-missed=loop-vectorize`.
  3. Existing compiled binaries (Mach-O / ELF) via `llvm-objdump --disassemble-symbols` + `llvm-mca`.

Computes:
  - Exact CFG Dominators (`Dom(u)`) on LLVM IR basic blocks for natural-loop detection (`num_loops`, `max_loop_depth`).
  - Vector vs. scalar instruction & memory classification (`max_simd_bits`, `loop_vec_loads`, `loop_scalar_loads`,
    `loop_vec_alu_ops`, `swar_bitscan_ops`).
  - Hot-loop `panic_bounds_check` / slice-trap edge detection and loop-carried `phi -> gep -> load -> phi`
    pointer/index-chasing dependency chains.
  - Native inner-loop assembly extraction and live `llvm-mca` out-of-order simulation (`mca_ipc`,
    `mca_cycles_per_iter`, `mca_block_rthroughput`, and `dependency_stall_ratio = cycles_per_iter / rthroughput`).
"""
from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from .cpu_profiles import CPUProfile, resolve_cpu_profile
from .hotspot import demangle_symbols, short_symbol_leaf
from .profiler import _get_cache_root


def _find_llvm_tool(name: str) -> str | None:
    for prefix in ("/opt/homebrew/opt/llvm/bin", "/opt/homebrew/opt/llvm@23/bin", "/usr/local/opt/llvm/bin"):
        cand = Path(prefix) / name
        if cand.is_file():
            return str(cand)
    w = shutil.which(name)
    if w:
        return w
    # Check rustup llvm-tools if installed
    rustup_dir = Path.home() / ".rustup" / "toolchains"
    if rustup_dir.is_dir():
        for p in sorted(rustup_dir.glob(f"*/lib/rustlib/*/bin/{name}"), reverse=True):
            if p.is_file():
                return str(p)
    try:
        r = subprocess.run(["xcrun", "--find", name], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return None


@dataclass
class MCALoopSimulation:
    available: bool
    mcpu: str = ""
    mtriple: str = ""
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

    # CFG & Dominator-verified natural loops (LLVM IR)
    num_basic_blocks: int = 0
    num_loops: int = 0
    max_loop_depth: int = 0

    # SIMD, SWAR & Scalar Mix inside natural loops
    max_simd_bits: int = 0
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
    loop_dependent_gather_loads: int = 0
    has_loop_carried_load_chain: bool = False
    has_loop_carried_cursor_chain: bool = False

    # Native Assembly Metrics
    asm_total_insns: int = 0
    asm_simd_insns: int = 0
    asm_cond_branches: int = 0
    asm_csel_cmov_insns: int = 0
    asm_stack_spill_ops: int = 0

    # Compiler Optimization Remarks
    vectorized_remarks: list[str] = field(default_factory=list)
    missed_vectorize_remarks: list[str] = field(default_factory=list)

    # `llvm-mca` simulation of innermost hot loop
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


def _instrument_c_target_for_retention(src_text: str, target_fn: str) -> str:
    """Ensure a `static` or `FORCE_INLINE` C/C++ target function is emitted intact at `-O3` without preventing its callees from inlining."""
    if not target_fn or not re.match(r"^[A-Za-z_]\w*$", target_fn):
        return src_text
    # Match top-level definition of `target_fn(...) {` (not `;` prototype!)
    pat = re.compile(
        rf"(^[ \t]*)(?P<quals>(?:(?:static|inline|__inline__|__forceinline|LZ4_FORCE_INLINE|MEM_FORCE_INLINE|FORCE_INLINE)\s+)*)"
        rf"(?P<ret>[A-Za-z_][\w \t\*]*?\s+)(?P<fn>{re.escape(target_fn)})\b(?P<params>\s*\([^;{{}}]*\)\s*\{{)",
        flags=re.MULTILINE,
    )

    def _repl(m: re.Match[str]) -> str:
        indent = m.group(1)
        quals = m.group("quals") or ""
        keep_static = "static " if "static" in quals else ""
        ret = m.group("ret")
        # Strip inline/force-inline macros on the target function itself while keeping its body at -O3
        ret_clean = re.sub(r"\b(inline|__inline__|__forceinline|LZ4_FORCE_INLINE|MEM_FORCE_INLINE|FORCE_INLINE)\b", "", ret)
        return f"{indent}{keep_static}__attribute__((used, noinline)) {ret_clean}{m.group('fn')}{m.group('params')}"

    modified, count = pat.subn(_repl, src_text, count=1)
    return modified if count > 0 else src_text


def compile_source_to_ir_and_asm(
    source_path: str | Path,
    *,
    cpu: CPUProfile | str | None = None,
    extra_defines: dict[str, Any] | None = None,
    retain_symbol: str | None = None,
) -> tuple[str, str, list[str], str]:
    """Compile `.rs`, `.c`, or `.cpp` to `(llvm_ir_text, asm_text, compiler_remarks, backend_tag)`."""
    src = Path(source_path).resolve()
    prof = resolve_cpu_profile(cpu) if not isinstance(cpu, CPUProfile) else cpu
    defs = dict(extra_defines or {})

    # Cache key includes source mtime/hash + target CPU + defines + retained symbol
    h = hashlib.sha256()
    h.update(b"cpu_xray_ir_v2\0")
    h.update(prof.cpu_id.encode("utf-8"))
    h.update((retain_symbol or "").encode("utf-8"))
    h.update(str(sorted(defs.items())).encode("utf-8"))

    if src.suffix == ".rs":
        entry = _resolve_rust_entry_root(src)
        # Hash all `.rs` files in entry directory so edits invalidate cleanly
        for rfile in sorted(entry.parent.rglob("*.rs")):
            if "target" not in rfile.parts:
                try:
                    h.update(str(rfile).encode("utf-8"))
                    h.update(rfile.read_bytes())
                except OSError:
                    pass
    else:
        entry = src
        h.update(src.read_bytes())

    cache_dir = _get_cache_root() / "ir_asm" / h.hexdigest()[:24]
    ir_cache = cache_dir / "out.ll"
    asm_cache = cache_dir / "out.s"
    rem_cache = cache_dir / "remarks.txt"
    meta_cache = cache_dir / "backend.txt"
    if ir_cache.is_file() and asm_cache.is_file() and meta_cache.is_file():
        return (
            ir_cache.read_text(encoding="utf-8", errors="ignore"),
            asm_cache.read_text(encoding="utf-8", errors="ignore"),
            rem_cache.read_text(encoding="utf-8", errors="ignore").splitlines() if rem_cache.is_file() else [],
            meta_cache.read_text(encoding="utf-8").strip(),
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    host_isa = resolve_cpu_profile("local").isa

    if src.suffix == ".rs":
        rustc = shutil.which("rustc") or "/opt/homebrew/bin/rustc"
        cmd = [
            rustc,
            "--edition",
            "2021",
            "-C",
            "opt-level=3",
            "-C",
            "debuginfo=1",
            "-C",
            "link-dead-code",
            "-C",
            "remark=loop-vectorize",
            "--crate-type",
            "lib",
            "--emit=llvm-ir,asm",
        ]
        # Apply target-cpu if same ISA as host rustc stdlib
        if prof.isa == host_isa:
            cmd.extend(["-C", f"target-cpu={prof.llvm_mcpu}"])
        for ddir in _find_cargo_deps_dirs(entry):
            cmd.extend(["-L", f"dependency={ddir}"])
        for k, v in defs.items():
            cmd.extend(["--cfg", f'{k}="{v}"' if not isinstance(v, bool) else k])

        with tempfile.TemporaryDirectory() as tmpd:
            cmd.extend([str(entry), "--out-dir", tmpd])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            if proc.returncode != 0:
                # Fallback without target-cpu in case older rustc rejects newer mcpu name
                cmd_fb = [c for c in cmd if not c.startswith("target-cpu=")]
                if "-C" in cmd_fb:
                    # Clean orphaned `-C` before removed `target-cpu=`
                    cleaned_cmd: list[str] = []
                    skip_next = False
                    for i, tok in enumerate(cmd):
                        if skip_next:
                            skip_next = False
                            continue
                        if tok == "-C" and i + 1 < len(cmd) and cmd[i + 1].startswith("target-cpu="):
                            skip_next = True
                            continue
                        cleaned_cmd.append(tok)
                    proc = subprocess.run(cleaned_cmd, capture_output=True, text=True, timeout=45)
            if proc.returncode != 0:
                raise RuntimeError(f"rustc compile failed: {proc.stderr[-600:]}")

            ll_files = list(Path(tmpd).glob("*.ll"))
            s_files = list(Path(tmpd).glob("*.s"))
            ir_txt = ll_files[0].read_text(encoding="utf-8", errors="ignore") if ll_files else ""
            asm_txt = s_files[0].read_text(encoding="utf-8", errors="ignore") if s_files else ""
            remarks = [ln.strip() for ln in proc.stderr.splitlines() if "loop-vectorize" in ln]
            backend = f"rustc_O3_{host_isa}"

            # Bonus: if user requested cross-ISA analysis (e.g. Intel Skylake x86_64 on an ARM Mac!)
            # and Homebrew `llc` is present, we keep host IR analysis + note ISA!
    else:
        is_cpp = src.suffix in (".cc", ".cpp", ".cxx", ".hpp")
        clang = _find_llvm_tool("clang++" if is_cpp else "clang") or ("/usr/bin/clang++" if is_cpp else "/usr/bin/clang")
        base_flags = [
            "-O3",
            "-gline-tables-only",
            "-I",
            str(src.parent),
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-Rpass-analysis=loop-vectorize",
        ]
        if is_cpp:
            base_flags.append("-std=c++17")
        # Clang supports cross-target `-target` + `-mcpu`/`-march` out of the box for freestanding/stdlib-light C!
        cross_flags = ["-target", prof.llvm_mtriple]
        if prof.isa == "x86_64":
            cross_flags.append(f"-march={prof.llvm_mcpu}")
        else:
            cross_flags.append(f"-mcpu={prof.llvm_mcpu}")
        def_flags = [f"-D{k}={v}" for k, v in defs.items()]

        with tempfile.TemporaryDirectory() as tmpd:
            compile_input = src
            if retain_symbol:
                orig_c = src.read_text(encoding="utf-8", errors="ignore")
                inst_c = _instrument_c_target_for_retention(orig_c, retain_symbol)
                if inst_c != orig_c:
                    compile_input = Path(tmpd) / src.name
                    compile_input.write_text(inst_c, encoding="utf-8")

            ll_out = Path(tmpd) / "out.ll"
            s_out = Path(tmpd) / "out.s"
            p_ir = subprocess.run(
                [clang, *base_flags, *cross_flags, *def_flags, "-S", "-emit-llvm", str(compile_input), "-o", str(ll_out)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            used_cross = p_ir.returncode == 0
            active_target_flags = cross_flags if used_cross else []
            if not used_cross:
                p_ir = subprocess.run(
                    [clang, *base_flags, *def_flags, "-S", "-emit-llvm", str(compile_input), "-o", str(ll_out)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if p_ir.returncode != 0:
                    raise RuntimeError(f"clang IR compile failed: {p_ir.stderr[-600:]}")
            p_asm = subprocess.run(
                [clang, *base_flags, *active_target_flags, *def_flags, "-S", str(compile_input), "-o", str(s_out)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if p_asm.returncode != 0:
                raise RuntimeError(f"clang ASM compile failed: {p_asm.stderr[-600:]}")

            ir_txt = ll_out.read_text(encoding="utf-8", errors="ignore")
            asm_txt = s_out.read_text(encoding="utf-8", errors="ignore")
            remarks = [ln.strip() for ln in p_ir.stderr.splitlines() if "loop-vectorize" in ln or "remark:" in ln]
            backend = f"clang_O3_{prof.isa if used_cross else host_isa}"

    ir_cache.write_text(ir_txt, encoding="utf-8")
    asm_cache.write_text(asm_txt, encoding="utf-8")
    rem_cache.write_text("\n".join(remarks), encoding="utf-8")
    meta_cache.write_text(backend, encoding="utf-8")
    return ir_txt, asm_txt, remarks, backend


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


def _select_best_symbol(
    candidates: list[str],
    target_fn: str,
    file_stem_hint: str = "",
) -> str | None:
    if not candidates:
        return None
    dem_map = demangle_symbols(candidates)
    bare_target = short_symbol_leaf(target_fn)
    scored: list[tuple[int, str]] = []
    for raw in candidates:
        dem = dem_map.get(raw, raw)
        leaf = short_symbol_leaf(dem)
        score = 0
        if raw == target_fn or raw == f"_{target_fn}" or dem == target_fn:
            score += 100
        if leaf == bare_target:
            score += 70
        elif bare_target.lower() in leaf.lower():
            score += 30
        if file_stem_hint and f"::{file_stem_hint}::" in dem:
            score += 25
        if "::tests::" in dem or "fmt::Debug" in dem or "drop_in_place" in dem:
            score -= 80
        if score > 0:
            scored.append((score, raw))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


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


def analyze_ir_function(ir_txt: str, target_fn: str, *, file_stem_hint: str = "") -> dict[str, Any]:
    """Analyze the matching LLVM IR function for loops, SIMD width, bounds-checks, and load-to-addr chains."""
    funcs = _extract_ir_functions(ir_txt)
    matched = _select_best_symbol([f[0] for f in funcs], target_fn, file_stem_hint=file_stem_hint)
    if not matched:
        return {"found": False}
    body_lines = next(b for s, b in funcs if s == matched)

    # Parse basic blocks and terminator edges
    blocks: list[str] = []
    block_insns: dict[str, list[str]] = {}
    cur_bb = "entry"
    blocks.append(cur_bb)
    block_insns[cur_bb] = []

    label_re = re.compile(r"^([A-Za-z0-9_$.]+):\s*(?:;.*)?$")
    target_lbl_re = re.compile(r"label\s+%([A-Za-z0-9_$.]+)")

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
        if insns:
            # Handle multi-line `switch` by scanning trailing instructions without `=`
            term_chunk = " ".join(insns[-4:]) if any(x.startswith("switch ") for x in insns[-6:]) else insns[-1]
            if any(insns[-1].startswith(t) for t in ("br ", "switch ", "invoke ", "callbr ")) or "label %" in term_chunk:
                succs[b] = list(dict.fromkeys(target_lbl_re.findall(term_chunk)))

    num_loops, max_depth, b_depth, loops = _compute_natural_loops(blocks, succs)

    max_simd = 0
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
                if any(op_txt.startswith(k) for k in ("udiv ", "sdiv ", "urem ", "srem ", "fdiv ")):
                    div_rem += 1

            if "llvm.cttz" in op_txt or "llvm.ctlz" in op_txt:
                swar_ops += 1
            if op_txt.startswith("select "):
                select_ops += 1
            if op_txt.startswith("br i1 "):
                cond_br += 1
                for tgt in target_lbl_re.findall(op_txt):
                    if tgt in panic_blocks:
                        bounds_edges += 1
            if ("call " in op_txt) and ("llvm." not in op_txt):
                loop_calls += 1

        if any(h == b for h, _, _ in loops):
            for ins in block_insns[b]:
                pm = re.match(r"^(%[A-Za-z0-9_$.]+)\s*=\s*phi\s+(.+)$", ins)
                if pm:
                    header_phis.setdefault(b, []).append((pm.group(1), pm.group(2)))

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
        "num_basic_blocks": len(blocks),
        "num_loops": num_loops,
        "max_loop_depth": max_depth,
        "max_simd_bits": max_simd,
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
        "loop_dependent_gather_loads": dep_gather_loads,
        "has_loop_carried_load_chain": has_load_chain,
        "has_loop_carried_cursor_chain": has_cursor_chain,
    }


# ---------------------------------------------------------------------------
# Native Assembly Extraction & `llvm-mca` Inner-Loop Simulation
# ---------------------------------------------------------------------------

_ASM_LABEL_DEF_RE = re.compile(r"^([A-Za-z0-9_$.]+):\s*(?:[;#@].*)?$")
_AARCH64_SIMD_MNEM = re.compile(r"^(ld[1-4]|st[1-4]|ldr\s+q|str\s+q|ldp\s+q|stp\s+q|eor\.|orr\.|and\.|add\.|sub\.|mul\.|cmeq|cmhi|cmhs|shrn|ushr|ushl|tbl|tbx|zip1|zip2|uzp1|uzp2|trn1|trn2|dup|ins|umov|addv|uaddlv|udot|fmla|fadd\.)")
_X86_SIMD_MNEM = re.compile(r"^v?(movdqu|movdqa|movups|movaps|pxor|por|pand|padd|psub|pcmpeq|pcmpgt|pmovmskb|pshufb|punpck|vpblend|vperm|vfmadd|vbroadcast)")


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
    isa = "aarch64" if "arm64" in dp.stdout.lower() or "aarch64" in dp.stdout.lower() else "x86_64"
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


def _sanitize_mca_insns(raw_insns: list[str]) -> list[str]:
    out: list[str] = []
    for ln in raw_insns:
        op = ln.split()[0].lower()
        if op in ("b", "jmp", "ret", "retq") or op.startswith(("b.", "cbz", "cbnz", "tbz", "tbnz", "bl", "call", "j")):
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


def _extract_innermost_asm_loop(asm_lines: list[str]) -> list[str]:
    """Extract the steady-state hot-cycle trace of the dominant loop in `asm_lines` for `llvm-mca`."""
    bbs: list[dict[str, Any]] = []
    bb_map: dict[str, int] = {}
    cur_bb: dict[str, Any] | None = None
    synth_idx = 0
    br_target_re = re.compile(r"\b(LBB\w+|\.LBB\w+)\b")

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
            cur_bb = {"name": bname, "cmt": cmt, "insns": [], "br_targets": [], "uncond": False}
            bbs.append(cur_bb)
            bb_map[bname] = len(bbs) - 1
            continue

        if _ASM_LABEL_DEF_RE.match(s) or s.startswith((";", "//", "#")):
            continue

        ins_clean = re.sub(r"(?:;.*|//.*|\s+#\s+.*)$", "", s).strip()
        if not ins_clean:
            continue

        if cur_bb is None:
            cur_bb = {"name": "__entry", "cmt": "", "insns": [], "br_targets": [], "uncond": False}
            bbs.append(cur_bb)
            bb_map["__entry"] = 0

        cur_bb["insns"].append(ins_clean)
        op = ins_clean.split()[0].lower()
        for tgt in br_target_re.findall(ins_clean):
            cur_bb["br_targets"].append(tgt)
        if op in ("b", "jmp", "ret", "retq"):
            cur_bb["uncond"] = True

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

        # Fallback to exact CFG Dominator natural loops on ASM blocks if MachineLoopInfo comments weren't emitted
        if not loop_clusters:
            _, _, _, dom_loops = _compute_natural_loops([b["name"] for b in bbs], succs)
            for h_name, _, lset in dom_loops:
                loop_clusters[h_name] |= lset

        if loop_clusters:
            ranked_headers = sorted(
                loop_clusters.items(),
                key=lambda kv: _score_asm_loop_cluster([ins for bn in kv[1] for ins in bbs[bb_map[bn]]["insns"]]),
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
                for cyc in cycles:
                    raw_c = [ins for bn in cyc for ins in bbs[bb_map[bn]]["insns"]]
                    san_c = _sanitize_mca_insns(raw_c)
                    if 2 <= len(san_c) <= 140:
                        sc = _score_asm_loop_cluster([x.strip() for x in san_c])
                        # Prefer realistic steady-state hot path (8..64 insns) over bloated slow-path detours
                        if 8 <= len(san_c) <= 64:
                            sc *= 1.35
                        if sc > best_cycle_score:
                            best_cycle_score = sc
                            best_cycle_insns = san_c
                if best_cycle_insns:
                    return best_cycle_insns

                # Single-header / non-cyclic fallback over header + immediate cluster blocks
                cluster_ordered = [b["name"] for b in bbs if b["name"] in cluster_nodes]
                raw_all = [ins for bn in cluster_ordered for ins in bbs[bb_map[bn]]["insns"]]
                san_all = _sanitize_mca_insns(raw_all)[:96]
                if san_all:
                    return san_all

    # Fallback: straight-line instruction body (excluding prologue/epilogue calls/ret)
    all_raw = [ins for b in bbs for ins in b["insns"]]
    return _sanitize_mca_insns(all_raw)[:80]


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
        )

    snippet = "\n".join(loop_insns) + "\n"
    cmd = [
        mca_bin,
        f"-mtriple={cpu.llvm_mtriple}",
        f"-mcpu={cpu.llvm_mcpu}",
        f"-iterations={iterations}",
        "-bottleneck-analysis",
    ]
    proc = subprocess.run(cmd, input=snippet, capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 and cpu.llvm_mcpu in ("apple-m4", "znver5"):
        fb_mcpu = "apple-m2" if cpu.isa == "aarch64" else "znver4"
        cmd[2] = f"-mcpu={fb_mcpu}"
        proc = subprocess.run(cmd, input=snippet, capture_output=True, text=True, timeout=15)

    if proc.returncode != 0:
        return MCALoopSimulation(
            available=False,
            mcpu=cpu.llvm_mcpu,
            mtriple=cpu.llvm_mtriple,
            loop_asm_insns=len(loop_insns),
            bottleneck_notes=[f"llvm-mca skipped: {proc.stderr.strip()[:160]}"],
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

    return MCALoopSimulation(
        available=True,
        mcpu=cpu.llvm_mcpu,
        mtriple=cpu.llvm_mtriple,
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
) -> StaticCodeProfile:
    """Compile `source_path` and build a full `StaticCodeProfile` (IR CFG + remarks + ASM + `llvm-mca`)."""
    src = Path(source_path).resolve()
    prof = resolve_cpu_profile(cpu) if not isinstance(cpu, CPUProfile) else cpu
    ir_txt, asm_txt, remarks, backend = compile_source_to_ir_and_asm(
        src,
        cpu=prof,
        extra_defines=extra_defines,
        retain_symbol=function_name,
    )

    ir_info = analyze_ir_function(ir_txt, function_name, file_stem_hint=src.stem)
    asm_funcs = _extract_asm_functions(asm_txt)
    matched_asm_sym = _select_best_symbol(list(asm_funcs.keys()), function_name, file_stem_hint=src.stem)
    asm_lines = asm_funcs.get(matched_asm_sym, []) if matched_asm_sym else []

    asm_total = asm_simd = asm_cbr = asm_csel = asm_spills = 0
    simd_re = _AARCH64_SIMD_MNEM if prof.isa == "aarch64" else _X86_SIMD_MNEM

    for raw in asm_lines:
        s = raw.strip()
        if not s or s.startswith((".", ";", "//", "#")) or _ASM_LABEL_DEF_RE.match(s):
            continue
        asm_total += 1
        mnem = s.split()[0].lower()
        if simd_re.match(s.lower()) or (", v" in s.lower() and prof.isa == "aarch64") or ("ymm" in s.lower() or "xmm" in s.lower()):
            asm_simd += 1
        if mnem.startswith(("b.", "cbz", "cbnz", "tbz", "tbnz")) or (prof.isa == "x86_64" and mnem.startswith("j") and mnem != "jmp"):
            asm_cbr += 1
        if mnem.startswith(("csel", "csinc", "csinv", "csneg", "cset", "cmov")):
            asm_csel += 1
        if ("[sp" in s or "%rsp)" in s) and mnem.startswith(("ldr", "str", "ldp", "stp", "mov")):
            asm_spills += 1

    # Filter compiler remarks relevant to this file
    fname_tag = src.name
    vec_ok = [r for r in remarks if fname_tag in r and ("vectorized loop" in r or "(success)" in r)]
    vec_miss = [r for r in remarks if fname_tag in r and ("not vectorized" in r or "missed" in r or "cannot" in r)]
    if not vec_ok and ir_info.get("max_simd_bits", 0) >= 128:
        vec_ok = [r for r in remarks if "vectorized loop" in r][:2]

    loop_body = _extract_innermost_asm_loop(asm_lines)
    # Run llvm-mca: Clang cross-target produces matching ISA ASM directly!
    asm_isa = "x86_64" if "x86_64" in backend else ("aarch64" if "aarch64" in backend else resolve_cpu_profile("local").isa)
    mca_cpu = prof if prof.isa == asm_isa else resolve_cpu_profile("local")
    mca_res = run_llvm_mca_on_loop(loop_body, mca_cpu)

    matched_sym = ir_info.get("matched_symbol") or matched_asm_sym or function_name
    return StaticCodeProfile(
        function_name=function_name,
        matched_symbol=matched_sym,
        compile_backend=backend,
        isa=asm_isa,
        num_basic_blocks=int(ir_info.get("num_basic_blocks", 0)),
        num_loops=int(ir_info.get("num_loops", 0)),
        max_loop_depth=int(ir_info.get("max_loop_depth", 0)),
        max_simd_bits=max(int(ir_info.get("max_simd_bits", 0)), 128 if asm_simd > 0 and asm_isa == "aarch64" else 0),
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
        loop_dependent_gather_loads=int(ir_info.get("loop_dependent_gather_loads", 0)),
        has_loop_carried_load_chain=bool(ir_info.get("has_loop_carried_load_chain", False)),
        has_loop_carried_cursor_chain=bool(ir_info.get("has_loop_carried_cursor_chain", False)),
        asm_total_insns=asm_total,
        asm_simd_insns=asm_simd,
        asm_cond_branches=asm_cbr,
        asm_csel_cmov_insns=asm_csel,
        asm_stack_spill_ops=asm_spills,
        vectorized_remarks=vec_ok[:4],
        missed_vectorize_remarks=vec_miss[:4],
        mca=mca_res,
    )
