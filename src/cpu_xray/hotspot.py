"""Outer-Layer Hotspot Discovery, Amdahl Ranker, and Self-Contained Optimization Chunk Extractor (`hotspot.py`).

Solves the key CPU-vs-GPU outer-layer problem for LLM optimization:
  1. `discover_hotspots(...)`: Profiles a binary + workload (via unprivileged `/usr/bin/sample` + `cpu_runner`
     hardware cycle/IPC/P-core counters on macOS, Instruments `.trace` bundles via `xcrun xctrace`, or `perf`
     on Linux) AND/OR statically scans a Rust/C/C++ source tree for high-intensity loop/table candidates.
  2. Maps sampled PCs and DWARF line info to exact functions, caller->callee loop owners, and Amdahl leverage
     (`exclusive_pct`, `whole_program_speedup_if_2x`, `max_theoretical_speedup`).
  3. `extract_optimization_chunk(...)`: Slices a multi-thousand-line crate/repo down to a surgical,
     self-contained ~80-220 line optimization unit containing:
       - Module/crate invariants (`#![forbid(unsafe_code)]`, `#![no_std]`, `Cargo.toml` MSRV),
       - Referenced `const` parameters + static table byte-footprint math (`1 << HASH_LOG` -> KiB vs L1D/L2!),
       - Referenced `struct` definitions,
       - Intra-crate `#[inline]` / `static inline` callees invoked inside the hot function,
       - Exact `file:start_line-end_line` source span of the target function.
"""
from __future__ import annotations

import collections
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time
from typing import Any
import xml.etree.ElementTree as ET

from .profiler import ExecSample, exec_with_counters, safe_unlink_regular
from .c_context import C_SUFFIXES, CPreprocessingError, active_items, original_span, resolve_c_context
from .sampled_code import SampledCodeReport
from .sinks import stdout_sink

_SAMPLE_NODE_RE = re.compile(
    r"^(?P<prefix>[\s+!:|]*?)(?P<count>\d+)\s+(?P<sym>.+?)\s+\(in\s+(?P<bin>[^)]+)\)"
    r"(?:\s+\+\s+(?P<offsets>[\d,.xXa-fA-F]+))?"
    r"(?:\s+\[(?P<addrs>[^\]]+)\])?"
    r"(?:\s+(?P<loc>\S+:\d+))?\s*$"
)

_SYSTEM_BINS = {
    "dyld",
    "libsystem_pthread.dylib",
    "libsystem_kernel.dylib",
    "libsystem_c.dylib",
    "libsystem_platform.dylib",
    "libsystem_malloc.dylib",
    "libdispatch.dylib",
}

_RUST_FN_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+(?P<name>[A-Za-z_]\w*)\b",
    re.MULTILINE,
)
_RUST_STRUCT_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:pub(?:\([^)]*\))?\s+)?struct\s+(?P<name>[A-Za-z_]\w*)\b",
    re.MULTILINE,
)
_RUST_CONST_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?const\s+(?P<name>[A-Z][A-Z0-9_]*)\s*:\s*(?P<ty>[^=]+?)\s*=\s*(?P<val>[^;]+);",
    re.MULTILINE,
)
_RUST_ELEM_BYTES = {
    "u8": 1, "i8": 1, "u16": 2, "i16": 2,
    "u32": 4, "i32": 4, "u64": 8, "i64": 8, "usize": 8,
}
_C_DEFINE_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+(?P<name>[A-Z_][A-Z0-9_]*)[ \t]+(?P<val>[^\r\n/\\]+)",
    re.MULTILINE,
)
_C_CONTROL_KEYWORDS = {
    "if", "else", "for", "while", "switch", "do", "return", "sizeof", "alignof", "typeof", "__typeof__", "catch",
}

_RUST_KEYWORDS = {
    "if", "else", "for", "while", "loop", "match", "return", "let", "mut", "pub", "fn", "struct",
    "enum", "impl", "trait", "where", "use", "mod", "const", "static", "true", "false", "Some",
    "None", "Ok", "Err", "usize", "u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32", "i64",
    "isize", "bool", "f32", "f64", "Vec", "Self", "self", "super", "crate", "debug_assert",
    "debug_assert_eq", "assert", "assert_eq", "min", "max", "len", "is_empty", "try_into",
    "unwrap", "from_le_bytes", "to_le_bytes", "wrapping_mul", "wrapping_add", "wrapping_sub",
    "saturating_sub", "trailing_zeros", "leading_zeros", "chunks_exact", "chunks_exact_mut",
    "copy_from_slice", "fill", "get", "get_mut", "split_at", "split_at_mut", "iter", "zip",
    "enumerate",
}


def _find_cxx_demangler() -> str | None:
    for cand in (
        "/opt/homebrew/opt/llvm/bin/llvm-cxxfilt",
        shutil.which("llvm-cxxfilt"),
        shutil.which("c++filt"),
    ):
        if cand and Path(cand).is_file():
            return cand
    try:
        p = subprocess.run(["xcrun", "--find", "llvm-cxxfilt"], capture_output=True, text=True, timeout=3)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    except Exception:
        pass
    return None


def _find_demangler() -> str | None:
    rustfilt = shutil.which("rustfilt")
    if rustfilt and Path(rustfilt).is_file():
        return rustfilt
    return _find_cxx_demangler()


def _run_demangler_tool(tool: str, abi_symbols: list[str]) -> list[str] | None:
    # abi_symbols already stripped any extra Mach-O leading underscore (__Z -> _Z, __R -> _R).
    # Pass -n (--no-strip-underscore) to c++filt / llvm-cxxfilt so Darwin toolchains (e.g. Xcode 16)
    # that default to Mach-O underscore stripping do not eat the ABI leading underscore.
    cmd = [tool] if Path(tool).name == "rustfilt" else [tool, "-n"]
    try:
        proc = subprocess.run(
            cmd,
            input="\n".join(abi_symbols) + "\n",
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            lines = proc.stdout.splitlines()
            if len(lines) == len(abi_symbols):
                return [re.sub(r"::h[0-9a-f]{16}$", "", ln.strip()) for ln in lines]
    except Exception:
        pass
    return None


def demangle_symbols(symbols: list[str]) -> dict[str, str]:
    """Demangle Rust (`_RNv...` / `_ZN...`) and C++ symbols cleanly."""
    if not symbols:
        return {}
    uniq = sorted(set(symbols))
    # Plain C declarations pass through unchanged. Skip subprocess startup
    # for these batches, preserving possible Rust names without the ABI
    # underscore (R... and ZN...) and all decorated or mixed batches.
    if all(re.fullmatch(r"(?!R|ZN)[a-zA-Z][a-zA-Z0-9_]*", name) for name in uniq):
        return {name: name for name in uniq}
    # Mach-O prefixes external names with another underscore. Demanglers expect
    # the ABI spelling (_R / _Z), but callers still need the original symbol key.
    abi_symbols = [s[1:] if s.startswith(("__R", "__Z")) else s for s in uniq]
    tool = _find_demangler()
    out: dict[str, str] = {}
    if tool:
        decoded = _run_demangler_tool(tool, abi_symbols)
        if decoded is not None:
            # rustfilt demangles Rust (_R / Rust _ZN) but leaves C++ Itanium symbols (_Z...) unchanged;
            # chain remaining _Z/_R symbols through llvm-cxxfilt / c++filt -n when available.
            if Path(tool).name == "rustfilt":
                rem_idx = [
                    i for i, (abi, dec) in enumerate(zip(abi_symbols, decoded))
                    if dec == abi and abi.startswith(("_Z", "_R"))
                ]
                if rem_idx:
                    cxx_tool = _find_cxx_demangler()
                    if cxx_tool and cxx_tool != tool:
                        cxx_dec = _run_demangler_tool(cxx_tool, [abi_symbols[i] for i in rem_idx])
                        if cxx_dec is not None:
                            for idx, val in zip(rem_idx, cxx_dec):
                                decoded[idx] = val
            for raw, dec in zip(uniq, decoded):
                out[raw] = dec
            return out

    for s in uniq:
        if s.startswith(("_ZN", "__ZN")):
            parts = re.findall(r"(\d+)([A-Za-z0-9_$]+)", s)
            names = [p[1][: int(p[0])] for p in parts if len(p[1]) >= int(p[0])]
            if names and re.match(r"^h[0-9a-f]{16}$", names[-1]):
                names = names[:-1]
            out[s] = "::".join(names) if names else s
        else:
            out[s] = s.lstrip("_") if s.startswith("__") else s
    return out


def _source_function_path(demangled: str) -> str:
    """Strip type arguments/signatures only for locating a source declaration."""
    no_gen = re.sub(r"<[^<>]*>", "", demangled)
    while "<" in no_gen and ">" in no_gen:
        nxt = re.sub(r"<[^<>]*>", "", no_gen)
        if nxt == no_gen:
            break
        no_gen = nxt
    return no_gen.split("(", 1)[0].strip().rstrip(":")


def short_symbol_leaf(demangled: str) -> str:
    """Return the declaration name, not a particular compiled specialization."""
    no_sig = _source_function_path(demangled)
    parts = [p for p in no_sig.split("::") if p and not p.startswith("{")]
    return parts[-1] if parts else no_sig


@dataclass
class HotspotEntry:
    rank: int
    symbol: str
    demangled: str
    bare_name: str
    binary: str
    exclusive_pct: float
    inclusive_pct: float
    exclusive_weight: float
    inclusive_weight: float
    top_caller: str
    source_location: str | None = None
    hot_offsets: list[str] = field(default_factory=list)
    # Frames folded into this row: inlined toolchain-library helpers (Rust
    # core/std, C++ STL, Zig std), or for a Python function the native code it
    # was running ("(bytecode)" for the interpreter loop): [{function, exclusive_pct}].
    inlined_library_helpers: list[dict[str, Any]] = field(default_factory=list)
    amdahl_speedup_if_1_5x: float | None = 1.0
    amdahl_speedup_if_2_0x: float | None = 1.0
    amdahl_max_ceiling: float | None = 1.0
    # The full path debug info gives for `source_location`, which shows only the file name.
    source_path: str | None = None
    # The compiled function this row was mostly inlined into (itself when it was not), and the
    # share of all samples inside that compiled function, across every row.
    compiled_function: str | None = None
    compiled_function_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HotspotReport:
    mode: str                       # "live_sample", "xctrace", "static_scan"
    total_weight: float
    weight_unit: str                # "samples", "cycles", "ms", "static_score"
    exec_counters: ExecSample | None = None
    bottleneck_shares: dict[str, float] = field(default_factory=dict)
    hotspots: list[HotspotEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sampled_code: SampledCodeReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_amdahl(share_0_to_1: float) -> tuple[float, float, float]:
    p = max(0.0, min(0.995, share_0_to_1))
    s15 = 1.0 / ((1.0 - p) + p / 1.5)
    s20 = 1.0 / ((1.0 - p) + p / 2.0)
    smax = 1.0 / max(0.01, 1.0 - p)
    return round(s15, 3), round(s20, 3), round(min(20.0, smax), 3)


def parse_macos_sample_output(
    sample_txt: str,
    *,
    include_system: bool = False,
    top_k: int = 12,
    binary_path: str | Path | None = None,
    attribute_library: bool = False,
) -> HotspotReport:
    """Parse stack shares; suppress Amdahl when blocked/multiple threads confound CPU work."""
    load_addr_m = re.search(r"^Load Address:\s+(0x[0-9a-fA-F]+)", sample_txt, flags=re.MULTILINE)
    load_addr = load_addr_m.group(1) if load_addr_m else None
    cg_idx = sample_txt.find("Call graph:")
    end_idx = sample_txt.find("Total number in stack")
    if end_idx < 0:
        end_idx = sample_txt.find("Binary Images:")
    body = sample_txt[cg_idx:end_idx] if cg_idx >= 0 else sample_txt

    nodes: list[dict[str, Any]] = []
    for raw_line in body.splitlines():
        m = _SAMPLE_NODE_RE.match(raw_line)
        if not m:
            continue
        depth = len(m.group("prefix") or "")
        raw_addrs = (m.group("addrs") or "").strip()
        first_hex_addr = next((a for a in raw_addrs.split(",") if a.strip().startswith("0x")), "")
        nodes.append(
            {
                "depth": depth,
                "count": float(m.group("count")),
                "sym": m.group("sym").strip(),
                "bin": m.group("bin").strip(),
                "offsets": (m.group("offsets") or "").strip(),
                "first_addr": first_hex_addr.strip(),
                "loc": (m.group("loc") or "").strip(),
                "children_sum": 0.0,
                "parent_idx": -1,
            }
        )

    stack: list[int] = []
    for idx, node in enumerate(nodes):
        while stack and nodes[stack[-1]]["depth"] >= node["depth"]:
            stack.pop()
        if stack:
            p_idx = stack[-1]
            node["parent_idx"] = p_idx
            nodes[p_idx]["children_sum"] += node["count"]
        stack.append(idx)

    # `sample` observes sleeping threads too, unlike an on-CPU sampler.
    ambiguous_work = sum(n["parent_idx"] < 0 for n in nodes) > 1 or any(
        re.search(r"(?i)(?:wait|sleep|mach_msg|kevent|workq_kernreturn)", n["sym"])
        for n in nodes
    )

    # Resolve inlined DWARF leaf functions (`static` C / Rust LTO) on leaf nodes using `/usr/bin/atos -i` when binary_path is known
    atos_bin = "/usr/bin/atos"
    if binary_path and load_addr and Path(binary_path).is_file() and Path(atos_bin).is_file():
        target_bname = Path(binary_path).name
        leaf_addrs = sorted(
            {
                n["first_addr"]
                for n in nodes
                if (n["count"] - n["children_sum"]) > 0 and n["bin"] == target_bname and n["first_addr"]
            }
        )
        if leaf_addrs:
            try:
                ap = subprocess.run(
                    [atos_bin, "-i", "-o", str(binary_path), "-l", load_addr, *leaf_addrs],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if ap.returncode == 0:
                    # `atos -i` separates multiple address results by blank lines, or prints inline stack per address
                    # Query individually if <= 8 addresses for unambiguous mapping
                    addr_to_inline: dict[str, tuple[str, str, str | None]] = {}
                    for addr in leaf_addrs[:8]:
                        sp_a = subprocess.run(
                            [atos_bin, "-i", "-o", str(binary_path), "-l", load_addr, addr],
                            capture_output=True,
                            text=True,
                            timeout=3,
                        )
                        inl_lines = [ln.strip() for ln in sp_a.stdout.splitlines() if ln.strip()]
                        if inl_lines:
                            # Top line is innermost inlined frame: `LZ4MID_compress (in exe) (lz4hc.c:793)`
                            im = re.match(r"^(?P<fn>.+?)\s+\(in\s+[^)]+\)(?:\s+\((?P<loc>[^)]+:\d+)\))?", inl_lines[0])
                            caller_inl = None
                            if len(inl_lines) >= 2:
                                cm = re.match(r"^(?P<fn>.+?)\s+\(in\s+[^)]+\)", inl_lines[1])
                                if cm:
                                    caller_inl = cm.group("fn").strip()
                            if im:
                                addr_to_inline[addr] = (im.group("fn").strip(), im.group("loc") or "", caller_inl)
                    for n in nodes:
                        if (n["count"] - n["children_sum"]) > 0 and n["first_addr"] in addr_to_inline:
                            inl_fn, inl_loc, inl_caller = addr_to_inline[n["first_addr"]]
                            if inl_fn and not inl_fn.startswith("0x"):
                                n["sym"] = inl_fn
                                if inl_loc:
                                    n["loc"] = inl_loc
                                if inl_caller:
                                    n["inlined_into"] = inl_caller
            except Exception:
                pass

    excl = collections.Counter()
    incl = collections.Counter()
    sym_bin: dict[str, str] = {}
    sym_loc: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    sym_off: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    caller_pair: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    helpers: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for node in nodes:
        self_w = max(0.0, node["count"] - node["children_sum"])
        if not include_system and node["bin"] in _SYSTEM_BINS:
            if not attribute_library or not self_w:
                continue
            # Move only this frame's own samples. The caller's inclusive count
            # already includes the entire subtree, including nested libc calls.
            parent = node["parent_idx"]
            while parent >= 0 and nodes[parent]["bin"] in _SYSTEM_BINS:
                parent = nodes[parent]["parent_idx"]
            if parent < 0:
                continue
            caller = nodes[parent]
            helpers[caller["sym"]][node["sym"]] += self_w
            node = caller
        else:
            # Count recursive frames once per stack.
            anc = node["parent_idx"]
            while anc >= 0 and nodes[anc]["sym"] != node["sym"]:
                anc = nodes[anc]["parent_idx"]
            if anc < 0:
                incl[node["sym"]] += node["count"]
        sym = node["sym"]
        sym_bin[sym] = node["bin"]

        if self_w > 0:
            excl[sym] += self_w
            if node["loc"] and not node["loc"].endswith(":0"):
                sym_loc[sym][node["loc"]] += self_w
            if node["offsets"]:
                sym_off[sym][f"+{node['offsets']}"] += self_w
            p_idx = node["parent_idx"]
            caller_sym = node.get("inlined_into") or (nodes[p_idx]["sym"] if p_idx >= 0 else "(root)")
            caller_pair[sym][caller_sym] += self_w

    # Filtering display rows must not inflate whole-workload leverage.
    total_excl = sum(max(0.0, node["count"] - node["children_sum"]) for node in nodes)
    all_syms = list(set(excl.keys()) | set(incl.keys()) | {c for cs in caller_pair.values() for c in cs})
    demangled_map = demangle_symbols(all_syms)

    ranked_syms = sorted(
        excl.keys() if total_excl > 0 else incl.keys(),
        key=lambda s: (excl[s], incl[s]),
        reverse=True,
    )[:top_k]

    denom = total_excl if total_excl > 0 else max(incl.values(), default=1.0)
    entries: list[HotspotEntry] = []
    for r_idx, sym in enumerate(ranked_syms, start=1):
        ex_w = excl[sym]
        in_w = max(ex_w, incl[sym])
        ex_pct = (ex_w / denom * 100.0) if denom > 0 else 0.0
        in_pct = min(100.0, (in_w / denom * 100.0)) if denom > 0 else 0.0
        # Speeding up this function's own work does not accelerate its callees.
        s15, s20, smax = (
            (None, None, None) if ambiguous_work
            else _compute_amdahl(ex_w / denom if denom > 0 else 0.0)
        )
        top_caller_raw = caller_pair[sym].most_common(1)[0][0] if caller_pair[sym] else "(root)"
        top_loc = sym_loc[sym].most_common(1)[0][0] if sym_loc[sym] else None
        offs = [k for k, _ in sym_off[sym].most_common(4)]
        dem = demangled_map.get(sym, sym)
        entries.append(
            HotspotEntry(
                rank=r_idx,
                symbol=sym,
                demangled=dem,
                bare_name=short_symbol_leaf(dem),
                binary=sym_bin.get(sym, "?"),
                exclusive_pct=round(ex_pct, 2),
                inclusive_pct=round(in_pct, 2),
                exclusive_weight=round(ex_w, 1),
                inclusive_weight=round(in_w, 1),
                top_caller=demangled_map.get(top_caller_raw, top_caller_raw),
                source_location=top_loc,
                hot_offsets=offs,
                inlined_library_helpers=[
                    {"function": helper, "exclusive_pct": round(weight / denom * 100.0, 2)}
                    for helper, weight in helpers[sym].most_common(8)
                ],
                amdahl_speedup_if_1_5x=s15,
                amdahl_speedup_if_2_0x=s20,
                amdahl_max_ceiling=smax,
            )
        )

    return HotspotReport(
        mode="live_sample",
        total_weight=round(denom, 1),
        weight_unit="samples",
        hotspots=entries,
        warnings=["AMDAHL_UNAVAILABLE: blocked or multiple thread stacks do not establish CPU-work shares."]
        if ambiguous_work else [],
    )


def parse_xctrace_bundle(trace_path: str | Path, *, table: str = "cpu-profile", top_k: int = 12,
                        binary_path: str | Path | None = None, warmup_seconds: float = 0.0,
                        sample_seconds: float | None = None,
                        debug_file: str | Path | None = None) -> HotspotReport:
    """Import an Apple Instruments `.trace` bundle (`cpu-profile`, `time-profile`, `CountingModeSamples`)."""
    if debug_file is not None and binary_path is None:
        raise ValueError("debug_file requires binary_path for instruction resolution")
    if binary_path is not None:
        from .trace_instructions import parse_instruction_trace
        return parse_instruction_trace(trace_path, binary_path, warmup_seconds=warmup_seconds,
                                       sample_seconds=sample_seconds, top_k=top_k, debug_file=debug_file)
    trace_s = str(trace_path)
    warnings: list[str] = []
    used_table = table
    xml_txt = ""
    for cand_table in ([table] if table != "auto" else ["cpu-profile", "time-profile", "CountingModeSamples"]):
        p = subprocess.run(
            ["xcrun", "xctrace", "export", "--input", trace_s, "--xpath", f'/trace-toc/run[@number="1"]/data/table[@schema="{cand_table}"]'],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if p.returncode == 0 and "<row>" in p.stdout:
            xml_txt = p.stdout
            used_table = cand_table
            break
    if not xml_txt:
        return HotspotReport(
            mode="xctrace",
            total_weight=0.0,
            weight_unit="cycles",
            warnings=[f"No `{table}` rows exported from {trace_s}"],
        )

    root = ET.fromstring(xml_txt)
    refs = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}

    def resolve(el: ET.Element | None) -> ET.Element | None:
        if el is not None and "ref" in el.attrib:
            return refs.get(el.attrib["ref"], el)
        return el

    has_cycles = root.find(".//cycle-weight") is not None
    w_tag, scale, unit = ("cycle-weight", 1.0, "cycles") if has_cycles else ("weight", 1e6, "ms")

    excl = collections.Counter()
    incl = collections.Counter()
    caller_pair: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    sym_bin: dict[str, str] = {}
    total = 0.0

    for row in root.iter("row"):
        bt = resolve(row.find("tagged-backtrace"))
        if bt is None:
            continue
        frames = [resolve(f) for f in bt.findall("frame")]
        frames = [f for f in frames if f is not None]
        if not frames:
            continue
        w_el = resolve(row.find(w_tag))
        if w_el is None or not w_el.text:
            continue
        w = float(w_el.text) / scale
        total += w
        names = [f.get("name", "?") for f in frames]
        leaf_sym = names[0]
        excl[leaf_sym] += w
        caller_sym = names[1] if len(names) > 1 else "(root)"
        caller_pair[leaf_sym][caller_sym] += w
        b_el = resolve(frames[0].find("binary"))
        if b_el is not None:
            sym_bin[leaf_sym] = b_el.get("name", "?")
        for sym in set(names):
            incl[sym] += w

    all_syms = list(set(excl.keys()) | set(incl.keys()) | {c for cs in caller_pair.values() for c in cs})
    dem_map = demangle_symbols(all_syms)
    entries: list[HotspotEntry] = []
    for rank, (sym, ex_w) in enumerate(excl.most_common(top_k), start=1):
        in_w = max(ex_w, incl[sym])
        ex_pct = (ex_w / total * 100.0) if total > 0 else 0.0
        in_pct = (in_w / total * 100.0) if total > 0 else 0.0
        s15, s20, smax = _compute_amdahl(ex_w / total if total > 0 else 0.0)
        top_c = caller_pair[sym].most_common(1)[0][0] if caller_pair[sym] else "(root)"
        dem = dem_map.get(sym, sym)
        entries.append(
            HotspotEntry(
                rank=rank,
                symbol=sym,
                demangled=dem,
                bare_name=short_symbol_leaf(dem),
                binary=sym_bin.get(sym, "?"),
                exclusive_pct=round(ex_pct, 2),
                inclusive_pct=round(in_pct, 2),
                exclusive_weight=round(ex_w, 1),
                inclusive_weight=round(in_w, 1),
                top_caller=dem_map.get(top_c, top_c),
                amdahl_speedup_if_1_5x=s15,
                amdahl_speedup_if_2_0x=s20,
                amdahl_max_ceiling=smax,
            )
        )

    # Also check MetricTable if CPU Bottlenecks mode was recorded
    bshares: dict[str, float] = {}
    mp = subprocess.run(
        ["xcrun", "xctrace", "export", "--input", trace_s, "--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="MetricTable"]'],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if mp.returncode == 0 and "<row>" in mp.stdout:
        try:
            mroot = ET.fromstring(mp.stdout)
            mrefs = {e.attrib["id"]: e for e in mroot.iter() if "id" in e.attrib}

            def mres(el: ET.Element | None) -> ET.Element | None:
                return mrefs.get(el.attrib["ref"], el) if (el is not None and "ref" in el.attrib) else el

            cols = [c.findtext("mnemonic") or "" for c in mroot.findall(".//schema/col")]
            by_sample: dict[tuple[str, str], dict[str, float]] = {}
            for r in mroot.iter("row"):
                fmap = {k: mres(v) for k, v in zip(cols, r)}
                ts = fmap["timestamp"].text if fmap.get("timestamp") is not None else "0"
                th = fmap["thread"].get("fmt", "") if fmap.get("thread") is not None else ""
                ev = fmap["pmi-event"].text if fmap.get("pmi-event") is not None else ""
                val = float(fmap["metric-value"].text) if (fmap.get("metric-value") is not None and fmap["metric-value"].text) else 0.0
                by_sample.setdefault((ts or "0", th), {})[ev or ""] = val
            tot_cyc = 0.0
            cat_sums = {"useful": 0.0, "processing": 0.0, "delivery": 0.0, "discarded": 0.0}
            for sdict in by_sample.values():
                c = sdict.get("cycle", 0.0)
                if c > 0 and all(k in sdict for k in cat_sums):
                    tot_cyc += c
                    for k in cat_sums:
                        cat_sums[k] += c * sdict[k]
            if tot_cyc > 0:
                bshares = {k: round(v / tot_cyc * 100.0, 2) for k, v in cat_sums.items()}
        except Exception as exc:
            warnings.append(f"MetricTable parse skipped: {exc}")

    return HotspotReport(
        mode=f"xctrace:{used_table}",
        total_weight=round(total, 1),
        weight_unit=unit,
        bottleneck_shares=bshares,
        hotspots=entries,
        warnings=warnings,
    )


def discover_hotspots_live(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    sample_seconds: int = 1,
    top_k: int = 12,
    include_system: bool = False,
    warmup_seconds: float = 0.0,
    call_graph: str = "auto",
    trace_output: str | Path | None = None,
    env: dict[str, str] | None = None,
    clean_outputs: list[Path] | None = None,
    timeout_s: float | None = None,
    stdin_path: str | Path | None = None,
    attribute_library: bool = False,
) -> HotspotReport:
    """Measure whole-process counters separately, then sample one PID after an explicit startup delay.

    On Linux the sampler is `perf record` (see `linux_perf.discover_hotspots_perf`).
    Each run opens its own copy of the input stream at offset zero.
    """
    if platform.system() == "Linux":
        from .linux_perf import discover_hotspots_perf

        return discover_hotspots_perf(argv, cwd=cwd, sample_seconds=sample_seconds, top_k=top_k,
                                      include_system=include_system, warmup_seconds=warmup_seconds,
                                      call_graph=call_graph, trace_output=trace_output,
                                      env=env, clean_outputs=clean_outputs, timeout_s=timeout_s,
                                      stdin_path=stdin_path, attribute_library=attribute_library)
    sample_seconds = max(1, int(sample_seconds))
    if not math.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("warmup_seconds must be finite and nonnegative")
    warnings: list[str] = [
        "COUNTER_SCOPE: counters cover a separate whole-process run, not the sampled interval."
    ]

    # 1. Measure clean unperturbed hardware counters (`cycles`, `instructions`, `ipc`, `pcore_share`)
    probe_timeout = timeout_s if timeout_s is not None else max(30.0, warmup_seconds + sample_seconds * 10.0)
    hw_sample = exec_with_counters(
        argv, label="profile_probe", cwd=cwd,
        timeout_s=probe_timeout,
        env=env,
        clean_outputs=clean_outputs, stdin_path=stdin_path,
    )
    if hw_sample.exit_code != 0:
        return HotspotReport(
            mode="live_sample",
            total_weight=0.0,
            weight_unit="samples",
            exec_counters=hw_sample,
            warnings=[f"Target command exited with code {hw_sample.exit_code}"],
        )

    sample_bin = shutil.which("sample") or "/usr/bin/sample"
    if not Path(sample_bin).is_file():
        warnings.append("macOS `/usr/bin/sample` not found; returning whole-process hardware counters only.")
        return HotspotReport(mode="counters_only", total_weight=0.0, weight_unit="samples", exec_counters=hw_sample, warnings=warnings)

    # A short process cannot be made representative by sampling another
    # same-named invocation. Ask for a persistent workload instead.
    if hw_sample.wall_ms < (warmup_seconds + sample_seconds) * 1000:
        warnings.append("SHORT_WORKLOAD: extend the benchmark to cover startup delay plus the sampling interval.")

    if clean_outputs:
        for out_p in clean_outputs:
            safe_unlink_regular(out_p)
    stdin = open(stdin_path, "rb") if stdin_path is not None else nullcontext(subprocess.DEVNULL)
    with stdin as source, stdout_sink() as sink:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            stdin=source,
            stdout=sink,
            stderr=subprocess.DEVNULL,
            env=env,
        )
    try:
        time.sleep(warmup_seconds + 0.01)
        if proc.poll() is not None:
            return HotspotReport(
                mode="counters_only", total_weight=0.0, weight_unit="samples",
                exec_counters=hw_sample,
                warnings=warnings + ["TARGET_EXITED_BEFORE_SAMPLING: use a longer-lived workload."],
            )
        sp = subprocess.run(
            [sample_bin, str(proc.pid), str(sample_seconds), "1", "-mayDie"],
            capture_output=True,
            text=True,
            timeout=sample_seconds + 8,
        )
    finally:
        try:
            proc.wait(timeout=max(5, sample_seconds + 5))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    cand_bin = Path(argv[0])
    if cwd is not None and not cand_bin.is_absolute():
        cand_bin = Path(cwd) / cand_bin
    rep = parse_macos_sample_output(
        sp.stdout,
        include_system=include_system,
        top_k=top_k,
        binary_path=cand_bin if cand_bin.is_file() else None,
        attribute_library=attribute_library,
    )
    rep.exec_counters = hw_sample
    if sp.returncode != 0:
        warnings.append(f"SAMPLER_FAILED: exit_code={sp.returncode}; {sp.stderr.strip()[:200]}")
    if rep.total_weight < 200:
        warnings.append(f"INSUFFICIENT_SAMPLES: {rep.total_weight:g} sampled stacks; use a longer-lived workload.")
    rep.warnings.extend(warnings)
    return rep


# ---------------------------------------------------------------------------
# Source Indexing, Static Intensity Scanner & Self-Contained Chunk Extractor
# ---------------------------------------------------------------------------

def _find_matching_brace(text: str, open_pos: int) -> int:
    """Find matching `}` for `{` at `open_pos`, ignoring braces inside comments, strings, and char literals."""
    n = len(text)
    depth = 0
    i = open_pos
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            nl = text.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end_c = text.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            # Distinguish Rust lifetime `'a` from char literal `'x'` / `'\n'`
            if i + 2 < n and text[i + 1] != "\\" and text[i + 2] == "'":
                i += 3
                continue
            if i + 3 < n and text[i + 1] == "\\" and text[i + 3] == "'":
                i += 4
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def _mask_rust_noncode(text: str) -> str:
    """Preserve offsets while hiding comments and literals from structural scans."""
    token = re.compile(r'//[^\n]*|/\*|(?:b?r)(?P<hashes>\#*)\"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\'', re.DOTALL)
    parts: list[str] = []
    pos = 0
    while match := token.search(text, pos):
        start, end = match.span()
        if match.group() == "/*":
            depth = 1
            while depth and end < len(text):
                nested = re.search(r"/\*|\*/", text[end:])
                if nested is None:
                    end = len(text)
                    break
                depth += 1 if nested.group() == "/*" else -1
                end += nested.end()
        elif match.group("hashes") is not None:
            terminator = '"' + match.group("hashes")
            close = text.find(terminator, end)
            end = len(text) if close < 0 else close + len(terminator)
        parts.extend((text[pos:start], re.sub(r"[^\n]", " ", text[start:end])))
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _rust_scope(text: str, offset: int) -> tuple[int, ...]:
    stack: list[int] = []
    for match in re.finditer(r"[{}]", text[:offset]):
        if match.group() == "{":
            stack.append(match.start())
        elif stack:
            stack.pop()
    return tuple(stack)


def _rust_scoped_constants(text: str, offset: int) -> dict[str, int]:
    """Resolve this scope's constants; associated constants require qualification."""
    scope = _rust_scope(text, offset)
    shadowed: set[str] = set()
    while scope:
        opening = scope[-1]
        # Delimiters inside array types/const generics are not item boundaries.
        boundary = scope[-2] + 1 if len(scope) > 1 else 0
        nesting: list[str] = []
        angles = 0
        for i in range(boundary, opening):
            ch = text[i]
            if ch in "([{":
                nesting.append(ch)
            elif ch in ")]}":
                if nesting:
                    nesting.pop()
                if ch == "}" and not nesting and angles == 0:
                    boundary = i + 1
            elif not nesting:
                if ch == "<" and text[i - 1:i] != "<" and text[i + 1:i + 2] != "<":
                    angles += 1
                elif ch == ">" and text[i - 1:i] != "-":
                    angles = max(0, angles - 1)
                elif ch == ";":
                    boundary = i + 1
                    angles = 0
        header = text[boundary:opening]
        declaration = re.search(r"\b(fn|impl|trait|mod|struct|enum|union)\b", header)
        if declaration is None or declaration.group(1) not in ("impl", "trait"):
            break
        shadowed.update(re.findall(r"\bconst\s+(\w+)\s*:", header))
        scope = scope[:-1]
    expressions: dict[str, list[str]] = collections.defaultdict(list)
    for match in _RUST_CONST_RE.finditer(text):
        if _rust_scope(text, match.start()) == scope and match.group("name") not in shadowed:
            expressions[match.group("name")].append(match.group("val"))
    known: dict[str, int] = {}
    for _ in range(len(expressions)):
        changed = False
        for name, values in expressions.items():
            if name not in known and len(values) == 1:
                value = _eval_simple_int_const(values[0], known)
                if value is not None:
                    known[name] = value
                    changed = True
        if not changed:
            break
    return known


def _find_rust_body_start(text: str, pos: int, limit: int) -> int:
    """Locate a function body, without treating array-length shifts as generics."""
    paren_depth = 0
    angle_depth = 0
    bracket_depth = 0
    while pos < limit:
        ch = text[pos]
        if ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif bracket_depth == 0:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "<":
                angle_depth += 1
            elif ch == ">" and (pos == 0 or text[pos - 1] != "-"):
                angle_depth = max(0, angle_depth - 1)
            elif ch == ";" and paren_depth == 0 and angle_depth == 0:
                return -1
            elif ch == "{" and paren_depth == 0 and angle_depth == 0:
                return pos
        pos += 1
    return -1


@dataclass
class SourceItem:
    kind: str               # "fn", "struct", "const"
    name: str
    file_path: str
    start_line: int
    end_line: int
    is_inline: bool
    source: str
    static_score: float = 0.0
    estimated_bytes: int | None = None


def _eval_simple_int_const(expr: str, known_consts: dict[str, int]) -> int | None:
    cleaned = expr.strip()
    # Strip trailing C block comments `/* ... */`
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned).strip()
    # Handle common C size macros (`32 KB`, `4 MB`, `1 GB`)
    cleaned = re.sub(r"\b(\d+)\s*KB\b", r"(\1 * 1024)", cleaned)
    cleaned = re.sub(r"\b(\d+)\s*MB\b", r"(\1 * 1048576)", cleaned)
    for k, v in known_consts.items():
        if k in cleaned:
            cleaned = re.sub(rf"\b{re.escape(k)}\b", str(v), cleaned)
    cleaned = re.sub(r"(?<=[0-9a-fA-F])_(?=[0-9a-fA-F])", "", cleaned)
    cleaned = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", cleaned)
    cleaned = re.sub(r"(?:usize|u8|u16|u32|u64|i32|i64)\b", "", cleaned).strip()
    if cleaned and re.fullmatch(r"[0-9xXa-fA-F+\-*/()<> \t&|^~]+", cleaned):
        try:
            val = eval(cleaned, {"__builtins__": {}}, {})
            return int(val) if isinstance(val, (int, float)) else None
        except Exception:
            return None
    return None


def _score_function_intensity(body: str) -> float:
    """Heuristic static algorithmic intensity score when dynamic profiling isn't run yet."""
    loops = len(re.findall(r"\b(for|while|loop)\b", body))
    idx_ops = len(re.findall(r"\[[^\[\]\n]+\]", body))
    bit_ops = len(re.findall(r"(wrapping_mul|trailing_zeros|leading_zeros|from_le_bytes|<<|>>|\^)", body))
    branches = len(re.findall(r"\b(if|match)\b", body))
    lines = max(1, body.count("\n"))
    if loops == 0 and lines < 12:
        return 0.5
    return round(loops * 12.0 + min(40, idx_ops) * 1.4 + min(30, bit_ops) * 1.2 + min(25, branches) * 0.8, 1)


def _estimate_c_struct_table_bytes(struct_body: str, known_consts: dict[str, int]) -> int | None:
    """Estimate fixed array field bytes inside a C/C++ struct (e.g. `LZ4_u32 hashTable[LZ4HC_HASHTABLESIZE];`)."""
    elem_map = {
        "uint8_t": 1, "int8_t": 1, "char": 1, "unsigned char": 1, "BYTE": 1, "LZ4_byte": 1, "u8": 1,
        "uint16_t": 2, "int16_t": 2, "short": 2, "unsigned short": 2, "U16": 2, "LZ4_u16": 2, "u16": 2,
        "uint32_t": 4, "int32_t": 4, "int": 4, "unsigned": 4, "unsigned int": 4, "U32": 4, "LZ4_u32": 4, "u32": 4, "float": 4,
        "uint64_t": 8, "int64_t": 8, "size_t": 8, "U64": 8, "LZ4_u64": 8, "u64": 8, "double": 8,
    }
    total = 0
    for m in re.finditer(r"([A-Za-z_][\w \t]*?)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;", struct_body):
        raw_ty = " ".join(m.group(1).replace("const", "").split()).strip()
        eb = elem_map.get(raw_ty)
        if eb is None:
            last_tok = raw_ty.split()[-1] if raw_ty else ""
            eb = elem_map.get(last_tok, 4 if "32" in last_tok else (2 if "16" in last_tok else (8 if "64" in last_tok else 1)))
        cnt = _eval_simple_int_const(m.group(3), known_consts)
        if cnt and cnt > 0:
            total += eb * cnt
    return total if total >= 64 else None


def _scan_c_items_linear(
    fp: Path,
    txt: str,
    lines: list[str],
    known_consts: dict[str, int],
) -> list[SourceItem]:
    """Linear `O(N)` brace-balanced C/C++ function and struct scanner (zero regex backtracking)."""
    out: list[SourceItem] = []
    n = len(txt)
    i = 0
    last_top_delim = 0
    line_no = 1

    # Precompute newline offsets for fast `O(log N)` line lookup
    import bisect
    nl_offsets: list[int] = []
    pos_nl = txt.find("\n")
    while pos_nl >= 0:
        nl_offsets.append(pos_nl)
        pos_nl = txt.find("\n", pos_nl + 1)

    def line_of(offset: int) -> int:
        return bisect.bisect_right(nl_offsets, offset - 1) + 1 if offset > 0 else 1

    while i < n:
        ch = txt[i]
        nxt = txt[i + 1] if i + 1 < n else ""
        # Skip line comments
        if ch == "/" and nxt == "/":
            nl = txt.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        # Skip block comments
        if ch == "/" and nxt == "*":
            end_c = txt.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        # Skip preprocessor directives (including `\` continuations)
        if ch == "#" and (i == 0 or txt[i - 1] == "\n" or txt[txt.rfind("\n", 0, i) + 1 : i].isspace()):
            cur = i
            while cur < n:
                nl = txt.find("\n", cur)
                if nl < 0:
                    cur = n
                    break
                if nl > 0 and txt[nl - 1] == "\\":
                    cur = nl + 1
                    continue
                cur = nl + 1
                break
            i = cur
            last_top_delim = i
            continue
        # Skip string & char literals
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if txt[i] == "\\":
                    i += 2
                    continue
                if txt[i] == quote:
                    i += 1
                    break
                i += 1
            continue

        if ch == ";":
            last_top_delim = i + 1
            i += 1
            continue

        if ch == "{":
            header_raw = txt[max(last_top_delim, i - 900) : i]
            # Clean comments inside `header_raw`
            header_clean = re.sub(r"/\*.*?\*/", " ", header_raw, flags=re.DOTALL)
            header_clean = re.sub(r"//[^\n]*", " ", header_clean).strip()

            # Do not skip the entire header body on `extern "C" {` or `namespace foo {`!
            if header_clean.endswith('extern "C"') or re.search(r"\bnamespace(?:\s+\w+)?\s*$", header_clean):
                i += 1
                last_top_delim = i
                continue

            end_pos = _find_matching_brace(txt, i)

            # Case 1: `struct Name { ... }` or `typedef struct Name { ... } Alias;`
            sm = re.search(r"\bstruct\s+([A-Za-z_]\w*)\s*$", header_clean)
            if sm or header_clean.endswith("typedef struct"):
                sname = sm.group(1) if sm else ""
                # Check trailing alias if `typedef struct { ... } Alias;`
                if not sname:
                    tail_m = re.match(r"\s*([A-Za-z_]\w*)\s*;", txt[end_pos + 1 : end_pos + 80])
                    if tail_m:
                        sname = tail_m.group(1)
                if sname:
                    s_pos = txt.rfind("struct", max(last_top_delim, i - 400), i)
                    s_line = line_of(s_pos if s_pos >= 0 else i)
                    e_line = line_of(end_pos)
                    body_txt = txt[i + 1 : end_pos]
                    snippet = "\n".join(lines[s_line - 1 : min(len(lines), e_line + 1)])
                    out.append(
                        SourceItem(
                            kind="struct",
                            name=sname,
                            file_path=str(fp),
                            start_line=s_line,
                            end_line=e_line,
                            is_inline=False,
                            source=snippet,
                            estimated_bytes=_estimate_c_struct_table_bytes(body_txt, known_consts),
                        )
                    )
            else:
                # Case 2: C/C++ function definition `ret_type fn_name(params...)`
                # Strip trailing C++ `const` / `noexcept` / `__attribute__((...))`
                hc = re.sub(r"(?:\bconst\b|\bnoexcept\b|__attribute__\s*\(\([^)]*\)\))\s*$", "", header_clean).strip()
                if hc.endswith(")"):
                    # Walk backward to matching `(`
                    p_depth = 0
                    open_p = -1
                    for k in range(len(hc) - 1, -1, -1):
                        if hc[k] == ")":
                            p_depth += 1
                        elif hc[k] == "(":
                            p_depth -= 1
                            if p_depth == 0:
                                open_p = k
                                break
                    if open_p > 0:
                        prefix = hc[:open_p].rstrip()
                        fn_m = re.search(r"([A-Za-z_]\w*)$", prefix)
                        if fn_m:
                            fn_name = fn_m.group(1)
                            before_fn = prefix[: fn_m.start()].strip()
                            # Must have a return type token before `fn_name` and not be a control keyword or pure ALL_CAPS macro
                            if (
                                fn_name not in _C_CONTROL_KEYWORDS
                                and before_fn
                                and not before_fn.endswith("=")
                                and not (fn_name.isupper() and "_" in fn_name and "inline" not in before_fn.lower())
                            ):
                                # Compute start line of signature
                                sig_start = last_top_delim
                                while sig_start < i and txt[sig_start].isspace():
                                    sig_start += 1
                                s_line = line_of(sig_start)
                                e_line = line_of(end_pos)
                                snippet = "\n".join(lines[s_line - 1 : e_line])
                                is_inl = bool(re.search(r"\b(inline|__inline__|FORCE_INLINE|LZ4_FORCE_INLINE)\b", before_fn))
                                out.append(
                                    SourceItem(
                                        kind="fn",
                                        name=fn_name,
                                        file_path=str(fp),
                                        start_line=s_line,
                                        end_line=e_line,
                                        is_inline=is_inl,
                                        source=snippet,
                                        static_score=_score_function_intensity(snippet),
                                    )
                                )

            i = end_pos + 1
            last_top_delim = i
            continue

        i += 1

    return out


def index_source_tree(source_root: str | Path) -> list[SourceItem]:
    """Index Rust/C/C++ declarations and supported top-level Zig functions."""
    root = Path(source_root).resolve()
    files: list[Path] = []
    header_context_files: list[Path] = []
    if root.is_file():
        files = [root]
        if root.suffix in (".c", ".cc", ".cpp", ".cxx", ".m", ".mm"):
            # Include sibling headers in the same directory so `#define` table sizes & structs resolve!
            for h_ext in ("*.h", "*.hpp", "*.hh", "*.hxx"):
                for hp in sorted(root.parent.glob(h_ext)):
                    if hp != root:
                        header_context_files.append(hp)
    else:
        for ext in ("*.rs", "*.c", "*.cc", "*.cpp", "*.cxx", "*.m", "*.mm", "*.h", "*.hpp", "*.hh", "*.hxx", "*.zig"):
            for fp in sorted(root.rglob(ext)):
                parts = set(fp.parts)
                if any(skip in parts for skip in ("target", "target-stats", ".git", ".zig-cache", ".zig-toolchain", "zig-out", "node_modules", "tests", "examples", "programs", "ossfuzz")):
                    continue
                files.append(fp)

    items: list[SourceItem] = []
    known_consts: dict[str, int] = {}

    # Pass 1: collect integer constants (`const` in Rust, `#define` in C/C++) across headers + source files!
    file_texts: dict[Path, str] = {}
    all_scan_files = header_context_files + [f for f in files if f not in header_context_files]
    for fp in all_scan_files:
        if fp.suffix == ".zig":
            from .zig_source import index_zig_source
            items.extend(index_zig_source(fp))
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        file_texts[fp] = txt
        if fp.suffix == ".rs":
            masked = _mask_rust_noncode(txt)
            for cm in _RUST_CONST_RE.finditer(masked):
                cname = cm.group("name")
                cval = _rust_scoped_constants(masked, cm.start()).get(cname)
                if cval is not None:
                    known_consts[cname] = cval
                line_no = txt.count("\n", 0, cm.start()) + 1
                items.append(
                    SourceItem(
                        kind="const",
                        name=cname,
                        file_path=str(fp),
                        start_line=line_no,
                        end_line=line_no,
                        is_inline=False,
                        source=txt[cm.start():cm.end()].strip(),
                        estimated_bytes=cval,
                    )
                )
        else:
            for dm in _C_DEFINE_RE.finditer(txt):
                dname = dm.group("name")
                raw_v = dm.group("val").strip()
                cval = _eval_simple_int_const(raw_v, known_consts)
                if cval is not None:
                    known_consts[dname] = cval
                    line_no = txt.count("\n", 0, dm.start()) + 1
                    items.append(
                        SourceItem(
                            kind="const",
                            name=dname,
                            file_path=str(fp),
                            start_line=line_no,
                            end_line=line_no,
                            is_inline=False,
                            source=f"#define {dname} {raw_v}",
                            estimated_bytes=cval,
                        )
                    )

    # Re-resolve dependent consts/macros up to 2 passes (e.g. `LZ4HC_HASH_LOG` -> `LZ4MID_HASHLOG` -> `LZ4MID_HASHTABLESIZE`)
    for _ in range(2):
        for it in items:
            if it.kind == "const" and it.estimated_bytes is None and not it.file_path.endswith(".rs"):
                m = _RUST_CONST_RE.match(it.source)
                if m:
                    val = _eval_simple_int_const(m.group("val"), known_consts)
                else:
                    dm = _C_DEFINE_RE.match(it.source)
                    val = _eval_simple_int_const(dm.group("val"), known_consts) if dm else None
                if val is not None:
                    it.estimated_bytes = val
                    known_consts[it.name] = val
        # Also re-scan C `#define`s that initially returned None due to forward/cross-file macro order
        for fp, txt in file_texts.items():
            if fp.suffix != ".rs":
                for dm in _C_DEFINE_RE.finditer(txt):
                    dname = dm.group("name")
                    if dname not in known_consts:
                        cval = _eval_simple_int_const(dm.group("val"), known_consts)
                        if cval is not None:
                            known_consts[dname] = cval
                            line_no = txt.count("\n", 0, dm.start()) + 1
                            items.append(
                                SourceItem(
                                    kind="const",
                                    name=dname,
                                    file_path=str(fp),
                                    start_line=line_no,
                                    end_line=line_no,
                                    is_inline=False,
                                    source=f"#define {dname} {dm.group('val').strip()}",
                                    estimated_bytes=cval,
                                )
                            )

    # Pass 2: structs & functions
    for fp, txt in file_texts.items():
        lines = txt.splitlines()
        line_starts = [0]
        for ln in lines:
            line_starts.append(line_starts[-1] + len(ln) + 1)

        if fp.suffix == ".rs":
            masked = _mask_rust_noncode(txt)
            # Structs
            for sm in _RUST_STRUCT_RE.finditer(masked):
                brace_pos = masked.find("{", sm.end())
                semi_pos = masked.find(";", sm.end())
                if semi_pos >= 0 and (brace_pos < 0 or semi_pos < brace_pos):
                    end_pos = semi_pos
                elif brace_pos >= 0:
                    end_pos = _find_matching_brace(masked, brace_pos)
                else:
                    continue
                s_line = txt.count("\n", 0, sm.start()) + 1
                # Include preceding `#[repr(...)]` or doc comments (up to 4 lines)
                while s_line > 1 and lines[s_line - 2].strip().startswith(("#[", "///")):
                    s_line -= 1
                e_line = txt.count("\n", 0, end_pos) + 1
                snippet = "\n".join(lines[s_line - 1 : e_line])
                # Estimate heap/array table footprint if `vec![0; EXPR]` or `[u32; EXPR]` appears nearby
                struct_consts = _rust_scoped_constants(masked, sm.start())
                unique = sum(m.group("name") == sm.group("name") for m in _RUST_STRUCT_RE.finditer(masked)) == 1
                est_b = _estimate_rust_struct_table_bytes(sm.group("name"), masked, struct_consts) if unique else None
                items.append(
                    SourceItem(
                        kind="struct",
                        name=sm.group("name"),
                        file_path=str(fp),
                        start_line=s_line,
                        end_line=e_line,
                        is_inline=False,
                        source=snippet,
                        estimated_bytes=est_b,
                    )
                )

            # A test-only import or an inline test module can precede production code.
            test_modules = [
                (m.start(), _find_matching_brace(masked, m.end() - 1))
                for m in re.finditer(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:pub\s+)?mod\s+\w+\s*\{", masked)
            ]
            for fm in _RUST_FN_RE.finditer(masked):
                if any(start <= fm.start() <= end for start, end in test_modules):
                    continue
                # Array types may contain `<<`/`>>`, not generic delimiters.
                brace_pos = _find_rust_body_start(masked, fm.end(), len(masked))
                if brace_pos < 0:
                    continue
                end_pos = _find_matching_brace(masked, brace_pos)
                s_line = txt.count("\n", 0, fm.start()) + 1
                is_inl = False
                while s_line > 1 and lines[s_line - 2].strip().startswith(("#[", "///")):
                    if "#[inline" in lines[s_line - 2]:
                        is_inl = True
                    s_line -= 1
                e_line = txt.count("\n", 0, end_pos) + 1
                snippet = "\n".join(lines[s_line - 1 : e_line])
                items.append(
                    SourceItem(
                        kind="fn",
                        name=fm.group("name"),
                        file_path=str(fp),
                        start_line=s_line,
                        end_line=e_line,
                        is_inline=is_inl,
                        source=snippet,
                        static_score=_score_function_intensity(snippet),
                    )
                )
        else:
            c_items = _scan_c_items_linear(fp, txt, lines, known_consts)
            if fp in header_context_files:
                # From sibling header context files, keep structs and inline helpers (not unrelated fns unless called)
                items.extend([ci for ci in c_items if ci.kind == "struct" or ci.is_inline])
            else:
                items.extend(c_items)

    return items


def _estimate_rust_struct_table_bytes(struct_name: str, file_txt: str, known_consts: dict[str, int]) -> int | None:
    """Detect fixed arrays `[u32; EXPR]` or `vec![0; EXPR]` inside `impl StructName` constructors."""
    m_struct = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{(.*?)\}}", file_txt, flags=re.DOTALL)
    if not m_struct:
        return None
    sbody = m_struct.group(1)
    field_elem_bytes: dict[str, int] = {}
    total_bytes = 0

    # Check fixed-size array fields `field: [u32; EXPR]`
    for fm in re.finditer(r"(\w+)\s*:\s*\[\s*(u8|i8|u16|i16|u32|i32|u64|i64|usize)\s*;\s*([^\]]+)\]", sbody):
        eb = _RUST_ELEM_BYTES[fm.group(2)]
        cnt = _eval_simple_int_const(fm.group(3), known_consts)
        if cnt:
            total_bytes += eb * cnt

    # Check `Vec<u32>` fields + `vec![0; EXPR]` inside `impl StructName`
    for vm in re.finditer(r"(\w+)\s*:\s*Vec<\s*(u8|i8|u16|i16|u32|i32|u64|i64|usize)\s*>", sbody):
        field_elem_bytes[vm.group(1)] = _RUST_ELEM_BYTES[vm.group(2)]

    if field_elem_bytes:
        m_impl = re.search(rf"\bimpl\s+{re.escape(struct_name)}\s*\{{(.*?)\n\}}", file_txt, flags=re.DOTALL)
        ibody = m_impl.group(1) if m_impl else file_txt
        for fname, eb in field_elem_bytes.items():
            init_m = re.search(rf"\b{re.escape(fname)}\s*:\s*vec!\[\s*[^;]+;\s*([^\]]+)\]", ibody)
            if init_m:
                cnt = _eval_simple_int_const(init_m.group(1), known_consts)
                if cnt:
                    total_bytes += eb * cnt

    return total_bytes if total_bytes > 0 else None


def _estimate_rust_parameter_table_bytes(
    source: str, known_consts: dict[str, int],
) -> dict[str, int]:
    """Count fixed-array parameters, not local views or helper aliases of them."""
    source = _mask_rust_noncode(source)
    fn = _RUST_FN_RE.search(source)
    if fn is None:
        return {}
    body_start = _find_rust_body_start(source, fn.end(), len(source))
    if body_start < 0:
        return {}
    signature = source[fn.end():body_start]
    # Locate the argument list after any generic parameters.
    depth = 0
    begin = -1
    for i, ch in enumerate(signature):
        if ch == "<":
            depth += 1
        elif ch == ">" and (i == 0 or signature[i - 1] != "-"):
            depth = max(0, depth - 1)
        elif ch == "(" and depth == 0:
            begin = i + 1
            break
    if begin < 0:
        return {}
    constants = dict(known_consts)
    for name in re.findall(r"\bconst\s+(\w+)\s*:", signature[:begin]):
        constants.pop(name, None)
    params: list[str] = []
    start = begin
    parens = brackets = angles = braces = 0
    for i in range(begin, len(signature)):
        ch = signature[i]
        if ch == ")" and parens == brackets == angles == braces == 0:
            params.append(signature[start:i])
            break
        if ch == "," and parens == brackets == angles == braces == 0:
            params.append(signature[start:i])
            start = i + 1
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
        elif ch == "{":
            braces += 1
        elif ch == "}":
            braces -= 1
        elif brackets == braces == 0:
            if ch == "<":
                angles += 1
            elif ch == ">" and signature[i - 1] != "-":
                angles = max(0, angles - 1)
    elem_types = "|".join(_RUST_ELEM_BYTES)
    footprints: dict[str, int] = {}
    for argument in params:
        param = re.fullmatch(
            rf"\s*(?:mut\s+)?(\w+)\s*:\s*(?:&\s*(?:'\w+\s+)?(?:mut\s+)?)?"
            rf"\[\s*({elem_types})\s*;\s*([^\]]+)\]\s*", argument,
        )
        if param is None:
            continue
        count = _eval_simple_int_const(param.group(3), constants)
        if count is not None and count > 0:
            footprints[f"parameter:{param.group(1)}"] = _RUST_ELEM_BYTES[param.group(2)] * count
    return footprints


def discover_static_candidates(
    source_root: str | Path,
    *,
    top_k: int = 12,
    entry_fn: str | None = None,
) -> HotspotReport:
    """Rank functions statically by loop/indexing intensity, optionally restricted to `--entry` call-graph reachability."""
    items = index_source_tree(source_root)
    all_fns = [it for it in items if it.kind == "fn"]
    warnings: list[str] = [
        "AMDAHL_UNAVAILABLE: static source scores are heuristics, not measured CPU-work shares."
    ]

    if entry_fn:
        bare_entry = short_symbol_leaf(entry_fn)
        fn_by_name: dict[str, list[SourceItem]] = collections.defaultdict(list)
        for f in all_fns:
            fn_by_name[f.name].append(f)

        seeds = fn_by_name.get(bare_entry) or [f for f in all_fns if bare_entry.lower() in f.name.lower()]
        if not seeds:
            warnings.append(f"ENTRY_NOT_FOUND(`{entry_fn}` not found under {source_root}; showing unfiltered static scan)")
            fns = [it for it in all_fns if it.static_score > 1.0]
        else:
            reachable_names: set[str] = set()
            queue: list[SourceItem] = list(seeds)
            all_fn_names = set(fn_by_name.keys())
            while queue:
                cur = queue.pop()
                if cur.name in reachable_names:
                    continue
                reachable_names.add(cur.name)
                # Match both direct calls `foo(` and function-pointer/dispatch identifiers in `cur.source`
                mentioned = set(re.findall(r"\b[A-Za-z_]\w*\b", cur.source)) & all_fn_names
                for callee_name in mentioned:
                    if callee_name not in reachable_names:
                        queue.extend(fn_by_name[callee_name])
            fns = [it for it in all_fns if it.name in reachable_names and it.static_score > 1.0]
    else:
        warnings.append(
            "STATIC_HEURISTIC_ONLY: Static source score has NO workload context (e.g. may rank decompression above compression). "
            "Pass `--entry <api_fn>` to restrict to an API's reachable call graph, or run live `cpu-xray discover -- <workload_cmd>`."
        )
        fns = [it for it in all_fns if it.static_score > 1.0]

    fns.sort(key=lambda x: x.static_score, reverse=True)
    tot = sum(f.static_score for f in fns) or 1.0

    entries: list[HotspotEntry] = []
    for idx, fn in enumerate(fns[:top_k], start=1):
        pct = fn.static_score / tot * 100.0
        rel_loc = f"{Path(fn.file_path).name}:{fn.start_line}"
        entries.append(
            HotspotEntry(
                rank=idx,
                symbol=fn.name,
                demangled=f"{Path(fn.file_path).stem}::{fn.name}",
                bare_name=fn.name,
                binary=f"static_reachable({entry_fn})" if entry_fn else "static_source",
                exclusive_pct=round(pct, 2),
                inclusive_pct=round(pct, 2),
                exclusive_weight=fn.static_score,
                inclusive_weight=fn.static_score,
                top_caller=entry_fn or "(static_unfiltered)",
                source_location=rel_loc,
                amdahl_speedup_if_1_5x=None,
                amdahl_speedup_if_2_0x=None,
                amdahl_max_ceiling=None,
            )
        )
    mode_tag = f"static_entry:{entry_fn}" if entry_fn else "static_scan"
    return HotspotReport(
        mode=mode_tag,
        total_weight=round(tot, 1),
        weight_unit="static_score",
        hotspots=entries,
        warnings=warnings,
    )


@dataclass
class ExtractedChunk:
    target_function: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    forbid_unsafe: bool
    no_std: bool
    msrv: str | None
    table_footprints: dict[str, int] = field(default_factory=dict)
    referenced_consts: list[str] = field(default_factory=list)
    referenced_structs: list[str] = field(default_factory=list)
    inlined_helpers: list[dict[str, Any]] = field(default_factory=list)
    function_source: str = ""
    assembled_prompt_chunk: str = ""
    preprocessing_provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_crate_constraints(file_path: Path, source_root: Path) -> tuple[bool, bool, str | None]:
    forbid_unsafe = False
    no_std = False
    msrv: str | None = None

    # Walk upwards up to workspace root looking for `lib.rs` and crate/workspace `Cargo.toml`
    cur = file_path.parent if file_path.is_file() else file_path
    checked: set[Path] = set()
    for _ in range(6):
        if cur in checked:
            break
        checked.add(cur)
        lib_rs = cur / "lib.rs"
        src_lib_rs = cur / "src" / "lib.rs"
        for cand_lib in (file_path, lib_rs, src_lib_rs):
            if cand_lib.is_file():
                try:
                    head = cand_lib.read_text(encoding="utf-8", errors="ignore")[:2500]
                    if "forbid(unsafe_code)" in head or "deny(unsafe_code)" in head:
                        forbid_unsafe = True
                    if "#![no_std]" in head:
                        no_std = True
                except OSError:
                    pass
        cargo_toml = cur / "Cargo.toml"
        if cargo_toml.is_file() and msrv is None:
            try:
                ct = cargo_toml.read_text(encoding="utf-8", errors="ignore")
                m = re.search(r'rust-version\s*=\s*"([^"]+)"', ct)
                if m:
                    msrv = m.group(1)
            except OSError:
                pass
        if cur.parent == cur:
            break
        cur = cur.parent

    return forbid_unsafe, no_std, msrv


def extract_optimization_chunk(
    source_root: str | Path,
    target: str,
    *,
    max_helper_lines: int = 90,
    cpu=None,
    compile_commands: str | Path | None = None,
    translation_unit: str | Path | None = None,
    extra_cflags: list[str] | None = None,
) -> ExtractedChunk:
    """Extract a self-contained LLM optimization chunk (`fn` + `#[inline]` helpers + structs + table footprints)."""
    root = Path(source_root).resolve()
    is_zig = root.suffix == ".zig"
    if root.is_dir() and not (compile_commands or translation_unit):
        has_zig = any(
            not {".git", ".zig-cache", ".zig-toolchain", "zig-out", "node_modules"}.intersection(p.relative_to(root).parts)
            for p in root.rglob("*.zig")
        )
        if has_zig:
            other_languages = any(
                p.suffix in C_SUFFIXES or p.suffix == ".rs"
                for p in root.rglob("*") if p.is_file()
                and not {".git", ".zig-cache", ".zig-toolchain", "zig-out", "node_modules", "target"}.intersection(p.relative_to(root).parts)
            )
            if other_languages:
                raise ValueError("Mixed Zig source tree requires an explicit source file")
            is_zig = True
    if is_zig:
        if compile_commands or translation_unit or extra_cflags:
            raise ValueError("C compilation options do not apply to Zig source extraction")
        from .zig_source import extract_zig_chunk
        return extract_zig_chunk(root, target)
    location_file: str | None = None
    location_line = 0
    explicit_location = False
    if ":" in target and "::" not in target:
        file_part, line_part = target.rsplit(":", 1)
        if line_part.isdigit():
            location_line = int(line_part)
            explicit_location = Path(file_part).is_absolute() or any(
                part in (".", "..") for part in file_part.split("/")
            )
            # Explicit paths belong to the invocation cwd, not the source root.
            # Bare path suffixes remain suffixes, even if they exist in cwd.
            location_file = str(Path(file_part).resolve()) if explicit_location else file_part

    def matches_location(item: SourceItem) -> bool:
        return (
            location_file is not None
            and bool(location_file)
            and (
                item.file_path == location_file
                or (not explicit_location and item.file_path.endswith("/" + location_file))
            )
            and item.start_line <= location_line <= item.end_line
        )

    c_context = None
    preprocessing_provenance: dict[str, Any] = {}
    rust_items: list[SourceItem] | None = None
    is_c = root.suffix in C_SUFFIXES or compile_commands is not None or translation_unit is not None
    if root.is_dir() and not is_c:
        has_c = any(p.suffix in C_SUFFIXES for p in root.rglob("*") if p.is_file())
        has_rust = any(root.rglob("*.rs"))
        if has_c and has_rust:
            # Preserve Rust extraction in mixed crates, without guessing a C TU.
            rust_items = [item for item in index_source_tree(root) if Path(item.file_path).suffix == ".rs"]
            rust_target = short_symbol_leaf(target)
            matches_rust = any(
                item.kind == "fn" and (
                    matches_location(item) if location_file is not None
                    else rust_target.lower() in item.name.lower()
                ) for item in rust_items
            )
            if not matches_rust:
                raise CPreprocessingError("Mixed source tree requires an explicit C source file or translation unit")
            has_c = False
        is_c = has_c
    if is_c:
        c_context = resolve_c_context(root, cpu=cpu, compile_commands=compile_commands,
                                      translation_unit=translation_unit, extra_cflags=extra_cflags)
        items, preprocessing_provenance = active_items(c_context)
        if root.is_file() and str(root) not in preprocessing_provenance["dependency_paths"]:
            raise CPreprocessingError("Requested source is not part of the selected translation unit")
    else:
        items = rust_items if rust_items is not None else index_source_tree(root)
    fns = [it for it in items if it.kind == "fn"]
    if not fns:
        raise (CPreprocessingError if is_c else ValueError)(f"No functions indexed under {root}")

    # Match `target` by `file.rs:line`, `module::fn_name`, or `fn_name`
    chosen: SourceItem | None = None
    if location_file is not None:
        location_matches = [fn for fn in fns if matches_location(fn)]
        if len(location_matches) > 1:
            raise (CPreprocessingError if is_c else ValueError)(
                f"Ambiguous source location `{target}`; use an absolute path"
            )
        if location_matches:
            chosen = location_matches[0]

    if chosen is None and location_file is None:
        mod_hint = ""
        bare = short_symbol_leaf(target)
        if "::" in target:
            parts = [p for p in _source_function_path(target).split("::") if p]
            if len(parts) >= 2:
                mod_hint = parts[-2]
        candidates = [fn for fn in fns if fn.name == bare]
        if not candidates and not is_c:
            candidates = [fn for fn in fns if bare.lower() in fn.name.lower()]
        if mod_hint and len(candidates) > 1:
            mod_cands = [fn for fn in candidates if Path(fn.file_path).stem == mod_hint]
            if mod_cands:
                candidates = mod_cands
        if len(candidates) > 1:
            raise (CPreprocessingError if is_c else ValueError)(
                f"Ambiguous {'active C/C++' if is_c else 'Rust'} definition for `{target}`; use file:line"
            )
        if candidates:
            chosen = candidates[0]

    if chosen is None:
        raise (CPreprocessingError if is_c else ValueError)(f"Target function `{target}` not found under {root}")

    # A textual call graph cannot prove module/method identity. Keep the requested
    # definition rather than silently retargeting a wrapper to a guessed callee.
    if is_c:
        span = original_span(chosen)
        preprocessing_provenance["spliceable"] = span is not None
        preprocessing_provenance["splice_reason"] = (
            "Unique whole-line original definition verified" if span else
            "Expanded definition has no unique whole-line original declaration"
        )
        if span is not None:
            chosen.start_line, chosen.end_line = span

    fp = Path(chosen.file_path)
    lang = c_context.language if c_context else "rust"
    forbid_unsafe, no_std, msrv = (
        _detect_crate_constraints(fp, root if root.is_dir() else root.parent)
        if lang == "rust" else (False, False, None)
    )

    tokens_in_fn = set(re.findall(r"\b[A-Za-z_]\w*\b", chosen.source)) - _RUST_KEYWORDS - {chosen.name}

    # 1. Referenced constants (same file first, then crate-wide)
    consts = [it for it in items if it.kind == "const" and it.name in tokens_in_fn]
    seen_c: set[str] = set()
    ref_consts: list[str] = []
    for c in sorted(consts, key=lambda x: (x.file_path != chosen.file_path, x.start_line)):
        if c.name not in seen_c:
            seen_c.add(c.name)
            note = f" // = {c.estimated_bytes}" if c.estimated_bytes is not None and "<<" in c.source else ""
            ref_consts.append(f"{c.source}{note}")

    # 2. Referenced structs + static table byte footprints
    structs = [it for it in items if it.kind == "struct" and it.name in tokens_in_fn]
    seen_s: set[str] = set()
    ref_structs: list[str] = []
    table_footprints: dict[str, int] = {}
    for s in sorted(structs, key=lambda x: (x.file_path != chosen.file_path, x.start_line)):
        if s.name not in seen_s:
            seen_s.add(s.name)
            ref_structs.append(s.source)
            if s.estimated_bytes:
                table_footprints[s.name] = s.estimated_bytes

    if lang == "rust":
        file_source = _mask_rust_noncode(fp.read_text(encoding="utf-8", errors="ignore"))
        offset = sum(len(line) for line in file_source.splitlines(keepends=True)[:chosen.start_line - 1])
        declaration = re.compile(rf"\bfn\s+{re.escape(chosen.name)}\b").search(file_source, offset)
        if declaration is not None:
            offset = declaration.start()
        known_consts = _rust_scoped_constants(file_source, offset)
        table_footprints.update(_estimate_rust_parameter_table_bytes(chosen.source, known_consts))

    # 3. Called intra-crate `#[inline]` / `FORCE_INLINE` / short helper functions
    call_names = set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:::<[^>]*>)?\s*\(", chosen.source)) - _RUST_KEYWORDS - _C_CONTROL_KEYWORDS - {chosen.name}
    helper_candidates = [
        it for it in fns
        if it.name in call_names and (it.is_inline or (it.end_line - it.start_line) <= 35)
    ]
    if is_c:
        helper_counts = collections.Counter(it.name for it in helper_candidates)
        if any(count > 1 for count in helper_counts.values()):
            raise CPreprocessingError("Ambiguous active C/C++ helper definitions")
    helper_candidates.sort(key=lambda x: (x.file_path != chosen.file_path, not x.is_inline, x.end_line - x.start_line))
    inlined_helpers: list[dict[str, Any]] = []
    used_h_lines = 0
    seen_h: set[str] = set()
    for h in helper_candidates:
        if h.name in seen_h:
            continue
        h_lines = h.end_line - h.start_line + 1
        if used_h_lines + h_lines > max_helper_lines:
            continue
        seen_h.add(h.name)
        used_h_lines += h_lines
        inlined_helpers.append(
            {
                "name": h.name,
                "file": h.file_path if is_c else Path(h.file_path).name,
                "lines": f"{h.start_line}-{h.end_line}",
                "source": h.source,
            }
        )
        # Also pull constants used by inlined helpers (e.g. `HASH_LOG` inside `hash4`!)
        h_toks = set(re.findall(r"\b[A-Z][A-Z0-9_]*\b", h.source))
        for c in items:
            if c.kind == "const" and c.name in h_toks and c.name not in seen_c:
                seen_c.add(c.name)
                note = f" // = {c.estimated_bytes}" if c.estimated_bytes is not None and "<<" in c.source else ""
                ref_consts.append(f"{c.source}{note}")

    # Assemble clean LLM-ready context slice
    header_flags: list[str] = [f"lang={lang}"]
    if forbid_unsafe:
        header_flags.append("#![forbid(unsafe_code)]")
    if no_std:
        header_flags.append("#![no_std]")
    if msrv:
        header_flags.append(f"MSRV={msrv}")

    blocks: list[str] = [
        f"// === CPU X-RAY EXTRACTED CHUNK: `{chosen.name}` ({fp.name}:{chosen.start_line}-{chosen.end_line}) [{', '.join(header_flags)}] ==="
    ]
    if preprocessing_provenance:
        blocks.append(
            f"// C context: {preprocessing_provenance['kind']}; "
            f"TU={preprocessing_provenance['entry']}; compiler={preprocessing_provenance['compiler']}; "
            f"cwd={preprocessing_provenance['cwd']}; flags={preprocessing_provenance['flags']}\n"
            "// Active compiler-preprocessed definitions; original compiler-reported file/line spans, not verbatim source. Not verified release codegen."
        )
    if table_footprints:
        fp_str = ", ".join(f"{k}: {v / 1024.0:.1f} KiB ({v} B)" for k, v in table_footprints.items())
        blocks.append(f"// Static Data-Structure Footprints: {fp_str}")
    if ref_consts:
        blocks.append("// --- Referenced Constants ---\n" + "\n".join(ref_consts))
    if ref_structs:
        blocks.append("// --- Referenced Structs ---\n" + "\n\n".join(ref_structs))
    if inlined_helpers:
        h_text = "\n\n".join(f"// Helper `{h['name']}` ({h['file']}:{h['lines']})\n{h['source']}" for h in inlined_helpers)
        blocks.append("// --- Referenced Helpers (hotness and inlining unverified) ---\n" + h_text)
    blocks.append(f"// --- Target Function ({fp.name}:{chosen.start_line}-{chosen.end_line}) ---\n{chosen.source}")

    return ExtractedChunk(
        target_function=chosen.name,
        file_path=str(fp),
        start_line=chosen.start_line,
        end_line=chosen.end_line,
        language=lang,
        forbid_unsafe=forbid_unsafe,
        no_std=no_std,
        msrv=msrv,
        table_footprints=table_footprints,
        referenced_consts=ref_consts,
        referenced_structs=ref_structs,
        inlined_helpers=inlined_helpers,
        function_source=chosen.source,
        assembled_prompt_chunk="\n\n".join(blocks),
        preprocessing_provenance=preprocessing_provenance,
    )
