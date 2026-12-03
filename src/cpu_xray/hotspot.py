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
from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any
import xml.etree.ElementTree as ET

from .profiler import ExecSample, exec_with_counters

_SAMPLE_NODE_RE = re.compile(
    r"^(?P<prefix>[\s+!:|]*?)(?P<count>\d+)\s+(?P<sym>.+?)\s+\(in\s+(?P<bin>[^)]+)\)"
    r"(?:\s+\+\s+(?P<offsets>[\d,]+))?"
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
_C_FN_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:static\s+|inline\s+|__inline__\s+|__attribute__\s*\(\([^)]*\)\)\s+|extern\s+)*"
    r"[A-Za-z_][\w\s\*]+?\b(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{",
    re.MULTILINE,
)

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


def _find_demangler() -> str | None:
    for cand in (
        shutil.which("rustfilt"),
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


def demangle_symbols(symbols: list[str]) -> dict[str, str]:
    """Demangle Rust (`_RNv...` / `_ZN...`) and C++ symbols cleanly."""
    if not symbols:
        return {}
    uniq = sorted(set(symbols))
    tool = _find_demangler()
    out: dict[str, str] = {}
    if tool:
        try:
            proc = subprocess.run(
                [tool],
                input="\n".join(uniq) + "\n",
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                lines = proc.stdout.splitlines()
                if len(lines) == len(uniq):
                    for raw, dec in zip(uniq, lines):
                        # Strip trailing Rust hash `::h0123456789abcdef`
                        cleaned = re.sub(r"::h[0-9a-f]{16}$", "", dec.strip())
                        out[raw] = cleaned
                    return out
        except Exception:
            pass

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


def short_symbol_leaf(demangled: str) -> str:
    """Extract clean bare function identifier from a demangled path like `lz4r_core::hc::compress_hash_chain`."""
    # Remove generic `<...>` arguments for matching source `fn name`
    no_gen = re.sub(r"<[^<>]*>", "", demangled)
    while "<" in no_gen and ">" in no_gen:
        nxt = re.sub(r"<[^<>]*>", "", no_gen)
        if nxt == no_gen:
            break
        no_gen = nxt
    no_sig = no_gen.split("(", 1)[0].strip()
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
    amdahl_speedup_if_1_5x: float = 1.0
    amdahl_speedup_if_2_0x: float = 1.0
    amdahl_max_ceiling: float = 1.0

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_amdahl(share_0_to_1: float) -> tuple[float, float, float]:
    p = max(0.0, min(0.995, share_0_to_1))
    s15 = 1.0 / ((1.0 - p) + p / 1.5)
    s20 = 1.0 / ((1.0 - p) + p / 2.0)
    smax = 1.0 / max(0.01, 1.0 - p)
    return round(s15, 3), round(s20, 3), round(min(20.0, smax), 3)


def parse_macos_sample_output(sample_txt: str, *, include_system: bool = False, top_k: int = 12) -> HotspotReport:
    """Parse `/usr/bin/sample` call-graph text into exact exclusive/inclusive hotspots + DWARF locations."""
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
        nodes.append(
            {
                "depth": depth,
                "count": float(m.group("count")),
                "sym": m.group("sym").strip(),
                "bin": m.group("bin").strip(),
                "offsets": (m.group("offsets") or "").strip(),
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

    excl = collections.Counter()
    incl = collections.Counter()
    sym_bin: dict[str, str] = {}
    sym_loc: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    sym_off: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    caller_pair: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    # Track inclusive without double counting recursive frames in the same ancestor chain
    for idx, node in enumerate(nodes):
        bname = node["bin"]
        if not include_system and bname in _SYSTEM_BINS:
            continue
        sym = node["sym"]
        sym_bin[sym] = bname

        # Check ancestor chain for recursion
        anc = node["parent_idx"]
        recursive_dup = False
        while anc >= 0:
            if nodes[anc]["sym"] == sym:
                recursive_dup = True
                break
            anc = nodes[anc]["parent_idx"]
        if not recursive_dup:
            incl[sym] += node["count"]

        self_w = max(0.0, node["count"] - node["children_sum"])
        # If all children were filtered system libs (e.g. memmove inside user fn), also credit user caller if requested
        if self_w > 0:
            excl[sym] += self_w
            if node["loc"] and not node["loc"].endswith(":0"):
                sym_loc[sym][node["loc"]] += self_w
            if node["offsets"]:
                sym_off[sym][f"+{node['offsets']}"] += self_w
            p_idx = node["parent_idx"]
            caller_sym = nodes[p_idx]["sym"] if p_idx >= 0 else "(root)"
            caller_pair[sym][caller_sym] += self_w

    total_excl = sum(excl.values())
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
        # Use inclusive share if exclusive is tiny wrapper, else exclusive share for Amdahl
        leverage_share = (ex_w / denom) if ex_w >= 0.25 * in_w else (in_w / denom)
        s15, s20, smax = _compute_amdahl(leverage_share)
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
    )


def parse_xctrace_bundle(trace_path: str | Path, *, table: str = "cpu-profile", top_k: int = 12) -> HotspotReport:
    """Import an Apple Instruments `.trace` bundle (`cpu-profile`, `time-profile`, `CountingModeSamples`)."""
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
) -> HotspotReport:
    """Run `argv` once for clean `cpu_runner` hardware counters, then sample stacks at 1 ms resolution."""
    sample_seconds = max(1, int(sample_seconds))
    warnings: list[str] = []

    # 1. Measure clean unperturbed hardware counters (`cycles`, `instructions`, `ipc`, `pcore_share`)
    hw_sample = exec_with_counters(argv, label="profile_probe", cwd=cwd, timeout_s=max(30.0, sample_seconds * 10.0))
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

    # 2. If single invocation ran in < 350 ms, loop it briefly in a shell so 1 ms stack sampling gets >= 200 samples
    run_argv = list(argv)
    if hw_sample.wall_ms < 350.0:
        reps = min(150, max(4, int(math.ceil(900.0 / max(2.0, hw_sample.wall_ms))))) if "math" in globals() else max(4, int(900.0 / max(2.0, hw_sample.wall_ms)) + 1)
        quoted = " ".join(shlex.quote(a) for a in argv)
        run_argv = ["/bin/sh", "-c", f"i=0; while [ $i -lt {reps} ]; do {quoted} >/dev/null 2>&1 || exit $?; i=$((i+1)); done"]
        target_bin_name = Path(argv[0]).name
    else:
        target_bin_name = ""

    proc = subprocess.Popen(
        run_argv,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Brief 10 ms settle so child exec completes
        time.sleep(0.01)
        if target_bin_name:
            # Sample the inner target binary by name if looped via /bin/sh, else PID
            sp = subprocess.run(
                [sample_bin, target_bin_name, str(sample_seconds), "1", "-wait", "-mayDie"],
                capture_output=True,
                text=True,
                timeout=sample_seconds + 8,
            )
        else:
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

    rep = parse_macos_sample_output(sp.stdout, include_system=include_system, top_k=top_k)
    rep.exec_counters = hw_sample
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
    for k, v in known_consts.items():
        cleaned = re.sub(rf"\b{re.escape(k)}\b", str(v), cleaned)
    cleaned = re.sub(r"(?<=[0-9a-fA-F])_(?=[0-9a-fA-F])", "", cleaned)
    cleaned = re.sub(r"(?:usize|u8|u16|u32|u64|i32|i64)\b", "", cleaned).strip()
    if re.fullmatch(r"[0-9xXa-fA-F+\-*/()<> \t&|^~]+", cleaned):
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


def index_source_tree(source_root: str | Path) -> list[SourceItem]:
    """Index functions, structs, and `const` definitions across a Rust or C/C++ directory or single file."""
    root = Path(source_root).resolve()
    files: list[Path] = []
    if root.is_file():
        files = [root]
    else:
        for ext in ("*.rs", "*.c", "*.cc", "*.cpp", "*.h", "*.hpp"):
            for fp in sorted(root.rglob(ext)):
                parts = set(fp.parts)
                if any(skip in parts for skip in ("target", "target-stats", ".git", "node_modules", "tests", "examples")):
                    continue
                files.append(fp)

    items: list[SourceItem] = []
    known_consts: dict[str, int] = {}

    # Pass 1: collect integer constants across files so `1 << HASH_LOG` evaluates accurately!
    file_texts: dict[Path, str] = {}
    for fp in files:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        file_texts[fp] = txt
        if fp.suffix == ".rs":
            for cm in _RUST_CONST_RE.finditer(txt):
                cname = cm.group("name")
                cval = _eval_simple_int_const(cm.group("val"), known_consts)
                if cval is not None:
                    known_consts[cname] = cval
                line_no = txt.count("\n", 0, cm.start()) + 1
                items.append(
                    SourceItem(
                        kind="const",
                        name=cname,
                        file_path=str(fp),
                        start_line=line_no,
                        end_line=txt.count("\n", 0, cm.end()) + 1,
                        is_inline=False,
                        source=cm.group(0).strip(),
                        estimated_bytes=cval,
                    )
                )

    # Re-resolve dependent consts once
    for it in items:
        if it.kind == "const" and it.estimated_bytes is None:
            m = _RUST_CONST_RE.match(it.source)
            if m:
                it.estimated_bytes = _eval_simple_int_const(m.group("val"), known_consts)
                if it.estimated_bytes is not None:
                    known_consts[it.name] = it.estimated_bytes

    # Pass 2: structs & functions
    for fp, txt in file_texts.items():
        lines = txt.splitlines()
        line_starts = [0]
        for ln in lines:
            line_starts.append(line_starts[-1] + len(ln) + 1)

        if fp.suffix == ".rs":
            # Structs
            for sm in _RUST_STRUCT_RE.finditer(txt):
                brace_pos = txt.find("{", sm.end())
                semi_pos = txt.find(";", sm.end())
                if semi_pos >= 0 and (brace_pos < 0 or semi_pos < brace_pos):
                    end_pos = semi_pos
                elif brace_pos >= 0:
                    end_pos = _find_matching_brace(txt, brace_pos)
                else:
                    continue
                s_line = txt.count("\n", 0, sm.start()) + 1
                # Include preceding `#[repr(...)]` or doc comments (up to 4 lines)
                while s_line > 1 and lines[s_line - 2].strip().startswith(("#[", "///")):
                    s_line -= 1
                e_line = txt.count("\n", 0, end_pos) + 1
                snippet = "\n".join(lines[s_line - 1 : e_line])
                # Estimate heap/array table footprint if `vec![0; EXPR]` or `[u32; EXPR]` appears nearby
                est_b = _estimate_rust_struct_table_bytes(sm.group("name"), txt, known_consts)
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

            # Functions (skip `#[cfg(test)] mod tests` tail!)
            test_mod_match = re.search(r"^[ \t]*#\[cfg\(test\)\]", txt, flags=re.MULTILINE)
            code_limit = test_mod_match.start() if test_mod_match else len(txt)

            for fm in _RUST_FN_RE.finditer(txt):
                if fm.start() >= code_limit:
                    break
                # Find signature `{` (as opposed to `;` in trait decls)
                pos = fm.end()
                brace_pos = -1
                paren_depth = 0
                angle_depth = 0
                while pos < code_limit:
                    ch = txt[pos]
                    if ch == "(":
                        paren_depth += 1
                    elif ch == ")":
                        paren_depth = max(0, paren_depth - 1)
                    elif ch == "<":
                        angle_depth += 1
                    elif ch == ">" and (pos == 0 or txt[pos - 1] != "-"):
                        angle_depth = max(0, angle_depth - 1)
                    elif ch == ";" and paren_depth == 0 and angle_depth == 0:
                        break
                    elif ch == "{" and paren_depth == 0 and angle_depth == 0:
                        brace_pos = pos
                        break
                    pos += 1
                if brace_pos < 0:
                    continue
                end_pos = _find_matching_brace(txt, brace_pos)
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
            for fm in _C_FN_RE.finditer(txt):
                fn_name = fm.group("name")
                if fn_name in ("if", "for", "while", "switch"):
                    continue
                brace_pos = fm.end() - 1
                end_pos = _find_matching_brace(txt, brace_pos)
                s_line = txt.count("\n", 0, fm.start()) + 1
                e_line = txt.count("\n", 0, end_pos) + 1
                snippet = "\n".join(lines[s_line - 1 : e_line])
                is_inl = "inline" in lines[s_line - 1]
                items.append(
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

    return items


def _estimate_rust_struct_table_bytes(struct_name: str, file_txt: str, known_consts: dict[str, int]) -> int | None:
    """Detect fixed arrays `[u32; EXPR]` or `vec![0; EXPR]` inside `impl StructName` constructors."""
    elem_sizes = {"u8": 1, "i8": 1, "u16": 2, "i16": 2, "u32": 4, "i32": 4, "u64": 8, "i64": 8, "usize": 8}
    m_struct = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{(.*?)\}}", file_txt, flags=re.DOTALL)
    if not m_struct:
        return None
    sbody = m_struct.group(1)
    field_elem_bytes: dict[str, int] = {}
    total_bytes = 0

    # Check fixed-size array fields `field: [u32; EXPR]`
    for fm in re.finditer(r"(\w+)\s*:\s*\[\s*(u8|i8|u16|i16|u32|i32|u64|i64|usize)\s*;\s*([^\]]+)\]", sbody):
        eb = elem_sizes.get(fm.group(2), 1)
        cnt = _eval_simple_int_const(fm.group(3), known_consts)
        if cnt:
            total_bytes += eb * cnt

    # Check `Vec<u32>` fields + `vec![0; EXPR]` inside `impl StructName`
    for vm in re.finditer(r"(\w+)\s*:\s*Vec<\s*(u8|i8|u16|i16|u32|i32|u64|i64|usize)\s*>", sbody):
        field_elem_bytes[vm.group(1)] = elem_sizes.get(vm.group(2), 1)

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


def discover_static_candidates(source_root: str | Path, *, top_k: int = 12) -> HotspotReport:
    """Rank functions statically by loop/indexing/bit-manipulation intensity when no live binary is run."""
    items = index_source_tree(source_root)
    fns = [it for it in items if it.kind == "fn" and it.static_score > 1.0]
    fns.sort(key=lambda x: x.static_score, reverse=True)
    tot = sum(f.static_score for f in fns) or 1.0

    entries: list[HotspotEntry] = []
    for idx, fn in enumerate(fns[:top_k], start=1):
        pct = fn.static_score / tot * 100.0
        s15, s20, smax = _compute_amdahl(fn.static_score / tot)
        rel_loc = f"{Path(fn.file_path).name}:{fn.start_line}"
        entries.append(
            HotspotEntry(
                rank=idx,
                symbol=fn.name,
                demangled=f"{Path(fn.file_path).stem}::{fn.name}",
                bare_name=fn.name,
                binary="static_source",
                exclusive_pct=round(pct, 2),
                inclusive_pct=round(pct, 2),
                exclusive_weight=fn.static_score,
                inclusive_weight=fn.static_score,
                top_caller="(static)",
                source_location=rel_loc,
                amdahl_speedup_if_1_5x=s15,
                amdahl_speedup_if_2_0x=s20,
                amdahl_max_ceiling=smax,
            )
        )
    return HotspotReport(mode="static_scan", total_weight=round(tot, 1), weight_unit="static_score", hotspots=entries)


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
    outer_entry_symbol: str | None = None
    table_footprints: dict[str, int] = field(default_factory=dict)
    referenced_consts: list[str] = field(default_factory=list)
    referenced_structs: list[str] = field(default_factory=list)
    inlined_helpers: list[dict[str, Any]] = field(default_factory=list)
    function_source: str = ""
    assembled_prompt_chunk: str = ""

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
) -> ExtractedChunk:
    """Extract a self-contained LLM optimization chunk (`fn` + `#[inline]` helpers + structs + table footprints)."""
    root = Path(source_root).resolve()
    items = index_source_tree(root)
    fns = [it for it in items if it.kind == "fn"]
    if not fns:
        raise ValueError(f"No functions indexed under {root}")

    # Match `target` by `file.rs:line`, `module::fn_name`, or `fn_name`
    chosen: SourceItem | None = None
    if ":" in target and not "::" in target:
        f_part, l_part = target.rsplit(":", 1)
        if l_part.isdigit():
            ln = int(l_part)
            for fn in fns:
                if fn.file_path.endswith(f_part) and fn.start_line <= ln <= fn.end_line:
                    chosen = fn
                    break

    if chosen is None:
        mod_hint = ""
        bare = short_symbol_leaf(target)
        if "::" in target:
            parts = [p for p in target.split("::") if p]
            if len(parts) >= 2:
                mod_hint = parts[-2]
        candidates = [fn for fn in fns if fn.name == bare]
        if not candidates:
            candidates = [fn for fn in fns if bare.lower() in fn.name.lower()]
        if mod_hint and len(candidates) > 1:
            mod_cands = [fn for fn in candidates if Path(fn.file_path).stem == mod_hint]
            if mod_cands:
                candidates = mod_cands
        if candidates:
            # Prefer largest / highest static_score implementation over tiny 1-line wrapper
            candidates.sort(key=lambda x: (x.static_score, x.end_line - x.start_line), reverse=True)
            chosen = candidates[0]

    if chosen is None:
        raise ValueError(f"Target function `{target}` not found under {root}")

    # Unwrap thin 0-loop dispatcher/monomorphization wrappers (e.g. `decode_mapped_input` -> `decode` -> `decode_core`)
    outer_entry_sym: str | None = None
    cur_fn = chosen
    for _hop in range(2):
        has_loop = bool(re.search(r"\b(for|while|loop)\b", cur_fn.source))
        line_span = cur_fn.end_line - cur_fn.start_line + 1
        if has_loop or line_span > 40:
            break
        direct_calls = set(re.findall(r"\b([a-z_]\w*)\s*(?:::<[^>]*>)?\s*\(", cur_fn.source)) - _RUST_KEYWORDS - {cur_fn.name}
        callees = [it for it in fns if it.name in direct_calls]
        if not callees:
            break
        callees.sort(key=lambda x: (x.static_score, x.end_line - x.start_line), reverse=True)
        best_callee = callees[0]
        if best_callee.static_score <= cur_fn.static_score and (best_callee.end_line - best_callee.start_line) <= line_span:
            break
        if outer_entry_sym is None:
            outer_entry_sym = cur_fn.name
        # If intermediate wrapper has `#[inline(never)]` (like `fn decode` inside `decode_mapped_input`), prefer it as IR/ASM symbol!
        if "#[inline(never)]" in cur_fn.source:
            outer_entry_sym = cur_fn.name
        cur_fn = best_callee
    chosen = cur_fn

    fp = Path(chosen.file_path)
    lang = "rust" if fp.suffix == ".rs" else ("cpp" if fp.suffix in (".cc", ".cpp", ".hpp") else "c")
    forbid_unsafe, no_std, msrv = _detect_crate_constraints(fp, root if root.is_dir() else root.parent)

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

    # 3. Called intra-crate `#[inline]` / short helper functions
    call_names = set(re.findall(r"\b([a-z_]\w*)\s*(?:::<[^>]*>)?\s*\(", chosen.source)) - _RUST_KEYWORDS - {chosen.name}
    helper_candidates = [
        it for it in fns
        if it.name in call_names and (it.is_inline or (it.end_line - it.start_line) <= 35)
    ]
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
                "file": Path(h.file_path).name,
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
    if table_footprints:
        fp_str = ", ".join(f"{k}: {v / 1024.0:.1f} KiB ({v} B)" for k, v in table_footprints.items())
        blocks.append(f"// Static Data-Structure Footprints: {fp_str}")
    if ref_consts:
        blocks.append("// --- Referenced Constants ---\n" + "\n".join(ref_consts))
    if ref_structs:
        blocks.append("// --- Referenced Structs ---\n" + "\n\n".join(ref_structs))
    if inlined_helpers:
        h_text = "\n\n".join(f"// Helper `{h['name']}` ({h['file']}:{h['lines']})\n{h['source']}" for h in inlined_helpers)
        blocks.append("// --- Hot Inlined Helpers ---\n" + h_text)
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
        outer_entry_symbol=outer_entry_sym,
        table_footprints=table_footprints,
        referenced_consts=ref_consts,
        referenced_structs=ref_structs,
        inlined_helpers=inlined_helpers,
        function_source=chosen.source,
        assembled_prompt_chunk="\n\n".join(blocks),
    )
