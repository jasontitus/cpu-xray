"""Heap allocation profile of one run (Valgrind DHAT) plus native page faults and peak RSS.

Allocation-heavy CLI tools often spend their time in the allocator, page faults
and cache misses on fresh memory rather than in any one hot loop. DHAT counts
every heap block: how many were allocated where, how many bytes were live at
the global peak, and how long blocks lived. Call sites are identified by the
first stack frame outside the allocator.

DHAT runs the program on Valgrind's synthetic CPU (20-100x slower); counts are
exact, times are not reported. Page faults and peak RSS come from a separate
native run through the counter runner.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from typing import Any

from .cachegrind import find_valgrind
from .install_hints import install_command

_ALLOCATOR = re.compile(
    r"^(?:malloc|calloc|realloc|reallocarray|free|memalign|posix_memalign|aligned_alloc|valloc|pvalloc|"
    r"strdup|strndup|operator new(?:\[\])?|operator delete(?:\[\])?|__libc_\w+|_Znw\w*|_Zna\w*|"
    r"__rust_alloc\w*|__rdl_alloc\w*|__rust_realloc|alloc::alloc::\w+|"
    r"std::__1::__libcpp_allocate|__gnu_cxx::new_allocator<.*>::allocate)\b")
_FRAME = re.compile(r"^(?:0x[0-9A-Fa-f]+: )?(?P<function>.*?)(?: \((?P<where>[^()]*)\))?$")


def _parse_frame(text: str) -> tuple[str, str]:
    match = _FRAME.match(text.strip())
    if not match:
        return text, ""
    return match.group("function").strip(), (match.group("where") or "").strip()


def _site(frames: list[str]) -> tuple[str, str]:
    """(function, location) of the first frame outside the allocator and Valgrind's preload."""
    for text in frames:
        function, where = _parse_frame(text)
        if "vgpreload" in where or _ALLOCATOR.match(function):
            continue
        return function, where
    return ("(allocator only)", "")


def summarize_dhat(data: dict[str, Any], *, top: int = 15) -> dict[str, Any]:
    """Totals and ranked allocation sites from a DHAT (`mode: heap`) JSON profile."""
    if data.get("mode") != "heap":
        raise ValueError(f"expected a DHAT heap profile, got mode {data.get('mode')!r}")
    frames = data.get("ftbl") or []
    sites: dict[tuple[str, str], dict[str, int]] = {}
    totals = {"bytes": 0, "blocks": 0, "peak_bytes": 0, "peak_blocks": 0, "end_bytes": 0, "end_blocks": 0,
              "read_bytes": 0, "written_bytes": 0}
    for pp in data.get("pps") or []:
        stack = [frames[i] for i in pp.get("fs") or [] if 0 <= i < len(frames)]
        key = _site(stack)
        slot = sites.setdefault(key, {"bytes": 0, "blocks": 0, "peak_bytes": 0, "end_bytes": 0,
                                      "lifetime": 0, "read_bytes": 0, "written_bytes": 0})
        for name, field in (("bytes", "tb"), ("blocks", "tbk"), ("peak_bytes", "gb"), ("end_bytes", "eb"),
                            ("lifetime", "tl"), ("read_bytes", "rb"), ("written_bytes", "wb")):
            slot[name] += int(pp.get(field) or 0)
        totals["bytes"] += int(pp.get("tb") or 0)
        totals["blocks"] += int(pp.get("tbk") or 0)
        totals["peak_bytes"] += int(pp.get("gb") or 0)
        totals["peak_blocks"] += int(pp.get("gbk") or 0)
        totals["end_bytes"] += int(pp.get("eb") or 0)
        totals["end_blocks"] += int(pp.get("ebk") or 0)
        totals["read_bytes"] += int(pp.get("rb") or 0)
        totals["written_bytes"] += int(pp.get("wb") or 0)
    runtime = int(data.get("te") or 0)  # program length in DHAT time units (instructions)
    rows = []
    for (function, where), slot in sites.items():
        blocks = slot["blocks"]
        rows.append({
            "function": function, "location": where, "blocks": blocks, "bytes": slot["bytes"],
            "peak_bytes": slot["peak_bytes"], "end_bytes": slot["end_bytes"],
            "mean_block_bytes": round(slot["bytes"] / blocks, 1) if blocks else None,
            # Mean block lifetime as a share of the whole run: near 0 means allocate-use-free churn.
            "mean_lifetime_share": round(slot["lifetime"] / blocks / runtime, 6) if blocks and runtime else None,
            "accessed_bytes_per_allocated_byte": (round((slot["read_bytes"] + slot["written_bytes"]) / slot["bytes"], 3)
                                                  if slot["bytes"] and data.get("bkacc") else None),
        })
    notes = []
    by_blocks = sorted(rows, key=lambda r: r["blocks"], reverse=True)
    for row in by_blocks[:3]:
        if (row["blocks"] >= 1000 and row["mean_lifetime_share"] is not None
                and row["mean_lifetime_share"] < 0.001):
            notes.append(f"`{row['function']}` ({row['location']}) allocates {row['blocks']:,} short-lived blocks "
                         f"(mean {row['mean_block_bytes']} B): reuse a buffer or arena across iterations.")
    for row in sorted(rows, key=lambda r: r["bytes"], reverse=True)[:3]:
        ratio = row["accessed_bytes_per_allocated_byte"]
        if ratio is not None and row["bytes"] >= 1 << 20 and ratio < 0.25:
            notes.append(f"`{row['function']}` ({row['location']}) touches only {ratio:.2f} bytes per byte it "
                         "allocates: the allocation may be oversized.")
    return {
        "profiled_command": data.get("cmd"),
        "time_unit": data.get("tu"),
        "totals": totals,
        "sites_by_blocks": by_blocks[:top],
        "sites_by_bytes": sorted(rows, key=lambda r: r["bytes"], reverse=True)[:top],
        "sites_by_peak_bytes": sorted(rows, key=lambda r: r["peak_bytes"], reverse=True)[:top],
        "notes": notes,
    }


def profile_memory(argv: list[str], *, cwd: str | Path | None = None, stdin_path: str | Path | None = None,
                   timeout_s: float = 600.0, top: int = 15, native: bool = True) -> dict[str, Any]:
    report: dict[str, Any] = {"command": list(argv), "available": False, "native": None}
    if native:
        from .profiler import exec_with_counters

        sample = exec_with_counters(argv, cwd=cwd, timeout_s=timeout_s, stdin_path=stdin_path)
        report["native"] = {
            "exit_code": sample.exit_code, "wall_ms": round(sample.wall_ms, 3),
            "peak_rss_mb": round(sample.peak_rss_mb, 2),
            "minor_faults": sample.minor_faults, "major_faults": sample.major_faults,
            "voluntary_ctx_switches": sample.voluntary_ctx_switches,
            "involuntary_ctx_switches": sample.involuntary_ctx_switches,
        }
    valgrind = find_valgrind()
    if valgrind is None:
        report["unavailable_reason"] = f"valgrind is not installed ({install_command('valgrind')})"
        return report
    stdin_handle = None
    with tempfile.TemporaryDirectory(prefix="cpu-xray-dhat-") as temporary:
        output = Path(temporary) / "dhat.json"
        try:
            if stdin_path is not None:
                fd = os.open(str(Path(stdin_path).absolute()), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_NONBLOCK", 0))
                stdin_handle = os.fdopen(fd, "rb")
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError(f"stdin is not a regular file: {stdin_path}")
                os.set_blocking(fd, True)
            proc = subprocess.run([valgrind, "--tool=dhat", f"--dhat-out-file={output}", "--", *argv],
                                  cwd=str(cwd) if cwd is not None else None, capture_output=True,
                                  timeout=timeout_s,
                                  stdin=stdin_handle if stdin_handle is not None else subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            report["unavailable_reason"] = f"DHAT run exceeded {timeout_s:g}s"
            return report
        except OSError as error:
            report["unavailable_reason"] = f"valgrind failed to start: {error}"
            return report
        finally:
            if stdin_handle is not None:
                stdin_handle.close()
        report["exit_code"] = proc.returncode
        if not output.exists():
            report["unavailable_reason"] = (f"DHAT wrote no profile (exit {proc.returncode}): "
                                            f"{proc.stderr.decode(errors='replace').strip()[-300:]}")
            return report
        data = json.loads(output.read_text(errors="replace"))
    report.update(summarize_dhat(data, top=top))
    report["available"] = True
    if proc.returncode != 0:
        report["notes"].append(f"The command exited with {proc.returncode} under Valgrind; the profile may "
                               "describe an error path.")
    return report


def _size(value: int | float | None) -> str:
    if value is None:
        return "-"
    value = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(value) < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def render_memory(report: dict[str, Any]) -> str:
    lines = [f"# Memory profile: `{' '.join(report['command'])}`", ""]
    native = report.get("native")
    if native:
        lines.append(f"- **Native run:** exit {native['exit_code']}, {native['wall_ms']} ms, peak RSS "
                     f"{native['peak_rss_mb']} MiB, page faults {native['minor_faults']} minor / "
                     f"{native['major_faults']} major, context switches {native['voluntary_ctx_switches']} "
                     f"voluntary / {native['involuntary_ctx_switches']} involuntary")
    if not report.get("available"):
        lines.append(f"- **Heap profile:** unavailable ({report.get('unavailable_reason')})")
        return "\n".join(lines) + "\n"
    t = report["totals"]
    lines += [f"- **Heap (DHAT):** {t['blocks']:,} blocks, {_size(t['bytes'])} allocated; peak live "
              f"{_size(t['peak_bytes'])} in {t['peak_blocks']:,} blocks; {_size(t['end_bytes'])} still live at exit",
              ""]

    def table(title: str, rows: list[dict[str, Any]]) -> None:
        lines.extend([f"## {title}", "| Site | Blocks | Allocated | Peak live | Mean block |", "|---|---:|---:|---:|---:|"])
        for row in rows:
            where = f" ({row['location']})" if row["location"] else ""
            lines.append(f"| `{row['function']}`{where} | {row['blocks']:,} | {_size(row['bytes'])} | "
                         f"{_size(row['peak_bytes'])} | {_size(row['mean_block_bytes'])} |")
        lines.append("")

    table("Sites by allocation count (allocator cost)", report["sites_by_blocks"])
    table("Sites by peak live bytes (footprint)", report["sites_by_peak_bytes"])
    if report.get("notes"):
        lines += ["## Notes"] + [f"- {note}" for note in report["notes"]]
    return "\n".join(lines) + "\n"
