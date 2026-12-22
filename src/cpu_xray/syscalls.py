"""System-call summary of one run (`strace -f -c -w`).

Useful when a CLI tool's CPU time is well below its wall time (the iterate
brief flags this) or when it makes surprisingly many calls: unbuffered I/O,
path probing at startup, lock contention or sleeping. Counts and errors are
exact; times are wall time inside each call under ptrace, which slows every
call down, so compare shares rather than absolute times.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Any
from .sinks import stdout_sink
from .install_hints import install_command

_ROW = re.compile(r"^\s*([0-9.]+)\s+([0-9.]+)\s+(\d+)\s+(\d+)\s+(?:(\d+)\s+)?(\S+)\s*$")
_WAIT_CALLS = {"futex", "wait4", "waitid", "poll", "ppoll", "select", "pselect6", "epoll_wait", "epoll_pwait",
               "epoll_pwait2", "nanosleep", "clock_nanosleep", "pause", "rt_sigtimedwait", "rt_sigsuspend"}
_PROBE_CALLS = {"stat", "lstat", "newfstatat", "statx", "access", "faccessat", "faccessat2", "openat", "open",
                "readlink", "readlinkat"}
_IO_CALLS = {"read", "write", "pread64", "pwrite64", "readv", "writev"}


def parse_strace_summary(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        match = _ROW.match(line)
        if not match or match.group(6) == "total":
            continue
        pct, seconds, usecs, calls, errors, name = match.groups()
        rows.append({"syscall": name, "time_pct": float(pct), "seconds": float(seconds), "calls": int(calls),
                     "errors": int(errors or 0)})
    return rows


def summarize(rows: list[dict[str, Any]], *, top: int = 12) -> dict[str, Any]:
    total_s = sum(r["seconds"] for r in rows) or 0.0
    calls = sum(r["calls"] for r in rows)
    by_name = {r["syscall"]: r for r in rows}
    notes = []
    wait_s = sum(r["seconds"] for r in rows if r["syscall"] in _WAIT_CALLS)
    if total_s and wait_s / total_s > 0.5:
        waits = sorted((r for r in rows if r["syscall"] in _WAIT_CALLS), key=lambda r: r["seconds"], reverse=True)
        notes.append(f"{100 * wait_s / total_s:.0f}% of time in system calls is waiting "
                     f"({', '.join(r['syscall'] for r in waits[:3])}): the run blocks on locks, children, "
                     "timers or events, which CPU profiles do not show.")
    io_calls = sum(by_name[name]["calls"] for name in _IO_CALLS if name in by_name)
    if io_calls >= 10_000:
        notes.append(f"{io_calls:,} read/write calls: check for unbuffered or line-by-line I/O; larger buffers "
                     "or one mmap usually remove most of them.")
    probe_errors = sum(by_name[name]["errors"] for name in _PROBE_CALLS if name in by_name)
    if probe_errors >= 100:
        notes.append(f"{probe_errors:,} failed stat/open/access calls: path probing (module search paths, "
                     "config lookups, dynamic-library search). See `cpu-xray startup` for imports.")
    return {
        "total_calls": calls,
        "total_errors": sum(r["errors"] for r in rows),
        "syscall_seconds": round(total_s, 6),
        "by_time": sorted(rows, key=lambda r: r["seconds"], reverse=True)[:top],
        "by_calls": sorted(rows, key=lambda r: r["calls"], reverse=True)[:top],
        "notes": notes,
    }


def trace_syscalls(argv: list[str], *, cwd: str | Path | None = None, stdin_path: str | Path | None = None,
                   timeout_s: float = 600.0, top: int = 12) -> dict[str, Any]:
    report: dict[str, Any] = {"command": list(argv), "available": False}
    strace = shutil.which("strace")
    if strace is None:
        report["unavailable_reason"] = f"strace is not installed ({install_command('strace')})"
        return report
    stdin_handle = None
    with tempfile.TemporaryDirectory(prefix="cpu-xray-strace-") as temporary:
        output = Path(temporary) / "summary.txt"
        try:
            if stdin_path is not None:
                fd = os.open(str(Path(stdin_path).absolute()), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_NONBLOCK", 0))
                stdin_handle = os.fdopen(fd, "rb")
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError(f"stdin is not a regular file: {stdin_path}")
                os.set_blocking(fd, True)
            with stdout_sink() as sink:
                proc = subprocess.run([strace, "-f", "-c", "-w", "-o", str(output), "--", *argv],
                                      cwd=str(cwd) if cwd is not None else None, stdout=sink,
                                      stderr=subprocess.PIPE, timeout=timeout_s,
                                      stdin=stdin_handle if stdin_handle is not None else subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            report["unavailable_reason"] = f"traced run exceeded {timeout_s:g}s"
            return report
        except OSError as error:
            report["unavailable_reason"] = f"strace failed to start: {error}"
            return report
        finally:
            if stdin_handle is not None:
                stdin_handle.close()
        text = output.read_text(errors="replace") if output.exists() else ""
    rows = parse_strace_summary(text)
    if not rows:
        detail = proc.stderr.decode(errors="replace").strip()[-300:]
        report["unavailable_reason"] = (f"no strace summary (exit {proc.returncode}); ptrace may be blocked "
                                        f"in this container: {detail}")
        return report
    report.update(summarize(rows, top=top))
    report["exit_code"] = proc.returncode
    report["available"] = True
    if proc.returncode != 0:
        report["notes"].append(f"The command exited with {proc.returncode}; the summary may describe an error path.")
    return report


def render_syscalls(report: dict[str, Any]) -> str:
    lines = [f"# System calls: `{' '.join(report['command'])}`", ""]
    if not report.get("available"):
        return "\n".join(lines + [f"- Unavailable: {report.get('unavailable_reason')}"]) + "\n"
    lines.append(f"- **Calls:** {report['total_calls']:,} ({report['total_errors']:,} failed); "
                 f"{report['syscall_seconds']:.4f} s inside calls under ptrace (inflated; compare shares)")
    lines += ["", "## By time inside the call", "| Syscall | Share | Calls | Errors |", "|---|---:|---:|---:|"]
    lines += [f"| `{r['syscall']}` | {r['time_pct']:.1f}% | {r['calls']:,} | {r['errors']:,} |" for r in report["by_time"]]
    lines += ["", "## By number of calls", "| Syscall | Calls | Errors |", "|---|---:|---:|"]
    lines += [f"| `{r['syscall']}` | {r['calls']:,} | {r['errors']:,} |" for r in report["by_calls"]]
    if report.get("notes"):
        lines += ["", "## Notes"] + [f"- {note}" for note in report["notes"]]
    return "\n".join(lines) + "\n"
