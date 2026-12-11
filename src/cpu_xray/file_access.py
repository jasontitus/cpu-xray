"""Compare the files a baseline and a candidate touch (strace), to catch warm caches.

A candidate that memoizes results to disk, or reads a cache left behind by an
earlier manual run, is fast in every timed run after the first without being
faster. Byte parity cannot see this. One traced run of each side shows which
paths each opens, creates, renames or deletes; a path only the candidate
touches, or one it writes where the baseline only reads, is reported.

Only successful calls count. Each side's executable directory is normalized to
`<exe>` so a frozen baseline copy and a rebuilt candidate compare equal.
`/proc`, `/dev`, `/sys` and Python bytecode caches are ignored. Linux only;
needs strace and ptrace permission.
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

TRACED_SYSCALLS = ("open,openat,openat2,creat,truncate,rename,renameat,renameat2,unlink,unlinkat,"
                   "mkdir,mkdirat,link,linkat,symlink,symlinkat")
IGNORED_PREFIXES = ("/proc/", "/dev/", "/sys/")
WRITE_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND", "O_TMPFILE")
MUTATING_CALLS = {"creat", "truncate", "rename", "renameat", "renameat2", "unlink", "unlinkat", "mkdir",
                  "mkdirat", "link", "linkat", "symlink", "symlinkat"}

_LINE = re.compile(r"^(?:\[pid\s+)?(\d+)\]?\s+(\w+)\((.*)\)\s+=\s+(-?\d+)(.*)$")
_QUOTED = re.compile(r'(?:(\d+|AT_FDCWD)(?:<([^>]*)>)?,\s*)?"((?:[^"\\]|\\.)*)"')
_FD_PATH = re.compile(r"^<(.*)>")


def strace_available() -> bool:
    return os.name == "posix" and Path("/proc/self").exists() and shutil.which("strace") is not None


def _unescape(text: str) -> str:
    try:
        return text.encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1").decode(
            "utf-8", "replace")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return text


def parse_strace(text: str, cwd: Path) -> dict[str, str]:
    """Map each path touched by a successful traced call to "r" or "w"."""
    pending: dict[str, str] = {}
    access: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        pid = line.split(None, 1)[0] if line else ""
        if line.endswith("<unfinished ...>"):
            pending[pid] = line[: -len("<unfinished ...>")].rstrip()
            continue
        if "resumed>" in line and pid in pending:
            line = pending.pop(pid) + line.split("resumed>", 1)[1]
        match = _LINE.match(line)
        if not match:
            continue
        _, call, args, ret, tail = match.groups()
        if int(ret) < 0:
            continue
        paths: list[str] = []
        if call.startswith("open") or call == "creat":
            fd_path = _FD_PATH.match(tail.strip())
            if fd_path:
                paths.append(fd_path.group(1))
        if not paths:
            for dirfd, dir_path, quoted in _QUOTED.findall(args):
                name = _unescape(quoted)
                if not name.startswith("/"):
                    base = Path(dir_path) if dir_path else cwd
                    name = str(base / name)
                paths.append(os.path.normpath(name))
        write = call in MUTATING_CALLS or (call.startswith("open") and any(flag in args for flag in WRITE_FLAGS))
        for path in paths:
            if write or path not in access:
                access[path] = "w" if write else access.get(path, "r")
    return access


def trace_file_access(argv: list[str], *, cwd: Path, stdin_path: str | None = None, timeout_s: float = 600.0,
                      env: dict[str, str] | None = None) -> tuple[dict[str, str] | None, str]:
    """Run `argv` once under strace -f; return (path -> "r"/"w", "") or (None, reason)."""
    if not strace_available():
        return None, "strace is not installed (Linux only)"
    with tempfile.TemporaryDirectory(prefix="cpu-xray-access-") as temporary:
        log = Path(temporary) / "trace.txt"
        command = ["strace", "-f", "-qq", "-y", "-s", "4096", "-o", str(log), "-e", f"trace={TRACED_SYSCALLS}",
                   "--", *argv]
        stdin_handle = None
        try:
            if stdin_path is not None:
                stdin_handle = open(stdin_path, "rb")  # noqa: SIM115 - closed below
            proc = subprocess.run(command, cwd=str(cwd), stdin=stdin_handle or subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return None, f"traced run exceeded {timeout_s:g}s"
        except OSError as error:
            return None, f"strace failed to start: {error}"
        finally:
            if stdin_handle is not None:
                stdin_handle.close()
        if not log.is_file():
            detail = proc.stderr.decode(errors="replace").strip()[-300:]
            return None, f"strace wrote no trace (exit {proc.returncode}): {detail}"
        text = log.read_text(errors="replace")
        if not text.strip() and proc.returncode != 0:
            detail = proc.stderr.decode(errors="replace").strip()[-300:]
            return None, f"strace could not trace the command (exit {proc.returncode}; ptrace may be blocked): {detail}"
    return parse_strace(text, cwd.resolve()), ""


def _normalize(path: str, exe: Path) -> str | None:
    if path.startswith(IGNORED_PREFIXES) or path in ("/proc", "/dev", "/sys"):
        return None
    if path.endswith((".pyc", "/__pycache__")):
        return None
    exe_text, exe_dir = str(exe), str(exe.parent)
    if path == exe_text:
        return "<exe-file>"
    if path.startswith(exe_dir + "/"):
        return "<exe>/" + path[len(exe_dir) + 1:]
    return path


def compare_file_access(base: dict[str, str], cand: dict[str, str], *, base_exe: Path, cand_exe: Path,
                        allow: list[str] | None = None) -> list[dict[str, str]]:
    """Paths the candidate touches beyond the baseline: only-candidate paths, and reads that became writes."""
    allow = list(allow or [])

    def norm(access: dict[str, str], exe: Path) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        for path, mode in access.items():
            key = _normalize(path, exe)
            if key is None:
                continue
            previous = out.get(key)
            out[key] = (path, "w" if mode == "w" or (previous and previous[1] == "w") else "r")
        return out

    base_n, cand_n = norm(base, base_exe), norm(cand, cand_exe)
    findings = []
    for key, (path, mode) in sorted(cand_n.items()):
        if any(fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(key, pattern) for pattern in allow):
            continue
        if key not in base_n:
            findings.append({"path": path, "candidate": mode, "baseline": "none"})
        elif mode == "w" and base_n[key][1] == "r":
            findings.append({"path": path, "candidate": "w", "baseline": "r"})
    return findings


def check_file_access(base_argv: list[str], cand_argv: list[str], *, cwd: Path, stdin_path: str | None,
                      timeout_s: float, clean, allow: list[str] | None = None) -> dict[str, Any]:
    """Trace one baseline and one candidate run; `clean()` resets outputs before each run."""
    result: dict[str, Any] = {"available": False, "findings": [], "reason": ""}
    traces = []
    for argv in (base_argv, cand_argv):
        clean()
        access, reason = trace_file_access(argv, cwd=cwd, stdin_path=stdin_path, timeout_s=timeout_s)
        if access is None:
            clean()
            result["reason"] = reason
            return result
        traces.append(access)
    clean()
    result["available"] = True
    result["findings"] = compare_file_access(traces[0], traces[1], base_exe=Path(base_argv[0]),
                                             cand_exe=Path(cand_argv[0]), allow=allow)
    return result


def describe_findings(findings: list[dict[str, str]], limit: int = 6) -> str:
    parts = []
    for finding in findings[:limit]:
        what = "writes" if finding["candidate"] == "w" else "reads"
        parts.append(f"{what} {finding['path']}" + (" (baseline only reads it)" if finding["baseline"] == "r" else ""))
    more = f" and {len(findings) - limit} more" if len(findings) > limit else ""
    return "; ".join(parts) + more
