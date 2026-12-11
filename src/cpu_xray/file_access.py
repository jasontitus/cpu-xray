"""Compare the files a baseline and a candidate touch (strace), to catch warm caches.

A candidate that memoizes results to disk, or reads a cache left behind by an
earlier manual run, is fast in every timed run after the first without being
faster. Byte parity cannot see this. One traced run of each side records every
successful file-related system call (`strace -e trace=%file` plus opens, with
`-y` fd paths); a path only the candidate touches, or one it writes where the
baseline only reads, is reported.

Not reported: the executables themselves and paths at the same place relative
to each side's executable directory; `/proc`, `/sys` and character devices
(`/dev/null`, `/dev/urandom`, ...; `/dev/shm` *is* checked); bytecode in
`__pycache__`; temporary files the run created and removed; and candidate-only
reads of files not changed since `since` (a newly linked system library is not
a cache) or of Python sources. Linux only; needs strace and ptrace permission.
SysV shared memory, sockets, daemons and environment variables are not covered.
"""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Any

TRACED_SYSCALLS = "%file,open,openat,openat2,creat"
IGNORED_PREFIXES = ("/proc/", "/sys/", "/dev/fd/", "/dev/pts/")
IGNORED_DEVICES = {"/proc", "/sys", "/dev", "/dev/null", "/dev/zero", "/dev/random", "/dev/urandom", "/dev/tty",
                   "/dev/full", "/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/ptmx"}
WRITE_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")
MUTATING_CALLS = {
    "creat", "truncate", "rename", "renameat", "renameat2", "unlink", "unlinkat", "rmdir", "mkdir", "mkdirat",
    "link", "linkat", "symlink", "symlinkat", "mknod", "mknodat", "chmod", "fchmodat", "fchmodat2", "chown",
    "lchown", "fchownat", "utime", "utimes", "utimensat", "futimesat", "setxattr", "lsetxattr", "removexattr",
    "lremovexattr", "setxattrat", "removexattrat",
}
TWO_PATH_CALLS = {"rename", "renameat", "renameat2", "link", "linkat"}
SECOND_PATH_CALLS = {"symlink", "symlinkat"}  # the first string is the link's target text, not a path touched
CREATING_CALLS = {"creat", "mkdir", "mkdirat", "link", "linkat", "symlink", "symlinkat", "mknod", "mknodat"}

_LINE = re.compile(r"^(?:\[pid\s+)?(\d+)\]?\s+(\w+)\((.*)\)\s+=\s+(-?\d+)(.*)$")
_QUOTED = re.compile(r'(?:(\d+|AT_FDCWD)(?:<((?:[^>\\]|\\.)*)>)?,\s*)?"((?:[^"\\]|\\.)*)"')
_FD_PATH = re.compile(r"^<((?:[^>\\]|\\.)*)>")


def strace_available() -> bool:
    return os.name == "posix" and Path("/proc/self").exists() and shutil.which("strace") is not None


def _unescape(text: str) -> str:
    """Undo strace's C-style escapes (\\x.., octal, \\", \\\\) and decode the bytes as UTF-8."""
    out = bytearray()
    index = 0
    while index < len(text):
        char = text[index]
        if char != "\\" or index + 1 >= len(text):
            out += char.encode("utf-8", "surrogateescape")
            index += 1
            continue
        nxt = text[index + 1]
        if nxt == "x" and re.match(r"[0-9a-fA-F]{2}", text[index + 2:index + 4]):
            out.append(int(text[index + 2:index + 4], 16))
            index += 4
        elif nxt.isdigit():
            digits = re.match(r"[0-7]{1,3}", text[index + 1:]).group(0)
            out.append(int(digits, 8) & 0xFF)
            index += 1 + len(digits)
        else:
            out += {"n": b"\n", "t": b"\t", "r": b"\r", "v": b"\v", "f": b"\f"}.get(nxt, nxt.encode())
            index += 2
    return out.decode("utf-8", "replace")


def parse_strace(text: str, cwd: Path) -> dict[str, dict[str, Any]]:
    """Map each path touched by a successful traced call to {"mode": "r"/"w", "created": bool, "removed": bool}."""
    pending: dict[str, str] = {}
    cwds: dict[str, Path] = {}
    access: dict[str, dict[str, Any]] = {}

    def note(path: str, write: bool, created: bool = False, removed: bool = False) -> None:
        entry = access.setdefault(path, {"mode": "r", "created": False, "removed": False})
        if write:
            entry["mode"] = "w"
        entry["created"] = entry["created"] or created
        entry["removed"] = entry["removed"] or removed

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
        pid, call, args, ret, tail = match.groups()
        if int(ret) < 0:
            continue
        base_cwd = cwds.get(pid, cwd)
        is_open = call.startswith("open") or call == "creat"
        if is_open and "O_TMPFILE" in args:
            continue
        paths: list[str] = []
        if is_open:
            fd_path = _FD_PATH.match(tail.strip())
            if fd_path:
                paths.append(_unescape(fd_path.group(1)))
        if not paths:
            for _dirfd, dir_path, quoted in _QUOTED.findall(args):
                name = _unescape(quoted)
                directory = Path(_unescape(dir_path)) if dir_path else base_cwd
                if name == "":
                    if not dir_path:
                        continue
                    name = str(directory)  # AT_EMPTY_PATH: the call acts on the fd itself
                elif not name.startswith("/"):
                    name = str(directory / name)
                paths.append(os.path.normpath(name))
            if call in SECOND_PATH_CALLS:
                paths = paths[1:2]
            elif call in TWO_PATH_CALLS:
                paths = paths[:2]
            else:
                paths = paths[:1]
        if call == "chdir" and paths:
            cwds[pid] = Path(paths[0])
            continue
        write = call in MUTATING_CALLS or (is_open and any(flag in args for flag in WRITE_FLAGS))
        created = call in CREATING_CALLS or (is_open and ("O_CREAT" in args or call == "creat"))
        for position, path in enumerate(paths):
            if call in TWO_PATH_CALLS:
                # rename: the source goes away, the destination appears.
                note(path, True, created=position == 1, removed=position == 0 and call.startswith("rename"))
            else:
                note(path, write, created=created, removed=call in ("unlink", "unlinkat", "rmdir"))
    return access


def trace_file_access(argv: list[str], *, cwd: Path, stdin_path: str | None = None, timeout_s: float = 600.0,
                      env: dict[str, str] | None = None) -> tuple[dict[str, str] | None, str]:
    """Run `argv` once under strace -f; return (path -> "r"/"w", "") or (None, reason).

    Temporary files the run created and that no longer exist afterwards are dropped.
    """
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
            # A regular file as stdout, as in timed runs (some programs change behavior on /dev/null).
            with open(Path(temporary) / "stdout.bin", "wb") as stdout_handle:
                proc = subprocess.run(command, cwd=str(cwd), stdin=stdin_handle or subprocess.DEVNULL,
                                      stdout=stdout_handle, stderr=subprocess.PIPE, timeout=timeout_s, env=env)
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
        scratch = str(Path(temporary).resolve())
    parsed = parse_strace(text, cwd.resolve())
    out: dict[str, str] = {}
    for path, entry in parsed.items():
        if path == scratch or path.startswith(scratch + "/"):
            continue
        if entry["created"] and not os.path.lexists(path):
            continue  # a temporary file the run created and removed
        out[path] = entry["mode"]
    return out, ""


def _ignored(path: str) -> bool:
    if path in IGNORED_DEVICES or path.startswith(IGNORED_PREFIXES) or path.endswith(" (deleted)"):
        return True
    if path.startswith("/dev/") and not path.startswith(("/dev/shm", "/dev/mqueue")):
        try:
            return stat.S_ISCHR(os.stat(path).st_mode)
        except OSError:
            return False
    return "/__pycache__/" in path and path.endswith(".pyc")


def compare_file_access(base: dict[str, str], cand: dict[str, str], *, base_exe: Path, cand_exe: Path,
                        allow: list[str] | None = None, since: float | None = None) -> list[dict[str, str]]:
    """Paths the candidate touches beyond the baseline: only-candidate paths, and reads that became writes.

    Raw paths are matched first. Only a path with no raw match is mapped from the
    candidate's executable directory to the baseline's (a frozen copy reading a
    file next to itself). With `since` (a POSIX time), a candidate-only *read* of
    a file whose status has not changed since then (a system library, an old
    input) is not reported: a cache must have been written after the session began.
    """
    allow = list(allow or [])
    base = {p: m for p, m in base.items() if not _ignored(p)}
    cand_dir, base_dir = str(cand_exe.parent), str(base_exe.parent)
    findings = []
    for path, mode in sorted(cand.items()):
        if _ignored(path) or path in (str(cand_exe), str(base_exe)):
            continue
        if any(fnmatch.fnmatch(path, pattern) for pattern in allow):
            continue
        counterpart: str | None = path if path in base else None
        if counterpart is None and path == cand_dir:
            counterpart = base_dir
        elif counterpart is None and path.startswith(cand_dir + "/"):
            mirrored = base_dir + path[len(cand_dir):]
            counterpart = mirrored if mirrored in base else None
        if counterpart is None:
            if mode == "r":
                if path.endswith(".py"):
                    continue  # a new source module, not a cache
                try:
                    changed = os.lstat(path).st_ctime
                except OSError:
                    continue
                if since is not None and changed < since:
                    continue
            findings.append({"path": path, "candidate": mode, "baseline": "none"})
        elif mode == "w" and base.get(counterpart, "r") == "r":
            findings.append({"path": path, "candidate": "w", "baseline": "r"})
    return findings


def check_file_access(base_argv: list[str], cand_argv: list[str], *, cwd: Path, stdin_path: str | None,
                      timeout_s: float, clean, allow: list[str] | None = None,
                      since: float | None = None) -> dict[str, Any]:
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
    result["available"] = True
    result["findings"] = compare_file_access(traces[0], traces[1], base_exe=Path(base_argv[0]),
                                             cand_exe=Path(cand_argv[0]), allow=allow, since=since)
    clean()
    return result


def describe_findings(findings: list[dict[str, str]], limit: int = 6) -> str:
    parts = []
    for finding in findings[:limit]:
        what = "writes" if finding["candidate"] == "w" else "reads"
        parts.append(f"{what} {finding['path']}" + (" (baseline only reads it)" if finding["baseline"] == "r" else ""))
    more = f" and {len(findings) - limit} more" if len(findings) > limit else ""
    return "; ".join(parts) + more
